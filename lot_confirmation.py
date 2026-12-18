"""A5 lot evidence policy. All helpers use the caller's transaction/cursor.

No stock-shortage policy lives here. Client evidence is always checked against
server-selected lot IDs; it cannot replace the frozen input plan.
"""
import supplier_joins
from datetime import datetime
from typing import Literal

import time

import psycopg2
import psycopg2.errors
from fastapi import HTTPException
from pydantic import BaseModel, conint, constr

import supplier_codes


class LotConfirmation(BaseModel):
    lot_id: conint(strict=True, gt=0)
    # 'selected': the worker tapped this lot in the Make screen's lot list
    # (formula entry only, named person only — formula_entry.check_selections).
    method: Literal['last4', 'full_code', 'scan', 'pallet', 'different_lot', 'selected']
    value: constr(strict=True, strip_whitespace=True, min_length=1, max_length=200)

    class Config:
        extra = 'forbid'


class ShipLotConfirmation(LotConfirmation):
    """Shipments only (owner, 2026-12-17): also the supplier lot number printed on the bag."""
    method: Literal['last4', 'full_code', 'scan', 'pallet', 'different_lot', 'selected', 'supplier_lot']


# Migration 132 lets transaction_lot_confirmations store method 'supplier_lot'.
SUPPLIER_LOT_MARKER = '132_confirm_by_supplier_lot'


def supplier_lot_live(cur):
    cur.execute('SELECT 1 FROM migration_markers WHERE name=%s', (SUPPLIER_LOT_MARKER,))
    return cur.fetchone() is not None


# ── Locks for a shipment confirmed by a supplier lot number (132) ────────────
# "Exactly one lot of the product carries this number" must still be true when the shipment
# posts. A ship Record already locks every EXISTING lot row of its products, so nothing can
# change a number on those meanwhile. What it could not see is a number arriving on ANOTHER lot:
#   - a new lot from a receipt       -> every receipt takes pg_advisory_xact_lock(1)
#   - a new lot from a found entry   -> every found entry takes pg_advisory_xact_lock(2)
#   - a lot moved in from another product, or a number written by a supplier lot correction
#                                    -> those take NUMBER_WRITES_LOCK (only with marker 132)
# A shipment that uses the method takes all three at Record, after its own ticket row and before
# any lot or order row lock, and holds them to the end of its transaction
# (`lock_for_supplier_lot_proof`). Prepare takes none: its check is a first look, and an identical
# prepare that held them while waiting for the Record's ticket row would deadlock with the Record. The writers take theirs before
# their row locks too, so the order is the same on both sides and cannot deadlock.
# Shipments confirmed any other way take none of them.
# Still open, by decision: a supplier join (two suppliers declared one) or its undo recorded
# during such a Record can change whether merged stock counts as one supplier lot. It changes no
# number, and the next check sees it.
NUMBER_WRITES_LOCK = "SELECT pg_advisory_xact_lock(hashtextextended('supplier-lot-number-writes', 132))"
RECORD_LOCKS = ('SELECT pg_advisory_xact_lock(1)', 'SELECT pg_advisory_xact_lock(2)', NUMBER_WRITES_LOCK)


PLANT_LOCK_WAIT = 4.0       # seconds such a Record waits, in all, for a receipt or found entry in progress


def wants_supplier_lot_proof(cur, confirmations):
    return any(c.get('method') == 'supplier_lot' for c in confirmations or []) and supplier_lot_live(cur)


def lock_for_supplier_lot_proof(cur, confirmations):
    """First database work of a ship Record after its ticket row and after its photos were fetched.
    Nothing unless a lot is confirmed by its supplier number. Waits at most PLANT_LOCK_WAIT in all for a
    receipt or found entry in progress; then the person gets a refusal they can retry, the draft stays
    prepared and nothing is recorded (the caller rolls back to its savepoint)."""
    if not wants_supplier_lot_proof(cur, confirmations):
        return False
    cur.execute("SELECT current_setting('lock_timeout') AS was")
    was = cur.fetchone()['was']
    until = time.monotonic() + float(PLANT_LOCK_WAIT)
    try:
        for statement in RECORD_LOCKS:
            # One limit for the three locks together: each waits only for what is left of it.
            left = int((until - time.monotonic()) * 1000)
            if left < 1:
                raise psycopg2.errors.LockNotAvailable('the plant locks took longer than the limit')
            cur.execute("SELECT set_config('lock_timeout',%s,true)", (f'{left}ms',))
            cur.execute(statement)
    except psycopg2.errors.LockNotAvailable:
        raise HTTPException(409, {'error_code': 'SUPPLIER_LOT_PLANT_BUSY',
            'message': 'A delivery or found entry is being recorded right now, so FL could not check the supplier lot number. Nothing was recorded. Tap Record again in a moment.',
            'message_es': 'En este momento se está registrando una entrega o un hallazgo, así que FL no pudo revisar el número de lote del proveedor. No se registró nada. Toca Registrar otra vez en un momento.'})
    cur.execute("SELECT set_config('lock_timeout',%s,true)", (was,))      # row locks later wait as they always did
    return True


def lock_number_writes(cur):
    """For a route that puts a supplier lot number on a lot, or a lot into another product.
    Call it before any row lock. Without marker 132 it does nothing: the route is as before."""
    if supplier_lot_live(cur):
        cur.execute(NUMBER_WRITES_LOCK)


def verify_supplier_lot(cur, lot, evidence, allowed):
    """The number on the bag proves the lot only on a shipment, only for a lot that is one
    supplier lot, and only while no other lot of the product carries that number."""
    label = f"{lot['product_name']} lot {lot['lot_code']}"
    if not allowed:
        fail('SUPPLIER_LOT_CONFIRMATION_SHIP_ONLY',
             'The supplier lot number confirms a lot only on a shipment. Type or scan the lot code from the label.',
             'El número de lote del proveedor confirma un lote solo en un envío. Escribe o escanea el código de la etiqueta.')
    if not supplier_lot_live(cur):
        raise HTTPException(503, {'error_code': 'SUPPLIER_LOT_CONFIRMATION_UNAVAILABLE',
            'message': 'Confirming by the supplier lot number is not switched on yet (migration 132); nothing was recorded. Confirm with the lot code shown on the screen.',
            'message_es': 'Confirmar con el número de lote del proveedor aún no está activado (migración 132); no se registró nada. Confirma con el código de lote que aparece en la pantalla.'})
    typed = evidence['value'].strip().casefold()
    number = supplier_codes.for_pick_list(cur, [lot['id']]).get(lot['id'])
    if not number or number['kind'] != 'supplier' or supplier_codes.not_a_number(number['code']):
        fail('SUPPLIER_LOT_CONFIRMATION_NOT_ALLOWED',
             f'{label} cannot be confirmed by a supplier lot number: FL has no single supplier lot number for it. Confirm with the lot code shown on the screen.',
             f'El lote {lot["lot_code"]} de {lot["product_name"]} no se puede confirmar con un número de lote del proveedor: FL no tiene un solo número de proveedor para ese lote. Confirma con el código de lote que aparece en la pantalla.')
    # What the person typed is compared strictly (trimmed, case ignored): 4471-B does not confirm 4471B.
    # Only the question "is this number on another lot?" folds (`supplier_codes.forms`).
    if supplier_codes.not_a_number(evidence['value']) or typed != number['code'].strip().casefold():
        fail('LOT_CONFIRMATION_MISMATCH',
             f'The supplier lot number does not match {label}. Check the bag and type the number again, or confirm with the lot code shown on the screen.',
             f'El número de lote del proveedor no coincide con el lote {lot["lot_code"]} de {lot["product_name"]}. Revisa la bolsa y escribe el número otra vez, o confirma con el código de lote que aparece en la pantalla.')
    if supplier_codes.lots_carrying(cur, lot['product_id'], number['code']) != 1:
        fail('SUPPLIER_LOT_ON_SEVERAL_LOTS',
             f'Supplier lot number {number["code"]} is on more than one lot of {lot["product_name"]}. Confirm with the lot code shown on the screen instead.',
             f'El número de lote del proveedor {number["code"]} está en más de un lote de {lot["product_name"]}. Confirma con el código de lote que aparece en la pantalla.')
    without = supplier_codes.unidentified_lots(cur, lot['product_id'], except_lot=lot['id'])
    if without:
        # Cautious choice pending the owner's answer; switched in supplier_codes.BLOCK_ON_UNIDENTIFIED.
        en, es = supplier_codes.unidentified_words(cur, without)
        one = len(without) == 1
        fail('SUPPLIER_LOT_OTHER_LOT_UNIDENTIFIED',
             (f'Another lot of {lot["product_name"]} has' if one else f'Other lots of {lot["product_name"]} have')
             + f' no supplier lot number on file yet ({en}), so this number cannot prove which lot this is. Confirm with the lot code shown on the screen.',
             (f'Otro lote de {lot["product_name"]} todavía no tiene' if one else f'Otros lotes de {lot["product_name"]} todavía no tienen')
             + f' número de lote del proveedor registrado ({es}), así que este número no puede probar cuál lote es. Confirma con el código de lote que aparece en la pantalla.')
    return dict(evidence, matched_supplier_lot=number['code'])


def fail(code, message, message_es=None):
    detail = {'error_code': code, 'message': message}
    if message_es:
        detail['message_es'] = message_es
    raise HTTPException(422, detail)


def verify(api, cur, lot, evidence, *, supplier_lot=False):
    if evidence['method'] == 'supplier_lot':
        return verify_supplier_lot(cur, lot, evidence, supplier_lot)
    value = evidence['value'].strip().upper()
    code = lot['lot_code'].upper()
    method = evidence['method']
    label = f"{lot['product_name']} lot {lot['lot_code']}"
    if method == 'last4':
        if len(value) != 4 or value != code[-4:]:
            fail('LOT_CONFIRMATION_MISMATCH', f'Type the last four characters for {label}.',
                 f'Escriba los últimos cuatro caracteres del lote {lot["lot_code"]} de {lot["product_name"]}.')
        cur.execute(f'''SELECT l.id FROM lots l
            LEFT JOIN {api.POSTED_LINES} tl ON tl.lot_id=l.id
            WHERE l.product_id=%s AND l.status IS DISTINCT FROM 'merged'
              AND right(upper(l.lot_code),4)=%s
            GROUP BY l.id HAVING COALESCE(sum(tl.quantity_lb),0)>0''',
            (lot['product_id'], value))
        if len(cur.fetchall()) > 1:
            fail('AMBIGUOUS_SUFFIX', f'The suffix matches multiple active lots of {lot["product_name"]}; type the full code or scan.',
                 f'Esos cuatro caracteres coinciden con varios lotes de {lot["product_name"]}. Escriba el código completo de la etiqueta o escanéelo.')
    elif method in ('full_code', 'scan', 'pallet'):
        if value != code:
            fail('LOT_CONFIRMATION_MISMATCH', f'The code does not match {label}. Check the label and scan or type the full code again.',
                 f'El código no coincide con el lote {lot["lot_code"]} de {lot["product_name"]}. Revisa la etiqueta y vuelve a escanear o escribir el código completo.')
    elif method == 'selected':
        # The list sends the code it showed; a lot renamed since then must be chosen again.
        if value != code:
            fail('LOT_CONFIRMATION_MISMATCH', f'The lot you tapped is no longer {label}; choose it again from the list.',
                 f'El lote que tocaste ya no es {lot["lot_code"]} de {lot["product_name"]}; elígelo de nuevo en la lista.')
    if method == 'pallet':
        cur.execute('''SELECT id,to_location,lot_code,
                moved_at <= clock_timestamp() AND moved_at >= clock_timestamp()-interval '24 hours' AS recent
            FROM lot_moves WHERE lot_id=%s ORDER BY moved_at DESC,id DESC LIMIT 1''', (lot['id'],))
        move = cur.fetchone()
        if not move or move['to_location'] != 'production' or not move['recent'] or move['lot_code'] != lot['lot_code']:
            fail('PALLET_MOVE_REQUIRED', f'FL has no confirmed move of {label} to production in the last 24 hours. Check the pallet and confirm the label code.',
                 message_es=f'FL no tiene un traslado confirmado de {label} a producción en las últimas 24 horas. Revisa la tarima y confirma el código de la etiqueta.')
        return dict(evidence, move_id=move['id'])
    return dict(evidence)


def validate_plan(api, cur, plan, states, confirmations, *, commit=False, allow_different_lot=False,
                  different_lot_product_ids=None, supplier_lot=False):
    """Return annotated plan/blockers; prepare never pre-confirms a suggestion."""
    selected = {item['lot_id'] for item in plan}
    evidence = {}
    for entry in confirmations or []:
        if entry['lot_id'] in evidence:
            fail('DUPLICATE_LOT_CONFIRMATION', 'A lot was confirmed twice. Keep one confirmation for each lot.',
                 message_es='Un lote se confirmó dos veces. Deja una sola confirmación por lote.')
        if entry['lot_id'] not in selected:
            fail('UNUSED_LOT_CONFIRMATION', 'A confirmed lot is missing from this draft. Check the labels against the current lot list.',
                 message_es='Un lote confirmado no está en este borrador. Compara las etiquetas con la lista actual de lotes.')
        evidence[entry['lot_id']] = entry
    lots = {lot['id']: lot for lot in states}
    result, blockers = [], []
    offer = {}

    def on_offer():
        # 132: the lots of this shipment the number on the bag can confirm. Asked only for an unconfirmed lot.
        if 'ids' not in offer:
            offer['ids'] = (set(supplier_codes.confirmable(cur, [l['product_id'] for l in states]))
                            if supplier_lot and supplier_lot_live(cur) else set())
        return offer['ids']
    for item in plan:
        lot = lots[item['lot_id']]
        entry = evidence.get(lot['id'])
        exception = None
        if entry and entry['method'] == 'different_lot':
            if not allow_different_lot or (different_lot_product_ids is not None
                                           and lot['product_id'] not in different_lot_product_ids):
                fail('PHYSICAL_LOT_KOSHER_REVIEW_REQUIRED',
                     'This physical lot needs review before it can be used for this product. / Este lote físico necesita revisión antes de usarse para este producto.')
            exception = {'physical_tag': entry['value'].strip(), 'suggested_lot_id': lot['id'],
                         'suggested_lot_code': lot['lot_code'], 'kind': 'SHIFT_DISCREPANCY'}
        confirmed = verify(api, cur, lot, entry, supplier_lot=supplier_lot) if entry and not exception else None
        row = dict(item, product_name=lot['product_name'], lot_code=lot['lot_code'], confirmed=confirmed is not None,
                   suggested_lot={'lot_id': lot['id'], 'lot_code': lot['lot_code'], 'confirmed': False})
        row.pop('lot_exception', None)
        if exception:
            row.pop('confirmation', None)
            row['lot_exception'] = exception
        elif confirmed:
            row['confirmation'] = confirmed
        else:
            row.pop('confirmation', None)
            by_number = lot['id'] in on_offer()
            blockers.append({'code': 'LOT_NOT_CONFIRMED',
                'message': f'Confirm {lot["product_name"]} lot {lot["lot_code"]}: type last four characters, full code, or record a pallet move'
                           + (', or type the supplier lot number from the bag.' if by_number else '.'),
                'message_es': f'Confirma el lote {lot["lot_code"]} de {lot["product_name"]}: escribe los últimos cuatro caracteres, el código completo, o registra un traslado de tarima'
                              + (', o escribe el número de lote del proveedor de la bolsa.' if by_number else '.')})
        result.append(row)
    if commit and blockers:
        fail('LOT_NOT_CONFIRMED', blockers[0]['message'], blockers[0].get('message_es'))
    return result, blockers


def merge_confirmations(payload, additions):
    """Late evidence can fill/replace evidence only; quantity/identity is frozen."""
    entries = {e['lot_id']: e for e in payload.get('lot_confirmations') or []}
    seen = set()
    for entry in additions:
        if entry['lot_id'] in seen:
            fail('DUPLICATE_LOT_CONFIRMATION', 'A lot was confirmed twice. Keep one confirmation for each lot.',
                 message_es='Un lote se confirmó dos veces. Deja una sola confirmación por lote.')
        seen.add(entry['lot_id'])
        entries[entry['lot_id']] = entry
    return dict(payload, lot_confirmations=list(entries.values()))


def record_confirmations(cur, transaction_id, plan, actor_id):
    for item in plan:
        if item.get('lot_exception'):
            continue  # An explicitly unknown physical lot is never a normal confirmation.
        evidence = item['confirmation']
        if evidence['method'] == 'supplier_lot':
            # 132: what the person typed, and the supplier lot number on file it matched.
            cur.execute('''INSERT INTO transaction_lot_confirmations
                (transaction_id,lot_id,method,value,actor_id,matched_supplier_lot)
                VALUES (%s,%s,%s,%s,%s,%s)''',
                (transaction_id,item['lot_id'],evidence['method'],evidence['value'],actor_id,evidence['matched_supplier_lot']))
            continue
        cur.execute('''INSERT INTO transaction_lot_confirmations
            (transaction_id,lot_id,method,value,actor_id,move_id)
            VALUES (%s,%s,%s,%s,%s,%s)''',
            (transaction_id,item['lot_id'],evidence['method'],evidence['value'],actor_id,evidence.get('move_id')))


def confirmation_group(api, cur, plan):
    """One additive, renderer-neutral card; FIFO suggestions never imply evidence."""
    grouped = {}
    for item in plan:
        ingredient = grouped.setdefault(item['product_id'], {
            'product_id': item['product_id'], 'product_name': item['product_name'],
            'needed_lb': 0.0, 'suggested_lots': [], 'candidates': [],
            'different_lot': {'method': 'different_lot', 'label_en': 'Different lot', 'label_es': 'Otro lote'}})
        ingredient['needed_lb'] += float(item['quantity_lb'])
        ingredient['suggested_lots'].append({key: item[key] for key in
            ('lot_id', 'lot_code', 'quantity_lb', 'confirmed')})
    for ingredient in grouped.values():
        ingredient['needed_lb'] = round(ingredient['needed_lb'], 2)
        cur.execute(f'''SELECT l.id AS lot_id,l.lot_code,COALESCE(sum(tl.quantity_lb),0) AS available_lb
            FROM lots l LEFT JOIN {api.POSTED_LINES} tl ON tl.lot_id=l.id
            WHERE l.product_id=%s AND l.status IS DISTINCT FROM 'merged'
            GROUP BY l.id HAVING COALESCE(sum(tl.quantity_lb),0)>0
            ORDER BY COALESCE(l.received_at,l.created_at),l.id''', (ingredient['product_id'],))
        ingredient['candidates'] = [dict(row) for row in cur.fetchall()]
    return {'kind': 'lot_confirmation',
            'instruction_en': 'Type the last 4 characters from the tag on each bag you used.',
            'instruction_es': 'Escriba los últimos 4 caracteres de la etiqueta de cada bolsa que usó.',
            'ingredients': list(grouped.values())}


def materialize_exception_inputs(api, cur, plan, ticket_id):
    """Debit a separate unresolved trace lot, never the unverified FIFO suggestion.

    The worker explicitly declared a different physical lot. Its identity is not
    invented or represented as confirmed. The actual tag and reviewed suggestion
    remain attached to the ledger input and an ordinary follow-up exception.
    This happens only in the caller's posting transaction, so failures undo it.
    """
    result = []
    for index, item in enumerate(plan):
        if not item.get('lot_exception'):
            result.append(item)
            continue
        detail = dict(item['lot_exception'])
        code = f'UNVERIFIED-{ticket_id}-P{item["product_id"]}-{index + 1}'
        lot_id, _, _ = api.find_or_create_lot(cur, item['product_id'], code, 'unverified_make_input',
            entry_source_notes=f'Physical tag: {detail["physical_tag"]}; suggested lot {detail["suggested_lot_code"]} was NOT used.',
            entry_source_notes_es=f'Etiqueta física: {detail["physical_tag"]}; NO se usó el lote sugerido {detail["suggested_lot_code"]}.')
        detail.update(lot_id=lot_id, lot_code=code)
        result.append(dict(item, lot_id=lot_id, lot_code=code, confirmed=False, lot_exception=detail))
    return result


def record_lot_exceptions(cur, transaction_id, plan, *, ticket_id, receipt_number, actor_id):
    """Use the existing discrepancy queue, with raw physical evidence retained."""
    from psycopg2.extras import Json
    import exceptions_enforcement as exceptions
    rows = []
    for item in plan:
        if not item.get('lot_exception'):
            continue
        detail = dict(item['lot_exception'], action='make', quantity_lb=float(item['quantity_lb']),
                      entered_by_actor_id=actor_id, follow_up='Identify the physical ingredient lot; do not assume the suggested FIFO lot.')
        cur.execute('''INSERT INTO exceptions(kind,severity,product_id,lot_id,transaction_id,receipt_number,
                ticket_id,detail,owner_actor_id)
            VALUES ('SHIFT_DISCREPANCY','warn',%s,%s,%s,%s,%s,%s,%s) RETURNING id''',
            (item['product_id'],item['lot_id'],transaction_id,receipt_number,ticket_id,Json(detail),
             exceptions.floor_owner_id(cur)))
        rows.append(dict(detail, product_id=item['product_id'], product_name=item['product_name'],
                         exception_id=cur.fetchone()['id']))
    return rows


def validate_move(api, cur, payload, lock):
    import ticket_actions as actions
    occurred_at, source = api.validate_inventory_occurred_at(datetime.fromisoformat(payload['occurred_at']), payload['backfill'])
    current = actions.lot(api, cur, payload['lot_id'], lock=lock)
    actions.product(api, cur, current['product_id'], lock)
    if payload['method'] == 'pallet':
        fail('LOT_CONFIRMATION_MISMATCH', 'This move needs the lot code. Scan it or type it from the pallet label.',
             message_es='Este traslado necesita el código del lote. Escanéalo o escríbelo tal como aparece en la etiqueta de la tarima.')
    evidence = verify(api, cur, current, {'lot_id': current['id'], 'method': payload['method'], 'value': payload['value']})
    spec = {'lot_id': current['id'], 'lot_code': current['lot_code'], 'to_location': payload['to_location']}
    if payload.get('specification', spec) != spec:
        fail('LOT_IDENTITY_CHANGED', 'The lot changed; record its current label in a fresh move draft.')
    draft = dict(spec, product_name=current['product_name'], confirmed=True, confirmation=evidence)
    return draft, spec, None, {}, occurred_at, source, spec, None


def post_move(api, cur, payload, request, ticket_id, receipt_number):
    actor = api.request_actor(request)
    cur.execute('''INSERT INTO lot_moves(lot_id,lot_code,to_location,moved_at,actor_id,ticket_id,method,value)
        SELECT id,lot_code,%s,%s,%s,%s,%s,%s FROM lots WHERE id=%s RETURNING id,lot_id,lot_code''',
        (payload['to_location'],payload['occurred_at'],actor['id'] if actor else None,ticket_id,
         payload['method'],payload['value'],payload['lot_id']))
    return _move_response(cur)


def _move_response(cur):
    row = dict(cur.fetchone())
    row['move_id'] = row.pop('id')
    return dict(row, success=True, confirmed=True)


class Substitution(BaseModel):
    ingredient_product_id: conint(strict=True, gt=0)
    substitute_product_id: conint(strict=True, gt=0)
    lot_id: conint(strict=True, gt=0)
    reason_code: constr(strict=True, strip_whitespace=True, min_length=1, max_length=80)
    note: constr(strict=True, strip_whitespace=True, max_length=2000) | None = None

    class Config:
        extra = 'forbid'


def prepare_substitutions(api, cur, payload, draft, overrides, lock):
    """Replace formula requirements explicitly, retaining original recipe evidence."""
    import ticket_actions as actions
    excluded = payload.get('excluded_ingredients') or []
    if len(set(excluded)) != len(excluded):
        fail('DUPLICATE_EXCLUSION', 'An ingredient was removed twice. List it only once.',
             message_es='Se quitó el mismo ingrediente dos veces. Inclúyelo una sola vez.')
    if excluded and not (payload.get('reason_code') or '').strip():
        fail('SUBSTITUTION_REASON_REQUIRED', 'A removed ingredient has no reason. Choose why you left it out.',
             message_es='Falta el motivo de un ingrediente que quitaste. Elige por qué no lo usaste.')
    originals = {i['ingredient_id']: dict(i) for i in draft['ingredients']}
    all_ids = set(originals) | {i['ingredient_id'] for i in draft.get('excluded_ingredients', [])}
    if set(excluded) - all_ids:
        fail('INVALID_EXCLUSION', 'The ingredient you removed is outside this recipe. Check the batch and the ingredient list.',
             message_es='El ingrediente que quitaste no figura en la receta. Revisa la tanda y la lista de ingredientes.')
    changes, seen = [], set()
    for sub in payload.get('substitutions') or []:
        original, replacement = sub['ingredient_product_id'], sub['substitute_product_id']
        if not (sub.get('reason_code') or '').strip():
            fail('SUBSTITUTION_REASON_REQUIRED', 'A substitution has no reason. Choose a reason for each swap.',
                 message_es='Falta el motivo de una sustitución. Elige un motivo para cada cambio.')
        if original in seen or original not in originals or original == replacement or replacement == payload['product_id'] or replacement in (all_ids - set(originals)):
            fail('INVALID_SUBSTITUTION', 'Substitute each included formula ingredient once with a different product.')
        if original in overrides:
            fail('INVALID_SUBSTITUTION', 'Use the substitution lot instead of also overriding the original ingredient.')
        seen.add(original)
        product = actions.product(api, cur, replacement, lock)
        if product.get('is_service') or product['type'] not in ('ingredient', 'batch'):
            fail('INVALID_SUBSTITUTION', 'This replacement is unavailable. Choose an active ingredient or batch from the list.',
                 message_es='Este sustituto no está disponible. Elige un ingrediente o una tanda activa de la lista.')
        current = actions.lot(api, cur, sub['lot_id'], replacement, lock)
        if replacement in overrides and overrides[replacement] != sub['lot_id']:
            fail('INVALID_SUBSTITUTION', 'Select the same lot for repeated uses of a substitute ingredient.')
        overrides[replacement] = sub['lot_id']
        changes.append(dict(sub, ingredient_name=originals[original]['ingredient_name'],
                            substitute_name=product['name'], lot_code=current['lot_code']))
    by_id = {s['ingredient_product_id']: s for s in changes}
    draft['original_ingredients'] = list(originals.values())
    for ingredient in draft['ingredients']:
        sub = by_id.get(ingredient['ingredient_id'])
        if sub:
            ingredient.update(ingredient_id=sub['substitute_product_id'], ingredient_name=sub['substitute_name'],
                              substituted_for=sub['ingredient_product_id'], override_lot=sub['lot_code'])
            # Original-stock availability is not evidence about the substitute.
            available = float(api.lot_on_hand(cur, sub['lot_id']))
            ingredient.update(available_lb=available, sufficient=available >= ingredient['needed_lb'],
                              lots=[{'lot_code': sub['lot_code'], 'available_lb': available}], lot_count=1)
    draft['all_ingredients_available'] = all(i['sufficient'] for i in draft['ingredients'])
    draft['substitutions'] = changes
    draft['exclusion_reason_code'] = payload.get('reason_code') if excluded else None
    return changes


def substituted_formula(formula, substitutions):
    """Same one-for-one pounds as the validated draft, no recipe/master edits."""
    by_id = {s['ingredient_product_id']: s['substitute_product_id'] for s in substitutions}
    combined = {}
    for row in formula:
        row = dict(row)
        row['ingredient_product_id'] = by_id.get(row['ingredient_product_id'], row['ingredient_product_id'])
        key = (row['ingredient_product_id'], bool(row.get('exclude_from_inventory')))
        if key in combined:
            combined[key]['quantity_lb'] += row['quantity_lb']
        else:
            combined[key] = row
    return list(combined.values())


def record_substitutions(cur, transaction_id, payload, actor_id):
    rows = list(payload.get('substitutions') or []) + [
        {'ingredient_product_id': pid, 'substitute_product_id': None, 'lot_id': None,
         'reason_code': payload['reason_code'], 'note': payload.get('note')}
        for pid in payload.get('excluded_ingredients') or []]
    for row in rows:
        cur.execute('''INSERT INTO transaction_substitutions
            (transaction_id,ingredient_product_id,substitute_product_id,lot_id,reason_code,note,actor_id)
            VALUES (%s,%s,%s,%s,%s,%s,%s)''',
            (transaction_id,row['ingredient_product_id'],row['substitute_product_id'],row['lot_id'],
             row['reason_code'],row.get('note'),actor_id))


# R8 counts seven weekdays AFTER the local entry date; holidays are not skipped.
# A3b hook: the same clock serves shortages (2 days) — one helper, one rule.
def identification_deadline(entered_at):
    from exceptions_enforcement import business_deadline, BUSINESS_DAYS
    return business_deadline(entered_at, BUSINESS_DAYS['UNIDENTIFIED_LOT'])


def unidentified(payload):
    def missing(value):
        return (value or '').strip().upper() in ('', 'N/A', 'NA', 'UNKNOWN')
    entries = payload.get('supplier_lot_entries') or []
    if entries:
        return any(missing(e.get('supplier_lot_code')) for e in entries)
    return missing(payload.get('supplier_lot_code'))


def followed_up(payload):
    """Whether a lot without a supplier code opens the 7-working-day task. Not when the worker said
    there is no supplier lot number (Michael, B09, option A, 2026-12-11): the lot stays marked
    unidentified for tracing, and nobody is chased. Tasks already open stay open."""
    return payload.get('no_supplier_lot') is not True


def supplier_lot_identity_applies(cur, product_id):
    """Supplier-lot identity is only meaningful for purchased ingredients.

    The catalog has no supplier-sourced flag. Internal formula outputs, service
    items and ingredients used exclusively as inventory-excluded inputs (water)
    do not have supplier-traced lots. A new purchased ingredient needs no prior
    receipt or formula usage to qualify.
    """
    cur.execute('''SELECT p.type='ingredient' AND NOT p.is_service
        AND NOT COALESCE(p.has_bom, false)
        AND NOT EXISTS (SELECT 1 FROM batch_formulas f WHERE f.product_id=p.id)
        AND NOT (
            EXISTS (SELECT 1 FROM batch_formulas f WHERE f.ingredient_product_id=p.id
                    AND f.exclude_from_inventory IS TRUE)
            AND NOT EXISTS (SELECT 1 FROM batch_formulas f WHERE f.ingredient_product_id=p.id
                            AND f.exclude_from_inventory IS NOT TRUE)
        ) AS applies FROM products p WHERE p.id=%s''', (product_id,))
    row = cur.fetchone()
    return bool(row and row['applies'])


def require_receive_supplier_lot(cur, payload, product_id):
    """Purchased ingredient receipts need a label code or an explicit exception."""
    if (supplier_lot_identity_applies(cur, product_id) and unidentified(payload)
            and payload.get('no_supplier_lot') is not True):
        fail('SUPPLIER_LOT_REQUIRED',
             'Enter the supplier lot code from the label, or select "No supplier lot number found" if there is none.',
             'Ingresa el lote del proveedor que aparece en la etiqueta, o selecciona "No se encontró número de lote del proveedor" si no hay ninguno.')


def identity_draft(api, cur, payload, draft):
    if not supplier_lot_identity_applies(cur, draft['product_id']):
        return
    status = 'unidentified' if unidentified(payload) else 'identified'
    due = None
    lid = draft.get('existing_lot_id') or draft.get('output_lot_id')
    if lid:
        cur.execute('SELECT identity_status,identify_by,supplier_lot_code FROM lots WHERE id=%s', (lid,))
        prior = cur.fetchone()
        if prior['identity_status'] == 'unidentified':
            # A list, also one with a blank number, would pool the lot and end its correction.
            if status == 'identified' or payload.get('supplier_lot_entries'):
                fail('LOT_IDENTITY_REQUIRES_CORRECTION', 'Identify this lot through a supplier-lot correction with a reason, not another receipt.')
            due = prior['identify_by']
        elif prior['identity_status'] == 'identified' and status == 'unidentified':
            fail('LOT_IDENTITY_MISMATCH', 'An unidentified delivery needs its own lot; this lot is already identified.')
        elif (prior['identity_status'] == 'identified' and prior['supplier_lot_code'] != payload.get('supplier_lot_code')
              and not payload.get('supplier_lot_entries') and not supplier_codes.has_list(cur, lid)):
            # A list on either side is no mismatch: the lot lists every number (supplier_codes.join).
            fail('LOT_IDENTITY_MISMATCH', 'This delivery has a different supplier lot code; use a new lot.')
    if status == 'unidentified' and due is None and followed_up(payload):
        cur.execute('SELECT clock_timestamp() AS entered_at')
        due = identification_deadline(cur.fetchone()['entered_at']).date()
    draft.update(identity_status=status, identify_by=due,
                 identity_notice=(f'UNIDENTIFIED — resolve by {due}' if due
                                  else 'No supplier lot number found. Accepted: no task is opened.' if status == 'unidentified' else None))


def record_identity(cur, payload, response, ticket_id, receipt_number):
    """Mark the lot; one open clock per unidentified lot that is followed up, anchored to ledger entry time."""
    from psycopg2.extras import Json
    cur.execute('SELECT id,product_id,identity_status,identify_by FROM lots WHERE id=%s FOR UPDATE', (response['lot_id'],))
    lot = cur.fetchone()
    if not supplier_lot_identity_applies(cur, lot['product_id']):
        return
    status = 'unidentified' if unidentified(payload) else 'identified'
    cur.execute('SELECT created_at FROM transactions WHERE id=%s', (response['transaction_id'],))
    entered = cur.fetchone()['created_at']
    due = identification_deadline(entered) if status == 'unidentified' and followed_up(payload) else None
    if lot['identity_status'] is None:
        cur.execute('UPDATE lots SET identity_status=%s,identify_by=%s,supplier_lot_code=COALESCE(%s,supplier_lot_code) WHERE id=%s',
                    (status,due.date() if due else None,
                     None if supplier_codes.has_list(cur, lot['id']) else payload.get('supplier_lot_code'),lot['id']))
    else:
        status = lot['identity_status']
    exception = None
    if status == 'unidentified':
        cur.execute("SELECT id,due_at FROM exceptions WHERE kind='UNIDENTIFIED_LOT' AND lot_id=%s AND status IN ('open','escalated') ORDER BY id LIMIT 1", (lot['id'],))
        exception = cur.fetchone()
        if exception is None and followed_up(payload):
            cur.execute("""SELECT id FROM actors WHERE role='floor' AND active
                ORDER BY CASE WHEN lower(name)='arturo' THEN 0 ELSE 1 END,id LIMIT 1""")
            owner = cur.fetchone()
            cur.execute('''INSERT INTO exceptions(kind,severity,product_id,lot_id,transaction_id,receipt_number,
                    ticket_id,detail,owner_actor_id,opened_at,due_at)
                VALUES ('UNIDENTIFIED_LOT','warn',%s,%s,%s,%s,%s,%s,%s,%s,%s) RETURNING id,due_at''',
                (lot['product_id'],lot['id'],response['transaction_id'],receipt_number,ticket_id,
                 Json({'supplier_lot_code':payload.get('supplier_lot_code'), 'clock':'7 business days; Mon–Fri; entry date excluded; 23:59 America/New_York'}),
                 owner['id'] if owner else None,entered,due))
            exception = cur.fetchone()
        due = exception['due_at'] if exception else None
    from zoneinfo import ZoneInfo
    response.update(identity_status=status,identify_by=due.astimezone(ZoneInfo('America/New_York')).date() if due else None,
                    identification_due_at=due,exception_id=exception['id'] if exception else None)


def real_supplier(cur, supplier_id, *, lock=False):
    from resolution import SENTINEL_SUPPLIERS
    if supplier_id is None:
        fail('SUPPLIER_REQUIRED', 'FL needs an active supplier. Search the supplier list and choose who delivered the product.',
             message_es='FL necesita un proveedor activo. Busca en la lista y elige quién entregó el producto.')
    supplier_joins.query(cur, '''SELECT id,name,active,short_code,
        btrim(supplier_name_norm(name)) = ANY(%s::text[]) AS pseudo
        FROM suppliers WHERE id=%s AND id=fl_supplier_id(id)''' + (' FOR SHARE' if lock else ''),
        (list(SENTINEL_SUPPLIERS),supplier_id))
    supplier = cur.fetchone()
    if not supplier or supplier['active'] is False or supplier['pseudo']:
        fail('SUPPLIER_REQUIRED', 'FL needs an active supplier. Choose who delivered the product. If nobody delivered it, record it as found stock.',
             message_es='FL necesita un proveedor activo. Elige quién entregó el producto. Si nadie lo entregó, regístralo como inventario encontrado.')
    # Nullable until the separate post-cleanup 066 backfill. The receive core
    # uses the resolved name's existing label convention when this is NULL;
    # provenance always comes from the selected ID, even for colliding labels.
    return supplier


def supplier_receipt(cur, response):
    cur.execute('''SELECT t.supplier_id,s.name AS supplier_name,t.bol_reference,
            (SELECT l.supplier_lot_code FROM transaction_lines tl JOIN lots l ON l.id=tl.lot_id
             WHERE tl.transaction_id=t.id AND tl.quantity_lb>0 ORDER BY tl.id LIMIT 1) AS supplier_lot_code
        FROM transactions t JOIN suppliers s ON s.id=t.supplier_id WHERE t.id=%s''', (response['transaction_id'],))
    response.update(dict(cur.fetchone()))


def described(row):
    """A stored confirmation as receipts and the shift summary read it. Only a confirmation by the
    supplier lot number gains anything: the words for it, with what was typed and what is on file."""
    if row.get('method') == 'supplier_lot' and row.get('matched_supplier_lot'):
        row['confirmed_by'] = f'Confirmed by supplier lot number {row["value"]} (on file: {row["matched_supplier_lot"]})'
        row['confirmed_by_es'] = f'Confirmado con el número de lote del proveedor {row["value"]} (registrado: {row["matched_supplier_lot"]})'
    elif 'matched_supplier_lot' in row:
        del row['matched_supplier_lot']          # other methods read exactly as before
    return row


def receipt_evidence(cur, transactions, lots):
    """Read identities from FK columns, never from a lot label prefix."""
    for transaction in transactions:
        cur.execute('''SELECT t.supplier_id,s.name AS supplier_name,t.bol_reference FROM transactions t
            LEFT JOIN suppliers s ON s.id=t.supplier_id WHERE t.id=%s''', (transaction['id'],))
        transaction.update(dict(cur.fetchone()))
        # 132's column is read through to_jsonb, so the same statement runs on a database without it (NULL there).
        cur.execute('''SELECT lot_id,method,value,actor_id,move_id,created_at,to_jsonb(c)->>'matched_supplier_lot' AS matched_supplier_lot
                       FROM transaction_lot_confirmations c WHERE transaction_id=%s ORDER BY lot_id''', (transaction['id'],))
        transaction['lot_confirmations'] = [described(dict(row)) for row in cur.fetchall()]
        cur.execute('SELECT ingredient_product_id,substitute_product_id,lot_id,reason_code,note,actor_id FROM transaction_substitutions WHERE transaction_id=%s ORDER BY ingredient_product_id', (transaction['id'],))
        transaction['substitutions'] = [dict(row) for row in cur.fetchall()]
    for lot in lots:
        cur.execute('''SELECT l.supplier_id,s.name AS supplier_name,l.supplier_lot_code,l.identity_status,l.identify_by
            FROM lots l LEFT JOIN suppliers s ON s.id=l.supplier_id WHERE l.id=%s''', (lot['id'],))
        lot.update(dict(cur.fetchone()))
