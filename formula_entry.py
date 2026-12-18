"""Formula-driven make entry, Phase A (docs/production/formula-driven-entry.md).

The worker enters pans; FL proposes each ingredient's bags with the existing
oldest-first-then-next plan (ticket_actions.choose_inputs). The worker may edit
pounds per bag, split across bags, or record an ingredient as not used with a
fixed reason. The master recipe is never changed and nothing posts before the
ticket commit. No schema change: review facts travel on the ticket receipt.
Only requests with `formula_entry: true` (the Make screen) use this module.
"""
from fastapi import HTTPException

import lot_confirmation as a5
import coconut_choice
import kosher_oats
import supplier_codes
import ingredient_staging

# Blubber, 2026-11-01 (spec D3). The note is required only for 'other'.
REASONS = (
    ('out_of_stock', 'Out of stock', 'Sin existencias', False),
    ('not_used', 'Not used', 'No se usó', False),
    ('substituted', 'Substituted', 'Sustituido', False),
    ('quality_problem', 'Quality problem', 'Problema de calidad', False),
    ('owner_instruction', 'Owner instruction', 'Instrucción del dueño', False),
    ('other', 'Other', 'Otro', True),
)
CODES = tuple(r[0] for r in REASONS)
# Spec D5: per ingredient only; exactly 10% is not a warning.
TOLERANCE = 0.10
WARNING_CODE = 'INGREDIENT_OFF_RECIPE'
CHANGED_CODE = 'INGREDIENT_CHANGED'
# Make-entry simplification (PR-1): a lot tapped in the screen's list is stored as
# transaction_lot_confirmations.method='selected', which migration 090 allows.
SELECTION_MARKER = '090_make_lot_selection'
ALREADY_RECORDED = 'MAKE_ALREADY_RECORDED'
# Weighed batch output (Make screen): acknowledged above 5% off pans x pan lb.
OUTPUT_WARNING_CODE = 'WEIGHED_OUTPUT_OFF_STANDARD'
OUTPUT_WARN_PCT = 5.0


def reasons():
    return [{'code': c, 'label_en': en, 'label_es': es, 'note_required': n} for c, en, es, n in REASONS]


def check_selections(cur, payload, actor):
    """A tapped lot ('selected') is evidence only from the Make screen and only for a
    named person; the commit records that person on transaction_lot_confirmations."""
    if not any(c.get('method') == 'selected' for c in payload.get('lot_confirmations') or []):
        return
    if not payload.get('formula_entry'):
        a5.fail('LOT_SELECTION_MAKE_SCREEN_ONLY', 'Choosing a lot from the list is only for the Make screen; type or scan the code.',
                'Elegir el lote de la lista es solo para la pantalla Producir; escribe o escanea el código.')
    if actor.get('id') is None:
        raise HTTPException(403, {'error_code': 'ACTOR_REQUIRED',
            'message': 'Sign in as yourself to choose lots: FL records who chose each lot.',
            'message_es': 'Inicia sesión con tu propia cuenta para elegir lotes: FL registra quién eligió cada lote.'})
    cur.execute('SELECT 1 FROM migration_markers WHERE name=%s', (SELECTION_MARKER,))
    if not cur.fetchone():
        raise HTTPException(503, {'error_code': 'LOT_SELECTION_UNAVAILABLE',
            'message': 'Lot selection is not switched on yet (migration 090); nothing was recorded. Tell the office.',
            'message_es': 'La selección de lotes aún no está activada (migración 090); no se registró nada. Avisa a la oficina.'})


def attempt_recorded(cur, attempt_id, *, exclude_ticket_id=None):
    """The make already recorded (or held for the owner) under this screen attempt.

    The Make screen sends one entry_attempt_id per form; a retry after a lost answer
    or an expired draft carries the same id, so FL can refuse a second post."""
    if not attempt_id:
        return None
    cur.execute("""SELECT id,receipt_number,status,expires_at FROM write_tickets
        WHERE action='make' AND status IN ('committed','awaiting_approval')
          AND payload->>'entry_attempt_id'=%s AND id IS DISTINCT FROM %s
        ORDER BY id LIMIT 1""", (attempt_id, exclude_ticket_id))
    row = cur.fetchone()
    if not row:
        return None
    prior = dict(row)
    expires_at = prior.pop('expires_at')
    # A held Make shows its real deadline (the 7-day kosher hold), not the new draft's 30 minutes.
    if prior['status'] == 'awaiting_approval' and expires_at is not None:
        prior['hold_expires_at'] = expires_at.isoformat()
    return prior


def already_recorded(prior):
    receipt = prior.get('receipt_number')
    if prior['status'] == 'committed':
        en = f'This Make is already RECORDED as {receipt}. Nothing new was recorded. Open the receipt instead of recording again.'
        es = f'Esta producción ya está REGISTRADA como {receipt}. No se registró nada nuevo. Abre el recibo en vez de registrar otra vez.'
    else:
        en = 'This Make is already waiting for owner approval. Nothing new was recorded.'
        es = 'Esta producción ya espera la aprobación del dueño. No se registró nada nuevo.'
    return {'code': ALREADY_RECORDED, 'message': en, 'message_es': es,
            'receipt_number': receipt, 'status': prior['status']}


def _reason_blocker(reason_code, note, name):
    if reason_code not in CODES:
        return {'code': 'MAKE_REASON_REQUIRED',
                'message': f'Choose a reason for {name}.',
                'message_es': f'Elige un motivo para {name}.'}
    if reason_code == 'other' and not (note or '').strip():
        return {'code': 'MAKE_REASON_NOTE_REQUIRED',
                'message': f'Write a note for {name}: the reason is Other.',
                'message_es': f'Escribe una nota para {name}: el motivo es Otro.'}
    return None


def _swap_lb(api, standard, actual, swap):
    """Pounds of rolled oats that really replaced oat bran, from what the worker entered.

    Bran short of the recipe and oats over the recipe: the overlap is the swap.
    """
    if not swap:
        return 0.0
    bran, oats = swap['from'], swap['to']
    gap = min(float(standard[bran]) - float(actual.get(bran, 0)), float(actual.get(oats, 0)) - float(standard.get(oats, 0)))
    return max(0.0, float(api.to_decimal(gap)))


def prepare(api, cur, payload, draft, requirements, overrides, substitutions, auto_substitutions, lock, coconut=None):
    """Apply the worker's ingredient lines to `requirements` in place.

    Returns the entry state: the recipe-standard pounds, the explicit bag plan
    for the lines given, per-ingredient reasons, the reason blockers and the
    oat-bran swap the entered pounds really make.
    """
    import ticket_actions as actions
    import oat_bran_substitution as oat_bran
    # Spec 3.2/3.8: the standard is recipe × pans. FL's automatic oat-bran swap
    # moved missing bran onto oats in `requirements`; undo it for the standard.
    standard, swap, proposed = dict(requirements), None, None
    for row in auto_substitutions:
        bran, oats = row['ingredient_product_id'], row['substitute_product_id']
        standard[bran] = float(api.to_decimal(row['quantity_lb']) + api.to_decimal(row['available_bran_lb']))
        standard[oats] = float(api.to_decimal(standard.get(oats, 0)) - api.to_decimal(row['quantity_lb']))
        swap, proposed = {'from': bran, 'to': oats}, row
    names = {i['ingredient_id']: i['ingredient_name'] for i in draft.get('original_ingredients', []) + draft['ingredients']}
    substituted = {s['substitute_product_id']: s for s in substitutions}
    blockers, plan, line_reasons, seen, zero = [], [], {}, set(), []
    for sub in payload.get('substitutions') or []:
        problem = _reason_blocker(sub.get('reason_code'), sub.get('note'),
                                  names.get(sub['substitute_product_id'], 'the substitution'))
        if problem:
            blockers.append(problem)
    for line in payload.get('ingredient_lines') or []:
        pid = line['ingredient_product_id']
        # Card A03: the coconut line may hold lots of either desiccated coconut; each lot
        # posts as its own product and both count toward the one recipe line.
        is_coconut = bool(coconut) and pid in coconut['ids']
        if is_coconut:
            pid = coconut['chosen']
        if pid not in standard:
            a5.fail('UNUSED_INGREDIENT_LINE', 'An ingredient line is not part of this batch; prepare again.',
                    'Una línea de ingrediente no es parte de este lote; prepara de nuevo.')
        if pid in seen:
            a5.fail('DUPLICATE_INGREDIENT_LINE', 'An ingredient appears twice. Keep one line per ingredient and check the total pounds.', 'Un ingrediente aparece dos veces. Usa una línea por ingrediente y revisa el total de libras.')
        seen.add(pid)
        lots, total, by_product = set(), 0.0, {}
        for bag in line.get('bags') or []:
            if bag['lot_id'] in lots:
                a5.fail('DUPLICATE_BAG', 'A bag is listed twice for one ingredient. Check the labels and select each bag once.', 'Una bolsa se repite para el mismo ingrediente. Revisa las etiquetas y elige cada bolsa una sola vez.')
            lots.add(bag['lot_id'])
            # Identity and merge checks only; the commit locks every plan lot in lot-ID order.
            lot_product = pid
            if is_coconut and actions.lot(api, cur, bag['lot_id'])['product_id'] in coconut['ids']:
                lot_product = actions.lot(api, cur, bag['lot_id'])['product_id']
            actions.lot(api, cur, bag['lot_id'], lot_product)
            quantity = float(api.to_decimal(bag['quantity_lb']))
            plan.append({'product_id': lot_product, 'lot_id': bag['lot_id'], 'quantity_lb': quantity})
            by_product[lot_product] = by_product.get(lot_product, 0.0) + quantity
            total += quantity
        total = float(api.to_decimal(total))
        requirements[pid] = float(api.to_decimal(by_product.get(pid, 0.0)))
        for extra in set(by_product) - {pid}:
            requirements[extra] = float(api.to_decimal(by_product[extra]))
            seen.add(extra)
        name = names.get(pid, f'ingredient {pid}')
        if total <= api.BALANCE_EPSILON:
            if pid in substituted:
                a5.fail('INVALID_INGREDIENT_LINE', f'Remove the swap instead of using 0 lb of {name}.',
                        f'Quita la sustitución en vez de usar 0 lb de {name}.')
            zero.append((pid, line, name))
        if line.get('reason_code') or line.get('note'):
            line_reasons[pid] = {'reason_code': line.get('reason_code'), 'note': line.get('note')}
    swap_lb = _swap_lb(api, standard, requirements, swap)
    for pid, line, name in zero:
        # Oat bran fully replaced by oats is the automatic swap, not "not used".
        if swap and pid == swap['from'] and swap_lb > api.BALANCE_EPSILON:
            line_reasons.pop(pid, None)
            continue
        # A line the recipe does not use (e.g. rolled oats offered only for the
        # automatic oat-bran swap) is not zeroed by the worker: no reason.
        if float(standard.get(pid, 0)) <= api.BALANCE_EPSILON:
            line_reasons.pop(pid, None)
            continue
        problem = _reason_blocker(line.get('reason_code'), line.get('note'), name)
        if problem:
            blockers.append(problem)
    if standard and all(qty <= api.BALANCE_EPSILON for qty in requirements.values()):
        blockers.append({'code': 'NO_INGREDIENTS_USED', 'message': 'Record at least one ingredient used.',
                         'message_es': 'Registra al menos un ingrediente usado.'})
    for pid in seen:
        overrides.pop(pid, None)
    if lock and blockers:
        first = blockers[0]
        raise HTTPException(422, {'error_code': first['code'], 'message': first['message'],
                                  'message_es': first['message_es']})
    # What posts: the swap the entered pounds make (none when the worker used the bran).
    auto_rows = []
    if swap and swap_lb > api.BALANCE_EPSILON:
        auto_rows = [oat_bran.messages(dict(proposed, quantity_lb=swap_lb,
                                            available_bran_lb=float(requirements.get(swap['from'], 0)), entered=True))]
    if swap:
        swap['lb'] = swap_lb
    return {'standard': standard, 'plan': plan, 'line_pids': seen, 'reasons': line_reasons,
            'blockers': blockers, 'swap': swap, 'auto_rows': auto_rows, 'coconut': coconut}


def _used(pid, actual, coconut):
    """Pounds that count toward one recipe line; both desiccated coconuts count toward theirs."""
    used = float(actual.get(pid, 0))
    if coconut and pid == coconut['chosen']:
        used += float(actual.get(coconut_choice.partner(coconut), 0))
    return used


def review(standard, actual, substitutions, reasons_by_pid, names, swap=None, coconut=None):
    """Per-ingredient facts for the owner's weekly view (spec 3.8, D6).

    With the oat-bran swap, oat bran + the swapped oats are compared with the
    recipe bran, and oats less the swapped pounds with the recipe oats.
    """
    import oat_bran_substitution as oat_bran
    substituted = {s['substitute_product_id']: s for s in substitutions}
    swap_lb = float(swap['lb']) if swap else 0.0
    rows = []
    for pid, std in sorted(standard.items()):
        used = _used(pid, actual, coconut)
        std = float(std)
        role = ('from' if swap and pid == swap['from'] else 'to' if swap and pid == swap['to'] else None)
        checked = used + swap_lb if role == 'from' else used - swap_lb if role == 'to' else used
        diff = checked - std
        pct = round(diff / std * 100, 1) if std > 0 else None
        over = abs(diff) > TOLERANCE * std + 1e-9 if std > 0 else checked > 0.005
        sub = substituted.get(pid)
        swapped = role == 'from' and swap_lb > 0
        kind = ('substituted' if sub else 'not_used' if used <= 0 and std > 0 and not swapped else
                'off_recipe' if over else 'swap' if swapped else None)
        if not kind:
            continue
        reason = reasons_by_pid.get(pid) or {}
        rows.append({'product_id': pid, 'product_name': names.get(pid), 'kind': kind,
                     'standard_lb': round(std, 2), 'used_lb': round(used, 2), 'checked_lb': round(checked, 2),
                     'difference_pct': pct,
                     'reason_code': sub['reason_code'] if sub else oat_bran.REASON if swapped else reason.get('reason_code'),
                     'note': sub.get('note') if sub else None if swapped else reason.get('note'),
                     'substituted_for': sub['ingredient_product_id'] if sub else None,
                     'swap_lb': round(swap_lb, 2) if role and swap_lb > 0 else None,
                     'swapped_to': names.get(swap['to']) if swapped else None,
                     'weekly_view': True})
    if coconut:
        # Approved either way (Michael, 2026-12-16): listed on the weekly view, never a problem.
        fact = coconut_choice.facts(coconut, actual, standard[coconut['chosen']], on_screen=True)
        if fact['differs']:
            rows.append(coconut_choice.review_row(fact))
    return rows


def supplier_lot(row, codes=None):
    """What the lot list shows as the supplier lot. Pooled stock never names one
    supplier lot; a label without a lot code says so explicitly."""
    if (row.get('lot_type') or '') == 'commingled':
        return {'kind': 'pooled', 'code': None, **({'codes': codes} if codes else {})}
    code = (row.get('supplier_lot_code') or '').strip()
    if not code:
        return {'kind': 'not_recorded', 'code': None}   # never claim "no lot on label" for a blank
    if code.upper() in ('N/A', 'NA', 'UNKNOWN'):
        return {'kind': 'no_lot', 'code': None}
    return {'kind': 'supplier', 'code': code}


def _short_lot(api, cur, pid, needed):
    """The lot a shortage would land on when a product has no stock; None when it has no lot at all."""
    import ticket_actions as actions
    try:
        return actions.choose_inputs(api, cur, {pid: needed}, {}, single_lot=True)[0]['lot_id']
    except HTTPException:
        return None


def draft_block(api, cur, product, batches, entry, requirements, input_plan, substitutions, auto_substitutions,
                weighed_output_lb=None, batch_output_lb=None, coconut=None, at=None):
    """Renderer-neutral ingredient cards; bags are suggestions until confirmed."""
    standard, swap = entry['standard'], entry.get('swap')
    names = {}
    pids = sorted(set(standard) | {item['product_id'] for item in input_plan} | set(coconut['ids'] if coconut else ()))
    if pids:
        cur.execute('SELECT id,name FROM products WHERE id=ANY(%s)', (pids,))
        names = {r['id']: r['name'] for r in cur.fetchall()}
    # Lots to choose from: book stock > 0. A lot already in this draft keeps its full
    # identity even at zero or negative book stock (shortage policy), never "available".
    candidates, planned_lots = {}, {}
    staged = {}
    staging_active = ingredient_staging.active(cur)
    if staging_active:
        for layer in ingredient_staging.layers(cur, at):
            lot = layer['lot_id']
            staged[lot] = staged.get(lot, 0) + layer['remaining']
    rank = {lot: i for i, lot in enumerate(staged)}
    planned = sorted({item['lot_id'] for item in input_plan})
    if pids:
        cur.execute(f'''SELECT l.product_id,l.id AS lot_id,l.lot_code,l.supplier_lot_code,l.lot_type,l.kosher_tier,
                (COALESCE(l.received_at,l.created_at) AT TIME ZONE 'America/New_York')::date AS received_on,
                COALESCE(sum(tl.quantity_lb),0) AS book_lb
            FROM lots l LEFT JOIN {api.POSTED_LINES} tl ON tl.lot_id=l.id
            WHERE l.product_id=ANY(%s) AND l.status IS DISTINCT FROM 'merged'
            GROUP BY l.id HAVING COALESCE(sum(tl.quantity_lb),0)>0 OR l.id=ANY(%s)
            ORDER BY l.product_id,COALESCE(l.received_at,l.created_at),l.id''', (pids, planned))
        lots_ = cur.fetchall()
        several = supplier_codes.by_lot(cur, [r['lot_id'] for r in lots_])
        for row in lots_:
            book = float(row['book_lb'])
            detail = {'lot_id': row['lot_id'], 'lot_code': row['lot_code'], 'product_id': row['product_id'],
                      'supplier_lot': supplier_lot(row, several.get(row['lot_id'])),
                      'received_on': row['received_on'].isoformat() if row['received_on'] else None,
                      'book_lb': round(book, 2), 'available_lb': round(max(book, 0.0), 2),
                      # Kosher oats guard (101): a lot this batch may not use stays listed
                      # (a pick shows the reason and Override), after the allowed ones.
                      'kosher_tier': row['kosher_tier'] or 'regular',
                      'kosher_allowed': kosher_oats.lot_allowed(cur, product, row['product_id'], row['kosher_tier']),
                      # 105: a kosher-oats batch may still use it; the batch is then saved ON HOLD.
                      'kosher_hold': kosher_oats.lot_holds_batch(cur, product, row['product_id'], row['kosher_tier'])}
            if row['lot_id'] in staged:
                detail['staged_lb'] = float(staged[row['lot_id']])
            if book > 0:
                if book < DUST_LB:
                    detail['dust'] = True     # under 0.01 lb: shown rounded, never called a leftover
                candidates.setdefault(row['product_id'], []).append(detail)
            else:
                planned_lots.setdefault(row['product_id'], []).append(detail)
    for pid, rows_ in candidates.items():
        # Allowed lots first; among them the batch's own kind of oats first (owner 2026-12-08).
        preferred = kosher_oats.preferred_tier(cur, product, pid)
        rows_.sort(key=lambda c: (not c['kosher_allowed'], preferred is not None and c['kosher_tier'] != preferred,
                                  rank.get(c['lot_id'], len(rank))))
    substituted = {s['substitute_product_id']: s for s in substitutions}
    rows = review(standard, requirements, substitutions, entry['reasons'], names, swap, coconut)
    flagged = {r['product_id']: r for r in rows if r['kind'] != 'coconut'}
    swap_lb = float(swap['lb']) if swap else 0.0
    ingredients = []
    for pid in sorted(standard):
        std, used = float(standard[pid]), _used(pid, requirements, coconut)
        is_coconut = bool(coconut) and pid == coconut['chosen']
        # One card for both desiccated coconuts: the chosen one's lots first, then the other's.
        card_pids = (pid, coconut_choice.partner(coconut)) if is_coconut else (pid,)
        role = ('from' if swap and pid == swap['from'] else 'to' if swap and pid == swap['to'] else None)
        checked = used + swap_lb if role == 'from' else used - swap_lb if role == 'to' else used
        reason = entry['reasons'].get(pid) or {}
        bags = [{'lot_id': i['lot_id'], 'lot_code': i['lot_code'], 'quantity_lb': round(float(i['quantity_lb']), 4 if staging_active else 2),
                 'confirmed': bool(i.get('confirmed')), 'different_lot': bool(i.get('lot_exception')),
                 'confirmation_method': (i.get('confirmation') or {}).get('method')}
                for i in input_plan if i['product_id'] in card_pids]
        if (pid not in entry['line_pids'] and ingredient_staging.active(cur)
                and kosher_oats.required_tier(cur, product, pid)
                and not any(c.get('staged_lb') and c['kosher_allowed'] for c in candidates.get(pid, []))):
            # Preserve the ticket's shortage target, but don't offer an
            # unstaged lot for one-tap confirmation on the Make screen.
            for bag in bags:
                if not bag['confirmed']:
                    bag['choose_actual'] = True
        ingredients.append({
            'product_id': pid, 'product_name': names.get(pid), 'standard_lb': round(std, 2),
            'entered_lb': round(used, 2), 'checked_lb': round(checked, 2),
            'difference_pct': round((checked - std) / std * 100, 1) if std > 0 else None,
            'over_tolerance': flagged.get(pid, {}).get('kind') == 'off_recipe',
            'not_used': (used <= api.BALANCE_EPSILON and std > api.BALANCE_EPSILON
                         and not (role == 'from' and swap_lb > api.BALANCE_EPSILON)),
            'reason_code': reason.get('reason_code'), 'note': reason.get('note'),
            'substituted_for': substituted[pid]['ingredient_product_id'] if pid in substituted else None,
            'auto_substitute': role == 'to', 'swap_role': role, 'swap_lb': round(swap_lb, 2) if role else None,
            'bags': bags, 'candidates': [c for p in card_pids for c in candidates.get(p, [])],
            # Draft lots with no book stock: shown with their identity, not offered as stock.
            'unstocked_lots': [c for p in card_pids for c in planned_lots.get(p, [])]})
        if is_coconut:
            for c in ingredients[-1]['candidates'] + ingredients[-1]['unstocked_lots']:
                c['coconut_type'] = coconut['types'][c['product_id']]
            ingredients[-1]['recipe_product_id'] = coconut['recipe']
            ingredients[-1]['coconut'] = {
                'chosen_product_id': pid, 'recipe_product_id': coconut['recipe'], 'recipe_type': coconut['types'][coconut['recipe']],
                'from_last_make': coconut['from_last'], 'last_receipt': coconut['last_receipt'],
                'options': [{'product_id': i, 'type': coconut['types'][i], 'product_name': names.get(i),
                             'short_lot_id': None if candidates.get(i) else _short_lot(api, cur, i, std)}
                            for i in sorted(coconut['ids'])]}
    if staged:
        extra = ingredient_staging.outside_recipe(cur, set(pids) | {
            s['ingredient_product_id'] for s in substitutions}, at)
        for card in ingredients:
            if (extra and not card.get('coconut') and not card['substituted_for']
                    and not card['swap_role'] and card['standard_lb'] > 0
                    and not any(c.get('staged_lb') for c in card['candidates'])
                    and kosher_oats.preferred_tier(cur, product, card['product_id']) is None):
                card['other_staged_lots'] = extra
    pan_lb = float(product.get('default_batch_lb') or 0)
    if batch_output_lb is not None:
        pan_lb = float(batch_output_lb)    # coconut batch yield rule (110): booked lb per batch
    block_swap = None
    if swap:
        block_swap = {'from_product_id': swap['from'], 'to_product_id': swap['to'], 'from_name': names.get(swap['from']),
                      'to_name': names.get(swap['to']), 'swap_lb': round(swap_lb, 2)}
    block = {'pans': batches, 'pan_lb': pan_lb, 'output_lb': float(api.to_decimal(pan_lb * batches)),
             'ingredients': ingredients, 'review': rows, 'reasons': reasons(), 'tolerance_pct': TOLERANCE * 100,
             'swap': block_swap}
    if weighed_output_lb is not None:
        # The scale reading books the output lot; output_lb stays pans x pan lb (the standard).
        block['weighed_output_lb'] = float(weighed_output_lb)
    return block


def output_warnings(draft):
    """One acknowledgement when the weighed output is more than 5% from pans x pan lb.

    Beyond 25% the make is refused (main.MAKE_WEIGHED_OUTPUT_LIMIT); a normal
    sweetened coconut run is about 1% over and needs no acknowledgement."""
    pct = draft.get('weighed_difference_pct')
    if pct is None or abs(pct) <= OUTPUT_WARN_PCT:
        return []
    weighed, standard = draft['weighed_output_lb'], draft['standard_output_lb']
    return [{'code': OUTPUT_WARNING_CODE, 'requires_ack': True,
             'message': f'Weighed output {weighed:,g} lb is {pct:+g}% from the standard {standard:,g} lb '
                        'for these pans. Check the scale reading before recording; the owner will see this.',
             'message_es': f'El peso de salida {weighed:,g} lb está {pct:+g}% de las {standard:,g} lb estándar '
                           'para estas bandejas. Revisa la báscula antes de registrar; el dueño lo verá.',
             'refs': {'weighed_output_lb': weighed, 'standard_output_lb': standard}}]


def reason_label(code, lang='en'):
    import oat_bran_substitution as oat_bran
    if code == oat_bran.REASON:
        return 'cambio automático: falta salvado de avena' if lang == 'es' else 'automatic swap: oat bran short'
    if code == coconut_choice.REASON:
        return 'elección de coco aprobada' if lang == 'es' else 'approved coconut choice'
    for c, en, es, _ in REASONS:
        if c == code:
            return es if lang == 'es' else en
    return code or ('sin motivo' if lang == 'es' else 'no reason')


def describe(row, lang='en'):
    """One line per review row, shared by the draft warnings and the shift summary."""
    es = lang == 'es'
    recipe = 'receta' if es else 'recipe'
    name = row['product_name'] or ('ingrediente' if es else 'ingredient')
    pct = row['difference_pct']
    pct_text = '' if pct is None else f", {'+' if pct > 0 else ''}{pct:g}%"
    reason = ''
    if row.get('reason_code'):
        reason = f" — {'motivo' if es else 'reason'}: {reason_label(row['reason_code'], lang)}"
        if row.get('note'):
            reason += f" ({row['note']})"
    if row.get('swap_lb') and row.get('swapped_to'):
        swap_word = 'sustitución' if es else 'swap'
        return (f"{name} → {row['swapped_to']} ({swap_word}): {row['used_lb']:g} lb + {row['swap_lb']:g} lb"
                f" = {row['checked_lb']:g} lb ({recipe} {row['standard_lb']:g} lb{pct_text}){reason}")
    if row['kind'] == 'coconut':
        return coconut_choice.other_text({**row, 'recipe_lb': row['standard_lb']}, lang)
    if row['kind'] == 'not_used':
        return f"{name} {'no se usó' if es else 'not used'} (0 lb; {recipe} {row['standard_lb']:g} lb){reason}"
    if row['kind'] == 'substituted':
        return f"{name} {'sustituto' if es else 'swapped in'}: {row['used_lb']:g} lb ({recipe} {row['standard_lb']:g} lb){reason}"
    swapped = ''
    if row.get('swap_lb'):
        swapped = (f"; {row['swap_lb']:g} lb {'reemplazan salvado de avena' if es else 'replace oat bran'}")
    return f"{name} {row['used_lb']:g} lb ({recipe} {row['standard_lb']:g} lb{pct_text}{swapped}){reason}"


def warnings(draft):
    """One acknowledgement for every ingredient more than 10% off recipe; zeroed and
    swapped lines are listed without a second acknowledgement (spec 3.8)."""
    block = draft.get('formula_entry') or {}
    off = [r for r in block.get('review', []) if r['kind'] == 'off_recipe']
    changed = [r for r in block.get('review', []) if r['kind'] in ('not_used', 'substituted', 'swap')]
    result = []
    if off:
        result.append({'code': WARNING_CODE, 'requires_ack': True,
             'message': 'More than 10% off the recipe — the owner will see this on the weekly review: '
                        + '; '.join(describe(r, 'en') for r in off) + '.',
             'message_es': 'Más de 10% diferente de la receta — el dueño lo verá en la revisión semanal: '
                           + '; '.join(describe(r, 'es') for r in off) + '.',
             'refs': {'ingredients': [r['product_id'] for r in off]}})
    if changed:
        result.append({'code': CHANGED_CODE, 'requires_ack': False,
             'message': 'Not used or swapped — the owner will see this on the weekly review: '
                        + '; '.join(describe(r, 'en') for r in changed) + '.',
             'message_es': 'No usado o sustituido — el dueño lo verá en la revisión semanal: '
                           + '; '.join(describe(r, 'es') for r in changed) + '.',
             'refs': {'ingredients': [r['product_id'] for r in changed]}})
    return result


OLDER_LOT_CODE = 'OLDER_LOT_LEFTOVER'
DUST_LB = 0.01


def older_lot_warnings(draft):
    """A note (no acknowledgement) for every older lot the suggestion passed over.

    The Make screen suggests the oldest lot whose book stock covers the whole amount.
    An older lot that still shows a few pounds is skipped; the worker is told, so a
    lot that is really on the shelf is used first and an empty one gets counted."""
    block = draft.get('formula_entry') or {}
    suggested = set(draft.get('suggested_lot_pids') or [])
    result = []
    for item in block.get('ingredients', []):
        bags = item.get('bags') or []
        if item['product_id'] not in suggested or not bags or item.get('entered_lb', 0) <= 0:
            continue
        chosen = {b['lot_id'] for b in bags}
        allowed = [c for c in item.get('candidates') or [] if c.get('kosher_allowed', True)
                   and c.get('product_id', item['product_id']) == item['product_id']]   # the coconut card lists both kinds
        first = next((i for i, c in enumerate(allowed) if c['lot_id'] in chosen), None)
        if first is None:
            continue
        for c in allowed[:first]:
            # Dust (under 0.01 lb on the books, judged before rounding) is not a leftover worth a note.
            if c['lot_id'] in chosen or c.get('dust') or c['available_lb'] < DUST_LB or c['available_lb'] >= item['entered_lb']:
                continue
            name, code, lb = item['product_name'], c['lot_code'], _lb(c['available_lb'])
            used = next(b['lot_code'] for b in bags if b['lot_id'] == allowed[first]['lot_id'])
            result.append({'code': OLDER_LOT_CODE, 'requires_ack': False,
                'message': (f'{name} lot {code} is older and still shows {lb} lb on the books, less than this batch '
                            f'needs, so FL suggested lot {used}. If lot {code} is on the shelf, use it first: add it here '
                            f'and lower lot {used} by the same pounds. If it is empty, it needs a count correction.'),
                'message_es': (f'{name} lote {code} es más antiguo y aún muestra {lb} lb en el sistema, menos de lo que '
                               f'necesita esta tanda, así que FL sugirió el lote {used}. Si el lote {code} está en el '
                               f'estante, úsalo primero: agrégalo aquí y baja el lote {used} por las mismas libras. Si está vacío, '
                               f'necesita una corrección por conteo.'),
                'refs': {'ingredient': item['product_id'], 'lot_id': c['lot_id']}})
    return result


def _lb(value):
    return f'{float(value):.2f}'.rstrip('0').rstrip('.')


def record(cur, transaction_id, block, actor_id):
    """Not-used ingredients keep their reason on the run (never on the recipe)."""
    for row in block['ingredients']:
        if row['not_used'] and row['standard_lb'] > 0:
            cur.execute('''INSERT INTO transaction_substitutions
                (transaction_id,ingredient_product_id,substitute_product_id,lot_id,reason_code,note,actor_id)
                VALUES (%s,%s,NULL,NULL,%s,%s,%s)''',
                (transaction_id, row.get('recipe_product_id') or row['product_id'], row['reason_code'], row['note'], actor_id))
