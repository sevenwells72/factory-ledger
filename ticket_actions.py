"""ID-bound A1 make/pack/adjust/found adapters; callers own the transaction."""
from datetime import datetime
from decimal import Decimal, ROUND_HALF_UP
import json

import kosher_tiers as a12
import lot_confirmation as a5
import exceptions_enforcement as a3b
import stock_by_hand
import stock_counts
import ingredient_staging as staging
import coconut_choice
import formula_entry as formula
import oat_bran_substitution as oat_bran
import kosher_oats
import batch_yield
import lot_holds
import yashan_season
import pack_lot_list
import packing_day
import wrong_lot
import wrong_lot_holds

from fastapi import HTTPException


def fail(code, message, **context):
    raise HTTPException(409, {'error_code': code, 'message': message, **context})


def product(api, cur, product_id, lock=False):
    cur.execute('SELECT * FROM products WHERE id=%s' + (' FOR SHARE' if lock else ''), (product_id,))
    row = cur.fetchone()
    if not row:
        fail('PRODUCT_NOT_FOUND', 'FL cannot find this product. Search again and choose an active product.',
             message_es='FL no encuentra este producto. Busca de nuevo y elige un producto activo.')
    if row['active'] is False:
        fail('PRODUCT_NOT_FOUND', f'{row["name"]} is inactive; resolve an active product.')
    return row


def lot(api, cur, lot_id, product_id=None, lock=False):
    cur.execute('''SELECT l.id,l.product_id,l.lot_code,l.status,l.kosher_tier,p.name AS product_name
                   FROM lots l JOIN products p ON p.id=l.product_id WHERE l.id=%s''' +
                (' FOR UPDATE OF l' if lock else ''), (lot_id,))
    row = cur.fetchone()
    if not row:
        fail('LOT_NOT_FOUND', 'FL cannot find that lot. Check the label and select the matching lot.',
             message_es='FL no encuentra ese lote. Revisa la etiqueta y elige el lote que coincida.')
    label = f'{row["product_name"]} lot {row["lot_code"]}'
    if product_id is not None and row['product_id'] != product_id:
        expected = product(api, cur, product_id)
        fail('LOT_NOT_FOUND', f'{label} does not belong to {expected["name"]}.')
    if row['status'] == 'merged':
        fail('LOT_MERGED', f'{label} was merged; prepare again with the surviving lot.')
    return dict(row, on_hand_lb=api.lot_on_hand(cur, lot_id))


def response_dict(response):
    if hasattr(response, 'status_code'):
        body = json.loads(response.body)
        raise HTTPException(response.status_code, body.get('error') or body.get('warning') or body)
    return response


def choose_inputs(api, cur, requirements, overrides, *, single_lot=False, batch=None, kosher_override=None, single_lot_pids=(), staged=False, at=None):
    # single_lot (Make screen): suggest ONE lot per ingredient for the whole amount —
    # the oldest whose book stock covers it, or, when none does, the oldest with
    # book stock. An older lot showing a small leftover is passed over (the Make
    # screen says so: formula_entry.older_lot_warnings). FL never spills into a
    # second lot on book balances alone; a real second lot is added by the worker
    # with its pounds. Any uncovered pounds stay on that lot and post as a shortage (R3).
    # single_lot_pids: the same rule for these ingredients only (the coconut of a granola Make, card A03).
    # Fetch every candidate's identity and posted balance once. This preserves
    # the old per-product FIFO order, including zero/negative lots used by the
    # shortage policy, while avoiding two database trips for every lot.
    automatic = sorted(set(requirements) - set(overrides))
    explicit_ids = sorted({overrides[pid] for pid in requirements if pid in overrides})
    by_id, by_product = {}, {}
    if requirements:
        cur.execute(f'''SELECT l.id,l.product_id,l.lot_code,l.status,l.kosher_tier,
                p.name AS product_name,COALESCE(sum(tl.quantity_lb),0) AS on_hand_lb
            FROM lots l JOIN products p ON p.id=l.product_id
            LEFT JOIN {api.POSTED_LINES} tl ON tl.lot_id=l.id
            WHERE (l.product_id=ANY(%s::int[]) AND l.status IS DISTINCT FROM 'merged')
               OR l.id=ANY(%s::int[])
            GROUP BY l.id,p.name
            ORDER BY l.product_id,COALESCE(l.received_at,l.created_at),l.id''',
            (automatic, explicit_ids))
        for record in cur.fetchall():
            row = dict(record, on_hand_lb=float(record['on_hand_lb']))
            by_id[row['id']] = row
            if row['product_id'] in automatic and row['status'] != 'merged':
                by_product.setdefault(row['product_id'], []).append(row)
    plan = []
    placements = staging.layers(cur, at) if staged and staging.active(cur) else []
    for pid, needed in sorted(requirements.items()):
        if pid in overrides:
            row = by_id.get(overrides[pid])
            if not row:
                fail('LOT_NOT_FOUND', 'FL cannot find that lot. Check the label and select the matching lot.',
                     message_es='FL no encuentra ese lote. Revisa la etiqueta y elige el lote que coincida.')
            label = f'{row["product_name"]} lot {row["lot_code"]}'
            if row['product_id'] != pid:
                expected = product(api, cur, pid)
                fail('LOT_NOT_FOUND', f'{label} does not belong to {expected["name"]}.')
            if row['status'] == 'merged':
                fail('LOT_MERGED', f'{label} was merged; prepare again with the surviving lot.')
            rows = [row]
        else:
            rows = by_product.get(pid, [])
            if batch is not None:
                # Kosher oats guard (101): suggestions use only the lots this batch may use.
                rows = kosher_oats.pick(cur, batch, pid, rows, override=kosher_override, stock_key='on_hand_lb',
                                        ingredient_name=rows[0]['product_name'] if rows else None)
            if placements or (staged and staging.active(cur) and pid in staging.tracked(cur)):
                required = kosher_oats.required_tier(cur, batch, pid)
                preferred = kosher_oats.preferred_tier(cur, batch, pid)
                # Keep the shortage on Yoshon. A regular lot must be an
                # explicit entry and still passes the existing hold checks.
                eligible = [r for r in rows if not required or r.get('kosher_tier') == required]
                if required and pid in staging.tracked(cur) and eligible:
                    rows = eligible
                first = [r for r in eligible if r.get('kosher_tier') == preferred] if preferred else eligible
                selected = staging.fifo(first, placements, needed) or staging.fifo(eligible, placements, needed)
                if selected:
                    plan.extend(dict(item, product_id=pid) for item in selected)
                    continue
        remaining = needed
        if (single_lot or pid in single_lot_pids) and pid not in overrides:
            stocked = [r for r in rows if float(r['on_hand_lb']) > api.BALANCE_EPSILON]
            # Which kind of oats a batch draws (regular or Yoshon) is the kosher oats rule's
            # choice, already made by the order of `rows`. For an ingredient that rule governs,
            # "covers the whole amount" picks among lots of that same kind only: it never moves
            # a regular batch onto Yoshon oats (or the other way) because a lot of the other
            # kind is bigger. Any other ingredient has no kind: every lot with stock counts.
            governed = batch is not None and kosher_oats.preferred_tier(cur, batch, pid) is not None
            kind = (stocked[0].get('kosher_tier') or 'regular') if stocked and governed else None
            covering = next((r for r in stocked if (kind is None or (r.get('kosher_tier') or 'regular') == kind)
                             and float(r['on_hand_lb']) >= float(needed) - api.BALANCE_EPSILON), None)
            choice = covering or (stocked[0] if stocked else None)
            if choice:
                plan.append({'product_id': pid, 'lot_id': choice['id'], 'quantity_lb': needed})
                continue
        for row in rows:
            take = min(max(0, float(row['on_hand_lb'])), remaining)
            if take > api.BALANCE_EPSILON:
                plan.append({'product_id': pid, 'lot_id': row['id'], 'quantity_lb': take})
                remaining -= take
        if remaining > api.BALANCE_EPSILON:
            # A3b hook (R3): insufficient stock is NOT a blocker. The shortfall is
            # pinned on one lot (the override, the lot that ran out, or the newest)
            # so the post balances and the shortage flag names a lot. Only a
            # product with no lot at all still blocks: nothing can go negative.
            if a3b.assign_shortfall(plan, pid, remaining, rows, overrides.get(pid)) is None:
                name = product(api, cur, pid)['name']
                fail('INSUFFICIENT_STOCK', f'{name} needs {api._fmt_quantity(needed)} lb and has no lot to record the shortage against; receive it first.',
                     message_es=f'{name} necesita {api._fmt_quantity(needed)} lb y no tiene un lote para registrar el faltante. Registre primero la recepción.',
                     product=name, needed_lb=round(float(needed), 2), available_lb=0)
    return plan

def validate(api, cur, action, payload, lock=False, held=False, held_reason=None):
    if lock and action in ('make', 'pack'):
        yashan_season.lock_for_posting(cur)
    if action in ('make', 'pack') and payload.get('occurred_at'):
        # 106 (PR 264 review): the Yashan season is judged on the batch's own date.
        with yashan_season.entry_date(payload['occurred_at']):
            return _validate(api, cur, action, payload, lock, held, held_reason)
    return _validate(api, cur, action, payload, lock, held, held_reason)


def _validate(api, cur, action, payload, lock=False, held=False, held_reason=None):
    # `held`: the ticket is HELD for owner approval. Its reason was accepted when the
    # hold was made and is not judged by rules that changed since: the destination rule
    # (migration 096) is skipped, and `held_reason` — the reason code in the hold's
    # stored draft — stays valid even if the fixed list has retired it meanwhile.
    # A5 hook: non-ledger pallet evidence uses the same ticket lifecycle.
    if action == 'update_supplier_lot':
        import supplier_lot_tickets
        return supplier_lot_tickets.validate(api, cur, payload, lock)
    if action == 'move_lot':
        return a5.validate_move(api, cur, payload, lock)
    occurred_at, time_source = api.validate_inventory_occurred_at(
        datetime.fromisoformat(payload['occurred_at']), payload['backfill'])
    common = {'occurred_at': occurred_at, 'backfill': payload['backfill']}
    products = []
    requirements = {}
    input_plan = payload.get('input_plan')
    output_product = None
    output_code = None
    options = {}
    formula_state = None
    kosher_override = kosher_oats.override_of(payload.get('kosher_override')) if action in ('make', 'pack') else None
    if action == 'make':
        p = product(api, cur, payload['product_id'], lock)
        products.append(p)
        overrides = {}
        for entry in payload.get('ingredient_lots') or []:
            pid = entry['ingredient_product_id']
            if pid in overrides:
                fail('DUPLICATE_LOT_SELECTION', 'An ingredient has more than one replacement lot. Choose one lot for that ingredient.',
                     message_es='Un ingrediente tiene más de un lote de reemplazo. Elige un solo lote para ese ingrediente.')
            overrides[pid] = entry['lot_id']
        override_codes = {str(pid): lot(api, cur, lid, pid)['lot_code'] for pid, lid in overrides.items()}
        req = api.MakeRequest(**common, product_name=p['name'], batches=payload['batches'],
            lot_code=payload.get('lot_code'), excluded_ingredients=payload.get('excluded_ingredients'),
            confirmed_sku=payload['confirmed_sku'], ingredient_lot_overrides=override_codes)
        weighed_output_lb = payload.get('weighed_output_lb')
        draft = api._make_preview_core(cur, req, product=p, auto_substitute=False,
                                       weighed_output_lb=weighed_output_lb)
        if draft['total_output_lb'] <= 0:
            fail('INVALID_OUTPUT', f'{p["name"]} has no valid batch weight. Ask the office to check the pounds per batch.',
                 message_es=f'Falta un peso válido por tanda para {p["name"]}. Pide a la oficina que revise las libras por tanda.')
        if draft.get('sku_confirmation_required') and not req.confirmed_sku:
            fail('SKU_CONFIRMATION_REQUIRED', f'Confirm {p["name"]} as the output SKU and prepare again.')
        # A5 hook: explicitly substitute recipe inputs before selecting lots.
        substitutions = a5.prepare_substitutions(api, cur, payload, draft, overrides, lock)
        # Card A03: Macaroon or Medium Desiccated in a granola Make (before any lot is suggested).
        coconut = coconut_choice.apply(api, cur, p, draft, payload, overrides, committing=input_plan is not None)
        frozen_auto = payload.get('specification', {}).get('auto_substitutions') if input_plan is not None else None
        auto_substitutions = oat_bran.apply_preview(api, cur, p, draft, manual=substitutions,
                                                   overrides=overrides, frozen=frozen_auto)
        for automatic in auto_substitutions:
            if automatic['available_bran_lb'] <= api.BALANCE_EPSILON:
                overrides.pop(automatic['ingredient_product_id'], None)
        for ingredient in draft['ingredients']:
            pid = ingredient['ingredient_id']
            requirements[pid] = requirements.get(pid, 0) + float(api.to_decimal(ingredient['needed_lb']))
        # Formula-driven entry (Make screen): the worker's bags/pounds replace
        # the suggestion for the ingredients they sent; the rest stay FIFO.
        if payload.get('formula_entry'):
            formula_state = formula.prepare(api, cur, payload, draft, requirements, overrides,
                                    substitutions, auto_substitutions, lock, coconut=coconut)
        if coconut:
            recipe_lb = next(i['needed_lb'] for i in draft['original_ingredients'] if i['ingredient_id'] == coconut['recipe'])
            draft['coconut_choice'] = coconut_choice.facts(coconut, requirements, recipe_lb, on_screen=formula_state is not None)
            if formula_state is None:
                draft['preview_message'] += ' ' + draft['coconut_choice']['draft_en']
                draft['preview_message_es'] = (draft.get('preview_message_es', '') + ' ' + draft['coconut_choice']['draft_es']).strip()
        if set(overrides) - set(requirements):
            fail('UNUSED_LOT_SELECTION', 'A selected ingredient is missing from this recipe. Check the batch and remove the extra selection.',
                 message_es='Un ingrediente seleccionado no figura en la receta. Revisa la tanda y quita la selección adicional.')
        if input_plan is None:
            automatic = {pid: qty for pid, qty in requirements.items() if not formula_state or pid not in formula_state['line_pids']}
            # Make screen only: one suggested lot per ingredient; every other caller is unchanged.
            input_plan = (choose_inputs(api, cur, automatic, overrides, single_lot=True, staged=True, at=occurred_at, batch=p,
                                        kosher_override=kosher_override) + formula_state['plan']
                          if formula_state else choose_inputs(api, cur, automatic, overrides, staged=True, at=occurred_at, batch=p,
                                                              kosher_override=kosher_override,
                                                              single_lot_pids={coconut['chosen']} if coconut else ()))
            if formula_state:
                # Ingredients whose lot FL suggested (not the worker's lines or a chosen lot):
                # only these get the "older lot passed over" note.
                draft['suggested_lot_pids'] = sorted(pid for pid in automatic if pid not in overrides)
        if staging.active(cur):
            used = {(i["product_id"], i["lot_id"]) for i in input_plan if i["quantity_lb"] > 0}
            for swap in substitutions:
                if swap.get('note') == 'Confirmed from staging' and (swap["substitute_product_id"], swap["lot_id"]) not in used:
                    fail("SUBSTITUTE_LOT_CHANGED", "Confirm the replacement lot again before saving.",
                         message_es="Confirma de nuevo el lote sustituto antes de guardar.")
        output_product, output_code = p, draft['lot_code']
        options = {'product': p, 'input_plan': input_plan,
                   'substitutions': substitutions + (coconut_choice.swap(coconut) if coconut else []),
                   'auto_substitutions': auto_substitutions}
        specification = {'requirements': requirements, 'output_lb': draft['total_output_lb'],
                         'excluded': draft.get('excluded_ingredients', []),
                         'original_requirements': {i['ingredient_id']: i['needed_lb'] for i in draft['original_ingredients']}}
        if coconut:
            specification['coconut_choice'] = coconut_choice.specification(coconut)   # frozen: see coconut_choice.apply
        if draft.get('batch_output_lb') is not None:
            # Coconut batch yield rule (110): only those makes carry the key; reconciliation
            # reads its pans from the ticket because output / pan weight is no longer the pans.
            specification['batch_output_lb'] = draft['batch_output_lb']
        if weighed_output_lb is not None:
            # Only weighed makes carry these keys, so every other specification is unchanged.
            options['weighed_output_lb'] = weighed_output_lb
            specification['standard_output_lb'] = draft['standard_output_lb']
        if formula_state:
            options['required_lb'] = dict(requirements)
            specification['standard_requirements'] = formula_state['standard']
            # The signed specification keeps FL's proposal; what posts (and what the
            # draft says) is the swap the entered pounds really make.
            options['auto_substitutions'] = formula_state['auto_rows']
            if 'auto_substitutions' in draft:
                for row in auto_substitutions:
                    draft['preview_message'] = draft['preview_message'].replace(' ' + row['message_en'], '')
                draft['auto_substitutions'] = formula_state['auto_rows']
                if formula_state['auto_rows']:
                    draft['preview_message'] += ' ' + ' '.join(r['message_en'] for r in formula_state['auto_rows'])
                draft['preview_message_es'] = ' '.join(r['message_es'] for r in formula_state['auto_rows'])
        if oat_bran.eligible(p, cur):
            specification['auto_substitutions'] = auto_substitutions
    elif action == 'pack':
        if lock:
            # Keep the legacy source-lot/allocation lock order before any pinned input locks.
            api._lock_allocation_product(cur, payload['source_product_id'])
        source = product(api, cur, payload['source_product_id'], lock)
        target = product(api, cur, payload['target_product_id'], lock)
        if source['id'] == target['id']:
            fail('INVALID_PACK', 'The source and packed product are the same. Check the batch and choose the product you packed.',
                 message_es='El origen y el producto empacado son iguales. Revisa la tanda y elige el producto que empacaste.')
        products.extend([source, target])
        allocations = payload.get('lot_allocations')
        daily = packing_day.plan(cur, payload, source, target, api._plant_day(occurred_at))
        bag_lb = None
        if daily and "emptied_bags" in daily:
            bag_lb = daily["input_lb"]
            allocations = [dict(lot_id=b["lot_id"], quantity_lb=50 * b["bags"]) for b in daily["emptied_bags"]]
        lot_split = None
        if payload.get('source_lot_ids') and input_plan is None:
            # Cards 04.3/04.5 (B07): a list of lots with no pounds; FL splits the total by book stock.
            # Coconut batch yield rule (110), box ticked: oldest batch first, so the older batches
            # finish empty and the newest (left open) takes the rest; see batch_yield.plan.
            allocations, lot_split = pack_lot_list.allocations(
                api, cur, payload, source, target, lot,
                finishing_batches=bool(payload.get('finishes_batch')) and batch_yield.factor(cur, source) is not None)
        if input_plan is not None:
            allocations = [item for item in input_plan if item['product_id'] == source['id']]
        if allocations and len({a['lot_id'] for a in allocations}) != len(allocations):
            fail('DUPLICATE_LOT_SELECTION', 'A source lot is listed twice. Combine its pounds on one line.',
                 message_es='Hay un lote de origen repetido. Suma sus libras en una sola línea.')
        legacy_allocations = [{'lot_code': lot(api, cur, a['lot_id'], source['id'])['lot_code'],
                              'quantity_lb': a['quantity_lb']} for a in allocations or []]
        req = api.PackRequest(**common, source_product=source['name'], target_product=target['name'],
            cases=payload['cases'], case_weight_lb=payload.get('case_weight_lb'),
            target_lot_code=daily['day'] if daily and bag_lb is None else payload.get('target_lot_code'),
            lot_allocations=legacy_allocations or None)
        draft = response_dict(api._pack_preview_core(cur, req, source=source, target=target, bag_lb=bag_lb))
        source_lb = draft['total_lb'] if bag_lb is None else bag_lb
        draft.update(target_product=target['name'], target_product_id=target['id'])
        if lot_split:
            draft['lot_split'] = lot_split
        primary = [{'product_id': source['id'], 'lot_id': a['lot_id'], 'quantity_lb': a['allocated_lb']}
                   for a in draft['allocations'] if a.get('lot_id')]
        if input_plan is not None:
            # Commit: the pinned plan (quantities including any shortfall) is authoritative;
            # the preview cannot see a pinned lot that is at or below zero.
            primary = [{'product_id': source['id'], 'lot_id': a['lot_id'], 'quantity_lb': a['quantity_lb']} for a in allocations]
        elif (not draft['all_lots_sufficient'] or
                abs(sum(a['quantity_lb'] for a in primary) - source_lb) > api.BALANCE_EPSILON):
            # A3b hook (R3): insufficient batch stock is not a blocker — the uncovered
            # pounds are pinned on a lot (explicit allocation, the FIFO lot that ran
            # out, or the newest lot) and flagged at commit.
            primary = a3b.pack_shortfall(cur, source, draft, bool(allocations), primary, kosher_tier=a12.tier(target) if a12.tier(target)==a12.EXTRA else None)
        if abs(sum(a['quantity_lb'] for a in primary) - source_lb) > api.BALANCE_EPSILON:
            fail('INPUT_PLAN_CHANGED', f'{source["name"]} allocations do not add up to {api._fmt_quantity(draft["total_lb"])} lb; prepare again.')
        for ingredient in draft.get('add_in_ingredients', []):
            requirements[ingredient['ingredient_id']] = ingredient['needed_lb']
        if input_plan is None:
            input_plan = primary + choose_inputs(api, cur, requirements, {}, batch=target, kosher_override=kosher_override)
        requirements[source['id']] = source_lb
        a12.require_sources(cur, target, [i['lot_id'] for i in primary])
        draft['transaction_kosher_downgrade'] = a12.downgrade(cur, target, [i['lot_id'] for i in primary])
        req.case_weight_lb = draft['case_weight_lb']
        # Freeze FIFO source choices for the shared posting core too.
        req.lot_allocations = [api.PackLotAllocation(lot_code=lot(api, cur, a['lot_id'], source['id'])['lot_code'],
                              quantity_lb=a['quantity_lb']) for a in primary]
        output_product, output_code = target, draft['output_lot_code']
        options = {'source': source, 'target': target, 'input_plan': input_plan}
        specification = {'requirements': requirements, 'output_lb': draft['total_lb'],
                         'case_weight_lb': draft['case_weight_lb']}
        if daily:
            draft['daily_pack'] = specification['daily_pack'] = daily
            if bag_lb is not None:
                options['bag_lb'] = bag_lb
    elif action == 'adjust':
        closing = payload.get('resolves_shortage_ids') or []
        if closing:
            # Shortage rows first, then the lot: the resolve route's lock order.
            code = a3b.resolve_reason(cur, 'adjust', payload['reason_code'], note=payload.get('note'),
                                      delta_lb=payload['delta_lb'], destination_exempt=True,
                                      held_reason=held_reason)['code']
            a3b.shortages_closed_by_count(cur, payload['lot_id'], closing, code, lock)
        pair_id = payload.get('paired_lot_id')
        if pair_id is not None and not stock_by_hand.live_at(cur):
            stock_by_hand.fail('PAIRED_MOVE_UNAVAILABLE', 'Paired lot moves are not enabled. Nothing was recorded.', 'Los movimientos pareados no están habilitados. No se registró nada.')
        if pair_id is not None and lock:
            cur.execute('SELECT id FROM lots WHERE id=ANY(%s) ORDER BY id FOR UPDATE', ([payload['lot_id'], pair_id],))
        if lock:
            wrong_lot.lock_lots(cur, payload['lot_id'], payload.get('other_lot_id'), entry_id=payload.get('wrong_entry_id'))
        current = lot(api, cur, payload['lot_id'], payload.get('product_id'), lock)
        if closing:
            # Again under the lot lock: no shortage opened meanwhile, no negative count.
            a3b.shortages_closed_by_count(cur, current['id'], closing, code,
                                          new_balance_lb=float(current['on_hand_lb']) + float(payload['delta_lb']))
        count = stock_counts.fill(cur, payload, current) if payload.get('counted_lb') is not None else None   # 116
        p = product(api, cur, current['product_id'], lock)
        products.append(p)
        # A3b hook (R2/R3): fixed-list reason, no covering an open shortage, review facts.
        # Migration 096: a removal names where the stock went (and the sales order, for
        # stock that shipped). A shortage-closing count and a pre-096 hold are exempt.
        reason = a3b.resolve_reason(cur, 'adjust', payload['reason_code'], note=payload.get('note'), delta_lb=payload['delta_lb'],
                                    sales_order_id=payload.get('sales_order_id'), destination_exempt=bool(closing) or held,
                                    held_reason=held_reason, counted=count is not None)
        immediate = a3b.destination_rules(cur)
        # 118: "Wrong lot used" records both lots in one entry, whichever side the person started from.
        two_lots = wrong_lot.active(cur)
        wrong_lot.require_fields(cur, reason['code'], payload.get('other_lot_id'), payload.get('wrong_entry_id'), on=two_lots)
        planned, delta, used = None, payload['delta_lb'], None
        if two_lots and pair_id is None and reason['code'] == wrong_lot.REASON:
            planned = wrong_lot.plan(api, cur, p, current['id'], delta, other_lot_id=payload.get('other_lot_id'),
                                     entry_id=payload.get('wrong_entry_id'))
            if planned['recorded'] and planned['used']:
                # From here on the entry is told from the lot that gets the pounds back.
                delta = planned['lb']
                current, used = (lot(api, cur, planned[side]['id'], p['id'], lock) for side in ('recorded', 'used'))
        paired = None
        if pair_id is not None:
            paired = stock_by_hand.validate_pair(api, cur, p, current['id'], pair_id, payload['delta_lb'], reason['code'], reason['note'])
        if paired is None and planned is None and reason['code'] == 'wrong_lot' and payload['delta_lb'] > 0:
            stock_by_hand.addition(cur, p['id'], current['id'], payload['delta_lb'], reason='wrong_lot')
        if paired is None and planned is None:      # 118: a wrong-lot correction is never blocked
            a3b.refuse_cover_up(cur, 'adjust', p['id'], current['id'], payload['delta_lb'], closing)
        count_to = round(float(current['on_hand_lb']) + float(payload['delta_lb']), 4) if closing else None
        stock_by_hand.addition(cur, p['id'], current['id'], payload['delta_lb'], count_to=count_to, reason=reason['code'], paired=paired is not None or planned is not None)
        req = api.AdjustRequest(**common, product_name=p['name'], lot_code=current['lot_code'],
            adjustment_lb=delta, reason=reason['label_en'], reason_es=payload.get('reason_es') or reason['label_es'])
        api.validate_bilingual(req.reason, req.reason_es, 'reason')
        warning = api.check_private_label_merge(p['name'], p.get('label_type') or 'house', req.reason, req.adjustment_lb)
        if warning:
            fail('PRIVATE_LABEL_MERGE', warning)
        draft = {'product_id': p['id'], 'product_name': p['name'], 'lot_id': current['id'],
                 'lot_code': current['lot_code'], 'current_quantity_lb': current['on_hand_lb'],
                 'delta_lb': req.adjustment_lb, 'new_balance_lb': float(current['on_hand_lb']) + req.adjustment_lb,
                 'reason_code': reason['code'], 'reason': reason, 'reason_es': req.reason_es, 'note': reason['note'],
                 'resolves_shortage_ids': closing,
                 'attachment_ref': payload.get('attachment_ref'),
                 'correction_review': a3b.correction_review(api, 'adjust', p, req.adjustment_lb,
                                                            book_balance_before=current['on_hand_lb'], reason_code=reason['code'],
                                                            immediate=immediate)}
        if 'destination' in reason:
            draft['destination'] = reason['destination']
        if count:
            draft['count'] = count
        if draft['new_balance_lb'] < 0:
            draft['balance_warning'] = f'{p["name"]} lot {current["lot_code"]} will have negative inventory ({api._fmt_quantity(draft["new_balance_lb"])} lb).'
        options = {'product': p, 'lot_id': payload['lot_id'], 'reason_code': reason['code'],
                   'note': reason['note'] if stock_by_hand.live_at(cur) else a3b.destination_note(reason), 'count_to': count_to, 'paired_lot_id': pair_id,
                   'sales_order_id': payload.get('sales_order_id'), 'held_reason': held_reason}
        if count:
            options['counted'] = float(payload['counted_lb'])
        if planned:
            options.update(lot_id=current['id'], wrong=planned)
            draft['wrong_lot'] = wrong_lot.facts(planned)
            if used:
                draft['move'] = wrong_lot.move(planned)
        if paired:
            draft['move'] = dict(restored_lot_id=current['id'], restored_lot_code=current['lot_code'],
                restored_before_lb=current['on_hand_lb'], restored_after_lb=draft['new_balance_lb'],
                used_lot_id=pair_id, used_lot_code=paired['lot_code'], used_before_lb=paired['on_hand_lb'],
                used_after_lb=float(paired['on_hand_lb'])-req.adjustment_lb, lb=req.adjustment_lb)
        specification = {'product_id': p['id'], 'lot_id': current['id'], 'delta_lb': req.adjustment_lb}
        if paired:
            specification['paired_lot_id'] = pair_id
        if used:
            specification['used_lot_id'] = used['id']
    elif action == 'found':
        p = product(api, cur, payload['product_id'], lock)
        products.append(p)
        # A3b hook (R2/R3): fixed-list reason (the note is `notes`), no found stock
        # for a product with an open shortage, 500 lb review.
        stock_by_hand.require_paired_move(cur, p['id'], payload['quantity'], payload['reason_code'])
        reason = a3b.resolve_reason(cur, 'found', payload['reason_code'], note=payload.get('notes') or payload.get('notes_es'),
                                    delta_lb=payload['quantity'], held_reason=held_reason)
        stock_by_hand.require_paired_move(cur, p['id'], payload['quantity'], reason['code'])
        a3b.refuse_cover_up(cur, 'found', p['id'], None, payload['quantity'])
        fields = {k: v for k, v in payload.items()
                  if k not in ('specification', 'input_plan', 'existing_output_lot_id', 'attachment_ref')}
        fields['reason_code'] = reason['code']
        req = api.AddFoundInventoryRequest(**fields)
        # A worker's note is evidence in its original language; no translation
        # is required to record a found count. Both fields remain unchanged.
        output_code = req.lot_code
        if not output_code:
            prefix = api.get_plant_now().strftime('%y-%m-%d') + '-FOUND-'
            output_code = f'{prefix}{api.next_lot_sequence(cur, prefix + "%"):03d}'
        output_product = p
        draft = {'product_id': p['id'], 'product_name': p['name'], 'quantity': req.quantity,
                 'uom': req.uom, 'lot_code': output_code, 'reason_code': req.reason_code, 'reason': reason,
                 'notes': req.notes, 'notes_es': req.notes_es, 'found_location': req.found_location,
                 'estimated_age': req.estimated_age, 'suspected_supplier': req.suspected_supplier,
                 'attachment_ref': payload.get('attachment_ref'),
                 'correction_review': a3b.correction_review(api, 'found', p, req.quantity, uom=req.uom, reason_code=reason['code'],
                                                            immediate=a3b.destination_rules(cur))}
        oats_notice = kosher_oats.found_notice(cur, p)   # migration 103: found Oats are Regular, said here
        if oats_notice:
            draft['oats_found_notice'] = oats_notice
        options = {'reason_code': reason['code'], 'held_reason': held_reason}
        specification = {'product_id': p['id'], 'quantity_lb': req.quantity}
    else:
        fail('TICKET_ACTION_UNAVAILABLE', 'FL cannot prepare this action. Check the entry type and reopen its form.',
             message_es='FL no puede preparar esta acción. Revisa el tipo de entrada y abre de nuevo el formulario.')

    # Product/formula changes that alter the promised quantities need a fresh draft.
    # Balance-only changes are allowed if all exact pinned inputs remain sufficient.
    if output_product:
        specification['kosher_tier'] = a12.tier(output_product)
    specification = json.loads(json.dumps(specification, cls=api.DecimalSafeEncoder))
    if 'specification' in payload and specification != payload['specification']:
        fail('INPUT_PLAN_CHANGED', 'The product or recipe changed the draft quantities; prepare again.')
    states = []
    seen_products = {p['id'] for p in products}
    for pid in sorted(requirements):
        if pid not in seen_products:
            products.append(product(api, cur, pid, lock))
    totals = {}
    for item in sorted(input_plan or [], key=lambda i: i['lot_id']):
        current = lot(api, cur, item['lot_id'], item['product_id'], lock)
        totals[item['product_id']] = totals.get(item['product_id'], 0) + item['quantity_lb']
        states.append(current)
    if any(abs(totals.get(pid, 0) - qty) > api.BALANCE_EPSILON for pid, qty in requirements.items()):
        fail('INPUT_PLAN_CHANGED', 'The ingredient amounts no longer match the recipe. Prepare a new draft and check each amount.',
             message_es='Las cantidades de ingredientes ya no coinciden con la receta. Prepara otro borrador y revisa cada cantidad.')
    # A3b hook (R3): the shortfall is measured against the balances just read —
    # at commit under FOR UPDATE — and posted + flagged instead of blocking.
    if action in ('make', 'pack'):
        if action == 'make' and staging.active(cur):
            draft['shortages'] = staging.shortages(cur, input_plan, states, a3b, occurred_at)
            present = {r["lot_id"] for r in staging.layers(cur, occurred_at)}
            draft["unstaged_lots"] = [s["lot_code"] for s in states if s["id"] not in present]
            draft['suggested_lot_pids'] = sorted(set(draft.get('suggested_lot_pids', [])) - staging.tracked(cur))
        else:
            draft['shortages'] = a3b.shortfalls(input_plan, states)
        if action == 'make' and lock and oat_bran.eligible(p, cur):
            pair = oat_bran.identities(cur, p)
            manually_changed = {s['ingredient_product_id'] for s in substitutions}
            excluded_inputs = {i['ingredient_id'] for i in draft.get('excluded_ingredients', [])}
            # Formula entry: bran pounds the worker entered post and flag the
            # shortage like any other ingredient (Blubber, 2026-11-02).
            entered = formula_state is not None and pair is not None and pair[0]['id'] in formula_state['line_pids']
            if pair and not entered and pair[0]['id'] not in manually_changed and pair[1]['id'] not in excluded_inputs and any(
                    shortage['product_id'] == pair[0]['id'] and shortage['needed_lb'] > shortage['on_hand_lb'] + api.BALANCE_EPSILON
                    for shortage in draft['shortages']):
                fail('INPUT_PLAN_CHANGED', 'The reviewed oat bran is no longer available; prepare again to use extra oats.')
    if action == 'adjust':
        states.append(current)
        if used:
            states.append(used)
    if output_product:
        output_code = api.normalize_lot_code_input(output_code)
        api._validate_lot_code_twin(cur, output_product['id'], output_code)
        cur.execute('SELECT id FROM lots WHERE product_id=%s AND lot_code=%s', (output_product['id'], output_code))
        existing = cur.fetchone()
        if payload.get('existing_output_lot_id') and (not existing or existing['id'] != payload['existing_output_lot_id']):
            fail('LOT_IDENTITY_CHANGED', f'{output_product["name"]} lot {output_code} no longer matches the prepared lot; prepare again.')
        draft['lot_exists'] = bool(existing)
        draft['output_lot_id'] = existing['id'] if existing else None
        if existing:
            a12.output_matches(cur, existing['id'], output_product)
            if action in ('make', 'found') and a12.tier(output_product)==a12.EXTRA:
                fail('KOSHER_NEW_BATCH_LOT_REQUIRED', 'This extra-kosher entry needs its own lot. Choose a new lot and confirm its kosher status.',
                     message_es='Esta entrada extra kosher necesita su propio lote. Elige un lote nuevo y confirma su condición kosher.')
            states.append(lot(api, cur, existing['id'], output_product['id'], lock))
            if action == 'found' and stock_by_hand.live_at(cur):
                if reason['code'] == 'missing_receipt':
                    stock_by_hand.fail('LOT_CODE_TAKEN', 'Use Found as a new lot, or Receive this delivery.', 'Usa Encontrado como lote nuevo, o Recibe esta entrega.', 409)
                stock_by_hand.addition(cur, output_product['id'], existing['id'], req.quantity, reason=reason['code'])
        if action == 'pack':
            req.target_lot_code = output_code
        else:
            req.lot_code = output_code
    draft['input_plan'] = [dict(item, lot_code=next(s['lot_code'] for s in states if s['id'] == item['lot_id']))
                           for item in input_plan or []]
    # A5 hook: validate actual lot evidence without changing stock policy.
    if action in ('make', 'pack'):
        input_plan, draft['blockers'] = a5.validate_plan(
            api, cur, input_plan or [], states, payload.get('lot_confirmations'), commit=lock,
            allow_different_lot=action == 'make',
            # Output A12 approval still happens before post. Unknown regular
            # inputs stay regular; only extra-kosher input identity is refused.
            different_lot_product_ids={current['id'] for current in products
                if current['id'] in requirements and a12.tier(current) != a12.EXTRA
                and not any(state['product_id'] == current['id'] and a12.tier(state) == a12.EXTRA
                            for state in states)})
        draft['input_plan'] = input_plan
        options['input_plan'] = input_plan
        if action == 'make':
            draft['lot_confirmation_group'] = a5.confirmation_group(api, cur, input_plan)
        if formula_state:
            draft['formula_entry'] = formula.draft_block(api, cur, p, req.batches, formula_state, requirements, input_plan,
                                                         substitutions, auto_substitutions,
                                                         weighed_output_lb=draft.get('weighed_output_lb'),
                                                         batch_output_lb=draft.get('batch_output_lb'), coconut=coconut, at=occurred_at)
            draft['blockers'] = formula_state['blockers'] + draft['blockers']
        # Kosher oats guard (101): the worker's own picks and the pack source. A refusal
        # is a draft blocker (Override offered); at commit it is raised.
        if action == 'make':
            subject, violations = p, kosher_oats.plan_violations(cur, p, input_plan)
        else:
            subject = target
            violations = [v for v in [kosher_oats.pack_source_violation(cur, source, target)] if v]
            violations += kosher_oats.plan_violations(cur, target, [i for i in input_plan if i['product_id'] != source['id']])
        # Card 02.5 (105): wrong oats in a kosher-oats batch save and hold; no blocker.
        held, violations = kosher_oats.split(cur, violations)
        if held:
            draft['kosher_hold'] = lot_holds.draft_warning(held)
        if action == 'pack':
            # 105: packing a held batch is allowed; the packed lot is held too. Say so first.
            carried = lot_holds.carry_warning(cur, [i['lot_id'] for i in input_plan or []
                                                    if i.get('product_id') == source['id']])
            if carried:
                draft['pack_hold'] = carried
        draft['blockers'] = draft['blockers'] + kosher_oats.blockers(violations, subject, kosher_override, lock=lock)
        notice = kosher_oats.draft_notice(violations, kosher_override)
        if notice:
            draft['kosher_override'] = notice
        if kosher_override:
            options['kosher_override'] = kosher_override
    if action == 'found':
        a5.identity_draft(api, cur, payload, draft)
    if output_product:
        draft.update(a12.fields(output_product))
        if action in ('make', 'found') and a12.tier(output_product)==a12.EXTRA:
            draft['kosher_approval'] = {'required': True, 'message': "HELD until Michael approves from his own signed-in device; nothing posts before approval."}
    if action in ('make', 'pack'):
        draft['note'] = payload.get('note')
    if action == 'pack':
        # Coconut batch yield rule (110): settle named batch lots; replaces within-limit shortages.
        batch_yield.plan(api, cur, source, payload, input_plan, states, draft, lock=lock)
    state = {'products': products, 'lots': states, 'specification': specification}
    return draft, state, req, options, occurred_at, time_source, specification, input_plan


def post(api, cur, action, validated, payload, request, ticket_id, receipt_number, require_new_lot):
    if action == 'update_supplier_lot':
        import supplier_lot_tickets
        return supplier_lot_tickets.post(api, cur, validated, payload, request, ticket_id, receipt_number)
    if action == 'move_lot':
        return a5.post_move(api, cur, payload, request, ticket_id, receipt_number)
    draft, _, req, options, occurred_at, source, _, _ = validated
    if action == 'make' and any(i.get('lot_exception') for i in draft['input_plan']):
        draft['input_plan'] = a5.materialize_exception_inputs(api, cur, draft['input_plan'], ticket_id)
        options['input_plan'] = draft['input_plan']
        # Unmatched physical lots start at zero; ordinary shortage policy applies
        # to the actual unresolved trace lot, never to the FIFO suggestion.
        states = [lot(api, cur, i['lot_id'], i['product_id'], True) for i in draft['input_plan']]
        draft['shortages'] = a3b.shortfalls(draft['input_plan'], states)
    if action == 'found':
        req.performed_by = api._operator_id(request)
    if action in ('make', 'pack'):
        options['note'] = payload.get('note')
    if action in ('make', 'pack', 'found'):
        options['require_new_lot'] = require_new_lot
    response = response_dict(getattr(api, f'_{action}_commit_core')(
        cur, req, request, occurred_at, source, ticket_id=ticket_id, receipt_number=receipt_number, **options))
    if draft.get('daily_pack'):
        response['daily_pack'] = draft['daily_pack']
    # A5 hook: evidence is atomic with the ledger and saved receipt.
    if action in ('make', 'pack'):
        actor = api.request_actor(request)
        a5.record_confirmations(cur, response['transaction_id'], draft['input_plan'], actor['id'] if actor else None)
        response['input_plan'] = draft['input_plan']
        if action == 'make':
            response['lot_exceptions'] = a5.record_lot_exceptions(
                cur, response['transaction_id'], draft['input_plan'], ticket_id=ticket_id,
                receipt_number=receipt_number, actor_id=actor['id'] if actor else None)
            a5.record_substitutions(cur, response['transaction_id'], payload, actor['id'] if actor else None)
            if draft.get('coconut_choice'):
                coconut_choice.record(cur, response['transaction_id'], draft['coconut_choice'], draft['input_plan'],
                                      actor['id'] if actor else None)
                response['coconut_choice'] = draft['coconut_choice']
            if draft.get('formula_entry'):
                formula.record(cur, response['transaction_id'], draft['formula_entry'], actor['id'] if actor else None)
                # Spec D6: the review facts travel on the saved receipt for the weekly view.
                response['ingredient_review'] = draft['formula_entry']['review']
            response['substitutions'] = draft['substitutions']
            response['exclusion_reason_code'] = draft['exclusion_reason_code']
        if action == 'pack' and draft.get('batch_yield'):
            response['batch_yield'] = batch_yield.record(api, cur, request, response['transaction_id'], draft['batch_yield'])
        # A3b hook (R3): shortage flag + SHORTAGE exception in the posting transaction.
        response['shortages'] = a3b.record_shortages(
            cur, response['transaction_id'], draft.get('shortages'), ticket_id=ticket_id,
            receipt_number=receipt_number, action=action, actor_id=actor['id'] if actor else None)
        # A3b hook (§5 R3): a positive adjust by the same actor within 30 min before this
        # make/pack on an ingredient it consumes is tagged pre_make_adjust (070).
        response['pre_make_adjusts'] = a3b.record_pre_make_adjusts(
            cur, response['transaction_id'], draft['input_plan'], ticket_id=ticket_id, receipt_number=receipt_number,
            action=action, actor_id=actor['id'] if actor else None, operator_id=api._operator_id(request))
    if action == 'pack':
        response['lot_id'] = response['output_lot_id']
    elif action == 'found':
        a5.record_identity(cur, payload, response, ticket_id, receipt_number)
        # A9: the balance the found stock was added to, read at commit like adjust's
        # `new_balance_lb` (the shift summary shows lot_on_hand before/after per receipt).
        response['new_balance_lb'] = api.lot_on_hand(cur, response['lot_id'])
    elif action == 'adjust':
        response['lot_id'] = draft['lot_id']
        if payload.get('resolves_shortage_ids'):
            # Cutover reset: the counted correction closes the lot's named shortages.
            response['shortages_closed'] = a3b.close_shortages_by_count(
                api, cur, request, payload['resolves_shortage_ids'], response, ticket_id=ticket_id,
                receipt_number=receipt_number, book_before_lb=draft['current_quantity_lb'])
    if action == 'found':
        response['found_location'] = draft.get('found_location')
    if action in ('adjust', 'found'):
        # A3b hook (R2): the review facts travel on the receipt for the weekly view.
        response['reason_code'] = draft['reason_code']
        response['correction_review'] = dict(draft['correction_review'], attachment_ref=draft.get('attachment_ref'))
        if draft.get('count'):
            response['count'] = draft['count']           # 116: expected, counted, difference
        if 'destination' in draft:
            # Migration 096: where removed stock went, on the receipt.
            response['destination'] = draft['destination']
    return response


def wrong_lot_warnings(cur, payload, draft, warnings):
    """118: both sides are in this one entry, what goes on the review list, and the possible second
    half of a correction already recorded. Notes only: that last one takes the place of the duplicate
    question for a one-sided entry, so nothing has to be ticked and nothing is refused."""
    info, moved = draft.get('wrong_lot'), draft.get('move')
    if payload.get('counted_lb') is None:
        repeated = wrong_lot.second_half(cur, draft['product_id'], payload['lot_id'], payload['delta_lb'])
        if repeated:
            warnings = [repeated] + [w for w in warnings if moved or w['code'] != 'POSSIBLE_DUPLICATE']
    if info:
        notes = wrong_lot.warnings(info, moved, None if moved else draft['new_balance_lb'])
        if info.get('holds_on'):        # 119: what goes on hold after it is saved
            held = wrong_lot_holds.draft_warning(cur, info, draft['product_id'], payload.get('wrong_entry_id'))
            notes += [held] if held else []
        warnings = notes + warnings
    return warnings


def duplicates(cur, action, payload, draft):
    """Match effective posted ledger values, any actor, within the design window."""
    pid = payload.get('target_product_id') or payload.get('product_id') or draft.get('product_id')
    if action == 'make':
        quantity = draft.get('total_output_lb')
    elif action == 'pack':
        quantity = draft.get('total_lb')
    else:
        quantity = payload.get('delta_lb', payload.get('quantity'))
    if pid is None or quantity is None:
        return []
    # Match PostgreSQL numeric(14,4), including fractional yield calculations.
    quantity = Decimal(str(quantity)).quantize(Decimal('0.0001'), rounding=ROUND_HALF_UP)
    kind = action if action in ('make', 'pack') else 'adjust'
    minutes = 45 if action in ('make', 'pack') else 120
    # Legacy packs have no cases column; their writer stores the immutable case
    # count in this anchored note prefix. Ticket packs have an explicit payload.
    cur.execute('''SELECT t.id,raw.receipt_number,t.operator_id,
                   EXTRACT(EPOCH FROM (clock_timestamp()-t.created_at))/60 AS minutes_ago
        FROM ledger_current_transactions t JOIN transactions raw ON raw.id=t.id
        LEFT JOIN write_tickets wt ON wt.id=raw.ticket_id
        WHERE t.type=%s AND t.effective_status='posted'
          AND t.created_at >= clock_timestamp()-%s*interval '1 minute'
          AND EXISTS (SELECT 1 FROM ledger_current_transaction_lines l
                      WHERE l.transaction_id=t.id AND l.product_id=%s AND (%s IS NULL OR l.lot_id=%s))
          AND ((%s='pack' AND COALESCE(wt.payload->>'cases',
                    substring(raw.notes FROM '^Pack ([0-9]+) cases of '))=%s)
            OR (%s<>'pack' AND (SELECT SUM(l.quantity_lb) FROM ledger_current_transaction_lines l
                WHERE l.transaction_id=t.id AND l.product_id=%s AND (%s IS NULL OR l.lot_id=%s))=%s))
        ORDER BY t.created_at DESC,t.id DESC LIMIT 1''',
        (kind, minutes, pid, payload.get('lot_id'), payload.get('lot_id'), action,
         str(payload.get('cases')), action, pid, payload.get('lot_id'), payload.get('lot_id'), quantity))
    row = cur.fetchone()
    if not row:
        return []
    cur.execute("""SELECT p.name,
                   array_agg(DISTINCT lot.lot_code ORDER BY lot.lot_code)
                       FILTER (WHERE lot.lot_code IS NOT NULL) AS lot_codes
                   FROM ledger_current_transaction_lines l JOIN products p ON p.id=l.product_id
                   LEFT JOIN lots lot ON lot.id=l.lot_id
                   WHERE l.transaction_id=%s AND l.product_id=%s GROUP BY p.name""", (row['id'], pid))
    previous = cur.fetchone()
    codes = ', '.join(previous['lot_codes'] or [])
    label = f'{previous["name"]} (lots {codes})' if codes else previous['name']
    label_es = f'{previous["name"]} (lotes {codes})' if codes else previous['name']
    ago = max(0, int(row['minutes_ago']))
    ref = row['receipt_number'] or f'transaction {row["id"]} (legacy; no receipt number)'
    return [{'code': 'POSSIBLE_DUPLICATE', 'requires_ack': True,
             'message': f'A matching {action} for {label} was posted {ago} minutes ago as {ref} by {row["operator_id"]}.',
             'message_es': f'Una operación similar para {label_es} se registró hace {ago} {"minuto" if ago == 1 else "minutos"} como {ref} por {row["operator_id"]}.',
             'refs': {'transaction_id': row['id'], 'receipt_number': row['receipt_number'],
                      'operator_id': row['operator_id'], 'minutes_ago': ago}}]
