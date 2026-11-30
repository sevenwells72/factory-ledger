"""Ingredient selection policy, independent of the output's kosher tier."""
from fastapi import HTTPException

REGULAR_CODE = '11032'
EXTRA_CODE = '11032-EK'


def identities(cur):
    cur.execute("SELECT id,name,odoo_code FROM products WHERE odoo_code=ANY(%s) AND type='ingredient' AND active IS DISTINCT FROM false",
                ([REGULAR_CODE, EXTRA_CODE],))
    return {r['odoo_code']: dict(r) for r in cur.fetchall()}


def recipe(cur, product, rows):
    """Route the oats line to the required ingredient before any lot suggestion.

    Other products always propose regular oats. A deliberate substitution can
    still use the other oats item and is evaluated from the actual posted inputs.
    Recipes and historical lines are never rewritten.
    """
    items = identities(cur)
    wanted = EXTRA_CODE if product.get('requires_extra_kosher_oats') else REGULAR_CODE
    oats_ids = {p['id'] for p in items.values()}
    if not any(r['ingredient_product_id'] in oats_ids for r in rows):
        return rows
    if wanted not in items:
        raise HTTPException(409, {'error_code': 'OATS_ITEM_MISSING', 'message': 'The required oats item is missing; apply migration 100 before making this recipe.'})
    result = []
    for row in rows:
        row = dict(row)
        if row['ingredient_product_id'] in oats_ids:
            row['ingredient_product_id'] = items[wanted]['id']
            if 'ingredient_name' in row:
                row['ingredient_name'] = items[wanted]['name']
        result.append(row)
    return result



def recorded_inputs(cur, plan):
    """Recorded oats behind input lots, including a shared batch packed for Setton.

    Upstream quantities are deliberately not apportioned or called physically
    verified. An owner-approved held batch is a release boundary. Reclassifying
    the ingredient is a correction, not a make/pack that used regular oats.
    """
    if not plan:
        return []
    ids = sorted({r['lot_id'] for r in plan})
    cur.execute("""WITH RECURSIVE inputs(lot_id) AS (
        SELECT unnest(%s::integer[])
        UNION
        SELECT used.lot_id FROM inputs parent
        JOIN ledger_current_transaction_lines produced ON produced.lot_id=parent.lot_id AND produced.quantity_lb>0
        JOIN ledger_current_transactions t ON t.id=produced.transaction_id AND t.effective_status='posted' AND t.type IN ('make','pack')
        JOIN ledger_current_transaction_lines used ON used.transaction_id=t.id AND used.quantity_lb<0
        WHERE NOT EXISTS (SELECT 1 FROM exceptions approved WHERE approved.lot_id=parent.lot_id
            AND approved.kind='KOSHER_ATTESTATION' AND approved.detail @> '{"posted_oats_hold":true}'::jsonb
            AND approved.resolution_kind='approved')
    ) SELECT DISTINCT l.id AS lot_id,p.odoo_code FROM inputs JOIN lots l ON l.id=inputs.lot_id
      JOIN products p ON p.id=l.product_id WHERE p.odoo_code=ANY(%s) ORDER BY l.id""",
        (ids, [REGULAR_CODE, EXTRA_CODE]))
    direct = {}
    for row in plan:
        direct[row['lot_id']] = direct.get(row['lot_id'], 0) + float(row['quantity_lb'])
    return [dict(r, quantity_lb=direct.get(r['lot_id']), inherited=r['lot_id'] not in direct) for r in cur.fetchall()]


def check_posted(api, cur, product, response, request, ticket_id, receipt_number):
    """Evaluate recorded input lineage after the real ledger debits are complete."""
    cur.execute('SELECT lot_id,-quantity_lb AS quantity_lb FROM transaction_lines WHERE transaction_id=%s AND quantity_lb<0',
                (response['transaction_id'],))
    used = recorded_inputs(cur, cur.fetchall())
    if product.get('requires_extra_kosher_oats') and any(r['odoo_code'] == REGULAR_CODE for r in used):
        import kosher_tiers
        kosher_tiers.hold_posted_oats(api, cur, product, response, request, ticket_id, receipt_number, used)
    elif not product.get('requires_extra_kosher_oats') and any(r['odoo_code'] == EXTRA_CODE for r in used):
        response.setdefault('warnings', []).append({'code': 'EXTRA_KOSHER_OATS_IN_REGULAR_PRODUCT', 'requires_ack': False,
            'message': 'Extra-kosher oats were used in a product that does not require them.',
            'message_es': 'Se usó avena extra kosher en un producto que no la requiere.'})
    return response


def preview_warnings(cur, product, plan):
    used = {r['odoo_code'] for r in recorded_inputs(cur, plan)}
    if product.get('requires_extra_kosher_oats') and REGULAR_CODE in used:
        return [{'code': 'REGULAR_OATS_REQUIRES_OWNER_APPROVAL', 'requires_ack': False,
                 'message': 'Regular oats: the entry will be recorded and the lot HELD for Michael’s approval.',
                 'message_es': 'Avena regular: la entrada se registrará y el lote quedará EN ESPERA de la aprobación de Michael.'}]
    if not product.get('requires_extra_kosher_oats') and EXTRA_CODE in used:
        return [{'code': 'EXTRA_KOSHER_OATS_IN_REGULAR_PRODUCT', 'requires_ack': False,
                 'message': 'Extra-kosher oats selected for a product that does not require them.',
                 'message_es': 'Se eligió avena extra kosher para un producto que no la requiere.'}]
    return []
