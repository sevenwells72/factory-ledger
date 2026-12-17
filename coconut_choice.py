"""Macaroon or Medium Desiccated coconut in a granola Make (card A03, Michael 2026-12-16).

The two coconuts replace each other pound for pound in every granola recipe. The floor
opens whichever bag is next, so a Make starts on the coconut recorded on the previous
granola Make and the worker switches it with one tap (or by tapping a lot of the other
one). What posts is the coconut and the lots really used; the recipe is never changed,
and the recipe's coconut stays beside the run in transaction_substitutions.

Out of scope: the coconut batch products (sweetened and toasted), where the coconut IS
the product, and every make that does not go through /make/prepare.
"""
from fastapi import HTTPException

MACAROON_CODE, MEDIUM_CODE = '11013', '11014'
# What is printed on the bags; the same words in both languages.
TYPES = {MACAROON_CODE: 'MACAROON', MEDIUM_CODE: 'MEDIUM'}
REASON = 'coconut_choice'
# A granola recipe is a batch product with Granola in its name. The sweetened and
# toasted coconut batches do not have it, so they can never be switched.
GRANOLA = "%%granola%%"     # doubled: always used inside a parameterized query


def fail(code, message, message_es, status=409):
    raise HTTPException(status, {'error_code': code, 'message': message, 'message_es': message_es})


def identities(cur, product):
    """(recipe's coconut, the other one) for a granola recipe that names exactly one of them."""
    if product.get('type') != 'batch':
        return None
    cur.execute(f"""SELECT i.id,i.name,i.odoo_code,
               bool_or(bf.ingredient_product_id IS NOT NULL) AS in_recipe,
               bool_or(COALESCE(bf.exclude_from_inventory,false)) AS excluded
        FROM products i
        LEFT JOIN batch_formulas bf ON bf.ingredient_product_id=i.id AND bf.product_id=%s
        WHERE i.odoo_code=ANY(%s) AND i.type='ingredient' AND i.active IS DISTINCT FROM false
          AND EXISTS (SELECT 1 FROM products b WHERE b.id=%s AND b.name ILIKE '{GRANOLA}')
        GROUP BY i.id ORDER BY i.id""", (product['id'], list(TYPES), product['id']))
    rows = [dict(r) for r in cur.fetchall()]
    named = [r for r in rows if r['in_recipe']]
    if len(rows) != 2 or {r['odoo_code'] for r in rows} != set(TYPES) or len(named) != 1 or named[0]['excluded']:
        return None
    return named[0], next(r for r in rows if not r['in_recipe'])


def last_used(api, cur, ids):
    """The coconut on the previous granola Make (the larger amount when it used both).

    Voided Makes do not count: their lines are not in POSTED_LINES."""
    cur.execute(f"""SELECT tl.product_id,t.receipt_number,-sum(tl.quantity_lb) AS lb
        FROM {api.POSTED_LINES} tl JOIN transactions t ON t.id=tl.transaction_id
        WHERE t.type='make' AND tl.product_id=ANY(%s) AND tl.quantity_lb<0
          AND EXISTS (SELECT 1 FROM transaction_lines o JOIN products p ON p.id=o.product_id
                      WHERE o.transaction_id=t.id AND o.quantity_lb>0 AND p.type='batch' AND p.name ILIKE '{GRANOLA}')
        GROUP BY t.id,tl.product_id
        ORDER BY COALESCE(t.occurred_at,t.timestamp) DESC,t.id DESC,lb DESC,tl.product_id LIMIT 1""", (list(ids),))
    row = cur.fetchone()
    return dict(row, lb=float(row['lb'])) if row else None


def _from_line(cur, line, ids):
    """The lots decide: a line whose bags are mostly the other coconut is that coconut."""
    pounds = dict.fromkeys(ids, 0.0)
    bags = line.get('bags') or []
    cur.execute('SELECT id,product_id FROM lots WHERE id=ANY(%s)', ([b['lot_id'] for b in bags],))
    owner = {r['id']: r['product_id'] for r in cur.fetchall()}
    for bag in bags:
        if owner.get(bag['lot_id']) in pounds:      # a lot of any other product is refused in formula_entry
            pounds[owner[bag['lot_id']]] += float(bag['quantity_lb'])
    chosen = line['ingredient_product_id']
    other = next(pid for pid in ids if pid != chosen)
    return other if pounds[other] > pounds[chosen] else chosen


def apply(api, cur, product, draft, payload, overrides, *, committing=False):
    """Choose the coconut and put it in the draft's ingredients. None = the rule does not apply.

    At commit the choice comes from the signed specification, so a Make recorded by
    someone else in between never changes a draft. A draft made before this rule has no
    choice in it and keeps the recipe's coconut."""
    frozen = (payload.get('specification') or {}).get('coconut_choice') if committing else None
    if committing and not frozen:
        return None
    pair = identities(cur, product)
    wanted = payload.get('coconut_product_id')
    if not pair:
        if frozen:
            fail('INPUT_PLAN_CHANGED', 'The recipe changed; prepare again.', 'La receta cambió; prepara de nuevo.')
        if wanted is not None:
            fail('COCONUT_CHOICE_NOT_ALLOWED', 'This recipe has no coconut choice. Remove the selection and check the recipe.', 'Esta receta no permite elegir el coco. Quita la selección y revisa la receta.')
        return None
    recipe, other = pair
    ids = (recipe['id'], other['id'])
    if frozen and (frozen['recipe'] != recipe['id'] or frozen['chosen'] not in ids):
        fail('INPUT_PLAN_CHANGED', 'The recipe changed; prepare again.', 'La receta cambió; prepara de nuevo.')
    # A substitution or exclusion the worker wrote by hand for a coconut stays as written.
    if any(s[key] in ids for s in payload.get('substitutions') or [] for key in ('ingredient_product_id', 'substitute_product_id')):
        return None
    ingredient = next((i for i in draft['ingredients'] if i['ingredient_id'] == recipe['id']), None)
    if ingredient is None:
        return None
    if wanted is not None and wanted not in ids:
        fail('COCONUT_CHOICE_NOT_ALLOWED', 'Choose Macaroon or Medium Desiccated coconut.', 'Elige coco Macaroon o Medium Desiccated.')
    lines = [l for l in payload.get('ingredient_lines') or [] if l['ingredient_product_id'] in ids]
    if len(lines) > 1:
        fail('DUPLICATE_INGREDIENT_LINE', 'Coconut is listed twice. Keep one coconut line and check the pounds used.', 'El coco aparece dos veces. Deja una sola línea de coco y revisa las libras usadas.')
    picked = [pid for pid in ids if pid in overrides]
    if len(picked) > 1:
        fail('DUPLICATE_LOT_SELECTION', 'More than one coconut lot was selected. Check the label and choose one lot.', 'Elegiste más de un lote de coco. Revisa la etiqueta y elige uno.')
    last = None
    if frozen:
        chosen = frozen['chosen']
    elif lines:
        chosen = _from_line(cur, lines[0], ids)
    elif picked:
        chosen = picked[0]
    elif wanted is not None:
        chosen = wanted
    else:
        last = last_used(api, cur, ids)
        chosen = last['product_id'] if last else recipe['id']
    names = {r['id']: r['name'] for r in pair}
    if chosen != recipe['id']:
        import oat_bran_substitution as oat_bran
        stock = oat_bran.lots(api, cur, chosen, overrides.get(chosen))
        available = sum(float(l['available']) for l in stock)
        ingredient.update(ingredient_id=chosen, ingredient_name=names[chosen], available_lb=available,
                          sufficient=available >= ingredient['needed_lb'], lot_count=len(stock),
                          lots=[{'lot_code': l['lot_code'], 'available_lb': float(l['available'])} for l in stock])
        draft['all_ingredients_available'] = all(i['sufficient'] for i in draft['ingredients'])
    return {'recipe': recipe['id'], 'chosen': chosen, 'ids': ids, 'names': names,
            'types': {r['id']: TYPES[r['odoo_code']] for r in pair},
            'last_receipt': last['receipt_number'] if last else None, 'from_last': last is not None}


def partner(state):
    return next(pid for pid in state['ids'] if pid != state['chosen'])


def specification(state):
    return {'recipe': state['recipe'], 'chosen': state['chosen']}


def swap(state):
    """The recipe line as it posts: the recipe's coconut becomes the chosen one."""
    if state['chosen'] == state['recipe']:
        return []
    return [{'ingredient_product_id': state['recipe'], 'substitute_product_id': state['chosen']}]


def facts(state, requirements, standard_lb, *, on_screen):
    """What the draft and the receipt say. `on_screen`: the Make screen's card shows the choice."""
    other = next(pid for pid in state['ids'] if pid != state['recipe'])
    used = round(float(requirements.get(other, 0)), 2)
    result = {'recipe_product_id': state['recipe'], 'recipe_product_name': state['names'][state['recipe']],
              'product_id': other, 'product_name': state['names'][other], 'used_lb': used,
              'recipe_lb': round(float(standard_lb), 2), 'chosen_product_id': state['chosen'],
              'differs': used > 0.005}
    name = state['names'][state['chosen']]
    if result['differs']:
        result['message_en'] = f'{other_text(result, "en")}.'
        result['message_es'] = f'{other_text(result, "es")}.'
    if not on_screen:
        why_en = ', as on the last granola Make' if state['from_last'] else ''
        why_es = ', igual que en la última producción de granola' if state['from_last'] else ''
        result['draft_en'] = f'Coconut: {name}{why_en}. To use the other coconut, record this on the Make screen.'
        result['draft_es'] = f'Coco: {name}{why_es}. Para usar el otro coco, regístralo en la pantalla Producir.'
    return result


def review_row(fact):
    """The listed, never highlighted, review row: which coconut stood in for the recipe's."""
    return {'product_id': fact['product_id'], 'product_name': fact['product_name'], 'kind': 'coconut',
            'standard_lb': fact['recipe_lb'], 'used_lb': fact['used_lb'], 'checked_lb': fact['used_lb'],
            'difference_pct': None, 'reason_code': REASON, 'note': None,
            'substituted_for': fact['recipe_product_id'], 'recipe_product_name': fact['recipe_product_name'],
            'swap_lb': None, 'swapped_to': None, 'weekly_view': True}


def other_text(row, lang='en'):
    if lang == 'es':
        return (f"{row['product_name']} {row['used_lb']:g} lb en lugar de {row['recipe_product_name']}"
                f" (receta {row['recipe_lb']:g} lb)")
    return (f"{row['product_name']} {row['used_lb']:g} lb in place of {row['recipe_product_name']}"
            f" (recipe {row['recipe_lb']:g} lb)")


def record(cur, transaction_id, choice, plan, actor_id):
    """One append-only row when the run used the coconut the recipe does not name.

    The exact lots and pounds are the ledger lines; lot_id here is the first of them."""
    if not choice or not choice['differs']:
        return
    lot_id = next(i['lot_id'] for i in plan if i['product_id'] == choice['product_id'])
    cur.execute('''INSERT INTO transaction_substitutions
        (transaction_id,ingredient_product_id,substitute_product_id,lot_id,reason_code,note,actor_id)
        VALUES (%s,%s,%s,%s,%s,%s,%s)''',
        (transaction_id, choice['recipe_product_id'], choice['product_id'], lot_id, REASON, choice['message_en'], actor_id))
