"""A delivery refused because of its FL lot code: what does not match, and the way forward.

The rules stay where they are (lot_confirmation, write_tickets, kosher_oats, kosher_tiers,
stock_by_hand, the lot code checks in main). This module only rewrites their refusal for a
delivery: plain English and Spanish, both values where there are two, and the mark
`receive_as_new_lot` that puts the button "Receive as a new lot" on the screen. The button
sends the same delivery again without the FL lot code; it never records anything.
(Owner, 2026-12-16.)
"""
import supplier_joins
import re

from fastapi import HTTPException
from psycopg2.extensions import TRANSACTION_STATUS_INERROR

import supplier_codes

MARK = 'receive_as_new_lot'
WAY_EN = ' You can still receive this delivery as a new lot.'
WAY_ES = ' Todavía puedes recibir esta entrega como un lote nuevo.'
# The database accepts only these codes (lots_code_format_chk, migration 047).
CODE = re.compile(r'[A-Z0-9][A-Z0-9 ./#-]{2,49}')
SPANISH_MONTH = re.compile(r'(ENE|ABR|AGO|DIC|SET) ')


def detail(code, en, es):
    return {'error_code': code, 'message': en + WAY_EN, 'message_es': es + WAY_ES, MARK: True}


def refused(value):
    """The marked refusals among the blockers of a draft or the stored reason of a ticket."""
    return [b for b in value or [] if isinstance(b, dict) and b.get(MARK)]


def check_code(code):
    """A code the database would refuse when saving is refused here, in words."""
    if not code or (CODE.fullmatch(code) and not SPANISH_MONTH.search(code)):
        return
    if CODE.fullmatch(code):
        en, es = 'Write the month in English, for example DEC.', 'Escribe el mes en inglés, por ejemplo DEC.'
    else:
        en = 'A lot code starts with a letter or a number, uses only letters, numbers, spaces and . / # - and has 3 to 50 characters.'
        es = 'Un código de lote empieza con una letra o un número, usa solo letras, números, espacios y . / # - y tiene de 3 a 50 caracteres.'
    raise HTTPException(422, detail('LOT_CODE_INVALID', f'FL cannot use the lot code {code}. {en}',
                                    f'FL no puede usar el código de lote {code}. {es}'))


def _numbers(codes, blank=False, several=False):
    """('supplier lots A, B', 'tiene los lotes del proveedor A, B') for a lot or a delivery."""
    if not codes:
        return 'no supplier lot number', 'no tiene número de lote del proveedor'
    several, listed = several or len(codes) > 1, ', '.join(codes)
    en = ('supplier lots ' if several else 'supplier lot ') + listed
    es = ('tiene los lotes del proveedor ' if several else 'tiene el lote del proveedor ') + listed
    return (en + ' and one without a number', es + ' y uno sin número') if blank else (en, es)


def _delivery(payload):
    entries = payload.get('supplier_lot_entries') or [{'supplier_lot_code': payload.get('supplier_lot_code')}]
    listed = supplier_codes.listed(entries)
    return _numbers([listed] if listed else [], several=len([e for e in entries if not supplier_codes.missing(e.get('supplier_lot_code'))]) > 1, blank=any(supplier_codes.missing(e.get('supplier_lot_code')) for e in entries))


def explain(api, cur, exc, payload, *, supplier_name=None):
    """The same refusal in plain words when it is about the FL lot code; any other is returned as it is."""
    import kosher_oats
    import kosher_tiers
    code = api.normalize_lot_code_input(payload.get('lot_code') or '')
    given = exc.detail.get('error_code') if isinstance(exc.detail, dict) else None
    if cur.connection.get_transaction_status() == TRANSACTION_STATUS_INERROR:
        return exc      # the database refused a statement: nothing more can be read here
    if not code or exc.status_code >= 500 or (isinstance(exc.detail, dict) and exc.detail.get(MARK)):
        return exc
    cur.execute('SELECT * FROM products WHERE id=%s', (payload.get('product_id'),))
    product = cur.fetchone()
    if not product:
        return exc
    name = product['name']

    def out(kind, en, es):
        return HTTPException(exc.status_code, detail(kind, en, es))

    if given is None:
        twin = api.lot_code_twin(cur, product['id'], code)
        if not twin:
            return exc
        return out('LOT_CODE_ALMOST_THE_SAME',
                   f'FL already has lot {twin["lot_code"]} of {name}. The lot code {code} is almost the same, so FL cannot use it.',
                   f'FL ya tiene el lote {twin["lot_code"]} de {name}. El código de lote {code} es casi igual, así que FL no puede usarlo.')
    supplier_joins.query(cur, '''SELECT l.*, s.name AS supplier_name, m.lot_code AS merged_into
                   FROM lots l LEFT JOIN suppliers s ON s.id=fl_supplier_id(l.supplier_id) LEFT JOIN lots m ON m.id=l.merged_into_lot_id
                   WHERE l.product_id=%s AND l.lot_code=%s''', (product['id'], code))
    lot = cur.fetchone()
    if not lot:
        return exc
    en_lot, es_lot = f'FL lot {code} of {name}', f'lote FL {code} de {name}'
    new_en, new_es = _delivery(payload)
    if given == 'LOT_IDENTITY_MISMATCH':
        own = lot['supplier_lot_code']
        have_en, have_es = _numbers(supplier_codes.by_lot(cur, [lot['id']]).get(lot['id'])
                                    or ([] if supplier_codes.missing(own) else [own.strip()]))
        return out(given, f'{en_lot} has {have_en}. This delivery has {new_en}. They do not match, so this delivery cannot go into that lot.',
                   f'El {es_lot} {have_es}. Esta entrega {new_es}. No coinciden, así que esta entrega no puede entrar en ese lote.')
    if given == 'LOT_IDENTITY_REQUIRES_CORRECTION':
        return out(given, f'{en_lot} is still waiting for its supplier lot number. This delivery has {new_en}, so it cannot go into that lot.',
                   f'El {es_lot} todavía espera su número de lote del proveedor. Esta entrega {new_es}, así que no puede entrar en ese lote.')
    if given == 'LOT_SUPPLIER_MISMATCH':
        if supplier_name is None:
            cur.execute('SELECT name FROM suppliers WHERE id=%s', (payload.get('supplier_id'),))
            supplier_name = (cur.fetchone() or {}).get('name')
        return out(given, f'{en_lot} belongs to the supplier {lot["supplier_name"]}. This delivery is from {supplier_name}, so it cannot go into that lot.',
                   f'El {es_lot} es del proveedor {lot["supplier_name"]}. Esta entrega es de {supplier_name}, así que no puede entrar en ese lote.')
    if given == 'LOT_KOSHER_TIER_MISMATCH':
        ingredient = kosher_tiers.is_ingredient(product)
        tier = {'yoshon': kosher_tiers.EXTRA, 'regular': kosher_oats.REGULAR}.get(payload.get('oats_kind')) or kosher_tiers.tier(product)
        lot_is, delivery_is = kosher_tiers.label(lot['kosher_tier'], ingredient), kosher_tiers.label(tier, ingredient)
        return out(given, f'{en_lot} is {lot_is}. This delivery is {delivery_is}, so it cannot go into that lot.',
                   f'El {es_lot} es {lot_is}. Esta entrega es {delivery_is}, así que no puede entrar en ese lote.')
    if given == 'LOT_MERGED':
        into = lot['merged_into']
        return out(given, f'{en_lot} was merged into {"lot " + into if into else "another lot"} and is closed, so this delivery cannot go into it.',
                   f'El {es_lot} se unió {"al lote " + into if into else "a otro lote"} y está cerrado, así que esta entrega no puede entrar en él.')
    if given == 'LOT_CODE_TAKEN':
        return out(given, f'Another entry made {en_lot} while this draft was open, so this delivery cannot use that lot code.',
                   f'Otra entrada creó el {es_lot} mientras este borrador estaba abierto, así que esta entrega no puede usar ese código de lote.')
    if given == 'LOT_ALREADY_HAS_STOCK':      # migration 098, not switched on
        return out(given, f'{en_lot} already has stock, and every delivery gets its own lot.',
                   f'El {es_lot} ya tiene inventario, y cada entrega tiene su propio lote.')
    return exc
