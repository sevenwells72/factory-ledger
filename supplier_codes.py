"""Every supplier lot number recorded on one CNS lot (card B21).

One delivery can carry several supplier lots on one CNS lot. `lots.supplier_lot_code`
then stays empty and the numbers are rows of `lot_supplier_codes`. Stock on such a lot
is pooled: screens list every number, and never name one of them as the lot's own.
Read only.
"""

PLACEHOLDERS = ('', 'N/A', 'NA', 'UNKNOWN')
MAX_CODES = 20


def missing(code):
    return (code or '').strip().upper() in PLACEHOLDERS


def by_lot(cur, lot_ids):
    """{lot_id: [number, ...]} in the order recorded; lots without extra numbers are left out."""
    ids = sorted({i for i in lot_ids if i is not None})
    if not ids:
        return {}
    cur.execute('SELECT lot_id, supplier_lot_code FROM lot_supplier_codes WHERE lot_id=ANY(%s) ORDER BY lot_id, id', (ids,))
    out = {}
    for row in cur.fetchall():
        code = (row['supplier_lot_code'] or '').strip()
        listed = out.setdefault(row['lot_id'], [])
        if not missing(code) and code.casefold() not in {c.casefold() for c in listed}:
            listed.append(code)
    return {lot_id: codes for lot_id, codes in out.items() if codes}


def listed(entries):
    """'A, B' for a draft, a receipt or a line of the shift summary; None when no number is known."""
    codes = []
    for entry in entries or []:
        code = (entry.get('supplier_lot_code') or '').strip()
        if not missing(code) and code.casefold() not in {c.casefold() for c in codes}:
            codes.append(code)
    return ', '.join(codes) or None


def refuse_bad(entries, fail):
    """Receive: each number once, none blank, and no more than a label sheet holds."""
    codes = [(e.get('supplier_lot_code') or '').strip() for e in entries]
    if len(codes) > MAX_CODES:
        fail(422, 'TOO_MANY_SUPPLIER_LOTS', f'List at most {MAX_CODES} supplier lots on one delivery.',
             f'Escribe como máximo {MAX_CODES} lotes del proveedor en una entrega.')
    # A number may repeat for two suppliers on one commingled receipt, never for the same one.
    seen = set()
    for entry, code in zip(entries, codes):
        key = (entry.get('supplier_id'), code.casefold())
        if not missing(code) and key in seen:
            fail(422, 'DUPLICATE_SUPPLIER_LOT', f'Supplier lot {code} is listed twice.',
                 f'El lote del proveedor {code} está dos veces.')
        seen.add(key)


def gather(single, entries, shipper_id=None, shipper_name=None):
    """(single number, entries) to post: with a list, the lot has no number of its own, and
    a single number sent beside the list joins it instead of naming the pooled lot. The same
    number from another supplier on the list is another lot, so the single one is kept too."""
    if not entries:
        return single, entries
    single, shipper = (single or '').strip(), ' '.join((shipper_name or '').split()).casefold()

    def same(entry):
        name = ' '.join((entry.get('supplier_name') or '').split()).casefold()
        return ((entry.get('supplier_lot_code') or '').strip().casefold() == single.casefold()
                and entry.get('supplier_id') in (None, shipper_id) and (not name or not shipper or name == shipper))

    if not missing(single) and not any(same(e) for e in entries):
        entries = [{'supplier_lot_code': single}] + list(entries)
    return None, entries


def _who(code, supplier_id, supplier_name):
    return ((code or '').strip().casefold(), supplier_id, ' '.join((supplier_name or '').split()).casefold())


def _same_lot(a, b):
    """The same number from the same supplier; by name where an older row has no supplier id."""
    if a[0] != b[0]:
        return False
    if a[1] is not None and b[1] is not None:
        return a[1] == b[1]
    return not a[2] or not b[2] or a[2] == b[2]


def _one_to_one(have, new):
    """Each recorded supplier lot pairs with one of the new ones and none is left over, so one
    older row without a supplier never stands for the same number from two suppliers."""
    taken = {}

    def place(i, tried):
        for j, entry in enumerate(new):
            if j not in tried and _same_lot(have[i], entry):
                tried.add(j)
                if j not in taken or place(taken[j], tried):
                    taken[j] = i
                    return True
        return False
    return len(have) == len(new) and all(place(i, set()) for i in range(len(have)))


def same_numbers(cur, lot_id, entries):
    """False when the lot already carries other supplier lots than this delivery: a lot's
    numbers are added once, so another delivery or a corrected list needs a new lot. The
    same number from two suppliers is two supplier lots."""
    cur.execute('SELECT supplier_lot_code, supplier_id, supplier_name FROM lot_supplier_codes WHERE lot_id=%s', (lot_id,))
    recorded = [_who(*(r[k] for k in ('supplier_lot_code', 'supplier_id', 'supplier_name')))
                for r in cur.fetchall() if not missing(r['supplier_lot_code'])]
    cur.execute('SELECT supplier_lot_code, supplier_id FROM lots WHERE id=%s', (lot_id,))
    own = cur.fetchone()
    if not recorded and (not entries or missing(own['supplier_lot_code'])):
        return not entries or own['supplier_lot_code'] is None      # an ordinary lot: the single-number check decides
    have = recorded or [_who(own['supplier_lot_code'], own['supplier_id'], None)]
    new = [_who(*(e.get(k) for k in ('supplier_lot_code', 'supplier_id', 'supplier_name'))) for e in entries or []]
    return _one_to_one(have, new)
