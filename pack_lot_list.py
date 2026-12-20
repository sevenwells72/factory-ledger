"""Pack from a list of source lots with no pounds per lot (cards 04.3 / 04.5, build list B07).

Owner decision (card 04.3): at the end of the day Arturo enters the product, the
cases and the list of baking dates (pouches) or deliveries (graham crumb repack).
He does not type pounds per date; FL works out the total from cases x case size.

FL spreads that total over the listed lots. Every listed lot gets a share, so every
listed lot is tied to the packed lot for recall (review of PR 269). The rule:

  * a listed lot with nothing on the books (0 or less) still takes an equal share,
    total / number of listed lots; that drives it short, and the A3b shortage path
    flags it at Record, as for any short pack;
  * the rest is split over the lots that have stock in proportion to what each has
    on the books (posted lines only), in whole hundredths of a pound; the rounding
    remainder goes to the lot with the most stock;
  * if those lots hold less than the rest, each gives all it has and the shortfall
    goes on the newest listed lot (latest received/made date, then highest id),
    which is flagged the same way;
  * if no listed lot has stock, the total is split equally over all of them.
  * every listed lot gets at least 0.01 lb (taken off the biggest shares), and a
    total too small for that (under 0.01 lb per listed lot) is refused;
  * a total finer than 0.01 lb keeps its last fraction on the biggest share, so the
    shares add up to exactly cases x pounds per case.

The amounts are FL's estimate, not weighed, and the draft says so.

The split is computed once at prepare and frozen in the ticket's input plan, so
the posting core sees ordinary explicit allocations (no posting change). The draft
marks it as FL's split, not a weighed amount (`lot_split`).
"""
from fastapi import HTTPException



def _fail(code, en, es):
    raise HTTPException(422, {'error_code': code, 'message': en, 'message_es': es})


def case_weight(payload, target):
    weight = payload.get('case_weight_lb') or float(target.get('case_size_lb') or 0)
    if not weight or weight <= 0:
        raise HTTPException(400, f"Case weight required. Product '{target['name']}' has no case_size_lb set. "
                                 "Provide case_weight_lb parameter to override.")
    return float(weight)


def _newest(lots):
    return max(lots, key=lambda lot: (str(lot.get('made_at') or ''), lot['lot_id']))['lot_id']


def _even(total, ids, last):
    """total (whole hundredths) split equally over ids; the remainder goes on `last`."""
    each = {lot_id: total // len(ids) for lot_id in ids}
    each[last] += total - sum(each.values())
    return each


def too_small(total_lb, count):
    """True when the total cannot give every listed lot at least 0.01 lb."""
    return int(float(total_lb) * 100 + 1e-6) < count


def spread(total_lb, lots):
    """lots: [{'lot_id', 'on_hand', 'made_at'?}] in the order listed.
    Returns ([{'lot_id','quantity_lb'}] for every listed lot, in the order listed,
    ids of listed lots with nothing on the books).

    Worked in whole hundredths of a pound so the shares always add up to the total
    exactly and every listed lot gets at least 0.01 lb. A total finer than 0.01 lb
    (cases x an odd case weight) keeps its last fraction on the lot with the biggest
    share, so the plan adds up to the very total the Pack preview works out."""
    exact = float(total_lb)
    total = int(exact * 100 + 1e-6)                 # whole hundredths
    fraction = round(exact - total / 100, 6)        # what is finer than 0.01 lb (0 for ordinary case weights)
    if total < len(lots):
        raise ValueError('total too small for the listed lots')
    newest = _newest(lots)
    # Under half a hundredth of a pound on the books counts as nothing (it would round to 0.00).
    empty = [lot['lot_id'] for lot in lots if round(float(lot['on_hand']), 2) <= 0]
    stocked = [(lot['lot_id'], float(lot['on_hand']) * 100) for lot in lots if lot['lot_id'] not in empty]
    if not stocked:
        shares = _even(total, [lot['lot_id'] for lot in lots], newest)
    else:
        shares = {}
        if empty:
            reserve = int(round(total * len(empty) / len(lots)))
            shares = _even(reserve, empty, _newest([lot for lot in lots if lot['lot_id'] in empty]))
        rest = total - sum(shares.values())
        have = sum(on_hand for _, on_hand in stocked)
        if have <= rest:
            for lot_id, on_hand in stocked:
                shares[lot_id] = int(round(on_hand))
            shares[newest] += total - sum(shares.values())
        else:
            for lot_id, on_hand in stocked:
                shares[lot_id] = int(round(rest * on_hand / have))
            biggest = max(stocked, key=lambda s: (s[1], s[0]))[0]
            shares[biggest] += total - sum(shares.values())
    # Every listed lot keeps at least 0.01 lb, so it is never posted as a 0.00 (or a
    # backwards) line and stays tied to the packed lot. What that takes comes off the
    # biggest shares, never below 0.01 lb each. The total is at least 0.01 lb per lot
    # (checked above), so there is always enough to take from.
    owed = 0
    for lot_id, share in shares.items():
        if share < 1:
            owed += 1 - share
            shares[lot_id] = 1
    for lot_id in sorted(shares, key=lambda i: (-shares[i], i)):
        if owed <= 0:
            break
        give = min(shares[lot_id] - 1, owed)
        shares[lot_id] -= give
        owed -= give
    top = max(shares, key=lambda lot_id: (shares[lot_id], lot_id))
    rows = [{'lot_id': lot['lot_id'],
             'quantity_lb': round(shares[lot['lot_id']] / 100 + (fraction if lot['lot_id'] == top else 0), 6)}
            for lot in lots]
    return rows, empty


def oldest_first(total_lb, lots):
    """Coconut batch yield rule (110) with "This finishes the batch" ticked: the batches
    were packed one after the other, so each older listed batch gives everything it has
    on the books and the newest takes the rest (and any over-pack). The older batches
    then finish with nothing left over; the newest stays open (batch_yield).

    Same guarantees as spread(): every listed lot at least 0.01 lb, the shares add up to
    exactly the total, a lot with nothing on the books still gets 0.01 lb and is listed.
    Returns the same ([{'lot_id','quantity_lb'}] in the order listed, empty ids)."""
    exact = float(total_lb)
    total = int(exact * 100 + 1e-6)
    fraction = round(exact - total / 100, 6)
    if total < len(lots):
        raise ValueError('total too small for the listed lots')
    newest = _newest(lots)
    empty = [lot['lot_id'] for lot in lots if round(float(lot['on_hand']), 2) <= 0]
    older = sorted((lot for lot in lots if lot['lot_id'] != newest),
                   key=lambda lot: (str(lot.get('made_at') or ''), lot['lot_id']))
    shares = {lot['lot_id']: 1 for lot in lots}     # 0.01 lb each, set aside first
    left = total - len(lots)
    for lot in older:
        take = min(max(int(round(float(lot['on_hand']) * 100)) - 1, 0), left)
        shares[lot['lot_id']] += take
        left -= take
    shares[newest] += left
    rows = [{'lot_id': lot['lot_id'],
             'quantity_lb': round(shares[lot['lot_id']] / 100 + (fraction if lot['lot_id'] == newest else 0), 6)}
            for lot in lots]
    return rows, empty


def allocations(api, cur, payload, source, target, lot_row, finishing_batches=False):
    """Turn payload['source_lot_ids'] into explicit allocations (prepare only).

    finishing_batches: a coconut batch product (migration 110) with "This finishes the
    batch" ticked; the split is oldest-first instead of by book stock."""
    ids = list(payload.get('source_lot_ids') or [])
    if payload.get('lot_allocations'):
        _fail('PACK_LOTS_AMBIGUOUS', 'List the source lots OR type pounds for each lot, not both. Nothing was recorded.',
              'Lista los lotes de origen O escribe las libras de cada lote, no ambos. No se registró nada.')
    if len(set(ids)) != len(ids):
        _fail('DUPLICATE_LOT_SELECTION', 'A source lot is listed twice. List each lot once and check the total pounds.', 'Hay un lote de origen repetido. Incluye cada lote una sola vez y revisa el total de libras.')
    # The same total the Pack preview works out (cases x pounds per case), so the plan always adds up to it.
    total = int(payload['cases']) * case_weight(payload, target)
    if too_small(total, len(ids)):
        _fail('PACK_TOTAL_TOO_SMALL',
              f'{total:g} lb is too little to split over {len(ids)} lots (each listed lot needs at least 0.01 lb). '
              'List fewer lots, or type the pounds for each lot. Nothing was recorded.',
              f'{total:g} lb es muy poco para repartir entre {len(ids)} lotes (cada lote listado necesita al menos 0.01 lb). '
              'Lista menos lotes, o escribe las libras de cada lote. No se registró nada.')
    lots = []
    for lot_id in ids:
        row = lot_row(api, cur, lot_id, source['id'])
        on_hand = api.lot_on_hand(cur, row['id'])
        cur.execute('SELECT coalesce(received_at, created_at) AS made_at FROM lots WHERE id=%s', (row['id'],))
        lots.append({'lot_id': row['id'], 'lot_code': row['lot_code'], 'on_hand': on_hand,
                     'made_at': cur.fetchone()['made_at']})
    rows, empty = (oldest_first if finishing_batches else spread)(total, lots)
    codes = {lot['lot_id']: lot['lot_code'] for lot in lots}
    note = {'rule': 'oldest_first' if finishing_batches else 'by_book_stock', 'estimate': True, 'listed_lot_ids': ids, 'total_lb': round(total, 4),
            'split': [dict(r, lot_code=codes[r['lot_id']]) for r in rows],
            'no_stock_lot_codes': [codes[i] for i in empty]}
    return rows, note


def warning(note):
    """A plain draft note naming the split as an estimate (and any listed lot with nothing on the books)."""
    parts = ', '.join(f"{r['lot_code']} {r['quantity_lb']:g} lb" for r in note['split'])
    if note.get('rule') == 'oldest_first':
        en = (f'FL split {note["total_lb"]:g} lb over the listed batches oldest first: each older batch gives its full '
              f'recorded amount and the newest takes the rest: {parts}. These amounts are an estimate, not weighed.')
        es = (f'FL repartió {note["total_lb"]:g} lb entre los lotes listados del más viejo al más nuevo: cada lote anterior '
              f'aporta toda su cantidad registrada y el más nuevo aporta el resto: {parts}. Estas cantidades son un estimado, no se pesaron.')
    else:
        en = (f'FL split {note["total_lb"]:g} lb over the listed lots based on the stock recorded for each lot: {parts}. '
              'These amounts are an estimate, not weighed.')
        es = (f'FL repartió {note["total_lb"]:g} lb entre los lotes listados según las existencias registradas de cada lote: {parts}. '
              'Estas cantidades son un estimado, no se pesaron.')
    if note['no_stock_lot_codes']:
        names = ', '.join(note['no_stock_lot_codes'])
        en += f' No stock is recorded for {names}. FL still assigns a share to keep the lot traceable and shows a shortage.'
        es += f' No hay existencias registradas para {names}. FL de todos modos asigna una parte para poder rastrear el lote y muestra un faltante.'
    return {'code': 'PACK_LOT_SPLIT', 'requires_ack': False, 'message': en, 'message_es': es}
