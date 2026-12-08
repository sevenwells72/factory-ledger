"""Pack from a list of source lots with no pounds per lot (cards 04.3 / 04.5, build list B07).

Owner decision (card 04.3): at the end of the day Arturo enters the product, the
cases and the list of baking dates (pouches) or deliveries (graham crumb repack).
He does not type pounds per date; FL works out the total from cases x case size.

FL spreads that total over the listed lots in proportion to what each lot has on the
books (posted lines only), so every listed lot is tied to the packed lot and none is
drawn below zero when the books cover the total. The rule:

  * share_i = total x on_hand_i / sum(on_hand), rounded to 0.01 lb; the rounding
    remainder goes to the lot with the most stock;
  * if the listed lots hold less than the total, each gives all it has and the
    shortfall goes on the newest listed lot (the A3b shortage path flags it at
    Record, as for any short pack);
  * a listed lot with nothing on the books gives nothing and the draft says so;
    if none has stock, everything goes on the newest listed lot.

The split is computed once at prepare and frozen in the ticket's input plan, so
the posting core sees ordinary explicit allocations (no posting change). The draft
marks it as FL's split, not a weighed amount (`lot_split`).
"""
from fastapi import HTTPException

STEP = 0.01


def _fail(code, en, es):
    raise HTTPException(422, {'error_code': code, 'message': en, 'message_es': es})


def case_weight(payload, target):
    weight = payload.get('case_weight_lb') or float(target.get('case_size_lb') or 0)
    if not weight or weight <= 0:
        raise HTTPException(400, f"Case weight required. Product '{target['name']}' has no case_size_lb set. "
                                 "Provide case_weight_lb parameter to override.")
    return float(weight)


def spread(total_lb, lots):
    """lots: [{'lot_id', 'on_hand'}] in the order listed. Returns [{'lot_id','quantity_lb'}]
    (lots that give nothing are left out) and the ids of listed lots that gave nothing."""
    total = round(float(total_lb), 2)
    stock = [(lot['lot_id'], max(0.0, float(lot['on_hand']))) for lot in lots]
    newest = max(lot['lot_id'] for lot in lots)
    have = sum(on_hand for _, on_hand in stock)
    shares = {}
    if have <= 0:
        shares[newest] = total
    elif have <= total:
        shares = {lot_id: round(on_hand, 2) for lot_id, on_hand in stock if on_hand > 0}
        shares[newest] = round(shares.get(newest, 0.0) + total - sum(shares.values()), 2)
    else:
        shares = {lot_id: round(total * on_hand / have, 2) for lot_id, on_hand in stock if on_hand > 0}
        biggest = max((s for s in stock if s[1] > 0), key=lambda s: (s[1], s[0]))[0]
        shares[biggest] = round(shares[biggest] + total - sum(shares.values()), 2)
    rows = [{'lot_id': lot_id, 'quantity_lb': shares[lot_id]} for lot_id, _ in stock if shares.get(lot_id, 0) > 0]
    empty = [lot_id for lot_id, _ in stock if shares.get(lot_id, 0) <= 0]
    return rows, empty


def allocations(api, cur, payload, source, target, lot_row):
    """Turn payload['source_lot_ids'] into explicit allocations (prepare only)."""
    ids = list(payload.get('source_lot_ids') or [])
    if payload.get('lot_allocations'):
        _fail('PACK_LOTS_AMBIGUOUS', 'List the source lots OR type pounds for each lot, not both. Nothing was recorded.',
              'Lista los lotes de origen O escribe las libras de cada lote, no ambos. No se registró nada.')
    if len(set(ids)) != len(ids):
        _fail('DUPLICATE_LOT_SELECTION', 'Each source lot may appear only once.', 'Cada lote de origen puede aparecer una sola vez.')
    total = round(int(payload['cases']) * case_weight(payload, target), 2)
    lots = []
    for lot_id in ids:
        row = lot_row(api, cur, lot_id, source['id'])
        lots.append({'lot_id': row['id'], 'lot_code': row['lot_code'], 'on_hand': api.lot_on_hand(cur, row['id'])})
    rows, empty = spread(total, lots)
    codes = {lot['lot_id']: lot['lot_code'] for lot in lots}
    note = {'rule': 'by_book_stock', 'listed_lot_ids': ids, 'total_lb': total,
            'split': [dict(r, lot_code=codes[r['lot_id']]) for r in rows],
            'no_stock_lot_codes': [codes[i] for i in empty]}
    return rows, note


def warning(note):
    """A plain draft note naming the split (and any listed lot with nothing on the books)."""
    parts = ', '.join(f"{r['lot_code']} {r['quantity_lb']:g} lb" for r in note['split'])
    en = f'FL split {note["total_lb"]:g} lb over the listed lots by what each has on the books: {parts}.'
    es = f'FL repartió {note["total_lb"]:g} lb entre los lotes listados según lo que cada uno tiene en libros: {parts}.'
    if note['no_stock_lot_codes']:
        names = ', '.join(note['no_stock_lot_codes'])
        en += f' Nothing on the books for {names}, so nothing was taken from it.'
        es += f' No hay nada en libros para {names}, así que no se tomó nada de ahí.'
    return {'code': 'PACK_LOT_SPLIT', 'requires_ack': False, 'message': en, 'message_es': es}
