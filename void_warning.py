"""Void screen: what would go below zero, and which entries still use the stock.

Michael's decision of 2026-12-18 (issues 463 and 465): warn, never refuse, undo no
other entry automatically, leave the calculation alone. This module only reads.
"""
import logging

logger = logging.getLogger(__name__)

CODE = 'VOID_LATER_ENTRIES'
LISTED = 12
ORDER = {'ship': 0, 'pack': 1, 'make': 2}
NAMES = {'ship': ('Ship', 'Enviar'), 'pack': ('Pack', 'Empacar'), 'make': ('Make', 'Producir'),
         'adjust': ('Correction', 'Corrección'), 'receive': ('Receive', 'Recibir')}


def _lb(value):
    return f'{round(float(value), 2):,.2f}'.rstrip('0').rstrip('.')


def _find(api, cur, transaction_id):
    cur.execute('SELECT type FROM transactions WHERE id=%s', (transaction_id,))
    row = cur.fetchone()
    if not row:
        return None
    going = [transaction_id]
    if row['type'] == 'pack':
        # A pack's yield differences are voided with it (110): count them as going too.
        import batch_yield
        going += list(batch_yield.linked_to_pack(cur, transaction_id))
    cur.execute(f"""
        WITH gone AS (SELECT tl.lot_id, SUM(tl.quantity_lb) AS net FROM {api.POSTED_LINES} tl
                      WHERE tl.transaction_id = ANY(%s) AND tl.lot_id IS NOT NULL GROUP BY tl.lot_id)
        SELECT g.lot_id, l.lot_code, p.name AS product, g.net,
               (SELECT COALESCE(SUM(x.quantity_lb), 0) FROM {api.POSTED_LINES} x WHERE x.lot_id = g.lot_id) AS now_lb
        FROM gone g JOIN lots l ON l.id = g.lot_id JOIN products p ON p.id = l.product_id
        WHERE g.net > 0 ORDER BY l.lot_code, g.lot_id""", (going,))
    lots = [{'lot_id': r['lot_id'], 'lot_code': r['lot_code'], 'product': r['product'],
             'after_lb': round(float(r['now_lb']) - float(r['net']), 4)} for r in cur.fetchall()]
    lots = [lot for lot in lots if lot['after_lb'] < -0.0001]
    if not lots:
        return None
    cur.execute(f"""
        SELECT t.id AS transaction_id, t.type, t.receipt_number, -SUM(tl.quantity_lb) AS used_lb
        FROM {api.POSTED_LINES} tl JOIN transactions t ON t.id = tl.transaction_id
        WHERE tl.lot_id = ANY(%s) AND tl.transaction_id <> ALL(%s)
        GROUP BY t.id, t.type, t.receipt_number HAVING SUM(tl.quantity_lb) < 0""",
        ([lot['lot_id'] for lot in lots], going))
    entries = sorted(({'transaction_id': r['transaction_id'], 'type': r['type'],
                       'receipt_number': r['receipt_number'], 'used_lb': round(float(r['used_lb']), 4)}
                      for r in cur.fetchall()),
                     key=lambda e: (ORDER.get(e['type'], 3), -e['transaction_id']))
    return lots, entries


def _words(lots, entries, lang):
    es = lang == 1
    below = '; '.join(
        (f"{lot['product']}, lote {lot['lot_code']}: {_lb(lot['after_lb'])} lb" if es
         else f"{lot['product']}, lot {lot['lot_code']}: {_lb(lot['after_lb'])} lb") for lot in lots)
    def one(entry):
        name = NAMES.get(entry['type'], (entry['type'], entry['type']))[lang]
        number = entry['receipt_number'] or ('entrada #' if es else 'entry #') + str(entry['transaction_id'])
        return f"{name} {number} ({_lb(entry['used_lb'])} lb)"
    shown = ', '.join(one(e) for e in entries[:LISTED])
    more = len(entries) - LISTED
    if more > 0:
        shown += f' y {more} más' if es else f' and {more} more'
    if es:
        text = f'Si anulas esta entrada ahora, este inventario quedaría bajo cero: {below}.'
        if entries:
            text += f' Estas entradas todavía usan ese inventario: {shown}.'
        return (text + ' Anula en este orden: primero Enviar, luego Empacar, luego Producir.'
                ' Puedes registrar esta anulación de todos modos. FL no cambia ninguna otra entrada por su cuenta.')
    text = f'If you void this entry now, this stock would go below zero: {below}.'
    if entries:
        text += f' These entries still use that stock: {shown}.'
    return (text + ' Void in this order: Ship first, then Pack, then Make.'
            ' You can still record this void. FL does not change any other entry by itself.')


def check(api, cur, transaction_id):
    """The warning for a void draft, or None. Never raises: a void is never refused because of it."""
    cur.execute('SAVEPOINT void_warning')
    try:
        found = _find(api, cur, transaction_id)
        cur.execute('RELEASE SAVEPOINT void_warning')
    except Exception:
        logger.exception('VOID_WARNING failed transaction=%s', transaction_id)
        cur.execute('ROLLBACK TO SAVEPOINT void_warning')
        cur.execute('RELEASE SAVEPOINT void_warning')
        return None
    if not found:
        return None
    lots, entries = found
    return dict(code=CODE, requires_ack=False, message=_words(lots, entries, 0), message_es=_words(lots, entries, 1),
                lots=lots, entries=entries[:LISTED], more_entries=max(0, len(entries) - LISTED))
