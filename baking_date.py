"""The baking date names the batch lot and the cases packed from it (cards 04.1 and 04.2, B61, B62).

* Make: a lot code FL makes up carries the day the batch was baked, not the day it was
  entered. A typed code that carries another date gets a note on the draft.
* Pack, bulk cases: the case is stamped with the baking date and keeps the batch's lot.
  The Pack form asks for that date and finds the batch lot; a case code that is not the
  batch's code gets a note.

Notes never need a tick and never stop an entry: the code on the case is what counts.
Pouches follow their own rule (card 04.3: packing date, several baking dates), so a
multi-pack such as "12x10 OZ Case" is left alone. Read only.
"""
from datetime import date
import re

MONTHS = {m: i for i, m in enumerate(('JAN', 'FEB', 'MAR', 'APR', 'MAY', 'JUN', 'JUL', 'AUG', 'SEP', 'OCT', 'NOV', 'DEC'), 1)}
_NAMES = 'JAN(?:UARY)?|FEB(?:RUARY)?|MAR(?:CH)?|APR(?:IL)?|MAY|JUNE?|JULY?|AUG(?:UST)?|SEP(?:T|TEMBER)?|OCT(?:OBER)?|NOV(?:EMBER)?|DEC(?:EMBER)?'
_WORDS = re.compile(rf'^({_NAMES})[\s.\-]*(\d{{2}}|\d)(?:[\s,.\-]*(\d{{4}})|[\s,.\-]+(\d{{2}}))?(?![0-9])')
_BATCH = re.compile(r'^B?(\d{2})-(\d{2})-?(\d{2})(?=$|-)')
_MULTI_PACK = re.compile(r'\d\s*[x×]\s*\d', re.IGNORECASE)


def date_in_code(code, near):
    """The day a lot code names ('DEC 14 2026', 'DEC 14', 'B26-1214-001', '26-12-14-...'), or None.
    A code without a year means the year that brings it closest to `near`."""
    text = (code or '').strip().upper()
    try:
        found = _WORDS.match(text)
        if found:
            month, day, year = MONTHS[found[1][:3]], int(found[2]), found[3] or found[4]
            if year:
                return date(int(year) + (2000 if len(year) == 2 else 0), month, day)
            days = []
            for y in (near.year - 1, near.year, near.year + 1):
                try:
                    days.append(date(y, month, day))
                except ValueError:
                    pass                                # Feb 29 in another year
            return min(days, key=lambda d: abs((d - near).days)) if days else None
        found = _BATCH.match(text)
        return date(2000 + int(found[1]), int(found[2]), int(found[3])) if found else None
    except ValueError:
        return None


def code_prefix(baked):
    """B26-1214- for a batch baked on December 14, 2026."""
    return baked.strftime('B%y-%m%d-')


def is_batch(cur, product_id):
    cur.execute("SELECT type='batch' AS yes FROM products WHERE id=%s", (product_id,))
    row = cur.fetchone()
    return bool(row and row['yes'])


def bulk_case(cur, source_id, target):
    """Cases packed straight from a batch; a multi-pack of pouches is not one."""
    return is_batch(cur, source_id) and not _MULTI_PACK.search(target or '')


def lots_baked_on(cur, product_id, baked):
    """Ids of the product's lots made that day, by the Make on file or by the date in the code.
    A lot whose only Make was voided is no batch any more."""
    cur.execute("""SELECT l.id, l.lot_code, (l.created_at AT TIME ZONE 'America/New_York')::date AS created,
               EXISTS (SELECT 1 FROM ledger_current_transaction_lines tl
                       JOIN ledger_current_transactions t ON t.id=tl.transaction_id
                       WHERE tl.lot_id=l.id AND tl.quantity_lb>0 AND t.type='make'
                         AND t.effective_status='posted' AND t.business_date=%s) AS made,
               EXISTS (SELECT 1 FROM transaction_lines tl JOIN ledger_current_transactions t ON t.id=tl.transaction_id
                       WHERE tl.lot_id=l.id AND tl.quantity_lb>0 AND t.type='make')
               AND NOT EXISTS (SELECT 1 FROM ledger_current_transaction_lines tl
                       JOIN ledger_current_transactions t ON t.id=tl.transaction_id
                       WHERE tl.lot_id=l.id AND tl.quantity_lb>0 AND t.effective_status='posted') AS cancelled
        FROM lots l WHERE l.product_id=%s AND l.status IS DISTINCT FROM 'merged'""", (baked, product_id))
    return [row['id'] for row in cur.fetchall()
            if row['made'] or not row['cancelled'] and date_in_code(row['lot_code'], row['created'] or baked) == baked]


def _day(value, lang):
    if lang == 'en':
        return f"{value.strftime('%B')} {value.day}"
    months = ('enero', 'febrero', 'marzo', 'abril', 'mayo', 'junio', 'julio', 'agosto', 'septiembre',
              'octubre', 'noviembre', 'diciembre')
    return f'{value.day} de {months[value.month - 1]}'


def _note(code, en, es):
    return {'code': code, 'requires_ack': False, 'message': en, 'message_es': es}


def notes(cur, action, payload, draft, happened):
    """Notes for a Make or Pack draft; `happened` is the plant day of the entry."""
    if action == 'make':
        code = draft.get('lot_code')
        named = date_in_code(code, happened)
        if named is None or named == happened:
            return []
        return [_note('LOT_DATE_DIFFERS',
                      f'Lot {code} says {_day(named, "en")}, but this batch is entered as baked on {_day(happened, "en")}. '
                      'Check the lot and "When it happened".',
                      f'El lote {code} dice {_day(named, "es")}, pero este lote se registra como horneado el {_day(happened, "es")}. '
                      'Revisa el lote y "Cuándo ocurrió".')]
    if action != 'pack' or not bulk_case(cur, payload['source_product_id'], draft.get('target_product')):
        return []
    code = draft.get('output_lot_code')
    sources = list(dict.fromkeys(a['lot_code'] for a in draft.get('allocations') or [] if a.get('lot_code')))
    found = []
    if sources and (code or '').casefold() not in {s.casefold() for s in sources}:
        found.append(_note('CASE_LOT_DIFFERS',
                           f'The cases get lot {code}, but the batch is lot {", ".join(sources)}. '
                           'Cases keep the lot of the day they were baked.',
                           f'Los cajones llevan el lote {code}, pero el lote de producción es {", ".join(sources)}. '
                           'Los cajones conservan el lote del día en que se hornearon.'))
    elif len(sources) > 1:
        found.append(_note('CASES_FROM_SEVERAL_BATCHES',
                           f'These cases come from lots {", ".join(sources)} and all get lot {code}. '
                           'If the cases carry different dates, record one pack for each date.',
                           f'Estos cajones salen de los lotes {", ".join(sources)} y todos llevan el lote {code}. '
                           'Si los cajones tienen fechas diferentes, registra un empaque por cada fecha.'))
    return found
