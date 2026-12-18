"""Every supplier lot number recorded on one CNS lot (card B21).

One delivery can carry several supplier lots on one CNS lot. `lots.supplier_lot_code`
then stays empty and the numbers are rows of `lot_supplier_codes`. Stock on such a lot
is pooled: screens list every number, and never name one of them as the lot's own.

Supplier lot numbers never refuse a delivery (owner, 2026-12-16): a repeated number counts
once, and a delivery on a lot that is already there adds the numbers the lot did not have.
"""

import logging
import re
from functools import lru_cache
import unicodedata

import psycopg2
import psycopg2.errors

import supplier_joins

logger = logging.getLogger(__name__)
PLACEHOLDERS = ('', 'N/A', 'NA', 'UNKNOWN')
# Words older lots carry in place of a number. Never a supplier lot; a number that only
# begins with one of them (MULTIPLE-7, N/A-4471B) is a real number.
WORDS = ('MULTIPLE', 'N/A - FOUND INVENTORY',
         # What the screens print when there is no number. Receive stores nothing for that choice
         # (`no_supplier_lot`), but the words can have been typed into the number box.
         'NO LOT ON LABEL', 'NO SUPPLIER LOT NUMBER FOUND',
         'SIN LOTE EN LA ETIQUETA', 'NO SE ENCONTRÓ NÚMERO DE LOTE DEL PROVEEDOR')


def missing(code):
    return (code or '').strip().upper() in PLACEHOLDERS


def no_number(code):
    """Blank, a placeholder or one of the older words, exactly: nothing a screen may show as a supplier lot."""
    return missing(code) or ' '.join((code or '').split()).upper().rstrip('. ') in WORDS


# Words that stand for "no supplier lot", compared as letters and digits only. One list:
# the supplier lot correction ticket refuses them, and no lot is confirmed by one (132).
PLACEHOLDER_CODES = frozenset({'NA', 'UNKNOWN', 'UNIDENTIFIED', 'NONE', 'NULL', 'TBD',
                               'PENDING', 'NOTAVAILABLE', 'NOTAPPLICABLE'})


def _plain(code):
    """Letters and digits only, upper case, accents dropped."""
    text = unicodedata.normalize('NFKD', code or '')
    return re.sub(r'[^A-Z0-9]', '', ''.join(c for c in text if not unicodedata.combining(c)).upper())


def not_a_number(code):
    """Nothing that can prove a lot (132): what `no_number` refuses, a placeholder word (TBD, NONE,
    PENDING ...), or a value whose letters-and-digits form has no digit from 1 to 9: `?`, `-`,
    `0`, `000`, and every word without a digit (LOT, LOT NO, N, X, SEE BOL, NO LOT, SIN LOTE, SAME,
    NINGUNO). A supplier lot number made of letters only is refused too: FL cannot tell it from a
    word, and refusing only means the lot is confirmed by its CNS code.
    The pick list keeps `no_number` (it shows what is on file), and the supplier lot correction
    ticket keeps its own rule (`PLACEHOLDER_CODES`): neither changes with this."""
    plain = _plain(code)
    return no_number(code) or plain in PLACEHOLDER_CODES or not re.search(r'[1-9]', plain)


_LOOK_ALIKE = str.maketrans('OIL', '011')


@lru_cache(maxsize=8192)
def _forms(code):
    plain = _plain(code)
    found = {plain}
    for word in ('LOTE', 'LOT'):
        if plain.startswith(word):
            rest = plain[len(word):]
            found.add(rest)
            for more in ('NUMBER', 'NUMERO', 'NUM', 'NO', 'N'):
                if rest.startswith(more):
                    found.add(rest[len(more):])
    if re.match(r'L\d', plain):
        found.add(plain[1:])
    # Prefixes are read before the look-alike letters are folded, so LOT and L still mean what they say.
    return frozenset(form.translate(_LOOK_ALIKE).lstrip('0') or '0' for form in found if form)


def forms(code):
    """Every folded form of a supplier lot number, for the question "could these two be the same
    number on two bags?" (132). Two numbers count as the same when they share ANY form. Folding
    more is the cautious direction: it only makes the number refuse to prove a lot.
      1. letters and digits only, case and accents ignored      4471-B, 4471 b, 4471B.  -> 4471B
      2. a leading LOT or LOTE is also tried without it          LOT 4471B, Lote: 4471B  -> 4471B
      3. after LOT/LOTE, a leading NUMBER, NUMERO, NUM, NO or N is also tried without it
                                                                 LOT NO 4471B, LOTE NUM. 4471B
      4. a leading L before a digit is also tried without it     L#4471B, L4471B         -> 4471B
      5. the letter O reads as zero, the letters I and L as one  447IB, 447lB -> 4471B; 44O1 -> 4401
      6. leading zeros are dropped from every form               04471B, O4471B          -> 4471B
    A different letter or digit anywhere else is a different number: 4471B, 4471C, 4471, 44710B
    and B4471 share no form.
    Known limits, NOT recognised as the same number: other prefixes (BATCH, LT, S/L), a word after
    the number, a pallet suffix (4471B/2), zeros inside the number (4471B and 44071B), and
    look-alike letters of other alphabets."""
    return set(_forms(code or ''))


def same_number(a, b):
    return bool(_forms(a or '') & _forms(b or ''))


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


def once(entries):
    """Each supplier lot once, in the order typed: the same number from the same supplier typed
    twice is one lot, with the pounds added up. The same number from two suppliers is two lots."""
    out = {}
    for entry in entries or []:
        key = _who(entry)
        if missing(entry.get('supplier_lot_code')) or key not in out:
            out[key if key not in out else (key, len(out))] = dict(entry)
            continue
        kept = out[key]
        pounds = [e['quantity_lb'] for e in (kept, entry) if e.get('quantity_lb') is not None]
        notes = [n for n in dict.fromkeys((kept.get('notes'), entry.get('notes'))) if n]
        if pounds:
            kept['quantity_lb'] = sum(pounds)
        if notes:
            kept['notes'] = '; '.join(notes)
    return list(out.values())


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


def _who(entry):
    """One supplier lot: the number and its supplier, by name only where no supplier id is known."""
    supplier = entry.get('supplier_id') or ' '.join((entry.get('supplier_name') or '').split()).casefold()
    return (entry.get('supplier_lot_code') or '').strip().casefold(), supplier


def _is_number(code):
    """Older lots can carry words instead of a number: MULTIPLE, N/A - FOUND INVENTORY."""
    return not missing(code) and not code.strip().upper().startswith(('MULTIPLE', 'N/A'))


def join(cur, lot_id, code, entries, supplier_id=None, supplier_name=None):
    """A delivery on a lot that is already there: (single number, numbers to add, pooled).

    Nothing is refused and no number is lost. When the lot or the delivery has a list, the lot is
    pooled: its own number, if it had one, moves to the list, and the delivery's numbers are added
    to the list unless they are on it already (pounds or a note are always kept). A word such as
    MULTIPLE is no supplier lot: it stays where it is and never enters the list. Two single
    numbers are not handled here: the older single-number check decides. The caller holds the lot."""
    supplier_joins.query(cur, 'SELECT supplier_lot_code, fl_supplier_id(supplier_id) AS supplier_id, supplier_name FROM lot_supplier_codes WHERE lot_id=%s', (lot_id,))
    recorded = [dict(r) for r in cur.fetchall()]
    if not recorded and not entries:
        return code, None, False
    supplier_joins.query(cur, '''SELECT l.supplier_lot_code, fl_supplier_id(l.supplier_id) AS supplier_id, s.name AS supplier_name
                   FROM lots l LEFT JOIN suppliers s ON s.id=fl_supplier_id(l.supplier_id) WHERE l.id=%s''', (lot_id,))
    own = dict(cur.fetchone())
    new = list(entries or [])
    if not new and not missing(code):
        new = [{'supplier_lot_code': code, 'supplier_id': supplier_id, 'supplier_name': supplier_name}]
    if _is_number(own['supplier_lot_code']):
        if not recorded and {_who(e) for e in new} <= {_who(own)}:
            return own['supplier_lot_code'], None, False        # the lot's own number again
        cur.execute('INSERT INTO lot_supplier_codes (lot_id, supplier_lot_code, supplier_name, supplier_id) VALUES (%s,%s,%s,%s)',
                    (lot_id, own['supplier_lot_code'], own['supplier_name'], own['supplier_id']))
        cur.execute('UPDATE lots SET supplier_lot_code=NULL WHERE id=%s', (lot_id,))
        recorded.append(own)
    known = {_who(r) for r in recorded}
    return None, [e for e in new if _who(e) not in known or e.get('quantity_lb') or e.get('notes')], True


def has_list(cur, lot_id):
    cur.execute('SELECT 1 FROM lot_supplier_codes WHERE lot_id=%s LIMIT 1', (lot_id,))
    return cur.fetchone() is not None


def for_pick_list(cur, lot_ids):
    """{lot_id: what a pick list shows beside the CNS lot code} (B54). Display and search only.

    {'kind': 'supplier', 'code': X}   one supplier lot number, exactly as recorded;
    {'kind': 'pooled', 'codes': [..]} several numbers on one CNS lot: all listed, none named as the lot's own;
    {'kind': 'no_lot'}                the Receive entry on file says "No lot on label".
    A lot with no supplier lot information is left out: nothing is shown and nothing is made up.
    Only PLACEHOLDERS and WORDS, exactly, are no number; anything else is shown as recorded,
    also a number that begins with N/A or MULTIPLE.
    A lot that other lots were merged into (`lots.merged_into_lot_id`) holds their stock too:
    their supplier lots count as well. One label is shown only when every lot in the merge has
    the same single number from the same supplier (one supplier lot as `_who` sees it: the same
    number from two suppliers is two lots). Otherwise it is pooled: all known numbers, with
    `others_not_recorded` when a merged lot has no number on file, `several_suppliers` when the
    one number comes from more than one supplier, and `supplier_not_recorded` when the supplier
    of a merged lot is not on file, so the lots cannot be shown to be the same. A lot marked unidentified is not
    proof of "No lot on label": a blank or UNKNOWN number and found stock are marked the same way.
    Only the choice itself counts, as the delivery's own committed entry stores it
    (`no_supplier_lot` on the receive ticket), while that delivery still stands.

    The list never depends on this: on a database without these tables or columns the answer is {}."""
    ids = sorted({i for i in lot_ids if i is not None})
    if not ids:
        return {}
    cur.execute('SAVEPOINT supplier_pick_list')
    try:
        out = _pick_list(cur, ids)
    except (psycopg2.errors.UndefinedTable, psycopg2.errors.UndefinedColumn) as error:
        cur.execute('ROLLBACK TO SAVEPOINT supplier_pick_list')
        cur.execute('RELEASE SAVEPOINT supplier_pick_list')
        logger.warning('Supplier lots left off the pick list (database is missing a table or column): %s', error)
        return {}
    cur.execute('RELEASE SAVEPOINT supplier_pick_list')
    return out


def _pick_list(cur, ids):
    # Each requested lot with every lot merged into it, directly or through another merge.
    supplier_joins.query(cur, """WITH RECURSIVE m AS (
            SELECT id AS survivor, id AS member FROM lots WHERE id=ANY(%s)
            UNION SELECT m.survivor, l.id FROM lots l JOIN m ON l.merged_into_lot_id=m.member)
        SELECT m.survivor, l.id, l.supplier_lot_code, l.lot_type, fl_supplier_id(l.supplier_id) AS supplier_id
        FROM m JOIN lots l ON l.id=m.member
        ORDER BY m.survivor, l.id<>m.survivor, l.id""", (ids,))
    groups = {}
    for row in cur.fetchall():
        groups.setdefault(row['survivor'], []).append(row)
    several, out, merged = by_lot(cur, [r['id'] for rows in groups.values() for r in rows]), {}, set()

    def numbers(lot):
        own = (lot['supplier_lot_code'] or '').strip()
        codes = [] if no_number(own) else [own]
        for code in several.get(lot['id'], []):     # by_lot already leaves the placeholders out
            if not no_number(code) and code.casefold() not in {c.casefold() for c in codes}:
                codes.append(code)
        return codes, len(codes) > 1 or lot['id'] in several or lot['lot_type'] == 'commingled'

    for survivor, members in groups.items():
        found = [numbers(lot) for lot in members]
        codes = []
        for mine, _ in found:
            codes += [c for c in mine if c.casefold() not in {k.casefold() for k in codes}]
        unknown = len(members) > 1 and any(not mine for mine, _ in found)
        if len(members) > 1:
            merged.add(survivor)     # never "No lot on label" for stock of several lots
        if not codes:
            continue
        if len(codes) > 1 or unknown or any(pooled for _, pooled in found):
            out[survivor] = {'kind': 'pooled', 'codes': codes, **({'others_not_recorded': True} if unknown else {})}
        elif len(members) > 1 and any(lot['supplier_id'] is None for lot in members):
            # The supplier of a merged lot is not on file: nothing shows these are one supplier lot.
            out[survivor] = {'kind': 'pooled', 'codes': codes, 'supplier_not_recorded': True}
        elif len(members) > 1 and len({_who(lot) for lot in members}) > 1:
            # One number, but not one supplier lot: two suppliers can print the same number.
            out[survivor] = {'kind': 'pooled', 'codes': codes, 'several_suppliers': True}
        else:
            out[survivor] = {'kind': 'supplier', 'code': codes[0]}
    rest = [i for i in ids if i not in out and i not in merged]
    if rest:
        # From the lots' own receive lines to their tickets: lot_id, transaction id and ticket id are indexed.
        cur.execute("""SELECT DISTINCT tl.lot_id
            FROM transaction_lines tl
            JOIN transactions raw ON raw.id=tl.transaction_id AND raw.type='receive'
            JOIN ledger_current_transactions t ON t.id=raw.id AND t.effective_status='posted'
            JOIN write_tickets w ON w.id=raw.ticket_id
            WHERE tl.lot_id=ANY(%s) AND tl.quantity_lb>0
              AND w.action='receive' AND w.status='committed' AND w.payload->>'no_supplier_lot'='true'""", (rest,))
        for row in cur.fetchall():
            out[row['lot_id']] = {'kind': 'no_lot'}
    return out


# 132, cautious choice pending the owner's answer: while ANOTHER lot of the product has no supplier
# lot number on file, a number on a bag cannot prove which lot the bag is from (the bag could be
# from that lot). Switch it off here; `unidentified_lots` is the only place that decides it.
BLOCK_ON_UNIDENTIFIED = True


def _unidentified(mark):
    """True for a lot whose supplier lot number FL does not know: nothing on file (blank, UNKNOWN,
    TBD ...) or merged stock where some of the numbers were not recorded. A lot received as
    "No lot on label" is known to have none and is not unidentified."""
    if mark is None:
        return True
    if mark['kind'] == 'supplier':
        return not_a_number(mark['code'])
    return mark['kind'] == 'pooled' and bool(mark.get('others_not_recorded'))


def _numbers(mark):
    codes = [mark['code']] if mark['kind'] == 'supplier' else mark.get('codes') or []
    return [code for code in codes if not not_a_number(code)]


def _survey(cur, product_ids):
    """{product_id: {lot_id: mark or None}} for every lot of the products that still exists (not merged)."""
    ids = sorted({i for i in product_ids if i is not None})
    if not ids:
        return {}
    cur.execute("SELECT id, product_id FROM lots WHERE product_id=ANY(%s) AND status IS DISTINCT FROM 'merged'", (ids,))
    product_of = {row['id']: row['product_id'] for row in cur.fetchall()}
    marks = for_pick_list(cur, list(product_of))
    out = {}
    for lot_id, product_id in product_of.items():
        out.setdefault(product_id, {})[lot_id] = marks.get(lot_id)
    return out


def unidentified_lots(cur, product_id, *, except_lot=None, lots=None):
    """Ids of the OTHER lots of the product that have no supplier lot number on file (see `_unidentified`).
    Empty when the rule is switched off."""
    if not BLOCK_ON_UNIDENTIFIED:
        return set()
    if lots is None:
        lots = _survey(cur, [product_id]).get(product_id, {})
    return {lot_id for lot_id, mark in lots.items() if lot_id != except_lot and _unidentified(mark)}


def unidentified_words(cur, lot_ids, limit=3):
    """('A, B, C and 2 more', 'A, B, C y 2 más'): the CNS codes of the lots that stop the method, for the refusal."""
    cur.execute('SELECT lot_code FROM lots WHERE id=ANY(%s) ORDER BY lot_code, id', (sorted(lot_ids),))
    codes = [row['lot_code'] for row in cur.fetchall()]
    shown, more = ', '.join(codes[:limit]), len(codes) - limit
    return (shown + (f' and {more} more' if more > 0 else ''), shown + (f' y {more} más' if more > 0 else ''))


def confirmable(cur, product_ids):
    """{lot_id: number} for the lots a person may confirm by the supplier lot number on the bag
    (owner, 2026-12-17): the lot is one supplier lot by the `for_pick_list` rule (never pooled,
    merged-pooled, "No lot on label" or a placeholder word), no other lot of the same product
    carries that number in any folded form (`forms`), and no other lot of the product is without
    a supplier lot number on file (`unidentified_lots`).

    Every lot of the product that still exists counts, also one with no stock left: a bag of
    an emptied lot can still stand in the warehouse, so its number is never proof of another lot.
    A lot merged into another is counted through the lot that holds its stock.
    Each number is folded once, into one map from form to the lots that carry it (this runs under
    the plant locks at Record).
    Read-only. On a database without the supplier lot tables the answer is {} (nothing confirmable)."""
    out = {}
    for product_id, lots in _survey(cur, product_ids).items():
        carriers = {}
        for lot_id, mark in lots.items():
            for code in _numbers(mark) if mark else ():
                for form in _forms(code):
                    carriers.setdefault(form, set()).add(lot_id)
        without = unidentified_lots(cur, product_id, lots=lots)
        for lot_id, mark in lots.items():
            if not mark or mark['kind'] != 'supplier' or not_a_number(mark['code']):
                continue
            if without - {lot_id}:
                continue
            if all(carriers[form] == {lot_id} for form in _forms(mark['code'])):
                out[lot_id] = mark['code']
    return out


def lots_carrying(cur, product_id, number):
    """How many lots of the product carry this supplier lot number in any folded form (see `forms`)."""
    lots = _survey(cur, [product_id]).get(product_id, {})
    wanted = _forms(number or '')
    return sum(any(wanted & _forms(code) for code in _numbers(mark)) for mark in lots.values() if mark)
