"""Receiving Form rows and BOL photos, linked to FL receipts (migration 097;
docs/deployments/trial-recall.md).

The receiving Form's answers (Google Sheet "Receiving# (Responses)", tab
"Form Responses 1") and the BOL photos it links to in Google Drive are
INDEPENDENT EVIDENCE: this module reads them and never changes them.

Nightly (`sync`, run by scripts/receiving_form_sync.py):

  * read the tab, save each row as it was seen (a changed row is saved again as
    a new version; nothing is ever updated);
  * match each row to its FL receipt by date and product plus a lot or a unique receipt on the BOL. A clear
    match stores a link record (Form row + Drive file id) for the receipt;
  * anything else is never guessed: it goes on the owner's list
    "Receiving form row with no matching FL receipt", with the reason.

On a receipt page, "BOL photo" streams the linked photo from Drive through the
API to a signed-in, named person. No copy of a photo is stored anywhere.

READ-ONLY toward the ledger. The only statements that write are INSERTs into
three tables of migration 097 (receiving_form_sync_runs, receiving_form_rows,
receipt_bol_links), all append-only; a test pins that. Feature-module rule:
never imports main; routes reach it via `api`.
"""
from datetime import date, datetime
import hashlib
import json
import os
import re
from zoneinfo import ZoneInfo

from fastapi import Depends, HTTPException, Request
from fastapi.responses import StreamingResponse
from psycopg2.extras import Json

import google_evidence
import permissions
import resolution
import supplier_joins

PLANT_TIMEZONE = ZoneInfo('America/New_York')   # = main.PLANT_TIMEZONE
MARKER = '097_trial_recall'
SHEET_ID = '1_zHWbCa0SHlmqVFhI07qxcD9ea35T66iHMMDJIapXJs'
TAB = 'Form Responses 1'
# Form rows before this plant date are not matched or listed (same day as the
# trial recall cutoff). RECEIVING_FORM_START_DATE overrides it.
DEFAULT_START = date(2026, 11, 11)
# The Form is sometimes filled the evening of, or the morning after, the day the
# receipt is dated in FL. More than this many days apart is not a clear match.
DATE_TOLERANCE_DAYS = 1
KG_TO_LB = 2.2046226218
PRODUCT_NOT_CONFIRMED = 'not_confirmed'      # linked by lot and date; the Form wording does not confirm the product
LOT_WITHOUT_SEQUENCE = 'lot code without its sequence number'   # Form 261113DUTC = FL 26-11-13-DUTC-001
# What a BOL photo may be. Anything else is refused, never served.
HEIC_TYPES = frozenset({'image/heic', 'image/heif'})
PHOTO_TYPES = frozenset({'image/jpeg', 'image/png', 'image/webp', 'image/gif', 'image/heic', 'image/heif',
                         'application/pdf'})

PHOTO_ROUTES = frozenset({
    ('GET', '/receipts/{receipt_number}/bol-photos'),
    ('GET', '/receipts/{receipt_number}/bol-photos/{photo_id}/file'),
})
OWNER_ROUTES = frozenset({('GET', '/verification/receiving-form/unmatched')})
ROUTES = PHOTO_ROUTES | OWNER_ROUTES

# Seam for tests: what builds the read-only Google client.
client_factory = google_evidence.Client


class FormLayoutError(Exception):
    """The tab no longer has the columns this module knows. The job stops; it never guesses a column."""


# ---------------------------------------------------------------------------
# Reading a Form row. Pure functions: no database, no network.
# ---------------------------------------------------------------------------

def _header_key(text):
    return ' '.join((text or '').lower().split())


_SINGLE_COLUMNS = {
    'timestamp': lambda h: h == 'timestamp',
    'name': lambda h: h in ('name:', 'name'),
    'stickers': lambda h: 'stickers' in h,
    'lot': lambda h: 'what lot' in h,
    'truck': lambda h: h.startswith('truck condition'),
    'approved': lambda h: 'approved supplier' in h,
    'bol': lambda h: h.startswith('bol'),
    'carrier': lambda h: h.startswith('carrier'),
    'photo': lambda h: 'picture of bol' in h,
}
_REQUIRED_COLUMNS = ('timestamp', 'lot', 'bol', 'photo')
_TIMESTAMP_FORMATS = ('%m/%d/%Y %H:%M:%S', '%m/%d/%Y %H:%M', '%m/%d/%Y', '%Y-%m-%d %H:%M:%S')
_SIZE = re.compile(r'(\d[\d,]*(?:\.\d+)?)\s*([a-zA-Z]*)\.?')
_UNITS = {'lb': 'lb', 'lbs': 'lb', 'pound': 'lb', 'pounds': 'lb', 'kg': 'kg', 'kgs': 'kg', 'kilo': 'kg', 'kilos': 'kg'}
_DRIVE_ID = re.compile(r'(?:[?&]id=|/d/)([A-Za-z0-9_-]{10,200})')


def columns(header):
    """Where each known column is, found by its heading (the tabs do not share one order)."""
    found, products = {}, []
    for index, cell in enumerate(header):
        key = _header_key(cell)
        if key.startswith('name of product'):
            products.append(index)
            continue
        for field, fits in _SINGLE_COLUMNS.items():
            if fits(key):
                if field in found:
                    raise FormLayoutError(f'The tab has two "{field}" columns.')
                found[field] = index
    missing = [field for field in _REQUIRED_COLUMNS if field not in found]
    if missing or not products:
        raise FormLayoutError('The tab is missing a column this check needs: '
                              + ', '.join(missing + ([] if products else ['product'])))
    return found, products


def _number(text):
    cleaned = (text or '').replace(',', '').strip()
    try:
        value = float(cleaned)
    except ValueError:
        return None
    return value if value > 0 and value != float('inf') else None


def parse_product(text):
    """"Name-case size-cases" (e.g. "Sugar 6X-50lbs-225"), read from the right.

    total_lb is filled only when the case size states pounds or kilograms; a
    bare number ("25") is never assumed to be pounds.
    """
    text = ' '.join((text or '').split())
    entry = {'text': text, 'name': text, 'case_size': None, 'case_unit': None, 'cases': None, 'total_lb': None}
    parts = [part.strip() for part in text.rsplit('-', 2)]
    if len(parts) == 3 and parts[0]:
        size, cases = _SIZE.fullmatch(parts[1]), _number(parts[2])
        if size and cases is not None:
            entry.update(name=parts[0], case_size=_number(size.group(1)), cases=cases,
                         case_unit=_UNITS.get(size.group(2).lower(), size.group(2).lower() or None))
            if entry['case_size'] and entry['case_unit'] in ('lb', 'kg'):
                factor = KG_TO_LB if entry['case_unit'] == 'kg' else 1
                entry['total_lb'] = round(entry['case_size'] * cases * factor, 4)
    return entry


def parse_lots(text):
    """Every lot number typed in "What lot# did you use?", in order, once each."""
    # Slashes within a typed calendar date do not introduce extra lots.
    text = re.sub(r'(?<!\d)(\d{1,2})/(\d{1,2})/(\d{2,4})(?!\d)', r'\1-\2-\3', text or '')
    lots = []
    for part in re.split(r'[,;/&+\n]|\s+(?:and|y)\s+|\s+', text or ''):
        part = part.strip()
        if part and part not in lots:
            lots.append(part)
    return lots


def lot_key(code):
    """Lot codes compare on letters and digits only (26-11-12-STAR-001 = 261112star001)."""
    return re.sub(r'[^A-Z0-9]', '', (code or '').upper())


def photo_ids(text):
    ids = []
    for file_id in _DRIVE_ID.findall(text or ''):
        if file_id not in ids:
            ids.append(file_id)
    return ids


def _timestamp(text, zone):
    text = (text or '').strip()
    for layout in _TIMESTAMP_FORMATS:
        try:
            return datetime.strptime(text, layout).replace(tzinfo=zone)
        except ValueError:
            continue
    return None


def parse_rows(values, time_zone=None):
    """Every answered row of the tab as plain data. Row 1 is the heading."""
    if not values:
        raise FormLayoutError('The tab is empty.')
    found, product_columns = columns(values[0])
    try:
        zone = ZoneInfo(time_zone) if time_zone else PLANT_TIMEZONE
    except Exception:  # an unknown zone name: the plant's own zone is the honest default
        zone = PLANT_TIMEZONE
    header, rows, seen = values[0], [], {}

    def cell(row, field):
        index = found.get(field)
        return row[index].strip() if index is not None and index < len(row) else ''

    for offset, row in enumerate(values[1:], start=2):
        if not any((value or '').strip() for value in row):
            continue
        stamp_text = cell(row, 'timestamp')
        stamp = _timestamp(stamp_text, zone)
        occurrence = seen[stamp_text] = seen.get(stamp_text, 0) + 1
        products = [parse_product(row[i]) for i in product_columns if i < len(row) and row[i].strip()]
        raw = {((header[i].strip() if i < len(header) else '') or f'column {i + 1}'): value for i, value in enumerate(row) if (value or '').strip()}
        rows.append({
            'row_number': offset,
            'row_key': f'{stamp_text}|{occurrence}' if stamp_text else f'no timestamp|row {offset}',
            'content_hash': hashlib.sha256(json.dumps([offset, row], ensure_ascii=False).encode()).hexdigest(),
            'timestamp_text': stamp_text,
            'submitted_at': stamp,
            'submitted_date': stamp.astimezone(PLANT_TIMEZONE).date() if stamp else None,
            'submitted_by': cell(row, 'name'), 'stickers': cell(row, 'stickers'),
            'lot_text': cell(row, 'lot'), 'lots': parse_lots(cell(row, 'lot')),
            'truck_condition': cell(row, 'truck'), 'approved_supplier': cell(row, 'approved'),
            'bol_number': cell(row, 'bol'), 'carrier': cell(row, 'carrier'),
            'photo_text': cell(row, 'photo'), 'photo_file_ids': photo_ids(cell(row, 'photo')),
            'products': products, 'raw': raw,
        })
    return rows


def current_rows(rows, start):
    """Rows dated on/after `start`, plus undated rows that sit below the first such row."""
    first = next((row['row_number'] for row in rows if row['submitted_date'] and row['submitted_date'] >= start), None)
    return [row for row in rows
            if (row['submitted_date'] and row['submitted_date'] >= start)
            or (row['submitted_date'] is None and first is not None and row['row_number'] > first)]


# ---------------------------------------------------------------------------
# Reading the ledger. Everything below this banner only SELECTs.
# ---------------------------------------------------------------------------

def migration_applied(cur):
    cur.execute('SELECT 1 FROM migration_markers WHERE name = %s', (MARKER,))
    return cur.fetchone() is not None


def _dicts(cur):
    names = [column[0] for column in cur.description]
    return [dict(row) if isinstance(row, dict) else dict(zip(names, row)) for row in cur.fetchall()]


def load_receipts(cur, since):
    """Posted FL receipts (current ledger) dated on/after `since`: one row per (receipt, lot).
    A joined supplier (120) reads as the one Michael kept."""
    supplier_joins.query(cur, """
        SELECT t.id AS transaction_id, tx.receipt_number, tx.business_date, t.timestamp, t.bol_reference,
               t.shipper_name, fl_supplier_id(tx.supplier_id) AS supplier_id, s.name AS supplier_name, tx.entered_by_actor_id, tx.operator_id,
               i.lot_id, l.lot_code, l.supplier_lot_code, l.identity_status, l.entry_source_notes,
               i.product_id, p.name AS product_name, p.type AS product_type, p.uom, SUM(i.quantity_lb) AS quantity
        FROM ledger_current_transactions t
        JOIN ledger_current_transaction_lines i ON i.transaction_id = t.id
        JOIN transactions tx ON tx.id = t.id
        LEFT JOIN suppliers s ON s.id = fl_supplier_id(tx.supplier_id)
        JOIN lots l ON l.id = i.lot_id
        JOIN products p ON p.id = i.product_id
        WHERE t.effective_status = 'posted' AND t.type = 'receive' AND i.quantity_lb > 0
          AND tx.business_date >= %s
        GROUP BY t.id, tx.receipt_number, tx.business_date, t.timestamp, t.bol_reference, t.shipper_name,
                 tx.supplier_id, s.name, tx.entered_by_actor_id, tx.operator_id, i.lot_id, l.lot_code,
                 l.supplier_lot_code, l.identity_status, l.entry_source_notes, i.product_id, p.name, p.type, p.uom
        ORDER BY t.id, i.lot_id""", (since,))
    receipts = _dicts(cur)
    for line in receipts:
        line['quantity'] = float(line['quantity'])
    import receive_delivery
    groups = receive_delivery.installed(cur)
    if groups:
        cur.execute("""SELECT d.transaction_id, d.delivery_id::text AS delivery_id,
                              first.transaction_id AS photo_owner
                       FROM receive_delivery_items d JOIN receive_delivery_items first USING(delivery_id)
                       WHERE first.position=0 AND d.transaction_id=ANY(%s)""",
                    ([line['transaction_id'] for line in receipts],))
        mapping = {item['transaction_id']: item for item in _dicts(cur)}
        for line in receipts:
            line.update(mapping.get(line['transaction_id'], {}))
    # Check uniqueness across ALL posted deliveries, including earlier dates and
    # deliveries without a usable lot line. Never use an older receipt as the match.
    join = 'LEFT JOIN receive_delivery_items d ON d.transaction_id=t.id' if groups else ''
    key = 'coalesce(d.delivery_id::text,t.id::text)' if groups else 't.id'
    cur.execute(f"""SELECT upper(trim(t.bol_reference)) AS reference
                   FROM ledger_current_transactions t {join}
                   WHERE t.effective_status = 'posted' AND t.type = 'receive'
                   GROUP BY 1 HAVING count(DISTINCT {key}) > 1""")
    repeated = {r['reference'] for r in _dicts(cur)}
    for line in receipts:
        line['repeated_bol'] = _bol_key(line['bol_reference']) in repeated
    return receipts


BOL_FALLBACK = 'unique BOL, date and product'
SHARED_BOL = 'unique receipt by BOL, date, product and quantity'
BOL_MATCHES = (BOL_FALLBACK, SHARED_BOL)
PACKAGING = 'packaging, not tested'
ONLY_PURCHASED = 'only_purchased_product'     # the one purchased product whose name has every word on the Form
# Photos Factory Ledger itself holds of a delivery. With one of these, the Form's photo is not shown.
DELIVERY_PHOTO_KINDS = ('bol', 'lot_tag', 'truck_photo')


def _bol_key(text):
    # Preserve punctuation, prefixes and leading zeros. Never search inside a reference.
    value = (text or '').strip().upper()
    return value if re.search(r'[0-9]', value) else ''


class ReceiptIndex(dict):
    """Receipt lines by lot key. `.short` holds the same lines by the lot key WITHOUT its trailing
    sequence number (26-11-13-DUTC-001 -> 261113DUTC), for Form rows that leave the sequence off."""

    def __init__(self):
        super().__init__()
        self.short = {}
        self.by_bol = {}


def short_lot_key(code):
    """The lot key without its trailing sequence number, or None when the code has none.
    Only a number that follows a letter is a sequence (…DUTC-001); a code made of a date alone is left whole."""
    text = (code or '').strip().upper()
    separated = re.fullmatch(r'(.*[A-Z0-9])[-\s_.]+(\d{1,4})', text)   # ...-DUTC-001: the last segment is the sequence
    if separated and re.search(r'[A-Z]', separated.group(1)):
        return lot_key(separated.group(1))
    found = re.fullmatch(r'(.*[A-Z])(\d{1,4})', lot_key(code))           # 261113DUTC001: digits after the letters
    return found.group(1) if found else None


def receipt_index(receipts):
    index = ReceiptIndex()
    for line in receipts:
        bol = _bol_key(line.get('bol_reference'))
        if bol:
            index.by_bol.setdefault(bol, []).append(line)
        index.setdefault(lot_key(line['lot_code']), []).append(line)
        short = short_lot_key(line['lot_code'])
        if short:
            index.short.setdefault(short, []).append(line)
    index.pop('', None)
    return index


def _name_key(text):
    """The words of a product name. A thousands comma is not a word break: "4,000 CT" is 4000 ct."""
    text = re.sub(r'(?<=\d),(?=\d{3}(?!\d))', '', (text or '').lower())
    return frozenset(re.findall(r'[a-z0-9]+', text))


def _singular_key(text):
    """The words of a name with a plural s taken off: "Oat" and "Oats", "Crumb" and "Crumbs"."""
    return frozenset(word[:-1] if len(word) > 3 and word.endswith('s') and not word.endswith('ss') else word
                     for word in _name_key(text))


# A box on a packaging delivery is often typed by its code alone ("28F", "14/12", "Cases28F").
_BOX_WORD = re.compile(r'^\s*(?:boxes|box|cases|case|cartons|carton|cardboard|cajas|caja)(?![a-z])[\s#:.\-]*', re.I)


def _box_code(text):
    """(numbers in order, letters in order) of a short box code, or None when the text is not one.

    A code holds nothing but at least one number and at most two letters in a row, and at least two
    parts: "28F" = "F28", "14/12" = "14 12". One number alone ("24") says too little to be a code.
    """
    parts = re.findall(r'[0-9]+|[a-z]+', (text or '').lower())
    numbers = tuple(part for part in parts if part.isdigit())
    letters = tuple(part for part in parts if not part.isdigit())
    if not numbers or not 2 <= len(parts) <= 3 or any(len(part) > 2 for part in letters):
        return None
    return numbers, letters


MADE_HERE = ('batch', 'finished')   # what the plant makes; only a purchased product can be a delivery

_PACKAGING_NAMES = frozenset({
    'empty cartons', 'empty boxes', 'empty bags', 'packing tape', 'cardboard boxes', 'plastic bags', 'shipping labels',
    'packing boxes', 'clear tape', 'stretch wrap', 'shrink wrap', 'corrugated boxes', 'pallet wrap', 'cajas vacías',
    'bolsas vacías', 'cinta de empaque'})


class ProductMatcher:
    """Does the product typed on the Form fit the product on the FL receipt?

    The receipt is already pinned by lot and date; this only confirms the
    product. It uses the shared FL resolver (names and learned aliases), inside
    a savepoint so a resolver error cannot spoil the caller's transaction:
      same_name          the two names use the same words
      resolver_match     the resolver names exactly that FL product for the Form wording
      resolver_candidate the Form wording is less specific ("Sugar") and that FL
                         product is one of the products it could mean
      words_in_name      every word on the Form is in the FL product's name and the
                         resolver names no other product for it
    For a delivery found by its BOL number only, that is not enough: see delivery_basis.
    Anything else is not a confident fit (None); match_row may still link the row
    by lot and date alone, marked not_confirmed.
    """

    def __init__(self, cur):
        self.cur, self.cache = cur, {}

    def products(self):
        """The whole catalog, archived products too: an old product can still make a name ambiguous."""
        if not hasattr(self, 'catalog'):
            self.cur.execute('SELECT id, name, type FROM products')
            self.catalog = _dicts(self.cur)
        return self.catalog

    def delivery_basis(self, form_name, product_id, basis):
        """The product check when only the BOL number led to the receipt. `basis` is basis()'s answer.

        Only a purchased product can be a delivery, so what the plant makes (batch, finished) never makes
        the wording ambiguous: "Rye Crumb" is the purchased "Rye Cracker Crumbs - 40 LB", not the
        finished "Rye Cracker Crumbs - 5 LB". The whole catalog is looked at, not only the resolver's first few
        candidates, and two purchased products that fit are never chosen between.
          same_name       stays: the Form wrote exactly the received (purchased) product's name
          resolver_match  stays (a learned alias), unless the words fit another purchased product too
          anything else   only_purchased_product when exactly this purchased product has every word
        """
        purchased = {p['id']: p['name'] for p in self.products() if p['type'] not in MADE_HERE}
        if product_id not in purchased:
            return None
        if basis == 'same_name':
            return basis
        words = _singular_key(form_name)
        fits = {id_ for id_, name in purchased.items() if words <= _singular_key(name)} \
            if any(re.search(r'[a-z]{3}', word) for word in words) else set()
        if fits - {product_id}:
            return None
        if fits:
            return 'resolver_match' if basis == 'resolver_match' else ONLY_PURCHASED
        return basis if basis == 'resolver_match' else None

    def is_box_code(self, entry):
        """A box typed by its code alone ("28F" for "Box F28"), never anything that could be an ingredient.

        All must hold: the size is not written as a weight (staff write 1 for a box), the text is nothing but
        a short code, exactly one box in the catalog has that code, and no other kind of product has all
        of the code's parts in its name.
        """
        if entry['case_size'] not in (None, 1):
            return False
        code = _box_code(_BOX_WORD.sub('', entry['name'], count=1))
        if code is None:
            return False
        boxes = [p for p in self.products() if p['type'] == 'packaging' and _BOX_WORD.match(p['name'])
                 and _box_code(_BOX_WORD.sub('', p['name'], count=1)) == code]
        parts = set(code[0] + code[1])
        return len(boxes) == 1 and not any(
            p['type'] != 'packaging' and parts <= set(re.findall(r'[0-9]+|[a-z]+', p['name'].lower()))
            for p in self.products())

    def packaging_only(self, row, index=None):
        """Is every line of this Form row packaging? One doubtful line and the row stays in the test."""
        if not row['products']:
            return False
        types = {}
        for product in self.products():
            types.setdefault(product['name'].strip().casefold(), set()).add(product['type'])
        # A code is trusted only when nothing points at an ingredient delivery: no internal lot was
        # written (packaging gets none) and FL received nothing but packaging under this BOL number.
        codes_allowed = not (row['lot_text'] or '').strip() and index is not None and all(
            line.get('product_type') == 'packaging' for line in index.by_bol.get(_bol_key(row.get('bol_number')), []))
        for entry in row['products']:
            name = entry['name'].strip().casefold()
            if types.get(name) == {'packaging'}:
                continue
            if name not in types and (name in _PACKAGING_NAMES or codes_allowed and self.is_box_code(entry)):
                continue
            return False
        return True

    def known_receipt_lot(self, code):
        """An earlier delivery can contradict a Form lot even outside the matching window."""
        if self.cur is None:
            return False
        if not hasattr(self, '_receipt_lots'):
            self.cur.execute("""SELECT DISTINCT l.lot_code FROM ledger_current_transactions t
                                JOIN ledger_current_transaction_lines i ON i.transaction_id=t.id
                                JOIN lots l ON l.id=i.lot_id
                                WHERE t.type='receive' AND t.effective_status='posted' AND i.quantity_lb>0""")
            self._receipt_lots = {key for r in _dicts(self.cur)
                                  for key in (lot_key(r['lot_code']), short_lot_key(r['lot_code'])) if key}
        return lot_key(code) in self._receipt_lots

    def lookup(self, text):
        if text not in self.cache:
            found = {'match_id': None, 'candidate_ids': frozenset()}
            self.cur.execute('SAVEPOINT receiving_form_resolve')
            try:
                result = resolution.resolve(self.cur, resolution.ResolveRequest(kind='product', query=text[:500]))
                found = {'match_id': (result.get('match') or {}).get('id'),
                         'candidate_ids': frozenset(c['id'] for c in result.get('candidates') or [])}
                self.cur.execute('RELEASE SAVEPOINT receiving_form_resolve')
            except Exception:  # an unreadable name is simply not a fit
                self.cur.execute('ROLLBACK TO SAVEPOINT receiving_form_resolve')
                self.cur.execute('RELEASE SAVEPOINT receiving_form_resolve')
            self.cache[text] = found
        return self.cache[text]

    def basis(self, form_name, product_id, product_name):
        if not (form_name or '').strip():
            return None
        if _name_key(form_name) == _name_key(product_name):
            return 'same_name'
        found = self.lookup(form_name.strip())
        if found['match_id'] == product_id:
            return 'resolver_match'
        if found['match_id'] is None and product_id in found['candidate_ids']:
            return 'resolver_candidate'
        # Every word the Form wrote is in the FL product's name ("Chocolate Chips 4000" for
        # "Chocolate Chips – 4,000 CT"): the Form is just less complete. Needs a real word, not only a number.
        words = _name_key(form_name)
        if words <= _name_key(product_name) and any(re.search(r'[a-z]', word) for word in words) \
                and found['match_id'] is None:
            return 'words_in_name'
        return None


def _receipt_name(line):
    return line['receipt_number'] or f'entry #{line["transaction_id"]}'


def match_row(row, index, matcher, tolerance=DATE_TOLERANCE_DAYS):
    """One Form row against the FL receipts: date + internal lot + product.

    Returns {'status': matched | partly_matched | unmatched, 'links': [...], 'reasons': [...]}.
    A link is made only when exactly one FL receipt line fits a Form product.
    Nothing is ever picked among several.
    """
    def result(links, reasons):
        status = 'unmatched' if not links else ('matched' if not reasons else 'partly_matched')
        return {'status': status, 'links': links, 'reasons': reasons}

    if isinstance(matcher, ProductMatcher) and matcher.packaging_only(row, index):
        return {'status': PACKAGING, 'links': [], 'reasons': []}
    if row['submitted_date'] is None:
        return result([], [f'The Form timestamp ("{row["timestamp_text"]}") could not be read.'])
    if not row['products']:
        return result([], ['The Form row names no product.'])
    near, far, short_lines, unresolved = [], [], set(), []
    for lot in row['lots']:
        found_near = len(near)
        found_far = len(far)
        candidates = index.get(lot_key(lot), [])
        if not candidates:
            # The Form often leaves off the lot's trailing sequence number (261113DUTC for
            # 26-11-13-DUTC-001). Owner, 2026-11-18: that counts as the same lot when exactly one FL
            # receipt fits by date and product. Such a line needs a confident product fit below.
            candidates = getattr(index, 'short', {}).get(lot_key(lot), [])
            short_lines.update((line['transaction_id'], line['lot_id']) for line in candidates)
        made_here = [line for line in candidates if line.get('product_type') in MADE_HERE]
        for line in candidates:
            if line in made_here:
                continue
            days = (line['business_date'] - row['submitted_date']).days
            (near if abs(days) <= tolerance else far).append((line, days))
        unresolved.extend(f'Lot {line["lot_code"]} on FL receipt {_receipt_name(line)} is {line["product_name"]}, '
                          f'which the plant makes. Only a purchased product can be a delivery. Not linked.'
                          for line in made_here)
        if len(near) == found_near and not (made_here and len(far) == found_far):
            # This lot code led to no receipt near the Form date. Kept, with its reason, even when
            # another lot on the same row matches: a partly recorded delivery must not look complete.
            if len(far) > found_far:
                unresolved.extend(f'Lot {line["lot_code"]} is on FL receipt {_receipt_name(line)} dated '
                                  f'{line["business_date"].isoformat()}, {abs(days)} days from the Form date '
                                  f'{row["submitted_date"].isoformat()}.' for line, days in far[found_far:])
            else:
                unresolved.append(f'No FL receipt uses lot {lot}.')
    paper = index.by_bol.get(_bol_key(row.get('bol_number')), [])
    if paper and near:
        # A recognised lot on another delivery is a contradiction, not a spelling difference.
        on_paper = [(line, days) for line, days in near if line in paper]
        if not on_paper or (len(row['lots']) > 1 and len(on_paper) != len(near)):
            return result([], ['The Form lot points to a different receipt than the BOL. Not linked.'])
        near = on_paper
    via_bol = shared_bol = False
    # One sheet lot sometimes labels the whole truck. Permit its *own* other
    # products only with a unique paper and explicit product matches.
    if near and len(row['products']) > 1 and len(row['lots']) == 1:
        group = near[0][0].get('delivery_id')
        truck = index.by_bol.get(_bol_key(row.get('bol_number')), [])
        if (group and truck and all(c.get('delivery_id') == group and not c.get('repeated_bol')
                                   for c in truck) and all(c.get('delivery_id') == group for c, _ in near)
                and all(abs((c['business_date'] - row['submitted_date']).days) <= min(tolerance, 1)
                        for c in truck)):
            near = [(c, (c['business_date'] - row['submitted_date']).days) for c in truck]
            via_bol = True
    if not near and len(row['lots']) <= 1:
        candidates = paper
        if candidates and row['lots']:
            code = row['lots'][0]
            if (far or index.get(lot_key(code)) or index.short.get(lot_key(code))
                    or isinstance(matcher, ProductMatcher) and matcher.known_receipt_lot(code)):
                return result([], [f'Lot {code} belongs to another receipt. Not linked by BOL.'])
        if candidates and (any(c.get('repeated_bol') for c in candidates)
                           or len({c.get('delivery_id', c['transaction_id']) for c in candidates}) != 1):
            # A reused number alone (including a duplicate outside the cutoff) is insufficient.
            # Only split receipts on the actual Form date can qualify, one exact weight per product.
            candidates = [c for c in candidates if c['business_date'] == row['submitted_date']]
            if len({c['transaction_id'] for c in candidates}) < 2:
                return result([], ['More than one FL delivery has that BOL number. Not linked.'])
            shared_bol = True
        for line in candidates:
            days = (line['business_date'] - row['submitted_date']).days
            if abs(days) <= min(tolerance, 1):
                near.append((line, days))
        if near:
            via_bol = True
            unresolved.clear()
        elif not row['lots']:
            return result([], ['The Form row has no internal lot number.'])
    if not near:
        if not far and len(row['lots']) > 1:
            return result([], ['No FL receipt uses lot ' + ', '.join(row['lots']) + '.'])
        return result([], unresolved)
    # 1. Confident fits: the Form wording names the FL product.
    fits, fitted_lines = {}, set()
    for line, days in near:
        for position, entry in enumerate(row['products']):
            sugarless = entry['name'].casefold() == 'chocolate sugarless'
            if via_bol and entry['total_lb'] is not None and (
                    entry['total_lb'] != line['quantity'] or
                    not re.search(r'(?<![a-z])(?:lbs?|pounds?)(?![a-z])', line.get('uom', 'lb') or '', re.I)):
                continue
            if shared_bol or sugarless:
                if (days or line.get('uom') != 'lb' or entry['total_lb'] is None
                        or entry['total_lb'] != line['quantity']):
                    continue
            if sugarless:
                # A Form-only alias. Do not teach the resolver or reinterpret BOL photo text.
                bol = _bol_key(row.get('bol_number'))
                if (not bol or bol != _bol_key(line.get('bol_reference'))
                        or _name_key(line['product_name']) != _name_key('Chocolate Chips – Sugar Free')
                        or line.get('product_type') != 'ingredient'):
                    continue
                basis = 'sugarless_form_alias'
            else:
                basis = matcher.basis(entry['name'], line['product_id'], line['product_name'])
            if via_bol and not sugarless:
                # No lot confirms this receipt, so the name must mean this product and no other purchased one.
                basis = matcher.delivery_basis(entry['name'], line['product_id'], basis)
            if basis:
                fits.setdefault(position, []).append((line, days, basis))
                fitted_lines.add((line['transaction_id'], line['lot_id']))
    reasons, links, linked = [], [], {}

    def link(entry, line, days, basis):
        key = (line['transaction_id'], line['lot_id'])
        if key in linked:
            # Two products typed on the Form, one FL receipt line: part of the delivery may be missing in FL.
            reasons.append(f'"{linked[key]}" and "{entry["text"]}" on the Form both fit the one FL receipt '
                           f'{_receipt_name(line)} ({line["product_name"]}). Check that FL holds the whole delivery.')
            return
        if (paper and entry['total_lb'] is not None and entry['total_lb'] != line['quantity']
                and re.search(r'(?<![a-z])(?:lbs?|pounds?)(?![a-z])', line.get('uom') or '', re.I)):
            # Preserve the known lot for the drill's three-way comparison, but flag the nightly list.
            reasons.append(f'Form has {entry["total_lb"]:g} lb, receipt {_receipt_name(line)} '
                           f'has {line["quantity"]:g} lb. Check the quantity.')
        linked[key] = entry['text']
        links.append({
            'transaction_id': line['transaction_id'], 'receipt_number': line['receipt_number'],
            'lot_id': line['lot_id'], 'lot_code': line['lot_code'], 'product_id': line['product_id'],
            'product_name': line['product_name'], 'business_date': line['business_date'].isoformat(),
            'quantity': line['quantity'], 'form_product': entry['text'],
            'basis': {'lot': (SHARED_BOL if shared_bol else BOL_FALLBACK if via_bol else
                              LOT_WITHOUT_SEQUENCE if (line['transaction_id'], line['lot_id']) in short_lines
                              else 'same lot code'),
                      'date_difference_days': days, 'product': basis}})

    open_entries = []
    for position, entry in enumerate(row['products']):
        options = fits.get(position, [])
        distinct = {(line['transaction_id'], line['lot_id']) for line, _, _ in options}
        if not options:
            open_entries.append(entry)
        elif len(distinct) > 1:
            reasons.append(f'More than one FL receipt fits "{entry["text"]}" ('
                           + ', '.join(sorted({_receipt_name(line) for line, _, _ in options})) + '). Not linked.')
        else:
            link(entry, *options[0])
    if via_bol:
        # No "one line left" inference on a paperwork match.
        reasons.extend(f'No confirmed product match for "{e["text"]}" on this BOL.' for e in open_entries)
        return result(links, reasons)
    # 2. Generous, never a guess between receipts (owner, 2026-11-18): when lot and date leave exactly
    # ONE FL receipt line and ONE Form product unaccounted for, they are linked even though the wording
    # does not confirm the product. The link says so (product: not_confirmed) and that line is
    # UNVERIFIED wherever it is used; wording alone never fails anything.
    open_lines = {}
    for line, days in near:
        key = (line['transaction_id'], line['lot_id'])
        if key in fitted_lines:
            continue
        if key in short_lines:
            # A lot matched without its sequence number AND a product the wording does not confirm
            # would be two leniencies on one link: not linked.
            reasons.append(f'Lot {line["lot_code"]} on FL receipt {_receipt_name(line)} ({line["product_name"]}) is the '
                           f"Form's lot with a sequence number added, but the product wording on the Form does not "
                           f'confirm it. Not linked.')
        else:
            open_lines[key] = (line, days)
    if (len(open_entries) == 1 and len(open_lines) == 1
            and open_entries[0]['name'].casefold() != 'chocolate sugarless'):
        line, days = next(iter(open_lines.values()))
        link(open_entries[0], line, days, PRODUCT_NOT_CONFIRMED)
    else:
        for line, _ in open_lines.values():
            reasons.append(f'Lot and date match FL receipt {_receipt_name(line)} ({line["product_name"]}), but it '
                           f'cannot be told which product on the Form it is: '
                           f'{", ".join(e["text"] for e in row["products"])}.')
        for entry in open_entries:
            reasons.append(f'No FL receipt was found for "{entry["text"]}".')
    return result(links, reasons + unresolved)


def _delivery_number(text):
    """A BOL number for telling two deliveries apart: "BOL: fict 44" and "FICT-44" are the same one."""
    text = re.sub(r'^\s*(?:bol|b/l|bill of lading)(?![a-z])', '', _bol_key(text), flags=re.I)
    return re.sub(r'[^A-Z0-9]', '', text)


def match_rows(rows, index, matcher):
    """One line can prove at most one row. Keep only an unambiguous paperwork claim."""
    outcomes = {row['row_number']: match_row(row, index, matcher) for row in rows}
    fl_bol = {(line['transaction_id'], line['lot_id']): _delivery_number(line.get('bol_reference'))
              for lines in index.values() for line in lines}
    claims = {}
    for row in rows:
        bol = _delivery_number(row.get('bol_number'))
        for link in outcomes[row['row_number']]['links']:
            key = (link['transaction_id'], link['lot_id'])
            claims.setdefault(key, []).append((row['row_number'], bol, link))
    for key, contenders in claims.items():
        if len(contenders) < 2:
            continue
        proven = [n for n, bol, _ in contenders if bol and bol == fl_bol.get(key)]
        for n, _, link in contenders:
            if proven == [n]:
                continue
            outcome = outcomes[n]
            others = ', '.join(str(i) for i, _, _ in contenders if i != n)
            outcome['links'].remove(link)
            outcome['reasons'].append(
                f'FL receipt {_receipt_name(link)} ({link["product_name"]}) also fits Form row {others}. '
                'Not linked: one receipt line cannot prove both deliveries.')
            outcome['status'] = 'partly_matched' if outcome['links'] else 'unmatched'
    return outcomes


def lot_warning(row, receipt):
    basis = (receipt.get('basis') or {}).get('lot', BOL_FALLBACK)
    return (f'Warning: Form row {row["row_number"]} lot {row["lot_text"] or "(blank)"} differs from '
            f'FL lot {receipt["lot_code"]}. Linked by {basis}.')


def start_date(env=None):
    env = os.environ if env is None else env
    text = (env.get('RECEIVING_FORM_START_DATE') or '').strip()
    return max(DEFAULT_START, date.fromisoformat(text)) if text else DEFAULT_START


def describe_row(row, sheet_id=SHEET_ID, gid=None):
    """A Form row as JSON-able facts for a list or an email."""
    return {'row_number': row['row_number'], 'timestamp': row['timestamp_text'],
            'submitted_date': row['submitted_date'].isoformat() if row['submitted_date'] else None,
            'submitted_by': row['submitted_by'], 'lot_text': row['lot_text'], 'bol_number': row['bol_number'],
            'carrier': row['carrier'], 'products': [entry['text'] for entry in row['products']],
            'photo_file_ids': row['photo_file_ids'],
            'sheet_row_url': google_evidence.sheet_row_url(sheet_id, gid, row['row_number']) if gid is not None else None,
            'photo_urls': [google_evidence.drive_file_url(file_id) for file_id in row['photo_file_ids']]}


# ---------------------------------------------------------------------------
# The nightly sync. The ONLY writes in this module are the INSERTs below.
# ---------------------------------------------------------------------------

def _clock(cur):
    cur.execute('SELECT clock_timestamp() AS now')
    row = cur.fetchone()
    return row['now'] if isinstance(row, dict) else row[0]


def _one(cur):
    row = cur.fetchone()
    if row is None:
        return None
    return list(row.values())[0] if isinstance(row, dict) else row[0]


def sync(cur, sheet, *, env=None, sheet_id=SHEET_ID, tab=TAB, dry_run=False):
    """Save tonight's read of the Form tab, link the clear matches, list the rest.

    `sheet` is google_evidence.Client.sheet()'s answer, fetched by the caller
    before this transaction. dry_run=True reads and matches and writes nothing.
    The caller owns the transaction.
    """
    started_at = _clock(cur)
    start = start_date(env)
    rows = current_rows(parse_rows(sheet['values'], sheet.get('time_zone')), start)
    index = receipt_index(load_receipts(cur, start))
    matcher = ProductMatcher(cur)
    rows_new = links_new = 0
    unmatched, unconfirmed, linked_rows, current_links = [], [], 0, []
    packaging, lot_warnings = [], []
    outcomes = match_rows(rows, index, matcher)
    for row in rows:
        outcome = outcomes[row['row_number']]
        if outcome['status'] == PACKAGING:
            packaging.append(dict(describe_row(row, sheet_id, sheet.get('gid')), status=PACKAGING))
        for link in outcome['links']:
            if link['basis']['lot'] in BOL_MATCHES:
                lot_warnings.append(lot_warning(row, link))
        if outcome['links']:
            linked_rows += 1
        if any(link['basis']['product'] == PRODUCT_NOT_CONFIRMED for link in outcome['links']):
            unconfirmed.append(dict(describe_row(row, sheet_id, sheet.get('gid')),
                                    linked=[{'receipt': link['receipt_number'] or f'#{link["transaction_id"]}',
                                             'form_product': link['form_product'], 'fl_product': link['product_name']}
                                            for link in outcome['links']
                                            if link['basis']['product'] == PRODUCT_NOT_CONFIRMED]))
        if outcome['status'] not in ('matched', PACKAGING):
            unmatched.append(dict(describe_row(row, sheet_id, sheet.get('gid')), status=outcome['status'],
                                  reasons=outcome['reasons'],
                                  linked_receipts=sorted({link['receipt_number'] or f'#{link["transaction_id"]}'
                                                          for link in outcome['links']})))
        if dry_run:
            continue
        cur.execute("""INSERT INTO receiving_form_rows
                           (sheet_id, tab, row_key, row_number, content_hash, submitted_at, submitted_date,
                            submitted_by, lot_text, bol_number, carrier, photo_file_ids, products, raw)
                       VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
                       ON CONFLICT (sheet_id, tab, row_key, content_hash) DO NOTHING RETURNING id""",
                    (sheet_id, tab, row['row_key'], row['row_number'], row['content_hash'], row['submitted_at'],
                     row['submitted_date'], row['submitted_by'], row['lot_text'], row['bol_number'], row['carrier'],
                     row['photo_file_ids'], Json(row['products']), Json(row['raw'])))
        form_row_id = _one(cur)
        if form_row_id is not None:
            rows_new += 1
        else:
            cur.execute("""SELECT id FROM receiving_form_rows
                           WHERE sheet_id = %s AND tab = %s AND row_key = %s AND content_hash = %s""",
                        (sheet_id, tab, row['row_key'], row['content_hash']))
            form_row_id = _one(cur)
        for link in outcome['links']:
            for file_id in row['photo_file_ids'] or ['']:
                cur.execute("""INSERT INTO receipt_bol_links
                                   (form_row_id, transaction_id, receipt_number, lot_id, product_id, drive_file_id,
                                    match_basis)
                               VALUES (%s, %s, %s, %s, %s, %s, %s)
                               ON CONFLICT (form_row_id, transaction_id, lot_id, drive_file_id) DO NOTHING
                               RETURNING id""",
                            (form_row_id, link['transaction_id'], link['receipt_number'], link['lot_id'],
                             link['product_id'], file_id, Json(dict(link['basis'], form_product=link['form_product']))))
                link_id = _one(cur)
                if link_id is not None:
                    links_new += 1
                else:
                    cur.execute("""SELECT id FROM receipt_bol_links
                                   WHERE form_row_id = %s AND transaction_id = %s AND lot_id = %s
                                     AND drive_file_id = %s""",
                                (form_row_id, link['transaction_id'], link['lot_id'], file_id))
                    link_id = _one(cur)
                current_links.append(link_id)
    # link_ids = the links tonight's read and matching stand behind. Only these are shown on a
    # receipt: a row edited back to an earlier wording, a row removed from the sheet, or a receipt
    # voided since, all drop out here without anything being updated or deleted.
    summary = {'packaging': packaging, 'lot_warnings': lot_warnings,
               'start_date': start.isoformat(), 'date_tolerance_days': DATE_TOLERANCE_DAYS,
               'rows_linked': linked_rows, 'gid': sheet.get('gid'), 'unmatched': unmatched,
               'product_wording_unconfirmed': unconfirmed, 'link_ids': current_links}
    outcome = {'packaging': packaging, 'lot_warnings': lot_warnings,
               'run_id': None, 'rows_read': len(rows), 'rows_new': rows_new, 'links_new': links_new,
               'rows_linked': linked_rows, 'unmatched': unmatched, 'product_wording_unconfirmed': unconfirmed,
               'saved': not dry_run}
    if not dry_run:
        cur.execute("""INSERT INTO receiving_form_sync_runs
                           (started_at, job_status, sheet_id, tab, rows_read, rows_new, links_new, unmatched_count,
                            summary)
                       VALUES (%s, 'completed', %s, %s, %s, %s, %s, %s, %s) RETURNING id""",
                    (started_at, sheet_id, tab, len(rows), rows_new, links_new, len(unmatched), Json(summary)))
        outcome['run_id'] = _one(cur)
    return outcome


def record_failed_sync(cur, error_name, *, sheet_id=SHEET_ID, tab=TAB):
    """Best-effort note that tonight's read failed, so a missing list is never mistaken for an empty one."""
    cur.execute("""INSERT INTO receiving_form_sync_runs (started_at, job_status, job_error, sheet_id, tab)
                   VALUES (clock_timestamp(), 'failed', %s, %s, %s)""", (error_name[:200], sheet_id, tab))


def latest_sync(cur):
    """The newest read that worked, and whether a later one failed."""
    cur.execute("""SELECT id, started_at, finished_at, rows_read, rows_new, links_new, unmatched_count, summary
                   FROM receiving_form_sync_runs WHERE job_status = 'completed' ORDER BY id DESC LIMIT 1""")
    done = _dicts(cur)
    cur.execute("""SELECT id, started_at, job_error FROM receiving_form_sync_runs
                   WHERE job_status = 'failed' AND id > %s ORDER BY id DESC LIMIT 1""",
                (done[0]['id'] if done else 0,))
    failed = _dicts(cur)
    return (done[0] if done else None), (failed[0] if failed else None)


# A link counts only while the latest completed nightly read still stands behind it.
_CURRENT_LINK = """l.id IN (SELECT (jsonb_array_elements_text(s.summary -> 'link_ids'))::bigint
                            FROM receiving_form_sync_runs s
                            WHERE s.id = (SELECT max(id) FROM receiving_form_sync_runs
                                          WHERE job_status = 'completed'))"""


def photos_for_receipt(cur, receipt_number):
    """The linked BOL photos of one receipt, one entry per Drive file. [] until migration 097 exists.

    Owner, 2026-12-16: Factory Ledger's own delivery photo comes first. The Form's photo is offered
    only when Factory Ledger has none for this receipt.
    """
    if not migration_applied(cur):
        return []
    import receive_delivery
    if receive_delivery.installed(cur):
        cur.execute("""SELECT 1 FROM ledger_current_transactions t
                      JOIN transactions tx ON tx.id = t.id
                      JOIN receive_delivery_items me ON me.transaction_id=t.id
                      JOIN receive_delivery_items first USING(delivery_id)
                      JOIN attachments a ON a.transaction_id=first.transaction_id
                      WHERE first.position=0 AND t.effective_status = 'posted'
                        AND tx.receipt_number=%s AND a.kind=ANY(%s)""",
                    (receipt_number, list(DELIVERY_PHOTO_KINDS)))
        if cur.fetchone():
            return []
    cur.execute("""
        SELECT l.id, l.drive_file_id, r.row_number, r.bol_number, r.submitted_date, r.carrier
        FROM receipt_bol_links l
        JOIN receiving_form_rows r ON r.id = l.form_row_id
        JOIN transactions t ON t.id = l.transaction_id
        WHERE t.receipt_number = %s AND l.drive_file_id <> '' AND """ + _CURRENT_LINK + """
          AND NOT EXISTS (SELECT 1 FROM attachments a
                          WHERE a.transaction_id = l.transaction_id AND a.kind = ANY(%s))
        ORDER BY l.id""", (receipt_number, list(DELIVERY_PHOTO_KINDS)))
    photos, seen = [], set()
    for row in _dicts(cur):
        if row['drive_file_id'] in seen:
            continue
        seen.add(row['drive_file_id'])
        photos.append({'photo_id': row['id'], 'form_row_number': row['row_number'], 'bol_number': row['bol_number'],
                       'form_date': row['submitted_date'].isoformat() if row['submitted_date'] else None,
                       'carrier': row['carrier']})
    return photos


# ---------------------------------------------------------------------------
# Routes. Never in either GPT schema (include_in_schema=False).
# ---------------------------------------------------------------------------

def _fail(status, code, message):
    raise HTTPException(status_code=status, detail={'error_code': code, 'message': message})


def _named(api, request):
    actor = api._actor_identity(request)
    if actor['id'] is None or permissions.role_of(actor) not in permissions.PEOPLE:
        _fail(403, 'ROLE_NOT_ALLOWED', 'A BOL photo can only be opened by a signed-in, named person.')
    return actor


def _owner_or_office(api, request):
    role = permissions.role_of(api._actor_identity(request))
    if role not in {permissions.OWNER, permissions.SELECTED_OWNER, permissions.LEGACY_LEDGER, permissions.OFFICE}:
        _fail(403, 'ROLE_NOT_ALLOWED', 'This list is for the owner and the office.')


_GOOGLE_STATUS = {'NOT_CONFIGURED': 503, 'AUTH_FAILED': 503, 'SCOPE_TOO_WIDE': 503, 'UNAVAILABLE': 502,
                  'NOT_FOUND': 404, 'FORBIDDEN': 502, 'TOO_LARGE': 413, 'BAD_FILE_ID': 404}


def open_photo(file_id, env=None):
    """Check one Drive file is a servable BOL photo and open it as a stream: (mime type, chunks)."""
    env = os.environ if env is None else env
    client = client_factory()
    meta = client.file_metadata(file_id)
    if meta['trashed']:
        raise google_evidence.GoogleError('NOT_FOUND', 'The photo is in the Drive trash.')
    if meta['mime_type'] not in PHOTO_TYPES:
        raise google_evidence.GoogleError('NOT_FOUND', 'The linked Drive file is not a photo or a PDF.')
    if meta['size'] is not None and meta['size'] > google_evidence.MAX_PHOTO_BYTES:
        raise google_evidence.GoogleError('TOO_LARGE', 'The photo is larger than 15 MB.')
    folder = (env.get('RECEIVING_FORM_PHOTO_FOLDER_ID') or '').strip()
    if folder and folder not in meta['parents']:
        # Optional hardening: only files in the Form's own upload folder are ever served.
        raise google_evidence.GoogleError('NOT_FOUND', "The linked Drive file is not in the receiving Form's photo folder.")
    return meta['mime_type'], client.open_media(file_id)


def register_routes(app, api):
    @app.get('/receipts/{receipt_number}/bol-photos', include_in_schema=False)
    def receipt_bol_photos(receipt_number: str, request: Request, _: bool = Depends(api.verify_api_key)):
        """Which BOL photos (from the receiving Form) are linked to this receipt. Reads only."""
        _named(api, request)
        with api.get_transaction() as cur:
            return {'receipt_number': receipt_number, 'photos': photos_for_receipt(cur, receipt_number)}

    @app.get('/receipts/{receipt_number}/bol-photos/{photo_id}/file', include_in_schema=False)
    def receipt_bol_photo_file(receipt_number: str, photo_id: int, request: Request,
                               _: bool = Depends(api.verify_api_key)):
        """Stream one linked BOL photo from Google Drive. Nothing is stored."""
        _named(api, request)
        # A short transaction: the database connection is given back before Drive is called.
        with api.get_transaction() as cur:
            file_id = None
            if migration_applied(cur):
                cur.execute("""SELECT l.drive_file_id FROM receipt_bol_links l
                               JOIN transactions t ON t.id = l.transaction_id
                               WHERE l.id = %s AND t.receipt_number = %s AND l.drive_file_id <> ''
                                 AND """ + _CURRENT_LINK,
                            (photo_id, receipt_number))
                file_id = _one(cur)
        if file_id is None:
            _fail(404, 'BOL_PHOTO_NOT_FOUND', 'No BOL photo is linked to this receipt under that number.')
        try:
            mime_type, chunks = open_photo(file_id)
        except google_evidence.GoogleError as exc:
            _fail(_GOOGLE_STATUS.get(exc.code, 502), 'BOL_PHOTO_' + exc.code, str(exc))
        return StreamingResponse(chunks, media_type=mime_type, headers={
            'Cache-Control': 'private, no-store', 'X-Content-Type-Options': 'nosniff',
            'Content-Disposition': 'inline'})

    @app.get('/verification/receiving-form/unmatched', include_in_schema=False)
    def receiving_form_unmatched(request: Request, _: bool = Depends(api.verify_api_key)):
        """The owner's list: Receiving form row with no matching FL receipt (from the latest nightly read)."""
        _owner_or_office(api, request)
        with api.get_transaction() as cur:
            if not migration_applied(cur):
                _fail(503, 'RECEIVING_FORM_UNAVAILABLE', 'The receiving Form check is not switched on yet.')
            done, failed = latest_sync(cur)
            if done is None:
                return {'title': 'Receiving form row with no matching FL receipt', 'sync': None,
                        'packaging': [], 'lot_warnings': [], 'later_failure': failed, 'unmatched': [], 'product_wording_unconfirmed': []}
            summary = done.pop('summary') or {}
            return {'title': 'Receiving form row with no matching FL receipt', 'sync': done,
                    'packaging': summary.get('packaging', []), 'lot_warnings': summary.get('lot_warnings', []),
                    'later_failure': failed, 'unmatched': summary.get('unmatched', []),
                    # Linked by lot and date, but the Form's product wording did not confirm the FL product.
                    'product_wording_unconfirmed': summary.get('product_wording_unconfirmed', [])}
