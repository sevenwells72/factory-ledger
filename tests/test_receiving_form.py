"""Receiving Form rows and BOL photo links (receiving_form.py, google_evidence.py, migration 097).

The Form sheet and the Drive photos are independent evidence: these tests pin
that they are only read, that a link is stored only for a clear match (date +
internal lot + product), that everything else is listed and never guessed, and
that the job writes to nothing except the three receiving tables of 097.
"""
import ast
from datetime import date
import re

import psycopg2
import pytest
import yaml

import google_evidence
import main
import receiving_form
from scripts import exceptions_sweep, receiving_form_sync
from tests.test_actor_attribution import actors, client  # noqa: F401
from tests.test_trusted_browsers import migrated, people  # noqa: F401
from tests.trial_recall_kit import (DOWN, HEADER, MIGRATION, NEW_TABLES, PHOTO, PHOTO_2, ROOT, FakeGoogle, Plant,
                                    day, existing_tables, fingerprint, form_row, sheet, stamp)

# ───────────────────────── reading a Form row (no database) ─────────────────────────


def test_columns_are_found_by_heading_in_any_order():
    shuffled = ['NOTES', 'Timestamp', 'Name:', 'CARRIER/TRANSPORTADOR', 'What lot# did you use?', ' BOL#',
                'PICTURE OF BOL', 'Name of Product: Case Size: Number of Cases (example:coconut-50lbs-32)']
    rows = receiving_form.parse_rows([shuffled, ['', '2/3/2026 11:47:46', 'Arturo', 'Sky Trucking', '260203JA', '632192',
                                                 f'https://drive.google.com/open?id={PHOTO}', 'Sugar brown-50lbs-100']])
    row = rows[0]
    assert (row['row_number'], row['submitted_by'], row['carrier'], row['lot_text'], row['bol_number']) == (
        2, 'Arturo', 'Sky Trucking', '260203JA', '632192')
    assert row['photo_file_ids'] == [PHOTO] and row['submitted_date'] == date(2026, 2, 3)
    assert row['products'][0]['name'] == 'Sugar brown' and row['products'][0]['total_lb'] == 5000


@pytest.mark.parametrize('header', [
    [h for h in HEADER if 'What lot' not in h],                 # a needed column is gone
    [h for h in HEADER if not h.startswith('Name of Product')],  # no product column
    [*HEADER, 'Timestamp'],                                      # two Timestamp columns
    [],
])
def test_a_changed_layout_stops_the_job_instead_of_guessing_a_column(header):
    with pytest.raises(receiving_form.FormLayoutError):
        receiving_form.parse_rows([header, form_row(day(1), 'L1', ['Sugar-50lbs-1'])] if header else [])


@pytest.mark.parametrize('text,name,size,unit,cases,total', [
    ('Sugar 6X-50lbs-225', 'Sugar 6X', 50, 'lb', 225, 11250),
    ('Monk fruit-25kg-5', 'Monk fruit', 25, 'kg', 5, 275.5778),
    ('Chocolate 4M-25lbs-1,600', 'Chocolate 4M', 25, 'lb', 1600, 40000),
    ('Dark chocolate chips 70%-44lbs-50', 'Dark chocolate chips 70%', 44, 'lb', 50, 2200),
    ('Cacao beans hazalnut-25-120', 'Cacao beans hazalnut', 25, None, 120, None),   # no unit: never assumed pounds
    ('Almond flavor-33pcs-33', 'Almond flavor', 33, 'pcs', 33, None),
    ('3 liners roll', '3 liners roll', None, None, None, None),                     # not in the three-part form
    ('Drie mango cubes-5.00kg-231', 'Drie mango cubes', 5, 'kg', 231, 2546.3391),
])
def test_product_text_is_read_from_the_right(text, name, size, unit, cases, total):
    entry = receiving_form.parse_product(text)
    assert (entry['name'], entry['case_size'], entry['case_unit'], entry['cases'], entry['total_lb']) == (
        name, size, unit, cases, total)
    assert entry['text'] == text


def test_lots_photos_and_timestamps():
    assert receiving_form.parse_lots('26-11-12-STAR-001, 26-11-12-STAR-002 / 261112JA') == [
        '26-11-12-STAR-001', '26-11-12-STAR-002', '261112JA']
    assert receiving_form.lot_key('26-11-12-star-001') == receiving_form.lot_key('261112STAR001') == '261112STAR001'
    assert receiving_form.photo_ids(f'https://drive.google.com/open?id={PHOTO}, '
                                    f'https://drive.google.com/file/d/{PHOTO_2}/view') == [PHOTO, PHOTO_2]
    rows = receiving_form.parse_rows([HEADER, form_row(None, 'L1', ['Sugar-50lbs-1']),
                                      form_row(day(1), 'L2', ['Sugar-50lbs-1']), [], ['', '', 'not a date', 'x']],
                                     'America/New_York')
    assert [r['row_number'] for r in rows] == [2, 3, 5]                 # the blank row is skipped, numbering is the sheet's
    assert rows[0]['submitted_date'] is None and rows[2]['submitted_date'] is None
    assert rows[1]['submitted_at'].utcoffset().total_seconds() == -5 * 3600
    # Rows before the start date are left out; an undated row counts only when it sits below a current one.
    assert [r['row_number'] for r in receiving_form.current_rows(rows, day(0))] == [3, 5]
    assert receiving_form.current_rows(rows, day(5)) == []


def test_two_answers_in_the_same_second_stay_two_rows():
    rows = receiving_form.parse_rows([HEADER, form_row(day(1), 'L1', ['Sugar-50lbs-1']),
                                      form_row(day(1), 'L2', ['Honey-50lbs-1'])])
    assert len({r['row_key'] for r in rows}) == 2 and len({r['content_hash'] for r in rows}) == 2


# ───────────────────────── matching (no database) ─────────────────────────

class Names:
    """A stand-in for the product check: fits when the first word is the same."""

    def basis(self, form_name, product_id, product_name):
        return 'same_name' if form_name.split()[0].lower() == product_name.split()[0].lower() else None

    def delivery_basis(self, form_name, product_id, basis):
        return basis


def line(tx, lot_id, code, product, on, name=None, quantity=5000.0):
    return {'transaction_id': tx, 'receipt_number': f'RCV-{tx}', 'business_date': on, 'lot_id': lot_id,
            'lot_code': code, 'product_id': product, 'product_name': name or f'Sugar {product}', 'quantity': quantity}


def match(row_cells, *lines):
    row = receiving_form.parse_rows([HEADER, row_cells])[0]
    return receiving_form.match_row(row, receiving_form.receipt_index(list(lines)), Names())


def test_a_clear_match_links_date_lot_and_product():
    outcome = match(form_row(day(1), '26-11-12-star-001', ['Sugar brown-50lbs-100']),
                    line(7, 70, '26-11-12-STAR-001', 1, day(1)))
    assert outcome['status'] == 'matched' and outcome['reasons'] == []
    link = outcome['links'][0]
    assert (link['transaction_id'], link['lot_id'], link['product_id']) == (7, 70, 1)
    assert link['basis'] == {'lot': 'same lot code', 'date_difference_days': 0, 'product': 'same_name'}


def test_the_form_may_be_filled_one_day_off_but_not_two():
    one = match(form_row(day(2), 'L-1', ['Sugar-50lbs-100']), line(7, 70, 'L-1', 1, day(1)))
    assert one['status'] == 'matched' and one['links'][0]['basis']['date_difference_days'] == -1
    two = match(form_row(day(3), 'L-1', ['Sugar-50lbs-100']), line(7, 70, 'L-1', 1, day(1)))
    assert two['status'] == 'unmatched' and two['links'] == []
    assert 'RCV-7' in two['reasons'][0] and '2 days from the Form date' in two['reasons'][0]


def test_no_receipt_no_lot_no_product_no_timestamp_are_listed_with_the_reason():
    assert match(form_row(day(1), 'L-9', ['Sugar-50lbs-1']), line(7, 70, 'L-1', 1, day(1)))['reasons'] == [
        'No FL receipt uses lot L-9.']
    assert match(form_row(day(1), '', ['Sugar-50lbs-1']))['reasons'] == ['The Form row has no internal lot number.']
    assert match(form_row(day(1), 'L-1', []))['reasons'] == ['The Form row names no product.']
    assert 'could not be read' in match(form_row(None, 'L-1', ['Sugar-50lbs-1']))['reasons'][0]


def test_wording_that_does_not_confirm_the_product_links_generously_and_says_so():
    # Lot and date leave one FL receipt line and one Form product: linked, marked not_confirmed.
    outcome = match(form_row(day(1), 'L-1', ['Honey-50lbs-10']), line(7, 70, 'L-1', 1, day(1), 'Sugar Brown'))
    assert outcome['status'] == 'matched' and outcome['reasons'] == []
    assert outcome['links'][0]['transaction_id'] == 7 and outcome['links'][0]['basis']['product'] == 'not_confirmed'
    # Two receipt lines and two Form products that the wording cannot tell apart: never guessed.
    outcome = match(form_row(day(1), 'L-1, L-2', ['Miel-50lbs-10', 'Avena-50lbs-4']),
                    line(7, 70, 'L-1', 1, day(1), 'Sugar Brown'), line(8, 71, 'L-2', 2, day(1), 'Honey Clover'))
    assert outcome['status'] == 'unmatched' and outcome['links'] == []
    assert sum('cannot be told which product on the Form it is' in r for r in outcome['reasons']) == 2
    assert sum(r.startswith('No FL receipt was found for') for r in outcome['reasons']) == 2
    # One confident match plus exactly one left over on each side: the left-over pair is linked, marked.
    outcome = match(form_row(day(1), 'L-1, L-2', ['Sugar-50lbs-10', 'Miel-50lbs-4']),
                    line(7, 70, 'L-1', 1, day(1), 'Sugar 6X'), line(8, 71, 'L-2', 2, day(1), 'Honey Clover'))
    assert outcome['status'] == 'matched'
    assert sorted((l['transaction_id'], l['basis']['product']) for l in outcome['links']) == [
        (7, 'same_name'), (8, 'not_confirmed')]


def test_a_form_lot_without_its_sequence_number_is_the_same_lot_when_exactly_one_receipt_fits():
    assert receiving_form.short_lot_key('26-11-13-ZORA-001') == '261113ZORA' == receiving_form.short_lot_key('261113zora7')
    assert receiving_form.short_lot_key('261113ZORA') is None and receiving_form.short_lot_key('26-11-13') is None
    assert receiving_form.short_lot_key('122023') is None                # a date alone has no sequence to drop
    assert receiving_form.short_lot_key('26-11-13-A1B2-001') == '261113A1B2'   # the last segment is the sequence
    assert receiving_form.short_lot_key('26-11-13') is None and receiving_form.short_lot_key('2026-11-13') is None
    # The Form says 261113ZORA; FL holds 26-11-13-ZORA-001.
    outcome = match(form_row(day(1), '261113ZORA', ['Sugar-3000lbs-1']), line(7, 70, '26-11-13-ZORA-001', 1, day(1)))
    assert outcome['status'] == 'matched' and outcome['links'][0]['transaction_id'] == 7
    assert outcome['links'][0]['basis'] == {'lot': 'lot code without its sequence number',
                                            'date_difference_days': 0, 'product': 'same_name'}
    # -001 and -002 of the same product that day: more than one fits, so nothing is linked.
    outcome = match(form_row(day(1), '261113ZORA', ['Sugar-3000lbs-1']),
                    line(7, 70, '26-11-13-ZORA-001', 1, day(1)), line(8, 71, '26-11-13-ZORA-002', 1, day(1)))
    assert outcome['links'] == [] and 'More than one FL receipt fits' in outcome['reasons'][0]
    # -001 sugar and -002 honey: the product tells them apart, each Form product gets its one receipt.
    outcome = match(form_row(day(1), '261113ZORA', ['Sugar-50lbs-10', 'Honey-60lbs-4']),
                    line(7, 70, '26-11-13-ZORA-001', 1, day(1), 'Sugar 6X'), line(8, 71, '26-11-13-ZORA-002', 2, day(1), 'Honey Clover'))
    assert outcome['status'] == 'matched' and sorted(l['transaction_id'] for l in outcome['links']) == [7, 8]
    # The exact lot code always wins over a sequence-less reading.
    outcome = match(form_row(day(1), '261113ZORA', ['Sugar-50lbs-10']),
                    line(7, 70, '261113ZORA', 1, day(1)), line(8, 71, '26-11-13-ZORA-001', 1, day(1)))
    assert [l['transaction_id'] for l in outcome['links']] == [7] and outcome['links'][0]['basis']['lot'] == 'same lot code'
    # A short lot AND wording that does not confirm the product: two leniencies, not linked.
    outcome = match(form_row(day(1), '261113ZORA', ['Miel-60lbs-4']), line(7, 70, '26-11-13-ZORA-001', 1, day(1), 'Sugar Brown'))
    assert outcome['status'] == 'unmatched' and outcome['links'] == []
    assert "is the Form's lot with a sequence number added" in outcome['reasons'][0]
    # The date still has to be within a day.
    outcome = match(form_row(day(4), '261113ZORA', ['Sugar-50lbs-10']), line(7, 70, '26-11-13-ZORA-001', 1, day(1)))
    assert outcome['links'] == [] and '3 days from the Form date' in outcome['reasons'][0]
    # Only a missing SEQUENCE is forgiven: a different supplier code is a different lot.
    outcome = match(form_row(day(1), '261113ZOR', ['Sugar-50lbs-10']), line(7, 70, '26-11-13-ZORA-001', 1, day(1)))
    assert outcome['links'] == [] and outcome['reasons'] == ['No FL receipt uses lot 261113ZOR.']


def test_a_lot_on_the_row_with_no_receipt_is_listed_even_when_another_lot_matches():
    outcome = match(form_row(day(1), 'L-1, L-9', ['Sugar-50lbs-10']), line(7, 70, 'L-1', 1, day(1)))
    assert outcome['status'] == 'partly_matched' and [l['transaction_id'] for l in outcome['links']] == [7]
    assert outcome['reasons'] == ['No FL receipt uses lot L-9.']
    # ...and when the other lot's receipt is dated too far from the Form.
    outcome = match(form_row(day(1), 'L-1, L-2', ['Sugar-50lbs-10']),
                    line(7, 70, 'L-1', 1, day(1)), line(8, 71, 'L-2', 1, day(5)))
    assert outcome['status'] == 'partly_matched' and len(outcome['links']) == 1
    assert 'Lot L-2 is on FL receipt RCV-8' in outcome['reasons'][0] and '4 days from the Form date' in outcome['reasons'][0]
    # Nothing matches at all: one line, as before.
    assert match(form_row(day(1), 'L-8, L-9', ['Sugar-50lbs-10']))['reasons'] == ['No FL receipt uses lot L-8, L-9.']


def test_two_receipts_that_both_fit_are_not_chosen_between():
    outcome = match(form_row(day(1), 'L-1', ['Sugar-50lbs-10']),
                    line(7, 70, 'L-1', 1, day(1)), line(8, 71, 'L-1', 2, day(1)))
    assert outcome['status'] == 'unmatched' and outcome['links'] == []
    assert 'More than one FL receipt fits' in outcome['reasons'][0] and 'RCV-7, RCV-8' in outcome['reasons'][0]


def test_a_truck_with_two_products_links_each_and_lists_the_one_with_no_receipt():
    outcome = match(form_row(day(1), 'L-1, L-2', ['Sugar-50lbs-10', 'Honey-50lbs-4', 'Oats-50lbs-2']),
                    line(7, 70, 'L-1', 1, day(1), 'Sugar 6X'), line(8, 71, 'L-2', 2, day(1), 'Honey Clover'))
    assert outcome['status'] == 'partly_matched'
    assert sorted((l['transaction_id'], l['form_product']) for l in outcome['links']) == [
        (7, 'Sugar-50lbs-10'), (8, 'Honey-50lbs-4')]
    assert outcome['reasons'] == ['No FL receipt was found for "Oats-50lbs-2".']


# ───────────────────────── Google: read-only by construction ─────────────────────────

class Http:
    """Records every request the Google client makes."""

    def __init__(self, scope=' '.join(sorted(google_evidence.SCOPES)), status=200):
        self.sent, self.scope, self.status = [], scope, status

    class Answer:
        def __init__(self, status, body):
            self.status_code, self._body = status, body

        def json(self):
            return self._body

    def post(self, url, data=None):
        self.sent.append(('POST', url))
        return self.Answer(self.status, {'access_token': 'at-' + str(len(self.sent)), 'expires_in': 3600,
                                         'scope': self.scope})

    def get(self, url, params=None, headers=None):
        self.sent.append(('GET', url))
        if '/values/' in url:
            return self.Answer(200, {'values': [HEADER, ['', '', '11/12/2026 9:00:00']]})
        if 'sheets.googleapis.com' in url:
            return self.Answer(200, {'properties': {'timeZone': 'America/New_York'},
                                     'sheets': [{'properties': {'sheetId': 77, 'title': receiving_form.TAB}}]})
        return self.Answer(200, {'id': PHOTO, 'name': 'bol.jpg', 'mimeType': 'image/jpeg', 'size': '1234',
                                 'parents': ['folder'], 'trashed': False})


ENV = {'GOOGLE_OAUTH_CLIENT_ID': 'id', 'GOOGLE_OAUTH_CLIENT_SECRET': 'secret', 'GOOGLE_OAUTH_REFRESH_TOKEN': 'refresh'}


def test_the_google_client_only_ever_reads():
    google_evidence._token_cache.clear()
    http = Http()
    client = google_evidence.Client(env=dict(ENV, GOOGLE_OAUTH_REFRESH_TOKEN='refresh-reads'), http=http)
    read = client.sheet(receiving_form.SHEET_ID, receiving_form.TAB)
    assert read['gid'] == 77 and read['time_zone'] == 'America/New_York' and read['values'][0] == HEADER
    assert client.file_metadata(PHOTO)['size'] == 1234
    # One POST, to the token endpoint only; everything sent to Sheets and Drive is a GET.
    assert [m for m, _ in http.sent].count('POST') == 1 and http.sent[0] == ('POST', google_evidence.TOKEN_URL)
    assert all(method == 'GET' for method, url in http.sent if url != google_evidence.TOKEN_URL)
    # Static guard: the module names no call that could change a sheet or a file.
    source = (ROOT / 'google_evidence.py').read_text()
    calls = {node.func.attr for node in ast.walk(ast.parse(source))
             if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)}
    assert not calls & {'put', 'patch', 'delete', 'request'}
    assert not re.search(r'batchUpdate|:append|:clear|/upload/|/permissions|/trash', source)
    assert google_evidence.SCOPES == {'https://www.googleapis.com/auth/drive.readonly',
                                      'https://www.googleapis.com/auth/spreadsheets.readonly'}


@pytest.mark.parametrize('scope', ['https://www.googleapis.com/auth/drive', '',
                                   'https://www.googleapis.com/auth/drive.readonly https://www.googleapis.com/auth/spreadsheets'])
def test_a_sign_in_wider_than_read_only_is_refused(scope):
    google_evidence._token_cache.clear()
    client = google_evidence.Client(env=dict(ENV, GOOGLE_OAUTH_REFRESH_TOKEN='refresh-' + scope[-12:]), http=Http(scope))
    with pytest.raises(google_evidence.GoogleError) as refused:
        client.file_metadata(PHOTO)
    assert refused.value.code == 'SCOPE_TOO_WIDE'


def test_google_errors_never_carry_a_credential():
    google_evidence._token_cache.clear()
    with pytest.raises(google_evidence.GoogleError) as missing:
        google_evidence.Client(env={}, http=Http()).file_metadata(PHOTO)
    assert missing.value.code == 'NOT_CONFIGURED'
    client = google_evidence.Client(env=dict(ENV, GOOGLE_OAUTH_REFRESH_TOKEN='refresh-denied'), http=Http(status=400))
    with pytest.raises(google_evidence.GoogleError) as denied:
        client.file_metadata(PHOTO)
    assert denied.value.code == 'AUTH_FAILED' and 'secret' not in str(denied.value) and 'refresh' not in str(denied.value)
    with pytest.raises(google_evidence.GoogleError) as bad:
        client.file_metadata('../../etc/passwd')
    assert bad.value.code == 'BAD_FILE_ID'


def test_a_download_that_drops_part_way_is_a_google_error_not_a_crash():
    import httpx
    google_evidence._token_cache.clear()
    closed = []

    class Dropping:
        status_code = 200

        def iter_bytes(self):
            yield b'first-piece'
            raise httpx.ReadTimeout('timed out')

        def close(self):
            closed.append(True)

    class StreamHttp(Http):
        def build_request(self, method, url, params=None, headers=None):
            self.sent.append((method, url))
            return (method, url)

        def send(self, request, stream=False):
            return Dropping()

    client = google_evidence.Client(env=dict(ENV, GOOGLE_OAUTH_REFRESH_TOKEN='refresh-drop'), http=StreamHttp())
    chunks = client.open_media(PHOTO)
    assert next(chunks) == b'first-piece'
    with pytest.raises(google_evidence.GoogleError) as dropped:
        next(chunks)
    assert dropped.value.code == 'UNAVAILABLE' and closed == [True]
    with pytest.raises(google_evidence.GoogleError):                     # and so the whole read fails the same way
        client.download(PHOTO)


# ───────────────────────── the nightly sync (database) ─────────────────────────

@pytest.fixture
def plant(db_cursor):
    return Plant(db_cursor)


@pytest.mark.db
def test_sync_links_the_clear_match_and_lists_the_rest(plant):
    sugar = plant.product('Sugar Brown')
    honey = plant.product('Honey Clover')
    sugar_lot, sugar_tx = plant.receive(sugar, 5000, day(1))
    honey_lot, _ = plant.receive(honey, 600, day(1))
    read = sheet(
        plant.form_row(day(-3), sugar_lot, ['Sugar brown-50lbs-100']),                  # before the start date: ignored
        plant.form_row(day(1), sugar_lot, ['Sugar brown-50lbs-100'], photo=[PHOTO, PHOTO_2]),
        plant.form_row(day(1), honey_lot, ['Sugar brown-50lbs-12'], hour=12),           # right lot, other product wording
        plant.form_row(day(2), 'NO-SUCH-LOT', ['Sugar brown-50lbs-1'], bol='ABSENT-913', hour=13),
    )
    outcome = receiving_form.sync(plant.cur, read)
    assert (outcome['rows_read'], outcome['rows_new'], outcome['rows_linked'], outcome['links_new']) == (3, 3, 2, 3)
    plant.cur.execute("""SELECT l.transaction_id, l.lot_id, l.product_id, l.drive_file_id, l.match_basis, r.row_number
                         FROM receipt_bol_links l JOIN receiving_form_rows r ON r.id = l.form_row_id
                         WHERE l.transaction_id = ANY(%s) ORDER BY l.id""", (list(plant.txs),))
    links = plant.cur.fetchall()
    assert [(l['lot_id'], l['product_id'], l['drive_file_id'], l['row_number'], l['match_basis']['product']) for l in links] == [
        (sugar_lot, sugar, PHOTO, 3, 'same_name'), (sugar_lot, sugar, PHOTO_2, 3, 'same_name'),
        (honey_lot, honey, PHOTO, 4, 'not_confirmed')]                  # linked by lot and date; the wording did not confirm it
    assert links[0]['transaction_id'] == sugar_tx and links[0]['match_basis']['date_difference_days'] == 0
    listed = {item['row_number']: item for item in outcome['unmatched']}
    assert sorted(listed) == [5] and listed[5]['reasons'] == ['No FL receipt uses lot NO-SUCH-LOT.']
    assert listed[5]['sheet_row_url'].endswith('#gid=1234&range=A5')
    unconfirmed, = outcome['product_wording_unconfirmed']
    assert unconfirmed['row_number'] == 4 and unconfirmed['linked'][0]['fl_product'] == plant.name('Honey Clover')
    plant.cur.execute('SELECT * FROM receiving_form_sync_runs WHERE id = %s', (outcome['run_id'],))
    run = plant.cur.fetchone()
    assert (run['job_status'], run['rows_read'], run['unmatched_count']) == ('completed', 3, 1)
    assert [item['row_number'] for item in run['summary']['unmatched']] == [5]
    assert [item['row_number'] for item in run['summary']['product_wording_unconfirmed']] == [4]


@pytest.mark.db
def test_sync_links_the_live_forms_short_lot_numbers(plant):
    """The lots as the real Form writes them (261113ZORA) against FL's full codes (26-11-13-ZORA-001)."""
    honey, sugar = plant.product('Honey Clover'), plant.product('Sugar Brown')
    tag = ''.join(chr(ord('G') + int(c, 16)) for c in plant.tag[2:6])    # four letters, like a real supplier code; this test's own
    honey_lot, honey_tx = plant.receive(honey, 3000, day(2), code=f'26-11-13-{tag}-001')
    plant.receive(sugar, 5000, day(5), code=f'26-11-16-{tag}-001')
    plant.receive(sugar, 2500, day(5), code=f'26-11-16-{tag}-002')       # a second sugar lot that day
    outcome = receiving_form.sync(plant.cur, sheet(
        plant.form_row(day(2), f'261113{tag}', ['Honey clover-3000lbs-1']),
        plant.form_row(day(5), f'261116{tag}', ['Sugar brown-50lbs-100'], hour=12)))
    assert outcome['rows_linked'] == 1 and outcome['links_new'] == 1
    plant.cur.execute('SELECT transaction_id, lot_id, match_basis FROM receipt_bol_links WHERE transaction_id = %s', (honey_tx,))
    link = plant.cur.fetchone()
    assert link['lot_id'] == honey_lot and link['match_basis']['lot'] == 'lot code without its sequence number'
    listed, = outcome['unmatched']                                       # two sugar receipts fit: not chosen between
    assert listed['row_number'] == 3 and 'More than one FL receipt fits' in listed['reasons'][0]


@pytest.mark.db
def test_a_second_night_adds_nothing_and_a_changed_row_is_saved_as_a_new_version(plant):
    sugar = plant.product('Sugar Brown')
    lot, _ = plant.receive(sugar, 5000, day(1))
    first = sheet(plant.form_row(day(1), lot, ['Sugar brown-50lbs-100']))
    assert receiving_form.sync(plant.cur, first)['links_new'] == 1
    again = receiving_form.sync(plant.cur, first)
    assert (again['rows_new'], again['links_new'], again['rows_linked']) == (0, 0, 1)
    edited = sheet(plant.form_row(day(1), lot, ['Sugar brown-50lbs-100'], bol='999'))    # someone edited the sheet
    third = receiving_form.sync(plant.cur, edited)
    assert (third['rows_new'], third['links_new']) == (1, 1)
    plant.cur.execute('SELECT bol_number FROM receiving_form_rows WHERE row_key = %s ORDER BY id',
                      (stamp(day(1)) + '|1',))
    assert [r['bol_number'] for r in plant.cur.fetchall()][-2:] == ['880417', '999']     # both versions are kept


@pytest.mark.db
def test_a_voided_receipt_is_not_a_match(plant):
    sugar = plant.product('Sugar Brown')
    lot, tx = plant.receive(sugar, 5000, day(1))
    plant.void(tx)
    outcome = receiving_form.sync(plant.cur, sheet(plant.form_row(day(1), lot, ['Sugar brown-50lbs-100'])))
    assert outcome['links_new'] == 0 and outcome['unmatched'][0]['reasons'] == [f'No FL receipt uses lot {plant.lots[lot]}.']


@pytest.mark.db
def test_the_product_check_uses_the_fl_names_and_never_picks_among_candidates(plant):
    brown, white = plant.product('Sugar Brown'), plant.product('Sugar 6X')
    honey = plant.product('Honey Clover')
    matcher = receiving_form.ProductMatcher(plant.cur)
    assert matcher.basis(plant.name('sugar BROWN'), brown, plant.name('Sugar Brown')) == 'same_name'
    # "<tag> Sugar" could be either sugar: it fits whichever one the receipt (found by lot and date) holds...
    assert matcher.basis(plant.name('Sugar'), brown, plant.name('Sugar Brown')) in ('resolver_candidate', 'resolver_match')
    assert matcher.basis(plant.name('Sugar'), white, plant.name('Sugar 6X')) in ('resolver_candidate', 'resolver_match')
    # ...and never a product it does not name.
    assert matcher.basis(plant.name('Sugar Brown'), honey, plant.name('Honey Clover')) is None
    assert matcher.basis('', brown, plant.name('Sugar Brown')) is None
    plant.cur.execute('SELECT 1 AS ok')                                 # the transaction is still usable
    assert plant.cur.fetchone()['ok'] == 1


@pytest.mark.db
def test_a_form_name_whose_words_are_all_in_the_fl_name_fits_and_a_thousands_comma_is_not_a_word_break(plant):
    assert receiving_form._name_key('Chocolate Chips – 4,000 CT') == {'chocolate', 'chips', '4000', 'ct'}
    assert receiving_form._name_key('1,5 kg, 4,00') == {'1', '5', 'kg', '4', '00'}      # only a real thousands comma
    chips = plant.product('Chocolate Chips – 4,000 CT')
    other = plant.product('Chocolate Chips – 1,000 CT')
    matcher = receiving_form.ProductMatcher(plant.cur)
    full = plant.name('Chocolate Chips – 4,000 CT')
    assert matcher.basis(plant.name('Chocolate Chips 4000'), chips, full) in (
        'words_in_name', 'resolver_match', 'resolver_candidate')
    assert matcher.basis(plant.name('Chocolate Chips 4000'), other, plant.name('Chocolate Chips – 1,000 CT')) is None
    assert matcher.basis('4000', chips, full) is None                    # a number alone names nothing
    # The live Form's row: short lot and the short product wording, one receipt that day.
    tag = ''.join(chr(ord('G') + int(c, 16)) for c in plant.tag[2:6])
    lot, tx = plant.receive(chips, 2000, day(5), code=f'26-11-16-{tag}-001')
    outcome = receiving_form.sync(plant.cur, sheet(plant.form_row(day(5), f'261116{tag}', ['Chocolate Chips 4000-25lbs-80'])),
                                  dry_run=True)
    assert outcome['rows_linked'] == 1 and outcome['unmatched'] == [] and outcome['product_wording_unconfirmed'] == []


@pytest.mark.db
def test_sync_changes_no_existing_table_and_dry_run_writes_nothing(plant):
    sugar = plant.product('Sugar Brown')
    lot, _ = plant.receive(sugar, 5000, day(1))
    read = sheet(plant.form_row(day(1), lot, ['Sugar brown-50lbs-100']), plant.form_row(day(2), 'X-1', ['Oats-50lbs-1']))
    existing = existing_tables(plant.cur)
    assert {'transactions', 'transaction_lines', 'ledger_corrections', 'lots', 'products', 'exceptions'} <= set(existing)
    before, mine = fingerprint(plant.cur, existing), fingerprint(plant.cur, NEW_TABLES)
    dry = receiving_form.sync(plant.cur, read, dry_run=True)
    assert dry['saved'] is False and dry['run_id'] is None and dry['rows_linked'] == 1 and len(dry['unmatched']) == 1
    assert fingerprint(plant.cur, NEW_TABLES) == mine                    # a dry run writes nowhere
    receiving_form.sync(plant.cur, read)
    assert fingerprint(plant.cur, NEW_TABLES) != mine
    assert fingerprint(plant.cur, existing) == before                    # no existing table changed by one byte
    # Static guard: the module's only write statements are INSERTs into the three receiving tables.
    source = (ROOT / 'receiving_form.py').read_text()
    sql = ' '.join(node.value for node in ast.walk(ast.parse(source))
                   if isinstance(node, ast.Constant) and isinstance(node.value, str))
    assert set(re.findall(r'INSERT\s+INTO\s+(\w+)', sql, re.I)) == {
        'receiving_form_sync_runs', 'receiving_form_rows', 'receipt_bol_links'}
    assert not re.search(r'\b(UPDATE\s+\w+\s+SET|DELETE\s+FROM|TRUNCATE|DROP\s+TABLE|ALTER\s+TABLE|FOR\s+UPDATE)\b', sql, re.I)


# ───────────────────────── migration 097 ─────────────────────────

@pytest.mark.db
def test_migration_097_is_additive_append_only_and_reruns(plant):
    cur = plant.cur
    cur.execute(MIGRATION)                                               # a second apply changes nothing
    cur.execute("SELECT count(*) AS n FROM migration_markers WHERE name = '097_trial_recall'")
    assert cur.fetchone()['n'] == 1
    cur.execute("""SELECT c.relname, c.relrowsecurity,
                          (SELECT count(*) FROM pg_policy p WHERE p.polrelid = c.oid) AS policies,
                          (SELECT count(*) FROM pg_trigger t WHERE t.tgrelid = c.oid
                             AND t.tgname = c.relname || '_append_only') AS guards
                   FROM pg_class c WHERE c.relname = ANY(%s) AND c.relkind = 'r'""", (list(NEW_TABLES),))
    rows = cur.fetchall()
    assert len(rows) == 4 and all(r['relrowsecurity'] and r['policies'] == 0 and r['guards'] == 1 for r in rows)
    # No foreign key reaches an existing table: the jobs never lock the ledger.
    cur.execute("""SELECT conrelid::regclass::text AS source, confrelid::regclass::text AS target FROM pg_constraint
                   WHERE contype = 'f' AND conrelid::regclass::text = ANY(%s)""", (list(NEW_TABLES),))
    assert {(r['source'], r['target']) for r in cur.fetchall()} == {('receipt_bol_links', 'receiving_form_rows')}
    sugar = plant.product('Sugar Brown')
    lot, _ = plant.receive(sugar, 5000, day(1))
    receiving_form.sync(cur, sheet(plant.form_row(day(1), lot, ['Sugar brown-50lbs-100'])))
    for statement in ("UPDATE receipt_bol_links SET drive_file_id = 'x'", 'DELETE FROM receiving_form_rows',
                      "UPDATE receiving_form_sync_runs SET job_status = 'failed'", 'DELETE FROM trial_recall_runs'):
        cur.execute('SAVEPOINT guard')
        if statement.startswith('DELETE FROM trial_recall_runs'):
            cur.execute("""INSERT INTO trial_recall_runs (started_at, plant_date, cutoff_date, job_status, job_error,
                                                          email_status)
                           VALUES (now(), current_date, current_date, 'failed', 'x', 'not_attempted')""")
        with pytest.raises(psycopg2.Error):
            cur.execute(statement)
        cur.execute('ROLLBACK TO SAVEPOINT guard')
    cur.execute('SAVEPOINT down')
    with pytest.raises(psycopg2.Error, match='holds rows'):               # the down file never discards saved rows
        cur.execute(DOWN)
    cur.execute('ROLLBACK TO SAVEPOINT down')
    for file in ('migrations/097_trial_recall.sql', 'migrations/down/097_trial_recall_down.sql'):
        text = (ROOT / file).read_text().lower()
        code = '\n'.join(l for l in text.splitlines() if not l.strip().startswith('--'))
        for table in ('transactions', 'transaction_lines', 'lots ', 'ledger_corrections', 'products'):
            assert not re.search(rf'\b(alter table|drop table|update|delete from|references)\s+{table}', code), (file, table)


# ───────────────────────── the routes ─────────────────────────

@pytest.fixture
def linked(client, plant, monkeypatch):
    # `client` first: the app's startup must finish before this test's rows hold their locks.
    sugar = plant.product('Sugar Brown')
    lot, tx = plant.receive(sugar, 5000, day(1))
    receiving_form.sync(plant.cur, sheet(plant.form_row(day(1), lot, ['Sugar brown-50lbs-100'], photo=[PHOTO, PHOTO_2])))
    plant.cur.execute('SELECT receipt_number FROM transactions WHERE id = %s', (tx,))
    google = FakeGoogle(files={PHOTO: {'mime_type': 'image/jpeg', 'size': 1000},
                               PHOTO_2: {'mime_type': 'text/html', 'size': 10}})
    monkeypatch.setattr(receiving_form, 'client_factory', lambda: google)
    return {'receipt': plant.cur.fetchone()['receipt_number'], 'google': google, 'plant': plant}


@pytest.mark.db
def test_bol_photo_is_listed_and_streamed_only_for_a_named_person(client, linked, actors):
    key = lambda who: {'X-API-Key': actors[who]['key']}
    path = f'/receipts/{linked["receipt"]}/bol-photos'
    listed = client.get(path, headers=key('floor'))
    assert listed.status_code == 200, listed.text
    photos = listed.json()['photos']
    assert len(photos) == 2 and photos[0]['form_row_number'] == 2 and photos[0]['bol_number'] == '880417'
    assert 'drive_file_id' not in photos[0]                              # the Drive id never leaves the API
    for who in ('floor', 'office', 'owner'):
        photo = client.get(f'{path}/{photos[0]["photo_id"]}/file', headers=key(who))
        assert photo.status_code == 200 and photo.content == b'photo-bytes'
        assert photo.headers['content-type'] == 'image/jpeg' and photo.headers['cache-control'] == 'private, no-store'
        assert photo.headers['x-content-type-options'] == 'nosniff'
    # No person behind the key, or no key: refused before Drive is ever asked.
    asked = len(linked['google'].calls)
    for suffix in ('', f'/{photos[0]["photo_id"]}/file'):
        assert client.get(path + suffix).status_code == 401
        assert client.get(path + suffix, headers={'X-API-Key': main.API_KEY}).status_code == 403
        if main.DASHBOARD_API_KEY:
            assert client.get(path + suffix, headers={'X-API-Key': main.DASHBOARD_API_KEY}).status_code == 403
        assert client.get(path + suffix, headers=key('retired')).status_code in (401, 403)
    assert len(linked['google'].calls) == asked
    for method in ('post', 'put', 'patch', 'delete'):
        assert getattr(client, method)(path, headers=key('owner')).status_code == 405


@pytest.mark.db
def test_a_person_tapped_on_the_name_screen_can_open_the_photo_and_only_michael_the_lists(client, people, linked):
    path = f'/receipts/{linked["receipt"]}/bol-photos'
    for name in ('Arturo', 'Luz', 'Miriam', 'Michael'):
        listed = client.get(path, headers={'X-FL-Person': name})
        assert listed.status_code == 200, listed.text
        photo = client.get(f'{path}/{listed.json()["photos"][0]["photo_id"]}/file', headers={'X-FL-Person': name})
        assert photo.status_code == 200 and photo.content == b'photo-bytes'
    for route in ('/verification/receiving-form/unmatched', '/verification/trial-recall/runs'):
        assert client.get(route, headers={'X-FL-Person': 'Arturo'}).status_code == 403
        assert client.get(route, headers={'X-FL-Person': 'Michael'}).status_code == 200


@pytest.mark.db
def test_only_a_linked_photo_of_that_receipt_is_ever_served(client, linked, actors):
    key = {'X-API-Key': actors['office']['key']}
    path = f'/receipts/{linked["receipt"]}/bol-photos'
    first, second = (p['photo_id'] for p in client.get(path, headers=key).json()['photos'])
    assert client.get(f'{path}/999999999/file', headers=key).status_code == 404
    assert client.get(f'/receipts/RCV-NOT-THIS-ONE/bol-photos/{first}/file', headers=key).status_code == 404
    assert client.get('/receipts/RCV-NOT-THIS-ONE/bol-photos', headers=key).json()['photos'] == []
    refused = client.get(f'{path}/{second}/file', headers=key)            # the linked file is not a photo
    assert refused.status_code == 404 and refused.json()['detail']['error_code'] == 'BOL_PHOTO_NOT_FOUND'
    assert ('media', PHOTO_2) not in linked['google'].calls
    linked['google'].files[PHOTO]['size'] = google_evidence.MAX_PHOTO_BYTES + 1
    assert client.get(f'{path}/{first}/file', headers=key).status_code == 413
    linked['google'].files[PHOTO] = {'mime_type': 'image/jpeg', 'size': 5, 'trashed': True}
    assert client.get(f'{path}/{first}/file', headers=key).status_code == 404
    del linked['google'].files[PHOTO]                                      # deleted from Drive
    assert client.get(f'{path}/{first}/file', headers=key).status_code == 404


@pytest.mark.db
def test_a_receipt_shows_only_what_the_latest_read_stands_behind(client, plant, actors, monkeypatch):
    key = {'X-API-Key': actors['office']['key']}
    google = FakeGoogle(files={PHOTO: {'mime_type': 'image/jpeg', 'size': 9}, PHOTO_2: {'mime_type': 'image/jpeg', 'size': 9}})
    monkeypatch.setattr(receiving_form, 'client_factory', lambda: google)
    sugar = plant.product('Sugar Brown')
    lot, tx = plant.receive(sugar, 5000, day(1))
    plant.cur.execute('SELECT receipt_number FROM transactions WHERE id = %s', (tx,))
    path = f'/receipts/{plant.cur.fetchone()["receipt_number"]}/bol-photos'
    first = sheet(plant.form_row(day(1), lot, ['Sugar brown-50lbs-100'], photo=PHOTO))
    edited = sheet(plant.form_row(day(1), lot, ['Sugar brown-50lbs-100'], photo=PHOTO_2))

    def served():
        """The Drive files the receipt's buttons would open."""
        ids = [p['photo_id'] for p in client.get(path, headers=key).json()['photos']]
        before = len(google.calls)
        assert all(client.get(f'{path}/{i}/file', headers=key).status_code == 200 for i in ids)
        return ids, [call[1] for call in google.calls[before:] if call[0] == 'media']

    receiving_form.sync(plant.cur, first)
    original_ids, files = served()
    assert files == [PHOTO]
    receiving_form.sync(plant.cur, edited)                               # the photo link was changed in the sheet
    edited_ids, files = served()
    assert files == [PHOTO_2] and edited_ids != original_ids
    assert client.get(f'{path}/{original_ids[0]}/file', headers=key).status_code == 404   # the old one is no longer served
    reverted = receiving_form.sync(plant.cur, first)                     # ...and changed back
    assert reverted['rows_new'] == 0 and reverted['links_new'] == 0      # nothing new is saved for wording seen before
    again_ids, files = served()
    assert (again_ids, files) == (original_ids, [PHOTO])                 # the receipt follows the sheet as it is now
    assert client.get(f'{path}/{edited_ids[0]}/file', headers=key).status_code == 404
    plant.void(tx)                                                       # the receipt is voided later
    receiving_form.sync(plant.cur, first)
    assert served() == ([], [])
    receiving_form.record_failed_sync(plant.cur, 'UNAVAILABLE')          # a failed night changes nothing shown
    assert served() == ([], [])


@pytest.mark.db
def test_photo_folder_lock_and_google_not_set_up(client, linked, actors, monkeypatch):
    key = {'X-API-Key': actors['floor']['key']}
    path = f'/receipts/{linked["receipt"]}/bol-photos'
    first = client.get(path, headers=key).json()['photos'][0]['photo_id']
    monkeypatch.setenv('RECEIVING_FORM_PHOTO_FOLDER_ID', 'the-form-folder')
    assert client.get(f'{path}/{first}/file', headers=key).status_code == 404     # not in the Form's folder
    linked['google'].files[PHOTO]['parents'] = ['the-form-folder']
    assert client.get(f'{path}/{first}/file', headers=key).status_code == 200
    monkeypatch.setattr(receiving_form, 'client_factory', lambda: google_evidence.Client(env={}))
    missing = client.get(f'{path}/{first}/file', headers=key)
    assert missing.status_code == 503 and missing.json()['detail']['error_code'] == 'BOL_PHOTO_NOT_CONFIGURED'


@pytest.mark.db
def test_before_migration_097_the_receipt_simply_has_no_bol_photo(client, linked, actors, monkeypatch):
    monkeypatch.setattr(receiving_form, 'migration_applied', lambda cur: False)
    key = {'X-API-Key': actors['floor']['key']}
    assert client.get(f'/receipts/{linked["receipt"]}/bol-photos', headers=key).json()['photos'] == []
    assert client.get(f'/receipts/{linked["receipt"]}/bol-photos/1/file', headers=key).status_code == 404
    assert client.get('/verification/receiving-form/unmatched',
                      headers={'X-API-Key': actors['owner']['key']}).status_code == 503


@pytest.mark.db
def test_the_owner_list_of_form_rows_with_no_matching_receipt(client, plant, actors):
    key = lambda who: {'X-API-Key': actors[who]['key']}
    empty = client.get('/verification/receiving-form/unmatched', headers=key('owner'))
    assert empty.status_code == 200
    sugar = plant.product('Sugar Brown')
    lot, _ = plant.receive(sugar, 5000, day(1))
    receiving_form.sync(plant.cur, sheet(plant.form_row(day(1), lot, ['Sugar brown-50lbs-100']),
                                         plant.form_row(day(2), 'GHOST-1', ['Sugar brown-50lbs-7'], bol='ABSENT-913', hour=14)))
    receiving_form.record_failed_sync(plant.cur, 'AUTH_FAILED')              # a later night that could not read the sheet
    for who in ('owner', 'office'):
        answer = client.get('/verification/receiving-form/unmatched', headers=key(who))
        assert answer.status_code == 200, answer.text
        body = answer.json()
        assert body['title'] == 'Receiving form row with no matching FL receipt'
        assert [u['row_number'] for u in body['unmatched']] == [3] and body['unmatched'][0]['lot_text'] == 'GHOST-1'
        assert body['sync']['unmatched_count'] == 1 and body['later_failure']['job_error'] == 'AUTH_FAILED'
        assert body['product_wording_unconfirmed'] == []
    assert client.get('/verification/receiving-form/unmatched', headers=key('floor')).status_code == 403
    assert client.get('/verification/receiving-form/unmatched').status_code == 401
    assert client.get('/verification/receiving-form/unmatched', headers={'X-API-Key': main.API_KEY}).status_code == 200


def test_gpt_schemas_are_untouched_and_the_routes_stay_out_of_openapi():
    methods = {'get', 'post', 'put', 'patch', 'delete'}
    for path, operations in (('openapi-gpt-v3.yaml', 30), ('gpt-configs/schemas/openapi-floor.yaml', 22)):
        text = (ROOT / path).read_text(encoding='utf-8')
        spec = yaml.safe_load(text)
        assert sum(1 for item in spec['paths'].values() for m in item if m in methods) == operations, path
        assert 'bol-photos' not in text and 'trial-recall' not in text and 'receiving-form' not in text, path
    documented = main.app.openapi()['paths']
    assert not [p for p in documented if 'bol-photos' in p or 'receiving-form' in p or 'trial-recall' in p]
    served = {(m, r.path) for r in main.app.routes for m in getattr(r, 'methods', ())
              if 'bol-photos' in r.path or 'receiving-form' in r.path}
    assert served == set(receiving_form.ROUTES) and all(m == 'GET' for m, _ in served)
    # Named people reach the photo routes (also when tapped on an approved browser); the public dashboard key never does.
    assert receiving_form.PHOTO_ROUTES <= main.ACTOR_WRITE_ALLOWLIST and receiving_form.PHOTO_ROUTES <= main.SELECTION_ALLOWLIST
    assert not receiving_form.ROUTES & main.DASHBOARD_KEY_ALLOWLIST and not receiving_form.ROUTES & main.READONLY_KEY_ALLOWLIST
    assert not receiving_form.OWNER_ROUTES & main.SELECTION_ALLOWLIST


# ───────────────────────── the command and the nightly hook ─────────────────────────

def test_the_nightly_hooks_are_off_unless_switched_on(monkeypatch):
    launched = []

    class Done:
        returncode = 0

    monkeypatch.setattr(exceptions_sweep.subprocess, 'run', lambda cmd, check: launched.append(cmd) or Done())
    for name in ('RECEIVING_FORM_SYNC_ENABLED', 'TRIAL_RECALL_ENABLED'):
        monkeypatch.delenv(name, raising=False)
    assert exceptions_sweep.run_receiving_form_sync() == 0 and exceptions_sweep.run_trial_recall() == 0 and launched == []
    monkeypatch.setenv('RECEIVING_FORM_SYNC_ENABLED', '1')
    monkeypatch.setenv('TRIAL_RECALL_ENABLED', 'true')
    assert exceptions_sweep.run_receiving_form_sync() == 0 and exceptions_sweep.run_trial_recall() == 0
    assert [cmd[1].rsplit('/', 1)[-1] for cmd in launched] == ['receiving_form_sync.py', 'trial_recall_drill.py']
    assert launched[1][2:] == ['--scheduled'] and launched[0][2:] == []


@pytest.mark.db
def test_the_command_reads_the_sheet_before_the_database_and_notes_a_failed_read(plant, monkeypatch):
    google = FakeGoogle([HEADER, plant.form_row(day(1), 'NO-LOT', ['Sugar-50lbs-1'])])
    read = receiving_form_sync.read_sheet(google)
    assert google.calls == [('sheet', receiving_form.SHEET_ID, receiving_form.TAB)]
    assert read['sheet_id'] == receiving_form.SHEET_ID and read['gid'] == 1234
    receiving_form.record_failed_sync(plant.cur, 'FormLayoutError')
    plant.cur.execute("SELECT job_status, job_error FROM receiving_form_sync_runs ORDER BY id DESC LIMIT 1")
    assert tuple(plant.cur.fetchone().values()) == ('failed', 'FormLayoutError')


@pytest.mark.parametrize('typed', ['26-11-12-ZORB-001', '11-12-2026-ZORA-001', '11/12/26-ZORA-001',
                                   '26-11-12-ZORAX-001', 'ZORA-26-11-12-001', ''])
def test_unique_bol_can_confirm_a_mistyped_or_missing_lot(typed):
    delivery = dict(line(8, 17, '26-11-12-ZORA-001', 29, day(1)), bol_reference='XZ-871')
    result = match(form_row(day(2), typed, ['Sugar-50lbs-100'], bol='xz-871', name='Sky'), delivery)
    assert result['status'] == 'matched' and result['reasons'] == []
    assert result['links'][0]['basis']['lot'] == receiving_form.BOL_FALLBACK


def test_no_bol_guessing():
    delivery = dict(line(8, 17, 'ZORA-001', 29, day(1)), bol_reference='XZ-871')
    row = form_row(day(2), 'ZORB', ['Sugar-50lbs-100'], bol='XZ-871', name='Sky')
    for changes in ({'business_date': day(4)}, {'product_name': 'Flour'}, {'bol_reference': 'XZ-8712'},
                    {'bol_reference': None}, {'repeated_bol': True}):
        assert not match(row, dict(delivery, **changes))['links']
    for other in (dict(delivery, transaction_id=9, business_date=day(8)), dict(delivery, lot_id=18)):
        assert not match(row, delivery, other)['links']


@pytest.mark.db
def test_even_an_old_duplicate_prevents_a_bol_link_until_voided(plant):
    product = plant.product('Cocoa')
    _, old = plant.receive(product, 500, day(-10), bol='XR-020')
    plant.receive(product, 500, day(1), bol='XR-020')
    read = sheet(plant.form_row(day(1), '', ['Cocoa-50lbs-10'], bol='XR-020', name='Sky'))
    assert receiving_form.sync(plant.cur, read)['rows_linked'] == 0
    plant.void(old)
    answer = receiving_form.sync(plant.cur, read)
    assert answer['rows_linked'] == 1 and '(blank)' in answer['lot_warnings'][0]


class Shelf(receiving_form.ProductMatcher):
    """The real product check over a made-up catalog. The resolver names every product sharing a word stem."""

    CATALOG = [(1, 'Rye Cracker Crumbs – 40 LB', 'ingredient'), (2, 'Rye Cracker Crumbs – 5 LB', 'finished'),
               (3, 'Box ZK4 Crumb', 'packaging'), (4, 'Peas', 'ingredient'), (5, 'Pea Flour', 'ingredient'),
               (6, 'Box Q57', 'packaging'), (7, 'Box 31 46', 'packaging'), (8, 'Box 63', 'packaging'),
               (9, 'Starch – 8W', 'ingredient'), (10, 'Box W8', 'packaging'), (11, 'Box 72K', 'packaging'),
               (12, 'Carton K72', 'packaging'), (13, 'Bag Green #5', 'packaging')]

    def __init__(self):
        super().__init__(None)
        self.catalog = [dict(zip(('id', 'name', 'type'), row)) for row in self.CATALOG]

    def lookup(self, text):
        words = receiving_form._singular_key(text)
        return {'match_id': None, 'candidate_ids': frozenset(
            p['id'] for p in self.catalog if words & receiving_form._singular_key(p['name']))}


def shelf_match(cells, *lines):
    row = receiving_form.parse_rows([HEADER, cells])[0]
    return receiving_form.match_row(row, receiving_form.receipt_index(list(lines)), Shelf())


def test_a_bol_match_accepts_the_only_purchased_product_the_wording_can_mean():
    def arrived(product, name):
        return dict(line(8, 17, '26-11-12-ZORA-001', product, day(1), name, 480), bol_reference='FICT-44')

    def typed(name):
        return form_row(day(1), '', [name + '-40lbs-12'], bol='FICT-44', name='Sky')
    # The finished 5 LB product and a box share the words; only one PURCHASED product holds them all.
    outcome = shelf_match(typed('Rye Crumb'), arrived(1, 'Rye Cracker Crumbs – 40 LB'))
    assert outcome['status'] == 'matched' and outcome['reasons'] == []
    assert outcome['links'][0]['basis']['product'] == receiving_form.ONLY_PURCHASED
    # Two purchased products fit ("Pea": Peas or Pea Flour): never chosen between.
    assert shelf_match(typed('Pea'), arrived(4, 'Peas'))['links'] == []
    # The receipt is for another product than the one the wording means, or the wording is only a number.
    assert shelf_match(typed('Rye Crumb'), arrived(4, 'Peas'))['links'] == []
    assert shelf_match(typed('40'), arrived(1, 'Rye Cracker Crumbs – 40 LB'))['links'] == []


def test_the_bol_product_check_looks_at_every_purchased_product_whatever_the_resolver_says():
    shelf = Shelf()
    # The wording is exactly a finished product's name: the delivery is still the purchased one.
    shelf.catalog.append({'id': 20, 'name': 'Rye Crumb', 'type': 'finished'})
    assert shelf.delivery_basis('Rye Crumb', 1, None) == receiving_form.ONLY_PURCHASED
    assert shelf.delivery_basis('Rye Crumb', 2, 'resolver_candidate') is None        # a finished product is no delivery
    # Nine grades: one more than the resolver ever returns. None of them is picked, on any basis.
    shelf.catalog += [{'id': 30 + n, 'name': f'Corn Meal Grade {n}', 'type': 'ingredient'} for n in range(9)]
    for basis in (None, 'resolver_candidate', 'words_in_name', 'resolver_match'):
        assert shelf.delivery_basis('Corn Meal', 38, basis) is None
    assert shelf.delivery_basis('Corn Meal Grade 8', 38, 'same_name') == 'same_name'
    # A learned alias has words of its own; a name nobody can place stays unconfirmed.
    assert shelf.delivery_basis('Guisantes', 4, 'resolver_match') == 'resolver_match'
    assert shelf.delivery_basis('Guisantes', 4, None) is None


def test_a_note_typed_beside_the_last_column_does_not_stop_the_nightly_read():
    cells = form_row(day(1), '26-11-12-ZORA-001', ['Peas-50lbs-4'])
    cells += [''] * (len(HEADER) - len(cells)) + ['call them']
    row, = receiving_form.parse_rows([HEADER, cells])
    assert row['raw'][f'column {len(HEADER) + 1}'] == 'call them' and row['products'][0]['name'] == 'Peas'


def test_a_singular_name_and_a_lot_without_its_sequence_number_still_match():
    outcome = shelf_match(form_row(day(1), '261112ZORA', ['Pea-50lbs-700'], bol='FICT-45', name='Sky'),
                          line(8, 17, '26-11-12-ZORA-001', 4, day(1), 'Peas'))
    assert outcome['status'] == 'matched' and outcome['links'][0]['lot_id'] == 17


@pytest.mark.parametrize('products', [['57Q-1lbs-2000', '31/46-1lbs-2000'], ['Cases57Q-1lbs-2000'], ['Q57'],
                                      ['Cardboard Q-57-1lbs-300'], ['Box 31-46-1lbs-9', 'Empty bags']])
def test_boxes_typed_by_their_code_are_packaging(products):
    outcome = shelf_match(form_row(day(1), '', products, bol='FICT-46', name='Sky'))
    assert outcome == {'status': receiving_form.PACKAGING, 'links': [], 'reasons': []}


@pytest.mark.parametrize('products', [
    ['57Q-50lbs-40'],                  # a real weight: could be an ingredient
    ['8W-1lbs-200'],                   # an ingredient has this code in its name too
    ['63-1lbs-200'],                   # one number alone says too little
    ['46/31-1lbs-200'],                # another size, not in the catalog
    ['72K-1lbs-200'],                  # two boxes have this code
    ['5 green-1lbs-200'],              # a bag, and words: not a short code
    ['57Q-1lbs-200', 'Peas-50lbs-4'],  # an ingredient on the same truck
    ['57Q peas-1lbs-200'], ['88Z-1lbs-200']])
def test_a_code_that_could_hide_an_ingredient_stays_in_the_test(products):
    outcome = shelf_match(form_row(day(1), '', products, bol='FICT-46', name='Sky'))
    assert outcome['status'] == 'unmatched' and outcome['reasons']


def test_a_box_code_is_not_trusted_when_something_points_at_a_received_ingredient():
    def status(lot='', **receipt):
        delivery = dict(line(8, 17, '26-11-12-ZORA-001', 4, day(1), 'Peas'), product_type='ingredient', **receipt)
        return shelf_match(form_row(day(1), lot, ['57Q-1lbs-200'], bol='FICT-46', name='Sky'), delivery)['status']
    assert status(bol_reference='FICT-99') == receiving_form.PACKAGING
    assert status(bol_reference='FICT-46') == 'unmatched'                # FL received peas under this BOL
    assert status(lot='26-11-12-ZORQ-001', bol_reference='FICT-99') == 'unmatched'      # an internal lot was written


@pytest.mark.db
@pytest.mark.parametrize('kind, shown', [('bol', 0), ('lot_tag', 0), ('truck_photo', 0), ('correction_photo', 2)])
def test_the_form_photo_is_offered_only_when_fl_has_no_delivery_photo(client, linked, actors, kind, shown):
    path, key = f'/receipts/{linked["receipt"]}/bol-photos', {'X-API-Key': actors['floor']['key']}
    assert len(client.get(path, headers=key).json()['photos']) == 2
    cur = linked['plant'].cur
    cur.execute("""INSERT INTO attachments
                       (transaction_id, kind, attachment_ref, storage_path, sha256, content_type, bytes, uploaded_by_actor_id)
                   SELECT id, %s, 'fake-82', 'test/82', repeat('a', 64), 'image/jpeg', 512, %s
                   FROM transactions WHERE receipt_number = %s""", (kind, linked['plant'].actor, linked['receipt']))
    assert len(client.get(path, headers=key).json()['photos']) == shown


def test_two_form_products_on_one_fl_receipt_line_are_never_silently_one():
    outcome = shelf_match(form_row(day(1), '26-11-12-ZORA-001', ['Peas-50lbs-10', 'Peas-25lbs-20']),
                          line(8, 17, '26-11-12-ZORA-001', 4, day(1), 'Peas', 500.0))
    assert outcome['status'] == 'partly_matched' and len(outcome['links']) == 1
    assert 'Peas-25lbs-20' in outcome['reasons'][0] and 'whole delivery' in outcome['reasons'][0]


def test_a_product_the_plant_makes_is_never_a_delivery_even_by_its_exact_name():
    made = dict(line(8, 17, '26-11-12-ZORA-001', 2, day(1), 'Rye Cracker Crumbs – 5 LB'), bol_reference='FICT-44',
                product_type='finished')
    by_bol = shelf_match(form_row(day(1), '', ['Rye Cracker Crumbs 5 LB-5lbs-12'], bol='FICT-44', name='Sky'), made)
    assert by_bol['links'] == [] and by_bol['reasons']
    by_lot = shelf_match(form_row(day(1), '26-11-12-ZORA-001', ['Rye Cracker Crumbs 5 LB-5lbs-12'], bol='FICT-45'), made)
    assert by_lot['status'] == 'unmatched' and len(by_lot['reasons']) == 1
    assert 'which the plant makes' in by_lot['reasons'][0]


def test_two_deliveries_never_share_one_fl_receipt_line():
    def rows(*bols):
        return receiving_form.parse_rows([HEADER] + [
            form_row(day(1), '26-11-12-ZORA-001', ['Peas-50lbs-10'], bol=bol, hour=9 + n) for n, bol in enumerate(bols)])

    def outcomes(fl_bol, *bols):
        index = receiving_form.receipt_index([dict(line(8, 17, '26-11-12-ZORA-001', 4, day(1), 'Peas', 500.0),
                                                   bol_reference=fl_bol)])
        found = receiving_form.match_rows(rows(*bols), index, Shelf())
        return [found[n]['status'] for n in sorted(found)], found
    # FL holds the first delivery only: the second is listed, not hidden behind the first.
    statuses, found = outcomes('FICT-44', 'FICT-44', 'FICT-45')
    assert statuses == ['matched', 'unmatched']
    assert 'Form row 2' in found[3]['reasons'][0] and 'both deliveries' in found[3]['reasons'][0]
    assert outcomes(None, 'FICT-44', 'FICT-45')[0] == ['unmatched', 'unmatched']     # nobody can tell which one it is
    assert outcomes('FICT-44', 'FICT-44', 'BOL: fict 44')[0] == ['unmatched', 'unmatched']    # duplicate claims
    assert outcomes('FICT-44', 'FICT-44', '')[0] == ['matched', 'unmatched']


class DeliveryCatalog(Shelf):
    CATALOG = [
        (1, 'Chocolate Chips – Sugar Free', 'ingredient'), (2, 'Chocolate Chips', 'ingredient'),
        (3, 'Almonds – Slivered', 'ingredient'), (4, 'Flax – Seed', 'ingredient'),
        (5, 'Cranberries', 'ingredient'), (6, 'Raisins', 'ingredient'),
    ]


def delivery_line(product, weight, code, bol):
    return dict(line(product, product, code, product, day(1), DeliveryCatalog.CATALOG[product-1][1], weight),
                uom='lb', product_type='ingredient', bol_reference=bol, repeated_bol=True)


def delivery_match(lot, products, bol, *lines):
    row = receiving_form.parse_rows([HEADER, form_row(day(1), lot, products, bol=bol)])[0]
    return receiving_form.match_row(row, receiving_form.receipt_index(lines), DeliveryCatalog())


def test_row_169_sugarless_requires_the_right_chips_paper_date_and_pounds():
    chips = delivery_line(1, 200, 'TEST-A-001', 'T-169')

    def match_chips(*lines):
        return delivery_match('TEST-A', ['Chocolate Sugarless-25lbs-8', 'Cranberries-25lb-6', 'Raisins-30lbs-6'],
                              'T-169', *lines, delivery_line(5, 150, 'TEST-A-002', 'T-169'),
                              delivery_line(6, 180, 'TEST-A-003', 'T-169'))
    result = match_chips(chips)
    assert result['status'] == 'matched'
    assert [r['product_id'] for r in result['links']] == [1, 5, 6]
    assert match_chips()['status'] == 'partly_matched'
    for change in [dict(quantity=201), dict(business_date=day(2)), dict(bol_reference='T-999'),
                   dict(product_id=2, product_name='Chocolate Chips')]:
        assert match_chips(dict(chips, **change))['status'] == 'partly_matched'


def test_row_170_shared_bol_needs_one_exact_receipt_per_product_and_warns():
    almonds = delivery_line(3, 300, 'TEST-DUTV-001', 'T-170')
    flax = delivery_line(4, 125, 'TEST-DUTV-002', 'T-170')

    def shared(*lines):
        return delivery_match('TEST-DUTC', ['Almond Slivered-25lbs-12', 'Flax seeds-25lbs-5'],
                              'T-170', almonds, *lines)
    result = shared(flax)
    assert result['status'] == 'matched'
    assert [r['product_id'] for r in result['links']] == [3, 4]
    for link in result['links']:
        assert link['basis']['lot'] == receiving_form.SHARED_BOL
        warning = receiving_form.lot_warning(dict(row_number=170, lot_text='TEST-DUTC'), link)
        assert 'DUTC' in warning and 'DUTV' in warning and 'quantity' in warning
    assert shared()['status'] != 'matched'
    for change in [dict(quantity=126), dict(uom='case'), dict(business_date=day(2)),
                   dict(bol_reference='T-999'), dict(product_id=2, product_name='Chocolate Chips')]:
        assert shared(dict(flax, **change))['status'] != 'matched'
    duplicate = dict(flax, transaction_id=10)
    assert shared(flax, dict(duplicate, quantity=120))['status'] == 'matched'
    ambiguous = shared(flax, duplicate)
    assert ambiguous['status'] == 'partly_matched'
    assert [r['product_id'] for r in ambiguous['links']] == [3]


def test_row_171_clear_tape_and_stretch_wrap_only():
    supplies = ['Clear tape-1lbs-15', 'Stretch Wrap-1lbs-40']
    assert delivery_match('', supplies, 'T-171')['status'] == receiving_form.PACKAGING
    assert delivery_match('', supplies + ['Flax seeds-25lbs-5'], 'T-171')['status'] == 'unmatched'


@pytest.mark.parametrize('lots', [('X', 'Y'), ('X', 'X'), ('DUTV-002', 'DUTV-002')])
def test_review_one_line_cannot_prove_two_form_rows(lots):
    lines = [delivery_line(3, 300, 'DUTV-001', 'T-170'), delivery_line(4, 125, 'DUTV-002', 'T-170')]
    rows = receiving_form.parse_rows([HEADER] + [
        form_row(day(1), lot, ['Flax seeds-25lbs-5'], bol='T-170', hour=9+n) for n, lot in enumerate(lots)])
    found = receiving_form.match_rows(rows, receiving_form.receipt_index(lines), DeliveryCatalog())
    assert [r['status'] for r in found.values()] == ['unmatched', 'unmatched']
    assert all(r['reasons'] and not r['links'] for r in found.values())


@pytest.mark.parametrize('date', [day(-10), day(1)])
def test_review_conflicting_lot_belongs_to_another_receipt(date):
    other = dict(delivery_line(4, 125, 'OTHER-001', 'OTHER-90'), business_date=date, transaction_id=23, lot_id=23)
    result = delivery_match('OTHER-001', ['Flax seeds-25lbs-5'], 'T-170',
                            delivery_line(3, 300, 'DUTV-001', 'T-170'),
                            delivery_line(4, 125, 'DUTV-002', 'T-170'), other)
    assert result['status'] == 'unmatched' and not result['links'] and result['reasons']


def test_review_wrong_weight_is_not_a_unique_bol_match():
    flax = dict(delivery_line(4, 126, 'DUTV-002', 'T-170'), repeated_bol=False)
    result = delivery_match('UNKNOWN', ['Flax seeds-25lbs-5'], 'T-170', flax)
    assert result['status'] == 'unmatched' and not result['links']


@pytest.mark.db
def test_review_lot_conflict_also_checks_receipts_before_cutoff(plant):
    product = plant.product('Cocoa')
    old, _ = plant.receive(product, 500, day(-10), bol='OLD-1')
    plant.receive(product, 500, day(1), bol='NEW-2')
    read = sheet(plant.form_row(day(1), old, ['Cocoa-50lbs-10'], bol='NEW-2'))
    assert receiving_form.sync(plant.cur, read, dry_run=True)['rows_linked'] == 0


def test_pound_labelled_bags_are_ledger_pounds_on_a_unique_bol():
    flax = dict(delivery_line(4, 125, 'DUTV-002', 'T-170'), uom='25 lb bag', repeated_bol=False)
    for line, expected in [(flax, 'matched'), (dict(flax, quantity=126), 'unmatched')]:
        assert delivery_match('UNKNOWN', ['Flax seeds-25lbs-5'], 'T-170', line)['status'] == expected


def test_even_a_confirmed_lot_cannot_hide_wrong_pounds_on_unique_bol():
    flax = dict(delivery_line(4, 126, 'DUTV-002', 'T-170'), repeated_bol=False)
    result = delivery_match('DUTV-002', ['Flax seeds-25lbs-5'], 'T-170', flax)
    assert result['status'] == 'partly_matched' and '125' in result['reasons'][0]
