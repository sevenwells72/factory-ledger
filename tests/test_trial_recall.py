"""Trial recall (trial_recall.py, scripts/trial_recall_drill.py, migration 097).

Pins the rules of the drill: strictly read-only on the ledger; posted
current-ledger data only; an unreadable BOL is UNVERIFIED, never PASS; all three
values shown on a disagreement; nothing before the cutoff is tested; nothing
eligible is "No eligible lot", not a failure.
"""
import ast
from datetime import datetime, timedelta, timezone
import os
import random
import re

import pytest

import extraction
import google_evidence
import main
import receiving_form
import reconciliation
import trial_recall
from scripts import trial_recall_drill
from tests.test_actor_attribution import actors, client  # noqa: F401
from tests.trial_recall_kit import (CUTOFF, NEW_TABLES, PHOTO, PHOTO_2, ROOT, FakeGoogle, Plant, day,
                                    existing_tables, fingerprint, sheet)

RUN_AT = datetime(2026, 11, 18, 8, 0, tzinfo=timezone.utc)        # Wed Nov 18, 03:00 Eastern


@pytest.fixture
def plant(db_cursor):
    return Plant(db_cursor)


@pytest.fixture(autouse=True)
def one_cutoff(request, monkeypatch):
    """The rules around the cutoff are pinned with one date for everything. The tests marked
    `real_dates` use the two real ones: deliveries from November 11, products from November 20."""
    if not request.node.get_closest_marker('real_dates'):
        monkeypatch.setattr(trial_recall, 'MADE_CUTOFF', CUTOFF)


def good_bol(plant, **changes):
    """What the extraction model reads from a BOL that agrees with the Form row and FL."""
    bol = {'readable': True, 'supplier_name': plant.supplier_name, 'manufacturer_name': 'Domino Foods',
           'carrier_name': 'Sky Trucking Trucking', 'bol_number': '880417', 'reference_numbers': ['PO 4412'],
           'document_date': None,
           'lines': [{'description': plant.name('Sugar Brown'), 'quantity': 225, 'unit': 'BAGS', 'lot_numbers': ['SUP-1']}]}
    bol.update(changes)
    return bol


def drill(plant, read, *, bol=None, google=None, extractor=None, seed=0, cutoff=CUTOFF):
    google = google or FakeGoogle(read['values'])
    data = trial_recall.load(plant.cur, read, cutoff=cutoff, rng=random.Random(seed))
    read_bol = bol if bol is not None else good_bol(plant)
    trial_recall.gather_evidence(data, google, extractor or (
        lambda content, mime: {'extraction': read_bol, 'extraction_model': 'test-model'}))
    trial_recall.confirm_names(plant.cur, data)
    analysis = trial_recall.analyse(data)
    return analysis, trial_recall.render_email(analysis, RUN_AT)


def clean(plant, **options):
    chain = plant.chain(**options)
    read = sheet(plant.form_row(chain['on'], chain['sugar_lot'], ['Sugar brown-50lbs-225']))
    return chain, read


def kinds(test):
    return sorted({flag['kind'] for flag in test['flags']})


# ───────────────────────── a clean chain ─────────────────────────

@pytest.mark.db
def test_a_clean_chain_passes_both_tests_and_full_recall_is_yes(plant):
    chain, read = clean(plant)
    analysis, email = drill(plant, read)
    forward, backward = analysis['forward'], analysis['backward']
    assert (forward['result'], forward['receiving_result'], forward['trace_result']) == ('pass', 'pass', 'pass'), forward
    assert backward['result'] == 'pass', (backward['flags'], backward['notes'])
    assert analysis['full_recall_possible'] == 'yes' and analysis['reasons'] == [] and analysis['flag_count'] == 0
    # Sheet vs BOL vs FL, every value shown.
    fields = {f['field']: f for f in forward['comparisons'][0]['fields'] + forward['document_fields']}
    assert fields['Quantity']['sheet'] == '225 x 50 lb = 11,250 lb' and fields['Quantity']['bol'] == '225 BAGS'
    assert fields['Quantity']['fl'] == '11,250 lb' and fields['Quantity']['status'] == 'agree'
    assert {name: f['status'] for name, f in fields.items()} == {
        'Product': 'agree', 'Quantity': 'agree', 'Internal lot': 'agree', 'Supplier lot': 'agree',
        'BOL / reference number': 'agree', 'Supplier': 'agree', 'Other products on the BOL': 'agree',
        'Manufacturer': 'cannot compare', 'Carrier': 'agree'}
    assert fields['Manufacturer']['bol'] == 'Domino Foods'
    # Forward: receipt -> batch -> cases -> shipment -> customer.
    trace = forward['traces'][0]
    assert [(s['type'], s['source_lot_id'], s['output_lot_id']) for s in trace['steps']] == [
        ('make', chain['sugar_lot'], chain['batch_lot']), ('pack', chain['batch_lot'], chain['case_lot'])]
    assert trace['customers'] == [plant.name('Market')] and trace['shipments'][0]['quantity_lb'] == 300
    assert forward['customers'] == [plant.name('Market')]
    # Backward: the finished lot back to the sugar lot, its Form row and its photo.
    assert backward['lot']['lot_id'] == chain['case_lot']
    ingredient, = backward['ingredients']
    assert ingredient['lot_id'] == chain['sugar_lot'] and ingredient['before_cutoff'] is False
    assert ingredient['evidence'] == 'Form row and BOL photo on file'
    receipt, = ingredient['receipts']
    assert receipt['transaction_id'] == chain['receipt'] and receipt['form_rows'][0]['row_number'] == 2
    assert receipt['photos'][0]['accessible'] is True and receipt['before_cutoff'] is False
    assert backward['other_shipments'] == [] and backward['own']['customers'] == [plant.name('Market')]
    # The inventory section adds up from posted lines.
    lots = {lot['lot_id']: lot for lot in forward['chain']['lots']}
    assert (lots[chain['sugar_lot']]['received'], lots[chain['sugar_lot']]['used'], lots[chain['sugar_lot']]['on_hand']) == (
        11250, 400, 10850)
    assert (lots[chain['case_lot']]['made'], lots[chain['case_lot']]['shipped'], lots[chain['case_lot']]['on_hand']) == (
        400, 300, 100)


@pytest.mark.db
def test_the_email_has_the_five_sections_in_order_and_links_to_the_sheet_row_and_the_bol(plant):
    _, read = clean(plant)
    _, email = drill(plant, read)
    text = email['text']
    assert email['subject'] == 'Factory Ledger trial recall, Wed Nov 18: Full recall possible: YES'
    order = [text.index(heading) for heading in (
        '1. RECEIVING VERIFICATION (SHEET / BOL VS FL)', '2. INVENTORY AND CONSUMPTION RECONCILIATION',
        '3. FORWARD TRACEABILITY', '4. MISSING OR CONFLICTING RECORDS', '5. FULL RECALL POSSIBLE: YES')]
    assert order == sorted(order)
    sheet_row = f'https://docs.google.com/spreadsheets/d/{receiving_form.SHEET_ID}/edit#gid=1234&range=A2'
    photo = f'https://drive.google.com/file/d/{PHOTO}/view'
    for link in (sheet_row, photo):
        assert link in text and link in email['html'].replace('&amp;', '&')
    assert 'Nothing was changed.' in text and 'nothing is assumed about which stock was used first' in text
    assert 'None of them is assumed to be the right one.' in text
    assert 'Sheet: 225 x 50 lb = 11,250 lb | BOL: 225 BAGS | FL: 11,250 lb' in text
    assert '<script' not in email['html']


# ───────────────────────── unreadable is UNVERIFIED, never PASS ─────────────────────────

def _unreadable(plant):
    return good_bol(plant, readable=False, lines=[])


def _raises(content, mime):
    raise extraction.ExtractionError('Vision API call failed: timeout')


@pytest.mark.db
@pytest.mark.parametrize('case,expected', [
    ('model says not readable', 'could not read product lines'),
    ('model returns no lines', 'could not read product lines'),
    ('model call fails', 'could not read this photo'),
    ('photo gone from drive', 'no such file'),
    ('photo in the trash', 'Drive trash'),
    ('phone photo that cannot be converted', 'could not be converted'),
    ('format the model cannot read', 'cannot be read by the extraction model'),
    ('not a photo', 'not a photo or PDF'),
])
def test_a_bol_that_cannot_be_opened_or_read_is_unverified_never_pass(plant, case, expected):
    _, read = clean(plant)
    google, bol, extractor = FakeGoogle(read['values']), None, None
    if case == 'model says not readable':
        bol = _unreadable(plant)
    elif case == 'model returns no lines':
        bol = good_bol(plant, lines=[])
    elif case == 'model call fails':
        extractor = _raises
    elif case == 'photo gone from drive':
        google.files = {}
    elif case == 'photo in the trash':
        google.files[PHOTO]['trashed'] = True
    elif case == 'phone photo that cannot be converted':
        google.files[PHOTO]['mime_type'] = 'image/heic'      # the fake file's bytes are not a real HEIC photo
    elif case == 'format the model cannot read':
        google.files[PHOTO]['mime_type'] = 'image/gif'
    else:
        google.files[PHOTO]['mime_type'] = 'text/html'
    analysis, email = drill(plant, read, bol=bol, google=google, extractor=extractor)
    forward = analysis['forward']
    assert forward['receiving_result'] == 'unverified' and forward['result'] == 'unverified'
    assert expected.lower() in ' '.join(forward['notes']).lower()
    # Unreadable evidence leaves the receiving check unverified; it does not by itself make the answer NO.
    assert analysis['full_recall_possible'] == 'yes'
    assert 'Forward test receiving verification: UNVERIFIED' in analysis['receiving_gaps']
    assert 'By themselves these do not change the answer above.' in email['text']
    assert 'Result: UNVERIFIED' in email['text'] and 'Result: PASS' not in email['text']
    # The trace itself still ran: the books are not what was unreadable.
    assert forward['trace_result'] == 'pass' and forward['customers'] == [plant.name('Market')]


@pytest.mark.db
def test_a_readable_bol_that_cannot_confirm_product_or_quantity_is_not_a_pass(plant):
    _, read = clean(plant)
    vague = good_bol(plant, lines=[{'description': 'ITEM 4421 CONF 10X', 'quantity': 3, 'unit': 'PALLETS',
                                    'lot_numbers': []}])
    analysis, _ = drill(plant, read, bol=vague)
    fields = {f['field']: f for f in analysis['forward']['comparisons'][0]['fields']}
    assert fields['Product']['status'] == 'cannot compare' and fields['Product']['bol'] == 'ITEM 4421 CONF 10X'
    assert fields['Quantity']['bol'] == '3 PALLETS' and fields['Quantity']['bol_compared'] is False
    assert analysis['forward']['receiving_result'] == 'unverified'


# ───────────────────────── disagreements: all three values, FL never assumed right ─────────────────────────

@pytest.mark.db
def test_a_quantity_difference_shows_all_three_values_and_fails(plant):
    _, read = clean(plant)
    short = good_bol(plant, lines=[{'description': plant.name('Sugar Brown'), 'quantity': 200, 'unit': 'BAGS',
                                    'lot_numbers': ['SUP-1']}])
    analysis, email = drill(plant, read, bol=short)
    quantity = next(f for f in analysis['forward']['comparisons'][0]['fields'] if f['field'] == 'Quantity')
    assert quantity['status'] == 'disagree'
    assert (quantity['sheet'], quantity['bol'], quantity['fl']) == ('225 x 50 lb = 11,250 lb', '200 BAGS', '11,250 lb')
    assert analysis['forward']['receiving_result'] == 'fail'
    assert analysis['full_recall_possible'] == 'yes'                    # a receiving mismatch alone is not a NO
    assert 'Quantity: the records disagree (Sheet: 225 x 50 lb = 11,250 lb | BOL: 200 BAGS | FL: 11,250 lb).' in email['text']
    assert 'Receiving checks that did not pass (section 1): Forward test receiving verification: FAIL' in email['text']
    assert not re.search(r'FL is (right|correct)|correct value', email['text'], re.I)


@pytest.mark.db
def test_fl_differing_from_the_sheet_and_the_bol_is_a_disagreement_too(plant):
    chain = plant.chain(received=10000)                                 # FL says 10,000 lb; the Form and the BOL say 11,250
    read = sheet(plant.form_row(chain['on'], chain['sugar_lot'], ['Sugar brown-50lbs-225']))
    by_weight = good_bol(plant, lines=[{'description': plant.name('Sugar Brown'), 'quantity': None, 'unit': None,
                                        'net_weight': 11250, 'weight_unit': 'LB', 'lot_numbers': ['SUP-1']}])
    analysis, _ = drill(plant, read, bol=by_weight)
    quantity = next(f for f in analysis['forward']['comparisons'][0]['fields'] if f['field'] == 'Quantity')
    assert quantity['status'] == 'disagree' and quantity['fl'] == '10,000 lb' and quantity['bol'] == 'net 11250 LB'
    assert analysis['forward']['receiving_result'] == 'fail'


@pytest.mark.db
@pytest.mark.parametrize('changes,field', [
    ({'bol_number': '777001', 'reference_numbers': []}, 'BOL / reference number'),
    ({'lines': 'other lot'}, 'Supplier lot'),
])
def test_other_disagreements_fail_with_the_values_shown(plant, changes, field):
    _, read = clean(plant)
    if changes.get('lines') == 'other lot':
        changes = {'lines': [{'description': plant.name('Sugar Brown'), 'quantity': 225, 'unit': 'BAGS',
                              'lot_numbers': ['ZZ-999']}]}
    analysis, email = drill(plant, read, bol=good_bol(plant, **changes))
    every = analysis['forward']['comparisons'][0]['fields'] + analysis['forward']['document_fields']
    assert next(f for f in every if f['field'] == field)['status'] == 'disagree'
    assert analysis['forward']['receiving_result'] == 'fail' and f'{field}: the records disagree' in email['text']


@pytest.mark.db
def test_a_form_row_with_no_fl_receipt_fails_and_is_listed(plant):
    plant.chain()
    read = sheet(plant.form_row(day(1), 'GHOST-LOT', ['Sugar brown-50lbs-225'], bol='ABSENT-913'))
    analysis, email = drill(plant, read)
    forward = analysis['forward']
    assert forward['result'] == 'fail' and forward['receipts'] == [] and forward['traces'] == []
    assert 'No FL receipt could be matched to this Form row' in forward['problems'][0]
    assert [row['row_number'] for row in analysis['unmatched_rows']] == [2]
    assert 'Receiving form row with no matching FL receipt: 1 of 1 row(s)' in email['text']
    assert forward['trace_result'] is None                              # nothing to trace from: not run
    # The backward test still traced its lot, and nothing there stops a customer being identified.
    assert analysis['backward']['result'] == 'fail' and 'RECEIVING_EVIDENCE_MISSING' in kinds(analysis['backward'])
    assert analysis['full_recall_possible'] == 'yes'


# ───────────────────────── the cutoff ─────────────────────────

@pytest.mark.db
def test_nothing_eligible_is_no_eligible_lot_not_a_failure(plant):
    plant.chain(on=day(-10))                                            # everything happened before the cutoff
    read = sheet(plant.form_row(day(-10), 'OLD-LOT', ['Sugar brown-50lbs-225']))
    analysis, email = drill(plant, read)
    assert analysis['forward']['result'] == analysis['backward']['result'] == 'no_eligible_lot'
    assert analysis['full_recall_possible'] == 'not_tested' and analysis['reasons'] == []
    assert 'Forward test: No eligible lot. Backward test: No eligible lot.' in email['text']
    assert 'Result: FAIL' not in email['text'] and 'Forward test: FAIL' not in email['text']
    assert email['subject'].endswith('Full recall possible: NOT TESTED (no eligible lot)')


@pytest.mark.db
def test_an_older_ingredient_is_shown_before_cutoff_not_tested(plant):
    old_sugar, new_honey = plant.product('Sugar Brown'), plant.product('Honey Clover')
    batch, cases = plant.product('Batch Granola', 'batch'), plant.product('Granola 25 LB', 'finished')
    sugar_lot, _ = plant.receive(old_sugar, 5000, day(-6), supplier_lot=None)    # before the cutoff, and no supplier lot
    honey_lot, _ = plant.receive(new_honey, 600, day(1))
    batch_lot, case_lot = plant.lot(batch, supplier_lot=None), plant.lot(cases, supplier_lot=None)
    plant.post('make', [(batch_lot, 400), (sugar_lot, -300), (honey_lot, -100)], day(2))
    plant.post('pack', [(case_lot, 400), (batch_lot, -400)], day(2), hour=13)
    plant.ship(case_lot, 100, day(3), plant.name('Market'))
    read = sheet(plant.form_row(day(1), honey_lot, ['Honey clover-60lbs-10']))
    honey_bol = good_bol(plant, lines=[{'description': plant.name('Honey Clover'), 'quantity': 600, 'unit': 'LB',
                                        'lot_numbers': ['SUP-1']}])
    analysis, email = drill(plant, read, bol=honey_bol)
    backward = analysis['backward']
    by_lot = {item['lot_id']: item for item in backward['ingredients']}
    assert by_lot[sugar_lot]['before_cutoff'] is True and 'evidence' not in by_lot[sugar_lot]
    assert by_lot[honey_lot]['before_cutoff'] is False and by_lot[honey_lot]['evidence'] == 'Form row and BOL photo on file'
    assert backward['not_tested_count'] == 1
    # The old lot is not tested, so its missing supplier lot is not counted against the drill.
    assert backward['result'] == 'pass' and 'MISSING_SUPPLIER_LOT' not in kinds(backward)
    assert sugar_lot not in {lot['lot_id'] for lot in backward['chain']['lots']}
    assert 'Not tested: 1 older lot(s), in FL before 2026-11-11 or made by CNS before 2026-11-11 (1 ingredient, 0 product)' in email['text']


@pytest.mark.db
def test_only_shipped_finished_lots_made_on_or_after_the_cutoff_are_picked(plant):
    chain = plant.chain()
    plant.void(chain['ship'])                                           # a voided shipment is no shipment
    analysis, _ = drill(plant, sheet(plant.form_row(chain['on'], chain['sugar_lot'], ['Sugar brown-50lbs-225'])))
    assert analysis['backward']['result'] == 'no_eligible_lot'
    assert analysis['forward']['traces'][0]['shipments'] == []          # and the forward trace no longer shows it
    assert analysis['full_recall_possible'] == 'yes'                    # the forward test passed; nothing else to test


# ───────────────────────── backward: every other customer ─────────────────────────

@pytest.mark.db
def test_backward_goes_forward_again_to_every_other_customer(plant):
    chain, read = clean(plant, customer=None)
    other_cases = plant.lot(chain['cases'], supplier_lot=None)
    other_batch = plant.lot(chain['batch'], supplier_lot=None)
    plant.post('make', [(other_batch, 200), (chain['sugar_lot'], -200)], day(4))
    plant.post('pack', [(other_cases, 200), (other_batch, -200)], day(4), hour=13)
    plant.ship(other_cases, 150, day(5), plant.name('Other Grocer'))
    seen = set()
    for seed in range(8):                                               # either finished lot may be picked
        analysis, email = drill(plant, read, seed=seed)
        backward = analysis['backward']
        assert backward['pool_size'] == 2 and backward['result'] == 'pass'
        picked = backward['lot']['lot_id']
        seen.add(picked)
        mine, theirs = ((plant.name('Market'), plant.name('Other Grocer')) if picked == chain['case_lot']
                        else (plant.name('Other Grocer'), plant.name('Market')))
        assert backward['own']['customers'] == [mine] and backward['other_customers'] == [theirs]
        assert backward['other_shipments'][0]['via_ingredient_lots'] == [plant.lots[chain['sugar_lot']]]
        assert f'Other customers reached by the same ingredient lots: {theirs} (1 other shipment(s)).' in email['text']
        assert sorted(analysis['forward']['customers']) == sorted([mine, theirs])
    assert seen == {chain['case_lot'], other_cases}


# ───────────────────────── the flags ─────────────────────────

def _removed_by_adjustment(plant, chain):
    lost = plant.lot(chain['batch'], supplier_lot=None)
    plant.post('make', [(lost, 100), (chain['sugar_lot'], -100)], day(3))
    plant.post('adjust', [(lost, -100)], day(3), hour=14, reason_code='damage_disposal')


def _shipped_not_recorded(plant, chain):
    plant.cur.execute("INSERT INTO customers (name) VALUES (%s) RETURNING id", (plant.name('Unrecorded Buyer'),))
    customer = plant.cur.fetchone()['id']
    plant.cur.execute("""INSERT INTO sales_orders (order_number, customer_id, state, state_reason, state_note,
                                                   state_changed_at, state_changed_by, status)
                         VALUES (%s, %s, 'closed', 'shipped_not_recorded', 'left on a truck', %s, 'Michael', 'shipped')
                         RETURNING id""", (f'SO-{plant.tag}', customer, datetime(2026, 11, 15, 15, tzinfo=timezone.utc)))
    plant.cur.execute('INSERT INTO sales_order_lines (sales_order_id, product_id, quantity_lb) VALUES (%s, %s, 100)',
                      (plant.cur.fetchone()['id'], chain['cases']))


def _shipment_without_bol(plant, chain):
    plant.ship(chain['case_lot'], 50, day(4), plant.name('Market'), bol=None)


def _unknown_adjustment(plant, chain):
    plant.post('adjust', [(chain['batch_lot'], 25)], day(2), hour=11, reason_code='unknown')


def _shared_key(plant, chain):
    extra = plant.lot(chain['batch'], supplier_lot=None)
    plant.post('make', [(extra, 50), (chain['sugar_lot'], -50)], day(3), named=False)


def _no_supplier_lot(plant, chain):
    plant.cur.execute('ALTER TABLE lots DISABLE TRIGGER USER')
    plant.cur.execute("UPDATE lots SET supplier_lot_code = NULL, identity_status = 'unidentified' WHERE id = %s",
                      (chain['sugar_lot'],))
    plant.cur.execute('ALTER TABLE lots ENABLE TRIGGER USER')


def _below_zero(plant, chain):
    plant.ship(chain['case_lot'], 500, day(4), plant.name('Market'))      # 400 packed, 800 shipped


def _open_exception(plant, chain):
    plant.cur.execute("""INSERT INTO exceptions (kind, status, severity, lot_id, product_id)
                         VALUES ('SHORTAGE', 'open', 'warn', %s, %s)""", (chain['sugar_lot'], chain['sugar']))


def _pooled(plant, chain):
    plant.cur.execute('ALTER TABLE lots DISABLE TRIGGER USER')
    plant.cur.execute("UPDATE lots SET entry_source_notes = 'Opening stock. POOLED from 3 supplier lots' WHERE id = %s",
                      (chain['sugar_lot'],))
    plant.cur.execute('ALTER TABLE lots ENABLE TRIGGER USER')


@pytest.mark.db
@pytest.mark.parametrize('spoil,kind,level', [
    # An affected customer or shipment cannot be identified: Full recall possible is NO.
    (_removed_by_adjustment, 'MADE_REMOVED_BY_ADJUSTMENT', 'blocks'),
    (_shipped_not_recorded, 'ORDER_SHIPPED_NOT_RECORDED', 'blocks'),
    (_unknown_adjustment, 'UNKNOWN_ADJUSTMENT_INTO_PRODUCT', 'blocks'),
    (_below_zero, 'NEGATIVE_BALANCE', 'blocks'),
    (_open_exception, 'LOT_ATTRIBUTION_UNRESOLVED', 'blocks'),
    (_pooled, 'LOT_ATTRIBUTION_UNRESOLVED', 'blocks'),
    # A receiving-record gap: FAIL in the receiving section, not a NO by itself.
    (_no_supplier_lot, 'MISSING_SUPPLIER_LOT', 'receiving'),
    # Warnings only.
    (_shipment_without_bol, 'SHIPMENT_NO_BOL', 'warning'),
    (_shared_key, 'SHARED_KEY_POSTING', 'warning'),
])
def test_each_record_problem_is_flagged_at_its_level(plant, spoil, kind, level):
    chain, read = clean(plant)
    spoil(plant, chain)
    analysis, email = drill(plant, read)
    forward = analysis['forward']
    assert kind in kinds(forward), kinds(forward)
    flag = next(f for f in forward['flags'] if f['kind'] == kind)
    assert flag['level'] == level and flag['blocks'] is (level == 'blocks')
    assert flag['title'] in email['text'] and flag['message'] in email['text']
    if level == 'blocks':
        assert forward['trace_result'] == 'fail' and analysis['full_recall_possible'] == 'no'
        assert any(flag['message'] in reason for reason in analysis['reasons'])
    else:
        assert forward['trace_result'] == 'pass' and analysis['full_recall_possible'] == 'yes'
        assert analysis['reasons'] == []
        if level == 'receiving':
            assert forward['receiving_result'] == 'fail' and flag['message'] in forward['problems']
            assert 'by itself it does not make the answer NO' in email['text']
        else:
            assert forward['receiving_result'] == 'pass' and forward['result'] == 'pass'
            assert '(warning only)' in email['text']


@pytest.mark.db
def test_an_ingredient_lot_with_no_form_row_or_no_supplier_receipt_blocks_the_backward_test(plant):
    chain = plant.chain()
    honey = plant.product('Honey Clover')
    found = plant.lot(honey, supplier_lot='H-1')
    plant.post('adjust', [(found, 80)], day(1), reason_code='physical_count')      # stock with no supplier receipt
    extra_batch, extra_cases = plant.lot(chain['batch'], supplier_lot=None), plant.lot(chain['cases'], supplier_lot=None)
    plant.post('make', [(extra_batch, 60), (found, -60)], day(3))
    plant.post('pack', [(extra_cases, 60), (extra_batch, -60)], day(3), hour=13)
    plant.ship(extra_cases, 60, day(4), plant.name('Market'))
    plant.void(chain['ship'])                                           # so only the new finished lot is eligible
    analysis, _ = drill(plant, sheet())                                 # and the Form has no row at all
    backward = analysis['backward']
    assert backward['lot']['lot_id'] == extra_cases and backward['result'] == 'fail'
    assert 'LOT_ATTRIBUTION_UNRESOLVED' in kinds(backward)
    assert any('did not come in on a supplier receipt' in f['message'] for f in backward['flags'])
    # The sugar chain's own finished lot: its ingredient has a receipt but no Form row.
    plant.ship(chain['case_lot'], 10, day(5), plant.name('Market'))
    seen = {}
    for seed in range(8):
        result, _ = drill(plant, sheet(), seed=seed)
        seen[result['backward']['lot']['lot_id']] = result['backward']
    sugar_chain = seen[chain['case_lot']]
    assert 'RECEIVING_EVIDENCE_MISSING' in kinds(sugar_chain) and sugar_chain['result'] == 'fail'
    assert sugar_chain['ingredients'][0]['evidence'] == 'no Form row'


@pytest.mark.db
def test_stock_received_or_found_straight_into_an_intermediate_batch_blocks_the_backward_test(plant):
    chain, read = clean(plant)
    # 40 lb "found" was put straight into the batch lot that the finished lot was packed from.
    plant.post('receive', [(chain['batch_lot'], 40)], day(2), hour=12, shipper_name='Found inventory')
    analysis, email = drill(plant, read)
    backward = analysis['backward']
    assert backward['lot']['lot_id'] == chain['case_lot'] and backward['result'] == 'fail'
    flag = next(f for f in backward['flags'] if 'a batch inside this finished lot' in f['message'])
    assert flag['kind'] == 'LOT_ATTRIBUTION_UNRESOLVED' and flag['blocks'] is True
    assert plant.lots[chain['batch_lot']] in flag['message'] and flag['message'] in email['text']
    assert analysis['full_recall_possible'] == 'no'


@pytest.mark.db
def test_a_batch_first_made_before_the_cutoff_is_shown_and_not_tested(plant):
    sugar, batch = plant.product('Sugar Brown'), plant.product('Batch Granola', 'batch')
    cases = plant.product('Granola 25 LB', 'finished')
    sugar_lot, _ = plant.receive(sugar, 5000, day(-8), supplier_lot=None)
    batch_lot, case_lot = plant.lot(batch, supplier_lot=None), plant.lot(cases, supplier_lot=None)
    plant.post('make', [(batch_lot, 400), (sugar_lot, -400)], day(-3), named=False)       # before the cutoff
    plant.post('receive', [(batch_lot, 15)], day(-3), hour=12, shipper_name='Found inventory')
    plant.post('pack', [(case_lot, 400), (batch_lot, -400)], day(1))                        # packed after it
    plant.ship(case_lot, 100, day(2), plant.name('Market'))
    analysis, email = drill(plant, sheet())
    backward = analysis['backward']
    assert backward['lot']['lot_id'] == case_lot and backward['result'] == 'pass', backward['flags']
    assert backward['made_lots'][0]['before_cutoff'] is True and backward['made_not_tested_count'] == 1
    assert {lot['lot_id'] for lot in backward['chain']['lots']} == {case_lot}             # only the tested lot is flagged on
    assert 'Not tested: 2 older lot(s), in FL before 2026-11-11 or made by CNS before 2026-11-11 (1 ingredient, 1 product)' in email['text']


@pytest.mark.db
def test_a_backward_photo_whose_contents_drive_refuses_is_unverified(plant):
    _, read = clean(plant)
    google = FakeGoogle(read['values'])
    data = trial_recall.load(plant.cur, read, rng=random.Random(0))
    google.refused_media.add(PHOTO)                                     # details visible, contents refused
    trial_recall.gather_evidence(data, google, lambda content, mime: {'extraction': good_bol(plant)})
    trial_recall.confirm_names(plant.cur, data)
    analysis = trial_recall.analyse(data)
    backward = analysis['backward']
    assert backward['ingredients'][0]['receipts'][0]['photos'][0]['accessible'] is False
    assert backward['ingredients'][0]['evidence'] == 'Form row, BOL photo could not be opened'
    assert backward['result'] == 'unverified' and backward['evidence_result'] == 'unverified'
    assert analysis['full_recall_possible'] == 'yes'                     # evidence that cannot be opened is not a NO
    assert analysis['forward']['receiving_result'] == 'unverified'        # the forward read could not open it either
    opened = [call for call in google.calls if call[0] == 'media']
    assert opened                                                        # the file itself was asked for, not only its details


@pytest.mark.db
def test_a_lot_with_no_dated_entry_is_unresolved_not_before_cutoff(plant):
    chain, read = clean(plant)
    mystery = plant.lot(plant.product('Honey Clover'), supplier_lot=None)     # used in a make, never received
    extra_batch, extra_cases = plant.lot(chain['batch'], supplier_lot=None), plant.lot(chain['cases'], supplier_lot=None)
    plant.post('make', [(extra_batch, 60), (mystery, -60)], day(3))
    plant.post('pack', [(extra_cases, 60), (extra_batch, -60)], day(3), hour=13)
    plant.ship(extra_cases, 60, day(4), plant.name('Market'))
    plant.void(chain['ship'])
    analysis, email = drill(plant, read)
    backward = analysis['backward']
    item, = backward['ingredients']
    assert item['lot_id'] == mystery and item['first_in'] is None and item['before_cutoff'] is False
    assert backward['result'] == 'fail' and backward['not_tested_count'] == 0
    assert {'LOT_ATTRIBUTION_UNRESOLVED', 'NEGATIVE_BALANCE'} <= set(kinds(backward))
    assert any('did not come in on a supplier receipt' in f['message'] for f in backward['flags'])
    assert 'before cutoff - not tested' not in email['text'] and analysis['full_recall_possible'] == 'no'


@pytest.mark.db
def test_each_receipt_into_an_ingredient_lot_needs_its_own_evidence(plant):
    chain, read = clean(plant)                                          # the first receipt has a Form row and a photo
    second = plant.post('receive', [(chain['sugar_lot'], 500)], day(5), hour=8, bol_reference='777',
                        supplier_id=plant.supplier, shipper_name=plant.supplier_name)     # a later truck, no Form row
    analysis, _ = drill(plant, read)
    backward = analysis['backward']
    receipts = {r['transaction_id']: r for r in backward['ingredients'][0]['receipts']}
    assert receipts[chain['receipt']]['evidence'] == 'Form row and BOL photo on file'
    assert receipts[second]['evidence'] == 'no Form row'
    assert backward['result'] == 'fail' and 'RECEIVING_EVIDENCE_MISSING' in kinds(backward)
    # Found stock added to the same lot is not covered by the supplier receipt's paperwork either.
    plant.void(second)
    found = plant.post('receive', [(chain['sugar_lot'], 30)], day(5), hour=9, shipper_name='Found inventory')
    analysis, email = drill(plant, read)
    backward = analysis['backward']
    receipts = {r['transaction_id']: r for r in backward['ingredients'][0]['receipts']}
    assert receipts[found]['evidence'] == 'not a supplier receipt' and backward['result'] == 'fail'
    assert any('came in on' in f['message'] and 'as found stock' in f['message'] for f in backward['flags'])
    assert 'not a supplier receipt' in email['text']


@pytest.mark.db
def test_an_older_receipt_into_a_lot_topped_up_after_the_cutoff_is_shown_not_tested(plant):
    sugar, batch = plant.product('Sugar Brown'), plant.product('Batch Granola', 'batch')
    cases = plant.product('Granola 25 LB', 'finished')
    sugar_lot, old = plant.receive(sugar, 5000, day(-6))
    new = plant.post('receive', [(sugar_lot, 2000)], day(1), bol_reference='880417', supplier_id=plant.supplier,
                     shipper_name=plant.supplier_name)
    batch_lot, case_lot = plant.lot(batch, supplier_lot=None), plant.lot(cases, supplier_lot=None)
    plant.post('make', [(batch_lot, 400), (sugar_lot, -400)], day(2))
    plant.post('pack', [(case_lot, 400), (batch_lot, -400)], day(2), hour=13)
    plant.ship(case_lot, 100, day(3), plant.name('Market'))
    analysis, _ = drill(plant, sheet(plant.form_row(day(1), sugar_lot, ['Sugar brown-50lbs-40'])))
    item, = analysis['backward']['ingredients']
    receipts = {r['transaction_id']: r for r in item['receipts']}
    assert item['before_cutoff'] is False                               # an older lot, but the new truck into it is tested
    assert receipts[old]['evidence'] == 'before cutoff - not tested' and receipts[old]['form_rows'] == []
    assert receipts[new]['evidence'] == 'Form row and BOL photo on file'
    assert analysis['backward']['result'] == 'pass'


@pytest.mark.db
def test_every_photo_on_the_form_row_must_be_readable(plant):
    chain = plant.chain()
    read = sheet(plant.form_row(chain['on'], chain['sugar_lot'], ['Sugar brown-50lbs-225'], photo=[PHOTO, PHOTO_2]))
    google = FakeGoogle(read['values'])                                 # the second photo is not in Drive
    analysis, email = drill(plant, read, google=google)
    forward = analysis['forward']
    assert [d['readable'] for d in forward['documents']] == [True, False]
    assert forward['receiving_result'] == 'unverified'                  # one good page does not cover a missing one
    assert any('1 of the 2 BOL photos on this Form row could not be opened or read' in n for n in forward['notes'])
    fields = {f['field']: f['status'] for f in forward['comparisons'][0]['fields']}
    assert fields['Product'] == 'agree' and fields['Quantity'] == 'agree'   # what was readable still agreed
    assert 'Result: UNVERIFIED' in email['text']
    # More photos than the model reads: the unread ones are not assumed fine.
    many = [PHOTO] * 1 + [f'{PHOTO[:-2]}{n:02d}' for n in range(trial_recall.MAX_PHOTOS_READ + 1)]
    read = sheet(plant.form_row(chain['on'], chain['sugar_lot'], ['Sugar brown-50lbs-225'], photo=many))
    google = FakeGoogle(read['values'], files={file_id: {'mime_type': 'image/jpeg', 'size': 9} for file_id in many})
    analysis, _ = drill(plant, read, google=google)
    assert analysis['forward']['receiving_result'] == 'unverified'
    assert any('2 more BOL photo(s) on this Form row were not read' in n for n in analysis['forward']['notes'])
    quantity = next(f for f in analysis['forward']['comparisons'][0]['fields'] if f['field'] == 'Quantity')
    assert quantity['status'] == 'agree' and quantity['bol'] == '225 BAGS'   # the same page six times is counted once


@pytest.mark.db
def test_quantity_is_not_confirmed_unless_fl_is_compared_too(plant):
    chain = plant.chain(received=1)                                      # FL says 1 lb
    # The Form gives no unit for the case size, so it has no weight; its 225 cases match the BOL's 225 bags.
    read = sheet(plant.form_row(chain['on'], chain['sugar_lot'], ['Sugar brown-50-225']))
    analysis, _ = drill(plant, read)
    quantity = next(f for f in analysis['forward']['comparisons'][0]['fields'] if f['field'] == 'Quantity')
    assert quantity['status'] == 'agree' and quantity['bol_compared'] is True and quantity['fl_compared'] is False
    assert quantity['fl'] == '1 lb' and quantity['sheet'] == '225 x 50 (no unit written)'
    assert analysis['forward']['receiving_result'] == 'unverified'       # Form and BOL agreeing proves nothing about FL
    assert any("FL's quantity could not be compared" in note for note in analysis['forward']['notes'])


@pytest.mark.db
def test_a_supplier_lot_printed_on_the_bol_and_missing_from_fl_is_a_disagreement(plant):
    _, read = clean(plant)
    two_lots = good_bol(plant, lines=[{'description': plant.name('Sugar Brown'), 'quantity': 225, 'unit': 'BAGS',
                                       'lot_numbers': ['SUP-1', 'SUP-2']}])
    analysis, email = drill(plant, read, bol=two_lots)
    lots = next(f for f in analysis['forward']['comparisons'][0]['fields'] if f['field'] == 'Supplier lot')
    assert (lots['bol'], lots['fl'], lots['status']) == ('SUP-1, SUP-2', 'SUP-1', 'disagree')
    assert analysis['forward']['receiving_result'] == 'fail'
    assert 'Supplier lot: the records disagree (Sheet: not asked on the Form | BOL: SUP-1, SUP-2 | FL: SUP-1).' in email['text']


@pytest.mark.db
def test_the_backward_test_flags_problems_on_every_branch_the_shared_ingredient_reached(plant):
    chain, read = clean(plant)
    other_batch = plant.lot(chain['batch'], supplier_lot=None)
    other_cases = plant.lot(chain['cases'], supplier_lot=None)
    plant.post('make', [(other_batch, 200), (chain['sugar_lot'], -200)], day(4))
    plant.post('pack', [(other_cases, 200), (other_batch, -200)], day(4), hour=13)
    plant.void(chain['ship'])
    plant.ship(chain['case_lot'], 100, day(5), plant.name('Market'))     # the only shipped finished lot: it is picked
    plant.post('adjust', [(other_batch, 30)], day(4), hour=11, reason_code='unknown')   # the problem is on the OTHER branch
    analysis, _ = drill(plant, read)
    backward = analysis['backward']
    assert backward['lot']['lot_id'] == chain['case_lot']
    assert {other_batch, other_cases} <= {lot['lot_id'] for lot in backward['chain']['lots']}
    flag = next(f for f in backward['flags'] if f['kind'] == 'UNKNOWN_ADJUSTMENT_INTO_PRODUCT')
    assert plant.lots[other_batch] in flag['message'] and backward['result'] == 'fail'
    assert analysis['full_recall_possible'] == 'no'


@pytest.mark.db
@pytest.mark.parametrize('where', ['the batch inside it', 'the finished lot itself'])
def test_a_make_or_pack_with_no_ingredient_lots_recorded_blocks_the_backward_test(plant, where):
    batch, cases = plant.product('Batch Granola', 'batch'), plant.product('Granola 25 LB', 'finished')
    batch_lot, case_lot = plant.lot(batch, supplier_lot=None), plant.lot(cases, supplier_lot=None)
    if where == 'the batch inside it':
        made = plant.post('make', [(batch_lot, 400)], day(2))            # output only: no ingredient lines at all
        plant.post('pack', [(case_lot, 400), (batch_lot, -400)], day(2), hour=13)
    else:
        made = plant.post('pack', [(case_lot, 400)], day(2))             # packed from nothing
    plant.ship(case_lot, 100, day(3), plant.name('Market'))
    analysis, email = drill(plant, sheet())
    backward = analysis['backward']
    assert backward['lot']['lot_id'] == case_lot and backward['ingredients'] == []
    assert backward['result'] == 'fail' and analysis['full_recall_possible'] == 'no'   # nothing to check is not a pass
    flag = next(f for f in backward['flags'] if f['kind'] == 'PRODUCTION_INPUTS_MISSING')
    assert flag['blocks'] is True and f'#{made}' in flag['message'] and 'records no ingredient lots at all' in flag['message']
    assert flag['message'] in email['text']


@pytest.mark.db
def test_a_product_on_the_bol_that_fl_never_received_is_unverified_never_a_fail_on_wording(plant):
    _, read = clean(plant)
    honey = plant.product('Honey Clover')
    sugar_line = {'description': plant.name('Sugar Brown'), 'quantity': 225, 'unit': 'BAGS', 'lot_numbers': ['SUP-1']}
    honey_line = {'description': plant.name('Honey Clover'), 'quantity': 10, 'unit': 'PAILS', 'lot_numbers': []}
    analysis, email = drill(plant, read, bol=good_bol(plant, lines=[sugar_line, honey_line]))
    other = next(f for f in analysis['forward']['document_fields'] if f['field'] == 'Other products on the BOL')
    assert other['status'] == 'cannot compare' and plant.name('Honey Clover') in other['bol']
    assert 'no FL receipt for this product within a day of the Form date' in other['fl']
    assert analysis['forward']['receiving_result'] == 'unverified'       # shown and not passed; wording alone never fails
    assert 'no FL receipt for this product within a day of the Form date' in email['text']
    # The same BOL when FL did receive the honey that day, on its own receipt: accounted for.
    plant.receive(honey, 600, day(1))
    analysis, _ = drill(plant, read, bol=good_bol(plant, lines=[sugar_line, honey_line]))
    other = next(f for f in analysis['forward']['document_fields'] if f['field'] == 'Other products on the BOL')
    assert other['status'] == 'agree' and 'on FL receipt REC-' in other['fl']
    assert analysis['forward']['receiving_result'] == 'pass'
    # A line the product list does not recognise is not judged, and is not a pass either.
    odd = {'description': 'PALLET EXCHANGE 48X40 GMA', 'quantity': 4, 'unit': 'EA', 'lot_numbers': []}
    analysis, _ = drill(plant, read, bol=good_bol(plant, lines=[sugar_line, odd]))
    other = next(f for f in analysis['forward']['document_fields'] if f['field'] == 'Other products on the BOL')
    assert other['status'] == 'cannot compare' and analysis['forward']['receiving_result'] == 'unverified'


def test_reference_numbers_are_compared_whole_never_as_part_of_a_longer_number():
    agree = trial_recall._numbers_agree
    assert agree('4412', ['PO 4412']) and agree('4412', ['PO-4412']) and agree('4412', ['PO#4412']) and agree('4412', ['PO4412'])
    assert agree('0880417', ['880417']) and agree('TO306', ['to-306']) and agree('880417', ['BOL: 880417', 'PO 1'])
    assert not agree('1234', ['BOL 912345']) and not agree('1234', ['12345']) and not agree('4412', ['944120'])
    assert not agree('', ['880417']) and not agree('880417', [])
    same = trial_recall._same_reference                                  # the label may be on either side
    assert same('4412', 'PO 4412') and same('PO 4412', '4412') and same('PO-4412', 'po4412') and same('0880417', '880417')
    assert not same('PO 1', 'PO 2') and not same('1234', '912345') and not same('', '') and not same('PO', 'PO')
    assert not same('BOL-2026-001', 'BOL-2026-002') and same('BOL-2026-001', '2026-001') and same('TO306', 'to-306')
    assert not same('2026', 'BOL-2026-001')                              # a part of a number is not the number


@pytest.mark.db
def test_a_label_on_the_reference_in_fl_is_not_a_disagreement(plant):
    sugar = plant.product('Sugar Brown')
    lot, _ = plant.receive(sugar, 11250, day(1), bol='BOL 880417')       # FL wrote the label, the Form did not
    analysis, _ = drill(plant, sheet(plant.form_row(day(1), lot, ['Sugar brown-50lbs-225'])))
    reference = next(f for f in analysis['forward']['document_fields'] if f['field'] == 'BOL / reference number')
    assert (reference['sheet'], reference['fl'], reference['status']) == ('880417', 'BOL 880417', 'agree')
    assert analysis['forward']['receiving_result'] == 'pass'


@pytest.mark.db
def test_a_bol_quantity_that_cannot_all_be_added_up_is_not_confirmed(plant):
    _, read = clean(plant)
    lines = [{'description': plant.name('Sugar Brown'), 'quantity': 11250, 'unit': 'LB', 'lot_numbers': ['SUP-1']},
             {'description': plant.name('Sugar Brown'), 'quantity': 1, 'unit': 'PALLETS', 'lot_numbers': ['SUP-1']}]
    analysis, _ = drill(plant, read, bol=good_bol(plant, lines=lines))
    quantity = next(f for f in analysis['forward']['comparisons'][0]['fields'] if f['field'] == 'Quantity')
    assert quantity['bol'] == '11250 LB; 1 PALLETS' and quantity['bol_compared'] is False   # shown, not added up
    assert quantity['status'] == 'agree' and quantity['fl_compared'] is True                # Form and FL agree with each other
    assert analysis['forward']['receiving_result'] == 'unverified'       # but the BOL did not confirm the quantity


@pytest.mark.db
def test_the_supplier_is_checked_on_every_matched_receipt(plant):
    chain = plant.chain()
    honey = plant.product('Honey Clover')
    plant.cur.execute('INSERT INTO suppliers (name) VALUES (%s) RETURNING id', (plant.name('Bee Farm'),))
    bee = plant.cur.fetchone()['id']
    honey_lot, _ = plant.receive(honey, 600, chain['on'], supplier_id=bee, shipper_name=plant.name('Bee Farm'))
    read = sheet(plant.form_row(chain['on'], f'{plant.lots[chain["sugar_lot"]]}, {plant.lots[honey_lot]}',
                                ['Sugar brown-50lbs-225', 'Honey clover-60lbs-10']))
    lines = [{'description': plant.name('Sugar Brown'), 'quantity': 225, 'unit': 'BAGS', 'lot_numbers': ['SUP-1']},
             {'description': plant.name('Honey Clover'), 'quantity': 10, 'unit': 'PAILS', 'lot_numbers': ['SUP-1']}]
    analysis, _ = drill(plant, read, bol=good_bol(plant, lines=lines))     # the BOL names the sugar supplier only
    assert len(analysis['forward']['receipts']) == 2
    supplier = next(f for f in analysis['forward']['document_fields'] if f['field'] == 'Supplier')
    assert supplier['status'] == 'disagree' and plant.name('Bee Farm') in supplier['fl']
    assert analysis['forward']['receiving_result'] == 'fail'


@pytest.mark.db
def test_the_same_line_on_two_different_bol_pages_is_never_silently_dropped_or_passed(plant):
    chain = plant.chain()
    read = sheet(plant.form_row(chain['on'], chain['sugar_lot'], ['Sugar brown-50lbs-225'], photo=[PHOTO, PHOTO_2]))
    google = FakeGoogle(read['values'], files={PHOTO: {'mime_type': 'image/jpeg', 'size': 9},
                                               PHOTO_2: {'mime_type': 'image/jpeg', 'size': 9}})
    sugar = {'description': plant.name('Sugar Brown'), 'quantity': 225, 'unit': 'BAGS', 'lot_numbers': ['SUP-1']}
    pages = iter([good_bol(plant, lines=[sugar]),                                        # page 1
                  good_bol(plant, lines=[sugar, {'description': 'PALLET EXCHANGE', 'quantity': 4, 'unit': 'EA',
                                                 'lot_numbers': []}])])                    # a different page, same sugar line
    analysis, _ = drill(plant, read, google=google,
                        extractor=lambda content, mime: {'extraction': next(pages), 'extraction_model': 'test'})
    forward = analysis['forward']
    quantity = next(f for f in forward['comparisons'][0]['fields'] if f['field'] == 'Quantity')
    assert quantity['bol'] == '225 BAGS; 225 BAGS' and quantity['status'] == 'disagree'   # both are kept and shown
    assert any('Two different BOL photos on this Form row show the same line' in n for n in forward['notes'])
    assert forward['receiving_result'] != 'pass'


@pytest.mark.db
def test_supplier_lots_of_another_delivery_into_the_same_lot_are_not_a_disagreement(plant):
    chain, read = clean(plant)
    # A later truck went into the same internal lot with its own supplier lot (recorded on the lot, not the delivery).
    plant.post('receive', [(chain['sugar_lot'], 500)], day(6), bol_reference='777', supplier_id=plant.supplier,
               shipper_name=plant.supplier_name)
    plant.cur.execute("INSERT INTO lot_supplier_codes (lot_id, supplier_lot_code) VALUES (%s, 'SUP-9')", (chain['sugar_lot'],))
    analysis, _ = drill(plant, read)                                    # the first truck's BOL prints only SUP-1
    receipt = analysis['forward']['receipts'][0]
    lots = next(f for f in analysis['forward']['comparisons'][0]['fields'] if f['field'] == 'Supplier lot')
    assert receipt['receipts_into_lot'] == 2 and lots['fl'] == 'SUP-1, SUP-9' and lots['bol'] == 'SUP-1'
    assert lots['status'] == 'agree' and analysis['forward']['receiving_result'] == 'pass'
    # With one delivery only, a code in FL that the BOL does not show IS a disagreement.
    solo = Plant(plant.cur)
    chain2, read2 = clean(solo)
    solo.cur.execute("INSERT INTO lot_supplier_codes (lot_id, supplier_lot_code) VALUES (%s, 'SUP-9')", (chain2['sugar_lot'],))
    seen = {}
    for seed in range(12):
        result, _ = drill(solo, read2, seed=seed)
        row_lot = result['forward']['row']['lot_text']
        seen[row_lot] = next(f for f in result['forward']['comparisons'][0]['fields'] if f['field'] == 'Supplier lot')
    assert seen[solo.lots[chain2['sugar_lot']]]['status'] == 'disagree'


@pytest.mark.db
def test_one_shipment_carrying_two_affected_lots_lists_the_other_lot(plant):
    chain, read = clean(plant)
    other_batch, other_cases = plant.lot(chain['batch'], supplier_lot=None), plant.lot(chain['cases'], supplier_lot=None)
    plant.post('make', [(other_batch, 200), (chain['sugar_lot'], -200)], day(4))
    plant.post('pack', [(other_cases, 200), (other_batch, -200)], day(4), hour=13)
    plant.void(chain['ship'])
    # One truck, both finished lots.
    both = plant.post('ship', [(chain['case_lot'], -100), (other_cases, -150)], day(5),
                      customer_name=plant.name('Market'), bol_reference='OUT-2')
    plant.cur.execute('INSERT INTO shipments (transaction_id, shipped_at, bol_reference) VALUES (%s, now(), %s)', (both, 'OUT-2'))
    for seed in range(8):
        analysis, _ = drill(plant, read, seed=seed)
        backward = analysis['backward']
        picked = backward['lot']['lot_id']
        other = other_cases if picked == chain['case_lot'] else chain['case_lot']
        assert [(s['transaction_id'], s['lot_id']) for s in backward['own']['shipments']] == [(both, picked)]
        assert [(s['transaction_id'], s['lot_id']) for s in backward['other_shipments']] == [(both, other)]


@pytest.mark.db
def test_form_wording_that_does_not_confirm_the_product_is_unverified_never_fail(plant):
    sugar = plant.product('Sugar Brown')
    lot, tx = plant.receive(sugar, 11250, day(1))
    # Lot and date pin the one FL receipt; the Form calls the product something FL does not recognise as it.
    read = sheet(plant.form_row(day(1), lot, ['Azucar morena-50lbs-225']))
    analysis, email = drill(plant, read)
    forward = analysis['forward']
    receipt, = forward['receipts']
    assert receipt['transaction_id'] == tx and receipt['basis']['product'] == 'not_confirmed'
    product = next(f for f in forward['comparisons'][0]['fields'] if f['field'] == 'Product')
    assert product['status'] == 'cannot compare' and product['form_unconfirmed'] is True
    assert product['sheet'] == plant.name('Azucar morena') and product['fl'] == plant.name('Sugar Brown')
    assert forward['receiving_result'] == 'unverified' and forward['problems'] == []     # not a FAIL
    assert any('the product wording on the Form does not confirm it' in note for note in forward['notes'])
    assert forward['trace_result'] == 'pass'                            # the lot is still traced
    assert 'FAIL' not in email['text'].split('2. INVENTORY')[0]


@pytest.mark.db
def test_a_heic_phone_photo_is_converted_and_read_or_left_unverified(plant, monkeypatch):
    _, read = clean(plant)
    google = FakeGoogle(read['values'], files={PHOTO: {'mime_type': 'image/heic', 'size': 9}})
    seen = []

    def extractor(content, mime):
        seen.append((content, mime))
        return {'extraction': good_bol(plant), 'extraction_model': 'test-model'}

    monkeypatch.setattr(extraction, 'heic_to_jpeg', lambda content: b'jpeg-made-from-' + content)
    analysis, _ = drill(plant, read, google=google, extractor=extractor)
    document, = analysis['forward']['documents']
    assert seen == [(b'jpeg-made-from-photo-bytes', 'image/jpeg')]        # the model is given the converted JPEG
    assert document['readable'] is True and document['converted_from'] == 'image/heic'
    assert analysis['forward']['receiving_result'] == 'pass'

    def broken(content):
        raise extraction.ExtractionError('HEIC photo could not be converted (ValueError)')

    monkeypatch.setattr(extraction, 'heic_to_jpeg', broken)
    seen.clear()
    analysis, _ = drill(plant, read, google=google, extractor=extractor)
    assert seen == [] and analysis['forward']['receiving_result'] == 'unverified'
    assert 'could not be converted' in analysis['forward']['documents'][0]['problem']


def test_heic_conversion_makes_a_real_jpeg_and_fails_safely():
    with pytest.raises(extraction.ExtractionError, match='could not be converted'):
        extraction.heic_to_jpeg(b'this is not a photo')                 # also what happens when the library is absent
    pillow_heif = pytest.importorskip('pillow_heif')                    # in requirements.txt; skip where not installed
    import io
    from PIL import Image
    pillow_heif.register_heif_opener()
    original = io.BytesIO()
    Image.new('RGB', (4000, 3000), (200, 120, 40)).save(original, format='HEIF')
    converted = extraction.heic_to_jpeg(original.getvalue())
    with Image.open(io.BytesIO(converted)) as image:
        assert image.format == 'JPEG' and max(image.size) == extraction.HEIC_MAX_SIDE
        red, green, blue = image.getpixel((10, 10))
        assert abs(red - 200) < 12 and abs(green - 120) < 12 and abs(blue - 40) < 12


@pytest.mark.db
def test_receiving_problems_and_warnings_never_make_the_answer_no_but_a_broken_trail_does(plant):
    chain, read = clean(plant)
    _shipment_without_bol(plant, chain)                                  # warning
    _shared_key(plant, chain)                                            # warning
    short = good_bol(plant, lines=[{'description': plant.name('Sugar Brown'), 'quantity': 200, 'unit': 'BAGS',
                                    'lot_numbers': ['ZZ-1']}])           # quantity and supplier lot both differ
    analysis, email = drill(plant, read, bol=short)
    assert analysis['forward']['receiving_result'] == 'fail' and analysis['forward']['trace_result'] == 'pass'
    assert analysis['full_recall_possible'] == 'yes' and analysis['reasons'] == []
    assert email['subject'].endswith('Full recall possible: YES')
    assert 'Every affected customer and shipment in the chains tested can be identified from the records.' in email['text']
    _removed_by_adjustment(plant, chain)                                 # made product with no destination
    analysis, email = drill(plant, read, bol=short)
    assert analysis['full_recall_possible'] == 'no' and len(analysis['reasons']) >= 1
    assert all('removed by adjustment' in reason for reason in analysis['reasons'])
    assert 'Why not (each of these stops an affected customer or shipment being identified):' in email['text']


@pytest.mark.db
def test_a_shipment_with_no_identifiable_customer_makes_the_answer_no(plant):
    chain, read = clean(plant)
    nameless = plant.post('ship', [(chain['case_lot'], -40)], day(5), bol_reference='OUT-9')    # no customer, no order
    plant.cur.execute("INSERT INTO shipments (transaction_id, shipped_at, bol_reference) VALUES (%s, now(), 'OUT-9')", (nameless,))
    analysis, email = drill(plant, read)
    for test in (analysis['forward'], analysis['backward']):
        flag = next(f for f in test['flags'] if f['kind'] == 'SHIPMENT_CUSTOMER_UNKNOWN')
        assert flag['blocks'] is True and f'#{nameless}' in flag['message'] and 'name no customer and no order' in flag['message']
    assert analysis['full_recall_possible'] == 'no'
    assert any('name no customer and no order' in reason for reason in analysis['reasons'])
    assert 'Shipment with no identifiable customer' in email['text']


def test_bol_package_counts_are_compared_by_kind_and_never_mixed():
    count = trial_recall._bol_count
    assert count({'quantity': 225, 'unit': 'BAGS'}) == ('bag', 225) and count({'quantity': 10, 'unit': 'Drums'}) == ('drum', 10)
    assert count({'quantity': 4, 'unit': 'ctns.'}) == ('case', 4) == count({'quantity': 4, 'unit': 'CASE'})
    for unit in ('PCS', 'EA', 'PALLETS', 'SK', 'LB', None, ''):           # not a package count: never compared
        assert count({'quantity': 12, 'unit': unit}) == (None, None)
    assert count({'quantity': None, 'unit': 'BAGS'}) == (None, None)


def test_only_a_weight_the_bol_prints_as_net_counts_as_net():
    weights = trial_recall._bol_weights
    assert weights({'net_weight': 3000, 'gross_weight': 3085, 'weight_unit': 'LBS'}) == {'net': 3000, 'gross': 3085, 'unmarked': None}
    assert weights({'gross_weight': 3085, 'weight_unit': 'LBS'}) == {'net': None, 'gross': 3085, 'unmarked': None}
    assert weights({'other_weight': 500, 'weight_unit': 'lb'}) == {'net': None, 'gross': None, 'unmarked': 500}
    assert weights({'quantity': 11250, 'unit': 'LB'}) == {'net': None, 'gross': None, 'unmarked': 11250}   # no marking
    assert round(weights({'net_weight': 25, 'weight_unit': 'KG'})['net'], 2) == 55.12
    assert weights({'net_weight': 25, 'weight_unit': 'STONE'})['net'] is None                               # unknown unit


def _quantity(form, fl_lb, *lines):
    """The Quantity row for one product: `form` as typed on the Form, FL's pounds, the BOL's lines for it."""
    entry = receiving_form.parse_product(form)
    row = {'product_entries': [entry], 'lot_text': 'L-1'}
    receipt = {'form_product': entry['text'], 'product_id': 1, 'product_name': 'Honey', 'quantity': fl_lb, 'unit': 'lb',
               'lot_code': 'L-1', 'supplier_lot_code': 'S-1', 'basis': {'product': 'same_name', 'lot': 'same lot code'}}
    bol = [dict({'description': 'HONEY', 'lot_numbers': [], 'fits': [{'product_id': 1, 'basis': 'same_name'}]}, **line)
           for line in lines]
    return next(f for f in trial_recall.compare_receipt(row, receipt, bol, True) if f['field'] == 'Quantity')


def test_a_gross_weight_is_never_compared_and_only_a_net_weight_or_a_count_can_fail_the_quantity():
    # A carrier's delivery receipt prints the skid's weight (3085 lb); FL holds 3,000 lb net.
    gross = _quantity('Honey-3000lbs-1', 3000, {'quantity': 1, 'unit': 'SK', 'gross_weight': 3085, 'weight_unit': 'LBS'})
    assert gross['status'] == 'agree'                                    # the Form and FL agree; the BOL was not compared
    assert gross['bol_compared'] is False and gross['bol_reason'] == 'BOL shows gross weight only'
    assert gross['bol'] == '1 SK, gross 3085 LBS'                        # still shown, as what it is
    # A printed NET weight is compared: agreeing passes, disagreeing is a real difference.
    net = _quantity('Honey-3000lbs-1', 3000, {'net_weight': 3000, 'gross_weight': 3085, 'weight_unit': 'LBS'})
    assert net['status'] == 'agree' and net['bol_compared'] is True and net['bol_reason'] is None
    assert _quantity('Honey-3000lbs-1', 3000, {'net_weight': 2800, 'gross_weight': 3085, 'weight_unit': 'LBS'})['status'] == 'disagree'
    # A package count is compared with the Form's count, whatever gross weight is printed beside it.
    assert _quantity('Sugar-50lbs-225', 11250, {'quantity': 225, 'unit': 'BAGS', 'gross_weight': 11600, 'weight_unit': 'LB'})['status'] == 'agree'
    short = _quantity('Sugar-50lbs-225', 11250, {'quantity': 200, 'unit': 'BAGS', 'gross_weight': 11600, 'weight_unit': 'LB'})
    assert short['status'] == 'disagree' and short['bol_compared'] is True
    # A weight with no marking is not net either: shown, not compared, and it says why.
    unmarked = _quantity('Honey-3000lbs-1', 3000, {'other_weight': 3085, 'weight_unit': 'LBS'})
    assert unmarked['bol_compared'] is False and unmarked['bol_reason'] == 'BOL shows a weight that is not marked net'
    assert unmarked['status'] == 'agree'
    # A gross weight far from FL's net is still not a disagreement.
    assert _quantity('Honey-3000lbs-1', 3000, {'gross_weight': 9999, 'weight_unit': 'LBS'})['status'] == 'agree'
    # The Form and FL disagreeing with each other is still a disagreement, with or without the BOL.
    assert _quantity('Honey-3000lbs-1', 2500, {'gross_weight': 3085, 'weight_unit': 'LBS'})['status'] == 'disagree'


@pytest.mark.db
def test_two_photos_that_differ_only_in_a_weight_are_not_treated_as_the_same_page(plant):
    chain = plant.chain()
    read = sheet(plant.form_row(chain['on'], chain['sugar_lot'], ['Sugar brown-50lbs-225'], photo=[PHOTO, PHOTO_2]))
    google = FakeGoogle(read['values'], files={PHOTO: {'mime_type': 'image/jpeg', 'size': 9},
                                               PHOTO_2: {'mime_type': 'image/jpeg', 'size': 9}})

    def page(net):
        return good_bol(plant, lines=[{'description': plant.name('Sugar Brown'), 'quantity': None, 'unit': None,
                                       'net_weight': net, 'weight_unit': 'LB', 'lot_numbers': ['SUP-1']}])

    pages = iter([page(11250), page(9000)])                             # same BOL number and line, a different net weight
    analysis, _ = drill(plant, read, google=google,
                        extractor=lambda content, mime: {'extraction': next(pages), 'extraction_model': 'test'})
    quantity = next(f for f in analysis['forward']['comparisons'][0]['fields'] if f['field'] == 'Quantity')
    assert quantity['bol'] == 'net 11250 LB; net 9000 LB'                # both readings are kept and shown
    assert analysis['forward']['receiving_result'] != 'pass'
    same = iter([page(11250), page(11250)])                             # the same page twice is still counted once
    analysis, _ = drill(plant, read, google=google,
                        extractor=lambda content, mime: {'extraction': next(same), 'extraction_model': 'test'})
    quantity = next(f for f in analysis['forward']['comparisons'][0]['fields'] if f['field'] == 'Quantity')
    assert quantity['bol'] == 'net 11250 LB' and quantity['status'] == 'agree'
    assert analysis['forward']['receiving_result'] == 'pass'


@pytest.mark.db
def test_a_carriers_gross_weight_against_fls_net_is_unverified_not_fail(plant):
    """A trucking company's delivery receipt shows 1 skid and 3,085 lb; FL and the Form say 2,900 lb."""
    honey = plant.product('Honey')
    tag = ''.join(chr(ord('G') + int(c, 16)) for c in plant.tag[2:6])
    lot, tx = plant.receive(honey, 2900, day(2), code=f'26-11-13-{tag}-001', supplier_lot='SUP-77H', bol='770315')
    read = sheet(plant.form_row(day(2), f'261113{tag}', ['Honey-2900lbs-1'], bol='770315', carrier='Blue Van'))
    delivery_receipt = good_bol(plant, supplier_name=plant.supplier_name, carrier_name='Cloud Freight',
                                bol_number='770315', reference_numbers=['055 120 777', 'PO SKY 4410'],
                                lines=[{'description': plant.name('Honey'), 'quantity': 1, 'unit': 'SK',
                                        'net_weight': None, 'gross_weight': 3085, 'other_weight': None,
                                        'weight_unit': 'LBS', 'lot_numbers': []}])
    analysis, email = drill(plant, read, bol=delivery_receipt)
    forward = analysis['forward']
    assert forward['receipts'][0]['transaction_id'] == tx
    quantity = next(f for f in forward['comparisons'][0]['fields'] if f['field'] == 'Quantity')
    assert (quantity['sheet'], quantity['bol'], quantity['fl']) == ('1 x 2900 lb = 2,900 lb', '1 SK, gross 3085 LBS', '2,900 lb')
    assert quantity['status'] == 'agree' and quantity['bol_reason'] == 'BOL shows gross weight only'
    assert forward['receiving_result'] == 'unverified' and forward['problems'] == []      # UNVERIFIED, not FAIL
    assert any('quantity not confirmed: BOL shows gross weight only' in note for note in forward['notes'])
    assert 'BOL shows gross weight only' in email['text'] and 'Quantity: the records disagree' not in email['text']
    # The same receipt when the paperwork does print a net weight that differs: that is a FAIL.
    wrong_net = good_bol(plant, bol_number='770315', lines=[{'description': plant.name('Honey'), 'quantity': 1, 'unit': 'SK',
                                                             'net_weight': 2700, 'gross_weight': 3085, 'weight_unit': 'LBS',
                                                             'lot_numbers': []}])
    analysis, _ = drill(plant, read, bol=wrong_net)
    assert analysis['forward']['receiving_result'] == 'fail'
    assert any('Quantity: the records disagree' in problem for problem in analysis['forward']['problems'])


@pytest.mark.db
def test_bags_on_one_line_and_drums_on_another_are_not_added_up(plant):
    _, read = clean(plant)
    lines = [{'description': plant.name('Sugar Brown'), 'quantity': 200, 'unit': 'BAGS', 'lot_numbers': ['SUP-1']},
             {'description': plant.name('Sugar Brown'), 'quantity': 25, 'unit': 'DRUMS', 'lot_numbers': ['SUP-1']}]
    analysis, _ = drill(plant, read, bol=good_bol(plant, lines=lines))    # 200 + 25 would "match" the Form's 225
    quantity = next(f for f in analysis['forward']['comparisons'][0]['fields'] if f['field'] == 'Quantity')
    assert quantity['bol'] == '200 BAGS; 25 DRUMS' and quantity['bol_compared'] is False
    assert analysis['forward']['receiving_result'] == 'unverified'


@pytest.mark.db
def test_the_recall_follows_a_form_lot_written_without_its_sequence_number(plant):
    sugar = plant.product('Sugar Brown')
    tag = ''.join(chr(ord('G') + int(c, 16)) for c in plant.tag[2:6])    # four letters, like a real supplier code; this test's own
    lot, tx = plant.receive(sugar, 11250, day(1), code=f'26-11-12-{tag}-001')
    read = sheet(plant.form_row(day(1), f'261112{tag}', ['Sugar brown-50lbs-225']))
    analysis, email = drill(plant, read)
    forward = analysis['forward']
    assert forward['receipts'][0]['transaction_id'] == tx and forward['receiving_result'] == 'pass'
    internal = next(f for f in forward['comparisons'][0]['fields'] if f['field'] == 'Internal lot')
    assert (internal['sheet'], internal['fl'], internal['status']) == (f'261112{tag}', f'26-11-12-{tag}-001', 'agree')
    assert 'The Form gives the lot without its sequence number; it is the only FL receipt that fits.' in email['text']


@pytest.mark.db
def test_backward_evidence_tied_by_lot_and_date_only_is_unverified(plant):
    chain = plant.chain()
    # The Form's wording does not confirm the sugar; the row is linked to the receipt by lot and date.
    read = sheet(plant.form_row(chain['on'], chain['sugar_lot'], ['Azucar morena-50lbs-225']))
    analysis, _ = drill(plant, read)
    backward = analysis['backward']
    receipt, = backward['ingredients'][0]['receipts']
    assert receipt['form_rows'][0]['basis']['product'] == 'not_confirmed'
    assert receipt['evidence'] == 'Form row and BOL photo on file; product wording not confirmed'
    assert backward['evidence_result'] == 'unverified' and backward['result'] == 'unverified'
    assert any('the product wording on the Form does not confirm it' in note for note in backward['notes'])
    assert analysis['full_recall_possible'] == 'yes'                    # the trail itself is whole


# ───────────────────────── strictly read-only on the ledger ─────────────────────────

@pytest.mark.db
def test_the_whole_drill_runs_inside_a_read_only_transaction_and_changes_nothing(plant):
    chain, read = clean(plant)
    _unknown_adjustment(plant, chain)
    _shipped_not_recorded(plant, chain)
    every = existing_tables(plant.cur) + list(NEW_TABLES)
    before = fingerprint(plant.cur, every)
    plant.cur.execute('SAVEPOINT read_only_drill')
    plant.cur.execute('SET TRANSACTION READ ONLY')                       # nothing below may write, or Postgres refuses it
    analysis, email = drill(plant, read)
    with pytest.raises(Exception, match='read-only transaction'):
        plant.cur.execute("INSERT INTO migration_markers (name) VALUES ('should-not-be-possible')")
    plant.cur.execute('ROLLBACK TO SAVEPOINT read_only_drill')
    assert analysis['forward']['result'] == 'fail' and analysis['flag_count'] >= 2
    assert fingerprint(plant.cur, every) == before
    # Saving the run is the one write, into the one table.
    run_id = trial_recall.save_run(plant.cur, started_at=RUN_AT, analysis=analysis, email=email,
                                   delivery={'status': 'disabled'})
    after = fingerprint(plant.cur, every)
    assert {table for table in every if after[table] != before[table]} == {'trial_recall_runs'}
    plant.cur.execute('SELECT * FROM trial_recall_runs WHERE id = %s', (run_id,))
    row = plant.cur.fetchone()
    assert (row['job_status'], row['forward_result'], row['backward_result'], row['full_recall_possible']) == (
        'completed', analysis['forward']['result'], analysis['backward']['result'], 'no')
    assert row['plant_date'].isoformat() == '2026-11-18' and row['cutoff_date'] == CUTOFF and row['email_status'] == 'disabled'
    assert row['result']['email_text'] == email['text'] and row['result']['forward']['row']['row_number'] == 2


def test_the_module_only_reads_posted_current_ledger_data_and_writes_one_table():
    source = (ROOT / 'trial_recall.py').read_text()
    sql = ' '.join(node.value for node in ast.walk(ast.parse(source))
                   if isinstance(node, ast.Constant) and isinstance(node.value, str))
    assert set(re.findall(r'INSERT\s+INTO\s+(\w+)', sql, re.I)) == {'trial_recall_runs'}
    assert not re.search(r'\b(UPDATE\s+\w+\s+SET|DELETE\s+FROM|TRUNCATE|DROP\s+TABLE|ALTER\s+TABLE|FOR\s+UPDATE)\b', sql, re.I)
    for name in ('trial_recall.py', 'receiving_form.py'):
        text = (ROOT / name).read_text()
        code = ' '.join(node.value for node in ast.walk(ast.parse(text))
                        if isinstance(node, ast.Constant) and isinstance(node.value, str) and 'SELECT' in node.value)
        # Lines are only ever read through the current-ledger view...
        assert not re.search(r'(?<!ledger_current_)\btransaction_lines\b', code), name
        # ...and `transactions` only beside the current-ledger view (for its newer columns), never on its own.
        assert set(re.findall(r'(?:FROM|JOIN)\s+transactions\s+(\w+)\s+ON\s+(\S+\s*=\s*\S+)', code)) <= {
            ('tx', 'tx.id = t.id'), ('t', 't.id = l.transaction_id')}, name
        assert not re.search(r'FROM\s+transactions\b', code), name
        assert code.count("effective_status = 'posted'") >= 1
    drill_source = (ROOT / 'scripts/trial_recall_drill.py').read_text()
    assert 'REPEATABLE READ READ ONLY' in drill_source and 'set_session' not in drill_source
    for forbidden in ('readonly=True', 'SESSION CHARACTERISTICS', 'default_transaction_read_only', 'PGOPTIONS'):
        assert forbidden not in drill_source + source + (ROOT / 'scripts/receiving_form_sync.py').read_text()


def test_trace_helpers_match_main():
    api = trial_recall.TraceApi()
    for moment in (datetime(2026, 11, 12, 3, 30), datetime(2026, 7, 4, 23, 59, tzinfo=timezone.utc), None):
        assert api.format_timestamp(moment) == main.format_timestamp(moment)
        assert api._trace_stamp('received', moment) == main._trace_stamp('received', moment)
    for uom in (None, '', 'lb', 'LBS', '25 lb case', 'case', 'each', 'pounds', 'roll'):
        assert api.ledger_quantity_unit(uom) == main.ledger_quantity_unit(uom)
    for name in (None, '', 'Found', 'physical count', 'Blender Warehouse', 'Unknown', 'Star Snacks', 'n/a'):
        assert api._trace_shipper_kind(name) == main._trace_shipper_kind(name)
    assert trial_recall.PLANT_TIMEZONE == main.PLANT_TIMEZONE and trial_recall.CUTOFF.isoformat() == '2026-11-11'
    assert set(trial_recall.FLAGS) >= {'MADE_REMOVED_BY_ADJUSTMENT', 'ORDER_SHIPPED_NOT_RECORDED', 'SHIPMENT_NO_BOL',
                                      'UNKNOWN_ADJUSTMENT_INTO_PRODUCT', 'SHARED_KEY_POSTING', 'MISSING_SUPPLIER_LOT',
                                      'NEGATIVE_BALANCE', 'LOT_ATTRIBUTION_UNRESOLVED'}


# ───────────────────────── schedule, email, saved runs ─────────────────────────

def test_the_drill_runs_monday_wednesday_friday_plant_time():
    at = lambda day_of_month, hour_utc: datetime(2026, 11, day_of_month, hour_utc, 30, tzinfo=timezone.utc)
    # The cron fires 07:30 UTC = 02:30 Eastern in winter.
    assert [trial_recall.is_recall_day(at(d, 7)) for d in range(16, 23)] == [True, False, True, False, True, False, False]
    assert trial_recall.is_recall_day(at(17, 3)) is True                 # Tue 03:30 UTC is still Monday evening Eastern
    assert trial_recall.is_recall_day(datetime(2026, 7, 6, 7, 30, tzinfo=timezone.utc)) is True   # summer: 03:30 Eastern Monday


@pytest.mark.db
def test_email_is_off_by_default_and_uses_the_reconciliation_email_setup(plant):
    _, read = clean(plant)
    analysis, email = drill(plant, read)
    sent = []

    def sender(message, env):
        sent.append((message, env))
        return {'status': 'sent', 'to': env['ALERT_EMAIL_TO'], 'provider_id': 'email-9', 'error': None}

    assert trial_recall.deliver(email, env={'ALERT_EMAIL_TO': 'o@example.test', 'RESEND_API_KEY': 'k'}, sender=sender) == {
        'status': 'disabled'} and sent == []
    on = {'TRIAL_RECALL_EMAIL_ENABLED': '1', 'ALERT_EMAIL_TO': 'o@example.test', 'RESEND_API_KEY': 'k'}
    delivery = trial_recall.deliver(email, env=on, sender=sender)
    assert delivery['status'] == 'sent' and sent[0][0]['subject'] == email['subject']
    assert trial_recall.deliver(email, env=on, sender=lambda *a: 1 / 0)['status'] == 'failed'
    missing = trial_recall.deliver(email, env={'TRIAL_RECALL_EMAIL_ENABLED': '1'})    # the real sender, nothing configured
    assert missing['status'] == 'failed' and missing['error'] == 'ALERT_EMAIL_TO or RESEND_API_KEY is not set'
    assert trial_recall.deliver.__defaults__ == (None, None) and reconciliation.send_email is not None
    run_id = trial_recall.save_run(plant.cur, started_at=RUN_AT, analysis=analysis, email=email, delivery=delivery)
    plant.cur.execute('SELECT email_status, email_to, email_sent_at, email_provider_id FROM trial_recall_runs WHERE id = %s',
                      (run_id,))
    row = plant.cur.fetchone()
    assert (row['email_status'], row['email_to'], row['email_provider_id']) == ('sent', 'o@example.test', 'email-9')
    assert row['email_sent_at'] is not None
    assert trial_recall.ran_today(plant.cur, RUN_AT) is True
    assert trial_recall.ran_today(plant.cur, RUN_AT + timedelta(days=2)) is False
    trial_recall.record_failed_run(plant.cur, 'AUTH_FAILED', RUN_AT + timedelta(days=2))
    assert trial_recall.ran_today(plant.cur, RUN_AT + timedelta(days=2)) is False   # a failed drill may run again that day


@pytest.mark.db
def test_saved_runs_are_readable_by_owner_and_office_only(client, plant, actors, monkeypatch):
    key = lambda who: {'X-API-Key': actors[who]['key']}
    _, read = clean(plant)
    analysis, email = drill(plant, read)
    run_id = trial_recall.save_run(plant.cur, started_at=RUN_AT, analysis=analysis, email=email,
                                   delivery={'status': 'disabled'})
    for who in ('owner', 'office'):
        listed = client.get('/verification/trial-recall/runs?limit=1', headers=key(who))
        assert listed.status_code == 200, listed.text
        assert listed.json()['runs'][0]['id'] == run_id and 'result' not in listed.json()['runs'][0]
        detail = client.get(f'/verification/trial-recall/runs/{run_id}', headers=key(who)).json()['run']
        assert detail['full_recall_possible'] == 'yes' and detail['result']['email_subject'] == email['subject']
    assert client.get('/verification/trial-recall/runs/999999999', headers=key('owner')).status_code == 404
    assert client.get('/verification/trial-recall/runs', headers={'X-API-Key': main.API_KEY}).status_code == 200
    for path in ('runs', f'runs/{run_id}'):
        assert client.get(f'/verification/trial-recall/{path}', headers=key('floor')).status_code == 403
        assert client.get(f'/verification/trial-recall/{path}').status_code == 401
        if main.DASHBOARD_API_KEY:
            assert client.get(f'/verification/trial-recall/{path}',
                              headers={'X-API-Key': main.DASHBOARD_API_KEY}).status_code == 403
    for method in ('post', 'put', 'patch', 'delete'):
        assert getattr(client, method)('/verification/trial-recall/runs', headers=key('owner')).status_code == 405
    monkeypatch.setattr(receiving_form, 'migration_applied', lambda cur: False)
    assert client.get('/verification/trial-recall/runs', headers=key('owner')).status_code == 503
    served = {(m, r.path) for r in main.app.routes for m in getattr(r, 'methods', ()) if 'trial-recall' in r.path}
    assert served == set(trial_recall.ROUTES) and trial_recall.ROUTES <= main.ACTOR_WRITE_ALLOWLIST
    assert not trial_recall.ROUTES & (main.DASHBOARD_KEY_ALLOWLIST | main.READONLY_KEY_ALLOWLIST | main.SELECTION_ALLOWLIST)


# ───────────────────────── the BOL reader and the command ─────────────────────────

def test_the_bol_reader_uses_the_existing_extraction_model_and_never_guesses(monkeypatch):
    asked = {}

    class Block:
        type = 'tool_use'

        def __init__(self, value):
            self.input = value

    class Messages:
        def __init__(self, value):
            self.value = value

        def create(self, **kwargs):
            asked.update(kwargs)
            return type('Message', (), {'content': [Block(self.value)]})()

    def answer(value):
        monkeypatch.setattr(extraction, '_client', lambda: type('Client', (), {'messages': Messages(value)})())

    read = {'readable': True, 'supplier_name': 'Sky Trucking', 'manufacturer_name': None, 'carrier_name': None,
            'bol_number': '880417', 'reference_numbers': ['PO 1'], 'document_date': '2026-11-12',
            'lines': [{'description': 'SUGAR 6X 50#', 'quantity': 225, 'unit': 'BAGS', 'net_weight': None,
                       'gross_weight': 11600.0, 'other_weight': None, 'weight_unit': 'LB', 'lot_numbers': ['L1']}]}
    answer(read)
    monkeypatch.delenv('EXTRACTION_MODEL', raising=False)
    out = extraction.extract_bol(b'jpeg', 'image/jpeg')
    assert out['extraction'] == read and out['extraction_model'] == extraction.DEFAULT_EXTRACTION_MODEL
    assert asked['model'] == extraction.DEFAULT_EXTRACTION_MODEL                    # the same model as document intake
    assert asked['tool_choice'] == {'type': 'tool', 'name': 'record_bill_of_lading'}
    assert 'NEVER guess' in extraction.BOL_EXTRACTION_PROMPT
    answer(dict(read, readable=False, lines=[]))
    assert extraction.extract_bol(b'jpeg', 'image/png')['extraction']['readable'] is False   # the caller's UNVERIFIED
    for bad in (dict(read, document_date='Nov 12'), dict(read, lines=[{'description': 'x', 'quantity': -1,
                                                                        'unit': None, 'lot_numbers': []}])):
        answer(bad)
        with pytest.raises(extraction.ExtractionError):
            extraction.extract_bol(b'jpeg', 'image/jpeg')
    with pytest.raises(extraction.ExtractionError):
        extraction.extract_bol(b'heic', 'image/heic')
    # The document-intake function cannot be asked for a BOL.
    with pytest.raises(extraction.ExtractionError, match='Unknown document kind'):
        extraction.extract_purchase_document(b'x', 'image/png', kind='bol')
    assert set(extraction._KIND_CONFIG) == {'purchase', 'sales'}


@pytest.mark.db
def test_the_command_reads_the_books_in_real_read_only_transactions(_db_connection):
    """The command's own connections, against the committed (empty) test database: every statement of the
    drill is accepted by Postgres inside REPEATABLE READ READ ONLY transactions."""
    url = os.environ['DATABASE_URL']
    read = FakeGoogle(sheet()['values'])
    started, analysis, email = trial_recall_drill.drill(url, client=read, now=RUN_AT, rng=random.Random(1))
    assert started == RUN_AT and read.calls[0][0] == 'sheet'
    assert analysis['forward']['result'] == 'no_eligible_lot'
    assert 'Trial recall, Wed Nov 18, 2026.' in email['text']
    with pytest.raises(Exception, match='read-only transaction'):
        trial_recall_drill.read_only(url, lambda cur: cur.execute("INSERT INTO migration_markers (name) VALUES ('x')"))


@pytest.mark.db
def test_warning_in_both_directions_and_separate_fl_photo(plant):
    chain, read = clean(plant)
    read['values'][1][5] = ''
    plant.cur.execute("""INSERT INTO attachments
        (transaction_id, kind, attachment_ref, storage_path, sha256, content_type, bytes, uploaded_by_actor_id)
        VALUES (%s,'bol','fake-81','test/81',repeat('a',64),'image/jpeg',512,%s)""", (chain['receipt'], plant.actor))
    report, email = drill(plant, read)
    for direction in ('forward', 'backward'):
        assert report[direction]['result'] == 'pass'
        assert any('Warning:' in n and '(blank)' in n for n in report[direction]['notes'])
    assert 'may duplicate' in email['text']
    read['values'][1][10] = ''
    report, _ = drill(plant, read)
    assert report['forward']['receiving_result'] == 'unverified'
    assert report['backward']['evidence_result'] == 'unverified'


@pytest.mark.db
def test_packaging_only_is_listed_mixed_and_unclear_still_fail(plant):
    from tests.trial_recall_kit import form_row
    plant.product('Blue carton', 'packaging')
    def row(*names):
        return form_row(day(2), '', names, name='Sky', bol='FICT-883', photo=None)
    boxes = row(plant.name('Blue carton'), 'Empty bags')
    read = sheet(boxes)
    assert receiving_form.sync(plant.cur, read)['packaging'][0]['status'] == 'packaging, not tested'
    report, email = drill(plant, read)
    assert report['forward']['result'] == 'no_eligible_lot' and 'packaging, not tested' in email['text']
    for unknown in (row('Bag of flour'), row('Empty boxes', 'Rye'), row('Paper'), row('Rye')):
        report, _ = drill(plant, sheet(boxes, unknown))
        assert report['forward']['result'] == 'fail'
        assert [r['row_number'] for r in report['unmatched_rows']] == [3]


@pytest.mark.db
def test_multiple_supplier_codes_on_one_delivery_stay_pooled(plant):
    lot, _ = plant.receive(plant.product('Sugar Brown'), 11250, day(2), supplier_lot=None, bol='SK-56')
    plant.cur.execute("INSERT INTO lot_supplier_codes(lot_id,supplier_lot_code) VALUES (%s,'ZA-5'),(%s,'ZA-6')",
                      (lot, lot))
    bol = good_bol(plant, bol_number='SK-56')
    bol['lines'][0]['lot_numbers'] = ['ZA-6', 'ZA-5']
    report, email = drill(plant, sheet(plant.form_row(day(2), lot, ['Sugar Brown-50lbs-225'],
                                                     name='Sky', bol='SK-56')), bol=bol)
    assert report['forward']['receiving_result'] == 'pass'
    assert 'Pooled lot' in email['text'] and 'ZA-5, ZA-6' in email['text']


@pytest.mark.db
@pytest.mark.parametrize('kind', ['make', 'ship', 'possible'])
def test_corrections_keep_both_lots_and_hold_history(plant, kind, pre_098_contract):
    cur = plant.cur
    for number in ('091', '096', '109', '118', '101', '103', '105', '106', '112', '113', '119'):
        cur.execute(next((ROOT / 'migrations').glob(number + '_*.sql')).read_text())
    chain, read = clean(plant)
    if kind == 'ship':
        product, recorded = chain['cases'], chain['case_lot']
        used = plant.lot(product)
        plant.post('pack', [(chain['batch_lot'], -10), (used, 10)], day(2))
    else:
        product, recorded = chain['sugar'], chain['sugar_lot']
        used, _ = plant.receive(product, 500, day(1), bol='XT-443')
        read['values'].append(plant.form_row(day(1), used, ['Sugar Brown-50lbs-10'], bol='XT-443', name='Sky'))
    fix = plant.post('adjust', [(recorded, 10), (used, -10)], day(5), reason_code='wrong_lot')
    cur.execute("""INSERT INTO wrong_lot_corrections(transaction_id, product_id, recorded_lot_id,
                   used_lot_id, quantity_lb, entry_transaction_id) VALUES (%s,%s,%s,%s,10,%s)""",
                (fix, product, recorded, used, chain.get(kind)))
    cur.execute("""INSERT INTO lot_holds(lot_id, reason_code, transaction_id, detail)
                   VALUES (%s,'WRONG_LOT_CORRECTION',%s,'{"certainty":"possible","why":"Check this batch"}')""",
                (chain['batch_lot'], chain['make']))
    report, email = drill(plant, read)
    assert 'ON HOLD' in email['text'] and 'Check this batch' in email['text']
    for direction in ('forward', 'backward'):
        note, = report[direction]['chain']['wrong_lot_corrections']
        assert note['link'] == ('possible' if kind == 'possible' else 'corrected')
        assert all(plant.lots[n] in note['label'] for n in (recorded, used))
        assert note['label'] in email['text']
    if kind != 'ship':
        assert {i['lot_id'] for i in report['backward']['ingredients']} == {recorded, used}
    else:
        assert used in {i['lot_id'] for i in report['backward']['made_lots']}
        # The corrected pounds did ship, under the other lot's number: never called "removed, never shipped".
        assert 'MADE_REMOVED_BY_ADJUSTMENT' not in {f['kind'] for d in ('forward', 'backward')
                                                    for f in report[d]['chain']['flags']}
        plant.post('adjust', [(used, -3)], day(6), reason_code='unknown')
        plant.post('pack', [(chain['batch_lot'], -3), (used, 3)], day(2))
        report, _ = drill(plant, read)               # pounds that really were written off still are
        assert 'MADE_REMOVED_BY_ADJUSTMENT' in {f['kind'] for d in ('forward', 'backward')
                                                for f in report[d]['chain']['flags']}


@pytest.mark.db
def test_a_correction_whose_other_lot_is_unknown_never_looks_complete(plant, pre_098_contract):
    for number in ('091', '096', '109', '118'):
        plant.cur.execute(next((ROOT / 'migrations').glob(number + '_*.sql')).read_text())
    chain, read = clean(plant)
    report, _ = drill(plant, read)
    assert report['full_recall_possible'] == 'yes'
    fix = plant.post('adjust', [(chain['case_lot'], -10)], day(5), reason_code='wrong_lot')
    plant.cur.execute("""INSERT INTO wrong_lot_corrections(transaction_id, product_id, used_lot_id, quantity_lb)
                         VALUES (%s,%s,%s,10)""", (fix, chain['cases'], chain['case_lot']))
    report, email = drill(plant, read)
    assert report['full_recall_possible'] == 'no'
    flags = [f for f in report['backward']['chain']['flags'] if f['kind'] == 'LOT_ATTRIBUTION_UNRESOLVED']
    assert [f['refs']['transaction_id'] for f in flags] == [fix] and flags[0]['blocks']
    assert 'The other lot is not known' in email['text']


@pytest.mark.db
def test_a_corrected_shipment_whose_real_lot_was_never_made_is_not_a_full_recall(plant, pre_098_contract):
    for number in ('091', '096', '109', '118'):
        plant.cur.execute(next((ROOT / 'migrations').glob(number + '_*.sql')).read_text())
    chain, read = clean(plant)
    found = plant.lot(chain['cases'])
    plant.post('adjust', [(found, 40)], day(3), reason_code='unknown')       # no make or pack behind it
    fix = plant.post('adjust', [(chain['case_lot'], 10), (found, -10)], day(5), reason_code='wrong_lot')
    plant.cur.execute("""INSERT INTO wrong_lot_corrections(transaction_id, product_id, recorded_lot_id,
                         used_lot_id, quantity_lb, entry_transaction_id) VALUES (%s,%s,%s,%s,10,%s)""",
                      (fix, chain['cases'], chain['case_lot'], found, chain['ship']))
    report, email = drill(plant, read)
    assert report['full_recall_possible'] == 'no'
    assert 'has no make or pack entry' in email['text'] and plant.lots[found] in email['text']


@pytest.mark.db
def test_a_possible_lot_behind_the_corrected_lot_is_checked_too(plant, pre_098_contract):
    for number in ('091', '096', '109', '118'):
        plant.cur.execute(next((ROOT / 'migrations').glob(number + '_*.sql')).read_text())
    chain, read = clean(plant)
    used, found = plant.lot(chain['cases']), plant.lot(chain['cases'])
    plant.post('make', [(chain['sugar_lot'], -10), (chain['batch_lot'], 10)], day(2))
    plant.post('pack', [(chain['batch_lot'], -10), (used, 10)], day(2))
    plant.post('adjust', [(found, 40)], day(3), reason_code='unknown')               # no make or pack behind it

    def correct(recorded, really, entry):
        fix = plant.post('adjust', [(recorded, 10), (really, -10)], day(5), reason_code='wrong_lot')
        plant.cur.execute("""INSERT INTO wrong_lot_corrections(transaction_id, product_id, recorded_lot_id,
                             used_lot_id, quantity_lb, entry_transaction_id) VALUES (%s,%s,%s,%s,10,%s)""",
                          (fix, chain['cases'], recorded, really, entry))
    correct(chain['case_lot'], used, chain['ship'])
    assert drill(plant, read)[0]['full_recall_possible'] == 'yes'
    correct(used, found, None)
    report, email = drill(plant, read)
    assert report['full_recall_possible'] == 'no' and plant.lots[found] in email['text']


def test_a_supplier_lot_with_leading_zeros_is_another_lot():
    row = {'lot_text': 'L1', 'bol_number': '', 'carrier': '', 'product_entries': [
        {'text': 'Peas-50lbs-10', 'name': 'Peas', 'cases': 10, 'case_size': 50, 'case_unit': 'lb', 'total_lb': 500}]}
    receipt = {'form_product': 'Peas-50lbs-10', 'product_id': 4, 'product_name': 'Peas', 'quantity': 500.0, 'unit': 'lb',
               'lot_code': 'L1', 'supplier_lot_code': '123', 'receipt_number': 'X'}
    for printed, status in (('000123', 'disagree'), ('1-23', 'agree')):
        line = {'description': 'Peas', 'lot_numbers': [printed], 'fits': [{'product_id': 4, 'basis': 'same_name'}]}
        fields = trial_recall.compare_receipt(row, receipt, [line], True)
        assert next(f for f in fields if f['field'] == 'Supplier lot')['status'] == status


def older_coconut(plant):
    """An ingredient FL had before the cutoff, counted up after it, with old and new product made from it."""
    coconut, batch = plant.product('Coconut Macaroon'), plant.product('Batch Granola', 'batch')
    cases = plant.product('Granola 25 LB', 'finished')
    coconut_lot = plant.lot(coconut)
    plant.post('adjust', [(coconut_lot, 5000)], day(-90), reason_code='physical_count')
    old_batch, new_batch = plant.lot(batch, supplier_lot=None), plant.lot(batch, supplier_lot=None)
    case_lot = plant.lot(cases, supplier_lot=None)
    plant.post('make', [(old_batch, 700), (coconut_lot, -700)], day(-60))
    plant.post('adjust', [(old_batch, -700)], day(-30), reason_code='physical_count')      # removed at the reset
    plant.post('adjust', [(coconut_lot, 300)], day(5), reason_code='physical_count')       # corrected later
    plant.post('make', [(new_batch, 400), (coconut_lot, -400)], day(2))
    plant.post('pack', [(case_lot, 400), (new_batch, -400)], day(2), hour=13)
    plant.ship(case_lot, 100, day(3), plant.name('Market'))
    return coconut_lot, old_batch, new_batch, case_lot, batch


@pytest.mark.db
def test_an_older_lot_corrected_later_is_one_line_and_never_a_no(plant):
    coconut_lot, old_batch, new_batch, case_lot, _ = older_coconut(plant)
    analysis, email = drill(plant, sheet())
    backward = analysis['backward']
    assert analysis['full_recall_possible'] == 'yes' and backward['flags'] == []
    assert {lot['lot_id'] for lot in backward['chain']['old_lots']} == {coconut_lot, old_batch}
    assert {lot['lot_id'] for lot in backward['chain']['lots']} == {case_lot, new_batch}
    assert email['text'].count('older lot(s), in FL before') == 1
    assert plant.lots[old_batch] not in email['text'] and plant.lots[coconut_lot] not in email['text']


@pytest.mark.db
def test_a_new_gap_behind_an_older_lot_is_still_a_no(plant):
    coconut_lot, _, _, case_lot, batch = older_coconut(plant)
    short = plant.lot(batch, supplier_lot=None)                          # new product from the old lot, then written off
    plant.post('make', [(short, 60), (coconut_lot, -60)], day(4))
    plant.post('adjust', [(short, -60)], day(5), reason_code='unknown')
    analysis, _ = drill(plant, sheet())
    assert analysis['full_recall_possible'] == 'no'
    assert kinds(analysis['backward']) == ['MADE_REMOVED_BY_ADJUSTMENT']
    assert analysis['backward']['flags'][0]['refs']['lot_id'] == short


@pytest.mark.db
def test_stock_first_found_after_the_cutoff_is_still_a_no(plant):
    _, _, _, case_lot, batch = older_coconut(plant)
    found = plant.lot(plant.product('Honey Clover'))
    plant.post('adjust', [(found, 50)], day(1), reason_code='unknown')
    new_batch, new_cases = plant.lot(batch, supplier_lot=None), plant.lot(plant.product('Granola 5 LB', 'finished'))
    plant.post('make', [(new_batch, 50), (found, -50)], day(2))
    plant.post('pack', [(new_cases, 50), (new_batch, -50)], day(2), hour=13)
    plant.ship(new_cases, 50, day(3), plant.name('Market'))
    answers = {}
    for seed in range(6):
        backward = drill(plant, sheet(), seed=seed)[0]
        answers[backward['backward']['lot']['lot_id']] = backward['full_recall_possible']
    assert answers == {case_lot: 'yes', new_cases: 'no'}


@pytest.mark.db
def test_an_older_ingredient_never_corrected_is_still_followed_to_new_product(plant):
    sugar, batch = plant.product('Sugar Brown'), plant.product('Batch Granola', 'batch')
    sugar_lot, _ = plant.receive(sugar, 5000, day(-10))                  # old, and nothing was ever added to it later
    picked = {}
    for name, customer in (('Granola 25 LB', plant.name('Market')), ('Granola 5 LB', None)):
        batch_lot, case_lot = plant.lot(batch, supplier_lot=None), plant.lot(plant.product(name, 'finished'))
        plant.post('make', [(batch_lot, 100), (sugar_lot, -100)], day(2))
        plant.post('pack', [(case_lot, 100), (batch_lot, -100)], day(2), hour=13)
        plant.ship(case_lot, 100, day(3), customer)
        picked[case_lot] = customer
    for seed in range(6):                                                # whichever lot is picked, the other is followed
        analysis, _ = drill(plant, sheet(), seed=seed)
        assert 'SHIPMENT_CUSTOMER_UNKNOWN' in kinds(analysis['backward'])
        assert analysis['full_recall_possible'] == 'no'


@pytest.mark.db
def test_production_with_no_output_lot_counts_only_from_the_cutoff_on(plant):
    coconut_lot, *_ = older_coconut(plant)
    plant.post('make', [(coconut_lot, -50)], day(-6))                    # old production with no output lot
    assert drill(plant, sheet())[0]['full_recall_possible'] == 'yes'
    plant.post('make', [(coconut_lot, -50)], day(4))                     # the same thing after the cutoff
    analysis, _ = drill(plant, sheet())
    assert kinds(analysis['backward']) == ['TRACE_GAP'] and analysis['full_recall_possible'] == 'no'


@pytest.mark.db
def test_a_new_delivery_straight_into_an_older_batch_is_a_no(plant):
    sugar_lot, _ = plant.receive(plant.product('Sugar Brown'), 5000, day(-10))
    batch_lot = plant.lot(plant.product('Batch Granola', 'batch'), supplier_lot=None)
    case_lot = plant.lot(plant.product('Granola 25 LB', 'finished'), supplier_lot=None)
    plant.post('make', [(batch_lot, 400), (sugar_lot, -400)], day(-5))
    plant.post('receive', [(batch_lot, 20)], day(1), shipper_name='Found inventory')       # a correction
    plant.post('pack', [(case_lot, 300), (batch_lot, -300)], day(2))
    plant.ship(case_lot, 100, day(3), plant.name('Market'))
    assert drill(plant, sheet())[0]['full_recall_possible'] == 'yes'
    plant.post('receive', [(batch_lot, 60)], day(1), hour=14, supplier_id=plant.supplier, shipper_name=plant.supplier_name)
    analysis, _ = drill(plant, sheet())
    assert 'LOT_ATTRIBUTION_UNRESOLVED' in kinds(analysis['backward']) and analysis['full_recall_possible'] == 'no'


@pytest.mark.db
def test_a_new_delivery_does_not_bring_back_the_old_history_of_its_lot(plant):
    sugar = plant.product('Sugar Brown')
    sugar_lot, _ = plant.receive(sugar, 900, day(-10))
    plant.post('adjust', [(sugar_lot, 40)], day(-8), reason_code='unknown')
    plant.post('make', [(sugar_lot, -50)], day(-6))                      # old production with no output lot
    new = plant.post('receive', [(sugar_lot, 2000)], day(1), bol_reference='880417', supplier_id=plant.supplier,
                     shipper_name=plant.supplier_name)
    analysis, _ = drill(plant, sheet(plant.form_row(day(1), sugar_lot, ['Sugar brown-50lbs-40'])), bol=good_bol(plant))
    forward = analysis['forward']
    assert [r['transaction_id'] for r in forward['receipts']] == [new]
    assert forward['flags'] == [] and analysis['full_recall_possible'] == 'yes'
    plant.post('make', [(sugar_lot, -50)], day(2))
    assert kinds(drill(plant, sheet(plant.form_row(day(1), sugar_lot, ['Sugar brown-50lbs-40'])))[0]['forward']) == ['TRACE_GAP']


@pytest.mark.db
def test_our_own_lot_written_on_the_bol_is_not_a_supplier_lot(plant):
    chain, read = clean(plant)
    bol = good_bol(plant)
    own = plant.lots[chain['sugar_lot']]
    def field(*codes):
        bol['lines'][0]['lot_numbers'] = list(codes)
        analysis, _ = drill(plant, read, bol=bol)
        return next(f for f in analysis['forward']['comparisons'][0]['fields'] if f['field'] == 'Supplier lot')
    assert field(own)['status'] == trial_recall.NOT_COMPARABLE and field(own)['bol'] == 'none printed'
    assert field(own, 'SUP-1')['status'] == trial_recall.AGREE
    assert field(own, 'SUP-2')['status'] == trial_recall.DISAGREE
    # A lot code made of digits alone has no sequence part, so a shorter printed number is the supplier's.
    plant.cur.execute("UPDATE lots SET lot_code='000123999', supplier_lot_code='123' WHERE id=%s", (chain['sugar_lot'],))
    plant.lots[chain['sugar_lot']] = '000123999'
    read = sheet(plant.form_row(chain['on'], chain['sugar_lot'], ['Sugar brown-50lbs-225']))
    assert field('000123')['status'] == trial_recall.DISAGREE


@pytest.mark.db
def test_old_production_typed_in_later_is_still_old(plant):
    batch_lot = plant.lot(plant.product('Batch Granola', 'batch'), supplier_lot=None)
    case_lot = plant.lot(plant.product('Granola 25 LB', 'finished'), supplier_lot=None)
    make = plant.post('make', [(batch_lot, 400)], day(-1))                # no ingredients recorded
    # Typed in after the cutoff: the day it was made decides, not the day it was typed.
    plant.post('pack', [(case_lot, 400), (batch_lot, -400)], day(1))
    plant.ship(case_lot, 100, day(2), plant.name('Market'))
    original = trial_recall.BackwardTrace._trace_lot_origin

    def typed_late(self, *args):
        origin = original(self, *args)
        for step in origin.get('transactions', []):
            if step['transaction_id'] == make:
                step['produced_date'] = day(1).isoformat()
        return origin
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(trial_recall.BackwardTrace, '_trace_lot_origin', typed_late)
        analysis, _ = drill(plant, sheet())
    assert analysis['backward']['flags'] == [] and analysis['full_recall_possible'] == 'yes'


@pytest.mark.db
def test_a_joined_supplier_reads_as_the_kept_one(plant):
    """120: a delivery on the duplicate record and a paper with either name still agree after a join."""
    chain = plant.chain()
    kept = plant.name('Sugar Supplies')
    plant.cur.execute('INSERT INTO suppliers (name) VALUES (%s) RETURNING id', (kept,))
    keep = plant.cur.fetchone()['id']
    read = sheet(plant.form_row(chain['on'], chain['sugar_lot'], ['Sugar brown-50lbs-225']))

    def supplier(printed):
        analysis, _ = drill(plant, read, bol=good_bol(plant, supplier_name=printed))
        return next(f for f in analysis['forward']['document_fields'] if f['field'] == 'Supplier')
    assert supplier(kept)['status'] == 'disagree'                     # two records, not joined yet
    for name in ('109_person_notices', '111_receive_po_matching', '120_supplier_joins'):
        plant.cur.execute((ROOT / f'migrations/{name}.sql').read_text())
    plant.cur.execute("""INSERT INTO supplier_join_events (keep_id, duplicate_id, before_values, actor_id, actor_name, pressed_by, reason)
                         VALUES (%s, %s, '{}', %s, 'Michael', 'michael', 'Same company') RETURNING id""",
                      (keep, plant.supplier, plant.actor))
    join = plant.cur.fetchone()['id']
    for printed in (kept, plant.supplier_name):
        field = supplier(printed)
        assert field['status'] != 'disagree' and field['fl'] == kept, field
    plant.cur.execute("""INSERT INTO supplier_join_events (keep_id, duplicate_id, undo_of, before_values, actor_id, actor_name, pressed_by, reason)
                         VALUES (%s, %s, %s, '{}', %s, 'Michael', 'michael', 'Undo')""", (keep, plant.supplier, join, plant.actor))
    assert supplier(kept)['status'] == 'disagree'


# ───────────────────────── products made before November 20 are old (owner, 2026-12-17) ─────────────────────────

NOV_20 = 9                                                               # day(9) = 2026-11-20


def made_either_side(plant):
    """One delivery of Nov 12; product made from it on Nov 19 (with every kind of gap) and on Nov 20 (clean)."""
    sugar_lot, _ = plant.receive(plant.product('Sugar Brown'), 5000, day(1))
    batch, cases = plant.product('Batch Granola', 'batch'), plant.product('Granola 25 LB', 'finished')
    made = {}
    for name, on in (('old', day(NOV_20 - 1)), ('new', day(NOV_20))):
        batch_lot, case_lot = plant.lot(batch, supplier_lot=None), plant.lot(cases, supplier_lot=None)
        plant.post('make', [(batch_lot, 400), (sugar_lot, -400)], on)
        plant.post('pack', [(case_lot, 300), (batch_lot, -300)], on, hour=13)
        plant.ship(case_lot, 100, day(NOV_20 + 1), plant.name('Market'))
        made[name] = (batch_lot, case_lot)
    old_batch, old_case = made['old']
    plant.post('adjust', [(old_batch, 50)], day(12), reason_code='unknown')           # corrected after Nov 20
    plant.post('adjust', [(old_batch, -900)], day(13), reason_code='physical_count')  # and below zero
    plant.ship(old_case, 20, day(14), None)                                           # no customer named
    return sugar_lot, batch, cases, made, sheet(plant.form_row(day(1), sugar_lot, ['Sugar brown-50lbs-100']))


def close_not_recorded(plant, product, on):
    plant.cur.execute('INSERT INTO customers (name) VALUES (%s) RETURNING id', (plant.name(f'Shop {on}'),))
    customer = plant.cur.fetchone()['id']
    plant.cur.execute("""INSERT INTO sales_orders (customer_id, order_number, status, state, state_reason, state_changed_at)
                         VALUES (%s, %s, 'confirmed', 'closed', 'shipped_not_recorded', %s) RETURNING id""",
                      (customer, f'{plant.tag}-{on}', datetime(on.year, on.month, on.day, 17, tzinfo=timezone.utc)))
    order = plant.cur.fetchone()['id']
    plant.cur.execute('INSERT INTO sales_order_lines (sales_order_id, product_id, quantity_lb) VALUES (%s, %s, 100)',
                      (order, product))
    return f'{plant.tag}-{on}'


@pytest.mark.db
@pytest.mark.real_dates
def test_product_made_before_november_20_is_one_line_and_never_a_no(plant):
    sugar_lot, _, cases, made, read = made_either_side(plant)
    close_not_recorded(plant, cases, day(NOV_20 - 1))                    # what went out then was made before Nov 20
    bol = good_bol(plant, lines=[{'description': plant.name('Sugar Brown'), 'quantity': 100, 'unit': 'BAGS',
                                  'lot_numbers': ['SUP-1']}])
    analysis, email = drill(plant, read, bol=bol)
    assert analysis['full_recall_possible'] == 'yes', analysis['reasons']
    for test in (analysis['forward'], analysis['backward']):
        assert {lot['lot_id'] for lot in test['chain']['old_lots']} == set(made['old'])
        assert {lot['lot_id'] for lot in test['chain']['lots']} == {sugar_lot, *made['new']}   # the delivery is tested
    assert analysis['backward']['pool_size'] == 1 and analysis['backward']['lot']['lot_id'] == made['new'][1]
    assert analysis['backward']['ingredients'][0]['before_cutoff'] is False
    assert (analysis['cutoff'], analysis['made_cutoff']) == ('2026-11-11', '2026-11-20')
    assert 'Tested: deliveries from 2026-11-11 on, and products made from 2026-11-20 on.' in email['text']
    assert 'in FL before 2026-11-11 or made by CNS before 2026-11-20 (0 ingredient, 2 product)' in email['text']


@pytest.mark.db
@pytest.mark.real_dates
@pytest.mark.parametrize('gap,kind', [
    ('unknown addition', 'UNKNOWN_ADJUSTMENT_INTO_PRODUCT'), ('below zero', 'NEGATIVE_BALANCE'),
    ('removed, never shipped', 'MADE_REMOVED_BY_ADJUSTMENT'), ('no customer', 'SHIPMENT_CUSTOMER_UNKNOWN'),
    ('no output lot', 'TRACE_GAP'), ('no ingredients', 'PRODUCTION_INPUTS_MISSING'),
    ('order closed, not recorded', 'ORDER_SHIPPED_NOT_RECORDED'),
    ('made again into an older lot', 'NEGATIVE_BALANCE'),
])
def test_a_gap_in_anything_made_from_november_20_on_is_still_a_no(plant, gap, kind):
    sugar_lot, batch, cases, made, read = made_either_side(plant)
    batch_lot, case_lot = made['new']
    if gap == 'unknown addition':
        plant.post('adjust', [(batch_lot, 10)], day(12), reason_code='unknown')
    elif gap == 'below zero':
        plant.post('adjust', [(batch_lot, -500)], day(12), reason_code='physical_count')
    elif gap == 'removed, never shipped':
        other = plant.lot(batch, supplier_lot=None)
        plant.post('make', [(other, 60), (sugar_lot, -60)], day(NOV_20))
        plant.post('adjust', [(other, -60)], day(12), reason_code='physical_count')
    elif gap == 'no customer':
        plant.ship(case_lot, 20, day(12), None)
    elif gap == 'no output lot':
        plant.post('make', [(sugar_lot, -50)], day(NOV_20))
    elif gap == 'no ingredients':
        plant.post('make', [(batch_lot, 50)], day(NOV_20), hour=9)
    elif gap == 'order closed, not recorded':
        close_not_recorded(plant, cases, day(NOV_20))
    else:
        plant.post('make', [(made['old'][0], 5), (sugar_lot, -5)], day(NOV_20))
    analysis, _ = drill(plant, read)
    assert kind in kinds(analysis['backward']) and analysis['full_recall_possible'] == 'no'


@pytest.mark.db
@pytest.mark.real_dates
def test_production_with_a_gap_before_november_20_is_old_but_deliveries_and_found_stock_are_not(plant):
    sugar_lot, batch, _, made, read = made_either_side(plant)
    plant.post('make', [(sugar_lot, -50)], day(NOV_20 - 1))              # old production with no output lot
    assert drill(plant, read)[0]['full_recall_possible'] == 'yes'
    # Stock found on Nov 12 and never made in the books is not a product CNS made before Nov 20.
    found = plant.lot(batch, supplier_lot=None)
    plant.post('adjust', [(found, 30)], day(1), reason_code='unknown')
    plant.post('pack', [(made['new'][1], 30), (found, -30)], day(NOV_20), hour=14)
    analysis, _ = drill(plant, read)
    assert 'UNKNOWN_ADJUSTMENT_INTO_PRODUCT' in kinds(analysis['backward']) and analysis['full_recall_possible'] == 'no'


@pytest.mark.db
@pytest.mark.real_dates
def test_a_delivery_into_a_batch_made_before_november_20_is_still_a_no(plant):
    sugar_lot, _, _, made, read = made_either_side(plant)
    plant.post('pack', [(made['new'][1], 20), (made['old'][0], -20)], day(NOV_20), hour=15)
    assert drill(plant, read)[0]['full_recall_possible'] == 'yes'
    plant.post('receive', [(made['old'][0], 60)], day(2), supplier_id=plant.supplier, shipper_name=plant.supplier_name)
    analysis, _ = drill(plant, read)
    assert 'LOT_ATTRIBUTION_UNRESOLVED' in kinds(analysis['backward']) and analysis['full_recall_possible'] == 'no'


@pytest.mark.db
@pytest.mark.real_dates
def test_new_production_into_an_older_finished_lot_can_be_picked(plant):
    sugar_lot, _ = plant.receive(plant.product('Sugar Brown'), 5000, day(1))
    case_lot = plant.lot(plant.product('Granola 25 LB', 'finished'), supplier_lot=None)
    plant.post('pack', [(case_lot, 400), (sugar_lot, -400)], day(NOV_20 - 1))
    pack = plant.post('pack', [(case_lot, 50)], day(NOV_20))             # no ingredients recorded
    plant.ship(case_lot, 100, day(NOV_20 + 1), plant.name('Market'))
    backward = (analysis := drill(plant, sheet(plant.form_row(day(1), sugar_lot, ['Sugar brown-50lbs-100'])))[0])['backward']
    assert backward['lot']['lot_id'] == case_lot and analysis['full_recall_possible'] == 'no'
    assert [f['refs']['transaction_id'] for f in backward['flags'] if f['kind'] == 'PRODUCTION_INPUTS_MISSING'] == [pack]


@pytest.mark.db
@pytest.mark.real_dates
def test_old_production_without_ingredients_is_old_also_in_a_lot_with_new_production(plant):
    sugar_lot, _ = plant.receive(plant.product('Sugar Brown'), 5000, day(1))
    case_lot = plant.lot(plant.product('Granola 25 LB', 'finished'), supplier_lot=None)
    plant.post('pack', [(case_lot, 50)], day(NOV_20 - 1))                # no ingredients recorded, and old
    plant.post('pack', [(case_lot, 400), (sugar_lot, -400)], day(NOV_20))
    plant.ship(case_lot, 100, day(NOV_20 + 1), plant.name('Market'))
    analysis, _ = drill(plant, sheet(plant.form_row(day(1), sugar_lot, ['Sugar brown-50lbs-100'])))
    assert analysis['backward']['lot']['lot_id'] == case_lot and analysis['full_recall_possible'] == 'yes', analysis['reasons']


@pytest.mark.db
@pytest.mark.real_dates
@pytest.mark.parametrize('shipped,typed_in,answer', [
    (2, 2, 'no'), (1, 1, 'no'), (-1, -1, 'yes'), (-1, 3, 'yes'), (2, -1, 'no')])
def test_a_shipment_after_a_new_delivery_into_an_older_lot_is_tested(plant, shipped, typed_in, answer):
    case_lot, _ = plant.receive(plant.product('Sugar Brown'), 400, day(-10))                # sold on as it came
    plant.post('receive', [(case_lot, 10)], day(4), shipper_name='Found inventory')
    assert trial_recall._new_deliveries(plant.cur, [case_lot], CUTOFF) == {}              # found stock is no delivery
    plant.post('receive', [(case_lot, 50)], day(1), bol_reference='880417', supplier_id=plant.supplier,
               shipper_name=plant.supplier_name)                         # Nov 12
    plant.ship(case_lot, 20, day(shipped), None, typed_in=day(typed_in))  # no customer named
    analysis, _ = drill(plant, sheet(plant.form_row(day(1), case_lot, ['Sugar brown-50lbs-1'])))
    assert analysis['forward']['traces'], analysis['forward']
    assert analysis['full_recall_possible'] == answer, analysis['reasons']
    assert ('SHIPMENT_CUSTOMER_UNKNOWN' in kinds(analysis['forward'])) == (answer == 'no')


@pytest.mark.db
@pytest.mark.real_dates
def test_only_old_product_is_no_eligible_lot(plant):
    _, read = clean(plant)                                               # made and packed on Nov 13
    analysis, _ = drill(plant, read)
    assert analysis['backward']['result'] == 'no_eligible_lot'
    assert analysis['backward']['reason'] == 'No shipped finished lot was made on or after 2026-11-20.'


def test_the_product_date_and_a_later_start_date():
    assert trial_recall.MADE_CUTOFF in (CUTOFF, trial_recall.date(2026, 11, 20))
    assert trial_recall.made_since(trial_recall.date(2026, 12, 1)) == trial_recall.date(2026, 12, 1)


def test_corrected_customer_and_paper_reach_the_drill(plant):
    import main
    chain, read = clean(plant)
    main._append_transaction_correction(plant.cur, chain['ship'], 'amend', 'verified paper',
        {'customer_name': 'Corrected recipient', 'order_reference': 'PO-amended',
         'bol_reference': 'Replacement', 'occurred_at': '2026-12-02T03:30:00+00:00'}, 'test')
    analysis, email = drill(plant, read)
    [shipment] = analysis['forward']['traces'][0]['shipments']
    assert shipment['customer'] == 'Corrected recipient'
    assert shipment['business_date'] == '2026-12-01'
    assert 'PO-amended' in shipment['order_numbers']
    assert 'Corrected recipient' in email['text'] and plant.name('Market') not in email['text']
    [fact] = trial_recall.chain_facts(plant.cur, [chain['case_lot']], CUTOFF)['shipments']
    assert fact['bol'] == 'Replacement' and fact['customer_name'] == 'Corrected recipient'
