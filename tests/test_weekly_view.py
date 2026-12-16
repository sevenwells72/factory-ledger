"""Michael's weekly view (card A49, weekly_view.py), LOCAL test database only.

Owner decisions 2026-12-15: only Michael (tapping his name is enough), Monday to Sunday New
York time, one Monday 8 AM email with a link and no list, a plain list newest first, resolved
and waived review items included, read-only.
"""
from contextlib import contextmanager
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import psycopg2
import pytest

import exceptions_enforcement
import main
import person_notices
import weekly_view
from scripts import notice_reminders
from tests.test_actor_attribution import actors, client  # noqa: F401
from tests.test_batch_yield import coconut, make, pack, pack_body  # noqa: F401
from tests.test_adjust_destinations import MIGRATION as ADJUST_MIGRATION
from tests.test_exceptions_enforcement import adjust, found, set_balance
from tests.test_person_notices import ENV, Mailbox, notices_on, rows as notice_rows  # noqa: F401
from tests.test_trusted_browsers import approved, as_person, migrated, owner_session, people  # noqa: F401
from tests.test_write_tickets import commit, error, headers
from tests.test_write_tickets_part2 import items, prepare  # noqa: F401

pytestmark = pytest.mark.db
ROOT = Path(__file__).resolve().parents[1]
NY = main.PLANT_TIMEZONE


def named(name):
    return {'X-FL-Person': name}


def weekly(client, week=None, who='Michael'):
    r = client.get('/reports/weekly', params={'week': week} if week else {}, headers=named(who))
    assert r.status_code == 200, r.text
    return r.json()


def row(doc, **where):
    found_ = [r for r in doc['rows'] if all(r[k] == v for k, v in where.items())]
    assert len(found_) == 1, [(r['key'], r['kind']) for r in doc['rows']]
    return found_[0]


def why(line):
    return [w['code'] for w in line['why']]


def post(client, action, payload, key):
    prepared = prepare(client, action, payload, key)
    assert prepared['can_commit'], prepared
    r = commit(client, prepared, key, acknowledged_warnings=[w['code'] for w in prepared['warnings'] if w.get('requires_ack')])
    assert r.status_code == 200, r.text
    return r.json()


def review_item(cur, kind='SHORTAGE', status='open', by=None, how=None, note=None, opened='now()', closed=None, **more):
    """A review item as the app stores it. `opened`/`closed` are SQL instants."""
    fields = {'kind': kind, 'severity': 'warn', 'status': status, 'resolved_by_actor_id': by, 'resolution_kind': how,
              'resolution_note': note, **more}
    cur.execute(f'''INSERT INTO exceptions({",".join(fields)},opened_at,resolved_at)
                    VALUES ({",".join(["%s"] * len(fields))},{opened},{closed or "NULL"}) RETURNING id''', tuple(fields.values()))
    return cur.fetchone()['id']


@pytest.fixture(autouse=True)
def as_on_production(db_cursor, monkeypatch):
    """Sessions and approved browsers on; corrections over 500 lb post at once (migration 096)."""
    monkeypatch.setenv('KEY_SESSIONS_ENABLED', '1')
    monkeypatch.setenv('PERSON_SELECT_ENABLED', '1')
    db_cursor.execute(ADJUST_MIGRATION.read_text())


@pytest.fixture
def all_kinds(db_cursor):
    """Review kinds of migrations 107 and 111 (the test schema is older)."""
    cur = db_cursor
    cur.execute('ALTER TABLE exceptions DROP CONSTRAINT exceptions_kind_check')


# ── who may open it ──────────────────────────────────────────────────────────

def test_only_michael_opens_it_by_name_key_session_or_approved_browser(client, actors, people):
    assert client.get('/reports/weekly', headers=named('Michael')).status_code == 200
    assert client.get('/reports/weekly', headers=headers(actors['owner']['key'])).status_code == 200
    assert client.get('/reports/weekly', headers=headers(owner_session(client, actors))).status_code == 200
    token = approved(client, actors)
    assert client.get('/reports/weekly', headers=as_person(token, people['michael'])).status_code == 200
    error(client.get('/reports/weekly', headers=as_person(token, people['luz'])), 403, 'OWNER_ONLY')
    assert client.get('/reports/weekly', headers=as_person(token)).status_code == 403     # a browser, no name


@pytest.mark.parametrize('who', ['Luz', 'Miriam', 'Arturo'])
def test_the_other_three_names_are_refused_in_both_languages(client, people, who):
    r = client.get('/reports/weekly', headers=named(who))
    error(r, 403, 'OWNER_ONLY')
    assert r.json()['detail'] == {'error_code': 'OWNER_ONLY', 'message': 'Only Michael can open the weekly view.',
                                  'message_es': 'Solo Michael puede abrir la vista semanal.'}


def test_shared_keys_and_staff_keys_are_refused(client, actors, people, monkeypatch):
    monkeypatch.setattr(main, 'READONLY_API_KEY', 'weekly-readonly-test-key')
    error(client.get('/reports/weekly', headers=headers(main.API_KEY)), 403, 'OWNER_ONLY')      # reads all else
    for role in ('floor', 'office'):
        error(client.get('/reports/weekly', headers=headers(actors[role]['key'])), 403, 'OWNER_ONLY')
        error(client.get('/reports/weekly', headers=headers(owner_session(client, actors, role))), 403, 'OWNER_ONLY')
    for key in (main.DASHBOARD_API_KEY, 'weekly-readonly-test-key', 'not-a-key'):
        assert client.get('/reports/weekly', headers=headers(key)).status_code in (401, 403)
    assert client.get('/reports/weekly').status_code in (401, 403)


def test_the_route_is_in_no_published_description():
    assert '/reports/weekly' not in main.app.openapi()['paths']
    for schema in ROOT.glob('openapi*.yaml'):
        assert '/reports/weekly' not in schema.read_text()


# ── the week ─────────────────────────────────────────────────────────────────

def test_any_day_gives_its_monday_to_sunday_and_weeks_step_back(client, people):
    today = main.get_plant_now().date()
    monday = today - timedelta(days=today.weekday())
    now = weekly(client)
    assert now['week'] == {'start': monday.isoformat(), 'end': (monday + timedelta(days=6)).isoformat(),
                           'previous': (monday - timedelta(days=7)).isoformat(), 'next': None, 'current': True}
    before = weekly(client, (monday - timedelta(days=1)).isoformat())          # the Sunday just before
    assert before['week']['start'] == now['week']['previous'] and before['week']['next'] == monday.isoformat()
    assert before['week']['current'] is False
    error(client.get('/reports/weekly', params={'week': (monday + timedelta(days=7)).isoformat()}, headers=named('Michael')),
          422, 'WEEK_IN_FUTURE')
    error(client.get('/reports/weekly', params={'week': '0001-01-01'}, headers=named('Michael')), 422, 'WEEK_TOO_EARLY')
    assert client.get('/reports/weekly', params={'week': 'soon'}, headers=named('Michael')).status_code == 422


@pytest.mark.parametrize('monday,hours', [(date(2026, 12, 7), 168), (date(2026, 10, 26), 169), (date(2026, 3, 2), 167)])
def test_week_edges_are_new_york_midnights_also_when_the_clock_changes(monday, hours):
    start, end = weekly_view.week_bounds(monday)
    assert (start.hour, end.hour, end.weekday()) == (0, 0, 0)
    assert (end.astimezone(timezone.utc) - start.astimezone(timezone.utc)) == timedelta(hours=hours)


def test_an_item_at_the_edge_belongs_to_exactly_one_week(client, db_cursor, people):
    ids = {at: review_item(db_cursor, opened=f"'{at}'::timestamptz") for at in
           ('2026-12-06 23:59:59-05', '2026-12-07 00:00:00-05', '2026-12-13 23:59:59-05', '2026-12-14 00:00:00-05')}
    got = {week: {r['key'] for r in weekly(client, week)['rows'] if r['kind'] == 'review_opened'}
           for week in ('2026-11-30', '2026-12-07')}
    first, second, third, fourth = (f'opened:{i}' for i in ids.values())
    assert first in got['2026-11-30'] and not {second, third, fourth} & got['2026-11-30']
    assert got['2026-12-07'] >= {second, third} and not {first, fourth} & got['2026-12-07']


# ── corrections ──────────────────────────────────────────────────────────────

def test_corrections_show_who_what_why_and_only_the_large_are_highlighted(client, db_cursor, actors, people, items):
    set_balance(db_cursor, items, 'ingredient', 10000)
    small = post(client, 'adjust', adjust(items, -20, 'damaged_thrown_out', note='Two bags torn'), actors['floor']['key'])
    large = post(client, 'adjust', adjust(items, 600, note='Counted 12 pallets'), actors['owner']['key'])
    share = post(client, 'adjust', adjust(items, 2000), actors['floor']['key'])
    doc = weekly(client)
    line = row(doc, receipt_number=small['receipt_number'])
    assert (line['kind'], line['who_en'], line['reason_en'], line['note']) == ('adjust', 'Arturo', 'Damaged or thrown out', 'Two bags torn')
    assert line['highlighted'] is False and line['what_en'].endswith(': −20 lb')
    line = row(doc, receipt_number=large['receipt_number'])
    assert line['who_en'] == 'Michael' and line['highlighted'] and why(line) == ['OVER_500_LB']
    assert set(why(row(doc, receipt_number=share['receipt_number']))) == {'OVER_500_LB', 'OVER_10_PERCENT_OF_BOOK'}
    assert doc['highlighted'] == sum(r['highlighted'] for r in doc['rows']) and doc['count'] == len(doc['rows'])
    times = [datetime.fromisoformat(r['at']) for r in doc['rows']]
    assert times == sorted(times, reverse=True)


def test_found_stock_is_listed_and_highlighted_over_500_lb(client, actors, people, items):
    few = post(client, 'found', found(items, 40), actors['floor']['key'])
    many = post(client, 'found', found(items, 700), actors['floor']['key'])
    doc = weekly(client)
    assert row(doc, receipt_number=few['receipt_number'], kind='found')['highlighted'] is False
    line = row(doc, receipt_number=many['receipt_number'], kind='found')
    assert why(line) == ['OVER_500_LB']


def test_a_void_is_listed_with_its_reason_and_the_voided_entry_stays(client, db_cursor, actors, people, items):
    set_balance(db_cursor, items, 'ingredient', 10000)
    entry = post(client, 'adjust', adjust(items, 900), actors['floor']['key'])
    key = actors['owner']['key']
    r = client.post(f'/void/{entry["transaction_id"]}/prepare', headers=headers(key),
                    json={'reason': 'data_entry_error', 'note': 'Typed one zero too many', 'client_source': 'dashboard'})
    assert r.status_code == 200, r.text
    voided = commit(client, r.json(), key)
    assert voided.status_code == 200, voided.text
    doc = weekly(client)
    assert row(doc, receipt_number=entry['receipt_number'], kind='adjust')['voided'] is True
    line = row(doc, kind='void')
    assert line['receipt_number'] == voided.json()['receipt_number'] and line['who_en'] == 'Michael'
    assert entry['receipt_number'] in line['what_en'] and line['note'] == 'Typed one zero too many'
    assert line['reason_en'] and why(line) == ['OVER_500_LB']


def test_an_adjustment_without_a_receipt_is_not_missed(client, db_cursor, people, items):
    set_balance(db_cursor, items, 'ingredient', 1000)
    db_cursor.execute("""INSERT INTO transactions(type,notes,operator_id,reason_code,adjust_reason)
                         VALUES ('adjust','Adjustment: -300 lb — moved by hand','legacy-shared-key','unknown','weight adjustment')
                         RETURNING id""")
    txn = db_cursor.fetchone()['id']
    db_cursor.execute('INSERT INTO transaction_lines(transaction_id,product_id,lot_id,quantity_lb) VALUES (%s,%s,%s,-300)',
                      (txn, items['ingredient']['id'], items['ingredient']['lot_id']))
    line = row(weekly(client), key=f'transaction:{txn}')
    assert line['who_en'] == 'Shared key, no name' and line['note'] == 'weight adjustment; moved by hand'
    assert why(line) == ['OVER_10_PERCENT_OF_BOOK', 'REASON_UNKNOWN'] and line['receipt_number'] is None


def test_lines_changed_in_one_go_are_one_line_with_only_what_changed(client, db_cursor, people, items):
    db_cursor.execute('''SELECT l.* FROM transaction_lines l WHERE lot_id=%s ORDER BY id LIMIT 1''', (items['ingredient']['lot_id'],))
    line = db_cursor.fetchone()
    before = {'id': line['id'], 'quantity_lb': 100.0, 'product_id': items['ingredient']['id']}
    for pounds in (90.0, 80.0):
        db_cursor.execute("""INSERT INTO ledger_corrections(target_table,target_id,event_type,previous_values,replacement_values,
                                 reason,operator_id,created_at)
                             VALUES ('transaction_lines',%s,'amend',%s,%s,'Scale was off','Luz',date_trunc('minute',now()))""",
                          (line['id'], psycopg2.extras.Json(before), psycopg2.extras.Json(before | {'quantity_lb': pounds})))
    got = row(weekly(client), kind='amend')
    assert got['note'] == 'Scale was off' and len(got['details']) == 2 and got['highlighted'] is False
    assert 'pounds: +100 → +90' in got['details'][0]['en'] + got['details'][1]['en'] and 'product' not in got['details'][0]['en']


# ── review items ─────────────────────────────────────────────────────────────

def test_closed_and_waived_items_are_there_with_person_and_note(client, db_cursor, people, all_kinds):
    cur, luz, michael, arturo = db_cursor, people['luz'], people['michael'], people['arturo']
    made = {
        'photo waived by Arturo': review_item(cur, 'RECEIVE_PHOTO_MISSING', 'waived', arturo, 'waived', 'Phone was dead', closed='now()'),
        'photo attached by Luz': review_item(cur, 'RECEIVE_PHOTO_MISSING', 'resolved', luz, 'photo_attached', None, closed='now()'),
        'note by Luz': review_item(cur, 'NO_SIGNED_COPY', 'resolved', luz, 'acknowledged', 'Driver left early', closed='now()'),
        'photo waived by Luz': review_item(cur, 'RECEIVE_PHOTO_MISSING', 'waived', luz, 'waived', 'No camera', closed='now()'),
        'note by Michael': review_item(cur, 'NO_SIGNED_COPY', 'resolved', michael, 'acknowledged', 'Fine', closed='now()'),
        'written off by Michael': review_item(cur, 'UNIDENTIFIED_LOT', 'waived', michael, 'written_off', 'Old stock', closed='now()'),
        'counted by Arturo': review_item(cur, 'SHORTAGE', 'resolved', arturo, 'counted', None, closed='now()'),
    }
    doc = weekly(client)
    got = {name: row(doc, key=f'closed:{i}') for name, i in made.items()}
    assert {n: why(line) for n, line in got.items()} == {
        'photo waived by Arturo': ['PHOTO_WAIVED'], 'photo attached by Luz': [], 'note by Luz': ['NOTE_ONLY'],
        'photo waived by Luz': ['PHOTO_WAIVED', 'NOTE_ONLY'], 'note by Michael': [], 'written off by Michael': [],
        'counted by Arturo': []}
    line = got['photo waived by Arturo']
    assert (line['kind'], line['exception_kind'], line['who_en'], line['note'], line['reason_es']) == (
        'review_waived', 'RECEIVE_PHOTO_MISSING', 'Arturo', 'Phone was dead', 'dispensado')
    assert got['counted by Arturo']['kind'] == 'review_closed'


def test_an_item_shows_when_opened_and_again_when_closed_in_a_later_week(client, db_cursor, people):
    later = review_item(db_cursor, status='resolved', by=people['michael'], how='counted',
                        opened="'2026-12-02 10:00-05'::timestamptz", closed="'2026-12-09 10:00-05'::timestamptz")
    same = review_item(db_cursor, status='resolved', by=people['michael'], how='counted',
                       opened="'2026-12-02 10:00-05'::timestamptz", closed="'2026-12-03 10:00-05'::timestamptz")
    still = review_item(db_cursor, opened="'2026-12-02 10:00-05'::timestamptz")
    first, second = weekly(client, '2026-11-30'), weekly(client, '2026-12-07')
    assert row(first, key=f'opened:{later}')['details'][-1] == {'en': 'Closed later, on Dec 9', 'es': 'Cerrado después, el 9 dic'}
    assert row(first, key=f'opened:{still}')['details'][-1]['en'] == 'Still open'
    assert [r['key'] for r in first['rows'] if r['key'].endswith(f':{same}')] == [f'closed:{same}']
    assert row(second, key=f'closed:{later}')['details'][-1]['en'] == 'Opened Dec 2'
    assert first['open_now']['open'] >= 1


# ── makes, packs, coconut batches ────────────────────────────────────────────

def test_coconut_yield_difference_and_highlight(client, db_cursor, actors, people, coconut):
    source, cases = coconut['macaroon'], coconut['cases']['macaroon']           # 2 batches book 624 lb
    packed = []
    for count in (24, 23):
        _, made = make(client, actors, source)
        packed.append(pack(client, actors, pack_body(source, cases, count, made['lot_id'], finishes_batch=True))[1])
    doc = weekly(client)
    quiet, loud = (row(doc, receipt_number=p['receipt_number']) for p in packed)
    assert quiet['kind'] == 'pack' and quiet['highlighted'] is False            # -24 lb is 3.8%, but not over 25 lb
    assert quiet['details'][0]['en'].endswith('−24 lb of 624 lb booked (−3.8%)') and 'Batch finished' in quiet['details'][0]['en']
    assert why(loud) == ['YIELD']                                               # -49 lb, 7.9%
    # The difference FL posted is part of that Pack, never a second line of its own.
    assert not [r for r in doc['rows'] if r['key'].startswith('transaction:')]


def test_a_batch_nobody_finished_shows_from_its_deadline_until_it_is_finished(client, db_cursor, people, monkeypatch):
    made = datetime(2026, 12, 3, 15, 0, tzinfo=NY)                              # a Thursday: due Monday Dec 7, 23:59
    batch = {'lot_id': None, 'lot_code': 'DEC 03 2026', 'product_id': 1, 'product_name': 'Batch Coconut', 'balance_lb': 80,
             'booked_lb': 600, 'made_at': made, 'due_at': exceptions_enforcement.business_deadline(made, 2)}
    db_cursor.execute("INSERT INTO products(name,odoo_code,type,uom) VALUES ('WV Coconut','WV-1','batch','lb') RETURNING id")
    product = db_cursor.fetchone()['id']
    db_cursor.execute("INSERT INTO lots(product_id,lot_code) VALUES (%s,'DEC 03 2026') RETURNING id", (product,))
    batch['lot_id'] = db_cursor.fetchone()['id']
    db_cursor.execute("INSERT INTO transactions(type,operator_id,entered_by_actor_id) VALUES ('make','Arturo',%s) RETURNING id",
                      (people['arturo'],))
    db_cursor.execute('INSERT INTO transaction_lines(transaction_id,product_id,lot_id,quantity_lb) VALUES (%s,%s,%s,600)',
                      (db_cursor.fetchone()['id'], product, batch['lot_id']))
    finished = datetime(2026, 12, 9, 9, 0, tzinfo=NY)                           # the Wednesday after the deadline
    monkeypatch.setattr(weekly_view.reconciliation, '_unfinished_batches',
                        lambda cur, at: [batch] if batch['due_at'] < at <= finished else [])
    week = row(weekly(client, '2026-12-07'), kind='unfinished')
    assert (week['who_en'], why(week), week['at'][:10]) == ('Arturo', ['UNFINISHED'], '2026-12-07')
    assert week['details'][-1]['en'] == 'Finished after the deadline'
    assert not [r for r in weekly(client, '2026-11-30')['rows'] if r['kind'] == 'unfinished']


def test_recipe_differences_are_highlighted_but_not_the_automatic_oat_bran_swap(db_cursor, people, monkeypatch):
    import oat_bran_substitution
    now = main.get_plant_now()

    def receipts(api, cur, numbers, catalog):
        base = {'product_id': 1, 'standard_lb': 28.0, 'used_lb': 28.0, 'swap_lb': None, 'swapped_to': None, 'note': None,
                'difference_pct': 0, 'checked_lb': 28.0}
        reviews = {'MK-1': [base | {'kind': 'swap', 'product_name': 'Oat Bran', 'reason_code': oat_bran_substitution.REASON}],
                   'MK-2': [base | {'kind': 'off_recipe', 'product_name': 'Honey', 'reason_code': 'other', 'used_lb': 35.0,
                                    'difference_pct': 25, 'note': 'Pail was heavier'}],
                   'MK-3': []}
        return {n: ({'happened_at': now, 'entered_at': now}, {'action': 'make', 'response': {'ingredient_review': v},
                    'draft': {}, 'actor_id': people['arturo'], 'operator_id': 'Arturo'}) for n, v in reviews.items()}
    monkeypatch.setattr(weekly_view.shift_receipts, 'load', receipts)
    monkeypatch.setattr(weekly_view.shift_summary, 'receipt_row', lambda *a, **k: {
        'product': {'name': 'Granola'}, 'lot': {'lot_code': 'L1'}, 'effective_status': 'posted', 'flags': []})
    start, end = weekly_view.week_bounds(weekly_view.monday_of(now.date()))
    swap, honey = weekly_view._receipts(main, db_cursor, weekly_view.shift_summary.Catalog(db_cursor),
                                        weekly_view.People(db_cursor), start, end)       # MK-3 followed the recipe
    assert swap['highlighted'] is False and swap['reason_en'] == 'automatic swap: oat bran short'
    assert why(honey) == ['RECIPE'] and honey['note'] == 'Pail was heavier' and '+25%' in honey['details'][0]['en']


# ── orders, shifts, read-only ────────────────────────────────────────────────

def test_shift_reports_show_with_their_notes(client, db_cursor, people):
    db_cursor.execute("""INSERT INTO shift_confirmations(business_date,actor_id,outcome,notes,receipts_seen,summary_hash,summary_snapshot)
                         VALUES (current_date,%s,'discrepancy','One pallet is not entered',3,%s,'[]')""", (people['arturo'], 'a' * 64))
    line = row(weekly(client), kind='shift_missing')
    assert (line['who_en'], line['note']) == ('Arturo', 'One pallet is not entered')


def test_opening_the_page_writes_nothing(client, db_cursor, actors, people, items):
    """The whole list is built inside a read-only transaction: any write would fail."""
    set_balance(db_cursor, items, 'ingredient', 10000)
    post(client, 'adjust', adjust(items, 600), actors['floor']['key'])
    now = main.get_plant_now()
    db_cursor.execute('SAVEPOINT weekly_read_only')
    db_cursor.execute('SET TRANSACTION READ ONLY')
    doc = weekly_view.build(main, db_cursor, weekly_view.monday_of(now.date()), now)
    assert doc['rows']
    with pytest.raises(psycopg2.errors.ReadOnlySqlTransaction):
        db_cursor.execute("INSERT INTO products(name) VALUES ('never')")
    db_cursor.execute('ROLLBACK TO SAVEPOINT weekly_read_only')
    assert {m for m, path in weekly_view.ROUTES} == {'GET'}


# ── the Monday email ─────────────────────────────────────────────────────────

MONDAY = date(2026, 12, 21)


def test_the_monday_email_goes_to_michael_once_with_a_link_and_no_list(client, db_cursor, notices_on, items, actors):
    rules = [notice_reminders.WEEKLY_RULE]
    for day in range(1, 7):
        assert person_notices.run_reminders(None, db_cursor, MONDAY + timedelta(days=day), rules) == {'weekly_view': 0}
    assert person_notices.run_reminders(None, db_cursor, MONDAY, rules) == {'weekly_view': 1}
    assert person_notices.run_reminders(None, db_cursor, MONDAY, rules) == {'weekly_view': 0}      # a second run
    [notice] = notice_rows(db_cursor)
    assert notice['recipient_name'] == 'Michael' and notice['link'] == 'weekly.html?week=2026-12-14'

    @contextmanager
    def transaction():
        yield db_cursor
    box = Mailbox()
    assert person_notices.deliver(transaction, env=ENV, send=box)['status'] == 'sent'
    [email] = box.sent
    assert email['to'] == ['owner@example.test', 'second@example.test']       # ALERT_EMAIL_TO, nobody else
    assert email['subject'] == 'Factory Ledger: your week, Dec 14 to Dec 20'
    assert 'https://fl.example.test/weekly.html?week=2026-12-14' in email['text'] and len(email['text']) < 400
    assert person_notices.deliver(transaction, env=ENV, send=box)['status'] == 'nothing_pending'


def test_the_script_runs_the_weekly_rule_with_the_others(monkeypatch, capsys):
    seen, passes, naps = [], iter(['failed', 'sent']), []

    class Fixed(datetime):
        @classmethod
        def now(cls, tz=None):
            return datetime(2026, 12, 21, 13, 0, tzinfo=timezone.utc)           # Monday, 8 AM in New York

    class Connection:
        def cursor(self, **_):
            return self
        execute = close = __exit__ = lambda self, *a, **k: None
        __enter__ = lambda self: self
    monkeypatch.setattr(notice_reminders, 'datetime', Fixed)
    monkeypatch.setattr(notice_reminders, 'guarded_database_url', lambda: 'postgresql://localhost/none')
    monkeypatch.setattr(notice_reminders.psycopg2, 'connect', lambda url: Connection())
    monkeypatch.setattr(person_notices, 'run_reminders', lambda api, cur, today, rules: seen.append((today, rules)) or {})
    monkeypatch.setattr(person_notices, 'deliver', lambda transaction: {'status': next(passes), 'count': 1})
    assert notice_reminders.main([], sleep=naps.append) == 0
    assert seen == [(MONDAY, [*person_notices.REMINDER_RULES, notice_reminders.WEEKLY_RULE])]
    assert naps == [0, 45]                                                       # tried again once, then done
