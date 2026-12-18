"""Notices for each person (migration 109, person_notices.py), LOCAL test database only.

Owner decisions: notices are emailed to each person right away at any hour and kept
in a list inside FL (2026-12-09, 2026-12-11); Luz = dispatch@example.test, Michael = the
address that gets his hold emails today (ALERT_EMAIL_TO), Arturo has no email: his
notices are in his list only (2026-12-14). Michael's existing emails keep coming as
now and also appear in his list (2026-12-11). Daily reminders at 8 AM New York,
Monday to Friday. Miriam gets no notices.
"""
from datetime import date, datetime, timezone
from pathlib import Path

import pytest
from contextlib import contextmanager
from psycopg2.extras import RealDictCursor

import adjustment_alerts
import main
import person_notices
from scripts import exceptions_sweep
from tests.test_actor_attribution import client, actors  # noqa: F401  (fixtures)
from tests.test_trusted_browsers import migrated, people  # noqa: F401
from tests.test_write_tickets import headers, error  # noqa: F401
from tests.test_write_tickets_part2 import items  # noqa: F401
from tests.test_adjust_destinations import (MIGRATION as ADJUST_MIGRATION, cursor_transaction, large_removal,  # noqa: F401
                                            order)
from tests.test_exceptions_enforcement import seed_photo

pytestmark = pytest.mark.db
ROOT = Path(__file__).resolve().parents[1]
MIGRATION = ROOT / 'migrations/109_person_notices.sql'
DOWN = ROOT / 'migrations/down/109_person_notices_down.sql'
ENV = {'RESEND_API_KEY': 're_test_not_real', 'ALERT_EMAIL_TO': 'owner@example.test, second@example.test',
       'ENVIRONMENT': 'production', 'DASHBOARD_URL': 'https://fl.example.test'}


def named(name):
    return {'X-FL-Person': name}


@pytest.fixture
def notices_on(db_cursor, people):
    db_cursor.execute(MIGRATION.read_text())
    # Verify the seed before substituting a fictional mailbox for all delivery tests.
    db_cursor.execute("""UPDATE notice_people SET email='dispatch@example.test'
                         WHERE display_name='Luz' AND email IS NOT NULL""")
    assert db_cursor.rowcount == 1
    return people


def rows(cur, **where):
    clause = ' AND '.join(f'{k}=%s' for k in where) or 'true'
    cur.execute(f'SELECT * FROM notices WHERE {clause} ORDER BY id', tuple(where.values()))
    return cur.fetchall()


def note(cur, to, key='k1', **extra):
    return person_notices.notify(main, cur, to=to, kind=extra.pop('kind', 'test'), source_key=key,
                                 subject=extra.pop('subject', 'Something happened'),
                                 body=extra.pop('body', 'The details.'), **extra)


class Mailbox:
    def __init__(self, status='sent', http_status=200):
        self.status, self.http_status, self.sent, self.keys = status, http_status, [], []

    def __call__(self, email, env=None, idempotency_key=None):
        self.sent.append(email)
        self.keys.append(idempotency_key)
        if self.status == 'sent':
            return {'status': 'sent', 'to': ', '.join(email['to']), 'provider_id': 'msg_1', 'error': None, 'http_status': 200}
        return {'status': 'failed', 'to': ', '.join(email['to']), 'provider_id': None, 'error': 'down',
                'http_status': self.http_status}


def later(cur, interval='10 minutes'):
    cur.execute('''UPDATE notices SET last_attempt_at = last_attempt_at - %s::interval,
                       unconfirmed_since = unconfirmed_since - %s::interval''', (interval, interval))


# ── gate ─────────────────────────────────────────────────────────────────────

def test_before_109_nothing_is_recorded_and_the_list_says_so(client, db_cursor, people):
    assert note(db_cursor, ['Luz']) == []
    db_cursor.execute("SELECT to_regclass('public.notices') AS t")
    assert db_cursor.fetchone()['t'] is None
    body = client.get('/notices', headers=named('Luz')).json()
    assert body['available'] is False and body['notices'] == []
    assert client.get('/notices/count', headers=named('Luz')).json() == {'available': False, 'unread': 0}


def test_migration_seeds_the_three_people_and_reruns_cleanly(db_cursor, notices_on):
    db_cursor.execute(MIGRATION.read_text())          # rerun
    db_cursor.execute('SELECT display_name,email,use_alert_email_to FROM notice_people ORDER BY display_name')
    assert [tuple(r.values()) for r in db_cursor.fetchall()] == [
        ('Arturo', None, False), ('Luz', 'dispatch@example.test', False), ('Michael', None, True)]
    db_cursor.execute("SELECT relrowsecurity FROM pg_class WHERE relname IN ('notices','notice_people')")
    assert all(r['relrowsecurity'] for r in db_cursor.fetchall())
    for bad in ("INSERT INTO notice_people VALUES ('Miriam',NULL,false)",
                "UPDATE notice_people SET email='invalid-owner@example.test' WHERE display_name='Michael'"):
        db_cursor.execute('SAVEPOINT bad')
        with pytest.raises(Exception):
            db_cursor.execute(bad)
        db_cursor.execute('ROLLBACK TO SAVEPOINT bad')


def test_down_migration_refuses_once_a_notice_exists(db_cursor, notices_on):
    # Codex re-check of f4e22ab: the check holds an exclusive lock until COMMIT, so a notice
    # recorded meanwhile cannot be dropped with the table.
    lock = DOWN.read_text().index('LOCK TABLE notices IN ACCESS EXCLUSIVE MODE')
    assert lock < DOWN.read_text().index('EXISTS (SELECT 1 FROM notices)')
    note(db_cursor, ['Luz'])
    db_cursor.execute('SAVEPOINT down')
    with pytest.raises(Exception, match='109 has notices on record'):
        db_cursor.execute(DOWN.read_text())
    db_cursor.execute('ROLLBACK TO SAVEPOINT down')
    db_cursor.execute('DELETE FROM notices')
    db_cursor.execute(DOWN.read_text())
    db_cursor.execute("SELECT to_regclass('public.notices') AS t")
    assert db_cursor.fetchone()['t'] is None


# ── recording ────────────────────────────────────────────────────────────────

def test_each_person_gets_their_own_notice_and_only_luz_and_michael_are_emailed(db_cursor, notices_on):
    people = notices_on
    ids = note(db_cursor, ['Michael', 'Luz', 'Arturo', 'Miriam', 'Luz'])
    assert len(ids) == 3
    got = {r['recipient_name']: r for r in rows(db_cursor)}
    assert set(got) == {'Michael', 'Luz', 'Arturo'}                 # Miriam gets none; Luz once
    assert got['Luz']['recipient_actor_id'] == people['luz']
    assert got['Arturo']['recipient_actor_id'] == people['arturo']
    assert got['Michael']['recipient_actor_id'] == people['michael']
    assert {n: r['email_status'] for n, r in got.items()} == {'Michael': 'pending', 'Luz': 'pending', 'Arturo': 'none'}
    assert all(r['idempotency_key'].startswith('fl-notice/') for r in got.values())


def test_the_same_thing_never_notifies_a_person_twice(db_cursor, notices_on):
    assert len(note(db_cursor, ['Luz'], key='receipt:RCV-1')) == 1
    assert note(db_cursor, ['Luz'], key='receipt:RCV-1') == []
    assert len(note(db_cursor, ['Arturo'], key='receipt:RCV-1')) == 1   # same thing, another person
    assert len(rows(db_cursor)) == 2


def test_list_only_notice_is_not_emailed(db_cursor, notices_on):
    note(db_cursor, ['Luz'], email=False)
    assert rows(db_cursor)[0]['email_status'] == 'none'


def test_a_broken_notice_never_undoes_the_save(db_cursor, notices_on):
    db_cursor.execute("INSERT INTO suppliers(name) VALUES ('Notice Save Survives') RETURNING id")
    supplier = db_cursor.fetchone()['id']
    assert note(db_cursor, ['Luz'], kind='Not A Valid Kind') == []          # CHECK fails inside the savepoint
    assert note(db_cursor, ['Luz'], link='https://evil.example/x') == []     # absolute links are refused
    db_cursor.execute('SELECT id FROM suppliers WHERE id=%s', (supplier,))
    assert db_cursor.fetchone() is not None                                   # the caller's work is intact
    assert len(note(db_cursor, ['Luz'], key='after')) == 1                    # and the transaction still works


def test_no_person_choices_falls_back_to_role_and_name(db_cursor, notices_on):
    people = notices_on
    db_cursor.execute('DELETE FROM person_choices')
    db_cursor.execute("UPDATE actors SET name='Luz' WHERE id=%s", (people['luz'],))
    note(db_cursor, ['Luz', 'Michael'])
    got = {r['recipient_name']: r['recipient_actor_id'] for r in rows(db_cursor)}
    assert got['Luz'] == people['luz']
    db_cursor.execute("SELECT id FROM actors WHERE role='owner' AND active ORDER BY id LIMIT 1")
    assert got['Michael'] == db_cursor.fetchone()['id']


# ── each person's own list ───────────────────────────────────────────────────

def test_each_person_sees_only_their_own_list(client, db_cursor, notices_on):
    note(db_cursor, ['Luz'], key='a', subject='For Luz')
    note(db_cursor, ['Arturo'], key='b', subject='Para Arturo', subject_es='Para Arturo (es)', body_es='Detalle.')
    note(db_cursor, ['Michael'], key='c', subject='For Michael', link='receipt.html?number=RCV-1')
    luz = client.get('/notices', headers=named('Luz')).json()
    assert [n['subject'] for n in luz['notices']] == ['For Luz'] and luz['unread'] == 1
    arturo = client.get('/notices', headers=named('Arturo')).json()['notices']
    assert [(n['subject'], n['subject_es'], n['body_es']) for n in arturo] == [('Para Arturo', 'Para Arturo (es)', 'Detalle.')]
    michael = client.get('/notices', headers=named('Michael')).json()['notices']
    assert [(n['subject'], n['link']) for n in michael] == [('For Michael', 'receipt.html?number=RCV-1')]
    assert client.get('/notices', headers=named('Miriam')).json()['notices'] == []
    assert client.get('/notices/count', headers=named('Luz')).json() == {'available': True, 'unread': 1}


def test_shared_keys_have_no_notices_list(client, db_cursor, notices_on):
    assert client.get('/notices', headers=headers(main.DASHBOARD_API_KEY)).status_code == 403
    assert client.get('/notices/count', headers=headers(main.DASHBOARD_API_KEY)).status_code == 403


def test_marking_read_is_only_for_your_own_notices(client, db_cursor, notices_on):
    [mine] = note(db_cursor, ['Luz'], key='a')
    [theirs] = note(db_cursor, ['Arturo'], key='a')
    error(client.post(f'/notices/{theirs}/read', headers=named('Luz')), 404, 'NOTICE_NOT_FOUND')
    response = client.post(f'/notices/{mine}/read', headers=named('Luz'))
    assert response.status_code == 200, response.text
    first = response.json()['notice']['read_at']
    assert response.json()['notice']['read'] is True
    again = client.post(f'/notices/{mine}/read', headers=named('Luz')).json()['notice']['read_at']
    assert again == first                                           # read once, time kept
    assert rows(db_cursor, id=theirs)[0]['read_at'] is None
    assert client.get('/notices?show=unread', headers=named('Luz')).json()['notices'] == []


def test_read_all_marks_only_your_own(client, db_cursor, notices_on):
    note(db_cursor, ['Luz'], key='a')
    note(db_cursor, ['Luz'], key='b')
    note(db_cursor, ['Arturo'], key='a')
    assert client.post('/notices/read-all', headers=named('Luz')).json()['marked_read'] == 2
    assert client.get('/notices/count', headers=named('Arturo')).json()['unread'] == 1


def test_only_michael_sends_a_test_notice(client, db_cursor, notices_on, actors):
    error(client.post('/notices/test', json={'person': 'Luz'}, headers=named('Luz')), 403, 'OWNER_REQUIRED')
    error(client.post('/notices/test', json={'person': 'Luz'}, headers=headers(actors['office']['key'])), 403, 'OWNER_REQUIRED')
    assert client.post('/notices/test', json={'person': 'Miriam'}, headers=named('Michael')).status_code == 422
    luz = client.post('/notices/test', json={'person': 'Luz'}, headers=named('Michael'))
    assert luz.status_code == 200, luz.text
    assert luz.json()['emailed'] is True
    arturo = client.post('/notices/test', json={'person': 'Arturo'}, headers=headers(actors['owner']['key'])).json()
    assert arturo['emailed'] is False and 'no email address' in arturo['message']
    assert [n['kind'] for n in client.get('/notices', headers=named('Arturo')).json()['notices']] == ['test']


# ── email ────────────────────────────────────────────────────────────────────

def test_email_goes_to_luz_and_to_michaels_alert_address(db_cursor, notices_on):
    note(db_cursor, ['Luz', 'Michael', 'Arturo'], subject='Delivery saved unmatched', body='Line one.\n\nLine two.',
         link='receipt.html?number=RCV-9')
    box = Mailbox()
    result = person_notices.deliver(cursor_transaction(db_cursor), env=ENV, send=box)
    assert result['status'] == 'sent' and result['count'] == 2
    by_to = {tuple(m['to']): m for m in box.sent}
    assert set(by_to) == {('dispatch@example.test',), ('owner@example.test', 'second@example.test')}
    luz = by_to[('dispatch@example.test',)]
    assert luz['subject'] == 'Delivery saved unmatched'
    assert 'https://fl.example.test/receipt.html?number=RCV-9' in luz['text'] and 'notices list' in luz['text']
    assert '<a href="https://fl.example.test/receipt.html?number=RCV-9">' in luz['html']
    sent = {r['recipient_name']: r for r in rows(db_cursor)}
    assert sent['Luz']['email_status'] == 'sent' and sent['Luz']['message'] == luz
    assert sent['Arturo']['email_status'] == 'none' and sent['Arturo']['message'] is None
    assert box.keys == [r['idempotency_key'] for r in rows(db_cursor) if r['email_status'] == 'sent']
    assert person_notices.deliver(cursor_transaction(db_cursor), env=ENV, send=box)['status'] == 'nothing_pending'


def test_production_callers_pass_no_env_and_michael_still_gets_his_email(db_cursor, notices_on, monkeypatch):
    """Codex review of 77ab6a2 (P1): the web sender and the nightly job call deliver() with no env.
    Michael's address must come from the service's own settings, and his notice must not block others."""
    for key, value in ENV.items():
        monkeypatch.setenv(key, value)
    note(db_cursor, ['Michael', 'Luz'])
    box = Mailbox()
    result = person_notices.deliver(cursor_transaction(db_cursor), send=box)
    assert result['status'] == 'sent' and result['count'] == 2
    assert {tuple(m['to']) for m in box.sent} == {('dispatch@example.test',), ('owner@example.test', 'second@example.test')}


def test_staging_subject_is_tagged(db_cursor, notices_on):
    note(db_cursor, ['Luz'])
    box = Mailbox()
    person_notices.deliver(cursor_transaction(db_cursor), env=dict(ENV, ENVIRONMENT='staging'), send=box)
    assert box.sent[0]['subject'] == '[staging] Something happened'


def test_without_a_sender_key_nothing_is_claimed(db_cursor, notices_on):
    note(db_cursor, ['Luz'])
    assert person_notices.deliver(cursor_transaction(db_cursor), env={}, send=Mailbox())['status'] == 'not_configured'
    assert rows(db_cursor)[0]['attempts'] == 0


def test_michael_without_an_alert_address_here_waits_for_a_service_that_has_one(db_cursor, notices_on):
    note(db_cursor, ['Michael'])
    box = Mailbox()
    result = person_notices.deliver(cursor_transaction(db_cursor), env={'RESEND_API_KEY': 'x'}, send=box)
    assert result['status'] == 'failed' and box.sent == []
    [row] = rows(db_cursor)
    assert (row['email_status'], row['attempts'], row['message']) == ('pending', 0, None)
    assert 'No email address for Michael' in row['last_error']
    later(db_cursor, '11 minutes')
    assert person_notices.deliver(cursor_transaction(db_cursor), env=ENV, send=box)['status'] == 'sent'
    assert box.sent[0]['to'] == ['owner@example.test', 'second@example.test']


def test_a_failed_send_is_retried_with_the_same_key_and_the_same_email(db_cursor, notices_on):
    note(db_cursor, ['Luz'])
    down = Mailbox(status='failed', http_status=None)
    assert person_notices.deliver(cursor_transaction(db_cursor), env=ENV, send=down)['unanswered'] == 1
    [row] = rows(db_cursor)
    assert (row['email_status'], row['attempts']) == ('pending', 1) and row['unconfirmed_since'] is not None
    db_cursor.execute("UPDATE notice_people SET email='changed@example.test' WHERE display_name='Luz'")
    later(db_cursor)
    up = Mailbox()
    assert person_notices.deliver(cursor_transaction(db_cursor), env=ENV, send=up)['status'] == 'sent'
    assert up.keys == down.keys and up.sent == down.sent                     # same key, same fixed email
    assert up.sent[0]['to'] == ['dispatch@example.test']


def test_an_email_unconfirmed_for_23_hours_is_left_for_a_person(db_cursor, notices_on):
    note(db_cursor, ['Luz'])
    person_notices.deliver(cursor_transaction(db_cursor), env=ENV, send=Mailbox(status='failed', http_status=None))
    later(db_cursor, '24 hours')
    box = Mailbox()
    result = person_notices.deliver(cursor_transaction(db_cursor), env=ENV, send=box)
    assert result['unconfirmed'] == 1 and box.sent == []
    assert rows(db_cursor)[0]['email_status'] == 'unconfirmed'


def test_a_refused_email_clears_the_doubt_and_is_retried(db_cursor, notices_on):
    note(db_cursor, ['Luz'])
    person_notices.deliver(cursor_transaction(db_cursor), env=ENV, send=Mailbox(status='failed', http_status=422))
    [row] = rows(db_cursor)
    assert row['email_status'] == 'pending' and row['unconfirmed_since'] is None


def test_the_nightly_job_sends_pending_notices(db_cursor, notices_on, monkeypatch):
    note(db_cursor, ['Luz'])
    calls = []
    monkeypatch.setattr(exceptions_sweep, 'guarded_database_url', lambda: 'postgresql://localhost/unused')
    monkeypatch.setattr(person_notices, 'deliver', lambda transaction: calls.append(transaction) or
                        {'status': 'sent', 'count': 1, 'unanswered': 0})
    exceptions_sweep.send_person_notices(pauses=(0,))
    assert len(calls) == 1


def test_web_process_starts_the_sender_only_when_it_can_send(db_cursor, notices_on, monkeypatch):
    started = []
    monkeypatch.setattr(person_notices, 'kick', lambda api: started.append(api))
    note(db_cursor, ['Arturo'], key='x')                    # list only: nothing to send
    assert started == []
    note(db_cursor, ['Luz'], key='y')
    assert started == [main]


# ── Michael's existing emails also show in his list ───────────────────────────

def test_a_large_correction_email_also_lands_in_michaels_list_without_a_second_email(client, db_cursor, items, actors,
                                                                                     notices_on, order):
    db_cursor.execute(ADJUST_MIGRATION.read_text())
    receipt = large_removal(client, db_cursor, items, actors, order)
    db_cursor.execute('SELECT count(*) AS n FROM adjustment_alerts')
    assert db_cursor.fetchone()['n'] == 1                                   # the email still goes as before
    [mirror] = rows(db_cursor)
    assert (mirror['recipient_name'], mirror['kind'], mirror['email_status']) == ('Michael', 'alert_large_correction', 'none')
    assert mirror['subject'].startswith('Large inventory adjustment')
    assert receipt['receipt_number'] in mirror['body']
    assert mirror['link'] == f'receipt.html?number={receipt["receipt_number"]}'
    # Replaying the commit adds nothing.
    assert len(rows(db_cursor)) == 1


@pytest.mark.parametrize('with_101_kind', [False, True])
def test_a_large_correction_with_a_photo_says_so_in_michaels_list(client, db_cursor, items, actors, notices_on, order,
                                                                  tmp_path, monkeypatch, with_101_kind):
    """Codex re-checks of 9777562 and c142d3b: the copy was written before the ticket linked the photo,
    and with migration 101 the alert's kind is 'large_adjustment' while the copy is 'large_correction'."""
    monkeypatch.setenv('EVIDENCE_STORAGE_DIR', str(tmp_path / 'evidence'))
    if with_101_kind:   # production has 101's column (the test schema predates it)
        db_cursor.execute("ALTER TABLE adjustment_alerts ADD COLUMN IF NOT EXISTS kind text NOT NULL DEFAULT 'large_adjustment'")
    db_cursor.execute(ADJUST_MIGRATION.read_text())
    seed_photo(db_cursor, actors['floor']['id'], 'photos/notice-truck.jpg')
    receipt = large_removal(client, db_cursor, items, actors, order, attachment_ref='photos/notice-truck.jpg')
    [mirror] = rows(db_cursor)
    assert 'Photo: Attached' in mirror['body'] and 'None attached' not in mirror['body']
    assert receipt['receipt_number'] in mirror['body']


def test_list_and_unread_count_agree_when_a_read_lands_mid_request(client, db_cursor, notices_on, monkeypatch):
    """Codex re-check of c142d3b: list and count were two statements, so a read committed between
    them gave two unread cards and a count of one (the screen then showed 0 unread)."""
    first, second = note(db_cursor, ['Luz'], key='a')[0], note(db_cursor, ['Luz'], key='b')[0]
    conn, fired = db_cursor.connection, []

    class Cursor:
        def __init__(self, cur):
            self._cur = cur

        def execute(self, sql, params=None):
            self._cur.execute(sql, params)
            if 'FROM notices' in sql and not fired:      # another tap marks one read right after
                fired.append(1)
                with conn.cursor() as other:
                    other.execute('UPDATE notices SET read_at = now() WHERE id = %s', (first,))

        def __getattr__(self, name):
            return getattr(self._cur, name)

    @contextmanager
    def racing_transaction():
        with conn.cursor(cursor_factory=RealDictCursor) as cur:
            yield Cursor(cur)

    monkeypatch.setattr(main, 'get_transaction', racing_transaction)
    body = client.get('/notices', headers=named('Luz')).json()
    assert fired
    assert body['unread'] == sum(1 for n in body['notices'] if not n['read'])
    assert {n['id'] for n in body['notices']} == {first, second}


def test_refreshing_a_copy_never_breaks_the_save(db_cursor, notices_on):
    assert person_notices.refresh_alert_mirror(main, db_cursor, None) is False
    assert person_notices.refresh_alert_mirror(main, db_cursor, 999999999) is False
    db_cursor.execute('SELECT 1 AS ok')
    assert db_cursor.fetchone()['ok'] == 1


def test_mirror_without_ledger_facts_still_records_a_short_notice(db_cursor, notices_on):
    ids = person_notices.mirror_alert(main, db_cursor, {'kind': 'kosher_hold', 'ticket_id': 999999999, 'action': 'make', 'lb': 1})
    [row] = rows(db_cursor, id=ids[0])
    assert row['subject'] == 'Waiting for your kosher approval' and row['email_status'] == 'none'


def test_mirror_is_quiet_before_109(db_cursor, people):
    assert person_notices.mirror_alert(main, db_cursor, {'kind': None, 'transaction_id': 1, 'action': 'adjust', 'lb': -600}) == []


# ── daily reminders ──────────────────────────────────────────────────────────

@pytest.mark.parametrize('utc,due', [
    (datetime(2026, 12, 15, 13, 5, tzinfo=timezone.utc), True),     # Tue 8:05 AM EST
    (datetime(2026, 12, 15, 12, 5, tzinfo=timezone.utc), False),    # Tue 7:05 AM EST
    (datetime(2026, 7, 14, 12, 5, tzinfo=timezone.utc), True),      # Tue 8:05 AM EDT
    (datetime(2026, 12, 19, 13, 5, tzinfo=timezone.utc), False),    # Saturday
    (datetime(2026, 12, 20, 13, 5, tzinfo=timezone.utc), False),    # Sunday
])
def test_reminders_run_at_8_am_new_york_on_weekdays(utc, due):
    assert person_notices.reminder_time(utc) is due


def test_a_reminder_rule_runs_once_a_day_and_repeats_the_next_day(db_cursor, notices_on):
    def still_open(cur, today):
        return [{'to': ['Luz'], 'kind': 'reminder_test', 'source_key': 'request:7', 'subject': 'Still not ordered',
                 'body': f'Request 7 is still not ordered ({today}).'}]
    rules = [('still_open', still_open)]
    assert person_notices.run_reminders(None, db_cursor, date(2026, 12, 15), rules) == {'still_open': 1}
    assert person_notices.run_reminders(None, db_cursor, date(2026, 12, 15), rules) == {'still_open': 0}
    assert person_notices.run_reminders(None, db_cursor, date(2026, 12, 16), rules) == {'still_open': 1}
    assert [r['source_key'] for r in rows(db_cursor)] == ['request:7:2026-12-15', 'request:7:2026-12-16']


def test_no_reminder_rule_is_registered_yet(db_cursor, notices_on):
    assert person_notices.REMINDER_RULES == []
    assert person_notices.run_reminders(None, db_cursor, date(2026, 12, 15)) == {}


def test_reminder_script_does_nothing_outside_8_am(monkeypatch, capsys):
    from scripts import notice_reminders

    class Fixed(datetime):
        @classmethod
        def now(cls, tz=None):
            return datetime(2026, 12, 15, 15, 0, tzinfo=timezone.utc)
    monkeypatch.setattr(notice_reminders, 'datetime', Fixed)
    assert notice_reminders.main([]) == 0
    assert 'nothing to do' in capsys.readouterr().out
