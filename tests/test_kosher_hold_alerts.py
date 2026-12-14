"""Owner email for held extra-kosher entries (migration 104) against the LOCAL test database only.

Owner decision 2026-12-03: Arturo's held Make MK-261203-002 waited for Michael's kosher
approval and nobody told him. A hold now queues one email through the same one-copy-only
outbox as large corrections and kosher overrides (adjustment_alerts.py).
"""
from pathlib import Path

import psycopg2
import pytest

import adjustment_alerts
from tests.test_actor_attribution import client, actors  # noqa: F401  (fixtures)
from tests.test_kosher_tiers import items, made, approve  # noqa: F401  (fixtures/helpers)
from tests.test_write_tickets import commit, ticket_row
from tests.test_write_tickets_part2 import prepare

pytestmark = pytest.mark.db
ROOT = Path(__file__).parents[1]
M101 = ROOT / 'migrations/101_kosher_oats_guard.sql'
M104 = ROOT / 'migrations/104_kosher_hold_alerts.sql'
DOWN104 = ROOT / 'migrations/down/104_kosher_hold_alerts_down.sql'


@pytest.fixture
def migrated(db_cursor):
    db_cursor.execute(M101.read_text())
    db_cursor.execute(M104.read_text())


def hold_alerts(cur, ticket_id):
    cur.execute("SELECT * FROM adjustment_alerts WHERE kind='kosher_hold' AND ticket_id=%s", (ticket_id,))
    return [dict(row) for row in cur.fetchall()]


def test_hold_queues_one_owner_email_and_a_replay_does_not_queue_another(client, db_cursor, items, actors, migrated):
    prepared, held = made(client, items, actors)
    alerts = hold_alerts(db_cursor, prepared['ticket_id'])
    assert len(alerts) == 1
    alert = alerts[0]
    assert alert['transaction_id'] is None and alert['action'] == 'make' and alert['status'] == 'pending'
    assert commit(client, prepared, actors['floor']['key']).json() == held      # replayed hold
    assert len(hold_alerts(db_cursor, prepared['ticket_id'])) == 1


def test_hold_email_says_what_waits_who_made_it_and_the_deadline(client, db_cursor, items, actors, migrated):
    prepared, held = made(client, items, actors)
    alert = hold_alerts(db_cursor, prepared['ticket_id'])[0]
    item = adjustment_alerts.facts(db_cursor, alert, env={'DASHBOARD_URL': 'https://fl.example/'})
    email = adjustment_alerts.compose(item, env={})
    row = ticket_row(db_cursor, prepared)
    assert email['subject'] == f"Waiting for your kosher approval: {prepared['draft']['product_name']}, {held['receipt_number']}"
    for needle in (actors['floor']['name'], held['receipt_number'], 'Nothing is in stock until you approve it',
                   'Approve by: ' + adjustment_alerts._plant(row['expires_at']),
                   f"https://fl.example/exceptions.html?receipt={held['receipt_number']}"):
        assert needle in email['text'], needle
    assert 'Already' not in email['text']
    staging = adjustment_alerts.compose(item, env={'ENVIRONMENT': 'staging'})
    assert staging['subject'].startswith('[staging] Waiting for your kosher approval')


def test_email_written_after_approval_says_nothing_is_left_to_do(client, db_cursor, items, actors, migrated):
    prepared, held = made(client, items, actors)
    assert approve(client, held, actors).status_code == 200
    alert = hold_alerts(db_cursor, prepared['ticket_id'])[0]
    email = adjustment_alerts.compose(adjustment_alerts.facts(db_cursor, alert, env={}), env={})
    assert 'Already committed by the time this email was written; nothing to do.' in email['text']


def test_deliver_sends_the_hold_email_once(client, db_cursor, items, actors, migrated):
    prepared, held = made(client, items, actors)
    sent = []

    class Tx:
        def __enter__(self):
            return db_cursor

        def __exit__(self, *exc):
            return False

    def send(message, env, idempotency_key=None):
        sent.append((message, idempotency_key))
        return {'status': 'sent', 'http_status': 200, 'to': 'owner@example.test', 'provider_id': 'p-1'}

    env = {'RESEND_API_KEY': 'test-key', 'ALERT_EMAIL_TO': 'owner@example.test', 'ALERT_EMAIL_FROM': 'fl@example.test'}
    db_cursor.execute("UPDATE adjustment_alerts SET status='sent', sent_at=clock_timestamp() WHERE status='pending' AND NOT (kind='kosher_hold' AND ticket_id=%s)",
                      (prepared['ticket_id'],))
    first = adjustment_alerts.deliver(Tx, env=env, send=send)
    second = adjustment_alerts.deliver(Tx, env=env, send=send)
    assert first['sent'] == 1 and second['status'] == 'nothing_pending'
    assert len(sent) == 1 and held['receipt_number'] in sent[0][0]['subject']
    assert hold_alerts(db_cursor, prepared['ticket_id'])[0]['status'] == 'sent'


def test_without_marker_no_email_is_queued_and_the_hold_is_unchanged(client, db_cursor, items, actors, migrated):
    db_cursor.execute("DELETE FROM migration_markers WHERE name='104_kosher_hold_alerts'")
    prepared, held = made(client, items, actors)
    assert held['status'] == 'awaiting_approval' and held['posted'] is False
    assert hold_alerts(db_cursor, prepared['ticket_id']) == []


def test_one_subject_per_kind_is_enforced(db_cursor, migrated):
    for statement in ("INSERT INTO adjustment_alerts(action,lb,kind) VALUES ('make',1,'kosher_hold')",
                      "INSERT INTO adjustment_alerts(action,lb,kind,ticket_id) VALUES ('adjust',600,'large_adjustment',1)",
                      "INSERT INTO adjustment_alerts(action,lb,kind) VALUES ('adjust',600,'large_adjustment')"):
        db_cursor.execute('SAVEPOINT subject_try')
        with pytest.raises(psycopg2.errors.CheckViolation):
            db_cursor.execute(statement)
        db_cursor.execute('ROLLBACK TO SAVEPOINT subject_try')


def test_migration_reruns_and_down_refuses_while_hold_emails_exist(client, db_cursor, items, actors, migrated):
    db_cursor.execute(M104.read_text())                     # rerun is a no-op
    made(client, items, actors)
    db_cursor.execute('SAVEPOINT down_try')
    with pytest.raises(psycopg2.Error, match='104 has history'):
        db_cursor.execute(DOWN104.read_text())
    db_cursor.execute('ROLLBACK TO SAVEPOINT down_try')


def test_down_then_up_when_no_hold_email_exists(db_cursor, migrated):
    db_cursor.execute(DOWN104.read_text())
    db_cursor.execute("SELECT count(*) AS n FROM migration_markers WHERE name='104_kosher_hold_alerts'")
    assert db_cursor.fetchone()['n'] == 0
    db_cursor.execute(M104.read_text())
    db_cursor.execute("SELECT count(*) AS n FROM migration_markers WHERE name='104_kosher_hold_alerts'")
    assert db_cursor.fetchone()['n'] == 1


# --- PR #255 review fixes (2026-12-09) -------------------------------------------------

def kinds(cur):
    cur.execute("""SELECT pg_get_constraintdef(oid) AS d FROM pg_constraint
                   WHERE conrelid='adjustment_alerts'::regclass AND conname='adjustment_alerts_kind_check'""")
    import re
    return sorted(set(re.findall(r"'([a-z_]+)'", cur.fetchone()['d'])))


def add_oats_hold_kind_like_105(cur):
    """What migration 105 (PR #258) does to the kind list: add 'kosher_oats_hold' to what is there."""
    present = kinds(cur)
    if 'kosher_oats_hold' not in present:
        cur.execute('ALTER TABLE adjustment_alerts DROP CONSTRAINT adjustment_alerts_kind_check')
        cur.execute('ALTER TABLE adjustment_alerts ADD CONSTRAINT adjustment_alerts_kind_check CHECK (kind IN ('
                    + ', '.join(f"'{k}'" for k in present + ['kosher_oats_hold']) + '))')


def test_held_found_email_shows_the_found_amount_not_zero(client, db_cursor, items, actors, migrated):
    # Review finding (a): a held extra-kosher Found has `quantity`, not `total_output_lb`,
    # and its email used to say "0 lb".
    import main
    key = actors['floor']['key']
    payload = {'occurred_at': main.get_plant_now().isoformat(), 'product_id': items['batch']['id'],
               'quantity': 250, 'reason_code': 'physical_count', 'notes': 'extra-kosher pallet found'}
    prepared = prepare(client, 'found', payload, key)
    response = commit(client, prepared, key)
    assert response.status_code == 202, response.text
    held = response.json()
    alert = hold_alerts(db_cursor, prepared['ticket_id'])[0]
    assert alert['action'] == 'found' and float(alert['lb']) == 250
    email = adjustment_alerts.compose(adjustment_alerts.facts(db_cursor, alert, env={}), env={})
    assert 'Amount: 250 lb' in email['text'], email['text']
    assert '0 lb' not in email['text'].replace('250 lb', '')
    assert held['receipt_number'] in email['subject']


def test_held_amount_words_for_make_found_and_other_units():
    assert adjustment_alerts.held_amount({'total_output_lb': 1234.5}) == (1234.5, '1,234.5 lb')
    assert adjustment_alerts.held_amount({'quantity': 250, 'uom': 'lb'}) == (250.0, '250 lb')
    assert adjustment_alerts.held_amount({'quantity': 10, 'uom': 'case',
                                          'correction_review': {'lb_equivalent': 250}}) == (250.0, '10 case (250 lb)')
    assert adjustment_alerts.held_amount({'quantity': 10, 'uom': 'case'}) == (None, '10 case')
    assert adjustment_alerts.held_amount({}) == (None, None)


def test_104_after_105_keeps_the_wrong_oats_kind_and_reruns_cleanly(db_cursor):
    # Review finding (b): 104 used to rebuild the kind list from a fixed list and drop 105's
    # 'kosher_oats_hold'. Now 104 and 105 apply in either order and either can rerun.
    db_cursor.execute(M101.read_text())
    add_oats_hold_kind_like_105(db_cursor)                  # 105 first
    db_cursor.execute(M104.read_text())
    assert kinds(db_cursor) == ['kosher_hold', 'kosher_oats_hold', 'kosher_override', 'large_adjustment']
    db_cursor.execute(M104.read_text())                     # rerun: unchanged
    assert kinds(db_cursor) == ['kosher_hold', 'kosher_oats_hold', 'kosher_override', 'large_adjustment']
    db_cursor.execute(DOWN104.read_text())                  # down removes only its own kind
    assert kinds(db_cursor) == ['kosher_oats_hold', 'kosher_override', 'large_adjustment']


def test_105_after_104_keeps_both_kinds(db_cursor, migrated):
    add_oats_hold_kind_like_105(db_cursor)
    assert kinds(db_cursor) == ['kosher_hold', 'kosher_oats_hold', 'kosher_override', 'large_adjustment']
    db_cursor.execute(M104.read_text())
    assert kinds(db_cursor) == ['kosher_hold', 'kosher_oats_hold', 'kosher_override', 'large_adjustment']
