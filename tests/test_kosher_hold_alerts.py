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
