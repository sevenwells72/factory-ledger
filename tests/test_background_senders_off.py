"""Test set-up only: the background senders stay off and the real email service is out of reach.

Issues 480 and 481. The web process retries emails and holds from a background thread
(`kick` in person_notices.py, adjustment_alerts.py and wrong_lot_holds.py). In tests every caller
shares one database connection, so a thread left over from one test ran on the next test's
connection and destroyed its savepoint. tests/conftest.py now keeps `kick` from starting a thread
unless a test asks with `@pytest.mark.background_sender`, and refuses calls to the email service.

LOCAL test database only. The order of the first two tests matters: the second is the test that
used to be hit.
"""
import threading
import time

import httpx
import pytest

import adjustment_alerts
import main
import person_notices
import reconciliation
import wrong_lot_holds
from tests.test_actor_attribution import actors, client  # noqa: F401
from tests.test_person_notices import note, notices_on, rows  # noqa: F401
from tests.test_trusted_browsers import migrated, people  # noqa: F401

SENDERS = {'person-notices': person_notices, 'adjustment-alerts': adjustment_alerts, 'wrong-lot-holds': wrong_lot_holds}


def sender_threads():
    return sorted(thread.name for thread in threading.enumerate() if thread.name in SENDERS)


@pytest.mark.db
def test_a_notice_with_the_email_key_set_starts_no_thread(db_cursor, notices_on, monkeypatch):
    monkeypatch.setenv('RESEND_API_KEY', 're_test_not_real')
    monkeypatch.setattr(person_notices, 'RETRY_DELAYS', (0.2,))      # if a thread did start, it would act at once
    assert len(note(db_cursor, ['Luz'])) == 1                         # a notice that is owed an email
    assert rows(db_cursor)[0]['email_status'] == 'pending'
    assert sender_threads() == [] and person_notices._worker['thread'] is None


@pytest.mark.db
def test_the_next_test_keeps_its_savepoint(db_cursor):
    """Before the fix the thread of the test above woke up here, on this test's connection."""
    db_cursor.execute('SAVEPOINT next_test_sp')
    time.sleep(0.6)
    assert sender_threads() == []
    db_cursor.execute('SELECT 1 AS one')
    assert db_cursor.fetchone()['one'] == 1
    db_cursor.execute('RELEASE SAVEPOINT next_test_sp')               # "savepoint does not exist" when it was hit


@pytest.mark.parametrize('module', list(SENDERS.values()), ids=list(SENDERS))
def test_kick_answers_as_before_without_a_thread(module, monkeypatch):
    class Api:
        get_transaction = None
    monkeypatch.delenv('RESEND_API_KEY', raising=False)
    assert module.kick(Api) is (module is wrong_lot_holds)            # the hold retry needs no email settings
    monkeypatch.setenv('RESEND_API_KEY', 're_test_not_real')
    monkeypatch.setenv('ALERT_EMAIL_TO', 'owner@example.test')
    assert module.kick(Api) is True
    assert module.kick(Api, delays=(0,), sleep=lambda seconds: None) is True
    assert sender_threads() == [] and module._worker['thread'] is None


@pytest.mark.background_sender
@pytest.mark.parametrize('name', list(SENDERS))
def test_a_test_that_asks_gets_the_real_thread(name, monkeypatch):
    module, passes = SENDERS[name], []
    monkeypatch.setenv('RESEND_API_KEY', 're_test_not_real')
    monkeypatch.setenv('ALERT_EMAIL_TO', 'owner@example.test')
    monkeypatch.setattr(module, 'retry' if module is wrong_lot_holds else 'deliver', lambda *args: passes.append(args[0]))

    class Api:
        get_transaction = object()
    assert module.kick(Api, delays=(0, 0), sleep=lambda seconds: None) is True
    thread = module._worker['thread']
    if thread is not None:
        assert thread.name == name
        thread.join(timeout=5)
    assert passes == [Api.get_transaction] * 2 and module._worker['thread'] is None


def test_the_real_email_service_is_out_of_reach():
    with pytest.raises(httpx.ConnectError, match='tests never call the real email service'):
        httpx.post(reconciliation.RESEND_URL, headers={'Authorization': 'Bearer re_test_not_real'}, json={}, timeout=5)
    with pytest.raises(httpx.ConnectError, match='tests never call the real email service'):
        with httpx.Client() as http:
            http.get('https://api.resend.com/domains')


def test_the_app_sender_reports_a_failed_send_not_a_real_one():
    result = reconciliation.send_email_once({'subject': 'TEST', 'text': 'TEST', 'html': '<p>TEST</p>'},
                                            env={'RESEND_API_KEY': 're_test_not_real', 'ALERT_EMAIL_TO': 'owner@example.test'})
    assert result['status'] == 'failed' and result['provider_id'] is None and result['http_status'] is None
    assert result['error'] == 'Could not reach the email service (ConnectError)'
