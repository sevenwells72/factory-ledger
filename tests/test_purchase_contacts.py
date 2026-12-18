"""B15 and B16. Michael’s contact and purchase decisions (#439 and #438)."""
from pathlib import Path

import pytest
import person_notices
import trusted_browsers
from tests.test_purchase_orders import PATH, po, actors, client, delivery, headers, migrated, oats, on, people

pytestmark = pytest.mark.db


@pytest.mark.parametrize('channel', ['email','phone','text'])
@pytest.mark.parametrize('mark', ['regular', 'yoshon'])
def test_unmarked_purchase_can_wait_for_confirmation(client, actors, po, channel, db_cursor, mark):
    office = headers(actors['office']['key'])
    form = po['form']
    form['channel'] = channel
    form['items'][1].pop('oats')
    saved = client.post(PATH, headers=office, json=po)
    assert saved.status_code == 200, saved.text
    db_cursor.execute('SELECT count(*) AS n FROM purchase_order_items WHERE purchase_id=%s', (po['id'],))
    assert db_cursor.fetchone()['n'] == 0
    draft = client.get(PATH, headers=office).json()['orders'][0]['form']
    assert draft['channel'] == channel and draft['buyer'] == form['buyer']
    assert not draft['items'][1]['oats']
    for unknown in ('', 'not_confirmed'):
        draft['items'][1]['oats'] = unknown
        refused = client.post(PATH, headers=office, json=dict(po, revision=1, form=draft, finish=True))
        assert refused.status_code == 422, refused.text
        still = client.get(PATH, headers=office).json()['orders'][0]
        assert not still['finished_at'] and still['revision'] == 1
        db_cursor.execute('SELECT id FROM expected_receipts WHERE reference_number=%s', (form['number'],))
        assert not db_cursor.fetchall()
    draft['items'][1]['oats'] = mark
    finished = client.post(PATH, headers=office, json=dict(po, revision=1, form=draft, finish=True))
    assert finished.status_code == 200, finished.text
    assert len(finished.json()['expected']) == 2
    db_cursor.execute('SELECT oats_kind FROM expected_receipts WHERE id=%s', (finished.json()['expected'][1],))
    assert db_cursor.fetchone()['oats_kind'] == mark


def test_contact_routing_does_not_change_the_four_names(db_cursor, on, people):
    before = trusted_browsers.choices(db_cursor)
    assert [r['display_name'] for r in before] == ['Michael','Luz','Arturo','Miriam']
    assert person_notices.name_of(db_cursor, people['miriam']) is None
    assert not person_notices.emails_to(db_cursor, 'Arturo')
    assert person_notices.emails_to(db_cursor, 'Michael')
    assert person_notices.recipient_actor(db_cursor, 'Luz') == people['luz']


def test_only_michael_edits_the_stored_contact(client, db_cursor, on, actors):
    path = '/notices/office-contact'
    owner = {'X-FL-Person': 'Michael'}
    before = trusted_browsers.choices(db_cursor)
    assert before[3]['role'] == 'office'
    db_cursor.execute("UPDATE notice_people SET email='old@example.test' WHERE display_name='Luz'")
    change = dict(previous='old@example.test', email='office@example.test')
    up = Path('migrations/182_contact_audit.sql').read_text()
    down = Path('migrations/down/182_contact_audit_down.sql').read_text()
    assert not client.get('/notices', headers=owner).json()['edit_contact']
    assert client.post(path, headers=owner, json=change).status_code == 503
    db_cursor.execute(up)
    db_cursor.execute(up)
    assert client.get('/notices', headers=owner).json()['edit_contact']
    for other in [{'X-FL-Person': n} for n in ('Arturo', 'Luz', 'Miriam')] + [headers(actors['office']['key'])]:
        assert client.get(path, headers=other).status_code == 403
        assert client.post(path, headers=other, json=change).status_code == 403
    assert client.get(path, headers=owner).json() == {'email': change['previous']}
    for bad in (dict(email=''), dict(email='a@example.test,b@example.test'), dict(person='Arturo')):
        assert client.post(path, headers=owner, json=change | bad).status_code == 422
    def history():
        db_cursor.execute("SELECT * FROM actor_write_audit WHERE target_table='notice_people' ORDER BY id")
        return db_cursor.fetchall()

    assert not history()
    saved = client.post(path, headers=owner, json=change)
    assert saved.status_code == 200, saved.text
    assert client.post(path, headers=owner, json=change).status_code == 409
    record, = history()
    assert record['actor_id'] == on['michael'] and record['operator_id'] == 'Michael'
    assert record['target_id'] == on['luz'] and record['created_at'] is not None
    assert record['method'] == 'POST' and record['route'] == path
    assert (record['previous_email'], record['new_email']) == (change['previous'], change['email'])
    db_cursor.execute(down)
    db_cursor.execute(down)
    assert client.get(path, headers=owner).status_code == 503
    assert client.post(path, headers=owner, json=change).status_code == 503
    assert history() == [record]
    assert person_notices._recipients(db_cursor, 'Luz', {}) == [change['email']]
    assert person_notices._recipients(db_cursor, 'Arturo', {}) == []
    assert person_notices._recipients(db_cursor, 'Michael', {'ALERT_EMAIL_TO': 'owner@example.test'}) == ['owner@example.test']
    assert trusted_browsers.choices(db_cursor) == before
    db_cursor.execute("SELECT count(*) AS n FROM notices")
    assert db_cursor.fetchone()['n'] == 0
