"""B15 and B16. Preserve decided behavior while remaining choices are open."""
import pytest
import person_notices
import trusted_browsers
from tests.test_purchase_orders import PATH, po, actors, client, delivery, headers, migrated, oats, on, people

pytestmark = pytest.mark.db


@pytest.mark.parametrize('channel', ['email','phone','text'])
def test_unmarked_purchase_can_wait_for_confirmation(client, actors, po, channel, db_cursor):
    office = headers(actors['office']['key'])
    form = po['form']
    form['channel'] = channel
    mark = form['items'][1].pop('oats')
    saved = client.post(PATH, headers=office, json=po)
    assert saved.status_code == 200, saved.text
    db_cursor.execute('SELECT count(*) AS n FROM purchase_order_items WHERE purchase_id=%s', (po['id'],))
    assert db_cursor.fetchone()['n'] == 0
    draft = client.get(PATH, headers=office).json()['orders'][0]['form']
    assert draft['channel'] == channel and draft['buyer'] == form['buyer']
    assert not draft['items'][1]['oats']
    draft['items'][1]['oats'] = mark
    finished = client.post(PATH, headers=office, json=dict(po, revision=1, form=draft, finish=True))
    assert finished.status_code == 200, finished.text
    assert len(finished.json()['expected']) == 2


def test_contact_routing_does_not_change_the_four_names(db_cursor, on, people):
    before = trusted_browsers.choices(db_cursor)
    assert [r['display_name'] for r in before] == ['Michael','Luz','Arturo','Miriam']
    assert person_notices.name_of(db_cursor, people['miriam']) is None
    assert not person_notices.emails_to(db_cursor, 'Arturo')
    assert person_notices.emails_to(db_cursor, 'Michael')
    assert person_notices.recipient_actor(db_cursor, 'Luz') == people['luz']
    assert trusted_browsers.choices(db_cursor) == before
