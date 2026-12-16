"""The Assistant: a delivery refused because of its FL lot code becomes a new draft without it
(POST /assistant/receive-new-lot, owner 2026-12-16). LOCAL test database only."""
import pytest

from tests.test_actor_attribution import actors, client  # noqa: F401
from tests.test_fl_assistant import chat, enabled, make_draft, model, reason_catalog, record, resolve_product, turn  # noqa: F401
from tests.test_receive_new_lot import RULES, deliveries, make_lot, one, set_lot
from tests.test_write_tickets import payload  # noqa: F401

pytestmark = [pytest.mark.db, pytest.mark.usefixtures('pre_098_contract')]


def fresh(client, chat, card):
    return client.post('/assistant/receive-new-lot', headers=chat[1], json={'draft_id': card['id']})


@pytest.mark.parametrize('when', ['prepare', 'save'])
@pytest.mark.parametrize('rule', list('abcd'))
def test_refused_delivery_becomes_one_new_lot(client, chat, payload, db_cursor, monkeypatch, rule, when):
    body = payload | {'lot_code': 'CHAT-777-1'}
    if rule == 'b':
        body = {k: v for k, v in body.items() if k != 'supplier_lot_code'} | {'no_supplier_lot': True}
    start = deliveries(db_cursor, payload['product_id'])['n']
    lot = None
    if when == 'prepare' or rule != 'd':
        lot = make_lot(db_cursor, payload, 'CHAT-777-1', rule, changed=when == 'prepare')
    supplier = one(db_cursor, 'SELECT name FROM suppliers WHERE id=%s', payload['supplier_id'])['name']
    model(monkeypatch, resolve_product(db_cursor, payload['product_id']), ('resolve', {'kind': 'supplier', 'query': supplier}), ('prepare_receive', body))
    card = turn(client, chat, 'receive test stock into FL lot CHAT-777-1' + (', no lot on label' if rule == 'b' else '')).json()['cards'][0]
    assert card['kind'] == 'draft', card
    if when == 'prepare':
        assert card['prepared']['blockers'][0]['code'] == RULES[rule]
    else:
        assert fresh(client, chat, card).status_code == 409, 'a draft that can be saved is not replaced'
        lot = lot or make_lot(db_cursor, payload, 'CHAT-777-1', rule)
        set_lot(db_cursor, lot, rule)
        refused = record(client, chat, card)
        assert refused.status_code == 409 and refused.json()['result']['detail']['blockers'][0]['code'] == RULES[rule]
    r = fresh(client, chat, card)
    assert r.status_code == 200, r.text
    new = r.json()['card']
    assert new['id'] != card['id'] and new['prepared']['can_commit'] and new['attachment_ids'] == card['attachment_ids']
    assert fresh(client, chat, card).status_code == 409, 'two taps make one new draft'
    assert deliveries(db_cursor, payload['product_id'])['n'] == start, 'a draft records nothing'
    state = one(db_cursor, 'SELECT state FROM assistant_sessions WHERE id=%s', chat[0])['state']
    assert state['receive_context']['draft_id'] == new['id'] and 'lot_code' not in state['receive_context']['args']
    assert 'lot_code' not in state['receive_facts'], 'a later correction does not bring the refused lot back'
    saved = record(client, chat, new)
    assert saved.status_code == 200, saved.text
    assert record(client, chat, card).status_code == 409
    assert deliveries(db_cursor, payload['product_id'])['n'] == start + 1
    txn = one(db_cursor, 'SELECT t.*, l.lot_id FROM transactions t JOIN transaction_lines l ON l.transaction_id=t.id WHERE t.id=%s', saved.json()['result']['transaction_id'])
    assert txn['lot_id'] != lot and txn['bol_reference'] == payload['bol_reference'] and txn['cases_received'] == payload['cases']


def test_a_failed_new_draft_leaves_the_button_working(client, chat, payload, db_cursor, monkeypatch):
    make_lot(db_cursor, payload, 'CHAT-777-1', 'c')
    card, _ = make_draft(client, chat, payload | {'lot_code': 'CHAT-777-1'}, db_cursor, monkeypatch)
    db_cursor.execute('UPDATE suppliers SET active=false WHERE id=%s', (payload['supplier_id'],))
    assert fresh(client, chat, card).status_code == 422
    db_cursor.execute('UPDATE suppliers SET active=true WHERE id=%s', (payload['supplier_id'],))
    assert fresh(client, chat, card).status_code == 200
