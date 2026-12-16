"""The Assistant: a delivery refused because of its FL lot code becomes a new draft without it
(POST /assistant/receive-new-lot, owner 2026-12-16). LOCAL test database only."""
import pytest

from tests.test_actor_attribution import actors, client  # noqa: F401
from tests.test_fl_assistant import chat, enabled, make_draft, model, reason_catalog, record, resolve_product, turn  # noqa: F401
from tests.test_receive_new_lot import RULES, deliveries, make_lot, one, set_lot
from tests.test_receive_po_matching import PNG, delivery, on, order  # noqa: F401
from tests.test_several_supplier_lots import listed, several
from tests.test_trusted_browsers import migrated, people  # noqa: F401
from tests.test_write_tickets import payload  # noqa: F401
from tests.test_yoshon_receiving import oats  # noqa: F401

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
    kept = next(d for d in client.post('/assistant/resume', headers=chat[1], json={'session_id': chat[0]}).json()['drafts'] if d['id'] == card['id'])
    assert kept['status'] == 'pending' and kept['card']['prepared']['can_commit'] is False
    assert kept['card']['prepared']['blockers'][0]['code'] == RULES[rule], 'the reason is still there after a reload'
    r = fresh(client, chat, card)
    assert r.status_code == 200, r.text
    new = r.json()['card']
    assert new['id'] != card['id'] and new['prepared']['can_commit']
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


@pytest.mark.parametrize('when', ['prepare', 'save'])
def test_the_photo_the_order_and_every_supplier_lot_stay(client, chat, on, delivery, db_cursor, monkeypatch, when):
    order(db_cursor, delivery, 'PO-77', qty=500)
    body = several(delivery, 'A-1', 'B-2', lot_code='CHAT-777-1', po_number='PO 77', note='wet corner')
    if when == 'prepare':
        make_lot(db_cursor, delivery, 'CHAT-777-1', 'd')
    photo = client.post('/assistant/attachment', headers=chat[1], params={'session_id': chat[0]}, data={'kind': 'bol'},
                        files={'file': ('bol.png', PNG, 'image/png')})
    assert photo.status_code == 200, photo.text
    photo = photo.json()['attachment_id']
    supplier = one(db_cursor, 'SELECT name FROM suppliers WHERE id=%s', delivery['supplier_id'])['name']
    model(monkeypatch, resolve_product(db_cursor, delivery['product_id']), ('resolve', {'kind': 'supplier', 'query': supplier}), ('prepare_receive', body))
    card = turn(client, chat, 'receive test stock', attachment_ids=[photo]).json()['cards'][0]
    assert card['kind'] == 'draft' and card['attachment_ids'] == [photo], card
    if when == 'save':
        make_lot(db_cursor, delivery, 'CHAT-777-1', 'd')
        assert record(client, chat, card).status_code == 409
    new = fresh(client, chat, card).json()['card']
    assert new['attachment_ids'] == [photo]
    saved = record(client, chat, new)
    assert saved.status_code == 200, saved.text
    saved = saved.json()['result']
    txn = one(db_cursor, 'SELECT * FROM transactions WHERE id=%s', saved['transaction_id'])
    assert txn['expected_receipt_id'] and txn['notes'] == 'wet corner'
    assert len(saved['attachments']) == 1 and listed(db_cursor, saved['lot_id']) == ['A-1', 'B-2']


@pytest.mark.parametrize('when', ['prepare', 'save'])
def test_the_yoshon_choice_stays(client, chat, oats, db_cursor, monkeypatch, when):
    body = oats | {'oats_kind': 'yoshon', 'lot_code': 'CHAT-777-1'}
    if when == 'prepare':
        make_lot(db_cursor, oats, 'CHAT-777-1', 'd')
    card, _ = make_draft(client, chat, body, db_cursor, monkeypatch)
    if when == 'save':
        make_lot(db_cursor, oats, 'CHAT-777-1', 'd')
        assert record(client, chat, card).status_code == 409
    saved = record(client, chat, fresh(client, chat, card).json()['card']).json()['result']
    assert one(db_cursor, 'SELECT kosher_tier FROM lots WHERE id=%s', saved['lot_id'])['kosher_tier'] == 'extra_kosher'
