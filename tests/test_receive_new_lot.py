"""A delivery refused because of its FL lot code: a clear message and "Receive as a new lot"
(receive_new_lot.py, owner 2026-12-16). LOCAL test database only."""
import pytest

import main
import receive_new_lot
from tests.test_actor_attribution import client, actors  # noqa: F401  (fixtures)
from tests.test_receive_po_matching import on, order, prepare, receive, upload, er_txn, storage, delivery  # noqa: F401
from tests.test_several_supplier_lots import listed, several
from tests.test_trusted_browsers import migrated, people  # noqa: F401
from tests.test_write_tickets import commit, headers
from tests.test_yoshon_receiving import oats  # noqa: F401

pytestmark = [pytest.mark.db, pytest.mark.usefixtures('pre_098_contract')]
WAY = ('You can still receive this delivery as a new lot.', 'Todavía puedes recibir esta entrega como un lote nuevo.')


def one(cur, sql, *args):
    cur.execute(sql, args)
    return cur.fetchone()


def deliveries(cur, product_id):
    return one(cur, "SELECT count(*) AS n, coalesce(sum(l.quantity_lb),0) AS lb FROM transactions t JOIN transaction_lines l ON l.transaction_id=t.id WHERE t.type='receive' AND l.product_id=%s", product_id)


def other_supplier(cur):
    return one(cur, "INSERT INTO suppliers(name,active) VALUES ('Other Mills',true) RETURNING id")['id']


def names(cur, data):
    return (one(cur, 'SELECT name FROM products WHERE id=%s', data['product_id'])['name'],
            one(cur, 'SELECT name FROM suppliers WHERE id=%s', data['supplier_id'])['name'])


def set_lot(cur, lot_id, rule):
    """Give an empty lot the state that makes `rule` refuse the delivery."""
    if rule in ('a', 'b'):
        cur.execute("UPDATE lots SET supplier_lot_code='OLD-1', identity_status='identified' WHERE id=%s", (lot_id,))
    if rule == 'c':
        cur.execute("UPDATE lots SET supplier_lot_code=NULL, identity_status='unidentified' WHERE id=%s", (lot_id,))


RULES = {'a': 'LOT_IDENTITY_MISMATCH', 'b': 'LOT_IDENTITY_MISMATCH', 'c': 'LOT_IDENTITY_REQUIRES_CORRECTION', 'd': 'LOT_SUPPLIER_MISMATCH'}


def wording(rule, code, product, supplier):
    en, es = f'FL lot {code} of {product}', f'El lote FL {code} de {product}'
    return {
        'a': (f'{en} has supplier lot OLD-1. This delivery has supplier lot NEW-9. They do not match, so this delivery cannot go into that lot.',
              f'{es} tiene el lote del proveedor OLD-1. Esta entrega tiene el lote del proveedor NEW-9. No coinciden, así que esta entrega no puede entrar en ese lote.'),
        'b': (f'{en} has supplier lot OLD-1. This delivery has no supplier lot number. They do not match, so this delivery cannot go into that lot.',
              f'{es} tiene el lote del proveedor OLD-1. Esta entrega no tiene número de lote del proveedor. No coinciden, así que esta entrega no puede entrar en ese lote.'),
        'c': (f'{en} is still waiting for its supplier lot number. This delivery has supplier lot NEW-9, so it cannot go into that lot.',
              f'{es} todavía espera su número de lote del proveedor. Esta entrega tiene el lote del proveedor NEW-9, así que no puede entrar en ese lote.'),
        'd': (f'{en} belongs to the supplier Other Mills. This delivery is from {supplier}, so it cannot go into that lot.',
              f'{es} es del proveedor Other Mills. Esta entrega es de {supplier}, así que no puede entrar en ese lote.'),
    }[rule]


def make_lot(cur, data, code, rule, *, changed=True):
    """An FL lot with this code. With changed=False it accepts the delivery for now (rule d has no such state)."""
    supplier = other_supplier(cur) if rule == 'd' else data['supplier_id']
    lot = one(cur, "INSERT INTO lots(product_id,lot_code,supplier_id,entry_source) VALUES (%s,%s,%s,'received') RETURNING id",
              data['product_id'], code, supplier)['id']
    if changed:
        set_lot(cur, lot, rule)
    return lot


def check(blockers, rule, words):
    assert len(blockers) == 1, blockers
    b = blockers[0]
    assert b['code'] == RULES[rule] and b['receive_as_new_lot'] is True
    assert (b['message'], b['message_es']) == (f'{words[0]} {WAY[0]}', f'{words[1]} {WAY[1]}')


@pytest.mark.parametrize('when', ['prepare', 'save'])
@pytest.mark.parametrize('rule', list('abcd'))
def test_each_rule_says_why_and_the_delivery_is_saved_once_as_a_new_lot(client, db_cursor, on, delivery, actors, rule, when):
    """The button sends the same body without lot_code (tests/test_pilot_ticket_ui.js)."""
    key, code = actors['floor']['key'], 'SHARED-LOT-1'
    order(db_cursor, delivery, 'PO-77', qty=500)
    photo = upload(client, key)['attachment_id']
    body = {k: v for k, v in delivery.items() if k != 'supplier_lot_code'} | {
        'lot_code': code, 'po_number': 'PO 77', 'note': 'two pallets, one wet corner', 'attachment_ids': [photo]}
    body |= {'no_supplier_lot': True} if rule == 'b' else {'supplier_lot_code': 'NEW-9'}
    words = wording(rule, code, *names(db_cursor, delivery))
    start = deliveries(db_cursor, delivery['product_id'])['n']
    if when == 'prepare':
        lot = make_lot(db_cursor, delivery, code, rule)
        refused = prepare(client, body, key)
        assert refused['can_commit'] is False
        check(refused['blockers'], rule, words)
        assert commit(client, refused, key).status_code == 409
    else:       # the draft was fine; the lot changed, or was made, before Record
        lot = None if rule == 'd' else make_lot(db_cursor, delivery, code, rule, changed=False)
        draft = prepare(client, body, key)
        assert draft['can_commit'], draft['blockers']
        lot = lot or make_lot(db_cursor, delivery, code, rule)
        set_lot(db_cursor, lot, rule)
        r = commit(client, draft, key)
        assert r.status_code == 409 and r.json()['detail']['error_code'] == 'TICKET_STALE'
        check(r.json()['detail']['blockers'], rule, words)
        again = commit(client, draft, key)      # the refused draft is closed for good
        assert again.status_code == 409 and not again.json().get('receipt_number')
    assert deliveries(db_cursor, delivery['product_id'])['n'] == start
    before = dict(one(db_cursor, 'SELECT * FROM lots WHERE id=%s', lot))

    fresh = prepare(client, {k: v for k, v in body.items() if k != 'lot_code'}, key)
    assert fresh['can_commit'], fresh['blockers']
    assert deliveries(db_cursor, delivery['product_id'])['n'] == start, 'a draft records nothing'
    saved = commit(client, fresh, key)
    assert saved.status_code == 200, saved.text
    saved = saved.json()
    assert commit(client, fresh, key).json()['receipt_number'] == saved['receipt_number']      # Record twice
    assert deliveries(db_cursor, delivery['product_id'])['n'] == start + 1, 'one delivery'
    new = one(db_cursor, 'SELECT * FROM lots WHERE id=%s', saved['lot_id'])
    assert new['id'] != lot and new['lot_code'] != code
    assert new['supplier_lot_code'] == (None if rule == 'b' else 'NEW-9') or rule == 'b' and new['supplier_lot_code'] == 'N/A'
    assert new['supplier_id'] == delivery['supplier_id']
    txn = one(db_cursor, 'SELECT * FROM transactions WHERE id=%s', saved['transaction_id'])
    assert txn['notes'] == body['note'] and txn['bol_reference'] == delivery['bol_reference'] and txn['cases_received'] == delivery['cases']
    assert er_txn(db_cursor, txn['id']), 'still matched to the purchase order'
    assert [a['attachment_id'] if 'attachment_id' in a else a['id'] for a in saved['attachments']] == [photo]
    assert dict(one(db_cursor, 'SELECT * FROM lots WHERE id=%s', lot)) == before, 'the other lot is untouched'


def test_every_supplier_lot_number_stays(client, db_cursor, delivery, actors):
    key = actors['floor']['key']
    make_lot(db_cursor, delivery, 'WAITING-1', 'c')
    refused = prepare(client, several(delivery, 'A-1', 'B-2', lot_code='WAITING-1'), key)['blockers'][0]
    assert 'This delivery has supplier lots A-1, B-2, so' in refused['message'] and 'tiene los lotes del proveedor A-1, B-2, así' in refused['message_es']
    _, saved = receive(client, several(delivery, 'A-1', 'B-2'), key)
    assert listed(db_cursor, saved['lot_id']) == ['A-1', 'B-2']
    lot = one(db_cursor, 'SELECT lot_code FROM lots WHERE id=%s', saved['lot_id'])['lot_code']
    db_cursor.execute("UPDATE lots SET identity_status='identified' WHERE id=%s", (saved['lot_id'],))
    none = {k: v for k, v in delivery.items() if k != 'supplier_lot_code'} | {'no_supplier_lot': True, 'lot_code': lot}
    assert 'has supplier lots A-1, B-2. This delivery has no supplier lot number.' in prepare(client, none, key)['blockers'][0]['message']


@pytest.mark.parametrize('first,second', [('Regular', 'Yoshon'), ('Yoshon', 'Regular')])
@pytest.mark.parametrize('when', ['prepare', 'save'])
def test_the_regular_or_yoshon_choice_stays(client, db_cursor, oats, actors, first, second, when):
    key = actors['floor']['key']
    tier = {'Regular': 'regular', 'Yoshon': 'extra_kosher'}
    body = oats | {'oats_kind': second.lower(), 'lot_code': 'OATS-LOT-1'}
    if when == 'prepare':
        receive(client, body | {'oats_kind': first.lower()}, key)
        body['bol_reference'] += '-2'
        blockers = prepare(client, body, key)['blockers']
    else:
        draft = prepare(client, body, key)
        receive(client, body | {'oats_kind': first.lower(), 'bol_reference': 'OTHER-TRUCK'}, key)
        blockers = commit(client, draft, key).json()['detail']['blockers']
    assert blockers[0]['code'] == 'LOT_KOSHER_TIER_MISMATCH' and blockers[0]['receive_as_new_lot'] is True
    assert f'is {first}. This delivery is {second}, so it cannot go into that lot. {WAY[0]}' in blockers[0]['message']
    assert f'es {first}. Esta entrega es {second}, así que no puede entrar en ese lote. {WAY[1]}' in blockers[0]['message_es']
    _, saved = receive(client, {k: v for k, v in body.items() if k != 'lot_code'}, key)
    assert one(db_cursor, 'SELECT kosher_tier FROM lots WHERE id=%s', saved['lot_id'])['kosher_tier'] == tier[second]


def test_other_refusals_about_the_lot_code_get_the_same_way_forward(client, db_cursor, delivery, actors):
    key, product = actors['floor']['key'], names(db_cursor, delivery)[0]

    def refusal(code, expected):
        b = prepare(client, delivery | {'lot_code': code}, key)['blockers']
        assert [x['code'] for x in b] == [expected] and b[0]['receive_as_new_lot'] is True
        assert b[0]['message'].endswith(WAY[0]) and b[0]['message_es'].endswith(WAY[1])
        return b[0]
    for code in ('AB', 'LOT_5', '-5 TRUCK', 'X' * 51):
        b = refusal(code, 'LOT_CODE_INVALID')
        assert f'FL cannot use the lot code {code}. A lot code starts with' in b['message'] and 'has 3 to 50 characters. You can' in b['message']
        assert f'FL no puede usar el código de lote {code}. Un código' in b['message_es'] and 'de 3 a 50 caracteres. Todavía' in b['message_es']
    assert 'Write the month in English' in refusal('DIC 14 2026', 'LOT_CODE_INVALID')['message']
    survivor = make_lot(db_cursor, delivery, 'SURVIVOR-1', None)
    assert f'FL already has lot SURVIVOR-1 of {product}. The lot code SURVIVOR-1 LOT is almost the same' in refusal('survivor-1 lot', 'LOT_CODE_ALMOST_THE_SAME')['message']
    merged = make_lot(db_cursor, delivery, 'GONE-1', None)
    db_cursor.execute("UPDATE lots SET status='merged', merged_into_lot_id=%s WHERE id=%s", (survivor, merged))
    assert 'was merged into lot SURVIVOR-1 and is closed' in refusal('GONE-1', 'LOT_MERGED')['message']


def test_the_same_code_made_while_the_draft_was_open(client, db_cursor, delivery, actors):
    """Also when the FL lot code was left blank: two drafts can carry the same new code."""
    key = actors['floor']['key']
    blank = {k: v for k, v in delivery.items() if k != 'lot_code'}
    first, second = prepare(client, blank, key), prepare(client, blank | {'cases': 3}, key)
    assert first['draft']['lot_code'] == second['draft']['lot_code']
    assert commit(client, first, key).status_code == 200
    blockers = commit(client, second, key).json()['detail']['blockers']
    assert blockers[0]['code'] == 'LOT_CODE_TAKEN' and blockers[0]['receive_as_new_lot'] is True
    assert f"Another entry made FL lot {first['draft']['lot_code']} of " in blockers[0]['message']
    _, saved = receive(client, blank | {'cases': 3}, key)
    assert saved['lot_code'] != first['draft']['lot_code']


def test_the_rules_of_the_database_and_of_this_page_are_the_same(db_cursor):
    for code in ('ABC', 'AB', 'A' * 50, 'A' * 51, 'DEC 14 2026', 'DIC 14 2026', 'X SET 5', 'A_B', '26-12-16-ABAK-001', ' ABC', 'A/B#C.D', 'ABC\n'):
        db_cursor.execute("SELECT %s ~ '^[A-Z0-9][A-Z0-9 ./#-]{2,49}$' AND %s !~ '(ENE|ABR|AGO|DIC|SET) ' AS ok", (code, code))
        try:
            receive_new_lot.check_code(code)
            ok = True
        except main.HTTPException:
            ok = False
        assert ok == db_cursor.fetchone()['ok'], code


def test_other_refusals_and_found_stock_keep_their_own_words(client, db_cursor, delivery, actors):
    key = actors['floor']['key']
    db_cursor.execute('UPDATE products SET active=false WHERE id=%s', (delivery['product_id'],))
    refused = prepare(client, delivery | {'lot_code': 'ANY-LOT-1'}, key)['blockers'][0]
    assert refused['code'] == 'PRODUCT_NOT_FOUND' and 'receive_as_new_lot' not in refused
    db_cursor.execute('UPDATE products SET active=true WHERE id=%s', (delivery['product_id'],))
    make_lot(db_cursor, delivery, 'FOUND-1', None)
    found = client.post('/inventory/found/prepare', headers=headers(key), json={'product_id': delivery['product_id'], 'quantity': 5,
                        'lot_code': 'FOUND-1 LOT', 'reason_code': 'physical_count', 'occurred_at': delivery['occurred_at']})
    assert found.status_code == 200, found.text
    assert 'normalizes' in found.json()['blockers'][0]['message'] and 'receive_as_new_lot' not in found.json()['blockers'][0]


@pytest.mark.parametrize('mode', ['preview', 'commit'])
@pytest.mark.parametrize('rule', list('abcd'))
def test_the_older_route_says_the_same(client, db_cursor, delivery, rule, mode):
    product, supplier = names(db_cursor, delivery)
    make_lot(db_cursor, delivery, 'OLDER-1', rule)
    body = {'product_name': product, 'shipper_name': supplier, 'cases': 1, 'case_size_lb': 10, 'bol_reference': 'T-1', 'lot_code': 'older-1', 'mode': mode}
    body |= {'no_supplier_lot': True} if rule == 'b' else {'supplier_lot_code': 'NEW-9'}
    r = client.post('/receive', json=body, headers=headers())
    if rule == 'd' and mode == 'preview':
        assert r.status_code == 200      # as before: this route checks the supplier when saving
        return
    detail = r.json()['detail']
    assert r.status_code == 422 and detail['error_code'] == RULES[rule], r.text
    words = wording(rule, 'OLDER-1', product, supplier)
    assert (detail['message'], detail['message_es']) == (f'{words[0]} {WAY[0]}', f'{words[1]} {WAY[1]}')
    assert deliveries(db_cursor, delivery['product_id'])['n'] == 0
