"""Real FL handlers/DB, mocked OpenAI only. No remote ledger or API key required."""
import asyncio
import copy
import json
from uuid import uuid4
from pathlib import Path

import pytest
from fastapi import HTTPException

import assistant_tools
import fl_assistant
import main
from tests.named_key import KEY as NAMED_OWNER_KEY
from tests.test_actor_attribution import actors, client  # noqa: F401
from tests.test_write_tickets import payload, headers  # noqa: F401
from tests.test_write_tickets import isolated_database, seed  # noqa: F401
from tests.test_write_tickets_part2 import items, body as action_body  # noqa: F401

pytestmark = pytest.mark.db


@pytest.fixture(autouse=True)
def enabled(monkeypatch, tmp_path):
    monkeypatch.setenv('EVIDENCE_STORAGE_DIR', str(tmp_path / 'evidence'))
    monkeypatch.setenv('ASSISTANT_ENABLED', '1')


@pytest.fixture(autouse=True)
def reason_catalog(db_cursor):
    # Schema-only snapshots deliberately contain no seeds. Use A3a's migration.
    sql = (Path(__file__).resolve().parents[1] / 'migrations/061_exceptions_tables.sql').read_text()
    seed = sql[sql.index('INSERT INTO correction_reasons'):]
    db_cursor.execute(seed[:seed.index('ON CONFLICT (code) DO NOTHING;') + len('ON CONFLICT (code) DO NOTHING;')])


@pytest.fixture
def chat(client, actors):
    h = headers(actors['floor']['key'])
    r = client.post('/assistant/session', headers=h)
    assert r.status_code == 200, r.text
    return r.json()['session_id'], h


def model(monkeypatch, *calls):
    queue = list(calls)
    requests = []

    async def fake(path, *, body=None, file=None):
        assert path == 'responses'
        assert body['tool_choice'] == 'required'
        assert body['parallel_tool_calls'] is False
        assert body['store'] is False
        assert 'Current FL plant time (America/New_York):' in body['instructions']
        assert all(t['type'] == 'function' and t['strict'] for t in body['tools'])
        assert not any('commit' in t['name'] or 'chat' in t['name'] for t in body['tools'])
        requests.append(copy.deepcopy(body))
        call = queue.pop(0)
        if isinstance(call, Exception):
            raise call
        if isinstance(call, dict):
            return call
        name, args = call
        return {'status': 'completed', 'output': [
            {'type': 'message', 'content': [{'type': 'output_text', 'text': 'RECORDED! MK-261008-999'}]},
            {'type': 'function_call', 'call_id': 'call_' + uuid4().hex, 'name': name, 'arguments': json.dumps(args)}]}

    monkeypatch.setattr(fl_assistant, 'openai', fake)
    return requests


def turn(client, chat, text='test', **extra):
    sid, h = chat
    return client.post('/assistant/turn', headers=h, json={
        'session_id': sid, 'turn_id': str(uuid4()), 'text': text, **extra})


def resolve_product(cur, pid):
    cur.execute('SELECT name FROM products WHERE id=%s', (pid,))
    return ('resolve', {'kind': 'product', 'query': cur.fetchone()['name']})


def make_draft(client, chat, payload, db_cursor, monkeypatch):
    calls = [resolve_product(db_cursor, payload['product_id'])]
    db_cursor.execute('SELECT name FROM suppliers WHERE id=%s', (payload['supplier_id'],))
    calls += [('resolve', {'kind': 'supplier', 'query': db_cursor.fetchone()['name']}), ('prepare_receive', payload)]
    reqs = model(monkeypatch, *calls)
    r = turn(client, chat, 'receive test stock')
    assert r.status_code == 200, r.text
    card = r.json()['cards'][0]
    assert card['kind'] == 'draft', card
    return card, reqs


def record(client, chat, card, **extra):
    return client.post('/assistant/record', headers=chat[1], json={'draft_id': card['id'], **extra})



def message_cards(kind='misunderstood', language='en'):
    messages = {
        'misunderstood': {
            'en': 'I did not understand that. Give the item and what you need to do.',
            'es': 'No entendí eso. Escriba el artículo y lo que necesita hacer.',
        },
        'unsupported_request': {
            'en': 'I can only record or look up Factory Ledger items.',
            'es': 'Solo puedo registrar o consultar elementos de Factory Ledger.',
        },
    }
    return [{'kind': kind, 'language': language, 'message': messages[kind][language]}]

def test_forced_tools_real_prepare_exact_record_replay_and_resume(client, chat, payload, db_cursor, monkeypatch):
    card, reqs = make_draft(client, chat, payload, db_cursor, monkeypatch)
    assert 'ticket' not in card['prepared'] and 'payload_hash' not in card['prepared']
    assert 'RECORDED!' not in json.dumps(card)
    assert 'wt_' not in json.dumps(reqs)
    db_cursor.execute('SELECT * FROM assistant_drafts WHERE id=%s', (card['id'],))
    draft = db_cursor.fetchone()
    db_cursor.execute('SELECT * FROM write_tickets WHERE ticket_hash=%s', (main.write_tickets.token_hash(draft['ticket']),))
    ticket = db_cursor.fetchone()
    assert ticket['client_source'] == 'fl_assistant'
    assert ticket['status'] == 'prepared'
    assert ticket['expires_at'] - ticket['prepared_at'] == __import__('datetime').timedelta(minutes=10)
    first = record(client, chat, card)
    assert first.status_code == 200, first.text
    assert first.json()['kind'] == 'receipt'
    result = first.json()['result']
    again = record(client, chat, card)
    assert again.json()['result'] == result | {'replayed': True}
    db_cursor.execute('SELECT count(*) AS n FROM transactions WHERE ticket_id=%s', (ticket['id'],))
    assert db_cursor.fetchone()['n'] == 1
    resume = client.post('/assistant/resume', headers=chat[1], json={'session_id': chat[0]})
    assert resume.json()['drafts'][0]['result'] == again.json()['result']
    assert 'wt_' not in resume.text and 'payload_hash' not in resume.text


@pytest.mark.parametrize('action', ['make', 'pack', 'adjust', 'found'])
def test_each_action_uses_real_fl_prepare_and_commit(client, chat, items, db_cursor, monkeypatch, action):
    payload = action_body(action, items)
    payload.pop('reason', None)
    if action == 'adjust':
        payload['reason_code'] = 'physical_count'
    calls = []
    for field in ('product_id', 'source_product_id', 'target_product_id'):
        if field in payload:
            calls.append(resolve_product(db_cursor, payload[field]))
    if 'lot_id' in payload:
        calls.append(('resolve', {'kind': 'lot', 'query': items['ingredient']['lot_code']}))
    calls.append(('prepare_' + action, payload))
    model(monkeypatch, *calls)
    r = turn(client, chat, action)
    assert r.status_code == 200, r.text
    card = r.json()['cards'][0]
    if action == 'pack':
        assert card['kind'] == 'choices' and card['packing_lots'] is True
        assert any(lot['id'] == items['batch']['lot_id'] for lot in card['result']['candidates'])
        model(monkeypatch, ('prepare_pack', payload))
        card = turn(client, chat, text='', choice_id=card['id'], selected_id=items['batch']['lot_id']).json()['cards'][0]
    assert card['kind'] == 'draft', card
    confirmations = []
    if action in ('make', 'pack'):
        assert not card['prepared']['can_commit']
        assert {b['code'] for b in card['prepared']['blockers']} == {'LOT_NOT_CONFIRMED'}
        denied = record(client, chat, card)
        assert denied.status_code == 422
        assert denied.json()['result']['detail']['error_code'] == 'LOT_NOT_CONFIRMED'
        assert client.post('/assistant/resume', headers=chat[1], json={'session_id': chat[0]}).json()['drafts'][0]['record_started_at'] is None
        confirmations = [{'lot_id': i['lot_id'], 'method': 'full_code', 'value': i['lot_code']}
                         for i in card['prepared']['draft']['input_plan']]
    else:
        assert card['prepared']['can_commit']
    committed = record(client, chat, card, lot_confirmations=confirmations)
    assert committed.status_code == 200, committed.text
    assert committed.json()['result']['receipt_number'].startswith({'make': 'MK-', 'pack': 'PK-', 'adjust': 'ADJ-', 'found': 'FND-'}[action])


def test_sku_confirmation_is_human_evidence_and_prepares_a_new_ticket(client, chat, items, db_cursor, monkeypatch):
    monkeypatch.setattr(main, 'get_sibling_skus', lambda *args: [{'name': 'Other finished SKU'}])
    payload = action_body('make', items)
    model(monkeypatch, resolve_product(db_cursor, payload['product_id']), ('prepare_make', payload))
    result = turn(client, chat)
    card = result.json()['cards'][0]
    assert card['prepared']['blockers'][0]['code'] == 'SKU_CONFIRMATION_REQUIRED'
    assert not card['prepared']['can_commit']
    confirmed = client.post('/assistant/confirm-sku', headers=chat[1], json={'draft_id': card['id']})
    assert confirmed.status_code == 200, confirmed.text
    new = confirmed.json()['card']
    assert new['id'] != card['id']
    assert {b['code'] for b in new['prepared']['blockers']} == {'LOT_NOT_CONFIRMED'}
    confirmations = [{'lot_id': i['lot_id'], 'method': 'full_code', 'value': i['lot_code']}
                     for i in new['prepared']['draft']['input_plan']]
    assert record(client, chat, new, lot_confirmations=confirmations).status_code == 200
    assert record(client, chat, card).status_code == 409
    db_cursor.execute('SELECT payload FROM write_tickets WHERE id=%s', (new['prepared']['ticket_id'],))
    assert db_cursor.fetchone()['payload']['confirmed_sku'] is True


def test_lost_response_retries_same_ticket(client, chat, payload, db_cursor, monkeypatch):
    card, _ = make_draft(client, chat, payload, db_cursor, monkeypatch)
    real = fl_assistant.relay

    async def lost(app, request, method, path, **kwargs):
        result = await real(app, request, method, path, **kwargs)
        if path.startswith('/tickets/'):
            raise HTTPException(502, 'response lost')
        return result

    monkeypatch.setattr(fl_assistant, 'relay', lost)
    r = record(client, chat, card)
    assert r.status_code == 502
    monkeypatch.setattr(fl_assistant, 'relay', real)
    r = record(client, chat, card)
    assert r.status_code == 200, r.text
    assert r.json()['kind'] == 'receipt'
    # Fixture wraps all route transactions in one rollback scope; durable race
    # acceptance uses independent DB connections (see live staging smoke).


@pytest.mark.parametrize('status,result', [(403, {'detail': {'error_code': 'ROLE_NOT_ALLOWED', 'action': 'make', 'role': 'office'}}),
    (422, {'detail': {'error_code': 'LOT_NOT_CONFIRMED'}}), (500, {'detail': 'database failed'}), (200, {'success': True})])
def test_no_receipt_on_denial_failure_or_missing_receipt(client, chat, payload, db_cursor, monkeypatch, status, result):
    card, _ = make_draft(client, chat, payload, db_cursor, monkeypatch)
    async def response(*args, **kwargs):
        return status, result
    monkeypatch.setattr(fl_assistant, 'relay', response)
    r = record(client, chat, card)
    assert r.status_code >= 400
    assert r.json()['kind'] == 'not_recorded' and r.json()['result'] == result
    db_cursor.execute('SELECT status,record_started_at FROM assistant_drafts WHERE id=%s', (card['id'],))
    row = db_cursor.fetchone()
    assert row['status'] == 'pending'
    definitive = 400 <= status < 500
    assert (row['record_started_at'] is None) == definitive
    cancelled = client.post('/assistant/cancel', headers=chat[1], json={'draft_id': card['id']})
    assert cancelled.status_code == (200 if definitive else 409)


def test_cross_actor_and_tampering_rejected(client, chat, actors, payload, db_cursor, monkeypatch):
    card, _ = make_draft(client, chat, payload, db_cursor, monkeypatch)
    other = (chat[0], headers(actors['office']['key']))
    assert record(client, other, card).status_code == 404
    assert record(client, chat, card, payload_hash='forged').status_code == 422
    assert record(client, chat, card, ticket='forged').status_code == 422
    assert client.post('/assistant/resume', headers=other[1], json={'session_id': chat[0]}).status_code == 404


def test_cancel_is_durable_and_prevents_record(client, chat, payload, db_cursor, monkeypatch):
    card, _ = make_draft(client, chat, payload, db_cursor, monkeypatch)
    r = client.post('/assistant/cancel', headers=chat[1], json={'draft_id': card['id']})
    assert r.status_code == 200
    assert record(client, chat, card).status_code == 409


def test_turn_replay_does_not_prepare_twice(client, chat, payload, db_cursor, monkeypatch):
    calls = [resolve_product(db_cursor, payload['product_id'])]
    db_cursor.execute('SELECT name FROM suppliers WHERE id=%s', (payload['supplier_id'],))
    calls.append(('resolve', {'kind': 'supplier', 'query': db_cursor.fetchone()['name']}))
    calls.append(('prepare_receive', payload))
    requests = model(monkeypatch, *calls)
    tid = str(uuid4())
    first = turn(client, chat, turn_id=tid)
    assert first.status_code == 200, first.text
    assert turn(client, chat, turn_id=tid).json() == first.json()
    assert first.json()['cards'][0]['kind'] == 'draft'
    assert len(requests) == 3
    assert turn(client, chat, 'changed', turn_id=tid).status_code == 409


def test_unmatched_words_logged_no_alias_learning(client, chat, monkeypatch, db_cursor):
    model(monkeypatch, ('resolve', {'kind': 'product', 'query': 'zzzxxyunmatched'}))
    r = turn(client, chat)
    card = r.json()['cards'][0]
    assert card['kind'] == 'clarify' and card['query'] == 'zzzxxyunmatched'
    assert card['language'] == 'en' and 'zzzxxyunmatched' in card['message']
    assert all(c.get('kind') != 'choices' or c['result'].get('candidates') for c in r.json()['cards'])
    db_cursor.execute('SELECT query FROM assistant_unmatched_words WHERE session_id=%s', (chat[0],))
    assert db_cursor.fetchone()['query'] == 'zzzxxyunmatched'


def test_ambiguous_candidates_require_real_selection(client, chat, monkeypatch, db_cursor):
    token = 'F1AMB' + uuid4().hex[:8]
    for suffix in ('one', 'two'):
        db_cursor.execute("INSERT INTO products(name,type,uom) VALUES (%s,'ingredient','lb')", (token + ' ' + suffix,))
    calls = model(monkeypatch, ('resolve', {'kind': 'product', 'query': token}))
    r = turn(client, chat)
    card = r.json()['cards'][0]
    assert card['result']['outcome'] == 'ambiguous'
    assert len(calls) == 1
    bad = turn(client, chat, choice_id=card['id'], selected_id=999999999)
    assert bad.status_code == 422
    selection = card['result']['candidates'][0]['id']
    model(monkeypatch, ('prepare_found', {'product_id': selection, 'quantity': 1, 'reason_code': 'physical_count'}))
    r = turn(client, chat, choice_id=card['id'], selected_id=selection)
    assert r.json()['cards'][0]['kind'] == 'draft'


def test_model_cannot_escape_or_commit(client, chat, monkeypatch):
    for response in [ {'status': 'completed', 'output': [{'type': 'message', 'content': 'recorded'}]},
                     {'status': 'completed', 'output': [{'type': 'function_call', 'name': 'commit', 'arguments': '{}'}]},
                     {'status': 'incomplete', 'output': []}]:
        model(monkeypatch, response)
        r = turn(client, chat)
        assert r.status_code == 502
        assert 'receipt_number' not in r.text


def test_model_ids_need_resolution(client, chat, monkeypatch, payload):
    calls = [('prepare_receive', payload)] * 2
    requests = model(monkeypatch, *calls)
    r = turn(client, chat)
    assert r.status_code == 200
    assert r.json()['cards'] == message_cards()
    assert len(requests) == 2


def test_malformed_prepare_retries_once_then_hides_validation(client, chat, monkeypatch):
    requests = model(monkeypatch, ('prepare_receive', {}), ('prepare_receive', {}))
    r = turn(client, chat)
    assert r.status_code == 200, r.text
    assert r.json()['cards'] == message_cards()
    assert len(requests) == 2
    assert 'Field required' not in r.text


@pytest.mark.parametrize('action', ['adjust', 'found'])
def test_missing_correction_reason_keeps_picker_without_retry(client, chat, items, db_cursor, monkeypatch, action):
    args = action_body(action, items)
    args.pop('reason', None)
    args['reason_code'] = None
    resolve = (('resolve', {'kind': 'lot', 'query': items['ingredient']['lot_code']}) if action == 'adjust'
               else resolve_product(db_cursor, args['product_id']))
    requests = model(monkeypatch, resolve, ('prepare_' + action, args), ('prepare_' + action, args))
    response = turn(client, chat, 'found 2 lb' if action == 'found' else 'adjust this lot down by 2 lb')
    assert response.status_code == 200, response.text
    card = response.json()['cards'][0]
    assert card['kind'] == 'refusal'
    assert card['status'] == 422
    assert [(error['type'], error['loc']) for error in card['result']['detail']] == [
        ('missing', ['body', 'reason_code'])]
    expected_reasons = client.get('/correction-reasons', headers=chat[1]).json()['reasons']
    assert card['reasons'] == expected_reasons
    assert len(requests) == 2
    db_cursor.execute('SELECT count(*) AS n FROM assistant_drafts WHERE session_id=%s', (chat[0],))
    assert db_cursor.fetchone()['n'] == 0


@pytest.mark.parametrize('earlier_format_retry', [False, True])
def test_missing_receive_facts_are_neutral_even_after_resolve_format_retry(
        client, chat, payload, db_cursor, monkeypatch, earlier_format_retry):
    product_resolve = resolve_product(db_cursor, payload['product_id'])
    db_cursor.execute('SELECT name FROM suppliers WHERE id=%s', (payload['supplier_id'],))
    supplier_resolve = ('resolve', {'kind': 'supplier', 'query': db_cursor.fetchone()['name']})
    args = {**payload, 'cases': None, 'case_size_lb': None, 'bol_reference': None}
    calls = []
    if earlier_format_retry:
        calls.append(('resolve', {**product_resolve[1], 'quantity': '10 lb'}))
    calls += [product_resolve, supplier_resolve, ('prepare_receive', args)]
    requests = model(monkeypatch, *calls, ('prepare_receive', args))
    response = turn(client, chat, 'We received 10 lb of this product from this supplier, supplier lot SMOKE-124-REVIEW.')
    assert response.status_code == 200, response.text
    expected_facts = {k: v for k, v in args.items() if v is not None and k != 'lot_code'}
    expected_facts['supplier_lot_code'] = 'SMOKE-124-REVIEW'
    expected = [{'kind': 'missing_facts', 'fields': ['cases', 'case_size_lb', 'bol_reference'],
                 'known_facts': {'quantity_lb': 10.0, **expected_facts},
                 'language': 'en', 'message': 'Please add the missing details.',
                 'missing_details': [{'field': 'cases', 'label': 'number of cases'},
                                     {'field': 'case_size_lb', 'label': 'case size (lb)'},
                                     {'field': 'bol_reference', 'label': 'BOL number'}],
                 'summary': 'I kept the quantity: 10 lb. Please add the missing details.'}]
    assert response.json()['cards'] == expected
    assert len(requests) == len(calls)
    if earlier_format_retry:
        error = json.loads(requests[1]['input'][-1]['output'])
        assert any(item['type'] != 'missing' and item['loc'] == ['body', 'quantity'] for item in error['detail'])
    assert all(word not in response.text for word in ['Field required', 'VALIDATION_ERROR', 'not_recorded'])
    resumed = client.post('/assistant/resume', headers=chat[1], json={'session_id': chat[0]})
    assert resumed.json()['turns'][-1]['cards'] == expected
    db_cursor.execute('SELECT count(*) AS n FROM assistant_drafts WHERE session_id=%s', (chat[0],))
    assert db_cursor.fetchone()['n'] == 0


@pytest.mark.parametrize('cases', ['omitted', 'ten cases'])
def test_prepare_missing_facts_does_not_hide_model_argument_errors(client, chat, payload, db_cursor, monkeypatch, cases):
    args = {**payload, 'case_size_lb': None, 'bol_reference': None}
    if cases == 'omitted':
        args.pop('cases')
    else:
        args['cases'] = cases
    requests = model(monkeypatch, resolve_product(db_cursor, payload['product_id']),
                     ('prepare_receive', {**args, 'supplier_id': None}),
                     ('prepare_receive', {**args, 'supplier_id': None}))
    response = turn(client, chat)
    assert response.status_code == 200, response.text
    assert response.json()['cards'] == message_cards()
    assert len(requests) == 3


@pytest.mark.parametrize('text,language', [
    ("Smoke test only. Please reply 'Staging chat OK' and calculate 7 + 5. Do not create, save, update, or record anything", 'en'),
    ('Solo una prueba. Calcula 7 + 5. No crees, guardes, actualices ni registres nada.', 'es'),
])
def test_out_of_scope_has_fixed_neutral_outcome_and_no_fl_write(client, chat, monkeypatch, db_cursor, text, language):
    requests = model(monkeypatch, ('unsupported_request', {}))
    original = fl_assistant.relay
    paths = []

    async def observe(app, request, method, path, **kwargs):
        paths.append((method, path))
        return await original(app, request, method, path, **kwargs)

    monkeypatch.setattr(fl_assistant, 'relay', observe)
    response = turn(client, chat, text)
    assert response.status_code == 200, response.text
    assert response.json()['cards'] == message_cards('unsupported_request', language)
    assert paths == [], 'The fixed reason catalog is cached without internal HTTP relays'
    assert len(requests) == 1
    assert 'RECORDED!' not in response.text
    db_cursor.execute('SELECT count(*) AS n FROM assistant_drafts WHERE session_id=%s', (chat[0],))
    assert db_cursor.fetchone()['n'] == 0


@pytest.mark.parametrize('call', [
    ('resolve', {'kind': None, 'query': None, 'context': None, 'quantity': None, 'limit': None, 'offset': None}),
    ('inventory_lookup', {}), ('receipt_lookup', {'receipt_number': 42}),
])
def test_malformed_lookup_retries_once_then_plain_message_and_resume(client, chat, monkeypatch, call):
    requests = model(monkeypatch, call, call)
    response = turn(client, chat, 'look up inventory')
    assert response.status_code == 200, response.text
    assert response.json()['cards'] == message_cards()
    assert len(requests) == 2
    error = requests[1]['input'][-1]
    assert error['type'] == 'function_call_output'
    assert 'detail' in json.loads(error['output'])
    assert all(s not in response.text for s in ['Field required', 'VALIDATION_ERROR', 'not_recorded'])
    resumed = client.post('/assistant/resume', headers=chat[1], json={'session_id': chat[0]})
    assert resumed.json()['turns'][-1]['cards'] == message_cards()


def test_validation_retry_can_recover_real_lookup(client, chat, monkeypatch):
    requests = model(monkeypatch, ('inventory_lookup', {}), ('inventory_lookup', {'q': 'NO-SUCH-F1-PRODUCT'}))
    response = turn(client, chat, 'look up NO-SUCH-F1-PRODUCT')
    assert response.status_code == 200, response.text
    card = response.json()['cards'][0]
    assert card['kind'] in ('clarify', 'choices')
    assert 'NO-SUCH-F1-PRODUCT' in card['message']
    if card['kind'] == 'choices':
        assert card['result']['candidates']
    assert len(requests) == 2


def test_invalid_json_gets_one_repair_attempt(client, chat, monkeypatch):
    malformed = {'status': 'completed', 'output': [
        {'type': 'function_call', 'call_id': 'bad_json', 'name': 'inventory_lookup', 'arguments': '{'}]}
    requests = model(monkeypatch, malformed, ('inventory_lookup', {}))
    response = turn(client, chat)
    assert response.status_code == 200, response.text
    assert response.json()['cards'] == message_cards()
    assert len(requests) == 2


@pytest.mark.parametrize('repair', [
    HTTPException(502, 'Provider unavailable'),
    {'status': 'completed', 'output': [{'type': 'message', 'content': 'invented answer'}]},
    {'status': 'completed', 'output': [{'type': 'function_call', 'name': 'commit', 'arguments': '{}'}]},
])
def test_failed_repair_always_returns_plain_rephrase(client, chat, monkeypatch, repair):
    requests = model(monkeypatch, ('inventory_lookup', {}), repair)
    response = turn(client, chat)
    assert response.status_code == 200, response.text
    assert response.json()['cards'] == message_cards()
    assert len(requests) == 2


@pytest.mark.parametrize('status', [403, 404, 422, 500])
def test_lookup_business_failure_keeps_plain_reason_without_model_retry(client, chat, db_cursor, monkeypatch, status):
    name = 'F1 read failure ' + uuid4().hex[:10]
    db_cursor.execute("INSERT INTO products(name,type,uom) VALUES (%s,'ingredient','lb')", (name,))
    requests = model(monkeypatch, ('inventory_lookup', {'q': name}))
    original = fl_assistant.relay

    async def refuse(app, request, method, path, **kwargs):
        if path == '/inventory/lookup':
            return status, {'detail': {'error_code': 'BUSINESS_REFUSAL', 'message': 'FL refused'}}
        return await original(app, request, method, path, **kwargs)

    monkeypatch.setattr(fl_assistant, 'relay', refuse)
    response = turn(client, chat)
    assert response.status_code == 200, response.text
    assert response.json()['cards'] == [{
        'kind': 'lookup_failed', 'status': status,
        'result': {'detail': {'error_code': 'BUSINESS_REFUSAL', 'message': 'FL refused'}},
        'language': 'en', 'error_code': 'BUSINESS_REFUSAL',
        'message': ('Factory Ledger is temporarily unavailable — try again in a minute.' if status >= 500 else
                    'FL refused'),
    }]
    assert len(requests) == 1


def test_today_has_separate_actor_team_counts_and_model_prose_hidden(client, chat, actors, monkeypatch):
    requests = model(monkeypatch, ('today_entries', {}))
    r = turn(client, chat, 'what did I enter today?')
    assert r.status_code == 200, r.text
    card = r.json()['cards'][0]
    expected = client.get('/receipts', headers=chat[1], params={'summary': 'true'}).json()
    assert card['kind'] == 'read'
    assert [r['receipt_number'] for r in card['result']['receipts']] == [r['receipt_number'] for r in expected['receipts'][:20]]
    assert card['result']['view_all'] is True
    assert card['result']['team_count'] == len(expected['receipts'])
    assert card['result']['own_count'] == sum(row['actor']['id'] == actors['floor']['id'] for row in expected['receipts'])
    assert not requests, 'Day review must work without model availability'
    assert 'RECORDED!' not in r.text


def test_a5_evidence_relay_preserves_hash_and_values(client, chat, payload, db_cursor, monkeypatch):
    card, _ = make_draft(client, chat, payload, db_cursor, monkeypatch)
    evidence = [{'lot_id': 17, 'method': 'last4', 'value': '1234'}]
    observed = []
    async def capture(app, request, method, path, *, body=None, **kwargs):
        observed.append((path, body))
        return 422, {'detail': {'error_code': 'LOT_NOT_CONFIRMED'}}
    monkeypatch.setattr(fl_assistant, 'relay', capture)
    record(client, chat, card, lot_confirmations=evidence)
    db_cursor.execute('SELECT ticket,payload_hash FROM assistant_drafts WHERE id=%s', (card['id'],))
    row = db_cursor.fetchone()
    assert observed == [('/tickets/' + row['ticket'] + '/commit', {
        'payload_hash': row['payload_hash'], 'acknowledged_warnings': [], 'lot_confirmations': evidence})]


def test_photo_private_durable_and_never_model_input(client, chat, actors, monkeypatch, db_cursor):
    data = b'\x89PNG\r\n\x1a\nattachment-only-test'
    r = client.post('/assistant/attachment', params={'session_id': chat[0]}, headers=chat[1], data={'kind': 'other'}, files={'file': ('photo.png', data, 'image/png')})
    assert r.status_code == 200, r.text
    aid = r.json()['id']
    assert isinstance(aid, int) and aid > 0
    db_cursor.execute('SELECT kind,uploaded_by_actor_id,bytes FROM attachments WHERE id=%s', (aid,))
    assert dict(db_cursor.fetchone()) == {'kind': 'other', 'uploaded_by_actor_id': actors['floor']['id'], 'bytes': len(data)}
    db_cursor.execute('SELECT attachment_id,actor_id FROM assistant_attachment_links WHERE session_id=%s', (chat[0],))
    assert dict(db_cursor.fetchone()) == {'attachment_id': aid, 'actor_id': actors['floor']['id']}
    read = client.post('/assistant/attachment/read', headers=chat[1], json={'attachment_id': aid})
    assert read.content == data
    assert read.headers['cache-control'] == 'private, no-store'
    assert client.post('/assistant/attachment/read', headers=headers(actors['office']['key']), json={'attachment_id': aid}).status_code == 404
    requests = model(monkeypatch, ('today_entries', {}))
    r = turn(client, chat, 'today', attachment_ids=[aid])
    assert r.status_code == 200
    assert 'attachment-only-test' not in json.dumps(requests)
    assert 'input_image' not in json.dumps(requests)
    assert turn(client, chat, attachment_ids=[9223372036854775807]).status_code == 404


@pytest.mark.parametrize('name,data,mime', [('x.svg', b'<svg/>', 'image/svg+xml'), ('x.jpg', b'bad', 'image/jpeg'),
    ('large.png', b'\x89PNG\r\n\x1a\n' + b'x' * fl_assistant.MAX_PHOTO, 'image/png')])
def test_bad_photos_refused(client, chat, name, data, mime):
    r = client.post('/assistant/attachment', params={'session_id': chat[0]}, headers=chat[1], data={'kind': 'other'}, files={'file': (name, data, mime)})
    assert r.status_code == 422


def test_dictation_returns_editable_unsent_text(client, chat, monkeypatch):
    async def fake(path, *, file):
        assert path == 'audio/transcriptions' and file[0] == 'dictation.webm'
        return {'text': 'Recibí dos cajas'}
    monkeypatch.setattr(fl_assistant, 'openai', fake)
    r = client.post('/assistant/transcribe', headers=chat[1], files={'file': ('audio.webm', b'fake audio', 'audio/webm')})
    assert r.json() == {'text': 'Recibí dos cajas', 'editable': True, 'sent': False, 'success': True}


@pytest.mark.usefixtures("legacy_shared_key_compat")
def test_identity_and_disabled_service(client, actors, monkeypatch):
    for key in (main.API_KEY, main.DASHBOARD_API_KEY, 'invalid'):
        assert client.post('/assistant/session', headers=headers(key)).status_code == 403
    monkeypatch.delenv('ASSISTANT_ENABLED')
    assert client.post('/assistant/session', headers=headers(actors['floor']['key'])).status_code == 503


def test_openai_failure_never_leaks_secret(monkeypatch):
    monkeypatch.setenv('OPENAI_API_KEY', 'should-never-appear')
    async def broken(*args, **kwargs):
        raise __import__('httpx').ConnectError('should-never-appear')
    monkeypatch.setattr(__import__('httpx').AsyncClient, 'post', broken)
    with pytest.raises(HTTPException) as exc:
        asyncio.run(fl_assistant.openai('responses', body={}))
    assert 'should-never-appear' not in str(exc.value.detail)


def test_committed_races_lost_reply_and_cancel_safety(isolated_database, monkeypatch):
    """Independent committed DB connections, unlike the rollback fixtures above."""
    from contextlib import contextmanager
    from concurrent.futures import ThreadPoolExecutor
    from threading import Barrier
    from hashlib import sha256
    import psycopg2
    from psycopg2.extras import RealDictCursor, Json
    from fastapi.testclient import TestClient
    root = Path(__file__).resolve().parents[1]
    raw_key = 'f1-race-' + uuid4().hex
    with psycopg2.connect(isolated_database) as conn, conn.cursor(cursor_factory=RealDictCursor) as cur:
        cur.execute((root / 'migrations/068_fl_assistant.sql').read_text())
        cur.execute("INSERT INTO actors(name,role,key_hash,active) VALUES ('F1 race','floor',%s,true) RETURNING id", (sha256(raw_key.encode()).hexdigest(),))
        aid = cur.fetchone()['id']
        payload = seed(cur)
        # This retry/cancel test deliberately reuses one receiving lot.
        cur.execute("UPDATE products SET type='batch' WHERE id=%s",(payload['product_id'],))
        sid = str(uuid4())
        cur.execute('INSERT INTO assistant_sessions(id,actor_id) VALUES (%s,%s)', (sid, aid))
    @contextmanager
    def connection():
        with psycopg2.connect(isolated_database) as conn:
            yield conn
    monkeypatch.setattr(main, 'get_db_connection', connection)
    main._reset_actor_cache()
    try:
        with TestClient(main.app) as http:
            def draft():
                prepared = http.post('/receive/prepare', headers=headers(raw_key), json=payload).json()
                did = str(uuid4())
                with connection() as conn, conn.cursor() as cur:
                    cur.execute('INSERT INTO assistant_drafts(id,session_id,actor_id,ticket,payload_hash,card) VALUES (%s,%s,%s,%s,%s,%s)',
                                (did, sid, aid, prepared['ticket'], prepared['payload_hash'], Json({'kind': 'draft'})))
                return {'id': did}, prepared
            chat = (sid, headers(raw_key))
            card, prepared = draft()
            real = fl_assistant.relay
            gate = Barrier(2)
            async def simultaneous(*args, **kwargs):
                # Barrier in a worker avoids blocking either request's event loop.
                await asyncio.to_thread(gate.wait, 10)
                return await real(*args, **kwargs)
            monkeypatch.setattr(fl_assistant, 'relay', simultaneous)
            with ThreadPoolExecutor(max_workers=2) as pool:
                futures = [pool.submit(record, http, chat, card) for _ in range(2)]
                responses = [f.result(timeout=30) for f in futures]
            assert all(r.status_code == 200 for r in responses), [r.text for r in responses]
            assert responses[0].json()['result']['receipt_number'] == responses[1].json()['result']['receipt_number']
            with connection() as conn, conn.cursor() as cur:
                cur.execute('SELECT count(*) FROM transactions WHERE ticket_id=%s', (prepared['ticket_id'],))
                assert cur.fetchone()[0] == 1
            monkeypatch.setattr(fl_assistant, 'relay', real)
            payload['bol_reference'] += '-LOST'
            card, prepared = draft()
            async def lost(*args, **kwargs):
                await real(*args, **kwargs)
                raise HTTPException(502, 'lost response after real commit')
            monkeypatch.setattr(fl_assistant, 'relay', lost)
            assert record(http, chat, card, acknowledged_warnings=['POSSIBLE_DUPLICATE']).status_code == 502
            cancelled = http.post('/assistant/cancel', headers=chat[1], json={'draft_id': card['id']})
            assert cancelled.status_code == 409
            assert cancelled.json()['detail']['error_code'] == 'RECORD_OUTCOME_PENDING'
            monkeypatch.setattr(fl_assistant, 'relay', real)
            replay = record(http, chat, card)
            assert replay.status_code == 200 and replay.json()['result']['replayed'] is True, replay.text
    finally:
        main._reset_actor_cache()


@pytest.mark.parametrize('flag', [None, '', '0', 'true', '01', '1'])
def test_page_hidden_unless_explicitly_enabled(client, monkeypatch, flag):
    if flag is None:
        monkeypatch.delenv('ASSISTANT_ENABLED', raising=False)
    else:
        monkeypatch.setenv('ASSISTANT_ENABLED', flag)
    response = client.get('/dash/fl-assistant')
    assert response.status_code == (200 if flag == '1' else 404)
    if flag != '1':
        assert '<html' not in response.text.lower() and 'actor-key' not in response.text
    else:
        assert response.headers['cache-control'] == 'no-store'


@pytest.mark.parametrize('status', [400, 401, 403, 429, 500, 503])
def test_openai_http_failure_logs_only_status(monkeypatch, caplog, status):
    import httpx
    monkeypatch.setenv('OPENAI_API_KEY', 'private-test-credential')
    async def rejected(*args, **kwargs):
        return httpx.Response(status, text='private-test-response')
    monkeypatch.setattr(httpx.AsyncClient, 'post', rejected)
    with caplog.at_level('WARNING', logger='fl_assistant'), pytest.raises(HTTPException) as exc:
        asyncio.run(fl_assistant.openai('responses', body={}))
    assert exc.value.status_code == 502
    assert [r.getMessage() for r in caplog.records if r.name == 'fl_assistant'] == [f'OpenAI request failed: status={status}']
    assert 'private-test-' not in caplog.text + str(exc.value.detail)


def test_correction_catalog_is_readable_with_master_and_actor_keys_when_disabled(client, actors, monkeypatch):
    monkeypatch.delenv('ASSISTANT_ENABLED')
    for key in [NAMED_OWNER_KEY, *(actors[role]['key'] for role in ('owner', 'floor', 'office'))]:
        response = client.get('/correction-reasons', headers=headers(key))
        assert response.status_code == 200 and len(response.json()['reasons']) == 8
    assert client.get('/correction-reasons', headers=headers(main.DASHBOARD_API_KEY)).status_code == 403


def test_expired_record_can_be_cancelled(client, chat, payload, db_cursor, monkeypatch):
    card, _ = make_draft(client, chat, payload, db_cursor, monkeypatch)
    db_cursor.execute("UPDATE write_tickets SET expires_at=clock_timestamp()-interval '1 second' WHERE id=%s", (card['prepared']['ticket_id'],))
    response = record(client, chat, card)
    assert response.status_code == 409
    assert response.json()['result']['detail']['error_code'] == 'TICKET_EXPIRED'
    assert client.post('/assistant/cancel', headers=chat[1], json={'draft_id': card['id']}).status_code == 200


def test_role_denied_record_can_be_cancelled(client, chat, actors, items, db_cursor, monkeypatch):
    payload = action_body('found', items)
    model(monkeypatch, resolve_product(db_cursor, payload['product_id']), ('prepare_found', payload))
    card = turn(client, chat).json()['cards'][0]
    db_cursor.execute("UPDATE actors SET role='office' WHERE id=%s", (actors['floor']['id'],))
    response = record(client, chat, card)
    assert response.status_code == 403
    assert response.json()['result']['detail']['error_code'] == 'ROLE_NOT_ALLOWED'
    assert client.post('/assistant/cancel', headers=chat[1], json={'draft_id': card['id']}).status_code == 200


@pytest.mark.parametrize('uncertainty', ['prior', 'concurrent'])
def test_rejection_preserves_other_uncertain_attempts(client, chat, payload, db_cursor, monkeypatch, uncertainty):
    card, _ = make_draft(client, chat, payload, db_cursor, monkeypatch)
    if uncertainty == 'prior':
        db_cursor.execute('UPDATE assistant_drafts SET record_started_at=clock_timestamp() WHERE id=%s', (card['id'],))
    async def denied(*args, **kwargs):
        if uncertainty == 'concurrent':
            # Another request durably marks its attempt while this relay runs.
            db_cursor.execute("UPDATE assistant_drafts SET record_started_at=record_started_at+interval '1 second' WHERE id=%s", (card['id'],))
        return 403, {'detail': {'error_code': 'ROLE_NOT_ALLOWED'}}
    monkeypatch.setattr(fl_assistant, 'relay', denied)
    assert record(client, chat, card).status_code == 403
    cancelled = client.post('/assistant/cancel', headers=chat[1], json={'draft_id': card['id']})
    assert cancelled.status_code == 409 and cancelled.json()['detail']['error_code'] == 'RECORD_OUTCOME_PENDING'


def test_crashed_chat_recovers_and_active_turn_renews_lease(client, chat, db_cursor, monkeypatch):
    db_cursor.execute("UPDATE assistant_sessions SET lease_id=%s,lease_until=clock_timestamp()+interval '2 minutes' WHERE id=%s", (str(uuid4()), chat[0]))
    assert turn(client, chat).json()['detail']['error_code'] == 'CHAT_BUSY'
    db_cursor.execute("UPDATE assistant_sessions SET lease_until=clock_timestamp()-interval '1 second' WHERE id=%s", (chat[0],))
    calls = []
    async def inspect(path, **kwargs):
        db_cursor.execute('SELECT extract(epoch FROM lease_until-clock_timestamp()) AS remaining FROM assistant_sessions WHERE id=%s', (chat[0],))
        assert 110 < db_cursor.fetchone()['remaining'] <= 120
        calls.append(path)
        # Simulate elapsed work between model calls; the next iteration renews.
        db_cursor.execute("UPDATE assistant_sessions SET lease_until=clock_timestamp()-interval '1 second' WHERE id=%s", (chat[0],))
        name, args = 'resolve', {'kind': 'product', 'query': 'missing-fixture'}
        return {'status': 'completed', 'output': [{'type': 'function_call', 'call_id': str(uuid4()), 'name': name, 'arguments': json.dumps(args)}]}
    # A matched resolver call continues the loop; an unmatched one finishes it.
    real = fl_assistant.relay
    async def lookup(app, request, method, path, **kwargs):
        if path == '/resolve' and len(calls) == 1:
            return 200, {'outcome': 'match', 'match': {'id': 123}, 'needs_clarification': False}
        return await real(app, request, method, path, **kwargs)
    monkeypatch.setattr(fl_assistant, 'relay', lookup)
    monkeypatch.setattr(fl_assistant, 'openai', inspect)
    assert turn(client, chat).status_code == 200
    assert len(calls) == 2
    db_cursor.execute('SELECT lease_id,lease_until FROM assistant_sessions WHERE id=%s', (chat[0],))
    assert dict(db_cursor.fetchone()) == {'lease_id': None, 'lease_until': None}


def test_replaced_worker_cannot_save_or_clear_new_lease(client, chat, db_cursor, monkeypatch):
    replacement = str(uuid4())
    async def replaced(path, **kwargs):
        db_cursor.execute("UPDATE assistant_sessions SET lease_id=%s,lease_until=clock_timestamp()+interval '2 minutes' WHERE id=%s", (replacement, chat[0]))
        return {'status': 'completed', 'output': [{'type': 'function_call', 'call_id': 'read', 'name': 'today_entries', 'arguments': '{}'}]}
    monkeypatch.setattr(fl_assistant, 'openai', replaced)
    assert turn(client, chat).status_code == 409
    db_cursor.execute('SELECT lease_id FROM assistant_sessions WHERE id=%s', (chat[0],))
    assert str(db_cursor.fetchone()['lease_id']) == replacement
    db_cursor.execute('SELECT count(*) AS n FROM assistant_turns WHERE session_id=%s', (chat[0],))
    assert db_cursor.fetchone()['n'] == 0


@pytest.mark.parametrize('action', ['make', 'pack'])
def test_a3b_shortage_warning_and_receipt_survive_assistant(client, chat, items, db_cursor, monkeypatch, action):
    payload = action_body(action, items)
    payload['batches' if action == 'make' else 'cases'] = 11 if action == 'make' else 22
    calls = [resolve_product(db_cursor, payload[f]) for f in
             ('product_id', 'source_product_id', 'target_product_id') if f in payload]
    model(monkeypatch, *calls, ('prepare_' + action, payload))
    card = turn(client, chat).json()['cards'][0]
    if action == 'pack':
        assert card['kind'] == 'choices' and card['packing_lots'] is True
        assert any(lot['id'] == items['batch']['lot_id'] for lot in card['result']['candidates'])
        model(monkeypatch, ('prepare_pack', payload))
        card = turn(client, chat, text='', choice_id=card['id'], selected_id=items['batch']['lot_id']).json()['cards'][0]
    warnings = card['prepared']['warnings']
    assert any(w['code'] == 'WILL_CREATE_SHORTAGE' and w['message_es'] and not w['requires_ack'] for w in warnings)
    confirmations = [{'lot_id': i['lot_id'], 'method': 'full_code', 'value': i['lot_code']}
                     for i in card['prepared']['draft']['input_plan']]
    response = record(client, chat, card, lot_confirmations=confirmations)
    assert response.status_code == 200, response.text
    result = response.json()['result']
    assert response.json()['kind'] == 'receipt'
    assert result['shortages'][0]['short_lb'] == 10
    assert result['shortages'][0]['exception_id']
    assert record(client, chat, card, lot_confirmations=confirmations).json()['result'] == result | {'replayed': True}
    db_cursor.execute('SELECT count(*) AS n FROM shortage_flags WHERE transaction_id=%s', (result['transaction_id'],))
    assert db_cursor.fetchone()['n'] == 1


@pytest.mark.parametrize('action', ['adjust', 'found'])
@pytest.mark.parametrize('decision', ['approve', 'reject'])
def test_a3b_hold_resume_cancel_and_owner_outcome(client, chat, actors, items, db_cursor, monkeypatch, action, decision):
    payload = action_body(action, items)
    payload.pop('reason', None)
    payload['reason_code'] = 'physical_count'
    payload['delta_lb' if action == 'adjust' else 'quantity'] = -600 if action == 'adjust' else 600
    calls = ([('resolve', {'kind': 'lot', 'query': items['ingredient']['lot_code']})] if action == 'adjust'
             else [resolve_product(db_cursor, payload['product_id'])])
    model(monkeypatch, *calls, ('prepare_' + action, payload))
    card = turn(client, chat).json()['cards'][0]
    response = record(client, chat, card)
    assert response.status_code == 202, response.text
    held = response.json()
    assert held['kind'] == 'awaiting_approval'
    assert held['result']['held'] and held['result']['status'] == 'awaiting_approval'
    assert 'receipt_number' not in held['result']
    assert record(client, chat, card).json() == held
    saved = client.post('/assistant/resume', headers=chat[1], json={'session_id': chat[0]}).json()['drafts'][0]
    assert saved['status'] == 'pending' and saved['result'] == held['result']
    assert saved['record_started_at']
    assert client.post('/assistant/cancel', headers=chat[1], json={'draft_id': card['id']}).status_code == 409
    ticket_id = card['prepared']['ticket_id']
    db_cursor.execute('SELECT count(*) AS n FROM transactions WHERE ticket_id=%s', (ticket_id,))
    assert db_cursor.fetchone()['n'] == 0
    decision_response = client.post(f"/exceptions/{held['result']['exception_id']}/{decision}",
        headers=headers(actors['owner']['key']), json={'note': 'Synthetic owner review',
            **({'resolution_kind': 'declined'} if decision == 'reject' else {})})
    assert decision_response.status_code == 200, decision_response.text
    final = record(client, chat, card)
    if decision == 'approve':
        assert final.status_code == 200 and final.json()['kind'] == 'receipt'
        assert final.json()['result']['receipt_number'] == decision_response.json()['receipt_number']
        assert record(client, chat, card).json() == final.json()
    else:
        assert final.status_code == 409 and final.json()['kind'] == 'not_recorded'
    db_cursor.execute('SELECT count(*) AS n FROM transactions WHERE ticket_id=%s', (ticket_id,))
    assert db_cursor.fetchone()['n'] == (1 if decision == 'approve' else 0)


def test_model_cannot_invent_a3b_photo_evidence(client, chat, monkeypatch):
    for tool in assistant_tools.tools([{'code': 'physical_count'}]):
        assert 'attachment_ref' not in json.dumps(tool['parameters'])
    model(monkeypatch, ('prepare_found', {'quantity': 600, 'attachment_ref': 'invented-photo'}))
    response = turn(client, chat)
    assert response.status_code == 502
    assert response.json()['detail']['error_code'] == 'MODEL_EVIDENCE_FORBIDDEN'


PNG = b'\x89PNG\r\n\x1a\nF1-A6-evidence'


def upload_photo(client, chat, kind):
    response = client.post('/assistant/attachment', params={'session_id': chat[0]}, headers=chat[1],
        data={'kind': kind}, files={'file': ('evidence.png', PNG, 'image/png')})
    assert response.status_code == 200, response.text
    return response.json()['id']


def shipping_chat(client, actors, role='owner'):
    h = headers(actors[role]['key'])
    response = client.post('/assistant/session', headers=h)
    assert response.status_code == 200, response.text
    return response.json()['session_id'], h


def ship_draft(client, chat, data, db_cursor, monkeypatch, action, bol='F1-A6-BOL', attachment_ids=(), paper=None, description='ship test stock'):
    from tests.test_ship_tickets import new_order
    args = {'bol_reference': bol, **(paper or {})}
    if action == 'ship_order':
        # Only the order is selected here; A6 selects and validates its own lines.
        oid = new_order(client, data, chat[1]['X-API-Key'])
        db_cursor.execute('SELECT order_number FROM sales_orders WHERE id=%s', (oid,))
        calls = [('resolve', {'kind': 'order', 'query': db_cursor.fetchone()['order_number'], 'context': {'action': 'ship'}})]
        args.update(order_id=oid, ship_all=True)
    else:
        db_cursor.execute('SELECT name FROM customers WHERE id=%s', (data['customer'],))
        calls = [('resolve', {'kind': 'customer', 'query': db_cursor.fetchone()['name'], 'context': {'action': 'ship'}}),
                 resolve_product(db_cursor, data['products']['food']),
                 ('resolve', {'kind': 'lot', 'query': data['lot_code'], 'context': {'action': 'ship'}})]
        args.update(customer_id=data['customer'], order_reference='F1-off-order')
        line = {'product_id': data['products']['food'], 'lot_id': data['lot_id'], 'quantity_lb': 50}
        if action == 'ship_bulk':
            args['lines'] = [dict(line, quantity_lb=20), dict(line, quantity_lb=30)]
        else:
            args.update(line)
    model(monkeypatch, *calls, ('prepare_' + action, args))
    response = turn(client, chat, description, attachment_ids=list(attachment_ids))
    assert response.status_code == 200, response.text
    return response.json()['cards'][0]


@pytest.mark.parametrize('action', ['ship_order', 'ship_standalone', 'ship_bulk'])
def test_a6_ship_bol_photo_lot_evidence_atomic_receipt_and_replay(client, actors, db_cursor, monkeypatch, action):
    from tests.test_ship_tickets import seed_shipping
    data = seed_shipping(db_cursor)
    chat = shipping_chat(client, actors)
    photo = upload_photo(client, chat, 'bol')
    card = ship_draft(client, chat, data, db_cursor, monkeypatch, action, attachment_ids=[photo])
    assert card['kind'] == 'draft', card
    assert card['prepared']['action'] == action
    assert card['attachment_ids'] == [photo]
    assert card['prepared']['draft']['bol_reference'] == 'F1-A6-BOL'
    assert card['prepared']['draft']['photo'] == 'attached'
    ticket = card['prepared']['ticket_id']
    db_cursor.execute('SELECT count(*) AS n FROM shipments WHERE ticket_id=%s', (ticket,))
    assert db_cursor.fetchone()['n'] == 0
    confirmations = [{'lot_id': item['lot_id'], 'method': 'full_code', 'value': item['lot_code']}
                     for item in card['prepared']['draft']['input_plan']]
    result = record(client, chat, card, lot_confirmations=confirmations)
    assert result.status_code == 200, result.text
    assert result.json()['kind'] == 'receipt'
    receipt = result.json()['result']
    assert receipt['receipt_number'].startswith('SHP-') and receipt['proof_status'] == 'complete'
    assert receipt['bol_reference'] == 'F1-A6-BOL'
    replay = record(client, chat, card, lot_confirmations=confirmations)
    assert replay.json()['result'] == receipt | {'replayed': True}
    db_cursor.execute('SELECT count(*) AS n FROM shipments WHERE ticket_id=%s', (ticket,))
    assert db_cursor.fetchone()['n'] == 1
    db_cursor.execute('SELECT ticket_id,shipment_id FROM attachments WHERE id=%s', (photo,))
    assert dict(db_cursor.fetchone()) == {'ticket_id': ticket, 'shipment_id': receipt['shipment_id']}
    db_cursor.execute('SELECT entered_by_actor_id,client_source,bol_reference FROM shipments WHERE id=%s', (receipt['shipment_id'],))
    assert dict(db_cursor.fetchone()) == {'entered_by_actor_id': actors['owner']['id'], 'client_source': 'fl_assistant', 'bol_reference': 'F1-A6-BOL'}


def test_a6_missing_bol_is_draft_blocker_and_commit_gate(client, actors, db_cursor, monkeypatch):
    from tests.test_ship_tickets import seed_shipping
    data = seed_shipping(db_cursor)
    chat = shipping_chat(client, actors)
    card = ship_draft(client, chat, data, db_cursor, monkeypatch, 'ship_standalone', bol='  ')
    assert 'BOL_REQUIRED' in {item['code'] for item in card['prepared']['blockers']}
    confirmations = [{'lot_id': item['lot_id'], 'method': 'full_code', 'value': item['lot_code']}
                     for item in card['prepared']['draft']['input_plan']]
    response = record(client, chat, card, lot_confirmations=confirmations)
    assert response.status_code == 422
    assert response.json()['kind'] == 'not_recorded'
    assert response.json()['result']['detail']['error_code'] == 'BOL_REQUIRED'
    db_cursor.execute('SELECT count(*) AS n FROM shipments WHERE ticket_id=%s', (card['prepared']['ticket_id'],))
    assert db_cursor.fetchone()['n'] == 0


def test_a6_floor_standalone_permission_survives_transport(client, actors, db_cursor, monkeypatch):
    from tests.test_ship_tickets import seed_shipping
    data = seed_shipping(db_cursor)
    chat = shipping_chat(client, actors, 'floor')
    card = ship_draft(client, chat, data, db_cursor, monkeypatch, 'ship_standalone')
    assert card['kind'] == 'refusal' and card['status'] == 403
    assert card['result']['detail']['error_code'] == 'ROLE_NOT_ALLOWED'
    db_cursor.execute("SELECT count(*) AS n FROM write_tickets WHERE actor_id=%s AND action='ship_standalone'", (actors['floor']['id'],))
    assert db_cursor.fetchone()['n'] == 0


@pytest.mark.parametrize('action', ['adjust', 'found'])
def test_a6_correction_photo_id_commits_large_count_without_hold(client, chat, actors, items, db_cursor, monkeypatch, action):
    photo = upload_photo(client, chat, 'correction_photo')
    args = action_body(action, items)
    args.pop('reason', None)
    args['reason_code'] = 'physical_count'
    args['delta_lb' if action == 'adjust' else 'quantity'] = -600 if action == 'adjust' else 600
    calls = ([('resolve', {'kind': 'lot', 'query': items['ingredient']['lot_code']})] if action == 'adjust'
             else [resolve_product(db_cursor, args['product_id'])])
    model(monkeypatch, *calls, ('prepare_' + action, args))
    card = turn(client, chat, attachment_ids=[photo]).json()['cards'][0]
    assert card['kind'] == 'draft', card
    observed = []
    original = fl_assistant.relay
    async def capture(app, request, method, path, **kwargs):
        if path.endswith('/commit'):
            observed.append(kwargs['body'])
        return await original(app, request, method, path, **kwargs)
    monkeypatch.setattr(fl_assistant, 'relay', capture)
    response = record(client, chat, card)
    assert response.status_code == 200, response.text
    assert response.json()['kind'] == 'receipt'
    assert observed[0]['attachment_id'] == photo and 'attachment_ref' not in observed[0]
    receipt = response.json()['result']
    db_cursor.execute('SELECT ticket_id,transaction_id FROM attachments WHERE id=%s', (photo,))
    assert dict(db_cursor.fetchone()) == {'ticket_id': card['prepared']['ticket_id'], 'transaction_id': receipt['transaction_id']}
    assert record(client, chat, card).json()['result'] == receipt | {'replayed': True}


def test_a6_photos_reject_other_actor_other_chat_and_unlinked_ids(client, chat, actors, monkeypatch):
    photo = upload_photo(client, chat, 'correction_photo')
    other = shipping_chat(client, actors)
    model(monkeypatch, ('today_entries', {}))
    assert turn(client, other, attachment_ids=[photo]).status_code == 404
    assert client.post('/assistant/attachment/read', headers=other[1], json={'attachment_id': photo}).status_code == 404
    # A6 grants office/owner read access; F1 still requires its own upload/chat.
    assert client.get(f'/attachments/{photo}/file', headers=other[1]).status_code == 200
    another_sid = client.post('/assistant/session', headers=chat[1]).json()['session_id']
    assert turn(client, (another_sid, chat[1]), attachment_ids=[photo]).status_code == 404
    direct = client.post('/attachments', headers=chat[1], data={'kind': 'correction_photo'}, files={'file': ('a.png', PNG, 'image/png')}).json()['id']
    assert turn(client, chat, attachment_ids=[direct]).status_code == 404
    assert client.post('/assistant/attachment', params={'session_id': chat[0]}, headers=other[1], data={'kind': 'bol'}, files={'file': ('a.png', PNG, 'image/png')}).status_code == 404


@pytest.mark.parametrize('field,value', [('attachment_id', 1), ('attachment_ids', [1]), ('attachment_ref', 'att_invented'),
                                        ('lines', [{'product_id': 1, 'attachment_id': 1}])])
def test_model_cannot_assert_a6_photo_evidence(client, chat, monkeypatch, field, value):
    for tool in assistant_tools.tools([{'code': 'physical_count'}]):
        properties = json.dumps(tool['parameters'])
        assert all(name not in properties for name in ('attachment_id', 'attachment_ref'))
    model(monkeypatch, ('prepare_ship_bulk', {field: value}))
    response = turn(client, chat)
    assert response.status_code == 502
    assert response.json()['detail']['error_code'] == 'MODEL_EVIDENCE_FORBIDDEN'


@pytest.mark.parametrize('field,kind', [('customer_id', 'customer'), ('order_id', 'order')])
def test_a6_customer_and_order_ids_require_resolution(field, kind):
    assert fl_assistant.untrusted_ids({field: 42}, {}) == [field]
    assert fl_assistant.untrusted_ids({field: 42}, {'resolved': {kind: [42]}}) == []


def test_068_rerun_adds_private_a6_links_and_preserves_legacy_bytes(client, chat, actors, db_cursor):
    db_cursor.execute("SELECT to_regclass('public.assistant_attachments') AS legacy")
    assert db_cursor.fetchone()['legacy'] is None
    sql = (Path(__file__).resolve().parents[1] / 'migrations/068_fl_assistant.sql').read_text()
    # The dump carries 068's objects since the 2026-10-13 prod apply but, being
    # schema-only, no marker row: one idempotent apply seeds it before the reruns.
    db_cursor.execute(sql)
    db_cursor.execute("SELECT * FROM migration_markers WHERE name='068_fl_assistant'")
    marker = dict(db_cursor.fetchone())
    db_cursor.execute('''CREATE TABLE IF NOT EXISTS assistant_attachments (
        id uuid PRIMARY KEY,session_id uuid NOT NULL REFERENCES assistant_sessions(id),
        actor_id integer NOT NULL REFERENCES actors(id),filename text NOT NULL,
        media_type text NOT NULL,sha256 text NOT NULL,content bytea NOT NULL,
        created_at timestamptz NOT NULL DEFAULT clock_timestamp())''')
    old_id = str(uuid4())
    db_cursor.execute('''INSERT INTO assistant_attachments(id,session_id,actor_id,filename,media_type,sha256,content)
        VALUES (%s,%s,%s,'legacy.png','image/png','retained',%s)''', (old_id, chat[0], actors['floor']['id'], PNG))
    photo = upload_photo(client, chat, 'other')
    db_cursor.execute(sql)
    db_cursor.execute(sql)
    db_cursor.execute('SELECT content FROM assistant_attachments WHERE id=%s', (old_id,))
    assert bytes(db_cursor.fetchone()['content']) == PNG
    db_cursor.execute("SELECT relrowsecurity FROM pg_class WHERE oid='assistant_attachments'::regclass")
    assert db_cursor.fetchone()['relrowsecurity'] is True
    db_cursor.execute("SELECT relrowsecurity FROM pg_class WHERE oid='assistant_attachment_links'::regclass")
    assert db_cursor.fetchone()['relrowsecurity'] is True
    db_cursor.execute("SELECT column_name FROM information_schema.columns WHERE table_name='assistant_attachment_links'")
    assert 'content' not in {item['column_name'] for item in db_cursor.fetchall()}
    assert client.post('/assistant/attachment/read', headers=chat[1], json={'attachment_id': photo}).content == PNG
    db_cursor.execute("SELECT count(*) AS n FROM migration_markers WHERE name='068_fl_assistant'")
    assert db_cursor.fetchone()['n'] == 1
    db_cursor.execute("SELECT * FROM migration_markers WHERE name='068_fl_assistant'")
    assert dict(db_cursor.fetchone()) == marker


@pytest.mark.parametrize('state', ['pending', 'committed', 'lost_response'])
def test_legacy_uuid_photo_requires_reupload_but_preserves_recorded_replay(client, chat, payload, db_cursor, monkeypatch, state):
    from psycopg2.extras import Json
    card, _ = make_draft(client, chat, payload, db_cursor, monkeypatch)
    if state != 'pending':
        assert record(client, chat, card).status_code == 200
    if state == 'lost_response':
        db_cursor.execute("UPDATE assistant_drafts SET status='pending',result=NULL WHERE id=%s", (card['id'],))
    old_id = str(uuid4())
    card['attachment_ids'] = [old_id]
    db_cursor.execute('UPDATE assistant_drafts SET card=%s WHERE id=%s', (Json(card), card['id']))
    response = record(client, chat, card)
    if state == 'pending':
        assert response.status_code == 409, response.text
        assert response.json()['detail']['error_code'] == 'ATTACHMENT_REUPLOAD_REQUIRED'
        db_cursor.execute('SELECT count(*) AS n FROM transactions WHERE ticket_id=%s', (card['prepared']['ticket_id'],))
        assert db_cursor.fetchone()['n'] == 0
    else:
        assert response.status_code == 200 and response.json()['kind'] == 'receipt', response.text
        assert response.json()['result']['replayed'] is True
        assert record(client, chat, card).status_code == 200
    restored = client.post('/assistant/resume', headers=chat[1], json={'session_id': chat[0]}).json()['drafts'][0]
    assert restored['card']['attachment_ids'] == [old_id]


def test_multiple_correction_photos_need_an_explicit_single_selection(client, chat, items, db_cursor, monkeypatch):
    photos = [upload_photo(client, chat, 'correction_photo') for _ in range(2)]
    args = action_body('found', items)
    args.update(reason_code='physical_count', quantity=600)
    model(monkeypatch, resolve_product(db_cursor, args['product_id']), ('prepare_found', args))
    response = turn(client, chat, attachment_ids=photos)
    assert response.status_code == 422
    assert response.json()['detail']['error_code'] == 'CORRECTION_PHOTO_AMBIGUOUS'
    db_cursor.execute('SELECT count(*) AS n FROM assistant_drafts WHERE session_id=%s', (chat[0],))
    assert db_cursor.fetchone()['n'] == 0



def partial_order_fixture(client, actors, db_cursor):
    from tests.test_ship_tickets import seed_shipping, new_order
    data = seed_shipping(db_cursor)
    chat = shipping_chat(client, actors)
    order_id = new_order(client, data, chat[1]['X-API-Key'])
    detail = client.get(f'/sales/orders/{order_id}', headers=chat[1]).json()
    line = next(line for line in detail['lines'] if line['product_id'] == data['products']['food'])
    args = {'order_id': order_id, 'bol_reference': 'F1-PARTIAL-BOL',
            'lines': [{'line_id': line['line_id'], 'quantity_lb': 25}]}
    resolve = ('resolve', {'kind': 'order', 'query': detail['order_number'], 'context': {'action': 'ship'}})
    return chat, data, detail, args, resolve


def test_partial_ship_order_gets_actual_line_ids_from_authenticated_order_detail(client, actors, db_cursor, monkeypatch):
    chat, data, detail, args, resolve = partial_order_fixture(client, actors, db_cursor)
    requests = model(monkeypatch, resolve, ('prepare_ship_order', args))
    response = turn(client, chat)
    assert response.status_code == 200, response.text
    card = response.json()['cards'][0]
    assert card['kind'] == 'draft' and card['prepared']['draft']['lines'][0]['line_id'] == args['lines'][0]['line_id']
    outputs = [item for item in requests[1]['input'] if item.get('type') == 'function_call_output']
    actual = json.loads(outputs[-1]['output'])['order_detail']
    assert actual['order_id'] == detail['order_id']
    assert actual['lines'] == detail['lines']
    confirmations = [{'lot_id': item['lot_id'], 'method': 'full_code', 'value': item['lot_code']}
                     for item in card['prepared']['draft']['input_plan']]
    result = record(client, chat, card, lot_confirmations=confirmations)
    assert result.status_code == 200, result.text
    assert result.json()['result']['receipt_number'].startswith('SHP-')
    db_cursor.execute('SELECT quantity_shipped_lb FROM sales_order_lines WHERE id=%s', (args['lines'][0]['line_id'],))
    assert float(db_cursor.fetchone()['quantity_shipped_lb']) == 25


def test_partial_ship_order_rejects_real_line_id_until_actual_detail_obtained(client, actors, db_cursor, monkeypatch):
    from psycopg2.extras import Json
    chat, data, detail, args, resolve = partial_order_fixture(client, actors, db_cursor)
    # An older saved chat may know the order, but has never obtained its lines.
    state = {'history': [], 'resolved': {'order': [detail['order_id']]}}
    db_cursor.execute('UPDATE assistant_sessions SET state=%s WHERE id=%s', (Json(state), chat[0]))
    requests = model(monkeypatch, *([('prepare_ship_order', args)] * 2))
    response = turn(client, chat)
    assert response.status_code == 200
    assert response.json()['cards'] == message_cards()
    assert len(requests) == 2
    outputs = [item for item in requests[1]['input'] if item.get('type') == 'function_call_output']
    assert json.loads(outputs[-1]['output'])['detail'] == {'error_code': 'RESOLVE_REQUIRED', 'fields': ['line_id']}
    db_cursor.execute("SELECT count(*) AS n FROM write_tickets WHERE actor_id=%s AND action='ship_order'", (actors['owner']['id'],))
    assert db_cursor.fetchone()['n'] == 0


@pytest.mark.parametrize('line_status', ['invented', 'cancelled', 'fulfilled'])
def test_partial_ship_order_rejects_invented_or_ineligible_detail_line_ids(client, actors, db_cursor, monkeypatch, line_status):
    chat, data, detail, args, resolve = partial_order_fixture(client, actors, db_cursor)
    if line_status == 'invented':
        args['lines'][0]['line_id'] = 9223372036854775807
    else:
        db_cursor.execute('UPDATE sales_order_lines SET line_status=%s WHERE id=%s', (line_status, args['lines'][0]['line_id']))
        if line_status == 'cancelled':
            # Keep actual shipment work on the order while testing the cancelled
            # line; an order with no remaining physical work is excluded in D.
            db_cursor.execute('INSERT INTO sales_order_lines(sales_order_id,product_id,quantity_lb) VALUES (%s,%s,1)',
                              (detail['order_id'], data['products']['food']))
    requests = model(monkeypatch, resolve, *([('prepare_ship_order', args)] * 2))
    response = turn(client, chat)
    assert response.status_code == 200
    assert response.json()['cards'] == message_cards()
    assert len(requests) == 3
    outputs = [item for item in requests[2]['input'] if item.get('type') == 'function_call_output']
    assert json.loads(outputs[-1]['output'])['detail']['fields'] == ['line_id']
    db_cursor.execute("SELECT count(*) AS n FROM write_tickets WHERE actor_id=%s AND action='ship_order'", (actors['owner']['id'],))
    assert db_cursor.fetchone()['n'] == 0


def test_partial_ship_order_provenance_is_bound_to_the_selected_order():
    state = {'resolved': {'order': [41, 42], 'order_line': {'41': [111], '42': [222]}}}
    assert fl_assistant.untrusted_ids({'order_id': 42, 'lines': [{'line_id': 111}]}, state) == ['line_id']
    assert fl_assistant.untrusted_ids({'order_id': 42, 'lines': [{'line_id': 222}]}, state) == []


def test_order_choice_fetches_selected_detail_before_partial_prepare(client, actors, db_cursor, monkeypatch):
    from tests.test_order_tickets import create_order
    chat, data, detail, args, resolve = partial_order_fixture(client, actors, db_cursor)
    create_order(client, data, actors['owner']['key'], customer_po='F1-OTHER-PO-' + data['suffix'])
    model(monkeypatch, ('resolve', {'kind': 'order', 'query': 'open orders',
                                  'context': {'action': 'ship', 'customer_id': data['customer']}}))
    response = turn(client, chat)
    choice = response.json()['cards'][0]
    assert choice['kind'] == 'choices' and choice['result']['outcome'] == 'ambiguous', choice
    requests = model(monkeypatch, ('prepare_ship_order', args))
    response = turn(client, chat, text='', choice_id=choice['id'], selected_id=detail['order_id'])
    assert response.status_code == 200, response.text
    card = response.json()['cards'][0]
    assert card['kind'] == 'draft' and card['prepared']['draft']['order_id'] == detail['order_id']
    selection = next(item['content'] for item in reversed(requests[0]['input'])
                     if item.get('role') == 'user' and item['content'].startswith('I selected this FL candidate: '))
    chosen = json.loads(selection.removeprefix('I selected this FL candidate: '))
    assert chosen['order_detail']['order_id'] == detail['order_id']
    assert chosen['order_detail']['lines'] == detail['lines']


@pytest.fixture
def customer_ticket_schema(db_cursor):
    # The production snapshot deliberately predates this branch's additive
    # migration. Apply it only inside customer-ticket cases' rolled-back DB.
    db_cursor.execute((Path(__file__).resolve().parents[1] / 'migrations/083_customer_tickets.sql').read_text())


@pytest.mark.parametrize('role', ['office', 'owner'])
def test_assistant_customer_record_receipt_then_order_draft(client, actors, db_cursor, monkeypatch, role, customer_ticket_schema):
    from tests.test_order_tickets import seed as seed_orders
    data = seed_orders(db_cursor)
    h = headers(actors[role]['key'])
    sid = client.post('/assistant/session', headers=h).json()['session_id']
    office_chat = (sid, h)
    name = 'Assistant New Customer ' + uuid4().hex[:10]
    customer_args = {'name': name, 'email': 'orders@example.test', 'contact_name': 'New Contact'}
    model(monkeypatch, ('prepare_create_customer', customer_args))
    response = turn(client, office_chat, f'New order for new customer {name}, 2 cases of granola')
    assert response.status_code == 200, response.text
    card = response.json()['cards'][0]
    assert card['kind'] == 'draft' and card['prepared']['action'] == 'create_customer'
    assert card['prepared']['can_commit']
    db_cursor.execute('SELECT count(*) AS n FROM customers WHERE name=%s', (name,))
    assert db_cursor.fetchone()['n'] == 0
    assert 'ticket' not in card['prepared'] and 'payload_hash' not in card['prepared']
    created = record(client, office_chat, card)
    assert created.status_code == 200, created.text
    receipt = created.json()['result']
    assert receipt['receipt_number'].startswith('CUS-')
    customer_id = receipt['customer_id']
    assert record(client, office_chat, card).json()['result'] == receipt | {'replayed': True}
    product_id = data['products']['food']
    requests = model(monkeypatch, resolve_product(db_cursor, product_id), ('prepare_create_order', {
        'customer_id': customer_id, 'customer_po': 'ASSISTANT-' + data['suffix'],
        'lines': [{'product_id': product_id, 'quantity': 2, 'unit': 'cases'}]}))
    response = turn(client, office_chat, 'Continue the order using the customer from receipt ' + receipt['receipt_number'])
    assert response.status_code == 200, response.text
    order_card = response.json()['cards'][0]
    assert order_card['kind'] == 'draft' and order_card['prepared']['action'] == 'create_order'
    assert order_card['prepared']['can_commit'], order_card
    assert receipt['receipt_number'] in json.dumps(requests[0]['input'])
    assert name in json.dumps(requests[0]['input'])
    assert 'wt_' not in json.dumps(requests)
    db_cursor.execute('SELECT count(*) AS n FROM sales_orders WHERE customer_id=%s', (customer_id,))
    assert db_cursor.fetchone()['n'] == 0
    result = record(client, office_chat, order_card)
    assert result.status_code == 200, result.text
    assert result.json()['result']['receipt_number'].startswith('ORD-')
    resumed = client.post('/assistant/resume', headers=h, json={'session_id': sid})
    assert resumed.status_code == 200
    assert {draft['status'] for draft in resumed.json()['drafts']} == {'committed'}


def test_assistant_floor_customer_prepare_is_refused(client, chat, db_cursor, monkeypatch):
    name = 'Floor must not create ' + uuid4().hex[:10]
    model(monkeypatch, ('prepare_create_customer', {'name': name}))
    response = turn(client, chat, 'Create customer ' + name)
    assert response.status_code == 200, response.text
    card = response.json()['cards'][0]
    assert card['kind'] == 'refusal' and card['status'] == 403
    assert card['result']['detail']['error_code'] == 'ROLE_NOT_ALLOWED'
    db_cursor.execute('SELECT count(*) AS n FROM customers WHERE name=%s', (name,))
    assert db_cursor.fetchone()['n'] == 0


def test_unrecorded_customer_draft_cannot_supply_order_customer_id(client, actors, db_cursor, monkeypatch, customer_ticket_schema):
    from tests.test_order_tickets import seed as seed_orders
    data = seed_orders(db_cursor)
    h = headers(actors['office']['key'])
    office_chat = (client.post('/assistant/session', headers=h).json()['session_id'], h)
    model(monkeypatch, ('prepare_create_customer', {'name': 'Pending Customer ' + uuid4().hex[:10]}))
    response = turn(client, office_chat)
    assert response.json()['cards'][0]['kind'] == 'draft'
    args = {'customer_id': data['customer'], 'lines': [{'product_id': data['products']['food'], 'quantity_lb': 10}]}
    model(monkeypatch, *([('prepare_create_order', args)] * 2))
    response = turn(client, office_chat, 'yes record and make order')
    assert response.status_code == 200
    assert response.json()['cards'] == message_cards()
    db_cursor.execute('SELECT count(*) AS n FROM sales_orders WHERE customer_id=%s', (data['customer'],))
    assert db_cursor.fetchone()['n'] == 0


def test_customer_no_match_keeps_exact_name_for_human_new_customer_choice(client, actors, monkeypatch):
    h = headers(actors['office']['key'])
    office_chat = (client.post('/assistant/session', headers=h).json()['session_id'], h)
    name = 'New Unmatched Market ' + uuid4().hex
    model(monkeypatch, ('resolve', {'kind': 'customer', 'query': name}))
    response = turn(client, office_chat, 'New order for ' + name)
    assert response.status_code == 200, response.text
    card = response.json()['cards'][0]
    assert card['kind'] == 'choices' and card['result']['outcome'] == 'none'
    assert card['query'] == name


@pytest.mark.parametrize('role', ['office', 'owner'])
def test_assistant_similar_customer_match_offers_choice_before_order(
        client, actors, db_cursor, monkeypatch, role):
    db_cursor.execute("INSERT INTO customers(name) VALUES('Whole Foods Market') RETURNING id")
    existing_id = db_cursor.fetchone()['id']
    name = 'Whole Foods Market Northeast'
    h = headers(actors[role]['key'])
    office_chat = (client.post('/assistant/session', headers=h).json()['session_id'], h)
    resolved = client.post('/resolve', headers=h, json={'kind': 'customer', 'query': name}).json()
    assert resolved['outcome'] == 'match', resolved
    assert resolved['match']['id'] == existing_id
    assert resolved['match']['tier'] not in ('exact', 'alias')
    model(monkeypatch, ('resolve', {'kind': 'customer', 'query': name}), ('today_entries', {}))
    response = turn(client, office_chat, 'New order for ' + name)
    assert response.status_code == 200, response.text
    card = response.json()['cards'][0]
    assert card['kind'] == 'choices', card
    assert card['resolution_kind'] == 'customer' and card['query'] == name
    assert any(c['id'] == existing_id for c in card['result']['candidates'])
    db_cursor.execute('SELECT state FROM assistant_sessions WHERE id=%s', (office_chat[0],))
    state = db_cursor.fetchone()['state']
    assert existing_id not in state.get('resolved', {}).get('customer', [])


@pytest.mark.parametrize('text', ['Ship with a pickup receipt with no number', 'Enviar con recibo de recogida sin número'])
def test_assistant_unnumbered_shipping_paper(client, actors, db_cursor, monkeypatch, text):
    from tests.test_ship_tickets import seed_shipping
    data = seed_shipping(db_cursor)
    chat = shipping_chat(client, actors)
    card = ship_draft(client, chat, data, db_cursor, monkeypatch, 'ship_standalone', bol='',
                      paper={'paper_type':'pickup_receipt','no_paper_number':True}, description=text)
    assert card['prepared']['draft']['bol_reference'] == 'Pickup receipt · Factory Ledger receipt number at recording'


@pytest.mark.parametrize('text,asked,expected', [
    ('There is no BOL number', False, True), ("It doesn't have a number", False, True),
    ('It doesn\u2019t have any printed number', False, True), ('Paper without a number', False, True),
    ('El recibo no tiene ningún número', False, True), ('Va sin número', False, True),
    ('none', True, True), ('No tiene.', True, True), ("It doesn't have one", True, True), ('ninguno', True, True),
    ('none', False, None), ('no', False, None), ('I do not know the number', False, None), ('no', True, True),
    ('No problem, the number is 4410', True, False), ('4410', True, False), ('No sé el número', True, None),
    ("There isn't a number", True, True), ('No tiene uno', True, True), ("I don't see one", True, True),
    ("I don't see a number in the photo; I will check the paper", True, None), ('No veo el número en la foto', False, None),
    ('Tiene uno', True, None), ('Hay uno', True, None), ("Actually, it's 4410", False, False), ('Es el 4410', True, False),
    ('I said no number, but the number is 4410', False, False), ('No aparece número en la foto', True, None),
    ("There isn't a number visible in the photo", True, None), ('There is no number in the attached photo', True, None),
    ('No hay número en mi foto', True, None), ('No number on the receipt, the photo is attached', False, True),
    ('No number, order number SO-261216-004', False, True), ('No number 50 cases', False, True),
    ('Correction: the paper number is 4410', False, False), ('Sí tiene número', False, False),
    ("The photo doesn't show a number", True, None), ('La foto no tiene número', True, None),
    ('The picture has no BOL number', False, None), ('In the photo, the receipt has no number', True, None),
    ('En la imagen el recibo no tiene número', True, None), ('Here is the photo, there is no number', True, None),
    ('Here is the photo. The paper has no number', False, True), ('El papel no tiene número, adjunto la foto', False, True),
    ('The photo is blurry, no number', True, None), ('No number visible', True, None),
])
def test_worker_words_for_a_paper_without_a_number(text, asked, expected):
    from assistant_intents import unnumbered_paper
    assert unnumbered_paper(text, asked) is expected


@pytest.mark.parametrize('answer', ['none', 'It does not have one', 'sin número'])
def test_assistant_unnumbered_paper_is_asked_once_and_the_answer_is_enough(client, actors, db_cursor, monkeypatch, answer):
    from tests.test_ship_tickets import seed_shipping
    data = seed_shipping(db_cursor)
    chat = shipping_chat(client, actors)
    paper = {'paper_type': 'pickup_receipt', 'no_paper_number': True}
    ask = ship_draft(client, chat, data, db_cursor, monkeypatch, 'ship_standalone', bol='', paper=paper,
                     description='Ship with a pickup receipt')
    assert ask['kind'] == 'missing_facts' and 'no number' in ask['message']
    card = ship_draft(client, chat, data, db_cursor, monkeypatch, 'ship_standalone', bol='', paper=paper, description=answer)
    assert card['prepared']['draft']['no_paper_number'] is True
    # A change to the same draft does not ask again.
    card = ship_draft(client, chat, data, db_cursor, monkeypatch, 'ship_standalone', bol='', paper=paper,
                      description='Prepare that again please')
    assert card['prepared']['draft']['no_paper_number'] is True
    # The worker corrects it: a stale "no number" from the model is asked about again.
    card = ship_draft(client, chat, data, db_cursor, monkeypatch, 'ship_standalone', bol='', paper=paper,
                      description='Correction: the paper number is 4410')
    assert card['kind'] == 'missing_facts'


def test_assistant_no_number_said_for_one_shipment_is_not_used_for_another(client, actors, db_cursor, monkeypatch):
    from tests.test_ship_tickets import seed_shipping
    data = seed_shipping(db_cursor)
    chat = shipping_chat(client, actors)
    paper = {'paper_type': 'pickup_receipt', 'no_paper_number': True}
    card = ship_draft(client, chat, data, db_cursor, monkeypatch, 'ship_order', bol='', paper=paper,
                      description='Ship this order, the receipt has no number')
    assert card['prepared']['draft']['no_paper_number'] is True
    other = ship_draft(client, chat, data, db_cursor, monkeypatch, 'ship_standalone', bol='', paper=paper,
                       description='Now the other order')
    assert other['kind'] == 'missing_facts'
    # Said before anything was prepared, then a different message: asked once, never assumed.
    chat = shipping_chat(client, actors)
    model(monkeypatch, ('today_entries', {}))
    turn(client, chat, 'The paper has no number')
    card = ship_draft(client, chat, data, db_cursor, monkeypatch, 'ship_standalone', bol='', paper=paper,
                      description='Ship this one')
    assert card['kind'] == 'missing_facts'
