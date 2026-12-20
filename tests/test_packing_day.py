"""Posted tickets, real stock and date lookup, including a failed printer."""
from pathlib import Path
import pytest
import packing_day
from tests.test_write_tickets_part2 import actors, body, client, commit, headers, items, prepare

pytestmark = pytest.mark.db
UP = Path('migrations/181_packing_day.sql')
DOWN = Path('migrations/down/181_packing_day_down.sql')


@pytest.fixture(autouse=True)
def packing_day_on(db_cursor):
    db_cursor.execute(UP.read_text())


@pytest.fixture
def packing_day_off(db_cursor):
    db_cursor.execute(DOWN.read_text())


def assert_off(detail):
    assert detail['error_code'] == 'PACKING_DAY_OFF'
    assert detail['message'] == 'This is not switched on yet.'
    assert detail['message_es'] == 'Esto todavía no está activado.'


@pytest.mark.parametrize("crumb,typed_lot", [(True, None), (True, "CASE-STAMP-TEST"), (False, None)])
def test_daily_pack_void_and_restore(client, actors, db_cursor, items, crumb, typed_lot):
    key = actors["floor"]["key"]
    source, target = items["batch"], items["finished"]
    if crumb:
        for product, size in [(source, 50), (target, 10)]:
            db_cursor.execute("UPDATE products SET name=%s||name, case_size_lb=%s WHERE id=%s",
                              (f"Graham Cracker Crumbs {size} LB ", size, product["id"]))
    else:
        db_cursor.execute("UPDATE products SET pack_format='bagged' WHERE id=%s", (target["id"],))
    db_cursor.execute("INSERT INTO lots(product_id,lot_code) VALUES (%s,'SECOND') RETURNING id", (source["id"],))
    second = db_cursor.fetchone()["id"]
    db_cursor.execute("INSERT INTO transactions(type) VALUES ('receive') RETURNING id")
    db_cursor.execute("INSERT INTO transaction_lines(transaction_id,product_id,lot_id,quantity_lb) VALUES (%s,%s,%s,100)",
                      (db_cursor.fetchone()["id"], source["id"], second))
    data = body("pack", items)
    day = data["occurred_at"][:10]
    ids = [source["lot_id"], second]
    if crumb:
        data.update(emptied_bags=[dict(lot_id=i, bags=1) for i in ids], cases=9)
        if typed_lot:
            data["target_lot_code"] = typed_lot
    else:
        data.update(source_lot_ids=ids, best_by="2030-06-01", undated=True)
    output_code = (typed_lot or source["lot_code"]) if crumb else day
    db_cursor.execute("INSERT INTO lots(product_id,lot_code) VALUES (%s,%s) RETURNING id", (target["id"], output_code))
    output_id = db_cursor.fetchone()["id"]
    db_cursor.execute("INSERT INTO transactions(type) VALUES ('receive') RETURNING id")
    db_cursor.execute("INSERT INTO transaction_lines(transaction_id,product_id,lot_id,quantity_lb) VALUES (%s,%s,%s,17)",
                      (db_cursor.fetchone()["id"], target["id"], output_id))

    def balances():
        lot_ids = ids + [output_id]
        db_cursor.execute("""SELECT l.lot_id, sum(l.quantity_lb) AS balance
            FROM ledger_current_transaction_lines l JOIN ledger_current_transactions t ON t.id=l.transaction_id
            WHERE l.lot_id=ANY(%s) AND t.effective_status='posted' GROUP BY l.lot_id""", (lot_ids,))
        return dict.fromkeys(lot_ids, 0) | {r["lot_id"]: float(r["balance"]) for r in db_cursor.fetchall()}

    before = balances()
    draft = prepare(client, "pack", data, key)
    assert not any(w['code']=='CASE_LOT_DIFFERS' for w in draft['warnings'])
    assert draft["can_commit"], draft
    result = commit(client, draft, key).json()
    assert result.get("output_lot_code") == output_code, result
    assert result["output_lot_id"] == output_id
    assert commit(client, draft, key).json()["replayed"]
    db_cursor.execute("SELECT lot_id,quantity_lb FROM transaction_lines WHERE transaction_id=%s", (result["transaction_id"],))
    lines = {r["lot_id"]: float(r["quantity_lb"]) for r in db_cursor.fetchall()}
    assert lines == {ids[0]: -50 if crumb else -5, second: -50 if crumb else -5,
                     result["output_lot_id"]: 90 if crumb else 10}
    after = balances()
    assert after == {lot_id: balance + lines.get(lot_id, 0) for lot_id, balance in before.items()}
    queries = ["day="+day] if crumb else ["day="+day, "day=2030-06-01", "undated=true"]

    def matching_packs(query):
        found = client.get("/entry/packed?"+query, headers=headers(key))
        assert found.status_code == 200, found.text
        return [r for r in found.json()["packs"] if r["receipt_number"] == result["receipt_number"]]

    for query in queries:
        row, = matching_packs(query)
        assert row["sources"] == [source["lot_code"], "SECOND"]
        assert row["details"] == result["daily_pack"]
        if crumb:
            assert row["details"]["loss_lb"] == 10
    owner = headers(actors["owner"]["key"])
    voided = client.post(f'/void/{result["transaction_id"]}', json={"reason": "Test count correction"}, headers=owner)
    assert voided.status_code == 200, voided.text
    assert balances() == before
    for query in queries:
        assert matching_packs(query) == []
    restored = client.post(f'/records/transactions/{result["transaction_id"]}/corrections',
                           json={"event_type": "restore", "reason": "Test correction undone"}, headers=owner)
    assert restored.status_code == 200, restored.text
    assert balances() == after
    for query in queries:
        row, = matching_packs(query)
        assert row["details"] == result["daily_pack"]


@pytest.mark.parametrize("cases", [4, 5, 90])
def test_crumb_cases_heavier_than_bags_need_acknowledgment(client, actors, db_cursor, items, cases):
    key = actors["floor"]["key"]
    source, target = items["batch"], items["finished"]
    for product, size in [(source, 50), (target, 10)]:
        db_cursor.execute("UPDATE products SET name=%s||name, case_size_lb=%s WHERE id=%s",
                          (f"Graham Cracker Crumbs {size} LB ", size, product["id"]))
    data = body("pack", items) | dict(cases=cases, emptied_bags=[dict(lot_id=source["lot_id"], bags=1)])
    draft = prepare(client, "pack", data, key)
    assert draft["can_commit"], draft
    warnings = [w for w in draft["warnings"] if w["code"] == "REPACK_OUTPUT_EXCEEDS_INPUT"]
    if cases > 5:
        assert warnings == [dict(code="REPACK_OUTPUT_EXCEEDS_INPUT", requires_ack=True,
                                 message="The cases weigh more than the bags emptied. Check the bag and case counts.",
                                 message_es="Las cajas pesan más que las bolsas vaciadas. Revisa las cantidades de bolsas y cajas.")]
        refused = commit(client, draft, key)
        assert refused.status_code == 409, refused.text
        assert refused.json()["detail"]["error_code"] == "WARNING_NOT_ACKNOWLEDGED"
        db_cursor.execute("SELECT count(*) AS n FROM transactions WHERE ticket_id=%s", (draft["ticket_id"],))
        assert db_cursor.fetchone()["n"] == 0
    else:
        assert warnings == []
    recorded = commit(client, draft, key, acknowledged_warnings=[w["code"] for w in warnings])
    assert recorded.status_code == 200, recorded.text
    db_cursor.execute("SELECT quantity_lb FROM transaction_lines WHERE transaction_id=%s ORDER BY quantity_lb",
                      (recorded.json()["transaction_id"],))
    assert [float(r["quantity_lb"]) for r in db_cursor.fetchall()] == [-50, cases * 10]


@pytest.mark.parametrize("fields,en,es", [
    (dict(emptied_bags=[dict(lot_id=0, bags=1)]),
     "Use emptied bags only for 50 lb graham crumbs packed into 10 lb cases.",
     "Usa bolsas vaciadas solo para migas de galleta graham de 50 lb empacadas en cajas de 10 lb."),
    (dict(best_by="2030-06-01"), "Choose a pouch product to record the printed date.",
     "Elige un producto en bolsa para registrar la fecha impresa."),
])
def test_pack_mode_refusals_are_bilingual(client, actors, items, fields, en, es):
    if "emptied_bags" in fields:
        fields = dict(emptied_bags=[dict(lot_id=items["batch"]["lot_id"], bags=1)])
    draft = prepare(client, "pack", body("pack", items) | fields, actors["floor"]["key"])
    assert not draft["can_commit"]
    assert draft["blockers"] == [dict(error_code="INVALID_PACK", code="INVALID_PACK", message=en, message_es=es)]


def test_packing_day_migration_pair_is_repeatable(db_cursor):
    for migration, expected in [(DOWN, False), (DOWN, False), (UP, True), (UP, True)]:
        db_cursor.execute(migration.read_text())
        assert packing_day.enabled(db_cursor) is expected


@pytest.mark.parametrize('typed_lot', [None, 'POUCH-STAMP-TEST'])
def test_off_pouch_keeps_main_lot_draft_posting_and_warnings(client, actors, db_cursor, items, packing_day_off, typed_lot):
    source, target = items['batch'], items['finished']
    db_cursor.execute("UPDATE products SET pack_format='bagged' WHERE id=%s", (target['id'],))
    data = body('pack', items)
    if typed_lot:
        data['target_lot_code'] = typed_lot
    # The unchanged shared core is main's Pack lot rule (typed code, else first source lot).
    expected = typed_lot or source['lot_code']
    draft = prepare(client, 'pack', data, actors['floor']['key'])
    assert draft['can_commit'], draft
    assert draft['draft']['output_lot_code'] == expected
    assert 'daily_pack' not in draft['draft']
    assert not any(w['code'] in ('REPACK_LOSS', 'REPACK_OUTPUT_EXCEEDS_INPUT') for w in draft['warnings'])
    result = commit(client, draft, actors['floor']['key'])
    assert result.status_code == 200, result.text
    assert result.json()['output_lot_code'] == expected
    assert 'daily_pack' not in result.json()
    db_cursor.execute("SELECT product_id,quantity_lb FROM transaction_lines WHERE transaction_id=%s ORDER BY quantity_lb",
                      (result.json()['transaction_id'],))
    assert [(r['product_id'], float(r['quantity_lb'])) for r in db_cursor.fetchall()] == [(source['id'], -10), (target['id'], 10)]


@pytest.mark.parametrize('field,value', [('best_by', '2030-06-01'), ('undated', True), ('undated', False),
                                       ('best_by', None), ('undated', None), ('emptied_bags', None),
                                       ('emptied_bags', 'bags'), ('partial_lots', []),
                                       ('specification', {'daily_pack': {'partial_lots': []}})])
def test_off_fields_are_refused_bilingually(client, actors, items, packing_day_off, field, value):
    if value == 'bags':
        value = [dict(lot_id=items['batch']['lot_id'], bags=1)]
    response = client.post('/pack/prepare', json=body('pack', items) | {field: value},
                           headers=headers(actors['floor']['key']))
    assert response.status_code == 409, response.text
    assert_off(response.json()['detail'])


@pytest.mark.parametrize('query', ['', '?day=2030-06-01', '?undated=true'])
def test_off_lookup_is_refused_bilingually(client, actors, packing_day_off, query):
    response = client.get('/entry/packed' + query, headers=headers(actors['floor']['key']))
    assert response.status_code == 409, response.text
    assert_off(response.json()['detail'])


@pytest.mark.parametrize('on', [False, True])
def test_pack_screen_gets_switch_from_existing_rules_response(client, actors, db_cursor, on):
    db_cursor.execute((UP if on else DOWN).read_text())
    response = client.get('/entry/lots?rules_only=true', headers=headers(actors['floor']['key']))
    assert response.status_code == 200, response.text
    assert response.json()['packing_day_available'] is on


def test_turning_off_refuses_a_prepared_daily_pack(client, actors, db_cursor, items):
    db_cursor.execute("UPDATE products SET pack_format='bagged' WHERE id=%s", (items['finished']['id'],))
    draft = prepare(client, 'pack', body('pack', items), actors['floor']['key'])
    assert draft['can_commit'], draft
    db_cursor.execute(DOWN.read_text())
    refused = commit(client, draft, actors['floor']['key'])
    assert refused.status_code == 409, refused.text
    assert refused.json()['detail']['error_code'] == 'TICKET_STALE'
    assert_off(refused.json()['detail']['blockers'][0])
    db_cursor.execute('SELECT count(*) AS n FROM transactions WHERE ticket_id=%s', (draft['ticket_id'],))
    assert db_cursor.fetchone()['n'] == 0


@pytest.mark.parametrize('path,mode', [('/pack', 'preview'), ('/pack', 'commit'),
                                       ('/pack/preview', 'preview'), ('/pack/commit', 'commit')])
@pytest.mark.parametrize('field,value', [('best_by', '2030-06-01'), ('undated', False), ('emptied_bags', None),
                                       ('partial_lots', []), ('specification', {'daily_pack': {'partial_lots': []}})])
def test_off_legacy_pack_routes_refuse_daily_fields(client, actors, db_cursor, items, packing_day_off, path, mode, field, value):
    data = dict(source_product=items['batch']['name'], target_product=items['finished']['name'], cases=2,
                mode=mode, **{field: value})
    db_cursor.execute('SELECT count(*) AS n FROM transactions')
    before = db_cursor.fetchone()['n']
    response = client.post(path, json=data, headers=headers(actors['owner']['key']))
    assert response.status_code == 409, response.text
    assert_off(response.json()['detail'])
    db_cursor.execute('SELECT count(*) AS n FROM transactions')
    assert db_cursor.fetchone()['n'] == before


@pytest.mark.parametrize('path', ['/pack', '/pack/preview', '/pack/commit'])
def test_on_legacy_pack_routes_keep_ignoring_extra_daily_fields(client, actors, items, path):
    data = dict(source_product=items['batch']['name'], target_product=items['finished']['name'], cases=2,
                best_by='2030-06-01', undated=True, emptied_bags=None)
    response = client.post(path, json=data, headers=headers(actors['owner']['key']))
    assert response.status_code == 200, response.text
    assert response.json()['output_lot_code'] == items['batch']['lot_code']
    assert 'daily_pack' not in response.json()


@pytest.mark.parametrize('turn_off', [False, True])
def test_open_bag_is_traced_until_finished(client, actors, db_cursor, items, turn_off):
    import main
    import lot_trace
    from lot_trace_backward import BackwardTrace

    key = actors["floor"]["key"]
    source, target = items["batch"], items["finished"]
    for product, size in [(source, 50), (target, 10)]:
        db_cursor.execute("UPDATE products SET name=%s||name, case_size_lb=%s WHERE id=%s",
                          (f"Graham Cracker Crumbs {size} LB ", size, product["id"]))
    lot_id = source["lot_id"]

    def pack(bags, cases):
        data = body("pack", items) | dict(cases=cases, emptied_bags=[dict(lot_id=lot_id, bags=bags)])
        draft = prepare(client, "pack", data, key)
        assert draft["can_commit"], draft
        codes = [w["code"] for w in draft["warnings"]]
        assert ("PARTIAL_CRUMB_BAG" in codes) == (bags == 0)
        ack = [w["code"] for w in draft["warnings"] if w.get("requires_ack")]
        result = commit(client, draft, key, acknowledged_warnings=ack)
        assert result.status_code == 200, result.text
        assert commit(client, draft, key, acknowledged_warnings=ack).json()["replayed"]
        return result.json()

    def check(source_lb, cases, links, *, lookup=True):
        db_cursor.execute("""SELECT l.lot_id,sum(l.quantity_lb) AS balance
            FROM ledger_current_transaction_lines l JOIN ledger_current_transactions t ON t.id=l.transaction_id
            WHERE l.lot_id=ANY(%s) AND t.effective_status='posted' GROUP BY l.lot_id""", ([lot_id, output],))
        balances = {r['lot_id']: float(r['balance']) for r in db_cursor.fetchall()}
        assert balances[lot_id] == source_lb and balances.get(output, 0) == cases * 10
        graph = lot_trace.forward(db_cursor, lot_id, main)
        assert {e['transaction_id']: e['quantity_used'] for e in graph['consumption']} == links
        for txn, qty in links.items():
            db_cursor.execute('SELECT * FROM ledger_current_transactions WHERE id=%s', (txn,))
            traced = main._trace_made_transaction(db_cursor, db_cursor.fetchone(), 0, set())
            assert [(i['lot_id'], i['quantity']) for i in traced['inputs']] == [(lot_id, qty)]
        if lookup:
            rows = client.get('/entry/packed?day='+opened['daily_pack']['day'], headers=headers(key)).json()['packs']
            assert (opened['receipt_number'] in {r['receipt_number'] for r in rows}) == (first in links)
        for tree in [main._trace_input_tree, BackwardTrace(main)._trace_input_tree]:
            origin = tree(db_cursor, dict(id=output))
            txs = origin['transactions'] if origin else []
            assert {t['transaction_id']: t['inputs'][0]['quantity'] for t in txs if t['inputs']} == links
            for t in txs:
                if not t['inputs']:
                    continue
                item, = t['inputs']
                assert item['lot_id'] == lot_id
                assert bool(item.get('trace_only')) == (item['quantity'] == 0)

    opened = pack(0, 2)
    assert opened['output_lot_code'] == source['lot_code']
    first, output = opened['transaction_id'], opened['output_lot_id']
    row, = [r for r in client.get('/entry/packed?day='+opened['daily_pack']['day'], headers=headers(key)).json()['packs']
            if r['receipt_number'] == opened['receipt_number']]
    assert row['sources'] == [source['lot_code']]
    check(100, 2, {first: 0})
    second = pack(1, 3)['transaction_id']
    check(50, 5, {first: 0, second: 50})
    owner = headers(actors['owner']['key'])
    for txn, remaining, cases, links in [(first, 50, 3, {second: 50}), (second, 100, 2, {first: 0})]:
        assert client.post(f'/void/{txn}', json={'reason': 'Test bag correction'}, headers=owner).status_code == 200
        check(remaining, cases, links)
        restored = client.post(f'/records/transactions/{txn}/corrections',
                               json={'event_type': 'restore', 'reason': 'Test bag restored'}, headers=owner)
        assert restored.status_code == 200, restored.text
        check(50, 5, {first: 0, second: 50})

    if turn_off:
        import reconciliation
        from datetime import datetime, timedelta, timezone
        now = datetime.now(timezone.utc)
        def recorded_partial():
            data = reconciliation.load_window(db_cursor, now-timedelta(days=1), now+timedelta(days=1), reconstruct=True)
            return next(t['partial_lots'] for t in data['transactions'] if t['id'] == first)
        assert recorded_partial() == [lot_id]
        db_cursor.execute('SELECT w.payload FROM write_tickets w JOIN transactions t ON t.ticket_id=w.id WHERE t.id=%s', (first,))
        facts = db_cursor.fetchone()['payload']
        assert facts['specification']['daily_pack']['partial_lots'] == [lot_id]
        db_cursor.execute(DOWN.read_text())
        # Michael, issue 472: after a switch-off the recorded link still shows in recall both
        # ways and in reconciliation; only new bag entries and the printed-date lookup stop.
        check(50, 5, {first: 0, second: 50}, lookup=False)
        assert recorded_partial() == [lot_id]
        again = client.post('/pack/prepare', headers=headers(key),
                            json=body("pack", items) | dict(cases=1, emptied_bags=[dict(lot_id=lot_id, bags=0)]))
        assert again.status_code == 409, again.text
        assert_off(again.json()['detail'])
        refused = client.get('/entry/packed?day='+opened['daily_pack']['day'], headers=headers(key))
        assert refused.status_code == 409
        assert_off(refused.json()['detail'])
        # Main's legacy ingredient-consumption recall already keeps 0 lb facts.
        db_cursor.execute('SELECT l.*,p.name AS product_name FROM lots l JOIN products p ON p.id=l.product_id WHERE l.id=%s', (lot_id,))
        legacy = main._trace_ingredient_backward(db_cursor, dict(db_cursor.fetchone()))
        assert any(r['lot_id'] == output and r['quantity_consumed'] == 0 for r in legacy['downstream_batches'])
        db_cursor.execute('SELECT w.payload FROM write_tickets w JOIN transactions t ON t.ticket_id=w.id WHERE t.id=%s', (first,))
        assert db_cursor.fetchone()['payload'] == facts
        db_cursor.execute(UP.read_text())
        assert recorded_partial() == [lot_id]
        check(50, 5, {first: 0, second: 50})


@pytest.mark.parametrize('path', ['/pack', '/pack/preview', '/pack/commit', '/pack/prepare'])
def test_off_refuses_zero_line_without_feature_fields(client, actors, db_cursor, items, packing_day_off, path):
    source, target = items['batch'], items['finished']
    if path.endswith('/prepare'):
        data = body('pack', items) | dict(lot_allocations=[dict(lot_id=source['lot_id'], quantity_lb=0)])
    else:
        data = dict(source_product=source['name'], target_product=target['name'], cases=2,
                    lot_allocations=[dict(lot_code=source['lot_code'], quantity_lb=0)])
    response = client.post(path, json=data, headers=headers(actors['owner']['key']))
    assert response.status_code == 409, response.text
    assert_off(response.json()['detail'])


def test_off_refuses_zero_bag_prepare_and_prepared_commit(client, actors, db_cursor, items):
    source, target = items['batch'], items['finished']
    for product, size in [(source, 50), (target, 10)]:
        db_cursor.execute('UPDATE products SET name=%s||name,case_size_lb=%s WHERE id=%s',
                          (f'Graham Cracker Crumbs {size} LB ', size, product['id']))
    data = body('pack', items) | dict(emptied_bags=[dict(lot_id=source['lot_id'], bags=0)])
    key = actors['floor']['key']
    draft = prepare(client, 'pack', data, key)
    assert draft['can_commit'], draft
    assert draft['draft']['daily_pack']['partial_lots'] == [source['lot_id']]
    db_cursor.execute(DOWN.read_text())
    tables = ('transactions', 'transaction_lines', 'ingredient_lot_consumption')
    def counts():
        result = []
        for table in tables:
            db_cursor.execute(f'SELECT count(*) AS n FROM {table}')
            result.append(db_cursor.fetchone()['n'])
        return result
    before = counts()
    refused = client.post('/pack/prepare', json=data, headers=headers(key))
    assert refused.status_code == 409, refused.text
    assert_off(refused.json()['detail'])
    refused = commit(client, draft, key, acknowledged_warnings=['REPACK_OUTPUT_EXCEEDS_INPUT'])
    assert refused.status_code == 409, refused.text
    assert refused.json()['detail']['error_code'] == 'TICKET_STALE'
    assert_off(refused.json()['detail']['blockers'][0])
    assert counts() == before


@pytest.mark.parametrize('on', [False, True])
def test_unsigned_zero_lines_stay_inert(client, actors, db_cursor, items, on):
    import main
    import lot_trace
    from lot_trace_backward import BackwardTrace
    source, target = items['batch'], items['finished']
    db_cursor.execute((UP if on else DOWN).read_text())
    db_cursor.execute("INSERT INTO lots(product_id,lot_code,entry_source) VALUES (%s,'UNSIGNED-ZERO','pack') RETURNING id", (target['id'],))
    output = db_cursor.fetchone()['id']
    db_cursor.execute("INSERT INTO transactions(type) VALUES ('pack') RETURNING id")
    txn = db_cursor.fetchone()['id']
    for product, lot, qty in [(source['id'], source['lot_id'], 0), (target['id'], output, 10)]:
        db_cursor.execute('INSERT INTO transaction_lines(transaction_id,product_id,lot_id,quantity_lb) VALUES (%s,%s,%s,%s)',
                          (txn, product, lot, qty))
    assert not lot_trace.forward(db_cursor, source['lot_id'], main)['consumption']
    for tree in [main._trace_input_tree, BackwardTrace(main)._trace_input_tree]:
        assert all(not t['inputs'] for t in tree(db_cursor, dict(id=output))['transactions'])
    db_cursor.execute('SELECT * FROM ledger_current_transactions WHERE id=%s', (txn,))
    assert not main._trace_made_transaction(db_cursor, db_cursor.fetchone(), 0, set())['inputs']


@pytest.mark.parametrize('on', [False, True])
def test_switch_precheck_preserves_normal_validation(client, actors, db_cursor, items, on):
    db_cursor.execute((UP if on else DOWN).read_text())
    key = headers(actors['owner']['key'])
    # This is ignored by the legacy model and forbidden by the ticket model on main.
    data = dict(source_product=items['batch']['name'], target_product=items['finished']['name'], cases=2, specification=1)
    assert client.post('/pack', json=data, headers=key).status_code == 200
    data = body('pack', items) | dict(specification=1)
    assert client.post('/pack/prepare', json=data, headers=key).status_code == 422
    assert client.post('/pack/prepare', content='not JSON', headers=key | {'Content-Type': 'application/json'}).status_code == 422
    if on:
        data = body('pack', items) | dict(partial_lots=[items['batch']['lot_id']])
        assert client.post('/pack/prepare', json=data, headers=key).status_code == 422
