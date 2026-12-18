"""Posted tickets, real stock and date lookup, including a failed printer."""
import pytest
from tests.test_write_tickets_part2 import actors, body, client, commit, headers, items, prepare

pytestmark = pytest.mark.db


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


def test_open_bag_is_traced_until_finished(client, actors, db_cursor, items):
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

    def check(source_lb, cases, links):
        db_cursor.execute("""SELECT l.lot_id,sum(l.quantity_lb) AS balance
            FROM ledger_current_transaction_lines l JOIN ledger_current_transactions t ON t.id=l.transaction_id
            WHERE l.lot_id=ANY(%s) AND t.effective_status='posted' GROUP BY l.lot_id""", ([lot_id, output],))
        balances = {r['lot_id']: float(r['balance']) for r in db_cursor.fetchall()}
        assert balances[lot_id] == source_lb and balances.get(output, 0) == cases * 10
        graph = lot_trace.forward(db_cursor, lot_id, main)
        assert {e['transaction_id']: e['quantity_used'] for e in graph['consumption']} == links
        for tree in [main._trace_input_tree, BackwardTrace(main)._trace_input_tree]:
            origin = tree(db_cursor, dict(id=output))
            txs = origin['transactions'] if origin else []
            assert {t['transaction_id']: t['inputs'][0]['quantity'] for t in txs} == links
            for t in txs:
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
