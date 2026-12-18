"""Confirm a shipped lot by the supplier lot number on the bag (owner, 2026-12-17, issue 386; migration 132).

Only on a shipment, only for a lot that is one supplier lot, and only while no other lot of
that product carries the number. It changes how the person proves the lot, never what is posted."""
from pathlib import Path
from uuid import uuid4

import pytest

import lot_confirmation
import supplier_codes
from tests.test_actor_attribution import client, actors
from tests.test_write_tickets import headers, commit, error, isolated_database
from tests.test_ship_tickets import shipping, storage, new_order, supplier_marked_lot, received

pytestmark = pytest.mark.db
ROOT = Path(__file__).resolve().parents[1]
UP = (ROOT / 'migrations/132_confirm_by_supplier_lot.sql').read_text()
DOWN = (ROOT / 'migrations/down/132_confirm_by_supplier_lot_down.sql').read_text()
NUMBER = '4471B'


@pytest.fixture
def migrated(db_cursor):
    db_cursor.execute((ROOT / 'migrations/090_make_lot_selection.sql').read_text())
    db_cursor.execute(UP)


@pytest.fixture
def bag(db_cursor, shipping):
    """One lot of bags sold as they arrived, with the supplier's number on file."""
    return supplier_marked_lot(db_cursor, shipping['products']['food'], 100, NUMBER)


def prepare(client, db_cursor, shipping, key, lot, method, value, action='standalone', qty=40, oid=None):
    chosen = [{'lot_id': lot['lot_id'], 'quantity_lb': qty}]
    body = {'bol_reference': 'BOL-132-' + uuid4().hex[:6],
            'lot_confirmations': [{'lot_id': lot['lot_id'], 'method': method, 'value': value}] if method else []}
    if action == 'order':
        oid = oid or new_order(client, shipping, key)
        db_cursor.execute('SELECT id FROM sales_order_lines WHERE sales_order_id=%s AND product_id=%s',
                          (oid, shipping['products']['food']))
        body['lines'] = [{'line_id': db_cursor.fetchone()['id'], 'quantity_lb': qty, 'lot_allocations': chosen}]
        path = f'/sales/orders/{oid}/ship/prepare'
    else:
        body.update(customer_id=shipping['customer'], order_reference='B54C', product_id=shipping['products']['food'],
                    quantity_lb=qty, lot_allocations=chosen)
        path = '/ship/prepare'
    return client.post(path, json=body, headers=headers(key))


def record(client, prepared, key):
    r = commit(client, prepared, key, acknowledged_warnings=[w['code'] for w in prepared.get('warnings') or []])
    assert r.status_code == 200, r.text
    return r.json()


def ledger(cur):
    cur.execute('SELECT (SELECT count(*) FROM transactions) AS transactions, (SELECT count(*) FROM transaction_lines) AS lines, '
                '(SELECT count(*) FROM transaction_lot_confirmations) AS confirmations, (SELECT count(*) FROM shipments) AS shipments')
    return dict(cur.fetchone())


def posting(cur, ticket_id):
    """What a shipment posted, without ids that differ from one shipment to the next."""
    cur.execute('''SELECT t.type, tl.lot_id, tl.product_id, tl.quantity_lb FROM transactions t
        JOIN transaction_lines tl ON tl.transaction_id=t.id WHERE t.ticket_id=%s ORDER BY tl.id''', (ticket_id,))
    return [dict(r) for r in cur.fetchall()]


def evidence(cur, ticket_id):
    cur.execute('''SELECT c.lot_id, c.method, c.value, c.matched_supplier_lot, c.actor_id, c.move_id
        FROM transaction_lot_confirmations c JOIN transactions t ON t.id=c.transaction_id WHERE t.ticket_id=%s''', (ticket_id,))
    return [dict(r) for r in cur.fetchall()]


def row(prepared, lot):
    return next(r for r in prepared['draft']['input_plan'] if r['lot_id'] == lot['lot_id'])


@pytest.mark.parametrize('action', ['standalone', 'order'])
def test_the_number_on_the_bag_confirms_the_lot_and_posts_exactly_as_the_full_code_does(client, db_cursor, shipping, actors, migrated, bag, action):
    key = actors['office']['key']
    oid = new_order(client, shipping, key) if action == 'order' else None
    plain = prepare(client, db_cursor, shipping, key, bag, None, None, action, oid=oid)
    assert plain.status_code == 200, plain.text
    assert row(plain.json(), bag)['supplier_lot_confirm'] is True and row(plain.json(), bag)['confirmed'] is False
    # Case and outer spaces do not matter; the number is the one on file.
    typed = prepare(client, db_cursor, shipping, key, bag, 'supplier_lot', '  4471b ', action, oid=oid)
    assert typed.status_code == 200, typed.text
    assert row(typed.json(), bag)['confirmed'] is True and typed.json()['can_commit'] is True
    by_number = record(client, typed.json(), key)
    first = typed.json()['ticket_id']
    assert [(l['type'], l['lot_id'], float(l['quantity_lb'])) for l in posting(db_cursor, first)] == [('ship', bag['lot_id'], -40.0)]
    assert evidence(db_cursor, first) == [{'lot_id': bag['lot_id'], 'method': 'supplier_lot', 'value': '4471b',
                                           'matched_supplier_lot': NUMBER, 'actor_id': actors['office']['id'], 'move_id': None}]
    assert by_number['success'] is True
    if action == 'order':
        return      # a second order for the same customer paper would only add duplicate warnings
    # The same shipment confirmed by the CNS lot code: the same lot, pounds and lines. Only the proof differs.
    by_code = prepare(client, db_cursor, shipping, key, bag, 'full_code', bag['lot_code'], action)
    assert by_code.status_code == 200, by_code.text
    record(client, by_code.json(), key)
    second = by_code.json()['ticket_id']
    assert posting(db_cursor, first) == posting(db_cursor, second) != []
    assert evidence(db_cursor, second) == [{'lot_id': bag['lot_id'], 'method': 'full_code', 'value': bag['lot_code'],
                                            'matched_supplier_lot': None, 'actor_id': actors['office']['id'], 'move_id': None}]


def second_with_stock(cur, pid, client, actors):
    supplier_marked_lot(cur, pid, 60, '4471b')


def second_without_stock(cur, pid, client, actors):
    cur.execute('INSERT INTO lots(product_id,lot_code,supplier_lot_code) VALUES(%s,%s,%s)', (pid, 'EMPTY-' + uuid4().hex[:8].upper(), NUMBER))


def second_on_a_list(cur, pid, client, actors):
    supplier_marked_lot(cur, pid, 60, None, lot_type='commingled', listed=('A-1', NUMBER))


def second_through_a_merge(cur, pid, client, actors):
    survivor, source = supplier_marked_lot(cur, pid, 60, 'OTHER-1'), supplier_marked_lot(cur, pid, 20, NUMBER)
    r = client.post('/admin/lots/merge', json={'source_lot_id': source['lot_id'], 'target_lot_id': survivor['lot_id'],
                                               'reason': 'B54C test: same pallet, two labels'}, headers=headers())
    assert r.status_code == 200, r.text


@pytest.mark.parametrize('second', [second_with_stock, second_without_stock, second_on_a_list, second_through_a_merge])
def test_a_number_on_two_lots_of_the_product_is_refused_and_not_offered(client, db_cursor, shipping, actors, migrated, bag, second):
    key, pid = actors['office']['key'], shipping['products']['food']
    second(db_cursor, pid, client, actors)
    before = ledger(db_cursor)
    r = prepare(client, db_cursor, shipping, key, bag, 'supplier_lot', NUMBER)
    error(r, 422, 'SUPPLIER_LOT_ON_SEVERAL_LOTS')
    detail = r.json()['detail']
    db_cursor.execute('SELECT name FROM products WHERE id=%s', (pid,))
    name = db_cursor.fetchone()['name']
    assert detail['message'] == f'Supplier lot number {NUMBER} is on more than one lot of {name}. Confirm with the lot code shown on the screen instead.'
    assert detail['message_es'] == f'El número de lote del proveedor {NUMBER} está en más de un lote de {name}. Confirma con el código de lote que aparece en la pantalla.'
    assert ledger(db_cursor) == before
    plain = prepare(client, db_cursor, shipping, key, bag, None, None)
    assert 'supplier_lot_confirm' not in row(plain.json(), bag)
    # The CNS lot code from the screen still confirms it.
    ok = prepare(client, db_cursor, shipping, key, bag, 'full_code', bag['lot_code'])
    assert ok.status_code == 200 and row(ok.json(), bag)['confirmed'] is True


def test_the_same_number_on_another_product_does_not_count_and_never_confirms(client, db_cursor, shipping, actors, migrated, bag):
    key = actors['office']['key']
    other = next(pid for name, pid in shipping['products'].items() if pid != shipping['products']['food'])
    supplier_marked_lot(db_cursor, other, 60, NUMBER)
    supplier_marked_lot(db_cursor, other, 60, 'ZZ-9')
    assert row(prepare(client, db_cursor, shipping, key, bag, None, None).json(), bag)['supplier_lot_confirm'] is True
    error(prepare(client, db_cursor, shipping, key, bag, 'supplier_lot', 'ZZ-9'), 422, 'LOT_CONFIRMATION_MISMATCH')
    assert prepare(client, db_cursor, shipping, key, bag, 'supplier_lot', NUMBER).status_code == 200


@pytest.mark.parametrize('typed', ['4471', '4471BB', '44 71B', 'UNKNOWN', 'N/A', 'MULTIPLE', 'No lot on label'])
def test_a_wrong_number_is_refused_like_a_wrong_lot_code(client, db_cursor, shipping, actors, migrated, bag, typed):
    key = actors['office']['key']
    before = ledger(db_cursor)
    wrong_code = prepare(client, db_cursor, shipping, key, bag, 'full_code', 'NOT-THIS-LOT')
    wrong_number = prepare(client, db_cursor, shipping, key, bag, 'supplier_lot', typed)
    error(wrong_code, 422, 'LOT_CONFIRMATION_MISMATCH')
    error(wrong_number, 422, 'LOT_CONFIRMATION_MISMATCH')
    assert set(wrong_number.json()['detail']) == set(wrong_code.json()['detail']) == {'error_code', 'message', 'message_es'}
    assert ledger(db_cursor) == before


def pooled(cur, pid, client, actors):
    return supplier_marked_lot(cur, pid, 100, None, lot_type='commingled', listed=(NUMBER, 'B-2')), NUMBER


def one_number_but_pooled(cur, pid, client, actors):
    return supplier_marked_lot(cur, pid, 100, None, lot_type='commingled', listed=(NUMBER,)), NUMBER


def no_lot_on_label(cur, pid, client, actors):
    return received(client, cur, pid, actors['owner']['key'], no_supplier_lot=True)[0], 'No lot on label'


def nothing_on_file(cur, pid, client, actors):
    return supplier_marked_lot(cur, pid, 100), NUMBER


def placeholder(cur, pid, client, actors):
    return supplier_marked_lot(cur, pid, 100, 'UNKNOWN'), 'UNKNOWN'


def older_word(cur, pid, client, actors):
    return supplier_marked_lot(cur, pid, 100, 'MULTIPLE'), 'MULTIPLE'


def phrase_stored(cur, pid, client, actors):
    return supplier_marked_lot(cur, pid, 100, 'No lot on label'), 'No lot on label'


def phrase_stored_other_spacing(cur, pid, client, actors):
    return supplier_marked_lot(cur, pid, 100, '  no   LOT on Label. '), 'no lot on label'


def phrase_stored_in_spanish(cur, pid, client, actors):
    return supplier_marked_lot(cur, pid, 100, 'Sin lote en la etiqueta'), 'sin lote en la etiqueta'


def receive_box_words_stored(cur, pid, client, actors):
    return supplier_marked_lot(cur, pid, 100, 'No supplier lot number found'), 'No supplier lot number found'


def merged_two_suppliers(cur, pid, client, actors):
    cur.execute('INSERT INTO suppliers(name) VALUES (%s),(%s) RETURNING id', ('B54C mill ' + uuid4().hex[:8], 'B54C trader ' + uuid4().hex[:8]))
    mill, trader = [r['id'] for r in cur.fetchall()]
    survivor = supplier_marked_lot(cur, pid, 100, NUMBER, supplier=mill)
    source = supplier_marked_lot(cur, pid, 20, NUMBER, supplier=trader)
    r = client.post('/admin/lots/merge', json={'source_lot_id': source['lot_id'], 'target_lot_id': survivor['lot_id'],
                                               'reason': 'B54C test: same pallet, two labels'}, headers=headers())
    assert r.status_code == 200, r.text
    return survivor, NUMBER


@pytest.mark.parametrize('make', [pooled, one_number_but_pooled, no_lot_on_label, nothing_on_file, placeholder, older_word, merged_two_suppliers,
                                  phrase_stored, phrase_stored_other_spacing, phrase_stored_in_spanish, receive_box_words_stored])
def test_a_lot_that_is_not_one_supplier_lot_is_never_confirmed_by_a_number(client, db_cursor, shipping, actors, migrated, make):
    key = actors['office']['key']
    lot, typed = make(db_cursor, shipping['products']['food'], client, actors)
    before = ledger(db_cursor)
    r = prepare(client, db_cursor, shipping, key, lot, 'supplier_lot', typed)
    error(r, 422, 'SUPPLIER_LOT_CONFIRMATION_NOT_ALLOWED')
    assert 'no single supplier lot number' in r.json()['detail']['message'] and 'no tiene un solo número' in r.json()['detail']['message_es']
    assert ledger(db_cursor) == before
    assert 'supplier_lot_confirm' not in row(prepare(client, db_cursor, shipping, key, lot, None, None).json(), lot)
    # The pick list of the Ship form never shows such words as a supplier lot number either.
    listed = client.get('/ship/lots', params={'product_id': shipping['products']['food']}, headers=headers(key)).json()['lots']
    assert next(l for l in listed if l['lot_id'] == lot['lot_id']).get('supplier_lot', {}).get('kind') in (None, 'pooled', 'no_lot')


def test_a_second_lot_that_appears_before_record_stops_the_shipment(client, db_cursor, shipping, actors, migrated, bag):
    key = actors['office']['key']
    p = prepare(client, db_cursor, shipping, key, bag, 'supplier_lot', NUMBER).json()
    supplier_marked_lot(db_cursor, shipping['products']['food'], 60, NUMBER)
    before = ledger(db_cursor)
    r = commit(client, p, key, acknowledged_warnings=[w['code'] for w in p.get('warnings') or []])
    error(r, 422, 'SUPPLIER_LOT_ON_SEVERAL_LOTS')
    assert ledger(db_cursor) == before
    db_cursor.execute('SELECT status FROM write_tickets WHERE id=%s', (p['ticket_id'],))
    assert db_cursor.fetchone()['status'] == 'prepared'       # like a wrong code: the draft stays for another proof
    # The CNS lot code, added at Record, still records the same draft.
    r = commit(client, p, key, acknowledged_warnings=[w['code'] for w in p.get('warnings') or []],
               lot_confirmations=[{'lot_id': bag['lot_id'], 'method': 'full_code', 'value': bag['lot_code']}])
    assert r.status_code == 200, r.text
    assert [e['method'] for e in evidence(db_cursor, p['ticket_id'])] == ['full_code']


def test_without_database_change_132_it_is_not_offered_and_is_refused(client, db_cursor, shipping, actors, bag):
    key = actors['office']['key']
    plain = prepare(client, db_cursor, shipping, key, bag, None, None)
    assert plain.status_code == 200 and 'supplier_lot_confirm' not in row(plain.json(), bag)
    before = ledger(db_cursor)
    r = prepare(client, db_cursor, shipping, key, bag, 'supplier_lot', NUMBER)
    assert r.status_code == 503 and r.json()['detail']['error_code'] == 'SUPPLIER_LOT_CONFIRMATION_UNAVAILABLE', r.text
    assert ledger(db_cursor) == before
    # Everything else is as today.
    ok = prepare(client, db_cursor, shipping, key, bag, 'full_code', bag['lot_code'])
    assert ok.status_code == 200, ok.text
    record(client, ok.json(), key)
    db_cursor.execute("SELECT method FROM transaction_lot_confirmations WHERE lot_id=%s", (bag['lot_id'],))
    assert [r['method'] for r in db_cursor.fetchall()] == ['full_code']


def test_only_a_shipment_takes_the_supplier_lot_number(client, db_cursor, shipping, actors, migrated, bag):
    key, pid = actors['office']['key'], shipping['products']['food']
    proof = [{'lot_id': bag['lot_id'], 'method': 'supplier_lot', 'value': NUMBER}]
    before = ledger(db_cursor)
    for path, body in (('/make/prepare', {'product_id': pid, 'batches': 1, 'lot_confirmations': proof}),
                       ('/pack/prepare', {'source_product_id': pid, 'target_product_id': pid, 'cases': 1, 'lot_confirmations': proof}),
                       (f'/lots/{bag["lot_id"]}/move/prepare', {'to_location': 'production', 'method': 'supplier_lot', 'value': NUMBER}),
                       ('/adjust/prepare', {'lot_id': bag['lot_id'], 'delta_lb': -1, 'reason_code': 'count_unknown', 'lot_confirmations': proof})):
        r = client.post(path, json=body, headers=headers(key))
        assert r.status_code == 422, (path, r.text)
        places = [str(e['loc']) for e in r.json()['detail']]
        assert places and all('lot_confirmations' in place or 'method' in place for place in places), (path, r.text)
    # Late proof at Record goes through the entry-wide request, which keeps today's methods.
    p = prepare(client, db_cursor, shipping, key, bag, None, None).json()
    assert commit(client, p, key, lot_confirmations=proof).status_code == 422
    assert ledger(db_cursor) == before
    # The shared check itself refuses the method anywhere but a shipment.
    with pytest.raises(Exception) as refused:
        lot_confirmation.verify(None, db_cursor, {'id': bag['lot_id'], 'product_id': pid, 'lot_code': bag['lot_code'], 'product_name': 'Crumbs'},
                                {'lot_id': bag['lot_id'], 'method': 'supplier_lot', 'value': NUMBER})
    assert refused.value.detail['error_code'] == 'SUPPLIER_LOT_CONFIRMATION_SHIP_ONLY'
    assert 'solo en un envío' in refused.value.detail['message_es']


def test_zero_stock_and_merged_lots_count_when_deciding_who_carries_a_number(client, db_cursor, shipping, actors, bag):
    pid = shipping['products']['food']
    assert supplier_codes.confirmable(db_cursor, [pid]).get(bag['lot_id']) == NUMBER
    assert supplier_codes.lots_carrying(db_cursor, pid, ' 4471b ') == 1
    db_cursor.execute('INSERT INTO lots(product_id,lot_code,supplier_lot_code) VALUES(%s,%s,%s)', (pid, 'EMPTY-' + uuid4().hex[:8].upper(), NUMBER))
    assert bag['lot_id'] not in supplier_codes.confirmable(db_cursor, [pid])
    assert supplier_codes.lots_carrying(db_cursor, pid, NUMBER) == 2


def test_database_change_132_reruns_and_its_undo_refuses_once_a_number_confirmed_a_shipment(client, db_cursor, shipping, actors, migrated, bag):
    key = actors['office']['key']
    db_cursor.execute(UP)       # safe to rerun
    db_cursor.execute(DOWN)     # nothing recorded yet: the undo restores the old table
    db_cursor.execute("SELECT count(*) AS n FROM information_schema.columns WHERE table_name='transaction_lot_confirmations' AND column_name='matched_supplier_lot'")
    assert db_cursor.fetchone()['n'] == 0 and not lot_confirmation.supplier_lot_live(db_cursor)
    db_cursor.execute(UP)
    record(client, prepare(client, db_cursor, shipping, key, bag, 'supplier_lot', NUMBER).json(), key)
    db_cursor.execute('SAVEPOINT undo')
    with pytest.raises(Exception, match='supplier_lot confirmations exist'):
        db_cursor.execute(DOWN)
    db_cursor.execute('ROLLBACK TO SAVEPOINT undo')
    assert lot_confirmation.supplier_lot_live(db_cursor)
    # The table itself keeps the two fields honest.
    for method, matched in (('full_code', NUMBER), ('full_code', ''), ('full_code', '   '), ('last4', ''),
                            ('supplier_lot', None), ('supplier_lot', ''), ('supplier_lot', '   ')):
        db_cursor.execute('SAVEPOINT bad')
        with pytest.raises(Exception, match='transaction_lot_confirmations_supplier_lot_check'):
            db_cursor.execute("INSERT INTO transactions(type) VALUES('ship') RETURNING id")
            db_cursor.execute('INSERT INTO transaction_lot_confirmations(transaction_id,lot_id,method,value,matched_supplier_lot) VALUES(%s,%s,%s,%s,%s)',
                              (db_cursor.fetchone()['id'], bag['lot_id'], method, 'X', matched))
        db_cursor.execute('ROLLBACK TO SAVEPOINT bad')


def test_the_gpt_schema_is_untouched_at_30_operations():
    text = (ROOT / 'openapi-gpt-v3.yaml').read_text()
    assert text.count('operationId:') == 30 and 'supplier_lot\n' not in text and "'supplier_lot'" not in text


# ── Locks: the number must still be on one lot when the shipment posts ─────────
def advisory_locks(cur):
    cur.execute("SELECT classid,objid,objsubid FROM pg_locks WHERE locktype='advisory' AND pid=pg_backend_pid() AND granted")
    return {(r['classid'], r['objid'], r['objsubid']) for r in cur.fetchall()}


def key_of(cur, statement):
    """The advisory lock a statement takes, as pg_locks shows it (run on a throwaway savepoint)."""
    before = advisory_locks(cur)
    cur.execute('SAVEPOINT key_of')
    cur.execute(statement)
    taken = advisory_locks(cur) - before
    cur.execute('ROLLBACK TO SAVEPOINT key_of')
    return taken


def test_only_a_shipment_confirmed_by_the_supplier_number_takes_the_new_locks(client, db_cursor, shipping, actors, migrated, bag):
    key = actors['office']['key']
    special = set().union(*(key_of(db_cursor, statement) for statement in lot_confirmation.RECORD_LOCKS))
    assert len(special) == 3 and (0, 1, 1) in special and (0, 2, 1) in special     # the receive and found locks, and the number-writes lock
    # An ordinary shipment, confirmed by the lot code, takes none of them at prepare or at Record.
    assert not advisory_locks(db_cursor) & special
    record(client, prepare(client, db_cursor, shipping, key, bag, 'full_code', bag['lot_code']).json(), key)
    assert not advisory_locks(db_cursor) & special
    # Nor does a draft that only offers the choice.
    assert prepare(client, db_cursor, shipping, key, bag, None, None).status_code == 200
    assert not advisory_locks(db_cursor) & special
    # The supplier number takes none at prepare (a first look) and all three at Record.
    p = prepare(client, db_cursor, shipping, key, bag, 'supplier_lot', NUMBER)
    assert p.status_code == 200 and not advisory_locks(db_cursor) & special
    record(client, p.json(), key)
    assert special <= advisory_locks(db_cursor)


def test_the_new_locks_come_before_any_row_lock_and_writers_take_theirs_first(db_cursor, shipping, migrated, bag):
    class Spy:
        def __init__(self, cur): self.cur, self.ran = cur, []
        def execute(self, statement, *args): self.ran.append(' '.join(str(statement).split())); return self.cur.execute(statement, *args)
        def __getattr__(self, name): return getattr(self.cur, name)
    spy = Spy(db_cursor)
    assert lot_confirmation.lock_for_supplier_lot_proof(spy, [{'method': 'supplier_lot'}]) is True
    assert spy.ran[1:] == list(lot_confirmation.RECORD_LOCKS)          # after the marker read: receive, found, number writes
    spy = Spy(db_cursor)
    assert lot_confirmation.lock_for_supplier_lot_proof(spy, [{'method': 'full_code'}, {'method': 'last4'}]) is False and spy.ran == []
    spy = Spy(db_cursor)
    lot_confirmation.lock_number_writes(spy)
    assert spy.ran[-1] == lot_confirmation.NUMBER_WRITES_LOCK
    # Without database change 132 nobody takes anything.
    db_cursor.execute("DELETE FROM migration_markers WHERE name='132_confirm_by_supplier_lot'")
    spy = Spy(db_cursor)
    lot_confirmation.lock_number_writes(spy)
    assert lot_confirmation.lock_for_supplier_lot_proof(spy, [{'method': 'supplier_lot'}]) is False
    assert not any('advisory' in statement for statement in spy.ran)
    # In the code, each writer takes its lock before its first row lock.
    import inspect, main, ship_tickets, supplier_lot_tickets
    assert 'if lock: a5.lock_for_supplier_lot_proof' in inspect.getsource(ship_tickets.validate)      # Record only
    assert supplier_lot_tickets_lock_only_at_record()
    for source, lock, row_lock in ((inspect.getsource(ship_tickets.validate), 'lock_for_supplier_lot_proof', 'load_order'),
                                   (inspect.getsource(supplier_lot_tickets.validate), 'lock_number_writes', 'FOR UPDATE'),
                                   (inspect.getsource(main.update_supplier_lot), 'lock_number_writes', 'FOR UPDATE'),
                                   (inspect.getsource(main.reassign_lot), 'lock_number_writes', 'FOR UPDATE'),
                                   (inspect.getsource(main.receive), 'pg_advisory_xact_lock(1)', "FROM lots WHERE id=%s FOR UPDATE")):
        assert 0 <= source.index(lock) < source.index(row_lock)


def supplier_lot_tickets_lock_only_at_record():
    import inspect, supplier_lot_tickets
    source = inspect.getsource(supplier_lot_tickets.validate)
    return 'if lock:' in source and source.index('if lock:') < source.index('lock_number_writes') < source.index('FOR UPDATE')


@pytest.fixture
def two_connections(isolated_database, monkeypatch):
    """A committed local database with real connections, one per request, for races."""
    from contextlib import contextmanager
    from hashlib import sha256
    import psycopg2
    from psycopg2.extras import RealDictCursor
    from fastapi.testclient import TestClient
    import main
    from tests.named_key import SEED_SQL
    from tests.test_ship_tickets import seed_shipping
    url = isolated_database
    try:
        keys = {role: 'b54c-' + role + '-' + uuid4().hex for role in ('office', 'floor')}
        with psycopg2.connect(url) as conn, conn.cursor(cursor_factory=RealDictCursor) as cur:
            cur.execute("SELECT to_regclass('migration_markers') IS NOT NULL AS there")
            if cur.fetchone()['there']:
                cur.execute("SELECT 1 FROM migration_markers WHERE name='132_confirm_by_supplier_lot'")
            if not cur.fetchone():           # the database is shared by this file's race tests: apply once
                cur.execute((ROOT / 'migrations/090_make_lot_selection.sql').read_text())
                cur.execute(UP)
            cur.execute(SEED_SQL)
            data = seed_shipping(cur)
            for role, key in keys.items():
                cur.execute('INSERT INTO actors(name,role,key_hash,active) VALUES(%s,%s,%s,true)',
                            ('B54C ' + role + ' ' + key[-6:], role, sha256(key.encode()).hexdigest()))
            data['bag'] = supplier_marked_lot(cur, data['products']['food'], 100, NUMBER)
            data['other_product'] = next(pid for pid in data['products'].values() if pid != data['products']['food'])

        @contextmanager
        def connection():
            conn = psycopg2.connect(url)
            try:
                with conn:
                    yield conn
            finally:
                conn.close()
        monkeypatch.setattr(main, 'get_db_connection', connection)
        main._reset_actor_cache()
        with TestClient(main.app) as http:
            yield {'http': http, 'url': url, 'keys': keys, 'data': data}
    finally:
        main._reset_actor_cache()


def held_record(world, monkeypatch, during):
    """Record a shipment confirmed by the supplier number; while it holds its locks, start `during`
    on another connection and wait until that one is blocked. Returns (shipment answer, other answer)."""
    import threading, time
    import psycopg2
    http, data, key = world['http'], world['data'], world['keys']['office']
    body = {'bol_reference': 'BOL-RACE-' + uuid4().hex[:6], 'customer_id': data['customer'], 'order_reference': 'B54C-RACE',
            'product_id': data['products']['food'], 'quantity_lb': 40,
            'lot_allocations': [{'lot_id': data['bag']['lot_id'], 'quantity_lb': 40}],
            'lot_confirmations': [{'lot_id': data['bag']['lot_id'], 'method': 'supplier_lot', 'value': NUMBER}]}
    r = http.post('/ship/prepare', json=body, headers=headers(key))
    assert r.status_code == 200, r.text
    p = r.json()
    reached, release, real = threading.Event(), threading.Event(), supplier_codes.lots_carrying

    def paused(cur, product_id, number):
        count = real(cur, product_id, number)        # the check itself, with the locks already held
        if not reached.is_set():                     # the first call is the Record's: requests run on worker threads
            reached.set()
            assert release.wait(30)
        return count
    monkeypatch.setattr(supplier_codes, 'lots_carrying', paused)
    out = {}
    record_thread = threading.Thread(name='record', target=lambda: out.update(
        record=commit(http, p, key, acknowledged_warnings=[w['code'] for w in p.get('warnings') or []])))
    record_thread.start()
    assert reached.wait(30), 'the Record never reached the number check'
    other = threading.Thread(name='other', target=lambda: out.update(other=during()))
    other.start()
    blocked = False
    with psycopg2.connect(world['url']) as watch, watch.cursor() as cur:
        deadline = time.time() + 20
        while time.time() < deadline and not blocked:
            cur.execute("SELECT count(*) FROM pg_locks WHERE locktype='advisory' AND NOT granted")
            blocked = cur.fetchone()[0] > 0
            time.sleep(0.05)
    still_running = other.is_alive()
    release.set()
    record_thread.join(30)
    other.join(30)
    assert not record_thread.is_alive() and not other.is_alive(), 'a writer never finished (deadlock or hang)'
    assert blocked and still_running, 'the other entry did not wait for the Record'
    monkeypatch.setattr(supplier_codes, 'lots_carrying', real)
    return out['record'], out['other'], body


def refused_next(world, body):
    again = world['http'].post('/ship/prepare', json=body | {'bol_reference': 'BOL-NEXT-' + uuid4().hex[:6]}, headers=headers(world['keys']['office']))
    error(again, 422, 'SUPPLIER_LOT_ON_SEVERAL_LOTS')


def test_a_receipt_of_a_new_lot_with_the_number_waits_for_the_record(two_connections, monkeypatch):
    world = two_connections
    http, data = world['http'], world['data']
    import psycopg2
    with psycopg2.connect(world['url']) as conn, conn.cursor() as cur:
        cur.execute('INSERT INTO suppliers(name) VALUES (%s) RETURNING id', ('B54C race supplier ' + uuid4().hex[:8],))
        supplier = cur.fetchone()[0]
    suffix = uuid4().hex[:10].upper()
    receipt = {'product_id': data['products']['food'], 'supplier_id': supplier, 'cases': 2, 'case_size_lb': 25.0,
               'bol_reference': 'B54C-' + suffix, 'lot_code': 'B54C-' + suffix, 'supplier_lot_code': NUMBER,
               'occurred_at': __import__('main').get_plant_now().isoformat()}
    r = http.post('/receive/prepare', json=receipt, headers=headers())
    assert r.status_code == 200, r.text
    draft = r.json()
    shipped, received_answer, body = held_record(world, monkeypatch, lambda: commit(
        http, draft, None, acknowledged_warnings=[w['code'] for w in draft.get('warnings') or []]))
    assert shipped.status_code == 200, shipped.text                 # the Record finished with the number still on one lot
    assert received_answer.status_code == 200, received_answer.text # then the receipt went through
    with psycopg2.connect(world['url']) as conn, conn.cursor() as cur:
        cur.execute("SELECT count(*) FROM transaction_lot_confirmations WHERE lot_id=%s AND method='supplier_lot'", (data['bag']['lot_id'],))
        assert cur.fetchone()[0] == 1
        cur.execute('SELECT count(*) FROM lots WHERE product_id=%s AND supplier_lot_code=%s', (data['products']['food'], NUMBER))
        assert cur.fetchone()[0] == 2
    refused_next(world, body)                                       # the next confirmation by that number is refused


def test_a_lot_moved_into_the_product_with_the_number_waits_for_the_record(two_connections, monkeypatch):
    world = two_connections
    http, data = world['http'], world['data']
    import psycopg2
    from psycopg2.extras import RealDictCursor
    with psycopg2.connect(world['url']) as conn, conn.cursor(cursor_factory=RealDictCursor) as cur:
        stray = supplier_marked_lot(cur, data['other_product'], 60, NUMBER)
    shipped, moved, body = held_record(world, monkeypatch, lambda: http.post(
        f"/lots/{stray['lot_id']}/reassign", json={'to_product_id': data['products']['food'], 'reason_code': 'data_entry_error'}, headers=headers()))
    assert shipped.status_code == 200, shipped.text
    assert moved.status_code == 200, moved.text
    with psycopg2.connect(world['url']) as conn, conn.cursor() as cur:
        cur.execute('SELECT product_id FROM lots WHERE id=%s', (stray['lot_id'],))
        assert cur.fetchone()[0] == data['products']['food']
    refused_next(world, body)


def test_an_identical_prepare_during_record_waits_and_nobody_is_aborted(two_connections, monkeypatch):
    """The Record holds its ticket row and has not yet taken the plant locks. The same person sends the same
    prepare again: it must only wait for the ticket row (it holds no plant lock), so both finish."""
    import threading, time
    import psycopg2
    import main
    world = two_connections
    http, data, key = world['http'], world['data'], world['keys']['office']
    body = {'bol_reference': 'BOL-SAME-' + uuid4().hex[:6], 'customer_id': data['customer'], 'order_reference': 'B54C-SAME',
            'product_id': data['products']['food'], 'quantity_lb': 10, 'occurred_at': main.get_plant_now().isoformat(),
            'lot_allocations': [{'lot_id': data['bag']['lot_id'], 'quantity_lb': 10}],
            'lot_confirmations': [{'lot_id': data['bag']['lot_id'], 'method': 'supplier_lot', 'value': NUMBER}]}
    r = http.post('/ship/prepare', json=body, headers=headers(key))
    assert r.status_code == 200, r.text
    p = r.json()
    reached, release, real = threading.Event(), threading.Event(), lot_confirmation.lock_for_supplier_lot_proof

    def paused(cur, confirmations):
        if not reached.is_set():                     # the Record's call: ticket row held, plant locks not yet
            reached.set()
            assert release.wait(30)
        return real(cur, confirmations)
    monkeypatch.setattr(lot_confirmation, 'lock_for_supplier_lot_proof', paused)
    out = {}

    def run(name, call):
        try:
            out[name] = call()
        except Exception as exc:                     # noqa: BLE001 - asserted on below
            out[name] = exc
    record_thread = threading.Thread(target=run, args=('record', lambda: commit(
        http, p, key, acknowledged_warnings=[w['code'] for w in p.get('warnings') or []])))
    record_thread.start()
    assert reached.wait(30), 'the Record never reached its locks'
    again = threading.Thread(target=run, args=('again', lambda: http.post('/ship/prepare', json=body, headers=headers(key))))
    again.start()
    waiting = False
    with psycopg2.connect(world['url']) as watch, watch.cursor() as cur:
        deadline = time.time() + 20
        while time.time() < deadline and not waiting:
            cur.execute("SELECT count(*) FROM pg_locks WHERE NOT granted")
            waiting = cur.fetchone()[0] > 0
            time.sleep(0.05)
        cur.execute("SELECT count(*) FROM pg_locks WHERE locktype='advisory' AND granted AND objid IN (1,2) AND classid=0")
        plant_locks_held = cur.fetchone()[0]
    release.set()
    record_thread.join(30)
    again.join(30)
    assert not record_thread.is_alive() and not again.is_alive(), 'a request never finished (deadlock or hang)'
    assert waiting and plant_locks_held == 0          # the prepare waits for the ticket row and holds no plant lock
    for name in ('record', 'again'):
        assert not isinstance(out[name], Exception), f'{name}: {out[name]!r}'
        assert 'deadlock' not in out[name].text.lower(), out[name].text
    assert out['record'].status_code == 200, out['record'].text
    assert out['again'].status_code == 200, out['again'].text
    with psycopg2.connect(world['url']) as conn, conn.cursor() as cur:
        cur.execute("SELECT count(*) FROM shipments s JOIN write_tickets t ON t.id=s.ticket_id WHERE t.id=%s", (p['ticket_id'],))
        assert cur.fetchone()[0] == 1
