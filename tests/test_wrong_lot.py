"""Wrong-lot corrections with both lots in one entry (migration 118, wrong_lot.py).
LOCAL test database only. Owner decisions of 2026-12-16."""
import json
from pathlib import Path
from uuid import uuid4

import pytest

import adjustment_alerts
import lot_trace
import main
import wrong_lot
from tests.test_actor_attribution import actors, client  # noqa: F401
from tests.test_adjust_destinations import MIGRATION as DESTINATIONS
from tests.test_trace_batch_input_tree import item, post
from tests.test_trusted_browsers import migrated, people  # noqa: F401
from tests.test_write_tickets import commit, error, headers
from tests.test_write_tickets_part2 import prepare  # noqa: F401

pytestmark = pytest.mark.db
ROOT = Path(__file__).resolve().parents[1]
NOTICES = ROOT / 'migrations/109_person_notices.sql'
MIGRATION = ROOT / 'migrations/118_wrong_lot_corrections.sql'
DOWN = ROOT / 'migrations/down/118_wrong_lot_corrections_down.sql'
WHY = 'Wrong tag was read at the mixer'


READ = {'X-API-Key': main.DASHBOARD_API_KEY}


def named(name):
    return {'X-FL-Person': name}


@pytest.fixture
def before_118(db_cursor, people, pre_098_contract, monkeypatch):
    """Production today: 096 and 109 on, 098 off, 118 not applied."""
    for name in ('RESEND_API_KEY', 'ALERT_EMAIL_TO'):
        monkeypatch.delenv(name, raising=False)
    db_cursor.execute(DESTINATIONS.read_text())
    db_cursor.execute(NOTICES.read_text())
    return people


@pytest.fixture
def on(db_cursor, before_118):
    db_cursor.execute(MIGRATION.read_text())
    return before_118


class World:
    """R: the lot recorded by mistake, used by `entry`. U: the lot really used, nothing recorded on it."""

    def __init__(self, cur, kind, used_tier='regular', attested_by=None):
        tag = uuid4().hex[:8].upper()
        self.cur, self.kind = cur, kind
        source = {'ingredient': 'received', 'batch': 'production_output', 'finished': 'pack_output'}[kind]
        self.r = item(cur, f'WL {kind} {tag}', kind, f'R-{tag}', source, supplier_lot=f'SR-{tag}')
        self.product = self.r[0]
        if used_tier != 'regular':
            for name in ('101_kosher_oats_guard.sql', '103_yoshon_receiving.sql'):
                cur.execute((ROOT / 'migrations' / name).read_text())
            cur.execute('UPDATE products SET kosher_controlled=true WHERE id=%s', (self.product,))
        cur.execute('''INSERT INTO lots(product_id,lot_code,entry_source,supplier_lot_code,kosher_tier,kosher_attested_by_actor_id,
                                        kosher_attested_at)
                       VALUES (%s,%s,%s,%s,%s,%s,CASE WHEN %s::int IS NULL THEN NULL ELSE now() END) RETURNING id''',
                    (self.product, f'U-{tag}', source, f'SU-{tag}', used_tier, attested_by, attested_by))
        self.u = (self.product, cur.fetchone()['id'])
        self.rc, self.uc = f'R-{tag}', f'U-{tag}'
        stock = {'ingredient': 'receive', 'batch': 'make', 'finished': 'pack'}[kind]
        for lot in (self.r, self.u):
            post(cur, stock, '2026-12-01 14:00', [(lot, 1000)])
        self.out = None
        if kind == 'finished':
            self.entry, _ = post(cur, 'ship', '2026-12-02 14:00', [(self.r, -300)], customer_name='Customer ' + tag)
        else:
            out = 'batch' if kind == 'ingredient' else 'finished'
            self.out = item(cur, f'WL out {tag}', out, f'OUT-{tag}', 'production_output' if out == 'batch' else 'pack_output')
            self.entry, _ = post(cur, 'make' if out == 'batch' else 'pack', '2026-12-02 14:00', [(self.r, -300), (self.out, 300)])
            cur.execute('INSERT INTO ingredient_lot_consumption(transaction_id,ingredient_product_id,ingredient_lot_id,quantity_lb) '
                        'VALUES (%s,%s,%s,300)', (self.entry, self.product, self.r[1]))
            self.shipped, _ = post(cur, 'ship', '2026-12-03 14:00', [(self.out, -100)], customer_name='Customer ' + tag)
        self.customer = 'Customer ' + tag

    def stock(self):
        return tuple(float(main.lot_on_hand(self.cur, lot[1])) for lot in (self.r, self.u))

    def body(self, side='recorded', lb=300, other=True, entry=True, **extra):
        mine, theirs = (self.r, self.u) if side == 'recorded' else (self.u, self.r)
        data = {'lot_id': mine[1], 'delta_lb': lb if side == 'recorded' else -lb, 'reason_code': 'wrong_lot', 'note': WHY}
        if other:
            data['other_lot_id'] = theirs[1]
        if entry:
            data['wrong_entry_id'] = self.entry
        return data | extra


@pytest.fixture(params=['ingredient', 'batch', 'finished'])
def world(request, db_cursor, on):
    return World(db_cursor, request.param)


@pytest.fixture
def ingredient(db_cursor, on):
    return World(db_cursor, 'ingredient')


def record(client, data, key):
    """No warning is acknowledged: nothing about a wrong-lot correction needs a tick."""
    prepared = prepare(client, 'adjust', data, key)
    assert prepared['can_commit'], prepared
    done = commit(client, prepared, key)
    assert done.status_code == 200, done.text
    return prepared, done.json()


def codes(prepared):
    return [w['code'] for w in prepared['warnings']]


def report(client, world, code, direction='forward', product=None):
    r = client.get('/dashboard/api/lot-report/' + code, params={'product_id': product or world.product, 'direction': direction},
                   headers=READ)
    assert r.status_code == 200, r.text
    return r.json()


def reviews(cur, txn):
    cur.execute("SELECT * FROM exceptions WHERE kind='WRONG_LOT_REVIEW' AND transaction_id=%s ORDER BY id", (txn,))
    return cur.fetchall()


def notices(cur, kind='wrong_lot_status'):
    cur.execute('SELECT * FROM notices WHERE kind=%s', (kind,))
    return cur.fetchall()


# ── One entry, both sides ──

@pytest.mark.parametrize('side', ['recorded', 'used'])
def test_both_sides_in_one_entry_from_either_lot(client, db_cursor, actors, world, side):
    key = actors['floor']['key']
    assert world.stock() == (700, 1000)
    prepared, done = record(client, world.body(side), key)
    assert codes(prepared) == ['WRONG_LOT_BOTH_SIDES']
    assert world.stock() == (1000, 700), 'only the split changes'
    db_cursor.execute('SELECT lot_id, quantity_lb FROM transaction_lines WHERE transaction_id=%s', (done['transaction_id'],))
    assert {r['lot_id']: float(r['quantity_lb']) for r in db_cursor.fetchall()} == {world.r[1]: 300, world.u[1]: -300}
    for said in (prepared['draft'], done):
        assert said['move'] == {'restored_lot_id': world.r[1], 'restored_lot_code': world.rc, 'restored_before_lb': 700,
                                'restored_after_lb': 1000, 'used_lot_id': world.u[1], 'used_lot_code': world.uc,
                                'used_before_lb': 1000, 'used_after_lb': 700, 'lb': 300}
        assert said['wrong_lot']['entry']['transaction_id'] == world.entry and said['wrong_lot']['review'] == []
    assert done['lot_id'] == world.r[1] and done['receipt_number']
    note = prepared['warnings'][0]
    assert 'Do not enter a separate correction for the other lot' in note['message'] and 'No registres otra corrección para el otro lote' in note['message_es']
    db_cursor.execute('SELECT * FROM wrong_lot_corrections WHERE transaction_id=%s', (done['transaction_id'],))
    row = db_cursor.fetchone()
    assert (row['recorded_lot_id'], row['used_lot_id'], float(row['quantity_lb']), row['entry_transaction_id']) == (
        world.r[1], world.u[1], 300, world.entry)
    assert reviews(db_cursor, done['transaction_id']) == [] and notices(db_cursor) == []


def test_the_list_of_recent_entries(client, db_cursor, actors, world):
    r = client.get('/entry/lots', params={'used_lot_id': world.r[1]}, headers=headers(actors['floor']['key']))
    assert r.status_code == 200, r.text
    [entry] = r.json()['entries']
    assert entry['transaction_id'] == world.entry and entry['quantity_lb'] == 300 and entry['date']
    if world.kind == 'finished':
        assert entry['customer_name'] == world.customer and world.customer in entry['label']
    else:
        assert entry['outputs'][0]['lot_id'] == world.out[1]
    assert client.get('/entry/lots', params={'used_lot_id': world.u[1]}, headers=headers(actors['floor']['key'])).json()['entries'] == []
    assert client.get('/entry/lots?rules_only=true', headers=READ).json()['wrong_lot_both_sides'] is True


# ── Never blocked ──

@pytest.mark.parametrize('side', ['recorded', 'used'])
def test_an_unknown_lot_or_entry_saves_and_goes_on_the_review_list(client, db_cursor, actors, ingredient, side):
    key = actors['floor']['key']
    prepared, done = record(client, ingredient.body(side, other=False, entry=False), key)
    assert codes(prepared) == ['WRONG_LOT_OTHER_LOT_UNKNOWN', 'WRONG_LOT_ENTRY_UNKNOWN']
    # One side only is possible here, and the note says what that does to the total.
    assert ingredient.stock() == ((1000, 1000) if side == 'recorded' else (700, 700)) and 'move' not in done
    said = prepared['warnings'][0]
    assert f'300 lb too {"high" if side == "recorded" else "low"}' in said['message'] and 'both lots' in said['message']
    assert ('de más' if side == 'recorded' else 'de menos') in said['message_es']
    [row] = reviews(db_cursor, done['transaction_id'])
    assert row['detail']['review'] == ['OTHER_LOT_UNKNOWN', 'ENTRY_UNKNOWN'] and row['detail']['message_es']
    assert row['owner_actor_id'] == on_actor(db_cursor, 'Arturo')
    # A note closes it for nobody: it shows the pounds until the correction is voided (Michael, 2026-12-16).
    assert '300 lb' in row['detail']['message'] and '300 lb' in row['detail']['message_es']
    body = {'resolution_kind': 'acknowledged', 'note': 'Asked the night shift, nobody knows'}
    assert client.post(f'/exceptions/{row["id"]}/resolve', json=body, headers=named('Luz')).status_code == 403
    for name in ('Arturo', 'Michael'):
        error(client.post(f'/exceptions/{row["id"]}/resolve', json=body, headers=named(name)), 409, 'WRONG_LOT_NEEDS_BOTH_LOTS')
        shown = client.get('/exceptions', params={'kind': 'WRONG_LOT_REVIEW'}, headers=named(name)).json()['exceptions']
        assert [e['allowed_actions'] for e in shown if e['id'] == row['id']] == [[]]
    event(db_cursor, done['transaction_id'], 'void')
    assert [(r['status'], r['resolution_kind']) for r in reviews(db_cursor, done['transaction_id'])] == [('resolved', 'voided')]
    assert ingredient.stock() == (700, 1000)


def on_actor(cur, name):
    cur.execute('SELECT actor_id FROM person_choices WHERE display_name=%s', (name,))
    return cur.fetchone()['actor_id']


def test_below_zero_saves_and_opens_a_shortage(client, db_cursor, actors, ingredient):
    post(db_cursor, 'ship', '2026-12-04 14:00', [(ingredient.u, -900)])
    prepared, done = record(client, ingredient.body(), actors['floor']['key'])
    assert 'WRONG_LOT_SHORTAGE' in codes(prepared)
    assert ingredient.stock() == (1000, -200)
    db_cursor.execute("SELECT * FROM exceptions WHERE kind='SHORTAGE' AND lot_id=%s AND status='open'", (ingredient.u[1],))
    [short] = db_cursor.fetchall()
    assert short['transaction_id'] == done['transaction_id'] and done['wrong_lot']['shortage_exception_ids'] == [short['id']]


def test_an_open_shortage_on_the_recorded_lot_does_not_block(client, db_cursor, actors, ingredient):
    import exceptions_enforcement
    post(db_cursor, 'ship', '2026-12-04 14:00', [(ingredient.r, -800)])
    exceptions_enforcement.record_shortages(db_cursor, ingredient.entry, [dict(
        product_id=ingredient.product, lot_id=ingredient.r[1], short_lb=100, needed_lb=800, on_hand_lb=700, balance_after_lb=-100)],
        ticket_id=None, receipt_number=None, action='ship', actor_id=actors['floor']['id'])
    key = actors['floor']['key']
    plain = {'lot_id': ingredient.r[1], 'delta_lb': 300, 'reason_code': 'data_entry_error', 'note': WHY}
    error(client.post('/adjust/prepare', json=plain, headers=headers(key)), 409, 'SHORTAGE_OPEN_RESOLVE_INSTEAD')
    record(client, ingredient.body(), key)
    assert ingredient.stock() == (200, 700)


def test_two_kinds_of_lot_save_go_on_michaels_list_and_place_no_hold(client, db_cursor, actors, on):
    ingredient = World(db_cursor, 'ingredient', 'extra_kosher', actors['owner']['id'])
    prepared, done = record(client, ingredient.body(), actors['floor']['key'])
    assert codes(prepared) == ['WRONG_LOT_BOTH_SIDES', 'WRONG_LOT_STATUS_DIFFERS']
    [row] = reviews(db_cursor, done['transaction_id'])
    assert row['detail']['review'] == ['STATUS_DIFFERS'] and row['owner_actor_id'] == on_actor(db_cursor, 'Michael')
    [notice] = notices(db_cursor)
    assert ingredient.uc in json.dumps(dict(notice), default=str)
    db_cursor.execute("SELECT to_regclass('lot_holds') AS t")
    if db_cursor.fetchone()['t']:
        db_cursor.execute('SELECT count(*) AS n FROM lot_holds WHERE lot_id=ANY(%s)', ([ingredient.r[1], ingredient.u[1], ingredient.out[1]],))
        assert db_cursor.fetchone()['n'] == 0
    body = {'resolution_kind': 'acknowledged', 'note': 'Checked the batch with the rabbi'}
    assert client.post(f'/exceptions/{row["id"]}/resolve', json=body, headers=named('Arturo')).status_code == 403
    assert client.post(f'/exceptions/{row["id"]}/resolve', json=body, headers=named('Michael')).status_code == 200


def test_what_is_refused(client, db_cursor, actors, ingredient):
    key = headers(actors['floor']['key'])
    other = World(db_cursor, 'ingredient')
    ask = lambda **change: client.post('/adjust/prepare', json=ingredient.body() | change, headers=key)
    error(ask(other_lot_id=ingredient.r[1]), 422, 'WRONG_LOT_OTHER_LOT')
    error(ask(other_lot_id=other.u[1]), 422, 'WRONG_LOT_OTHER_LOT')
    error(ask(wrong_entry_id=other.entry), 409, 'WRONG_LOT_ENTRY')
    error(ask(reason_code='data_entry_error'), 422, 'WRONG_LOT_ONLY')


# ── Recall searches ──

def edge_set(graph):
    return {(e['source_lot_id'], e['lot_id'], e['transaction_id'], bool(e.get('corrected'))) for e in graph['consumption']}


@pytest.mark.parametrize('side', ['recorded', 'used'])
def test_recall_with_the_entry_chosen(client, db_cursor, actors, world, side):
    old = {code: report(client, world, code) for code in (world.rc, world.uc)}
    _, done = record(client, world.body(side), actors['floor']['key'])
    number = done['receipt_number']
    used, recorded = report(client, world, world.uc), report(client, world, world.rc)
    for doc in (used, recorded):
        [c] = doc['wrong_lot_corrections']
        assert c['link'] == 'corrected' and c['receipt_number'] == number and c['entry']['transaction_id'] == world.entry
        assert world.rc in c['label'] and world.uc in c['label'] and 'CORRECTED' in c['label'] and 'CORREGIDO' in c['label_es']
        assert not any(n.get('possible') for n in doc['forward_trace']['lots'])
    # Nothing that showed before is gone.
    assert edge_set(old[world.rc]['forward_trace']) <= edge_set(recorded['forward_trace'])
    assert recorded['total_shipped_lb'] == old[world.rc]['total_shipped_lb']
    assert used['total_shipped_lb'] == old[world.uc]['total_shipped_lb'] == 0
    if world.kind == 'finished':
        [really] = used['customer_shipments']
        assert (really['transaction_id'], really['quantity_lb'], really['corrected'], really['customer_name']) == (
            world.entry, 300, True, world.customer)
        [first] = recorded['customer_shipments']
        assert first['transaction_id'] == world.entry and first['wrong_lot'][0]['other_lot']['lot_id'] == world.u[1]
        return
    assert (world.u[1], world.out[1], world.entry, True) in edge_set(used['forward_trace'])
    nodes = {n['lot_id']: n for n in used['forward_trace']['lots']}
    assert set(nodes) == {world.u[1], world.out[1]}
    assert nodes[world.out[1]]['shipments'][0]['customer_name'] == world.customer, 'on to the customer'
    [edge] = [e for e in recorded['forward_trace']['consumption'] if e['transaction_id'] == world.entry]
    assert edge['wrong_lot'][0]['other_lot']['lot_code'] == world.uc
    # Backward from the batch: the recorded lot stays, the really used lot stands next to it.
    back = report(client, world, f'OUT-{world.rc[2:]}', 'backward', world.out[0])
    [node] = back['input_tree']['transactions'][0]['inputs']
    assert node['lot_id'] == world.r[1]
    [other] = node['other_lots']
    assert (other['lot_id'], other['link'], other['corrected_lb']) == (world.u[1], 'corrected', 300)
    assert [c['receipt_number'] for c in back['wrong_lot_corrections']] == [number]


def test_recall_with_not_sure(client, db_cursor, actors, world):
    prepared, done = record(client, world.body(entry=False), actors['floor']['key'])
    assert codes(prepared) == ['WRONG_LOT_BOTH_SIDES', 'WRONG_LOT_ENTRY_UNKNOWN']
    assert len(reviews(db_cursor, done['transaction_id'])) == 1
    for code, start, linked in ((world.uc, world.u, world.r), (world.rc, world.r, world.u)):
        doc = report(client, world, code)
        [c] = doc['wrong_lot_corrections']
        assert c['link'] == 'possible' and 'POSSIBLE' in c['label'] and 'POSIBLE' in c['label_es']
        nodes = {n['lot_id']: n for n in doc['forward_trace']['lots']}
        assert nodes[linked[1]]['possible'] is True and 'possible' not in nodes[start[1]]
        if world.out:
            assert nodes[world.out[1]].get('possible', False) is (start is world.u)
    if world.out:
        back = report(client, world, f'OUT-{world.rc[2:]}', 'backward', world.out[0])
        [node] = back['input_tree']['transactions'][0]['inputs']
        assert [(o['lot_id'], o['link']) for o in node['other_lots']] == [(world.u[1], 'possible')]
    else:
        back = report(client, world, world.rc, 'backward')
        assert [p['lot_id'] for p in back['possible_lots']] == [world.u[1]]


@pytest.mark.parametrize('chosen', [True, False])
def test_every_other_lookup_names_both_lots(client, db_cursor, actors, world, chosen):
    params = {'product_id': world.product}
    paths = [f'/trace/{kind}/{code}' for kind in ('batch', 'ingredient') for code in (world.rc, world.uc)] + [
        f'/trace/supplier-lot/S{code}' for code in (world.rc, world.uc)]
    before = {p: client.get(p, params=params, headers=READ).json() for p in paths}
    assert not any('wrong_lot_corrections' in doc for doc in before.values())
    record(client, world.body(entry=chosen), actors['floor']['key'])
    for path in paths:
        doc = client.get(path, params=params, headers=READ).json()
        [c] = doc.pop('wrong_lot_corrections')
        assert c['link'] == ('corrected' if chosen else 'possible') and world.rc in c['label'] and world.uc in c['label']
        possible = doc.pop('possible_lots', [])
        assert len(possible) == (0 if chosen else 1)
        # On to the customer from either lot, marked; the recorded figures themselves stay as they were.
        affected = doc.pop('affected_shipments')
        assert world.customer in [s['customer_name'] for s in affected]
        from_used = path.rsplit('/', 1)[1].endswith(world.uc)
        marks = {s['link'] for s in affected} | {b['link'] for b in doc.pop('affected_batches')}
        if from_used:
            assert ('corrected' if chosen else 'possible') in marks
        for key in ('downstream_batches', 'direct_shipments', 'used_in_batches', 'customer_shipments', 'total_shipped_lb'):
            assert doc.get(key) == before[path].get(key)
    lots = client.get(f'/dashboard/api/inventory/{world.product}/lot-history', headers=READ).json()['lots']
    assert {l['lot_id']: l['wrong_lot'][0]['role'] for l in lots} == {world.r[1]: 'recorded', world.u[1]: 'used'}
    if world.out:
        doc = client.get(f'/trace/batch/OUT-{world.rc[2:]}', params={'product_id': world.out[0]}, headers=READ).json()
        assert len(doc['wrong_lot_corrections']) == 1 and doc['input_tree']['transactions'][0]['inputs'][0]['other_lots']
        day = client.get('/dashboard/api/production/trace', params={'lot_id': world.out[1]}, headers=READ) if world.kind == 'ingredient' else \
            client.get('/dashboard/api/production/trace', params={'product_id': world.out[0], 'kind': 'pack',
                                                                  'start_date': '2026-12-02', 'end_date': '2026-12-02'}, headers=READ)
        [used] = day.json()['transactions'][0]['consumed']
        assert used['wrong_lot'][0]['other_lot']['lot_code'] == world.uc


def test_a_chosen_entry_leaves_the_other_batches_of_that_lot_alone(client, db_cursor, actors, ingredient):
    other = item(db_cursor, 'WL second ' + ingredient.rc, 'batch', 'SECOND-' + ingredient.rc, 'production_output')
    second, _ = post(db_cursor, 'make', '2026-12-05 14:00', [(ingredient.r, -50), (other, 50)])
    record(client, ingredient.body(), actors['floor']['key'])
    doc = report(client, ingredient, ingredient.uc)
    assert other[1] not in {n['lot_id'] for n in doc['forward_trace']['lots']}
    edges = {e['transaction_id']: e for e in report(client, ingredient, ingredient.rc)['forward_trace']['consumption']}
    assert 'wrong_lot' in edges[ingredient.entry] and 'wrong_lot' not in edges[second]


def test_the_unknown_lot_is_said_on_the_known_one(client, db_cursor, actors, ingredient):
    record(client, ingredient.body(other=False), actors['floor']['key'])
    doc = report(client, ingredient, ingredient.rc)
    [c] = doc['wrong_lot_corrections']
    assert c['link'] == 'other_lot_unknown' and c['used_lot'] is None and 'OTHER LOT NOT KNOWN' in c['label']
    assert report(client, ingredient, ingredient.uc).get('wrong_lot_corrections') is None


def test_a_hold_is_never_widened_by_a_correction(client, db_cursor, actors, ingredient):
    record(client, ingredient.body(entry=False), actors['floor']['key'])
    plain = lot_trace.forward(db_cursor, ingredient.u[1], main, corrections=False)
    assert [n['lot_id'] for n in plain['lots']] == [ingredient.u[1]] and 'wrong_lot_corrections' not in plain


# ── Void ──

def test_voiding_undoes_both_sides_the_link_and_the_review_item(client, db_cursor, actors, world):
    old = report(client, world, world.uc)
    _, done = record(client, world.body(entry=False), actors['floor']['key'])
    txn = done['transaction_id']
    void = client.post(f'/void/{txn}', json={'reason': 'data_entry_error'}, headers=headers(actors['owner']['key']))
    assert void.status_code == 200, void.text
    assert world.stock() == (700, 1000)
    assert report(client, world, world.uc) == old
    [row] = reviews(db_cursor, txn)
    assert (row['status'], row['resolution_kind']) == ('resolved', 'voided')
    # Restored: both sides, the link and the question come back together.
    main._append_transaction_correction(db_cursor, txn, 'restore', 'voided by mistake', None, 'test')
    assert world.stock() == (1000, 700) and len(report(client, world, world.uc)['wrong_lot_corrections']) == 1
    assert [r['status'] for r in reviews(db_cursor, txn)] == ['resolved', 'open']


def test_voiding_the_corrected_batch_asks_somebody_to_look(client, db_cursor, actors, ingredient):
    _, done = record(client, ingredient.body(), actors['floor']['key'])
    main._append_transaction_correction(db_cursor, ingredient.entry, 'void', 'entered twice', None, 'test')
    [row] = reviews(db_cursor, done['transaction_id'])
    assert row['status'] == 'open' and row['detail']['review'] == ['ENTRY_VOIDED']
    doc = report(client, ingredient, ingredient.uc)
    assert doc['wrong_lot_corrections'][0]['link'] == 'possible' and doc['wrong_lot_corrections'][0]['entry_voided'] is True


# ── The weekly view, the highlight and the email ──

def test_weekly_view_once_and_one_email_over_500(client, db_cursor, actors, ingredient):
    _, done = record(client, ingredient.body(lb=600), actors['floor']['key'])
    week = client.get('/reports/weekly', headers=named('Michael'))
    assert week.status_code == 200, week.text
    rows = [r for r in week.json()['rows'] if done['receipt_number'] in json.dumps(r)]
    assert len(rows) == 1, rows
    said = json.dumps(rows[0], ensure_ascii=False)
    assert ingredient.uc in said and 'OVER_500_LB' in said and 'Corrected entry' in said and 'Entrada corregida' in said
    db_cursor.execute('SELECT * FROM adjustment_alerts WHERE transaction_id=%s', (done['transaction_id'],))
    [alert] = db_cursor.fetchall()
    mail = adjustment_alerts.compose(adjustment_alerts.facts(db_cursor, alert, {}), {})
    assert f'600 lb back to lot {ingredient.rc}, taken from lot {ingredient.uc}' in mail['text']
    assert 'total stock did not change' in mail['text'] and 'added' not in mail['text']
    day = client.get('/reports/shift-summary', headers=headers(main.API_KEY))
    assert day.status_code == 200 and day.text.count('Wrong-lot move: 600') >= 1


# ── The second half ──

@pytest.mark.parametrize('lot,delta,reason', [('u', -300, 'wrong_lot'), ('r', 300, 'wrong_lot'), ('u', -300, 'data_entry_error')])
def test_the_second_half_warns_and_never_blocks(client, db_cursor, actors, ingredient, lot, delta, reason):
    key = actors['floor']['key']
    _, first = record(client, ingredient.body(), key)
    data = {'lot_id': getattr(ingredient, lot)[1], 'delta_lb': delta, 'reason_code': reason, 'note': WHY}
    prepared, done = record(client, data, key)           # commits without any tick
    [warning] = [w for w in prepared['warnings'] if w['code'] == 'WRONG_LOT_ALREADY_BOTH_SIDES']
    assert first['receipt_number'] in warning['message'] and 'BOTH sides' in warning['message']
    assert 'LOS DOS lados' in warning['message_es'] and warning['requires_ack'] is False
    assert 'POSSIBLE_DUPLICATE' not in codes(prepared)
    assert done['transaction_id'] != first['transaction_id']


def test_the_second_half_warning_stays_out_of_other_entries(client, db_cursor, actors, ingredient):
    key = actors['floor']['key']
    _, first = record(client, ingredient.body(), key)
    other = {'lot_id': ingredient.u[1], 'delta_lb': -299, 'reason_code': 'data_entry_error', 'note': WHY}
    assert 'WRONG_LOT_ALREADY_BOTH_SIDES' not in codes(prepare(client, 'adjust', other, key))
    main._append_transaction_correction(db_cursor, first['transaction_id'], 'void', 'test', None, 'test')
    assert 'WRONG_LOT_ALREADY_BOTH_SIDES' not in codes(prepare(client, 'adjust', other | {'delta_lb': -300}, key))


@pytest.mark.parametrize('hours,warned', [(23.9, True), (24.1, False)])
def test_the_warning_lasts_24_hours(client, db_cursor, ingredient, hours, warned):
    db_cursor.execute('ALTER TABLE transactions DISABLE TRIGGER trg_transactions_created_at')    # rolled back with the test
    db_cursor.execute("SELECT clock_timestamp()-%s*interval '1 hour' AS at", (hours,))
    both, _ = post(db_cursor, 'adjust', '2026-12-08 14:00', [(ingredient.r, 300), (ingredient.u, -300)],
                   created_at=db_cursor.fetchone()['at'])
    link(db_cursor, ingredient, both)
    assert bool(wrong_lot.second_half(db_cursor, ingredient.product, ingredient.u[1], -300)) is warned


def link(cur, world, txn, recorded=None, used=None, lb=300, entry=None):
    cur.execute('''INSERT INTO wrong_lot_corrections(transaction_id,product_id,recorded_lot_id,used_lot_id,quantity_lb,entry_transaction_id)
                   VALUES (%s,%s,%s,%s,%s,%s)''', (txn, world.product, (recorded or world.r)[1], (used or world.u)[1], lb, entry))


def test_two_drafts_at_once_still_get_the_warning(client, db_cursor, actors, ingredient):
    """Both drafts were made before either was recorded: the receipt of the second one says it."""
    key = actors['floor']['key']
    late = {'lot_id': ingredient.u[1], 'delta_lb': -300, 'reason_code': 'data_entry_error', 'note': WHY}
    draft = prepare(client, 'adjust', late, key)
    assert 'WRONG_LOT_ALREADY_BOTH_SIDES' not in codes(draft)
    _, first = record(client, ingredient.body(), key)
    # The draft made earlier still records; its answer names the first receipt and says to void.
    late_commit = commit(client, draft, key)
    assert late_commit.status_code == 200, late_commit.text
    done = late_commit.json()
    [warning] = done['warnings']
    assert warning['code'] == 'WRONG_LOT_ALREADY_BOTH_SIDES' and first['receipt_number'] in warning['message']
    assert 'void it' in warning['message'] and 'anúlala' in warning['message_es']


def test_an_entry_voided_since_it_was_picked_never_blocks(client, db_cursor, actors, ingredient):
    main._append_transaction_correction(db_cursor, ingredient.entry, 'void', 'entered twice', None, 'test')
    prepared, done = record(client, ingredient.body(), actors['floor']['key'])
    assert codes(prepared) == ['WRONG_LOT_BOTH_SIDES', 'WRONG_LOT_ENTRY_VOIDED']
    [row] = reviews(db_cursor, done['transaction_id'])
    assert row['detail']['review'] == ['ENTRY_VOIDED']
    assert report(client, ingredient, ingredient.uc)['wrong_lot_corrections'][0]['link'] == 'possible'
    # Restored: the question closes by itself, and the recall names the batch again.
    main._append_transaction_correction(db_cursor, ingredient.entry, 'restore', 'was right', None, 'test')
    assert [r['status'] for r in reviews(db_cursor, done['transaction_id'])] == ['resolved']
    assert report(client, ingredient, ingredient.uc)['wrong_lot_corrections'][0]['link'] == 'corrected'


def test_a_lot_corrected_again_is_followed_in_both_directions(client, db_cursor, actors, ingredient):
    """R was recorded, U was really used, and later U turned out to be C with the batch not known."""
    key = actors['floor']['key']
    db_cursor.execute("INSERT INTO lots(product_id,lot_code,entry_source) VALUES (%s,%s,'received') RETURNING id",
                      (ingredient.product, 'C' + ingredient.uc[1:]))
    c = (ingredient.product, db_cursor.fetchone()['id'])
    post(db_cursor, 'receive', '2026-12-01 14:00', [(c, 1000)])
    record(client, ingredient.body(), key)
    record(client, {'lot_id': ingredient.u[1], 'delta_lb': 300, 'reason_code': 'wrong_lot', 'note': WHY, 'other_lot_id': c[1]}, key)
    back = report(client, ingredient, f'OUT-{ingredient.rc[2:]}', 'backward', ingredient.out[0])
    assert [(o['lot_id'], o['link']) for o in back['input_tree']['transactions'][0]['inputs'][0]['other_lots']] == [
        (ingredient.u[1], 'corrected'), (c[1], 'possible')]
    forward = report(client, ingredient, 'C' + ingredient.uc[1:])
    assert ingredient.out[1] in {n['lot_id'] for n in forward['forward_trace']['lots']}
    old = client.get(f'/trace/batch/OUT-{ingredient.rc[2:]}', params={'product_id': ingredient.out[0]}, headers=READ).json()
    assert c[1] in {o['lot_id'] for o in old['input_tree']['transactions'][0]['inputs'][0]['other_lots']}


def test_two_part_corrections_of_one_batch_add_up(client, db_cursor, actors, ingredient):
    for lb in (100, 50):
        record(client, ingredient.body(lb=lb), actors['floor']['key'])
    back = report(client, ingredient, f'OUT-{ingredient.rc[2:]}', 'backward', ingredient.out[0])
    [other] = back['input_tree']['transactions'][0]['inputs'][0]['other_lots']
    assert (other['link'], other['corrected_lb']) == ('corrected', 150) and len(back['wrong_lot_corrections']) == 2


def test_the_direct_route_warns_too_and_keeps_what_it_knows(client, db_cursor, actors, ingredient):
    key = headers(actors['owner']['key'])
    db_cursor.execute('SELECT name FROM products WHERE id=%s', (ingredient.product,))
    data = {'product_name': db_cursor.fetchone()['name'], 'lot_code': ingredient.uc, 'adjustment_lb': -300, 'reason': 'wrong_lot', 'note': WHY}
    first = client.post('/adjust', json=data | {'mode': 'commit'}, headers=key)
    assert first.status_code == 200, first.text
    assert first.json()['wrong_lot']['review'] == ['OTHER_LOT_UNKNOWN', 'ENTRY_UNKNOWN'] and 'warnings' not in first.json()
    record(client, ingredient.body(), actors['floor']['key'])
    assert client.post('/adjust', json=data, headers=key).json()['warnings'][0]['code'] == 'WRONG_LOT_ALREADY_BOTH_SIDES'
    again = client.post('/adjust', json=data | {'mode': 'commit'}, headers=key)
    assert again.status_code == 200 and again.json()['warnings'][0]['code'] == 'WRONG_LOT_ALREADY_BOTH_SIDES'


# ── Everything else as before, and the switch ──

@pytest.mark.parametrize('delta,reason', [(-40, 'data_entry_error'), (40, 'data_entry_error'), (-40, 'damaged_thrown_out')])
def test_other_corrections_calculate_exactly_as_before(client, db_cursor, actors, before_118, delta, reason):
    world, key = World(db_cursor, 'ingredient'), actors['floor']['key']
    data = {'lot_id': world.u[1], 'delta_lb': delta, 'reason_code': reason, 'note': WHY,
            'occurred_at': main.get_plant_now().isoformat()}
    off = prepare(client, 'adjust', data, key)
    db_cursor.execute(MIGRATION.read_text())
    live = prepare(client, 'adjust', data, key)
    assert off['payload_hash'] == live['payload_hash'] and off['draft'] == live['draft'] and off['warnings'] == live['warnings']
    done = commit(client, live, key, acknowledged_warnings=codes(live)).json()
    assert world.stock() == (700, 1000 + delta) and 'move' not in done and 'wrong_lot' not in done
    db_cursor.execute('SELECT count(*) AS n FROM wrong_lot_corrections')
    assert db_cursor.fetchone()['n'] == 0


def test_before_the_switch_nothing_changes(client, db_cursor, actors, before_118):
    world, key = World(db_cursor, 'ingredient'), actors['floor']['key']
    assert client.get('/entry/lots?rules_only=true', headers=READ).json()['wrong_lot_both_sides'] is False
    error(client.post('/adjust/prepare', json=world.body(), headers=headers(key)), 409, 'WRONG_LOT_UNAVAILABLE')
    prepared, done = record(client, world.body(other=False, entry=False), key)
    assert prepared['warnings'] == [] and world.stock() == (1000, 1000) and 'wrong_lot' not in done
    assert 'wrong_lot_corrections' not in report(client, world, world.rc)


def test_the_marker_off_keeps_the_recorded_links(client, db_cursor, actors, ingredient):
    record(client, ingredient.body(), actors['floor']['key'])
    db_cursor.execute('DELETE FROM migration_markers WHERE name=%s', (wrong_lot.MARKER,))
    assert len(report(client, ingredient, ingredient.uc)['wrong_lot_corrections']) == 1


def test_the_migration_and_its_undo(client, db_cursor, actors, on):
    import psycopg2
    db_cursor.execute(MIGRATION.read_text())        # a second run changes nothing
    db_cursor.execute("SELECT relrowsecurity FROM pg_class WHERE relname='wrong_lot_corrections'")
    assert db_cursor.fetchone()['relrowsecurity'] is True
    db_cursor.execute(DOWN.read_text())
    db_cursor.execute(DOWN.read_text())
    assert not wrong_lot.active(db_cursor) and not wrong_lot.available(db_cursor)
    db_cursor.execute(MIGRATION.read_text())
    world = World(db_cursor, 'ingredient')
    record(client, world.body(), actors['floor']['key'])
    db_cursor.execute('SAVEPOINT undo')
    with pytest.raises(psycopg2.errors.RaiseException, match='keep it'):
        db_cursor.execute(DOWN.read_text())
    db_cursor.execute('ROLLBACK TO SAVEPOINT undo')
    assert wrong_lot.active(db_cursor)


def test_an_old_correction_entered_as_two_can_be_linked_without_stock(client, db_cursor, ingredient):
    """Only for a later, separately approved link (the two entries of December 8)."""
    back, _ = post(db_cursor, 'adjust', '2026-12-08 14:00', [(ingredient.r, 300)])
    taken, _ = post(db_cursor, 'adjust', '2026-12-08 14:01', [(ingredient.u, -300)])
    stock = ingredient.stock()
    assert 'wrong_lot_corrections' not in report(client, ingredient, ingredient.uc)
    db_cursor.execute('''INSERT INTO wrong_lot_corrections(transaction_id,second_transaction_id,product_id,recorded_lot_id,used_lot_id,
                             quantity_lb,entry_transaction_id) VALUES (%s,%s,%s,%s,%s,300,%s)''',
                      (back, taken, ingredient.product, ingredient.r[1], ingredient.u[1], ingredient.entry))
    assert ingredient.stock() == stock
    assert report(client, ingredient, ingredient.uc)['wrong_lot_corrections'][0]['link'] == 'corrected'


# ── Codex round 2 ──

def event(cur, txn, kind):
    main._append_transaction_correction(cur, txn, kind, 'test', None, 'test')


def open_reviews(cur, txn):
    return [r['detail']['review'] for r in reviews(cur, txn) if r['status'] == 'open']


def test_review_item_is_right_whatever_was_voided_first(client, db_cursor, actors, ingredient):
    _, done = record(client, ingredient.body(), actors['floor']['key'])
    txn, batch = done['transaction_id'], ingredient.entry
    assert open_reviews(db_cursor, txn) == []
    # Correction voided, then its batch voided, then the correction restored: somebody has to look.
    event(db_cursor, txn, 'void'), event(db_cursor, batch, 'void')
    assert open_reviews(db_cursor, txn) == []
    event(db_cursor, txn, 'restore')
    assert open_reviews(db_cursor, txn) == [['ENTRY_VOIDED']]
    # Voided again, and the batch restored meanwhile: the correction comes back with nothing to ask.
    event(db_cursor, txn, 'void'), event(db_cursor, batch, 'restore'), event(db_cursor, txn, 'restore')
    assert open_reviews(db_cursor, txn) == []
    assert report(client, ingredient, ingredient.uc)['wrong_lot_corrections'][0]['link'] == 'corrected'


def test_an_answered_review_item_stays_closed(client, db_cursor, actors, ingredient):
    _, done = record(client, ingredient.body(entry=False), actors['floor']['key'])
    txn = done['transaction_id']
    [row] = reviews(db_cursor, txn)
    body = {'resolution_kind': 'acknowledged', 'note': 'Nobody remembers which batch it was'}
    assert client.post(f'/exceptions/{row["id"]}/resolve', json=body, headers=named('Arturo')).status_code == 200
    event(db_cursor, txn, 'void'), event(db_cursor, txn, 'restore')
    assert open_reviews(db_cursor, txn) == []


def test_backward_follows_corrections_inside_a_possible_batch(client, db_cursor, actors, ingredient):
    """Batch X was corrected to Y, entry not known; Y was made from R, which was really U."""
    key = actors['floor']['key']
    db_cursor.execute("INSERT INTO lots(product_id,lot_code,entry_source) VALUES (%s,%s,'production_output') RETURNING id",
                      (ingredient.out[0], 'X' + ingredient.uc[1:]))
    x = (ingredient.out[0], db_cursor.fetchone()['id'])
    post(db_cursor, 'make', '2026-12-02 16:00', [(x, 500)])
    record(client, ingredient.body(), key)
    record(client, {'lot_id': x[1], 'delta_lb': 50, 'reason_code': 'wrong_lot', 'note': WHY, 'other_lot_id': ingredient.out[1]}, key)
    back = report(client, ingredient, 'X' + ingredient.uc[1:], 'backward', x[0])
    [possible] = back['possible_lots']
    assert possible['lot_id'] == ingredient.out[1]
    assert possible['origin']['transactions'][0]['inputs'][0]['other_lots'][0]['lot_id'] == ingredient.u[1]
    assert len(back['wrong_lot_corrections']) == 2
    old = client.get('/trace/batch/X' + ingredient.uc[1:], params={'product_id': x[0]}, headers=READ).json()
    assert old['possible_lots'][0]['input_tree']['transactions'][0]['inputs'][0]['other_lots'][0]['lot_id'] == ingredient.u[1]
    assert len(old['wrong_lot_corrections']) == 2


def test_a_shipment_corrected_in_two_parts_is_one_row(client, db_cursor, actors, on):
    world = World(db_cursor, 'finished')
    for lb in (100, 50):
        record(client, world.body(lb=lb), actors['floor']['key'])
    [sh] = report(client, world, world.uc)['customer_shipments']
    assert (sh['quantity_lb'], sh['corrected'], len(sh['wrong_lot'])) == (150, True, 2)
    doc = client.get('/trace/batch/' + world.uc, params={'product_id': world.product}, headers=READ).json()
    assert [s['quantity_lb'] for s in doc['affected_shipments']] == [150]


def test_the_corrected_entry_is_locked_before_the_lots():
    """A void takes the entry first and then its lots; the correction asks for them in the same order."""
    asked = []
    wrong_lot.lock_lots(type('Cursor', (), {'execute': lambda self, sql, params: asked.append(sql)})(), 5, 3, entry_id=9)
    assert 'FROM transactions' in asked[0] and 'FOR KEY SHARE' in asked[0]
    assert 'FROM lots' in asked[1] and 'ORDER BY id FOR UPDATE' in asked[1]


# ── Codex round 3 ──

def test_the_ingredient_lookup_names_a_correction_two_steps_back(client, db_cursor, actors, ingredient):
    packed = item(db_cursor, 'WL packed ' + ingredient.rc, 'finished', 'PK' + ingredient.rc[1:], 'pack_output')
    post(db_cursor, 'pack', '2026-12-03 10:00', [(ingredient.out, -100), (packed, 100)])
    _, done = record(client, ingredient.body(), actors['floor']['key'])
    doc = client.get('/trace/ingredient/PK' + ingredient.rc[1:], params={'product_id': packed[0]}, headers=READ).json()
    assert [c['receipt_number'] for c in doc['wrong_lot_corrections']] == [done['receipt_number']]
    assert doc['wrong_lot_corrections'][0]['used_lot']['lot_code'] == ingredient.uc


def test_two_deliveries_of_one_supplier_lot_count_a_shipment_once(client, db_cursor, actors, ingredient):
    db_cursor.execute("UPDATE lots SET supplier_lot_code='SAME-' || %s WHERE id=ANY(%s)", (ingredient.rc, [ingredient.r[1], ingredient.u[1]]))
    record(client, ingredient.body(entry=False), actors['floor']['key'])
    doc = client.get('/trace/supplier-lot/SAME-' + ingredient.rc, headers=READ).json()
    assert [(s['transaction_id'], s['link']) for s in doc['affected_shipments']] == [(ingredient.shipped, 'linked')]
    assert [s['transaction_id'] for s in doc['customer_exposure']['shipments']] == [ingredient.shipped]


def test_supplier_correction_is_evidence_not_an_extra_shipment(client, db_cursor, actors, on):
    world = World(db_cursor, 'finished')
    db_cursor.execute("UPDATE lots SET supplier_lot_code='BOTH-' || %s WHERE id=ANY(%s)",
                      (world.rc, [world.r[1], world.u[1]]))
    record(client, world.body(), actors['floor']['key'])
    exposure = client.get('/trace/supplier-lot/BOTH-' + world.rc, headers=READ).json()['customer_exposure']
    [shipment] = exposure['shipments']
    [correction] = exposure['corrected_shipment_links']
    assert shipment['transaction_id'] == correction['transaction_id'] == world.entry
    assert correction['lot_id'] == world.u[1] and 'do not add' in correction['scope']
    assert exposure['review_required']


def test_a_possible_link_stays_possible_down_the_line(client, db_cursor, actors, on):
    """Recorded on R, really U (shipment chosen); U and C are linked with the entry not known."""
    world, key = World(db_cursor, 'finished'), actors['floor']['key']
    db_cursor.execute("INSERT INTO lots(product_id,lot_code,entry_source) VALUES (%s,%s,'pack_output') RETURNING id",
                      (world.product, 'C' + world.uc[1:]))
    c = db_cursor.fetchone()['id']
    record(client, world.body(), key)
    record(client, {'lot_id': world.u[1], 'delta_lb': 10, 'reason_code': 'wrong_lot', 'note': WHY, 'other_lot_id': c}, key)
    links = lambda code: {(s['lot_code'], s['link']) for s in client.get(
        '/trace/batch/' + code, params={'product_id': world.product}, headers=READ).json()['affected_shipments']}
    assert (world.uc, 'corrected') in links(world.uc)
    assert (world.uc, 'possible') in links('C' + world.uc[1:]) and (world.uc, 'corrected') not in links('C' + world.uc[1:])


# ── The extra review before release ──

def test_the_ingredient_lookup_reads_shared_lots_once(client, db_cursor, on, monkeypatch):
    """Six steps of four lots, each made from all four of the step before: 4^6 paths, 24 lots."""
    tag = uuid4().hex[:8].upper()
    level = [item(db_cursor, f'WL step 0 {tag} {n}', 'ingredient', f'S0{n}-{tag}', 'received') for n in range(4)]
    for step in range(1, 7):
        made = [item(db_cursor, f'WL step {step} {tag} {n}', 'batch', f'S{step}{n}-{tag}', 'production_output') for n in range(4)]
        for out in made:
            post(db_cursor, 'make', '2026-12-02 08:00', [(out, 40), *[(lot, -10) for lot in level]])
        level = made
    asked, real = [], main._trace_input_tree
    monkeypatch.setattr(main, '_trace_input_tree', lambda *a: asked.append(1) or real(*a))
    get = lambda: client.get(f'/trace/ingredient/S60-{tag}', params={'product_id': level[0][0]}, headers=READ)
    before = get()
    assert before.status_code == 200 and 'wrong_lot_corrections' not in before.json() and not asked

    class Counting:
        count = 0
        def execute(self, sql, params=None):
            Counting.count += 1
            return db_cursor.execute(sql, params)
        def fetchall(self):
            return db_cursor.fetchall()
    unrelated = [{'transaction_id': 1, 'entry': None, 'link': 'possible', 'recorded_lot': {'lot_id': -1}, 'used_lot': {'lot_id': -2}}]
    assert wrong_lot.upstream(Counting(), unrelated, [level[0][1]]) == [] and Counting.count == 7
