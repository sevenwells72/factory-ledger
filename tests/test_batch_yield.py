"""Coconut batch yield rule (owner decisions 2026-12-10, migration 110, batch_yield.py).

Real HTTP prepare/commit against the local test database, with migration 110
applied inside the test transaction (it marks the six coconut batch products by
their exact names, so the fixture creates them first):

* Make books batches x formula total x factor when no weighed output is typed
  (364.18 lb sweetened, 312 lb toasted); a typed weighed output wins.
* Pack with "This finishes the batch" on a named lot zeroes the leftover as a
  yield difference; an over-pack within 10% posts a yield difference instead of
  a shortage; past 10% a finish is refused and an over-pack still opens a shortage.
* Unticked, FIFO (no lot named), and granola packs are unchanged.
* Voiding the pack voids its yield difference; the yield difference cannot be
  voided alone. Before the marker exists nothing changes.
"""
from pathlib import Path
from uuid import uuid4

import pytest

import batch_yield
import main
import reconciliation
from tests.test_actor_attribution import actors, client  # noqa: F401
from tests.test_write_tickets import commit, headers

pytestmark = pytest.mark.db
ROOT = Path(__file__).resolve().parents[1]
MIGRATION = ROOT / 'migrations/110_batch_yield.sql'
SWEETENED = ('Batch Coconut Sweetened Fancy', 'Batch Coconut Sweetened Flake', 'Batch Coconut Sweetened Medium')
TOASTED = ('Batch Coconut Toasted Sweetened Flake', 'Batch Coconut Toasted Sweetened Medium',
           'Batch Coconut Toasted Sweetened Macaroon')


def _product(cur, name, kind, **extra):
    fields = {'name': name, 'odoo_code': f'BY-{uuid4().hex[:8]}', 'type': kind, 'uom': 'lb', 'active': True} | extra
    cur.execute(f'INSERT INTO products({",".join(fields)}) VALUES ({",".join(["%s"] * len(fields))}) RETURNING *',
                tuple(fields.values()))
    return dict(cur.fetchone())


def _stock(cur, product_id, lb):
    code = f'BY-{uuid4().hex[:8].upper()}'
    cur.execute("INSERT INTO lots(product_id,lot_code,received_at) VALUES (%s,%s,clock_timestamp()-interval '5 days') RETURNING id",
                (product_id, code))
    lot = cur.fetchone()['id']
    cur.execute("INSERT INTO transactions(type,notes) VALUES ('receive','batch yield fixture') RETURNING id")
    cur.execute('INSERT INTO transaction_lines(transaction_id,product_id,lot_id,quantity_lb) VALUES (%s,%s,%s,%s)',
                (cur.fetchone()['id'], product_id, lot, lb))
    return lot


@pytest.fixture
def coconut(db_cursor):
    cur = db_cursor
    cur.execute('SELECT count(*) AS n FROM products WHERE name = ANY(%s)', (list(SWEETENED + TOASTED),))
    assert cur.fetchone()['n'] == 0, 'the test database already has the real coconut products'
    coconut, sugar, brown, salt, water, glycol, starch = (
        _product(cur, f'BY {n} {uuid4().hex[:6]}', 'ingredient')
        for n in ('Coconut', 'Sugar 6X', 'Brown Sugar', 'Salt', 'Water', 'Glycol', 'Starch'))
    for ing in (coconut, sugar, brown, salt, glycol, starch):
        _stock(cur, ing['id'], 100000)
    batches = {}
    for name in SWEETENED:
        b = _product(cur, name, 'batch', default_batch_lb=360)
        for ing, lb, excl in ((coconut, 200, False), (sugar, 110, False), (water, 65, True), (glycol, 7, False),
                              (starch, 5, False), (salt, 2.5, False)):
            cur.execute('INSERT INTO batch_formulas(product_id,ingredient_product_id,quantity_lb,exclude_from_inventory) '
                        'VALUES (%s,%s,%s,%s)', (b['id'], ing['id'], lb, excl))
        batches[name] = b
    for name in TOASTED:
        b = _product(cur, name, 'batch', default_batch_lb=300)
        for ing, lb in ((coconut, 200), (sugar, 100), (brown, 10), (salt, 2)):
            cur.execute('INSERT INTO batch_formulas(product_id,ingredient_product_id,quantity_lb) VALUES (%s,%s,%s)',
                        (b['id'], ing['id'], lb))
        batches[name] = b
    granola = _product(cur, f'BY Granola {uuid4().hex[:6]}', 'batch', default_batch_lb=100)
    cur.execute('INSERT INTO batch_formulas(product_id,ingredient_product_id,quantity_lb) VALUES (%s,%s,100)',
                (granola['id'], sugar['id']))
    cur.execute(MIGRATION.read_text())
    macaroon, sweet = batches[TOASTED[2]], batches[SWEETENED[1]]
    cases = {key: _product(cur, f'BY {key} 25 LB {uuid4().hex[:6]}', 'finished', case_size_lb=25,
                           parent_batch_product_id=src['id'])
             for key, src in (('macaroon', macaroon), ('sweet', sweet), ('granola', granola))}
    return {'macaroon': macaroon, 'sweet': sweet, 'granola': granola, 'cases': cases, 'water': water}


def _prepare(client, path, body, key, confirm=True):
    response = client.post(path, json=body, headers=headers(key))
    assert response.status_code == 200, response.text
    prepared = response.json()
    if confirm and prepared['draft'].get('input_plan'):
        body = body | {'lot_confirmations': [{'lot_id': i['lot_id'], 'method': 'full_code', 'value': i['lot_code']}
                                             for i in prepared['draft']['input_plan']]}
        response = client.post(path, json=body, headers=headers(key))
        assert response.status_code == 200, response.text
        prepared = response.json()
    return prepared


def _record(client, prepared, key):
    response = commit(client, prepared, key, acknowledged_warnings=[w['code'] for w in prepared['warnings']])
    assert response.status_code == 200, response.text
    return response.json()


def make(client, actors, product, batches=2, **extra):
    body = {'occurred_at': main.get_plant_now().isoformat(), 'product_id': product['id'], 'batches': batches,
            'confirmed_sku': True, 'lot_code': f'BY {uuid4().hex[:6].upper()}'} | extra
    prepared = _prepare(client, '/make/prepare', body, actors['floor']['key'])
    assert prepared['can_commit'], prepared['blockers']
    return prepared, _record(client, prepared, actors['floor']['key'])


def pack_body(source, target, cases, lot_id=None, **extra):
    body = {'occurred_at': main.get_plant_now().isoformat(), 'source_product_id': source['id'],
            'target_product_id': target['id'], 'cases': cases} | extra
    if lot_id is not None:
        body['lot_allocations'] = [{'lot_id': lot_id, 'quantity_lb': cases * 25}]
    return body


def pack(client, actors, body):
    prepared = _prepare(client, '/pack/prepare', body, actors['floor']['key'])
    assert prepared['can_commit'], prepared['blockers']
    return prepared, _record(client, prepared, actors['floor']['key'])


def balance(cur, lot_id):
    return round(main.lot_on_hand(cur, lot_id), 4)


def open_shortages(cur, lot_id):
    cur.execute("SELECT count(*) AS n FROM exceptions WHERE kind='SHORTAGE' AND lot_id=%s AND status='open'", (lot_id,))
    return cur.fetchone()['n']


def codes(items):
    return [item['code'] for item in items]


# ── Make ─────────────────────────────────────────────────────────────────────────

def test_make_books_formula_total_times_factor(client, db_cursor, actors, coconut):
    _, toasted = make(client, actors, coconut['macaroon'])
    assert balance(db_cursor, toasted['lot_id']) == 624.0                  # 2 x 312 x 1.0
    _, sweet = make(client, actors, coconut['sweet'])
    assert balance(db_cursor, sweet['lot_id']) == 728.36                   # 2 x 389.5 x 0.935 = 2 x 364.18
    assert sweet['batch_output_lb'] == 364.18
    db_cursor.execute('SELECT notes FROM transactions WHERE id=%s', (sweet['transaction_id'],))
    assert '364.18 lb per batch' in db_cursor.fetchone()['notes']
    # Ingredients stay recipe x batches; water is still not taken from stock.
    db_cursor.execute('SELECT sum(-quantity_lb) AS lb FROM transaction_lines WHERE transaction_id=%s AND quantity_lb<0',
                      (sweet['transaction_id'],))
    assert float(db_cursor.fetchone()['lb']) == 2 * (200 + 110 + 7 + 5 + 2.5)


def test_typed_weighed_output_wins(client, db_cursor, actors, coconut):
    prepared, made = make(client, actors, coconut['macaroon'], formula_entry=True, weighed_output_lb=630)
    assert balance(db_cursor, made['lot_id']) == 630.0
    assert prepared['draft']['standard_output_lb'] == 624.0


def test_granola_and_the_unmarked_database_are_unchanged(client, db_cursor, actors, coconut):
    _, granola = make(client, actors, coconut['granola'])
    assert balance(db_cursor, granola['lot_id']) == 200.0
    db_cursor.execute("DELETE FROM migration_markers WHERE name=%s", (batch_yield.MARKER,))
    _, old = make(client, actors, coconut['macaroon'])
    assert balance(db_cursor, old['lot_id']) == 600.0                      # 2 x 300 pan weight, as before


def test_reconciliation_reads_the_batches_from_the_ticket(client, db_cursor, actors, coconut):
    prepared, made = make(client, actors, coconut['sweet'], batches=3)
    db_cursor.execute("SELECT payload FROM write_tickets WHERE id=%s", (prepared['ticket_id'],))
    assert db_cursor.fetchone()['payload']['specification']['batch_output_lb'] == 364.18


# ── Pack ─────────────────────────────────────────────────────────────────────────

def _yield_rows(cur, lot_id):
    cur.execute('SELECT kind, difference_lb, total_difference_lb, highlighted, yield_transaction_id '
                'FROM batch_yield_differences WHERE lot_id=%s ORDER BY id', (lot_id,))
    return [dict(r, difference_lb=float(r['difference_lb']), total_difference_lb=float(r['total_difference_lb']))
            for r in cur.fetchall()]


def test_finishing_the_batch_zeroes_the_leftover_as_a_yield_difference(client, db_cursor, actors, coconut):
    _, made = make(client, actors, coconut['macaroon'])                    # 624 lb booked
    prepared, packed = pack(client, actors, pack_body(coconut['macaroon'], coconut['cases']['macaroon'], 24,
                                                      made['lot_id'], finishes_batch=True))   # 600 lb packed
    assert batch_yield.DIFFERENCE in codes(prepared['warnings'])
    assert balance(db_cursor, made['lot_id']) == 0.0
    [row] = _yield_rows(db_cursor, made['lot_id'])
    assert (row['kind'], row['difference_lb'], row['highlighted']) == ('finished', -24.0, False)   # 3.8% but < 25 lb
    db_cursor.execute('SELECT type, reason_code, entered_by_actor_id FROM transactions WHERE id=%s',
                      (row['yield_transaction_id'],))
    tx = db_cursor.fetchone()
    assert (tx['type'], tx['reason_code'], tx['entered_by_actor_id']) == ('adjust', 'yield_difference',
                                                                          actors['floor']['id'])
    assert packed['batch_yield'][0]['balance_after_lb'] == 0.0
    # The pack itself is unchanged: 600 lb out of the batch, 600 lb into cases.
    db_cursor.execute('SELECT sum(quantity_lb) AS lb FROM transaction_lines WHERE transaction_id=%s AND quantity_lb<0',
                      (packed['transaction_id'],))
    assert float(db_cursor.fetchone()['lb']) == -600.0


def test_large_but_allowed_difference_is_highlighted(client, db_cursor, actors, coconut):
    _, made = make(client, actors, coconut['macaroon'])
    pack(client, actors, pack_body(coconut['macaroon'], coconut['cases']['macaroon'], 23, made['lot_id'],
                                   finishes_batch=True))                   # 575: -49 lb, 7.9%
    [row] = _yield_rows(db_cursor, made['lot_id'])
    assert (row['difference_lb'], row['highlighted']) == (-49.0, True)


def test_finish_past_ten_percent_is_refused_until_unticked(client, db_cursor, actors, coconut):
    _, made = make(client, actors, coconut['macaroon'])
    body = pack_body(coconut['macaroon'], coconut['cases']['macaroon'], 20, made['lot_id'], finishes_batch=True)
    prepared = _prepare(client, '/pack/prepare', body, actors['floor']['key'])
    assert batch_yield.TOO_LARGE in codes(prepared['blockers']) and not prepared['can_commit']
    pack(client, actors, body | {'finishes_batch': False})
    assert balance(db_cursor, made['lot_id']) == 124.0 and _yield_rows(db_cursor, made['lot_id']) == []


def test_unticked_box_leaves_the_batch_open(client, db_cursor, actors, coconut):
    _, made = make(client, actors, coconut['macaroon'])
    pack(client, actors, pack_body(coconut['macaroon'], coconut['cases']['macaroon'], 12, made['lot_id'],
                                   finishes_batch=False))
    assert balance(db_cursor, made['lot_id']) == 324.0 and _yield_rows(db_cursor, made['lot_id']) == []


def test_over_pack_within_limit_posts_a_yield_difference_not_a_shortage(client, db_cursor, actors, coconut):
    """Shortage 164's case: 2 toasted macaroon batches, 625 lb packed."""
    _, made = make(client, actors, coconut['macaroon'])
    prepared, packed = pack(client, actors, pack_body(coconut['macaroon'], coconut['cases']['macaroon'], 25,
                                                      made['lot_id'], finishes_batch=True))
    assert 'WILL_CREATE_SHORTAGE' not in codes(prepared['warnings'])
    assert balance(db_cursor, made['lot_id']) == 0.0 and open_shortages(db_cursor, made['lot_id']) == 0
    [row] = _yield_rows(db_cursor, made['lot_id'])
    assert (row['kind'], row['difference_lb']) == ('over_pack', 1.0)
    assert packed['shortages'] == []


def test_over_pack_past_limit_still_opens_a_shortage(client, db_cursor, actors, coconut):
    _, made = make(client, actors, coconut['macaroon'])
    prepared, _ = pack(client, actors, pack_body(coconut['macaroon'], coconut['cases']['macaroon'], 28,
                                                 made['lot_id'], finishes_batch=True))    # 700: +76, 12%
    assert batch_yield.TOO_LARGE in codes(prepared['warnings'])
    assert balance(db_cursor, made['lot_id']) == -76.0 and open_shortages(db_cursor, made['lot_id']) == 1
    assert _yield_rows(db_cursor, made['lot_id']) == []


def test_later_pack_on_a_finished_batch_adds_to_its_yield(client, db_cursor, actors, coconut):
    _, made = make(client, actors, coconut['macaroon'])
    pack(client, actors, pack_body(coconut['macaroon'], coconut['cases']['macaroon'], 24, made['lot_id'],
                                   finishes_batch=True))                   # -24
    pack(client, actors, pack_body(coconut['macaroon'], coconut['cases']['macaroon'], 1, made['lot_id'],
                                   finishes_batch=False))                  # one more case found: +25
    rows = _yield_rows(db_cursor, made['lot_id'])
    assert [(r['kind'], r['difference_lb'], r['total_difference_lb']) for r in rows] == [
        ('finished', -24.0, -24.0), ('over_pack', 25.0, 1.0)]
    assert balance(db_cursor, made['lot_id']) == 0.0 and open_shortages(db_cursor, made['lot_id']) == 0


def test_fifo_pack_settles_nothing(client, db_cursor, actors, coconut):
    _, made = make(client, actors, coconut['macaroon'])
    prepared, _ = pack(client, actors, pack_body(coconut['macaroon'], coconut['cases']['macaroon'], 24,
                                                 finishes_batch=True))
    assert batch_yield.NOT_NAMED in codes(prepared['warnings'])
    assert balance(db_cursor, made['lot_id']) == 24.0 and _yield_rows(db_cursor, made['lot_id']) == []


def test_other_pack_callers_keep_their_payload(client, db_cursor, actors, coconut):
    _, made = make(client, actors, coconut['granola'])
    prepared = _prepare(client, '/pack/prepare', pack_body(coconut['granola'], coconut['cases']['granola'], 2,
                                                            made['lot_id']), actors['floor']['key'])
    db_cursor.execute('SELECT payload FROM write_tickets WHERE id=%s', (prepared['ticket_id'],))
    assert 'finishes_batch' not in db_cursor.fetchone()['payload']
    # Granola has no factor: a finish request settles nothing.
    pack(client, actors, pack_body(coconut['granola'], coconut['cases']['granola'], 2, made['lot_id'],
                                   finishes_batch=True))
    assert balance(db_cursor, made['lot_id']) == 150.0


# ── Voids ────────────────────────────────────────────────────────────────────────

def test_voiding_the_pack_voids_its_yield_difference(client, db_cursor, actors, coconut):
    _, made = make(client, actors, coconut['macaroon'])
    _, packed = pack(client, actors, pack_body(coconut['macaroon'], coconut['cases']['macaroon'], 24,
                                               made['lot_id'], finishes_batch=True))
    [row] = _yield_rows(db_cursor, made['lot_id'])
    alone = client.post(f'/void/{row["yield_transaction_id"]}', json={'reason': 'test'},
                        headers=headers(actors['owner']['key']))
    assert alone.status_code == 409, alone.text
    assert alone.json()['detail']['error_code'] == 'YIELD_DIFFERENCE_FOLLOWS_PACK'
    voided = client.post(f'/void/{packed["transaction_id"]}', json={'reason': 'wrong count'},
                         headers=headers(actors['owner']['key']))
    assert voided.status_code == 200, voided.text
    assert voided.json()['yield_differences_followed'] == [row['yield_transaction_id']]
    assert balance(db_cursor, made['lot_id']) == 624.0
    # The batch is open again: a new finishing pack settles it afresh.
    pack(client, actors, pack_body(coconut['macaroon'], coconut['cases']['macaroon'], 25, made['lot_id'],
                                   finishes_batch=True))
    assert balance(db_cursor, made['lot_id']) == 0.0


def test_yield_difference_cannot_be_voided_through_the_void_ticket(client, db_cursor, actors, coconut):
    _, made = make(client, actors, coconut['macaroon'])
    pack(client, actors, pack_body(coconut['macaroon'], coconut['cases']['macaroon'], 24, made['lot_id'],
                                   finishes_batch=True))
    [row] = _yield_rows(db_cursor, made['lot_id'])
    response = client.post(f'/void/{row["yield_transaction_id"]}/prepare', json={'reason': 'test'},
                           headers=headers(actors['owner']['key']))
    assert response.status_code == 409, response.text
    assert response.json()['detail']['error_code'] == 'YIELD_DIFFERENCE_FOLLOWS_PACK'


def test_restoring_a_finish_after_another_finish_is_refused(client, db_cursor, actors, coconut):
    _, made = make(client, actors, coconut['macaroon'])
    _, first = pack(client, actors, pack_body(coconut['macaroon'], coconut['cases']['macaroon'], 24,
                                              made['lot_id'], finishes_batch=True))
    owner = headers(actors['owner']['key'])
    assert client.post(f'/void/{first["transaction_id"]}', json={'reason': 'retyped'}, headers=owner).status_code == 200
    pack(client, actors, pack_body(coconut['macaroon'], coconut['cases']['macaroon'], 25, made['lot_id'],
                                   finishes_batch=True))
    restored = client.post(f'/records/transactions/{first["transaction_id"]}/corrections',
                           json={'event_type': 'restore', 'reason': 'undo'}, headers=owner)
    assert restored.status_code == 409, restored.text
    assert restored.json()['detail']['error_code'] == 'BATCH_ALREADY_FINISHED'
    assert balance(db_cursor, made['lot_id']) == 0.0


def test_restoring_a_finish_that_would_leave_the_batch_below_zero_is_refused(client, db_cursor, actors, coconut):
    # Codex review 2026-12-15: the restored write-off was worked out against the batch as it stood then.
    _, made = make(client, actors, coconut['macaroon'])                     # 624 lb
    _, first = pack(client, actors, pack_body(coconut['macaroon'], coconut['cases']['macaroon'], 24,
                                              made['lot_id'], finishes_batch=True))    # 600 lb, -24 lb
    owner = headers(actors['owner']['key'])
    assert client.post(f'/void/{first["transaction_id"]}', json={'reason': 'retyped'}, headers=owner).status_code == 200
    pack(client, actors, pack_body(coconut['macaroon'], coconut['cases']['macaroon'], 1, made['lot_id'],
                                   finishes_batch=False))                     # 25 lb, batch stays open at 599 lb
    restored = client.post(f'/records/transactions/{first["transaction_id"]}/corrections',
                           json={'event_type': 'restore', 'reason': 'undo'}, headers=owner)
    assert restored.status_code == 409, restored.text
    assert restored.json()['detail']['error_code'] == 'BATCH_RESTORE_BELOW_ZERO'
    assert balance(db_cursor, made['lot_id']) == 599.0


def test_restoring_a_later_over_pack_after_an_earlier_finish_is_allowed(client, db_cursor, actors, coconut):
    _, made = make(client, actors, coconut['macaroon'])
    pack(client, actors, pack_body(coconut['macaroon'], coconut['cases']['macaroon'], 24, made['lot_id'],
                                   finishes_batch=True))                      # finished, 0 lb
    _, later = pack(client, actors, pack_body(coconut['macaroon'], coconut['cases']['macaroon'], 1, made['lot_id'],
                                              finishes_batch=False))          # one more case found: +25
    owner = headers(actors['owner']['key'])
    assert client.post(f'/void/{later["transaction_id"]}', json={'reason': 'retyped'}, headers=owner).status_code == 200
    restored = client.post(f'/records/transactions/{later["transaction_id"]}/corrections',
                           json={'event_type': 'restore', 'reason': 'undo'}, headers=owner)
    assert restored.status_code == 200, restored.text
    assert restored.json()['yield_differences_followed']
    assert balance(db_cursor, made['lot_id']) == 0.0


def test_restoring_a_pack_that_is_not_voided_still_says_so(client, db_cursor, actors, coconut):
    _, made = make(client, actors, coconut['macaroon'])
    _, packed = pack(client, actors, pack_body(coconut['macaroon'], coconut['cases']['macaroon'], 24,
                                               made['lot_id'], finishes_batch=True))
    restored = client.post(f'/records/transactions/{packed["transaction_id"]}/corrections',
                           json={'event_type': 'restore', 'reason': 'undo'}, headers=headers(actors['owner']['key']))
    assert restored.status_code == 400, restored.text


def test_limits_use_the_exact_share_not_the_rounded_one():
    lot = {'id': 1, 'lot_code': 'X', 'product_id': 1, 'product_name': 'P'}
    facts = {'booked_lb': 3641.8, 'packed_lb': 0.0, 'yield_lb': 0.0, 'finished': False}
    assert batch_yield._entry(lot, facts, 0, -364.18, 'finished', True)['within_limit'] is True
    over = batch_yield._entry(lot, facts, 0, -364.19, 'finished', True)
    assert over['difference_pct'] == -10.0 and over['within_limit'] is False     # shown 10.000, decided on 10.0003
    edge = batch_yield._entry(lot, facts, 0, -109.26, 'finished', True)
    assert edge['difference_pct'] == -3.0 and edge['highlighted'] is True        # shown 3.000, really 3.0002


def test_a_pack_naming_two_batches_finishes_the_older_one(client, db_cursor, actors, coconut):
    _, old = make(client, actors, coconut['macaroon'], batches=1)        # 312 lb
    _, new = make(client, actors, coconut['macaroon'], batches=1)        # 312 lb
    body = pack_body(coconut['macaroon'], coconut['cases']['macaroon'], 16, finishes_batch=True)
    body['lot_allocations'] = [{'lot_id': old['lot_id'], 'quantity_lb': 300},
                               {'lot_id': new['lot_id'], 'quantity_lb': 100}]
    pack(client, actors, body)
    [row] = _yield_rows(db_cursor, old['lot_id'])
    assert (row['kind'], row['difference_lb']) == ('finished', -12.0)
    assert balance(db_cursor, old['lot_id']) == 0.0
    assert balance(db_cursor, new['lot_id']) == 212.0 and _yield_rows(db_cursor, new['lot_id']) == []


# PR 269 lot list (source_lot_ids, pounds blank) counts as picking the batches (owner 2026-12-14).

def listed(source, target, cases, lot_ids, **extra):
    return pack_body(source, target, cases, **extra) | {'source_lot_ids': list(lot_ids)}


def test_one_listed_batch_with_blank_pounds_is_finished(client, db_cursor, actors, coconut):
    _, made = make(client, actors, coconut['macaroon'])                    # 624 lb booked
    prepared, _ = pack(client, actors, listed(coconut['macaroon'], coconut['cases']['macaroon'], 24,
                                              [made['lot_id']], finishes_batch=True))   # 600 lb packed
    assert batch_yield.NOT_NAMED not in codes(prepared['warnings'])
    assert prepared['draft']['lot_split']['rule'] == 'oldest_first'
    [row] = _yield_rows(db_cursor, made['lot_id'])
    assert (row['kind'], row['difference_lb']) == ('finished', -24.0)
    assert balance(db_cursor, made['lot_id']) == 0.0


def test_two_listed_batches_are_split_oldest_first_and_the_older_finishes(client, db_cursor, actors, coconut):
    _, old = make(client, actors, coconut['macaroon'], batches=1)        # 312 lb
    _, new = make(client, actors, coconut['macaroon'], batches=1)        # 312 lb
    prepared, _ = pack(client, actors, listed(coconut['macaroon'], coconut['cases']['macaroon'], 16,
                                              [new['lot_id'], old['lot_id']], finishes_batch=True))   # 400 lb
    split = {r['lot_id']: r['quantity_lb'] for r in prepared['draft']['lot_split']['split']}
    assert split == {old['lot_id']: 312.0, new['lot_id']: 88.0}           # not 200/200 by book stock
    warning = next(w for w in prepared['warnings'] if w['code'] == 'PACK_LOT_SPLIT')
    assert 'oldest first' in warning['message'] and 'estimate' in warning['message']
    [row] = _yield_rows(db_cursor, old['lot_id'])
    assert (row['kind'], row['difference_lb'], row['yield_transaction_id']) == ('finished', 0.0, None)
    assert balance(db_cursor, old['lot_id']) == 0.0
    assert balance(db_cursor, new['lot_id']) == 224.0 and _yield_rows(db_cursor, new['lot_id']) == []


def test_listed_batches_unticked_keep_the_book_stock_split_and_settle_nothing(client, db_cursor, actors, coconut):
    _, old = make(client, actors, coconut['macaroon'], batches=1)
    _, new = make(client, actors, coconut['macaroon'], batches=1)
    prepared, _ = pack(client, actors, listed(coconut['macaroon'], coconut['cases']['macaroon'], 16,
                                              [old['lot_id'], new['lot_id']], finishes_batch=False))
    assert prepared['draft']['lot_split']['rule'] == 'by_book_stock'
    assert balance(db_cursor, old['lot_id']) == 112.0 and balance(db_cursor, new['lot_id']) == 112.0
    assert _yield_rows(db_cursor, old['lot_id']) == [] and _yield_rows(db_cursor, new['lot_id']) == []


def test_listed_batch_over_pack_within_limit_is_a_yield_difference(client, db_cursor, actors, coconut):
    _, made = make(client, actors, coconut['macaroon'])                    # 624 lb booked
    pack(client, actors, listed(coconut['macaroon'], coconut['cases']['macaroon'], 26,
                                [made['lot_id']], finishes_batch=True))   # 650 lb packed
    [row] = _yield_rows(db_cursor, made['lot_id'])
    assert (row['kind'], row['difference_lb']) == ('over_pack', 26.0)
    assert balance(db_cursor, made['lot_id']) == 0.0 and open_shortages(db_cursor, made['lot_id']) == 0


def test_listed_lot_without_a_make_counts_when_choosing_the_newest(client, db_cursor, actors, coconut):
    # Codex review 2026-12-15: an older opening-stock lot (no Make) and a newer made batch.
    stock = _stock(db_cursor, coconut['macaroon']['id'], 312)                # received 5 days ago
    _, made = make(client, actors, coconut['macaroon'], batches=1)        # 312 lb, today
    prepared, _ = pack(client, actors, listed(coconut['macaroon'], coconut['cases']['macaroon'], 16,
                                              [made['lot_id'], stock], finishes_batch=True))   # 400 lb
    split = {r['lot_id']: r['quantity_lb'] for r in prepared['draft']['lot_split']['split']}
    assert split == {stock: 312.0, made['lot_id']: 88.0}
    assert balance(db_cursor, made['lot_id']) == 224.0 and _yield_rows(db_cursor, made['lot_id']) == []
    assert balance(db_cursor, stock) == 0.0 and _yield_rows(db_cursor, stock) == []


def test_pack_lot_lists_include_a_finished_coconut_batch_only_when_asked(client, db_cursor, actors, coconut):
    _, made = make(client, actors, coconut['macaroon'])
    pack(client, actors, pack_body(coconut['macaroon'], coconut['cases']['macaroon'], 24, made['lot_id'],
                                   finishes_batch=True))
    key = headers(actors['floor']['key'])
    def lot_ids(product, **extra):
        response = client.get('/entry/lots', params={'product_id': product['id'], **extra}, headers=key)
        assert response.status_code == 200, response.text
        return {row['lot_id'] for row in response.json()['lots']}
    assert made['lot_id'] not in lot_ids(coconut['macaroon'])
    assert made['lot_id'] in lot_ids(coconut['macaroon'], pack_source='true')
    empty_granola = _stock(db_cursor, coconut['granola']['id'], 0)
    assert empty_granola not in lot_ids(coconut['granola'], pack_source='true')


def test_granola_lot_list_keeps_the_book_stock_split(client, db_cursor, actors, coconut):
    _, one = make(client, actors, coconut['granola'], batches=1)
    _, two = make(client, actors, coconut['granola'], batches=1)
    prepared = _prepare(client, '/pack/prepare', listed(coconut['granola'], coconut['cases']['granola'], 2,
                                                        [one['lot_id'], two['lot_id']], finishes_batch=True),
                        actors['floor']['key'])
    assert prepared['draft']['lot_split']['rule'] == 'by_book_stock' and not prepared['draft'].get('batch_yield')


def test_oldest_first_split_keeps_the_lot_list_guarantees():
    from pack_lot_list import oldest_first
    lots = [{'lot_id': 3, 'on_hand': 312, 'made_at': '2026-12-02'},       # newest by date, not by id
            {'lot_id': 9, 'on_hand': 100, 'made_at': '2026-12-01'},
            {'lot_id': 5, 'on_hand': 0, 'made_at': '2026-11-30'}]          # nothing on the books
    rows, empty = oldest_first(400, lots)
    assert [r['lot_id'] for r in rows] == [3, 9, 5] and empty == [5]
    assert {r['lot_id']: r['quantity_lb'] for r in rows} == {3: 299.99, 9: 100.0, 5: 0.01}
    rows, _ = oldest_first(50, lots)                                       # less than the older batch holds
    assert {r['lot_id']: r['quantity_lb'] for r in rows} == {3: 0.01, 9: 49.98, 5: 0.01}
    rows, _ = oldest_first(12 * 25.333, lots)                              # a total finer than 0.01 lb
    assert round(sum(r['quantity_lb'] for r in rows), 6) == round(12 * 25.333, 6)
    with pytest.raises(ValueError):
        oldest_first(0.02, lots)


def test_a_lot_already_below_zero_keeps_its_shortage(client, db_cursor, actors, coconut):
    _, made = make(client, actors, coconut['macaroon'])
    pack(client, actors, pack_body(coconut['macaroon'], coconut['cases']['macaroon'], 28, made['lot_id'],
                                   finishes_batch=True))                   # -76, shortage
    prepared, _ = pack(client, actors, pack_body(coconut['macaroon'], coconut['cases']['macaroon'], 1,
                                                 made['lot_id'], finishes_batch=True))
    assert _yield_rows(db_cursor, made['lot_id']) == []
    assert balance(db_cursor, made['lot_id']) == -101.0


def test_a_yield_difference_is_not_a_pre_make_adjust(client, db_cursor, actors, coconut):
    _, made = make(client, actors, coconut['macaroon'])
    pack(client, actors, pack_body(coconut['macaroon'], coconut['cases']['macaroon'], 25, made['lot_id'],
                                   finishes_batch=True))                   # +1
    pack(client, actors, pack_body(coconut['macaroon'], coconut['cases']['macaroon'], 1, made['lot_id'],
                                   finishes_batch=True))                   # +25 more, 4.2%
    assert [r['difference_lb'] for r in _yield_rows(db_cursor, made['lot_id'])] == [1.0, 25.0]
    db_cursor.execute("SELECT count(*) AS n FROM exceptions WHERE kind='PRE_MAKE_ADJUST' AND lot_id=%s",
                      (made['lot_id'],))
    assert db_cursor.fetchone()['n'] == 0


# ── Review ───────────────────────────────────────────────────────────────────────

def test_unfinished_batch_is_listed_after_two_business_days(client, db_cursor, actors, coconut):
    _, made = make(client, actors, coconut['macaroon'])
    pack(client, actors, pack_body(coconut['macaroon'], coconut['cases']['macaroon'], 12, made['lot_id'],
                                   finishes_batch=False))
    now = main.get_plant_now()
    assert [r for r in reconciliation._unfinished_batches(db_cursor, now) if r['lot_id'] == made['lot_id']] == []
    later = now + main.timedelta(days=5)
    [row] = [r for r in reconciliation._unfinished_batches(db_cursor, later) if r['lot_id'] == made['lot_id']]
    assert float(row['balance_lb']) == 324.0


def test_a_finished_batch_that_gets_stock_back_is_listed_again(client, db_cursor, actors, coconut):
    _, made = make(client, actors, coconut['macaroon'])
    _, packed = pack(client, actors, pack_body(coconut['macaroon'], coconut['cases']['macaroon'], 24,
                                               made['lot_id'], finishes_batch=True))
    later = main.get_plant_now() + main.timedelta(days=5)
    assert [r for r in reconciliation._unfinished_batches(db_cursor, later) if r['lot_id'] == made['lot_id']] == []
    client.post(f'/void/{packed["transaction_id"]}', json={'reason': 'test'}, headers=headers(actors['owner']['key']))
    [row] = [r for r in reconciliation._unfinished_batches(db_cursor, later) if r['lot_id'] == made['lot_id']]
    assert float(row['balance_lb']) == 624.0


def test_batches_made_before_the_rule_are_not_listed(db_cursor, coconut):
    lot = _stock(db_cursor, coconut['macaroon']['id'], 0)
    db_cursor.execute("INSERT INTO transactions(type,notes) VALUES ('make','made before the rule') RETURNING id")
    db_cursor.execute('INSERT INTO transaction_lines(transaction_id,product_id,lot_id,quantity_lb) VALUES (%s,%s,%s,312)',
                      (db_cursor.fetchone()['id'], coconut['macaroon']['id'], lot))
    # created_at is always the entry clock, so move the marker after this make instead.
    db_cursor.execute("UPDATE migration_markers SET applied_at = clock_timestamp() + interval '1 minute' WHERE name=%s",
                      (batch_yield.MARKER,))
    later = main.get_plant_now() + main.timedelta(days=5)
    assert [r for r in reconciliation._unfinished_batches(db_cursor, later) if r['lot_id'] == lot] == []


# ── Daily reconciliation ────────────────────────────────────────────────────────

from tests.test_daily_reconciliation import Kit, at, night  # noqa: E402


def test_reconciliation_counts_the_yield_difference_with_the_make(db_cursor):
    kit = Kit(db_cursor)
    for name in SWEETENED + TOASTED:            # migration 110 checks the six coconut products exist
        _product(db_cursor, name, 'batch', default_batch_lb=300)
    db_cursor.execute(MIGRATION.read_text())
    db_cursor.execute('UPDATE products SET batch_yield_factor=1.0 WHERE id=%s', (kit.granola,))
    kit.run(night(-1))
    # 10 batches booked at the formula total (105 lb with the 5 lb of water), not 100 lb pans.
    db_cursor.execute("""INSERT INTO write_tickets (ticket_hash, action, operator_id, key_kind, client_source, payload,
                             payload_hash, state_hash, draft, status, expires_at, committed_at)
                         VALUES (md5(random()::text) || md5(random()::text), 'make', 'test', 'legacy_dashboard',
                                 'dashboard', %s, %s, %s, '{}', 'committed', now() + interval '1 hour', now())
                         RETURNING id""", ('{"batches": 10, "specification": {"batch_output_lb": 105}}', 'a' * 64, 'b' * 64))
    ticket = db_cursor.fetchone()['id']
    batch_lot, when = kit.lot(kit.granola), at(0, 9)
    db_cursor.execute("""INSERT INTO transactions (type, timestamp, status, occurred_at, business_date, created_at,
                                                  operator_id, entered_by_actor_id, ticket_id)
                         VALUES ('make', %s, 'posted', %s, %s, %s, %s, %s, %s) RETURNING id""",
                      (when.replace(tzinfo=None), when, when.date(), when, f'{kit.tag} Worker', kit.actor, ticket))
    make_tx = db_cursor.fetchone()['id']
    kit.txs.add(make_tx)
    lines = [(batch_lot, 1050), (kit.oats_lot, -600), (kit.honey_lot, -300), (kit.nuts_lot, -100)]
    for lot, quantity in lines:
        db_cursor.execute('INSERT INTO transaction_lines (transaction_id, product_id, lot_id, quantity_lb, created_at) '
                          'SELECT %s, product_id, id, %s, %s FROM lots WHERE id = %s', (make_tx, quantity, when, lot))
    kit.side_records(make_tx, 'make', lines, when)
    # Packed 1,070 lb: +20 lb settled as the batch's yield difference, so the lot is at zero.
    pack_tx = kit.post('pack', [(batch_lot, -1070), (kit.lot(kit.bagged), 1070)], at(0, 13))
    kit.post('adjust', [(batch_lot, 20)], at(0, 13), reason_code='yield_difference', side=False)
    outcome = kit.run(night(0))
    kinds = {f['kind'] for f in kit.flags(outcome)}
    assert not {k for k in kinds if k.startswith('MAKE_')}, kinds
    assert not kinds & {'PACK_EXCEEDS_MAKE', 'NEGATIVE_LOT', 'UNEXPLAINED_ADJUSTMENT'}, kinds
    assert pack_tx
