"""Counts entered as counted and the count-differences list (migration 116, stock_counts.py).
LOCAL test database only. Owner decisions: card 03.3 (2026-12-03), build queue 9 (2026-12-16)."""
import json
from datetime import timedelta
from pathlib import Path
from uuid import uuid4

import psycopg2
import pytest

import main
import stock_counts
from tests.test_actor_attribution import client, actors  # noqa: F401
from tests.test_adjust_destinations import MIGRATION as DESTINATIONS
from tests.test_exceptions_enforcement import open_shortage  # noqa: F401
from tests.test_trusted_browsers import migrated, people  # noqa: F401
from tests.test_write_tickets import commit, error, headers
from tests.test_write_tickets_part2 import items, prepare  # noqa: F401

pytestmark = pytest.mark.db
ROOT = Path(__file__).resolve().parents[1]
MIGRATION = ROOT / 'migrations/116_stock_counts.sql'
DOWN = ROOT / 'migrations/down/116_stock_counts_down.sql'
WHY = 'Two bags were open on the floor'


def named(name):
    return {'X-FL-Person': name}


@pytest.fixture
def on(db_cursor, people, pre_098_contract):
    """Production today: 096 and 116 on, 098 off."""
    db_cursor.execute(DESTINATIONS.read_text())
    db_cursor.execute(MIGRATION.read_text())
    return people


def body(items, counted, note=WHY, **extra):
    return {'lot_id': items['ingredient']['lot_id'], 'counted_lb': counted, 'note': note} | extra


def book(items, cur):
    return float(main.lot_on_hand(cur, items['ingredient']['lot_id']))


def count(client, items, counted, key, note=WHY, **extra):
    prepared = prepare(client, 'adjust', body(items, counted, note, **extra), key)
    done = commit(client, prepared, key, acknowledged_warnings=[w['code'] for w in prepared['warnings']])
    assert done.status_code == 200, done.text
    return prepared, done.json()


def same(client, items, counted, who='Arturo', movements=None, **extra):
    lot_id = items['ingredient']['lot_id']
    if movements is None:
        with main.get_transaction() as cur:
            movements = stock_counts._movements(cur, lot_id)
    return client.post('/stock-counts', headers=named(who), json={'lot_id': lot_id, 'counted_lb': counted, 'movements': movements,
                                                                 'client_request_id': uuid4().hex} | extra)


def listed(client, who='Michael', show='open'):
    r = client.get(f'/stock-counts?show={show}', headers=named(who))
    assert r.status_code == 200, r.text
    return r.json()['counts']


@pytest.mark.parametrize('off', [-7, 12.5])
def test_the_counted_amount_becomes_the_stock_and_everything_is_kept(client, db_cursor, items, actors, on, off):
    before = book(items, db_cursor)
    prepared, done = count(client, items, before + off, actors['floor']['key'])
    assert prepared['draft']['count'] == {'expected_lb': before, 'counted_lb': before + off, 'difference_lb': off}
    assert prepared['draft']['delta_lb'] == off and prepared['draft']['reason']['label_en'] == 'Counted amount entered'
    assert done['count'] == prepared['draft']['count'] and done['new_balance_lb'] == before + off
    assert book(items, db_cursor) == before + off
    [row] = listed(client)
    assert (row['expected_lb'], row['counted_lb'], row['difference_lb']) == (before, before + off, off)
    assert row['reason'] == WHY and row['status'] == 'not_reviewed' and row['receipt_number'] == done['receipt_number']
    assert row['counted_by'] == actors['floor']['name'] and row['in_a_row'] == 1 and row['flagged'] is False
    # The reason is not "unknown": nothing says the person could not explain it.
    assert 'REASON_UNKNOWN' not in done['correction_review']['rules']


def test_the_reason_is_required_and_the_amount_stands_alone(client, db_cursor, items, actors, on):
    key, before = actors['floor']['key'], book(items, db_cursor)
    for note in (None, '', 'ok'):
        error(client.post('/adjust/prepare', json=body(items, before - 1, note), headers=headers(key)), 422, 'REASON_WORDS_REQUIRED')
    error(client.post('/adjust/prepare', json=body(items, before - 1, delta_lb=5), headers=headers(key)), 422, 'AMBIGUOUS_COUNT')
    assert client.post('/adjust/prepare', json=body(items, -1), headers=headers(key)).status_code == 422
    # The reason is only for counts: it cannot be picked for an ordinary change.
    plain = {'lot_id': items['ingredient']['lot_id'], 'delta_lb': -1, 'reason_code': 'stock_count', 'note': WHY}
    refused = client.post('/adjust/prepare', json=plain, headers=headers(key))
    error(refused, 422, 'REASON_CODE_INVALID')
    assert 'stock_count' not in [r['code'] for r in refused.json()['detail']['valid_reasons']]
    assert 'stock_count' not in client.get('/correction-reasons', headers=headers(key)).text
    assert book(items, db_cursor) == before and listed(client, show='all') == []


def test_the_office_cannot_count(client, db_cursor, items, actors, on):
    before = book(items, db_cursor)
    assert client.post('/adjust/prepare', json=body(items, before - 1), headers=named('Luz')).status_code == 403
    assert same(client, items, before, who='Luz').status_code == 403


def test_a_count_that_matches_is_kept_and_posts_nothing(client, db_cursor, items, actors, on):
    key, before = actors['floor']['key'], book(items, db_cursor)
    r = client.post('/adjust/prepare', json=body(items, before, None), headers=headers(key))
    error(r, 409, 'COUNT_MATCHES')
    assert r.json()['detail']['message_es']
    db_cursor.execute('SELECT count(*) AS n FROM transactions')
    posted = db_cursor.fetchone()['n']
    request_id = uuid4().hex
    first, again = (same(client, items, before, client_request_id=request_id) for _ in range(2))
    assert first.status_code == again.status_code == 201 and first.json()['count'] == again.json()['count']
    assert again.json()['replayed'] is True and first.json()['count']['status'] == 'matched'
    assert listed(client) == [] and len(listed(client, show='all')) == 1
    db_cursor.execute('SELECT count(*) AS n FROM transactions')
    assert db_cursor.fetchone()['n'] == posted
    error(same(client, items, before - 3), 409, 'COUNT_BOOK_CHANGED')


def test_a_lot_that_moved_meanwhile_is_counted_again(client, db_cursor, items, actors, on):
    key, before = actors['floor']['key'], book(items, db_cursor)
    waiting = prepare(client, 'adjust', body(items, before - 5), key)
    count(client, items, before - 2, key)
    late = commit(client, waiting, key)
    assert late.status_code == 409 and 'COUNT_BOOK_CHANGED' in late.text
    assert book(items, db_cursor) == before - 2
    # A count from before that movement cannot be compared with the books of now.
    earlier = (main.get_plant_now() - timedelta(hours=1)).isoformat()
    error(client.post('/adjust/prepare', json=body(items, 1, occurred_at=earlier), headers=headers(key)), 409, 'COUNT_STOCK_MOVED')
    error(same(client, items, before - 2, occurred_at=earlier), 409, 'COUNT_STOCK_MOVED')


def test_movements_that_cancel_out_still_need_a_new_count(client, db_cursor, items, actors, on):
    key, before = actors['floor']['key'], book(items, db_cursor)
    waiting = prepare(client, 'adjust', body(items, before - 5), key)
    _, done = count(client, items, before - 2, key)
    void = client.post(f'/void/{done["transaction_id"]}', json={'reason': 'Entered on the wrong lot'}, headers=headers(actors['owner']['key']))
    assert void.status_code == 200 and book(items, db_cursor) == before
    late = commit(client, waiting, key)
    assert late.status_code == 409 and 'COUNT_BOOK_CHANGED' in late.text and book(items, db_cursor) == before


def test_a_matching_count_is_refused_when_the_lot_moved_after_the_comparison(client, db_cursor, items, actors, on):
    key, before = actors['floor']['key'], book(items, db_cursor)
    matched = client.post('/adjust/prepare', json=body(items, before), headers=headers(key))
    assert matched.status_code == 409
    seen = matched.json()['detail']['movements']
    _, done = count(client, items, before - 2, key)
    # A void taken back leaves the same pounds and the same number of postings.
    void = client.post(f'/void/{done["transaction_id"]}', json={'reason': 'Entered on the wrong lot'}, headers=headers(actors['owner']['key']))
    assert void.status_code == 200 and book(items, db_cursor) == before
    error(same(client, items, before, movements=seen), 409, 'COUNT_BOOK_CHANGED')
    assert same(client, items, before).status_code == 201


def correct(cur, table, row_id, values, event='amend'):
    cur.execute('''INSERT INTO ledger_corrections(target_table,target_id,event_type,previous_values,replacement_values,reason,operator_id)
                   VALUES (%s,%s,%s,'{}'::jsonb,%s::jsonb,'TEST merge','test')''', (table, row_id, event, json.dumps(values)))


def test_a_movement_of_a_lot_merged_into_this_one_counts_too(client, db_cursor, items, actors, on):
    """After a merge the moved line still names the old lot as written; only its correction names this one."""
    lot_id = items['ingredient']['lot_id']
    db_cursor.execute("INSERT INTO lots(product_id,lot_code) VALUES (%s,'MERGED-AWAY') RETURNING id", (items['ingredient']['id'],))
    old = db_cursor.fetchone()['id']
    db_cursor.execute("INSERT INTO transactions(type,timestamp) VALUES ('receive',now()) RETURNING id")
    txn = db_cursor.fetchone()['id']
    db_cursor.execute('INSERT INTO transaction_lines(transaction_id,product_id,lot_id,quantity_lb) VALUES (%s,%s,%s,5) RETURNING id',
                      (txn, items['ingredient']['id'], old))
    line = db_cursor.fetchone()['id']
    correct(db_cursor, 'transaction_lines', line, {'lot_id': lot_id})
    before = stock_counts._movements(db_cursor, lot_id)
    db_cursor.execute('SELECT count(*) n FROM ledger_current_transaction_lines WHERE lot_id=%s AND transaction_id=%s', (lot_id, txn))
    assert db_cursor.fetchone()['n'] == 1
    # Another lot in the same entry that is merged elsewhere is no movement of this lot.
    db_cursor.execute("INSERT INTO lots(product_id,lot_code) VALUES (%s,'OTHER-OLD'),(%s,'OTHER-NEW') RETURNING id",
                      (items['ingredient']['id'],) * 2)
    other, target = [r['id'] for r in db_cursor.fetchall()]
    db_cursor.execute('INSERT INTO transaction_lines(transaction_id,product_id,lot_id,quantity_lb) VALUES (%s,%s,%s,-2) RETURNING id',
                      (txn, items['ingredient']['id'], other))
    second = db_cursor.fetchone()['id']
    assert stock_counts._movements(db_cursor, lot_id) == before
    correct(db_cursor, 'transaction_lines', second, {'lot_id': target})
    assert stock_counts._movements(db_cursor, lot_id) == before
    correct(db_cursor, 'transactions', txn, {'status': 'voided'}, 'void')
    assert stock_counts._movements(db_cursor, lot_id) != before


def test_stock_that_changed_under_the_posting_saves_nothing(client, db_cursor, items, actors, on, monkeypatch):
    key, before = actors['floor']['key'], book(items, db_cursor)
    waiting = prepare(client, 'adjust', body(items, before - 5), key)
    real, calls = main.lot_on_hand, []

    def moved(cur, lot_id):                            # a void that lands after the posting's own line
        calls.append(lot_id)
        return real(cur, lot_id) + 10
    monkeypatch.setattr(main, '_adjust_commit_core', _patched(main._adjust_commit_core, main, 'lot_on_hand', moved))
    late = commit(client, waiting, key)
    assert calls and late.status_code == 409 and 'COUNT_BOOK_CHANGED' in late.text


def _patched(call, module, name, value):
    def run(*args, **kwargs):
        was = getattr(module, name)
        setattr(module, name, value)
        try:
            return call(*args, **kwargs)
        finally:
            setattr(module, name, was)
    return run


def test_the_reason_cannot_be_sent_on_the_old_direct_route(client, db_cursor, items, actors, people, pre_098_contract):
    db_cursor.execute(DESTINATIONS.read_text())
    db_cursor.execute(MIGRATION.read_text())
    before = book(items, db_cursor)
    r = client.post('/adjust', headers=headers(actors['owner']['key']), json={
        'mode': 'commit', 'product_name': items['ingredient']['name'], 'lot_code': items['ingredient']['lot_code'],
        'adjustment_lb': -3, 'reason': 'stock_count', 'reason_es': 'conteo', 'note': WHY})
    assert r.status_code == 422 and 'REASON_CODE_INVALID' in r.text and book(items, db_cursor) == before


def test_a_count_cannot_be_in_the_future(client, db_cursor, items, actors, on):
    ahead = (main.get_plant_now() + timedelta(days=30)).isoformat()
    error(same(client, items, book(items, db_cursor), occurred_at=ahead), 400, 'OCCURRED_AT_IN_FUTURE')


def test_an_open_shortage_is_still_resolved_on_its_own(client, db_cursor, items, actors, on):
    open_shortage(client, db_cursor, items, actors)
    assert book(items, db_cursor) < 0
    error(client.post('/adjust/prepare', json=body(items, 10), headers=headers(actors['floor']['key'])),
          409, 'SHORTAGE_OPEN_RESOLVE_INSTEAD')


def test_corrections_entered_on_adjust_with_a_counting_reason_are_on_the_list_too(client, db_cursor, items, actors, on):
    key, before = actors['floor']['key'], book(items, db_cursor)
    for delta, reason in ((-3, 'count_unknown'), (4, 'physical_count'), (-1, 'damaged_thrown_out')):
        p = prepare(client, 'adjust', {'lot_id': items['ingredient']['lot_id'], 'delta_lb': delta, 'reason_code': reason, 'note': WHY}, key)
        assert 'count' not in p['draft'] and commit(client, p, key).status_code == 200
    assert [(r['expected_lb'], r['counted_lb']) for r in listed(client)] == [(before - 3, before + 1), (before, before - 3)]


def test_arturo_or_michael_marks_a_difference_as_reviewed(client, db_cursor, items, actors, on):
    _, done = count(client, items, book(items, db_cursor) - 5, actors['floor']['key'])
    [row] = listed(client, 'Arturo')
    for who in ('Luz', 'Miriam'):
        error(client.get('/stock-counts', headers=named(who)), 403, 'COUNTS_ARTURO_MICHAEL_ONLY')
        error(client.get(f'/stock-counts/{row["id"]}/batches', headers=named(who)), 403, 'COUNTS_ARTURO_MICHAEL_ONLY')
        error(client.post(f'/stock-counts/{row["id"]}/review', json={}, headers=named(who)), 403, 'COUNTS_ARTURO_MICHAEL_ONLY')
    saved = client.post(f'/stock-counts/{row["id"]}/review', json={'note': 'Scale was off'}, headers=named('Michael')).json()
    assert saved['count']['status'] == 'reviewed' and saved['count']['review_note'] == 'Scale was off'
    again = client.post(f'/stock-counts/{row["id"]}/review', json={'note': 'Other'}, headers=named('Arturo')).json()
    assert again['replayed'] is True and again['count']['review_note'] == 'Scale was off'
    assert listed(client) == [] and listed(client, show='all')[0]['reviewed_by'] == saved['count']['reviewed_by']
    matched = same(client, items, book(items, db_cursor)).json()['count']
    error(client.post(f'/stock-counts/{matched["id"]}/review', json={}, headers=named('Michael')), 409, 'NOTHING_TO_REVIEW')
    error(client.post('/stock-counts/999999/review', json={}, headers=named('Michael')), 404, 'COUNT_NOT_FOUND')


def days_ago(cur, count_id, days):
    cur.execute("UPDATE stock_counts SET counted_at=counted_at-%s*interval '1 day' WHERE id=%s", (days, count_id))


def test_three_counts_in_a_row_off_are_flagged_and_a_good_or_voided_one_breaks_the_row(client, db_cursor, items, actors, on):
    key = actors['floor']['key']
    done = {}
    for days in (21, 14, 7, 0):
        _, done[days] = count(client, items, book(items, db_cursor) - 1, key)
        days_ago(db_cursor, listed(client, show='all')[0]['id'], days)
    rows = listed(client)
    assert [(r['in_a_row'], r['flagged']) for r in rows] == [(4, True), (3, True), (2, False), (1, False)]
    # Two lots or two entries on one day are one count.
    count(client, items, book(items, db_cursor) - 1, key)
    assert max(r['in_a_row'] for r in listed(client)) == 4
    # A voided correction is no count.
    void = client.post(f'/void/{done[14]["transaction_id"]}', json={'reason': 'Entered on the wrong lot'}, headers=headers(actors['owner']['key']))
    assert void.status_code == 200, void.text
    assert max(r['in_a_row'] for r in listed(client)) == 3
    assert [r for r in listed(client, show='all') if r['status'] == 'voided'][0]['flagged'] is False
    good = same(client, items, book(items, db_cursor)).json()['count']
    days_ago(db_cursor, good['id'], 3)
    assert max(r['in_a_row'] for r in listed(client)) == 2


def test_a_correction_shows_the_batches_since_the_count_before(client, db_cursor, items, actors, on):
    key, now = actors['floor']['key'], main.get_plant_now()

    def make(days):
        p = prepare(client, 'make', {'product_id': items['batch']['id'], 'batches': 1, 'confirmed_sku': True,
                                     'occurred_at': (now - timedelta(days=days)).isoformat()}, actors['owner']['key'])
        r = commit(client, p, actors['owner']['key'], acknowledged_warnings=[w['code'] for w in p['warnings']])
        assert r.status_code == 200, r.text
        return r.json()['transaction_id']

    old, recent = make(9), make(2)
    _, before = count(client, items, book(items, db_cursor) - 1, key)
    first = listed(client)[0]
    r = client.get(f'/stock-counts/{first["id"]}/batches', headers=named('Arturo')).json()
    assert r['since'] is None and [b['transaction_id'] for b in r['batches']] == [recent, old]
    days_ago(db_cursor, first['id'], 5)
    count(client, items, book(items, db_cursor) - 1, key)
    late = make(1)                                     # baked yesterday, typed in after the count
    second = listed(client)[0]
    r = client.get(f'/stock-counts/{second["id"]}/batches', headers=named('Michael')).json()
    assert r['since'] and [(b['transaction_id'], b['entered_after_count']) for b in r['batches']] == [(late, True), (recent, False)]
    # Counted again on the same day: the batches start after this lot's own count of that morning.
    db_cursor.execute("UPDATE stock_counts SET counted_at=counted_at-interval '1 minute' WHERE id=%s", (second['id'],))
    same(client, items, book(items, db_cursor))
    third = listed(client, show='all')[0]
    again = client.get(f'/stock-counts/{third["id"]}/batches', headers=named('Michael')).json()
    assert again['batches'] == [] and again['since'] > r['since']
    assert r['batches'][0]['used_lb'] > 0 and r['batches'][0]['product'] and r['batches'][0]['used_lots']


def test_with_098_a_bought_ingredient_still_cannot_be_counted_up(client, db_cursor, items, actors, people):
    db_cursor.execute(DESTINATIONS.read_text())
    db_cursor.execute((ROOT / 'migrations/098_no_stock_by_hand.sql').read_text())
    db_cursor.execute(MIGRATION.read_text())
    before = book(items, db_cursor)
    up = client.post('/adjust/prepare', json=body(items, before + 5), headers=headers(actors['floor']['key']))
    error(up, 422, 'NO_STOCK_BY_HAND')
    count(client, items, before - 5, actors['floor']['key'])
    assert len(listed(client)) == 1
    count(client, items, 0, actors['floor']['key'])          # counted nothing left: 0 is an amount too
    assert book(items, db_cursor) == 0 and len(listed(client)) == 2


def test_before_116_nothing_changes(client, db_cursor, items, actors, people, pre_098_contract):
    db_cursor.execute(DESTINATIONS.read_text())
    before = book(items, db_cursor)
    error(client.post('/adjust/prepare', json=body(items, before - 1), headers=headers(actors['floor']['key'])), 409, 'COUNT_UNAVAILABLE')
    error(same(client, items, before), 409, 'COUNT_UNAVAILABLE')
    assert client.get('/stock-counts', headers=named('Michael')).json()['available'] is False
    p = prepare(client, 'adjust', {'lot_id': items['ingredient']['lot_id'], 'delta_lb': -3, 'reason_code': 'count_unknown', 'note': WHY},
                actors['floor']['key'])
    assert commit(client, p, actors['floor']['key']).status_code == 200
    rules = client.get('/entry/lots?rules_only=true', headers=headers(actors['floor']['key'])).json()
    assert rules['stock_counts'] is False


def test_the_migration_runs_twice_and_its_undo_keeps_recorded_counts(client, db_cursor, items, actors, on):
    db_cursor.execute(MIGRATION.read_text())
    db_cursor.execute(DOWN.read_text())
    db_cursor.execute("SELECT to_regclass('public.stock_counts') AS t")
    assert db_cursor.fetchone()['t'] is None
    db_cursor.execute(DOWN.read_text())
    db_cursor.execute(MIGRATION.read_text())
    count(client, items, book(items, db_cursor) - 1, actors['floor']['key'])
    db_cursor.execute('SAVEPOINT undo')
    with pytest.raises(psycopg2.errors.RaiseException, match='counts on record'):
        db_cursor.execute(DOWN.read_text())
    db_cursor.execute('ROLLBACK TO SAVEPOINT undo')


@pytest.mark.parametrize('before,delta,expected', [(240,25,True),(250,-25,False),(250.1,25.01,False),(249.9999,25,True),(100,24.99,False),
                                                   (0,25,True),(240,-25,True),(6000,501,True)])
def test_count_email_threshold(client, db_cursor, items, actors, on, monkeypatch, before, delta, expected):
    import adjustment_alerts as alerts
    monkeypatch.setattr(alerts, 'kick', lambda *a: None)
    offset = before - book(items, db_cursor)
    if offset:
        count(client, items, before, actors['floor']['key'])
    draft, done = count(client, items, before + delta, actors['floor']['key'])
    assert bool(draft['draft']['correction_review'].get('owner_email')) == expected
    db_cursor.execute('SELECT * FROM adjustment_alerts WHERE transaction_id=%s', (done['transaction_id'],))
    rows = db_cursor.fetchall()
    assert len(rows) == int(expected)
    if expected:
        text = alerts.compose(alerts.facts(db_cursor, rows[0]))['text']
        assert ('10%' in text) == (abs(delta) <= 500)


@pytest.mark.parametrize('unit,weight,quantity', [('cases',25,50), ('bags',25,2)])
def test_count_percentage_compares_pounds(unit, weight, quantity):
    import exceptions_enforcement as rules
    # Weighted cases already have a delta in pounds. Bags need conversion.
    product = {'name': 'Oats', 'uom': unit, 'case_size_lb': weight, 'pack_size_lbs': weight}
    for balance, email in [(499, True), (500, False)]:
        if unit == 'bags':
            balance /= weight
        review = rules.correction_review(main, 'adjust', product, quantity, book_balance_before=balance,
                                         reason_code='physical_count', immediate=True)
        assert review['lb_equivalent'] == 50
        assert bool(review.get('owner_email')) == email
        assert ('OVER_10_PERCENT_OF_BOOK' in review['rules']) == email


def test_case_count_draft_and_email_use_same_pounds(client, db_cursor, items, actors, on, monkeypatch):
    import adjustment_alerts as alerts
    monkeypatch.setattr(alerts, 'kick', lambda *a: None)
    db_cursor.execute("UPDATE products SET uom='cases', case_size_lb=25 WHERE id=%s", (items['ingredient']['id'],))
    draft, done = count(client, items, 75, actors['floor']['key'])
    review = draft['draft']['correction_review']
    assert review['owner_email'] and review['lb_equivalent'] == -25
    db_cursor.execute('SELECT * FROM adjustment_alerts WHERE transaction_id=%s', (done['transaction_id'],))
    assert '10%' in alerts.compose(alerts.facts(db_cursor, db_cursor.fetchone()))['text']


def test_small_wrong_lot_never_gets_count_wording(client, db_cursor, items, actors, on):
    from tests.test_exceptions_enforcement import adjust
    import adjustment_alerts as alerts
    key = actors['floor']['key']
    ticket = prepare(client, 'adjust', adjust(items, -40, 'wrong_lot', note='Moved to the correct lot'), key)
    result = commit(client, ticket, key).json()
    txn = result['transaction_id']
    db_cursor.execute('SELECT 1 FROM adjustment_alerts WHERE transaction_id=%s', (txn,))
    assert not db_cursor.fetchone()
    text = alerts.compose(alerts.facts(db_cursor, {'transaction_id': txn, 'lb': -40}))['text']
    assert '10%' not in text and 'over 500' not in text


def test_small_bag_count_uses_the_same_unit_for_both_sides(client, db_cursor, items, actors, on):
    db_cursor.execute("UPDATE products SET uom='bags', pack_size_lbs=25 WHERE id=%s", (items['ingredient']['id'],))
    draft, done = count(client, items, 102, actors['floor']['key'])
    review = draft['draft']['correction_review']
    assert review['pct_of_book'] == .02 and not review.get('owner_email')
    db_cursor.execute('SELECT 1 FROM adjustment_alerts WHERE transaction_id=%s', (done['transaction_id'],))
    assert not db_cursor.fetchone()
