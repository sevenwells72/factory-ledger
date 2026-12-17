"""The hold after a wrong-lot correction (migration 119, wrong_lot_holds.py).
LOCAL test database only. Owner decisions of 2026-12-16."""
import time
from contextlib import contextmanager
from pathlib import Path
from uuid import uuid4

import psycopg2
import psycopg2.errors
import pytest

import adjustment_alerts
import lot_holds
import main
import person_notices
import shift_summary
import wrong_lot_holds
from tests.test_actor_attribution import actors, client  # noqa: F401
from tests.test_trace_batch_input_tree import post
from tests.test_trusted_browsers import migrated, people  # noqa: F401
from tests import test_wrong_lot as wl
from tests.test_wrong_lot import READ, before_118, codes, named, on, reviews  # noqa: F401
from tests.test_write_tickets import commit, error, headers
from tests.test_write_tickets_part2 import prepare

pytestmark = pytest.mark.db
ROOT = Path(__file__).resolve().parents[1]
M = ROOT / 'migrations'
MIGRATION = M / '119_wrong_lot_holds.sql'
DOWN = M / 'down/119_wrong_lot_holds_down.sql'
BEFORE_119 = ('101_kosher_oats_guard.sql', '103_yoshon_receiving.sql', '105_lot_holds.sql', '106_yashan_seasons.sql',
              '112_lot_rehold.sql', '113_owner_press_choice.sql')
MYSELF = {'pressed_by': 'michael'}
SNAPSHOT = '''SELECT (SELECT count(*) FROM transactions) AS entries, (SELECT count(*) FROM transaction_lines) AS lines,
                     (SELECT jsonb_object_agg(lot_id, q) FROM (SELECT lot_id, sum(quantity_lb) AS q FROM transaction_lines
                      GROUP BY lot_id) x) AS balances'''


KEY, kicks = [None], []


def record(client, data, _what):
    return wl.record(client, data, KEY[0])


def void(client, key, txn):
    r = client.post(f'/void/{txn}', json={'reason': 'entered twice'}, headers=headers(key))
    assert r.status_code == 200, r.text


class Oats:
    """Recorded oats lot `r` (Yoshon) used by several batches; `reg` regular and `ek` Yoshon lots not used yet."""

    def __init__(self, cur, owner):
        self.cur, self.tag = cur, uuid4().hex[:8].upper()
        self.oats = self.product('Oats', 'ingredient', kosher_controlled=True)
        self.r, self.reg, self.ek = (self.lot(self.oats, code, tier, owner)
                                     for code, tier in (('R', 'extra_kosher'), ('REG', 'regular'), ('EK', 'extra_kosher')))
        for lot in (self.r, self.reg, self.ek):
            post(cur, 'receive', '2026-07-01 14:00', [(lot, 20000)])
        sunshine, setton = (self.product(f'Batch {b}', 'batch', brand=b) for b in ('Sunshine', 'Setton'))
        kosher = self.product('Batch Kosher', 'batch', kosher_tier='extra_kosher')
        cns = self.product('Batch CNS', 'batch', brand='CNS')
        self.sun, self.sun_make = self.make(sunshine, 'SUN', '2026-12-02 14:00', self.r)
        self.setton, _ = self.make(setton, 'SET', '2026-12-03 14:00', self.r)
        self.kosher, _ = self.make(kosher, 'KOS', '2026-12-04 14:00', self.r)
        self.cns, self.cns_make = self.make(cns, 'CNS', '2026-12-02 15:00', self.r)
        self.old, self.old_make = self.make(sunshine, 'OLD', '2026-08-10 14:00', self.r)        # before the season
        self.gone, self.gone_make = self.make(sunshine, 'GONE', '2026-11-20 14:00', self.r)
        self.other, _ = self.make(sunshine, 'OTH', '2026-12-05 14:00', self.ek)
        self.finished = self.product('Sunshine 25 lb', 'finished', brand='Sunshine')
        self.packed, self.pack = self.make(self.finished, 'PKD', '2026-12-06 14:00', self.sun, lb=200, kind='pack')
        self.ship, _ = post(cur, 'ship', '2026-12-07 14:00', [(self.packed, -50)], customer_name='Customer One',
                            order_reference='PO-77')
        post(cur, 'ship', '2026-11-25 14:00', [(self.gone, -500)], customer_name='Customer Gone', order_reference='PO-12')

    def product(self, name, kind, **fields):
        values = {'name': f'{name} {self.tag}', 'type': kind, 'uom': 'lb', **fields}
        self.cur.execute(f"INSERT INTO products({','.join(values)}) VALUES ({','.join(['%s'] * len(values))}) RETURNING id",
                         list(values.values()))
        return self.cur.fetchone()['id']

    def lot(self, product, code, tier='regular', owner=None):
        self.cur.execute('''INSERT INTO lots(product_id,lot_code,entry_source,kosher_tier,kosher_attested_by_actor_id,kosher_attested_at)
                            VALUES (%s,%s,'received',%s,%s,CASE WHEN %s::int IS NULL THEN NULL ELSE now() END) RETURNING id''',
                         (product, f'{code}-{self.tag}', tier, *([owner if tier != 'regular' else None] * 2)))
        return product, self.cur.fetchone()['id']

    def make(self, product, code, stamp, source, lb=500, kind='make'):
        lot = self.lot(product, code)
        txn, _ = post(self.cur, kind, stamp, [(source, -lb), (lot, lb)])
        return lot, txn

    def body(self, used=None, entry=None, lb=300):
        data = {'lot_id': self.r[1], 'delta_lb': lb, 'reason_code': 'wrong_lot', 'note': 'Wrong tag was read at the mixer'}
        if used:
            data['other_lot_id'] = used[1]
        if entry:
            data['wrong_entry_id'] = entry
        return data


def switch_on(cur):
    cur.execute(MIGRATION.read_text())


@pytest.fixture
def before_119(db_cursor, on, people, actors, monkeypatch):
    KEY[0] = actors['floor']['key']
    for name in BEFORE_119:
        db_cursor.execute((M / name).read_text())
    db_cursor.execute('SELECT count(*) AS n FROM yashan_seasons WHERE replaced_at IS NULL')
    if not db_cursor.fetchone()['n']:
        db_cursor.execute("INSERT INTO yashan_seasons(starts_on,ends_on,note,set_by_actor_id) VALUES "
                          "('2026-09-25','2027-04-20','test season',%s)", (people['michael'],))
    monkeypatch.setattr(wrong_lot_holds, 'kick', lambda api: kicks.append(1) or True)
    monkeypatch.setattr(wrong_lot_holds, 'BUSY_SECONDS', 0.0)
    kicks.clear()
    return Oats(db_cursor, people['michael'])




@pytest.fixture
def oats(db_cursor, before_119):
    switch_on(db_cursor)
    return before_119


def held(cur):
    """{lot id: [(certainty, carried)]} of every open hold."""
    cur.execute('''SELECT h.lot_id, root.detail->>'certainty' AS certainty, h.root_hold_id IS NOT NULL AS carried, h.reason_code
                   FROM lot_holds h JOIN lot_holds root ON root.id=COALESCE(h.root_hold_id,h.id)
                   WHERE h.released_at IS NULL ORDER BY h.id''')
    found = {}
    for r in cur.fetchall():
        found.setdefault(r['lot_id'], []).append((r['certainty'], r['carried']))
    return found


def items(cur, txn=None):
    cur.execute("SELECT * FROM exceptions WHERE kind='WRONG_LOT_HOLD' AND (%s::int IS NULL OR transaction_id=%s) ORDER BY id", (txn, txn))
    return cur.fetchall()


def emails(cur, txn):
    """Every message about this correction that goes to an email address."""
    cur.execute("SELECT * FROM notices WHERE source_key LIKE %s AND email_status<>'none' ORDER BY id", (f'%:{txn}',))
    sent = list(cur.fetchall())
    cur.execute('SELECT * FROM adjustment_alerts WHERE transaction_id=%s', (txn,))
    return sent + list(cur.fetchall())


def check(cur, txn):
    cur.execute('SELECT * FROM wrong_lot_hold_checks WHERE transaction_id=%s', (txn,))
    return cur.fetchone()


def release(client, item, name='Michael', **press):
    return client.post(f'/exceptions/{item}/resolve', headers=named(name),
                       json={'resolution_kind': 'released', 'note': 'Checked the bag tags', **(press or MYSELF)})


def seen_stock(cur):
    cur.execute(SNAPSHOT)
    return dict(cur.fetchone())


# ── Rule 2: the batch is known and the oats really used are not Yoshon ──

def test_certain_holds_the_batch_and_everything_packed_from_it(client, db_cursor, oats):
    prepared, done = record(client, oats.body(used=oats.reg, entry=oats.sun_make), 'rule-2')
    note = next(w for w in prepared['warnings'] if w['code'] == 'WRONG_LOT_HOLD')
    assert 'SUN-' in note['message'] and note['requires_ack'] is False and 'RETENIDO' in note['message_es']
    assert held(db_cursor) == {oats.sun[1]: [('certain', False)], oats.packed[1]: [('certain', True)]}
    txn = done['transaction_id']
    item, = items(db_cursor, txn)
    detail = item['detail']
    assert item['lot_id'] == oats.sun[1] and item['receipt_number'] == done['receipt_number'] and item['status'] == 'open'
    assert detail['certainty'] == 'certain' and detail['message'].startswith('CERTAIN') and detail['message_es'].startswith('SEGURO')
    assert {(x['lot_id'], x['on_hand_lb']) for x in detail['lots']} == {(oats.sun[1], 300), (oats.packed[1], 150)}
    sent, = emails(db_cursor, txn)
    assert sent['kind'] == 'wrong_lot_hold' and sent['recipient_name'] == 'Michael'
    for part in (f'R-{oats.tag}', f'REG-{oats.tag}', '300 lb', f'SUN-{oats.tag}', f'PKD-{oats.tag}', 'CERTAIN', 'Customer One', 'PO-77',
                 '2026-12-07', '50 lb', 'on hold now', 'no customer was contacted'):
        assert part in sent['body'], part
    assert 'SEGURO' in sent['body_es'] and 'Customer One' in sent['body_es']
    assert done['wrong_lot']['holds']['outcome'] == 'held'
    assert [w['code'] for w in done['warnings']] == ['WRONG_LOT_HOLD_SAVED']
    assert check(db_cursor, txn)['outcome'] == 'held' and check(db_cursor, txn)['told'] and not kicks


def test_judged_by_the_day_the_batch_was_made(client, db_cursor, oats):
    _, done = record(client, oats.body(used=oats.reg, entry=oats.old_make), 'out-of-season')
    assert held(db_cursor) == {} and not items(db_cursor) and check(db_cursor, done['transaction_id'])['outcome'] == 'none'


def test_a_batch_voided_since_is_held_too(client, db_cursor, oats, actors):
    """It comes back with its stock when the void is undone."""
    void(client, actors['owner']['key'], oats.sun_make)
    record(client, oats.body(used=oats.reg, entry=oats.sun_make), 'voided-batch')
    assert oats.sun[1] in held(db_cursor)


# ── Rules 3 and 5: the batch is not known ──

@pytest.mark.parametrize('known', [True, False], ids=['rule 3', 'rule 5'])
def test_not_sure_holds_every_unshipped_batch_as_possible(client, db_cursor, oats, known):
    prepared, done = record(client, oats.body(used=oats.reg if known else None), 'rule-3')
    txn = done['transaction_id']
    assert held(db_cursor) == {oats.sun[1]: [('possible', False)], oats.packed[1]: [('possible', True)],
                               oats.setton[1]: [('possible', False)], oats.kosher[1]: [('possible', False)]}
    found = items(db_cursor, txn)
    assert {i['lot_id'] for i in found} == {oats.sun[1], oats.setton[1], oats.kosher[1]}
    assert all(i['detail']['message'].startswith('ONLY POSSIBLE') and i['detail']['message_es'].startswith('SOLO POSIBLE') for i in found)
    sent, = emails(db_cursor, txn)
    assert 'only POSSIBLE: 3 batches' in sent['body'] and 'Customer Gone' in sent['body'] and 'not on hold' in sent['body']
    assert 'CERTAIN' not in sent['body']
    review, = reviews(db_cursor, txn)
    assert review['detail']['holds']['shipped_out'][0]['shipments'][0]['customer_name'] == 'Customer Gone'
    assert '3 batches go ON HOLD' in next(w for w in prepared['warnings'] if w['code'] == 'WRONG_LOT_HOLD')['message']


def test_possible_batches_are_released_one_by_one(client, db_cursor, oats, monkeypatch):
    _, done = record(client, oats.body(used=oats.reg), 'release-one')
    item = next(i for i in items(db_cursor, done['transaction_id']) if i['lot_id'] == oats.sun[1])
    error(release(client, item['id'], pressed_by=None), 422, 'PRESS_CHOICE_REQUIRED')
    assert release(client, item['id']).status_code == 200
    left = held(db_cursor)
    assert oats.sun[1] not in left and oats.packed[1] not in left and oats.setton[1] in left and oats.kosher[1] in left
    shown = client.get(f'/exceptions/{item["id"]}', headers=named('Michael')).json()
    assert shown['owner_press']['pressed_by'] == 'michael' and shown['status'] == 'resolved'


def test_a_batch_an_earlier_correction_put_on_the_lot_counts_as_using_it(client, db_cursor, oats):
    record(client, {**oats.body(used=oats.r, entry=None, lb=100), 'lot_id': oats.ek[1],
                    'wrong_entry_id': _make_of(db_cursor, oats.other)}, 'first')
    assert held(db_cursor) == {}
    record(client, oats.body(used=oats.reg), 'second')
    assert oats.other[1] in held(db_cursor)


def _make_of(cur, lot):
    cur.execute('SELECT transaction_id FROM transaction_lines WHERE lot_id=%s AND quantity_lb>0 ORDER BY id LIMIT 1', (lot[1],))
    return cur.fetchone()['transaction_id']


def test_only_the_really_used_lot_known_holds_batches_of_every_other_oats_lot(client, db_cursor, oats):
    """Started from the regular lot, other lot and batch not known: rule 3 with the recorded lot not known either."""
    body = {'lot_id': oats.reg[1], 'delta_lb': -300, 'reason_code': 'wrong_lot', 'note': 'Wrong tag was read at the mixer'}
    _, done = record(client, body, 'used-only')
    assert {oats.sun[1], oats.setton[1], oats.kosher[1], oats.other[1], oats.packed[1]} <= set(held(db_cursor))
    assert oats.cns[1] not in held(db_cursor) and oats.old[1] not in held(db_cursor)
    assert 'a lot that is not known' in emails(db_cursor, done['transaction_id'])[0]['body']


# ── Rule 4: the batch is known, the other oats lot is not ──

def test_known_batch_unknown_oats_is_held_as_possible(client, db_cursor, oats):
    _, done = record(client, oats.body(entry=oats.sun_make), 'rule-4')
    assert held(db_cursor) == {oats.sun[1]: [('possible', False)], oats.packed[1]: [('possible', True)]}
    item, = items(db_cursor, done['transaction_id'])
    assert 'ONLY POSSIBLE' in item['detail']['why'] and 'may not be Yoshon' in item['detail']['why']


# ── Rule 10: nothing is held ──

@pytest.mark.parametrize('case', ['yoshon', 'yoshon not sure', 'other product', 'out of season'])
def test_nothing_is_held(client, db_cursor, oats, case):
    body = {'yoshon': oats.body(used=oats.ek, entry=oats.sun_make), 'yoshon not sure': oats.body(used=oats.ek),
            'other product': oats.body(used=oats.reg, entry=oats.cns_make),
            'out of season': oats.body(used=oats.reg, entry=oats.old_make)}[case]
    prepared, done = record(client, body, 'none-' + case)
    txn = done['transaction_id']
    assert held(db_cursor) == {} and not items(db_cursor) and 'WRONG_LOT_HOLD' not in codes(prepared)
    assert 'holds' not in done['wrong_lot'] and not done.get('warnings')
    assert check(db_cursor, txn)['outcome'] == 'none'
    db_cursor.execute("SELECT 1 FROM notices WHERE kind LIKE 'wrong_lot_hold%%'")
    assert db_cursor.fetchone() is None


# ── Rule 8: the lot really used is on hold ──

@pytest.fixture
def batch_lots(client, db_cursor, oats):
    """SUN is on hold; a pack was recorded from SIB, another lot of the same batch, and really used SUN."""
    cur = db_cursor
    sibling, _ = oats.make(oats.sun[0], 'SIB', '2026-12-04 10:00', oats.ek)
    finished, pack = oats.make(oats.finished, 'PK2', '2026-12-08 14:00', sibling, lb=200, kind='pack')
    post(cur, 'ship', '2026-12-09 14:00', [(finished, -20)], customer_name='Customer Two', order_reference='PO-88')
    record(client, oats.body(used=oats.reg, entry=oats.sun_make), 'hold-sun')
    return {'sibling': sibling, 'finished': finished, 'pack': pack}


def _batch_body(sibling, oats, entry=None):
    return {'lot_id': sibling[1], 'other_lot_id': oats.sun[1], 'delta_lb': 200, 'reason_code': 'wrong_lot',
            'note': 'Packed from the other rack', **({'wrong_entry_id': entry} if entry else {})}


def test_packed_lot_follows_the_batch_really_used_onto_hold(client, db_cursor, oats, batch_lots):
    assert batch_lots['finished'][1] not in held(db_cursor)
    _, done = record(client, _batch_body(batch_lots['sibling'], oats, batch_lots['pack']), 'rule-8')
    now = held(db_cursor)
    assert now[batch_lots['finished'][1]] == [('certain', True)] and batch_lots['sibling'][1] not in now
    txn = done['transaction_id']
    assert not items(db_cursor, txn)                # one hold, one release: the batch's own item
    review, = reviews(db_cursor, txn)
    assert 'PACKED_LOT_HELD' in review['detail']['review'] and review['detail']['holds']['held'][0]['shipments'][0]['customer_name'] == 'Customer Two'
    sent, = emails(db_cursor, txn)
    assert 'Customer Two' in sent['body'] and 'PO-88' in sent['body'] and f'PK2-{oats.tag}' in sent['body']
    root = next(i for i in items(db_cursor) if i['lot_id'] == oats.sun[1])
    assert release(client, root['id']).status_code == 200
    assert held(db_cursor) == {}


def test_batch_correction_first_then_the_batch_goes_on_hold(client, db_cursor, oats):
    """The same two facts in the other order end the same way."""
    sibling, _ = oats.make(oats.sun[0], 'SIB', '2026-12-04 10:00', oats.ek)
    finished, pack = oats.make(oats.finished, 'PK2', '2026-12-08 14:00', sibling, lb=200, kind='pack')
    record(client, _batch_body(sibling, oats, pack), 'batch-first')
    assert held(db_cursor) == {}
    record(client, oats.body(used=oats.reg, entry=oats.sun_make), 'oats-second')
    assert held(db_cursor)[finished[1]] == [('certain', True)]


def test_batch_lot_with_pack_not_sure_holds_packed_lots_as_possible(client, db_cursor, oats, batch_lots):
    _, done = record(client, _batch_body(batch_lots['sibling'], oats), 'rule-8-not-sure')
    assert held(db_cursor)[batch_lots['finished'][1]] == [('possible', False)]
    item, = items(db_cursor, done['transaction_id'])
    assert item['lot_id'] == batch_lots['finished'][1] and 'on hold' in item['detail']['why']


# ── Rule 6: only Michael releases ──

def test_only_michael_releases_and_void_or_a_later_correction_do_not(client, db_cursor, oats, actors):
    _, done = record(client, oats.body(used=oats.reg, entry=oats.sun_make), 'release-who')
    before, item = held(db_cursor), items(db_cursor)[0]
    for name in ('Arturo', 'Luz', 'Miriam'):
        assert release(client, item['id'], name).status_code == 403
    void(client, actors['owner']['key'], done['transaction_id'])
    assert held(db_cursor) == before
    record(client, {**oats.body(used=oats.ek, entry=oats.sun_make, lb=200)}, 'it was Yoshon after all')
    assert held(db_cursor) == before and items(db_cursor)[0]['status'] == 'open'
    assert release(client, item['id']).status_code == 200 and held(db_cursor) == {}


def test_held_lots_cannot_ship_and_say_why(client, db_cursor, oats):
    record(client, oats.body(used=oats.reg), 'no-ship')
    with pytest.raises(main.HTTPException) as refused:
        lot_holds.refuse(db_cursor, [oats.packed[1]])
    assert 'only POSSIBLE' in refused.value.detail['message'] and 'solo POSIBLE' in refused.value.detail['message_es']
    db_cursor.execute('SAVEPOINT ship_try')
    with pytest.raises(psycopg2.errors.RaiseException, match='LOT_ON_HOLD'):
        post(db_cursor, 'ship', '2026-12-16 14:00', [(oats.packed, -10)], customer_name='X')
    db_cursor.execute('ROLLBACK TO SAVEPOINT ship_try')
    row, = lot_holds.flag(db_cursor, [{'lot_id': oats.packed[1]}])
    assert row['on_hold'] and row['hold_possible'] and 'POSIBLE' in row['hold_why_es']
    choice, = lot_holds.held_lots(main, db_cursor, oats.packed[0])
    assert choice['hold_possible'] and 'on_hold' not in choice


def test_receipt_and_trace_tell_why(client, db_cursor, oats):
    _, done = record(client, oats.body(used=oats.reg, entry=oats.sun_make), 'shown')
    receipt = client.get('/receipts/' + done['receipt_number'], headers=named('Michael')).json()
    assert {(h['lot_id'], h['certainty'], h['carried']) for h in receipt['lot_holds']} == {
        (oats.sun[1], 'certain', False), (oats.packed[1], 'certain', True)}
    assert all(h['why'].startswith('CERTAIN') and h['why_es'].startswith('SEGURO') for h in receipt['lot_holds'])
    report = client.get(f'/dashboard/api/lot-report/R-{oats.tag}', params={'product_id': oats.oats, 'direction': 'forward'}, headers=READ).json()
    assert {h['lot_id'] for h in report['lot_holds']} == {oats.sun[1], oats.packed[1]}


def test_released_batch_can_go_back_on_hold_with_the_corrected_pack(client, db_cursor, oats, batch_lots):
    record(client, _batch_body(batch_lots['sibling'], oats, batch_lots['pack']), 'rule-8-again')
    root = next(i for i in items(db_cursor) if i['lot_id'] == oats.sun[1])
    assert release(client, root['id']).status_code == 200
    again = client.post(f'/exceptions/{root["id"]}/hold-again', headers=named('Michael'), json={'note': 'Second look', **MYSELF})
    assert again.status_code == 200, again.text
    assert set(held(db_cursor)) == {oats.sun[1], oats.packed[1], batch_lots['finished'][1]}


# ── One email, no stock change, everything else as before ──

def test_over_500_lb_and_two_kinds_is_still_one_email(client, db_cursor, oats):
    _, done = record(client, oats.body(used=oats.reg, entry=oats.sun_make, lb=600), 'one-email')
    sent, = emails(db_cursor, done['transaction_id'])
    assert 'over 500 lb' in sent['body'] and 'Yoshon' in sent['body']


def test_no_hold_over_500_lb_between_two_kinds_emails_as_before(client, db_cursor, oats):
    _, done = record(client, oats.body(used=oats.reg, entry=oats.cns_make, lb=600), 'as-before')
    assert {e['kind'] for e in emails(db_cursor, done['transaction_id'])} == {'wrong_lot_status', 'large_adjustment'}


def test_holds_change_no_stock(client, db_cursor, before_119):
    """The same correction with and without 119 leaves the same ledger."""
    results = []
    for with_holds in (False, True):
        db_cursor.execute('SAVEPOINT both_ways')
        if with_holds:
            switch_on(db_cursor)
        record(client, before_119.body(used=before_119.reg), f'same-stock-{with_holds}')
        results.append(seen_stock(db_cursor))
        assert bool(held(db_cursor)) is with_holds
        db_cursor.execute('ROLLBACK TO SAVEPOINT both_ways')
    assert results[0] == results[1]


def test_without_119_everything_is_as_before(client, db_cursor, before_119):
    prepared, done = record(client, before_119.body(used=before_119.reg, entry=before_119.sun_make), 'off')
    assert 'WRONG_LOT_HOLD' not in codes(prepared) and 'holds_on' not in prepared['draft']['wrong_lot']
    assert 'No hold is placed or released.' in next(w for w in prepared['warnings'] if w['code'] == 'WRONG_LOT_STATUS_DIFFERS')['message']
    assert held(db_cursor) == {} and [e['kind'] for e in emails(db_cursor, done['transaction_id'])] == ['wrong_lot_status']
    db_cursor.execute("SELECT to_regclass('wrong_lot_hold_checks') AS t")
    assert db_cursor.fetchone()['t'] is None


def test_corrections_from_before_the_switch_are_never_held(client, db_cursor, before_119):
    record(client, before_119.body(used=before_119.reg, entry=before_119.sun_make), 'earlier')
    switch_on(db_cursor)
    assert wrong_lot_holds.retry(one(db_cursor))['tried'] == 0 and held(db_cursor) == {}


def test_the_email_stays_inside_its_limit_and_says_what_was_left_out(db_cursor, oats):
    batch = {'lot_id': 1, 'lot_code': 'B' * 20, 'product_name': 'Batch Sunshine Something Long', 'made_on': '2026-12-01', 'hold': True,
             'on_hand_lb': 100.0, 'shipped_lb': 10.0, 'receipt_number': None,
             'lots': [{'lot_id': 1, 'lot_code': 'B' * 20, 'product_name': 'Batch', 'on_hand_lb': 100.0}],
             'shipments': [{'lot_code': 'L', 'customer_name': 'Customer', 'order': 'SO-1', 'shipped_on': '2026-12-02', 'quantity_lb': 1}] * 9}
    facts = {'receipt_number': 'AJ-1', 'transaction_id': 1, 'recorded_lot_code': 'R', 'used_lot_code': None, 'actor_name': None,
             'product_name': 'Oats', 'lb': 900, 'entry_label': None, 'entry_label_es': None, 'labels': dict.fromkeys(
                 ('recorded', 'used', 'recorded_es', 'used_es'))}
    plan = lambda count: {'certainty': 'possible', 'basis': 'oats', 'batches': [batch] * count}
    for es in (0, 1):
        full = wrong_lot_holds._email(facts, plan(60), es)
        assert full.count('SO-1') == 540 and 8000 < len(full) <= 95000      # every shipment of every batch
        huge = wrong_lot_holds._email(facts, plan(3000), es)
        assert len(huge) <= 95000 and '500 lb' in huge and ('has every one', 'las tiene todas')[es] in huge


def test_a_long_notice_is_kept_whole(db_cursor, oats):
    db_cursor.execute("SELECT count(*) AS n FROM pg_constraint WHERE conrelid='notices'::regclass AND pg_get_constraintdef(oid) LIKE '%%100000%%'")
    assert db_cursor.fetchone()['n'] == 2
    text = {'subject': 'S', 'subject_es': 'S', 'body': 'x' * 50000, 'body_es': 'y' * 50000}
    assert wrong_lot_holds._tell(main, db_cursor, {'transaction_id': 1, 'receipt_number': None}, text)
    db_cursor.execute("SELECT length(body) AS b, length(body_es) AS e FROM notices WHERE source_key='wrong_lot_hold:1'")
    assert dict(db_cursor.fetchone()) == {'b': 50000, 'e': 50000}


# ── A hold that fails ──

def one(cur):
    @contextmanager
    def transaction():
        cur.execute('SAVEPOINT retry_own')
        try:
            yield cur
            cur.execute('RELEASE SAVEPOINT retry_own')
        except Exception:
            cur.execute('ROLLBACK TO SAVEPOINT retry_own')
            raise
    return transaction


def broken(*_a, **_k):
    raise RuntimeError('hold failed on purpose')


def test_a_failed_hold_keeps_the_correction_and_reaches_michael(client, db_cursor, oats, monkeypatch):
    with monkeypatch.context() as m:
        m.setattr(wrong_lot_holds, '_place', broken)
        _, done = record(client, oats.body(used=oats.reg, entry=oats.sun_make, lb=600), 'fails')
    txn = done['transaction_id']
    assert float(main.lot_on_hand(db_cursor, oats.reg[1])) == 19400 and held(db_cursor) == {} and not items(db_cursor)
    sent, = emails(db_cursor, txn)
    assert sent['kind'] == 'wrong_lot_hold_failed' and 'NOTHING IS ON HOLD' in sent['body'] and f'SUN-{oats.tag}' in sent['body']
    review, = reviews(db_cursor, txn)
    assert 'HOLD_FAILED' in review['detail']['review'] and 'COULD NOT' in review['detail']['message'] and 'NO PUDO' in review['detail']['message_es']
    assert check(db_cursor, txn)['outcome'] == 'failed' and kicks == [1]
    assert 'could not check or save the hold' in done['warnings'][0]['message']
    # It is tried again by itself: the hold lands, Michael hears it once more, and the review item says so.
    assert wrong_lot_holds.retry(one(db_cursor)) == {'tried': 1, 'held': 1, 'failed': 0}
    assert set(held(db_cursor)) == {oats.sun[1], oats.packed[1]}
    assert [e['kind'] for e in emails(db_cursor, txn)] == ['wrong_lot_hold_failed', 'wrong_lot_hold']
    assert 'it is saved now' in emails(db_cursor, txn)[1]['body']
    review, = reviews(db_cursor, txn)
    assert 'HOLD_SAVED_LATER' in review['detail']['review'] and 'HOLD_FAILED' not in review['detail']['review']
    assert check(db_cursor, txn)['failed_at'] is not None
    assert wrong_lot_holds.retry(one(db_cursor))['tried'] == 0


def test_a_database_error_inside_the_hold_is_undone_alone(client, db_cursor, oats, monkeypatch):
    with monkeypatch.context() as m:
        m.setattr(wrong_lot_holds, '_place', lambda cur, *a: cur.execute('SELECT 1/0'))
        _, done = record(client, oats.body(used=oats.reg, entry=oats.sun_make), 'db-error')
    assert reviews(db_cursor, done['transaction_id']) and held(db_cursor) == {}


def test_when_even_the_failure_cannot_be_written_it_is_found_and_retried(client, db_cursor, oats, monkeypatch):
    with monkeypatch.context() as m:
        for name in ('_place', '_keep', '_tell'):
            m.setattr(wrong_lot_holds, name, broken)
        m.setattr(wrong_lot_holds.wrong_lot, 'review_holds', broken)
        _, done = record(client, oats.body(used=oats.reg, entry=oats.sun_make, lb=600), 'all-broken')
    txn = done['transaction_id']
    assert check(db_cursor, txn) is None and kicks == [1]
    assert {e['kind'] for e in emails(db_cursor, txn)} == {'wrong_lot_status', 'large_adjustment'}       # the ones from before still go
    assert wrong_lot_holds.retry(one(db_cursor))['held'] == 1 and oats.sun[1] in held(db_cursor)


def test_a_notice_that_could_not_be_recorded_is_recorded_later(client, db_cursor, oats, monkeypatch):
    """Over 500 lb and two kinds of lot: still one email in the end, and a nightly run that cannot record it fails."""
    with monkeypatch.context() as m:
        m.setattr(person_notices, 'notify', lambda *a, **k: [])
        _, done = record(client, oats.body(used=oats.reg, entry=oats.sun_make, lb=600), 'no-notice')
        assert wrong_lot_holds.retry(one(db_cursor)) == {'tried': 1, 'held': 0, 'failed': 1}
    txn = done['transaction_id']
    assert oats.sun[1] in held(db_cursor) and not check(db_cursor, txn)['told'] and kicks == [1] and emails(db_cursor, txn) == []
    before = held(db_cursor)
    assert wrong_lot_holds.retry(one(db_cursor))['failed'] == 0
    assert [e['kind'] for e in emails(db_cursor, txn)] == ['wrong_lot_hold'] and check(db_cursor, txn)['told'] and held(db_cursor) == before


def test_a_busy_lot_is_tried_again_then_reported(client, db_cursor, oats, monkeypatch):
    calls = []

    def busy(cur, facts):
        calls.append(1)
        raise psycopg2.errors.LockNotAvailable()
    monkeypatch.setattr(wrong_lot_holds, 'BUSY_PAUSE', 0.01)
    with monkeypatch.context() as m:
        m.setattr(wrong_lot_holds, '_lock', busy)
        real = wrong_lot_holds._attempt
        m.setattr(wrong_lot_holds, '_attempt', lambda api, cur, txn, late=False: real(api, cur, txn, late, seconds=0.05))
        _, saved = record(client, oats.body(used=oats.reg, entry=oats.sun_make), 'busy')
    assert len(calls) > 1 and check(db_cursor, saved['transaction_id'])['outcome'] == 'failed'


def test_a_broken_draft_note_does_not_stop_the_draft(client, db_cursor, oats, monkeypatch):
    monkeypatch.setattr(wrong_lot_holds, 'survey', broken)
    prepared = prepare(client, 'adjust', oats.body(used=oats.reg), KEY[0])
    assert prepared['can_commit'] and 'WRONG_LOT_HOLD' not in codes(prepared)


def test_a_real_lock_wait_is_cut_short_and_the_limits_are_put_back(client, db_cursor, oats, monkeypatch):
    """Another session holds something the hold step needs, as an archive of the product would."""
    cur = db_cursor
    cur.execute("SELECT current_setting('lock_timeout') AS l, current_setting('statement_timeout') AS s")
    before = dict(cur.fetchone())
    with psycopg2.connect(main.DATABASE_URL) as other, other.cursor() as theirs:
        theirs.execute('SELECT pg_advisory_lock(119119)')
        real = wrong_lot_holds._place

        def waits(cur, *a):
            cur.execute('SELECT pg_advisory_xact_lock(119119)')
            return real(cur, *a)
        monkeypatch.setattr(wrong_lot_holds, '_place', waits)
        started = time.monotonic()
        _, done = record(client, oats.body(used=oats.reg, entry=oats.sun_make), 'real-lock')
        assert time.monotonic() - started < 3
        assert check(cur, done['transaction_id'])['outcome'] == 'failed' and held(cur) == {}
        theirs.execute('SELECT pg_advisory_unlock(119119)')
    cur.execute("SELECT current_setting('lock_timeout') AS l, current_setting('statement_timeout') AS s")
    assert dict(cur.fetchone()) == before
    assert wrong_lot_holds.retry(one(cur))['held'] == 1


# ── Voids that are undone, amended dates ──

def restore(cur, txn):
    main._append_transaction_correction(cur, txn, 'restore', 'voided by mistake', None, 'test')


def test_a_restored_pack_goes_on_hold_with_its_batch(client, db_cursor, oats, actors):
    repack, _ = oats.make(oats.finished, 'RPK', '2026-12-08 14:00', oats.packed, lb=20, kind='pack')
    void(client, actors['owner']['key'], oats.ship)
    void(client, actors['owner']['key'], oats.pack)
    record(client, oats.body(used=oats.reg, entry=oats.sun_make), 'pack-was-void')
    assert set(held(db_cursor)) == {oats.sun[1]}
    restore(db_cursor, oats.pack)
    assert set(held(db_cursor)) == {oats.sun[1], oats.packed[1], repack[1]}
    assert release(client, items(db_cursor)[0]['id']).status_code == 200 and held(db_cursor) == {}


def test_a_restored_batch_is_held_by_the_not_sure_correction_that_passed_it_over(client, db_cursor, oats, actors):
    void(client, actors['owner']['key'], _make_of(db_cursor, oats.setton))
    _, done = record(client, oats.body(used=oats.reg), 'batch-was-void')
    assert oats.setton[1] not in held(db_cursor)
    sun = next(i for i in items(db_cursor) if i['lot_id'] == oats.sun[1])
    assert release(client, sun['id']).status_code == 200
    restore(db_cursor, _make_of(db_cursor, oats.setton))
    now = held(db_cursor)
    assert now[oats.setton[1]] == [('possible', False)] and oats.sun[1] not in now       # what Michael released stays released
    db_cursor.execute("SELECT body FROM notices WHERE source_key LIKE 'wrong_lot_hold_restored:%%'")
    assert f'SET-{oats.tag}' in db_cursor.fetchone()['body']


def test_a_restore_notice_that_could_not_be_recorded_is_recorded_later(client, db_cursor, oats, actors, monkeypatch):
    void(client, actors['owner']['key'], _make_of(db_cursor, oats.setton))
    _, done = record(client, oats.body(used=oats.reg), 'restore-notice')
    with monkeypatch.context() as m:
        m.setattr(person_notices, 'notify', lambda *a, **k: [])
        restore(db_cursor, _make_of(db_cursor, oats.setton))
    assert not check(db_cursor, done['transaction_id'])['told'] and kicks == [1]
    void(client, actors['owner']['key'], done['transaction_id'])         # the hold stays, so the notice is still owed
    assert wrong_lot_holds.retry(one(db_cursor))['failed'] == 0
    db_cursor.execute("SELECT count(*) AS n FROM notices WHERE source_key LIKE 'wrong_lot_hold%%'")
    assert db_cursor.fetchone()['n'] == 2 and check(db_cursor, done['transaction_id'])['told']


def test_a_restore_is_refused_while_one_of_its_lots_is_in_use(client, db_cursor, oats, actors, monkeypatch):
    void(client, actors['owner']['key'], oats.old_make)
    seen = []

    class Busy:
        def __getattr__(self, name):
            return getattr(db_cursor, name)

        def execute(self, query, args=None):
            if 'FOR UPDATE NOWAIT' in query:
                seen.append(set(args[0]))
                raise psycopg2.errors.LockNotAvailable()
            return db_cursor.execute(query, args)
    with pytest.raises(main.HTTPException) as refused:
        wrong_lot_holds.after_restore(main, Busy(), oats.sun_make, None)
    assert refused.value.status_code == 409 and {oats.sun[1], oats.packed[1], oats.r[1]} <= seen[0]


def test_restoring_without_119_holds_nothing(client, db_cursor, before_119, actors):
    void(client, actors['owner']['key'], before_119.cns_make)
    restore(db_cursor, before_119.cns_make)
    assert held(db_cursor) == {}


@pytest.mark.parametrize('moved, day, expected', [('old_make', '2026-10-05', True), ('sun_make', '2026-08-05', False)])
def test_an_amended_production_date_decides_the_season(client, db_cursor, oats, moved, day, expected):
    main._append_transaction_correction(db_cursor, getattr(oats, moved), 'amend', 'wrong date', {'business_date': day}, 'test')
    record(client, oats.body(used=oats.reg, entry=getattr(oats, moved)), 'amended')
    assert bool(held(db_cursor)) is expected


def test_the_review_item_says_which_batches_were_released(client, db_cursor, oats):
    _, done = record(client, oats.body(used=oats.reg), 'released-shown')
    review, = reviews(db_cursor, done['transaction_id'])
    sun = next(i for i in items(db_cursor) if i['lot_id'] == oats.sun[1])
    assert release(client, sun['id']).status_code == 200
    shown = client.get(f'/exceptions/{review["id"]}', headers=named('Michael')).json()['detail']['holds']['held']
    assert {b['lot_id']: b.get('released', False) for b in shown} == {oats.sun[1]: True, oats.setton[1]: False, oats.kosher[1]: False}


def test_the_summary_reads_the_state_of_the_email_that_took_the_place(client, db_cursor, oats):
    from types import SimpleNamespace
    _, done = record(client, oats.body(used=oats.reg, entry=oats.sun_make, lb=600), 'summary')
    state = lambda: shift_summary.owner_email_state(db_cursor, SimpleNamespace(), done['transaction_id'])
    assert state() == 'pending'
    db_cursor.execute("UPDATE notices SET email_status='sent', sent_at=now() WHERE source_key=%s", (f'wrong_lot_hold:{done["transaction_id"]}',))
    assert state() == 'sent'
    # An earlier failure email that went out does not hide the hold's own email.
    db_cursor.execute("UPDATE notices SET email_status='pending', sent_at=NULL WHERE source_key=%s", (f'wrong_lot_hold:{done["transaction_id"]}',))
    wrong_lot_holds._tell(main, db_cursor, done, {k: 'x' for k in ('subject', 'subject_es', 'body', 'body_es')}, kind='wrong_lot_hold_failed')
    db_cursor.execute("UPDATE notices SET email_status='sent', sent_at=now() WHERE kind='wrong_lot_hold_failed'")
    assert state() == 'pending'
    # And neither does the first email hide the one about a batch brought back later.
    db_cursor.execute("UPDATE notices SET email_status='sent', sent_at=now() WHERE kind='wrong_lot_hold'")
    assert state() == 'sent'
    wrong_lot_holds._tell(main, db_cursor, done, {k: 'x' for k in ('subject', 'subject_es', 'body', 'body_es')}, about='_restored:5')
    assert state() == 'pending'
    db_cursor.execute("UPDATE notices SET email_status='unconfirmed' WHERE source_key LIKE 'wrong_lot_hold_restored%%'")
    assert state() == 'manual_check'


def test_a_check_and_an_undone_void_never_overlap(client, db_cursor, oats, actors):
    """Both take the same lock first; while another session holds it, the check fails, is told and is tried again."""
    key = "hashtext('wrong_lot_holds')"
    with psycopg2.connect(main.DATABASE_URL) as other, other.cursor() as theirs:
        theirs.execute(f'SELECT pg_advisory_lock({key})')
        void(client, actors['owner']['key'], _make_of(db_cursor, oats.setton))
        _, done = record(client, oats.body(used=oats.reg), 'overlap')
        assert check(db_cursor, done['transaction_id'])['outcome'] == 'failed'
        db_cursor.execute('SAVEPOINT waits')
        db_cursor.execute("SET LOCAL lock_timeout='100ms'")
        with pytest.raises(psycopg2.errors.LockNotAvailable):
            restore(db_cursor, _make_of(db_cursor, oats.setton))
        db_cursor.execute('ROLLBACK TO SAVEPOINT waits')
        theirs.execute(f'SELECT pg_advisory_unlock({key})')
    restore(db_cursor, _make_of(db_cursor, oats.setton))
    assert wrong_lot_holds.retry(one(db_cursor))['held'] == 1 and oats.setton[1] in held(db_cursor)



# ── One button releases everything one correction placed (Michael, 2026-12-16) ──

def plan_all(client, item, name='Michael'):
    return client.get(f'/exceptions/{item}/release-all', headers=named(name))


def release_all(client, item, hold_ids, name='Michael', note='Bag tags checked on all of them', **press):
    return client.post(f'/exceptions/{item}/release-all', headers=named(name),
                       json={'hold_ids': hold_ids, 'note': note, **(press or MYSELF)})


def open_rows(cur):
    cur.execute('SELECT id FROM lot_holds WHERE released_at IS NULL ORDER BY id')
    return [r['id'] for r in cur.fetchall()]


def test_release_all_lists_and_releases_every_batch_of_this_correction(client, db_cursor, oats):
    _, done = record(client, oats.body(used=oats.reg), 'release-all')
    found, stock = items(db_cursor, done['transaction_id']), seen_stock(db_cursor)
    shown = plan_all(client, found[1]['id'])
    assert shown.status_code == 200, shown.text
    plan = shown.json()
    assert {b['lot_id'] for b in plan['batches']} == {oats.sun[1], oats.setton[1], oats.kosher[1]} and plan['left_out'] == []
    sun = next(b for b in plan['batches'] if b['lot_id'] == oats.sun[1])
    assert [x['lot_id'] for x in sun['lots']] == [oats.sun[1], oats.packed[1]] and sun['certainty'] == 'possible'
    assert plan['hold_ids'] == open_rows(db_cursor) and plan['on_hand_lb'] == plan['can_ship_lb'] == 300 + 150 + 500 + 500
    assert plan['press_choice_required'] is True and plan['correction_receipt'] == done['receipt_number']
    assert len(held(db_cursor)) == 4                      # looking changes nothing
    done_all = release_all(client, found[1]['id'], plan['hold_ids'], pressed_by='assistant', go_ahead_words='Yes, release all nine')
    assert done_all.status_code == 200, done_all.text
    assert held(db_cursor) == {} and seen_stock(db_cursor) == stock and len(set(done_all.json()['receipt_numbers'])) == 3
    for item in found:                                    # each batch keeps its own receipt, note and press
        view = client.get(f'/exceptions/{item["id"]}', headers=named('Michael')).json()
        assert view['status'] == 'resolved' and view['resolution_kind'] == 'released' and view['resolution_receipt_number']
        assert view['resolution_note'] == 'Bag tags checked on all of them'
        assert view['owner_press']['pressed_by'] == 'assistant' and view['owner_press']['go_ahead_words'] == 'Yes, release all nine'
    again = release_all(client, found[1]['id'], plan['hold_ids'])
    error(again, 409, 'CORRECTION_HOLDS_RELEASED')


def test_release_all_never_touches_another_correction_or_another_reason(client, db_cursor, oats):
    _, first = record(client, oats.body(used=oats.reg), 'one')
    _, second = record(client, oats.body(used=oats.reg, entry=oats.sun_make, lb=100), 'two')
    db_cursor.execute("""INSERT INTO lot_holds(lot_id,reason_code,transaction_id,detail) VALUES (%s,'KOSHER_OATS_NOT_YASHAN',%s,'{}')
                         RETURNING id""", (oats.setton[1], oats.sun_make))
    wrong_oats = db_cursor.fetchone()['id']
    item = items(db_cursor, first['transaction_id'])[0]['id']
    plan = plan_all(client, item).json()
    stays = {x['lot_id'] for b in plan['batches'] for x in b['lots'] if x['stays_on_hold']}
    assert stays == {oats.sun[1], oats.packed[1], oats.setton[1]} and plan['can_ship_lb'] == 500
    db_cursor.execute('SELECT id FROM lot_holds WHERE released_at IS NULL AND transaction_id<>%s ORDER BY id', (first['transaction_id'],))
    others = [r['id'] for r in db_cursor.fetchall()]
    assert wrong_oats in others and not set(others) & set(plan['hold_ids'])
    assert release_all(client, item, plan['hold_ids']).status_code == 200
    assert open_rows(db_cursor) == others
    assert [i['status'] for i in items(db_cursor, second['transaction_id'])] == ['open']


def test_release_all_leaves_out_a_hold_another_correction_added_to(client, db_cursor, oats, batch_lots):
    """Rule 8 puts a packed lot on the batch's own hold. That lot is the second correction's, so this batch is not
    released here; its own release still frees both."""
    _, first = record(client, oats.body(used=oats.reg, lb=250), 'not sure')
    sun = next(i for i in items(db_cursor, first['transaction_id']) if i['lot_id'] == oats.sun[1])
    record(client, _batch_body(batch_lots['sibling'], oats, batch_lots['pack']), 'joins every hold on SUN')
    plan = plan_all(client, sun['id']).json()
    assert [b['lot_id'] for b in plan['left_out']] == [oats.sun[1]]
    assert {b['lot_id'] for b in plan['batches']} == {oats.setton[1], oats.kosher[1]}
    assert release_all(client, sun['id'], plan['hold_ids']).status_code == 200
    left = held(db_cursor)
    assert set(left) == {oats.sun[1], oats.packed[1], batch_lots['finished'][1]}
    assert plan_all(client, sun['id']).json()['batches'] == []
    assert release(client, sun['id']).status_code == 200


def test_release_all_refuses_a_list_that_changed_and_releases_nothing(client, db_cursor, oats):
    _, done = record(client, oats.body(used=oats.reg), 'changed list')
    found = items(db_cursor, done['transaction_id'])
    plan = plan_all(client, found[0]['id']).json()
    before = open_rows(db_cursor)
    for wrong in (plan['hold_ids'][:-1], plan['hold_ids'] + [10 ** 9], []):
        error(release_all(client, found[0]['id'], wrong), 409, 'RELEASE_LIST_CHANGED')
    lot, pack = oats.make(oats.finished, 'LATE', '2026-12-10 14:00', oats.setton, lb=100, kind='pack')
    assert lot_holds._carry(db_cursor, pack, lot[1], None)          # packed after the list was opened: on hold too
    error(release_all(client, found[0]['id'], plan['hold_ids']), 409, 'RELEASE_LIST_CHANGED')
    assert set(before) < set(open_rows(db_cursor))
    fresh = plan_all(client, found[0]['id']).json()
    assert lot[1] in {x['lot_id'] for b in fresh['batches'] for x in b['lots']}
    assert release_all(client, found[0]['id'], fresh['hold_ids']).status_code == 200 and held(db_cursor) == {}


def test_release_all_is_michaels_alone_and_needs_a_note_and_the_choice(client, db_cursor, oats):
    _, done = record(client, oats.body(used=oats.reg), 'who')
    item = items(db_cursor, done['transaction_id'])[0]['id']
    plan, before = plan_all(client, item).json(), held(db_cursor)
    for name in ('Arturo', 'Luz', 'Miriam'):
        assert plan_all(client, item, name).status_code == 403
        assert release_all(client, item, plan['hold_ids'], name).status_code == 403
    assert client.get(f'/exceptions/{item}/release-all', headers=headers(main.API_KEY)).status_code == 403
    error(release_all(client, item, plan['hold_ids'], note=' ok  '), 422, 'RELEASE_NOTE_REQUIRED')
    error(release_all(client, item, plan['hold_ids'], pressed_by=None), 422, 'PRESS_CHOICE_REQUIRED')
    error(release_all(client, item, plan['hold_ids'], pressed_by='assistant'), 422, 'GO_AHEAD_WORDS_REQUIRED')
    review, = reviews(db_cursor, done['transaction_id'])
    error(plan_all(client, review['id']), 404, 'CORRECTION_HOLD_NOT_FOUND')
    error(plan_all(client, 10 ** 8), 404, 'CORRECTION_HOLD_NOT_FOUND')
    assert held(db_cursor) == before


def test_release_all_is_all_or_nothing(client, db_cursor, oats, monkeypatch):
    _, done = record(client, oats.body(used=oats.reg), 'all or nothing')
    item, before, real, calls = items(db_cursor, done['transaction_id'])[0]['id'], held(db_cursor), lot_holds.release, []

    def second_fails(*args):
        calls.append(1)
        if len(calls) == 2:
            raise main.HTTPException(409, {'error_code': 'STOPPED', 'message': 'stopped'})
        return real(*args)

    def recorded():
        db_cursor.execute('''SELECT (SELECT json_agg(e ORDER BY id) FROM exceptions e)::text AS items,
                                    (SELECT count(*) FROM write_tickets) AS tickets, (SELECT count(*) FROM owner_decision_presses) AS presses,
                                    (SELECT json_agg(h ORDER BY id) FROM lot_holds h)::text AS holds''')
        return dict(db_cursor.fetchone())
    plan, was = plan_all(client, item).json(), recorded()
    monkeypatch.setattr(lot_holds, 'release', second_fails)
    # No rollback here: the request itself must undo the first batch when the second one fails.
    error(release_all(client, item, plan['hold_ids']), 409, 'STOPPED')
    assert len(calls) == 2 and held(db_cursor) == before and recorded() == was


def test_release_all_counts_no_negative_stock_and_names_a_correction_without_a_receipt(client, db_cursor, oats):
    _, done = record(client, oats.body(used=oats.reg), 'negative')
    txn = done['transaction_id']
    post(db_cursor, 'adjust', '2026-12-10 14:00', [(oats.setton, -600)])          # 500 lb made, so -100 lb
    item = items(db_cursor, txn)[0]['id']
    plan = plan_all(client, item).json()
    setton = next(b for b in plan['batches'] if b['lot_id'] == oats.setton[1])
    assert setton['lots'][0]['on_hand_lb'] == -100 and plan['on_hand_lb'] == plan['can_ship_lb'] == 300 + 150 + 500
    db_cursor.execute('SET LOCAL session_replication_role=replica')                # entries cannot be edited; only this test may
    db_cursor.execute('UPDATE transactions SET receipt_number=NULL WHERE id=%s', (txn,))
    db_cursor.execute('SET LOCAL session_replication_role=origin')
    assert plan_all(client, item).json()['correction_receipt'] == f'#{txn}'



# ── The database change ──

def test_migration_reruns_and_down_refuses_once_used(client, db_cursor, oats):
    switch_on(db_cursor)
    record(client, oats.body(used=oats.ek, entry=oats.sun_make), 'nothing-held')
    db_cursor.execute('SAVEPOINT down_ok')
    db_cursor.execute(DOWN.read_text())
    db_cursor.execute(DOWN.read_text())
    assert not wrong_lot_holds.active(db_cursor)
    db_cursor.execute(MIGRATION.read_text())
    db_cursor.execute('ROLLBACK TO SAVEPOINT down_ok')
    record(client, oats.body(used=oats.reg, entry=oats.sun_make, lb=250), 'held')
    db_cursor.execute('SAVEPOINT down_no')
    with pytest.raises(psycopg2.errors.RaiseException, match='keep it'):
        db_cursor.execute(DOWN.read_text())
    db_cursor.execute('ROLLBACK TO SAVEPOINT down_no')
    # Switching off by the marker alone: corrections save without a hold, existing holds stay and can be released.
    db_cursor.execute("DELETE FROM migration_markers WHERE name='119_wrong_lot_holds'")
    before = held(db_cursor)
    record(client, oats.body(used=oats.reg, entry=None, lb=260), 'switched-off')
    assert held(db_cursor) == before
    assert release(client, items(db_cursor)[0]['id']).status_code == 200 and held(db_cursor) == {}
