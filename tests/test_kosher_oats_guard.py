"""Kosher oats guard (migration 101, kosher_oats.py) against the LOCAL test database only.

Owner rules (2026-12-01): Sunshine/Setton/extra-kosher batches use ONLY extra-kosher
oats; regular batches NEVER use them; refusals are overridable with a typed reason by a
named person, and every override is recorded, emailed, listed for the owner and marks
the batch. The one-way lot upgrade is Michael's alone.
"""
from pathlib import Path
from uuid import uuid4

import pytest

import adjustment_alerts
import kosher_oats
import main
from tests.test_actor_attribution import client, actors  # noqa: F401  (fixtures)
from tests.test_write_tickets import headers, commit, error

pytestmark = pytest.mark.db
ROOT = Path(__file__).parents[1]
MIGRATION = ROOT / 'migrations/101_kosher_oats_guard.sql'
CATALOG = ROOT / 'migrations/102_kosher_oats_catalog.sql'


def _apply(cur):
    cur.execute(MIGRATION.read_text())


def _product(cur, label, kind, token, **extra):
    fields = {'name': f'KO {label} {token}', 'odoo_code': f'KO-{label}-{token}', 'type': kind, 'uom': 'lb',
              'default_batch_lb': 10, 'case_size_lb': 5, 'active': True} | extra
    cols = ','.join(fields)
    cur.execute(f'INSERT INTO products({cols}) VALUES ({",".join(["%s"] * len(fields))}) RETURNING *',
                tuple(fields.values()))
    return dict(cur.fetchone())


def _lot(cur, product_id, code, lb, days_ago):
    cur.execute("""INSERT INTO lots(product_id,lot_code,received_at)
                   VALUES (%s,%s,clock_timestamp()-%s*interval '1 day') RETURNING id,lot_code""",
                (product_id, code, days_ago))
    lot = dict(cur.fetchone())
    if lb:
        cur.execute("INSERT INTO transactions(type,notes) VALUES ('receive','KO fixture') RETURNING id")
        cur.execute('INSERT INTO transaction_lines(transaction_id,product_id,lot_id,quantity_lb) VALUES (%s,%s,%s,%s)',
                    (cur.fetchone()['id'], product_id, lot['id'], lb))
    return lot


def _upgrade_sql(cur, lot_id, owner_id):
    cur.execute("""UPDATE lots SET kosher_tier='extra_kosher',kosher_attested_by_actor_id=%s,
                   kosher_attested_at=clock_timestamp() WHERE id=%s""", (owner_id, lot_id))


@pytest.fixture
def world(db_cursor, actors):
    """Oats (controlled), one regular and one extra-kosher oats lot, a Sunshine batch,
    a Setton finished product, a CNS batch and finished product. The extra-kosher lot
    is the OLDER one, so a regular batch that skips it proves the rule, not FIFO."""
    cur, token = db_cursor, uuid4().hex[:10].upper()
    _apply(cur)
    oats = _product(cur, 'oats', 'ingredient', token, kosher_controlled=True)
    sugar = _product(cur, 'sugar', 'ingredient', token)
    sunshine = _product(cur, 'sunshine batch', 'batch', token, brand='Sunshine')
    regular = _product(cur, 'cns batch', 'batch', token, brand='CNS')
    for batch in (sunshine, regular):
        for ing in (oats, sugar):
            cur.execute('INSERT INTO batch_formulas(product_id,ingredient_product_id,quantity_lb) VALUES (%s,%s,5)',
                        (batch['id'], ing['id']))
    setton = _product(cur, 'setton finished', 'finished', token, brand='Setton', parent_batch_product_id=sunshine['id'])
    cns = _product(cur, 'cns finished', 'finished', token, brand='CNS', parent_batch_product_id=regular['id'])
    ek = _lot(cur, oats['id'], f'KO-EK-{token}', 100, 10)
    reg = _lot(cur, oats['id'], f'KO-REG-{token}', 100, 5)
    sugar_lot = _lot(cur, sugar['id'], f'KO-SUG-{token}', 1000, 5)
    _upgrade_sql(cur, ek['id'], actors['owner']['id'])
    sun_lot = _lot(cur, sunshine['id'], f'KO-SB-{token}', 100, 1)
    reg_batch_lot = _lot(cur, regular['id'], f'KO-RB-{token}', 100, 1)
    return {'oats': oats, 'sugar': sugar, 'sunshine': sunshine, 'regular': regular, 'setton': setton, 'cns': cns,
            'ek': ek, 'reg': reg, 'sugar_lot': sugar_lot, 'sun_lot': sun_lot, 'reg_batch_lot': reg_batch_lot,
            'token': token}


def make_body(batch, **extra):
    return {'occurred_at': main.get_plant_now().isoformat(), 'product_id': batch['id'], 'batches': 1,
            'confirmed_sku': True} | extra


def prepare(client, path, payload, key=None, confirm=True):
    response = client.post(path, json=payload, headers=headers(key))
    assert response.status_code == 200, response.text
    prepared = response.json()
    if confirm and prepared['draft'].get('input_plan') and prepared['blockers'] and all(
            b['code'] == 'LOT_NOT_CONFIRMED' for b in prepared['blockers']):
        confirmations = [{'lot_id': i['lot_id'], 'method': 'full_code', 'value': i['lot_code']}
                         for i in prepared['draft']['input_plan']]
        response = client.post(path, json=payload | {'lot_confirmations': confirmations}, headers=headers(key))
        assert response.status_code == 200, response.text
        prepared = response.json()
    return prepared


def oats_lots(prepared, world):
    return {i['lot_id'] for i in prepared['draft']['input_plan'] if i['product_id'] == world['oats']['id']}


def codes(prepared):
    return [b['code'] for b in prepared['blockers'] if b['code'] != 'LOT_NOT_CONFIRMED']


def refused(response, code):
    """A blocked draft never posts: the commit re-checks under lock and is refused."""
    assert response.status_code == 409, response.text
    detail = response.json()['detail']
    assert code in [b.get('code') or b.get('error_code') for b in detail.get('blockers') or [detail]], detail


def confirmed_commit(client, prepared, key):
    """Commit with every planned lot confirmed, so only the kosher rule can stop it."""
    confirmations = [{'lot_id': i['lot_id'], 'method': 'full_code', 'value': i['lot_code']}
                     for i in prepared['draft'].get('input_plan') or []]
    return commit(client, prepared, key, lot_confirmations=confirmations)


# ── Suggestions ──────────────────────────────────────────────────────────────

def test_sunshine_batch_suggests_only_extra_kosher_oats(client, world, actors):
    prepared = prepare(client, '/make/prepare', make_body(world['sunshine']), actors['floor']['key'])
    assert oats_lots(prepared, world) == {world['ek']['id']}
    assert prepared['can_commit'], prepared['blockers']


def test_regular_batch_draws_regular_oats_first(client, world, actors):
    # Owner 2026-12-08: each formula draws its own kind of oats first. The extra-kosher
    # lot is the older one, so taking the regular lot proves the preference, not FIFO.
    prepared = prepare(client, '/make/prepare', make_body(world['regular']), actors['floor']['key'])
    assert oats_lots(prepared, world) == {world['reg']['id']}
    assert prepared['can_commit'], prepared['blockers']


def test_regular_batch_falls_back_to_yashan_when_regular_runs_out(db_cursor, world):
    rows = [{'id': world['ek']['id'], 'available': 100, 'kosher_tier': 'extra_kosher'},
            {'id': world['reg']['id'], 'available': 3, 'kosher_tier': 'regular'},
            {'id': world['ek']['id'] + 10**6, 'available': 50, 'kosher_tier': 'regular'}]
    ordered = kosher_oats.pick(db_cursor, world['regular'], world['oats']['id'], rows, stock_key='available')
    assert [r['id'] for r in ordered] == [world['reg']['id'], world['ek']['id'] + 10**6, world['ek']['id']]
    # A Sunshine batch draws Yashan only (and is held or refused otherwise, as before).
    assert [r['id'] for r in kosher_oats.pick(db_cursor, world['sunshine'], world['oats']['id'], rows,
                                              stock_key='available')] == [world['ek']['id']]


def test_extra_kosher_tier_batch_counts_as_kosher_oats(db_cursor, world):
    batch = dict(world['regular'], brand='CNS', kosher_tier='extra_kosher')
    assert kosher_oats.required_tier(db_cursor, batch, world['oats']['id']) == 'extra_kosher'
    assert kosher_oats.required_tier(db_cursor, world['regular'], world['oats']['id']) is None   # any oats
    assert kosher_oats.required_tier(db_cursor, world['sunshine'], world['sugar']['id']) is None


def test_setton_brand_counts_as_kosher_oats(db_cursor, world):
    assert kosher_oats.uses_kosher_oats({'brand': 'Setton', 'kosher_tier': 'regular'})
    assert kosher_oats.uses_kosher_oats({'brand': 'Sunshine', 'kosher_tier': 'regular'})
    assert not kosher_oats.uses_kosher_oats({'brand': 'CNS', 'kosher_tier': 'regular'})
    assert not kosher_oats.uses_kosher_oats({'brand': None, 'kosher_tier': 'regular'})


def test_make_screen_lists_refused_lot_after_allowed_ones(client, db_cursor, world, actors):
    # A Sunshine batch: the regular lot is listed after the extra-kosher one, marked not allowed.
    # Make the regular lot the older one so the order proves the rule, not FIFO.
    db_cursor.execute("UPDATE lots SET received_at=clock_timestamp()-interval '20 days' WHERE id=%s", (world['reg']['id'],))
    prepared = prepare(client, '/make/prepare', make_body(world['sunshine'], formula_entry=True), actors['floor']['key'],
                       confirm=False)
    card = next(i for i in prepared['draft']['formula_entry']['ingredients'] if i['product_id'] == world['oats']['id'])
    assert [c['lot_id'] for c in card['candidates']] == [world['ek']['id'], world['reg']['id']]
    assert [c['kosher_allowed'] for c in card['candidates']] == [True, False]
    assert card['candidates'][1]['kosher_tier'] == 'regular'


def test_make_screen_allows_every_oats_lot_for_a_regular_batch(client, world, actors):
    prepared = prepare(client, '/make/prepare', make_body(world['regular'], formula_entry=True), actors['floor']['key'],
                       confirm=False)
    card = next(i for i in prepared['draft']['formula_entry']['ingredients'] if i['product_id'] == world['oats']['id'])
    assert [(c['lot_id'], c['kosher_allowed']) for c in card['candidates']] == [(world['reg']['id'], True),
                                                                               (world['ek']['id'], True)]


# ── Blocks, never a silent fallback ──────────────────────────────────────────

def _empty(cur, lot_id, product_id):
    cur.execute("INSERT INTO transactions(type,notes) VALUES ('adjust','KO empty') RETURNING id")
    cur.execute('INSERT INTO transaction_lines(transaction_id,product_id,lot_id,quantity_lb) VALUES (%s,%s,%s,-100)',
                (cur.fetchone()['id'], product_id, lot_id))


def test_no_kosher_oats_in_stock_blocks_with_override_offer(client, db_cursor, world, actors):
    _empty(db_cursor, world['ek']['id'], world['oats']['id'])
    prepared = prepare(client, '/make/prepare', make_body(world['sunshine']), actors['floor']['key'])
    assert codes(prepared) == ['KOSHER_OATS_NONE_IN_STOCK'] and prepared['can_commit'] is False
    blocker = next(b for b in prepared['blockers'] if b['code'] == 'KOSHER_OATS_NONE_IN_STOCK')
    assert blocker['overridable'] is True and 'none is in stock' in blocker['message']
    assert blocker['message_es']


def test_regular_batch_with_only_kosher_stock_uses_it(client, db_cursor, world, actors):
    _empty(db_cursor, world['reg']['id'], world['oats']['id'])
    prepared = prepare(client, '/make/prepare', make_body(world['regular']), actors['floor']['key'])
    assert codes(prepared) == [] and prepared['can_commit'], prepared['blockers']
    assert oats_lots(prepared, world) == {world['ek']['id']}


def test_regular_batch_may_pick_extra_kosher_oats(client, db_cursor, world, actors):
    body = make_body(world['regular'], ingredient_lots=[{'ingredient_product_id': world['oats']['id'],
                                                         'lot_id': world['ek']['id']}])
    prepared = prepare(client, '/make/prepare', body, actors['floor']['key'])
    assert prepared['can_commit'], prepared['blockers']
    made = confirmed_commit(client, prepared, actors['floor']['key'])
    assert made.status_code == 200, made.text
    assert 'kosher_override' not in made.json()
    db_cursor.execute('SELECT count(*) AS n FROM kosher_overrides')
    assert db_cursor.fetchone()['n'] == 0


@pytest.mark.parametrize('batch,lot,code', [('sunshine', 'reg', 'KOSHER_OATS_REQUIRED')])
def test_manual_pick_of_refused_lot_is_a_blocker_and_commit_refuses(client, db_cursor, world, actors, batch, lot, code):
    body = make_body(world[batch], ingredient_lots=[{'ingredient_product_id': world['oats']['id'],
                                                     'lot_id': world[lot]['id']}])
    prepared = prepare(client, '/make/prepare', body, actors['floor']['key'])
    assert code in codes(prepared) and prepared['can_commit'] is False
    found = next(b for b in prepared['blockers'] if b['code'] == code)
    assert found['violations'][0]['lot_id'] == world[lot]['id']
    refused(confirmed_commit(client, prepared, actors['floor']['key']), code)
    db_cursor.execute('SELECT count(*) AS n FROM kosher_overrides')
    assert db_cursor.fetchone()['n'] == 0


def test_formula_bag_of_refused_lot_is_blocked(client, world, actors):
    lines = [{'ingredient_product_id': world['oats']['id'], 'bags': [{'lot_id': world['reg']['id'], 'quantity_lb': 5}]},
             {'ingredient_product_id': world['sugar']['id'], 'bags': [{'lot_id': world['sugar_lot']['id'], 'quantity_lb': 5}]}]
    prepared = prepare(client, '/make/prepare', make_body(world['sunshine'], formula_entry=True, ingredient_lines=lines),
                       actors['floor']['key'], confirm=False)
    assert 'KOSHER_OATS_REQUIRED' in codes(prepared)


# ── Override ────────────────────────────────────────────────────────────────

def _override_make(client, db_cursor, world, actors, reason='Sunshine run, kosher oats arrive Friday'):
    _empty(db_cursor, world['ek']['id'], world['oats']['id'])
    body = make_body(world['sunshine'], kosher_override={'reason': reason})
    prepared = prepare(client, '/make/prepare', body, actors['floor']['key'])
    assert prepared['can_commit'], prepared['blockers']
    assert oats_lots(prepared, world) == {world['reg']['id']}
    assert prepared['draft']['kosher_override']['reason'] == reason
    response = commit(client, prepared, actors['floor']['key'])
    assert response.status_code == 200, response.text
    return prepared, response.json()


def test_override_posts_and_records_everything(client, db_cursor, world, actors):
    prepared, made = _override_make(client, db_cursor, world, actors)
    record = made['kosher_override']
    assert record['rules'] == ['KOSHER_OATS_REQUIRED'] and record['overridden_lb'] == 5
    assert record['owner_email'] == 'queued' and record['marked'] is True
    db_cursor.execute('SELECT * FROM kosher_overrides WHERE transaction_id=%s', (made['transaction_id'],))
    row = db_cursor.fetchone()
    assert row['actor_id'] == actors['floor']['id'] and row['reason'].startswith('Sunshine run')
    assert row['output_lot_id'] == made['lot_id'] and row['ticket_id'] == prepared['ticket_id']
    db_cursor.execute("SELECT * FROM lot_events WHERE lot_id=%s AND event='kosher_override'", (made['lot_id'],))
    event = db_cursor.fetchone()
    assert event['new']['kosher_override'] is True and event['entered_by_actor_id'] == actors['floor']['id']
    db_cursor.execute("SELECT * FROM exceptions WHERE kind='KOSHER_OVERRIDE' AND transaction_id=%s", (made['transaction_id'],))
    exc = db_cursor.fetchone()
    assert exc['status'] == 'open' and exc['lot_id'] == made['lot_id'] and exc['owner_actor_id'] is not None
    db_cursor.execute('SELECT * FROM adjustment_alerts WHERE transaction_id=%s', (made['transaction_id'],))
    alert = db_cursor.fetchone()
    assert alert['kind'] == 'kosher_override' and alert['action'] == 'make' and alert['status'] == 'pending'


def test_override_email_names_batch_person_reason_and_lots(client, db_cursor, world, actors):
    _, made = _override_make(client, db_cursor, world, actors)
    db_cursor.execute("SELECT *, kind FROM adjustment_alerts WHERE transaction_id=%s", (made['transaction_id'],))
    alert = dict(db_cursor.fetchone())
    item = adjustment_alerts.facts(db_cursor, alert, env={})
    email = adjustment_alerts.compose(item, env={})
    assert email['subject'].startswith('Kosher override: ' + world['sunshine']['name'])
    for needle in (actors['floor']['name'], 'kosher oats arrive Friday', world['reg']['lot_code'], '5 lb', 'review list'):
        assert needle in email['text'], needle


def test_override_on_owner_review_list_and_acknowledged(client, db_cursor, world, actors):
    _, made = _override_make(client, db_cursor, world, actors)
    listed = client.get('/exceptions?kind=KOSHER_OVERRIDE', headers=headers(actors['owner']['key']))
    assert listed.status_code == 200, listed.text
    db_cursor.execute("SELECT id FROM exceptions WHERE kind='KOSHER_OVERRIDE' AND transaction_id=%s", (made['transaction_id'],))
    exception_id = db_cursor.fetchone()['id']
    response = client.post(f'/exceptions/{exception_id}/resolve',
                           json={'resolution_kind': 'acknowledged', 'note': 'Checked with Arturo'},
                           headers=headers(actors['owner']['key']))
    assert response.status_code == 200, response.text
    denied = client.post(f'/exceptions/{exception_id}/resolve',
                         json={'resolution_kind': 'acknowledged', 'note': 'x'}, headers=headers(actors['floor']['key']))
    assert denied.status_code in (403, 409), denied.text


def test_override_reason_must_be_typed(client, world, actors):
    response = client.post('/make/prepare', json=make_body(world['sunshine'], kosher_override={'reason': ' ok '}),
                           headers=headers(actors['floor']['key']))
    assert response.status_code == 422, response.text


def test_override_without_violation_records_nothing(client, db_cursor, world, actors):
    prepared = prepare(client, '/make/prepare', make_body(world['sunshine'], kosher_override={'reason': 'just in case'}),
                       actors['floor']['key'])
    assert oats_lots(prepared, world) == {world['ek']['id']} and 'kosher_override' not in prepared['draft']
    made = commit(client, prepared, actors['floor']['key'])
    assert made.status_code == 200, made.text
    assert 'kosher_override' not in made.json()
    db_cursor.execute('SELECT count(*) AS n FROM kosher_overrides')
    assert db_cursor.fetchone()['n'] == 0


def test_manual_pick_with_override_posts_marked(client, db_cursor, world, actors):
    body = make_body(world['sunshine'], ingredient_lots=[{'ingredient_product_id': world['oats']['id'],
                                                          'lot_id': world['reg']['id']}],
                     kosher_override={'reason': 'Kosher oats wet, owner said use regular'})
    prepared = prepare(client, '/make/prepare', body, actors['floor']['key'])
    assert prepared['can_commit'], prepared['blockers']
    made = confirmed_commit(client, prepared, actors['floor']['key'])
    assert made.status_code == 200, made.text
    assert made.json()['kosher_override']['rules'] == ['KOSHER_OATS_REQUIRED']


def test_retired_reserved_rule_still_describes_old_overrides():
    # Two production overrides (2026-12-02) carry KOSHER_OATS_RESERVED; their emails and
    # review items must still read correctly.
    text = kosher_oats.describe({'rule': 'KOSHER_OATS_RESERVED', 'ingredient_name': 'Oats', 'lot_code': 'X-1'})
    # The lot is called extra-kosher until PR #253 renames the tier Yoshon; either word is right.
    assert 'X-1' in text and ('extra-kosher' in text or 'Yoshon' in text)


# ── Pack ────────────────────────────────────────────────────────────────────

def pack_body(world, source, target, **extra):
    return {'occurred_at': main.get_plant_now().isoformat(), 'source_product_id': world[source]['id'],
            'target_product_id': world[target]['id'], 'cases': 2} | extra


def test_setton_product_from_regular_batch_blocked_then_overridden(client, db_cursor, world, actors):
    prepared = prepare(client, '/pack/prepare', pack_body(world, 'regular', 'setton'), actors['floor']['key'])
    assert codes(prepared) == ['KOSHER_PACK_SOURCE_REQUIRED']
    assert next(b for b in prepared['blockers'] if b['code'] == 'KOSHER_PACK_SOURCE_REQUIRED')['overridable']
    refused(confirmed_commit(client, prepared, actors['floor']['key']), 'KOSHER_PACK_SOURCE_REQUIRED')
    body = pack_body(world, 'regular', 'setton', kosher_override={'reason': 'Setton approved regular this once'})
    prepared = prepare(client, '/pack/prepare', body, actors['floor']['key'])
    assert prepared['can_commit'], prepared['blockers']
    packed = commit(client, prepared, actors['floor']['key'])
    assert packed.status_code == 200, packed.text
    record = packed.json()['kosher_override']
    assert record['rules'] == ['KOSHER_PACK_SOURCE_REQUIRED']
    db_cursor.execute("SELECT action FROM kosher_overrides WHERE transaction_id=%s", (packed.json()['transaction_id'],))
    assert db_cursor.fetchone()['action'] == 'pack'


def test_setton_product_from_sunshine_batch_and_cns_from_sunshine_allowed(client, world, actors):
    for target in ('setton',):
        prepared = prepare(client, '/pack/prepare', pack_body(world, 'sunshine', target), actors['floor']['key'])
        assert prepared['can_commit'], prepared['blockers']
    # Gap 2 (owner, 2026-12-01): a CNS product may be packed from a Sunshine/Setton batch.
    prepared = prepare(client, '/pack/prepare', pack_body(world, 'sunshine', 'cns'), actors['floor']['key'])
    assert 'KOSHER_PACK_SOURCE_REQUIRED' not in codes(prepared)


# ── Legacy direct routes keep the rule (no override there) ──────────────────

def test_legacy_make_uses_kosher_oats_for_sunshine(client, db_cursor, world):
    response = client.post('/make', json={'mode': 'commit', 'product_name': world['sunshine']['name'], 'batches': 1,
                                          'confirmed_sku': True}, headers=headers())
    assert response.status_code == 200, response.text
    db_cursor.execute('SELECT lot_id FROM transaction_lines WHERE transaction_id=%s AND product_id=%s',
                      (response.json()['transaction_id'], world['oats']['id']))
    assert {r['lot_id'] for r in db_cursor.fetchall()} == {world['ek']['id']}


def test_legacy_make_regular_batch_uses_kosher_stock(client, db_cursor, world):
    _empty(db_cursor, world['reg']['id'], world['oats']['id'])
    response = client.post('/make', json={'mode': 'commit', 'product_name': world['regular']['name'], 'batches': 1,
                                          'confirmed_sku': True}, headers=headers())
    assert response.status_code == 200, response.text
    assert main.lot_on_hand(db_cursor, world['ek']['id']) == 95


def test_legacy_pack_refuses_setton_from_regular_batch(client, world):
    response = client.post('/pack', json={'mode': 'commit', 'source_product': world['regular']['name'],
                                          'target_product': world['setton']['name'], 'cases': 2}, headers=headers())
    error(response, 409, 'KOSHER_PACK_SOURCE_REQUIRED')


# ── Oat bran -> rolled oats in Sunshine recipes ─────────────────────────────

def test_oat_bran_swap_pulls_kosher_oats(client, db_cursor, world, actors):
    db_cursor.execute("SELECT id FROM products WHERE odoo_code IN ('11031','11032')")
    if db_cursor.fetchall():
        pytest.skip('test database already has the real oat products')
    bran = _product(db_cursor, 'bran', 'ingredient', world['token'], odoo_code='11031')
    db_cursor.execute("UPDATE products SET odoo_code='11032' WHERE id=%s", (world['oats']['id'],))
    db_cursor.execute('INSERT INTO batch_formulas(product_id,ingredient_product_id,quantity_lb) VALUES (%s,%s,3)',
                      (world['sunshine']['id'], bran['id']))
    _lot(db_cursor, bran['id'], f'KO-BRAN-{world["token"]}', 0, 3)     # no bran in stock: swap all 3 lb
    prepared = prepare(client, '/make/prepare', make_body(world['sunshine']), actors['floor']['key'])
    assert prepared['draft']['auto_substitutions'], prepared['draft']
    assert oats_lots(prepared, world) == {world['ek']['id']}
    made = commit(client, prepared, actors['floor']['key'])
    assert made.status_code == 200, made.text
    db_cursor.execute('SELECT sum(-quantity_lb) AS lb FROM transaction_lines WHERE transaction_id=%s AND lot_id=%s',
                      (made.json()['transaction_id'], world['ek']['id']))
    assert float(db_cursor.fetchone()['lb']) == 8


# ── Lot upgrade ────────────────────────────────────────────────────────────

def test_owner_upgrades_regular_oats_lot_once(client, db_cursor, world, actors):
    path = f"/lots/{world['reg']['id']}/kosher-upgrade"
    denied = client.post(path, json={'reason': 'Semican kosher load CV264307'}, headers=headers(actors['floor']['key']))
    assert denied.status_code == 403, denied.text
    response = client.post(path, json={'reason': 'Semican kosher load CV264307'}, headers=headers(actors['owner']['key']))
    assert response.status_code == 200, response.text
    body = response.json()
    assert body['kosher_tier'] == 'extra_kosher' and body['kosher_attested_by_actor_id'] == actors['owner']['id']
    assert body['on_hand_lb'] == 100
    db_cursor.execute("SELECT * FROM lot_events WHERE lot_id=%s AND event='kosher_upgrade'", (world['reg']['id'],))
    event = db_cursor.fetchone()
    assert event['old'] == {'kosher_tier': 'regular'} and event['new']['reason'] == 'Semican kosher load CV264307'
    error(client.post(path, json={'reason': 'again please'}, headers=headers(actors['owner']['key'])), 409,
          'KOSHER_ALREADY_EXTRA')


def test_upgrade_refused_for_batch_lots_and_uncontrolled_ingredients(client, world, actors):
    for lot in ('sun_lot', 'sugar_lot'):
        response = client.post(f"/lots/{world[lot]['id']}/kosher-upgrade", json={'reason': 'not allowed here'},
                               headers=headers(actors['owner']['key']))
        error(response, 409, 'KOSHER_UPGRADE_NOT_ALLOWED')


def test_trigger_allows_only_the_attested_one_way_change(db_cursor, world, actors):
    import psycopg2
    for statement, args in [
        ("UPDATE lots SET kosher_tier='regular' WHERE id=%s", (world['ek']['id'],)),                  # never back
        ("UPDATE lots SET kosher_tier='extra_kosher' WHERE id=%s", (world['reg']['id'],)),            # unattested
        ("UPDATE lots SET kosher_tier='extra_kosher',kosher_attested_by_actor_id=%s,kosher_attested_at=now() WHERE id=%s",
         (actors['owner']['id'], world['sugar_lot']['id'])),                                            # not controlled
        ("UPDATE lots SET kosher_tier='extra_kosher',kosher_attested_by_actor_id=%s,kosher_attested_at=now() WHERE id=%s",
         (actors['owner']['id'], world['sun_lot']['id'])),                                              # batch lot
    ]:
        db_cursor.execute('SAVEPOINT tier_try')
        with pytest.raises(psycopg2.Error, match='LOT_KOSHER_TIER_IMMUTABLE'):
            db_cursor.execute(statement, args)
        db_cursor.execute('ROLLBACK TO SAVEPOINT tier_try')


# ── Switched off until the marker exists; migrations rerun cleanly ──────────

def test_without_marker_rules_are_off(client, db_cursor, world, actors):
    db_cursor.execute("DELETE FROM migration_markers WHERE name='101_kosher_oats_guard'")
    prepared = prepare(client, '/make/prepare', make_body(world['regular']), actors['floor']['key'])
    assert oats_lots(prepared, world) == {world['ek']['id']}       # plain oldest-first, as before 101
    assert prepared['can_commit'], prepared['blockers']
    response = client.post(f"/lots/{world['reg']['id']}/kosher-upgrade", json={'reason': 'too early'},
                           headers=headers(actors['owner']['key']))
    error(response, 503, 'KOSHER_UPGRADE_UNAVAILABLE')


def test_migrations_rerun_and_catalog_is_guarded(db_cursor, world):
    _apply(db_cursor)
    db_cursor.execute(CATALOG.read_text())
    db_cursor.execute(CATALOG.read_text())
    db_cursor.execute("SELECT count(*) AS n FROM migration_markers WHERE name IN ('101_kosher_oats_guard','102_kosher_oats_catalog')")
    assert db_cursor.fetchone()['n'] == 2


def test_catalog_on_production_shaped_rows(db_cursor):
    """102 against stand-ins with the real ids and names (only where those ids are free)."""
    db_cursor.execute('SELECT count(*) AS n FROM products WHERE id IN (107,112,129,133,283,295)')
    if db_cursor.fetchone()['n']:
        pytest.skip('test database already uses the production product ids')
    _apply(db_cursor)
    rows = [(107, 'Batch Classic Granola #9', 'batch', None), (112, 'Batch Vanilla Crisp Granola #16(no almonds)', 'batch', None),
            (283, 'Batch Classic Granola #9 — EXTRA-KOSHER (SS)', 'batch', None),
            (295, 'Batch SS Chocolate Chip Granola #2 — TRIAL', 'batch', None),
            (129, 'Granola Setton Good Ol 25 LB', 'finished', 107), (133, 'Granola Setton French Vanilla 25 LB', 'finished', 112)]
    for pid, name, kind, parent in rows:
        db_cursor.execute('''INSERT INTO products(id,name,type,uom,default_batch_lb,active,brand,parent_batch_product_id)
                             VALUES (%s,%s,%s,'lb',370,true,'CNS',%s)''', (pid, name, kind, parent))
    db_cursor.execute("UPDATE products SET brand=NULL WHERE id=295")
    ing = _product(db_cursor, 'vanilla ing', 'ingredient', uuid4().hex[:8])
    db_cursor.execute('INSERT INTO batch_formulas(product_id,ingredient_product_id,quantity_lb) VALUES (112,%s,40)', (ing['id'],))
    db_cursor.execute(CATALOG.read_text())
    db_cursor.execute("SELECT * FROM products WHERE name='Batch Vanilla Crisp Granola #16 (no almonds) — EXTRA-KOSHER (SS)'")
    ek = db_cursor.fetchone()
    assert ek['kosher_tier'] == 'extra_kosher' and ek['brand'] == 'Setton' and float(ek['default_batch_lb']) == 370
    db_cursor.execute('SELECT ingredient_product_id,quantity_lb FROM batch_formulas WHERE product_id=%s', (ek['id'],))
    assert [(r['ingredient_product_id'], float(r['quantity_lb'])) for r in db_cursor.fetchall()] == [(ing['id'], 40.0)]
    db_cursor.execute('SELECT id,brand,parent_batch_product_id FROM products WHERE id IN (129,133,295) ORDER BY id')
    assert [dict(r) for r in db_cursor.fetchall()] == [
        {'id': 129, 'brand': 'CNS', 'parent_batch_product_id': 283},
        {'id': 133, 'brand': 'CNS', 'parent_batch_product_id': ek['id']},
        {'id': 295, 'brand': 'Sunshine', 'parent_batch_product_id': None}]
    db_cursor.execute((ROOT / 'migrations/down/102_kosher_oats_catalog_down.sql').read_text())
    db_cursor.execute('SELECT id,brand,parent_batch_product_id FROM products WHERE id IN (129,133,295) ORDER BY id')
    assert [(r['brand'], r['parent_batch_product_id']) for r in db_cursor.fetchall()] == [('CNS', 107), ('CNS', 112), (None, None)]


# ── Make screen: oldest lot that covers the whole amount ─────────────────────

def _older_notes(prepared):
    return [w['refs']['lot_id'] for w in prepared['warnings'] if w['code'] == 'OLDER_LOT_LEFTOVER']


def test_sunshine_make_screen_passes_over_a_small_older_extra_kosher_lot(client, db_cursor, world, actors):
    small = _lot(db_cursor, world['oats']['id'], f'KO-EKS-{world["token"]}', 2, 20)
    _upgrade_sql(db_cursor, small['id'], actors['owner']['id'])
    prepared = prepare(client, '/make/prepare', make_body(world['sunshine'], formula_entry=True), actors['floor']['key'],
                       confirm=False)
    assert oats_lots(prepared, world) == {world['ek']['id']}
    assert _older_notes(prepared) == [small['id']]


def test_regular_make_screen_gives_no_note_for_a_small_yoshon_lot_it_did_not_suggest(client, db_cursor, world, actors):
    small = _lot(db_cursor, world['oats']['id'], f'KO-EKS-{world["token"]}', 2, 20)
    _upgrade_sql(db_cursor, small['id'], actors['owner']['id'])
    prepared = prepare(client, '/make/prepare', make_body(world['regular'], formula_entry=True), actors['floor']['key'],
                       confirm=False)
    assert oats_lots(prepared, world) == {world['reg']['id']}
    assert _older_notes(prepared) == []


def test_regular_make_screen_keeps_regular_oats_when_only_a_yoshon_lot_covers(client, db_cursor, world, actors):
    # 30 batches need 150 lb. The regular lot shows 100 lb; only the big Yoshon lot covers.
    # Which kind of oats a regular batch draws was decided by card 02.5 (regular first):
    # "covers the whole amount" chooses among lots of that kind only, so FL keeps the
    # regular lot (short, as before) and writes no "older lot" note about it.
    big = _lot(db_cursor, world['oats']['id'], f'KO-EKBIG-{world["token"]}', 1000, 20)
    _upgrade_sql(db_cursor, big['id'], actors['owner']['id'])
    prepared = prepare(client, '/make/prepare', make_body(world['regular'], batches=30, formula_entry=True),
                       actors['floor']['key'], confirm=False)
    assert oats_lots(prepared, world) == {world['reg']['id']}
    assert _older_notes(prepared) == []


def test_regular_make_screen_passes_over_a_small_regular_lot_for_a_regular_lot_that_covers(client, db_cursor, world, actors):
    # Within the same kind of oats the new rule applies: the 2 lb regular leftover is
    # passed over for the regular lot that covers, with the note; the older Yoshon lot
    # is not suggested and gets no note.
    small = _lot(db_cursor, world['oats']['id'], f'KO-REGS-{world["token"]}', 2, 8)
    prepared = prepare(client, '/make/prepare', make_body(world['regular'], formula_entry=True), actors['floor']['key'],
                       confirm=False)
    assert oats_lots(prepared, world) == {world['reg']['id']}
    assert _older_notes(prepared) == [small['id']]


def test_an_ingredient_with_no_oats_rule_takes_the_covering_lot_whatever_its_kind(client, db_cursor, world, actors):
    # Sugar is not a controlled ingredient, so its lots have no "kind" to keep to. 300 batches
    # need 1,500 lb: the older regular lot shows 1,000 lb, and the newer lot that covers was
    # received while the product was marked extra-kosher (a lot keeps the tier it was born with).
    # FL suggests the lot that covers (no avoidable sugar shortage) and notes the leftover.
    db_cursor.execute("UPDATE products SET kosher_tier='extra_kosher' WHERE id=%s", (world['sugar']['id'],))
    big = _lot(db_cursor, world['sugar']['id'], f'KO-SUGBIG-{world["token"]}', 5000, 2)
    db_cursor.execute("UPDATE products SET kosher_tier='regular' WHERE id=%s", (world['sugar']['id'],))
    db_cursor.execute('SELECT kosher_tier FROM lots WHERE id=%s', (big['id'],))
    assert db_cursor.fetchone()['kosher_tier'] == 'extra_kosher'
    prepared = prepare(client, '/make/prepare', make_body(world['regular'], batches=300, formula_entry=True),
                       actors['floor']['key'], confirm=False)
    sugar = {i['lot_id'] for i in prepared['draft']['input_plan'] if i['product_id'] == world['sugar']['id']}
    assert sugar == {big['id']}
    assert world['sugar']['id'] not in {s['product_id'] for s in prepared['draft']['shortages']}
    assert world['sugar_lot']['id'] in _older_notes(prepared)
