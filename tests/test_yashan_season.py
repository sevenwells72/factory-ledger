"""Yashan season dates (migration 106, yashan_season.py) against the LOCAL test database only.

Owner (2026-12-08): this Yashan season ends Apr 20, 2027 and the next starts Sep 25,
2027; the dates change each year. Out of season, Sunshine/Setton batches may use
regular oats (card 02.5-08); they still draw Yashan oats first.
"""
from datetime import date, timedelta
from pathlib import Path

import psycopg2
import pytest

import kosher_oats
import main
import yashan_season
from tests.test_actor_attribution import client, actors  # noqa: F401  (fixtures)
from tests.test_kosher_oats_guard import world, make_body, prepare, oats_lots, codes, _empty, _lot, _upgrade_sql  # noqa: F401
from tests.test_write_tickets import headers, commit

pytestmark = pytest.mark.db
ROOT = Path(__file__).parents[1]
MIGRATION = ROOT / 'migrations/106_yashan_seasons.sql'
DOWN = ROOT / 'migrations/down/106_yashan_seasons_down.sql'
HOLDS = ROOT / 'migrations/105_lot_holds.sql'
PATH = '/kosher/yashan-seasons'


@pytest.fixture
def seasons_world(db_cursor, world):
    db_cursor.execute(MIGRATION.read_text())
    return world


def _off_season(client, actors):
    """Owner sets dates so that today is between seasons."""
    response = client.put(PATH, json={'seasons': [{'starts_on': '2025-09-25', 'ends_on': '2026-04-20'},
                                                  {'starts_on': '2099-09-25'}],
                                      'note': 'Test: today is between seasons'},
                          headers=headers(actors['owner']['key']))
    assert response.status_code == 200, response.text
    assert response.json()['in_season'] is False
    return response.json()


def test_seeded_owner_dates(db_cursor, seasons_world):
    rows = yashan_season.current(db_cursor)
    assert [(r['starts_on'], r['ends_on']) for r in rows] == [(date(2026, 9, 25), date(2027, 4, 20)),
                                                            (date(2027, 9, 25), None)]
    assert yashan_season.in_season(db_cursor, date(2026, 12, 8))
    assert yashan_season.in_season(db_cursor, date(2027, 4, 19))
    assert not yashan_season.in_season(db_cursor, date(2027, 4, 20))      # usable ON the end date
    assert not yashan_season.in_season(db_cursor, date(2027, 9, 24))
    assert yashan_season.in_season(db_cursor, date(2027, 9, 25))
    assert yashan_season.in_season(db_cursor, date(2030, 1, 1))           # next end not set yet


def test_status_route(client, seasons_world, actors):
    response = client.get(PATH, headers=headers(actors['floor']['key']))
    assert response.status_code == 200, response.text
    body = response.json()
    assert body['available'] is True and len(body['seasons']) == 2 and body['message']


def test_in_season_sunshine_batch_still_needs_yashan(client, db_cursor, seasons_world, actors):
    _empty(db_cursor, seasons_world['ek']['id'], seasons_world['oats']['id'])
    prepared = prepare(client, '/make/prepare', make_body(seasons_world['sunshine']), actors['floor']['key'])
    assert codes(prepared) == ['KOSHER_OATS_NONE_IN_STOCK']


def test_off_season_sunshine_batch_may_use_regular_oats(client, db_cursor, seasons_world, actors):
    _off_season(client, actors)
    _empty(db_cursor, seasons_world['ek']['id'], seasons_world['oats']['id'])
    prepared = prepare(client, '/make/prepare', make_body(seasons_world['sunshine']), actors['floor']['key'])
    assert codes(prepared) == [] and prepared['can_commit'], prepared['blockers']
    assert oats_lots(prepared, seasons_world) == {seasons_world['reg']['id']}


def test_off_season_sunshine_batch_still_draws_yashan_first(client, db_cursor, seasons_world, actors):
    db_cursor.execute("UPDATE lots SET received_at=clock_timestamp()-interval '30 days' WHERE id=%s",
                      (seasons_world['reg']['id'],))                  # regular is now the older lot
    _off_season(client, actors)
    prepared = prepare(client, '/make/prepare', make_body(seasons_world['sunshine']), actors['floor']['key'])
    assert oats_lots(prepared, seasons_world) == {seasons_world['ek']['id']}


def test_off_season_regular_pick_is_not_held(client, db_cursor, seasons_world, actors):
    db_cursor.execute(HOLDS.read_text())
    _off_season(client, actors)
    body = make_body(seasons_world['sunshine'], ingredient_lots=[{'ingredient_product_id': seasons_world['oats']['id'],
                                                                  'lot_id': seasons_world['reg']['id']}])
    prepared = prepare(client, '/make/prepare', body, actors['floor']['key'])
    assert prepared['can_commit'], prepared['blockers']
    assert 'kosher_hold' not in prepared['draft']
    assert not [w for w in prepared['warnings'] if w['code'] == 'KOSHER_OATS_HOLD']
    assert kosher_oats.plan_violations(db_cursor, seasons_world['sunshine'],
                                       [{'product_id': seasons_world['oats']['id'], 'lot_id': seasons_world['reg']['id'],
                                         'quantity_lb': 5}]) == []


def _dates(client, actors, seasons):
    response = client.put(PATH, json={'seasons': seasons, 'note': 'Test: season edge around today'},
                          headers=headers(actors['owner']['key']))
    assert response.status_code == 200, response.text
    return response.json()


def test_back_dated_batch_made_in_season_is_judged_in_season(client, db_cursor, seasons_world, actors):
    """PR 264 review: made Apr 15 (in season), typed in Apr 21 (after the end) -> the rule applies."""
    today = main.get_plant_now()
    ended = (today - timedelta(days=2)).date().isoformat()
    assert _dates(client, actors, [{'starts_on': '2025-09-25', 'ends_on': ended},
                                   {'starts_on': '2099-09-25'}])['in_season'] is False
    _empty(db_cursor, seasons_world['ek']['id'], seasons_world['oats']['id'])
    made = (today - timedelta(days=5)).isoformat()
    prepared = prepare(client, '/make/prepare', make_body(seasons_world['sunshine'], occurred_at=made), actors['floor']['key'])
    assert codes(prepared) == ['KOSHER_OATS_NONE_IN_STOCK']
    now = prepare(client, '/make/prepare', make_body(seasons_world['sunshine']), actors['floor']['key'])
    assert codes(now) == [] and oats_lots(now, seasons_world) == {seasons_world['reg']['id']}


def test_back_dated_batch_made_before_season_start_is_free(client, db_cursor, seasons_world, actors):
    today = main.get_plant_now()
    started = (today - timedelta(days=1)).date().isoformat()
    assert _dates(client, actors, [{'starts_on': '2025-09-25', 'ends_on': '2026-04-20'},
                                   {'starts_on': started}])['in_season'] is True
    _empty(db_cursor, seasons_world['ek']['id'], seasons_world['oats']['id'])
    made = (today - timedelta(days=3)).isoformat()
    prepared = prepare(client, '/make/prepare', make_body(seasons_world['sunshine'], occurred_at=made), actors['floor']['key'])
    assert codes(prepared) == [] and oats_lots(prepared, seasons_world) == {seasons_world['reg']['id']}


def test_posting_check_uses_the_transaction_business_date(db_cursor, seasons_world):
    reg = seasons_world['reg']
    items = [{'product_id': seasons_world['oats']['id'], 'lot_id': reg['id'], 'quantity_lb': 1}]
    batch = seasons_world['sunshine']
    assert kosher_oats.plan_violations(db_cursor, batch, items, on=date(2027, 4, 19))
    assert kosher_oats.plan_violations(db_cursor, batch, items, on=date(2027, 4, 20)) == []
    with yashan_season.entry_date('2027-04-25T09:00:00-04:00'):
        assert kosher_oats.plan_violations(db_cursor, batch, items) == []
        assert kosher_oats.plan_violations(db_cursor, batch, items, on=date(2027, 4, 19))
    assert yashan_season._ENTRY_DATE.get() is None


def test_only_michael_sets_dates(client, seasons_world, actors):
    body = {'seasons': [{'starts_on': '2027-09-25'}], 'note': 'floor tries'}
    assert client.put(PATH, json=body, headers=headers(actors['floor']['key'])).status_code == 403


@pytest.mark.parametrize('seasons', [
    [{'starts_on': '2027-04-20', 'ends_on': '2027-04-20'}],                                     # ends on its start
    [{'starts_on': '2026-09-25', 'ends_on': '2027-10-01'}, {'starts_on': '2027-09-25'}],        # overlap
    [{'starts_on': '2026-09-25'}, {'starts_on': '2027-09-25'}],                                 # open end not last
])
def test_bad_dates_refused(client, seasons_world, actors, seasons):
    response = client.put(PATH, json={'seasons': seasons, 'note': 'bad dates test'}, headers=headers(actors['owner']['key']))
    assert response.status_code == 422, response.text


def test_owner_change_keeps_history(client, db_cursor, seasons_world, actors):
    response = client.put(PATH, json={'seasons': [{'starts_on': '2026-09-25', 'ends_on': '2027-04-22'},
                                                  {'starts_on': '2027-09-23', 'ends_on': '2028-04-10'}],
                                      'note': 'Passover dates confirmed'}, headers=headers(actors['owner']['key']))
    assert response.status_code == 200, response.text
    db_cursor.execute('SELECT count(*) FILTER (WHERE replaced_at IS NULL) AS live, '
                      'count(*) FILTER (WHERE replaced_by_actor_id=%s) AS replaced FROM yashan_seasons',
                      (actors['owner']['id'],))
    assert dict(db_cursor.fetchone()) == {'live': 2, 'replaced': 2}
    assert [r['set_by'] for r in yashan_season.current(db_cursor)] == [actors['owner']['name']] * 2
    for statement in ('DELETE FROM yashan_seasons', "UPDATE yashan_seasons SET note='changed note'"):
        db_cursor.execute('SAVEPOINT season_try')
        with pytest.raises(psycopg2.Error, match='YASHAN_SEASON_IMMUTABLE'):
            db_cursor.execute(statement)
        db_cursor.execute('ROLLBACK TO SAVEPOINT season_try')
    db_cursor.execute('SAVEPOINT down_try')
    with pytest.raises(psycopg2.Error, match='keep it'):
        db_cursor.execute(DOWN.read_text())
    db_cursor.execute('ROLLBACK TO SAVEPOINT down_try')


def test_without_106_rule_applies_all_year(db_cursor, world):
    assert yashan_season.in_season(db_cursor, date(2027, 6, 1))


def test_migration_reruns_and_down_without_owner_changes(db_cursor, seasons_world):
    db_cursor.execute(MIGRATION.read_text())
    assert len(yashan_season.current(db_cursor)) == 2
    db_cursor.execute(DOWN.read_text())
    assert not yashan_season.active(db_cursor)
    db_cursor.execute(MIGRATION.read_text())
    assert yashan_season.active(db_cursor)


def test_down_twice_then_up_keeps_the_seed_and_boundaries(db_cursor, seasons_world):
    db_cursor.execute(DOWN.read_text())
    db_cursor.execute(DOWN.read_text())
    assert not yashan_season.active(db_cursor)
    db_cursor.execute(MIGRATION.read_text())
    assert len(yashan_season.current(db_cursor)) == 2
    assert yashan_season.in_season(db_cursor, date(2026, 9, 25))
    assert not yashan_season.in_season(db_cursor, date(2027, 4, 20))


def test_date_change_requires_a_new_draft_and_hold_acknowledgement(client, db_cursor, seasons_world, actors):
    db_cursor.execute(HOLDS.read_text())
    today = main.get_plant_now().date()
    _dates(client, actors, [{'starts_on': '2025-09-25', 'ends_on': str(today-timedelta(days=1))},
                            {'starts_on': '2099-09-25'}])
    w = seasons_world
    body = make_body(w['sunshine'], ingredient_lots=[{'ingredient_product_id': w['oats']['id'], 'lot_id': w['reg']['id']}])
    prepared = prepare(client, '/make/prepare', body, actors['floor']['key'])
    assert prepared['can_commit'] and not any(x['code'] == 'KOSHER_OATS_HOLD' for x in prepared['warnings'])
    before = main.lot_on_hand(db_cursor, w['reg']['id'])
    _dates(client, actors, [{'starts_on': '2025-09-25', 'ends_on': str(today+timedelta(days=1))},
                            {'starts_on': '2099-09-25'}])

    def save(draft, acknowledged):
        confirmations = [{'lot_id': i['lot_id'], 'method': 'full_code', 'value': i['lot_code']} for i in draft['draft']['input_plan']]
        return commit(client, draft, actors['floor']['key'], lot_confirmations=confirmations, acknowledged_warnings=acknowledged)

    refused = save(prepared, [])
    assert refused.status_code == 409
    assert refused.json()['detail']['blockers'][0]['code'] == 'HOLD_REVIEW_REQUIRED'
    assert main.lot_on_hand(db_cursor, w['reg']['id']) == before
    db_cursor.execute('SELECT count(*) AS n FROM lot_holds')
    assert db_cursor.fetchone()['n'] == 0
    fresh = prepare(client, '/make/prepare', body, actors['floor']['key'])
    assert any(x['code'] == 'KOSHER_OATS_HOLD' for x in fresh['warnings'])
    assert save(fresh, []).status_code == 409
    accepted = save(fresh, ['KOSHER_OATS_HOLD'])
    assert accepted.status_code == 200 and accepted.json()['lot_hold']['on_hold'] is True


# ── Make screen suggestion (PR 273) with holds (105) and season dates (106) switched on ──

def _season_and_holds(db_cursor):
    db_cursor.execute(HOLDS.read_text())


def test_in_season_make_screen_keeps_a_sunshine_batch_on_yoshon_oats(client, db_cursor, seasons_world, actors):
    # A small older Yoshon lot (2 lb) is passed over for the Yoshon lot that covers (100 lb);
    # the regular lot is never suggested, so the batch is not put on hold by the suggestion.
    w = seasons_world
    _season_and_holds(db_cursor)
    small = _lot(db_cursor, w['oats']['id'], f'KO-EKS-{w["token"]}', 2, 20)
    _upgrade_sql(db_cursor, small['id'], actors['owner']['id'])
    prepared = prepare(client, '/make/prepare', make_body(w['sunshine'], formula_entry=True), actors['floor']['key'],
                       confirm=False)
    assert oats_lots(prepared, w) == {w['ek']['id']}
    assert not prepared['draft'].get('kosher_hold')
    assert [x['refs']['lot_id'] for x in prepared['warnings'] if x['code'] == 'OLDER_LOT_LEFTOVER'] == [small['id']]


def test_in_season_make_screen_never_moves_a_sunshine_batch_to_regular_oats_for_size(client, db_cursor, seasons_world, actors):
    # 30 batches need 150 lb. The Yoshon lot shows 100 lb and a big regular lot would cover.
    # FL keeps the Yoshon lot (short, as before): size never decides the kind of oats.
    w = seasons_world
    _season_and_holds(db_cursor)
    _lot(db_cursor, w['oats']['id'], f'KO-REGBIG-{w["token"]}', 1000, 30)
    prepared = prepare(client, '/make/prepare', make_body(w['sunshine'], batches=30, formula_entry=True),
                       actors['floor']['key'], confirm=False)
    assert oats_lots(prepared, w) == {w['ek']['id']}
    assert not prepared['draft'].get('kosher_hold')


def test_off_season_make_screen_keeps_a_sunshine_batch_on_its_own_kind_of_oats(client, db_cursor, seasons_world, actors):
    # Out of season a Sunshine batch may use regular oats but still draws Yoshon first.
    # The covering rule stays inside that kind: the 100 lb Yoshon lot, not the big regular lot.
    w = seasons_world
    _season_and_holds(db_cursor)
    _off_season(client, actors)
    _lot(db_cursor, w['oats']['id'], f'KO-REGBIG-{w["token"]}', 1000, 30)
    prepared = prepare(client, '/make/prepare', make_body(w['sunshine'], batches=30, formula_entry=True),
                       actors['floor']['key'], confirm=False)
    assert oats_lots(prepared, w) == {w['ek']['id']}


@pytest.mark.parametrize('regular_lb', [0, 27.25, 50, 65, 150])
def test_partial_yoshon_only_records_the_confirmed_regular_pounds(
        client, db_cursor, seasons_world, actors, regular_lb):
    """B74: 150 lb needed, 100 lb Yoshon in stock. The book gap is not a substitution."""
    from tests.test_formula_entry import line, consumed, record

    w = seasons_world
    _season_and_holds(db_cursor)
    key = actors['floor']['key']
    body = make_body(w['sunshine'], batches=30, formula_entry=True)
    oats, yoshon, regular = w['oats']['id'], w['ek'], w['reg']
    initial = prepare(client, '/make/prepare', body, key, confirm=False)
    assert oats_lots(initial, w) == {yoshon['id']}
    assert [(s['lot_id'], s['short_lb']) for s in initial['draft']['shortages']] == [(yoshon['id'], 50)]
    if regular_lb:
        bags = [(yoshon, 150 - regular_lb)] if regular_lb < 150 else []
        body['ingredient_lines'] = [line(oats, *bags, (regular, regular_lb))]
    checked = prepare(client, '/make/prepare', body, key)
    assert checked['can_commit'], checked['blockers']
    if regular_lb:
        assert checked['draft']['kosher_hold']['violations'][0]['quantity_lb'] == regular_lb
        assert commit(client, checked, key).status_code in (409, 422)
    result = record(client, actors, checked)
    assert result.status_code == 200, result.text
    made = result.json()
    tx = made['transaction_id']
    amounts = consumed(db_cursor, tx)
    assert amounts.get(yoshon['id'], 0) == 150 - regular_lb
    assert amounts.get(regular['id'], 0) == regular_lb
    assert bool(made.get('lot_hold')) == bool(regular_lb)
    assert record(client, actors, checked).json()['replayed']
    db_cursor.execute("SELECT count(*) AS n FROM adjustment_alerts WHERE transaction_id=%s AND kind='kosher_oats_hold'", (tx,))
    assert db_cursor.fetchone()['n'] == int(bool(regular_lb))
    db_cursor.execute("SELECT count(*) AS n FROM lot_holds WHERE lot_id=%s AND released_at IS NULL", (made['lot_id'],))
    assert db_cursor.fetchone()['n'] == int(bool(regular_lb))
