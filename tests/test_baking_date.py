"""The baking date names the batch lot and the cases (cards 04.1/04.2, build queue 8, baking_date.py)."""
from datetime import date, timedelta

import pytest

import baking_date
import main
from tests.test_actor_attribution import actors, client  # noqa: F401
from tests.test_batch_yield import _prepare, _product, _record, coconut, make, pack_body  # noqa: F401
from tests.test_write_tickets import headers

D = date


@pytest.mark.parametrize('code,day', [
    ('DEC 14 2026', D(2026, 12, 14)), ('dec 4', D(2026, 12, 4)), ('DEC 14 26', D(2026, 12, 14)), ('DEC142026', D(2026, 12, 14)),
    ('December 14, 2026', D(2026, 12, 14)), ('JAN 02', D(2027, 1, 2)), ('DEC 15 2026 B', D(2026, 12, 15)),
    ('B26-1214-001', D(2026, 12, 14)), ('26-12-14-CREA-001', D(2026, 12, 14)), ('NOV 31 2026', None), ('BB120727', None),
    ('612141', None), ('PACK261019-P1561', None), ('DECAL 5', None), ('MAY-LOT 7', None), ('', None), (None, None)])
def test_the_day_a_code_names(code, day):
    assert baking_date.date_in_code(code, D(2026, 12, 16)) == day


def at(days, hour=10):
    return (main.get_plant_now() - timedelta(days=days)).replace(hour=hour, minute=0, second=0, microsecond=0)


def codes(prepared):
    return [w['code'] for w in prepared['warnings']]


def label(when):
    return when.strftime('%b %d %Y').upper()


@pytest.mark.db
def test_a_code_fl_makes_up_carries_the_baking_date_and_counts_on(client, actors, coconut):
    when = at(3)
    prefix = when.strftime('B%y-%m%d-')
    first, done = make(client, actors, coconut['granola'], lot_code=None, occurred_at=when.isoformat())
    assert first['draft']['lot_code'] == prefix + '001' and 'LOT_DATE_DIFFERS' not in codes(first)
    second, _ = make(client, actors, coconut['granola'], lot_code=None, occurred_at=when.isoformat())
    assert second['draft']['lot_code'] == prefix + '002'
    # Late in the evening in New York is already the next day in UTC; the plant's day counts.
    night = at(5, 22)
    late, _ = make(client, actors, coconut['granola'], lot_code=None, occurred_at=night.isoformat())
    assert late['draft']['lot_code'].startswith(night.strftime('B%y-%m%d-'))


@pytest.mark.db
def test_a_typed_code_with_another_date_is_a_note_and_still_records(client, actors, coconut):
    when = at(1)
    prepared, done = make(client, actors, coconut['granola'], lot_code=label(at(2)), occurred_at=when.isoformat())
    note = next(w for w in prepared['warnings'] if w['code'] == 'LOT_DATE_DIFFERS')
    assert note['requires_ack'] is False and label(at(2)) in note['message'] and 'horneado' in note['message_es']
    assert prepared['draft']['lot_code'] == label(at(2))
    for code in (label(when), label(when)[:6], 'TRIAL 7'):
        body = {'occurred_at': when.isoformat(), 'product_id': coconut['sweet']['id'], 'batches': 1, 'confirmed_sku': True, 'lot_code': code}
        assert 'LOT_DATE_DIFFERS' not in codes(_prepare(client, '/make/prepare', body, actors['floor']['key']))


@pytest.mark.db
def test_the_note_is_there_while_the_ingredient_tags_still_wait_for_a_tap(client, actors, coconut):
    body = {'occurred_at': at(1).isoformat(), 'product_id': coconut['sweet']['id'], 'batches': 1, 'confirmed_sku': True,
            'lot_code': label(at(2))}
    response = client.post('/make/prepare', json=body, headers=headers(actors['floor']['key']))
    assert response.status_code in (200, 201), response.text
    prepared = response.json()
    assert {b['code'] for b in prepared['blockers']} == {'LOT_NOT_CONFIRMED'} and 'LOT_DATE_DIFFERS' in codes(prepared)


def baked(client, product, day):
    response = client.get('/entry/lots', params={'product_id': product['id'], 'pack_source': 'true', 'baked_on': day.isoformat()}, headers=headers())
    assert response.status_code == 200, response.text
    assert response.json()['baked_on'] == day.isoformat()
    return response.json()['lots']


@pytest.mark.db
def test_the_baking_date_finds_the_batch_even_when_it_is_empty_or_named_for_another_day(client, actors, coconut, db_cursor):
    when = at(4)
    prepared, done = make(client, actors, coconut['granola'], lot_code='TRIAL 9', occurred_at=when.isoformat())
    [lot] = baked(client, coconut['granola'], when.date())
    assert lot['lot_code'] == 'TRIAL 9' and lot['available_lb'] == 200
    # A lot without a Make on file (an opening count) is found by the date in its code, also at 0 lb.
    db_cursor.execute('INSERT INTO lots(product_id,lot_code) VALUES (%s,%s)', (coconut['granola']['id'], label(when)))
    assert {row['lot_code'] for row in baked(client, coconut['granola'], when.date())} == {'TRIAL 9', label(when)}
    assert baked(client, coconut['granola'], at(9).date()) == [] and baked(client, coconut['sweet'], when.date()) == []
    # A voided Make no longer says what was baked that day.
    db_cursor.execute("SELECT id FROM transactions WHERE type='make' ORDER BY id DESC LIMIT 1")
    void = client.post(f"/void/{db_cursor.fetchone()['id']}/prepare", json={'reason': 'TEST void', 'occurred_at': main.get_plant_now().isoformat()},
                       headers=headers(actors['owner']['key']))
    if void.status_code == 200 and void.json()['can_commit']:
        _record(client, void.json(), actors['owner']['key'])
        assert [row['lot_code'] for row in baked(client, coconut['granola'], when.date())] == [label(when)]


@pytest.mark.db
def test_a_batch_whose_make_was_voided_is_not_offered(client, actors, coconut):
    when = at(3)
    _, done = make(client, actors, coconut['granola'], lot_code=label(when), occurred_at=when.isoformat())
    assert [row['lot_code'] for row in baked(client, coconut['granola'], when.date())] == [label(when)]
    void = client.post(f"/void/{done['transaction_id']}", json={'reason': 'Entered twice by mistake'}, headers=headers(actors['owner']['key']))
    assert void.status_code == 200, void.text
    assert baked(client, coconut['granola'], when.date()) == []


@pytest.mark.db
def test_only_a_batch_is_asked_for_a_baking_date(client, coconut, db_cursor):
    bulk = _product(db_cursor, 'BD Crumbs 50 LB', 'finished')
    for product, applies in ((coconut['granola'], True), (bulk, None)):
        data = client.get('/entry/lots', params={'product_id': product['id'], 'pack_source': 'true'}, headers=headers()).json()
        assert data.get('baking_date_applies') is applies
    assert 'baking_date_applies' not in client.get('/entry/lots', params={'product_id': coconut['granola']['id']}, headers=headers()).json()


@pytest.mark.db
def test_cases_keep_the_batch_lot_and_another_code_is_a_note(client, actors, coconut, db_cursor):
    granola, case = coconut['granola'], coconut['cases']['granola']
    _, _ = make(client, actors, granola, lot_code=label(at(2)), occurred_at=at(2).isoformat())
    [lot] = baked(client, granola, at(2).date())
    key = actors['floor']['key']
    same = _prepare(client, '/pack/prepare', pack_body(granola, case, 2, lot['id']), key)
    assert same['draft']['output_lot_code'] == label(at(2)) and not {'CASE_LOT_DIFFERS', 'CASES_FROM_SEVERAL_BATCHES'} & set(codes(same))
    other = _prepare(client, '/pack/prepare', pack_body(granola, case, 2, lot['id'], target_lot_code=label(at(0))), key)
    note = next(w for w in other['warnings'] if w['code'] == 'CASE_LOT_DIFFERS')
    assert note['requires_ack'] is False and other['can_commit'] and label(at(2)) in note['message_es']
    _record(client, other, key)
    # Pouches carry the packing date and may mix baking dates (card 04.3): no note.
    pouch = _product(db_cursor, 'BD Granola 12x10 OZ Case', 'finished', case_size_lb=25, parent_batch_product_id=granola['id'])
    pouches = _prepare(client, '/pack/prepare', pack_body(granola, pouch, 1, lot['id'], target_lot_code='BB120727'), key)
    assert 'CASE_LOT_DIFFERS' not in codes(pouches)


@pytest.mark.db
def test_cases_from_two_batches_in_one_entry_get_a_note(client, actors, coconut):
    granola, case, key = coconut['granola'], coconut['cases']['granola'], actors['floor']['key']
    ids = []
    for days in (3, 2):
        make(client, actors, granola, lot_code=label(at(days)), occurred_at=at(days).isoformat())
        ids += [row['id'] for row in baked(client, granola, at(days).date())]
    body = pack_body(granola, case, 4) | {'lot_allocations': [{'lot_id': i, 'quantity_lb': 50} for i in ids]}
    prepared = _prepare(client, '/pack/prepare', body, key)
    note = next(w for w in prepared['warnings'] if w['code'] == 'CASES_FROM_SEVERAL_BATCHES')
    assert label(at(3)) in note['message'] and label(at(2)) in note['message'] and prepared['can_commit']
