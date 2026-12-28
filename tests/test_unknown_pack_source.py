"""Owner-confirmed possibilities widen a recall without changing the stock ledger."""
from types import SimpleNamespace

import pytest

import exceptions_enforcement as exceptions
import lot_trace
import main
import wrong_lot
from tests.test_actor_attribution import actors, client  # noqa: F401
from tests.test_shortage_unverified_close import migrated, ledger_state, resolve
from tests.test_trial_recall import drill
from tests.test_write_tickets import headers, commit, error, isolated_database  # noqa: F401
from tests.trial_recall_kit import Plant, day, sheet

pytestmark = pytest.mark.db


@pytest.fixture
def case(db_cursor, migrated, actors):
    return make_case(db_cursor, actors['owner']['key'])


def make_case(db_cursor, key):
    p = Plant(db_cursor)
    batch = p.product('Mix', 'batch')
    finished = p.product('Cases', 'finished')
    db_cursor.execute('UPDATE products SET case_size_lb=25 WHERE id=%s', (finished,))
    out = p.lot(finished)
    lots, ingredients, makes = [], [], []
    for index, weight in enumerate([2907, 500, 500, 500, 500]):
        ingredient, _ = p.receive(p.product(f'Input {index}'), weight, day(10))
        lot = p.lot(batch)
        makes.append(p.post('make', [(ingredient, -weight), (lot, weight)], day(11)))
        lots.append(lot)
        ingredients.append(ingredient)
    original, *others = lots
    first = p.post('pack', [(original, -1500), (out, 1500)], day(12))
    early = p.ship(out, 250, day(12), 'Test A')
    last = p.post('pack', [(original, -1500), (out, 1500)], day(13))
    [flag] = exceptions.record_shortages(db_cursor, last, [
        dict(product_id=batch, lot_id=original, short_lb=93, needed_lb=1500, on_hand_lb=1407, balance_after_lb=-93)
    ], ticket_id=None, receipt_number=None, action='pack', actor_id=p.actor)
    late = p.ship(out, 500, day(14), 'Test B')
    return SimpleNamespace(p=p, eid=flag['exception_id'], out=out, original=original, others=others, batch=batch,
                           ingredients=ingredients, packs=[first, last], ships=[early, late], makes=makes,
                           key=key, body=dict(resolution_kind='unverified',
                           note='The source is unknown. Include all of these lots.', possible_source_lot_ids=others))


def source_view(client, case):
    return client.get(f'/exceptions/{case.eid}', headers=headers(case.key)).json()


def reviewed(client, case):
    return dict(case.body, source_version=source_view(client, case)['source_version'])


@pytest.mark.parametrize('route', ['resolve', 'resolve/prepare'])
def test_missing_source_version_cannot_bypass_changed_date(client, case, route):
    lot = case.others[0]
    body = dict(reviewed(client, case), possible_source_lot_ids=case.others[1:],
                source_exclusions={str(lot): 'Made before cutoff'})
    case.p.post('make', [(case.ingredients[0], -25), (lot, 25)], day(12))
    assert source_view(client, case)['possible_sources'][0]['made_on'] is None
    path = f'/exceptions/{case.eid}/{route}'
    error(client.post(path, headers=headers(case.key), json=body), 409, 'SOURCE_REVIEW_CHANGED')
    del body['source_version']
    refused = client.post(path, headers=headers(case.key), json=body)
    error(refused, 409, 'SOURCE_REVIEW_CHANGED')
    assert 'review' in refused.json()['detail']['message'].lower()
    assert source_view(client, case)['status'] == 'open'


def test_older_session_cannot_replace_another_owners_review(client, case):
    older = dict(reviewed(client, case), note='First tab')
    newer = dict(reviewed(client, case), note='Second tab')
    saved = resolve(client, case.eid, case.key, **newer)
    assert saved.status_code == 200
    error(resolve(client, case.eid, case.key, **older), 409, 'SOURCE_REVIEW_CHANGED')
    closed = source_view(client, case)
    assert closed['resolution_note'] == newer['note'] and not closed['source_review']
    assert closed['resolution_receipt_number'] == saved.json()['resolution_receipt_number']
    # A new review is allowed only after reading the closure. It invalidates that version too.
    followup = reviewed(client, case)
    assert resolve(client, case.eid, case.key, **followup).status_code == 200
    error(resolve(client, case.eid, case.key, **followup), 409, 'SOURCE_REVIEW_CHANGED')


def test_change_to_production_record_even_when_date_stays_unclear(client, case, db_cursor):
    # Another output later on pack day does not affect the pre-pack book balance.
    tx = case.p.post('make', [(case.ingredients[0], -25), (case.others[0], 25)], day(13))
    before = source_view(client, case)
    assert before['possible_sources'][0]['made_on'] is None
    db_cursor.execute("""INSERT INTO ledger_corrections
        (target_table, target_id, event_type, previous_values, replacement_values, reason)
        SELECT 'transaction_lines', id, 'amend', '{"quantity_lb":25}', '{"quantity_lb":24}', 'Correct weight'
        FROM transaction_lines WHERE transaction_id=%s AND quantity_lb>0""", (tx,))
    assert source_view(client, case)['possible_sources'] == before['possible_sources']
    body = dict(case.body, source_version=before['source_version'])
    error(resolve(client, case.eid, case.key, **body), 409, 'SOURCE_REVIEW_CHANGED')


def test_prepared_review_cannot_replace_an_ordinary_close(client, case):
    draft = client.post(f'/exceptions/{case.eid}/resolve/prepare', json=reviewed(client, case),
                        headers=headers(case.key))
    assert draft.status_code == 200
    closed = resolve(client, case.eid, case.key, resolution_kind='unverified', note='Still unknown')
    assert closed.status_code == 200
    error(commit(client, draft.json(), case.key), 409, 'SOURCE_REVIEW_CHANGED')
    assert not source_view(client, case)['source_review']


def test_simultaneous_source_saves_record_only_one_review(isolated_database, monkeypatch):
    from concurrent.futures import ThreadPoolExecutor
    from fastapi.testclient import TestClient
    import psycopg2
    from psycopg2.extras import RealDictCursor
    from tests.test_exceptions_enforcement import Race, race_actors
    from tests.test_shortage_unverified_close import MIGRATION

    keys, _, _ = race_actors(isolated_database)
    with psycopg2.connect(isolated_database) as conn, conn.cursor(cursor_factory=RealDictCursor) as cur:
        cur.execute(MIGRATION.read_text())
        case = make_case(cur, keys['owner'])
    race = Race(isolated_database)
    monkeypatch.setattr(main, 'get_db_connection', race.connection)
    main._reset_actor_cache()
    with TestClient(main.app) as http:
        body = reviewed(http, case)
        race.on = True
        with ThreadPoolExecutor(max_workers=2) as pool:
            results = list(pool.map(lambda _: resolve(http, case.eid, case.key, **body), range(2)))
        race.on = False
        winner, loser = sorted(results, key=lambda r: r.status_code)
        assert winner.status_code == 200, winner.text
        error(loser, 409, 'SOURCE_REVIEW_CHANGED')
        assert not source_view(http, case)['source_review']
    main._reset_actor_cache()


def close(client, case):
    body = reviewed(client, case) if 'possible_source_lot_ids' in case.body else case.body
    result = resolve(client, case.eid, case.key, **body)
    assert result.status_code == 200, result.text
    return result.json()


def test_unknown_close_is_owner_only_and_requires_all_lots(client, case, actors, db_cursor):
    path = f'/exceptions/{case.eid}'
    for role in ('floor', 'owner'):
        key = actors[role]['key']
        view = client.get(path, headers=headers(key)).json()
        if role == 'owner':
            assert [l['lot_id'] for l in view['possible_sources']] == case.others
        else:
            assert 'possible_sources' not in view
            assert resolve(client, case.eid, key, **case.body).status_code == 403
            assert client.post(path + '/resolve/prepare', headers=headers(key), json=case.body).status_code == 403
    body = reviewed(client, case)
    for ids in [[], case.others[:-1], case.others*2, case.others+[case.original], case.others+[case.out]]:
        assert resolve(client, case.eid, case.key, **dict(body, possible_source_lot_ids=ids)).status_code in (409, 422)
    assert resolve(client, case.eid, case.key, **dict(body, note='  ')).status_code == 422
    before = [ledger_state(db_cursor, lot) for lot in [case.original, *case.others, case.out]]
    view = close(client, case)
    assert view['resolution_receipt_number'].startswith('XR-')
    assert view['resolved_by']['id'] == actors['owner']['id'] and view['resolution_note'] == case.body['note']
    assert view['unverified'] and view['evidence']['remaining_lb'] == 93
    decision = view['detail']['resolution']
    assert decision['source_known'] is False and decision['unresolved_lb'] == 93
    assert decision['book_balance_lb'] == -93 and not decision['inventory_changed']
    assert [ledger_state(db_cursor, lot) for lot in [case.original, *case.others, case.out]] == before


def test_every_possible_source_and_ingredient_reaches_whole_finished_lot(client, case, db_cursor):
    close(client, case)
    for source in case.others + case.ingredients[1:]:
        graph = lot_trace.forward(db_cursor, source, main)
        [out] = [n for n in graph['lots'] if n['lot_id'] == case.out]
        assert out['possible'] and out['on_hand'] == 2250
        assert [s['transaction_id'] for s in out['shipments'] if s['possible']] == case.ships
        [scope] = graph['wider_recall']
        assert scope['cases'] == 120 and scope['pack_ids'] == case.packs and scope['unresolved_lb'] == 93
        assert not any(e['type'] == 'pack' for e in graph['consumption'])
    assert len(lot_trace.forward(db_cursor, case.others[0], main, corrections=False)['lots']) == 1
    legacy = wrong_lot.lookup(db_cursor, main, [case.others[0]])
    assert [s['link'] for s in legacy['affected_shipments']] == ['possible', 'possible']
    report = lot_trace.report(db_cursor, wrong_lot.lot_row(db_cursor, case.out), 'backward', main)
    assert report['output_lb'] == 3000 and report['input_tree']['inputs_total_lb'] == 3000
    first, last = report['input_tree']['transactions']
    assert 'other_lots' not in first['inputs'][0]
    possible = last['inputs'][0]['other_lots']
    assert [o['lot_id'] for o in possible if o['link'] == 'possible'] == case.others
    assert [o['origin']['transactions'][0]['inputs'][0]['lot_id'] for o in possible] == case.ingredients[1:]
    case.p.void(case.packs[1])
    assert len(lot_trace.forward(db_cursor, case.others[0], main)['lots']) == 1


def test_trial_requires_complete_scope_even_after_close(client, case, db_cursor):
    assert drill(case.p, sheet())[0]['full_recall_possible'] == 'no'
    prepared = client.post(f'/exceptions/{case.eid}/resolve/prepare', json=reviewed(client, case), headers=headers(case.key))
    assert prepared.status_code == 200, prepared.text
    assert prepared.json()['draft']['unresolved_lb'] == 93
    result = commit(client, prepared.json(), case.key)
    assert result.status_code == 200, result.text
    analysis, email = drill(case.p, sheet())
    assert analysis['full_recall_possible'] == 'yes', analysis['reasons']
    words = 'YES, with a wider recall: source of 93 lb not known'
    assert analysis['recall_answer'] == words
    assert words in email['subject'] and words in email['text'] and words in email['html']
    backward = analysis['backward']
    assert {l['lot_id'] for l in backward['ingredients'] if l.get('possible')} == set(case.ingredients[1:])
    assert {l['lot_id'] for l in backward['made_lots'] if l.get('possible')} == set(case.others)
    assert [s['transaction_id'] for s in backward['own']['shipments']] == case.ships
    assert next(l for l in backward['chain']['lots'] if l['lot_id'] == case.original)['on_hand'] == -93
    # A changed list after close must fail closed even if the owner previously saw a complete one.
    case.p.void(case.makes[1])
    assert drill(case.p, sheet())[0]['full_recall_possible'] == 'no'


@pytest.mark.parametrize('problem', ['ordinary', 'missing_customer', 'missing_shipment', 'larger_deficit'])
def test_no_for_gaps_or_note_alone(client, case, problem):
    if problem == 'ordinary':
        del case.body['possible_source_lot_ids']
    close(client, case)
    if problem == 'missing_customer':
        case.p.ship(case.out, 25, day(15), None)
    elif problem == 'missing_shipment':
        case.p.post('ship', [(case.out, -25)], day(15), customer_name='Test C')
    elif problem == 'larger_deficit':
        case.p.post('adjust', [(case.original, -1)], day(15))
    analysis, _ = drill(case.p, sheet())
    assert analysis['full_recall_possible'] == 'no' and 'recall_answer' not in analysis


def test_forward_trial_without_shipments_and_later_shipments(client, case):
    for shipment in case.ships:
        case.p.void(shipment)
    row = sheet(case.p.form_row(day(10), case.ingredients[1], ['Input 1-50lbs-10']))
    close(client, case)
    analysis, _ = drill(case.p, row)
    assert analysis['full_recall_possible'] == 'yes' and 'wider recall' in analysis['recall_answer']
    [trace] = analysis['forward']['traces']
    assert not trace['shipments'] and trace['wider_recall'][0]['cases'] == 120
    assert any(n['lot_id'] == case.out and n['possible'] for n in trace['lots'])
    tx = case.p.ship(case.out, 75, day(16), 'Test C')
    analysis, _ = drill(case.p, row)
    [shipped] = analysis['forward']['traces'][0]['shipments']
    assert shipped['possible'] and shipped['transaction_id'] == tx and shipped['shipment_ids']
    assert analysis['full_recall_possible'] == 'yes'


def test_ticket_refuses_list_that_changed_before_commit(client, case):
    prepared = client.post(f'/exceptions/{case.eid}/resolve/prepare', json=reviewed(client, case), headers=headers(case.key))
    assert prepared.status_code == 200, prepared.text
    case.p.void(case.makes[2])
    assert commit(client, prepared.json(), case.key).status_code == 409
    assert client.get(f'/exceptions/{case.eid}', headers=headers(case.key)).json()['status'] == 'open'


def late_batch(case, on=13):
    p = case.p
    ingredient, _ = p.receive(p.product('Late input'), 500, day(10))
    lot = p.lot(case.batch, received_at=day(16))
    p.post('make', [(ingredient, -500), (lot, 500)], day(on), typed_in=day(16))
    return lot, ingredient


@pytest.mark.parametrize('kind', ['same_day', 'zero'])
def test_never_omit_a_possible_batch(client, case, kind):
    if kind == 'same_day':
        lot, _ = late_batch(case)
    else:
        lot = case.others.pop()
        other = case.p.lot(case.p.product('Other cases', 'finished'))
        case.p.post('pack', [(lot, -500), (other, 500)], day(12))
    assert resolve(client, case.eid, case.key, **reviewed(client, case)).status_code == 409
    case.others.append(lot)
    close(client, case)
    assert drill(case.p, sheet())[0]['full_recall_possible'] == 'yes'


def test_owner_must_record_each_exclusion(client, case, db_cursor):
    late_batch(case, 14)   # made after pack day
    lot = case.others.pop()
    case.body['source_exclusions'] = {str(lot): '   '}
    assert resolve(client, case.eid, case.key, **reviewed(client, case)).status_code in (409, 422)
    case.body['source_exclusions'][str(lot)] = 'Sealed at another site'
    view = close(client, case)
    assert view['detail']['resolution']['excluded_source_lots'][0]['reason'] == 'Sealed at another site'
    assert len(lot_trace.forward(db_cursor, lot, main)['lots']) == 1
    assert drill(case.p, sheet())[0]['full_recall_possible'] == 'yes'


@pytest.mark.parametrize('state', ['open', 'ordinary', 'backdated'])
def test_possible_batch_always_reaches_cases_and_blocks_until_reviewed(client, case, db_cursor, state):
    lot, ingredient = case.others[0], case.ingredients[1]
    label = 'Input 1'
    if state == 'ordinary':
        assert resolve(client, case.eid, case.key, resolution_kind='unverified', note='Still unknown').status_code == 200
    elif state == 'backdated':
        close(client, case)
        lot, ingredient = late_batch(case, 11)
        label = 'Late input'
    read = sheet(case.p.form_row(day(10), ingredient, [label+'-50lbs-10']))
    analysis = drill(case.p, read)[0]
    assert analysis['forward']['trace_result'] == 'fail' and analysis['full_recall_possible'] == 'no'
    graph = lot_trace.forward(db_cursor, lot, main)
    [out] = [n for n in graph['lots'] if n['lot_id'] == case.out and n['possible']]
    assert [s['transaction_id'] for s in out['shipments']] == case.ships
    assert graph['wider_recall'][0]['cases'] == 120
    if state == 'backdated':
        case.others.append(lot)
        close(client, case)
        assert drill(case.p, read)[0]['full_recall_possible'] == 'yes'


@pytest.mark.parametrize('prepared', [True, False])
def test_followup_is_new_owner_record_and_leaves_original_intact(client, case, db_cursor, actors, prepared):
    original = resolve(client, case.eid, case.key, resolution_kind='unverified', note='Still unknown').json()
    case.p.post('adjust', [(case.original, 93)], day(16), reason_code='physical_count')
    path = f'/exceptions/{case.eid}'
    before = [ledger_state(db_cursor, lot) for lot in [case.original, *case.others, case.out]]
    if prepared:
        ticket = client.post(path+'/resolve/prepare', headers=headers(case.key), json=reviewed(client, case))
        assert ticket.status_code == 200, ticket.text
        assert commit(client, ticket.json(), case.key).status_code == 200
    else:
        close(client, case)
    assert resolve(client, case.eid, actors['floor']['key'], **case.body).status_code == 403
    current = client.get(path, headers=headers(case.key)).json()
    for key in ('resolution_receipt_number', 'resolved_at', 'resolution_note', 'detail', 'resolved_by'):
        assert original[key] == current[key]
    assert current['source_review']['receipt_number'] != current['resolution_receipt_number']
    assert current['source_review']['note'] == case.body['note']
    assert [x['lot_id'] for x in current['possible_sources']] == case.others
    assert [ledger_state(db_cursor, lot) for lot in [case.original, *case.others, case.out]] == before
    result = drill(case.p, sheet())[0]
    assert 'wider recall' in result.get('recall_answer', ''), result['reasons']


def test_certain_ingredient_dominates_possible(client, case):
    case.p.post('make', [(case.ingredients[0], -100), (case.others[0], 100)], day(11))
    close(client, case)
    [shared] = [i for i in drill(case.p, sheet())[0]['backward']['ingredients'] if i['lot_id'] == case.ingredients[0]]
    assert shared['used'] == 2907 and not shared.get('possible')


@pytest.mark.parametrize('change', ['amended', 'renamed', 'blank'])
def test_live_customer_identity(client, case, db_cursor, change):
    close(client, case)
    if change == 'renamed':
        db_cursor.execute("INSERT INTO customers(name) VALUES (%s) RETURNING id", (case.p.name('New name'),))
        db_cursor.execute("UPDATE shipments SET customer_id=%s WHERE transaction_id=%s",
                          (db_cursor.fetchone()['id'], case.ships[0]))
    else:
        db_cursor.execute("""INSERT INTO ledger_corrections (target_table,target_id,event_type,previous_values,
                              replacement_values,reason) VALUES ('transactions',%s,'amend','{"customer_name":"Test A"}',
                              jsonb_build_object('customer_name',%s::text),'Correct customer')""",
                          (case.ships[0], 'Test Corrected' if change == 'amended' else ' '))
    analysis = drill(case.p, sheet())[0]
    if change == 'blank':
        assert analysis['full_recall_possible'] == 'no'
    else:
        assert analysis['full_recall_possible'] == 'yes', analysis['reasons']
        assert analysis['backward']['own']['shipments'][0]['customer'] == (
            'Test Corrected' if change == 'amended' else case.p.name('New name'))


def test_earlier_batch_record_with_only_later_activity_is_not_lost(client, case):
    lot = case.p.lot(case.batch, received_at=day(11))
    case.p.post('adjust', [(lot, 25)], day(15))
    assert resolve(client, case.eid, case.key, **reviewed(client, case)).status_code == 409
    case.others.append(lot)
    close(client, case)
    assert drill(case.p, sheet())[0]['full_recall_possible'] == 'no'


def test_cannot_certify_a_batch_with_no_ingredients_on_forward_path(client, case):
    lot = case.p.lot(case.batch)
    case.p.post('make', [(lot, 250)], day(12))
    case.others.append(lot)
    close(client, case)
    row = sheet(case.p.form_row(day(10), case.ingredients[1], ['Input 1-50lbs-10']))
    assert drill(case.p, row)[0]['forward']['trace_result'] == 'fail'


def test_conflicting_customer_identities_fail_closed(client, case, db_cursor):
    close(client, case)
    db_cursor.execute("INSERT INTO customers (name) VALUES ('Test A'),('Another account') RETURNING id")
    _, other = db_cursor.fetchall()
    db_cursor.execute("UPDATE shipments SET customer_id=%s WHERE transaction_id=%s", (other['id'], case.ships[0]))
    assert drill(case.p, sheet())[0]['full_recall_possible'] == 'no'


def test_owner_sees_business_dates_and_ambiguous_dates_stay_unclear(client, case):
    backdated, _ = late_batch(case, 12)
    unclear = case.p.lot(case.batch, received_at=day(9))
    case.p.post('make', [(case.ingredients[1], -20), (case.others[0], 20)], day(13))
    view = client.get(f'/exceptions/{case.eid}', headers=headers(case.key)).json()
    dates = {x['lot_id']: x['made_on'] for x in view['possible_sources']}
    assert dates[backdated] == day(12).isoformat()
    assert dates[case.others[1]] == day(11).isoformat()
    assert dates[unclear] is None and dates[case.others[0]] is None


def test_exclusions_are_per_lot_and_confirmation_rechecks_the_same_ids(client, case):
    path = f'/exceptions/{case.eid}'
    def get():
        return client.get(path, headers=headers(case.key)).json()
    ids = case.others[:2]
    reasons = {str(i): 'Separate run in another building' for i in ids}
    body = dict(case.body, possible_source_lot_ids=case.others[2:], source_exclusions=reasons,
                source_version=get()['source_version'])
    case.p.post('make', [(case.ingredients[0], -25), (ids[0], 25)], day(12))
    assert resolve(client, case.eid, case.key, **body).status_code == 409
    body['source_version'] = get()['source_version']
    saved = resolve(client, case.eid, case.key, **body)
    assert saved.status_code == 200
    earlier = get()
    assert earlier['source_review_stale'] is False
    excluded = earlier['detail']['resolution']['excluded_source_lots']
    assert {str(x['lot_id']): x['reason'] for x in excluded} == reasons
    assert excluded[0]['made_on'] is None and excluded[1]['made_on'] == day(11).isoformat()
    late_batch(case)
    newer = get()
    assert newer['source_review_stale'] is True
    assert newer['source_version'] != earlier['source_version']
    assert newer['detail']['resolution']['excluded_source_lots'] == excluded
    assert drill(case.p, sheet())[0]['full_recall_possible'] == 'no'
