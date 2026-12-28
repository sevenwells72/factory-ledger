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
from tests.test_write_tickets import headers, commit
from tests.trial_recall_kit import Plant, day, sheet

pytestmark = pytest.mark.db


@pytest.fixture
def case(db_cursor, migrated, actors):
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
                           key=actors['owner']['key'], body=dict(resolution_kind='unverified',
                           note='The source is unknown. Include all of these lots.', possible_source_lot_ids=others))


def close(client, case):
    result = resolve(client, case.eid, case.key, **case.body)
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
    for ids in [[], case.others[:-1], case.others*2, case.others+[case.original], case.others+[case.out]]:
        assert resolve(client, case.eid, case.key, **dict(case.body, possible_source_lot_ids=ids)).status_code in (409, 422)
    assert resolve(client, case.eid, case.key, **dict(case.body, note='  ')).status_code == 422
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
    prepared = client.post(f'/exceptions/{case.eid}/resolve/prepare', json=case.body, headers=headers(case.key))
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
    prepared = client.post(f'/exceptions/{case.eid}/resolve/prepare', json=case.body, headers=headers(case.key))
    assert prepared.status_code == 200, prepared.text
    case.p.void(case.makes[2])
    assert commit(client, prepared.json(), case.key).status_code == 409
    assert client.get(f'/exceptions/{case.eid}', headers=headers(case.key)).json()['status'] == 'open'
