""""Going out short" is asked again whenever the pallets changed since the confirmation (owner's decision of
2026-12-20, issue 490 item 4: "A confirmation should belong to the pallets Arturo was looking at when he gave it").

The fault found in the rehearsal: a pallet taken off (confirmed), put back, and taken off a second time brought
back the first confirmation with its old time, and no new notice was sent. `pallet_entry._confirmation` is the one
place that decides whether a confirmation still stands; everything else asks it. LOCAL test database only."""
import inspect
import json
from pathlib import Path

import pytest

import bill_of_lading
import order_notices
import packing_list
import pallet_entry
import ready_from_pallets
import ready_short
from tests.test_actor_attribution import client, actors  # noqa: F401  (fixtures)
from tests.test_bill_of_lading import bill, detail, printed, slip
from tests.test_pallet_entry import add, code, confirm, key, look, make_order, on, order, remove  # noqa: F401
from tests.test_person_notices import notices_on, rows  # noqa: F401
from tests.test_ready_check import named
from tests.test_ready_from_pallets import UP as UP_130, set_cases
from tests.test_ready_short_approval import UP as UP_131, approve
from tests.test_reprint_papers import blockers, enforce, papers, prepare, print_both, record, states  # noqa: F401
from tests.test_ship_tickets import ship_body, shipping, storage  # noqa: F401
from tests.test_trusted_browsers import migrated, people  # noqa: F401
from tests.test_write_tickets import commit, headers  # noqa: F401

pytestmark = pytest.mark.db
ROOT = Path(__file__).resolve().parents[1]
SLIP, BILL = 'packing_slip', 'bill_of_lading'


@pytest.fixture
def all_on(db_cursor, enforce, notices_on):
    """125, 130, 131, 133, 134, notices (109) and the short-shipment rule (124): as in production."""
    db_cursor.execute(UP_131.read_text())
    db_cursor.execute((ROOT / 'migrations/124_ship_balances.sql').read_text())


def confirmations(cur, order):
    cur.execute('SELECT id, confirmed_at, differences FROM order_pallet_confirmations WHERE sales_order_id=%s ORDER BY id', (order['id'],))
    return cur.fetchall()


def ready(cur, order):
    cur.execute('''SELECT f.ready, f.ready_source FROM sales_orders so LEFT JOIN sales_order_flags f ON f.so_number=so.order_number
                   WHERE so.id=%s''', (order['id'],))
    row = cur.fetchone()
    return bool(row['ready']), row['ready_source']


def take_off(client, order, pallet=0):
    """A pallet is taken off: its line is removed."""
    entry = look(client, order)['pallets'][pallet]['lines'][0]['id']
    done = remove(client, order, entry, reason='TEST pallet stays behind')
    assert done.status_code == 201, done.text
    return done.json()


def count(cur, kind):
    return len(rows(cur, kind=kind))


@pytest.mark.parametrize('paper', ['both', 'slip only'])
def test_off_confirmed_on_and_off_again_asks_again_holds_ship_and_tells_once_more(client, db_cursor, all_on, order, shipping, key, paper):
    """The rehearsal's case, at the door: 3 cases on pallet 1 and 1 case on pallet 2, papers printed."""
    add(client, order, 3)
    assert add(client, order, 1, pallet_number=2).json()['ready_source'] == 'pallets'
    if paper == 'both':
        print_both(client, order)
    else:
        assert printed(slip(client, order, headers=named('Arturo')))          # pull request 474: the slip alone counts
    # Off the first time: not Ready, Luz is told once, the page asks, Ship waits.
    first_off = take_off(client, order, pallet=1)
    assert (first_off['status'], first_off['short_confirmed'], first_off['ready_source']) == ('short', None, None)
    assert count(db_cursor, 'order_not_ready') == 1
    held_first = blockers(prepare(client, order, shipping, key, 75))
    done = confirm(client, order, note='TEST one pallet stays')
    assert done.status_code == 201, done.text
    one = done.json()
    assert (one['ready_source'], one['short_at_door'], one['short_waiting']) == ('pallets_short', True, False)
    first_at = one['short_confirmed']['at']
    [first] = confirmations(db_cursor, order)
    assert sorted(n['recipient_name'] for n in rows(db_cursor, kind='order_short_at_door')) == ['Luz', 'Michael']
    # Put back: the pallets match again.
    back = add(client, order, 1, pallet_number=2).json()
    assert (back['status'], back['ready_source'], back['short_confirmed']) == ('matches', 'pallets', None)
    # Off the second time. The numbers and the pallet lines are exactly the confirmed ones ...
    again = take_off(client, order, pallet=1)
    stored = first['differences'] if not isinstance(first['differences'], str) else json.loads(first['differences'])
    assert again['version'] == pallet_entry._version(stored) == first_off['version']
    # ... but the first confirmation does not come back: the page asks again, exactly as for a load nobody confirmed.
    assert (again['status'], again['short_confirmed'], again['ready_source']) == ('short', None, None)
    assert (again['short_at_door'], again['short_waiting'], again['short_approval'], again['short_confirmation_id']) == (False, False, None, None)
    assert again['can_write'] is True and ready(db_cursor, order) == (False, None)
    shown = detail(client, order)
    assert (shown['short_waiting'], shown['short_at_door'], shown['short_approval']) == (False, False, None)
    assert again['order_status'] == first_off['order_status'] and shown['order_status'] == first_off['order_status']
    assert ready_from_pallets.wanted(db_cursor, order['id']) == (None, None)
    assert ready_from_pallets.missing(db_cursor, order['id'])[1] == {}
    assert not any('Going out short, confirmed by' in n for n in packing_list.build(db_cursor, order['id'])['notes'])
    assert ready_short.load_fact(db_cursor, order['id'], 'short', pallet_entry.compare(db_cursor, order['id'])[4])['covered'] is None
    # Luz is told "no longer Ready" once for this Ready that ended too (issue 387), and nobody is told "short" yet.
    assert count(db_cursor, 'order_not_ready') == 2 and count(db_cursor, 'order_short_at_door') == 2
    # Ship is held exactly as it was the first time, before anybody had confirmed.
    draft = prepare(client, order, shipping, key, 75)
    assert blockers(draft) == held_first and 'PAPERS_CHANGED' in held_first
    assert record(client, draft, key).status_code == 409
    # The office cannot answer a confirmation that no longer stands.
    assert code(approve(client, order, confirmation=first['id'])) == 'ORDER_NOT_READY_SHORT'
    # Arturo confirms again: a new record with its own time, and its notice goes out as the first one did.
    fresh = confirm(client, order, note='TEST the same pallet stays again')
    assert fresh.status_code == 201, fresh.text
    two = fresh.json()
    assert (two['ready_source'], two['short_at_door'], two['short_waiting']) == ('pallets_short', True, False)
    assert two['short_confirmed']['at'] > first_at and two['short_confirmed']['note'] == 'TEST the same pallet stays again'
    kept = confirmations(db_cursor, order)
    assert [k['id'] for k in kept][0] == first['id'] and len(kept) == 2       # the first stays on record, untouched
    told = rows(db_cursor, kind='order_short_at_door')
    assert sorted(n['recipient_name'] for n in told) == ['Luz', 'Luz', 'Michael', 'Michael']
    assert {n['source_key'] for n in told} == {f"order_short_at_door:{k['id']}" for k in kept}
    assert all('Note: TEST the same pallet stays again' in n['body'] for n in told[2:])
    assert told[2]['subject'] == told[0]['subject'] and told[2]['subject_es'] == told[0]['subject_es']   # the same words
    # Looked at again, the same click sent twice: still exactly one new notice for each person.
    look(client, order, 'Luz'); detail(client, order); client.get('/sales/orders', headers=named('Luz'))
    assert code(confirm(client, order)) == 'SHORT_ALREADY_CONFIRMED'
    assert count(db_cursor, 'order_short_at_door') == 4 and count(db_cursor, 'order_not_ready') == 2
    assert count(db_cursor, 'order_short_approved') == 0
    # Ship now waits only for the reprint, as after the first confirmation.
    draft = prepare(client, order, shipping, key, 75)
    assert blockers(draft) == ['PAPERS_CHANGED']
    assert printed(slip(client, order, headers=named('Arturo'))) and printed(bill(client, order))
    assert record(client, draft, key).status_code == 200


def test_the_office_step_off_on_off_needs_a_new_confirmation_and_a_new_choice(client, db_cursor, all_on, order):
    """Known short before any paper is printed: the office chose "ship as it is"; then a pallet came and went."""
    add(client, order, 3)
    one = confirm(client, order).json()
    assert (one['ready_source'], one['short_waiting']) == ('pallets_short', True)
    [first_ready] = rows(db_cursor, kind='order_ready')
    assert 'Nothing can be printed until you choose "Ship as it is"' in first_ready['body']
    assert approve(client, order).status_code == 201 and count(db_cursor, 'order_short_approved') == 1
    assert add(client, order, 1, pallet_number=2).json()['ready_source'] == 'pallets'
    again = take_off(client, order, pallet=1)
    assert (again['status'], again['short_confirmed'], again['short_approval'], again['ready_source']) == ('short', None, None, None)
    assert again['short_waiting'] is False and look(client, order, 'Luz')['can_approve_short'] is False
    assert code(approve(client, order, confirmation=one['short_confirmation_id'])) == 'ORDER_NOT_READY_SHORT'
    assert count(db_cursor, 'order_not_ready') == 1 and count(db_cursor, 'order_ready') == 1
    assert printed(slip(client, order, headers=named('Arturo')))              # short and not confirmed: nothing is locked, as before
    two = confirm(client, order).json()
    # Ready short again, waiting for the office again, and Luz gets the same Ready notice as the first time.
    assert (two['ready_source'], two['short_waiting'], two['short_approval']) == ('pallets_short', True, None)
    assert two['short_confirmation_id'] != one['short_confirmation_id']
    assert slip(client, order, headers=named('Arturo')).status_code == 409 and code(bill(client, order)) == 'PRINT_LOCKED'
    ready_told = rows(db_cursor, kind='order_ready')
    assert len(ready_told) == 2 and ready_told[1]['recipient_name'] == 'Luz'
    assert ready_told[1]['subject'] == first_ready['subject'] and ready_told[1]['subject_es'] == first_ready['subject_es']
    assert 'Nothing can be printed until you choose "Ship as it is"' in ready_told[1]['body']
    assert 'was already chosen for these pallets' not in ready_told[1]['body']
    assert approve(client, order, who='Michael').status_code == 201
    assert count(db_cursor, 'order_short_approved') == 2 and printed(slip(client, order, headers=named('Arturo')))
    db_cursor.execute('SELECT count(DISTINCT confirmation_id) AS n FROM order_short_approvals WHERE sales_order_id=%s', (order['id'],))
    assert db_cursor.fetchone()['n'] == 2                                      # the first choice stays on record


def test_with_no_change_to_the_pallets_the_confirmation_stands_and_nobody_is_told_twice(client, db_cursor, all_on, order, key):
    request = 'TEST-confirm-490-0001'
    saved = add(client, order, 3, request_id='TEST-entry-490-0001')
    assert saved.status_code == 201
    one = confirm(client, order, note='TEST agreed', request_id=request, version=saved.json()['version'])
    assert one.status_code == 201 and one.json()['replayed'] is False
    at, cid = one.json()['short_confirmed']['at'], one.json()['short_confirmation_id']
    told = {kind: count(db_cursor, kind) for kind in ('order_ready', 'order_not_ready', 'order_short_at_door', 'order_short_approved')}
    assert told['order_ready'] == 1
    # The same clicks delivered again, and every page read again: nothing new is entered, nothing changes.
    assert add(client, order, 3, request_id='TEST-entry-490-0001').json()['replayed'] is True
    assert confirm(client, order, note='TEST agreed', request_id=request, version=saved.json()['version']).json()['replayed'] is True
    for who in ('Arturo', 'Luz', 'Michael'):
        seen = look(client, order, who)
        assert (seen['short_confirmed']['at'], seen['short_confirmation_id'], seen['ready_source']) == (at, cid, 'pallets_short')
    detail(client, order); client.get('/sales/orders', headers=named('Luz'))
    assert code(confirm(client, order)) == 'SHORT_ALREADY_CONFIRMED'
    # An order edited away and back changes no pallet: the confirmation stands again, as it did before this
    # change (the decision is about the pallets).
    set_cases(client, order, key, 6)
    assert look(client, order)['short_confirmed'] is None and ready(db_cursor, order) == (False, None)
    set_cases(client, order, key, 4)
    seen = look(client, order)
    assert (seen['short_confirmed']['at'], seen['short_confirmation_id'], seen['ready_source']) == (at, cid, 'pallets_short')
    assert len(confirmations(db_cursor, order)) == 1
    assert count(db_cursor, 'order_short_at_door') == told['order_short_at_door'] and count(db_cursor, 'order_short_approved') == 0


def test_a_confirmation_already_on_record_stands_while_no_pallet_was_entered_after_it(client, db_cursor, all_on, order):
    """Confirmations stored before this change have the same shape. One whose pallets did not change still
    stands; one given before a pallet line was entered does not, even when the pallets now show the same lines."""
    add(client, order, 3)
    snapshot = pallet_entry.compare(db_cursor, order['id'])[4]
    db_cursor.execute("SELECT id FROM actors WHERE id=(SELECT entered_by_actor_id FROM order_pallet_entries WHERE sales_order_id=%s LIMIT 1)", (order['id'],))
    arturo = db_cursor.fetchone()['id']
    # Stored directly, as a row from before the release, a moment after the pallet line it covers.
    db_cursor.execute('''INSERT INTO order_pallet_confirmations(sales_order_id, confirmed_by_actor_id, note, differences, client_request_id)
                         VALUES (%s,%s,'TEST from before the release',%s::jsonb,'TEST-old-490-0001') RETURNING id''',
                      (order['id'], arturo, json.dumps(snapshot)))
    old = db_cursor.fetchone()['id']
    seen = look(client, order)
    assert seen['short_confirmed']['note'] == 'TEST from before the release'
    assert pallet_entry._confirmation(db_cursor, order['id'], 'short', snapshot)['id'] == old
    assert ready_from_pallets.wanted(db_cursor, order['id']) == ('pallets_short', 'Arturo')
    assert code(confirm(client, order)) == 'SHORT_ALREADY_CONFIRMED'
    # A pallet comes and goes after it: the same lines on the floor, and the stored confirmation no longer stands.
    add(client, order, 1, pallet_number=2)
    again = take_off(client, order, pallet=1)
    assert pallet_entry.compare(db_cursor, order['id'])[4] == snapshot
    assert again['short_confirmed'] is None and pallet_entry._confirmation(db_cursor, order['id'], 'short', snapshot) is None
    assert confirm(client, order).status_code == 201 and look(client, order)['short_confirmation_id'] > old


def test_a_pallet_line_taken_out_that_was_not_on_the_floor_changes_nothing(client, db_cursor, all_on, order):
    """Only what was on the floor after the confirmation counts. A second line entered and removed BEFORE the
    confirmation is history; it does not make the confirmation old."""
    add(client, order, 3)
    add(client, order, 2, pallet_number=2)                                    # a wrong count: over
    take_off(client, order, pallet=1)
    one = confirm(client, order).json()
    assert one['ready_source'] == 'pallets_short' and len(one['removed']) == 1
    assert look(client, order)['short_confirmation_id'] == one['short_confirmation_id']


def test_with_only_pallet_entry_on_the_page_asks_again_too(client, db_cursor, on, order):
    """Markers 130 and 131 absent: no Ready from the pallets, no office step, no notices. The rule is the same."""
    add(client, order, 3)
    one = confirm(client, order).json()
    assert one['short_confirmed'] and (one['ready_from_pallets'], one['ready_short_approval']) == (False, False)
    add(client, order, 1, pallet_number=2)
    again = take_off(client, order, pallet=1)
    assert (again['status'], again['short_confirmed']) == ('short', None)
    two = confirm(client, order)
    assert two.status_code == 201 and two.json()['short_confirmed']['at'] > one['short_confirmed']['at']
    assert len(confirmations(db_cursor, order)) == 2


def test_with_ready_from_the_pallets_but_no_office_step_ready_comes_off_and_on_again(client, db_cursor, on, notices_on, order):
    db_cursor.execute(UP_130.read_text())                                     # 125 and 130, not 131
    add(client, order, 3)
    assert confirm(client, order).json()['ready_source'] == 'pallets_short'
    add(client, order, 1, pallet_number=2)
    assert take_off(client, order, pallet=1)['ready_source'] is None and ready(db_cursor, order) == (False, None)
    assert count(db_cursor, 'order_not_ready') == 1
    assert confirm(client, order).json()['ready_source'] == 'pallets_short'
    told = rows(db_cursor, kind='order_ready')
    assert len(told) == 2 and told[0]['subject'] == told[1]['subject'] and told[0]['source_key'] != told[1]['source_key']


def test_one_function_decides_whether_a_confirmation_stands_and_every_reader_asks_it():
    # The table is read for "the confirmation now" in exactly one place.
    assert inspect.getsource(pallet_entry).count('FROM order_pallet_confirmations k') == 1
    assert '_pallets_changed_since(cur, order_id, last[' in inspect.getsource(pallet_entry._confirmation)
    assert '_confirmation(cur, order_id, status, snapshot)' in inspect.getsource(pallet_entry._confirmed)
    assert '_confirmation(cur, order_id, status, snapshot)' in inspect.getsource(pallet_entry.view)
    assert '_confirmed(cur, order_id, status, snapshot)' in inspect.getsource(pallet_entry.register_routes)
    # Ready, the "going out short" notice and the packing slip's note.
    assert 'pallet_entry._confirmed(cur, order_id, status, snapshot)' in inspect.getsource(ready_from_pallets.wanted)
    assert 'pallet_entry._confirmed(cur, order_id, status, snapshot)' in inspect.getsource(ready_from_pallets.missing)
    assert 'pallet_entry._confirmed(cur, order_id, status, snapshot)' in inspect.getsource(packing_list.build)
    # The office step, the print lock, the door rule's callers and their notices.
    assert 'pallet_entry._confirmation(cur, order_id, status, snapshot)' in inspect.getsource(ready_short._state)
    for asks in (ready_short.of_order, ready_short.print_rule, ready_short.ready_notice, ready_short.tell_door,
                 ready_short.load_fact, ready_short._recover, ready_short.register_routes):
        assert '_state(cur, ' in inspect.getsource(asks)
    assert 'pallet_entry._confirmation(cur, k[' in inspect.getsource(ready_short.recover_door_notices)
    # Nothing else decides on its own: these modules never read the table.
    for module in (ready_from_pallets, packing_list, bill_of_lading, order_notices):
        assert 'order_pallet_confirmations' not in inspect.getsource(module)


def test_an_order_left_ready_short_on_a_confirmation_that_came_back_before_the_release_is_asked_again(client, db_cursor, all_on, order, monkeypatch):
    """Before this change a pallet put back and taken off again brought the first confirmation back, and the order
    stayed "Ready, short" on it. Such an order, found at the release: the page asks again at once; the Ready mark
    is corrected by the next save of the order; the new confirmation waits for the office like any other."""
    rule = pallet_entry._pallets_changed_since
    monkeypatch.setattr(pallet_entry, '_pallets_changed_since', lambda cur, order_id, moment: False)    # as it was
    add(client, order, 3)
    one = confirm(client, order).json()
    add(client, order, 1, pallet_number=2)
    before = take_off(client, order, pallet=1)
    assert before['short_confirmation_id'] == one['short_confirmation_id'] and before['ready_source'] == 'pallets_short'
    monkeypatch.setattr(pallet_entry, '_pallets_changed_since', rule)         # the release
    seen = look(client, order)
    assert (seen['status'], seen['short_confirmed'], seen['short_confirmation_id'], seen['short_waiting']) == ('short', None, None, False)
    assert seen['can_write'] is True and code(approve(client, order, confirmation=one['short_confirmation_id'])) == 'ORDER_NOT_READY_SHORT'
    two = confirm(client, order).json()
    assert two['short_confirmation_id'] > one['short_confirmation_id']
    assert (two['ready_source'], two['short_waiting'], two['short_approval']) == ('pallets_short', True, None)
    assert look(client, order, 'Luz')['can_approve_short'] is True and code(bill(client, order)) == 'PRINT_LOCKED'
