"""The "ready for pickup" email on an order whose Ready comes from the pallets (125, 130, 131).

LOCAL test database only; the mail transport is replaced (`box`). While an order is "Ready short:
waiting for the office" the email is refused; for the other Ready short cases it lists what is on
the pallets, never the full ordered quantity. Without the Pallets changes: tests/test_pickup_email.py.
"""
import pytest

from tests.test_actor_attribution import actors, client  # noqa: F401
from tests.test_order_drafts import OFFICE, box, get, write  # noqa: F401
from tests.test_pallet_entry import add, confirm, key, look, make_order, on  # noqa: F401
from tests.test_person_notices import notices_on  # noqa: F401
from tests.test_pickup_email import PART, SWITCH, TO, product_lines, refused, rows
from tests.test_ready_from_pallets import order  # noqa: F401
from tests.test_ready_short_approval import all_on, approve, ready, short  # noqa: F401
from tests.test_reprint_papers import enforce, papers, print_both  # noqa: F401
from tests.test_short_at_door import office, take_one_out  # noqa: F401
from tests.test_ship_tickets import shipping, storage  # noqa: F401
from tests.test_trusted_browsers import migrated, people  # noqa: F401
from tests.test_write_tickets_part2 import items  # noqa: F401

pytestmark = pytest.mark.db
WAITING = 'This order goes out short and the office has not chosen yet. The pickup email can be written after that.'


def path(order):
    return '/order-pickup-emails/' + str(order['id'])


def status(client, order):
    return look(client, order)['order_status']['code']


def test_waiting_for_the_office_is_refused_and_ship_as_it_is_lists_the_pallets(client, db_cursor, all_on, order, box, monkeypatch):
    monkeypatch.setenv(SWITCH, '1')
    short(client, order)                                      # 3 of the 4 cases, confirmed short
    assert status(client, order) == 'ready_short_waiting'
    view = get(client, path(order))
    assert view['blocked'] == 'short_waiting' and not view['ready'] and not view['text'] and not view['subject']
    assert view['blocked_message'] == WAITING and 'la oficina aún no ha elegido' in view['blocked_message_es']
    detail = refused(client, path(order) + '/send', dict(preview=view['preview'], address=TO), 'MAIL_NOT_READY')
    assert detail['message'] == WAITING
    assert not box and not rows(db_cursor)
    # The confirmation email is not touched by the pallets: the order as written.
    db_cursor.execute("UPDATE sales_orders SET requested_ship_date='2027-05-14' WHERE id=%s", (order['id'],))
    assert ' — 4 cases' in get(client, '/order-confirmations/' + str(order['id']))['text']
    assert approve(client, order).status_code == 201
    assert status(client, order) == 'ready_short_approved'
    after = get(client, path(order))
    assert after['ready'] and after['blocked'] is None and after['preview'] != view['preview']
    lines = product_lines(after)
    assert len(lines) == 1 and 'Granola' in lines[0] and lines[0].endswith(' — 3 cases')
    assert '4 cases' not in after['text'] and PART not in after['text'] and 'Pallet Charge' not in after['text']
    refused(client, path(order) + '/send', dict(preview=view['preview'], address=TO), 'MAIL_CHANGED')
    write(client, path(order) + '/send', dict(preview=after['preview'], address=TO))
    assert len(box) == 1 and box[0][0]['text'] == after['text']


def test_ready_short_with_the_office_rule_off_lists_the_pallets(client, db_cursor, ready, order):
    short(client, order)                                      # 125 and 130 only: nobody has to choose
    assert status(client, order) == 'ready_short'
    view = get(client, path(order))
    assert view['ready'] and product_lines(view)[0].endswith(' — 3 cases') and '4 cases' not in view['text']


def test_a_product_by_the_pound_and_a_product_not_on_a_pallet(client, db_cursor, ready, shipping, key):
    made = make_order(client, db_cursor, shipping, key, bulk_lb=100)     # 4 cases of Granola and 100 lb of coconut
    assert add(client, made, 60, product_id=made['bulk']).status_code == 201
    assert confirm(client, made).status_code == 201                      # no Granola on a pallet at all
    assert status(client, made) == 'ready_short'
    lines = product_lines(get(client, path(made)))
    assert len(lines) == 1 and 'coconut' in lines[0] and lines[0].endswith(' — 60 lb')


def test_the_door_case_lists_the_pallets(client, db_cursor, office, order):
    assert add(client, order, 4).json()['ready_source'] == 'pallets'
    whole = get(client, path(order))
    assert product_lines(whole)[0].endswith(' — 4 cases')    # Ready with pallets that match: as ordered
    print_both(client, order)
    take_one_out(client, order)
    assert confirm(client, order, note='One pallet stays').status_code == 201
    assert status(client, order) == 'ready_short' and look(client, order)['short_at_door'] is True
    view = get(client, path(order))
    assert view['ready'] and view['blocked'] is None and view['preview'] != whole['preview']
    assert product_lines(view) == [product_lines(whole)[0].replace('4 cases', '3 cases')]


def test_a_tick_by_hand_or_matching_pallets_is_as_before(client, db_cursor, on, order):
    # 125 alone: Ready is still the tick made by hand; the pallets do not change the email.
    db_cursor.execute('INSERT INTO sales_order_flags(so_number,ready,ready_at) VALUES (%s,true,now())', (order['number'],))
    assert add(client, order, 3).status_code == 201
    view = get(client, path(order))
    assert view['ready'] and product_lines(view)[0].endswith(' — 4 cases')


def test_cases_come_from_the_weight_saved_with_each_pallet_entry_like_the_bill(client, db_cursor, office, order):
    """The review's example: two 25 lb cases are entered against the 100 lb order, the catalog's case weight
    then becomes 50 lb, the short load is confirmed and approved. The bill lists two cases, 50 lb; so does the
    email (it used to say one case, from today's catalog weight)."""
    import order_confirmation
    from tests.test_bill_of_lading import bill, text
    assert add(client, order, 2).status_code == 201                      # two cases, saved as 25 lb each
    db_cursor.execute('UPDATE products SET case_size_lb=50 WHERE id=%s', (order['food'],))
    assert confirm(client, order).status_code == 201
    assert approve(client, order).status_code == 201
    assert status(client, order) == 'ready_short_approved'
    printed_bill = text(bill(client, order))
    assert '2 cases' in printed_bill and '50 lb' in printed_bill
    lines = product_lines(get(client, path(order)))
    assert len(lines) == 1 and lines[0].endswith(' — 2 cases'), lines
    [counted] = order_confirmation.pickup_pallets(db_cursor, order['id'])
    assert (counted['ordered_quantity'], counted['ordered_unit'], float(counted['quantity_lb'])) == (2, 'cases', 50)
    # Entries of one product with different saved case weights: pounds, never a case count that mixes them.
    db_cursor.execute('UPDATE sales_order_lines SET quantity_lb=200 WHERE id=%s', (order['line']['id'],))
    assert add(client, order, 1, pallet_number=2).status_code == 201     # one more case, saved at today's 50 lb
    [mixed] = order_confirmation.pickup_pallets(db_cursor, order['id'])
    assert (mixed['ordered_quantity'], mixed['ordered_unit'], float(mixed['quantity_lb'])) == (None, 'lb', 100)
    assert order_confirmation.products([mixed])[0].endswith(' — 100 lb')
    # The email counts with the papers' own function, not with a calculation of its own.
    import inspect
    assert 'bill_of_lading.load(current)' in inspect.getsource(order_confirmation.pickup_pallets)
    assert 'lines, products = load(current)' in inspect.getsource(__import__('bill_of_lading').contents)
