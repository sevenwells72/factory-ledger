"""One order status (order_status.py; card B27), LOCAL test database only."""
import json
from pathlib import Path

import pytest

import main
import order_notices
import order_status
from tests.test_actor_attribution import client, actors  # noqa: F401  (fixtures)
from tests.test_pallet_entry import add, code, confirm, key, look, on  # noqa: F401
from tests.test_person_notices import notices_on  # noqa: F401
from tests.test_ready_check import named, ship
from tests.test_ready_from_pallets import UP as UP_130, old_tick, order, tick  # noqa: F401
from tests.test_ready_short_approval import UP as UP_131, approve, short
from tests.test_ship_tickets import shipping, storage  # noqa: F401
from tests.test_trusted_browsers import migrated, people  # noqa: F401
from tests.test_write_tickets import commit, headers  # noqa: F401

ROOT = Path(__file__).resolve().parents[1]
OPEN = {'state': 'open', 'state_reason': None, 'fulfillment': 'unshipped', 'ready': False, 'ready_source': None,
        'short_waiting': False, 'short_approval': None}

# ── The rules, one by one (no database) ───────────────────────────────────────
RULES = [
    ('cancelled', {'state': 'cancelled', 'state_reason': 'duplicate'}, 'Cancelled', 'Cancelado'),
    ('shipped_short', {'state': 'closed', 'state_reason': 'short_closed'}, 'Shipped short (closed)', 'Enviado incompleto (cerrado)'),
    ('shipped_not_recorded', {'state': 'closed', 'state_reason': 'shipped_not_recorded'}, 'Shipped, not recorded', 'Enviado, no registrado'),
    ('shipped', {'state': 'closed', 'state_reason': 'shipped_recorded'}, 'Shipped', 'Enviado'),
    ('shipped', {'fulfillment': 'shipped'}, 'Shipped', 'Enviado'),
    ('ready_short_waiting', {'ready': True, 'ready_source': 'pallets_short', 'short_waiting': True},
     'Ready short: waiting for the office', 'Listo, incompleto: en espera de la oficina'),
    ('ready_short_approved', {'ready': True, 'ready_source': 'pallets_short', 'short_approval': {'by': 'Luz'}},
     'Ready short: ship as it is', 'Listo, incompleto: enviar como está'),
    ('ready_short', {'ready': True, 'ready_source': 'pallets_short'}, 'Ready short', 'Listo, incompleto'),
    ('ready', {'ready': True, 'ready_source': 'pallets'}, 'Ready', 'Listo'),
    ('ready', {'ready': True}, 'Ready', 'Listo'),                                       # a tick made by hand
    ('partly_shipped', {'fulfillment': 'partial'}, 'Partly shipped', 'Enviado en parte'),
    ('open', {}, 'Open', 'Abierto'),
    ('open', {'nothing_to_ship': True}, 'Open', 'Abierto'),                             # every line cancelled, nothing shipped
]


@pytest.mark.parametrize('expected,change,en,es', RULES)
def test_each_rule(expected, change, en, es):
    assert order_status.of({**OPEN, **change}) == {'code': expected, 'en': en, 'es': es}


def test_the_order_of_the_rules():
    everything = {'fulfillment': 'partial', 'ready': True, 'ready_source': 'pallets_short', 'short_waiting': True, 'short_approval': {'by': 'Luz'}}
    code_of = lambda **over: order_status.code_of({**OPEN, **everything, **over})
    assert order_status.CODES == ('cancelled', 'shipped_short', 'shipped_not_recorded', 'shipped', 'ready_short_waiting',
                                  'ready_short_approved', 'ready_short', 'ready', 'partly_shipped', 'open')
    # The stored state comes first: nothing about Ready or pounds changes a cancelled or closed order.
    assert code_of(state='cancelled', state_reason='other', fulfillment='shipped') == 'cancelled'
    assert code_of(state='closed', state_reason='short_closed', fulfillment='shipped') == 'shipped_short'
    assert code_of(state='closed', state_reason='shipped_not_recorded') == 'shipped_not_recorded'
    assert code_of(state='closed', state_reason='shipped_recorded', fulfillment='unshipped') == 'shipped'
    # Fully shipped comes before Ready: an open order with every line shipped reads Shipped, also with a Ready mark.
    assert code_of(fulfillment='shipped') == 'shipped'
    assert order_status.code_of({**OPEN, 'fulfillment': 'shipped', 'ready': True}) == 'shipped'
    # Waiting comes before approved, approved before plain Ready short, Ready short before Ready.
    assert code_of() == 'ready_short_waiting'
    assert code_of(short_waiting=False) == 'ready_short_approved'
    assert code_of(short_waiting=False, short_approval=None) == 'ready_short'
    assert code_of(ready_source='pallets') == 'ready' and code_of(ready_source=None) == 'ready'
    # Ready comes before partly shipped: the pounds shipped are a fact beside it.
    assert order_status.code_of({**OPEN, 'fulfillment': 'partial', 'ready': True}) == 'ready'
    assert code_of(ready=False) == 'partly_shipped'                       # a source without the mark is not Ready
    assert order_status.code_of({}) == 'open'                             # missing keys count as empty
    assert order_status.LIVE == set(order_status.CODES[4:])


def test_without_the_pallets_rules_only_six_statuses_can_occur():
    """Markers 125, 130 and 131 absent: `ready_source` is always empty and the short fields are off."""
    seen = set()
    for state, reasons in (('open', [None]), ('closed', ['shipped_recorded', 'shipped_not_recorded', 'short_closed']),
                           ('cancelled', ['customer_cancelled', 'cns_declined', 'duplicate', 'superseded', 'other'])):
        for reason in reasons:
            for fulfillment in ('unshipped', 'partial', 'shipped'):
                for ready in (False, True):
                    seen.add(order_status.code_of({**OPEN, 'state': state, 'state_reason': reason, 'fulfillment': fulfillment, 'ready': ready}))
    assert seen == {'cancelled', 'shipped_short', 'shipped_not_recorded', 'shipped', 'ready', 'partly_shipped', 'open'}


def test_words_inside_a_sentence():
    assert order_status.in_sentence('open') == ('open', 'abierto')
    assert order_status.in_sentence('cancelled', 'duplicate') == ('cancelled', 'cancelado')
    assert order_status.in_sentence('closed', 'shipped_recorded') == ('shipped', 'enviado')
    assert order_status.in_sentence('closed', 'short_closed') == ('shipped short (closed)', 'enviado incompleto (cerrado)')
    assert order_status.in_sentence('closed', 'shipped_not_recorded') == ('shipped, not recorded', 'enviado, no registrado')
    assert order_status.in_sentence('closed') == ('closed', 'cerrado')                # the reason is not at hand
    # The notice words for the older status and for lines use the same table where a word exists.
    for old, one in (('open', 'open'), ('ready', 'ready'), ('partial_ship', 'partly_shipped'), ('partial', 'partly_shipped'),
                     ('shipped', 'shipped'), ('cancelled', 'cancelled')):
        assert order_notices.status_words(old) == tuple(word.lower() for word in order_status.WORDS[one])
    assert order_notices.status_words('in_production') == ('in production', 'en producción')
    assert order_notices.status_words('cancelled', line=True) == ('cancelled', 'cancelada')


# ── On the answers ────────────────────────────────────────────────────────────
pytestmark_db = pytest.mark.db


def listed(client, order, query='state=open&limit=200'):
    answer = client.get('/sales/orders?' + query, headers=named('Luz'))
    assert answer.status_code == 200, answer.text
    return next(o for o in answer.json()['orders'] if o['order_id'] == order['id'])


def detail(client, order):
    answer = client.get(f"/sales/orders/{order['id']}", headers=named('Luz'))
    assert answer.status_code == 200, answer.text
    return answer.json()


def duplicate_panel(client, order, key):
    answer = client.get(f"/sales/orders/{order['id']}/duplicate-check", headers={'X-API-Key': key})
    assert answer.status_code == 200, answer.text
    return answer.json()


def everywhere(client, order, key, pallets=False):
    """The status as the orders list (also the calendar's data), the order page (also the Office page's data)
    and the duplicate panel carry it; with `pallets`, the Pallets page too."""
    found = [listed(client, order, 'limit=200')['order_status'], detail(client, order)['order_status'],
             duplicate_panel(client, order, key)['order']['order_status']]
    if pallets:
        found.append(look(client, order)['order_status'])
    assert all(one == found[0] for one in found), found
    return found[0]


def stored(cur, order):
    cur.execute('SELECT state, state_reason, status FROM sales_orders WHERE id=%s', (order['id'],))
    return cur.fetchone()


@pytest.mark.db
def test_markers_off_open_partly_shipped_then_shipped_and_nothing_stored_changes(client, db_cursor, people, order, shipping, key):
    db_cursor.execute("SELECT count(*) AS n FROM migration_markers WHERE name ~ '^(125|130|131)_'")
    assert db_cursor.fetchone()['n'] == 0
    assert everywhere(client, order, key) == {'code': 'open', 'en': 'Open', 'es': 'Abierto'}
    ship(client, order, shipping, key, 25)
    assert everywhere(client, order, key) == {'code': 'partly_shipped', 'en': 'Partly shipped', 'es': 'Enviado en parte'}
    assert tick(client, order, key).json()['ready'] is True                # the hand tick works as before
    assert everywhere(client, order, key)['code'] == 'ready'               # Ready, the pounds shipped stay a fact beside it
    assert listed(client, order)['shipped_effective_lb'] == 25 and detail(client, order)['fulfillment'] == 'partial'
    ship(client, order, shipping, key, 75)
    # Every line shipped in full, nobody closed it: Shipped on the list, the order page and the panel.
    assert everywhere(client, order, key) == {'code': 'shipped', 'en': 'Shipped', 'es': 'Enviado'}
    row = stored(db_cursor, order)
    # Stored as before. (The older status stays partial_ship here: the pallet charge, a service line, was not
    # on a shipment. The one status does not look at it.)
    assert (row['state'], row['state_reason'], row['status']) == ('open', None, 'partial_ship')
    assert detail(client, order)['state'] == 'open' and detail(client, order)['status'] == 'partial_ship'


@pytest.mark.db
def test_an_open_order_with_every_line_cancelled_reads_open(client, db_cursor, people, order, key):
    db_cursor.execute("UPDATE sales_order_lines SET line_status='cancelled' WHERE sales_order_id=%s", (order['id'],))
    one = detail(client, order)
    assert one['nothing_to_ship'] is True and one['fulfillment'] == 'unshipped'
    assert everywhere(client, order, key)['code'] == 'open'


@pytest.mark.db
@pytest.mark.parametrize('state,reason,expected', [
    ('closed', 'shipped_recorded', 'shipped'), ('closed', 'shipped_not_recorded', 'shipped_not_recorded'),
    ('closed', 'short_closed', 'shipped_short'), ('cancelled', 'duplicate', 'cancelled')])
def test_closed_and_cancelled_orders(client, db_cursor, people, order, key, shipping, state, reason, expected):
    db_cursor.execute("UPDATE sales_orders SET state=%s, state_reason=%s, state_changed_at=NOW() WHERE id=%s", (state, reason, order['id']))
    assert listed(client, order, f'state={state}&limit=200')['order_status'] == order_status.words(expected)
    assert everywhere(client, order, key) == order_status.words(expected)
    # A write that needs an open order says the same words.
    refused = client.post(f"/sales/orders/{order['id']}/ship/prepare", headers=headers(key),
                          json=__import__('tests.test_ship_tickets', fromlist=['ship_body']).ship_body(
                              shipping, lines=[{'line_id': order['line']['id'], 'quantity_lb': 25}]))
    assert refused.status_code == 409 and code(refused) == 'ORDER_NOT_OPEN'
    en, es = order_status.in_sentence(state, reason)
    assert refused.json()['detail']['message'] == f"Order {order['number']} is {en}. Ask the owner to check whether to reopen it before continuing."
    assert refused.json()['detail']['message_es'].startswith(f"El pedido {order['number']} está {es}. Esta acción requiere un pedido abierto.")
    assert refused.json()['detail']['state'] == state                      # the stored state is still in the answer
    # The duplicate panel's refusal says them too.
    assert f"is already {en}. Refresh the list" in json.dumps(duplicate_panel(client, order, key), ensure_ascii=False)


@pytest.mark.db
def test_with_the_pallets_rules_ready_and_the_three_ready_short_statuses(client, db_cursor, on, notices_on, order, shipping, key):
    db_cursor.execute(UP_130.read_text())
    assert everywhere(client, order, key, pallets=True)['code'] == 'open'
    short(client, order)                                                   # 3 of 4 cases, confirmed going out short
    assert everywhere(client, order, key, pallets=True) == {'code': 'ready_short', 'en': 'Ready short', 'es': 'Listo, incompleto'}
    db_cursor.execute(UP_131.read_text())
    assert everywhere(client, order, key, pallets=True) == {
        'code': 'ready_short_waiting', 'en': 'Ready short: waiting for the office', 'es': 'Listo, incompleto: en espera de la oficina'}
    assert approve(client, order).status_code == 201
    assert everywhere(client, order, key, pallets=True) == {
        'code': 'ready_short_approved', 'en': 'Ready short: ship as it is', 'es': 'Listo, incompleto: enviar como está'}
    add(client, order, 1, pallet_number=2)                                 # the fourth case: the pallets match
    assert everywhere(client, order, key, pallets=True)['code'] == 'ready'
    assert order_status.read(main, db_cursor, order['id'])['code'] == 'ready' and order_status.read(main, db_cursor, 0) is None


@pytest.mark.db
def test_an_old_hand_tick_keeps_reading_ready_and_a_fully_shipped_order_reads_shipped(client, db_cursor, on, order, shipping, key):
    db_cursor.execute(UP_130.read_text())
    old_tick(db_cursor, order)
    assert everywhere(client, order, key, pallets=True)['code'] == 'ready'
    ship(client, order, shipping, key, 100)
    assert everywhere(client, order, key, pallets=True)['code'] == 'shipped'
    assert stored(db_cursor, order)['state'] == 'open'


@pytest.mark.db
def test_a_search_sorts_a_fully_shipped_open_order_with_the_finished_ones(client, db_cursor, people, order, shipping, key):
    from tests.test_pallet_entry import make_order
    later = make_order(client, db_cursor, shipping, key)
    db_cursor.execute('SELECT customer_id FROM sales_orders WHERE id=%s', (order['id'],))
    db_cursor.execute('SELECT name FROM customers WHERE id=%s', (db_cursor.fetchone()['customer_id'],))
    name = db_cursor.fetchone()['name']
    ship(client, order, shipping, key, 100)                                # the first order is fully shipped, still open
    answer = client.get('/sales/orders', params={'search': name, 'limit': 200}, headers=named('Luz')).json()['orders']
    ids = [o['order_id'] for o in answer]
    assert ids.index(later['id']) < ids.index(order['id'])
    codes = [o['order_status']['code'] in order_status.LIVE for o in answer]
    assert codes == sorted(codes, reverse=True)                            # work left first, then the rest
    rest = [o['order_id'] for o in answer if o['order_status']['code'] not in order_status.LIVE]
    assert rest == sorted(rest, reverse=True)                              # the newest of the rest first
    # The cut to `limit` comes after the sort: with room for one, it is the order that still needs work,
    # not the earlier one that is fully shipped (the query alone would put that one first).
    for room in (1, 2):
        cut = client.get('/sales/orders', params={'search': name, 'limit': room}, headers=named('Luz')).json()
        assert [o['order_id'] for o in cut['orders']] == ids[:room] and cut['count'] == room
    assert ids[0] == later['id'] and answer[0]['order_status']['code'] in order_status.LIVE
    # With the search and the overdue filter together the same holds.
    db_cursor.execute("UPDATE sales_orders SET requested_ship_date = CURRENT_DATE - 30 WHERE id IN (%s, %s)", (order['id'], later['id']))
    late = client.get('/sales/orders', params={'search': name, 'limit': 1, 'overdue_only': 'true'}, headers=named('Luz')).json()['orders']
    assert [o['order_id'] for o in late] == [later['id']]


def test_no_page_keeps_status_words_of_its_own():
    """The pages print `order_status`. (The reasons for closing, the older status choices of the Office form
    and the status of a line are other things and keep their words.)"""
    own = ['Shipped short', 'Partly shipped', 'Ready short', 'Ready, short', 'Ready, going out short', 'Enviado en parte',
           'Enviado incompleto', 'Listo, incompleto', 'Listo, sale incompleto', 'Unshipped', 'State unavailable', 'Fulfillment unavailable']
    for page in ('so-list.js', 'dashboard.js', 'office.js', 'office-logic.js', 'pallets.js'):
        source = (ROOT / 'dashboard' / page).read_text()
        assert 'order_status' in source or 'SOList.statusWord' in source, page
        for word in own:                                       # as the start of a text the page would print
            assert "'" + word not in source and '`' + word not in source and '>' + word not in source, (page, word)
