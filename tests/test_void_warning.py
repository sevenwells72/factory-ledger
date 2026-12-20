"""Void screen warning (issues 463 and 465): what would go below zero and who still uses the stock.

Michael, 2026-12-18: warn, never refuse, undo nothing automatically, leave the calculation alone.
"""
import pytest
import main
import void_warning
from tests.test_write_tickets import client, actors, payload, prepare, commit, headers

pytestmark = pytest.mark.db


def received(client, payload, actors):
    key = actors['owner']['key']
    saved = commit(client, prepare(client, payload, key), key).json()
    return saved, key


def lot_of(cur, transaction_id):
    cur.execute('SELECT lot_id, product_id FROM transaction_lines WHERE transaction_id=%s', (transaction_id,))
    return cur.fetchone()


def use(cur, kind, lot, pounds, number=None):
    """A later entry that takes pounds out of the lot (posted straight into the ledger)."""
    cur.execute("""INSERT INTO transactions(type,timestamp,occurred_at,business_date,receipt_number)
                   VALUES (%s,now(),now(),%s,%s) RETURNING id""", (kind, main.get_plant_now().date(), number))
    tid = cur.fetchone()['id']
    cur.execute('INSERT INTO transaction_lines(transaction_id,product_id,lot_id,quantity_lb) VALUES (%s,%s,%s,%s)',
                (tid, lot['product_id'], lot['lot_id'], -pounds))
    return tid


def draft(client, transaction_id, key):
    answer = client.post(f'/void/{transaction_id}/prepare', headers=headers(key),
                         json={'reason': 'data_entry_error', 'client_source': 'dashboard'})
    assert answer.status_code == 200, answer.text
    return answer.json()


def warning(prepared):
    return next((w for w in prepared['warnings'] if w['code'] == void_warning.CODE), None)


def test_no_warning_when_nothing_uses_the_stock(client, db_cursor, payload, actors):
    saved, key = received(client, payload, actors)
    prepared = draft(client, saved['transaction_id'], key)
    assert warning(prepared) is None
    assert prepared['can_commit'] is True


def test_no_warning_when_enough_stock_stays(client, db_cursor, payload, actors):
    saved, key = received(client, payload, actors)               # 50 lb
    lot = lot_of(db_cursor, saved['transaction_id'])
    db_cursor.execute("""INSERT INTO transactions(type,timestamp,occurred_at,business_date)
                         VALUES ('adjust',now(),now(),%s) RETURNING id""", (main.get_plant_now().date(),))
    db_cursor.execute('INSERT INTO transaction_lines(transaction_id,product_id,lot_id,quantity_lb) VALUES (%s,%s,%s,60)',
                      (db_cursor.fetchone()['id'], lot['product_id'], lot['lot_id']))
    use(db_cursor, 'pack', lot, 30)                              # 110 - 30 = 80; without the receive 30
    assert warning(draft(client, saved['transaction_id'], key)) is None


def test_warning_names_pounds_and_entries_in_void_order(client, db_cursor, payload, actors):
    saved, key = received(client, payload, actors)               # 50 lb
    lot = lot_of(db_cursor, saved['transaction_id'])
    pack = use(db_cursor, 'pack', lot, 30, 'PK-990101-001')
    ship = use(db_cursor, 'ship', lot, 15, 'SHP-990101-001')
    count = use(db_cursor, 'adjust', lot, 1)                     # an old entry with no receipt number
    prepared = draft(client, saved['transaction_id'], key)
    found = warning(prepared)
    assert found and found['requires_ack'] is False
    assert [(l['lot_id'], l['after_lb']) for l in found['lots']] == [(lot['lot_id'], -46.0)]
    assert [(e['transaction_id'], e['type'], e['used_lb']) for e in found['entries']] == [
        (ship, 'ship', 15.0), (pack, 'pack', 30.0), (count, 'adjust', 1.0)]
    assert found['more_entries'] == 0
    for text in (found['message'], found['message_es']):
        assert '-46 lb' in text and 'PK-990101-001 (30 lb)' in text and 'SHP-990101-001 (15 lb)' in text
        assert f'#{count} (1 lb)' in text
    assert 'Ship first, then Pack, then Make' in found['message']
    assert 'primero Enviar, luego Empacar, luego Producir' in found['message_es']
    assert 'You can still record this void' in found['message']


def test_the_void_is_never_refused_and_changes_nothing_else(client, db_cursor, payload, actors):
    saved, key = received(client, payload, actors)
    lot = lot_of(db_cursor, saved['transaction_id'])
    pack = use(db_cursor, 'pack', lot, 30, 'PK-990101-002')
    prepared = draft(client, saved['transaction_id'], key)
    assert warning(prepared) and prepared['can_commit'] is True and prepared['blockers'] == []
    result = commit(client, prepared, key)                       # no warning ticked
    assert result.status_code == 200, result.text
    assert result.json()['receipt_number'].startswith('VD-')
    assert main.lot_on_hand(db_cursor, lot['lot_id']) == -30.0   # the calculation is as before
    db_cursor.execute('SELECT effective_status FROM ledger_current_transactions WHERE id=%s', (pack,))
    assert db_cursor.fetchone()['effective_status'] == 'posted'   # nothing else was undone


def test_voided_users_do_not_count(client, db_cursor, payload, actors):
    saved, key = received(client, payload, actors)
    lot = lot_of(db_cursor, saved['transaction_id'])
    pack = use(db_cursor, 'pack', lot, 30)
    gone = client.post(f'/void/{pack}', headers=headers(key), json={'reason': 'test'})
    assert gone.status_code == 200, gone.text
    assert warning(draft(client, saved['transaction_id'], key)) is None


def test_voiding_the_user_itself_does_not_warn(client, db_cursor, payload, actors):
    saved, key = received(client, payload, actors)
    lot = lot_of(db_cursor, saved['transaction_id'])
    pack = use(db_cursor, 'pack', lot, 30)
    assert warning(draft(client, pack, key)) is None              # it gives stock back


def test_a_long_list_is_cut_and_counted(client, db_cursor, payload, actors):
    saved, key = received(client, payload, actors)
    lot = lot_of(db_cursor, saved['transaction_id'])
    for _ in range(void_warning.LISTED + 3):
        use(db_cursor, 'ship', lot, 1)
    found = warning(draft(client, saved['transaction_id'], key))
    assert len(found['entries']) == void_warning.LISTED and found['more_entries'] == 3
    assert 'and 3 more' in found['message'] and 'y 3 más' in found['message_es']


def test_a_failed_check_never_stops_the_draft(client, db_cursor, payload, actors, monkeypatch):
    saved, key = received(client, payload, actors)
    lot = lot_of(db_cursor, saved['transaction_id'])
    use(db_cursor, 'pack', lot, 30)
    def broken(api, cur, transaction_id):
        cur.execute('SELECT 1/0')
    monkeypatch.setattr(void_warning, '_find', broken)
    prepared = draft(client, saved['transaction_id'], key)
    assert warning(prepared) is None and prepared['can_commit'] is True
    assert commit(client, prepared, key).status_code == 200
