"""Current amendment evidence in shipping traces and the practice recall."""
import pytest

import main
import lot_trace
import trial_recall
from tests.test_trace_batch_input_tree import client, item, post, receive

pytestmark = pytest.mark.db


def test_current_recipient_reaches_all_recall_readers_and_survives_restore(client, db_cursor):
    stock = item(db_cursor, 'Amended raw', 'ingredient', 'AMEND-RAW', 'received', supplier_lot='REF-RAW')
    receive(db_cursor, stock, 100, 'Supplier')
    tx, _ = post(db_cursor, 'ship', '2026-11-03 14:00', [(stock, -20)],
                 customer_name='Original', bol_reference='Old paper', order_reference='Original PO')
    db_cursor.execute("INSERT INTO customers(name) VALUES ('Original') RETURNING id")
    original = db_cursor.fetchone()['id']
    db_cursor.execute("INSERT INTO shipments(transaction_id, shipped_at, bol_reference,customer_id) VALUES (%s, now(), 'Old paper',%s)", (tx, original))

    def correct(kind='amend', **changes):
        main._append_transaction_correction(db_cursor, tx, kind, 'verified delivery slip', changes, 'test')

    def read():
        graph = lot_trace.forward(db_cursor, stock[1], main)
        [shipment] = graph['lots'][0]['shipments']
        [summary] = trial_recall.summarize_forward(db_cursor, graph)['shipments']
        [direct] = client.get('/trace/supplier-lot/REF-RAW').json()['matched_internal_lots'][0]['customer_shipments']
        return shipment, summary, direct

    correct(customer_name='Corrected', bol_reference='New paper', order_reference='Current PO',
            business_date='2026-11-02')
    correct(notes='Only the note changed')
    for i in range(2):
        shipment, summary, direct = read()
        [legacy] = client.get('/trace/ingredient/AMEND-RAW').json()['direct_shipments']
        [backward] = client.get('/trace/batch/AMEND-RAW').json()['direct_shipments']
        for row in (shipment, direct, legacy, backward):
            assert row['customer_name'] == 'Corrected'
            assert row['review_required'] and not row['recipient_unresolved']
            assert row['bol_reference'] == 'New paper'
            assert row['shipped_date'] == '2026-11-02'
            assert row['order_reference'] == 'Current PO'
        assert summary['customer'] == 'Corrected'
        assert summary['business_date'] == '2026-11-02'
        if not i:
            correct('void')
            assert not lot_trace.forward(db_cursor, stock[1], main)['lots'][0]['shipments']
            correct('restore')
    correct(business_date='unreadable')
    _, summary, _ = read()
    assert summary['business_date'] is None
    assert not trial_recall._unknown_customers([summary], {})[0]['blocks']
    correct(customer_name=None)
    shipment, summary, direct = read()
    assert not shipment['customer_name'] and not summary['customer'] and not direct['customer_name']
    assert shipment['review_required'] and direct['review_required']
    assert summary['business_date'] is None
    assert trial_recall._unknown_customers([summary], {})[0]['blocks']
    db_cursor.execute('SELECT customer_name,bol_reference FROM transactions WHERE id=%s', (tx,))
    assert tuple(db_cursor.fetchone().values()) == ('Original', 'Old paper')
