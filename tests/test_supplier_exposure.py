"""Supplier searches must reach recipients of processed goods exactly once."""
import pytest

import main
from tests.test_trace_batch_input_tree import client, item, post, receive


@pytest.mark.db
def test_supplier_two_roots_one_delivery_direct_gap_and_void(client, db_cursor):
    a, b = [item(db_cursor, 'Raw '+code, 'ingredient', code, 'received', supplier_lot='SUP-TWO')
            for code in ('ROOT-A', 'ROOT-B')]
    bulk = item(db_cursor, 'Batch two', 'batch', 'MIX-TWO', 'production_output')
    case = item(db_cursor, 'Case two', 'finished', 'BOX-TWO', 'pack_output')
    for lot in (a, b):
        receive(db_cursor, lot, 100, 'Supplier')
    post(db_cursor, 'make', '2026-11-01 14:00', [(bulk,100),(a,-60),(b,-40)])
    post(db_cursor, 'pack', '2026-11-02 14:00', [(case,100),(bulk,-100)])
    direct, _ = post(db_cursor, 'ship', '2026-11-02 15:00', [(a,-1)], customer_name='Direct')
    ship, _ = post(db_cursor, 'ship', '2026-11-03 14:00', [(case,-100)], customer_name='Receiver')
    gap, _ = post(db_cursor, 'make', '2026-11-04 14:00', [(a,-2)])

    def search():
        response = client.get('/trace/supplier-lot/sup-two')
        assert response.status_code == 200
        return response.json()

    result = search()
    assert result['total_exposure_summary']['total_shipped_to_customers_lb'] == 1
    exposure = result['customer_exposure']
    assert [(r['transaction_id'], r['customer_name'], r['quantity_lb'], r['scope'])
            for r in exposure['shipments']] == [
                (direct, 'Direct', 1, 'direct'), (ship, 'Receiver', 100, 'potential downstream')]
    assert exposure['review_required']
    assert exposure['gaps'][0]['transaction_id'] == gap
    assert exposure['shipments'][1]['lot_code'] == 'BOX-TWO'
    assert 'forward_trace' not in str(result)
    main._append_transaction_correction(db_cursor, ship, 'void', 'duplicate', {}, 'test')
    assert [r['transaction_id'] for r in search()['customer_exposure']['shipments']] == [direct]


@pytest.mark.db
def test_supplier_direct_pooled_requires_review(client, db_cursor):
    a = item(db_cursor, 'Mixed raw', 'ingredient', 'RAW-POOLED', 'received', supplier_lot='P-01')
    receive(db_cursor, a, 100, 'Supplier')
    db_cursor.execute("UPDATE lots SET entry_source_notes='POOLED opening stock' WHERE id=%s", (a[1],))
    post(db_cursor, 'ship', '2026-11-02 15:00', [(a, -50)], customer_name='Pooled receiver')
    result = client.get('/trace/supplier-lot/P-01').json()
    exposure = result['customer_exposure']
    assert exposure['review_required'] and exposure['pooled_lot_ids'] == [a[1]]
    [ship] = exposure['shipments']
    assert ship['pooled'] and ship['quantity_lb'] == 50
