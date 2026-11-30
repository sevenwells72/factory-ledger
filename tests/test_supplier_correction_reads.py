"""Read append-only company corrections without running the merge migration."""
import pytest
from psycopg2.extras import Json
import lot_confirmation
import lot_trace
from lot_trace_backward import BackwardTrace
import main
from tests.test_production_trace import product


@pytest.mark.db
def test_receipt_readers_honor_current_supplier_and_preserve_originals(db_cursor):
    db_cursor.execute("INSERT INTO suppliers(name) VALUES ('Original correction supplier') RETURNING id")
    original_supplier = db_cursor.fetchone()['id']
    db_cursor.execute("INSERT INTO suppliers(name) VALUES ('Canonical correction supplier') RETURNING id")
    canonical_supplier = db_cursor.fetchone()['id']
    ingredient = product(db_cursor, 'Supplier correction ingredient', 'ingredient')
    # Test fixture original: INSERT new records only, even in the local ledger.
    db_cursor.execute("INSERT INTO transactions(type,supplier_id,shipper_name,bol_reference) VALUES ('receive',%s,'Original correction supplier','ORIGINAL-BOL') RETURNING id",
                      (original_supplier,))
    tid = db_cursor.fetchone()['id']
    db_cursor.execute('INSERT INTO transaction_lines(transaction_id,product_id,lot_id,quantity_lb) VALUES (%s,%s,%s,10)',
                      (tid, *ingredient))
    db_cursor.execute('SELECT effective_record FROM ledger_current_transactions WHERE id=%s', (tid,))
    previous = db_cursor.fetchone()['effective_record']
    replacement = previous | {'supplier_id': canonical_supplier, 'shipper_name': 'Canonical correction supplier'}
    db_cursor.execute("""INSERT INTO ledger_corrections(target_table,target_id,event_type,previous_values,replacement_values,reason,operator_id)
                          VALUES ('transactions',%s,'amend',%s,%s,'Test company correction','Named test reviewer')""",
                      (tid, Json(previous), Json(replacement)))
    assert main._trace_lot_receipts(db_cursor, ingredient[1])[0]['supplier_name'] == 'Canonical correction supplier'
    assert BackwardTrace(main)._trace_lot_receipts(db_cursor, ingredient[1])[0]['supplier_name'] == 'Canonical correction supplier'
    graph = lot_trace.forward(db_cursor, ingredient[1], main)
    receipts = next(l for l in graph['lots'] if l['lot_id'] == ingredient[1])['receipts']
    assert next(r for r in receipts if r['transaction_id'] == tid)['supplier_name'] == 'Canonical correction supplier'
    response = {'transaction_id': tid}
    lot_confirmation.supplier_receipt(db_cursor, response)
    assert response['supplier_id'] == canonical_supplier
    evidence = [{'id': tid}]
    lot_confirmation.receipt_evidence(db_cursor, evidence, [])
    assert evidence[0]['supplier_id'] == canonical_supplier
    db_cursor.execute('SELECT supplier_id,shipper_name,bol_reference FROM transactions WHERE id=%s', (tid,))
    assert dict(db_cursor.fetchone()) == {'supplier_id': original_supplier, 'shipper_name': 'Original correction supplier', 'bol_reference': 'ORIGINAL-BOL'}
