"""Committed local race: an office edit of the matched order during a receive commit (111).

Codex review of 4a98829 (P2): the commit-time PO check ran before the order was locked, so
an office change landing in between could link the delivery to a PO it no longer has, and a
close in between refused the delivery instead of saving it unmatched."""
from concurrent.futures import ThreadPoolExecutor
from uuid import uuid4

import psycopg2
from psycopg2.extras import RealDictCursor
import pytest

import receive_matching
from tests.test_lot_holds_concurrency import wait_for_lock
from tests.test_write_tickets import isolated_database  # noqa: F401

pytestmark = pytest.mark.db


@pytest.mark.parametrize('edit', ['po_changed', 'closed', 'untouched'])
def test_po_recheck_waits_for_an_office_edit_of_the_order(isolated_database, edit):
    with psycopg2.connect(isolated_database) as seed, seed.cursor(cursor_factory=RealDictCursor) as cur:
        tag = 'PORACE-' + uuid4().hex[:10].upper()
        cur.execute("INSERT INTO suppliers(name) VALUES (%s) RETURNING id", (tag,))
        supplier = cur.fetchone()['id']
        cur.execute("INSERT INTO products(name,type,uom) VALUES (%s,'ingredient','lb') RETURNING id", (tag + ' oats',))
        product = cur.fetchone()['id']
        cur.execute("""INSERT INTO expected_receipts(product_id,supplier_id,expected_qty,reference_number,status)
                       VALUES (%s,%s,100,'PO-55','open') RETURNING id""", (product, supplier))
        order = cur.fetchone()['id']
    office, dock = psycopg2.connect(isolated_database), psycopg2.connect(isolated_database)
    try:
        with office.cursor() as cur:          # the office edit is in progress, not yet committed
            if edit == 'po_changed':
                cur.execute("UPDATE expected_receipts SET reference_number='PO-56' WHERE id=%s", (order,))
            elif edit == 'closed':
                cur.execute("UPDATE expected_receipts SET status='closed' WHERE id=%s", (order,))
            else:
                cur.execute("UPDATE expected_receipts SET notes='called the mill' WHERE id=%s", (order,))
        with ThreadPoolExecutor(max_workers=1) as pool:
            def commit_receive():
                with dock.cursor(cursor_factory=RealDictCursor) as cur:
                    return receive_matching.recheck_po_match(cur, {'po_number': 'po 55'}, order, supplier, product)
            future = pool.submit(commit_receive)
            with psycopg2.connect(isolated_database) as watcher, watcher.cursor(cursor_factory=RealDictCursor) as cur:
                wait_for_lock(cur, dock.get_backend_pid())       # the receive waits for the office edit
            office.commit()
            result = future.result(timeout=10)
        assert result == (order if edit == 'untouched' else None)
        # The receive still holds the order: an office edit now waits until the posting ends.
        with dock.cursor() as cur:
            cur.execute("SELECT locktype FROM pg_locks WHERE pid=pg_backend_pid() AND locktype='transactionid'")
            assert cur.fetchone()
        dock.rollback()
    finally:
        office.close()
        dock.close()
