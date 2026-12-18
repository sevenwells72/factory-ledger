# Joining duplicate suppliers

Use the owner's **Join suppliers** page only after checking that both records belong to the same supplier. Choose the record to keep first. Nothing is preselected. Compare the counts, spellings and product descriptions. If a purchase order or product description overlaps, resolve the reported conflict first. Enter why these records belong together and who is pressing. An assistant must paste the exact approval.

**Undo** starts from an active join on the same page. Check the preview and give a reason again. The original spelling becomes selectable. Deliveries, orders and links recorded after a join stay where they were recorded. Review later links separately before undoing. Do not move stock or rewrite old receipts.

## Review before release

Use migration 120 after 111 and 113, as the app database owner in a single transaction with a short lock timeout. It creates an empty journal and selects no suppliers. A posting to a retired supplier ID is refused. Existing transactions, lots, orders and aliases keep their IDs. Current matching, supplier lists and traces resolve them through the active joins. A duplicate cannot itself be a primary with active joins.

Test in isolation first. Verify an unmatched sample delivery and the same product ordered under the other spelling. Check the old receipt, lot names, selection list and order match before and after undo. Check new supplier references against the server registry. Stop if the two disagree.

For schema rollback use the owner page to undo all active joins before running the down file in one transaction. It removes the lookup and stale-selection guards, and retains the protected decision journal. Deploying old code while joins remain active would expose the duplicate choices again.
