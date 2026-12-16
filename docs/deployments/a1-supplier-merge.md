# A1 supplier merge — review only

Migration `115_merge_a1_bakery_suppliers.sql` has **not been applied anywhere**,
including the local test database. This PR does not authorize a future apply.
The SQL and PL/pgSQL were parsed without execution; runtime rehearsal remains
required before any approved production step.

Michael approved the company identity: A1 Bakery and A1 Bakery Supply are
A-1 Bakery Supply Inc. The migration retains the A1 Bakery Supply record (or an
already renamed canonical record), renames it, and deactivates A1 Bakery.
It refuses missing/ambiguous supplier identities, conflicting lookup mappings,
unreviewed supplier foreign keys, or an absent active named owner actor.

Lots, lot supplier-code links, expected receipts and lookup mappings point to
the retained record. Lot codes, supplier lot strings, quantities and short codes
are preserved. Suppliers without a recorded link are never inferred from a lot
prefix or a free-text historical assumption. Original transactions and lines,
committed tickets and trace evidence remain unchanged. Receive transactions
linked to either record get append-only company-identity corrections containing
the complete current record, preserving earlier amendments and void status.
Receipt readers use the current corrected supplier ID.

Every changed metadata row, including redundant aliases removed during the
merge, has a before image in private, append-only `supplier_merge_audit` with
actor, reason and reference `SUPPLIER-MERGE-A1-20261130`. That reference is a
company correction record, not physical verification of a supplier lot.
The lot identity trigger is disabled only around the audited same-company lot
repoint under a writer-blocking lock, then re-enabled in the same transaction.
Original ledger/evidence triggers are never disabled. A failed operation rolls
back the entire file. The migration marker makes a repeat a no-op.

Future release work, after separate approval: verify a backup, inspect actual
supplier IDs and affected row counts read-only, rehearse on staging, and supply
`factory_ledger.supplier_merge_actor_id` for the approving owner. The file owns
its transaction, so do not wrap it in another transaction. Verify the canonical
links, inactive duplicate, audit and correction counts, unchanged codes and
posted quantities, unchanged originals and enabled identity guard afterward.
Rollback after application must be an independently approved, audited company
correction using the before images; never delete correction or audit history.

## Blocked since database change 111 (found December 15, 2026)

Main's table `receive_matches` now points at `suppliers`. This change refuses to run when an unreviewed table does that, so on any database with 111 it stops and changes nothing. Before it can be applied someone must decide and build how deliveries matched to the retired supplier are handled; only allowing the table would leave them pointing at the retired supplier, and their later order links would not be found.
