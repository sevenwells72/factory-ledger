# Factory Ledger master tracker

The one list of everything left to finish. The 81 requirements come from the December 3 requirements review (`docs/audits/build-list.md`). Board cards point to rows here.

**Status on 2026-12-17, 6:45 PM New York time.** Checked line by line by Codex against the code on main and pull requests 351 to 361 (code and test review, no tests run), then updated by Claude with Michael's decisions and the release of December 17. This replaces Claude's quicker first pass, which counted several partly built rows as live.

## Totals

| Status | Count |
|---|---|
| LIVE | 38 |
| BUILT, WAITING | 6 |
| PARTLY BUILT | 21 |
| NOT STARTED | 9 |
| REPLACED | 7 |
| **All** | **81** |

Status words: LIVE = on the live system. BUILT, WAITING = finished, not yet released. PARTLY BUILT = some of it is live or built; the note says what is missing. NOT STARTED = nothing built. REPLACED = a later decision by Michael took its place.

No requirement is dropped or made optional without Michael's approval. "Deferred" is only ever a recommendation until he says yes.

## The 81 requirements

| No. | Requirement | Status | Lane | Proof, or what is missing | Depends on |
|---|---|---|---|---|---|
| B01 | Sign-in and permissions | REPLACED |  | CHANGE_LOG.md, Dec 15 A35 kept four names and recorded who approved. Dec 16 A53 includes Miriam. | B15 |
| B02 | Save and hold wrong-oats batches | LIVE |  | `lot_holds.py` saves the batch and emails Michael, including when no Yoshon remains. | B23 |
| B03 | Regular batches can use any oats | LIVE |  | `kosher_oats.py` prefers regular but allows both. | None |
| B04 | Allow regular oats off season | LIVE |  | `test_yashan_season.py` covers Sunshine off season. | B25 |
| B05 | Signed proof before shipping | LIVE |  | `ship_proof.py` requires a photo or a reason and blocks older routes. | B19 |
| B06 | Block use above staged pounds | REPLACED |  | Michael's decision of 2026-12-09: a Make that uses more than Factory Ledger shows still saves and opens a shortage. It is never blocked. | B26 |
| B07 | Pack without pounds per lot | LIVE |  | `pack_lot_list.py` divides case weight across listed lots. | None |
| B08 | One receipt per delivery | PARTLY BUILT | Small gaps | Live with release group 4: PR #354 `receive_delivery.py` shares paperwork and photo, but unmatched products are flagged separately. | #353, B21 |
| B09 | Accept a missing supplier lot | LIVE |  | `receipt.js` allows later entry without a chase. | None |
| B10 | Require a written count reason | LIVE |  | `exceptions_enforcement.py` requires five typed characters. | None |
| B11 | Set Ready from actual pallets | BUILT, WAITING | Pallets and shipping papers | Built on top of pull request 365 (`ready_from_pallets.py`, database change 130): Ready follows the pallets, a new hand tick is refused, old ticks stay. Needs review, staging proof and Michael's yes. | B27, B28 |
| B12 | Hide manual reservations | LIVE |  | `test_orders_list_ui.js` hides the card except for existing reservations. | None |
| B13 | Print ordered and shipped quantities | PARTLY BUILT | Pallets and shipping papers | Packing list from the pallet entry with ORDERED and SHIPPED columns is built (`packing_list.py`, on top of pull request 365), waiting for review and release. The matching bill of lading is missing (B29, needs Michael's decision on its layout). | B28, B29 |
| B14 | Close purchase requests on delivery | LIVE |  | `purchase_requests.py` shows Ordered and closes on first receipt. | B16, B17 |
| B15 | Editable staff and contacts | PARTLY BUILT | Small gaps | `person_notices.py` stores contacts, but names remain fixed and there is no configurable backup. | Backup and roles |
| B16 | Multi-product purchase orders | PARTLY BUILT | Small gaps | Live with release group 4: PR #353 `purchase_orders.py` adds buyer, method, units and lines. Finished oats lines lack Not confirmed. | Buyer and order fields |
| B17 | Match deliveries later | LIVE |  | `receive_matching.py` shows unmatched deliveries and supports later links and undo. | B16 |
| B18 | Email and personal inboxes | LIVE |  | `person_notices.py` handles unread notices and email. FACTORY_LEDGER_CHANGELOG.md row 375 records delivery. | B15 |
| B19 | Require a photo or written exception | REPLACED |  | CHANGE_LOG.md, Dec 15 migration 111 allows a missing receiving photo with a follow-up. Shipping stays strict. | Paperwork rules |
| B20 | Schedule all three reminders | LIVE |  | Live 2026-12-17 (release group 3). `notice_reminders.py` adds drafts to request and Ready reminders. | B18 |
| B21 | Several supplier codes per lot | LIVE |  | `supplier_codes.py` lists codes and adds missed ones. `receipt.js` accepts a later number. | None |
| B22 | Save both kinds of unfinished order | LIVE |  | Sales drafts live 2026-12-17 (release group 3), purchase drafts with release group 4. `order_drafts.py` saves sales drafts and `purchase_orders.py` saves purchase drafts. | B16, B27 |
| B23 | Hold and release batches | PARTLY BUILT | Small gaps | `lot_holds.py` blocks all customers and emails Michael at creation. No separate shipping-attempt alert found. | B24, B18, B01, B27 |
| B24 | Explicit Yoshon flags | NOT STARTED | Small gaps | Decided on card 02.5 (2026-12-03): marks on both customer and product. Ready to build. | None |
| B25 | Season dates and automatic marking | PARTLY BUILT | Small gaps | `yashan_season.py` sets dates. Orders and receipts still require an oats choice off season. | Owner dates |
| B26 | Ingredient staging record | NOT STARTED | Staging area | `formula_entry.py` has no staged balance, carryover or return to storage. | Arturo and owner lot choice |
| B27 | One order status system | BUILT, WAITING | Pallets and shipping papers | Built on top of B69 (`order_status.py`, no database change): every order reads one status on the list, the order page, the Office page and the Pallets page. A fully shipped order that is still open reads Shipped; stored records are untouched (Michael, 2026-12-17). Closing those stored records and the old filters behind demand and the Dashboard home are left. Needs review and Michael's yes. | Decision on 85 old orders (made) |
| B28 | Enter and compare pallets | BUILT, WAITING | Pallets and shipping papers | Pull request 365 (`pallet_entry.py`, database change 125): three Codex rounds, staging proof passed 2026-12-17. Needs Michael's yes for the release. | B27 |
| B29 | Print two bills of lading and log versions | BUILT, WAITING | Pallets and shipping papers | Built on top of B65 (`bill_of_lading.py`, database change 133): the CNS bill of lading in two copies with the content Michael decided on 2026-12-17, and a record of every printed bill and packing slip (version, who, when). Needs review, staging proof and Michael's yes. | B28, document fields |
| B30 | Enter actual counts | LIVE |  | `stock_counts.py` keeps expected, counted, difference, person and time. | None |
| B31 | Dictate purchase drafts | PARTLY BUILT | Order intake | DEFERRED by Michael on 2026-12-17 until the rest is live (not dropped). PR #353 `purchase_orders.py` accepts unclear text. ChatGPT and Claude dictation do not feed it. | B16, B22 |
| B32 | Finish purchase drafts | LIVE |  | Live with release group 4. `purchase_orders.py` lists drafts and lets the office review and finish them. | B22, B18 |
| B33 | Report shortages and notify buyers | REPLACED |  | CHANGE_LOG.md, Dec 15 migration 114 tells both Luz and Michael and uses weekday reminders instead of one assigned buyer. | B16, B18, B20 |
| B34 | Print a purchase order | LIVE |  | Live with release group 4. `test_purchase_orders.py` covers the printable purchase data. | B16 |
| B35 | Import QuickBooks purchases | NOT STARTED | Order intake | DEFERRED by Michael on 2026-12-17 until the rest is live (not dropped). `extraction.py` handles uploads. No QuickBooks connection found. | B16, owner and Intuit |
| B36 | Expected deliveries and low stock | PARTLY BUILT | Small gaps | Expected deliveries are live. Decided by Michael 2026-12-17: Arturo proposes a low-stock amount per item and Michael approves the list. WAITING ON ARTURO. | B16, accurate counts |
| B37 | Unmatched delivery photo for Luz | PARTLY BUILT | Small gaps | `receive_matching.py` alerts Luz with a list link. It allows missing photos and omits the photo from the notice. | B17, B18, B19 |
| B38 | Find deliveries by paperwork | LIVE |  | `receive-extras.js` searches bill, delivery and PO numbers. | B19 helps |
| B39 | Prepare coconut containers in advance | NOT STARTED | Staging area | `expected_receipt_tickets.py` has no supplier-lot manifest for Arturo to confirm. | B16, B17, B21 |
| B40 | Trace coconut use to supplier lots | PARTLY BUILT | Staging area | `supplier_codes.py` pools numbers. Exact use by batch and older-container priority are missing. | B26, B21, lot priority |
| B41 | Handle unlisted or excess bags | NOT STARTED | Staging area | Decided by Michael (2026-12-03 and 2026-12-17): bags not on the container list, or more bags than arrived, are saved with a warning; production continues; only Arturo gets the note, Luz is not notified. Needs B39 first. | B26, B18, B39, owner rule |
| B42 | Take oats type from the order | REPLACED |  | CHANGE_LOG.md, Dec 14 dock rule and Dec 15 migration 111 keep Arturo’s choice. A mismatch only alerts the office. | B16, B17, B25 |
| B43 | Use only staged Yoshon lots | PARTLY BUILT | Staging area | `kosher_oats.py` checks oat type and season but has no staged quantities. | B26, B25 |
| B44 | Save dictated sales orders as drafts | PARTLY BUILT | Order intake | DEFERRED by Michael on 2026-12-17 until the rest is live (not dropped). `fl_assistant.py` prepares a real order. PR #351 `order_drafts.py` has no dictation handoff. | B22 |
| B45 | Remind Luz then Michael | LIVE |  | Live 2026-12-17 (release group 3). `order_drafts.py` counts one and two full working days. | B22, B18, B20 |
| B46 | Take orders by email or phone | PARTLY BUILT | Order intake | DEFERRED by Michael on 2026-12-17 until the rest is live (not dropped). PR #351 `order_drafts.py` keeps a note and file. Forwarding, automatic reading and unclear-field flags are missing. | B22, inbound email |
| B47 | Send customer emails | PARTLY BUILT | Small gaps | PR #351 (live 2026-12-17) `order_confirmation.py` shows reviewed confirmations; sending is switched off until Michael decides. Pickup email is missing. | B18 |
| B48 | Warn about similar orders | LIVE |  | `test_similar_order_warning.py` covers matching products within three days. | None |
| B49 | Show short order names and PO | LIVE |  | `so-list.js` shows customer, wanted date, short number and PO. | None |
| B50 | Search and filter all orders | LIVE |  | `test_orders_list_search.py` and `so-list.js` cover shipped orders, filters and late rows. | None |
| B51 | Show Enough or Short | LIVE |  | `stock_check.py` recalculates availability in wanted-date order. | B27 |
| B52 | Show what to make | LIVE |  | `test_stock_check.py` covers partial shipments, ingredient gaps and next deliveries. | B16 |
| B53 | Print a pick sheet | LIVE |  | `test_pick_sheet.js` checks quantities, pallet blanks and no prices. | B49 |
| B54 | Pick by supplier lot | PARTLY BUILT | Pallets and shipping papers | `ship_tickets.py` offers internal lots. Supplier-code display and search are missing from picking. | B28 |
| B55 | Use oldest staged lots first | NOT STARTED | Staging area | `formula_entry.py` suggests book lots by availability, without staging order. | B26 |
| B56 | Confirm a detected substitute | PARTLY BUILT | Staging area | `oat_bran_substitution.py` handles a specific swap. No comparison with staged items or general confirmation. | B26 |
| B57 | Count staging weekly and backdate runs | NOT STARTED | Staging area | `stock_counts.py` counts individual lots. No staged list or past-day staging entry. | B26, B30 |
| B58 | Review count differences | LIVE |  | `stock_counts.py` links batches since the prior count and flags three misses in a row. | B30 |
| B59 | Email for differences over 10% | PARTLY BUILT | Small gaps | Decided by Michael 2026-12-17: also email him when a count correction is more than 10 percent of that lot's amount before the correction, but not when the difference is under 25 lb. The 500 lb email stays. Ready to build. | Owner defines baseline |
| B60 | Exempt late unplanned runs | REPLACED |  | Michael's decision of 2026-12-17: keep the late mark and notice on every late entry, including unplanned runs. | Owner exception rule |
| B61 | Use baking date for batch codes | LIVE |  | `baking_date.py` generates dated codes and warns about mismatches. | None |
| B62 | Pack bulk cases by baking date | LIVE |  | `test_baking_date.py` covers finding the batch and retaining its code. | B61 |
| B63 | Trace pouches by printed date | PARTLY BUILT | Packing | `pack_lot_list.py` links source lots. Packing-day grouping, best-by search and undated flag are missing. | B07, Arturo’s print details |
| B64 | Track crumb repack loss | PARTLY BUILT | Packing | `pack_lot_list.py` links deliveries to cases. Bag counts, loss and repack-date stamp are missing. | B07, Michael’s stamp decision |
| B65 | Approve Ready short before printing | BUILT, WAITING | Pallets and shipping papers | Built on top of B11 and B13 (`ready_short.py`, database change 131): the office chooses "Ship as it is" on the Pallets page, the packing slip is locked until then, Arturo is told to print. Needs review, staging proof and Michael's yes (new messages to staff). | B27, B28, B18 |
| B66 | Notify people about order changes | PARTLY BUILT | Pallets and shipping papers | `order_notices.py` covers Ready, changes, cancellations and reminders. Ready short and missed-date risks are missing. | B27, B18, B20 |
| B67 | Remove Ready cases from free stock | LIVE |  | `test_stock_check.py` reserves Ready quantities first using order amounts. | B11, B28 for actual counts |
| B68 | Open a linked order for the balance | LIVE |  | Live with release group 4. `ship_balances.py` splits a confirmed short first shipment and tells Luz. Older partial orders stay unchanged. | B27, B18, #358 |
| B69 | Prompt, log and enforce reprints | BUILT, WAITING | Pallets and shipping papers | Built on top of B29: each paper reads not printed, printed, or changed since printing; a Ready order prompts to print; with database change 134 (a switch only) a shipment waits until changed papers are printed again. Needs review, staging proof and Michael's yes. | B29, B27, B28 |
| B70 | Record which paper was signed | PARTLY BUILT | Pallets and shipping papers | Choice of paper type (bill of lading, pickup receipt, packing slip) and its number went live on 2026-12-17 (pull request 348). Re-check what is still missing. | B19, B18, B29 |
| B71 | Check Ready orders at day end | LIVE |  | `ready_check.py` records still there or shipped for Arturo. | B27 |
| B72 | Tell Luz what shipped | LIVE |  | `order_notices.py` sends actual shipped lines for invoicing. | B18, B35 later |
| B73 | Text notices | NOT STARTED | Order intake | DEFERRED by Michael on 2026-12-17 until the rest is live (not dropped). `person_notices.py` provides email and inbox only. | B15, B18, Michael chooses texts |
| B74 | Split a partial Yoshon shortage | NOT STARTED | Small gaps | Decided by Michael 2026-12-17: the shortage stays on the Yoshon oats unless Arturo confirms how much regular oats he really used; then the batch goes on hold and Michael is alerted. Ready to build. | B02 |
| B75 | Explain a regular oats suggestion | LIVE |  | `make-formula.js` says when no Yoshon is in stock. | B02 |
| B76 | Reject short release notes at Review | LIVE |  | `exceptions.js` rejects fewer than five characters and shows the error. | B02 |
| B77 | Show the release note | LIVE |  | `receipt.js` displays the typed note and who released the lot. | B02 |
| B78 | Use Yoshon spelling | LIVE |  | `test_yoshon_receiving.py` checks the wording shown to staff. | Owner spelling decision |
| B79 | Use past tense after saving | LIVE |  | `receipt.js` says Saved and ON HOLD after recording. | B02 |
| B80 | Put a lot back on hold | LIVE |  | `test_lot_rehold.py` covers an owner action with a new note and record. | B02 |
| B81 | Confirm Yoshon against the photo | REPLACED |  | Michael's decision of 2026-12-16 (board card A13): no second check of Arturo's Regular or Yoshon choice. | #253, B05 |

## Board cards still open

| Card | Waiting on |
|---|---|
| A31 | Arturo: recount of coconut lot 6086 and bulk Classic #9 |
| A36 | The correction of Classic #9 after that recount (inventory correction: Michael's yes) |
| A39 | Arturo: pallet tag answer and a test print |
| A56 | Arturo: five short answers |
| A50 | Luz: confirming she receives the emails |

## Lanes for what is left

- **Pallets and shipping papers** (10): B11, B13, B27, B28, B29, B54, B65, B66, B69, B70
- **Staging area** (8): B26, B39, B40, B41, B43, B55, B56, B57
- **Small gaps** (11): B08, B15, B16, B23, B24, B25, B36, B37, B47, B59, B74
- **Packing** (2): B63, B64
- **Order intake (deferred)** (5): B31, B35, B44, B46, B73

B28 (pallet entry) unlocks B11, B13, B54, B65, B69, and B29 after it. B26 (staging record) unlocks B40, B41, B43, B55, B56, B57. The two do not depend on each other. Small gaps can run beside both.

## How to update this file

The session that releases a group changes the rows it released to LIVE in the same pull request. Nobody else edits statuses. New ideas do not get rows here during completion mode; they go to `docs/process/PARKED-IDEAS.md`.

