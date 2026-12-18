# Factory Ledger master tracker

The one list of everything left to finish. The 81 requirements come from the December 3 requirements review (`docs/audits/build-list.md`). Board cards point to rows here.

**Checked December 17, 2026, New York time.** Compared all 81 items with main at `4ca3b431`, the open changes through #421 and Michael’s December 17 decisions. The release record in `FACTORY_LEDGER_CHANGELOG.md` confirms groups 1–4 in #352, #361, #351 and #377 (rows 418, 421, 422 and 423). No release is inferred from a passing test or a merge alone.

The pull request column names the implementation or the closest related work. For partial rows, the note identifies what remains. BUILT, WAITING means the code exists and may still need review, fixes, rehearsal or release approval. Where an original decision says “Ready to build” or names a dependency, see the progress notes below the table.

## Totals

| Status | Count |
|---|---|
| LIVE | 38 |
| BUILT, WAITING | 25 |
| PARTLY BUILT | 9 |
| NOT STARTED | 2 |
| REPLACED | 7 |
| **All** | **81** |

Status words: LIVE = on the live system. BUILT, WAITING = finished, not yet released. PARTLY BUILT = some of it is live or built; the note says what is missing. NOT STARTED = nothing built. REPLACED = a later decision by Michael took its place.

No requirement is dropped or made optional without Michael's approval. "Deferred" is only ever a recommendation until he says yes.

## The 81 requirements

| No. | Requirement | Status | Lane | Pull requests | Proof, or what is missing | Depends on |
|---|---|---|---|---|---|---|
| B01 | Sign-in and permissions | REPLACED |  | #299, #343 | CHANGE_LOG.md, Dec 15 A35 kept four names and recorded who approved. Dec 16 A53 includes Miriam. | B15 |
| B02 | Save and hold wrong-oats batches | LIVE |  | #258 | `lot_holds.py` saves the batch and emails Michael, including when no Yoshon remains. | B23 |
| B03 | Regular batches can use any oats | LIVE |  | #260 | `kosher_oats.py` prefers regular but allows both. | None |
| B04 | Allow regular oats off season | LIVE |  | #264 | `test_yashan_season.py` covers Sunshine off season. | B25 |
| B05 | Signed proof before shipping | LIVE |  | #266 | `ship_proof.py` requires a photo or a reason and blocks older routes. | B19 |
| B06 | Block use above staged pounds | REPLACED |  | #371 | Michael's decision of 2026-12-09: a Make that uses more than Factory Ledger shows still saves and opens a shortage. It is never blocked. The staging implementation in #371 keeps a draft note when nothing was staged and opens a shortage when the staged amount runs out (#404). | B26 |
| B07 | Pack without pounds per lot | LIVE |  | #269 | `pack_lot_list.py` divides case weight across listed lots. | None |
| B08 | One receipt per delivery | PARTLY BUILT | Small gaps | #354 | Release 4 shares a receipt and paperwork across product lines in `receive_delivery.py`. Matching and unmatched notices still run per product, including in #397. | #353, B21 |
| B09 | Accept a missing supplier lot | LIVE |  | #320 | `receipt.js` allows later entry without a chase. | None |
| B10 | Require a written count reason | LIVE |  | #271 | `exceptions_enforcement.py` requires five typed characters. | None |
| B11 | Set Ready from actual pallets | BUILT, WAITING | Pallets and shipping papers | #384 | `ready_from_pallets.py` derives Ready from the pallet entry. Luz gets one notice with the reason when Ready comes off (#387). | B27, B28 |
| B12 | Hide manual reservations | LIVE |  | #321 | `test_orders_list_ui.js` hides the card except for existing reservations. | None |
| B13 | Print ordered and shipped quantities | BUILT, WAITING | Pallets and shipping papers | #380, #416 | `packing_list.py` prints ordered and shipped columns from pallets. #416 adds the companion bill from those pallets using Michael’s layout (#383). | B28, B29 |
| B14 | Close purchase requests on delivery | LIVE |  | #311 | `purchase_requests.py` shows Ordered and closes on first receipt. | B16, B17 |
| B15 | Editable staff and contacts | PARTLY BUILT | Small gaps | #288, #299 | The four names and stored email contacts are live. A configurable roster and backup are missing. The staging backup stays empty under #402. | Backup and roles |
| B16 | Multi-product purchase orders | PARTLY BUILT | Small gaps | #353, #393 | Release 4 supports multi-line purchase drafts, buyer, method, units and printing. Finished controlled oats lines have no Not confirmed option. #393 handles the off-season mark. | Buyer and order fields |
| B17 | Match deliveries later | LIVE |  | #291 | `receive_matching.py` shows unmatched deliveries and supports later links and undo. | B16 |
| B18 | Email and personal inboxes | LIVE |  | #288 | `person_notices.py` handles unread notices and email. FACTORY_LEDGER_CHANGELOG.md row 375 records delivery. | B15 |
| B19 | Require a photo or written exception | REPLACED |  | #266, #291 | CHANGE_LOG.md, Dec 15 migration 111 allows a missing receiving photo with a follow-up. Shipping stays strict. | Paperwork rules |
| B20 | Schedule all three reminders | LIVE |  | #311, #319, #351 | `scripts/notice_reminders.py` runs purchase, Ready and unfinished-order reminders. The third went live in release 3. | B18 |
| B21 | Several supplier codes per lot | LIVE |  | #325 | `supplier_codes.py` lists codes and adds missed ones. `receipt.js` accepts a later number. | None |
| B22 | Save both kinds of unfinished order | LIVE |  | #351, #353 | Sales drafts live 2026-12-17 (release group 3), purchase drafts with release group 4. `order_drafts.py` saves sales drafts and `purchase_orders.py` saves purchase drafts. | B16, B27 |
| B23 | Hold and release batches | BUILT, WAITING | Small gaps | #258, #392 | Holds and release are live. #392 tells Michael once per hold on the first blocked shipment, including a hold imposed after drafting. | B24, B18, B01, B27 |
| B24 | Explicit Yoshon flags | BUILT, WAITING | Small gaps | #367 | Only Michael edits the marks in Office. The brand and tier rules remain. Make stays unchanged, with no customer field or allowance button (#408 and #409). Migration 126 needs rehearsal lists and timing (#391). | None |
| B25 | Season dates and automatic marking | BUILT, WAITING | Small gaps | #264, #393 | Season dates are live. #393 applies Yoshon automatically to off-season purchase lines, expected receipts and deliveries. | Owner dates |
| B26 | Ingredient staging record | BUILT, WAITING | Staging area | #370 | `ingredient_staging.py` tracks lot, pounds, actor, placement, carryover and returns. Arturo and Michael can record. Excess returns save with a warning (#401–403). | Arturo and owner lot choice |
| B27 | One order status system | BUILT, WAITING | Pallets and shipping papers | #358, #359, #384, #398, #421 | Voids were repaired in release 2. #421 uses one display status, including Ready short and Shipped for the 85 old orders. No historic records change (#399). | Decision on 85 old orders |
| B28 | Enter and compare pallets | BUILT, WAITING | Pallets and shipping papers | #365 | `pallet_entry.py` records actual pallets by product, date and quantity. For a short shipment the remaining pallets belong on the new order (#411). | B27 |
| B29 | Print two bills of lading and log versions | BUILT, WAITING | Pallets and shipping papers | #416 | `bill_of_lading.py` creates both CNS copies with pallet details, totals, carrier, signatures and a print record. Lot numbers stay on the packing list (#383). | B28, document fields |
| B30 | Enter actual counts | LIVE |  | #328 | `stock_counts.py` keeps expected, counted, difference, person and time. | None |
| B31 | Dictate purchase drafts | PARTLY BUILT | Order intake | #353 | DEFERRED by Michael on 2026-12-17 until the rest is live (not dropped). PR #353 `purchase_orders.py` accepts unclear text. ChatGPT and Claude dictation do not feed it. | B16, B22 |
| B32 | Finish purchase drafts | LIVE |  | — | Release 4 lets the office reopen and finish incomplete purchases in `purchase_orders.py`. | B22, B18 |
| B33 | Report shortages and notify buyers | REPLACED |  | #311 | CHANGE_LOG.md, Dec 15 migration 114 tells both Luz and Michael and uses weekday reminders instead of one assigned buyer. | B16, B18, B20 |
| B34 | Print a purchase order | LIVE |  | #353 | Release 4 includes the printable purchase order without prices, covered by `test_purchase_orders.py`. | B16 |
| B35 | Import QuickBooks purchases | NOT STARTED | Order intake | — | DEFERRED by Michael on 2026-12-17 until the rest is live (not dropped). `extraction.py` handles uploads. No QuickBooks connection found. | B16, owner and Intuit |
| B36 | Expected deliveries and low stock | PARTLY BUILT | Small gaps | #325, #353 | Expected deliveries are live. Decided by Michael 2026-12-17: Arturo proposes a low-stock amount per item and Michael approves the list. WAITING ON ARTURO. | B16, accurate counts |
| B37 | Unmatched delivery photo for Luz | BUILT, WAITING | Small gaps | #397 | Luz gets the private receipt and photo link. Failed uploads still save and open a task due at 23:59. A late shared photo also reaches Luz if a line remains unmatched (#388). | B17, B18, B19 |
| B38 | Find deliveries by paperwork | LIVE |  | #325 | `receive-extras.js` searches bill, delivery and PO numbers. | B19 helps |
| B39 | Prepare coconut containers in advance | BUILT, WAITING | Staging area | #413 | `coconut_containers.py` lets Luz or Michael prepare the container and labels against a purchase. Arturo confirms arrival. | B16, B17, B21 |
| B40 | Trace coconut use to supplier lots | BUILT, WAITING | Staging area | #375 | #375 records labels at staging. First staged, first used is explicitly an assumption. Recall also includes batches exposed to other labels. Older-container priority is not implemented (#406). | B26, B21, lot priority |
| B41 | Handle unlisted or excess bags | BUILT, WAITING | Staging area | #415 | Decided by Michael (2026-12-03 and 2026-12-17): bags not on the container list, or more bags than arrived, are saved with a warning; production continues; only Arturo gets the note, Luz is not notified. Needs B39 first. | B26, B18, B39, owner rule |
| B42 | Take oats type from the order | REPLACED |  | #291 | CHANGE_LOG.md, Dec 14 dock rule and Dec 15 migration 111 keep Arturo’s choice. A mismatch only alerts the office. | B16, B17, B25 |
| B43 | Use only staged Yoshon lots | BUILT, WAITING | Staging area | #372 | #372 separates staged oats by kind, keeps partial shortages on Yoshon and asks for the actual lot when none is staged. | B26, B25 |
| B44 | Save dictated sales orders as drafts | PARTLY BUILT | Order intake | #351 | DEFERRED by Michael on 2026-12-17 until the rest is live (not dropped). `fl_assistant.py` prepares a real order. PR #351 `order_drafts.py` has no dictation handoff. | B22 |
| B45 | Remind Luz then Michael | LIVE |  | #351 | Live 2026-12-17 (release group 3). `order_drafts.py` counts one and two full working days. | B22, B18, B20 |
| B46 | Take orders by email or phone | PARTLY BUILT | Order intake | #351 | DEFERRED by Michael on 2026-12-17 until the rest is live (not dropped). PR #351 `order_drafts.py` keeps a note and file. Forwarding, automatic reading and unclear-field flags are missing. | B22, inbound email |
| B47 | Send customer emails | BUILT, WAITING | Small gaps | #351, #394 | Order confirmation review is live. #394 adds Luz’s pickup email with only the remaining quantities. Customer sending stays off pending wording approval (#395). | B18 |
| B48 | Warn about similar orders | LIVE |  | #322 | `test_similar_order_warning.py` covers matching products within three days. | None |
| B49 | Show short order names and PO | LIVE |  | #321 | `so-list.js` shows customer, wanted date, short number and PO. | None |
| B50 | Search and filter all orders | LIVE |  | #321 | `test_orders_list_search.py` and `so-list.js` cover shipped orders, filters and late rows. | None |
| B51 | Show Enough or Short | LIVE |  | #324 | `stock_check.py` recalculates availability in wanted-date order. | B27 |
| B52 | Show what to make | LIVE |  | #324 | `test_stock_check.py` covers partial shipments, ingredient gaps and next deliveries. | B16 |
| B53 | Print a pick sheet | LIVE |  | #323 | `test_pick_sheet.js` checks quantities, pallet blanks and no prices. | B49 |
| B54 | Pick by supplier lot | BUILT, WAITING | Pallets and shipping papers | #385, #414 | #385 displays and searches supplier codes on Ship. #414 adds confirmation by a supplier code only when it identifies one CNS lot (#386). | B28 |
| B55 | Use oldest staged lots first | BUILT, WAITING | Staging area | #371 | Make draws in placement order and respects explicit selections. No placement gives a draft note only. Running out opens a shortage (#404). | B26 |
| B56 | Confirm a detected substitute | BUILT, WAITING | Staging area | #373 | #373 offers a staged alternative when the recipe ingredient is absent. Arturo confirms the swap or undoes it. Oats and coconut keep their own checks. | B26 |
| B57 | Count staging weekly and backdate runs | BUILT, WAITING | Staging area | #374 | #374 adds prior-day placements and weekly counts. Differences correct stock by lot and enter count review (#405). The percentage email depends on #390. | B26, B30 |
| B58 | Review count differences | LIVE |  | #328 | `stock_counts.py` links batches since the prior count and flags three misses in a row. | B30 |
| B59 | Email for differences over 10% | BUILT, WAITING | Small gaps | #390 | Decided by Michael 2026-12-17: also email him when a count correction is more than 10 percent of that lot's amount before the correction, but not when the difference is under 25 lb. The 500 lb email stays. Ready to build. | Owner defines baseline |
| B60 | Exempt late unplanned runs | REPLACED |  | #369 | Michael's decision of 2026-12-17: keep the late mark and notice on every late entry, including unplanned runs. | Owner exception rule |
| B61 | Use baking date for batch codes | LIVE |  | #326 | `baking_date.py` generates dated codes and warns about mismatches. | None |
| B62 | Pack bulk cases by baking date | LIVE |  | #326 | `test_baking_date.py` covers finding the batch and retaining its code. | B61 |
| B63 | Trace pouches by printed date | PARTLY BUILT | Packing | #269 | Source lots are linked. No packing-day pouch group, printed best-by lookup or undated-pouch flag found in main or the open changes. | B07, Arturo’s print details |
| B64 | Track crumb repack loss | PARTLY BUILT | Packing | #269 | Source lots are linked. Crumb bag counts, repack loss and repack-date stamping are still missing. | B07, Michael’s stamp decision |
| B65 | Approve Ready short before printing | BUILT, WAITING | Pallets and shipping papers | #398 | `ready_short.py` tells Luz what is missing and blocks printing until the office approves shipping as is, then tells Arturo. | B27, B28, B18 |
| B66 | Notify people about order changes | BUILT, WAITING | Pallets and shipping papers | #319, #384, #398, #400 | Ready, shipment, cancellation, change and reminder notices are live. #384 and #398 cover Ready changes and short approvals. #400 adds a combined first short-order email to Luz and 14-day repeats (#410). | B27, B18, B20 |
| B67 | Remove Ready cases from free stock | LIVE |  | #324 | `test_stock_check.py` reserves Ready quantities first using order amounts. | B11, B28 for actual counts |
| B68 | Open a linked order for the balance | LIVE |  | #355 | Release 4 creates a linked balance order and tells Luz after a confirmed short shipment. Older partial orders stay unchanged. | B27, B18, #358 |
| B69 | Prompt, log and enforce reprints | BUILT, WAITING | Pallets and shipping papers | #418 | #418 prompts for printing and detects outdated papers. The shipment check for reprints has a separate switch. | B29, B27, B28 |
| B70 | Record which paper was signed | BUILT, WAITING | Pallets and shipping papers | #348, #396 | Release 1 added the signed paper type and number. Signed proof or a no-copy explanation already works. #396 adds the optional driver number and photo without changing proof (#389). | B19, B18, B29 |
| B71 | Check Ready orders at day end | LIVE |  | #329 | `ready_check.py` records still there or shipped for Arturo. | B27 |
| B72 | Tell Luz what shipped | LIVE |  | #319 | `order_notices.py` sends actual shipped lines for invoicing. | B18, B35 later |
| B73 | Text notices | NOT STARTED | Order intake | #288 | DEFERRED by Michael on 2026-12-17 until the rest is live (not dropped). `person_notices.py` provides email and inbox only. | B15, B18, Michael chooses texts |
| B74 | Split a partial Yoshon shortage | BUILT, WAITING | Small gaps | #366 | Decided by Michael 2026-12-17: the shortage stays on the Yoshon oats unless Arturo confirms how much regular oats he really used; then the batch goes on hold and Michael is alerted. Ready to build. | B02 |
| B75 | Explain a regular oats suggestion | LIVE |  | #312 | `make-formula.js` says when no Yoshon is in stock. | B02 |
| B76 | Reject short release notes at Review | LIVE |  | #312 | `exceptions.js` rejects fewer than five characters and shows the error. | B02 |
| B77 | Show the release note | LIVE |  | #258 | `receipt.js` displays the typed note and who released the lot. | B02 |
| B78 | Use Yoshon spelling | LIVE |  | #253 | `test_yoshon_receiving.py` checks the wording shown to staff. | Owner spelling decision |
| B79 | Use past tense after saving | LIVE |  | #312 | `receipt.js` says Saved and ON HOLD after recording. | B02 |
| B80 | Put a lot back on hold | LIVE |  | #293 | `test_lot_rehold.py` covers an owner action with a new note and record. | B02 |
| B81 | Confirm Yoshon against the photo | REPLACED |  | #253 | Michael's decision of 2026-12-16 (board card A13): no second check of Arturo's Regular or Yoshon choice. | #253, B05 |

### Progress on recorded decisions

- **B41** #415 saves absent or excess bag labels with a warning and sends the check to Arturo alone.
- **B59** #390 checks the previous lot balance in pounds, including case products. An exact 10% change alone does not qualify.
- **B74** #366 keeps the shortage on Yoshon unless Arturo confirms the regular pounds used. The existing hold and Michael notice then apply.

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

The lanes include built work awaiting release. Pallet entry starts at #365 and staging at #370. The two lanes can proceed independently. Before combining them, resolve the duplicate migration numbers 133 (#413 and #416) and 134 (#415 and #418) under section 4 of `COMPLETION-MODE.md`.

## How to update this file

The session that releases a group changes the rows it released to LIVE in the same pull request. Nobody else edits statuses. New ideas do not get rows here during completion mode; they go to `docs/process/PARKED-IDEAS.md`.

