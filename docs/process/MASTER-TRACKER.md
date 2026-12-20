# Factory Ledger master tracker

The one list of everything left to finish. The 81 requirements come from the December 3 requirements review (`docs/audits/build-list.md`). Board cards point to rows here.

**Brought up to the state of December 19, 2026, 7:05 PM New York time.** The 81 rows were last checked one by one against main `5450fccf` on December 18. On December 19 the rows released or switched on since then were set to LIVE from the release records: `FACTORY_LEDGER_CHANGELOG.md` rows 425 to 434 and the reports on pull requests 428, 431, 434, 445, 461, 473, 474 and 477.

**What staff can use now.** Everything built is released, and on December 19 Michael had every switch turned on: pallets and shipping papers (125, 130 to 134), ingredient staging and coconut (160 to 164), low-stock levels (180), packing entry (181) and the contact screen (182); the Yoshon marks (126) came on December 18. With 130 on, Ready is set from the pallets and can no longer be ticked by hand. The only built requirement not in use is customer email sending (B47), which waits for Michael's approval of the wording. Five requirements stay deferred by Michael (B31, B35, B44, B46, B73). The checks on switch-on night were read-only; first real use is the real check.

The pull request column names the implementation or the closest related work. For partial rows, the note identifies what remains. BUILT, WAITING means the code exists and may still need review, fixes, rehearsal or release approval. Where an original decision says “Ready to build” or names a dependency, see the progress notes below the table.

## Totals

| Status | Count |
|---|---|
| LIVE | 68 |
| BUILT, WAITING | 1 |
| PARTLY BUILT | 3 |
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
| B08 | One receipt per delivery | LIVE |  | #377, #397, #437, #459 | Live 2026-12-18 with #461. One receipt and shared paperwork are live. #459 is in #437, which matches one purchase per truck and sends Luz one unmatched notice. Tests include an unmatched second line with a late shared photo and two purchases with the same number. Each line keeps its own stock and lot. | #353, B21 |
| B09 | Accept a missing supplier lot | LIVE |  | #320 | `receipt.js` allows later entry without a chase. | None |
| B10 | Require a written count reason | LIVE |  | #271 | `exceptions_enforcement.py` requires five typed characters. | None |
| B11 | Set Ready from actual pallets | LIVE |  | #384, #445 | Switched on 2026-12-19. Matching pallets set Ready. Arturo confirms a short load and gives a reason. Luz hears once when Ready comes off and why (#387). | B27, B28 |
| B12 | Hide manual reservations | LIVE |  | #321 | `test_orders_list_ui.js` hides the card except for existing reservations. | None |
| B13 | Print ordered and shipped quantities | LIVE |  | #380, #416, #445 | Switched on 2026-12-19. With 125 the packing list compares ordered and shipped quantities. With 133 the bill of lading uses the same pallets and Michael’s layout (#383). Both switches are off. | B28, B29 |
| B14 | Close purchase requests on delivery | LIVE |  | #311 | `purchase_requests.py` shows Ordered and closes on first receipt. | B16, B17 |
| B15 | Editable staff and contacts | LIVE |  | #288, #299, #441 | Live 2026-12-18 with #461; 182 switched on 2026-12-19. Under #439 only Michael edits the stored contact. #441 adds the change to My notices with an audit record under 182. Luz’s address receives notices and customer replies. The four buttons and Miriam’s office role stay. The backup stays empty (#402). | B01, B18 |
| B16 | Multi-product purchase orders | LIVE |  | #353, #377, #393, #428, #441 | Release 4 covers multiple products, buyer, method, units and printing. An unknown oats mark stays in draft until Regular or Yoshon is known (#438). Release 5 sets the off-season mark automatically. #441 adds tests for that draft rule. | B25 |
| B17 | Match deliveries later | LIVE |  | #291 | `receive_matching.py` shows unmatched deliveries and supports later links and undo. | B16 |
| B18 | Email and personal inboxes | LIVE |  | #288 | `person_notices.py` handles unread notices and email. FACTORY_LEDGER_CHANGELOG.md row 375 records delivery. | B15 |
| B19 | Require a photo or written exception | REPLACED |  | #266, #291 | CHANGE_LOG.md, Dec 15 migration 111 allows a missing receiving photo with a follow-up. Shipping stays strict. | Paperwork rules |
| B20 | Schedule all three reminders | LIVE |  | #311, #319, #351 | `scripts/notice_reminders.py` runs purchase, Ready and unfinished-order reminders. The third went live in release 3. | B18 |
| B21 | Several supplier codes per lot | LIVE |  | #325 | `supplier_codes.py` lists codes and adds missed ones. `receipt.js` accepts a later number. | None |
| B22 | Save both kinds of unfinished order | LIVE |  | #351, #353 | Sales drafts live 2026-12-17 (release group 3), purchase drafts with release group 4. `order_drafts.py` saves sales drafts and `purchase_orders.py` saves purchase drafts. | B16, B27 |
| B23 | Hold and release batches | LIVE |  | #258, #392, #428 | Holds and releases are live. Release 5 tells Michael once per hold on the first blocked shipment, even if the hold started after drafting. | B24, B18, B01, B27 |
| B24 | Explicit Yoshon flags | LIVE |  | #367, #434 | Live 2026-12-18 with #434 and 126. With 126 only Michael edits customer and product marks. Existing brand and tier rules stay. No new Make field or allowance button (#408, #409). For new batches in season every Regular oats lot counts regardless of receipt date (#433). Marked customers cannot receive ineligible stock. | 126 |
| B25 | Season dates and automatic marking | LIVE |  | #264, #393, #428 | Release 5 automatically marks off-season purchase lines, expected receipts and deliveries Yoshon. See the off-season purchase and matching test in `tests/test_purchase_orders.py`. | Owner dates |
| B26 | Ingredient staging record | LIVE |  | #370, #425, #431 | Switched on 2026-12-19. 160 lets Arturo and Michael stage and return ingredients by CNS lot. The list shows supplier labels and delivery dates. Excess returns save with a warning (#401–403). If staging fails, Make saves and the missing staging work is kept for review (#424). | 160 |
| B27 | One order status system | LIVE |  | #358, #359, #384, #398, #421, #445 | One status is live in Office and on orders. The 85 fully shipped open orders read Shipped without a stored change (#399) and leave Open and the date dots. Notices say Ready and Ready short. Old filters are separate work (#422). Automatic Ready is B11. | B22 |
| B28 | Enter and compare pallets | LIVE |  | #365, #445, #473 | Switched on 2026-12-19. #473 hides the inactive Pallets links on Ready check and open orders. Once enabled, Arturo records each pallet by product, label date and quantity. After a short shipment he enters the remaining pallets on the new order when built (#411). | B27, 125 |
| B29 | Print two bills of lading and log versions | LIVE |  | #416, #445 | Switched on 2026-12-19. Both CNS copies show pallet details, totals, carrier and signatures. The print record keeps version, time and person. Lot numbers stay on the packing list (#383). | B28, 133 |
| B30 | Enter actual counts | LIVE |  | #328 | `stock_counts.py` keeps expected, counted, difference, person and time. | None |
| B31 | Dictate purchase drafts | PARTLY BUILT | Order intake | #353 | DEFERRED by Michael on 2026-12-17 until the rest is live (not dropped). PR #353 `purchase_orders.py` accepts unclear text. ChatGPT and Claude dictation do not feed it. | B16, B22 |
| B32 | Finish purchase drafts | LIVE |  | #353, #377 | Release 4 lets the office reopen and finish incomplete purchases in `purchase_orders.py`. | B22, B18 |
| B33 | Report shortages and notify buyers | REPLACED |  | #311 | CHANGE_LOG.md, Dec 15 migration 114 tells both Luz and Michael and uses weekday reminders instead of one assigned buyer. | B16, B18, B20 |
| B34 | Print a purchase order | LIVE |  | #353, #377 | Release 4 prints a purchase order without prices from `dashboard/purchase-orders.js`. | B16 |
| B35 | Import QuickBooks purchases | NOT STARTED | Order intake | — | DEFERRED by Michael on 2026-12-17 until the rest is live (not dropped). `extraction.py` handles uploads. No QuickBooks connection found. | B16, owner and Intuit |
| B36 | Expected deliveries and low stock | LIVE |  | #325, #353, #440, #454 | Live 2026-12-18 with #461; 180 switched on 2026-12-19. Arturo has not proposed a list yet. Expected deliveries are live. Decided by Michael 2026-12-17: Arturo proposes a low-stock amount per item and Michael approves the list. WAITING ON ARTURO. Review faults in #440 remain open, with fixes in #454. | B16, accurate counts |
| B37 | Unmatched delivery photo for Luz | LIVE |  | #397, #428 | Release 5 gives Luz a private receipt and photo link. Failed uploads save with a task due at 23:59. A late shared photo reaches Luz if a line remains unmatched (#388). See B08 for purchase matching. | B17, B18, B19 |
| B38 | Find deliveries by paperwork | LIVE |  | #325 | `receive-extras.js` searches bill, delivery and PO numbers. | B19 helps |
| B39 | Prepare coconut containers in advance | LIVE |  | #413, #431 | Switched on 2026-12-19. 163 lets Luz or Michael prepare the container and labels against an open purchase. Arturo confirms arrival in Receive. Preparing the papers adds no stock. | B16, B17, B21 |
| B40 | Trace coconut use to supplier lots | LIVE |  | #375, #431 | Switched on 2026-12-19. 162 records coconut labels at staging. First staged, first used is an assumption. Recall includes batches exposed to other labels on the same lot. No older-container priority (#406). | B26, B21 |
| B41 | Handle unlisted or excess bags | LIVE |  | #415, #431 | Switched on 2026-12-19. Decided by Michael (2026-12-03 and 2026-12-17): bags not on the container list, or more bags than arrived, are saved with a warning; production continues; only Arturo gets the note, Luz is not notified. Needs B39 first. | B26, B18, B39, owner rule |
| B42 | Take oats type from the order | REPLACED |  | #291 | CHANGE_LOG.md, Dec 14 dock rule and Dec 15 migration 111 keep Arturo’s choice. A mismatch only alerts the office. | B16, B17, B25 |
| B43 | Use only staged Yoshon lots | LIVE |  | #372, #431 | Switched on 2026-12-19. 160 separates staged oats by kind, keeps partial shortages on Yoshon and asks for the actual lot when none is staged. | B26, B25 |
| B44 | Save dictated sales orders as drafts | PARTLY BUILT | Order intake | #351 | DEFERRED by Michael on 2026-12-17 until the rest is live (not dropped). `fl_assistant.py` prepares a real order. PR #351 `order_drafts.py` has no dictation handoff. | B22 |
| B45 | Remind Luz then Michael | LIVE |  | #351 | Live 2026-12-17 (release group 3). `order_drafts.py` counts one and two full working days. | B22, B18, B20 |
| B46 | Take orders by email or phone | PARTLY BUILT | Order intake | #351 | DEFERRED by Michael on 2026-12-17 until the rest is live (not dropped). PR #351 `order_drafts.py` keeps a note and file. Forwarding, automatic reading and unclear-field flags are missing. | B22, inbound email |
| B47 | Send customer emails | BUILT, WAITING | Small gaps | #351, #394, #445 | Order confirmation review and the pickup draft are live. Luz can copy the pickup text for what remains to collect. Customer sending stays off pending wording approval (#395). | B18 |
| B48 | Warn about similar orders | LIVE |  | #322 | `test_similar_order_warning.py` covers matching products within three days. | None |
| B49 | Show short order names and PO | LIVE |  | #321 | `so-list.js` shows customer, wanted date, short number and PO. | None |
| B50 | Search and filter all orders | LIVE |  | #321 | `test_orders_list_search.py` and `so-list.js` cover shipped orders, filters and late rows. | None |
| B51 | Show Enough or Short | LIVE |  | #324 | `stock_check.py` recalculates availability in wanted-date order. | B27 |
| B52 | Show what to make | LIVE |  | #324 | `test_stock_check.py` covers partial shipments, ingredient gaps and next deliveries. | B16 |
| B53 | Print a pick sheet | LIVE |  | #323 | `test_pick_sheet.js` checks quantities, pallet blanks and no prices. | B49 |
| B54 | Pick by supplier lot | LIVE |  | #385, #414, #445 | Switched on 2026-12-19. Supplier number display and search are live. Confirmation by that number came with 132. It must identify just one CNS lot. If another lot of that product is unidentified use the on-screen code. “No lot on label” is exempt (#417). | 132 for confirmation |
| B55 | Use oldest staged lots first | LIVE |  | #371, #431 | Switched on 2026-12-19. With 160, Make draws in placement order and respects explicit selections. Nothing staged gives a draft note only. Running out opens a shortage (#404). | B26 |
| B56 | Confirm a detected substitute | LIVE |  | #373, #431 | Switched on 2026-12-19. With 160, Make offers a staged alternative when the recipe ingredient is absent. Arturo confirms or undoes the swap. Oats and coconut keep their own checks. | B26 |
| B57 | Count staging weekly and backdate runs | LIVE |  | #374, #425, #431 | Switched on 2026-12-19. 161 adds prior-day placements and weekly counts. Account for posted Make use before correcting unexplained differences in staging and book stock by lot (#405). The percentage email depends on #390. | B26, B30 |
| B58 | Review count differences | LIVE |  | #328 | `stock_counts.py` links batches since the prior count and flags three misses in a row. | B30 |
| B59 | Email for differences over 10% | LIVE |  | #390, #434 | Live 2026-12-18 with #434. Decided by Michael 2026-12-17: also email him when a count correction is more than 10 percent of that lot's amount before the correction, but not when the difference is under 25 lb. The 500 lb email stays. | Owner defines baseline |
| B60 | Exempt late unplanned runs | REPLACED |  | #369 | Michael's decision of 2026-12-17: keep the late mark and notice on every late entry, including unplanned runs. | Owner exception rule |
| B61 | Use baking date for batch codes | LIVE |  | #326 | `baking_date.py` generates dated codes and warns about mismatches. | None |
| B62 | Pack bulk cases by baking date | LIVE |  | #326 | `test_baking_date.py` covers finding the batch and retaining its code. | B61 |
| B63 | Trace pouches by printed date | LIVE |  | #269, #435, #450, #467 | Live 2026-12-18 with #461; 181 switched on 2026-12-19. The 181 switch in #467 gates daily packing. Group pouches by product and packing date. Find source lots and baking dates by printed best-by date or list undated pouches. A missing date does not stop packing. | B07, B61 |
| B64 | Track crumb repack loss | LIVE |  | #269, #435, #450, #467 | Live 2026-12-18 with #461; 181 switched on 2026-12-19. Use the case lot Arturo types or the first delivery lot until he confirms the stamp (#448). Zero emptied bags links that delivery for recall without deducting pounds. Deduct 50 lb when the bag is finished, add 10 lb per case and show the difference. Manual Pack remains available (#432). | B07, 181 |
| B65 | Approve Ready short before printing | LIVE |  | #398, #445, #474 | Switched on 2026-12-19. Luz or Michael approves a known short load before printing. At the door Arturo corrects, reprints and ships immediately. Luz and Michael hear afterward (#419). Before 131, verify the slip-only fix in #474 (#429). | B27, B28, B18, B29 |
| B66 | Notify people about order changes | LIVE |  | #319, #384, #398, #400, #445 | Switched on 2026-12-19. Ready, change, cancellation, shipment and reminder notices are live. The first short-by-date email to Luz groups orders. Later emails repeat per order after 14 days (#410). Pallet Ready changes and short approvals still wait for 130 and 131. | B27, B18, B20 |
| B67 | Remove Ready cases from free stock | LIVE |  | #324 | `test_stock_check.py` reserves Ready quantities first using order amounts. | B11, B28 for actual counts |
| B68 | Open a linked order for the balance | LIVE |  | #355 | Release 4 creates a linked balance order and tells Luz after a confirmed short shipment. Older partial orders stay unchanged. | B27, B18, #358 |
| B69 | Prompt, log and enforce reprints | LIVE |  | #418, #445, #474 | Switched on 2026-12-19. Changed papers require reprinting when on. A quantity mismatch warns before 134 and stops Record afterward, except on orders without pallets (#457). #474 counts a packing slip printed after Ready, and excludes earlier slips (#429). | B29, B27, B28 |
| B70 | Record which paper was signed | LIVE |  | #348, #396, #428 | Release 1 records the signed paper type and number or a no-copy explanation. Release 5 adds the optional driver’s bill number and photo as extra evidence. Proof rules stay the same (#389). | B19, B18, B29 |
| B71 | Check Ready orders at day end | LIVE |  | #329 | `ready_check.py` records still there or shipped for Arturo. | B27 |
| B72 | Tell Luz what shipped | LIVE |  | #319 | `order_notices.py` sends actual shipped lines for invoicing. | B18, B35 later |
| B73 | Text notices | NOT STARTED | Order intake | #288 | DEFERRED by Michael on 2026-12-17 until the rest is live (not dropped). `person_notices.py` provides email and inbox only. | B15, B18, Michael chooses texts |
| B74 | Split a partial Yoshon shortage | LIVE |  | #366, #434 | Live 2026-12-18 with #434. Decided by Michael 2026-12-17: the shortage stays on the Yoshon oats unless Arturo confirms how much regular oats he really used; then the batch goes on hold and Michael is alerted. | B02 |
| B75 | Explain a regular oats suggestion | LIVE |  | #312 | `make-formula.js` says when no Yoshon is in stock. | B02 |
| B76 | Reject short release notes at Review | LIVE |  | #312 | `exceptions.js` rejects fewer than five characters and shows the error. | B02 |
| B77 | Show the release note | LIVE |  | #258 | `receipt.js` displays the typed note and who released the lot. | B02 |
| B78 | Use Yoshon spelling | LIVE |  | #253 | `test_yoshon_receiving.py` checks the wording shown to staff. | Owner spelling decision |
| B79 | Use past tense after saving | LIVE |  | #312 | `receipt.js` says Saved and ON HOLD after recording. | B02 |
| B80 | Put a lot back on hold | LIVE |  | #293 | `test_lot_rehold.py` covers an owner action with a new note and record. | B02 |
| B81 | Confirm Yoshon against the photo | REPLACED |  | #253 | Michael's decision of 2026-12-16 (board card A13): no second check of Arturo's Regular or Yoshon choice. | #253, B05 |

### Progress on recorded decisions

- **B36** The last sentence in the preserved note above describes an earlier review. #454 is now in #440. Arturo proposes ingredient and supply levels and Michael can approve or change each one. Existing levels stay until approval. #466 is in #440 and hides the link until **180**.
- **B41** #415 and #431 use 164 for a warning and an Arturo-only notice after container paperwork and bag labels are enabled.
- **B59** #390 checks the previous lot balance in pounds, including case products. Exactly 10% does not qualify.
- **B74** #366 keeps the shortage on Yoshon until Arturo confirms the regular pounds used. The hold and Michael notice then apply.

## Board cards still open

| Card | Waiting on |
|---|---|
| A31 | Arturo: recount of coconut lot 6086 and bulk Classic #9 |
| A36 | The correction of Classic #9 after that recount (inventory correction: Michael's yes) |
| A39 | Arturo: pallet tag answer and a test print |
| A56 | Arturo: five short answers |
| A50 | Luz: confirming she receives the emails |

## Lanes for what is left

- **Pallets and shipping papers** (8) — B11, B13, B28, B29, B54, B65, B66, B69
- **Staging area** (8) — B26, B39, B40, B41, B43, B55, B56, B57
- **Small gaps** (7) — B08, B15, B24, B36, B47, B59, B74
- **Packing** (2) — B63, B64
- **Order intake (deferred)** (5) — B31, B35, B44, B46, B73

### Releases and switches still to check

- **Pallets and shipping papers** · #445 released code only. Entry, Ready, papers, office approval, supplier confirmation and shipment checks each need a separate decision. See [the switch-on sheet in #469](https://github.com/sevenwells72/factory-ledger/pull/469). Check #429 before 131.
- **Staging** · #431 combines #370–375, #413, #415 and #425. The eight rows need 160 for staging, 161 for weekly counts, 162 for coconut labels, 163 for container paperwork and 164 for bag differences. Code alone leaves them off.
- **Yoshon and counts** · #434 combines #366, #367 and #390. Releasing the code changes B59 and B74 even with 126 off. Only B24 needs 126.
- **Remaining work** · #461 is the draft group for #435, #437, #440, #441, #443, #444 and #462. It includes #466, #467 and the contact editor behind 182. Recheck the combined tests before release. See #472 for how switching off 181 affects earlier partial-bag links. #449 is already in #444. The phone tests, bilingual wording and made-up test email addresses do not switch on a requirement.

## How to update this file

The session that releases a group changes the rows it released to LIVE in the same pull request. Nobody else edits statuses. New ideas do not get rows here during completion mode; they go to `docs/process/PARKED-IDEAS.md`.

