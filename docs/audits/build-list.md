# Factory Ledger build list from the requirements audit

Source: the eight audit files in this folder (`audit-1-purchasing.md` to `audit-8-repeating.md`), which audited main at `de8f37d` and the production database (read-only) on 2026-12-04 against the owner's 23-card requirements review (Dec 3, 2026).

## How this list is built

- **Order:** (1) conflicts, where FL does something different from a decision; (2) foundations, which other items cannot be built without; (3) everything else, grouped by area in the order work flows through the plant.
- **Duplicates removed:** when several audits found the same gap, it appears once here, and every finding ID that it covers is listed. Audit 8 re-grades the shared part (notices, visibility, photos, drafts, QuickBooks) of decisions that Audits 1–7 also grade. Its findings are merged into the matching items.
- **Not on the list:** decisions that already work, floor-only procedures that need nothing from FL (including A6-05.4-06 "ready orders" area and A7-06.1-04 "documents taped to pallet 1", graded Missing because FL has no part in them), and open items (owner questions are listed at the end, not as requirements).
- **"Needs"** names the build items that must exist first. **"Owner first"** means the current behaviour was built on purpose, so Michael should confirm the change before it is built.

## Decision counts

| Audit | Already works | Partly works | Missing | Conflicts | Total |
|---|---|---|---|---|---|
| 1 Purchasing and shortage requests | 3 | 7 | 6 | 2 | 18 |
| 2 Receiving and lot numbers | 5 | 4 | 3 | 2 | 14 |
| 3 Coconut containers and Yashan oats | 1 | 9 | 11 | 3 | 24 |
| 4 Production | 5 | 10 | 10 | 2 | 27 |
| 5 Packing | 18 | 11 | 1 | 1 | 31 |
| 6 Customer orders | 2 | 22 | 17 | 4 | 45 |
| 7 Shipping | 3 | 6 | 9 | 2 | 20 |
| **Audits 1–7 (card decisions)** | **37** | **69** | **57** | **16** | **179** |
| 8 Shared machinery (re-grades parts of the above, plus 11 foundations) | 6 | 13 | 26 | 5 | 50 |
| **All 8 files** | **43** | **82** | **83** | **21** | **229** |

Of the 18 "Already works" decisions in Audit 5, 13 are floor practice that needs nothing from FL.

## 1. Conflicts (FL does something different from the decision)

| # | Build item | Findings covered | What FL does now → what was decided | Needs | Notes |
|---|---|---|---|---|---|
| B01 | **Make "who you are" and "who can see what" real.** Stop treating a bare `X-FL-Person` header as identity. Stop handing the dashboard read key to anyone. Add role checks on reads: orders and shortage requests for Michael, Luz and Arturo only, with no prices for Arturo. Only Luz (and Michael) create and approve orders. Floor entries only by Arturo and the backup person. Michael's approvals need owner proof (PIN or key session). | A8-FND-06, A1-01.2-07, A8-01.2-03, A6-05.2-01, A8-05.2-01, A6-05.2-06, A8-05.2-02, A6-05.1-03, A6-05.1-13, A8-05.1-02, A8-03.2-01, A4-03.1-01, A8-06.2-03 | Anyone with the dashboard URL reads every order with prices and the request list. A request saying "Michael" with no key gets owner rights, so anyone can give "Michael's approval". All four names (incl. Miriam) can record, create and approve orders. | B15 (roster) | Owner first: the four-name flow was his choice (`trusted_browsers.py:3-4`). This is also a security fix. Every approval and visibility decision rests on it. |
| B02 | **Wrong oats in a Sunshine/Setton batch: save it, hold it, tell Michael at once** instead of refusing it (also when no Yashan oats are in stock). | A3-02.5-11 | FL refuses to save ("Nothing was recorded"). Only a typed override saves it, and then it is not held. | B23 (lot hold) | Owner first: reverses live PR #250. Reuse the override email and the #255 email pattern as the notice. |
| B03 | **Let regular batches use any oats.** Remove the "reserved for Sunshine and Setton" refusals. | A3-02.5-16 | Regular batches that pick Yashan oats, or run when only Yashan oats are in stock, are refused without an override (1 of the 2 production overrides). | — | Owner first: #250 (live) and **open PR #253** both encode the reservation. |
| B04 | **End of Yashan season releases regular oats** for Sunshine/Setton. | A3-02.5-08 | Regular oats stay blocked until Michael upgrades each lot by hand (one-way). | B25 (season setting) | Needs a season-aware rule in `kosher_oats`, not per-lot upgrades. |
| B05 | **Signed-BOL photo required before "Shipped"**, on every ship route, with a set choice "no signed copy" plus a note. | A7-06.2-02, A8-06.2-01, A8-FND-08 (ship side) | Photo is optional and chased afterward (owner exception at 23:59). Older routes (Floor GPT, `/ship`, `/sales/orders/{id}/ship`) need neither number nor photo: 13 such shipments in 45 days. | B19 (required-photo mode) | Combine with the 2026-11-26 owner rule (pickup receipt or packing slip counts): see B70. |
| B06 | **Make cannot be finished when more was used than staged** until the missing ingredient and lot are added. | A4-03.1-06 | "Save anyway, fix later": the lot goes negative and a SHORTAGE exception opens (17 so far). | B26 (staging) | Owner first: reverses the current shortage policy. Decide whether it replaces or sits beside the book-stock SHORTAGE. |
| B07 | **Pouch and crumb packs list baking dates or deliveries with no pounds per lot.** FL works out the total from cases and spreads it by a set rule. | A5-04.3-03, A5-04.5-04 | Arturo must type lb from each lot, and they must add up exactly, or FIFO ignores his list. Real entries show made-up splits (txn 3233). | — | High-risk area (posting core `main.py:9535-9551`). |
| B08 | **One receipt per delivery**: one paperwork number, one photo, one unmatched mark; one CNS lot per product line. | A2-02.2-03, A8-02.2-01 | One receipt per product, with BOL and photo re-entered each time. The Assistant splits a multi-product sentence into separate receipts. 26 supplier+BOL pairs already have several receipts. | — | High-risk area. Must carry the #253 Oats choice (if merged) and the B21 order mark per line. Do before B17, B19 and B37 so the unmatched mark and photo attach once per delivery. |
| B09 | **"No supplier lot number found" is accepted with no chase.** Rename the box and stop opening the 7-day UNIDENTIFIED_LOT exception for it. | A2-02.3-03 | Opens an exception owned by Arturo with a 7-business-day deadline, escalated nightly (11 lots, 4 escalated). | — | Owner first: the exception workflow was built on purpose. |
| B10 | **Count correction reason is required and typed in Arturo's own words.** | A4-03.3-03 | Fixed reason list. "Physical count" needs no words. | — | Other areas use the same reason rules (`resolve_reason`). Check them. |
| B11 | **"Ready" is set by Arturo's matching pallet entry** (or his "going out short" confirmation), not a tick box. | A6-05.5-03 | Any named person ticks "Ready to ship" (117 ticked). Nothing ties it to the goods. | B27 (statuses), B28 (pallet entry) | |
| B12 | **Nothing is set aside for an order before picking.** Retire or hide the manual "allocate" feature. | A6-05.3-01 | A manual reservation exists and is counted first in the stock check (2 rows ever, 0 active). | — | Small. Keep it in line with B67 (from Ready, pallet cases leave free stock). |
| B13 | **Packing list (and BOL) made from the pallet entry**, with "ordered" and "shipped" columns. | A7-06.1-02 | The packing slip shows a FIFO preview of the order with one QTY column. | B28 (pallet entry), B29 (BOL document) | |
| B14 | **Shortage request shows "ordered" and closes by itself** when the linked delivery is received. | A1-01.2-05 | Only open → done, clicked by hand by anyone. No link to an order or delivery. | B16 (purchase order record), B17 (link after receipt) | |

## 2. Foundations (must be built before other items)

| # | Build item | Findings covered | Today | Unblocks | Needs |
|---|---|---|---|---|---|
| B15 | **Person roster that can change without code**: add the backup person (floor role); decide Miriam's role; store each person's email (and phone if texts are chosen). | A8-FND-07, A8-FND-01 (contact part), A4-03.2-03, A4-03.4-01 (backup part) | Exactly four names fixed in code. No contact details for anyone. | B01, B18, every notice | Owner names the backup person and decides Miriam's role. |
| B16 | **Purchase order record**: supplier, who placed it and how (email, text, phone), PO number, date wanted, several lines, units other than lb, Yashan/regular/not-confirmed mark for oats. Replaces or extends `expected_receipts`. | A1-01.1-01, A3-02.5-02, A3-02.4-02 (record part) | One product per row, lb only, no orderer, no kosher mark. 3 rows ever; 2 of 246 deliveries linked. | B14, B17, B31–B36, B39, B42, B52 | Owner: which fields an order must have (open item). |
| B17 | **Link a delivery to an order after it is received, and mark unmatched deliveries.** A non-blocking "no order found — office will be told" line on the receive draft, an unmatched list for Luz, and a "link to order" action. | A1-01.1-08, A2-02.1-05, A3-02.5-03 (link part), A8-01.1-05 | Link set only when the receipt is first saved (`main.py:6225`). No mark, no list, and the draft never shows whether a match was found. | B14, B37, B39, B42 | B16. Transactions are append-only, so use a link table or event. |
| B18 | **Notification service**: one outbox for any subject (order, delivery, request, batch), any kind, sent to a named person by email, plus a per-person in-app inbox with unread state. Verify a sending domain. | A8-FND-01, A8-FND-02, A8-FND-04 | Email only to the single `ALERT_EMAIL_TO` list (owner), for 3 kinds. The code says "There is no notification channel in this product". | All ~25 notice decisions (B33, B37, B41, B45, B47, B65, B66, B68, B70, B72) | B15. Reuse the `adjustment_alerts` outbox; PR #255's migration 104 (nullable `transaction_id`) is a first step. |
| B19 | **Required-photo mode with set choices**: a record cannot be saved without its photo, or a set choice ("no signed copy", "no paperwork") plus a note. | A8-FND-08, A2-02.1-03, A2-02.1-04, A8-01.1-06, A8-02.1-01 | Every photo is optional. 19 of 246 receipts have any photo, 7 of them BOL. | B05, B37, B70 | Owner: packing slip vs BOL, and a delivery with no paperwork (open items). |
| B20 | **Reminder scheduler**: give requests, drafts and orders a due time, and have the scheduled job send reminder notices (not just flip status). | A8-FND-05 | A nightly job runs but only marks overdue exceptions "escalated". Business-day math exists. | B33, B45, B66 | B18 |
| B21 | **Several supplier lot numbers on one CNS lot from the Receive screen** ("add another supplier lot" rows; show the codes instead of "Pooled"; allow adding a missed code later). | A2-02.2-01, A2-02.3-01, A3-02.4-01 | The API can do it (`lot_supplier_codes`), but the screen has one box. 2 rows ever, none coconut. | B39–B41 (coconut) | — |
| B22 | **Draft state** for purchase orders and sales orders, with a "needs details" list. | A8-FND-10, A6-05.1-04, A6-05.1-05, A8-05.1-01 | No draft anywhere. Prepared entries expire in 30 minutes. Only uploaded documents can wait for approval. | B31, B32, B44–B46 | B16, B27 |
| B23 | **Batch (lot) hold**: hold state with reason, who released it and when; stock checks leave held lots out for "needs Yashan" customers; ship step warns, notifies Michael and blocks until he approves. | A3-02.5-10, A3-02.5-12, A3-02.5-15, A6-05.3-05, A6-05.4-07, A7-06.2-03, A8-06.2-02 | Lots are only active or merged. An override batch ships with no warning. | B02 | B24, B18, B01 (owner proof), B27. Owner: how he approves (open item). |
| B24 | **"Needs Yashan oats" mark on customers**, and an explicit product flag instead of guessing from brand. | A3-02.5-09 | Product side inferred from brand/tier. No customer field. | B23 | — |
| B25 | **Yashan season setting** (owner sets start and end each year); outside it, oats orders and receipts are Yashan automatically. | A3-02.5-06, A3-02.5-07 | No season anywhere. | B04, B42, B43 | Owner: season dates (open item). |
| B26 | **Ingredient staging record**: what Arturo set out (ingredient, lot, lb, date, who), a staged list that carries leftovers, "returned to storage". | A4-03.1-02, A4-03.1-05, A4-03.2-01, A4-03.2-02, A3-02.4-06 | No staging at all (no table, screen or endpoint). Make offers every lot on the books. | B06, B40, B41, B43, B55–B57 | Owner/Arturo: supplier lot or CNS lot at staging (open item). |
| B27 | **Sales order status rework**: Draft, Open, Ready, Ready short, Shipped, Cancelled, replacing the three overlapping status systems and the tick box. Clean up the 85 orders that are fully shipped but still open. | A6-05.5-01 | `state`, legacy `status`, derived fulfilment and a Ready tick all overlap. | B11, B22, B28, B51, B65–B71 | Owner decision on the 85 old orders. |
| B28 | **Pallet entry** (Arturo or backup: per pallet, product, label date, case count), compared to the order with "fix" or "confirm going out short". | A6-05.4-02, A6-05.4-03, A6-05.4-04, A5-04.4-05 | None. Only the ship entry records what left. | B11, B13, B54, B65, B67, B69 | B27 |
| B29 | **CNS bill of lading document (2 copies) and a print record** (order, documents, version, printed at/by). | A7-06.1-01, A7-06.1-08, A7-06.1-06 (record part) | No BOL document anywhere; the slip PDF writes nothing when printed. | B13, B69, B70 | B28. Owner: what each document must show (open item). |
| B30 | **Count correction entry**: Arturo enters the counted amount; FL stores expected, counted, difference, who and when. | A4-03.3-02 | Adjust takes a change in lb, one lot at a time. | B57, B58 | — |

## 3. Everything else, by area

### Purchasing and shortage requests
| # | Build item | Findings covered | Needs |
|---|---|---|---|
| B31 | Dictated orders (ChatGPT, and a Claude path) saved as **draft** purchase orders, accepting unclear supplier or product text. | A1-01.1-04, A8-01.1-01 | B16, B22 |
| B32 | "Drafts to clean up" list for Luz, with finish and approve. | A1-01.1-05, A8-01.1-02 | B22, B18 |
| B33 | Shortage requests: "Report shortage" on Arturo's floor screen, saved under the signed-in person; orderer per item (Luz or Michael) defaulted onto each request; instant notice to the orderer; 1-day reminder if not ordered; duplicate warning against open requests and orders (still savable). | A1-01.2-01, A1-01.2-02, A1-01.2-03, A1-01.2-04, A1-01.2-06, A8-01.2-01, A8-01.2-02 | B16, B18, B20. Orderer list waits on the parked item-by-item session. |
| B34 | Printable purchase order made from an FL order. | A1-01.1-02, A8-01.1-03 | B16 |
| B35 | QuickBooks connection: bring QuickBooks POs into FL (and later items, prices, invoicing notices). Until then, upload-and-extract stays. | A8-FND-11, A1-01.1-03, A8-01.1-04 | B16. Owner go-ahead and Intuit app review. |
| B36 | Expected deliveries on Arturo's floor screen. Per-item low-stock levels to replace the fixed 100 lb view. | A1-01.1-10, A1-01.1-06 | B16. Low-stock levels need accurate counts (03.3). |

### Receiving and lot numbers
| # | Build item | Findings covered | Needs |
|---|---|---|---|
| B37 | Unmatched delivery: BOL photo required (photo type defaults to BOL), and Luz notified with the details and photo. | A2-02.1-03, A2-02.1-04, A2-02.1-06, A8-02.1-02 | B17, B18, B19 |
| B38 | Look up a delivery by BOL / paperwork number (tracing fallback when a lot number was missed). | A2-02.3-02 | B19 helps |

### Coconut containers
| # | Build item | Findings covered | Needs |
|---|---|---|---|
| B39 | Luz pre-enters the container from advance paperwork (supplier lots, bag counts); Arturo only confirms arrival. | A3-02.4-02, A3-02.4-03 | B16, B17, B21 |
| B40 | Record the supplier lot number with each coconut use (read at staging), and narrow the supplier-lot recall to the batches that used it. Older container first when a lot number is in two containers. | A3-02.4-04, A3-02.4-05 | B26, B21. Owner: how this combines with "first staged, first used". |
| B41 | Bag not on the list: type it at staging, save, note to Arturo. Warn when more bags of a lot are used than arrived. | A3-02.4-07, A3-02.4-08, A8-02.4-01 | B26, B18, B39. Owner: does this still apply after 03.1 (open item)? |

### Yashan oats
| # | Build item | Findings covered | Needs |
|---|---|---|---|
| B42 | Delivery takes its Yashan/regular mark from the order; unmatched = "not confirmed" = regular until Luz matches it; receive screen **tells** Arturo YASHAN or REGULAR in season (plus a separate-area reminder). | A3-02.5-01, A3-02.5-02, A3-02.5-03, A3-02.5-04, A3-02.5-05 | B16, B17, B25. **Conflicts with open PR #253**, which makes Arturo choose at the dock with no "not confirmed" state. Owner should settle this before #253 merges. |
| B43 | For Yashan products, count only staged Yashan lots as used. | A3-02.5-14, A4-03.2-04 | B26, B25 |

### Customer orders
| # | Build item | Findings covered | Needs |
|---|---|---|---|
| B44 | Dictated orders (FL Assistant) become drafts, not committed orders. | A6-05.1-01, A6-05.1-02 | B22 |
| B45 | Draft not finished after 1 day reminds Luz; after 2 days Michael too. | A6-05.1-10, A8-05.1-04 | B22, B18, B20 |
| B46 | Email intake: a forwarding address; the AI reads the email and marks unclear fields "needs review" (no guessing); the original message stays attached to every order; a phone-order note. | A6-05.1-06, A6-05.1-07, A6-05.1-11, A6-05.1-12, A8-05.1-05 | B22. New inbound-email service. |
| B47 | Customer emails FL writes and Luz sends with one click: order confirmation and "ready for pickup". | A6-05.1-08, A6-05.5-07, A8-05.1-03, A8-05.5-02 | B18 |
| B48 | Wider duplicate warning: same customer + same products around the same date wanted (not only exact lines within 24 h). | A6-05.1-09 | — |
| B49 | Order name "Customer, date wanted, order N" with a short number and the customer PO in the list. | A6-05.2-02 | — |
| B50 | Orders screen: late rows highlighted; one search across customer, product, order number and PO, including shipped orders; product and date-range filters. | A6-05.2-03, A6-05.2-04, A6-05.2-05 | — |
| B51 | "Enough stock" / "short" words beside every Open order, updating by itself. | A6-05.5-02 | B27 |
| B52 | "To make" screen per product (total short, earliest date, include part-shipped orders) with ingredient shortfalls and the next expected delivery date. | A6-05.3-03, A6-05.3-06 | B16 for delivery dates |
| B53 | Pick sheet print: order name, products, quantities, no prices, "pallet __ of __". | A6-05.4-01, A6-05.4-05 | B49 |
| B54 | Ship/pick lot list shows and searches the supplier lot number for products sold in the supplier's bag (crumb bags). | A5-04.5-07, A6-05.4-08 | B28 for the picking entry |

### Production
| # | Build item | Findings covered | Needs |
|---|---|---|---|
| B55 | Make offers only staged lots, oldest staged first; coconut handled through staging. | A4-03.1-03, A4-03.1-07, A4-03.1-09 | B26 |
| B56 | Substitute detection: formula ingredient not staged but another item is → show it and ask Arturo to confirm the swap. | A4-03.1-10 | B26 |
| B57 | Weekly count screen of the staging area: expected amounts shown, Arturo enters only differences. Past-day staging entry for unplanned runs. | A4-03.1-11, A4-03.4-03 | B26, B30 |
| B58 | "Count differences" list (not reviewed / reviewed by Arturo or Michael); from a correction, show every batch that used that ingredient since the previous count; flag the same ingredient off three counts in a row. | A4-03.3-04, A4-03.3-05, A4-03.3-08 | B30 |
| B59 | Email Michael for a difference over 10% (today only over 500 lb). | A4-03.3-07, A8-03.3-01 | Owner: 10% of what (open item). |
| B60 | No LATE_ENTRY mark or owner notice for a Make recorded late under the unplanned-run procedure. | A4-03.4-04 | Owner first: LATE_ENTRY applies to every action. |

### Packing
| # | Build item | Findings covered | Needs |
|---|---|---|---|
| B61 | Batch lot code follows the baking (production) date, not the entry time, or a typed date code is checked against it. | A5-04.1-07 | — |
| B62 | Bulk case pack by baking date: Arturo picks the date, FL finds that day's batch lot, and the case lot keeps the same code (FIFO no longer the default; warn on a different typed code). | A5-04.2-03 | B61 |
| B63 | Pouch packing lot per product + packing date, linked to every listed baking date; separate printed best-by field; "some pouches have no date" checkbox; lookup by printed date. | A5-04.3-01, A5-04.3-04, A5-04.4-02, A5-04.4-04, A5-04.4-06 | B07. Arturo: what the pouch machine prints (open item). |
| B64 | Graham crumb repack: bags emptied per delivery and cases packed; FL shows the loss; case lot follows the repack-date stamp. | A5-04.5-03, A5-04.5-05 | B07. **Tentative card**: wait until Michael confirms the stamp. |

### Order readiness and shipping
| # | Build item | Findings covered | Needs |
|---|---|---|---|
| B65 | "Ready, short": shows what is missing, Luz notified; nothing printed until Luz chooses "ship as it is", then Arturo is told to print. | A6-05.5-04, A7-06.1-07, A8-06.1-01 | B27, B28, B18 |
| B66 | Order notices: Luz when an order is Ready, Ready short, or cannot be filled by its date; Arturo when Luz changes a Ready order (back to Open, redo the pallet) or cancels one (put stock back); Luz reminded after 3 working days as Ready. | A6-05.3-04, A6-05.5-06, A6-05.5-08, A6-05.5-09, A6-05.5-10, A8-05.3-01, A8-05.5-01, A8-05.5-03, A8-05.5-04 | B27, B18, B20 |
| B67 | From Ready, the order's pallet cases stop counting as free stock. | A6-05.3-08, A7-06.2-05 | B11, B28 |
| B68 | Ship short: the part left behind becomes its own Open order and Luz is notified. | A6-05.5-05, A7-06.2-07, A8-06.2-04 | B27, B18 |
| B69 | Print prompt when an order becomes Ready; print time on every document; a changed order cannot be marked Shipped until new documents are printed; correct the pallet entry at the door and reprint. | A7-06.1-03, A7-06.1-05, A7-06.1-06, A7-06.2-06 | B29, B27, B28 |
| B70 | "No signed copy" choice with a note (order still marked Shipped, Luz notified); record which document was signed (BOL, pickup receipt, packing slip) and let those photo kinds complete the proof; room for the driver's own BOL. | A7-06.2-10, A7-06.1-09, A8-06.2-05 | B19, B18, B29. Owner: how this combines with the 2026-11-26 no-BOL rule. |
| B71 | End-of-day list of Ready orders for Arturo: "still in the ready area" or "Shipped", with a record of the check. | A7-06.2-08 | B27 |
| B72 | Notice to Luz on every Shipped with what really shipped, to invoice in QuickBooks. | A7-06.2-11, A8-06.2-06 | B18 (B35 later) |
| B73 | Text-message channel, only if Michael chooses texts over email for notices. | A8-FND-03 | B15, B18 |

## Follow-ups found in review (added 2026-12-08)

| # | What to build | Source | Needs | Notes |
|---|---|---|---|---|
| B74 | **Yashan oats short in a Sunshine/Setton batch.** When some Yashan oats are in stock but not enough, FL books the rest as a shortage on the Yashan lot instead of using regular oats for the rest and putting the batch on hold. It should take what Yashan stock there is, use regular oats for the remainder, and hold the batch as for wrong oats (card 02.5). | Independent review of PR #258 (pre-existing gap) | B02 (#258) | Not fixed in #258 by decision. Today the hold applies only when **no** Yashan oats are in stock (NONE_IN_STOCK) or a regular lot is picked. |
| B75 | **Make screen: say why it suggests regular oats.** A Sunshine/Setton batch already draws Yashan oats first when any are in stock; it falls back to regular (and holds the batch) only when none are. The screen should say "No Yashan oats in stock" next to the regular suggestion. | Owner staging test 2026-12-08, item 4 | B02 (#258) | Rechecked on the PR 272 preview code: Yashan-first works; the staging test had no Yashan in stock. |
| B76 | **Hold release: refuse a short note at Review, on screen.** A note under 5 characters ("ok") passes Review and is refused only at Confirm, with the message off screen. | Owner staging test 2026-12-08, item 5 | B02 (#258) | |
| B77 | **Release receipt shows the typed note.** | Owner staging test 2026-12-08, item 6 | B02 (#258) | The note is stored (resolution note and hold record); the receipt does not print it. |
| B78 | **One spelling for kosher oats: Yoshon or Yashan.** Screens and messages mix both. | Owner staging test 2026-12-08, item 7 | Owner decided 2026-12-08: **Yoshon** everywhere. Done on screens and messages in PR 258 (b207454) and PR 264 (59c1a25); code names unchanged. | Done |
| B79 | **Receipt wording after saving.** A held batch's receipt still shows the draft warning "will be saved and put ON HOLD"; after saving it should read "Saved and ON HOLD". | Owner staging test 2026-12-08, item 8 | B02 (#258) | |
| B80 | **Undo a hold release.** A release is final by design (holds are evidence and cannot be edited or deleted), but there is no way to put a lot back on hold if it was released by mistake. Add "Put back on hold" (owner only, with a note) as a new record. | Owner staging test 2026-12-08, item 9 | B02 (#258) | Owner to confirm. |
| B81 | **Yoshon receipts confirmed against the BOL photo.** Every oats receipt marked Yoshon waits for Luz or Michael to confirm it against the bill of lading photo before Sunshine/Setton can use the lot; the BOL photo is required on every oats receipt. | Owner 2026-12-08 | PR #253 live, B05 | After #253 goes live. Owner decided 2026-12-08: Arturo picks Regular/Yoshon at the dock. |

## Open PRs and this list

- **#253 (Yoshon receiving)** conflicts with card 02.5 as decided: it puts the Yashan/regular choice on Arturo at the dock (the option Michael did not choose), removes any "not confirmed" path, and keeps the rule that reserves Yashan oats (B03, B42). It also suggests the BOL shows the mark, which contradicts Michael's statement. Worth settling with Michael before #253 merges. It changes no other finding.
- **#254 (held kosher Make screen)** changes how the older extra-kosher approval hold is shown. No finding changes.
- **#255 (owner email for held kosher entries, migration 104)** still emails only the owner list, but makes the alert outbox accept a non-transaction subject. That is a useful first step for B18.

## Owner decisions that block building (from the open items, deduplicated)

1. Who the backup person is, and Miriam's role (B15, B01).
2. Notices by text or by email (B18, B73), and who orders each item (B33).
3. Which fields a purchase order must have (B16).
4. Required photo: packing slip or BOL; what to do when a delivery has no paperwork (B19, B37).
5. How Michael gives his approval for a held Yashan order (B23).
6. Yashan season dates, and whether the dock or the order sets the mark given PR #253 (B25, B42).
7. Supplier lot or CNS lot at staging; how "older container first" combines with "first staged, first used"; whether the coconut bag notes still apply after 03.1 (B26, B40, B41).
8. Confirm the reversals of deliberate behaviour: B01, B02, B03, B06, B09, B60.
9. What the pouch machine prints, and what is stamped on repacked crumb cases (B63, B64).
10. What each shipping document must show; how "no signed copy" fits the 2026-11-26 no-BOL rule (B29, B70).
11. The 85 fully shipped orders still open (B27).
12. The three receiving gaps never discussed: free-text paperwork number, lot-code date is the entry date, lot code can be typed over (Audit 2 open items).
