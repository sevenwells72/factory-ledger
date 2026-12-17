# Factory Ledger master tracker

The one list of everything left to finish. The 81 requirements come from the December 3 requirements review (`docs/audits/build-list.md`, pull request 256). Board cards point to rows here.

**Status on 2026-12-17, 4:30 PM New York time.** First pass by Claude from the code history, the waiting pull requests and the live database (read-only). Rows marked *to confirm* have not been proven line by line.

## Totals

| Status | Count |
|---|---|
| LIVE | 38 |
| BUILT, WAITING | 9 |
| PARTLY BUILT | 11 |
| NOT STARTED | 21 |
| REPLACED | 2 |
| **All** | **81** |

Status words: LIVE = on the live system. BUILT, WAITING = finished and reviewed, not yet released. PARTLY BUILT = some of it is live. NOT STARTED = nothing built. REPLACED = a later decision by Michael took its place.

No requirement is dropped or made optional without Michael's approval. "Deferred" is only ever a recommendation until he says yes.

## The 81 requirements

| No. | Requirement | Status | Where | Lane | Note |
|---|---|---|---|---|---|
| B01 | Make "who you are" and "who can see what" real | PARTLY BUILT |  | Small items | Arturo is view-only on orders and the weekly view is owner-only. Stronger sign-in conflicts with the four-name-buttons decision of 2026-11-03. OWNER DECISION |
| B02 | Wrong oats in a Sunshine/Setton batch: save it, hold it, tell Michael at once instead of refusing it (also when... | LIVE | pull request 258 |  |  |
| B03 | Let regular batches use any oats | LIVE | pull request 260 |  |  |
| B04 | End of Yashan season releases regular oats for Sunshine/Setton | LIVE | pull request 264 |  |  |
| B05 | Signed-BOL photo required before "Shipped", on every ship route, with a set choice "no signed copy" plus a note | LIVE | pull requests 266 and 291 |  |  |
| B06 | Make cannot be finished when more was used than staged until the missing ingredient and lot are added | REPLACED | decision of 2026-12-09 |  | A Make that uses more than Factory Ledger shows still saves and opens a shortage |
| B07 | Pouch and crumb packs list baking dates or deliveries with no pounds per lot | LIVE | pull request 269 |  |  |
| B08 | One receipt per delivery: one paperwork number, one photo, one unmatched mark; one CNS lot per product line | BUILT, WAITING | pull request 354 (database change 123) |  |  |
| B09 | "No supplier lot number found" is accepted with no chase | LIVE | pull request 320 |  |  |
| B10 | Count correction reason is required and typed in Arturo's own words | LIVE | pull request 271 |  |  |
| B11 | "Ready" is set by Arturo's matching pallet entry (or his "going out short" confirmation), not a tick box | NOT STARTED |  | Pallets | Needs B28 |
| B12 | Nothing is set aside for an order before picking | LIVE | pull request 321 |  |  |
| B13 | Packing list (and BOL) made from the pallet entry, with "ordered" and "shipped" columns | NOT STARTED |  | Pallets | Needs B28 |
| B14 | Shortage request shows "ordered" and closes by itself when the linked delivery is received | LIVE | pull request 311 and the 8 AM job |  |  |
| B15 | Person roster that can change without code: add the backup person (floor role); decide Miriam's role; store... | PARTLY BUILT |  | Small items | Emails are stored for notices. The backup floor person is not named yet. WAITING ON MICHAEL / ARTURO |
| B16 | Purchase order record: supplier, who placed it and how (email, text, phone), PO number, date wanted, several... | BUILT, WAITING | pull request 353 (database change 122) |  |  |
| B17 | Link a delivery to an order after it is received, and mark unmatched deliveries | LIVE | pull request 291 |  |  |
| B18 | Notification service: one outbox for any subject (order, delivery, request, batch), any kind, sent to a named... | LIVE | pull request 288 |  |  |
| B19 | Required-photo mode with set choices: a record cannot be saved without its photo, or a set choice ("no signed... | LIVE | pull requests 266 and 291 |  |  |
| B20 | Reminder scheduler: give requests, drafts and orders a due time, and have the scheduled job send reminder... | LIVE | pull request 311 and the 8 AM job |  |  |
| B21 | Several supplier lot numbers on one CNS lot from the Receive screen ("add another supplier lot" rows; show the... | LIVE | pull request 325 |  |  |
| B22 | Draft state for purchase orders and sales orders, with a "needs details" list | BUILT, WAITING | pull request 351 (database change 121) |  | B47 customer emails stay switched off until Michael decides |
| B23 | Batch (lot) hold: hold state with reason, who released it and when; stock checks leave held lots out for "needs... | LIVE | pull requests 258 and 338 |  |  |
| B24 | "Needs Yashan oats" mark on customers, and an explicit product flag instead of guessing from brand | PARTLY BUILT |  | Small items | Works today by customer name and product setting. Explicit marks on customer and product decided on card 02.5 (2026-12-03). Ready to build |
| B25 | Yashan season setting (owner sets start and end each year); outside it, oats orders and receipts are Yashan... | LIVE | pull request 264 |  |  |
| B26 | Ingredient staging record: what Arturo set out (ingredient, lot, lb, date, who), a staged list that carries... | NOT STARTED |  | Staging | FOUNDATION for B40, B41, B43, B55, B56, B57 |
| B27 | Sales order status rework: Draft, Open, Ready, Ready short, Shipped, Cancelled, replacing the three overlapping... | PARTLY BUILT |  | Pallets | Order close, reopen and line cancel are live. The single status set with 'Ready, short' is not built |
| B28 | Pallet entry (Arturo or backup: per pallet, product, label date, case count), compared to the order with "fix"... | NOT STARTED |  | Pallets | FOUNDATION for B11, B13, B29, B65, B67, B69. Pallet tags (board card A39) wait on Arturo |
| B29 | CNS bill of lading document (2 copies) and a print record (order, documents, version, printed at/by) | NOT STARTED |  | Pallets | Needs B28 |
| B30 | Count correction entry: Arturo enters the counted amount; FL stores expected, counted, difference, who and when | LIVE | pull request 328 |  | B58: the 'same ingredient off three counts' flag is to confirm |
| B31 | Dictated orders (ChatGPT, and a Claude path) saved as draft purchase orders, accepting unclear supplier or... | NOT STARTED |  | Order intake | Needs B16 and B22 live first |
| B32 | "Drafts to clean up" list for Luz, with finish and approve | BUILT, WAITING | pull request 353 (database change 122) |  |  |
| B33 | Shortage requests: "Report shortage" on Arturo's floor screen, saved under the signed-in person; orderer per... | LIVE | pull request 311 and the 8 AM job |  |  |
| B34 | Printable purchase order made from an FL order | BUILT, WAITING | pull request 353 (database change 122) |  |  |
| B35 | QuickBooks connection: bring QuickBooks POs into FL (and later items, prices, invoicing notices) | NOT STARTED |  | Order intake | Blocked outside the code: Intuit production keys need the compliance form |
| B36 | Expected deliveries on Arturo's floor screen | PARTLY BUILT | pull request 325 | Small items | Expected deliveries are live. Decided by Michael 2026-12-17: Arturo proposes a low-stock amount per item and Michael approves the list. WAITING ON ARTURO |
| B37 | Unmatched delivery: BOL photo required (photo type defaults to BOL), and Luz notified with the details and photo | LIVE | pull request 291 |  |  |
| B38 | Look up a delivery by BOL / paperwork number (tracing fallback when a lot number was missed) | LIVE | pull request 325 |  |  |
| B39 | Luz pre-enters the container from advance paperwork (supplier lots, bag counts); Arturo only confirms arrival | NOT STARTED |  | Staging | Needs B16 (pull request 353) to be live first |
| B40 | Record the supplier lot number with each coconut use (read at staging), and narrow the supplier-lot recall to... | NOT STARTED |  | Staging | Needs B26 |
| B41 | Bag not on the list: type it at staging, save, note to Arturo | NOT STARTED |  | Staging | Needs B26 |
| B42 | Delivery takes its Yashan/regular mark from the order; unmatched = "not confirmed" = regular until Luz matches... | LIVE | pull requests 253 and 284 |  | Live as re-decided on 2026-12-08: Arturo picks Regular or Yoshon at the dock |
| B43 | For Yashan products, count only staged Yashan lots as used | NOT STARTED |  | Staging | Needs B26 |
| B44 | Dictated orders (FL Assistant) become drafts, not committed orders | PARTLY BUILT | part in pull request 351 | Order intake | Drafts are built (351). Dictated orders becoming drafts and the forwarding address are to confirm or not built |
| B45 | Draft not finished after 1 day reminds Luz; after 2 days Michael too | BUILT, WAITING | pull request 351 (database change 121) |  | B47 customer emails stay switched off until Michael decides |
| B46 | Email intake: a forwarding address; the AI reads the email and marks unclear fields "needs review" (no... | PARTLY BUILT | part in pull request 351 | Order intake | Drafts are built (351). Dictated orders becoming drafts and the forwarding address are to confirm or not built |
| B47 | Customer emails FL writes and Luz sends with one click: order confirmation and "ready for pickup" | BUILT, WAITING | pull request 351 (database change 121) |  | B47 customer emails stay switched off until Michael decides |
| B48 | Wider duplicate warning: same customer + same products around the same date wanted (not only exact lines within... | LIVE | pull request 322 |  |  |
| B49 | Order name "Customer, date wanted, order N" with a short number and the customer PO in the list | LIVE | pull request 321 |  |  |
| B50 | Orders screen: late rows highlighted; one search across customer, product, order number and PO, including... | LIVE | pull request 321 |  |  |
| B51 | "Enough stock" / "short" words beside every Open order, updating by itself | LIVE | pull request 324 |  |  |
| B52 | "To make" screen per product (total short, earliest date, include part-shipped orders) with ingredient... | LIVE | pull request 324 |  |  |
| B53 | Pick sheet print: order name, products, quantities, no prices, "pallet __ of __" | LIVE | pull request 323 |  |  |
| B54 | Ship/pick lot list shows and searches the supplier lot number for products sold in the supplier's bag (crumb bags) | PARTLY BUILT |  | Pallets | Supplier lot shows on some ship screens. Search in the pick list is to confirm |
| B55 | Make offers only staged lots, oldest staged first; coconut handled through staging | NOT STARTED |  | Staging | Needs B26 |
| B56 | Substitute detection: formula ingredient not staged but another item is → show it and ask Arturo to confirm the... | NOT STARTED |  | Staging | Needs B26 |
| B57 | Weekly count screen of the staging area: expected amounts shown, Arturo enters only differences | NOT STARTED |  | Staging | Needs B26 |
| B58 | "Count differences" list (not reviewed / reviewed by Arturo or Michael); from a correction, show every batch... | LIVE | pull request 328 |  | B58: the 'same ingredient off three counts' flag is to confirm |
| B59 | Email Michael for a difference over 10% (today only over 500 lb) | PARTLY BUILT |  | Small items | Email over 500 lb is live. The 10 percent rule needs '10 percent of what'. OWNER DECISION |
| B60 | No LATE_ENTRY mark or owner notice for a Make recorded late under the unplanned-run procedure | NOT STARTED |  | Small items | Owner first: the late-entry mark applies to every action today. OWNER DECISION |
| B61 | Batch lot code follows the baking (production) date, not the entry time, or a typed date code is checked against it | LIVE | pull request 326 |  |  |
| B62 | Bulk case pack by baking date: Arturo picks the date, FL finds that day's batch lot, and the case lot keeps the... | LIVE | pull request 326 |  |  |
| B63 | Pouch packing lot per product + packing date, linked to every listed baking date; separate printed best-by... | NOT STARTED |  | Packing | WAITING ON ARTURO: what the pouch machine prints, and what is stamped on repacked crumb cases |
| B64 | Graham crumb repack: bags emptied per delivery and cases packed; FL shows the loss; case lot follows the... | NOT STARTED |  | Packing | WAITING ON ARTURO: what the pouch machine prints, and what is stamped on repacked crumb cases |
| B65 | "Ready, short": shows what is missing, Luz notified; nothing printed until Luz chooses "ship as it is", then... | NOT STARTED |  | Pallets | Needs B28 |
| B66 | Order notices: Luz when an order is Ready, Ready short, or cannot be filled by its date; Arturo when Luz... | PARTLY BUILT | pull request 319 | Pallets | Luz's notices are live. Arturo's notices about a changed Ready order depend on the pallet entry |
| B67 | From Ready, the order's pallet cases stop counting as free stock | NOT STARTED |  | Pallets | Needs B28 |
| B68 | Ship short: the part left behind becomes its own Open order and Luz is notified | BUILT, WAITING | pull request 355 (database change 124) |  |  |
| B69 | Print prompt when an order becomes Ready; print time on every document; a changed order cannot be marked... | NOT STARTED |  | Pallets | Needs B28 |
| B70 | "No signed copy" choice with a note (order still marked Shipped, Luz notified); record which document was... | BUILT, WAITING | pull request 352 (release group 1) |  | The 'No signed copy' part is already live (266); the choice of paper type is waiting |
| B71 | End-of-day list of Ready orders for Arturo: "still in the ready area" or "Shipped", with a record of the check | LIVE | pull request 329 |  |  |
| B72 | Notice to Luz on every Shipped with what really shipped, to invoice in QuickBooks | LIVE | pull request 319 |  |  |
| B73 | Text-message channel, only if Michael chooses texts over email for notices | NOT STARTED |  | Order intake | Only if Michael chooses texts over email |
| B74 | Yashan oats short in a Sunshine/Setton batch | PARTLY BUILT |  | Small items | Decided by Michael 2026-12-17: the shortage stays on the Yoshon oats unless Arturo confirms how much regular oats he really used; then the batch goes on hold and Michael is alerted. Ready to build |
| B75 | Make screen: say why it suggests regular oats | LIVE | pull request 312 |  |  |
| B76 | Hold release: refuse a short note at Review, on screen | LIVE | pull request 312 |  |  |
| B77 | Release receipt shows the typed note | LIVE | pull request 312 |  | Confirmed by Codex on 2026-12-17 |
| B78 | One spelling for kosher oats: Yoshon or Yashan | LIVE | pull request 256 work, live on screens |  |  |
| B79 | Receipt wording after saving | LIVE | pull request 312 |  |  |
| B80 | Undo a hold release | LIVE | pull request 293 |  |  |
| B81 | Yoshon receipts confirmed against the BOL photo | REPLACED | decision of 2026-12-16 (board card A13) |  | No second check of Arturo's Regular or Yoshon choice |

## Board cards still open

| Card | Waiting on |
|---|---|
| A26, A48, A51, A52, A59 | Release group 1 (tonight), then Michael's word to mark them Done |
| A31 | Arturo: recount of coconut lot 6086 and bulk Classic #9 |
| A36 | The correction of Classic #9 after that recount (inventory correction: Michael's yes) |
| A39 | Arturo: pallet tag answer and a test print |
| A56 | Arturo: five short answers |
| A50 | Luz: confirming she receives the emails |

## Lanes for what is left

- **Pallets** (10): B11, B13, B27, B28, B29, B54, B65, B66, B67, B69
- **Staging** (8): B26, B39, B40, B41, B43, B55, B56, B57
- **Small items** (7): B01, B15, B24, B36, B59, B60, B74
- **Packing** (2): B63, B64
- **Order intake** (5): B31, B35, B44, B46, B73

Pallets and Staging do not depend on each other and can be built side by side. Small items can run beside both.

## How to update this file

The session that releases a group changes the rows it released to LIVE in the same pull request. Nobody else edits statuses. New ideas do not get rows here during completion mode; they go to `docs/process/PARKED-IDEAS.md`.

