# G. Standard operating procedures — Factory Ledger

*Updated for the December 17, 2026 releases. The steps for each person are in the guides: [Arturo](03-guide-arturo.md), [Luz and Miriam](04-guide-luz.md), [Michael](05-guide-michael.md).*

## SOP-1: One person, one account, one primary tool

| Person | Account | Primary | Allowed backup |
|---|---|---|---|
| Arturo | Arturo (floor) | Record entry form or FL Assistant | The other of the two |
| Luz and Miriam | Her own office account (Luz, Miriam) | Dashboard + Office screen | FL Assistant |
| Michael | Blubber (owner); the button says Michael | Dashboard | FL Assistant for questions |

- **Tap your own name.** Never record under another person's name.
- On a shared device, change the name when another person takes over.

## SOP-2: Who records what

Each kind of entry has **one owner**. Nobody else records it, so nothing is recorded twice.

| Entry | Records it | Checks it |
|---|---|---|
| Ingredient / supply receipt | **Arturo**, at the dock, with the BOL photo and the PO number | Luz, against the paperwork |
| Granola / coconut batch (make) | **Arturo** | Michael (daily review) |
| Packing | **Arturo** | Michael |
| Shipment | **Arturo**, against the sales order, with a photo of the signed paper or "No signed copy" and what happened | Luz checks what left and invoices it |
| Found / Adjust (discrepancies, counts) | **Arturo** | Michael: an email over 500 lb, and the Week page |
| Sales orders, customers, expected receipts | **Luz or Miriam** | Michael (weekly) |
| Ordered quantity wrong after shipping | **Luz** (or Michael), with a photo of the paperwork and a reason | Michael, by email |
| Delivery that matched no order | **Luz** (or Michael), on Unmatched deliveries | — |
| Voids | The person who made the entry on the same day. Michael handles changed or closed orders and all other cases. | — |
| Approvals, kosher attestations, write-offs | **Michael** only | — |

If the owner of an entry is absent, Michael names a stand-in for the day. The stand-in uses **their own** account.

## SOP-3: Record at the time it happens

- Record within the hour, and always the same day.
- Entries 2–14 days late automatically open an exception for Michael. Entries more than 14 days late need Michael.
- **A receipt number (RCV-, MK-, PK-, SHP-, ADJ-, FND-…) is the only proof something was recorded.** If no number appeared, check "Today's entries" before trying again.

## SOP-4: Read the draft before Record

- Check the product, quantity, lot and supplier lot. Type numbers without commas. Use a period for decimals. Read any refusal before closing it.
- Look at the physical tag of every lot before you confirm it. On Make you tap the lot; where FL asks for the code, type it from the tag, never from the screen.
- **"Possible duplicate"** warning: stop, look at "Today's entries", and only tick and Record if it really is a second event.

### Finish a customer order

Save incomplete requests as drafts. Return through **Needs details**, check for duplicates and record once. Reviewing a confirmation sends no email. Sending is off.

### Receive a purchase

Finish the purchase once for all products from one supplier. Each product gets an expected delivery. At the dock use one receipt and photo per delivery. Add each product, check its lots and record the whole delivery once. Open the individual product before correcting it.

### Record what left

Choose an open order. Select the shipping paper type and enter its number or tick **No number on the paper**. Attach the signed copy or explain why it is missing. For a short first shipment confirm what leaves and stays. Use the linked order for the remainder.

### Undo a shipment

Check the receipt and any balance order. If the original changed or closed, Michael reviews the changes, confirms and types a reason. An untouched balance can be cancelled by the void. If a change blocks the void, stop and check both orders with Michael.

## SOP-5: Supplier lots and traceability

- Every ingredient receipt carries the **supplier lot code** from the label. If there is genuinely none, choose **"No supplier lot number found"** and photograph the label. It is accepted and opens no task.
- Write the FL lot code from the receipt on the pallet tag.
- Unidentified-lot tasks opened before this rule stay on the Exceptions page until Arturo or Michael identifies the lot. If a number turns up later for any other lot, either of them enters it at the bottom of that delivery's receipt page.
- Never assign a supplier lot to a **pooled** lot. The system refuses this anyway.
- **Oats:** the bill of lading says Kosher or Yoshon: choose **Yoshon**. It says neither: choose **Regular**.
- **Wrong oats in a Sunshine or Setton batch:** record what was really used. FL puts the batch ON HOLD, and only Michael releases it.

## SOP-6: Discrepancies and corrections

- **More than expected:** Found, with a photo.
- **Less than expected:** Adjust, and choose where it went. If nobody knows, choose "Count correction — cause unknown".
- **Type the reason in your own words.** FL does not fill it in.
- The correction is recorded right away, whatever its size. One exception: found stock of an extra-kosher product waits for Michael's approval. Over 500 lb, Michael gets an email. A photo is optional.
- Only Arturo and Michael record counts and found stock.
- **Never** "fix" stock by recording a fake receipt, batch or shipment.
- An open shortage must be resolved on the Exceptions page, not covered with a Found entry. The system blocks that anyway.
- When a short lot cannot be counted, "Resolve without count" closes the shortage on a note. It changes no stock, so the lot keeps its book balance (often negative). The closed item stays marked Unverified on the Exceptions page and its receipt for the owner to review.

## SOP-7: Daily close

1. **Arturo, end of shift:**
   - check "Today's entries" against the paperwork;
   - close his exceptions;
   - review **Shift Summary** and report missing entries to Michael. No sign-off is required.
2. **Luz, end of day:**
   - check each shipment receipt and any linked balance order;
   - check purchases and saved orders in **Needs details**;
   - **Unmatched deliveries** is empty, or she knows why not;
   - her "No signed copy" items are closed or waiting for a paper.
3. **Michael, next morning (15 minutes):**
   - refresh stale numbers in **Needs Attention** and open **Dispatch review**;
   - check the nightly practice recall email and follow up on missing links;
   - yesterday's Shift Summary;
   - the Exceptions queue.

## SOP-8: Weekly review (Michael, about 45 minutes)

- the **Week** page: what changed, by whom and why, and the same problem coming back;
- shipped orders vs QuickBooks invoices (with Luz);
- one traceability spot check;
- yields vs recipe.

## SOP-9: Production vs staging

- Work only at **`cns-factory-ledger.netlify.app`**.
- Any other address is the test system: never record real work there.
- The test system shows a red banner "STAGING — test system". If in doubt, ask Michael.

## SOP-10: Chat tools

- **Record only with the dashboard forms or the FL Assistant.** The two ChatGPT assistants can answer questions but can no longer record anything (since November 24, 2026).
- Never paste a key, password or PIN into any chat.
- **If the Assistant is down:**
  1. use the Record entry form;
  2. if Factory Ledger itself is down, write it on paper with the time;
  3. enter it the same day once it's back.

## SOP-11: Changes to the system

- Any change to production settings, GPT configuration, accounts or code needs Michael's explicit approval for that step.
- New accounts and deactivations are owner actions.
- When someone leaves, deactivate their account the same day.

## SOP-12: Desiccated coconut sold as-is (owner decision, 2026-11-10; updated 2026-11-11)

Desiccated coconut that we sell in the supplier's bags is **one item**: the same item is the ingredient and the thing on the order. There is no pack step and no separate "50 LB" product.

- **Items set up this way:** Coconut Flake Desiccated and Coconut Fancy Desiccated are ordered in **50 lb bags** (or in lb), the same way as Graham Cracker Crumbs – 50 LB. **Coconut Medium Desiccated, Coconut Chips Desiccated and Coconut Macaroon Desiccated are ordered and shipped by the pound only**: their bags are not one fixed size (Medium comes in 25 lb and 50 lb bags), so the office types the total pounds (for example three 25 lb bags = 75 lb) and writes the bag sizes in the line note.
- **Office, new order:** choose the coconut item by its ingredient name (for example "Coconut Flake Desiccated"), quantity in **bags** for Flake and Fancy, in **pounds** for Medium, Chips and Macaroon. The old names are archived and no longer appear in search: Desiccated Flake 50 / 55 / 80 LB, Desiccated Fancy Bakers 50 LB, Desiccated Medium Bakers 50 LB, Coconut Chips 25 LB, Desiccated Coconut Chips 25 LB, Desiccated Macaroon Bakers 50 LB, Desiccated Macaroon 55 LB.
- **Floor, shipping:** Record entry → Ship → Sales order. Pick the lot from the list; it is the ingredient lot. Do **not** pack or receive anything first.
- **Never record a receive for stock that is already in the building.** If the Ship screen shows no lots for a line, stop and tell Michael; do not create stock to make the screen work.
- **Packing slip and exports:** they show the ingredient name and its item number, not the old "50 LB" name. QuickBooks keeps its own item; match by customer, order and quantity during the weekly reconciliation.
- **Pooled opening lots** (the Oct 21–22 count lots) are not one supplier lot. Shipping from one is recorded against the pooled lot; do not write a supplier lot on it.
- **Macaroon, one exception:** "Desiccated Macaroon Bakers 25 LB" is still an active item because about 11,375 lb (lot 6086) is recorded on it. Until Michael decides what to do with that stock, **ask Michael before taking a macaroon order** so the order is put on the item that holds the bags being shipped.
- **Flake in a bag that is not 50 lb:** the Flake item takes whole 50 lb bags only. Ask Michael before taking an order for 55 lb or 80 lb flake bags.
- **Still separate items, to be confirmed by Michael:** the "CNS" desiccated items (Flake CNS 25 LB, Macaroon CNS 25 LB, Medium CNS 25 LB and 100 LB). They are treated as products CNS repacks. They have no stock; ask Michael before taking an order for one.
- **Making granola or sweetened coconut** with these ingredients is unchanged.
