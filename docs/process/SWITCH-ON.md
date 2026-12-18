# Switching on pallets and ingredient staging

**Day 0 means code only. Leave all 11 switches off.** The [December 18 pallet release](https://github.com/sevenwells72/factory-ledger/pull/445#issuecomment-7842008614) left 125 and 130–134 off. Reload tabs once. As [reported after release](https://github.com/sevenwells72/factory-ledger/pull/445#issuecomment-7842047588), Ready check and open orders can still show a Pallets link. Until 125 it leads to an unavailable page. Ignore it. With 160–164 off, verify the staging panels stay hidden and Make works as usual.

**Tell Luz and Arturo on Day 0.** “Luz, you’ll see one order status, Ready or Ready short notices, and a weekday email about orders short by their due date. Fully shipped orders leave the Open list and date dots. The first email groups the short orders. After that it’s one per order, repeated every 14 days while short. Pickup drafts are for copying only. Arturo, you can search Ship by the number on the bag.” These changes come with the code. No database switch turns them off. Customer sending stays off.

## How to use this sheet

Follow the days in order, **one switch per day at most**. Start after the code is cleared. Allow a few days with papers before 131, a full week with papers before 134 and a week of staging before 161. Plan 162–164 around the next coconut delivery. If it is later, move those three days together to after the first weekly count. Keep each on a separate day.

Before each change or undo, Michael approves that step, the release team checks the rehearsal and gets **BACKUP OK**. Afterward reload the page and check the result. Use real work or an expressly approved TEST. If there’s no example that day, mark the check pending and watch the first use. Never create a shortage, wrong label or stock change just to test.

**No required change to anyone’s routine** on 132 (optional shortcut) or 164 (automatic check, optional count, Arturo follows up only on a warning). On 134 a correct load proceeds as usual, but a mismatch now stops Record.

## Day 1 · 125 · Enter pallets

**Show Arturo the order and Luz the comparison.** “Open Pallets. For each pallet enter its number, the product, cases or pounds and the date on its label, or choose No date on label. Remove a wrong line with a reason and enter it again. Check what will actually leave.”

**Check** one load against the floor. Luz sees the same totals. Before shipping, the slip shows ORDERED and SHIPPED separately. On Ship, “Fill all remaining quantities” follows the pallets up to the balance. A difference warns until 134. Saving a pallet moves no stock.

**Off** · Disable 125 after its dependent switches. The pallet page goes away and Ship uses the ordinary order quantities.

## Day 2 · 130 · Ready follows the pallets

**Tell Arturo and Luz.** “Arturo, stop ticking Ready. Matching pallets make the order Ready. If it really will leave short, confirm going out short and say why. Luz, check the reason if Ready comes off.”

**Check** that the last matching pallet makes the order Ready and Luz gets one notice. A changed load that no longer matches loses pallet Ready and Luz gets the reason once. Old manual Ready marks stay.

**Off** · Disable 131 first if active, then 130. Check that manual Ready works again. Review already marked orders separately.

## Day 3 · 133 · Print and track shipping papers

**Show Arturo and Luz.** “Print the packing slip and both copies of the CNS bill of lading from Pallets. Type the carrier, check the address and write it in if missing. Keep lot numbers on the slip. Reprint changed papers.”

**Check** the first set against the load, including cases, weights and pallet count. Check the carrier, signatures and print record with name, time and version. Opening the slip can record a print. Printing does not ship.

**Off** · Disable 134 and 131 first if active, then 133. Bill printing and new print records stop. The pallet packing list stays with 125.

## Day 4 · 160 · Record ingredients moved to staging

**Show Arturo on Make. Michael can also record.** “Open Ingredient staging. Match the supplier label and delivery date to the CNS lot on screen. Keep Regular and Yoshon oats separate. Choose Stage or Return to storage, enter pounds and record the movement. Check the oldest staged lot first on Make. Confirm a substitute only if you used it.”

**Check** one move changes staged pounds only. Match the next Make to the lots used and one stock deduction. Nothing staged gives a note. Running out partway opens a shortage. An excess return saves and flags. If staging fails, check the saved Make and follow the panel’s instruction to enter the movement by hand. Never repeat the Make. No backup is assigned.

**Off** · Undo 164, 162 and 161 if active, then 160. Check the panel disappears and ordinary Make works. Reconcile actual staging before restarting.

## Day 5 · 131 · Office decision before printing short

**First prove [#429](https://github.com/sevenwells72/factory-ledger/issues/429) on the release build.** A packing slip alone printed after Ready must qualify just like a bill of lading. Keep 131 off if that case still waits for the office.

**Tell Luz, Michael and Arturo.** “Known short before printing? Arturo confirms short. Luz or Michael, check what’s missing and choose Ship as it is before printing. If a pallet comes off at the door after Ready papers were printed, Arturo corrects the pallets, confirms short, reprints and ships immediately. Don’t wait for the office.”

**Check** that a planned shortage holds printing until the choice, then Arturo gets the print notice. For a door correction, Luz and Michael hear afterward. Verify the remainder opens on its own order. Enter its pallets when built.

**Off** · Disable 131. Confirm a short order can print without office approval.

## Day 6 · 132 · Optional supplier number on Ship

**Tell Arturo.** “You can still use the CNS code on screen. If offered, type the supplier lot exactly as printed. If refused, use Edit entry, prepare again and use the CNS code.”

**Check** one accepted number matches exactly one CNS lot of that product. Pooled or ambiguous numbers cannot confirm. Another unidentified lot rules out the shortcut, even with zero stock. An explicit “No lot on label” is exempt and supplies no number.

**Off** · Disable 132. Check that ordinary confirmation and supplier number search still work.

## Day 7 · 162 · Keep coconut bag labels with staged pounds

**Show Arturo and Michael.** “When staging or returning coconut, copy the supplier lot exactly from the bag or choose No lot on label. Keep different labels separate even on one delivery.”

**Check** staged pounds by label. On the first Make, the recall report must describe first staged, first used as an assumption and include other possible labels of that lot. Never present pooled stock as one verified supplier lot.

**Off** · Undo 164 if active, then 162. Confirm staging continues without the label prompt.

## Day 8 · 163 · Prepare a coconut container before arrival

**Show Luz or Michael, then Arturo.** “On Purchase orders, open Coconut containers. Choose the open purchase, enter the reference, pounds, supplier numbers and bag counts if listed. Save paperwork. Arturo, when the truck arrives, open Review arrival in Receive, check the load and record it once.”

**Check** the waiting container against the papers. Stock is unchanged until arrival. Match the one Receive receipt to the supplier, pounds and labels. The waiting entry should disappear.

**Off** · Undo 164 if active, then 163. Check ordinary Receive is available. Check for an existing receipt before receiving a pending container.

## Day 9 · 164 · Automatic coconut bag check

**Tell Arturo.** “Keep using the bag label. Add the number of bags moved if you know it. If you see a warning, the move is saved. Check the label and count against the papers. Don’t enter the move again.”

**Check** one movement against its container. An unlisted label or more known bags staged than arrived should leave one saved movement and a notice only for Arturo. Unknown counts stay unknown.

**Off** · Undo 164. Confirm the bag count box and new warnings stop while labels and paperwork remain.

## Day 10 · 134 · Require current papers and matching quantities

**Show Arturo.** “If the load changed, reprint the affected papers and tap ‘I printed them again. Check again’. If the quantities disagree, fix Ship or correct the pallets to match the truck. Reprint if needed. No office call for those checks.”

**Check** the first corrected load. Nothing posts while the papers are stale or quantities differ. Check one shipment for exactly what left. Never-printed papers do not trigger reprinting. An order with no pallets skips the quantity comparison.

**Off** · Undo 134. Verify mismatches warn again without stopping Record. Print history stays.

## Day 11 · 161 · Count staging weekly

**Show Arturo and Michael.** “First check every real Make is on the books. Record any missed placement with its actual New York time. Open Weekly count. Count by lot and coconut label. Enter actual pounds and a reason only for differences. Save once. This corrects stock too.”

**Check** the saved count and review list. An unexplained pound missing lowers staged and total stock by one pound each. If Make already took it from stock, check it was not deducted twice. Check highlights above 500 lb or above 10% and at least 25 lb. Above 500 lb Michael also gets the large-correction email. No difference should mean no correction.

**Off** · Undo 161. Check Weekly count disappears and Stage still works. Existing stock corrections stand.

## Undo without losing records

For an unused switch, the release team uses the matching numbered file in [migrations/down](../../migrations/down/) in reverse dependency order. For [pallets #445](https://github.com/sevenwells72/factory-ledger/pull/445), **125, 130, 133, 131 and 132** can refuse undo once used. After use, ask Michael to approve removing only the matching switch marker, verify the feature is off and retain the data. Never force an undo or delete history. **134** removes only its switch. For [staging #431](https://github.com/sevenwells72/factory-ledger/pull/431), the **160–164** undo files switch off even with records present and keep the history. Switching off never reverses a shipment, Make or count.
