# Automatic hold after a wrong-lot correction (migration 119)

Michael's decisions of 2026-12-16. LIVE since 2026-12-16, 7:30 PM ET (#338, main `00e302f1`, 119 applied; changelog row 412).

**Gap closed.** A wrong-lot correction could say that a Sunshine, Setton Farms or extra-kosher batch used oats that are not marked Yoshon, and nothing stopped that batch from shipping.

**Now.** The correction saves first. The hold is checked after it, on its own, and can never stop, change or undo the correction. Stock never changes.

| The correction says | What goes on hold |
|---|---|
| Batch known, oats really used not marked Yoshon | That batch and everything packed from it: CERTAIN |
| Batch known, other oats lot not known | The same: ONLY POSSIBLE |
| Batch "Not sure" | Every such batch that used the wrongly recorded oats lot and still has stock here, with everything packed from it: ONLY POSSIBLE |
| Batch and other lot both not known | Same as "Not sure" |
| A batch lot, and the batch really used is on hold | The packed lot joins that hold: CERTAIN. With "Not sure", each packed lot that used the wrongly recorded batch lot and still has stock: ONLY POSSIBLE |
| Oats really used marked Yoshon, batch made outside the season, any other product | Nothing |

The season is judged by the day the batch was made.

**How some cases work out**

- When the correction starts from the lot really used, and neither the wrongly recorded lot nor the batch is known, "used the wrongly recorded lot" means every such batch recorded with any other lot of these oats. This reaches the widest.
- A packed lot that joins an existing hold is freed by the one release of that hold. Every other held batch has its own review item and its own release.
- Each correction places its own holds. Two "Not sure" corrections on one batch need two releases.
- A known batch is held even when nothing is left of it. A "possible" batch with nothing left is only listed.
- A known batch that was voided is held too, because its stock comes back if the void is undone. When the void of any other Make or Pack is undone, what it made goes on hold if it used something on hold, or if a "Not sure" correction had passed it over; Michael gets a notice for the second case.
- A production date that was corrected later counts, not the first one.

**Release.** Only Michael, on the review list, with a note and the choice of who is pressing. Voiding the correction or recording a later one releases nothing. Putting a released batch back on hold also covers lots linked to it by a correction whose lots and entry are all known; never "possible" ones.

**Release all holds of one correction** (LIVE since 2026-12-16, 8:02 PM ET; #340, changelog rows 413 and 414). On each held batch of a correction that holds several, Michael's review list has the button "Release all N from this correction". It lists every batch and everything packed from it, asks for one note and who is pressing, and releases exactly that list in one step, or nothing.

- Each batch gets its own release receipt with that note and that choice, as if released on its own.
- Holds placed by another correction or for another reason stay. The list marks a lot that stays on hold because of one.
- When another correction added a packed lot to one of these holds, that batch is listed under "Not released here" and is released on its own.
- If anything joined or left the list after it was opened, nothing is released and the page says to open it again.
- `GET` and `POST /exceptions/{id}/release-all`, owner only. No database change. Undo: put the previous code back; releases stay recorded, and a batch can be put back on hold.

**Telling Michael.** One notice, emailed, for each correction that holds something or has shipments to look at. It takes the place of the "two kinds of lot" and "over 500 lb" emails for that correction, and says both things. Change 119 allows a notice of 100,000 characters, so the email lists every shipment. Shipments are listed with customer, order, date, lot and pounds. Nothing is sent to a customer.

**When the hold fails.** The hold step waits at most about 2 seconds for anything busy. The correction stands. Michael gets an email and a review item saying nothing is on hold. It is tried again after 5 seconds, 1, 5 and 15 minutes, and every night by `scripts/exceptions_sweep.py`. When it saves, Michael gets one more email. `wrong_lot_hold_checks` has one row per checked correction, so a correction with no row at all is found and checked too. The nightly run ends as failed while any is left.

## Release order

1. Verified backup (`BACKUP OK`).
2. Deploy the code. Nothing changes: every new path waits for the marker `119_wrong_lot_holds`.
3. Apply `migrations/119_wrong_lot_holds.sql` (needs 105, 106, 112, 113 and 118) on port 5432 in one transaction.

Only corrections recorded after step 3 are checked. The December 8 entries are not linked and not checked. 098 stays off.

## Undo

- **Switch off without losing anything:** `DELETE FROM migration_markers WHERE name='119_wrong_lot_holds';` New corrections place no hold. Holds already placed stay, still stop shipping and can still be released.
- **Full undo:** `migrations/down/119_wrong_lot_holds_down.sql`. It refuses once any hold, review item or finding exists. The longer limit for notices stays; it refuses nothing.
