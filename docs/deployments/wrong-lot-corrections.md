# Wrong-lot corrections: both lots in one entry (migration 118)

Michael's decisions of 2026-12-16. LIVE since 2026-12-16, 6:05 PM ET (#336, main `c0152b0e`, 118 applied; changelog row 410).

**Gap closed.** "Wrong lot used" on Adjust changed one lot at a time, and the recall search follows only Make, Pack and Ship. A recall on the lot that was really used did not show the batch or shipment.

**Now.** One entry gives the pounds back to the lot recorded by mistake and takes the same pounds from the lot really used. The person may pick the batch or shipment that was recorded wrong, or "Not sure".

| Situation | What FL does |
|---|---|
| Batch or shipment chosen | Recall from either lot names it as CORRECTED, with both lots |
| Not sure | Everything linked to either lot shows as POSSIBLE; review list |
| Other lot not known | Saves one side only (total stock changes by that side, as before); review list, showing the pounds. A note does not close it: it stays until the correction is voided (and entered again with both lots) |
| Really used lot goes below zero | Saves and opens a shortage |
| Regular / Yoshon / kosher status differs, or one lot is on hold | Saves; review list; notice to Michael, who alone closes it. No hold is placed or released |
| Same product, pounds and lot again within 24 hours | Warning only: both sides are already recorded |
| Correction voided | Both sides and the link are undone; the review item closes |
| Corrected batch or shipment voided later | The link becomes "possible" and a review item opens |

The recorded batch or shipment itself is never changed, and nothing that showed before is hidden.

## Release order

1. Verified backup (`BACKUP OK`).
2. Deploy the code. Nothing changes: every new path waits for the marker `118_wrong_lot_corrections`.
3. Apply `migrations/118_wrong_lot_corrections.sql` (needs 096 and 109; does not need 098, which is retired).

## Undo

- **Switch off without losing anything:** `DELETE FROM migration_markers WHERE name='118_wrong_lot_corrections';` The form goes back to one lot at a time. Corrections already recorded stay visible in recall searches.
- **Full undo:** `migrations/down/118_wrong_lot_corrections_down.sql`. It refuses once any correction or review item exists.
