# Saved from pull requests closed on December 15, 2026

Pull requests 127, 32 and 91 were closed without merging. These are the parts still worth keeping. The useful part of pull request 29, version 1.0 of the traceability rulebook, is in [its own file](traceability/FACTORY_LEDGER_TRACEABILITY_RULEBOOK.md).

## From pull request 127: proxy trust, before changing sign-in limits

**Where it stands (checked December 15, 2026):** the setting `FORWARDED_ALLOW_IPS` is not set on the production service `FastAPI`. The server may therefore see every device as one address. This concerns sign-in with a personal key, not the four name buttons.

- `key_sessions.py` counts sign-in tries by the address the server sees: 10 tries a minute and 5 failures in 15 minutes for each address, and 50 failures an hour in total. If all devices share one address, 5 wrong tries on one device can stop key sign-in on all of them for up to 15 minutes.
- The code does not trust forwarded addresses by itself, on purpose. Uvicorn decides that, using `FORWARDED_ALLOW_IPS`.
- `FORWARDED_ALLOW_IPS=*` trusts every caller. It is acceptable only after someone has checked and written down all of this:
  1. public traffic reaches the server only through Railway's edge;
  2. a caller cannot choose its own address by sending forwarding headers;
  3. there is no direct, private or TCP path to the server that skips the edge, including from other services in the same Railway project;
  4. the real start command has proxy headers on and does not override the allowed list.
- Do not work out a fixed Railway address from one observed address.
- If any of this cannot be shown, stop: it needs its own design.
- The repository pins Uvicorn 0.24.0. Check that version's behavior, not a newer one's.

Links: [Uvicorn proxy guidance](https://www.uvicorn.org/deployment/), [Railway public networking](https://docs.railway.com/networking/public-networking/specs-and-limits). The plan's settings checker was not kept. It is in the closed pull request.

## From pull request 32: two screen findings, not fixed yet

Found on the live dashboard on September 8, 2026. Both were still in the code on December 15, 2026.

| Number | What happens | Where | Proposed fix |
|---|---|---|---|
| VA-001 | In dark mode, pointing at a blue button turns it light blue (`#60a5fa`) with white text. Contrast is 2.54 to 1; the rule is at least 4.5 to 1. | `--primary-hover` in `dashboard/dashboard.css`, used by `.btn-refresh:hover` | A darker hover color, checked in both themes |
| VA-002 | The panels on the Activity page start open, but the first click on a panel's title does nothing. The second click closes it. | `expandedPanels` in `dashboard/dashboard.js` starts empty while `index.html` draws the panels open | Start `expandedPanels` from what the page shows |

## From pull request 91: Dutch supplier cleanup of October 8, 2026

**It was done on staging and production on October 8, 2026 (7:54 PM New York time), and main had no record of it.** Checked again on production on December 15, 2026: the six suppliers and the four search names below are as described.

Michael's decision: there are two real companies.

| Keep | Short code | Switched off, now part of it |
|---|---|---|
| 13 Dutch Gold Honey | `DUTG` | 12 Dutch Gold |
| 16 Dutch Valley Foods | `DUTV` | 11 DUTC Valley (a typing mistake), 14 Dutch Valley, 15 Dutch Valley Food Dist. |

- The four duplicates were switched off, not deleted. No production record pointed to them, so none was moved.
- Searching for an old name finds the company that was kept.
- Old lot codes starting with `DUTC`, and supplier names typed as free text, were left as they were.
- **Do not apply migration 066 from that pull request.** It would give permanent short codes to other supplier names that are still duplicated: A1, Essex, Euro, Jack's, Phildesco, JOEL and New England. Those need Michael's decision first.
- Switching suppliers 11, 12, 14 or 15 back on, or deleting the search names, brings the duplicates back.

The script as it was run. It is a record: **do not run it again.**

```sql
-- Supplier cleanup — Dutch rows only (Michael's decision, 2026-10-08).
-- Two real companies: 13 Dutch Gold Honey (DUTG) and 16 Dutch Valley Foods (DUTV).
--   12 Dutch Gold                      → 13
--   11 DUTC Valley (typo), 14 Dutch Valley, 15 Dutch Valley Food Dist. → 16
-- Merge = repoint every FK reference to the canonical id, then DEACTIVATE the
-- duplicate (never delete), and add exact-match search aliases old name → canonical. Historical lot codes (e.g. "DUTC…") and free-text
-- supplier names are left unchanged. Run as table owner, ON_ERROR_STOP, in ONE
-- transaction; psql prints the UPDATE counts per statement:
--   psql "$URL" -v ON_ERROR_STOP=1 -X -f scripts/supplier_cleanup_dutch_2026_10_08.sql
-- Safe on both staging (which already carries auto labels from an earlier 066
-- build — DUTB/DUTF are replaced by the explicit codes, labels on the
-- deactivated rows are cleared) and production (labels are NULL today).
-- If ANY lots/transactions row references a duplicate, the immutable/append-only
-- triggers abort the transaction — that is intended: stop and re-plan.
BEGIN;
SET LOCAL lock_timeout = '5s';
SET LOCAL statement_timeout = '60s';
SET LOCAL search_path = public;

-- 0. Guard: ids and names must match the catalog this plan was written against.
DO $$ BEGIN
    IF (SELECT count(*) FROM suppliers WHERE (id, name) IN (
            (11,'DUTC Valley'), (12,'Dutch Gold'), (13,'Dutch Gold Honey'),
            (14,'Dutch Valley'), (15,'Dutch Valley Food Dist.'), (16,'Dutch Valley Foods'))) <> 6 THEN
        RAISE EXCEPTION 'Dutch supplier ids/names differ from the 2026-10-08 plan; re-run the dry-run';
    END IF;
    IF EXISTS (SELECT 1 FROM suppliers WHERE short_code IN ('DUTG','DUTV') AND id NOT IN (13,16)) THEN
        RAISE EXCEPTION 'DUTG/DUTV already held by another supplier';
    END IF;
END $$;

-- 1. Repoint references: duplicate → canonical (every table with an FK to suppliers.id).
UPDATE lot_supplier_codes       SET supplier_id = 13 WHERE supplier_id = 12;
UPDATE lot_supplier_codes       SET supplier_id = 16 WHERE supplier_id IN (11,14,15);
UPDATE expected_receipts        SET supplier_id = 13 WHERE supplier_id = 12;
UPDATE expected_receipts        SET supplier_id = 16 WHERE supplier_id IN (11,14,15);
UPDATE supplier_product_aliases SET supplier_id = 13 WHERE supplier_id = 12;
UPDATE supplier_product_aliases SET supplier_id = 16 WHERE supplier_id IN (11,14,15);
UPDATE search_aliases           SET supplier_id = 13 WHERE supplier_id = 12;
UPDATE search_aliases           SET supplier_id = 16 WHERE supplier_id IN (11,14,15);
UPDATE transactions             SET supplier_id = 13 WHERE supplier_id = 12;        -- append-only trigger: aborts if any row
UPDATE transactions             SET supplier_id = 16 WHERE supplier_id IN (11,14,15);
UPDATE lots                     SET supplier_id = 13 WHERE supplier_id = 12;        -- immutable trigger: aborts if any row
UPDATE lots                     SET supplier_id = 16 WHERE supplier_id IN (11,14,15);

-- 2. Deactivate the duplicates (never delete); clear any auto label they carry.
UPDATE suppliers SET active = false, short_code = NULL WHERE id IN (11,12,14,15);

-- 3. Explicit labels for the two real companies (066 never overwrites these).
UPDATE suppliers SET short_code = 'DUTG' WHERE id = 13;
UPDATE suppliers SET short_code = 'DUTV' WHERE id = 16;

-- 3b. Exact-match search aliases (kind='supplier', used by /resolve as tier 'alias';
--     receive still resolves by supplier name only). Idempotent via the unique index.
INSERT INTO search_aliases (kind, alias, supplier_id) VALUES
    ('supplier', 'Dutch Gold',              13),
    ('supplier', 'Dutch Valley',            16),
    ('supplier', 'Dutch Valley Food Dist.', 16),
    ('supplier', 'DUTC Valley',             16)
ON CONFLICT DO NOTHING;

-- 4. Verify: zero remaining references to the deactivated ids, labels + aliases in place.
DO $$ DECLARE remaining integer; BEGIN
    SELECT (SELECT count(*) FROM lots                     WHERE supplier_id IN (11,12,14,15))
         + (SELECT count(*) FROM transactions             WHERE supplier_id IN (11,12,14,15))
         + (SELECT count(*) FROM lot_supplier_codes       WHERE supplier_id IN (11,12,14,15))
         + (SELECT count(*) FROM expected_receipts        WHERE supplier_id IN (11,12,14,15))
         + (SELECT count(*) FROM supplier_product_aliases WHERE supplier_id IN (11,12,14,15))
         + (SELECT count(*) FROM search_aliases           WHERE supplier_id IN (11,12,14,15))
      INTO remaining;
    IF remaining <> 0 THEN RAISE EXCEPTION '% references to deactivated Dutch suppliers remain', remaining; END IF;
    IF (SELECT count(*) FROM suppliers WHERE id IN (11,12,14,15) AND NOT active AND short_code IS NULL) <> 4
       OR (SELECT short_code FROM suppliers WHERE id = 13) <> 'DUTG'
       OR (SELECT short_code FROM suppliers WHERE id = 16) <> 'DUTV' THEN
        RAISE EXCEPTION 'Dutch supplier end state not as planned';
    END IF;
    IF (SELECT count(*) FROM search_aliases WHERE kind='supplier' AND active
            AND ((supplier_id=13 AND alias_norm='dutch gold')
              OR (supplier_id=16 AND alias_norm IN ('dutch valley','dutch valley food dist.','dutc valley')))) <> 4 THEN
        RAISE EXCEPTION 'Dutch supplier search aliases missing';
    END IF;
END $$;
SELECT id, name, active, short_code FROM suppliers WHERE id IN (11,12,13,14,15,16) ORDER BY id;
COMMIT;
```
