-- One-time correction for the pound-pricing fix (owner rule 2026-12-08).
--
-- Order lines entered in pounds on a cased product were saved with
-- amount = cases x price although the price typed was per pound. This sets
-- amount = pounds x price on exactly those lines. Quantities, prices, receipts,
-- inventory and shipments are not touched.
--
-- Run only after the code fix is live, with the owner's approval and a verified
-- backup, on the session pooler (port 5432), never the 6543 pooler:
--   psql "$(cat ~/.config/factory-ledger/db_url)" -v ON_ERROR_STOP=1 -f scripts/fix_lb_priced_amounts_2026_12_08.sql
--
-- Expected (owner-approved list, production preview 2026-12-08 12:24 ET, after
-- the code fix went live): 49 lines on 26 orders, saved total 12,970.94 ->
-- corrected total 198,698.80. The first list (11:45 ET) had 50 lines,
-- 13,019.69 -> 199,917.55; SO-261207-001's coconut line was then edited under
-- the new code, which saved its correct amount, so it is no longer included.
--
-- The script stops without changing anything unless it finds exactly that
-- list: 49 lines with those two totals. With the code fix live the list can
-- only shrink (an edit corrects a line on the spot), so any other result means
-- an order was edited and the owner must approve the new figures first.
-- Re-running it afterwards changes nothing.

BEGIN;

CREATE TEMP TABLE lb_amount_fix ON COMMIT DROP AS
SELECT sol.id AS line_id, so.order_number, sol.quantity_lb, sol.unit_price,
       sol.amount AS saved_amount,
       round((sol.quantity_lb * sol.unit_price)::numeric, 2) AS corrected_amount
FROM sales_order_lines sol
JOIN sales_orders so ON so.id = sol.sales_order_id
WHERE sol.ordered_quantity IS NOT NULL
  AND sol.ordered_unit = 'lb'
  AND sol.unit_price IS NOT NULL
  AND sol.amount IS DISTINCT FROM round((sol.quantity_lb * sol.unit_price)::numeric, 2);

-- Preview: one row per order.
SELECT order_number, count(*) AS lines, sum(saved_amount) AS saved_now, sum(corrected_amount) AS corrected
FROM lb_amount_fix GROUP BY order_number ORDER BY order_number;

DO $$
DECLARE n integer; saved numeric; corrected numeric;
BEGIN
  SELECT count(*), sum(saved_amount), sum(corrected_amount) INTO n, saved, corrected FROM lb_amount_fix;
  IF n = 0 THEN
    RAISE NOTICE 'Nothing to correct (already run).';
  ELSIF n <> 49 OR saved IS DISTINCT FROM 12970.94 OR corrected IS DISTINCT FROM 198698.80 THEN
    RAISE EXCEPTION 'Expected 49 lines, 12970.94 -> 198698.80; found % lines, % -> %. Nothing was changed.', n, saved, corrected;
  END IF;
END $$;

UPDATE sales_order_lines sol
SET amount = f.corrected_amount
FROM lb_amount_fix f
WHERE sol.id = f.line_id;

SELECT count(*) AS lines_corrected, sum(saved_amount) AS saved_before, sum(corrected_amount) AS saved_after FROM lb_amount_fix;

COMMIT;
