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
-- Expected at 2026-12-08 11:45 ET: 50 lines on 26 orders, saved total
-- 13,019.69 -> corrected total 199,917.55. The script stops without changing
-- anything if the count is not between 50 and 60 (a few more orders may be
-- entered before it runs). Re-running it afterwards changes nothing.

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
DECLARE n integer;
BEGIN
  SELECT count(*) INTO n FROM lb_amount_fix;
  IF n = 0 THEN
    RAISE NOTICE 'Nothing to correct (already run).';
  ELSIF n < 50 OR n > 60 THEN
    RAISE EXCEPTION 'Expected 50 to 60 lines to correct, found %. Nothing was changed.', n;
  END IF;
END $$;

UPDATE sales_order_lines sol
SET amount = f.corrected_amount
FROM lb_amount_fix f
WHERE sol.id = f.line_id;

SELECT count(*) AS lines_corrected, sum(saved_amount) AS saved_before, sum(corrected_amount) AS saved_after FROM lb_amount_fix;

COMMIT;
