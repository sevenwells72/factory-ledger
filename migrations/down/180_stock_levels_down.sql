-- Preserve all reviewed and pending lists. Never silently undo a decision.
DO $$ BEGIN
 IF to_regclass('public.stock_level_proposals') IS NOT NULL THEN
   IF EXISTS (SELECT 1 FROM stock_level_proposals) THEN
     RAISE EXCEPTION 'Stock proposals exist. Keep the decisions and roll back the screen only.';
   END IF;
 END IF;
END $$;
CREATE OR REPLACE VIEW public.low_stock_alerts WITH (security_invoker = true) AS
 SELECT p.id,
    p.name,
    COALESCE(sum(tl.quantity_lb), (0)::numeric) AS on_hand
   FROM ((public.products p
     LEFT JOIN public.lots l ON ((l.product_id = p.id)))
     LEFT JOIN ( SELECT cl.id,
            cl.transaction_id,
            cl.product_id,
            cl.lot_id,
            cl.quantity_lb,
            cl.created_at,
            cl.created_at_source,
            cl.latest_correction_id,
            cl.latest_correction_created_at,
            cl.latest_correction_operator_id,
            cl.effective_record
           FROM (public.ledger_current_transaction_lines cl
             JOIN public.ledger_current_transactions ct ON ((ct.id = cl.transaction_id)))
          WHERE (ct.effective_status = 'posted'::text)) tl ON ((tl.lot_id = l.id)))
  WHERE ((p.type = 'ingredient'::text) AND (COALESCE(p.active, true) = true))
  GROUP BY p.id
 HAVING (COALESCE(sum(tl.quantity_lb), (0)::numeric) < (100)::numeric)
  ORDER BY COALESCE(sum(tl.quantity_lb), (0)::numeric);
DROP TABLE IF EXISTS stock_level_proposals;
DELETE FROM migration_markers WHERE name='180_stock_levels';
