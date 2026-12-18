-- B36. Run in one transaction after 109. No changes to current thresholds.
CREATE TABLE IF NOT EXISTS stock_level_proposals (
 id bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
 list_id uuid NOT NULL,
 product_id integer NOT NULL REFERENCES products(id),
 proposed numeric NOT NULL CHECK (proposed >= 0),
 submitted_by integer NOT NULL REFERENCES actors(id),
 submitted_at timestamptz NOT NULL DEFAULT clock_timestamp(),
 approved numeric CHECK (approved >= 0),
 approved_by integer REFERENCES actors(id),
 approved_at timestamptz,
 CHECK ((approved IS NULL) = (approved_at IS NULL) AND (approved IS NULL) = (approved_by IS NULL)),
 UNIQUE(list_id, product_id)
);
CREATE UNIQUE INDEX IF NOT EXISTS stock_level_waiting ON stock_level_proposals(product_id)
 WHERE approved_at IS NULL;
ALTER TABLE stock_level_proposals ENABLE ROW LEVEL SECURITY;
REVOKE ALL ON stock_level_proposals FROM PUBLIC;
DO $$ DECLARE r text; BEGIN
 FOREACH r IN ARRAY ARRAY['anon','authenticated'] LOOP
 IF EXISTS(SELECT 1 FROM pg_roles WHERE rolname=r) THEN
 EXECUTE format('REVOKE ALL ON stock_level_proposals FROM %I',r);
 END IF;
 END LOOP;
END $$;

-- The original ingredient view keeps its 100 lb default until a decision.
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
 HAVING (COALESCE(sum(tl.quantity_lb), (0)::numeric) < COALESCE((SELECT s.approved FROM stock_level_proposals s
           WHERE s.product_id=p.id AND s.approved_at IS NOT NULL
           ORDER BY s.id DESC LIMIT 1), 100))
  ORDER BY COALESCE(sum(tl.quantity_lb), (0)::numeric);
INSERT INTO migration_markers(name) VALUES ('180_stock_levels') ON CONFLICT DO NOTHING;
