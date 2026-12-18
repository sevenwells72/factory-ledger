-- Reverts 130. Refuses once any Ready on record came from the pallets: the
-- column would take that fact with it. Run in one transaction. The table is
-- locked before the check, so a save at the same moment either commits first
-- (and the check refuses) or waits. A second run is a no-op. No top-level
-- DROP statement.
DO $$ DECLARE found boolean; BEGIN
    EXECUTE 'LOCK TABLE sales_order_flags IN ACCESS EXCLUSIVE MODE';
    IF EXISTS (SELECT 1 FROM information_schema.columns WHERE table_schema='public'
                 AND table_name='sales_order_flags' AND column_name='ready_source') THEN
        EXECUTE 'SELECT EXISTS (SELECT 1 FROM sales_order_flags WHERE ready_source IS NOT NULL)' INTO found;
        IF found THEN RAISE EXCEPTION '130 has orders made Ready by their pallets; keep it'; END IF;
    END IF;
    DELETE FROM migration_markers WHERE name='130_ready_from_pallets';
    EXECUTE 'ALTER TABLE sales_order_flags DROP CONSTRAINT IF EXISTS sales_order_flags_ready_source_check';
    EXECUTE 'ALTER TABLE sales_order_flags DROP COLUMN IF EXISTS ready_source';
END $$;
