-- Reverts 133. Refuses once any printed paper is on record. Run in one
-- transaction. The table is locked before the checks, so a print being
-- recorded at the same moment either commits first (and the check refuses) or
-- waits. A second run is a no-op. No top-level DROP statement.
DO $$ DECLARE found boolean; BEGIN
    EXECUTE 'LOCK TABLE actor_write_audit IN ACCESS EXCLUSIVE MODE';
    IF to_regclass('public.order_paper_prints') IS NOT NULL THEN
        EXECUTE 'LOCK TABLE order_paper_prints IN ACCESS EXCLUSIVE MODE';
        EXECUTE 'SELECT EXISTS (SELECT 1 FROM order_paper_prints)' INTO found;
        IF found THEN RAISE EXCEPTION '133 has printed papers on record; keep it'; END IF;
    END IF;
    IF EXISTS (SELECT 1 FROM actor_write_audit WHERE target_table = 'order_paper_prints') THEN
        RAISE EXCEPTION '133 has audit rows; keep it';
    END IF;
    DELETE FROM migration_markers WHERE name='133_shipping_papers';
    EXECUTE 'DROP TABLE IF EXISTS order_paper_prints';
    -- The actor_write_audit constraint keeps naming the table: a wider check rejects nothing.
END $$;
