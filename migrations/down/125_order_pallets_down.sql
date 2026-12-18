-- Reverts 125. Refuses once any pallet entry, removal or confirmation is on
-- record. Run in one transaction. The tables are locked before the checks, so
-- an entry being saved at the same moment either commits first (and the check
-- refuses) or waits. A second run is a no-op. No top-level DROP statement.
-- Lock order: the pallet tables first and actor_write_audit last, the order in
-- which a pallet save writes them (its own row, then the audit row). The other
-- way round could deadlock with a save in flight and abort it.
DO $$ DECLARE found boolean; t text; BEGIN
    FOREACH t IN ARRAY ARRAY['order_pallet_entries', 'order_pallet_removals', 'order_pallet_confirmations'] LOOP
        IF to_regclass('public.' || t) IS NOT NULL THEN
            EXECUTE format('LOCK TABLE %I IN ACCESS EXCLUSIVE MODE', t);
        END IF;
    END LOOP;
    EXECUTE 'LOCK TABLE actor_write_audit IN ACCESS EXCLUSIVE MODE';
    FOREACH t IN ARRAY ARRAY['order_pallet_entries', 'order_pallet_removals', 'order_pallet_confirmations'] LOOP
        IF to_regclass('public.' || t) IS NOT NULL THEN
            EXECUTE format('SELECT EXISTS (SELECT 1 FROM %I)', t) INTO found;
            IF found THEN RAISE EXCEPTION '125 has pallet entries on record; keep it'; END IF;
        END IF;
    END LOOP;
    IF EXISTS (SELECT 1 FROM actor_write_audit
               WHERE target_table IN ('order_pallet_entries', 'order_pallet_removals', 'order_pallet_confirmations')) THEN
        RAISE EXCEPTION '125 has audit rows; keep it';
    END IF;
    DELETE FROM migration_markers WHERE name='125_order_pallets';
    EXECUTE 'DROP TABLE IF EXISTS order_pallet_confirmations';
    EXECUTE 'DROP TABLE IF EXISTS order_pallet_removals';
    EXECUTE 'DROP TABLE IF EXISTS order_pallet_entries';
    -- The actor_write_audit constraint keeps naming the tables: a wider check rejects nothing.
END $$;
