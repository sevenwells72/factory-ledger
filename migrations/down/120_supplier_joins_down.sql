-- One transaction. Undo each join on the owner page first. Keep every decision and its before values.
LOCK TABLE supplier_join_events IN ACCESS EXCLUSIVE MODE;
DO $$ DECLARE t text; BEGIN
 IF EXISTS (SELECT FROM current_supplier_joins) THEN RAISE EXCEPTION 'Undo active supplier joins first'; END IF;
 FOREACH t IN ARRAY ARRAY['transactions','lots','lot_supplier_codes','expected_receipts',
                          'receive_matches','supplier_product_aliases','search_aliases'] LOOP
  EXECUTE format('DROP TRIGGER IF EXISTS current_supplier_only ON %I',t);
 END LOOP;
END $$;
DELETE FROM migration_markers WHERE name='120_supplier_joins';
DROP FUNCTION IF EXISTS fl_check_supplier();
DROP FUNCTION IF EXISTS fl_supplier_id(integer);
DROP VIEW IF EXISTS current_supplier_joins;
