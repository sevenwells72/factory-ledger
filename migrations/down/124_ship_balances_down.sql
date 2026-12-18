-- Disable creation only. Keep the matching application guards while any history exists.
DELETE FROM migration_markers WHERE name='124_ship_balances';
DO $$ BEGIN
 IF to_regclass('shipment_balances') IS NOT NULL THEN
 LOCK TABLE shipment_balances IN ACCESS EXCLUSIVE MODE;
 IF NOT EXISTS(SELECT FROM shipment_balances) THEN DROP TABLE shipment_balances;
 ELSE RAISE NOTICE 'Existing order links kept. Retain the void and reopen guards.'; END IF;
 END IF;
END $$;
