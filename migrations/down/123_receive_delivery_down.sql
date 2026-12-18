-- Disable new grouped receipts. Keep the links and photo history of posted deliveries.
DELETE FROM migration_markers WHERE name='123_receive_delivery';
DO $$ BEGIN
 IF to_regclass('receive_delivery_items') IS NOT NULL THEN
 LOCK TABLE receive_delivery_items IN ACCESS EXCLUSIVE MODE;
 IF NOT EXISTS(SELECT FROM receive_delivery_items) THEN DROP TABLE receive_delivery_items; END IF;
 END IF;
END $$;
