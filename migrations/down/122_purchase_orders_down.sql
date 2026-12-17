-- Run in one transaction. Do not erase any draft or order history.
DELETE FROM migration_markers WHERE name='122_purchase_orders';
DO $$ BEGIN
 IF to_regclass('purchase_orders') IS NOT NULL THEN
 LOCK TABLE purchase_orders IN ACCESS EXCLUSIVE MODE;
 IF NOT EXISTS(SELECT FROM purchase_orders) THEN
 DROP TABLE purchase_order_items,purchase_orders;
 END IF;
 END IF;
END $$;
