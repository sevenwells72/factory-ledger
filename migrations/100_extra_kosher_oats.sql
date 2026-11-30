-- Staging only for this PR. Production application requires separate owner approval.
-- This requirement is deliberately independent of kosher_tier. No historical stock
-- or recipe is edited. In particular this does NOT reclassify any supplier lot.
ALTER TABLE products ADD COLUMN IF NOT EXISTS requires_extra_kosher_oats boolean NOT NULL DEFAULT false;

DO $$
DECLARE source products%ROWTYPE; existing products%ROWTYPE;
BEGIN
 SELECT * INTO STRICT source FROM products WHERE odoo_code='11032' AND type='ingredient';
 SELECT * INTO existing FROM products WHERE odoo_code='11032-EK';
 IF FOUND AND (existing.name <> 'Oats – Extra Kosher' OR existing.type <> 'ingredient'
               OR existing.kosher_tier <> 'regular') THEN
  RAISE EXCEPTION '100 refused: extra-kosher oats identity already used';
 END IF;
 -- Ingredient identity carries certification. Keeping tier=regular lets normal
 -- receiving work; batch/finished EXTRA tier approval rules remain untouched.
 INSERT INTO products(id,name,odoo_code,type,active,uom,case_size_lb,default_case_weight_lb,
     pack_size_lbs,units_per_case,bags_per_case,retail_bag_oz,pack_format,storage_type,shelf_life_days,kosher_tier)
 SELECT (SELECT COALESCE(max(id),0)+1 FROM products), 'Oats – Extra Kosher','11032-EK','ingredient',true,
     source.uom,source.case_size_lb,source.default_case_weight_lb,source.pack_size_lbs,
     source.units_per_case,source.bags_per_case,source.retail_bag_oz,source.pack_format,
     source.storage_type,source.shelf_life_days,'regular'
 WHERE NOT EXISTS (SELECT 1 FROM products WHERE odoo_code='11032-EK');
 PERFORM setval(pg_get_serial_sequence('products','id'),
     GREATEST((SELECT max(id) FROM products), (SELECT last_value FROM products_id_seq)));
END $$;

-- Include archived products and trials. Restrict to food products, never bags.
UPDATE products SET requires_extra_kosher_oats=true
 WHERE type IN ('batch','finished') AND (
   lower(COALESCE(brand,'')) IN ('sunshine','setton','setton farms')
   OR name ~* '\m(Sunshine|SS|Setton)\M'
   OR lower(COALESCE(customer_name,'')) IN ('sunshine','setton farms')
   OR id IN (109,110,111,129,130,131,132,133)
 );
INSERT INTO migration_markers(name) VALUES ('100_extra_kosher_oats') ON CONFLICT(name) DO NOTHING;
-- Review this exact result on the target database after application.
SELECT id,name FROM products WHERE requires_extra_kosher_oats ORDER BY id;
