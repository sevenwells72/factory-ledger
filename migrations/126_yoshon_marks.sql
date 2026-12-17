-- B24. Run as the table owner in one transaction after 101, 105 and 106.
-- Seed the existing rule once. A rename or a rerun must never change a mark.
DO $$
BEGIN
    IF (SELECT count(*) FROM migration_markers
        WHERE name IN ('101_kosher_oats_guard','105_lot_holds','106_yashan_seasons')) <> 3 THEN
        RAISE EXCEPTION '126 requires 101, 105 and 106';
    END IF;
END $$;

ALTER TABLE customers ADD COLUMN IF NOT EXISTS needs_yoshon boolean NOT NULL DEFAULT false;
ALTER TABLE products ADD COLUMN IF NOT EXISTS needs_yoshon boolean NOT NULL DEFAULT false;

DO $$
BEGIN
    IF NOT EXISTS (SELECT 1 FROM migration_markers WHERE name='126_yoshon_marks') THEN
        UPDATE customers SET needs_yoshon=true
        WHERE lower(btrim(name)) IN ('sunshine', 'sunshine granola', 'setton farms');
        UPDATE products SET needs_yoshon=true
        WHERE btrim(brand) IN ('Sunshine','Setton','Setton Farms') OR kosher_tier='extra_kosher';
        INSERT INTO migration_markers(name) VALUES ('126_yoshon_marks');
    END IF;
END $$;
