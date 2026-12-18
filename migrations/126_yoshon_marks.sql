-- B24. Run as the table owner in one transaction after 101, 103, 105 and 106.
-- Seed the existing rule once. A rename or a rerun must never change a mark.
DO $$
BEGIN
    IF (SELECT count(*) FROM migration_markers
        WHERE name IN ('101_kosher_oats_guard','103_yoshon_receiving','105_lot_holds','106_yashan_seasons')) <> 4 THEN
        RAISE EXCEPTION '126 requires 101, 103, 105 and 106';
    END IF;
END $$;

CREATE TABLE IF NOT EXISTS yoshon_mark_changes (
    id bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    kind text NOT NULL CHECK (kind IN ('customer','product')),
    record_id bigint NOT NULL,
    needs_yoshon boolean NOT NULL,
    actor_id integer NOT NULL REFERENCES actors(id),
    changed_at timestamptz NOT NULL DEFAULT clock_timestamp()
);
ALTER TABLE yoshon_mark_changes ENABLE ROW LEVEL SECURITY;
REVOKE ALL ON yoshon_mark_changes FROM PUBLIC;

ALTER TABLE customers ADD COLUMN IF NOT EXISTS needs_yoshon boolean NOT NULL DEFAULT false;
ALTER TABLE products ADD COLUMN IF NOT EXISTS needs_yoshon boolean NOT NULL DEFAULT false;

DO $$
BEGIN
    IF NOT EXISTS (SELECT 1 FROM migration_markers WHERE name='126_yoshon_marks') THEN
        UPDATE customers SET needs_yoshon=true
        WHERE lower(btrim(name)) IN ('sunshine', 'sunshine granola', 'setton farms');
        UPDATE products SET needs_yoshon=true
        WHERE btrim(brand) IN ('Sunshine','Setton') OR kosher_tier='extra_kosher';
        INSERT INTO migration_markers(name) VALUES ('126_yoshon_marks');
    END IF;
END $$;

-- Rehearsal evidence for Michael. Keep these result sets with the release request.
SELECT count(*) OVER () AS customer_count,id,name FROM customers WHERE needs_yoshon ORDER BY name;
SELECT count(*) OVER () AS product_count,id,name,needs_yoshon,
       (btrim(coalesce(brand,'')) IN ('Sunshine','Setton') OR kosher_tier='extra_kosher') AS previously_covered
FROM products WHERE needs_yoshon OR btrim(brand) IN ('Sunshine','Setton') OR kosher_tier='extra_kosher'
ORDER BY name;
