-- B24. Rehearsal rollback only. Do not discard changes to marks.
DO $$
BEGIN
    IF EXISTS (SELECT 1 FROM migration_markers WHERE name='126_yoshon_marks') THEN
        IF EXISTS (SELECT 1 FROM yoshon_mark_changes)
           OR EXISTS (SELECT 1 FROM customers WHERE needs_yoshon IS DISTINCT FROM
                      (lower(btrim(name)) IN ('sunshine','sunshine granola','setton farms')))
           OR EXISTS (SELECT 1 FROM products WHERE needs_yoshon IS DISTINCT FROM
                      (btrim(coalesce(brand,'')) IN ('Sunshine','Setton') OR kosher_tier='extra_kosher')) THEN
            RAISE EXCEPTION '126 has changed Yoshon marks; keep it';
        END IF;
        DROP TABLE yoshon_mark_changes;
        DELETE FROM migration_markers WHERE name='126_yoshon_marks';
        ALTER TABLE customers DROP COLUMN needs_yoshon;
        ALTER TABLE products DROP COLUMN needs_yoshon;
    END IF;
END $$;
