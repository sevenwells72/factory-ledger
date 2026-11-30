-- REVIEW ONLY. Michael requested this file on 2026-11-30; DO NOT APPLY ANYWHERE.
-- No startup hook. A future apply needs separate approval, backup, staging proof
-- and a named owner actor: SET LOCAL factory_ledger.supplier_merge_actor_id='...'.
-- Receipt reference: SUPPLIER-MERGE-A1-20261130 (company-identity correction,
-- not evidence that a historical supplier lot was physically verified).
-- Self-contained transaction: never include inside another BEGIN/COMMIT.
BEGIN;
SET LOCAL search_path = public;
SET LOCAL lock_timeout = '5s';
SET LOCAL statement_timeout = '60s';

CREATE TABLE IF NOT EXISTS supplier_merge_audit (
    migration text NOT NULL,
    target_table text NOT NULL,
    target_id bigint NOT NULL,
    previous_values jsonb NOT NULL,
    canonical_supplier_id integer NOT NULL REFERENCES suppliers(id),
    actor_id integer NOT NULL REFERENCES actors(id),
    reason text NOT NULL,
    receipt_reference text NOT NULL,
    created_at timestamptz NOT NULL DEFAULT clock_timestamp(),
    PRIMARY KEY (migration, target_table, target_id)
);
ALTER TABLE supplier_merge_audit ENABLE ROW LEVEL SECURITY;
REVOKE ALL ON supplier_merge_audit FROM PUBLIC;
DO $$
BEGIN
    IF EXISTS (SELECT 1 FROM pg_roles WHERE rolname='anon') THEN
        REVOKE ALL ON supplier_merge_audit FROM anon;
    END IF;
    IF EXISTS (SELECT 1 FROM pg_roles WHERE rolname='authenticated') THEN
        REVOKE ALL ON supplier_merge_audit FROM authenticated;
    END IF;
    IF NOT EXISTS (SELECT 1 FROM pg_trigger WHERE tgrelid='supplier_merge_audit'::regclass
                   AND tgname='supplier_merge_audit_append_only') THEN
        CREATE TRIGGER supplier_merge_audit_append_only BEFORE UPDATE OR DELETE
            ON supplier_merge_audit FOR EACH ROW
            EXECUTE FUNCTION ledger_block_append_only_change();
    END IF;
END $$;

DO $$
DECLARE
    keeper integer;
    duplicate integer;
    actor integer;
    actor_name text;
    relation text;
    reason_text constant text := 'Michael approved A1 Bakery and A1 Bakery Supply as the same company, A-1 Bakery Supply Inc.; company identity only, no physical lot verification. SUPPLIER-MERGE-A1-20261130';
BEGIN
    -- Block concurrent receives, corrections and supplier edits for this short
    -- catalog operation. Original ledger tables are locked, NEVER rewritten.
    LOCK TABLE suppliers, lots, lot_supplier_codes, expected_receipts,
        supplier_product_aliases, search_aliases, transactions, ledger_corrections
        IN SHARE ROW EXCLUSIVE MODE;
    IF EXISTS (SELECT 1 FROM migration_markers WHERE name='100_merge_a1_bakery_suppliers') THEN
        RETURN;
    END IF;
    actor := nullif(current_setting('factory_ledger.supplier_merge_actor_id', true),'')::integer;
    SELECT name INTO actor_name FROM actors WHERE id=actor AND active AND role='owner';
    IF actor_name IS NULL THEN
        RAISE EXCEPTION '100 refused: set supplier_merge_actor_id to the approving active owner actor';
    END IF;
    -- Exact approved names only; never guess from lot prefixes or fuzzy names.
    SELECT id INTO keeper FROM suppliers WHERE name IN ('A1 Bakery Supply','A-1 Bakery Supply Inc.');
    IF (SELECT count(*) FROM suppliers WHERE name IN ('A1 Bakery Supply','A-1 Bakery Supply Inc.')) <> 1 THEN
        RAISE EXCEPTION '100 refused: expected exactly one A1 Bakery Supply / canonical supplier';
    END IF;
    SELECT id INTO duplicate FROM suppliers WHERE name='A1 Bakery';
    IF duplicate IS NULL OR keeper IS NULL OR duplicate=keeper THEN
        RAISE EXCEPTION '100 refused: expected both approved A1 supplier records';
    END IF;
    IF EXISTS (SELECT 1 FROM pg_constraint WHERE contype='f'
        AND confrelid='suppliers'::regclass AND conrelid NOT IN
          ('lots'::regclass,'transactions'::regclass,'lot_supplier_codes'::regclass,
           'expected_receipts'::regclass,'supplier_product_aliases'::regclass,
           'search_aliases'::regclass,'supplier_merge_audit'::regclass)) THEN
        RAISE EXCEPTION '100 refused: unreviewed supplier foreign key; revise migration before applying';
    END IF;
    IF EXISTS (SELECT 1 FROM search_aliases a JOIN search_aliases b
        ON a.kind=b.kind AND a.alias_norm=b.alias_norm
        WHERE a.supplier_id=duplicate AND b.supplier_id=keeper
          AND (a.active,a.language) IS DISTINCT FROM (b.active,b.language)) THEN
        RAISE EXCEPTION '100 refused: conflicting search aliases need explicit resolution';
    END IF;
    -- Do not silently overwrite conflicting product mappings during a merge.
    IF EXISTS (
        SELECT 1 FROM supplier_product_aliases a JOIN supplier_product_aliases b
          ON b.supplier_id=keeper AND lower(regexp_replace(btrim(a.vendor_description),'\s+',' ','g'))
            =lower(regexp_replace(btrim(b.vendor_description),'\s+',' ','g'))
        WHERE a.supplier_id=duplicate AND
          (a.product_id,a.lb_per_unit,a.unit) IS DISTINCT FROM (b.product_id,b.lb_per_unit,b.unit)
    ) THEN
        RAISE EXCEPTION '100 refused: conflicting supplier product aliases need explicit resolution';
    END IF;
    -- Every changed/deleted metadata row has a before image, named actor,
    -- reason and receipt reference in an append-only, private audit table.
    FOREACH relation IN ARRAY ARRAY['suppliers','lots','lot_supplier_codes',
            'expected_receipts','supplier_product_aliases','search_aliases'] LOOP
        EXECUTE format('INSERT INTO supplier_merge_audit
            (migration,target_table,target_id,previous_values,canonical_supplier_id,actor_id,reason,receipt_reference)
            SELECT ''100_merge_a1_bakery_suppliers'',%L,id,to_jsonb(r),$1,$3,$4,''SUPPLIER-MERGE-A1-20261130''
            FROM %I r WHERE %s ON CONFLICT DO NOTHING', relation,relation,
            CASE WHEN relation='suppliers' THEN 'id IN ($1,$2)' ELSE 'supplier_id=$2' END)
            USING keeper,duplicate,actor,reason_text;
    END LOOP;
    -- Append corrections from the full current record; retain status, earlier
    -- amendments, all original transactions/lines, supplier lots and weights.
    INSERT INTO ledger_corrections (target_table,target_id,event_type,previous_values,
        replacement_values,reason,operator_id,entered_by_actor_id)
    SELECT 'transactions',t.id,'amend',t.effective_record,
        t.effective_record || jsonb_build_object('supplier_id',keeper,'shipper_name','A-1 Bakery Supply Inc.'),
        reason_text,actor_name,actor
    FROM ledger_current_transactions t
    WHERE (t.effective_record->>'supplier_id')::integer IN (keeper,duplicate)
      AND t.type='receive';

    -- This approved same-company merge is the only identity exception. The
    -- table lock excludes other writers; transactional DDL restores the trigger
    -- on any failure. No transaction or append-only evidence trigger is disabled.
    IF NOT EXISTS (SELECT 1 FROM pg_trigger WHERE tgrelid='lots'::regclass
        AND tgname='a5_lot_supplier_immutable' AND tgenabled='O') THEN
        RAISE EXCEPTION '100 refused: expected enabled lot supplier identity guard';
    END IF;
    ALTER TABLE lots DISABLE TRIGGER a5_lot_supplier_immutable;
    UPDATE lots SET supplier_id=keeper WHERE supplier_id=duplicate;
    ALTER TABLE lots ENABLE TRIGGER a5_lot_supplier_immutable;
    UPDATE lot_supplier_codes SET supplier_id=keeper WHERE supplier_id=duplicate;
    UPDATE expected_receipts SET supplier_id=keeper WHERE supplier_id=duplicate;
    -- Only identical, redundant lookup metadata can be removed (audited above).
    DELETE FROM supplier_product_aliases a USING supplier_product_aliases b
        WHERE a.supplier_id=duplicate AND b.supplier_id=keeper
          AND lower(regexp_replace(btrim(a.vendor_description),'\s+',' ','g'))
            =lower(regexp_replace(btrim(b.vendor_description),'\s+',' ','g'));
    UPDATE supplier_product_aliases SET supplier_id=keeper WHERE supplier_id=duplicate;
    DELETE FROM search_aliases a USING search_aliases b
        WHERE a.supplier_id=duplicate AND b.supplier_id=keeper AND a.kind=b.kind AND a.alias_norm=b.alias_norm;
    UPDATE search_aliases SET supplier_id=keeper WHERE supplier_id=duplicate;
    UPDATE suppliers SET name='A-1 Bakery Supply Inc.',active=true WHERE id=keeper;
    UPDATE suppliers SET active=false WHERE id=duplicate;
    -- Preserve short codes and the retired row so historical snapshots still resolve.
    INSERT INTO migration_markers(name) VALUES ('100_merge_a1_bakery_suppliers') ON CONFLICT DO NOTHING;
END $$;
COMMIT;
