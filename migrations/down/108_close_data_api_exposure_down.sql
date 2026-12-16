-- Manual rollback only. Reverses the parts of migrations/108_close_data_api_exposure.sql
-- that touch how the backend's own objects behave. Never run against production
-- without separate owner approval.
--
-- It puts back, for the objects 108 changed on production on 2026-12-10:
--   * row level security OFF on the 57 tables that had it off,
--   * the 18 views running with their owner's rights again,
--   * EXECUTE for PUBLIC on Factory Ledger's own functions (the Postgres default).
--
-- It deliberately does NOT give anon / authenticated their privileges back and
-- does NOT restore Supabase's "grant every new object to anon" default. Nothing
-- in Factory Ledger uses the Supabase Data API, so those grants cannot be what
-- broke; putting them back would reopen every table to anyone with the project's
-- public key. If the Data API is ever wanted, grant the one table it needs and
-- write a policy for it in a new migration.
--
-- On staging `actors` already had row level security on before 108; this file
-- follows production's list and switches it off there too.
-- No table is dropped, no row is changed. DDL goes through port 5432.
DO $$
DECLARE
    t text;
    obj record;
BEGIN
    FOREACH t IN ARRAY ARRAY[
        '_backup_20260305_batch_formulas', '_backup_20260305_ingredient_lot_consumption',
        '_backup_20260305_lots', '_backup_20260305_products', '_backup_20260305_sales_order_lines',
        '_backup_20260305_shipment_lines', '_backup_20260305_shipments',
        '_backup_20260305_transaction_lines', '_backup_20260305_transactions',
        'actors', 'adjustment_reason_codes', 'allergens', 'batch_formulas', 'bom_lines', 'boms',
        'certifications', 'customer_aliases', 'customer_product_aliases', 'customers',
        'expected_receipts', 'ingredient_lot_consumption', 'inventory_adjustments',
        'ledger_corrections', 'line_capacity_modes', 'lot_reassignments', 'lot_supplier_codes',
        'lots', 'notes', 'oauth_tokens', 'product_allergens', 'product_bom',
        'product_line_assignments', 'product_verification_history', 'production_lines',
        'production_runs', 'production_schedule', 'products', 'purchase_documents',
        'reassignment_reason_codes', 'run_coverage', 'sales_order_allocation_reactivations',
        'sales_order_allocations', 'sales_order_flags', 'sales_order_lines',
        'sales_order_shipments', 'sales_orders', 'scheduling_config', 'shipment_lines',
        'shipments', 'shortage_evidence_claims', 'supplier_product_aliases', 'suppliers',
        'supply_requests', 'trace_event_lots', 'trace_events', 'transaction_lines', 'transactions']
    LOOP
        IF to_regclass('public.' || quote_ident(t)) IS NOT NULL THEN
            EXECUTE format('ALTER TABLE public.%I DISABLE ROW LEVEL SECURITY', t);
        END IF;
    END LOOP;

    FOREACH t IN ARRAY ARRAY[
        'current_certifications', 'inventory_summary', 'ledger_current_transaction_lines',
        'ledger_current_transactions', 'lot_balances', 'low_stock_alerts', 'open_orders_summary',
        'order_line_details', 'production_history', 'todays_transactions', 'v_batch_ingredients',
        'v_batch_products_needing_setup', 'v_batch_summary', 'v_finished_product_bom',
        'v_lot_quantities', 'v_products_missing_boms', 'v_recent_lot_reassignments',
        'v_test_batches_for_review']
    LOOP
        IF to_regclass('public.' || quote_ident(t)) IS NOT NULL THEN
            EXECUTE format('ALTER VIEW public.%I RESET (security_invoker)', t);
        END IF;
    END LOOP;

    FOR obj IN
        SELECT p.oid::regprocedure::text AS signature FROM pg_proc p
        WHERE p.pronamespace = 'public'::regnamespace
          AND NOT EXISTS (SELECT 1 FROM pg_depend d WHERE d.classid = 'pg_proc'::regclass
                          AND d.objid = p.oid AND d.deptype = 'e')
        ORDER BY 1
    LOOP
        EXECUTE format('GRANT EXECUTE ON ROUTINE %s TO PUBLIC', obj.signature);
    END LOOP;
END $$;
DELETE FROM migration_markers WHERE name = '108_close_data_api_exposure';
