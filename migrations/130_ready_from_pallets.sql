-- Ready comes from the pallets (card B11).
-- Apply as the app/table owner, port 5432, in one transaction (ON_ERROR_STOP,
-- BEGIN, SET LOCAL lock_timeout='5s', SET LOCAL statement_timeout='60s',
-- SET LOCAL search_path=public, COMMIT).
-- STAGING FIRST; production only with Michael's approval for that step.
-- Needs 125 (pallet entry): the rule switches on only when both markers exist.
--
-- What it does (the application switches on with the marker):
--   1. sales_order_flags.ready_source: where a Ready came from. 'pallets' =
--      the pallet entry matches what the order still has to ship;
--      'pallets_short' = "going out short" was confirmed for the pallets as
--      they are. Empty = a tick made by hand before this rule; those stay.
--   2. The marker.
--
-- No existing row is changed: every Ready on record keeps an empty
-- ready_source. Safe to rerun. No top-level DROP statement. No ledger row
-- (transactions, transaction_lines, lots) is written.

ALTER TABLE sales_order_flags ADD COLUMN IF NOT EXISTS ready_source text;

DO $$ BEGIN
    IF NOT EXISTS (SELECT 1 FROM pg_constraint WHERE conrelid='sales_order_flags'::regclass
                     AND conname='sales_order_flags_ready_source_check') THEN
        ALTER TABLE sales_order_flags ADD CONSTRAINT sales_order_flags_ready_source_check
            CHECK (ready_source IS NULL OR ready_source IN ('pallets', 'pallets_short'));
    END IF;
END $$;

INSERT INTO migration_markers(name) VALUES ('130_ready_from_pallets') ON CONFLICT (name) DO NOTHING;
