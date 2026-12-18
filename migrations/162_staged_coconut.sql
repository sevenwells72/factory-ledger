-- Preserve the label on this placement. Never relabel pooled receipt stock.
ALTER TABLE ingredient_staging ADD COLUMN IF NOT EXISTS bag_label text;
CREATE INDEX IF NOT EXISTS ingredient_staging_batch ON ingredient_staging(transaction_id)
 WHERE transaction_id IS NOT NULL;
INSERT INTO migration_markers(name) VALUES ('162_staged_coconut') ON CONFLICT DO NOTHING;
-- The labels present when Make drew from this lot, before FIFO allocation.
CREATE TABLE IF NOT EXISTS staging_exposure (
 transaction_id integer NOT NULL REFERENCES transactions(id),
 lot_id integer NOT NULL REFERENCES lots(id),
 possible_labels text[] NOT NULL,
 PRIMARY KEY (transaction_id,lot_id)
);
ALTER TABLE staging_exposure ENABLE ROW LEVEL SECURITY;
REVOKE ALL ON staging_exposure FROM PUBLIC;
