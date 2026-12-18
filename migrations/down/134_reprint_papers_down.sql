-- Reverts 134: removes the marker, so Ship is no longer refused for changed
-- papers. Run in one transaction. 134 added nothing but the marker and records
-- nothing of its own, so there is nothing to check, no table to lock and
-- nothing to refuse: the print records belong to 133 and stay. A second run is
-- a no-op. No top-level DROP statement.
DELETE FROM migration_markers WHERE name='134_reprint_papers';
