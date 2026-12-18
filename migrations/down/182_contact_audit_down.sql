-- Disable the editor. Preserve the audit trail, columns and wider target check.
-- Reapplying 182 enables it again. Run as the owner in one transaction.
DELETE FROM migration_markers WHERE name='182_contact_audit';
