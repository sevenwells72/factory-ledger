"""Review-only migration safety contract. Never execute migration 115 (first numbered 100) anywhere."""
from pathlib import Path
import re

SQL = (Path(__file__).resolve().parents[1] / 'migrations/115_merge_a1_bakery_suppliers.sql').read_text()


def test_supplier_merge_keeps_original_ledger_and_lot_codes():
    code = re.sub(r'--[^\n]*', '', SQL)
    assert not re.search(r'(UPDATE|DELETE\s+FROM|TRUNCATE)\s+(public\.)?(transactions|transaction_lines)\b', code, re.I)
    assert 'INSERT INTO ledger_corrections' in code
    assert 't.effective_record || jsonb_build_object' in code
    assert not re.search(r'UPDATE\s+lots\s+SET\s+(lot_code|supplier_lot_code)', code, re.I)
    assert 'UPDATE lots SET supplier_id=keeper WHERE supplier_id=duplicate' in code
    assert "UPDATE suppliers SET active=false WHERE id=duplicate" in code
    assert "name='A-1 Bakery Supply Inc.'" in code


def test_supplier_merge_is_explicit_atomic_audited_and_guarded():
    code = re.sub(r'--[^\n]*', '', SQL)
    assert code.strip().startswith('BEGIN;') and code.strip().endswith('COMMIT;')
    assert "role='owner'" in code and 'supplier_merge_actor_id' in code
    assert 'IN SHARE ROW EXCLUSIVE MODE' in code
    assert 'previous_values jsonb NOT NULL' in code
    assert 'ENABLE ROW LEVEL SECURITY' in code and 'REVOKE ALL' in code
    assert "ON CONFLICT DO NOTHING" in code
    assert 'supplier_merge_audit_append_only' in code
    assert code.count('DISABLE TRIGGER') == 1
    assert code.index('ALTER TABLE lots DISABLE TRIGGER a5_lot_supplier_immutable') < code.index('UPDATE lots SET') < code.index('ALTER TABLE lots ENABLE TRIGGER a5_lot_supplier_immutable')
    root = Path(__file__).resolve().parents[1]
    assert '115_merge_a1_bakery_suppliers' not in (root / 'tests/schema/schema.sql').read_text()
    assert '115_merge_a1_bakery_suppliers' not in (root / 'main.py').read_text()
