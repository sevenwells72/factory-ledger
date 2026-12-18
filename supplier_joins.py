"""Owner-selected supplier identity. Only the event stream changes, never historical foreign keys."""
import hashlib
import json
from typing import Literal, Optional

from fastapi import Depends, HTTPException, Request
from psycopg2.extras import Json
from pydantic import BaseModel, PositiveInt, constr

import owner_press
import permissions
import person_notices

ROUTES = frozenset({('GET', '/supplier-joins'), ('POST', '/supplier-joins/preview'),
                    ('POST', '/supplier-joins/confirm')})
TABLES = ('transactions', 'lots', 'lot_supplier_codes', 'expected_receipts', 'receive_matches',
          'supplier_product_aliases', 'search_aliases')


def enabled(cur):
    cur.execute("SELECT to_regclass('current_supplier_joins') IS NOT NULL AS enabled")
    row = cur.fetchone()
    return row['enabled'] if isinstance(row, dict) else row[0]      # the nightly scripts read plain rows


def project(cur, sql):
    """Only explicit current-identity reads opt in. A pre-120 database uses the raw expression."""
    return projection(sql, enabled(cur))


def projection(sql, active):
    return sql if active else sql.replace('fl_supplier_id(', '(')


def query(cur, sql, params=None):
    cur.execute(project(cur, sql), params)


def current(cur, supplier_id):
    if supplier_id is None or not enabled(cur):
        return supplier_id
    cur.execute('SELECT fl_supplier_id(%s) AS id', (supplier_id,))
    return cur.fetchone()['id']


def fail(message, status=409):
    raise HTTPException(status, {'error_code': 'SUPPLIER_JOIN_REFUSED', 'message': message})


class Pair(BaseModel):
    keep_id: PositiveInt
    duplicate_id: PositiveInt
    undo_of: Optional[PositiveInt] = None

    class Config:
        extra = 'forbid'


class Confirm(Pair):
    preview: str
    reason: constr(strip_whitespace=True, min_length=1, max_length=1000)
    pressed_by: Literal['michael', 'assistant']
    go_ahead_words: Optional[constr(max_length=2000)] = None


def authorize(cur, actor):
    if (actor.get('key_kind') != 'actor' or not actor.get('id')
            or permissions.role_of(actor) != permissions.OWNER
            or actor['id'] != person_notices.recipient_actor(cur, 'Michael')):
        fail('Only Michael can join suppliers or undo a join.', 403)
    cur.execute("SELECT name FROM actors WHERE id=%s AND role='owner' AND active FOR SHARE", (actor['id'],))
    if not cur.fetchone():
        fail('Sign in again as the active owner.', 403)
    permissions.require('approve_exception', actor)
    if not enabled(cur) or not owner_press.active(cur):
        fail('Supplier joins need database changes 113 and 120. Nothing changed.', 503)


def registry(cur):
    cur.execute("""SELECT n.nspname, t.relname, a.attname
        FROM pg_constraint c JOIN pg_class t ON t.oid=c.conrelid
        JOIN pg_namespace n ON n.oid=t.relnamespace
        JOIN pg_attribute a ON a.attrelid=t.oid AND a.attnum=ANY(c.conkey)
        WHERE c.confrelid='public.suppliers'::regclass AND c.contype='f'
        UNION SELECT n.nspname,t.relname,a.attname FROM pg_class t
        JOIN pg_namespace n ON n.oid=t.relnamespace JOIN pg_attribute a ON a.attrelid=t.oid
        WHERE n.nspname='public' AND t.relkind IN ('r','p') AND a.attname='supplier_id' AND NOT a.attisdropped""")
    actual = {'.'.join(r.values()) for r in cur.fetchall()}
    expected = {'public.' + t + '.supplier_id' for t in TABLES} | {
        'public.supplier_join_events.keep_id', 'public.supplier_join_events.duplicate_id'}
    if actual != expected:
        fail('Supplier links changed. Review these columns before joining or undoing: ' +
             ', '.join(sorted(actual ^ expected)))


def plan(cur, pair):
    from resolution import SENTINEL_SUPPLIERS
    from receive_matching import norm_po
    registry(cur)
    keep, old = pair.keep_id, pair.duplicate_id
    cur.execute("""SELECT id,name,short_code,active FROM suppliers WHERE id IN (%s,%s)
        AND btrim(supplier_name_norm(name)) <> ALL(%s::text[]) ORDER BY id""",
                (keep, old, list(SENTINEL_SUPPLIERS)))
    names = {r['id']: dict(r) for r in cur.fetchall()}
    if len(names) != 2 or not all(r['active'] for r in names.values()):
        fail('Choose two different active suppliers.')
    cur.execute('SELECT * FROM current_supplier_joins ORDER BY id')
    links = cur.fetchall()
    if pair.undo_of:
        if not any((r['id'], r['keep_id'], r['duplicate_id']) == (pair.undo_of, keep, old) for r in links):
            fail('That join is no longer current. Refresh the list.')
    elif any(r['duplicate_id'] in (keep, old) or r['keep_id'] == old for r in links):
        fail('One record is already joined. Keep the existing primary record or undo its joins first.')
    family = [keep] + [r['duplicate_id'] for r in links if r['keep_id'] == keep and r['duplicate_id'] != old]
    refs = {}
    for table in TABLES:
        key = 'transaction_id' if table == 'receive_matches' else 'id'
        # Preserve the exact old target for each link. Never copy private paperwork or notes.
        fields = {'supplier_product_aliases': ', vendor_description, product_id, lb_per_unit, unit',
                  'search_aliases': ', alias, alias_norm, active',
                  'expected_receipts': ', reference_number, product_id, status',
                  'transactions': ', type, status', 'lots': ', lot_code',
                  'lot_supplier_codes': ', supplier_lot_code, lot_id'}.get(table, '')
        cur.execute(f'SELECT {key} AS id,supplier_id{fields} FROM {table} WHERE supplier_id=ANY(%s) ORDER BY {key}',
                    (family + [old],))
        refs[table] = [dict(r) for r in cur.fetchall()]
    if not pair.undo_of:
        for table, label, key in [
            ('supplier_product_aliases', 'Product name', lambda r: ' '.join(r['vendor_description'].lower().split())),
            ('expected_receipts', 'Open PO', lambda r: (norm_po(r['reference_number']), r['product_id'])
             if r['status'] == 'open' and norm_po(r['reference_number']) else None)]:
            existing = {key(r) for r in refs[table] if r['supplier_id'] != old}
            for row in refs[table]:
                if row['supplier_id'] == old and key(row) and key(row) in existing:
                    fail(f"{label} occurs on both records: {row.get('vendor_description') or row.get('reference_number')}. "
                         "Resolve the overlap first.")
        cur.execute("""SELECT alias FROM search_aliases WHERE kind='supplier' AND active
            AND NOT (supplier_id=ANY(%s)) AND supplier_name_norm(alias) IN
            (supplier_name_norm(%s),supplier_name_norm(%s)) LIMIT 1""",
                    (family + [old], names[keep]['name'], names[old]['name']))
        if row := cur.fetchone():
            fail(f"Search name {row['alias']} points to a third supplier. Correct it first.")
    changed = {t: [r for r in rows if r['supplier_id'] == old] for t, rows in refs.items()}
    before = dict(keep=names[keep], duplicate=names[old], references=changed, undo_of=pair.undo_of)
    cur.execute('SELECT max(id) AS last FROM supplier_join_events')
    digest = json.dumps([before, refs, cur.fetchone()['last']], sort_keys=True, default=str)
    counts = {t: len(v) for t, v in changed.items()}
    counts['transactions'] = sum(r['type'] == 'receive' and r['status'] == 'posted' for r in changed['transactions'])
    return dict(keep=names[keep], duplicate=names[old], counts=counts,
                product_names=[r['vendor_description'] for r in changed['supplier_product_aliases']],
                search_names=[names[old]['name']] + [r['alias'] for r in changed['search_aliases'] if r['active']],
                preview=hashlib.sha256(digest.encode()).hexdigest()), before


def confirm(cur, body, actor):
    # Serialize joins and all referencing writers, including a late PO link. Never wait behind a shift.
    cur.execute('LOCK TABLE suppliers, supplier_join_events, receive_order_links, ' +
                ', '.join(TABLES) + ' IN EXCLUSIVE MODE NOWAIT')
    preview, before = plan(cur, body)
    if preview['preview'] != body.preview:
        fail('Supplier records changed. Review a new preview before confirming.')
    press = owner_press.check_rehold(cur, body)
    if not press:
        fail('Who pressed the button could not be recorded. Refresh and try again.')
    cur.execute("""INSERT INTO supplier_join_events
        (keep_id, duplicate_id, undo_of, before_values, actor_id, actor_name, pressed_by, go_ahead_words, reason)
        VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s) RETURNING id,recorded_at""",
        (body.keep_id, body.duplicate_id, body.undo_of, Json(before, dumps=lambda x: json.dumps(x, default=str)),
         actor['id'], actor['name'], press['pressed_by'], press['go_ahead_words'], body.reason))
    return dict(cur.fetchone())


def register_routes(app, api):
    import write_tickets
    from psycopg2.errors import LockNotAvailable

    @app.get('/supplier-joins')
    def choices(request: Request, _: bool = Depends(api.verify_api_key)):
        with api.get_transaction() as cur:
            authorize(cur, write_tickets.identity(api, request))
            from resolution import SENTINEL_SUPPLIERS
            cur.execute('''SELECT id,name FROM suppliers WHERE active AND id=fl_supplier_id(id)
                AND btrim(supplier_name_norm(name)) <> ALL(%s::text[]) ORDER BY name''', (list(SENTINEL_SUPPLIERS),))
            suppliers = cur.fetchall()
            cur.execute("""SELECT j.*,k.name AS kept,d.name AS duplicate,e.reason,e.recorded_at
                FROM current_supplier_joins j JOIN suppliers k ON k.id=j.keep_id
                JOIN suppliers d ON d.id=j.duplicate_id JOIN supplier_join_events e ON e.id=j.id ORDER BY j.id DESC""")
            return {'suppliers': suppliers, 'joins': cur.fetchall()}

    @app.post('/supplier-joins/preview')
    def preview(request: Request, body: Pair, _: bool = Depends(api.verify_api_key)):
        with api.get_transaction() as cur:
            authorize(cur, write_tickets.identity(api, request))
            return plan(cur, body)[0]

    @app.post('/supplier-joins/confirm')
    def record(request: Request, body: Confirm, _: bool = Depends(api.verify_api_key)):
        actor = write_tickets.identity(api, request)
        try:
            with api.get_transaction() as cur:
                authorize(cur, actor)
                return confirm(cur, body, actor)
        except LockNotAvailable:
            fail('Someone is recording a change. Wait a moment and preview again.')
