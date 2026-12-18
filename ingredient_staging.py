"""One staging area. Movements never change book inventory. Lots lock before draws."""
from decimal import Decimal
from typing import Literal
from uuid import UUID

from fastapi import Depends, HTTPException, Request
from pydantic import BaseModel, Field

import permissions

ROUTES = frozenset({('GET', '/ingredient-staging'), ('POST', '/ingredient-staging')})


class Move(BaseModel, extra='forbid'):
    request_id: UUID
    lot_id: int = Field(gt=0)
    kind: Literal['stage', 'return']
    pounds: Decimal = Field(gt=0, max_digits=14, decimal_places=4)


def active(cur):
    cur.execute("SELECT 1 FROM migration_markers WHERE name='160_ingredient_staging'")
    return bool(cur.fetchone())


def layers(cur, *, lot_id=None):
    where = " AND s.lot_id=%s" if lot_id is not None else ""
    cur.execute(f"""SELECT s.*, l.product_id, s.pounds - COALESCE(sum(d.pounds)
                FILTER (WHERE d.transaction_id IS NULL OR t.effective_status='posted'),0) AS remaining
        FROM ingredient_staging s JOIN lots l ON l.id=s.lot_id
        LEFT JOIN ingredient_staging d ON d.placement=s.id
        LEFT JOIN ledger_current_transactions t ON t.id=d.transaction_id
        WHERE s.kind='stage'{where} GROUP BY s.id,l.product_id ORDER BY s.recorded_at,s.id""", (lot_id,) if lot_id is not None else ())
    return [r for r in cur.fetchall() if r['remaining'] > 0]


def draw(cur, lot_id, pounds, *, txn=None, actor=None, key=None):
    remaining = Decimal(str(pounds)).quantize(Decimal('0.0001'))
    for row in layers(cur, lot_id=lot_id):
        if row['lot_id'] != lot_id:
            continue
        take = min(row['remaining'], remaining)
        cur.execute("""INSERT INTO ingredient_staging
            (kind,lot_id,pounds,placement,transaction_id,actor_id,request_id,requested_lb)
            VALUES (%s,%s,%s,%s,%s,%s,%s,%s) RETURNING id""",
                    ('use' if txn else 'return', lot_id, take, row['id'], txn, actor, key, pounds if key else None))
        first = cur.fetchone()['id']
        if key:
            receipt, key = first, None
        remaining -= take
        if not remaining:
            break
    if txn and remaining and remaining < Decimal(str(pounds)):
        used = Decimal(str(pounds)).quantize(Decimal('0.0001'))
        cur.execute("""INSERT INTO staging_differences(lot_id,transaction_id,expected_lb,actual_lb)
            VALUES (%s,%s,%s,%s)""", (lot_id,txn,used-remaining,used))
    if not txn:
        if remaining:
            # A return without a placement is evidence only. Never leave negative staged stock.
            cur.execute("""INSERT INTO ingredient_staging(kind,lot_id,pounds,actor_id,request_id,requested_lb)
                VALUES ('return',%s,%s,%s,%s,%s) RETURNING id""",
                        (lot_id, remaining, actor, key, pounds if key else None))
            overflow = cur.fetchone()['id']
            if key:
                receipt = overflow
            cur.execute("""INSERT INTO staging_differences(lot_id,movement_id,expected_lb,actual_lb)
                VALUES (%s,%s,%s,%s)""", (lot_id, receipt, pounds-remaining, pounds))
        return receipt


def consume(cur, txn, inputs):
    if active(cur):
        # Make can also use batch substitutes, which cannot be staged.
        inputs = list(inputs)
        cur.execute("""SELECT l.id FROM lots l JOIN products p ON p.id=l.product_id
            WHERE l.id=ANY(%s::int[]) AND p.type='ingredient'""", ([i[0] for i in inputs],))
        eligible = {r['id'] for r in cur.fetchall()}
        for lot, _, quantity in inputs:
            if lot not in eligible:
                continue
            draw(cur, lot, -quantity, txn=txn)


def move(api, cur, req, actor):
    key = str(req.request_id)
    cur.execute('SELECT pg_advisory_xact_lock(hashtext(%s))', (key,))
    cur.execute('SELECT * FROM ingredient_staging WHERE request_id=%s', (key,))
    prior = cur.fetchone()
    if prior:
        if (prior['lot_id'], prior['kind'], prior['actor_id'], prior['requested_lb']) != (
                req.lot_id, req.kind, actor, req.pounds):
            raise HTTPException(409, 'That request was already used.')
        return prior['id'], True
    cur.execute("""SELECT l.id FROM lots l JOIN products p ON p.id=l.product_id
        WHERE l.id=%s AND l.status IS DISTINCT FROM 'merged' AND p.type='ingredient'
        FOR UPDATE OF l""", (req.lot_id,))
    if not cur.fetchone():
        raise HTTPException(409, 'Choose an ingredient lot.')
    if req.kind == 'return':
        return draw(cur, req.lot_id, req.pounds, actor=actor, key=key), False
    cur.execute("""INSERT INTO ingredient_staging(kind,lot_id,pounds,actor_id,request_id,requested_lb)
        VALUES ('stage',%s,%s,%s,%s,%s) RETURNING id""", (req.lot_id, req.pounds, actor, key, req.pounds))
    return cur.fetchone()['id'], False




def can_stage(cur, actor):
    """Card 03.2. A shared Make permission is insufficient on a four-name browser."""
    import os
    import person_notices

    if not actor.get('id'):
        return False
    if actor.get('role') == permissions.OWNER:
        return actor['id'] == person_notices.recipient_actor(cur, 'Michael')
    if actor.get('role') != permissions.FLOOR:
        return False
    if permissions.name_only(actor) and actor['name'] != 'Arturo':
        return False
    return (actor['id'] == person_notices.recipient_actor(cur, 'Arturo')
            or str(actor['id']) == os.getenv('STAGING_BACKUP_ACTOR_ID'))


def differences(cur, since=None):
    """Show staging-specific evidence, including use short on staging but fine on books."""
    cur.execute("""SELECT d.id,d.movement_id,d.transaction_id,d.lot_id,l.lot_code,p.name,
            m.kind,d.expected_lb,d.actual_lb,d.actual_lb-d.expected_lb AS difference_lb
        FROM staging_differences d JOIN lots l ON l.id=d.lot_id JOIN products p ON p.id=l.product_id
        LEFT JOIN ingredient_staging m ON m.id=d.movement_id
        LEFT JOIN ledger_current_transactions t ON t.id=d.transaction_id
        WHERE (d.transaction_id IS NULL OR t.effective_status='posted')
          AND (%s::timestamptz IS NULL OR d.recorded_at>%s)
        ORDER BY d.id DESC""", (since, since))
    return cur.fetchall()


def record_movement(api, cur, req, actor):
    receipt, replay = move(api, cur, req, actor)
    if not replay and req.kind == 'stage':
        # The lot is still locked. See what is physically staged including this placement.
        total = sum(r['remaining'] for r in layers(cur, lot_id=req.lot_id))
        book = Decimal(str(api.lot_on_hand(cur, req.lot_id)))
        if total > book:
            cur.execute("""INSERT INTO staging_differences(lot_id,movement_id,expected_lb,actual_lb)
                VALUES (%s,%s,%s,%s)""", (req.lot_id, receipt, book, total))
    cur.execute("""SELECT actual_lb-expected_lb AS difference_lb
                   FROM staging_differences WHERE movement_id=%s""", (receipt,))
    row = cur.fetchone()
    return receipt, replay, row['difference_lb'] if row else None


def describe_lots(cur, lots):
    import supplier_codes
    extra = supplier_codes.by_lot(cur, [r['id'] for r in lots])
    for row in lots:
        codes = [row.pop('supplier_lot_code'), *extra.get(row['id'], [])]
        row['supplier_lots'] = list(dict.fromkeys(c for c in codes if not supplier_codes.missing(c)
                                                   and c.upper() not in ('MULTIPLE', 'N/A - FOUND INVENTORY')))


def register_routes(app, api):
    @app.get('/ingredient-staging', include_in_schema=False)
    def listing(request: Request, _: bool = Depends(api.verify_api_key)):
        with api.get_transaction() as cur:
            if not active(cur):
                return {'available': False}
            if request.query_params.get('availability_only') == '1':
                return {'available': True}
            balances = {}
            for row in layers(cur):
                lot = row['lot_id']
                balances[lot] = balances.get(lot, 0) + row['remaining']
            cur.execute(f"""SELECT l.id,l.lot_code,p.name,l.supplier_lot_code,
                COALESCE(min(receipt.business_date) FILTER (WHERE receipt.type='receive'),
                         (l.received_at AT TIME ZONE 'America/New_York')::date) AS delivery_date,
                CASE WHEN (to_jsonb(p)->>'kosher_controlled')::boolean THEN
                    CASE WHEN l.kosher_tier='extra_kosher' THEN 'Yoshon' ELSE 'Regular' END
                END AS oats_section,COALESCE(sum(t.quantity_lb),0) AS book_lb
                FROM lots l JOIN products p ON p.id=l.product_id
                LEFT JOIN {api.POSTED_LINES} t ON t.lot_id=l.id
                LEFT JOIN transactions receipt ON receipt.id=t.transaction_id
                WHERE p.type='ingredient' AND l.status IS DISTINCT FROM 'merged'
                GROUP BY l.id,p.id
                ORDER BY oats_section,p.name,l.id""")
            lots = [dict(r, staged_lb=balances.get(r['id'], 0)) for r in cur.fetchall()]
            describe_lots(cur, lots)
            return {'available': True, 'lots': lots, 'differences': differences(cur)}

    @app.post('/ingredient-staging', include_in_schema=False)
    def record(req: Move, request: Request, _: bool = Depends(api.verify_api_key)):
        actor = api._actor_identity(request)
        permissions.require('make', actor)
        if not actor.get('id'):
            raise HTTPException(403, 'Choose your name first.')
        with api.get_transaction() as cur:
            if not active(cur):
                raise HTTPException(409, 'Staging is not enabled.')
            if not can_stage(cur, actor):
                raise HTTPException(403, 'Only Arturo or Michael may record staging.')
            receipt, replay, over = record_movement(api, cur, req, actor['id'])
            if not replay:
                api._record_actor_write(cur, request, 'ingredient_staging', receipt)
            return {'id': receipt, 'replayed': replay, 'over_book_lb': over if req.kind == 'stage' else None,
                    'excess_return_lb': over if req.kind == 'return' else None}


def tracked(cur):
    cur.execute("""SELECT DISTINCT l.product_id FROM ingredient_staging s
                   JOIN lots l ON l.id=s.lot_id WHERE s.kind='stage'""")
    return {r['product_id'] for r in cur.fetchall()}


def fifo(rows, placements, needed):
    """Keep placement order even for A, B, A. Tickets require one line per lot."""
    candidates = {r['id'] for r in rows}
    quantities = {}
    left = Decimal(str(needed))
    for placement in placements:
        lot = placement['lot_id']
        if lot not in candidates:
            continue
        take = min(left, placement['remaining'])
        quantities[lot] = quantities.get(lot, 0) + take
        left -= take
        if left <= 0:
            break
    if left and quantities:
        quantities[lot] += left  # shortage on the lot that ran out
    return [{'lot_id': key, 'quantity_lb': float(lb)} for key, lb in quantities.items()]


def shortages(cur, plan, states, rules):
    """One flag per lot. Keep the real book balance in the exception."""
    available = {}
    for row in layers(cur):
        lot = row['lot_id']
        available[lot] = available.get(lot, 0) + row['remaining']
    limits = {s['id']: float(available.get(s['id'], 0)) for s in states if s['id'] in available}
    books = {s['id']: float(s['on_hand_lb']) for s in states}
    capped = [dict(s, on_hand_lb=min(s['on_hand_lb'], limits.get(s['id'], s['on_hand_lb']))) for s in states]
    flags = rules.shortfalls(plan, capped)
    for flag in flags:
        lot = flag['lot_id']
        if lot in limits and limits[lot] < books[lot]:
            flag.update(staged_lb=limits[lot], on_hand_lb=books[lot],
                        balance_after_lb=round(books[lot] - flag['needed_lb'], 4))
    return flags


def outside_recipe(cur, excluded):
    """Actual staged lots outside this recipe. No inferred equivalence."""
    balances = {}
    for placement in layers(cur):
        if placement['product_id'] not in excluded:
            lot = placement['lot_id']
            balances[lot] = balances.get(lot, 0) + placement['remaining']
    if not balances:
        return []
    cur.execute("""SELECT l.id AS lot_id,l.product_id,l.lot_code,p.name
        FROM lots l JOIN products p ON p.id=l.product_id
        WHERE l.id=ANY(%s) AND l.status IS DISTINCT FROM 'merged' AND p.active
        AND NOT coalesce((to_jsonb(p)->>'kosher_controlled')::boolean,false)
        ORDER BY p.name,l.id""", (list(balances),))
    return [dict(r, staged_lb=float(balances[r['lot_id']])) for r in cur.fetchall()]
