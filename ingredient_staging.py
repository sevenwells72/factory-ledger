"""One staging area. Movements never change book inventory. Lots lock before draws."""
from datetime import datetime
from decimal import Decimal
from typing import Literal
from uuid import UUID

from fastapi import Depends, HTTPException, Request
from pydantic import BaseModel, Field

import permissions
import coconut_containers

ROUTES = frozenset({('POST', '/ingredient-staging/count'), ('GET', '/ingredient-staging'), ('POST', '/ingredient-staging')})


class Move(BaseModel, extra='forbid'):
    request_id: UUID
    lot_id: int = Field(gt=0)
    bags: int | None = Field(default=None, strict=True, gt=0, le=9999999)
    bag_label: str | None = Field(default=None, min_length=1, max_length=200, pattern=r"\S")
    happened_at: datetime | None = None
    kind: Literal['stage', 'return']
    pounds: Decimal = Field(gt=0, max_digits=14, decimal_places=4)


def active(cur):
    cur.execute("SELECT 1 FROM migration_markers WHERE name='160_ingredient_staging'")
    return bool(cur.fetchone())


def effective_movements(cur):
    # Voiding a count correction reverses both the ledger and its staging changes.
    # Retained history still follows voids when weekly counts have been disabled.
    cur.execute("SELECT to_regclass('staging_corrections') AS relation")
    if cur.fetchone()['relation']:
        return """(SELECT m.* FROM ingredient_staging m
            LEFT JOIN staging_corrections c USING(count_id,lot_id)
            LEFT JOIN ledger_current_transactions ct ON ct.id=c.transaction_id
            WHERE c.transaction_id IS NULL OR ct.effective_status='posted')"""
    return 'ingredient_staging'


def layer_query(cur, where, cutoff):
    """Effective remainder per placement. Callers supply fixed SQL predicates."""
    source = effective_movements(cur)
    return f"""SELECT s.*, l.product_id, s.pounds - COALESCE((
        SELECT sum(d.pounds) FROM {source} d
        LEFT JOIN ledger_current_transactions t ON t.id=d.transaction_id
        WHERE d.placement=s.id AND (d.transaction_id IS NULL OR t.effective_status='posted'){cutoff}),0) AS remaining
        FROM {source} s JOIN lots l ON l.id=s.lot_id
        WHERE s.kind='stage'{where}"""


def layers(cur, at=None, *, lot_id=None, historical=False):
    where = " AND s.lot_id=%s" if lot_id is not None else ""
    params = []
    cutoff = ""
    if historical and at:
        cutoff = " AND COALESCE(t.occurred_at,d.recorded_at)<=%s"
        params.append(at)
    if lot_id is not None:
        params.append(lot_id)
    cur.execute(layer_query(cur, where, cutoff), params)
    def when(row):
        return row.get('happened_at') or row['recorded_at']
    rows = sorted(cur.fetchall(), key=lambda r: (when(r), r['id']))
    return [r for r in rows if r['remaining'] > 0 and (at is None or when(r) <= at)]


def draw(cur, lot_id, pounds, *, txn=None, actor=None, key=None, count=None, at=None, label=None):
    remaining = Decimal(str(pounds)).quantize(Decimal('0.0001'))
    if not remaining:
        return
    placements = layers(cur, at, lot_id=lot_id)
    possible = []
    if txn and not count and labels_enabled(cur):
        # A later return cannot erase a label present at a backdated Make.
        historical = layers(cur, at, lot_id=lot_id, historical=True) if at else []
        possible = sorted({r['bag_label'] for r in placements + historical if r.get('bag_label')})
        if possible:
            cur.execute("""INSERT INTO staging_exposure(transaction_id,lot_id,possible_labels)
                VALUES (%s,%s,%s) ON CONFLICT DO NOTHING""", (txn,lot_id,possible))
    for row in placements:
        code = row.get('bag_label') or 'Unidentified'
        # Weekly counts identify an exact displayed row. A return may be
        # typed from the same bag with different capitalization or spaces.
        if label and (code != label if count else code.strip().casefold() != label.strip().casefold()):
            continue
        take = min(row['remaining'], remaining)
        if count and txn:
            # Count reconciliation: these pounds already left stock in this Make.
            # Both the Make and the count correction govern this draw's status.
            cur.execute("""INSERT INTO ingredient_staging(kind,lot_id,pounds,placement,transaction_id,actor_id,count_id)
                VALUES ('use',%s,%s,%s,%s,%s,%s) RETURNING id""", (lot_id,take,row['id'],txn,actor,count))
        elif count:
            cur.execute("""INSERT INTO ingredient_staging(kind,lot_id,pounds,placement,actor_id,count_id)
                VALUES ('return',%s,%s,%s,%s,%s) RETURNING id""", (lot_id, take, row['id'], actor, count))
        elif label:
            cur.execute("""INSERT INTO ingredient_staging(kind,lot_id,pounds,placement,actor_id,request_id,requested_lb,bag_label)
                VALUES ('return',%s,%s,%s,%s,%s,%s,%s) RETURNING id""",
                (lot_id,take,row['id'],actor,key,pounds if key else None,label))
        else:
            cur.execute("""INSERT INTO ingredient_staging
            (kind,lot_id,pounds,placement,transaction_id,actor_id,request_id,requested_lb)
            VALUES (%s,%s,%s,%s,%s,%s,%s,%s) RETURNING id""",
                    ('use' if txn else 'return', lot_id, take, row['id'], txn, actor, key, pounds if key else None))
        first = cur.fetchone()['id']
        if key or count:
            receipt, key = first, None
        remaining -= take
        if not remaining:
            break
    if txn and not count and remaining and remaining < Decimal(str(pounds)):
        used = Decimal(str(pounds)).quantize(Decimal('0.0001'))
        cur.execute("""INSERT INTO staging_differences(lot_id,transaction_id,expected_lb,actual_lb)
            VALUES (%s,%s,%s,%s)""", (lot_id,txn,used-remaining,used))
    if not txn:
        if remaining:
            # A return without a placement is evidence only. Never leave negative staged stock.
            if label:
                cur.execute("""INSERT INTO ingredient_staging(kind,lot_id,pounds,actor_id,request_id,requested_lb,bag_label)
                    VALUES ('return',%s,%s,%s,%s,%s,%s) RETURNING id""",
                            (lot_id, remaining, actor, key, pounds if key else None, label))
            else:
                cur.execute("""INSERT INTO ingredient_staging(kind,lot_id,pounds,actor_id,request_id,requested_lb)
                    VALUES ('return',%s,%s,%s,%s,%s) RETURNING id""",
                            (lot_id, remaining, actor, key, pounds if key else None))
            overflow = cur.fetchone()['id']
            if key:
                receipt = overflow
            cur.execute("""INSERT INTO staging_differences(lot_id,movement_id,expected_lb,actual_lb)
                VALUES (%s,%s,%s,%s)""", (lot_id, receipt, pounds-remaining, pounds))
        return receipt


def consume(cur, txn, inputs, at=None):
    if active(cur):
        # Make can also use batch substitutes, which cannot be staged.
        inputs = list(inputs)
        cur.execute("""SELECT l.id FROM lots l JOIN products p ON p.id=l.product_id
            WHERE l.id=ANY(%s::int[]) AND p.type='ingredient'""", ([i[0] for i in inputs],))
        eligible = {r['id'] for r in cur.fetchall()}
        for lot, _, quantity in inputs:
            if lot not in eligible:
                continue
            draw(cur, lot, -quantity, txn=txn, at=at)


def record_fault(cur, txn, at, error, logger):
    """Keep failed staging work with the Make; this writes no movements or stock."""
    from psycopg2.extras import Json

    cur.execute("""SELECT l.lot_id,-sum(l.quantity_lb) AS pounds
        FROM transaction_lines l JOIN products p ON p.id=l.product_id
        WHERE l.transaction_id=%s AND l.quantity_lb<0 AND p.type='ingredient'
        GROUP BY l.lot_id ORDER BY l.lot_id""", (txn,))
    inputs = [dict(lot_id=r['lot_id'], pounds=str(r['pounds'])) for r in cur.fetchall()]
    possible = None
    # Even a failed label read must leave the transaction usable for the fault row.
    cur.execute('SAVEPOINT staging_fault_labels_sp')
    try:
        if labels_enabled(cur):
            possible = {}
            for row in inputs:
                lot = row['lot_id']
                present = layers(cur, at, lot_id=lot) + layers(cur, at, lot_id=lot, historical=True)
                possible[str(lot)] = sorted({r['bag_label'] for r in present if r.get('bag_label')})
    except Exception:
        cur.execute('ROLLBACK TO SAVEPOINT staging_fault_labels_sp')
        logger.exception('STAGING_FAULT_LABELS_FAILED Make #%s', txn)
        possible = None
    finally:
        cur.execute('RELEASE SAVEPOINT staging_fault_labels_sp')
    cur.execute("""INSERT INTO staging_faults(transaction_id,inputs,make_at,possible_labels,error)
        VALUES (%s,%s,%s,%s,%s)""", (txn, Json(inputs), at, Json(possible) if possible is not None else None, str(error)))


def faults(cur):
    cur.execute("""SELECT f.* FROM staging_faults f
        JOIN ledger_current_transactions t ON t.id=f.transaction_id
        WHERE t.type='make' AND t.effective_status='posted' AND f.resolved_at IS NULL
        ORDER BY f.id DESC""")
    return cur.fetchall()


def move(api, cur, req, actor):
    key = str(req.request_id)
    cur.execute('SELECT pg_advisory_xact_lock(hashtext(%s))', (key,))
    cur.execute('SELECT * FROM ingredient_staging WHERE request_id=%s', (key,))
    prior = cur.fetchone()
    if prior:
        if (prior.get('bag_label'), prior.get('happened_at'), prior['lot_id'], prior['kind'], prior['actor_id'], prior['requested_lb']) != (
                req.bag_label, req.happened_at, req.lot_id, req.kind, actor, req.pounds):
            raise HTTPException(409, 'That request was already used.')
        return prior['id'], True
    cur.execute("""SELECT l.id,(p.name ILIKE '%%coconut%%' OR coalesce(p.odoo_code IN ('11013','11014'),false)) AS coconut
        FROM lots l JOIN products p ON p.id=l.product_id
        WHERE l.id=%s AND l.status IS DISTINCT FROM 'merged' AND p.type='ingredient'
        FOR UPDATE OF l""", (req.lot_id,))
    selected = cur.fetchone()
    if not selected:
        raise HTTPException(409, 'Choose an ingredient lot.')
    coconut = selected['coconut'] and labels_enabled(cur)
    if coconut and not req.bag_label:
        raise HTTPException(422, 'Read the supplier lot from the coconut bag or select No lot on label.')
    if (req.bag_label or req.bags) and not coconut:
        raise HTTPException(422, 'Choose a coconut lot for this label.')
    if req.kind == 'return':
        receipt = draw(cur, req.lot_id, req.pounds, actor=actor, key=key, label=req.bag_label)
        return receipt, False
    if coconut:
        cur.execute("""INSERT INTO ingredient_staging(kind,lot_id,pounds,actor_id,request_id,requested_lb,happened_at,bag_label)
            VALUES ('stage',%s,%s,%s,%s,%s,%s,%s) RETURNING id""",
            (req.lot_id,req.pounds,actor,key,req.pounds,req.happened_at,req.bag_label))
        return cur.fetchone()['id'], False
    if req.happened_at:
        cur.execute("""INSERT INTO ingredient_staging(kind,lot_id,pounds,actor_id,request_id,requested_lb,happened_at)
            VALUES ('stage',%s,%s,%s,%s,%s,%s) RETURNING id""",
            (req.lot_id,req.pounds,actor,key,req.pounds,req.happened_at))
        return cur.fetchone()['id'], False
    cur.execute("""INSERT INTO ingredient_staging(kind,lot_id,pounds,actor_id,request_id,requested_lb)
        VALUES ('stage',%s,%s,%s,%s,%s) RETURNING id""", (req.lot_id, req.pounds, actor, key, req.pounds))
    return cur.fetchone()['id'], False




class Difference(BaseModel, extra='forbid'):
    bag_label: str | None = Field(default=None, min_length=1, max_length=200, pattern=r'\S')
    lot_id: int = Field(gt=0)
    counted_lb: Decimal = Field(ge=0, max_digits=14, decimal_places=4)
    reason: str = Field(min_length=1, max_length=500, pattern=r'\S')


class Count(BaseModel, extra='forbid'):
    request_id: UUID
    snapshot: str
    differences: list[Difference]


def snapshot(rows, reviews=(), *, cur=None):
    from hashlib import sha256
    text = '|'.join(f"{r['id']}={r['remaining']}" for r in rows)
    # A full Count can turn the very same staging change into a second debit
    # or credit, even if nothing has moved in staging since the form opened.
    text += ''.join(f"|review:{r['count_id']}:{r['lot_id']}:{r['resolved_by_count']}" for r in reviews)
    if cur is not None:
        # Include ordinary whole-lot counts too, even a match with no posting.
        # Weekly can add a previously unstaged ingredient, so cover every lot.
        cur.execute("""SELECT c.id,ct.effective_status FROM stock_counts c
            JOIN products p ON p.id=c.product_id
            LEFT JOIN transactions t ON t.id=c.transaction_id
            LEFT JOIN ledger_current_transactions ct ON ct.id=c.transaction_id
            WHERE p.type='ingredient' AND (c.client_request_id IS NOT NULL
                OR (t.reason_code='stock_count' AND t.ticket_id IS NOT NULL))
            ORDER BY c.id""")
        text += ''.join(f"|count:{r['id']}:{r['effective_status']}" for r in cur.fetchall())
    return sha256(text.encode()).hexdigest()


def counting(cur):
    cur.execute("SELECT 1 FROM migration_markers WHERE name='161_staging_counts'")
    return bool(cur.fetchone())


def count_adjustment(api, cur, request, actor, count, lot, book, delta, reason):
    """Post one net lot difference. The physical count covers staging, not the rest of storage."""
    import stock_counts
    import adjustment_alerts

    cur.execute("""SELECT p.id,p.name,p.type,p.uom,l.lot_code FROM products p
                   JOIN lots l ON l.product_id=p.id WHERE l.id=%s""", (lot,))
    product = cur.fetchone()
    note = f"Staging count #{count} — " + reason
    cur.execute("""INSERT INTO transactions(type, timestamp, occurred_at, adjust_reason, adjust_reason_es,
                   notes, operator_id, entered_by_actor_id, reason_code)
                   VALUES ('adjust',clock_timestamp(),clock_timestamp(),'Weekly staging count',
                   'Conteo semanal de preparación',%s,%s,%s,'stock_count')
                   RETURNING id,occurred_at,business_date""", (note, api._operator_id(request), actor))
    txn = cur.fetchone()
    cur.execute('INSERT INTO staging_corrections(count_id,lot_id,transaction_id) VALUES (%s,%s,%s)',
                (count, lot, txn['id']))
    cur.execute("""INSERT INTO transaction_lines(transaction_id,product_id,lot_id,quantity_lb)
                   VALUES (%s,%s,%s,%s)""", (txn['id'], product['id'], lot, delta))
    stock_counts.keep(cur, transaction_id=txn['id'], product_id=product['id'], lot_id=lot,
                      counted_at=txn['occurred_at'], after_lb=book+delta, change_lb=delta,
                      reason_code=stock_counts.REASON, reason=note, actor_id=actor)
    if api.trace_emit_enabled():
        api.emit_trace_event(cur, txn['id'], 'adjust', 'object', [(lot, 'adjusted', float(delta))],
                             txn['occurred_at'], txn['business_date'], operator_id=api.actor_name(request))
    adjustment_alerts.queue_if_large(api, cur, txn['id'], 'adjust', dict(product, lot_id=lot), float(delta))


def undrawn_makes(cur, current, lot):
    """Posted Make pounds not yet assigned to staging, including earlier count explanations."""
    opened = [r.get('happened_at') or r['recorded_at'] for r in current if r['lot_id'] == lot]
    if not opened:
        return []
    # A placement typed after a Make cannot tell us its actual time. Conservatively
    # include that plant day's Makes, as well as later entries backdated before it.
    # Earlier days' historical use must not explain a new placement's discrepancy.
    source = effective_movements(cur)
    cur.execute(f"""WITH start AS (
        SELECT date_trunc('day',%s::timestamptz AT TIME ZONE 'America/New_York')
               AT TIME ZONE 'America/New_York' AS stamp)
        SELECT t.id AS transaction_id, -sum(l.quantity_lb) - COALESCE((
            SELECT sum(s.pounds) FROM {source} s
            WHERE s.transaction_id=t.id AND s.lot_id=%s AND s.kind='use'),0) AS undrawn_lb
        FROM ledger_current_transactions t
        JOIN ledger_current_transaction_lines l ON l.transaction_id=t.id
        CROSS JOIN start
        WHERE t.type='make' AND t.effective_status='posted' AND l.lot_id=%s AND l.quantity_lb<0
          AND (t.occurred_at>=start.stamp OR t.timestamp>=start.stamp)
        GROUP BY t.id,t.timestamp ORDER BY t.timestamp,t.id""", (min(opened),lot,lot))
    return [dict(r) for r in cur.fetchall() if r['undrawn_lb'] > 0]


def weekly(api, cur, request, req, actor):
    from psycopg2.extras import Json
    import stock_counts
    key = str(req.request_id)
    cur.execute('SELECT pg_advisory_xact_lock(hashtext(%s))', (key,))
    cur.execute('SELECT * FROM staging_counts WHERE request_id=%s', (key,))
    old = cur.fetchone()
    data = req.model_dump(mode='json')
    if old:
        if old['actor_id'] != actor or old['submission'] != data:
            raise HTTPException(409, 'Count request already used.')
        reviews = stock_counts.staging_reviews(cur, count_id=old['id'])
        return {'id': old['id'], 'replayed': True, 'pending_lot_ids': [r['lot_id'] for r in reviews]}
    ids = sorted({r.lot_id for r in req.differences})
    if len({(r.lot_id,r.bag_label) for r in req.differences}) != len(req.differences):
        raise HTTPException(422, 'Count each lot once.')
    cur.execute("""SELECT l.id,(p.name ILIKE '%%coconut%%' OR p.odoo_code IN ('11013','11014')) AS coconut
        FROM lots l JOIN products p ON p.id=l.product_id WHERE l.id=ANY(%s::int[])
        AND l.status IS DISTINCT FROM 'merged' AND p.type='ingredient' ORDER BY l.id FOR UPDATE OF l""", (ids,))
    selected = cur.fetchall()
    enabled = labels_enabled(cur)
    coconut = {r['id'] for r in selected if enabled and r['coconut']}
    if any(bool(d.bag_label) != (d.lot_id in coconut) for d in req.differences):
        raise HTTPException(422, 'Count coconut separately by bag label.')
    if len(selected) != len(ids):
        raise HTTPException(409, 'Choose an ingredient lot.')
    current = layers(cur)
    reviews = stock_counts.staging_reviews(cur, 'all')
    if req.snapshot != snapshot(current, reviews, cur=cur):
        raise HTTPException(409, 'Staging or a count changed. Refresh and check the differences.')
    expected = {}
    by_label = {}
    for row in current:
        lot = row['lot_id']
        expected[lot] = expected.get(lot, 0) + row['remaining']
        key_label = (lot, row.get('bag_label') or 'Unidentified')
        by_label[key_label] = by_label.get(key_label, 0) + row['remaining']
    evidence = {k: str(v) for k, v in expected.items()}
    if enabled:
        evidence['placements'] = [
            {'id': r['id'], 'lot_id': r['lot_id'], 'bag_label': r.get('bag_label'),
             'remaining_lb': str(r['remaining'])} for r in current]
    # Plan the movements first so the immutable count includes every deferred
    # lot after netting all its labels and subtracting only unexplained losses.
    draws, additions = [], []
    observed = expected.copy()
    changes = {lot: Decimal(0) for lot in ids}
    undrawn = {lot: undrawn_makes(cur, current, lot) for lot in ids}
    for diff in req.differences:
        before = (by_label.get((diff.lot_id, diff.bag_label), 0) if diff.bag_label
                  else expected.get(diff.lot_id, 0))
        delta = diff.counted_lb - before
        observed[diff.lot_id] = observed.get(diff.lot_id, 0) + delta
        if delta < 0:
            missing = -delta
            for make in undrawn[diff.lot_id]:
                explained = min(missing, make['undrawn_lb'])
                if not explained:
                    continue
                draws.append((diff, explained, make['transaction_id']))
                make['undrawn_lb'] -= explained
                missing -= explained
            # Only the unexplained difference changes book stock.
            changes[diff.lot_id] -= missing
            if missing:
                draws.append((diff, missing, None))
        elif delta > 0:
            additions.append((diff, delta))
            changes[diff.lot_id] += delta

    # A later staging-only recount cannot settle the earlier discrepancy.
    # In particular, finding the missing bags must not credit undebited stock.
    open_lots = {r['lot_id'] for r in reviews if r['resolved_by_count'] is None}
    adjustments, deferred = [], []
    for lot, delta in changes.items():
        if not delta:
            continue
        book = Decimal(str(api.lot_on_hand(cur, lot)))
        reason = ' / '.join(d.reason for d in req.differences if d.lot_id == lot)
        if book + delta < 0 or lot in open_lots:
            deferred.append(dict(lot_id=lot, book_lb=str(book), staged_lb=str(expected.get(lot, 0)),
                                 observed_lb=str(observed[lot]), delta_lb=str(delta), reason=reason))
        else:
            adjustments.append((lot, book, delta, reason))
    if deferred:
        evidence['deferred'] = deferred
    cur.execute("""INSERT INTO staging_counts(request_id,actor_id,expected,submission)
        VALUES (%s,%s,%s,%s) RETURNING id""",
                (key, actor, Json(evidence), Json(data)))
    count = cur.fetchone()['id']
    for diff, pounds, txn in draws:
        draw(cur, diff.lot_id, pounds, txn=txn, actor=actor, count=count, label=diff.bag_label)
    for diff, delta in additions:
        if diff.bag_label:
            cur.execute("""INSERT INTO ingredient_staging(kind,lot_id,pounds,actor_id,count_id,bag_label)
                VALUES ('stage',%s,%s,%s,%s,%s)""", (diff.lot_id, delta, actor, count, diff.bag_label))
        else:
            cur.execute("""INSERT INTO ingredient_staging(kind,lot_id,pounds,actor_id,count_id)
                VALUES ('stage',%s,%s,%s,%s)""", (diff.lot_id, delta, actor, count))
    for lot, book, delta, reason in adjustments:
        count_adjustment(api, cur, request, actor, count, lot, book, delta, reason)
    return {'id': count, 'replayed': False, 'pending_lot_ids': [d['lot_id'] for d in deferred]}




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
    @app.post('/ingredient-staging/count', include_in_schema=False)
    def count(req: Count, request: Request, _: bool = Depends(api.verify_api_key)):
        import stock_counts
        actor = api._actor_identity(request)
        permissions.require('adjust', actor)
        with api.get_transaction() as cur:
            if not counting(cur) or not actor.get('id'):
                raise HTTPException(403, 'Named count required.')
            stock_counts.require_reviewer(cur, actor)
            return weekly(api, cur, request, req, actor['id'])

    @app.get('/ingredient-staging', include_in_schema=False)
    def listing(request: Request, _: bool = Depends(api.verify_api_key)):
        import stock_counts
        with api.get_transaction() as cur:
            if not active(cur):
                return {'available': False}
            allowed = can_stage(cur, api._actor_identity(request))
            if request.query_params.get('availability_only') == '1':
                return {'available': True, 'can_stage': allowed}
            labels = labels_enabled(cur)
            enabled = counting(cur)
            last = since = None
            if enabled:
                cur.execute("""SELECT max(recorded_at AT TIME ZONE 'America/New_York')::date AS day, max(recorded_at) AS stamp FROM staging_counts""")
                latest = cur.fetchone()
                last, since = latest['day'], latest['stamp']
            reviews = stock_counts.staging_reviews(cur, 'all') if enabled else []
            current = layers(cur)
            shown = snapshot(current, reviews, cur=cur if enabled else None)
            balances = {}
            codes = {}
            for row in current:
                lot = row['lot_id']
                balances[lot] = balances.get(lot, 0) + row['remaining']
                section = codes.setdefault(lot, {})
                code = row.get('bag_label') or 'Unidentified'
                section[code] = section.get(code, 0) + row['remaining']
            cur.execute(f"""SELECT l.id,l.lot_code,p.name,l.supplier_lot_code,
                COALESCE(min(receipt.business_date) FILTER (WHERE receipt.type='receive'),
                         (l.received_at AT TIME ZONE 'America/New_York')::date) AS delivery_date,
                (p.name ILIKE '%%coconut%%' OR p.odoo_code IN ('11013','11014')) AS coconut,
                CASE WHEN (to_jsonb(p)->>'kosher_controlled')::boolean THEN
                    CASE WHEN l.kosher_tier='extra_kosher' THEN 'Yoshon' ELSE 'Regular' END
                END AS oats_section,COALESCE(sum(t.quantity_lb),0) AS book_lb
                FROM lots l JOIN products p ON p.id=l.product_id
                LEFT JOIN {api.POSTED_LINES} t ON t.lot_id=l.id
                LEFT JOIN transactions receipt ON receipt.id=t.transaction_id
                WHERE p.type='ingredient' AND l.status IS DISTINCT FROM 'merged'
                GROUP BY l.id,p.id
                ORDER BY oats_section,p.name,l.id""")
            lots = [dict(r, staged_lb=balances.get(r['id'], 0),
                         labels=codes.get(r['id'], {}) if labels and r['coconut'] else {})
                    for r in cur.fetchall()]
            describe_lots(cur, lots)
            return {'bag_checks': labels and coconut_containers.checks_enabled(cur),
                    'faults': faults(cur),
                    'differences': differences(cur, since), 'snapshot': shown, 'available': True, 'labels': labels,
                    'can_stage': allowed, 'counting': enabled, 'last_count': last, 'lots': lots}

    @app.post('/ingredient-staging', include_in_schema=False)
    def record(req: Move, request: Request, _: bool = Depends(api.verify_api_key)):
        actor = api._actor_identity(request)
        permissions.require('make', actor)
        if not actor.get('id'):
            raise HTTPException(403, 'Choose your name first.')
        with api.get_transaction() as cur:
            if not active(cur):
                raise HTTPException(409, 'Staging is not enabled.')
            if req.happened_at:
                if req.kind != 'stage' or not counting(cur):
                    raise HTTPException(422, 'Only staging placements can be backdated.')
                req.happened_at, _ = api.validate_inventory_occurred_at(req.happened_at, False, request)
            if not can_stage(cur, actor):
                raise HTTPException(403, 'Only Arturo or Michael may record staging.')
            receipt, replay, over = record_movement(api, cur, req, actor['id'])
            warning = coconut_containers.check_bags(api, cur, req, receipt, replay)
            if not replay:
                api._record_actor_write(cur, request, 'ingredient_staging', receipt)
            return {'id': receipt, 'replayed': replay, 'over_book_lb': over if req.kind == 'stage' else None,
                    'bag_warning': warning, 'excess_return_lb': over if req.kind == 'return' else None}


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
        last = lot
        left -= take
        if left <= 0:
            break
    if left and quantities:
        quantities[last] += left  # shortage on the lot that ran out
    return [{'lot_id': key, 'quantity_lb': float(lb)} for key, lb in quantities.items()]


def shortages(cur, plan, states, rules, at=None):
    """One flag per lot. Keep the real book balance in the exception."""
    available = {}
    for row in layers(cur, at):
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


def outside_recipe(cur, excluded, at=None):
    """Actual staged lots outside this recipe. No inferred equivalence."""
    balances = {}
    for placement in layers(cur, at):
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


def labels_enabled(cur):
    cur.execute("SELECT 1 FROM migration_markers WHERE name='162_staged_coconut'")
    return bool(cur.fetchone())


def batch_labels(cur, transactions):
    """Placement evidence for posted Makes. Never infer a code for excess use."""
    if not transactions or not labels_enabled(cur):
        return []
    cur.execute("""SELECT d.transaction_id,d.lot_id,l.lot_code,s.bag_label,
            d.pounds AS quantity_lb,s.id AS placement,e.possible_labels,
            'First staged, first used (assumed)' AS attribution
        FROM ingredient_staging d JOIN ingredient_staging s ON s.id=d.placement
        LEFT JOIN staging_exposure e ON e.transaction_id=d.transaction_id AND e.lot_id=d.lot_id
        JOIN ledger_current_transactions t ON t.id=d.transaction_id
        JOIN lots l ON l.id=d.lot_id JOIN products p ON p.id=l.product_id
        WHERE d.transaction_id=ANY(%s) AND t.effective_status='posted'
          AND to_jsonb(d)->>'count_id' IS NULL
          AND (s.bag_label IS NOT NULL OR p.name ILIKE '%%coconut%%' OR p.odoo_code IN ('11013','11014'))
        ORDER BY d.transaction_id,d.id""", (sorted(transactions),))
    draws = [dict(r, quantity_lb=float(r['quantity_lb'])) for r in cur.fetchall()]
    # A late Make may have evidence but no remaining placement to draw today.
    cur.execute("""SELECT e.transaction_id,e.lot_id,l.lot_code,e.possible_labels
        FROM staging_exposure e JOIN ledger_current_transactions t ON t.id=e.transaction_id
        JOIN lots l ON l.id=e.lot_id
        WHERE e.transaction_id=ANY(%s) AND t.effective_status='posted'
          AND NOT EXISTS (SELECT FROM ingredient_staging d WHERE d.transaction_id=e.transaction_id
                          AND d.lot_id=e.lot_id AND to_jsonb(d)->>'count_id' IS NULL)
        ORDER BY e.transaction_id,e.lot_id""", (sorted(transactions),))
    return draws + [dict(r, quantity_lb=None, placement=None, bag_label=None,
                         attribution='Possible exposure only') for r in cur.fetchall()]


def recall_batches(cur, code, product_id):
    if not labels_enabled(cur):
        return []
    cur.execute("""SELECT e.transaction_id, e.lot_id, b.lot_code AS batch_lot_code, e.possible_labels
        FROM staging_exposure e
        JOIN ledger_current_transactions t ON t.id=e.transaction_id AND t.effective_status='posted'
        JOIN ledger_current_transaction_lines tl ON tl.transaction_id=t.id AND tl.quantity_lb>0
        JOIN lots b ON b.id=tl.lot_id JOIN lots l ON l.id=e.lot_id
        WHERE (%s::int IS NULL OR l.product_id=%s)
          AND EXISTS (SELECT FROM unnest(e.possible_labels) label WHERE lower(trim(label))=lower(%s))
        ORDER BY e.transaction_id,e.lot_id""", (product_id,product_id,code.strip()))
    return cur.fetchall()
