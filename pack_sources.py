"""Unknown source of a pack shortage. Recall evidence only, never an inventory allocation."""
import hashlib
import json

import permissions


def candidates(cur, row):
    """All same-product batches through pack day. Entry order affects displayed pounds only.

    Include old lot records without standing entries too. An orphan record, a void or a
    zero balance is not evidence that the physical batch could not have been used.
    """
    cur.execute("""
        WITH pack AS (
            SELECT t.id,t.business_date,i.product_id,i.lot_id,-sum(i.quantity_lb) AS needed
            FROM ledger_current_transactions t
            JOIN ledger_current_transaction_lines i ON i.transaction_id=t.id
            JOIN products p ON p.id=i.product_id AND p.type='batch'
            WHERE t.id=%s AND t.effective_status='posted' AND t.type='pack'
              AND i.product_id=%s AND i.lot_id=%s AND i.quantity_lb<0
            GROUP BY t.id,t.business_date,i.product_id,i.lot_id
        ), movements AS (
            SELECT i.lot_id,t.business_date,t.id,t.type,i.quantity_lb,i.id AS line_id,
                   t.latest_correction_id AS make_revision,i.latest_correction_id AS line_revision
            FROM pack k JOIN ledger_current_transaction_lines i ON i.product_id=k.product_id
            JOIN ledger_current_transactions t ON t.id=i.transaction_id AND t.effective_status='posted'
        ), batches AS (
            SELECT l.id AS lot_id,l.lot_code,l.status,
                   coalesce(sum(m.quantity_lb) FILTER (
                       WHERE (m.business_date,m.id)<(k.business_date,k.id)),0) AS pounds,
                   jsonb_agg(jsonb_build_array(m.id,m.business_date,m.quantity_lb,m.line_id,
                                               m.make_revision,m.line_revision) ORDER BY m.id,m.line_id) FILTER (
                       WHERE m.type='make' AND m.quantity_lb>0 AND m.business_date<=k.business_date) AS production,
                   array_agg(DISTINCT m.id ORDER BY m.id) FILTER (
                       WHERE m.type='make' AND m.quantity_lb>0 AND m.business_date<=k.business_date) AS makes
            FROM pack k JOIN lots l ON l.product_id=k.product_id
            LEFT JOIN movements m ON m.lot_id=l.id
            GROUP BY l.id,k.business_date,k.id
            HAVING min(m.business_date)<=k.business_date OR
                   coalesce(l.received_at::date,l.created_at::date)<=k.business_date
        ), documented AS (
            SELECT i.transaction_id
            FROM ledger_current_transaction_lines i
            WHERE i.quantity_lb<0 AND i.transaction_id IN (SELECT unnest(makes) FROM batches)
            GROUP BY i.transaction_id HAVING bool_and(i.lot_id IS NOT NULL)
        )
        SELECT b.*, coalesce(b.makes <@ ARRAY(SELECT transaction_id FROM documented),false) AS has_inputs,
               k.needed-original.pounds=%s AND NOT EXISTS (
            SELECT 1 FROM shortage_evidence_claims WHERE exception_id=%s) AS deficit_ok
        FROM batches b CROSS JOIN pack k LEFT JOIN batches original ON original.lot_id=k.lot_id
        WHERE b.lot_id<>k.lot_id ORDER BY b.lot_id
    """, (row['transaction_id'], row['product_id'], row['lot_id'], row['short_lb'], row['id']))
    rows = cur.fetchall()
    lots = []
    for r in rows:
        # Never infer a production date from a label, a count or a lot creation timestamp.
        dates = {record[1] for record in r['production'] or []}
        lots.append(dict(lot_id=r['lot_id'], lot_code=r['lot_code'], book_lb=float(r['pounds']),
                         made_on=dates.pop() if len(dates) == 1 else None,
                         makes=r['makes'] or [], has_inputs=r['has_inputs'], status=r['status']))
    return lots, bool(rows and rows[0]['deficit_ok']), [r['production'] for r in rows]


def review_snapshot(cur, row, short_lb, previous):
    """Use the same evidence for display and save, even when dates stay ambiguous."""
    lots, ok, production = candidates(cur, dict(row, short_lb=short_lb))
    # The original closure and each subsequent review have their own immutable receipt.
    state = {k: row[k] for k in ('id', 'transaction_id', 'product_id', 'lot_id', 'status',
                                 'resolution_kind', 'resolution_receipt_number')}
    state.update(short_lb=str(short_lb), deficit_ok=ok, latest_review=(previous or {}).get('receipt_number'),
                 lots=lots, production=production)
    payload = json.dumps(state, sort_keys=True)
    return lots, ok, hashlib.sha256(payload.encode()).hexdigest()


def followup(row, body):
    return (row['kind'] == 'SHORTAGE' and row['status'] == 'resolved'
            and row['resolution_kind'] == body.resolution_kind == 'unverified'
            and body.possible_source_lot_ids is not None)


def latest(cur, exception_id):
    """A later review is its own XR. The original exception and all earlier XRs stay intact."""
    cur.execute("""SELECT response->'source_review' AS review FROM write_tickets
                   WHERE action='resolve_exception' AND status='committed'
                     AND result_ref->>'exception_id'=%s AND response ? 'source_review'
                   ORDER BY committed_at DESC,id DESC LIMIT 1""", (str(exception_id),))
    result = cur.fetchone()
    return result['review'] if result else None


def validate(cur, row, body, actor):
    if body.possible_source_lot_ids is None and body.source_exclusions is None:
        return None
    import exceptions_enforcement as exceptions
    permissions.require('approve_exception', actor)
    if row['kind'] != 'SHORTAGE' or body.resolution_kind != 'unverified':
        exceptions.fail(422, 'PACK_SHORTAGE_REQUIRED', 'Possible lots apply only to an unverified pack shortage.',
                        message_es='Los lotes posibles solo aplican a un faltante de empaque sin verificar.')
    cur.execute("SELECT short_lb FROM shortage_flags WHERE exception_id=%s", (row['id'],))
    flag = cur.fetchone()
    # Direct saves and ticket commits hold the exception row lock before reading this snapshot.
    lots, ok, version = (review_snapshot(cur, row, flag['short_lb'], latest(cur, row['id']))
                         if flag else ([], False, None))
    if not body.source_version or body.source_version != version:
        exceptions.fail(409, 'SOURCE_REVIEW_CHANGED',
                        'Nothing was saved. Review the shortage and batch list again before saving.',
                        message_es='No se guardó nada. Revisa de nuevo el faltante y la lista de tandas antes de guardar.')
    reasons = {i: reason.strip() for i, reason in (body.source_exclusions or {}).items()}
    included = body.possible_source_lot_ids
    if (not ok or not included or not all(reasons.values())
            or sorted([*included, *reasons]) != [l['lot_id'] for l in lots]):
        exceptions.fail(409, 'SOURCE_LIST_INCOMPLETE',
                        'Review all batch lots and give a reason for each exclusion. Check the shortage amount.',
                        message_es='Revisa todos los lotes y explica cada exclusión. Verifica el faltante.')
    return dict(possible_source_lots=[l for l in lots if l['lot_id'] not in reasons],
                excluded_source_lots=[dict(l, reason=reasons[l['lot_id']]) for l in lots if l['lot_id'] in reasons],
                unresolved_lb=float(flag['short_lb']), source_known=False)


def record_review(api, cur, row, actor, body, evidence, prepared):
    import resolution_receipts as xr
    receipt = xr.begin(api, cur, 'resolve_exception', actor,
                       {'exception_id': row['id'], **body.model_dump(exclude_none=True)}, evidence, prepared=prepared)
    review = dict(evidence, note=body.note, actor_id=actor['id'], actor_name=actor['name'],
                  receipt_number=receipt['receipt_number'], inventory_changed=False,
                  original_receipt_number=row['resolution_receipt_number'])
    return xr.finish(api, cur, receipt, dict(receipt, status='resolved', resolution_kind='unverified',
                     resolution_receipt_number=receipt['receipt_number'], source_review=review, replayed=False),
                     {'exception_id': row['id'], 'transaction_ids': [], 'lot_ids': []})


def review_current(lots, ok, resolution):
    """Use the same full comparison on the review screen and in the recall."""
    included = resolution.get('possible_source_lots') or []
    excluded = resolution.get('excluded_source_lots') or []
    reviewed = included + [{k: v for k, v in l.items() if k != 'reason'} for l in excluded]
    return bool(ok and included and all(l.get('reason', '').strip() for l in excluded)
                and sorted(reviewed, key=lambda l: l['lot_id']) == lots)


def packs(cur):
    """One row per standing pack shortage and output. Whole finished lot, across all packs."""
    cur.execute("""
        WITH affected AS (
            SELECT e.id,e.transaction_id,e.product_id,e.lot_id,e.status,e.resolution_kind,
                   e.detail->'resolution' AS resolution, f.short_lb,t.timestamp,
                   out.lot_id AS output_id, l.lot_code, p.id AS output_product_id,
                   p.name AS output_product, p.case_size_lb
            FROM exceptions e JOIN ledger_current_transactions t ON t.id=e.transaction_id
            LEFT JOIN shortage_flags f ON f.exception_id=e.id
            JOIN ledger_current_transaction_lines out ON out.transaction_id=t.id AND out.quantity_lb>0
            JOIN lots l ON l.id=out.lot_id JOIN products p ON p.id=l.product_id AND p.type='finished'
            WHERE t.type='pack' AND t.effective_status='posted' AND e.kind='SHORTAGE'
              AND (e.status IN ('open','escalated') OR e.resolution_kind='unverified')
        ), totals AS (
            SELECT i.lot_id,sum(i.quantity_lb) AS pounds,array_agg(DISTINCT t.id ORDER BY t.id) AS pack_ids
            FROM ledger_current_transaction_lines i JOIN ledger_current_transactions t ON t.id=i.transaction_id
            WHERE t.effective_status='posted' AND t.type='pack' AND i.quantity_lb>0
              AND i.lot_id IN (SELECT output_id FROM affected)
            GROUP BY i.lot_id
        )
        SELECT DISTINCT a.*,b.pounds,b.pack_ids FROM affected a JOIN totals b ON b.lot_id=a.output_id
        ORDER BY a.id,a.output_id
    """)
    result = []
    for row in cur.fetchall():
        lots, ok, _ = candidates(cur, row)
        resolution = latest(cur, row['id']) or row['resolution'] or {}
        included = resolution.get('possible_source_lots') or []
        current = review_current(lots, ok, resolution)
        # A stale or missing confirmation restores the conservative scope immediately.
        sources = included if current else lots
        if included and not current:
            # Retain earlier possibilities until reviewed, even after voiding a make.
            live = {l['lot_id'] for l in lots}
            sources = lots + [l for l in included if l['lot_id'] not in live]
        result.append(dict(row, resolution=resolution, sources=sources, pounds=float(row['pounds']),
                           confirmed=bool(current and all(l['has_inputs'] for l in included)),
                           cases=float(row['pounds']/row['case_size_lb']) if row['case_size_lb'] else None,
                           source_ids=[lot['lot_id'] for lot in sources]))
    return result


def scope(pack):
    return dict(exception_id=pack['id'], transaction_id=pack['transaction_id'],
                unresolved_lb=float(pack['short_lb']), possible_source_lots=pack['sources'],
                finished_lot_id=pack['output_id'], finished_lot=pack['lot_code'],
                pack_ids=pack['pack_ids'], packed_lb=pack['pounds'], cases=pack['cases'])
