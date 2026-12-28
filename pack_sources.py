"""Unknown source of a pack shortage. Recall evidence only, never an inventory allocation."""
import permissions


def options(cur, row):
    """Other lots of this batch product with stock before this pack, including since-depleted lots.

    Include earlier business days entered late. On the pack day use posting order.
    Recheck the actual input and deficit after voids or corrections.
    """
    cur.execute("""
        WITH pack AS (
            SELECT t.id, x.business_date, i.product_id, i.lot_id, -sum(i.quantity_lb) AS needed
            FROM ledger_current_transactions t JOIN transactions x ON x.id=t.id
            JOIN ledger_current_transaction_lines i ON i.transaction_id=t.id
            JOIN products p ON p.id=i.product_id AND p.type='batch'
            WHERE t.id=%s AND t.effective_status='posted' AND t.type='pack'
              AND i.product_id=%s AND i.lot_id=%s AND i.quantity_lb<0
            GROUP BY t.id,x.business_date,i.product_id,i.lot_id
        ), balances AS (
            SELECT l.id AS lot_id,l.lot_code,sum(i.quantity_lb) AS pounds,
                   bool_or(t.type='make' AND i.quantity_lb>0) AS made
            FROM pack k JOIN ledger_current_transaction_lines i ON i.product_id=k.product_id
            JOIN ledger_current_transactions t ON t.id=i.transaction_id AND t.effective_status='posted'
            JOIN transactions x ON x.id=t.id JOIN lots l ON l.id=i.lot_id AND l.product_id=i.product_id
            WHERE (x.business_date,t.id)<(k.business_date,k.id)
            GROUP BY l.id,l.lot_code
        )
        SELECT b.lot_id,b.lot_code,b.made,b.pounds
        FROM balances b CROSS JOIN pack k LEFT JOIN balances original ON original.lot_id=k.lot_id
        WHERE b.lot_id<>k.lot_id AND b.pounds>0 AND k.needed-coalesce(original.pounds,0)=%s
          AND NOT EXISTS (SELECT 1 FROM shortage_evidence_claims WHERE exception_id=%s)
        ORDER BY b.lot_id
    """, (row['transaction_id'], row['product_id'], row['lot_id'], row['short_lb'], row['id']))
    lots = cur.fetchall()
    if not all(l['made'] for l in lots) or sum(l['pounds'] for l in lots) < row['short_lb']:
        return []
    return [dict(lot_id=l['lot_id'], lot_code=l['lot_code']) for l in lots]


def validate(cur, row, body, actor):
    """Submitting the list is the owner's explicit confirmation that it is exhaustive."""
    if body.possible_source_lot_ids is None:
        return None
    import exceptions_enforcement as exceptions
    permissions.require('approve_exception', actor)
    if row['kind'] != 'SHORTAGE' or body.resolution_kind != 'unverified':
        exceptions.fail(422, 'PACK_SHORTAGE_REQUIRED', 'Possible lots apply only to an unverified pack shortage.',
                        message_es='Los lotes posibles solo aplican a un faltante de empaque sin verificar.')
    cur.execute("SELECT short_lb FROM shortage_flags WHERE exception_id=%s", (row['id'],))
    flag = cur.fetchone()
    lots = options(cur, dict(row, short_lb=flag['short_lb'])) if flag else []
    if not lots or sorted(body.possible_source_lot_ids) != [l['lot_id'] for l in lots]:
        exceptions.fail(409, 'SOURCE_LIST_INCOMPLETE',
                        'Review all possible batch lots again. The list is incomplete or has changed.',
                        message_es='Revisa todos los lotes posibles. La lista está incompleta o cambió.')
    return dict(possible_source_lots=lots, unresolved_lb=float(flag['short_lb']), source_known=False)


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
        resolution = row['resolution'] or {}
        sources = resolution.get('possible_source_lots') or []
        result.append(dict(row, sources=sources, pounds=float(row['pounds']),
                           cases=float(row['pounds']/row['case_size_lb']) if row['case_size_lb'] else None,
                           source_ids=[lot['lot_id'] for lot in sources]))
    return result


def scope(pack):
    return dict(exception_id=pack['id'], transaction_id=pack['transaction_id'],
                unresolved_lb=float(pack['short_lb']), possible_source_lots=pack['sources'],
                finished_lot_id=pack['output_id'], finished_lot=pack['lot_code'],
                pack_ids=pack['pack_ids'], packed_lb=pack['pounds'], cases=pack['cases'])
