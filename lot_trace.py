"""Read-only lot history and forward exposure, using posted current ledger lines.

Lot IDs are identities. Transactions are edges: identical repeated makes must
remain separate. Forward exposure is conservative (all stock sharing a lot),
not an assertion of physically verified ingredient allocation.
"""
from datetime import date, datetime
from zoneinfo import ZoneInfo

import supplier_joins
from collections import deque

import wrong_lot
import packing_day


def supplier_entries(cur, lot_id):
    """Recorded lot-level source metadata, never an allocation to a receipt."""
    supplier_joins.query(cur, """SELECT e.supplier_lot_code, COALESCE(s.name, e.supplier_name) AS supplier_name,
                          e.quantity_lb, e.notes
                   FROM lot_supplier_codes e LEFT JOIN suppliers s ON s.id=fl_supplier_id(e.supplier_id)
                   WHERE e.lot_id=%s ORDER BY e.id""", (lot_id,))
    return [dict(r, quantity_lb=float(r['quantity_lb']) if r['quantity_lb'] is not None else None)
            for r in cur.fetchall()]


# Shared by the four direct trace reads. t is the current transaction and so
# the linked order. No join here is allowed to multiply a ledger line.
SHIPMENT_FIELDS = """
    t.effective_record AS shipment_record, t.business_date AS original_day,
    t.occurred_at AS original_time,
    ARRAY(SELECT DISTINCT c.name FROM customers c
          WHERE c.id=so.customer_id OR c.id IN (
             SELECT x.customer_id FROM shipment_lines sl
             JOIN sales_order_lines z ON z.id=sl.sales_order_line_id
             JOIN sales_orders x ON x.id=z.sales_order_id
             WHERE sl.transaction_id=t.id)) AS linked_customers,
    ARRAY(SELECT DISTINCT c.name FROM shipments s JOIN customers c ON c.id=s.customer_id
          WHERE s.transaction_id=t.id OR s.id IN (
             SELECT shipment_id FROM shipment_lines WHERE transaction_id=t.id)) AS shipment_customers,
    CASE WHEN nullif(trim(t.effective_record->>'customer_name'),'') IS NULL THEN
        EXISTS (SELECT 1 FROM ledger_corrections a WHERE a.target_table='transactions'
                AND a.target_id=t.id AND a.event_type='amend'
                AND (a.previous_values->>'customer_name') IS DISTINCT FROM
                    (a.replacement_values->>'customer_name')) ELSE false END AS recipient_changed,
"""


def apply_shipment_record(row, api=None):
    """Project the current amendment without changing signed timestamps or historical rows."""
    record = row.pop('shipment_record')
    original_day = row.pop('original_day')
    original_time = row.pop('original_time')
    original_name = row.get('customer_name')
    original_bol = row.get('bol_reference')
    checks = []
    ambiguous = False
    for field in ('customer_name', 'order_reference', 'bol_reference'):
        value = record.get(field, row.get(field))
        if value is not None and not isinstance(value, str):
            value = None
            checks.append('Invalid ' + field.replace('_', ' '))
            if field == 'customer_name':
                ambiguous = True
        row[field] = value
    if original_bol != row['bol_reference']:
        row['paper_amended'] = True
    names = row.pop('linked_customers', None) or []
    if len(set(names)) > 1 or (names and row['customer_name'] and row['customer_name'] not in names):
        ambiguous = True
        checks.append('Recipient differs from the linked order. Check signed shipping papers.')
    snapshots = row.pop('shipment_customers', None) or []
    if snapshots and row['customer_name'] and set(snapshots) != {row['customer_name']}:
        checks.append('Recipient differs from the shipment as first recorded. Verify the amended paper.')
    changed = row.pop('recipient_changed', False)
    if not (row['customer_name'] or '').strip() and (original_name or changed):
        ambiguous = True
        checks.append('Shipment recipient was cleared. Check signed shipping papers.')
    # JSON timestamps carry an offset. Compare instants, since a session can use a different zone.
    try:
        raw = record.get('occurred_at')
        occurred = datetime.fromisoformat(raw) if raw else None
        if occurred:
            occurred.astimezone(ZoneInfo('America/New_York'))  # reject dates outside the local range
        if (occurred is not None and occurred.tzinfo is None) or (occurred is None and original_time is not None):
            raise ValueError
    except (TypeError, ValueError, OverflowError):
        occurred = None
        checks.append('Check the amended shipment time.')
    try:
        day = date.fromisoformat(record.get('business_date'))
        if day == original_day and occurred and occurred != original_time:
            day = occurred.astimezone(ZoneInfo('America/New_York')).date()
    except (TypeError, ValueError, OverflowError):
        day = None
        checks.append('Check the amended shipment date.')
    row['business_date'] = day
    if api is not None:
        row['entered_at'] = row['shipped_at']
        row.update(api._trace_stamp('shipped', occurred))
        if row['shipped_date'] != (day.isoformat() if day else None):
            row['shipped_date'] = day.isoformat() if day else None
            row['shipped_time'] = None
    if checks:
        row.update(review_required=True, review_reasons=checks, recipient_unresolved=ambiguous)
    return row


def forward(cur, lot_id, api, corrections=None, *, additional_roots=()):
    """Complete closure in a fixed number of set-based queries, independent of lot count.

    Materialize current posted make/pack lines once. UNION (not UNION ALL)
    terminates cycles without a depth/fanout cap. The other four queries fetch
    metadata/balances, receipts, supplier entries and shipments for the closure.

    Wrong-lot corrections (118, wrong_lot.py) are read first and add to the closure; nothing
    recorded is removed. corrections: None reads them, a list reuses them, False leaves them out
    (holds). The lot really used reaches the batch or shipment it went into ("corrected"); when
    that entry is not known, the two lots are linked both ways and what is reached only through
    such a link is marked "possible".
    """
    roots = list(dict.fromkeys([lot_id, *additional_roots]))
    if corrections is None:
        corrections=wrong_lot.corrections(cur,api)
    corrections=corrections or []
    corrected=[c for c in corrections if c['link']=='corrected']
    links=[]        # (from lot, to lot, 'corrected' | 'possible')
    for c in corrections:
        if c['link']=='possible':
            a,b=c['recorded_lot']['lot_id'],c['used_lot']['lot_id']
            links+=[(a,b,'possible'),(b,a,'possible')]
    for c in corrected:
        links+=[(c['used_lot']['lot_id'],o['lot_id'],'corrected') for o in c['entry']['outputs'] if o['lot_id'] is not None]
    cur.execute("""
        WITH RECURSIVE posted AS MATERIALIZED (
            SELECT t.id, t.type, t.timestamp, tl.lot_id, tl.product_id, tl.quantity_lb,
                   """ + packing_day.PARTIAL_LINE + """ AS trace_only
            FROM ledger_current_transactions t
            JOIN ledger_current_transaction_lines tl ON tl.transaction_id=t.id
            WHERE t.effective_status='posted' AND t.type IN ('make','pack')
        ), consumed AS MATERIALIZED (
            SELECT id, type, timestamp, lot_id, -SUM(quantity_lb) AS quantity_used
            FROM posted WHERE quantity_lb<0 OR trace_only GROUP BY id,type,timestamp,lot_id
        ), produced AS MATERIALIZED (
            SELECT id, lot_id, product_id, SUM(quantity_lb) AS output_quantity
            FROM posted WHERE quantity_lb>0 GROUP BY id,lot_id,product_id
        ), edges AS MATERIALIZED (
            SELECT c.id AS transaction_id,c.type,c.timestamp,c.lot_id AS source_lot_id,
                   c.quantity_used,o.lot_id,o.product_id,o.output_quantity
            FROM consumed c LEFT JOIN produced o ON o.id=c.id
        ), step AS MATERIALIZED (
            SELECT source_lot_id AS from_id, lot_id AS to_id FROM edges WHERE lot_id IS NOT NULL
            UNION
            SELECT * FROM unnest(%s::integer[], %s::integer[])
        ), reachable(lot_id) AS (
            SELECT unnest(%s::integer[])
            UNION
            SELECT s.to_id FROM reachable r JOIN step s ON s.from_id=r.lot_id
        )
        SELECT e.*,l.lot_code AS batch_lot_code,p.name AS batch_product
        FROM edges e JOIN reachable r ON r.lot_id=e.source_lot_id
        LEFT JOIN lots l ON l.id=e.lot_id LEFT JOIN products p ON p.id=e.product_id
        ORDER BY e.timestamp,e.transaction_id,e.source_lot_id,e.lot_id
    """, ([l[0] for l in links],[l[1] for l in links],roots))
    edges=[dict(r) for r in cur.fetchall()]
    adjacency={}
    for e in edges:
        adjacency.setdefault(e['source_lot_id'],[]).append(e)
    # Recorded and corrected steps first; whatever is left was reached only through a "possible" link.
    visited, ordered, possible = set(), [], set()
    for certain in (True, False):
        pending = deque(roots if certain else ordered)
        walked = set()
        while pending:
            current=pending.popleft()
            if current in walked:
                continue
            walked.add(current)
            if current not in visited:
                visited.add(current); ordered.append(current)
                if not certain:
                    possible.add(current)
            pending.extend(e['lot_id'] for e in adjacency.get(current,[]) if e['lot_id'] is not None)
            pending.extend(to for source,to,link in links if source==current and (link=='corrected' or not certain))
    cur.execute("""
        WITH balances AS (
            SELECT i.lot_id,SUM(i.quantity_lb) AS on_hand
            FROM ledger_current_transaction_lines i
            JOIN ledger_current_transactions t ON t.id=i.transaction_id
            WHERE t.effective_status='posted' AND i.lot_id=ANY(%s)
            GROUP BY i.lot_id
        )
        SELECT to_regclass('current_supplier_joins') IS NOT NULL AS joined_suppliers,
               l.id AS lot_id,l.lot_code,l.product_id,l.entry_source,l.entry_source_notes,
               l.lot_type,l.supplier_lot_code,p.name AS product_name,p.type AS product_type,
               p.uom,p.case_size_lb,COALESCE(b.on_hand,0) AS on_hand
        FROM lots l JOIN products p ON p.id=l.product_id
        LEFT JOIN balances b ON b.lot_id=l.id WHERE l.id=ANY(%s)
    """, (ordered,ordered))
    by_id={}
    joined_suppliers=False
    for r in cur.fetchall():
        n=dict(r)
        joined_suppliers=n.pop("joined_suppliers")
        n['unit']='lb' if n['product_type'] in ('batch','finished') else api.ledger_quantity_unit(n['uom'])
        n.pop('uom');n['on_hand']=float(n['on_hand'])
        n['case_size_lb']=float(n['case_size_lb']) if n['case_size_lb'] else None
        n.update(receipts=[],shipments=[],supplier_lot_entries=[])
        if n['lot_id'] in possible:
            n['possible']=True
        notes=[wrong_lot.note_for(c,n['lot_id']) for c in wrong_lot.touching(corrections,n['lot_id'])]
        if notes:
            n['wrong_lot']=notes
        by_id[n['lot_id']]=n
    # Read migration availability with the lot metadata so the trace stays set-based.
    def supplier_rows(sql):
        cur.execute(supplier_joins.projection(sql, joined_suppliers), (ordered,))

    supplier_rows("""
        SELECT i.lot_id,t.id,t.timestamp,t.shipper_name,s.name AS supplier_name,
               t.bol_reference,tx.receipt_number,SUM(i.quantity_lb) AS quantity
        FROM ledger_current_transactions t
        JOIN ledger_current_transaction_lines i ON i.transaction_id=t.id
        JOIN transactions tx ON tx.id=t.id LEFT JOIN suppliers s ON s.id=fl_supplier_id((t.effective_record->>'supplier_id')::integer)
        WHERE t.effective_status='posted' AND t.type='receive'
          AND i.lot_id=ANY(%s) AND i.quantity_lb>0
        GROUP BY i.lot_id,t.id,t.timestamp,t.shipper_name,s.name,t.bol_reference,tx.receipt_number
        ORDER BY t.timestamp DESC,t.id DESC
    """)
    for r in cur.fetchall():
        r['shipper_kind']=api._trace_shipper_kind(r['supplier_name'] or r['shipper_name'])
        n=by_id[r['lot_id']]
        n['receipts'].append(dict(api._trace_receipt_origin(r,n),quantity_lb=float(r['quantity'])))
    supplier_rows("""
        SELECT e.lot_id,e.supplier_lot_code,COALESCE(s.name,e.supplier_name) AS supplier_name,
               e.quantity_lb,e.notes FROM lot_supplier_codes e
        LEFT JOIN suppliers s ON s.id=fl_supplier_id(e.supplier_id) WHERE e.lot_id=ANY(%s) ORDER BY e.id
    """)
    for r in cur.fetchall():
        n=by_id[r.pop('lot_id')]
        n['supplier_lot_entries'].append(dict(r,quantity_lb=float(r['quantity_lb']) if r['quantity_lb'] is not None else None))
    cur.execute("""
        WITH shipped AS MATERIALIZED (
            SELECT i.lot_id,t.id AS transaction_id,t.timestamp AS shipped_at,
                   t.effective_record AS shipment_record,t.business_date AS original_day,t.occurred_at AS original_time,
                   t.customer_name,t.order_reference,t.bol_reference,i.product_id,-SUM(i.quantity_lb) AS quantity_lb
            FROM ledger_current_transactions t
            JOIN ledger_current_transaction_lines i ON i.transaction_id=t.id
            WHERE t.effective_status='posted' AND t.type='ship' AND i.quantity_lb<0 AND i.lot_id=ANY(%s)
            GROUP BY i.lot_id,t.id,t.timestamp,t.effective_record,t.business_date,t.occurred_at,t.customer_name,t.order_reference,t.bol_reference,i.product_id
        ), order_refs AS (
            SELECT sos.transaction_id,sol.product_id,so.id AS sales_order_id,so.order_number,so.customer_id
            FROM sales_order_shipments sos JOIN sales_order_lines sol ON sol.id=sos.sales_order_line_id
            JOIN sales_orders so ON so.id=sol.sales_order_id
            WHERE sos.transaction_id IN (SELECT transaction_id FROM shipped)
            UNION
            SELECT sl.transaction_id,sl.product_id,so.id,so.order_number,so.customer_id
            FROM shipment_lines sl JOIN sales_order_lines sol ON sol.id=sl.sales_order_line_id
            JOIN sales_orders so ON so.id=sol.sales_order_id
            WHERE sl.transaction_id IN (SELECT transaction_id FROM shipped)
        ), orders AS (
            SELECT transaction_id,product_id,array_agg(DISTINCT c.name) AS linked_customers,
                jsonb_agg(jsonb_build_object(
                'sales_order_id',sales_order_id,'order_number',order_number) ORDER BY sales_order_id) AS sales_orders
            FROM order_refs LEFT JOIN customers c ON c.id=order_refs.customer_id GROUP BY transaction_id,product_id
        ), refs AS (
            SELECT transaction_id,product_id,array_agg(DISTINCT shipment_id ORDER BY shipment_id) AS shipment_ids
            FROM shipment_lines WHERE transaction_id IN (SELECT transaction_id FROM shipped)
            GROUP BY transaction_id,product_id
        )
        SELECT sh.*,o.linked_customers,
               ARRAY(SELECT DISTINCT c.name FROM shipments s JOIN customers c ON c.id=s.customer_id
                     WHERE s.transaction_id=sh.transaction_id OR s.id=ANY(r.shipment_ids)) AS shipment_customers,
               CASE WHEN nullif(trim(sh.shipment_record->>'customer_name'),'') IS NULL THEN
                   EXISTS (SELECT 1 FROM ledger_corrections a WHERE a.target_table='transactions'
                           AND a.target_id=sh.transaction_id AND a.event_type='amend'
                           AND (a.previous_values->>'customer_name') IS DISTINCT FROM
                               (a.replacement_values->>'customer_name')) ELSE false END AS recipient_changed,
               COALESCE(o.sales_orders,'[]'::jsonb) AS sales_orders,
               COALESCE(r.shipment_ids,'{}'::integer[]) AS shipment_ids
        FROM shipped sh LEFT JOIN orders o USING(transaction_id,product_id)
        LEFT JOIN refs r USING(transaction_id,product_id)
        ORDER BY sh.shipped_at,sh.transaction_id,sh.lot_id
    """, (ordered+[c['recorded_lot']['lot_id'] for c in corrected
                    if c['entry']['type']=='ship' and c['used_lot']['lot_id'] in visited],))
    recorded_shipments={}
    for r in cur.fetchall():
        source=r.pop('lot_id')
        r['quantity_lb']=float(r['quantity_lb'])
        apply_shipment_record(r, api)
        recorded_shipments[(source,r['transaction_id'])]=r
        if source in visited:
            shipment=dict(r)
            notes=wrong_lot.input_notes(corrections,source,r['transaction_id'])
            if notes:
                shipment['wrong_lot']=notes
            by_id[source]['shipments'].append(shipment)
    result_edges,gaps=[],[]
    for current in ordered:
        for e in adjacency.get(current,[]):
            e.update(quantity_used=float(e['quantity_used']),output_quantity=float(e['output_quantity'] or 0),
                     unit=by_id[current]['unit'],**api._trace_stamp('produced',e.pop('timestamp')))
            if e['quantity_used'] == 0:
                e['trace_only'] = True
            result_edges.append(e)
            if e['lot_id'] is None:
                gaps.append({'transaction_id':e['transaction_id'],'lot_id':current,'reason':'Consumed lot has no identified output lot'})
            notes=wrong_lot.input_notes(corrections,current,e['transaction_id'])
            if notes:
                e['wrong_lot']=notes
        # The lot really used: the batch or shipment it went into, for the corrected pounds only.
        for c in corrected:
            if c['used_lot']['lot_id']!=current:
                continue
            entry,note=c['entry'],[wrong_lot.note_for(c,current)]
            if entry['type']=='ship':
                shipped=recorded_shipments.get((c['recorded_lot']['lot_id'],entry['transaction_id']))
                again=next((s for s in by_id[current]['shipments'] if s.get('corrected') and s['transaction_id']==entry['transaction_id']),None)
                if again:       # corrected in parts: one row, all its pounds and notes
                    again['quantity_lb']=round(again['quantity_lb']+c['quantity_lb'],4);again['wrong_lot']+=note
                elif shipped:
                    by_id[current]['shipments'].append(dict(shipped,quantity_lb=c['quantity_lb'],corrected=True,wrong_lot=note))
                continue
            for o in entry['outputs']:
                result_edges.append({'transaction_id':entry['transaction_id'],'type':entry['type'],'source_lot_id':current,
                    'quantity_used':c['quantity_lb'],'lot_id':o['lot_id'],'product_id':o['product_id'],
                    'output_quantity':o['quantity_lb'],'batch_lot_code':o['lot_code'],'batch_product':o['product_name'],
                    'unit':by_id[current]['unit'],'corrected':True,'wrong_lot':note,
                    **{'produced_'+k:entry['entry_'+k] for k in ('at','date','time')}})
    graph={'start_lot_id':lot_id,'lots':[by_id[i] for i in ordered],'consumption':result_edges,'gaps':gaps,
            'quantity_basis':'Recorded consumption per transaction; downstream lots are potential exposure, not allocated ingredient weight.'}
    shown=[c for c in corrections if any(i in visited for i in wrong_lot.lot_ids(c))]
    if shown:
        graph['wrong_lot_corrections']=shown
    return graph


def supplier_exposure(cur, matched, staged, api):
    """One walk for all roots, preserving the original direct-weight summary."""
    direct = {lot['lot_id'] for lot in matched}
    roots = sorted(direct)
    if staged:
        # These labels are evidence about a particular Make, not the entire raw lot.
        cur.execute("""SELECT DISTINCT i.lot_id
            FROM ledger_current_transaction_lines i
            JOIN ledger_current_transactions t ON t.id=i.transaction_id
            WHERE t.id=ANY(%s) AND t.type='make' AND t.effective_status='posted'
              AND i.quantity_lb>0 AND i.lot_id IS NOT NULL ORDER BY i.lot_id""",
                    ([row['transaction_id'] for row in staged],))
        roots.extend(row['lot_id'] for row in cur.fetchall())
    graph = forward(cur, roots[0], api, additional_roots=roots[1:]) if roots else None
    gaps = graph['gaps'][:] if graph else [{'reason': 'No output lot identified for the staged label'}]
    recipients, corrected_links, pooled = [], [], []
    for lot in graph['lots'] if graph else ():
        codes = {lot['supplier_lot_code'], *(e['supplier_lot_code'] for e in lot['supplier_lot_entries'])}
        if (lot['lot_type'] == 'commingled' or len(lot['supplier_lot_entries']) > 1 or
                len(codes - {None, ''}) > 1 or 'pooled' in (lot['entry_source_notes'] or '').lower()):
            pooled.append(lot['lot_id'])
        for shipment in lot['shipments']:
            row = dict(shipment, lot_id=lot['lot_id'], lot_code=lot['lot_code'],
                       product_name=lot['product_name'], pooled=lot['lot_id'] in pooled)
            if shipment.get('corrected'):
                # This is an attribution of existing pounds, never a second shipment.
                corrected_links.append(dict(row, scope='correction to recorded pounds, do not add'))
            else:
                recipients.append(dict(row, scope='direct' if lot['lot_id'] in direct else 'potential downstream'))
            if not shipment.get('customer_name') or shipment.get('review_required'):
                gaps.append({'transaction_id': shipment['transaction_id'],
                             'reason': 'Check the recipient against the signed shipping paper'})
    recipients.sort(key=lambda row: (row['transaction_id'], row['lot_id']))
    return {'shipments': recipients, 'corrected_shipment_links': corrected_links,
            'pooled_lot_ids': pooled, 'gaps': gaps,
            'review_required': bool(gaps or staged or pooled or (graph and graph.get('wrong_lot_corrections'))
                                    or any(row['scope'] != 'direct' for row in recipients)),
            'basis': ('The summary counts direct shipments only. Check every recipient including corrected shipment links. '
                      'Downstream, pooled, partial-bag and staged links are possible exposure. '
                      'Do not attribute case weight or a pooled lot to a single supplier label.')}


def report(cur, lot, direction, api):
    items=wrong_lot.corrections(cur,api)
    graph=forward(cur,lot['id'],api,corrections=items)
    start=graph['lots'][0]
    result={'report_version':1,'complete':True,'direction':direction,'lot_id':lot['id'],
            'product_id':lot['product_id'],'batch_lot_code':lot['lot_code'],'product_name':lot['product_name'],
            'forward_trace':graph,'customer_shipments':start['shipments'],'on_hand_lb':start['on_hand'],
            # Recorded shipments only. A shipment that really left this lot is listed, marked corrected.
            'total_shipped_lb':sum(s['quantity_lb'] for s in start['shipments'] if not s.get('corrected'))}
    shown={c['transaction_id'] for c in graph.get('wrong_lot_corrections') or []}
    if direction=='backward':
        from lot_trace_backward import BackwardTrace
        tracer=BackwardTrace(api)
        origin=tracer._trace_lot_origin(cur,dict(lot,lot_id=lot['id']),0,frozenset())
        other_origin=lambda c,other:tracer._trace_lot_origin(c,other,1,frozenset())
        wrong_lot.annotate_tree(cur,origin,items,other_origin)
        shown|={c['transaction_id'] for c in wrong_lot.in_tree(items,origin)}
        possible=[row for row in (wrong_lot.lot_row(cur,i) for i in wrong_lot.possible_lots(items,lot['id'])) if row]
        if possible:
            result['possible_lots']=[dict(row,link='possible',origin=other_origin(cur,row)) for row in possible]
            for row in result['possible_lots']:
                wrong_lot.annotate_tree(cur,row['origin'],items,other_origin)
                shown|={c['transaction_id'] for c in wrong_lot.in_tree(items,row['origin'])}
        result['origin']=origin
        result['input_tree']=origin if origin['kind']=='made' else None
        result['output_lb']=origin.get('output_lb',0)
        first=(origin.get('transactions') or [{}])[0]
        result.update(produced_date=first.get('produced_date',''),produced_time=first.get('produced_time',''))
    if shown:
        result['wrong_lot_corrections']=[c for c in items if c['transaction_id'] in shown]
    # 105: every hold ever placed on a traced lot, open or released (who, when, the release note).
    import lot_holds
    holds=lot_holds.history(cur,[n['lot_id'] for n in graph['lots']])
    if holds:
        result['lot_holds']=holds
    # Include each batch once, even when multiple trace paths reach it.
    import ingredient_staging
    transactions = {e['transaction_id'] for e in graph['consumption'] if e['type'] == 'make'}
    def collect(node):
        for entry in (node or {}).get('transactions', []):
            if entry.get('type') == 'make':
                transactions.add(entry['transaction_id'])
            for line in entry.get('inputs', []):
                collect(line.get('origin'))
    collect(result.get('origin'))
    labels = ingredient_staging.batch_labels(cur, transactions)
    if labels:
        result['staged_coconut'] = labels
    return result


def history(cur, product_id, api):
    cur.execute('SELECT id, name, type, uom, case_size_lb FROM products WHERE id = %s', (product_id,))
    product = cur.fetchone()
    if not product:
        return None
    kinds = ['pack', 'receive'] if product['type'] == 'finished' else (
        ['make', 'receive'] if product['type'] == 'batch' else ['receive'])
    import stock_by_hand
    move_clause = ("EXISTS (SELECT 1 FROM paired_lot_moves m WHERE m.transaction_id=t.id AND l.id IN (m.restored_lot_id,m.used_lot_id))"
                   if stock_by_hand.live_at(cur) else 'false')
    cur.execute(f"""
        SELECT l.id AS lot_id, l.lot_code, l.entry_source, l.entry_source_notes, l.lot_type, l.supplier_lot_code,
               MAX(t.timestamp) AS latest_at
        FROM lots l
        JOIN ledger_current_transaction_lines i ON i.lot_id = l.id
        JOIN ledger_current_transactions t ON t.id = i.transaction_id
        WHERE l.product_id = %s AND t.effective_status = 'posted'
          AND (((t.type = ANY(%s) OR (t.type = 'adjust' AND l.entry_source IN ('found_inventory','adjusted'))) AND i.quantity_lb > 0)
               OR ({move_clause}))
        GROUP BY l.id ORDER BY latest_at DESC, l.id DESC
    """, (product_id, kinds))
    listed = cur.fetchall()
    corrections = wrong_lot.corrections(cur, api)
    lots = []
    for row in listed:
        lot = dict(row)
        notes = [wrong_lot.note_for(c, lot['lot_id']) for c in wrong_lot.touching(corrections, lot['lot_id'])]
        if notes:
            lot['wrong_lot'] = notes
        lot.update(api._trace_stamp('latest', lot.pop('latest_at')))
        lot['remaining'] = api.lot_on_hand(cur, lot['lot_id'])
        lot['supplier_lot_entries'] = supplier_entries(cur, lot['lot_id'])
        lot['receipts'] = [dict(api._trace_receipt_origin(r, lot), quantity_lb=float(r['quantity']),
                                bol_reference=r['bol_reference'], receipt_number=r['receipt_number'])
                           for r in api._trace_lot_receipts(cur, lot['lot_id'])]
        if lot['entry_source'] in ('found_inventory', 'adjusted'):
            cur.execute("""SELECT t.id, t.timestamp, SUM(i.quantity_lb) AS quantity
                           FROM ledger_current_transactions t
                           JOIN ledger_current_transaction_lines i ON i.transaction_id = t.id
                           WHERE t.effective_status = 'posted' AND t.type = 'adjust'
                             AND i.lot_id = %s AND i.quantity_lb > 0
                           GROUP BY t.id, t.timestamp ORDER BY t.timestamp DESC, t.id DESC""", (lot['lot_id'],))
            lot['receipts'].extend(dict(kind='found_inventory', transaction_id=r['id'],
                quantity_lb=float(r['quantity']), supplier_lot_code=lot['supplier_lot_code'],
                **api._trace_stamp('received', r['timestamp'])) for r in cur.fetchall())
        lot['received_quantity'] = sum(r['quantity_lb'] for r in lot['receipts'])
        lot['found_inventory'] = lot['entry_source'] in ('found_inventory', 'adjusted') or any(
            r['kind'] == 'found_inventory' for r in lot['receipts'])
        cur.execute("""
            SELECT t.id AS transaction_id, t.type, t.timestamp, SUM(i.quantity_lb) AS quantity,
                   COALESCE(t.case_size_lb, %s) AS case_size_lb
            FROM ledger_current_transactions t
            JOIN ledger_current_transaction_lines i ON i.transaction_id = t.id
            WHERE t.effective_status = 'posted' AND t.type IN ('make', 'pack')
              AND i.lot_id = %s AND i.quantity_lb > 0
            GROUP BY t.id, t.type, t.timestamp, t.case_size_lb ORDER BY t.timestamp DESC, t.id DESC
        """, (product['case_size_lb'], lot['lot_id']))
        lot['production'] = [dict(transaction_id=r['transaction_id'], type=r['type'],
                                  quantity=float(r['quantity']),
                                  cases=float(r['quantity'] / r['case_size_lb']) if r['case_size_lb'] else None,
                                  **api._trace_stamp('produced', r['timestamp'])) for r in cur.fetchall()]
        lot['packed_quantity'] = sum(r['quantity'] for r in lot['production'] if r['type'] == 'pack')
        lot['packed_cases'] = (sum(r['cases'] for r in lot['production'] if r['type'] == 'pack')
                              if all(r['cases'] is not None for r in lot['production'] if r['type'] == 'pack') else None)
        import stock_by_hand
        if stock_by_hand.live_at(cur):
            cur.execute('''SELECT t.id AS transaction_id,t.effective_record->>'receipt_number' AS receipt_number,
                a.lot_code AS restored_lot_code,b.lot_code AS used_lot_code,
                json_agg(json_build_object('lot_id',i.lot_id,'quantity_lb',i.quantity_lb) ORDER BY i.id) AS lines
                FROM paired_lot_moves m JOIN ledger_current_transactions t ON t.id=m.transaction_id
                JOIN ledger_current_transaction_lines i ON i.transaction_id=t.id
                JOIN lots a ON a.id=m.restored_lot_id JOIN lots b ON b.id=m.used_lot_id
                WHERE t.effective_status='posted' AND %s IN (m.restored_lot_id,m.used_lot_id)
                GROUP BY t.id,t.effective_record,a.lot_code,b.lot_code ORDER BY t.id''', (lot['lot_id'],))
            lot['moves'] = [dict(r) for r in cur.fetchall()]
        lots.append(lot)
    import lot_holds
    lot_holds.flag(cur, lots)
    return {'product_id': product_id, 'product_name': product['name'], 'product_type': product['type'],
            'unit': 'lb' if product['type'] in ('batch', 'finished') else api.ledger_quantity_unit(product['uom']), 'lots': lots}
