"""A12: immutable lot tiers, signed-in owner approval and downgrade evidence.

The caller owns the transaction. No PIN, client-supplied actor or startup DDL.
"""
from datetime import datetime
from fastapi import HTTPException
from psycopg2.extras import Json
import permissions

EXTRA = 'extra_kosher'
SUMMARY_FIELDS = ('kosher_tier', 'kosher_label', 'transaction_kosher_downgrade',
                  'kosher_attested_by_actor_id', 'kosher_attested_at')
LOT_RECEIPT_ACTIONS = frozenset({'adjust', 'ship_order', 'ship_standalone', 'ship_bulk'})


def summary_lots(receipt):
    """New receipts freeze lot evidence; historical receipts use immutable lots.

    Never consult products. Keep every lot's proof for multiple-lot shipments.
    """
    response = receipt.get('response') or {}
    if 'kosher_lots' in response:
        return [dict(row) for row in response['kosher_lots']]
    return [{'lot_id': lot['id'], 'kosher_tier': tier(lot),
             'kosher_attested_by_actor_id': lot.get('kosher_attested_by_actor_id'),
             'kosher_attested_at': lot.get('kosher_attested_at')}
            for lot in sorted(receipt.get('lots') or [], key=lambda lot: lot['id'])]


def summary_fields(receipt):
    """Five receipt fields from stored evidence, separate from preparing actor metadata."""
    response, draft = receipt.get('response') or {}, receipt.get('draft') or {}
    transactions = receipt.get('transactions') or []
    transaction = transactions[0] if transactions else {}
    sources = (response, transaction, draft)

    def stored(key, default=None):
        return next((source[key] for source in sources if key in source), default)

    value = stored('kosher_tier', 'regular') or 'regular'
    attester = stored('kosher_attested_by_actor_id')
    attested_at = stored('kosher_attested_at')
    if receipt.get('action') in LOT_RECEIPT_ACTIONS:
        evidence = summary_lots(receipt)
        if evidence:
            # Mixed receipts have no single extra-tier claim or common attester;
            # detail.kosher_lots keeps the individual immutable evidence visible.
            value = EXTRA if all(row['kosher_tier'] == EXTRA for row in evidence) else 'regular'
            first = evidence[0]
            same_attestation = all((row.get('kosher_attested_by_actor_id'), row.get('kosher_attested_at')) ==
                                   (first.get('kosher_attested_by_actor_id'), first.get('kosher_attested_at'))
                                   for row in evidence)
            attester = first.get('kosher_attested_by_actor_id') if same_attestation else None
            attested_at = first.get('kosher_attested_at') if same_attestation else None
    label_source = next((source for source in (response, draft)
                         if source.get('kosher_tier') == value and source.get('kosher_label') is not None), {})
    default_label = fields({'kosher_tier': value})['kosher_label']
    if receipt.get('action') in LOT_RECEIPT_ACTIONS and value == EXTRA:
        lots = summary_lots(receipt)
        if lots and all(row.get('kosher_label') == YOSHON for row in lots):
            default_label = YOSHON
    return {'kosher_tier': value,
            'kosher_label': label_source.get('kosher_label', default_label),
            'transaction_kosher_downgrade': bool(stored('transaction_kosher_downgrade', False)),
            'kosher_attested_by_actor_id': attester, 'kosher_attested_at': attested_at}


def snapshot_response(cur, response, action, draft=None, *, lot_ids=None):
    """Freeze kosher evidence before storing the committed receipt response."""
    transactions = []
    if action in LOT_RECEIPT_ACTIONS:
        ids = sorted(set(lot_ids if lot_ids is not None else [response.get('lot_id')]) - {None})
        cur.execute('''SELECT l.id AS lot_id,l.kosher_tier,l.kosher_attested_by_actor_id,l.kosher_attested_at,
                              p.type AS product_type
                       FROM lots l JOIN products p ON p.id=l.product_id WHERE l.id=ANY(%s) ORDER BY l.id''', (ids,))
        # Only an extra-kosher ingredient lot gains a label ("Yoshon"); every other
        # lot's frozen evidence keeps exactly its earlier shape.
        response['kosher_lots'] = [
            dict({k: v for k, v in row.items() if k != 'product_type'},
                 **({'kosher_label': YOSHON} if row.get('kosher_tier') == EXTRA and row.get('product_type') == 'ingredient' else {}))
            for row in cur.fetchall()]
    elif response.get('transaction_id') is not None:
        cur.execute('''SELECT kosher_tier,kosher_attested_by_actor_id,kosher_attested_at,
                              transaction_kosher_downgrade FROM transactions WHERE id=%s''',
                    (response['transaction_id'],))
        row = cur.fetchone()
        transactions = [dict(row)] if row else []
    response.update(summary_fields({'action': action, 'response': response, 'draft': draft or {},
                                    'transactions': transactions, 'lots': []}))
    return response

def tier(row):
    return row.get('kosher_tier') or 'regular'

YOSHON = 'Yoshon'


def is_ingredient(row):
    """An ingredient row (product or lot row carrying its product type)."""
    return 'ingredient' in (row.get('type'), row.get('product_type'))


def label(value, ingredient=False):
    """What people see. Extra-kosher INGREDIENT lots (oats) read "Yoshon" (owner,
    2026-12-01); the stored tier stays extra_kosher."""
    if value != EXTRA:
        return 'Regular'
    return YOSHON if ingredient else 'EXTRA-KOSHER (SS)'


def fields(row):
    value = tier(row)
    return {'kosher_tier': value, 'kosher_label': label(value, is_ingredient(row))}


def lot_fields(cur, row):
    """fields() for a lot row that may not carry its product type."""
    if 'type' not in row and 'product_type' not in row and row.get('product_id') is not None:
        cur.execute('SELECT type FROM products WHERE id=%s', (row['product_id'],))
        product = cur.fetchone()
        row = dict(row, product_type=product['type'] if product else None)
    return fields(row)

def owner(cur, identity):
    if permissions.name_only(identity) and identity['name'] == 'Michael':
        return dict(identity)
    # A name tapped on an approved browser is identification, never Michael's
    # attestation (091): only his own key, session or PIN attests.
    if not identity or identity.get('id') is None or identity.get('via') == 'selection':
        return None
    cur.execute('SELECT id,name,role,active FROM actors WHERE id=%s FOR SHARE', (identity['id'],))
    current = cur.fetchone()
    return dict(current) if current and current['active'] and current['role']=='owner' else None

def attest(cur, identity):
    current = owner(cur, identity)
    if not current:
        raise HTTPException(403, {'error_code':'KOSHER_ATTESTATION_REQUIRED',
            'message':'Use a ticket; Michael must approve this extra-kosher entry from his own signed-in device.'})
    cur.execute('SELECT clock_timestamp() AS at')
    return {'actor_id':current['id'], 'actor_name':current['name'], 'attested_at':cur.fetchone()['at']}

def refuse_receive(product):
    if tier(product) != EXTRA:
        return
    batch = product.get('type') == 'batch'
    raise HTTPException(409, {'error_code': 'KOSHER_BATCH_RECEIVE_REFUSED' if batch else 'KOSHER_ATTESTATION_REQUIRED',
        'message': 'Extra-kosher batches are made, never received.' if batch else
        'Extra-kosher stock must come from tier-safe packing or an owner-approved found ticket.'})

def require_ticket(ticket_id):
    if ticket_id is None:
        raise HTTPException(403, {'error_code': 'KOSHER_ATTESTATION_REQUIRED',
            'message': 'Use a ticket for extra-kosher stock; approval must be recorded under the signed-in owner.'})

def refuse_batch_pack(product):
    if tier(product) == EXTRA and product.get('type') == 'batch':
        raise HTTPException(409, {'error_code': 'KOSHER_BATCH_PACK_REFUSED',
            'message': 'Extra-kosher batches must be made with their own owner approval; packing cannot create a batch.'})

def output_matches(cur, lot_id, product):
    cur.execute('SELECT kosher_tier FROM lots WHERE id=%s', (lot_id,))
    if tier(cur.fetchone()) != tier(product):
        raise HTTPException(409, {'error_code':'LOT_KOSHER_TIER_MISMATCH',
            'message':'This output lot has a different immutable kosher tier; use a new lot.'})

def require_sources(cur, target, lot_ids):
    if tier(target) != EXTRA:
        return
    cur.execute('SELECT id,kosher_tier FROM lots WHERE id=ANY(%s)', (list(lot_ids),))
    rows = cur.fetchall()
    if not rows or len(rows) != len(set(lot_ids)) or any(tier(r)!=EXTRA for r in rows):
        raise HTTPException(409, {'error_code':'KOSHER_SOURCE_REQUIRED',
            'message':'EXTRA-KOSHER finished goods require extra-kosher source lots.'})

def pack_lots(cur, source, target, lots, allocations=None):
    if tier(target) != EXTRA:
        return lots
    if allocations:
        cur.execute('SELECT id FROM lots WHERE product_id=%s AND lower(lot_code)=ANY(%s)',
            (source['id'], [a.lot_code.lower() for a in allocations]))
        ids = [r['id'] for r in cur.fetchall()]
        if len(ids) != len(allocations):
            raise HTTPException(409, {'error_code':'KOSHER_SOURCE_REQUIRED', 'message':'Resolve an extra-kosher source lot.'})
        require_sources(cur, target, ids)
    cur.execute('SELECT id,kosher_tier FROM lots WHERE id=ANY(%s)',([r['lot_id'] for r in lots],))
    tiers = {r['id']:r['kosher_tier'] for r in cur.fetchall()}
    eligible = [dict(r,kosher_tier=tiers[r['lot_id']]) for r in lots if tiers.get(r['lot_id'])==EXTRA]
    if not eligible and not allocations:
        # Depleted lots may still be pinned for A3b shortages, but never regular lots.
        cur.execute("SELECT id FROM lots WHERE product_id=%s AND kosher_tier='extra_kosher' AND status IS DISTINCT FROM 'merged' LIMIT 1", (source['id'],))
        if not cur.fetchone():
            raise HTTPException(409, {'error_code':'KOSHER_SOURCE_REQUIRED', 'message':'Make an extra-kosher batch before packing this product.'})
    return eligible

def downgrade(cur, target, lot_ids):
    if tier(target) == EXTRA:
        return False
    cur.execute("SELECT EXISTS(SELECT 1 FROM lots WHERE id=ANY(%s) AND kosher_tier='extra_kosher') AS yes", (list(lot_ids),))
    return cur.fetchone()['yes']

def record_downgrade(cur, lot_id, transaction_id, source_ids, request_actor_id, occurred_at, ticket_id):
    cur.execute("""INSERT INTO lot_events(lot_id,event,old,new,happened_at,entered_by_actor_id,ticket_id,transaction_id)
        VALUES (%s,'kosher_downgrade',%s,%s,%s,%s,%s,%s)""",
        (lot_id,Json({'kosher_tier':EXTRA,'source_lot_ids':list(source_ids)}),Json({'kosher_tier':'regular'}),
         occurred_at,request_actor_id,ticket_id,transaction_id))

def record_attestation(cur, lot_id, transaction_id, ticket_id, attestation):
    cur.execute('UPDATE lots SET kosher_attested_by_actor_id=%s,kosher_attested_at=%s WHERE id=%s',
        (attestation['actor_id'],attestation['attested_at'],lot_id))
    if ticket_id is not None:
        cur.execute("INSERT INTO ticket_attestations(ticket_id,kind,actor_id,attested_at) VALUES (%s,'kosher_procedure',%s,%s)",
            (ticket_id,attestation['actor_id'],attestation['attested_at']))

def hold(api, cur, row, actor, draft, acknowledged, effective_payload):
    import write_tickets
    if actor['id'] is None:
        raise HTTPException(403, {'error_code':'KOSHER_ATTESTATION_REQUIRED',
            'message':'A named actor must prepare the extra-kosher entry for Michael to approve.'})
    if row['status']=='awaiting_approval':
        return row['response']
    receipt = write_tickets.allocate_receipt(cur,row['action'],datetime.fromisoformat(row['payload']['occurred_at']).astimezone(api.PLANT_TIMEZONE).date())
    detail = {'payload_hash':row['payload_hash'],'action':row['action'],'kosher_tier':EXTRA,
        'prepared_by_actor_id':actor['id'],'product_id':row['payload']['product_id'],
        'happened_at':row['payload']['occurred_at'],'lot_code':draft.get('lot_code')}
    cur.execute("""INSERT INTO exceptions(kind,severity,product_id,ticket_id,receipt_number,detail,owner_actor_id)
        VALUES ('KOSHER_ATTESTATION','block',%s,%s,%s,%s,%s) RETURNING id""",
        (row['payload']['product_id'],row['id'],receipt,Json(detail),permissions.owner_actor_id(cur)))
    exception_id = cur.fetchone()['id']
    response = {'success':False,'held':True,'posted':False,'status':'awaiting_approval','ticket_id':row['id'],
        'receipt_number':receipt,'exception_id':exception_id,'kosher_tier':EXTRA,'kosher_label':'EXTRA-KOSHER (SS)',
        'error_code':'KOSHER_ATTESTATION_REQUIRED',
        'message':"HELD — waiting for Michael's kosher approval. Nothing was posted.",
        'message_es':'EN ESPERA — falta la aprobación kosher de Michael. No se registró nada.'}
    cur.execute("""UPDATE write_tickets SET status='awaiting_approval',receipt_number=%s,response=%s,
        expires_at=clock_timestamp()+interval '7 days',acknowledged=%s,
        draft=draft || jsonb_build_object('held_at',clock_timestamp(),'held_lot_confirmations',%s::jsonb)
        WHERE id=%s RETURNING expires_at""",
        (receipt,Json(response),Json(sorted(set(acknowledged))),Json(effective_payload.get('lot_confirmations') or []),row['id']))
    response['expires_at']=cur.fetchone()['expires_at'].isoformat()
    cur.execute('UPDATE write_tickets SET response=%s WHERE id=%s',(Json(response),row['id']))
    # Tell Michael (migration 104; off until its marker exists). Never undoes the hold.
    import adjustment_alerts
    pounds, _ = adjustment_alerts.held_amount(draft)   # a held Found has no total_output_lb
    adjustment_alerts.queue_kosher_hold(api, cur, row['id'], row['action'], pounds or 0)
    return response

def receipt_evidence(cur, transactions, lots):
    for transaction in transactions:
        # A transaction whose every line is an ingredient (a receipt, or a found/adjust of
        # an oats lot) reads "Yoshon" when extra-kosher (owner, 2026-12-01); batch and
        # finished-product ones keep EXTRA-KOSHER (SS). Product types are not added to the answer.
        cur.execute("""SELECT t.kosher_tier,t.kosher_attested_by_actor_id,t.kosher_attested_at,
            t.transaction_kosher_downgrade,a.name AS kosher_attested_by_name,
            EXISTS (SELECT 1 FROM transaction_lines tl WHERE tl.transaction_id=t.id)
              AND NOT EXISTS (SELECT 1 FROM transaction_lines tl JOIN products p ON p.id=tl.product_id
                              WHERE tl.transaction_id=t.id AND p.type IS DISTINCT FROM 'ingredient') AS ingredient_only
            FROM transactions t LEFT JOIN actors a ON a.id=t.kosher_attested_by_actor_id WHERE t.id=%s""",(transaction['id'],))
        row = dict(cur.fetchone())
        ingredient = row.pop('ingredient_only')
        transaction.update(row)
        transaction.update({'kosher_tier': tier(transaction), 'kosher_label': label(tier(transaction), bool(ingredient))})
    for lot in lots:
        cur.execute("""SELECT l.kosher_tier,l.kosher_attested_by_actor_id,l.kosher_attested_at,
            a.name AS kosher_attested_by_name,p.type AS product_type
            FROM lots l JOIN products p ON p.id=l.product_id
            LEFT JOIN actors a ON a.id=l.kosher_attested_by_actor_id WHERE l.id=%s""",(lot['id'],))
        row = dict(cur.fetchone())
        product_type = row.pop('product_type')
        lot.update(row)
        lot.update(fields(dict(lot, product_type=product_type)))


def sale_product(cur, product_id, *, customer_id=None, line_id=None):
    cur.execute('''SELECT p.kosher_tier, ((to_jsonb(p)->>'needs_yoshon') IS NOT NULL AND
                      (p.kosher_tier='extra_kosher' OR btrim(p.brand) IN ('Sunshine','Setton'))) OR
                      (to_jsonb(p)->>'needs_yoshon')::boolean OR
                      (to_jsonb(c)->>'needs_yoshon')::boolean AS needs_yoshon
                   FROM products p LEFT JOIN customers c ON c.id=COALESCE(%s, (
                       SELECT so.customer_id FROM sales_order_lines sol
                       JOIN sales_orders so ON so.id=sol.sales_order_id WHERE sol.id=%s))
                   WHERE p.id=%s''', (customer_id, line_id, product_id))
    return cur.fetchone()


def sale_lots(cur, product_id, lots, *, customer_id=None, line_id=None, excluded=None):
    """Allocation/shipping retain only extra lots for an extra finished SKU, and
    never a lot on hold (migration 105, lot_holds)."""
    import lot_holds
    lots=lot_holds.exclude(cur, lots)
    product = sale_product(cur, product_id, customer_id=customer_id, line_id=line_id)
    if product and product['needs_yoshon'] and lots:
        import kosher_oats
        regular = set(kosher_oats.regular_output_ids(cur))
        if excluded is not None:
            excluded.update(lot['lot_id'] for lot in lots if lot['lot_id'] in regular)
        lots = [lot for lot in lots if lot['lot_id'] not in regular]
    if not product or tier(product)!=EXTRA:
        return lots
    return [lot for lot in lots if tier(lot)==EXTRA]
