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
# Candidate queries use alias l. Keep this inside their existing balance query.
RELEASED_LOT_SQL = """NOT EXISTS (SELECT 1 FROM exceptions held
    WHERE held.lot_id=l.id AND held.kind='KOSHER_ATTESTATION'
      AND held.detail @> '{"posted_oats_hold":true}'::jsonb
      AND held.resolution_kind IS DISTINCT FROM 'approved')"""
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
    return {'kosher_tier': value,
            'kosher_label': label_source.get('kosher_label', fields({'kosher_tier': value})['kosher_label']),
            'transaction_kosher_downgrade': bool(stored('transaction_kosher_downgrade', False)),
            'kosher_attested_by_actor_id': attester, 'kosher_attested_at': attested_at}


def snapshot_response(cur, response, action, draft=None, *, lot_ids=None):
    """Freeze kosher evidence before storing the committed receipt response."""
    transactions = []
    if action in LOT_RECEIPT_ACTIONS:
        ids = sorted(set(lot_ids if lot_ids is not None else [response.get('lot_id')]) - {None})
        cur.execute('''SELECT id AS lot_id,kosher_tier,kosher_attested_by_actor_id,kosher_attested_at
                       FROM lots WHERE id=ANY(%s) ORDER BY id''', (ids,))
        response['kosher_lots'] = [dict(row) for row in cur.fetchall()]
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

def fields(row):
    value = tier(row)
    return {'kosher_tier': value, 'kosher_label': 'EXTRA-KOSHER (SS)' if value == EXTRA else 'Regular'}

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
    return response

def receipt_evidence(cur, transactions, lots):
    for transaction in transactions:
        cur.execute("""SELECT t.kosher_tier,t.kosher_attested_by_actor_id,t.kosher_attested_at,
            t.transaction_kosher_downgrade,a.name AS kosher_attested_by_name
            FROM transactions t LEFT JOIN actors a ON a.id=t.kosher_attested_by_actor_id WHERE t.id=%s""",(transaction['id'],))
        transaction.update(dict(cur.fetchone()))
        transaction.update(fields(transaction))
    for lot in lots:
        cur.execute("""SELECT l.kosher_tier,l.kosher_attested_by_actor_id,l.kosher_attested_at,
            a.name AS kosher_attested_by_name FROM lots l LEFT JOIN actors a ON a.id=l.kosher_attested_by_actor_id WHERE l.id=%s""",(lot['id'],))
        lot.update(dict(cur.fetchone()))
        lot.update(fields(lot))


def sale_lots(cur, product_id, lots):
    """Allocation/shipping retain only extra lots for an extra finished SKU."""
    cur.execute('SELECT kosher_tier FROM products WHERE id=%s',(product_id,))
    product=cur.fetchone()
    if not product or tier(product)!=EXTRA:
        return lots
    return [lot for lot in lots if tier(lot)==EXTRA]


def hold_posted_oats(api, cur, product, response, request, ticket_id, receipt_number, inputs):
    """Reuse KOSHER_ATTESTATION for a physical make already recorded on the floor.

    The ticket stays committed (idempotent replay). Only release of the resulting
    lot awaits the owner; approval never runs the make again or edits its lines.
    """
    require_ticket(ticket_id)
    actor = api.request_actor(request)
    if not actor or actor.get('id') is None:
        raise HTTPException(403, {'error_code': 'ACTOR_REQUIRED', 'message': 'A named person must record this make.'})
    cur.execute('SELECT payload_hash FROM write_tickets WHERE id=%s', (ticket_id,))
    detail = {'posted_oats_hold': True, 'payload_hash': cur.fetchone()['payload_hash'],
              'prepared_by_actor_id': actor['id'], 'product_id': product['id'],
              'regular_oats_inputs': inputs, 'reason': 'Regular oats used where extra-kosher oats are required.'}
    cur.execute('''INSERT INTO exceptions(kind,severity,product_id,lot_id,transaction_id,ticket_id,
        receipt_number,detail,owner_actor_id)
        VALUES ('KOSHER_ATTESTATION','block',%s,%s,%s,%s,%s,%s,%s) RETURNING id''',
        (product['id'], response.get('lot_id') or response['output_lot_id'], response['transaction_id'], ticket_id, receipt_number,
         Json(detail), permissions.owner_actor_id(cur)))
    response.update(posted=True, held=True, status='awaiting_approval', exception_id=cur.fetchone()['id'],
        error_code='KOSHER_ATTESTATION_REQUIRED',
        message="RECORDED — batch HELD because regular oats were used. Michael must approve before it can be used.",
        message_es='REGISTRADO — lote EN ESPERA porque se usó avena regular. Michael debe aprobarlo antes de usarlo.')


def require_released(cur, lot_ids):
    """Held physical stock cannot be packed, shipped or consumed through any API."""
    if not lot_ids:
        return
    cur.execute("""SELECT id,lot_id FROM exceptions WHERE kind='KOSHER_ATTESTATION'
        AND lot_id=ANY(%s) AND detail @> '{"posted_oats_hold":true}'::jsonb
        AND resolution_kind IS DISTINCT FROM 'approved' LIMIT 1""", (list(lot_ids),))
    held = cur.fetchone()
    if held:
        raise HTTPException(409, {'error_code': 'KOSHER_BATCH_HELD',
            'message': 'This batch is recorded but HELD for Michael’s oats approval; it cannot be used yet.',
            'exception_id': held['id'], 'lot_id': held['lot_id']})


def decide_posted_oats(api, cur, row, ticket, owner_identity, decision, note):
    """Existing owner approve/reject routes, with no second inventory posting."""
    if not (row['detail'] or {}).get('posted_oats_hold'):
        return None
    import exceptions_enforcement as enforcement
    import write_tickets
    if not owner(cur, owner_identity):
        raise HTTPException(403, {'error_code': 'KOSHER_ATTESTATION_REQUIRED', 'message': 'Only the signed-in owner may decide this hold.'})
    if row['status'] not in ('open', 'escalated'):
        if row['resolution_kind'] == decision:
            return {**current_posted_oats(cur, ticket['response']), 'replayed': True}
        raise HTTPException(409, {'error_code': 'EXCEPTION_CLOSED', 'message': 'This oats hold already has an owner decision.'})
    if ticket['status'] != 'committed' or ticket['response'].get('transaction_id') != row['transaction_id']:
        raise HTTPException(409, {'error_code': 'TICKET_NOT_COMMITTABLE', 'message': 'The recorded batch no longer matches this hold.'})
    response = dict(ticket['response'], posted=True, held=decision != 'approved',
                    status='committed' if decision == 'approved' else 'held_rejected', rejected=decision=='declined',
                    approval={'approved_by': owner_identity, 'decision': decision, 'note': note})
    if decision == 'approved':
        attestation = attest(cur, owner_identity)
        record_attestation(cur, row['lot_id'], row['transaction_id'], ticket['id'], attestation)
        response.update(kosher_attested_by_actor_id=attestation['actor_id'], kosher_attested_at=attestation['attested_at'])
        response.pop('error_code', None)
        response['message'] = 'RECORDED — Michael approved this batch for use. No new inventory was posted.'
        response['message_es'] = 'REGISTRADO — Michael aprobó el uso del lote. No se registró inventario nuevo.'
    else:
        response['message'] = 'RECORDED — approval declined. Keep this batch HELD; record any disposal as a separate correction.'
        response['message_es'] = 'REGISTRADO — aprobación rechazada. El lote sigue EN ESPERA; registra cualquier desecho como una corrección separada.'
    enforcement.release_hold(cur, ticket['id'], resolution_kind=decision, actor_id=owner_identity['id'], note=note, response=response)
    resolution = enforcement._record_resolution(api, cur, enforcement._one(cur, row['id']), owner_identity, decision)
    response['resolution_receipt_number'] = resolution['resolution_receipt_number']
    response = write_tickets.json_value(api, response)
    cur.execute('UPDATE exceptions SET detail=detail || %s::jsonb WHERE id=%s',
                (Json({'oats_decision_response': response}), row['id']))
    return response


def current_posted_oats(cur, response):
    """Project the owner decision alongside an immutable original Make receipt."""
    if not response or not (response.get('posted') and response.get('held') and response.get('exception_id')):
        return response
    cur.execute("SELECT detail FROM exceptions WHERE id=%s AND kind='KOSHER_ATTESTATION'", (response['exception_id'],))
    row = cur.fetchone()
    return (row['detail'].get('oats_decision_response') or response) if row else response
