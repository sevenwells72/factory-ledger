"""Advance coconut paperwork. Arrival uses the ordinary Receive ticket and receipt."""
from decimal import Decimal
from uuid import UUID

from fastapi import Depends, HTTPException, Request
from psycopg2.extras import Json
from pydantic import BaseModel, Field

import purchase_requests
import supplier_codes
import supplier_joins

ROUTES = frozenset({('GET','/coconut-containers'), ('POST','/coconut-containers'),
                    ('POST','/coconut-containers/{container_id}/prepare')})


class Label(BaseModel, extra='forbid'):
    code: str = Field(min_length=1, max_length=200)
    bags: int | None = Field(default=None, strict=True, gt=0, le=9999999)


class Manifest(BaseModel, extra='forbid'):
    request_id: UUID
    expected_id: int = Field(gt=0)
    reference: str = Field(min_length=1, max_length=100, pattern=r'\S')
    pounds: Decimal = Field(gt=0, decimal_places=4, max_digits=14)
    labels: list[Label] = Field(min_length=1, max_length=500)


class Arrival(BaseModel, extra='forbid'):
    attachment_ids: list[int] = Field(default_factory=list, max_length=5)


def enabled(cur):
    cur.execute("""SELECT count(*) AS n FROM migration_markers WHERE name IN
                   ('163_coconut_containers','122_purchase_orders','111_receive_po_matching')""")
    return cur.fetchone()['n'] == 3


def person(cur, me, allowed):
    name = purchase_requests.who(cur, me)
    if not me.get('id') or name not in allowed:
        raise HTTPException(403, 'Choose the person handling this container.')
    return name


ORDERS = """SELECT e.id,e.product_id,fl_supplier_id(e.supplier_id) AS supplier_id,e.reference_number,e.expected_qty,
            p.name AS product,s.name AS supplier,e.expected_date
            FROM expected_receipts e JOIN products p ON p.id=e.product_id
            JOIN suppliers s ON s.id=fl_supplier_id(e.supplier_id)
            WHERE e.status='open' AND p.type='ingredient'
              AND (p.name ILIKE '%%coconut%%' OR p.odoo_code IN ('11013','11014'))"""


WAITING = """NOT EXISTS (SELECT FROM coconut_arrivals a
           JOIN ledger_current_transactions t ON t.id=a.transaction_id
           WHERE a.container_id=c.id AND t.effective_status='posted')"""


def pending(cur, cid, lock=False):
    if not enabled(cur):
        raise HTTPException(409, 'Container paperwork is unavailable.')
    supplier_joins.query(cur, """SELECT c.*,fl_supplier_id(e.supplier_id) AS supplier_id
        FROM coconut_containers c JOIN expected_receipts e ON e.id=c.expected_id
        WHERE c.id=%s AND e.status='open' AND e.product_id=c.product_id AND """ + WAITING +
        (" FOR UPDATE OF c" if lock else ""), (cid,))
    row = cur.fetchone()
    if not row:
        raise HTTPException(409, 'Container already received or unavailable. Refresh the list.')
    return row


def validate(cur, payload, actor, lock=False):
    person(cur,actor,{'Arturo'})
    row = pending(cur, payload['container_id'], lock)
    if (row['expected_id'], row['product_id'], row['supplier_id']) != (
            payload['order_id'], payload['product_id'], payload['supplier_id']):
        raise HTTPException(409, 'The container order changed. Check the purchase.')


def register_routes(app, api, prepare, receive):
    @app.get('/coconut-containers', include_in_schema=False)
    def containers(request: Request, _: bool = Depends(api.verify_api_key)):
        with api.get_transaction() as cur:
            if not enabled(cur):
                return {'available':False}
            if request.query_params.get('availability_only') == '1':
                return {'available': True}
            who = person(cur, api._actor_identity(request), {'Luz','Michael','Arturo'})
            supplier_joins.query(cur, ORDERS + ' ORDER BY e.expected_date,e.id', ())
            orders = cur.fetchall()
            supplier_joins.query(cur, """SELECT c.id,c.expected_id,c.reference,c.pounds,c.labels,p.name AS product,
                    s.name AS supplier,e.reference_number FROM coconut_containers c
                    JOIN expected_receipts e ON e.id=c.expected_id JOIN products p ON p.id=c.product_id
                    JOIN suppliers s ON s.id=fl_supplier_id(e.supplier_id)
                    WHERE e.status='open' AND e.product_id=c.product_id AND """+WAITING+' ORDER BY c.id')
            return {'available':True,'edit':who != 'Arturo','orders':orders,'pending':cur.fetchall()}

    @app.post('/coconut-containers', include_in_schema=False)
    def save(req: Manifest, request: Request, _: bool = Depends(api.verify_api_key)):
        with api.get_transaction() as cur:
            me = api._actor_identity(request)
            person(cur, me, {'Luz','Michael'})
            if not enabled(cur):
                raise HTTPException(409,'Container paperwork is unavailable.')
            labels = [{'code':r.code.strip(),'bags':r.bags} for r in req.labels]
            codes = {r['code'].casefold() for r in labels}
            if len(codes) != len(labels) or any(supplier_codes.missing(c) for c in codes):
                raise HTTPException(422,'Enter each supplier lot number once.')
            key = str(req.request_id)
            cur.execute('SELECT pg_advisory_xact_lock(hashtext(%s))',(key,))
            cur.execute('SELECT * FROM coconut_containers WHERE request_id=%s',(key,))
            prior = cur.fetchone()
            if prior:
                if (prior['expected_id'],prior['reference'],prior['pounds'],prior['labels'],prior['prepared_by']) != (
                        req.expected_id,req.reference.strip(),req.pounds,labels,me['id']):
                    raise HTTPException(409,'Request already used.')
                return {'id':prior['id'],'replayed':True}
            supplier_joins.query(cur, ORDERS + ' AND e.id=%s FOR UPDATE OF e',(req.expected_id,))
            order = cur.fetchone()
            if not order:
                raise HTTPException(409,'Choose an open coconut order.')
            cur.execute('SELECT pg_advisory_xact_lock(hashtext(lower(%s)))',('container:'+req.reference.strip(),))
            supplier_joins.query(cur, """SELECT 1 FROM coconut_containers c JOIN expected_receipts e ON e.id=c.expected_id
                WHERE fl_supplier_id(e.supplier_id)=%s AND lower(c.reference)=lower(%s)""",
                (order['supplier_id'],req.reference.strip()))
            if cur.fetchone():
                raise HTTPException(409,'This supplier container is already on file.')
            cur.execute("""INSERT INTO coconut_containers
                (request_id,expected_id,product_id,reference,pounds,labels,prepared_by)
                VALUES (%s,%s,%s,%s,%s,%s,%s) ON CONFLICT DO NOTHING RETURNING id""",
                (key,order['id'],order['product_id'],req.reference.strip(),
                 req.pounds,Json(labels),me['id']))
            saved = cur.fetchone()
            if not saved:
                raise HTTPException(409,'This supplier container is already on file.')
            api._record_actor_write(cur,request,'coconut_containers',saved['id'])
            return {'id':saved['id'],'replayed':False}

    @app.post('/coconut-containers/{container_id}/prepare', include_in_schema=False)
    def arrive(container_id: int, req: Arrival, request: Request, _: bool = Depends(api.verify_api_key)):
        with api.get_transaction() as cur:
            person(cur, api._actor_identity(request), {'Arturo'})
            row = pending(cur,container_id)
        # Bag counts are optional. Never invent a per-bag weight.
        data = receive(product_id=row['product_id'],supplier_id=row['supplier_id'],order_id=row['expected_id'],
                       cases=1,case_size_lb=row['pounds'],bol_reference=row['reference'],
                       client_source='dashboard',attachment_ids=req.attachment_ids,lot_type='commingled',
                       supplier_lot_entries=[dict(supplier_lot_code=r['code']) for r in row['labels']])
        return prepare('receive',data,request,container_id=container_id)


def check_restore(cur, txn):
    """Serialize against arrival tickets so only one live receipt can represent the container."""
    if not enabled(cur):
        return
    cur.execute("SELECT container_id FROM coconut_arrivals WHERE transaction_id=%s",(txn,))
    row = cur.fetchone()
    if not row:
        return
    cur.execute('SELECT pg_advisory_xact_lock(1)')
    cur.execute("""SELECT 1 FROM coconut_arrivals a JOIN ledger_current_transactions t ON t.id=a.transaction_id
                   WHERE a.container_id=%s AND t.effective_status='posted'""",(row['container_id'],))
    if cur.fetchone():
        raise HTTPException(409,'This container already has a posted replacement receipt.')


def checks_enabled(cur):
    cur.execute("SELECT 1 FROM migration_markers WHERE name='164_coconut_bag_checks'")
    return bool(cur.fetchone()) and enabled(cur)


def check_bags(api, cur, move, movement_id, replay):
    """The caller holds the lot lock. Count each physical movement once, never infer bags from lb."""
    import person_notices
    if not move.bag_label or not checks_enabled(cur):
        return None
    if replay:
        cur.execute('SELECT bags,warning FROM coconut_bag_checks WHERE movement_id=%s',(movement_id,))
        saved = cur.fetchone()
        if saved and saved['bags'] != move.bags:
            raise HTTPException(409,'That request already recorded a different bag count.')
        return saved['warning'] if saved else None

    code = move.bag_label.strip()
    cur.execute("""SELECT l.lot_code,l.supplier_lot_code,c.reference,c.labels FROM lots l
        LEFT JOIN coconut_arrivals a ON a.lot_id=l.id
        LEFT JOIN ledger_current_transactions t ON t.id=a.transaction_id
        LEFT JOIN coconut_containers c ON c.id=a.container_id AND t.effective_status='posted'
        WHERE l.id=%s""",(move.lot_id,))
    lot = cur.fetchone()
    if lot['labels']:
        labels = {r['code'].casefold():r['bags'] for r in lot['labels']}
    else:
        # Earlier receipts have numbers but no count per supplier lot.
        codes = supplier_codes.by_lot(cur,[move.lot_id]).get(move.lot_id,[])
        labels = {s.strip().casefold():None for s in [lot['supplier_lot_code'],*codes]
                  if not supplier_codes.missing(s)}
    cur.execute("""SELECT net_bags FROM coconut_bag_checks WHERE lot_id=%s AND lower(code)=lower(%s)
                   ORDER BY movement_id DESC LIMIT 1""",(move.lot_id,code))
    prior = cur.fetchone()
    net = prior['net_bags'] if prior else 0
    bags = move.bags or 0
    # Track only the lower bound we can prove. An unknown return may have
    # brought back all previously counted bags. Do not manufacture an excess.
    if move.kind == 'stage':
        net += bags
    else:
        net = max(0,net-bags) if move.bags is not None else 0
    arrived = labels.get(code.casefold())
    warning = None
    if move.kind == 'stage':
        if code.casefold() not in labels:
            warning = 'unlisted'
        elif arrived is not None and net > arrived:
            warning = 'excess'
    cur.execute("""INSERT INTO coconut_bag_checks(movement_id,lot_id,code,bags,net_bags,arrived_bags,warning)
                   VALUES (%s,%s,%s,%s,%s,%s,%s)""",
                (movement_id,move.lot_id,code,move.bags,net,arrived,warning))
    if warning:
        ref = lot['reference'] or lot['lot_code']
        detail = (f'{net} bags staged, {arrived} arrived' if warning=='excess' else 'not on the container list')
        es = (f'{net} sacos preparados, llegaron {arrived}' if warning=='excess' else 'no figura en la lista')
        person_notices.notify(api,cur,to=['Arturo'],kind='coconut_bag_check',
            source_key=f'coconut_bag_check:{movement_id}',link='entry.html?action=make',
            subject=f'Check coconut lot {code} on {ref}', subject_es=f'Revisa el lote de coco {code} de {ref}',
            body=f'Saved movement #{movement_id} · {ref} · {lot["lot_code"]} · {code} · {detail}. Check the bags.',
            body_es=f'Movimiento #{movement_id} guardado · {ref} · {lot["lot_code"]} · {code} · {es}. Revisa los sacos.')
    return warning
