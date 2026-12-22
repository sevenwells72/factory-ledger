"""A6 shipping through the A1 lifecycle and the existing cursor-owned cores.

Bulk here means multiple resolved product/lot lines. A8 bins and invoicing
are deliberately absent. Quantities/customer/BOL/time stay in the signed draft.
"""
import hashlib
import hmac
import os
import re
import time
from datetime import date, datetime, time as day_time
from typing import List, Optional, Literal
from urllib.parse import urlencode

from fastapi import Depends, HTTPException, Query, Request
from psycopg2.extras import Json
from pydantic import StrictBool, Field, root_validator, validator, confloat

import attachments
import bill_of_lading
import kosher_tiers
import lot_holds
import lot_confirmation as a5
import ship_proof
import ship_short
import supplier_codes
import order_notices
import ship_balances
import order_tickets
import pallet_entry
import pallet_lots
import permissions
import ready_from_pallets
import ticket_actions
import write_tickets as wt

ACTIONS=('ship_order','ship_standalone','ship_bulk')
ROUTES=frozenset({('POST','/ship/prepare'),('POST','/ship/bulk/prepare'),('POST','/sales/orders/{order_id}/ship/prepare')})

PAPER_TYPES = {'bol': 'Bill of lading', 'pickup_receipt': 'Pickup receipt', 'packing_slip': 'Packing slip'}
PAPER_ERROR = ('Enter the number printed on the paper or tick “No number on the paper”.',
               'Escribe el número impreso o marca “El documento no tiene número”.')


def paper_reference(payload, order, receipt=None):
    """Preserve old ticket references. New tickets carry the paper type in the existing text field."""
    kind = payload.get('paper_type')
    number = (payload.get('bol_reference') or '').strip()
    if payload.get('no_paper_number'):
        if not kind or number:
            wt.fail(422, 'PAPER_NUMBER_CONFLICT',
                    'Choose the paper type. Give its number or tick the box and clear the number.',
                    message_es='Elige el documento. Escribe su número o marca la casilla y borra el número.')
        if order:
            number = 'Factory Ledger order #'+order['order_number']
        else:
            number = 'Factory Ledger receipt #'+receipt if receipt else 'Factory Ledger receipt number at recording'
    elif number:
        folded = ''.join(c for c in number.casefold() if c.isalnum())
        if (not folded or folded in {'na','none','notapplicable','unknown','sinnumero','sinnúmero',
                'sindocumento','nonumber','nobol','sinbol','noaplica','tbd','null','missing','pendiente'}
                or re.match(r'^no\s*b\.?o\.?l\b',number,re.I)):
            wt.fail(422,'PAPER_NUMBER_INVALID',PAPER_ERROR[0],message_es=PAPER_ERROR[1])
    if not number or not kind:
        return number
    return PAPER_TYPES[kind]+' · '+number


class ShipBase(wt.IdInput):
    occurred_at: Optional[datetime]=None
    backfill: bool=False
    client_source: wt.ClientSource='api'
    bol_reference: str=Field('',max_length=200)
    driver_bol_reference: str=Field('',max_length=200)
    driver_bol_attachment_id: Optional[wt.PositiveId]=None
    paper_type: Optional[Literal['bol','pickup_receipt','packing_slip']]=None
    no_paper_number: StrictBool=False
    attachment_ids: List[wt.PositiveId]=Field(default_factory=list,max_length=20)
    no_signed_copy_note: Optional[str]=Field(None,max_length=2000)   # 107: "No signed copy" + what happened
    lot_confirmations: List[a5.ShipLotConfirmation]=Field(default_factory=list)   # 132: also the supplier lot number on the bag

    @root_validator(pre=True)
    def aliases(cls,values):
        values=dict(values)
        if 'happened_at' in values:
            if 'occurred_at' in values: wt.fail(422,'AMBIGUOUS_EVENT_TIME','Two times were entered for one shipment. Enter only the time it left.',
                                                message_es='Hay dos horas para un envío. Escribe solo la hora en que salió.')
            values['occurred_at']=values.pop('happened_at')
        if 'customer_name' in values: wt.fail(422,'IDS_REQUIRED','FL needs a customer from the list. Search by name and choose the customer.',
                                              message_es='FL necesita un cliente de la lista. Busca por nombre y elige el cliente.')
        return values

    @validator('bol_reference','driver_bol_reference')
    def trim(cls,value): return value.strip()

class OrderLine(wt.IdInput):
    lot_allocations: Optional[List[wt.LotAllocation]] = Field(None, max_length=100)
    line_id: wt.PositiveId
    quantity_lb: confloat(ge=0,allow_inf_nan=False)

class OrderShip(ShipBase):
    ship_all: bool=False
    lines: List[OrderLine]=Field(default_factory=list,max_length=100)

class BulkLine(wt.IdInput):
    lot_allocations: Optional[List[wt.LotAllocation]] = Field(None, max_length=100)
    product_id: wt.PositiveId
    lot_id: Optional[wt.PositiveId]=None
    quantity_lb: confloat(gt=0,allow_inf_nan=False)

class StandaloneShip(ShipBase):
    lot_allocations: Optional[List[wt.LotAllocation]] = Field(None, max_length=100)
    customer_id: wt.PositiveId
    product_id: wt.PositiveId
    lot_id: Optional[wt.PositiveId]=None
    quantity_lb: confloat(gt=0,allow_inf_nan=False)
    order_reference: str=Field(min_length=1,max_length=200)

class BulkShip(ShipBase):
    customer_id: wt.PositiveId
    lines: List[BulkLine]=Field(min_length=1,max_length=100)
    order_reference: str=Field(min_length=1,max_length=200)

def legacy_close_cutoff():
    value=os.environ.get('ORDER_LEGACY_CLOSE_CUTOFF','').strip()
    if not value: return None
    try:
        cutoff=date.fromisoformat(value)
        if cutoff.isoformat()!=value: raise ValueError
        return cutoff
    except ValueError:
        raise RuntimeError('ORDER_LEGACY_CLOSE_CUTOFF must be a YYYY-MM-DD America/New_York date') from None

def validate_configuration():
    legacy_close_cutoff()
    if os.environ.get('ENVIRONMENT','').strip().lower()=='production' and not os.environ.get('PACKING_SLIP_SIGNING_KEY','').strip():
        raise RuntimeError('PACKING_SLIP_SIGNING_KEY is required in production')

def same_day(api,payload,actor):
    happened=datetime.fromisoformat(payload['occurred_at']).astimezone(api.PLANT_TIMEZONE).date()
    entered=api.get_plant_now().astimezone(api.PLANT_TIMEZONE).date()
    if happened==entered: return []
    if permissions.role_of(actor) not in ('owner','floor',permissions.SELECTED_OWNER,permissions.SELECTED_STAFF):
        wt.fail(422,'SHIP_NOT_SAME_DAY','The shipment date differs from today in New York. Check the date or ask the floor lead or owner to confirm it.',
                message_es='La fecha del envío no es la de hoy en Nueva York. Revísala o pide al encargado de planta o al dueño que la confirme.')
    return [{'code':'SHIP_NOT_SAME_DAY','requires_ack':True,
             'message':'This shipment is outside the same plant day; acknowledge before recording.',
             'message_es':'Este envío es de otro día de planta; confirme antes de registrarlo.',
             'refs':{'happened_on':happened.isoformat(),'entered_on':entered.isoformat()}}]

def stock_shortage(product, available_lb, needed_lb, *, order=False, api=None, cur=None):
    """Return safe case/lb specifics from the same allocation plan that refused.
    Held stock (105) is named, so a hold never reads like a plain shortage."""
    from assistant_replies import number
    size = float(product.get('case_size_lb') or 0)
    available = number(available_lb / size if size else available_lb)
    needed = number(needed_lb / size if size else needed_lb)
    unit, unit_es = ('cases', 'cajas') if size else ('lb', 'lb')
    subject, subject_es = ('the order', 'el pedido') if order else ('this shipment', 'este envío')
    held_lb, held_codes = (lot_holds.held_stock(api, cur, product['id'])
                           if api is not None and cur is not None and product.get('id') else (0.0, []))
    held_en = held_es = ''
    if held_lb > 0:
        held_qty = number(held_lb / size if size else held_lb)
        codes = ', '.join(held_codes)
        held_en = (f" {held_qty} {unit} more is ON HOLD (lot {codes})"
                   " and cannot ship until Michael releases it.")
        held_es = (f" {held_qty} {unit_es} más están RETENIDOS (lote {codes})"
                   " y no se pueden enviar hasta que Michael los libere.")
    detail = dict(error_code='INSUFFICIENT_STOCK',
        message=f"Only {available} {unit} of {product['name']} available; {subject} needs {needed}.{held_en}",
        message_es=f"Solo hay {available} {unit_es} de {product['name']}; {subject_es} necesita {needed}.{held_es}",
        product=product['name'], available_lb=float(available_lb), needed_lb=float(needed_lb),
        case_size_lb=size or None, on_hold_lb=float(held_lb) or None, on_hold_lot_codes=held_codes or None)
    if held_lb > 0:
        held = lot_holds.held_lots(api, cur, product['id'])
        raise lot_holds.BlockedShipment(detail, lot_holds.open_holds(cur, [lot['lot_id'] for lot in held]))
    raise HTTPException(409, detail)


def validate(api,cur,action,payload,actor,*,lock=False,ticket_id=None):
    # 132: at Record only, before any lot or order row lock. Only a shipment confirmed by a supplier lot number
    # takes anything here. Never at prepare: an identical prepare holding these while it waits for the Record's
    # ticket row would deadlock with that Record. The prepare check is a first look without locks.
    # The photos are fetched from storage first (up to 30 seconds each), so the plant locks cover database work only.
    fetched=set()
    if lock and a5.wants_supplier_lot_proof(cur,payload.get('lot_confirmations')):
        fetched=attachments.fetch_ahead(api,cur,list(payload.get('attachment_ids') or [])+([payload['driver_bol_attachment_id']] if payload.get('driver_bol_attachment_id') else []))
        a5.lock_for_supplier_lot_proof(cur,payload.get('lot_confirmations'))
    day_warnings=same_day(api,payload,actor)
    occurred,source=api.validate_inventory_occurred_at(datetime.fromisoformat(payload['occurred_at']),payload['backfill'])
    order=None
    if action=='ship_order':
        order=order_tickets.load_order(cur,payload['order_id'],lock=lock)
        api._require_open_state(order['state'],order['order_number'],order['id'],'shipping', cur=cur)
        if order['status'] in ('new','invoiced','cancelled'): wt.fail(409,'ORDER_NOT_SHIPPABLE','Confirm an open order before shipping.')
        # Card B69 (migration 134): a paper of this order that was printed and has changed since must be
        # printed again first. At Record the order row is held (load_order above), so the papers read here
        # are the papers when the shipment is saved. A fault in the check lets the shipment go (ship_blocker).
        papers_changed=bill_of_lading.ship_blocker(cur,order['id'],ticket=True)
        # Ship follows the pallets (rehearsal of 2026-12-18): with pallets on the floor, the ticket ships what is on
        # them. With the shipment check on (134) a difference is a blocker, refused at Record like the papers;
        # without it the same words are a warning. Read under the same order lock; a fault lets the shipment go.
        not_as_pallets=pallet_entry.ship_check(cur,order['id'],payload['lines'])
        pallet_blocker=({k:v for k,v in not_as_pallets.items() if k!='enforced'} if not_as_pallets and not_as_pallets['enforced'] else None)
        # Issue 496 (owner, 2026-12-20): pallets short of the order and "going out short" not confirmed for them: refused,
        # on the draft and at Record, until Arturo confirms on the Pallets page. A fault lets the shipment go (ship_short.py).
        refused=[b for b in (papers_changed,pallet_blocker,ship_short.blocker(cur,order['id'],not_as_pallets)) if b]
        if refused and lock:
            wt.fail(409,refused[0]['code'],refused[0]['message'],message_es=refused[0]['message_es'],
                    **({'papers':papers_changed['papers']} if papers_changed else {}),**({'products':pallet_blocker['products']} if pallet_blocker else {}),
                    blockers=refused)
        if lock: api._lock_sales_order_lines(cur,order['id'])
        original=order_tickets.order_lines(cur,order['id'])
        lines=[]
        for requested in payload['lines']:
            row=next((r for r in original if r['id']==requested['line_id']),None)
            if not row: wt.fail(404,'LINE_NOT_FOUND','That line belongs to another order. Reopen Ship and choose a line from this order.',
                                message_es='Esa línea es de otro pedido. Abre Enviar de nuevo y elige una línea de este pedido.')
            if row['line_status']=='cancelled': wt.fail(409,'LINE_CANCELLED','Cancelled lines cannot ship.')
            p=ticket_actions.product(api,cur,row['product_id'],False)
            if p['is_service'] and requested.get('lot_allocations') is not None:
                wt.fail(422,'UNUSED_LOT_SELECTION','A service charge has no stock lots. Remove the lot selection from the charge.',
                        message_es='Un cargo por servicio no tiene lotes de inventario. Quita la selección de lote del cargo.')
            remaining=float(row['quantity_lb'])-float(row['quantity_shipped_lb'])
            if row['line_status']=='fulfilled': wt.fail(409,'LINE_ALREADY_FULFILLED','This line has already shipped in full. Check its receipt and choose a line with stock left to ship.',
                                                        message_es='Esta línea ya se envió completa. Revisa el recibo y elige una línea con saldo pendiente.')
            if not p['is_service'] and (requested['quantity_lb']<=0 or requested['quantity_lb']>remaining):
                wt.fail(422,'QTY_EXCEEDS_REMAINING','The amount is zero, negative or above the balance. Enter more than zero and no more than the amount left to ship.',
                        message_es='La cantidad es cero, negativa o supera el saldo. Escribe una cantidad mayor que cero que no supere lo pendiente de envío.')
            lines.append(dict(requested,product_id=p['id'],product=p,remaining_lb=remaining))
        customer=order_tickets.customer(cur,order['customer_id'],lock=False)
    else:
        customer=order_tickets.customer(cur,payload['customer_id'],lock=False)
        lines=[]
        for row in payload['lines']:
            p=ticket_actions.product(api,cur,row['product_id'],False)
            choices=row.get('lot_allocations')
            if choices is not None:
                if (row.get('lot_id') is not None or not choices
                        or len({r['lot_id'] for r in choices}) != len(choices)
                        or abs(sum(float(r['quantity_lb']) for r in choices)-float(row['quantity_lb']))>api.BALANCE_EPSILON):
                    wt.fail(422,'INVALID_LOT_ALLOCATIONS','Select each lot once; lot quantities must add up to the shipment quantity.')
                lines.extend(dict(row,**choice,product=p) for choice in choices)
            else:
                lines.append(dict(row,product=p))
        original=[]
        if any(r['product']['is_service'] for r in lines): wt.fail(422,'SERVICE_STANDALONE_UNSUPPORTED','A service charge needs an order. Choose the sales order for this shipment.',
                                                                   message_es='Un cargo por servicio requiere un pedido. Elige el pedido de venta para este envío.')
    if not lines: wt.fail(409,'ORDER_ALREADY_FULFILLED','This order has nothing left to ship. Check the shipment receipts before continuing.',
                          message_es='No queda nada por enviar en este pedido. Revisa los recibos de envío antes de continuar.')
    if lock: api._lock_allocation_products(cur,[r['product_id'] for r in lines if not r['product']['is_service']])
    # Issue 490 (owner, 2026-12-20): when every pallet of the order carries a label date, the draft suggests the lots
    # made on those dates first (pallet_lots.py). At prepare only. The suggested lots become the line's lot_allocations,
    # exactly as if chosen on the Ship form, and prepare() keeps them on the ticket: Record never suggests, it checks and
    # posts the lots the ticket holds. A line the person chose lots for, and any line without a matching lot, is untouched.
    lot_suggestion,lots_note=pallet_lots.for_ticket(api,cur,order['id'],lines) if order and not lock else ({},None)
    for row in lines:
        if row.get('line_id') in lot_suggestion: row['lot_allocations']=lot_suggestion[row['line_id']]
    plan=[]; states={}; display=[]; requirements=[]
    totals={}
    for row in lines:
        p=row['product']; qty=row['quantity_lb']; allocated=[]
        if not p['is_service']:
            # 105: a lot the worker named that is on hold is refused in plain words.
            lot_holds.refuse(cur,[row.get('lot_id')]+[c.get('lot_id') for c in row.get('lot_allocations') or []])
            if action=='ship_order':
                allocation=api._sales_order_ship_plan(cur,p['id'],row['line_id'],qty,lock=lock,persist_expired=False,lot_allocations=row.get('lot_allocations'),require_full=True)
                allocated=allocation['lots']
                if float(allocation['actual_ship_lb'])+api.BALANCE_EPSILON<qty:
                    stock_shortage(p, float(allocation['actual_ship_lb']), qty, order=True, api=api, cur=cur)
            else:
                lots=api.available_lots_for_product(cur,p['id'],lock=lock,persist_expired=False)
                excluded=set()
                lots=kosher_tiers.sale_lots(cur,p['id'],lots,customer_id=customer['id'],excluded=excluded)
                if row.get('lot_id') is not None: lots=[l for l in lots if l['lot_id']==row['lot_id']]
                allocation=api._takeable_deduction_plan(lots,qty)
                if allocation['short_lb']>api.BALANCE_EPSILON:
                    if excluded and (not row.get('lot_id') or row['lot_id'] in excluded):
                        import kosher_oats
                        kosher_oats.explain_regular()
                    stock_shortage(p, qty-float(allocation['short_lb']), qty, api=api,
                                   cur=None if row.get('lot_id') else cur)
                allocated=[{'lot_id':r['lot']['lot_id'],'lot_code':r['lot']['lot_code'],'quantity_lb':r['quantity_lb']} for r in allocation['lots']]
            kosher_tiers.require_sources(cur,p,[take['lot_id'] for take in allocated])
            for take in allocated:
                lot=ticket_actions.lot(api,cur,take['lot_id'],p['id'],False)
                states[lot['id']]=lot
                totals[lot['id']]=totals.get(lot['id'],0)+float(take['quantity_lb'])
                if totals[lot['id']]>float(lot['on_hand_lb'])+api.BALANCE_EPSILON:
                    stock_shortage(p, float(lot['on_hand_lb']), totals[lot['id']])
                plan.append(dict(take,product_id=p['id'],line_id=row.get('line_id')))
            requirements.extend(allocated)
        display.append({'line_id':row.get('line_id'),'product_id':p['id'],'product':p['name'],'quantity_lb':qty,
                        'cases':qty/float(p['case_size_lb']) if p.get('case_size_lb') else None,'is_service':p['is_service'],'lots':allocated})
    evidence_plan=[{'lot_id':lid,'quantity_lb':qty} for lid,qty in sorted(totals.items())]
    evidence,blockers=a5.validate_plan(api,cur,evidence_plan,list(states.values()),payload['lot_confirmations'],commit=lock,supplier_lot=True)
    if a5.supplier_lot_live(cur):
        # 132: say on the draft which lots the number on the bag can confirm. Proof only: the lots and pounds are set above.
        by_number=supplier_codes.confirmable(cur,[lot['product_id'] for lot in states.values()])
        for row in evidence:
            if row['lot_id'] in by_number: row['supplier_lot_confirm']=True
    reference=paper_reference(payload,order)
    if not reference:
        if lock: wt.fail(422,'BOL_REQUIRED',PAPER_ERROR[0],message_es=PAPER_ERROR[1])
        blockers.append({'code':'BOL_REQUIRED','message':PAPER_ERROR[0],'message_es':PAPER_ERROR[1]})
    if order: blockers.extend(refused)   # B69 and the pallets: shown on the draft; Record refuses them above
    # The driver's extra document is truck evidence, separate from the signed copy.
    driver_photo = payload.get('driver_bol_attachment_id')
    if driver_photo:
        att = attachments.verified(cur, driver_photo, actor, ticket_id=ticket_id,
                                   kinds=('truck_photo',), claim=lock)
        attachments.load(api, att, fetched)     # 132: fetched ahead of the plant locks, like the other photos
    photo=False; proof_photo=False
    for ref in payload.get('attachment_ids',[]):
        att=attachments.verified(cur,ref,actor,ticket_id=ticket_id,kinds=('bol','truck_photo','signed_packing_slip'),claim=lock)
        attachments.load(api,att,fetched)
        photo |= att['kind']=='bol' and att['content_type'].startswith('image/')
        proof_photo |= ship_proof.is_proof(att)
    # 107 (card 06.2): the signed paper photo, or "No signed copy" + note, before Shipped.
    proof_warnings,proof=ship_proof.check(cur,payload,proof_photo,lock=lock)
    warnings=list(day_warnings)+proof_warnings
    if order and not_as_pallets and not pallet_blocker:   # 134 off: said on the ticket, nothing refuses
        warnings.append({k:v for k,v in not_as_pallets.items() if k!='enforced'}|{'requires_ack':False})
    if lots_note: warnings.append(lots_note)   # issue 490: no lot, or not enough, made on a label date; said on the draft
    if action!='ship_order':
        opened=api.check_open_orders_for_ship(cur,customer['id'],customer['name'])
        if opened:
            if lock and permissions.role_of(actor) not in ('office','owner','legacy_ledger',permissions.SELECTED_OWNER,permissions.SELECTED_STAFF):
                wt.fail(403,'ROLE_NOT_ALLOWED','The customer has open orders. Ask the office or owner to review them before shipping separately.',
                        message_es='El cliente tiene pedidos abiertos. Pide a la oficina o al dueño que los revise antes de enviar por separado.')
            warnings.append({'code':'OPEN_SALES_ORDER_EXISTS','requires_ack':True,'message':'Customer has open orders; confirm this standalone shipment is intentional.','refs':opened})
    draft={'order_id':order['id'] if order else None,'order':order['order_number'] if order else None,
           'customer_id':customer['id'],'customer':customer['name'],'lines':display,'total_lb':sum(r['quantity_lb'] for r in display if not r['is_service']),
           'total_cases':sum(r['cases'] or 0 for r in display),'bol_reference':reference,
           # 107: "No signed copy" is its own answer, not a photo still to come (the draft and receipt say so).
           'photo':'attached' if photo or proof=='photo' else 'no_signed_copy' if proof=='no_signed_copy' else 'pending',
           'input_plan':evidence,'blockers':blockers}
    for field in ('driver_bol_reference', 'driver_bol_attachment_id'):
        if field in payload:
            draft[field] = payload[field]
    if payload.get('paper_type'):
        draft.update(paper_type=payload['paper_type'], no_paper_number=payload['no_paper_number'])
    if proof:
        draft['proof']=proof
        if proof=='no_signed_copy': draft['no_signed_copy_note']=ship_proof.note_of(payload)
    split=ship_balances.review(cur,order,original,lines) if order else None
    if split:
        warnings.append(dict(ship_balances.warning(split), balance_hash=wt.canonical_hash(split)))
    warnings+=possible_duplicate(cur,action,payload,customer['id'],draft['total_lb'])
    state={'order':order,'lines':original,'lots':list(states.values()),'plan':plan}
    return {'balance':split,'draft':draft,'state':state,'lines':lines,'customer':customer,'order':order,'plan':plan,'evidence':evidence,'warnings':warnings,'occurred':occurred,'source':source,'fetched':fetched,'lot_suggestion':lot_suggestion,
            # Issue 496: at Record, before anything is posted: the order still waits for the office's "Ship as it is".
            'short_waiting':ship_short.waiting(cur,order['id']) if order and lock else None}

def possible_duplicate(cur,action,payload,customer_id,total_lb):
    clause='AND sl.sales_order_line_id=ANY(%s)' if action=='ship_order' else ''
    having='' if action=='ship_order' else 'HAVING SUM(sl.quantity_lb)=%s'
    args=[customer_id]
    if action=='ship_order':args.append([r['line_id'] for r in payload['lines']])
    else:args.append(total_lb)
    cur.execute('''SELECT s.id,COALESCE(w.receipt_number,MAX(raw.receipt_number)) AS receipt_number,
                          MAX(raw.operator_id) AS operator_id,
                          EXTRACT(EPOCH FROM(clock_timestamp()-s.created_at))/60 AS minutes_ago
                   FROM shipments s JOIN shipment_lines sl ON sl.shipment_id=s.id
                   JOIN ledger_current_transactions effective ON effective.id=sl.transaction_id AND effective.effective_status='posted'
                   JOIN transactions raw ON raw.id=sl.transaction_id
                   LEFT JOIN write_tickets w ON w.id=s.ticket_id
                   WHERE s.customer_id=%s AND s.created_at>=clock_timestamp()-interval '24 hours' '''+clause+'''
                   GROUP BY s.id,w.receipt_number '''+having+''' ORDER BY s.created_at DESC,s.id DESC LIMIT 1''',args)
    row=cur.fetchone()
    if not row:return []
    receipt=row['receipt_number'] or f"legacy shipment {row['id']}"
    minutes=max(0,int(row['minutes_ago']))
    return [{'code':'POSSIBLE_DUPLICATE','requires_ack':True,
             'message':f"A matching shipment was recorded {minutes} minutes ago as {receipt} by {row['operator_id']}.",
             'message_es':f"Un envío similar se registró hace {minutes} {'minuto' if minutes == 1 else 'minutos'} como {receipt} por {row['operator_id']}.",
             'refs':dict(row)}]

def _sign(order_id,receipt,expires):
    key=os.environ.get('PACKING_SLIP_SIGNING_KEY')
    if not key and os.environ.get('ENVIRONMENT','').strip().lower()!='production':
        key=os.environ.get('API_KEY')
    if key and not key.strip(): key=None
    if not key: wt.fail(503,'SIGNING_NOT_CONFIGURED','FL cannot create a packing slip link. Ask the office to check access to the slip.',
                        message_es='FL no puede crear el enlace de la nota de empaque. Pide a la oficina que revise el acceso a la nota.')
    return hmac.new(key.encode(),f'{order_id}:{receipt}:{expires}'.encode(),hashlib.sha256).hexdigest()

PACKING_LINK_SECONDS=600
# Legacy commitShipOrder shipments have no write ticket, so their links sign
# 'shipment-<id>' in the receipt slot. Ticket receipts look like SHP-YYMMDD-NNN
# and can never take this form.
_SHIPMENT_RECEIPT=re.compile(r'shipment-([1-9][0-9]{0,17})')

def signed_packing_path(order_id,receipt):
    expires=int(time.time())+PACKING_LINK_SECONDS
    return f'/sales/orders/{order_id}/packing-slip?'+urlencode({'receipt':receipt,'expires':expires,'sig':_sign(order_id,receipt,expires)}),expires

def packing_link(order_id,receipt):
    return signed_packing_path(order_id,receipt)[0]

def shipment_packing_link(order_id,shipment_id):
    """(path, expires) for a shipment recorded without a ticket (Floor GPT commitShipOrder)."""
    return signed_packing_path(order_id,f'shipment-{int(shipment_id)}')

def verify_packing_link(api,request,receipt,expires,sig):
    try: order_id=int(request.path_params['order_id'])
    except (ValueError,KeyError): wt.fail(401,'PACKING_SLIP_SIGNATURE_INVALID','This packing slip link is invalid or expired. Open the order and request a fresh slip.',
                                          message_es='El enlace de la nota de empaque no es válido o venció. Abre el pedido y solicita otra nota.')
    if expires is None or not int(time.time())<=expires<=int(time.time())+PACKING_LINK_SECONDS or not hmac.compare_digest(sig or '',_sign(order_id,receipt,expires)):
        wt.fail(401,'PACKING_SLIP_SIGNATURE_INVALID','This packing slip link is invalid or expired. Open the order and request a fresh slip.',
                message_es='El enlace de la nota de empaque no es válido o venció. Abre el pedido y solicita otra nota.')
    shipment=_SHIPMENT_RECEIPT.fullmatch(receipt or '')
    with api.get_transaction() as cur:
        if shipment:
            cur.execute('SELECT id FROM shipments WHERE id=%s AND sales_order_id=%s',(int(shipment.group(1)),order_id))
        else:
            cur.execute('''SELECT s.id FROM shipments s JOIN write_tickets t ON t.id=s.ticket_id
                           WHERE s.sales_order_id=%s AND t.receipt_number=%s AND t.status='committed' ''',(order_id,receipt))
        if not cur.fetchone(): wt.fail(401,'PACKING_SLIP_SIGNATURE_INVALID','This receipt does not match the shipment. Check the order number and open the slip from that order.',
                                       message_es='El recibo no coincide con el envío. Revisa el número del pedido y abre la nota desde ese pedido.')
    return True

def commit(api,cur,row,body,actor,request,entry_timing):
    if actor['id'] is not None and not permissions.name_only(actor):
        cur.execute('SELECT active FROM actors WHERE id=%s FOR SHARE',(actor['id'],))
        if not cur.fetchone()['active']: wt.fail(403,'ACTOR_INACTIVE','The person who prepared this draft is no longer active. Ask the owner to check access.',
                                                 message_es='La persona que preparó este borrador ya no está activa. Pide al dueño que revise el acceso.')
    payload=a5.merge_confirmations(row['payload'],[r.dict() for r in body.lot_confirmations])
    if body.attachment_ref: wt.fail(422,'UNUSED_ATTACHMENT','The shipment photo is in the wrong place. Attach it on the Ship form.',
                                    message_es='La foto del envío está en el lugar equivocado. Adjúntala en el formulario de envío.')
    payload['attachment_ids']=sorted(set(payload.get('attachment_ids',[])+body.attachment_ids))
    cur.execute('SAVEPOINT ticket_post')
    try:
        ctx=validate(api,cur,row['action'],payload,actor,lock=True,ticket_id=row['id'])
        if row['action'] == 'ship_order':
            # validate(lock=True) holds this order through posting. Only the saved
            # review can tell us who the operator saw before the order was edited.
            reviewed = (row['draft'] or {}).get('customer_id')
            if type(reviewed) is not int or reviewed != ctx['order']['customer_id']:
                wt.fail(409, 'SHIP_CUSTOMER_CHANGED',
                        'The customer changed or could not be verified. Review the order and prepare a new shipment. Nothing was recorded.',
                        message_es='El cliente cambió o no se pudo verificar. Revisa el pedido y prepara otro envío. No se registró nada.')
        def balance_hash(warnings):
            return next((w.get('balance_hash') for w in warnings if w['code']=='SHIP_SHORT_SPLIT'),None)
        if balance_hash(row['warnings']) != balance_hash(ctx['warnings']):
            ship_balances.changed()
        missing={w['code'] for w in ctx['warnings'] if w.get('requires_ack')}-set(body.acknowledged_warnings)
        if missing: wt.fail(409,'WARNING_NOT_ACKNOWLEDGED','Shipment warnings are still unchecked. Read and confirm each warning on the draft.',
                            message_es='Falta confirmar avisos del envío. Lee y confirma cada aviso del borrador.',missing=sorted(missing))
        receipt=wt.allocate_receipt(cur,row['action'],ctx['occurred'].astimezone(api.PLANT_TIMEZONE).date())
        # Allocate first. A standalone shipment uses its actual receipt, never the free-text order reference.
        reference=paper_reference(payload,ctx['order'],receipt)
        if row['action']=='ship_order':
            req=api.ShipOrderRequest(mode='commit',ship_all=False,lines=[api.ShipOrderLineRequest(**r) for r in payload['lines']])
            result=api._ship_order_commit_core(cur,request,payload['order_id'],req,ctx['occurred'],ctx['source'],ticket_id=row['id'],receipt_number=receipt,bol_reference=reference,
                lot_allocations_by_line={r['line_id']:r['lot_allocations'] for r in payload['lines'] if r.get('lot_allocations') is not None})
        else:
            result=None
            for line in ctx['lines']:
                lot_code=next((p['lot_code'] for p in ctx['plan'] if p['lot_id']==line.get('lot_id')),None)
                req=api.ShipRequest(mode='commit',product_name=line['product']['name'],customer_name=ctx['customer']['name'],quantity_lb=line['quantity_lb'],lot_code=lot_code,
                                    order_reference=payload['order_reference'],force_standalone=True)
                posted=api._ship_commit_core(cur,req,request,ctx['occurred'],ctx['source'],product=line['product'],customer=ctx['customer'],ticket_id=row['id'],receipt_number=receipt,bol_reference=reference)
                if result is None: result=posted
                else:
                    cur.execute('UPDATE shipment_lines SET shipment_id=%s WHERE shipment_id=%s',(result['shipment_id'],posted['shipment_id']))
                    cur.execute('DELETE FROM shipments WHERE id=%s',(posted['shipment_id'],))
                    result['quantity_shipped']+=posted['quantity_shipped'];result['lots_used']+=posted['lots_used']
        sid=result['shipment_id']
        if not sid: wt.fail(409,'SHIPMENT_REQUIRED','FL could not confirm the shipment. Check for a receipt and ask the office before trying again.',
                            message_es='FL no pudo confirmar el envío. Busca un recibo y consulta a la oficina antes de intentarlo otra vez.')
        due=datetime.combine(ctx['occurred'].astimezone(api.PLANT_TIMEZONE).date(),day_time(23,59),api.PLANT_TIMEZONE)
        cur.execute("""UPDATE shipments SET bol_reference=%s,proof_status='photo_pending',proof_due_at=%s,ticket_id=%s,entered_by_actor_id=%s,client_source=%s WHERE id=%s""",
                    (reference,due,row['id'],actor['id'],row['client_source'],sid))
        cur.execute('SELECT DISTINCT transaction_id FROM shipment_lines WHERE shipment_id=%s AND transaction_id IS NOT NULL ORDER BY transaction_id',(sid,))
        txns=[r['transaction_id'] for r in cur.fetchall()]
        cur.execute('SELECT DISTINCT lot_id FROM transaction_lines WHERE transaction_id=ANY(%s) AND lot_id IS NOT NULL ORDER BY lot_id',(txns,))
        actual_lots=[r['lot_id'] for r in cur.fetchall()]
        if set(actual_lots)!=set(r['lot_id'] for r in ctx['evidence']): wt.fail(422,'LOT_NOT_CONFIRMED','The shipping plan changed; confirm the actual lots.')
        # Issues 490 and 497, second guard: every stock line is posted from exactly the lots and pounds the confirmed
        # draft showed (the draft saved with the ticket), and a line FL suggested lots for from exactly those on the
        # ticket, or the whole shipment is undone here and the draft is stale (the words of the check above; the
        # person prepares again).
        if not pallet_lots.posted_as_suggested(api,cur,payload,sid,draft=row['draft']): wt.fail(409,'SHIP_PLAN_CHANGED','The shipping plan changed; confirm the actual lots.')
        for txn in txns:
            cur.execute('SELECT DISTINCT lot_id FROM transaction_lines WHERE transaction_id=%s AND quantity_lb<0',(txn,))
            consumed={r['lot_id'] for r in cur.fetchall()}
            a5.record_confirmations(cur,txn,[r for r in ctx['evidence'] if r['lot_id'] in consumed],actor['id'])
        for att in payload['attachment_ids']: attachments.attach_shipment(api,cur,sid,att,actor,ctx.get('fetched'))
        if payload.get('driver_bol_attachment_id'):
            attachments.attach_shipment(api, cur, sid, payload['driver_bol_attachment_id'], actor, ctx.get('fetched'))
        for field in ('driver_bol_reference', 'driver_bol_attachment_id'):
            if field in payload:
                result[field] = payload[field]
        proof=ctx['draft'].get('proof')
        if proof=='photo':
            cur.execute("UPDATE shipments SET proof_status='complete',proof_due_at=NULL WHERE id=%s",(sid,))
        elif proof=='no_signed_copy':
            result['no_signed_copy']=ship_proof.record_no_signed_copy(cur,shipment_id=sid,note=ctx['draft']['no_signed_copy_note'],
                actor=actor,ticket_id=row['id'],receipt_number=receipt)
            result['no_signed_copy_note']=ctx['draft']['no_signed_copy_note']   # shown on the receipt, in the worker's words
        if payload.get('paper_type'):
            result.update(paper_type=payload['paper_type'], no_paper_number=payload['no_paper_number'])
        result['attachments'] = attachments.for_receipt(cur, row['id'])
        cur.execute('SELECT proof_status,created_at FROM shipments WHERE id=%s',(sid,));shipment=cur.fetchone()
        result.update(receipt_number=receipt,ticket_id=row['id'],bol_reference=reference,proof_status=shipment['proof_status'],proof_due_at=due if shipment['proof_status']=='photo_pending' else None,
                      replayed=False,state_changed=wt.canonical_hash(wt.json_value(api,ctx['state']))!=row['state_hash'],success=True,
                      entry_timing={**entry_timing,'entered_at':shipment['created_at'],'entered_by':actor,'late_entry_exception_id':None})
        late_id=None
        if permissions.opens_late_entry(actor,entry_timing):
            late_id=permissions.open_late_entry(cur,identity=actor,info=entry_timing,action=row['action'],
                transaction_id=txns[0] if txns else None,receipt_number=receipt,ticket_id=row['id'],
                entered_at=shipment['created_at'],client_source=row['client_source'])
        result['entry_timing']['late_entry_exception_id']=late_id
        day_warning=next((w for w in ctx['warnings'] if w['code']=='SHIP_NOT_SAME_DAY'),None)
        if day_warning:
            result['policy_acknowledgements']=[{'code':'SHIP_NOT_SAME_DAY','actor':dict(actor),
                'acknowledged_at':shipment['created_at'],**day_warning['refs']}]
        if ctx['balance']:
            ship_balances.finish(api,cur,request,actor,ctx['order'],result,ctx['balance'],receipt)
        if row['action']=='ship_order': result['packing_slip_url']=packing_link(payload['order_id'],receipt)
        kosher_tiers.snapshot_response(cur,result,row['action'],ctx['draft'],lot_ids=actual_lots)
        result=wt.json_value(api,result)
        order_notices.shipped_order(api,cur,result,receipt=receipt,who=api.actor_name(request) or 'Factory Ledger')
        # Card B11: what left no longer counts as on the pallets.
        ready_from_pallets.after_shipment(api,cur,result.get('shipment_id'),api.actor_name(request) or 'Factory Ledger')
        # Issue 496: it shipped while the office had not chosen "Ship as it is": Luz and Michael are told. Never stops the shipment.
        ship_short.shipped(api,cur,ctx['short_waiting'],result,api.actor_name(request) or 'Factory Ledger')
    except HTTPException as exc:
        if exc.status_code>=500: raise
        cur.execute('ROLLBACK TO SAVEPOINT ticket_post')
        if isinstance(exc, lot_holds.BlockedShipment):
            lot_holds.queue_blocked(api, cur, exc)
        code=wt.blocker(exc)['code']
        if code in ('BOL_REQUIRED','SHIP_NOT_SAME_DAY','LOT_NOT_CONFIRMED','LOT_CONFIRMATION_MISMATCH','AMBIGUOUS_SUFFIX','SUPPLIER_LOT_ON_SEVERAL_LOTS','SUPPLIER_LOT_CONFIRMATION_NOT_ALLOWED','SUPPLIER_LOT_OTHER_LOT_UNIDENTIFIED','SUPPLIER_LOT_PLANT_BUSY','UNUSED_LOT_CONFIRMATION','DUPLICATE_LOT_CONFIRMATION',
                    'ATTACHMENT_NOT_FOUND','ATTACHMENT_WRONG_ACTOR','ATTACHMENT_WRONG_CONTEXT','ATTACHMENT_KIND_INVALID','WARNING_NOT_ACKNOWLEDGED',
                    'SHIP_PROOF_REQUIRED','PROOF_AMBIGUOUS',    # 107: attach the photo on the same draft and Record again
                    bill_of_lading.CHANGED_CODE,                # B69: print the papers again and Record the same draft
                    pallet_entry.SHIP_CODE,                     # correct the pallets and Record the same draft
                    ship_short.CODE):                           # issue 496: confirm on the Pallets page and Record the same draft
            return api.JSONResponse(status_code=exc.status_code,content=wt.json_value(api,{'detail':exc.detail}))
        cur.execute("UPDATE write_tickets SET status='rejected',reject_reason=%s WHERE id=%s",(Json([wt.blocker(exc)]),row['id']))
        return api.JSONResponse(status_code=409,content={'detail':{'error_code':'TICKET_STALE','message':'Draft no longer valid; prepare again.','blockers':[wt.blocker(exc)]}})
    cur.execute('RELEASE SAVEPOINT ticket_post')
    ref={'shipment_ids':[sid],'transaction_ids':txns,'lot_ids':actual_lots,'order_id':payload.get('order_id')}
    cur.execute('''UPDATE write_tickets SET status='committed',committed_at=clock_timestamp(),receipt_number=%s,response=%s,result_ref=%s,acknowledged=%s WHERE id=%s''',
                (receipt,Json(result),Json(ref),Json(body.acknowledged_warnings),row['id']))
    return result

def shipment_gate(api,cur,order,close_reason):
    # Proof photo is due later; a recorded shipment is the close gate. Effective
    # stock lines exclude voided shipments; service-only orders still have a header.
    cur.execute('''SELECT s.id FROM shipments s WHERE s.sales_order_id=%s AND (
      EXISTS(SELECT 1 FROM shipment_lines sl JOIN ledger_current_transactions t ON t.id=sl.transaction_id
             WHERE sl.shipment_id=s.id AND t.effective_status='posted' AND sl.quantity_lb>0)
      OR NOT EXISTS(SELECT 1 FROM sales_order_lines sol JOIN products p ON p.id=sol.product_id
                    WHERE sol.sales_order_id=s.sales_order_id AND NOT COALESCE(p.is_service,false))) LIMIT 1''',(order['id'],))
    if cur.fetchone(): return []
    # Older recorded order shipments predate the unified header. Require a
    # positive, effective ship posting; counters and voided links do not count.
    cur.execute('''SELECT sos.id FROM sales_order_shipments sos
      JOIN sales_order_lines sol ON sol.id=sos.sales_order_line_id
      JOIN ledger_current_transactions t ON t.id=sos.transaction_id
      WHERE sol.sales_order_id=%s AND sos.quantity_lb>0
        AND t.type='ship' AND t.effective_status='posted' LIMIT 1''',(order['id'],))
    if cur.fetchone(): return []
    if close_reason=='shipped_not_recorded':
        cutoff=legacy_close_cutoff()
        if cutoff is not None and order['created_at'].astimezone(api.PLANT_TIMEZONE).date()>=cutoff:
            wt.fail(403,'LEGACY_CLOSE_CUTOFF',"This order is too recent for the old closing option. Check the shipping papers and record any missing shipment before closing as shipped.",
                    message_es="Este pedido es demasiado reciente para la opción de cierre anterior. Revisa los documentos y registra el envío que falte antes de cerrar como enviado.")
        return []
    return [{'code':'SHIPMENT_REQUIRED','message':"No shipment is recorded. Check the shipping papers and record the shipment before closing as shipped.",
        "message_es": "No hay un envío registrado. Verifica los documentos y registra el envío antes de cerrar como enviado."}]

def open_missing_photos(cur):
    # Header lock serializes the sweeper with late uploads. Unique index survives
    # repeated sweeps and prevents reopening waived/resolved historical exceptions.
    cur.execute("SELECT id FROM shipments WHERE ticket_id IS NOT NULL AND proof_status='photo_pending' AND proof_due_at<=clock_timestamp() ORDER BY id FOR UPDATE")
    ids=[r[0] if not isinstance(r,dict) else r['id'] for r in cur.fetchall()]
    added=0
    for sid in ids:
        cur.execute('''INSERT INTO exceptions(kind,severity,shipment_id,sales_order_id,ticket_id,receipt_number,owner_actor_id,due_at,detail)
                       SELECT 'BOL_PHOTO_MISSING','warn',s.id,s.sales_order_id,s.ticket_id,t.receipt_number,
                         (SELECT id FROM actors WHERE active AND role='owner' ORDER BY id LIMIT 1),s.proof_due_at,
                         jsonb_build_object('bol_reference',s.bol_reference,'proof_due_at',s.proof_due_at)
                       FROM shipments s JOIN write_tickets t ON t.id=s.ticket_id WHERE s.id=%s AND s.proof_status='photo_pending'
                       ON CONFLICT DO NOTHING''',(sid,));added+=cur.rowcount
    return added

def register_routes(app,api):
    @app.exception_handler(lot_holds.BlockedShipment)
    async def blocked_shipment(request, exc):
        from fastapi.exception_handlers import http_exception_handler
        from starlette.concurrency import run_in_threadpool
        await run_in_threadpool(lot_holds.notify_blocked, api, exc)
        return await http_exception_handler(request, exc)

    @app.get('/ship/lots')
    def shipping_lots(request:Request, product_id:int=Query(...,gt=0), line_id:Optional[int]=Query(None,gt=0),
                      quantity_lb:Optional[float]=Query(None,gt=0,allow_inf_nan=False), _:bool=Depends(api.verify_api_key)):
        actor=wt.identity(api,request)
        permissions.require('ship_order' if line_id else 'ship_bulk',actor)
        with api.get_transaction() as cur:
            p=ticket_actions.product(api,cur,product_id,False)
            if line_id:
                cur.execute('SELECT product_id FROM sales_order_lines WHERE id=%s',(line_id,))
                row=cur.fetchone()
                if not row or row['product_id']!=product_id:
                    wt.fail(404,'LINE_NOT_FOUND','This product does not match the shipment line. Check the order and choose the matching product.',
                            message_es='El producto no coincide con la línea del envío. Revisa el pedido y elige el producto correspondiente.')
            lots=kosher_tiers.sale_lots(cur,product_id,api.available_lots_for_product(cur,product_id,line_id),line_id=line_id)
            choices=[]
            for lot in lots:
                own=min(float(lot['reserved_this_line_lot'] or 0),
                        max(0.0,float(lot['on_hand'])-float(lot['reserved_others_lot'] or 0)))
                available=(own+float(lot['takeable'] or 0)) if line_id else (
                    float(lot['takeable'] or 0) if api._allocations_enforced() else float(lot['on_hand']))
                if available>api.BALANCE_EPSILON:
                    choices.append({'lot_id':lot['lot_id'],'lot_code':lot['lot_code'],'available_lb':available})
            # B54: the supplier lot beside each choice, for display and search only. A lot without
            # one gets no such field; the choices, their order and their pounds are untouched.
            marks=supplier_codes.for_pick_list(cur,[c['lot_id'] for c in choices])
            for choice in choices:
                if choice['lot_id'] in marks: choice['supplier_lot']=marks[choice['lot_id']]
            suggested=[]
            if quantity_lb is not None:
                if line_id:
                    suggested=api._sales_order_ship_plan(cur,product_id,line_id,quantity_lb,lock=False,persist_expired=False)['lots']
                else:
                    suggested=[{'lot_id':r['lot']['lot_id'],'lot_code':r['lot']['lot_code'],'quantity_lb':r['quantity_lb']}
                               for r in api._takeable_deduction_plan(lots,quantity_lb)['lots']]
            # 105: held lots are listed apart, never as a choice, so the form can say why they are missing.
            return {'product_id':product_id,'product':p['name'],'case_size_lb':p.get('case_size_lb'),
                    'lots':choices,'suggested_lots':suggested,'held_lots':lot_holds.held_lots(api,cur,product_id)}

    def prepare(action,req,request,order_id=None):
        actor=wt.identity(api,request);permissions.require(action,actor)
        now=api.get_plant_now();occurred=req.occurred_at or now
        if occurred.tzinfo is None: occurred=occurred.replace(tzinfo=api.PLANT_TIMEZONE)
        timing=permissions.require_backdating(actor,occurred,now)
        payload=wt.json_value(api,req.dict());payload['occurred_at']=occurred.isoformat()
        for field in ('driver_bol_reference', 'driver_bol_attachment_id'):
            if not payload[field]:
                payload.pop(field)
        if payload['paper_type'] is None and not payload['no_paper_number']:
            # Keep legacy API requests and their hashes intact.
            payload.pop('paper_type')
            payload.pop('no_paper_number')
        with api.get_transaction() as cur:
            if action=='ship_order':
                payload['order_id']=order_id
                if req.ship_all:
                    payload['lines']=[{'line_id':r['id'],'quantity_lb':max(0,float(r['quantity_lb'])-float(r['quantity_shipped_lb']))} for r in order_tickets.order_lines(cur,order_id) if r['line_status'] not in ('fulfilled','cancelled')]
                if len({r['line_id'] for r in payload['lines']})!=len(payload['lines']): wt.fail(422,'DUPLICATE_LINE','A shipment line appears twice. Combine its quantities on one line.',
                                                                                                 message_es='Se repite una línea del envío. Suma las cantidades en una sola línea.')
            elif action=='ship_standalone': payload['lines']=[{k:payload.pop(k) for k in ('product_id','lot_id','quantity_lb','lot_allocations')}]
            ctx=validate(api,cur,action,payload,actor)
            if ctx['lot_suggestion']:
                # Issue 490: the lots FL suggested from the pallet label dates stay on the ticket as the line's chosen lots,
                # and the ticket says who chose them. Any other ticket keeps its payload, and its hash, as before.
                for line in payload['lines']:
                    if line['line_id'] in ctx['lot_suggestion']: line['lot_allocations']=ctx['lot_suggestion'][line['line_id']]
                payload['lot_suggestion']={'rule':pallet_lots.RULE,'line_ids':sorted(ctx['lot_suggestion'])}
            late=permissions.late_entry_warning(actor,timing)
            if late: ctx['warnings'].append(late)
            draft=ctx['draft'];draft['entry_timing']=timing
            return wt.issue_ticket(api,cur,actor=actor,action=action,payload=payload,draft=draft,state=ctx['state'],warnings=wt.json_value(api,ctx['warnings']),
                                   blockers=draft['blockers'],client_source=payload['client_source'],event_time=occurred)

    @app.post('/sales/orders/{order_id}/ship/prepare')
    def order(order_id:int,body:OrderShip,request:Request,_:bool=Depends(api.verify_api_key)):
        return prepare('ship_order',body,request,order_id)
    @app.post('/ship/prepare')
    def standalone(body:StandaloneShip,request:Request,_:bool=Depends(api.verify_api_key)):
        return prepare('ship_standalone',body,request)
    @app.post('/ship/bulk/prepare')
    def bulk(body:BulkShip,request:Request,_:bool=Depends(api.verify_api_key)):
        return prepare('ship_bulk',body,request)
