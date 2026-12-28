"""Atomic ADJ/XR/VD receipts and the resolution/void prepare-commit adapters.

Every helper uses the caller's transaction. XR records the exception decision;
resolution_ticket_id continues to identify its fixing posting, such as ADJ.
"""
from typing import Literal, Optional
from fastapi import Depends, Request
from pydantic import BaseModel, Field, field_validator
from psycopg2.extras import Json
import owner_press
import permissions
import exceptions_enforcement as exceptions


def start(api, cur, actor, action, payload, draft=None, state=None, client_source='api', warnings=None):
    import write_tickets as wt
    now = api.get_plant_now()
    payload = wt.json_value(api, {**payload, 'occurred_at': now.isoformat()})
    issued = wt.issue_ticket(api, cur, actor=actor, action=action, payload=payload,
        draft=draft or {}, state=state or {}, warnings=warnings or [], blockers=[], client_source=client_source, event_time=now)
    cur.execute('SELECT * FROM write_tickets WHERE id=%s', (issued['ticket_id'],))
    return cur.fetchone(), issued


def begin(api, cur, action, actor, payload, draft, *, prepared=None):
    import write_tickets as wt
    if prepared is None:
        prepared, _ = start(api, cur, actor, action, payload, draft)
    number = wt.allocate_receipt(cur, action, api.get_plant_now().date())
    return {'ticket_id': prepared['id'], 'receipt_number': number}


def finish(api, cur, receipt, response, result_ref):
    import write_tickets as wt
    response = wt.json_value(api, {'success': True, **response})
    cur.execute("""UPDATE write_tickets SET status='committed',committed_at=clock_timestamp(),
        receipt_number=%s,result_ref=%s,response=%s WHERE id=%s""",
        (receipt['receipt_number'], Json(result_ref), Json(response), receipt['ticket_id']))
    return response


def decision(api, cur, row, actor, kind, *, prepared=None):
    receipt = begin(api, cur, 'resolve_exception', actor,
        {'exception_id': row['id'], 'resolution_kind': kind},
        {'exception_id': row['id'], 'kind': row['kind'], 'resolution_kind': kind}, prepared=prepared)
    # Populate the number before the exception's FK points at it, still uncommitted.
    cur.execute('UPDATE write_tickets SET receipt_number=%s WHERE id=%s',
                (receipt['receipt_number'], receipt['ticket_id']))
    cur.execute('UPDATE exceptions SET resolution_receipt_number=%s WHERE id=%s',
                (receipt['receipt_number'], row['id']))
    return receipt


def record_void(api, cur, transaction_id, event, actor, reason, *, ticket=None):
    cur.execute('SELECT receipt_number FROM transactions WHERE id=%s', (transaction_id,))
    source = cur.fetchone()['receipt_number']
    receipt = begin(api, cur, 'void', actor, {'transaction_id': transaction_id, 'reason': reason},
        {'transaction_id': transaction_id, 'source_receipt_number': source, 'reason': reason}, prepared=ticket)
    note = (ticket.get('payload') or {}).get('note') if ticket else None
    if ticket and ticket['payload'].get('order_review'):
        event['reason'] = reason
    return finish(api, cur, receipt, {**event, **receipt, 'source_receipt_number': source, 'note': note,
        'voided_transaction_id': transaction_id, 'success': True, 'replayed': False},
        {'correction_id': str(event['correction_id']), 'voided_transaction_id': transaction_id,
         'transaction_ids': [], 'lot_ids': []})


def current_actor(cur, actor):
    if actor['id'] is not None and not permissions.name_only(actor):
        cur.execute('SELECT role,active FROM actors WHERE id=%s FOR SHARE', (actor['id'],))
        row = cur.fetchone()
        if not row or not row['active']:
            exceptions.fail(403, 'ACTOR_INACTIVE', 'This account is inactive. Ask the owner to check access.',
                            message_es='Esta cuenta está inactiva. Pide al dueño que revise el acceso.')
        actor = {**actor, 'role': row['role']}
    return actor


def require_void(api, cur, actor, transaction_id):
    actor = current_actor(cur, actor)
    permissions.require('void', actor)
    cur.execute('''SELECT t.effective_status,t.latest_correction_id,r.entered_by_actor_id,r.business_date,
                          r.receipt_number FROM ledger_current_transactions t
                   JOIN transactions r ON r.id=t.id WHERE t.id=%s''', (transaction_id,))
    row = cur.fetchone()
    if not row:
        exceptions.fail(404, 'TRANSACTION_NOT_FOUND', 'FL cannot find this entry. Check the entry number on the receipt.',
                        message_es='FL no encuentra esta entrada. Revisa el número de entrada en el recibo.')
    # A selected owner (091) voids like floor: own posts, same plant day.
    if permissions.role_of(actor) in (permissions.FLOOR, permissions.SELECTED_OWNER, permissions.SELECTED_STAFF) and (
            row['entered_by_actor_id'] != actor['id'] or row['business_date'] != api.get_plant_now().date()):
        exceptions.fail(403, 'VOID_OWNER_REQUIRED', 'Floor staff can void only their own entries from today in New York. Ask the owner to review this receipt.',
                        message_es='El personal de planta solo puede anular sus entradas de hoy según la hora de Nueva York. Pide al dueño que revise el recibo.')
    return row


def correction_actor(cur, actor_id, operator_id):
    if actor_id is None:
        return {'id': None, 'name': operator_id, 'role': None, 'key_kind': 'legacy_ledger'}
    cur.execute('SELECT id,name,role FROM actors WHERE id=%s', (actor_id,))
    row = cur.fetchone()
    return {**dict(row), 'key_kind': 'actor'}


def resolution_state(api, cur, exception_id, actor, body, *, lock=False, client_source=None):
    if lock:
        exceptions.lock_resolution(cur, exception_id)
    row = exceptions._one(cur, exception_id)
    supplement = exceptions.pack_sources.followup(row, body)
    if not supplement:
        exceptions.require_resolution(row, actor, body.resolution_kind, cur)
    press = owner_press.check(cur, row['kind'], body.resolution_kind, body, client_source=client_source)
    exceptions.waiver_reason(row, body.resolution_kind, body.note)
    no_copy = exceptions.no_signed_copy_reason(row, body)
    state = {'status': row['status'], 'detail': row['detail'], 'resolution_kind': row['resolution_kind']}
    draft = {'exception_id': exception_id, 'kind': row['kind'], 'resolution_kind': body.resolution_kind,
             'source_receipt_number': row['receipt_number'], 'note': body.note}
    unknown = exceptions.pack_sources.validate(cur, row, body, actor)
    if unknown:
        draft.update(unknown)
        state.update(unknown)
        if supplement:
            state['previous_review'] = exceptions.pack_sources.latest(cur, exception_id)
    if no_copy:
        draft.update(reason_code=no_copy['reason_code'], reason=no_copy['reason'], reason_es=no_copy['reason_es'])
    if press:
        draft['owner_press'] = press
    if body.resolution_kind == 'counted':
        if body.counted_lb is None:
            exceptions.fail(422, 'COUNT_REQUIRED', 'The physical count is missing. Enter the pounds actually in the lot now.',
                            message_es='Falta el conteo físico. Escribe las libras que hay en el lote ahora.')
        if row['lot_id'] is None:
            exceptions.fail(409, 'LOT_REQUIRED', 'This item has no lot to count. Ask the office to check the entry before counting.',
                            message_es='Este caso no tiene un lote para contar. Pide a la oficina que revise la entrada antes de contar.')
        exceptions.require_own_words(body.note)     # B10: the person's own words
        if lock:
            cur.execute('SELECT id FROM lots WHERE id=%s FOR UPDATE', (row['lot_id'],))
        state['book_before_lb'] = float(api.lot_on_hand(cur, row['lot_id']))
        cur.execute('SELECT p.* FROM products p JOIN lots l ON l.product_id=p.id WHERE l.id=%s', (row['lot_id'],))
        product = cur.fetchone()
        if not product:
            exceptions.fail(409, 'LOT_NOT_FOUND', 'FL cannot find the lot with the shortage. Check the lot number on the original entry.',
                            message_es='FL no encuentra el lote con el faltante. Revisa el número de lote en la entrada original.')
        draft.update(counted_lb=body.counted_lb, book_before_lb=state['book_before_lb'],
                     delta_lb=round(body.counted_lb-state['book_before_lb'], 4))
        draft['correction_review'] = exceptions.correction_review(api, 'adjust', product, draft['delta_lb'],
            book_balance_before=state['book_before_lb'], reason_code='physical_count',
            immediate=exceptions.destination_rules(cur))
        state['correction_review'] = draft['correction_review']
    if body.resolution_kind == exceptions.UNVERIFIED:
        # Note only; nothing posts (owner decision 2026-11-05). Refuse early, not at commit.
        exceptions.require_unverified_close(cur)
        draft.update(verified=False, inventory_changed=False)
    return draft, state


class ResolvePrepare(exceptions.ResolveWithSources):
    client_source: Literal['mcp','dashboard','fl_assistant','api'] = 'dashboard'


class VoidPrepare(BaseModel):
    event_type: Literal['void','restore'] = 'void'
    note: Optional[str] = Field(None, max_length=2000)
    reason: str = Field(min_length=1, max_length=2000)
    client_source: Literal['mcp','dashboard','fl_assistant','api'] = 'dashboard'
    _strip = field_validator('reason')(exceptions._non_blank)
    class Config:
        extra = 'forbid'


def register_routes(app, api):
    import write_tickets as tickets

    @app.post('/exceptions/{exception_id}/resolve/prepare')
    def prepare_resolution(exception_id: int, body: ResolvePrepare, request: Request,
                           _: bool = Depends(api.verify_api_key)):
        actor = tickets.identity(api, request)
        exceptions.require_resolver(actor)   # row check in resolution_state (office: own NO_SIGNED_COPY only)
        with api.get_transaction() as cur:
            actor = current_actor(cur, actor)
            draft, state = resolution_state(api, cur, exception_id, actor, body, client_source=body.client_source)
            # The press choice and the No signed copy reason are in the payload only when given; other payloads keep their shape.
            skipped = {'client_source', 'attachment_id'} | {f for f in (*owner_press.FIELDS, 'reason_code', 'source_version', 'source_exclusions', 'possible_source_lot_ids') if getattr(body, f) is None}
            _, prepared = start(api, cur, actor, 'resolve_exception',
                {'exception_id': exception_id, **body.model_dump(exclude=skipped)},
                draft, state, body.client_source)
            return prepared

    @app.post('/void/{transaction_id}/prepare')
    def prepare_void(transaction_id: int, body: VoidPrepare, request: Request,
                     _: bool = Depends(api.verify_api_key)):
        actor = tickets.identity(api, request)
        with api.get_transaction() as cur:
            actor = current_actor(cur, actor)
            state = require_void(api, cur, actor, transaction_id)
            restore = body.event_type == 'restore'
            if restore and state['effective_status'] != 'voided':
                exceptions.fail(409,'RESTORE_NOT_VOIDED','Only a voided shipment can be restored. Refresh the receipt.',
                                message_es='Solo se puede restaurar un envío anulado. Actualiza el recibo.')
            if not restore and state['effective_status'] == 'voided':
                exceptions.fail(409, 'TRANSACTION_VOIDED', 'This entry has already been voided. Check the receipt history before making another correction.',
                                message_es='Esta entrada ya se anuló. Revisa el historial del recibo antes de hacer otra corrección.')
            import ship_balances
            split = ship_balances.check_void(cur, transaction_id)
            import batch_yield
            batch_yield.refuse_direct_correction(cur, transaction_id, 'void')   # it follows its pack (110)
            import order_shipment_sync as sync
            if split and restore:
                ship_balances.stop('SPLIT_RESTORE','This shipment changed two orders. Review both orders before recording another shipment.',
                                   'Este envío cambió dos pedidos. Revisa ambos antes de registrar otro envío.')
            ctx = sync.context(api, cur, transaction_id, actor=actor, split=split, preview=True, event=body.event_type)
            checked = (ctx or {}).get('review_hash')
            if restore and not checked:
                exceptions.fail(403,'OWNER_SHIPMENT_ONLY','Michael can restore an order shipment here.',
                                message_es='Michael puede restaurar aquí un envío de pedido.')
            if checked and body.client_source in owner_press.ASSISTANT_SOURCES:
                sync.review()
            remaining = None if restore else sync.others(cur,ctx)
            draft = {'transaction_id': transaction_id, 'reason': body.reason, 'note': body.note,
                     'source_receipt_number': state['receipt_number']}
            if split and not split['undone_at']:
                draft['balance_effect'] = ('Withdraw the open balance and return outstanding work to the original short-closed order. Other closures and cancellations stay in place. / '
                                           'Se retirará el saldo abierto y el trabajo pendiente volverá al pedido original cerrado por faltante. Se respetarán otros cierres y cancelaciones.')
            payload = {'transaction_id': transaction_id, 'reason': body.reason, 'note': body.note}
            warnings = [remaining] if remaining else []
            if not restore:
                import void_warning
                later = void_warning.check(api, cur, transaction_id)   # warns only; never refuses (issues 463, 465)
                if later:
                    warnings.append(later)
            if checked:
                payload.update(order_review=checked,event_type=body.event_type)
                draft.pop('reason')
                draft['event_type'] = body.event_type
                warnings.append(ctx['review'])
            _, prepared = start(api,cur,actor,'void',payload,draft,dict(state),body.client_source,warnings)
            return prepared


def commit(api, cur, row, body, actor, request):
    import write_tickets as tickets
    if body.attachment_ref or body.attachment_ids or body.lot_confirmations:
        exceptions.fail(422, 'UNUSED_EVIDENCE', 'The evidence differs from the draft. Prepare a new draft with the correct evidence.',
                        message_es='La evidencia no coincide con el borrador. Prepara otro borrador con la evidencia correcta.')
    actor = current_actor(cur, actor)
    payload = row['payload']
    if row['action'] == 'resolve_exception':
        data = {k:v for k,v in payload.items() if k not in ('exception_id','occurred_at')}
        resolution = exceptions.ResolveWithSources(**data)
        _, state = resolution_state(api, cur, payload['exception_id'], actor, resolution, lock=True,
                                    client_source=row['client_source'])
    else:
        cur.execute('SELECT id FROM transactions WHERE id=%s FOR UPDATE', (payload['transaction_id'],))
        state = dict(require_void(api, cur, actor, payload['transaction_id']))
    if tickets.canonical_hash(tickets.json_value(api, state)) != row['state_hash']:
        exceptions.fail(409, 'TICKET_STALE', 'The entry changed; prepare again before recording.')
    if row['action'] == 'resolve_exception':
        return exceptions.resolve_in_transaction(api, cur, payload['exception_id'], resolution, request, actor, prepared=row)
    event = payload.get('event_type','void')
    reason = payload['reason']
    if payload.get('order_review'):
        reason = (body.correction_reason or '').strip()
        if not any(c.isalnum() for c in reason) or reason == 'data_entry_error':
            exceptions.fail(422,'SHIP_OWNER_REASON','Type your reason for this shipment correction.',
                            message_es='Escribe el motivo de esta corrección del envío.')
        cur.execute('UPDATE write_tickets SET acknowledged=%s WHERE id=%s',
                    (Json(body.acknowledged_warnings),row['id']))
    result = api._append_transaction_correction(cur, payload['transaction_id'], event, reason, None,
        actor['name'], trace_operator_id=actor['name'], entered_by_actor_id=actor['id'], receipt_ticket=row, actor_identity=actor)
    if event=='restore':
        # VD is the correction receipt series. The event and reference identify a restore.
        receipt = begin(api,cur,'void',actor,payload,row['draft'],prepared=row)
        return finish(api,cur,receipt,{**result,**receipt,'success':True,'replayed':False,
            'restored_transaction_id':payload['transaction_id'],'reason':reason,
            'source_receipt_number':state['receipt_number']},
            {'correction_id':result['correction_id'],'restored_transaction_id':payload['transaction_id'],
             'transaction_ids':[],'lot_ids':[]})
    return result
