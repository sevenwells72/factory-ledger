"""Receiving: PO number matching, unmatched deliveries, late links, paperwork photo
(migration 111; plan pull request 2).

Owner decisions:
* 2026-12-10: a delivery is matched to its order by PO number. No match: it is
  saved as unmatched and Luz picks the order. The old "oldest open order of
  this product and supplier" match stops.
* 2026-12-11: at the dock Arturo types the PO number when the BOL shows it, or
  picks from that supplier's open orders (with "none of these"). The match is
  forgiving (spaces, capitals and dashes are ignored); another supplier's PO is
  unmatched. Luz and Michael can link a delivery later and undo a wrong link.
  Receiving is never stopped by any of this.
* 2026-12-11: a BOL photo on every delivery. "No paperwork came": a photo of the
  pallet or label and a note, and Luz is told. If the photo will not upload the
  delivery still saves and a "photo missing" item opens for Arturo with the same
  deadline as shipping's missing signed-BOL photo (23:59 that day); Luz is told.
  2026-12-14: Arturo closes it by attaching the photo; only Michael waives it.
* 2026-12-11: an oats order is marked Regular or Yoshon, for a notice only: when
  it differs from Arturo's choice at the dock, Luz and Michael are told. The
  delivery never changes.

The receive posting (transactions, transaction_lines) is never changed here:
`receive_matches` records how each delivery was matched and its paperwork, and
`receive_order_links` holds late links. An order's received pounds count the
deliveries matched at the dock plus live late links (`received_filter`).

Off until migration 111's marker exists: receiving keeps today's behaviour.
"""
import supplier_joins
import logging
import re
from datetime import datetime, time as day_time

from fastapi import Depends, HTTPException, Query, Request
from psycopg2.extras import Json
from pydantic import BaseModel, Field
from typing import Optional

import permissions
import person_notices
import supplier_codes

logger = logging.getLogger(__name__)

MARKER = '111_receive_po_matching'
MIN_NOTE = 5
EXCEPTION_KIND = 'RECEIVE_PHOTO_MISSING'
PHOTO_KINDS = ('bol', 'lot_tag', 'truck_photo')       # what can close a photo-missing item
LINKERS = ('Luz', 'Michael')
NEW_FIELDS = ('po_number', 'order_id', 'no_order_match', 'no_paperwork_note', 'photo_wont_upload')
ROUTES = frozenset({
    ('GET', '/receive/open-orders'),
    ('GET', '/receive/unmatched'),
    ('GET', '/receive/by-paperwork'),
    ('POST', '/receive/{transaction_id}/link'),
    ('POST', '/receive/links/{link_id}/undo'),
})
WRITE_ROUTES = frozenset(r for r in ROUTES if r[0] == 'POST')


def active(cur):
    cur.execute('SELECT 1 FROM migration_markers WHERE name=%s', (MARKER,))
    return cur.fetchone() is not None


def _fail(status, code, en, es, **extra):
    raise HTTPException(status, {'error_code': code, 'message': en, 'message_es': es, **extra})


def norm_po(text):
    """Forgiving PO number: spaces, dashes and capitals ignored. None when empty."""
    value = re.sub(r'[\s\-‐-―]+', '', str(text or '')).lower()
    return value or None


# SQL twin of norm_po (both sides must agree).
NORM_SQL = "nullif(lower(regexp_replace(coalesce({col}, ''), '[[:space:]\\-‐-―]+', '', 'g')), '')"


def clean(text):
    return ' '.join(str(text or '').split()) or None


def received_filter(cur, t='t', er='er.id'):
    """SQL condition: transaction `t` counts toward order `er` (matched at the dock or
    by a live late link). Before 111 exactly the old condition."""
    if not active(cur):
        return f'{t}.expected_receipt_id = {er}'
    return (f'({t}.expected_receipt_id = {er} OR EXISTS (SELECT 1 FROM receive_order_links rol '
            f'WHERE rol.transaction_id = {t}.id AND rol.expected_receipt_id = {er} AND rol.undone_at IS NULL))')


# ---------------------------------------------------------------------------
# 1. At the dock: which order (receive prepare, re-checked at commit)
# ---------------------------------------------------------------------------
def refuse_before(cur, payload):
    """The new receive fields only work once 111 is applied (the form hides them before)."""
    if any(payload.get(f) not in (None, False, '') for f in NEW_FIELDS) and not active(cur):
        _fail(422, 'RECEIVE_MATCHING_UNAVAILABLE',
              'PO number matching and "No paperwork came" are not switched on yet. Nothing was recorded.',
              'La búsqueda por número de PO y "No llegaron papeles" aún no están activadas. No se registró nada.')


def require_oats_mark(cur):
    if not active(cur):
        _fail(422, 'ORDER_OATS_MARK_UNAVAILABLE', 'Marking a purchase order Regular or Yoshon is not switched on yet.',
              'Marcar un pedido de compra como Regular o Yoshon aún no está activado.')


def check_note(payload):
    note = clean(payload.get('no_paperwork_note'))
    if payload.get('no_paperwork_note') is not None and (not note or len(note) < MIN_NOTE):
        _fail(422, 'NO_PAPERWORK_NOTE_REQUIRED',
              f'"No paperwork came": type what happened (at least {MIN_NOTE} characters). Nothing was recorded.',
              f'"No llegaron papeles": escribe qué pasó (al menos {MIN_NOTE} caracteres). No se registró nada.')
    return note


def po_matches(cur, po, supplier_id, product_id):
    """Open orders of THIS supplier for THIS product whose PO matches, forgiving."""
    key = norm_po(po)
    if not key or supplier_id is None:
        return []
    supplier_joins.query(cur, f'''SELECT id FROM expected_receipts
                    WHERE status='open' AND fl_supplier_id(supplier_id)=%s AND product_id=%s
                      AND {NORM_SQL.format(col='reference_number')} = %s
                    ORDER BY id''', (supplier_id, product_id, key))
    return [r['id'] for r in cur.fetchall()]


def purchase_oats(cur, ids, mark, *, picked=False):
    """Return candidates and an optional mismatched row for the notice only.

    Narrow within a single purchase, never across unrelated orders. Keep the
    original notice-only policy for legacy, independent expected receipts.
    """
    if not mark or not ids:
        return ids, None
    cur.execute("SELECT to_regclass('public.purchase_order_items') AS installed")
    if not cur.fetchone()['installed']:
        return ids, None
    cur.execute("""SELECT purchase_id FROM purchase_order_items
                   WHERE expected_id=ANY(%s)""", (ids,))
    purchases = [r['purchase_id'] for r in cur.fetchall()]
    if len(purchases) != len(ids) or len(set(purchases)) != 1:
        return ids, None
    # For a manual choice even a purchase without a number has a stable identity.
    supplier_joins.query(cur, """SELECT er.id,er.oats_kind FROM purchase_order_items i
        JOIN expected_receipts er ON er.id=i.expected_id
        JOIN expected_receipts chosen ON chosen.id=%s
        WHERE i.purchase_id=%s AND er.product_id=chosen.product_id AND er.status='open'
          AND fl_supplier_id(er.supplier_id)=fl_supplier_id(chosen.supplier_id)
          AND (%s OR er.id=ANY(%s)) ORDER BY er.id""", (ids[0], purchases[0], picked, ids))
    rows = cur.fetchall()
    exact = [r['id'] for r in rows if r['oats_kind'] == mark]
    if exact:
        return exact, None
    if rows and all(r['oats_kind'] for r in rows):
        return [], rows[0]['id']
    return ids, None


def unmatched_oats(cur, payload, how):
    if not payload.get('oats_kind') or how not in ('picked', 'po_number'):
        return None
    ids = ([payload['order_id']] if how == 'picked' else
           po_matches(cur, payload['po_number'], payload['supplier_id'], payload['product_id']))
    return purchase_oats(cur, ids, payload['oats_kind'], picked=how=='picked')[1]


def recheck_po_match(cur, payload, er_id, supplier_id, product_id):
    """At commit: keep a PO match only if it still holds; else the delivery is saved unmatched.

    Locks the matched order first (FOR UPDATE waits for any office edit of it in progress and
    holds it until the posting commits), then looks the PO up again in a new statement, which
    sees every edit committed meanwhile: a changed PO, a close, or a second open order with the
    same PO. Returns the order id, or None (unmatched; Luz is told and links it)."""
    if er_id is None:
        return None
    cur.execute('SELECT id FROM expected_receipts WHERE id=%s FOR UPDATE', (er_id,))
    if not cur.fetchone():
        return None
    ids = po_matches(cur, payload.get('po_number'), supplier_id, product_id)
    return er_id if purchase_oats(cur, ids, payload.get('oats_kind'))[0] == [er_id] else None


def choose(cur, payload, product_id, supplier_id):
    """(expected_receipt_id or None, how). Never the oldest open order.

    A picked order wins; otherwise a typed PO number that matches exactly one open
    order of this supplier for this product; otherwise unmatched."""
    if payload.get('order_id') is not None and payload.get('no_order_match'):
        _fail(422, 'ORDER_CHOICE_AMBIGUOUS', 'Pick a purchase order OR "None of these", not both. Nothing was recorded.',
              'Elige un pedido de compra O "Ninguno de estos", no ambos. No se registró nada.')
    if payload.get('order_id') is not None:
        supplier_joins.query(cur, 'SELECT id,status,product_id,fl_supplier_id(supplier_id) AS supplier_id FROM expected_receipts WHERE id=%s', (payload['order_id'],))
        row = cur.fetchone()
        if not row or row['status'] != 'open' or row['supplier_id'] != supplier_id:
            _fail(422, 'ORDER_NOT_OPEN_FOR_SUPPLIER',
                  'This supplier has no such open purchase order. Pick another or "None of these". Nothing was recorded.',
                  'Este proveedor no tiene ese pedido de compra abierto. Elige otro o "Ninguno de estos". No se registró nada.')
        if row['product_id'] != product_id:
            _fail(422, 'ORDER_PRODUCT_MISMATCH',
                  'That purchase order is for another item. Pick the line for this item, or "None of these". Nothing was recorded.',
                  'Ese pedido de compra es de otro artículo. Elige la línea de este artículo, o "Ninguno de estos". No se registró nada.')
        ids, _ = purchase_oats(cur, [row['id']], payload.get('oats_kind'), picked=True)
        return (ids[0] if len(ids)==1 else None), 'picked'
    # "None of these" is Arturo's explicit choice: it wins over a typed PO (kept as evidence).
    if payload.get('no_order_match'):
        return None, 'none_of_these'
    if clean(payload.get('po_number')):
        found = po_matches(cur, payload['po_number'], supplier_id, product_id)
        found, _ = purchase_oats(cur, found, payload.get('oats_kind'))
        return (found[0] if len(found) == 1 else None), 'po_number'
    return None, 'no_po'


def draft_info(cur, payload, er_id, how, *, oats_kind=None, photos=()):
    """What the draft shows and the plain (never ticked) warnings."""
    po = clean(payload.get('po_number'))
    info = {'how': how, 'po_number': po, 'matched': er_id is not None, 'expected_receipt_id': er_id}
    warnings = []
    notice_id = er_id or unmatched_oats(cur, payload, how)
    if er_id is None:
        if notice_id:
            en = 'No open line has this oats mark. FL will save the delivery unmatched and leave the other line open.'
            es = 'Ninguna línea abierta tiene esta marca de avena. FL guardará la entrega sin vincular y dejará abierta la otra línea.'
        elif how == 'po_number':
            en = (f'No open purchase order of this supplier for this item has PO {po}. FL will save the delivery as '
                  'unmatched and tell Luz; she links it to its purchase order.')
            es = (f'Ningún pedido de compra abierto de este proveedor para este artículo tiene el PO {po}. FL guardará la '
                  'entrega sin vincular y avisará a Luz para que la vincule al pedido de compra.')
        else:
            en = 'No purchase order chosen. FL will save the delivery as unmatched and tell Luz; she links it to its purchase order.'
            es = 'No se eligió pedido de compra. FL guardará la entrega sin vincular y avisará a Luz para que la vincule al pedido de compra.'
        warnings.append({'code': 'DELIVERY_UNMATCHED', 'message': en, 'message_es': es, 'requires_ack': False})
    if notice_id:
        cur.execute('SELECT oats_kind FROM expected_receipts WHERE id=%s', (notice_id,))
        row = cur.fetchone()
        marked = row and row.get('oats_kind')
        if marked and oats_kind and marked != oats_kind:
            warnings.append({'code': 'ORDER_OATS_DIFFERENT', 'requires_ack': False,
                             'message': f'The purchase order says {_oats(marked)}; the delivery says {_oats(oats_kind)}. FL keeps the '
                                        'choice and tells Luz and Michael.',
                             'message_es': f'El pedido de compra dice {_oats(marked)}; la entrega dice {_oats(oats_kind)}. FL guarda la '
                                           'elección y avisa a Luz y a Michael.'})
    note = clean(payload.get('no_paperwork_note'))
    has_bol = any(_image(p) and p.get('kind') == 'bol' for p in photos)
    has_photo = any(_image(p) for p in photos)
    if (note and not has_photo) or (not note and not has_bol):
        en = ('No photo attached. Add the photo of the BOL (or, with "No paperwork came", of the pallet or label). '
              'If it will not upload, FL still saves the delivery and opens a "photo missing" item for you, due by '
              '23:59 today; Luz is told.')
        es = ('Sin foto. Agrega la foto del BOL (o, con "No llegaron papeles", de la tarima o la etiqueta). Si no '
              'sube, FL guarda la entrega igual y abre un pendiente de "falta foto" para ti, para las 23:59 de hoy; '
              'se avisa a Luz.')
        warnings.append({'code': 'RECEIVE_PHOTO_REQUIRED', 'message': en, 'message_es': es, 'requires_ack': False})
    info['paperwork'] = 'no_paperwork' if note else ('bol_photo' if has_bol else 'photo_missing')
    info['no_paperwork_note'] = note
    return info, warnings


def _image(photo):
    return (photo.get('content_type') or '').startswith('image/')


def _oats(kind):
    return {'regular': 'Regular', 'yoshon': 'Yoshon'}.get(kind, kind or '')


# ---------------------------------------------------------------------------
# 2. After the receive posting (same transaction)
# ---------------------------------------------------------------------------
def _due(occurred_at, api):
    """Shipping's deadline for a missing signed-BOL photo: 23:59 plant time that day."""
    day = occurred_at.astimezone(api.PLANT_TIMEZONE).date()
    return datetime.combine(day, day_time(23, 59), api.PLANT_TIMEZONE)


def after_receive(api, cur, *, transaction_id, ticket_id, receipt_number, product, supplier_id, payload,
                  er_id, how, photos, actor_id, occurred_at, lot_code=None, shared=False, dashboard=False, delivery_match=None):
    """Record the match and paperwork; open the photo-missing item; tell Luz (and Michael).
    Runs in the posting transaction. Notices never undo the save (person_notices.notify)."""
    note = clean(payload.get('no_paperwork_note'))
    has_bol = any(_image(p) and p.get('kind') == 'bol' for p in photos)
    has_photo = any(_image(p) for p in photos)
    paperwork = 'no_paperwork' if note else ('bol_photo' if has_bol else 'photo_missing')
    missing = (not has_photo) if note else (not has_bol)
    # The dashboard can replace its photo at Record, and an order may have closed since Prepare.
    if dashboard and er_id is None and missing and not payload.get('photo_wont_upload'):
        _fail(422, 'RECEIVE_PHOTO_REQUIRED',
              'Attach the delivery photo or select “The photo will not upload” on the form.',
              'Adjunta la foto de entrega o marca “La foto no sube” en el formulario.')
    po = clean(payload.get('po_number'))
    oats_kind = payload.get('oats_kind')
    cur.execute('''INSERT INTO receive_matches(transaction_id,ticket_id,product_id,supplier_id,po_number,po_number_norm,
                                                match_how,expected_receipt_id,paperwork,no_paperwork_note,oats_kind,
                                                entered_by_actor_id)
                   VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s)''',
                (transaction_id, ticket_id, product['id'], supplier_id, po[:100] if po else None, norm_po(po), how,
                 er_id, paperwork, note, oats_kind, actor_id))
    cur.execute('SELECT name FROM suppliers WHERE id=%s', (supplier_id,)) if supplier_id else None
    supplier = (cur.fetchone() or {}).get('name') if supplier_id else None
    what = f"{product['name']} from {supplier or 'unknown supplier'}" + (f', receipt {receipt_number}' if receipt_number else '')
    que = f"{product['name']} de {supplier or 'proveedor desconocido'}" + (f', recibo {receipt_number}' if receipt_number else '')
    result = {'order_match': {'how': how, 'po_number': po, 'matched': er_id is not None, 'expected_receipt_id': er_id},
              'paperwork': paperwork, 'no_paperwork_note': note, 'photo_missing_exception_id': None}
    receipt_link = f'receipt.html?number={receipt_number}' if receipt_number else 'unmatched-deliveries.html'
    if missing and not shared:
        owner = actor_id if person_notices.name_of(cur, actor_id) else (
            person_notices.recipient_actor(cur, 'Arturo') or actor_id)
        due = _due(occurred_at, api)
        cur.execute('''INSERT INTO exceptions(kind,severity,product_id,transaction_id,ticket_id,receipt_number,
                                              owner_actor_id,due_at,detail)
                       VALUES (%s,'warn',%s,%s,%s,%s,%s,%s,%s) ON CONFLICT DO NOTHING RETURNING id''',
                    (EXCEPTION_KIND, product['id'], transaction_id, ticket_id, receipt_number, owner, due,
                     Json({'bol_reference': payload.get('bol_reference'), 'no_paperwork': bool(note),
                           'lot_code': lot_code, 'due_at': due.isoformat(),
                           'message': f'Delivery saved without its photo: {what}. Attach the photo by 23:59.',
                           'message_es': f'Entrega guardada sin su foto: {que}. Adjunta la foto antes de las 23:59.'})))
        row = cur.fetchone()
        result['photo_missing_exception_id'] = row['id'] if row else None
        result['photo_due_at'] = due.isoformat()
        to = ['Luz'] + ([person_notices.name_of(cur, owner)] if person_notices.name_of(cur, owner) else [])
        person_notices.notify(api, cur, to=to, kind='receive_photo_missing',
                              source_key=f'receive_photo_missing:{transaction_id}',
                              subject=f'Photo missing on a delivery: {what}',
                              body=(f'A delivery was saved without its photo: {what}. '
                                    f'The photo is due by 23:59 today; it is on the review list until it is attached.'),
                              subject_es=f'Falta la foto de una entrega: {que}',
                              body_es=(f'Se guardó una entrega sin su foto: {que}. La foto debe adjuntarse antes de '
                                       'las 23:59 de hoy; queda en la lista de revisión hasta que se adjunte.'),
                              link='exceptions.html')
    if note and not shared:
        person_notices.notify(api, cur, to=['Luz'], kind='no_paperwork', source_key=f'no_paperwork:{transaction_id}',
                              subject=f'No paperwork came with a delivery: {what}',
                              body=f'No paperwork came with this delivery: {what}. What happened: {note}',
                              subject_es=f'No llegaron papeles con una entrega: {que}',
                              body_es=f'No llegaron papeles con esta entrega: {que}. Qué pasó: {note}',
                              link=receipt_link)
    if er_id is None and delivery_match is None:
        photo_en = 'Photo due by 23:59.' if missing else 'Open the receipt to see the photo.'
        photo_es = 'Falta la foto para las 23:59.' if missing else 'Abre el recibo para ver la foto.'
        said = f'PO typed: {po}. ' if po else ''
        dicho = f'PO escrito: {po}. ' if po else ''
        person_notices.notify(api, cur, to=['Luz'], kind='unmatched_delivery',
                              source_key=f'unmatched_delivery:{transaction_id}',
                              subject=f'Delivery not matched to a purchase order: {what}',
                              body=f'{said}This delivery is saved and usable, but not linked to a purchase order. '
                                   f'Lot {lot_code}. {photo_en} Link it on the Unmatched deliveries page.',
                              subject_es=f'Entrega sin pedido de compra: {que}',
                              body_es=f'{dicho}Esta entrega está guardada y se puede usar, pero no está vinculada a '
                                      f'un pedido de compra. Lote {lot_code}. {photo_es} Vincúlala en la página Entregas sin pedido.',
                              link='unmatched-deliveries.html' if missing else receipt_link)
    notice_id = er_id or (delivery_match[2] if delivery_match else unmatched_oats(cur, payload, how))
    if notice_id:
        oats_notice(api, cur, notice_id, oats_kind, transaction_id, what, que)
    return result


def oats_notice(api, cur, er_id, oats_kind, transaction_id, what, que):
    """Order marked Regular/Yoshon differs from the dock choice: tell Luz and Michael."""
    if not oats_kind:
        return
    cur.execute('SELECT oats_kind,reference_number FROM expected_receipts WHERE id=%s', (er_id,))
    row = cur.fetchone()
    if not row or not row['oats_kind'] or row['oats_kind'] == oats_kind:
        return
    ref = row['reference_number'] or f'#{er_id}'
    person_notices.notify(api, cur, to=['Luz', 'Michael'], kind='order_oats_mismatch',
                          source_key=f'order_oats_mismatch:{transaction_id}:{er_id}',
                          subject=f'Oats purchase order {ref} says {_oats(row["oats_kind"])}, received as {_oats(oats_kind)}',
                          body=(f'{what}: the purchase order {ref} is marked {_oats(row["oats_kind"])}; at the dock it was '
                                f'received as {_oats(oats_kind)}. Check with the supplier.'),
                          subject_es=f'El pedido de compra de avena {ref} dice {_oats(row["oats_kind"])}, recibido como {_oats(oats_kind)}',
                          body_es=(f'{que}: el pedido de compra {ref} está marcado {_oats(row["oats_kind"])}; en el muelle se '
                                   f'recibió como {_oats(oats_kind)}. Verifica con el proveedor.'),
                          link='unmatched-deliveries.html')


def attach_missing_photo(api, cur, row, ref, actor):
    """Close a RECEIVE_PHOTO_MISSING item with the photo (any person who may resolve it;
    the waiver without a photo stays Michael's). The photo joins the delivery's receipt."""
    import attachments
    if not ref:
        _fail(422, 'PHOTO_REQUIRED', 'Upload and attach the photo of the BOL (or of the pallet or label).',
              'Sube y adjunta la foto del BOL (o de la tarima o la etiqueta).')
    # An ordinary delivery needs the BOL itself, as at the dock; a recorded "No paperwork came"
    # delivery is closed with the pallet or label photo.
    detail = row.get('detail') or {}
    kinds = PHOTO_KINDS if detail.get('no_paperwork') else ('bol',)
    photo = attachments.verified(cur, ref, actor, ticket_id=row['ticket_id'], kinds=kinds, claim=True)
    if not (photo['content_type'] or '').startswith('image/'):
        _fail(422, 'ATTACHMENT_KIND_INVALID', 'This entry requires a photo. Upload a picture of the requested document or label.', 'Esta entrada requiere una foto. Sube una imagen del documento o la etiqueta que se pide.')
    if photo.get('shipment_id') is not None or (photo.get('transaction_id') not in (None, row['transaction_id'])):
        _fail(422, 'ATTACHMENT_WRONG_CONTEXT', 'This photo belongs to another entry. Upload the photo for this delivery.', 'Esta foto pertenece a otra entrada. Sube la foto de esta entrega.')
    attachments.load(api, photo)
    cur.execute('UPDATE attachments SET transaction_id=%s WHERE id=%s', (row['transaction_id'], photo['id']))
    import receive_delivery
    transactions = [row['transaction_id']]
    if receive_delivery.installed(cur):
        cur.execute('''SELECT sibling.transaction_id FROM receive_delivery_items owner
                       JOIN receive_delivery_items sibling USING (delivery_id)
                       WHERE owner.transaction_id=%s''', (row['transaction_id'],))
        transactions = [item['transaction_id'] for item in cur.fetchall()] or transactions
    cur.execute('''SELECT 1 FROM receive_matches m JOIN ledger_current_transactions t ON t.id=m.transaction_id
                   WHERE m.transaction_id=ANY(%s) AND m.expected_receipt_id IS NULL AND t.effective_status='posted'
                   AND NOT EXISTS (SELECT 1 FROM receive_order_links l
                                   WHERE l.transaction_id=m.transaction_id AND l.undone_at IS NULL)''',
                (transactions,))
    if cur.fetchone() and row.get('receipt_number'):
        number = row['receipt_number']
        person_notices.notify(api, cur, to=['Luz'], kind='unmatched_delivery',
                              source_key=f"unmatched_photo:{row['transaction_id']}",
                              subject=f'Delivery photo added to {number}',
                              body='Open the receipt to see the photo. Link the purchase order on Unmatched deliveries.',
                              subject_es=f'Foto de entrega agregada a {number}',
                              body_es='Abre el recibo para ver la foto. Vincula el pedido de compra en Entregas sin pedido.',
                              link=f'receipt.html?number={number}')
    return dict(attachments.public(photo), transaction_id=row['transaction_id'])


# ---------------------------------------------------------------------------
# 3. Late links (Luz or Michael)
# ---------------------------------------------------------------------------
def _may_link(cur, me):
    if permissions.role_of(me) in (permissions.OWNER, permissions.SELECTED_OWNER):
        return True
    return person_notices.name_of(cur, me.get('id')) in LINKERS


def _received(api, cur, er_id):
    cur.execute(f'''SELECT COALESCE(SUM(tl.quantity_lb),0) AS received
                    FROM transactions t
                    JOIN ledger_current_transactions ct ON ct.id=t.id AND ct.effective_status='posted'
                    JOIN ledger_current_transaction_lines tl ON tl.transaction_id=t.id
                    WHERE {received_filter(cur, er='%(er)s')}''', {'er': er_id})
    return float(cur.fetchone()['received'] or 0)


def link(api, cur, transaction_id, er_id, me, note=None):
    cur.execute('SELECT * FROM receive_matches WHERE transaction_id=%s FOR UPDATE', (transaction_id,))
    match = cur.fetchone()
    if not match:
        _fail(404, 'DELIVERY_NOT_FOUND', 'No delivery in PO matching has that number. Check the number on the delivery receipt.',
              'Ninguna entrega del sistema de vinculación tiene ese número. Revisa el número en el recibo de entrega.')
    cur.execute('''SELECT ct.effective_status FROM ledger_current_transactions ct WHERE ct.id=%s''', (transaction_id,))
    status = cur.fetchone()
    if not status or status['effective_status'] != 'posted':
        _fail(409, 'DELIVERY_VOIDED', 'This delivery was voided. Check its receipt and choose the current delivery.',
              'Esta entrega se anuló. Revisa el recibo y elige la entrega vigente.')
    if match['expected_receipt_id'] is not None:
        _fail(409, 'DELIVERY_ALREADY_MATCHED', 'This delivery was matched at receiving. Check the purchase order on the delivery receipt.',
              'Esta entrega ya se vinculó al recibirla. Revisa el pedido de compra en el recibo de entrega.')
    cur.execute('SELECT id FROM receive_order_links WHERE transaction_id=%s AND undone_at IS NULL FOR UPDATE',
                (transaction_id,))
    if cur.fetchone():
        _fail(409, 'DELIVERY_ALREADY_LINKED', 'This delivery is already linked. Undo that link first.',
              'Esta entrega ya está vinculada. Deshaz ese vínculo primero.')
    cur.execute('SELECT * FROM expected_receipts WHERE id=%s FOR UPDATE', (er_id,))
    order = cur.fetchone()
    # Owner decision 2026-12-15: an open order, or one already closed (it stays closed).
    # A cancelled order never takes a delivery.
    if not order or order['status'] not in ('open', 'closed'):
        _fail(409, 'EXPECTED_RECEIPT_NOT_OPEN', 'Link only to an open or closed purchase order, not a cancelled one.',
              'Vincula solo a un pedido de compra abierto o cerrado, no a uno cancelado.')
    was_closed = order['status'] == 'closed'
    if supplier_joins.current(cur, order['supplier_id']) != supplier_joins.current(cur, match['supplier_id']):
        _fail(422, 'ORDER_OTHER_SUPPLIER', 'The purchase order is for another supplier. Choose an order from the supplier on this delivery.',
              'El pedido de compra es de otro proveedor. Elige un pedido del proveedor de esta entrega.')
    if order['product_id'] != match['product_id']:
        _fail(422, 'ORDER_PRODUCT_MISMATCH', 'The purchase order is for another item. Choose an order for the product received.', 'El pedido de compra es de otro artículo. Elige un pedido del producto recibido.')
    cur.execute('''INSERT INTO receive_order_links(transaction_id,expected_receipt_id,linked_by_actor_id,link_note,
                                                    order_was_closed)
                   VALUES (%s,%s,%s,%s,%s) RETURNING id,linked_at''',
                (transaction_id, er_id, me['id'], clean(note), was_closed))
    row = cur.fetchone()
    settled = api.settle_expected_receipt(cur, er_id)   # a closed order is only counted, never changed
    if settled['auto_closed']:
        cur.execute('UPDATE receive_order_links SET closed_order=true WHERE id=%s', (row['id'],))
    cur.execute('SELECT name FROM products WHERE id=%s', (match['product_id'],))
    product = cur.fetchone()['name']
    oats_notice(api, cur, er_id, match['oats_kind'], transaction_id, product, product)
    return {'link_id': row['id'], 'transaction_id': transaction_id, 'expected_receipt_id': er_id,
            'linked_at': row['linked_at'].isoformat(), 'order_was_closed': was_closed, 'order': settled}


def undo(api, cur, link_id, me, note):
    note = clean(note)
    if not note or len(note) < MIN_NOTE:
        _fail(422, 'UNDO_NOTE_REQUIRED', f'Type why the link was wrong (at least {MIN_NOTE} characters).',
              f'Escribe por qué el vínculo estaba mal (al menos {MIN_NOTE} caracteres).')
    cur.execute('SELECT * FROM receive_order_links WHERE id=%s FOR UPDATE', (link_id,))
    row = cur.fetchone()
    if not row:
        _fail(404, 'LINK_NOT_FOUND', 'FL cannot find this link. Refresh the delivery list and check the purchase order number.', 'FL no encuentra el vínculo. Actualiza la lista de entregas y revisa el número de pedido de compra.')
    if row['undone_at'] is not None:
        _fail(409, 'LINK_ALREADY_UNDONE', 'This link was already removed. Refresh the delivery list to see the current purchase order.', 'Ya se quitó el vínculo. Actualiza la lista de entregas para ver el pedido de compra actual.')
    cur.execute('SELECT id,status,expected_qty,auto_closed_at FROM expected_receipts WHERE id=%s FOR UPDATE',
                (row['expected_receipt_id'],))
    order = cur.fetchone()
    cur.execute('''UPDATE receive_order_links SET undone_at=clock_timestamp(),undone_by_actor_id=%s,undo_note=%s
                   WHERE id=%s''', (me['id'], note, link_id))
    received = _received(api, cur, order['id'])
    reopened = False
    # Reopen an order FL closed itself (whichever delivery or link closed it), once it is short
    # again. An order Luz closed or cancelled by hand stays as she left it.
    if (not row['order_was_closed'] and order['status'] == 'closed' and order['auto_closed_at'] is not None
            and received + api.BALANCE_EPSILON < float(order['expected_qty'])):
        cur.execute("UPDATE expected_receipts SET status='open',auto_closed_at=NULL,updated_at=clock_timestamp() "
                    "WHERE id=%s", (order['id'],))
        cur.execute('UPDATE receive_order_links SET reopened_order=true WHERE id=%s', (link_id,))
        reopened = True
    return {'link_id': link_id, 'undone': True, 'transaction_id': row['transaction_id'],
            'expected_receipt_id': order['id'], 'received_qty': received, 'order_reopened': reopened}


# ---------------------------------------------------------------------------
# 4. Lists
# ---------------------------------------------------------------------------
def open_orders(cur, supplier_id, product_id=None, *, closed=False):
    """All open orders for the product, supplier or both, without a cap.
    Only the supplier-specific late-link list also asks for closed orders."""
    if supplier_id is None and (product_id is None or closed):
        return []
    params = []
    extra = ''
    if supplier_id is not None:
        extra += ' AND s.id=%s'
        params.append(supplier_id)
    if product_id is not None:
        extra += ' AND er.product_id=%s'
        params.append(product_id)
    if closed:
        return _orders(cur, extra, params, "er.status='closed'",
                       'ORDER BY er.updated_at DESC NULLS LAST, er.id DESC')
    return _orders(cur, extra, params, "er.status='open'", 'ORDER BY er.expected_date NULLS LAST, er.id')


def link_choices(cur, supplier_id, product_id):
    return open_orders(cur, supplier_id, product_id) + open_orders(cur, supplier_id, product_id, closed=True)


def _orders(cur, extra, params, status_sql, order_sql):
    supplier_joins.query(cur, f'''SELECT er.id,er.product_id,p.name AS product_name,er.reference_number,er.expected_qty,
                           er.expected_date,er.oats_kind,er.status,s.id AS supplier_id,s.name AS supplier_name,
                           (p.uom='each' OR p.type IN ('packaging','consumable')) AS each,
                           COALESCE((SELECT SUM(tl.quantity_lb) FROM transactions t
                                     JOIN ledger_current_transactions ct ON ct.id=t.id AND ct.effective_status='posted'
                                     JOIN ledger_current_transaction_lines tl ON tl.transaction_id=t.id
                                     WHERE {received_filter(cur)}),0) AS received_qty
                    FROM expected_receipts er JOIN products p ON p.id=er.product_id
                    JOIN suppliers s ON s.id=fl_supplier_id(er.supplier_id)
                    WHERE {status_sql}{extra}
                    {order_sql}''', params)
    return [_order(r) for r in cur.fetchall()]


def _order(r):
    expected, received = float(r['expected_qty']), float(r['received_qty'] or 0)
    return {**({'each': True} if r.get('each') else {}), 'id': r['id'], 'product_id': r['product_id'], 'product_name': r['product_name'],
            'supplier_id': r['supplier_id'], 'supplier_name': r['supplier_name'],
            'reference_number': r['reference_number'], 'expected_qty': expected, 'received_qty': received,
            'remaining': max(expected - received, 0.0),
            'expected_date': r['expected_date'].isoformat() if r['expected_date'] else None,
            'oats_kind': r['oats_kind'], 'status': r['status']}


def unmatched(cur, limit=200):
    """Posted deliveries with no order: not matched at the dock and no live late link."""
    supplier_joins.query(cur, '''SELECT m.*, fl_supplier_id(m.supplier_id) AS current_id, t.receipt_number, t.bol_reference, t.occurred_at, ct.effective_status,
                          p.name AS product_name, s.name AS supplier_name,
                          (SELECT SUM(tl.quantity_lb) FROM ledger_current_transaction_lines tl
                            WHERE tl.transaction_id=t.id) AS quantity_lb,
                          (SELECT MIN(l.lot_code) FROM ledger_current_transaction_lines tl JOIN lots l ON l.id=tl.lot_id
                            WHERE tl.transaction_id=t.id) AS lot_code
                   FROM receive_matches m
                   JOIN transactions t ON t.id=m.transaction_id
                   JOIN ledger_current_transactions ct ON ct.id=t.id AND ct.effective_status='posted'
                   JOIN products p ON p.id=m.product_id
                   LEFT JOIN suppliers s ON s.id=fl_supplier_id(m.supplier_id)
                   WHERE m.expected_receipt_id IS NULL
                     AND NOT EXISTS (SELECT 1 FROM receive_order_links l
                                     WHERE l.transaction_id=m.transaction_id AND l.undone_at IS NULL)
                   ORDER BY m.created_at DESC, m.transaction_id DESC LIMIT %s''', (limit,))
    rows = cur.fetchall()
    out = []
    for r in rows:
        out.append({'transaction_id': r['transaction_id'], 'receipt_number': r['receipt_number'],
                    'product_id': r['product_id'], 'product_name': r['product_name'],
                    'supplier_id': r['current_id'], 'supplier_name': r['supplier_name'],
                    'po_number': r['po_number'], 'match_how': r['match_how'], 'paperwork': r['paperwork'],
                    'no_paperwork_note': r['no_paperwork_note'], 'oats_kind': r['oats_kind'],
                    'bol_reference': r['bol_reference'], 'lot_code': r['lot_code'],
                    'quantity_lb': float(r['quantity_lb'] or 0),
                    'occurred_at': r['occurred_at'].isoformat() if r['occurred_at'] else None,
                    'orders': link_choices(cur, r['current_id'], r['product_id']) if r['supplier_id'] else []})
    return out


FOUND_LIMIT = 25


def _squeezed(column):
    return f"regexp_replace(upper(COALESCE({column},'')),'[^[:alnum:]]','','g')"


def by_paperwork(cur, number):
    """Past deliveries whose BOL, PO or order number holds this number (card B38), newest first.
    Spaces, dashes and capitals are ignored. Voided deliveries are left out. Works before 111 too:
    then only the BOL and the linked order's number are read."""
    wanted = re.sub(r'[\W_]', '', (number or '').upper())
    if len(wanted) < 3:
        _fail(422, 'PAPERWORK_NUMBER_TOO_SHORT', 'Type at least 3 letters or numbers.',
              'Escribe al menos 3 letras o números.')
    on = active(cur)
    po = 'm.po_number' if on else 'NULL::text'
    links = ('''LEFT JOIN receive_matches m ON m.transaction_id=t.id
                LEFT JOIN receive_order_links rol ON rol.transaction_id=t.id AND rol.undone_at IS NULL''' if on else '')
    order = 'COALESCE(rol.expected_receipt_id, t.expected_receipt_id)' if on else 't.expected_receipt_id'
    supplier_joins.query(cur, f'''SELECT DISTINCT ON (t.id) t.id, t.receipt_number, t.bol_reference, t.business_date, t.shipper_name,
                           s.name AS supplier_name, {po} AS po_number, er.reference_number
                    FROM transactions t
                    JOIN ledger_current_transactions ct ON ct.id=t.id AND ct.effective_status='posted'
                    LEFT JOIN suppliers s ON s.id=fl_supplier_id(t.supplier_id)
                    {links}
                    LEFT JOIN expected_receipts er ON er.id={order}
                    WHERE t.type='receive'
                      AND (strpos({_squeezed('t.bol_reference')},%(n)s)>0 OR strpos({_squeezed(po)},%(n)s)>0
                           OR strpos({_squeezed('er.reference_number')},%(n)s)>0)
                    ORDER BY t.id DESC LIMIT %(limit)s''', {'n': wanted, 'limit': FOUND_LIMIT + 1})
    rows = cur.fetchall()
    more, rows = len(rows) > FOUND_LIMIT, rows[:FOUND_LIMIT]
    lines = {}
    if rows:
        cur.execute('''SELECT tl.transaction_id, tl.lot_id, p.name AS product_name, l.lot_code, l.supplier_lot_code,
                              SUM(tl.quantity_lb) AS quantity_lb
                       FROM ledger_current_transaction_lines tl JOIN products p ON p.id=tl.product_id
                       LEFT JOIN lots l ON l.id=tl.lot_id
                       WHERE tl.transaction_id=ANY(%s)
                       GROUP BY tl.transaction_id, tl.lot_id, p.name, l.lot_code, l.supplier_lot_code
                       ORDER BY tl.transaction_id, tl.lot_id''', ([r['id'] for r in rows],))
        for line in cur.fetchall():
            lines.setdefault(line['transaction_id'], []).append(line)
    several = supplier_codes.by_lot(cur, [l['lot_id'] for group in lines.values() for l in group])
    out = []
    for r in rows:
        for line in lines.get(r['id'], []):
            own = (line['supplier_lot_code'] or '').strip()
            codes = ([] if supplier_codes.missing(own) else [own])
            codes += [c for c in several.get(line['lot_id'], []) if c.casefold() != own.casefold()]
            out.append({'transaction_id': r['id'], 'receipt_number': r['receipt_number'],
                        'received_on': r['business_date'].isoformat() if r['business_date'] else None,
                        'product_name': line['product_name'], 'quantity_lb': float(line['quantity_lb'] or 0),
                        'supplier_name': r['supplier_name'] or r['shipper_name'],
                        'bol_reference': r['bol_reference'], 'po_number': r['po_number'] or r['reference_number'],
                        'lot_code': line['lot_code'], 'supplier_lots': codes})
    return {'deliveries': out, 'more': more}


def recent_links(cur, limit=50):
    supplier_joins.query(cur, '''SELECT l.*, t.receipt_number, p.name AS product_name, s.name AS supplier_name,
                          er.reference_number, a.name AS linked_by, b.name AS undone_by
                   FROM receive_order_links l
                   JOIN receive_matches m ON m.transaction_id=l.transaction_id
                   JOIN transactions t ON t.id=l.transaction_id
                   JOIN products p ON p.id=m.product_id
                   LEFT JOIN suppliers s ON s.id=fl_supplier_id(m.supplier_id)
                   JOIN expected_receipts er ON er.id=l.expected_receipt_id
                   LEFT JOIN actors a ON a.id=l.linked_by_actor_id
                   LEFT JOIN actors b ON b.id=l.undone_by_actor_id
                   ORDER BY l.id DESC LIMIT %s''', (limit,))
    return [{'link_id': r['id'], 'transaction_id': r['transaction_id'], 'receipt_number': r['receipt_number'],
             'product_name': r['product_name'], 'supplier_name': r['supplier_name'],
             'expected_receipt_id': r['expected_receipt_id'], 'reference_number': r['reference_number'],
             'linked_by': r['linked_by'], 'linked_at': r['linked_at'].isoformat(), 'link_note': r['link_note'],
             'undone': r['undone_at'] is not None,
             'undone_at': r['undone_at'].isoformat() if r['undone_at'] else None,
             'undone_by': r['undone_by'], 'undo_note': r['undo_note'],
             'closed_order': r['closed_order'], 'reopened_order': r['reopened_order'],
             'order_was_closed': r['order_was_closed']} for r in cur.fetchall()]


# ---------------------------------------------------------------------------
# 5. Routes
# ---------------------------------------------------------------------------
class LinkRequest(BaseModel):
    expected_receipt_id: int = Field(gt=0)
    note: Optional[str] = Field(None, max_length=1000)


class UndoRequest(BaseModel):
    note: str = Field(min_length=1, max_length=1000)


def _me(api, request):
    me = api._actor_identity(request)
    if me.get('id') is None:
        _fail(403, 'ACTOR_REQUIRED', 'Choose your name first.', 'Primero elige tu nombre.')
    return me


def _off():
    return {'available': False, 'message': 'PO number matching is not switched on yet.',
            'message_es': 'La búsqueda por número de PO aún no está activada.'}


def register_routes(app, api):
    @app.get('/receive/open-orders')
    def receive_open_orders(request: Request, supplier_id: Optional[int] = Query(None, gt=0),
                            product_id: Optional[int] = Query(None, gt=0), _: bool = Depends(api.verify_api_key)):
        _me(api, request)
        if supplier_id is None and product_id is None:
            _fail(422, 'ORDER_FILTER_REQUIRED', 'Choose a product or supplier.', 'Elige un producto o proveedor.')
        with api.get_transaction() as cur:
            import receive_delivery
            delivery_available=receive_delivery.active(cur)
            if not active(cur):
                return dict(_off(), orders=[],delivery_available=delivery_available)
            return {'available': True, 'orders': open_orders(cur, supplier_id, product_id),
                    'delivery_available':delivery_available}

    # Left out of the published API description: the Receive screen is its only reader.
    @app.get('/receive/by-paperwork', include_in_schema=False)
    def receive_by_paperwork(request: Request, number: str = Query(..., max_length=100),
                             _: bool = Depends(api.verify_api_key)):
        _me(api, request)
        with api.get_transaction() as cur:
            return by_paperwork(cur, number)

    @app.get('/receive/unmatched')
    def receive_unmatched(request: Request, _: bool = Depends(api.verify_api_key)):
        me = _me(api, request)
        with api.get_transaction() as cur:
            if not active(cur):
                return dict(_off(), deliveries=[], links=[], can_link=False)
            return {'available': True, 'deliveries': unmatched(cur), 'links': recent_links(cur),
                    'can_link': _may_link(cur, me)}

    def _write(request, fn):
        me = _me(api, request)
        with api.get_transaction() as cur:
            if not active(cur):
                _fail(409, 'RECEIVE_MATCHING_UNAVAILABLE', 'PO matching is unavailable. Keep the paperwork and ask the office to check the delivery.',
                      'No se pueden vincular pedidos de compra ahora. Conserva los documentos y pide a la oficina que revise la entrega.')
            if not _may_link(cur, me):
                _fail(403, 'LUZ_OR_MICHAEL_ONLY', 'Only Luz or Michael link deliveries to purchase orders.',
                      'Solo Luz o Michael vinculan entregas a pedidos de compra.')
            result = fn(cur, me)
            api._record_actor_write(cur, request, 'receive_order_links', result['link_id'])
            return result

    @app.post('/receive/{transaction_id}/link')
    def link_delivery(transaction_id: int, req: LinkRequest, request: Request, _: bool = Depends(api.verify_api_key)):
        return _write(request, lambda cur, me: link(api, cur, transaction_id, req.expected_receipt_id, me, req.note))

    @app.post('/receive/links/{link_id}/undo')
    def undo_link(link_id: int, req: UndoRequest, request: Request, _: bool = Depends(api.verify_api_key)):
        return _write(request, lambda cur, me: undo(api, cur, link_id, me, req.note))
