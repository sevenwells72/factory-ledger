"""Signed paperwork photo required before Shipped (migration 107; card 06.2, build list B05).

Owner decisions: card 06.2 (a photo of the signed BOL is required, then Shipped;
with no signed copy, Arturo picks "no signed copy", types what happened, the order
is marked Shipped and Luz is told) and 2026-11-26 (with no BOL, a signed customer
pickup receipt or packing slip counts as the document).

With 107's marker:
  * A ship ticket (order, standalone or bulk) cannot post without either a photo of
    the signed paper (`PROOF_KINDS`; a pickup receipt is uploaded as the BOL photo,
    as on the Ship form) or the "no signed copy" choice with a typed note
    (`no_signed_copy_note`, at least 5 characters). Never both.
  * With the photo the shipment's proof is complete at once (no 23:59 chase).
  * With "no signed copy" the shipment posts as proof_status 'no_signed_copy', keeps
    the note, and opens a NO_SIGNED_COPY item on Luz's review list (the person
    behind the "Luz" name button, else an active office person named Luz, else the
    owner) until per-person messages exist.
  * The older direct ship routes (Floor GPT commitShipOrder, POST /ship,
    POST /sales/orders/{id}/ship in commit mode) cannot carry a photo, so they
    refuse to record a shipment and point to the Ship form. Previews still work.

Before the marker nothing changes (photo optional, BOL_PHOTO_MISSING after 23:59).
The caller owns the transaction.
"""
from fastapi import HTTPException
from psycopg2.extras import Json

MARKER = '107_ship_proof_required'
PROOF_KINDS = ('bol', 'signed_packing_slip')
MIN_NOTE = 5
NOTICE_KIND = 'NO_SIGNED_COPY'
NOTICE_NAME = 'Luz'


def active(cur):
    cur.execute('SELECT 1 FROM migration_markers WHERE name=%s', (MARKER,))
    return cur.fetchone() is not None


def is_proof(attachment):
    return attachment['kind'] in PROOF_KINDS and (attachment.get('content_type') or '').startswith('image/')


def note_of(payload):
    note = ' '.join(str(payload.get('no_signed_copy_note') or '').split())
    return note or None


def _fail(status, code, en, es):
    raise HTTPException(status, {'error_code': code, 'message': en, 'message_es': es})


def check(cur, payload, has_photo, *, lock):
    """Draft notes (or, under the commit lock, a refusal) for the proof rule.
    Returns (warnings, proof) where proof is 'photo', 'no_signed_copy' or None.
    Without proof the draft carries a plain (not acknowledged) SHIP_PROOF_REQUIRED
    note rather than a blocker, so the photo can still be added on the draft card
    before Record; the commit itself refuses until there is proof."""
    note = note_of(payload)
    if not active(cur):
        if note:
            _fail(422, 'NO_SIGNED_COPY_UNAVAILABLE', '"No signed copy" is not switched on yet. Attach the photo later instead.',
                  '"Sin copia firmada" todavía no está activado. Adjunta la foto después.')
        return [], None
    if note and has_photo:
        _fail(422, 'PROOF_AMBIGUOUS', 'Attach the signed paper photo OR choose "No signed copy", not both. Nothing was recorded.',
              'Adjunta la foto del papel firmado O elige "Sin copia firmada", no ambos. No se registró nada.')
    if note and len(note) < MIN_NOTE:
        _fail(422, 'NO_SIGNED_COPY_NOTE_REQUIRED', f'Type what happened (at least {MIN_NOTE} characters). Nothing was recorded.',
              f'Escribe qué pasó (al menos {MIN_NOTE} caracteres). No se registró nada.')
    if has_photo:
        return [], 'photo'
    if note:
        return [], 'no_signed_copy'
    en = ('Attach a photo of the signed BOL, pickup receipt or packing slip, or choose "No signed copy" and type '
          'what happened. Nothing was recorded.')
    es = ('Adjunta una foto del BOL, recibo de recogida o nota de empaque firmados, o elige "Sin copia firmada" y '
          'escribe qué pasó. No se registró nada.')
    if lock:
        _fail(422, 'SHIP_PROOF_REQUIRED', en, es)
    return [{'code': 'SHIP_PROOF_REQUIRED', 'message': en, 'message_es': es, 'requires_ack': False}], None


def _notice_owner(cur):
    """The person behind the "Luz" name button (the record the name screen signs her in as);
    without that, an active OFFICE person named Luz; without that, the owner. Never a floor
    person who happens to share the name: they could not close the notice."""
    cur.execute("SELECT to_regclass('public.person_choices') AS t")
    if cur.fetchone()['t']:
        cur.execute('SELECT actor_id FROM person_choices WHERE display_name=%s ORDER BY sort_order', (NOTICE_NAME,))
        rows = cur.fetchall()
        if len(rows) == 1:
            return rows[0]['actor_id']
    cur.execute("""SELECT id FROM actors WHERE active AND role='office' AND lower(name)=lower(%s) ORDER BY id LIMIT 1""",
                (NOTICE_NAME,))
    row = cur.fetchone()
    if row:
        return row['id']
    cur.execute("SELECT id FROM actors WHERE active AND role='owner' ORDER BY id LIMIT 1")
    row = cur.fetchone()
    return row['id'] if row else None


def record_no_signed_copy(cur, *, shipment_id, note, actor, ticket_id, receipt_number):
    """Mark the shipment and put it on Luz's review list. Returns the notice block."""
    cur.execute("""UPDATE shipments SET proof_status='no_signed_copy',no_signed_copy_note=%s,proof_due_at=NULL
                   WHERE id=%s RETURNING sales_order_id,bol_reference""", (note, shipment_id))
    shipment = cur.fetchone()
    owner = _notice_owner(cur)
    cur.execute("""INSERT INTO exceptions(kind,status,severity,shipment_id,sales_order_id,ticket_id,receipt_number,
                       owner_actor_id,detail)
                   VALUES (%s,'open','warn',%s,%s,%s,%s,%s,%s)
                   ON CONFLICT (shipment_id) WHERE kind='NO_SIGNED_COPY' DO NOTHING RETURNING id""",
                (NOTICE_KIND, shipment_id, shipment['sales_order_id'], ticket_id, receipt_number, owner,
                 Json({'note': note, 'bol_reference': shipment['bol_reference'], 'entered_by_actor_id': actor.get('id'),
                       'message': 'Shipped with no signed copy: ' + note,
                       'message_es': 'Enviado sin copia firmada: ' + note})))
    row = cur.fetchone()
    return {'no_signed_copy': True, 'note': note, 'exception_id': row['id'] if row else None,
            'notice_actor_id': owner}


def refuse_legacy(cur):
    """The direct ship routes cannot carry the photo: refuse to record (107 only)."""
    if active(cur):
        _fail(409, 'SHIP_PROOF_REQUIRED',
              'Shipments are now recorded on the Ship form, with a photo of the signed BOL, pickup receipt or '
              'packing slip (or "No signed copy" and a note). Nothing was recorded here.',
              'Los envíos ahora se registran en el formulario de Envío, con una foto del BOL, recibo de recogida o '
              'nota de empaque firmados (o "Sin copia firmada" y una nota). Aquí no se registró nada.')
