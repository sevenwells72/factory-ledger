"""A6 private evidence storage. Binary objects never have public/signed URLs.

Supabase's evidence bucket is private and checked on every storage operation.
An explicit EVIDENCE_STORAGE_DIR may instead name a private persistent volume.
Neither backend is enabled implicitly. Database rows authorize every download.
"""
import hashlib
import json
import os
from pathlib import Path
from typing import Optional, Literal
from uuid import uuid4

import httpx
from fastapi import Depends, File, Form, Request, UploadFile, Response
from pydantic import BaseModel, Field
from psycopg2.extras import Json

import permissions
import ship_proof
import write_tickets as wt

MAX_BYTES = 15 * 1024 * 1024
KINDS = ('bol','truck_photo','correction_photo','lot_tag','count_sheet','signed_packing_slip','other')
ROUTES = frozenset({('POST','/attachments'), ('GET','/attachments/{attachment_id}'),
                   ('GET','/attachments/{attachment_id}/file'), ('POST','/shipments/{shipment_id}/attachments')})

def named(actor):
    if actor['id'] is None or permissions.role_of(actor) not in permissions.PEOPLE:
        wt.fail(403, 'ROLE_NOT_ALLOWED', 'This file needs a named uploader. Sign in under your own name and attach it again.',
                message_es='El archivo necesita el nombre de quien lo sube. Inicia sesión con tu nombre y vuelve a adjuntarlo.')

def validate_configuration():
    if os.environ.get('ENVIRONMENT','').strip().lower()=='production':
        if os.environ.get('EVIDENCE_STORAGE_DIR'):
            raise RuntimeError('EVIDENCE_STORAGE_DIR is forbidden in production; use private Supabase evidence storage')
        if not os.environ.get('SUPABASE_URL') or not os.environ.get('SUPABASE_SERVICE_ROLE_KEY'):
            raise RuntimeError('Production evidence storage requires SUPABASE_URL and SUPABASE_SERVICE_ROLE_KEY')

def _volume():
    value = os.environ.get('EVIDENCE_STORAGE_DIR')
    if not value:
        return None
    if os.environ.get('ENVIRONMENT','').strip().lower()=='production':
        wt.fail(503,'STORAGE_NOT_CONFIGURED','FL cannot use private file storage. Keep the original and ask the owner to check storage.',
                message_es='FL no puede usar el almacenamiento privado. Guarda el original y pide al dueño que revise el almacenamiento.')
    root = Path(value)
    if not root.is_absolute() or root.is_symlink():
        wt.fail(503, 'STORAGE_NOT_CONFIGURED', 'FL cannot use private file storage. Keep the original and ask the owner to check storage.',
                message_es='FL no puede usar el almacenamiento privado. Guarda el original y pide al dueño que revise el almacenamiento.')
    root.mkdir(mode=0o700, parents=True, exist_ok=True)
    root.chmod(0o700)
    return root

def _bucket(api):
    url, headers = api._storage_config()
    try:
        r = httpx.get(url+'/storage/v1/bucket/evidence', headers=headers, timeout=30)
        if r.status_code == 404:
            r = httpx.post(url+'/storage/v1/bucket', headers=headers,
                           json={'id':'evidence','name':'evidence','public':False,
                                 'file_size_limit':MAX_BYTES}, timeout=30)
            if r.status_code not in (200,201,409):
                wt.fail(502, 'STORAGE_FAILED', 'FL cannot use private file storage. Keep the original and ask the owner to check storage.',
                        message_es='FL no puede usar el almacenamiento privado. Guarda el original y pide al dueño que revise el almacenamiento.')
            r = httpx.get(url+'/storage/v1/bucket/evidence', headers=headers, timeout=30)
        if r.status_code != 200 or r.json().get('public') is not False:
            wt.fail(503, 'STORAGE_NOT_PRIVATE', 'FL cannot use private file storage. Keep the original and ask the owner to check storage.',
                    message_es='FL no puede usar el almacenamiento privado. Guarda el original y pide al dueño que revise el almacenamiento.')
    except (httpx.HTTPError, ValueError):
        wt.fail(502, 'STORAGE_FAILED', 'FL cannot use private file storage. Keep the original and ask the owner to check storage.',
                message_es='FL no puede usar el almacenamiento privado. Guarda el original y pide al dueño que revise el almacenamiento.')
    return url, headers

def store(api, path, content, content_type):
    root = _volume()
    if root:
        dest = root/path
        with dest.open('xb') as f:
            os.chmod(dest, 0o600); f.write(content); f.flush(); os.fsync(f.fileno())
        return
    url, headers = _bucket(api)
    try:
        r = httpx.post(url+'/storage/v1/object/evidence/'+path,
                       headers={**headers,'Content-Type':content_type,'x-upsert':'false'}, content=content, timeout=30)
        if r.status_code not in (200,201):
            wt.fail(502, 'STORAGE_FAILED', 'FL could not save the attachment. Keep the original and try uploading it again.',
                    message_es='FL no pudo guardar el archivo. Conserva el original y vuelve a subirlo.')
    except httpx.HTTPError:
        wt.fail(502, 'STORAGE_FAILED', 'FL could not save the attachment. Keep the original and try uploading it again.',
                message_es='FL no pudo guardar el archivo. Conserva el original y vuelve a subirlo.')

def _same_file(row):
    return (row['storage_path'], row['sha256'], row['bytes'])


def fetch_ahead(api, cur, refs):
    """Fetch and check the bytes of these uploads now, before a caller takes locks other people
    wait on. Plain reads, no row lock and no claim: `verified` still decides later whether each
    file may be used. Returns the files checked (path, hash, size), never their bytes, for
    `load(..., checked=...)`: no file is fetched twice and none is kept in memory."""
    checked = set()
    for ref in refs or []:
        cur.execute('SELECT storage_path,sha256,bytes FROM attachments WHERE attachment_ref=%s OR id::text=%s', (str(ref), str(ref)))
        row = cur.fetchone()
        if row and _same_file(row) not in checked:
            load(api, row)
            checked.add(_same_file(row))
    return checked


def load(api, row, checked=None):
    if checked and _same_file(row) in checked:
        return None         # the same stored file was fetched and checked earlier in this request; such a caller needs no bytes
    root = _volume()
    if root:
        try:
            content = (root/row['storage_path']).read_bytes()
        except OSError:
            wt.fail(502, 'STORAGE_FAILED', 'FL cannot open the attachment. Try again from the receipt. If it still fails, tell the office.',
                    message_es='FL no puede abrir el archivo. Inténtalo de nuevo desde el recibo. Si vuelve a fallar, avisa a la oficina.')
    else:
        url, headers = _bucket(api)
        try:
            r = httpx.get(url+'/storage/v1/object/evidence/'+row['storage_path'], headers=headers, timeout=30)
            if r.status_code != 200:
                wt.fail(502, 'STORAGE_FAILED', 'FL cannot open the attachment. Try again from the receipt. If it still fails, tell the office.',
                        message_es='FL no puede abrir el archivo. Inténtalo de nuevo desde el recibo. Si vuelve a fallar, avisa a la oficina.')
            content = r.content
        except httpx.HTTPError:
            wt.fail(502, 'STORAGE_FAILED', 'FL cannot open the attachment. Try again from the receipt. If it still fails, tell the office.',
                    message_es='FL no puede abrir el archivo. Inténtalo de nuevo desde el recibo. Si vuelve a fallar, avisa a la oficina.')
    if len(content) != row['bytes'] or hashlib.sha256(content).hexdigest() != row['sha256']:
        wt.fail(502, 'ATTACHMENT_CORRUPT', 'The saved file failed verification. Keep the original and ask the office to check the attachment.',
                message_es='El archivo guardado no pasó la verificación. Conserva el original y pide a la oficina que revise el adjunto.')
    return content

def validate_file(content, content_type, kind):
    signatures = {'image/png':content.startswith(b'\x89PNG\r\n\x1a\n'),
                  'image/jpeg':content.startswith(b'\xff\xd8\xff'),
                  'image/webp':content.startswith(b'RIFF') and content[8:12] == b'WEBP',
                  'application/pdf':content.startswith(b'%PDF-')}
    if not content or len(content)>MAX_BYTES:
        wt.fail(413,'ATTACHMENT_SIZE_LIMIT','The file is empty or over 15 MiB. Choose a file with content up to 15 MiB.',
                message_es='El archivo está vacío o supera los 15 MiB. Elige un archivo con contenido de hasta 15 MiB.')
    if not signatures.get(content_type):
        wt.fail(422,'ATTACHMENT_TYPE_INVALID','FL could not verify the file format. Choose an original JPEG, PNG, WebP or PDF file.',
                message_es='FL no pudo verificar el formato. Elige un archivo original JPEG, PNG, WebP o PDF.')
    if kind in ('correction_photo','truck_photo','lot_tag') and not content_type.startswith('image/'):
        wt.fail(422,'ATTACHMENT_TYPE_INVALID','This entry requires a photo. Attach a JPEG, PNG or WebP image.',
                message_es='Esta entrada requiere una foto. Adjunta una imagen JPEG, PNG o WebP.')

def verified(cur, ref, actor, *, ticket_id=None, exception_id=None, kinds=None, claim=False):
    """P1.13: existence AND uploader AND context. Unbound own uploads are claimed atomically."""
    cur.execute('SELECT * FROM attachments WHERE attachment_ref=%s OR id::text=%s FOR UPDATE', (str(ref),str(ref)))
    row = cur.fetchone()
    if not row:
        wt.fail(422,'ATTACHMENT_NOT_FOUND','FL cannot find the uploaded file. Select the original and upload it again.',
                message_es='FL no encuentra el archivo. Elige el original y vuelve a subirlo.')
    if actor['id'] is None or row['uploaded_by_actor_id'] != actor['id']:
        wt.fail(403,'ATTACHMENT_WRONG_ACTOR','Another person uploaded this file. Attach the original from your own account.',
                message_es='Otra persona subió este archivo. Adjunta el original desde tu cuenta.')
    if ((row['ticket_id'] is not None and row['ticket_id'] != ticket_id)
            or (row['exception_id'] is not None and row['exception_id'] != exception_id)
            or (row['shipment_id'] is not None and ticket_id is None)):
        wt.fail(422,'ATTACHMENT_WRONG_CONTEXT','This file belongs to another entry. Upload the file for the entry you are reviewing.',
                message_es='Este archivo pertenece a otra entrada. Sube el archivo de la entrada que estás revisando.')
    if kinds and row['kind'] not in kinds:
        wt.fail(422,'ATTACHMENT_KIND_INVALID','The attachment is the wrong type for this entry. Check what the form requests and attach that file.',
                message_es='El tipo de archivo no corresponde a esta entrada. Revisa qué pide el formulario y adjunta ese archivo.')
    if claim:
        cur.execute('UPDATE attachments SET ticket_id=COALESCE(ticket_id,%s),exception_id=COALESCE(exception_id,%s) WHERE id=%s',
                    (ticket_id,exception_id,row['id']))
    return row

def public(row):
    return {k:row[k] for k in ('id','attachment_ref','kind','sha256','content_type','bytes','uploaded_by_actor_id',
                              'created_at','ticket_id','shipment_id','exception_id','extracted')}

def read_allowed(actor, row):
    named(actor)
    if row['uploaded_by_actor_id'] != actor['id'] and permissions.role_of(actor) not in ('office','owner',permissions.SELECTED_OWNER,permissions.SELECTED_STAFF):
        wt.fail(403,'ATTACHMENT_WRONG_ACTOR','Your account cannot open this file. Ask the person who uploaded it to review it.',
                message_es='Tu cuenta no puede abrir este archivo. Pide a quien lo subió que lo revise.')

class AttachRequest(BaseModel):
    attachment_id: int = Field(gt=0)
    class Config:
        extra = 'forbid'

def attach_shipment(api, cur, shipment_id, ref, actor, checked=None):
    named(actor)
    cur.execute('SELECT * FROM shipments WHERE id=%s FOR UPDATE', (shipment_id,))
    shipment = cur.fetchone()
    if not shipment:
        wt.fail(404,'SHIPMENT_NOT_FOUND','FL cannot find this shipment. Check the shipment number on the receipt.',
                message_es='FL no encuentra el envío. Revisa el número de envío en el recibo.')
    if shipment['entered_by_actor_id'] != actor['id'] and permissions.role_of(actor) not in ('office','owner',permissions.SELECTED_OWNER,permissions.SELECTED_STAFF):
        wt.fail(403,'ROLE_NOT_ALLOWED','You cannot attach files to this shipment. Ask the person who shipped it, the office or the owner to add the file.',
                message_es='No puedes adjuntar archivos a este envío. Pide a quien hizo el envío, a la oficina o al dueño que agregue el archivo.')
    row = verified(cur,ref,actor,ticket_id=shipment['ticket_id'],kinds=('bol','truck_photo','signed_packing_slip'),claim=True)
    if row['shipment_id'] not in (None,shipment_id):
        wt.fail(422,'ATTACHMENT_WRONG_CONTEXT','This file belongs to a different shipment. Check the shipment number and upload its signed paper.',
                message_es='Este archivo pertenece a otro envío. Revisa el número de envío y sube el documento firmado correspondiente.')
    # Verify bytes still exist before a photo can satisfy proof.
    load(api,row,checked)
    cur.execute('UPDATE attachments SET shipment_id=%s WHERE id=%s',(shipment_id,row['id']))
    # 107 (card 06.2 / 2026-11-26): a signed packing slip or pickup receipt photo is proof too.
    proof_kinds=ship_proof.PROOF_KINDS if ship_proof.active(cur) else ('bol',)
    if row['kind'] in proof_kinds and row['content_type'].startswith('image/'):
        # A "no signed copy" shipment keeps its recorded choice and note as history; the photo found
        # later is kept as evidence and closes Luz's review item (Michael, 2026-12-09).
        cur.execute("UPDATE shipments SET proof_status='complete' WHERE id=%s AND proof_status<>'no_signed_copy'",(shipment_id,))
        cur.execute("""UPDATE exceptions SET status='resolved',resolution_kind='photo_attached',resolved_at=clock_timestamp(),
                       resolved_by_actor_id=%s,detail=detail || %s::jsonb
                       WHERE shipment_id=%s AND kind IN ('BOL_PHOTO_MISSING','NO_SIGNED_COPY') AND status IN ('open','escalated')""",
                    (actor['id'],json.dumps({'attachment_id':row['id']}),shipment_id))
    return dict(public(row),shipment_id=shipment_id)


def receive_evidence(api, cur, refs, actor, *, ticket_id=None, claim=False):
    """Validate actual private receive uploads; a model reference is never proof."""
    result = []
    for ref in dict.fromkeys(refs):
        row = verified(cur, ref, actor, ticket_id=ticket_id, kinds=('bol', 'lot_tag'), claim=claim)
        load(api, row)
        result.append(public(row))
    return result


def attach_receive(api, cur, refs, actor, *, ticket_id, transaction_id):
    rows = receive_evidence(api, cur, refs, actor, ticket_id=ticket_id, claim=True)
    for row in rows:
        cur.execute('UPDATE attachments SET transaction_id=%s WHERE id=%s', (transaction_id, row['id']))
        row.update(ticket_id=ticket_id, transaction_id=transaction_id)
    return rows


def for_receipt(cur, ticket_id):
    """Return private metadata; file downloads still enforce evidence authorization."""
    cur.execute('SELECT * FROM attachments WHERE ticket_id=%s ORDER BY created_at,id', (ticket_id,))
    return [dict(public(row), transaction_id=row.get('transaction_id')) for row in cur.fetchall()]


def register_routes(app, api):
    @app.post('/attachments')
    def upload(request: Request, file: UploadFile=File(...), kind: Literal['bol','truck_photo','correction_photo','lot_tag','count_sheet','signed_packing_slip','other']=Form(...),
               ticket_id: Optional[int]=Form(None), extracted: str=Form('{}'), _: bool=Depends(api.verify_api_key)):
        actor=wt.identity(api,request); named(actor)
        content=file.file.read(MAX_BYTES+1); validate_file(content,file.content_type,kind)
        try:
            info=json.loads(extracted)
        except ValueError:
            wt.fail(422,'EXTRACTED_INVALID','FL cannot read the details attached to this file. Select the original file again. If this repeats, tell the office.',
                    message_es='FL no puede leer los datos del archivo. Elige el original de nuevo. Si se repite, avisa a la oficina.')
        if not isinstance(info,dict) or len(extracted)>10000:
            wt.fail(422,'EXTRACTED_INVALID','FL cannot read the details attached to this file. Select the original file again. If this repeats, tell the office.',
                    message_es='FL no puede leer los datos del archivo. Elige el original de nuevo. Si se repite, avisa a la oficina.')
        with api.get_transaction() as cur:
            if ticket_id is not None:
                cur.execute('SELECT actor_id,status FROM write_tickets WHERE id=%s FOR SHARE',(ticket_id,))
                ticket=cur.fetchone()
                if not ticket or ticket['actor_id']!=actor['id'] or ticket['status'] not in ('prepared','awaiting_approval','committed'):
                    wt.fail(403,'ATTACHMENT_WRONG_CONTEXT','This entry cannot accept files from your account. Check your name and reopen your own entry.',
                            message_es='Esta entrada no acepta archivos de tu cuenta. Revisa tu nombre y vuelve a abrir tu propia entrada.')
            ref='att_'+uuid4().hex; path=uuid4().hex
            store(api,path,content,file.content_type)
            cur.execute('''INSERT INTO attachments(attachment_ref,kind,storage_path,sha256,content_type,bytes,uploaded_by_actor_id,ticket_id,extracted)
                           VALUES(%s,%s,%s,%s,%s,%s,%s,%s,%s) RETURNING *''',
                        (ref,kind,path,hashlib.sha256(content).hexdigest(),file.content_type,len(content),actor['id'],ticket_id,Json(info)))
            row=cur.fetchone()
            return wt.json_value(api,dict(public(row),attachment_id=row['id']))

    def get(cur,attachment_id,actor):
        cur.execute('SELECT * FROM attachments WHERE id=%s',(attachment_id,)); row=cur.fetchone()
        if not row: wt.fail(404,'ATTACHMENT_NOT_FOUND','FL cannot find the attachment. Check the receipt number and reopen the file from that receipt.',
                            message_es='FL no encuentra el adjunto. Revisa el número de recibo y abre el archivo desde ese recibo.')
        read_allowed(actor,row); return row

    @app.get('/attachments/{attachment_id}')
    def metadata(attachment_id:int,request:Request,_:bool=Depends(api.verify_api_key)):
        with api.get_transaction() as cur:
            return wt.json_value(api,public(get(cur,attachment_id,wt.identity(api,request))))

    @app.get('/attachments/{attachment_id}/file')
    def download(attachment_id:int,request:Request,_:bool=Depends(api.verify_api_key)):
        with api.get_transaction() as cur:
            row=get(cur,attachment_id,wt.identity(api,request))
            return Response(load(api,row),media_type=row['content_type'],headers={'Cache-Control':'private, no-store','X-Content-Type-Options':'nosniff'})

    @app.post('/shipments/{shipment_id}/attachments')
    def attach(shipment_id:int,body:AttachRequest,request:Request,_:bool=Depends(api.verify_api_key)):
        with api.get_transaction() as cur:
            return wt.json_value(api,attach_shipment(api,cur,shipment_id,body.attachment_id,wt.identity(api,request)))
