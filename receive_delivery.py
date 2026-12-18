"""One receiving transaction boundary. The individual locked tickets remain voidable."""
import json
from uuid import UUID

from fastapi import HTTPException
from pydantic import BaseModel, Field


class Line(BaseModel):
    ticket: str
    payload_hash: str
    acknowledged_warnings: list[str] = Field(default_factory=list)


class Delivery(BaseModel):
    id: UUID
    items: list[Line] = Field(min_length=2)
    attachment_ids: list[int] = Field(default_factory=list, max_length=5)


def installed(cur):
    cur.execute("SELECT 1 WHERE to_regclass('receive_delivery_items') IS NOT NULL")
    return bool(cur.fetchone())


def active(cur):
    cur.execute("SELECT 1 FROM migration_markers WHERE name='123_receive_delivery'")
    return bool(cur.fetchone()) and installed(cur)


def match_delivery(cur, payloads):
    """Choose one purchase under the same lock as Receive, then map its lines.

    Before 122, a supplier and PO were the only shared identity. Never combine
    those independent lines with another purchase that has the same number.
    """
    import receive_matching as matching
    import supplier_joins

    first = payloads[0]
    if any(p.get("no_order_match") for p in payloads):
        return [(None, "none_of_these", None)] * len(payloads)
    picked = {p["order_id"] for p in payloads if p.get("order_id")}
    number = matching.norm_po(first.get("po_number"))
    how = "picked" if picked else "po_number" if number else "no_po"
    unmatched = [(None, how, None)] * len(payloads)
    if not picked and not number:
        return unmatched
    cur.execute("SELECT pg_advisory_xact_lock(1)")
    cur.execute("SELECT to_regclass('purchase_order_items') AS items")
    installed = cur.fetchone()["items"]
    join = "LEFT JOIN purchase_order_items i ON i.expected_id=e.id" if installed else ""
    group = "i.purchase_id" if installed else "NULL::uuid"
    condition = matching.NORM_SQL.format(col="e.reference_number")
    supplier_joins.query(cur, f"""SELECT e.id,e.product_id,e.oats_kind,{group} AS purchase,
                                  {condition} AS number
                           FROM expected_receipts e {join}
                           WHERE e.status='open' AND fl_supplier_id(e.supplier_id)=%s
                             AND ({condition}=%s OR %s)
                           ORDER BY e.id FOR UPDATE OF e""",
                         (first["supplier_id"], number, bool(picked)))
    rows = cur.fetchall()
    choices = [r for r in rows if not picked or r["id"] in picked]
    if picked and len(choices) != len(picked):
        return unmatched
    identities = {r["purchase"] or ("legacy", r["number"] or r["id"]) for r in choices}
    if len(identities) != 1:
        return unmatched
    identity = identities.pop()
    lines = [r for r in rows if (r["purchase"] or ("legacy", r["number"] or r["id"])) == identity]
    result = []
    for p in payloads:
        options = [r for r in lines if r["product_id"] == p["product_id"]]
        mismatch = None
        if p.get("oats_kind") and options and options[0]["purchase"]:
            exact = [r for r in options if r["oats_kind"] == p["oats_kind"]]
            if exact or all(r["oats_kind"] for r in options):
                if not exact:
                    mismatch = options[0]["id"]
                options = exact
        if len(options) > 1 and p.get("order_id"):
            options = [r for r in options if r["id"] == p["order_id"]]
        chosen = options[0]["id"] if len(options) == 1 else None
        # A changed number must never silently redirect an already reviewed line.
        if "delivery_position" not in p and p.get("expected_receipt_id") != chosen:
            chosen = None
        result.append((chosen, how, mismatch))
    return result


def commit(api, cur, request, delivery, actor, commit_one):
    import write_tickets as wt
    if actor['id'] is None:
        wt.fail(403, 'ACTOR_REQUIRED', 'Choose your name first.', message_es='Elige tu nombre primero.')
    if not active(cur):
        wt.fail(409, 'DELIVERY_OFF', 'Use the single product form.', message_es='Usa el formulario de un producto.')
    key = str(delivery.id)
    fingerprint = wt.canonical_hash(delivery.model_dump(mode='json'))
    cur.execute('SELECT pg_advisory_xact_lock(hashtextextended(%s,123))', (key,))
    cur.execute('SELECT request_hash FROM receive_delivery_items WHERE delivery_id=%s AND position=0', (key,))
    previous = cur.fetchone()
    if previous and previous['request_hash'] != fingerprint:
        wt.fail(409, 'DELIVERY_CHANGED', 'Already recorded. Check today’s receipts before starting again.',
                message_es='Ya se registró. Revisa los recibos de hoy antes de volver a empezar.')
    hashes = [wt.token_hash(item.ticket) for item in delivery.items]
    cur.execute("""SELECT * FROM write_tickets WHERE ticket_hash=ANY(%s) ORDER BY id FOR UPDATE""", (hashes,))
    tickets = {row['ticket_hash']: row for row in cur.fetchall()}
    if len(tickets) != len(hashes) or any(
            row['action'] != 'receive' or row['actor_id'] != actor['id']
            or row['status'] != ('committed' if previous else 'prepared')
            # Older reviews add the upload at Record. A reviewed photo
            # must still be the very same one when the truck is saved.
            or row['payload'].get('attachment_ids', []) not in ([], delivery.attachment_ids)
            for row in tickets.values()):
        wt.fail(409, 'DELIVERY_TICKETS', 'Check your entries and prepare all products together with one photo.',
                message_es='Revisa tus entradas y prepara todos los productos juntos con una sola foto.')
    shared = set()
    for row in tickets.values():
        p = row['payload']
        shared.add(tuple(p.get(k) for k in ('supplier_id','bol_reference','po_number','no_paperwork_note')))
    if len(shared) != 1:
        wt.fail(422, 'DELIVERY_HEADER', 'Use one supplier, paper and PO for this delivery.',
                message_es='Usa un proveedor, documento y pedido por entrega.')
    payloads = [tickets[h]['payload'] for h in hashes]
    matches = match_delivery(cur, payloads) if not previous and all(
        p.get('order_match') for p in payloads) else [None] * len(payloads)
    results = []
    for pos, line in enumerate(delivery.items):
        body = wt.CommitRequest(payload_hash=line.payload_hash, acknowledged_warnings=line.acknowledged_warnings,
                                attachment_ids=delivery.attachment_ids if not pos else [])
        try:
            row = commit_one(cur, line.ticket, body, request, actor,
                             delivery_match=matches[pos], shared_photos=results[0]['attachments'] if pos else None)
            if not isinstance(row, dict):
                data = json.loads(row.body)
                raise HTTPException(row.status_code, data.get('detail', data))
        except HTTPException as exc:
            error = dict(exc.detail) if isinstance(exc.detail, dict) else {'message': str(exc.detail)}
            error.update(line=pos+1)
            error['message'] = f"Product {pos+1}: " + error.get('message', 'Review this product.')
            error['message_es'] = f"Producto {pos+1}: " + error.get('message_es', 'Revisa este producto.')
            raise HTTPException(exc.status_code, error) from exc
        if not previous:
            cur.execute('INSERT INTO receive_delivery_items VALUES (%s,%s,%s,%s,%s)',
                        (key, pos, row['ticket_id'], row['transaction_id'], fingerprint))
        results.append(row)
    if not previous:
        missing = [r for r in results if r.get("order_match", {}).get("matched") is False]
        if missing:
            import person_notices
            import receive_matching
            receipt = results[0]["receipt_number"]
            lots = ", ".join(f"{tickets[h]['draft']['product_name']} ({r['lot_code']})"
                             for h, r in zip(hashes, results) if r in missing)
            supplier = tickets[hashes[0]]['draft']['supplier_name']
            has_bol = any(receive_matching._image(p) and p.get('kind') == 'bol'
                          for p in results[0].get('attachments', []))
            photo_missing = bool(results[0].get('photo_missing_exception_id'))
            photo_en = 'Photo due by 23:59.' if photo_missing else 'Open the receipt to see the photo.'
            photo_es = 'Falta la foto para las 23:59.' if photo_missing else 'Abre el recibo para ver la foto.'
            po = payloads[0].get("po_number") or "—"
            person_notices.notify(api, cur, to=["Luz"], kind="unmatched_delivery",
                source_key=f"unmatched_delivery:{results[0]['transaction_id']}",
                subject=f"Delivery {receipt} needs an order match",
                subject_es=f"Falta vincular la entrega {receipt} a un pedido",
                body=f"PO {po}. Saved and available. {supplier}. {photo_en} Link these lots on Unmatched deliveries: {lots}.",
                body_es=f"PO {po}. La entrega se guardó y está disponible. {supplier}. {photo_es} Vincula estos lotes en Entregas sin pedido: {lots}.",
                link=f"receipt.html?number={receipt}" if has_bol else "unmatched-deliveries.html")
    return {'receipt_number': results[0]['receipt_number'], 'items': results, 'replayed': bool(previous)}


def include(api, cur, ticket, receipt):
    if ticket['action'] != 'receive' or not installed(cur):
        return
    cur.execute("""SELECT w.id,w.receipt_number,t.effective_status,w.draft->>'product_name' AS product,
                  w.response->>'lot_code' AS lot,w.response->>'total_lb' AS lb,
                  w.response->>'receipt_text' AS receipt_text,w.response->>'receipt_text_es' AS receipt_text_es
                  FROM receive_delivery_items me JOIN receive_delivery_items d USING(delivery_id)
                  JOIN write_tickets w ON w.id=d.ticket_id
                  JOIN ledger_current_transactions t ON t.id=d.transaction_id
                  WHERE me.ticket_id=%s ORDER BY d.position""", (ticket['id'],))
    items = cur.fetchall()
    if items:
        import attachments
        receipt['delivery'] = {'receipt_number': items[0]['receipt_number'], 'items': items}
        if ticket['id'] != items[0]['id']:
            receipt['attachments'] = attachments.for_receipt(cur, items[0]['id'])
