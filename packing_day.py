"""Daily packs use the signed ticket and the product + lot identity."""
import re
from fastapi import HTTPException


# Only a signed bag-count ticket gives a zero line recall meaning; other zero lines stay inert.
# Such a ticket can only be signed while 181 is on. Its link keeps its meaning after a
# switch-off (Michael, issue 472): recall both ways, holds and reconciliation still show it.
# While off, new bag entries and the printed-date lookup are refused elsewhere.
# The caller supplies current ledger lines as tl, or original lines at posting.
PARTIAL_LINE = """(tl.quantity_lb=0
 AND EXISTS (
    SELECT 1 FROM transactions raw JOIN write_tickets w ON w.id=raw.ticket_id
    WHERE raw.id=tl.transaction_id AND raw.type='pack' AND w.action='pack'
      AND w.payload->>'source_product_id'=tl.product_id::text
      AND w.payload#>'{specification,daily_pack,partial_lots}' @> jsonb_build_array(tl.lot_id)
))"""


NEW_FIELDS = ('emptied_bags', 'best_by', 'undated', 'partial_lots')


def enabled(cur):
    cur.execute("SELECT 1 FROM migration_markers WHERE name='181_packing_day'")
    return bool(cur.fetchone())


def unavailable():
    raise HTTPException(409, dict(error_code="PACKING_DAY_OFF",
                                 message="This is not switched on yet.",
                                 message_es="Esto todavía no está activado."))


def requested(payload):
    return (any(k in payload for k in NEW_FIELDS)
            or (isinstance(payload.get('specification'), dict) and 'daily_pack' in payload['specification'])
            or any(isinstance(a, dict) and a.get('quantity_lb') == 0
                   for field in ('lot_allocations', 'input_plan')
                   for a in (payload.get(field) if isinstance(payload.get(field), list) else [])))


def plan(cur, payload, source, target, day):
    if not enabled(cur):
        if requested(payload):
            unavailable()
        return None
    bags = payload.get("emptied_bags")
    pouch = target.get("pack_format") == "bagged" or re.search(r"\d\s*[x×X]\s*\d", target["name"])
    if bags:
        if (not all(re.search(r"graham.*crumb", p["name"], re.I) for p in (source, target))
                or target.get("parent_batch_product_id") != source["id"]
                or float(target.get("case_size_lb") or 0) != 10
                or not re.search(r"\b50\s*lb", source["name"], re.I)
                or payload.get("case_weight_lb") not in (None, 10)
                or any(payload.get(k) for k in ("lot_allocations", "source_lot_ids", "best_by", "undated"))):
            raise HTTPException(422, dict(error_code="INVALID_PACK",
                                         message="Use emptied bags only for 50 lb graham crumbs packed into 10 lb cases.",
                                         message_es="Usa bolsas vaciadas solo para migas de galleta graham de 50 lb empacadas en cajas de 10 lb."))
        pounds = sum(b["bags"] for b in bags) * 50
        details = dict(day=day.isoformat(), emptied_bags=bags, input_lb=pounds,
                       loss_lb=pounds - payload["cases"] * 10)
        partial = [b["lot_id"] for b in bags if b["bags"] == 0]
        if partial:
            details["partial_lots"] = partial
        return details
    if pouch:
        return dict(day=day.isoformat(), best_by=payload.get("best_by"), undated=bool(payload.get("undated")))
    if payload.get("best_by") or payload.get("undated"):
        raise HTTPException(422, dict(error_code="INVALID_PACK",
                                     message="Choose a pouch product to record the printed date.",
                                     message_es="Elige un producto en bolsa para registrar la fecha impresa."))


def lookup(cur, day, undated):
    if not enabled(cur):
        unavailable()
    # Use the frozen specification, never infer a date from the current catalog.
    cur.execute("""
        SELECT t.receipt_number, p.id AS product_id, p.name, l.lot_code, w.payload->'cases' AS cases,
               w.payload->'specification'->'daily_pack' AS details,
               ARRAY(SELECT src.lot_code FROM ledger_current_transaction_lines i JOIN lots src ON src.id=i.lot_id
                     WHERE i.transaction_id=t.id AND i.quantity_lb<=0
                       AND i.product_id=(w.payload->>'source_product_id')::int ORDER BY src.id) AS sources,
               ARRAY(SELECT DISTINCT m.business_date FROM ledger_current_transaction_lines i
                     JOIN ledger_current_transaction_lines made ON made.lot_id=i.lot_id AND made.quantity_lb>0
                     JOIN ledger_current_transactions m ON m.id=made.transaction_id
                     WHERE i.transaction_id=t.id AND i.quantity_lb<0
                       AND i.product_id=(w.payload->>'source_product_id')::int
                       AND m.type='make' AND m.effective_status='posted' ORDER BY 1) AS baked
        FROM transactions t JOIN ledger_current_transactions c ON c.id=t.id
        JOIN write_tickets w ON w.id=t.ticket_id
        JOIN ledger_current_transaction_lines o ON o.transaction_id=t.id AND o.quantity_lb>0
        JOIN lots l ON l.id=o.lot_id JOIN products p ON p.id=o.product_id
        WHERE t.type='pack' AND t.status='posted' AND c.effective_status='posted'
          AND ((%s AND w.payload#>>'{specification,daily_pack,undated}'='true')
            OR %s IN (w.payload#>>'{specification,daily_pack,day}',w.payload#>>'{specification,daily_pack,best_by}'))
        ORDER BY t.occurred_at DESC,t.id DESC
    """, (undated, day.isoformat() if day and not undated else None))
    return cur.fetchall()
