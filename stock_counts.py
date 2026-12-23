"""Counts entered as counted, and the list of count differences (migration 116; B30, B58).

Owner decisions (Michael, card 03.3, 2026-12-03 and 2026-12-16):
* Arturo types the amount he counted. FL corrects the stock to it at once; nothing is blocked and
  nobody approves it first. FL keeps the item, the date, the expected amount, the counted amount, the
  difference, who counted, and the reason in the person's own words (required when there is a difference).
* Every correction goes on a "count differences" list, "not reviewed" until Arturo or Michael marks it.
* From a correction, FL shows every batch that used the item since the count before.
* The same item off three counts in a row is flagged. Batch records are never changed by a count.

How it works: a count is one lot. A count with a difference is an ordinary Adjust ticket whose change FL
works out (`fill`), so receipts, voids, the photo, the open-shortage rule and the owner's email over
500 lb stay exactly as they are. A count that matches posts nothing and is only kept (`match`), because
"three in a row" also needs the counts that were right. Corrections entered on Adjust or on a shortage
with a counting reason are kept as counts too (`keep`, called where every adjustment posts).

Not built (undecided): the email for a difference over 10% (B59).

Off until migration 116's marker exists.
"""
from datetime import datetime
from decimal import Decimal
from typing import Literal, Optional

from fastapi import Depends, HTTPException, Request
from pydantic import BaseModel, Field, confloat

import permissions

MARKER = '116_stock_counts'
REASON = 'stock_count'
COUNT_REASONS = (REASON, 'physical_count', 'count_unknown')
REVIEWERS = ('Arturo', 'Michael')
IN_A_ROW = 3
MATCH_LB = 0.01             # closer than this is the same amount

ROUTES = frozenset({('GET', '/stock-counts'), ('GET', '/stock-counts/{count_id}/batches'),
                    ('POST', '/stock-counts'), ('POST', '/stock-counts/{count_id}/review')})


def active(cur):
    cur.execute('SELECT 1 FROM migration_markers WHERE name=%s', (MARKER,))
    return cur.fetchone() is not None


def fail(status, code, en, es, **extra):
    raise HTTPException(status, {'error_code': code, 'message': en, 'message_es': es, **extra})


def _off():
    fail(409, 'COUNT_UNAVAILABLE', 'Counts are unavailable. Nothing was recorded. Keep the count sheet and ask the office when to enter it.',
         'Los conteos no están disponibles. No se registró nada. Guarda la hoja de conteo y pregunta a la oficina cuándo registrarla.')


# ---------------------------------------------------------------------------
# 1. Recording a count
# ---------------------------------------------------------------------------
def _refuse_moved(cur, lot, counted_at):
    """The books are read now; a count from earlier in the day is only right if the lot did not move since."""
    cur.execute('''SELECT t.type FROM ledger_current_transactions t
                   JOIN ledger_current_transaction_lines l ON l.transaction_id=t.id
                   WHERE l.lot_id=%s AND t.effective_status='posted' AND t.occurred_at>%s LIMIT 1''', (lot['id'], counted_at))
    if cur.fetchone():
        fail(409, 'COUNT_STOCK_MOVED',
             f'Lot {lot["lot_code"]} moved after that time, so FL cannot compare the count. Count it again now and leave the time blank.',
             f'El lote {lot["lot_code"]} se movió después de esa hora, así que FL no puede comparar el conteo. '
             'Cuéntalo otra vez ahora y deja la hora en blanco.')


def _movements(cur, lot_id):
    """Changes with every posting and every void on the lot, also when the pounds end up the same."""
    # Every transaction on the lot: as written, and as it stands now (a merge moves lines between
    # lots). Of the lines only this lot's own: another ingredient's lot in the same Make says nothing here.
    cur.execute('''WITH mine AS (SELECT transaction_id AS id FROM transaction_lines WHERE lot_id=%s
                                 UNION SELECT transaction_id FROM ledger_current_transaction_lines WHERE lot_id=%s),
                        lines AS (SELECT id FROM transaction_lines WHERE lot_id=%s
                                  UNION SELECT id FROM ledger_current_transaction_lines WHERE lot_id=%s)
                   SELECT (SELECT count(*) FROM lines) AS lines,
                          (SELECT count(*) FROM transactions t JOIN mine ON mine.id=t.id WHERE t.status='posted') AS posted,
                          (SELECT count(*) FROM ledger_corrections c
                            WHERE (c.target_table='transactions' AND c.target_id IN (SELECT id FROM mine))
                               OR (c.target_table='transaction_lines' AND c.target_id IN (SELECT id FROM lines))) AS corrections''',
                (lot_id,) * 4)
    row = cur.fetchone()
    version = f"{row['lines']}:{row['posted']}:{row['corrections']}"
    # Opening a review deliberately posts nothing. Invalidate both matching
    # drafts and Adjust tickets prepared before that physical observation.
    cur.execute("SELECT to_regclass('staging_counts') AS relation")
    if cur.fetchone()['relation']:
        cur.execute("""SELECT max(id) AS latest FROM staging_counts
            WHERE expected->'deferred' @> jsonb_build_array(jsonb_build_object('lot_id',%s))""", (lot_id,))
        latest = cur.fetchone()['latest']
        if latest:
            version += f":{latest}"
    return version


def _changed(lot_code):
    fail(409, 'COUNT_BOOK_CHANGED',
         f'Lot {lot_code} changed in FL after this draft. Nothing was recorded; count it again.',
         f'El lote {lot_code} cambió en FL después de este borrador. No se registró nada; cuéntalo otra vez.')


def fill(cur, payload, lot):
    """Turn the counted amount into the change an Adjust ticket posts. At commit the change must
    still be the reviewed one: if the books moved since the draft, the person counts again."""
    if not active(cur):
        _off()
    expected, counted = float(lot['on_hand_lb']), float(payload['counted_lb'])
    change = round(counted - expected, 4)
    if 'specification' in payload:
        if abs(change - float(payload['delta_lb'])) > 0.00005 or payload.get('count_movements') != _movements(cur, lot['id']):
            _changed(lot['lot_code'])
    else:
        _refuse_moved(cur, lot, datetime.fromisoformat(payload['occurred_at']))
        if abs(change) < MATCH_LB:
            fail(409, 'COUNT_MATCHES', f'Lot {lot["lot_code"]}: the count matches FL. No stock changes.',
                 f'Lote {lot["lot_code"]}: el conteo coincide con FL. El inventario no cambia.',
                 lot_id=lot['id'], counted_lb=counted, expected_lb=expected, movements=_movements(cur, lot['id']))
        payload['delta_lb'], payload['reason_code'] = change, REASON
        payload['count_movements'] = _movements(cur, lot['id'])
        import exceptions_enforcement
        exceptions_enforcement.require_own_words(payload.get('note'))
    return {'expected_lb': expected, 'counted_lb': counted, 'difference_lb': float(payload['delta_lb'])}


def keep(cur, *, transaction_id, product_id, lot_id, counted_at, after_lb, change_lb, reason_code, reason, actor_id, counted=None, lot_code=None):
    """Called where every adjustment posts: a correction made by counting is kept as a count."""
    after = Decimal(str(after_lb))
    # Voiding a shipment without an order does not wait for the lot lock: if one got in between the
    # check and this posting, the stock is not what was counted, so nothing is saved. A void that lands
    # after this read is simply a void after the count: the same end as voiding it a minute later.
    if counted is not None and abs(float(after) - float(counted)) > 0.00005:
        _changed(lot_code)
    if reason_code not in COUNT_REASONS or after < 0 or not active(cur):
        return
    cur.execute('''INSERT INTO stock_counts(product_id,lot_id,transaction_id,counted_at,expected_lb,counted_lb,reason,entered_by_actor_id)
                   VALUES (%s,%s,%s,%s,%s,%s,%s,%s)''',
                (product_id, lot_id, transaction_id, counted_at, after - Decimal(str(change_lb)), after,
                 (reason or '').strip()[:4000] or None, actor_id))


def match(api, cur, me, body):
    """A count equal to the books: kept, and no stock changes."""
    # The lot first: a second tap waits here and then finds the count the first one saved.
    cur.execute('SELECT id, product_id, lot_code, status FROM lots WHERE id=%s FOR UPDATE', (body.lot_id,))
    lot = cur.fetchone()
    cur.execute('SELECT * FROM stock_counts WHERE client_request_id=%s', (body.client_request_id,))
    saved = cur.fetchone()
    if saved:
        if saved['lot_id'] != body.lot_id or saved['entered_by_actor_id'] != me['id']:
            fail(409, 'COUNT_KEY_REUSED', 'This count was already sent for another lot. Reload the page.',
                 'Este conteo ya se envió para otro lote. Recarga la página.')
        return fetch(cur, saved['id']), True
    if not lot or lot['status'] == 'merged':
        fail(409, 'LOT_NOT_FOUND', 'This lot is missing or merged. Check the label and select the current lot.', 'Este lote no aparece o se fusionó. Revisa la etiqueta y elige el lote actual.')
    now = api.get_plant_now()
    at = api.validate_inventory_occurred_at(body.occurred_at)[0] or now       # not in the future, at most 14 days back
    permissions.require_backdating(me, at, now)
    _refuse_moved(cur, lot, at)
    if body.movements != _movements(cur, lot['id']):      # the lot moved since the person saw "it matches"
        _changed(lot['lot_code'])
    book = api.lot_on_hand(cur, lot['id'])
    if abs(float(body.counted_lb) - float(book)) >= MATCH_LB:
        fail(409, 'COUNT_BOOK_CHANGED', f'Lot {lot["lot_code"]} changed in FL. Nothing was recorded; enter the count again.',
             f'El lote {lot["lot_code"]} cambió en FL. No se registró nada; registra el conteo otra vez.')
    cur.execute('''INSERT INTO stock_counts(product_id,lot_id,counted_at,expected_lb,counted_lb,entered_by_actor_id,client_request_id)
                   VALUES (%s,%s,%s,%s,%s,%s,%s) RETURNING id''',
                (lot['product_id'], lot['id'], at, book, body.counted_lb, me['id'], body.client_request_id))
    return fetch(cur, cur.fetchone()['id']), False


# ---------------------------------------------------------------------------
# 2. Reading
# ---------------------------------------------------------------------------
_SELECT = '''SELECT c.*, p.name AS item, l.lot_code, a.name AS counted_by, r.name AS reviewed_by,
       (c.counted_at AT TIME ZONE 'America/New_York')::date AS day, t.receipt_number,
       (c.transaction_id IS NULL OR ct.effective_status='posted') AS stands
    FROM stock_counts c JOIN products p ON p.id=c.product_id JOIN lots l ON l.id=c.lot_id
    LEFT JOIN transactions t ON t.id=c.transaction_id
    LEFT JOIN ledger_current_transactions ct ON ct.id=c.transaction_id
    LEFT JOIN actors a ON a.id=c.entered_by_actor_id LEFT JOIN actors r ON r.id=c.reviewed_by_actor_id '''


def _streaks(cur, product_ids):
    """{(product_id, day): how many counting days in a row, up to that day, had a difference}.

    A day is one count on purpose: an item lies in several lots, each counted on its own, and a lot
    counted again right after its correction matches by itself, which says nothing about the item."""
    if not product_ids:
        return {}
    cur.execute('''SELECT c.product_id, (c.counted_at AT TIME ZONE 'America/New_York')::date AS day,
                          bool_or(abs(c.difference_lb) >= %s) AS off
                   FROM stock_counts c LEFT JOIN ledger_current_transactions ct ON ct.id=c.transaction_id
                   WHERE c.product_id=ANY(%s) AND (c.transaction_id IS NULL OR ct.effective_status='posted')
                   GROUP BY 1,2 ORDER BY 1,2''', (MATCH_LB, sorted(set(product_ids))))
    out, run, last = {}, 0, None
    for row in cur.fetchall():
        run = (run if row['product_id'] == last else 0) + 1 if row['off'] else 0
        last = row['product_id']
        out[(row['product_id'], row['day'])] = run
    return out


def _view(row, streaks):
    if not row['stands']:
        status = 'voided'
    elif row['transaction_id'] is None:
        status = 'matched'
    else:
        status = 'reviewed' if row['reviewed_at'] else 'not_reviewed'
    run = streaks.get((row['product_id'], row['day']), 0) if row['stands'] else 0
    return {'id': row['id'], 'product_id': row['product_id'], 'item': row['item'], 'lot_id': row['lot_id'],
            'lot_code': row['lot_code'], 'counted_at': row['counted_at'].isoformat(), 'counted_by': row['counted_by'],
            'expected_lb': float(row['expected_lb']), 'counted_lb': float(row['counted_lb']),
            'difference_lb': float(row['difference_lb']), 'reason': row['reason'], 'receipt_number': row['receipt_number'],
            'transaction_id': row['transaction_id'], 'status': status, 'in_a_row': run, 'flagged': run >= IN_A_ROW,
            'reviewed_by': row['reviewed_by'], 'review_note': row['review_note'],
            'reviewed_at': row['reviewed_at'].isoformat() if row['reviewed_at'] else None}


def fetch(cur, count_id):
    cur.execute(_SELECT + 'WHERE c.id=%s', (count_id,))
    row = cur.fetchone()
    if not row:
        fail(404, 'COUNT_NOT_FOUND', 'FL cannot find this count. Refresh Counts and check the lot number.', 'FL no encuentra este conteo. Actualiza Conteos y revisa el número de lote.')
    return _view(row, _streaks(cur, [row['product_id']]))


def listing(cur, show, limit=300):
    """'open': differences nobody reviewed. 'all': every count, newest first."""
    where = "WHERE c.transaction_id IS NOT NULL AND c.reviewed_at IS NULL AND ct.effective_status='posted' " if show == 'open' else ''
    cur.execute(_SELECT + where + 'ORDER BY c.counted_at DESC, c.id DESC LIMIT %s', (limit,))
    rows = cur.fetchall()
    streaks = _streaks(cur, [r['product_id'] for r in rows])
    return [_view(r, streaks) for r in rows]


def staging_reviews(cur, show='open', *, lot_ids=None, count_id=None):
    """Staging alone cannot establish a whole-lot count. Resolve only with a later
    named Count (including a match). Voiding or moving its correction reopens
    the review, without reversing a separate physical staging observation."""
    cur.execute("SELECT to_regclass('staging_counts') AS relation")
    if not cur.fetchone()['relation']:
        return []
    # Accept a real count even if staging still exceeds the whole lot. Keep
    # review open until the location is reconciled and counted again. Later
    # staging moves must not retroactively qualify the inconsistent count.
    import ingredient_staging
    placed = ingredient_staging.layer_query(cur, ' AND s.lot_id=c.lot_id AND s.recorded_at<=c.entered_at',
                                           ' AND d.recorded_at<=c.entered_at')
    cur.execute(f"""SELECT s.id AS count_id,s.recorded_at,a.name AS counted_by,
                          p.name AS item,l.lot_code,d.*,resolved.id AS resolved_by_count
        FROM staging_counts s
        CROSS JOIN LATERAL jsonb_to_recordset(s.expected->'deferred') AS d(
            lot_id int,book_lb numeric,staged_lb numeric,observed_lb numeric,delta_lb numeric,reason text)
        JOIN lots l ON l.id=d.lot_id JOIN products p ON p.id=l.product_id
        JOIN actors a ON a.id=s.actor_id
        LEFT JOIN LATERAL (
            SELECT c.id FROM stock_counts c
            LEFT JOIN transactions t ON t.id=c.transaction_id
            LEFT JOIN ledger_current_transactions ct ON ct.id=c.transaction_id
            WHERE c.lot_id=d.lot_id AND c.entered_by_actor_id IS NOT NULL
              AND c.entered_at>s.recorded_at AND c.counted_at>s.recorded_at
              AND c.counted_lb >= (SELECT coalesce(sum(m.remaining),0) FROM ({placed}) m WHERE m.remaining>0)
              AND ((c.transaction_id IS NULL AND c.client_request_id IS NOT NULL)
                OR (t.reason_code='stock_count' AND t.ticket_id IS NOT NULL
                    AND ct.effective_status='posted' AND EXISTS (
                        -- A later approved merge carries the correction to the
                        -- surviving lot. An unrelated line reassignment does not.
                        WITH RECURSIVE successors(id) AS (
                            SELECT d.lot_id UNION
                            SELECT m.merged_into_lot_id FROM lots m JOIN successors n ON m.id=n.id
                            WHERE m.status='merged' AND m.merged_into_lot_id IS NOT NULL)
                        SELECT 1 FROM ledger_current_transaction_lines i JOIN successors n ON n.id=i.lot_id
                        WHERE i.transaction_id=t.id)))
            ORDER BY c.entered_at,c.id LIMIT 1
        ) resolved ON true
        WHERE (%s OR resolved.id IS NULL) AND (%s OR d.lot_id=ANY(%s::int[]))
          AND (%s OR s.id=%s) ORDER BY s.id DESC,d.lot_id""",
        (show == 'all', lot_ids is None, lot_ids, count_id is None, count_id))
    return [dict(row) for row in cur.fetchall()]


def check_merged_recount_void(cur, transaction_id):
    """Check the proposed void under the product locks, before committing it.
    A second valid whole-lot count can still keep the review closed."""
    cur.execute("SELECT to_regclass('staging_counts') AS relation")
    if not cur.fetchone()['relation']:
        return
    # A voided Make can restore staged pounds above the whole-lot count.
    # Its staging draws still name the original lots even after a merge.
    cur.execute("""SELECT c.lot_id FROM stock_counts c JOIN lots l ON l.id=c.lot_id
        JOIN transactions t ON t.id=c.transaction_id
        WHERE c.transaction_id=%s AND l.status='merged'
          AND t.reason_code='stock_count' AND t.ticket_id IS NOT NULL
        UNION SELECT i.lot_id FROM ingredient_staging i JOIN lots l ON l.id=i.lot_id
        WHERE i.transaction_id=%s AND i.kind='use' AND l.status='merged'""", (transaction_id, transaction_id))
    original = [r['lot_id'] for r in cur.fetchall()]
    if original and staging_reviews(cur, lot_ids=original):
        fail(409, 'STAGING_RECOUNT_MERGED',
             'Voiding this entry would reopen a staging review on a merged lot. Count the surviving lot instead.',
             'Anular este registro reabriría una revisión de preparación de un lote fusionado. Cuenta el lote que quedó.')


def batches(cur, count_id, limit=200):
    """Every make or pack that used the item between the count before and this count. The count before is
    this lot's own earlier count, or the last one of the item on an earlier day, whichever is later."""
    cur.execute(_SELECT + 'WHERE c.id=%s', (count_id,))
    row = cur.fetchone()
    if not row:
        fail(404, 'COUNT_NOT_FOUND', 'FL cannot find this count. Refresh Counts and check the lot number.', 'FL no encuentra este conteo. Actualiza Conteos y revisa el número de lote.')
    # Corrections by count from before migration 116 also mark a count.
    cur.execute('''SELECT max(at) AS at FROM (
            SELECT c.counted_at AS at, c.lot_id, c.id AS count_id FROM stock_counts c LEFT JOIN ledger_current_transactions ct ON ct.id=c.transaction_id
             WHERE c.product_id=%s AND (c.transaction_id IS NULL OR ct.effective_status='posted')
            UNION ALL
            SELECT t.occurred_at, l.lot_id, NULL FROM ledger_current_transactions t JOIN ledger_current_transaction_lines l ON l.transaction_id=t.id
              JOIN transactions raw ON raw.id=t.id
             WHERE l.product_id=%s AND t.type='adjust' AND t.effective_status='posted' AND raw.reason_code=ANY(%s)
               AND NOT EXISTS (SELECT 1 FROM stock_counts own WHERE own.transaction_id=t.id)) x
        WHERE (at AT TIME ZONE 'America/New_York')::date < %s
           OR (lot_id=%s AND (at < %s OR (at = %s AND count_id < %s)))''',
                (row['product_id'], row['product_id'], list(COUNT_REASONS), row['day'],
                 row['lot_id'], row['counted_at'], row['counted_at'], row['id']))
    since = cur.fetchone()['at']
    cur.execute('''SELECT t.id, t.type, raw.receipt_number, t.occurred_at, raw.created_at, -sum(l.quantity_lb) AS used_lb,
                          array_agg(DISTINCT lot.lot_code ORDER BY lot.lot_code) AS used_lots, o.product, o.lot_code
                   FROM ledger_current_transactions t JOIN transactions raw ON raw.id=t.id
                   JOIN ledger_current_transaction_lines l ON l.transaction_id=t.id AND l.product_id=%s AND l.quantity_lb<0
                   LEFT JOIN lots lot ON lot.id=l.lot_id
                   LEFT JOIN LATERAL (SELECT p.name AS product, ol.lot_code FROM ledger_current_transaction_lines x
                        JOIN products p ON p.id=x.product_id LEFT JOIN lots ol ON ol.id=x.lot_id
                        WHERE x.transaction_id=t.id AND x.quantity_lb>0 ORDER BY x.quantity_lb DESC LIMIT 1) o ON true
                   WHERE t.type IN ('make','pack') AND t.effective_status='posted' AND t.occurred_at<=%s
                     AND (%s::timestamptz IS NULL OR t.occurred_at>%s::timestamptz)
                   GROUP BY t.id, t.type, raw.receipt_number, t.occurred_at, raw.created_at, o.product, o.lot_code
                   ORDER BY t.occurred_at DESC, t.id DESC LIMIT %s''',
                (row['product_id'], row['counted_at'], since, since, limit + 1))
    found = cur.fetchall()
    return {'count': _view(row, _streaks(cur, [row['product_id']])), 'since': since.isoformat() if since else None,
            'more': len(found) > limit,
            'batches': [{'transaction_id': b['id'], 'type': b['type'], 'receipt_number': b['receipt_number'],
                         'when': b['occurred_at'].isoformat(), 'product': b['product'], 'lot_code': b['lot_code'],
                         'used_lb': float(b['used_lb']), 'used_lots': [c for c in b['used_lots'] or [] if c],
                         # Made before the count but typed in after it: the books were still too high at the count.
                         'entered_after_count': b['created_at'] > row['entered_at']} for b in found[:limit]]}


def review(cur, me, count_id, note):
    cur.execute('''SELECT c.id, c.transaction_id, c.reviewed_at, ct.effective_status FROM stock_counts c
                   LEFT JOIN ledger_current_transactions ct ON ct.id=c.transaction_id WHERE c.id=%s FOR UPDATE OF c''', (count_id,))
    row = cur.fetchone()
    if not row:
        fail(404, 'COUNT_NOT_FOUND', 'FL cannot find this count. Refresh Counts and check the lot number.', 'FL no encuentra este conteo. Actualiza Conteos y revisa el número de lote.')
    if row['transaction_id'] is None or row['effective_status'] != 'posted':
        fail(409, 'NOTHING_TO_REVIEW', 'This count has no difference to review, or its correction was voided. Refresh Counts to see where it stands.', 'Este conteo no tiene diferencia que revisar, o su corrección se anuló. Actualiza Conteos para ver cómo está.')
    if row['reviewed_at'] is not None:
        return fetch(cur, count_id), True           # a second tap changes nothing
    cur.execute('UPDATE stock_counts SET reviewed_at=clock_timestamp(), reviewed_by_actor_id=%s, review_note=%s WHERE id=%s',
                (me['id'], (note or '').strip() or None, count_id))
    return fetch(cur, count_id), False


# ---------------------------------------------------------------------------
# 3. Routes
# ---------------------------------------------------------------------------
class MatchRequest(BaseModel):
    lot_id: int = Field(..., gt=0)
    counted_lb: confloat(ge=0, lt=10_000_000)
    occurred_at: Optional[datetime] = None
    movements: str = Field(..., max_length=60)          # from COUNT_MATCHES: the lot as it was compared
    client_request_id: str = Field(..., min_length=8, max_length=100)
    client_source: Optional[str] = Field(None, max_length=40)


class ReviewRequest(BaseModel):
    note: Optional[str] = Field(None, max_length=1000)


def _me(api, request):
    import purchase_requests            # late: exceptions_enforcement loads this module first
    return purchase_requests._me(api, request)


def require_reviewer(cur, me):
    import purchase_requests
    if purchase_requests.who(cur, me) not in REVIEWERS:
        fail(403, 'COUNTS_ARTURO_MICHAEL_ONLY', 'Only Arturo or Michael review count differences.',
             'Solo Arturo o Michael revisan las diferencias de conteo.')


def register_routes(app, api):
    # Left out of the published API description on purpose: no GPT or connector may offer them.
    @app.get('/stock-counts', include_in_schema=False)
    def list_stock_counts(request: Request, show: Literal['open', 'all'] = 'open', _: bool = Depends(api.verify_api_key)):
        me = _me(api, request)
        with api.get_transaction() as cur:
            require_reviewer(cur, me)
            if not active(cur):
                return {'available': False, 'counts': [], 'message': 'Counts are not switched on yet.',
                        'message_es': 'Los conteos aún no están activados.'}
            return {'available': True, 'show': show, 'in_a_row': IN_A_ROW, 'counts': listing(cur, show),
                    'staging_reviews': staging_reviews(cur, show)}

    @app.get('/stock-counts/{count_id}/batches', include_in_schema=False)
    def stock_count_batches(count_id: int, request: Request, _: bool = Depends(api.verify_api_key)):
        me = _me(api, request)
        with api.get_transaction() as cur:
            require_reviewer(cur, me)
            if not active(cur):
                _off()
            return batches(cur, count_id)

    @app.post('/stock-counts', status_code=201, include_in_schema=False)
    def record_matching_count(req: MatchRequest, request: Request, _: bool = Depends(api.verify_api_key)):
        me = _me(api, request)
        permissions.require('adjust', me)
        with api.get_transaction() as cur:
            if not active(cur):
                _off()
            saved, replayed = match(api, cur, me, req)
            if not replayed:
                api._record_actor_write(cur, request, 'stock_counts', saved['id'])
            return {'count': saved, 'replayed': replayed}

    @app.post('/stock-counts/{count_id}/review', include_in_schema=False)
    def review_stock_count(count_id: int, req: ReviewRequest, request: Request, _: bool = Depends(api.verify_api_key)):
        me = _me(api, request)
        with api.get_transaction() as cur:
            require_reviewer(cur, me)
            if not active(cur):
                _off()
            saved, replayed = review(cur, me, count_id, req.note)
            if not replayed:
                api._record_actor_write(cur, request, 'stock_counts', count_id)
            return {'count': saved, 'replayed': replayed}
