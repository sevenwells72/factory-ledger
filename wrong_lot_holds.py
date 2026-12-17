"""Holds after a wrong-lot correction (migration 119; Michael, 2026-12-16).

A wrong-lot correction (wrong_lot.py) always saves first. This runs after it, inside its
own savepoint, and can never stop it, change it or undo it. It writes no stock line.

Oats (the correction is on a kosher-controlled ingredient). A batch is judged only when it
is Sunshine, Setton Farms or extra-kosher and was MADE in the Yoshon season:
  * batch known, really used oats not marked Yoshon: that batch is held, "certain";
  * batch known, other oats lot not known: that batch is held, "possible";
  * batch not known: every such batch that used the wrongly recorded oats lot and still has
    stock here, in the batch lot or in anything packed from it, is held, "possible". When
    the wrongly recorded lot is not known either, that is every such batch recorded with
    another lot of these oats;
  * really used oats marked Yoshon: nothing.
Any other product: only when the lot really used is itself on hold. The packed lot of the
known entry goes on the same hold (one release frees both); with the entry not known, each
packed lot that used the wrongly recorded lot and still has stock is held as "possible".

A hold covers the batch and every lot made or packed from it, through recorded entries and
corrected ones (never through a "possible" link). Each held batch is one WRONG_LOT_HOLD item
on Michael's review list, released there one at a time (lot_holds.release). Voiding the
correction, or a later correction, releases nothing.

Michael gets one notice, emailed, for each correction that holds something or has shipments
to look at; it takes the place of the "two kinds of lot" and "over 500 lb" emails for that
correction. Shipments are listed, never changed.

Never silent: `wrong_lot_hold_checks` keeps what each correction's check found. When the
hold cannot be saved, the correction stands, Michael is told by email and on the review
list, and it is tried again after a few seconds, minutes, and every night
(scripts/exceptions_sweep.py), also when nothing at all could be written about it.
"""
import logging
import threading
import time

import psycopg2.errors
from fastapi import HTTPException
from psycopg2.extras import Json

import kosher_oats
import kosher_tiers
import lot_holds
import permissions
import person_notices
import wrong_lot
import yashan_season

logger = logging.getLogger(__name__)

MARKER = '119_wrong_lot_holds'
REASON, KIND = lot_holds.CORRECTION_REASON, lot_holds.CORRECTION_KIND
CERTAIN, POSSIBLE = 'certain', 'possible'
NONE, HELD, REPORTED, FAILED = 'none', 'held', 'reported', 'failed'
EPSILON = 0.005
BUSY_SECONDS = 2.0          # how long a busy lot is tried again inside the correction
BUSY_PAUSE = 0.2
RETRY_DELAYS = (5, 60, 300, 900)
BODY_LIMIT = 95000         # 119 lets a notice be this long, so the one email lists every shipment
LOCK_WAIT, WORK_TIME = '300ms', '10s'      # the correction is not committed yet: never wait long for anything
NOTICE_KIND = 'wrong_lot_hold'

_worker = {'lock': threading.Lock(), 'thread': None, 'again': False}


def active(cur):
    cur.execute('SELECT 1 FROM migration_markers WHERE name=%s', (MARKER,))
    return cur.fetchone() is not None and lot_holds.active(cur)


lb = wrong_lot.lb


# ---------------------------------------------------------------------------
# 1. Which batches a correction concerns (read only)
# ---------------------------------------------------------------------------
# The day an entry happened, with a date that was amended later.
_DAY = """COALESCE(CASE WHEN eff.effective_record->>'business_date' IS DISTINCT FROM raw.business_date::text
                           THEN (eff.effective_record->>'business_date')::date
                      WHEN (eff.effective_record->>'occurred_at')::timestamptz IS DISTINCT FROM raw.occurred_at
                           THEN ((eff.effective_record->>'occurred_at')::timestamptz AT TIME ZONE 'America/New_York')::date END,
                 raw.business_date, (raw.timestamp AT TIME ZONE 'America/New_York')::date)"""
_OUTPUTS = """
    SELECT DISTINCT o.lot_id, l.lot_code, p.id AS product_id, p.name AS product_name, p.brand, p.kosher_tier, raw.id AS entry_id,
           (to_jsonb(p)->>'needs_yoshon')::boolean AS needs_yoshon,
           COALESCE((wt.draft->'make_customer'->>'needs_yoshon')::boolean,false) AS customer_needs_yoshon,
           raw.receipt_number, """ + _DAY + """ AS made_on
    FROM transactions raw JOIN ledger_current_transactions eff ON eff.id=raw.id
    JOIN ledger_current_transaction_lines o ON o.transaction_id=raw.id AND o.quantity_lb>0
    JOIN lots l ON l.id=o.lot_id JOIN products p ON p.id=o.product_id
    LEFT JOIN write_tickets wt ON wt.id=raw.ticket_id AND wt.action='make'
    WHERE raw.type IN ('make','pack') AND {where}
    ORDER BY made_on, o.lot_id
"""


def _known_outputs(cur, entry_id):
    """What the named entry made or packed, also when it was voided since (it can be restored)."""
    cur.execute(_OUTPUTS.format(where='raw.id=%(id)s'), {'id': entry_id})
    return [dict(r) for r in cur.fetchall()]


def _users(cur, *, lot_id=None, product_id=None, except_lot_id=None):
    """What posted Makes and Packs made from this lot, or from any lot of this product but one.
    An entry that an earlier correction moved onto the lot counts as using it."""
    uses = 'i.lot_id=%(lot)s' if lot_id is not None else 'i.product_id=%(product)s AND i.lot_id IS DISTINCT FROM %(other)s'
    used = ('u.lot_id=%(lot)s' if lot_id is not None else 'u.product_id=%(product)s AND u.lot_id IS DISTINCT FROM %(other)s')
    cur.execute(_OUTPUTS.format(where=f"""
        EXISTS (SELECT 1 FROM ledger_current_transactions t WHERE t.id=raw.id AND t.effective_status='posted')
        AND (EXISTS (SELECT 1 FROM ledger_current_transaction_lines i
                     WHERE i.transaction_id=raw.id AND i.quantity_lb<0 AND {uses})
             OR EXISTS (SELECT 1 FROM wrong_lot_corrections c
                        JOIN ledger_current_transactions ct ON ct.id IN (c.transaction_id, c.second_transaction_id)
                             AND ct.effective_status='posted'
                        JOIN ledger_current_transaction_lines u ON u.transaction_id=ct.id AND u.quantity_lb<0
                        WHERE c.entry_transaction_id=raw.id AND c.recorded_lot_id IS NOT NULL AND {used}))"""),
                {'lot': lot_id, 'product': product_id, 'other': except_lot_id})
    return [dict(r) for r in cur.fetchall()]


def decide(cur, facts):
    """{'certainty', 'basis', 'lots': [batch or packed lots], 'roots': [...]}, or None: no hold rule applies.

    `facts`: product_id, recorded_lot_id, used_lot_id, entry_id (any may be None but the product)."""
    recorded, used, entry = facts['recorded_lot_id'], facts['used_lot_id'], facts['entry_id']
    if used is not None:
        cur.execute('SELECT kosher_tier FROM lots WHERE id=%s', (used,))
        used_tier = (cur.fetchone() or {}).get('kosher_tier') or kosher_oats.REGULAR
    if kosher_oats.active(cur) and kosher_oats.is_controlled(cur, facts['product_id']):
        if used is not None and used_tier == kosher_tiers.EXTRA:
            return None
        if entry is not None:
            lots, certainty = _known_outputs(cur, entry), CERTAIN if used is not None else POSSIBLE
        else:
            lots, certainty = (_users(cur, lot_id=recorded) if recorded is not None
                               else _users(cur, product_id=facts['product_id'], except_lot_id=used)), POSSIBLE
        season = {}
        for day in {lot['made_on'] for lot in lots}:
            season[day] = yashan_season.in_season(cur, day)
        lots = [lot for lot in lots if kosher_oats.uses_kosher_oats(lot) and season[lot['made_on']]]
        return {'certainty': certainty, 'basis': 'oats', 'lots': lots, 'roots': []} if lots else None
    if used is None:
        return None
    roots = sorted({h['root_id'] for h in lot_holds.open_holds(cur, [used]).get(used, [])})
    if not roots:
        return None
    if entry is not None:
        lots, certainty = _known_outputs(cur, entry), CERTAIN
    else:
        lots, certainty = (_users(cur, lot_id=recorded) if recorded is not None
                           else _users(cur, product_id=facts['product_id'], except_lot_id=used)), POSSIBLE
    return {'certainty': certainty, 'basis': 'held_lot', 'lots': lots, 'roots': roots} if lots else None


def _steps(cur):
    """{lot: [lots made or packed from it]}, by posted entries and by corrections whose entry is known."""
    cur.execute("""
        WITH lines AS MATERIALIZED (
            SELECT i.transaction_id, i.lot_id, i.quantity_lb FROM ledger_current_transaction_lines i
            JOIN ledger_current_transactions t ON t.id=i.transaction_id
            WHERE t.effective_status='posted' AND t.type IN ('make','pack') AND i.lot_id IS NOT NULL
        )
        SELECT DISTINCT i.lot_id AS source, o.lot_id AS target FROM lines i
        JOIN lines o ON o.transaction_id=i.transaction_id AND o.quantity_lb>0
        WHERE i.quantity_lb<0 AND i.lot_id<>o.lot_id
        UNION
        SELECT u.lot_id, o.lot_id FROM wrong_lot_corrections c
        JOIN ledger_current_transactions ct ON ct.id IN (c.transaction_id, c.second_transaction_id) AND ct.effective_status='posted'
        JOIN ledger_current_transaction_lines u ON u.transaction_id=ct.id AND u.quantity_lb<0
        JOIN lines o ON o.transaction_id=c.entry_transaction_id AND o.quantity_lb>0
        WHERE c.recorded_lot_id IS NOT NULL AND u.lot_id<>o.lot_id
        ORDER BY 1, 2""")
    steps = {}
    for row in cur.fetchall():
        steps.setdefault(row['source'], []).append(row['target'])
    return steps


def _spread(steps, start):
    """This lot and everything made or packed from it, nearest first."""
    order, seen = [start], {start}
    for lot_id in order:
        for target in steps.get(lot_id, []):
            if target not in seen:
                seen.add(target)
                order.append(target)
    return order


def _stock(cur, lot_ids):
    cur.execute("""
        SELECT l.id AS lot_id, l.lot_code, p.name AS product_name,
               COALESCE((SELECT SUM(i.quantity_lb) FROM ledger_current_transaction_lines i
                         JOIN ledger_current_transactions t ON t.id=i.transaction_id AND t.effective_status='posted'
                         WHERE i.lot_id=l.id), 0) AS on_hand_lb
        FROM lots l JOIN products p ON p.id=l.product_id WHERE l.id=ANY(%s)""", (sorted(lot_ids),))
    return {r['lot_id']: dict(r, on_hand_lb=round(float(r['on_hand_lb']), 4)) for r in cur.fetchall()}


def _shipments(cur, lot_ids):
    """{lot: [shipments]}: what was recorded on the lot, and shipments corrected onto it."""
    cur.execute("""
        WITH shipped AS (
            SELECT i.lot_id, i.product_id, t.id AS transaction_id, -SUM(i.quantity_lb) AS quantity_lb, false AS corrected
            FROM ledger_current_transactions t JOIN ledger_current_transaction_lines i ON i.transaction_id=t.id
            WHERE t.effective_status='posted' AND t.type='ship' AND i.quantity_lb<0 AND i.lot_id=ANY(%(lots)s)
            GROUP BY i.lot_id, i.product_id, t.id
            UNION ALL
            SELECT u.lot_id, u.product_id, t.id, -SUM(u.quantity_lb), true
            FROM wrong_lot_corrections c
            JOIN ledger_current_transactions t ON t.id=c.entry_transaction_id AND t.effective_status='posted' AND t.type='ship'
            JOIN ledger_current_transactions ct ON ct.id IN (c.transaction_id, c.second_transaction_id) AND ct.effective_status='posted'
            JOIN ledger_current_transaction_lines u ON u.transaction_id=ct.id AND u.quantity_lb<0
            WHERE c.recorded_lot_id IS NOT NULL AND u.lot_id=ANY(%(lots)s)
            GROUP BY u.lot_id, u.product_id, t.id
        )
        SELECT s.*, eff.effective_record->>'customer_name' AS customer_name, eff.effective_record->>'order_reference' AS order_reference,
               l.lot_code, to_char(""" + _DAY + """, 'YYYY-MM-DD') AS shipped_on,
               ARRAY(SELECT so.order_number FROM sales_order_shipments x JOIN sales_order_lines sol ON sol.id=x.sales_order_line_id
                     JOIN sales_orders so ON so.id=sol.sales_order_id
                     WHERE x.transaction_id=s.transaction_id AND sol.product_id=s.product_id
                     UNION
                     SELECT so.order_number FROM shipment_lines x JOIN sales_order_lines sol ON sol.id=x.sales_order_line_id
                     JOIN sales_orders so ON so.id=sol.sales_order_id
                     WHERE x.transaction_id=s.transaction_id AND x.product_id=s.product_id
                     ORDER BY 1) AS order_numbers
        FROM shipped s JOIN transactions raw ON raw.id=s.transaction_id JOIN ledger_current_transactions eff ON eff.id=raw.id JOIN lots l ON l.id=s.lot_id
        ORDER BY shipped_on, s.transaction_id, s.lot_id""", {'lots': sorted(lot_ids)})
    found = {}
    for row in cur.fetchall():
        item = {'lot_id': row['lot_id'], 'lot_code': row['lot_code'], 'transaction_id': row['transaction_id'],
                'customer_name': row['customer_name'], 'order': ', '.join(row['order_numbers']) or row['order_reference'],
                'shipped_on': row['shipped_on'], 'quantity_lb': round(float(row['quantity_lb']), 4)}
        if row['corrected']:
            item['corrected'] = True
        found.setdefault(row['lot_id'], []).append(item)
    return found


def survey(cur, facts):
    """Everything this correction would hold or report, worked out fresh; None when no rule applies."""
    plan = decide(cur, facts)
    if not plan:
        return None
    steps = _steps(cur)
    spread = {lot['lot_id']: _spread(steps, lot['lot_id']) for lot in plan['lots']}
    every = {i for ids in spread.values() for i in ids}
    stock, shipped = _stock(cur, every), _shipments(cur, every)
    plan['every_lot_id'] = sorted(every)
    known = facts['entry_id'] is not None
    batches = []
    for lot in plan['lots']:
        ids = spread[lot['lot_id']]
        lots = [stock[i] for i in ids]
        here = round(sum(max(x['on_hand_lb'], 0) for x in lots), 4)
        gone = [s for i in ids for s in shipped.get(i, [])]
        batches.append({'lot_id': lot['lot_id'], 'lot_code': lot['lot_code'], 'product_id': lot['product_id'],
                        'product_name': lot['product_name'], 'made_on': lot['made_on'].isoformat(),
                        'receipt_number': lot['receipt_number'], 'lots': lots, 'shipments': gone, 'on_hand_lb': here,
                        'shipped_lb': round(sum(s['quantity_lb'] for s in gone), 4),
                        # A known batch is held whatever is left of it; a possible one only while something is here.
                        'hold': known or any(x['on_hand_lb'] > EPSILON for x in lots)})
    plan['batches'] = batches
    return plan


# ---------------------------------------------------------------------------
# 2. The words
# ---------------------------------------------------------------------------
def _names(facts):
    r, u = facts['recorded_lot_code'], facts['used_lot_code']
    return (f'lot {r}' if r else 'a lot that is not known', f'lot {u}' if u else 'another lot that is not known',
            f'el lote {r}' if r else 'un lote que no se sabe cuál es', f'el lote {u}' if u else 'otro lote que no se sabe cuál es')


def why(facts, plan):
    """Why a batch of this plan is on hold: {'short', 'short_es', 'why', 'why_es'}."""
    r, u, r_es, u_es = _names(facts)
    number, pounds, product = facts['receipt_number'] or f'#{facts["transaction_id"]}', lb(facts['lb']), facts['product_name']
    said = f'Wrong-lot correction {number}: {pounds} lb of {product} recorded on {r} really came from {u}.'
    said_es = f'Corrección de lote {number}: {pounds} lb de {product} registradas en {r_es} salieron realmente de {u_es}.'
    if plan['basis'] == 'held_lot':
        if plan['certainty'] == CERTAIN:
            return {'short': 'made or packed from a lot that is on hold', 'short_es': 'hecho o empacado con un lote retenido',
                    'why': f'CERTAIN. {said} That lot is on hold, so what was packed from it is on hold too.',
                    'why_es': f'SEGURO. {said_es} Ese lote está retenido, así que lo empacado con él también queda retenido.'}
        return {'short': 'only POSSIBLE: it may come from a lot that is on hold',
                'short_es': 'solo POSIBLE: puede venir de un lote retenido',
                'why': f'ONLY POSSIBLE. {said} That lot is on hold. It is not known which entry used it; this lot may come from it.',
                'why_es': f'SOLO POSIBLE. {said_es} Ese lote está retenido. No se sabe cuál entrada lo usó; este lote puede venir de él.'}
    if plan['certainty'] == CERTAIN:
        return {'short': 'made with oats that are not marked Yoshon', 'short_es': 'hecho con avena que no está marcada Yoshon',
                'why': f'CERTAIN. {said} That lot is not marked Yoshon, and this batch used it.',
                'why_es': f'SEGURO. {said_es} Ese lote no está marcado Yoshon, y esta tanda lo usó.'}
    short = {'short': 'only POSSIBLE: it may have used oats that are not Yoshon',
             'short_es': 'solo POSIBLE: pudo usar avena que no es Yoshon'}
    if facts['entry_id'] is not None:
        return dict(short, why=f'ONLY POSSIBLE. {said} This batch used them, and they may not be Yoshon.',
                    why_es=f'SOLO POSIBLE. {said_es} Esta tanda las usó, y pueden no ser Yoshon.')
    tail = (' That lot is not marked Yoshon.', ' Ese lote no está marcado Yoshon.') if facts['used_lot_id'] else \
           (' It may not be Yoshon.', ' Puede no ser Yoshon.')
    link = ((f'It is not known which batch used them. This batch used {r}, so it may be the one.',
             f'No se sabe cuál tanda las usó. Esta tanda usó {r_es}, así que puede ser esa.') if facts['recorded_lot_id'] else
            ('It is not known which batch used them, so this batch may be the one.',
             'No se sabe cuál tanda las usó, así que puede ser esta.'))
    return dict(short, why=f'ONLY POSSIBLE. {said}{tail[0]} {link[0]}', why_es=f'SOLO POSIBLE. {said_es}{tail[1]} {link[1]}')


def _batch_name(b, es=0):
    return f'{b["product_name"]} {("lot", "lote")[es]} {b["lot_code"]}'


def _ship_text(s, es=0):
    return ', '.join(x for x in (
        s['customer_name'] or ('customer not named', 'cliente sin nombre')[es],
        f'{("order", "pedido")[es]} {s["order"]}' if s['order'] else None, s['shipped_on'],
        f'{("lot", "lote")[es]} {s["lot_code"]}', f'{lb(s["quantity_lb"])} lb') if x) + (
        (' (corrected onto this lot)', ' (corregido a este lote)')[es] if s.get('corrected') else '')


def _batch_text(b, certainty, es, level):
    """One batch of the email. level 0: everything; 1: totals for the lots, the first shipments; 2: one line."""
    held = b['hold']
    head = {CERTAIN: ('CERTAIN', 'SEGURO'), POSSIBLE: ('ONLY POSSIBLE', 'SOLO POSIBLE')}[certainty][es]
    here = [x for x in b['lots'] if x['on_hand_lb'] > EPSILON]
    if level == 2:
        return (f'{head}: {_batch_name(b, es)}, ' + ((f'{lb(b["on_hand_lb"])} lb here', f'{lb(b["on_hand_lb"])} lb aquí')[es])
                + ((f', {lb(b["shipped_lb"])} lb shipped', f', {lb(b["shipped_lb"])} lb enviadas')[es] if b['shipments'] else '') + '.')
    text = f'{head}: {_batch_name(b, es)}, ' + (f'made {b["made_on"]}', f'hecho el {b["made_on"]}')[es] + '. '
    if held:
        names = ('; '.join(f'{x["product_name"]} {("lot", "lote")[es]} {x["lot_code"]} {lb(x["on_hand_lb"])} lb' for x in here)
                 if level == 0 else f'{lb(b["on_hand_lb"])} lb')
        text += (f'Still here, on hold now: {names or "nothing in stock"}. ',
                 f'Aún aquí, retenido ahora: {names or "nada en inventario"}. ')[es]
    shipped = b['shipments'] if level == 0 else b['shipments'][:3]
    if shipped:
        text += ('Already shipped, not changed: ', 'Ya enviado, sin cambios: ')[es] + '; '.join(_ship_text(s, es) for s in shipped)
        left = len(b['shipments']) - len(shipped)
        text += ((f'; and {left} more, listed on the review list', f'; y {left} más, en la lista de revisión')[es] if left else '') + '.'
    else:
        text += ('Nothing shipped.', 'Nada enviado.')[es]
    return text.strip()


def _email(facts, plan, es=0):
    """The one notice for this correction: batches, oats lots, pounds, holds, possible ones, shipments."""
    held, gone = [b for b in plan['batches'] if b['hold']], [b for b in plan['batches'] if not b['hold'] and b['shipments']]
    certainty = plan['certainty']
    number = facts['receipt_number'] or f'#{facts["transaction_id"]}'
    r, u, r_es, u_es = _names(facts)
    tiers = facts['labels']
    side = lambda name, tier: name + (f' ({tier})' if tier else '')
    intro = (f'Wrong-lot correction {number}' + (f' by {facts["actor_name"]}' if facts['actor_name'] else '')
             + f': {facts["product_name"]}, {lb(facts["lb"])} lb recorded on {side(r, tiers["recorded"])} really came from '
             f'{side(u, tiers["used"])}. '
             + (f'Corrected entry: {facts["entry_label"]}.' if facts['entry_label'] else 'The batch or shipment is not known.'),
             f'Corrección de lote {number}' + (f' de {facts["actor_name"]}' if facts['actor_name'] else '')
             + f': {facts["product_name"]}, {lb(facts["lb"])} lb registradas en {side(r_es, tiers["recorded_es"])} salieron realmente de '
             f'{side(u_es, tiers["used_es"])}. '
             + (f'Entrada corregida: {facts["entry_label_es"]}.' if facts['entry_label_es'] else 'No se sabe cuál tanda o envío fue.'))[es]
    parts = [intro]
    if held:
        n, pounds = len(held), lb(sum(b['on_hand_lb'] for b in _distinct(held)))
        if certainty == CERTAIN:
            parts.append((f'ON HOLD NOW, certain: {n} batch{"es" if n > 1 else ""} and everything packed from '
                          f'{"them" if n > 1 else "it"}, {pounds} lb still here.',
                          f'RETENIDO AHORA, seguro: {n} tanda{"s" if n > 1 else ""} y todo lo empacado con '
                          f'{"ellas" if n > 1 else "ella"}, {pounds} lb aún aquí.')[es])
        else:
            parts.append((f'ON HOLD NOW, only POSSIBLE: {n} batch{"es" if n > 1 else ""} and everything packed from '
                          f'{"them" if n > 1 else "it"}, {pounds} lb still here. Release the ones that are fine, one by one.',
                          f'RETENIDO AHORA, solo POSIBLE: {n} tanda{"s" if n > 1 else ""} y todo lo empacado con '
                          f'{"ellas" if n > 1 else "ella"}, {pounds} lb aún aquí. Libera las que estén bien, una por una.')[es])
    tail = []
    if facts['lb'] > 500:
        tail.append(('This correction is over 500 lb.', 'Esta corrección es de más de 500 lb.')[es])
    if plan.get('late'):
        tail.append(('FL could not save this hold when the correction was recorded; it is saved now. What shipped in between is in the list.',
                     'FL no pudo guardar esta retención cuando se registró la corrección; ya está guardada. Lo enviado mientras tanto está en la lista.')[es])
    tail.append(('No stock and no shipment was changed by the hold, and no customer was contacted. Only you can release a hold, on the '
                 'review list. Voiding the correction does not release it.',
                 'La retención no cambió inventario ni envíos, y no se contactó a ningún cliente. Solo tú puedes liberar una retención, en '
                 'la lista de revisión. Anular la corrección no la libera.')[es])
    for level in (0, 1, 2):
        body = list(parts) + [_batch_text(b, certainty, es, level) for b in held]
        if gone:
            body.append(('Nothing left here, so not on hold, but possible too:', 'Ya no queda nada aquí, así que no se retiene, pero también es posible:')[es])
            body += [_batch_text(b, certainty, es, level) for b in gone]
        text = '\n\n'.join(body + tail)
        if len(text) <= BODY_LIMIT:
            return text
    short, rows, room = '\n\n'.join(parts), body[len(parts):], BODY_LIMIT - len('\n\n'.join(parts + tail)) - 160
    kept = []
    for row in rows:
        if sum(len(x) + 2 for x in kept) + len(row) > room:
            break
        kept.append(row)
    more = (f'And {len(rows) - len(kept)} more. The review list in Factory Ledger has every one, with its shipments.',
            f'Y {len(rows) - len(kept)} más. La lista de revisión de Factory Ledger las tiene todas, con sus envíos.')[es]
    return '\n\n'.join([short, *kept, more, *tail])


def _distinct(batches):
    """Batches whose lots are not counted twice in a total (one batch can hold another's lots)."""
    seen, result = set(), []
    for b in batches:
        fresh = [x for x in b['lots'] if x['lot_id'] not in seen]
        seen.update(x['lot_id'] for x in fresh)
        result.append({'on_hand_lb': round(sum(max(x['on_hand_lb'], 0) for x in fresh), 4)})
    return result


def _subject(facts, plan, es=0):
    number = facts['receipt_number'] or f'#{facts["transaction_id"]}'
    held = sum(b['hold'] for b in plan['batches'])
    if not held:
        return (f'Wrong-lot correction {number}: shipped batches to look at, nothing left to hold',
                f'Corrección de lote {number}: tandas enviadas por revisar, nada que retener')[es]
    if plan['certainty'] == CERTAIN:
        return (f'ON HOLD after wrong-lot correction {number}: {_batch_name(plan["batches"][0])}',
                f'RETENIDO por la corrección de lote {number}: {_batch_name(plan["batches"][0], 1)}')[es]
    return (f'ON HOLD, only possible, after wrong-lot correction {number}: {held} batch{"es" if held > 1 else ""}',
            f'RETENIDO, solo posible, por la corrección de lote {number}: {held} tanda{"s" if held > 1 else ""}')[es]


def draft_warning(cur, info, product_id, entry_id):
    """What will be put on hold, said before saving. A note only; never raises."""
    try:
        done, plan = _guarded(cur, 'wrong_lot_hold_draft_sp', lambda: survey(cur, {
            'product_id': product_id, 'recorded_lot_id': info['recorded_lot_id'], 'used_lot_id': info['used_lot_id'], 'entry_id': entry_id}))
        if not done:
            raise plan
    except Exception:
        logger.exception('WRONG_LOT_HOLD draft note failed (the correction is not affected)')
        return None
    held = [b for b in (plan or {}).get('batches', []) if b['hold']]
    if not held:
        return None
    names, names_es = ('; '.join(_batch_name(b, es) for b in held[:8]) + (
        (f'; and {len(held) - 8} more', f'; y {len(held) - 8} más')[es] if len(held) > 8 else '') for es in (0, 1))
    if plan['certainty'] == CERTAIN:
        return {'code': 'WRONG_LOT_HOLD', 'requires_ack': False,
                'message': f'It is recorded, and this goes ON HOLD with everything packed from it: {names}. Michael is emailed at once '
                           'and only he can release it.',
                'message_es': f'Se registra, y esto queda RETENIDO con todo lo empacado con ello: {names_es}. Se avisa a Michael por '
                              'correo de inmediato y solo él puede liberarlo.'}
    return {'code': 'WRONG_LOT_HOLD', 'requires_ack': False,
            'message': f'It is recorded, and {len(held)} batch{"es go" if len(held) > 1 else " goes"} ON HOLD as only POSSIBLE, with '
                       f'everything packed from {"them" if len(held) > 1 else "it"}: {names}. Michael is emailed at once and releases '
                       'the ones that are fine. Choosing the batch and the other lot, when they are known, holds less.',
            'message_es': f'Se registra, y {len(held)} tanda{"s quedan RETENIDAS" if len(held) > 1 else " queda RETENIDA"} como solo '
                          f'POSIBLE, con todo lo empacado con {"ellas" if len(held) > 1 else "ella"}: {names_es}. Se avisa a Michael por '
                          'correo de inmediato y él libera las que estén bien. Elegir la tanda y el otro lote, si se saben, retiene menos.'}


# ---------------------------------------------------------------------------
# 3. Placing the holds
# ---------------------------------------------------------------------------
def _facts(cur, transaction_id):
    """One saved correction, as recorded. None when it is gone or voided."""
    cur.execute('''SELECT c.transaction_id, c.product_id, c.recorded_lot_id, c.used_lot_id, c.entry_transaction_id AS entry_id,
                          c.quantity_lb, p.name AS product_name, COALESCE(w.receipt_number, raw.receipt_number) AS receipt_number,
                          raw.ticket_id, raw.entered_by_actor_id AS actor_id, who.name AS actor_name
                   FROM wrong_lot_corrections c
                   JOIN ledger_current_transactions t ON t.id=c.transaction_id AND t.effective_status='posted'
                   JOIN transactions raw ON raw.id=t.id JOIN products p ON p.id=c.product_id
                   LEFT JOIN write_tickets w ON w.id=raw.ticket_id LEFT JOIN actors who ON who.id=raw.entered_by_actor_id
                   WHERE c.transaction_id=%s''', (transaction_id,))
    row = cur.fetchone()
    if not row:
        return None
    facts = dict(row, lb=float(row['quantity_lb']), labels={})
    for side in ('recorded', 'used'):
        lot = wrong_lot.lot_row(cur, row[side + '_lot_id']) if row[side + '_lot_id'] else None
        label = kosher_tiers.lot_fields(cur, lot)['kosher_label'] if lot else None
        held = lot and lot_holds.open_holds(cur, [lot['lot_id']])
        facts[side + '_lot_code'] = lot and lot['lot_code']
        facts['labels'][side] = label and label + (', ON HOLD' if held else '')
        facts['labels'][side + '_es'] = label and label + (', RETENIDO' if held else '')
    entry = wrong_lot.one_entry(cur, row['entry_id'], row['recorded_lot_id']) if row['entry_id'] and row['recorded_lot_id'] else None
    voided = ' (voided)', ' (anulada)'
    facts['entry_label'], facts['entry_label_es'] = (
        (wrong_lot.entry_text(entry, es) if entry else f'#{row["entry_id"]}{voided[es]}' if row['entry_id'] else None) for es in (0, 1))
    return facts


def _lock(cur, facts):
    """Lock every lot the holds cover and read again until nothing new appears. Never waits: a busy lot
    raises LockNotAvailable, so this can never be one side of a deadlock with a make, pack, ship or void."""
    locked = set()
    while True:
        plan = survey(cur, facts)
        wanted = set(plan['every_lot_id']) - locked if plan else set()
        if not wanted:
            break
        cur.execute('SELECT id FROM lots WHERE id=ANY(%s) ORDER BY id FOR UPDATE NOWAIT', (sorted(wanted),))
        cur.fetchall()
        locked |= wanted
    if plan and plan['roots']:
        cur.execute('SELECT id, reason_code FROM lot_holds WHERE id=ANY(%s) AND released_at IS NULL ORDER BY id FOR UPDATE NOWAIT',
                    (plan['roots'],))
        plan['roots'] = cur.fetchall()
        if not plan['roots']:       # released a moment ago: the lot really used is free again
            return None
    return plan


def _public(b, certainty, words, **extra):
    return dict({k: b[k] for k in ('lot_id', 'lot_code', 'product_id', 'product_name', 'made_on', 'receipt_number', 'lots', 'shipments',
                                   'on_hand_lb', 'shipped_lb')}, certainty=certainty, why=words['why'], why_es=words['why_es'], **extra)


def _place(cur, facts, plan):
    """Write the holds and their review items. Returns the batches as held."""
    words, certainty, tx, actor = why(facts, plan), plan['certainty'], facts['transaction_id'], facts['actor_id']
    common = {'certainty': certainty, 'basis': plan['basis'], **words, 'correction_transaction_id': tx,
              'correction_receipt': facts['receipt_number']}
    result = []
    for b in plan['batches']:
        if not b['hold']:
            continue
        if plan['basis'] == 'held_lot' and certainty == CERTAIN:
            # The lot really used is on hold: the packed lot goes on that same hold, as any pack from it would.
            for root in plan['roots']:
                for lot in b['lots']:
                    lot_holds._insert(cur, lot['lot_id'], tx, actor, common, root_hold_id=root['id'], reason=root['reason_code'])
            result.append(_public(b, certainty, words, carried_from_hold_ids=[r['id'] for r in plan['roots']]))
            continue
        root = lot_holds._insert(cur, b['lot_id'], tx, actor, dict(common, lot_ids=[x['lot_id'] for x in b['lots']]), reason=REASON)
        for lot in b['lots']:
            if lot['lot_id'] != b['lot_id']:
                lot_holds._insert(cur, lot['lot_id'], tx, actor, dict(common, from_batch_lot_id=b['lot_id']), root_hold_id=root, reason=REASON)
        cur.execute('''INSERT INTO exceptions(kind,status,severity,product_id,lot_id,transaction_id,receipt_number,ticket_id,detail,
                                              owner_actor_id,opened_at)
                       VALUES (%s,'open','warn',%s,%s,%s,%s,%s,%s,%s,clock_timestamp()) RETURNING id''',
                    (KIND, b['product_id'], b['lot_id'], tx, facts['receipt_number'], facts['ticket_id'],
                     Json(dict(_public(b, certainty, words), hold_id=root, actor_id=actor, basis=plan['basis'],
                               correction_receipt=facts['receipt_number'], message=words['why'], message_es=words['why_es'])),
                     permissions.owner_actor_id(cur)))
        result.append(_public(b, certainty, words, hold_id=root, exception_id=cur.fetchone()['id']))
    return result


def _one_at_a_time(cur):
    """Checking a correction and undoing the void of a Make or Pack never overlap: the second one waits until the first
    is committed and then reads what it did. (A check waits only briefly, like for every lock, and is tried again.)"""
    cur.execute("SELECT pg_advisory_xact_lock(hashtext('wrong_lot_holds'))")


def settle(api, cur, transaction_id, late=False):
    """Check one saved correction and place its holds. Raises when anything fails; the caller owns the savepoint."""
    _one_at_a_time(cur)
    facts = _facts(cur, transaction_id)
    if facts is None:
        return {'outcome': NONE, 'told': True}
    plan = _lock(cur, facts)
    batches = plan['batches'] if plan else []
    if plan:
        plan['late'] = late
    held = _place(cur, facts, plan) if plan else []
    words = why(facts, plan) if plan else None
    gone = [_public(b, plan['certainty'], words, held=False) for b in batches if not b['hold'] and b['shipments']]
    outcome = HELD if held else REPORTED if gone else NONE
    detail = {}
    if outcome != NONE:
        detail = {'held': held, 'shipped_out': gone, 'certainty': plan['certainty'],
                  'notice': {'subject': _subject(facts, plan), 'subject_es': _subject(facts, plan, 1),
                             'body': _email(facts, plan), 'body_es': _email(facts, plan, 1)}}
        review = [wrong_lot.PACKED_LOT_HELD] if any('carried_from_hold_ids' in b for b in held) else []
        wrong_lot.review_holds(cur, facts, {'held': held, 'shipped_out': gone}, add=review)
    told = outcome == NONE or _tell(api, cur, facts, detail['notice'])
    _keep(cur, transaction_id, outcome, detail, told)
    return {'outcome': outcome, 'told': told, 'held': held, 'shipped_out': gone,
            'certainty': plan['certainty'] if plan else None}


def _keep(cur, transaction_id, outcome, detail, told):
    cur.execute('''INSERT INTO wrong_lot_hold_checks AS k (transaction_id,outcome,detail,told,failed_at)
                   VALUES (%s,%s,%s,%s,CASE WHEN %s='failed' THEN clock_timestamp() END)
                   ON CONFLICT (transaction_id) DO UPDATE SET outcome=EXCLUDED.outcome, detail=EXCLUDED.detail, told=EXCLUDED.told,
                       failed_at=COALESCE(k.failed_at, EXCLUDED.failed_at), checked_at=clock_timestamp()''',
                (transaction_id, outcome, Json(detail), told, outcome))


def _tell(api, cur, facts, notice, kind=NOTICE_KIND, about=''):
    """Record Michael's notice (emailed right after). True only when it is really on record."""
    key = f'{kind}{about}:{facts["transaction_id"]}'
    person_notices.notify(api, cur, to=['Michael'], kind=kind, source_key=key, body_limit=BODY_LIMIT, subject=notice['subject'], body=notice['body'],
                          subject_es=notice['subject_es'], body_es=notice['body_es'],
                          link=f'receipt.html?number={facts["receipt_number"]}' if facts['receipt_number'] else 'exceptions.html')
    cur.execute('SELECT 1 FROM notices WHERE source_key=%s', (key,))
    return cur.fetchone() is not None


# ---------------------------------------------------------------------------
# 4. Around it: the correction is never affected, and a failure is never silent
# ---------------------------------------------------------------------------
def _guarded(cur, name, work):
    """Run `work` in a savepoint, with short limits on waiting for any lock and on any one query.
    (True, its result), or (False, the error) with everything it wrote undone."""
    cur.execute("SELECT current_setting('lock_timeout') AS lock_wait, current_setting('statement_timeout') AS work_time")
    before = cur.fetchone()
    cur.execute(f'SAVEPOINT {name}')
    try:
        cur.execute("SELECT set_config('lock_timeout',%s,true), set_config('statement_timeout',%s,true)", (LOCK_WAIT, WORK_TIME))
        result = work()
        cur.execute("SELECT set_config('lock_timeout',%s,true), set_config('statement_timeout',%s,true)",
                    (before['lock_wait'], before['work_time']))
        cur.execute(f'RELEASE SAVEPOINT {name}')
        return True, result
    except Exception as exc:
        cur.execute(f'ROLLBACK TO SAVEPOINT {name}')
        cur.execute(f'RELEASE SAVEPOINT {name}')
        return False, exc


def _attempt(api, cur, transaction_id, late=False, seconds=BUSY_SECONDS):
    """settle(), tried again for a moment while a lot is busy."""
    until = time.monotonic() + seconds
    while True:
        done, result = _guarded(cur, 'wrong_lot_hold_sp', lambda: settle(api, cur, transaction_id, late))
        if done or not isinstance(result, psycopg2.errors.LockNotAvailable) or time.monotonic() >= until:
            return done, result
        time.sleep(BUSY_PAUSE)


def after_correction(api, cur, transaction_id):
    """Right after a wrong-lot correction is written, in its transaction. Never raises.

    Returns {'told': True when Michael's one email for this correction is on its way,
             'holds': the facts for the receipt or None, 'warning': the note for the receipt or None}."""
    try:
        done, result = _attempt(api, cur, transaction_id)
    except Exception as exc:        # the savepoint itself could not be handled
        done, result = False, exc
    if done:
        if not result['told']:
            kick(api)
        if result['outcome'] == NONE:
            return {'told': False, 'holds': None, 'warning': None}
        # A notice that could not be recorded now is on record as owed and goes out within seconds, so the
        # other emails of this correction stay away either way: one email.
        return {'told': True, 'warning': _saved_note(result), 'holds': {
            'outcome': result['outcome'], 'certainty': result['certainty'],
            'held': [{k: b[k] for k in ('lot_id', 'lot_code', 'product_name', 'certainty')} for b in result['held']]}}
    logger.error('WRONG_LOT_HOLD_FAILED transaction_id=%s (correction preserved, will be tried again)', transaction_id, exc_info=result)
    told = report_failure(api, cur, transaction_id)
    kick(api)
    return {'told': told, 'holds': {'outcome': FAILED}, 'warning': {
        'code': 'WRONG_LOT_HOLD_SAVED', 'requires_ack': False,
        'message': 'The correction is recorded, but FL could not check or save the hold yet. FL tries again by itself. Do not ship '
                   'Sunshine, Setton Farms or extra-kosher product from this lot until Michael says so.',
        'message_es': 'La corrección está registrada, pero FL aún no pudo revisar o guardar la retención. FL lo intenta otra vez solo. No '
                      'envíes producto Sunshine, Setton Farms o extra-kosher de este lote hasta que Michael lo diga.'}}


def _saved_note(result):
    if not result['held']:
        return None
    names, names_es = (', '.join(_batch_name(b, es) for b in result['held'][:8]) + (
        (f' and {len(result["held"]) - 8} more', f' y {len(result["held"]) - 8} más')[es] if len(result['held']) > 8 else '')
        for es in (0, 1))
    possible = result['certainty'] == POSSIBLE
    return {'code': 'WRONG_LOT_HOLD_SAVED', 'requires_ack': False,
            'message': f'Put ON HOLD{" as only POSSIBLE" if possible else ""} when this was recorded, with everything packed from it: '
                       f'{names}. Only Michael can release a hold. Voiding this correction does not release it.',
            'message_es': f'Quedó RETENIDO{" como solo POSIBLE" if possible else ""} al registrar esto, con todo lo empacado con ello: '
                          f'{names_es}. Solo Michael puede liberar una retención. Anular esta corrección no la libera.'}


def report_failure(api, cur, transaction_id):
    """Say that the hold could not be saved: kept on record, on the review list and by email, each on its own,
    so one that fails does not take the others with it. True when Michael's notice is on record."""
    told = False
    try:
        _guarded(cur, 'wrong_lot_hold_note_sp', lambda: _keep(cur, transaction_id, FAILED, {}, True))
        ok, facts = _guarded(cur, 'wrong_lot_hold_note_sp', lambda: _facts(cur, transaction_id))
        if not ok or facts is None:
            return False
        _guarded(cur, 'wrong_lot_hold_note_sp', lambda: wrong_lot.review_holds(cur, facts, None, add=[wrong_lot.HOLD_FAILED]))
        ok, told = _guarded(cur, 'wrong_lot_hold_note_sp',
                            lambda: _tell(api, cur, facts, _failure_notice(facts), kind=NOTICE_KIND + '_failed'))
        told = ok and told
        if not told:
            logger.error('WRONG_LOT_HOLD_FAILED notice not recorded transaction_id=%s; the nightly job repeats it', transaction_id)
            _guarded(cur, 'wrong_lot_hold_note_sp', lambda: _keep(cur, transaction_id, FAILED, {}, False))
    except Exception:
        logger.exception('WRONG_LOT_HOLD_FAILED could not be recorded transaction_id=%s; it has no check on record, so it is tried again',
                         transaction_id)
        return False
    return told


def _failure_notice(facts):
    number = facts['receipt_number'] or f'#{facts["transaction_id"]}'
    r, u, r_es, u_es = _names(facts)
    return {
        'subject': f'HOLD NOT SAVED after wrong-lot correction {number}',
        'body': (f'Wrong-lot correction {number} is recorded: {facts["product_name"]}, {lb(facts["lb"])} lb recorded on {r} really came '
                 f'from {u}. ' + (f'Corrected entry: {facts["entry_label"]}.' if facts['entry_label'] else 'The batch or shipment is not known.')
                 + '\n\nFL could not check or save the hold that may go with it. NOTHING IS ON HOLD because of this correction yet.'
                 '\n\nFL tries again by itself within minutes and every night, and emails you when the hold is saved. Until then, do not '
                 'let Sunshine, Setton Farms or extra-kosher product made from these lots ship.'),
        'subject_es': f'RETENCIÓN NO GUARDADA tras la corrección de lote {number}',
        'body_es': (f'La corrección de lote {number} está registrada: {facts["product_name"]}, {lb(facts["lb"])} lb registradas en {r_es} '
                    f'salieron realmente de {u_es}. '
                    + (f'Entrada corregida: {facts["entry_label_es"]}.' if facts['entry_label_es'] else 'No se sabe cuál tanda o envío fue.')
                    + '\n\nFL no pudo revisar o guardar la retención que puede llevar. TODAVÍA NO HAY NADA RETENIDO por esta corrección.'
                    '\n\nFL lo intenta otra vez solo en unos minutos y cada noche, y te avisa por correo cuando la retención esté guardada. '
                    'Mientras tanto, no dejes enviar producto Sunshine, Setton Farms o extra-kosher hecho con estos lotes.')}


# A voided correction needs no hold any more, but a hold it did place is still there and Michael must hear of it.
_PENDING = '''
    SELECT c.transaction_id, k.outcome, k.told, k.detail, COALESCE(w.receipt_number, raw.receipt_number) AS receipt_number
    FROM wrong_lot_corrections c JOIN transactions raw ON raw.id=c.transaction_id
    JOIN ledger_current_transactions t ON t.id=c.transaction_id
    LEFT JOIN write_tickets w ON w.id=raw.ticket_id
    LEFT JOIN wrong_lot_hold_checks k ON k.transaction_id=c.transaction_id
    WHERE c.created_at >= (SELECT applied_at FROM migration_markers WHERE name=%s)
      AND (k.transaction_id IS NULL OR k.outcome='failed' OR NOT k.told)
      AND (t.effective_status='posted' OR k.outcome IN ('held','reported'))'''


def retry(transaction, api=None):
    """Try every correction whose hold check failed or never ran, and every notice not yet on record, each in its
    own transaction. Never raises. Returns {'tried', 'held', 'failed'}."""
    counts = {'tried': 0, 'held': 0, 'failed': 0}
    try:
        with transaction() as cur:
            if not active(cur):
                return counts
            cur.execute(_PENDING + ' ORDER BY c.transaction_id', (MARKER,))
            ids = [r['transaction_id'] for r in cur.fetchall()]
    except Exception:
        logger.exception('WRONG_LOT_HOLD retry could not start')
        return dict(counts, failed=1)
    for transaction_id in ids:
        try:
            with transaction() as cur:
                counts['tried'] += 1
                result = _again(api, cur, transaction_id)
                counts['held'] += result == HELD
                counts['failed'] += result == FAILED
        except Exception:
            counts['failed'] += 1
            logger.exception('WRONG_LOT_HOLD retry failed transaction_id=%s; it stays pending', transaction_id)
    return counts


def _again(api, cur, transaction_id):
    # One at a time: the web process and the nightly job never do the same correction together.
    cur.execute('SELECT 1 FROM wrong_lot_corrections WHERE transaction_id=%s FOR UPDATE SKIP LOCKED', (transaction_id,))
    if not cur.fetchone():
        return None
    cur.execute(_PENDING + ' AND c.transaction_id=%s', (MARKER, transaction_id))
    row = cur.fetchone()
    if not row:
        return None
    if row['outcome'] in (HELD, REPORTED):          # the holds are there; only a notice is missing
        owed = [('', row['detail'].get('notice')), *((r['about'], r['notice']) for r in row['detail'].get('restored', []))]
        if not all([_tell(api, cur, row, notice, about=about) for about, notice in owed if notice]):
            logger.error('WRONG_LOT_HOLD notice still not recorded transaction_id=%s; it stays pending', transaction_id)
            return FAILED
        cur.execute('UPDATE wrong_lot_hold_checks SET told=true WHERE transaction_id=%s', (transaction_id,))
        return row['outcome']
    done, result = _attempt(api, cur, transaction_id, late=True)
    if done:
        ok, problem = _guarded(cur, 'wrong_lot_hold_note_sp', lambda: wrong_lot.hold_saved_later(cur, transaction_id))
        if not ok:
            logger.error('WRONG_LOT_HOLD review item not updated transaction_id=%s', transaction_id, exc_info=problem)
        logger.info('WRONG_LOT_HOLD saved later transaction_id=%s outcome=%s told=%s', transaction_id, result['outcome'], result['told'])
        return result['outcome'] if result['told'] else FAILED
    logger.error('WRONG_LOT_HOLD_FAILED again transaction_id=%s; it stays pending', transaction_id, exc_info=result)
    if row['outcome'] is None or not row['told']:
        report_failure(api, cur, transaction_id)
    return FAILED


def kick(api, delays=RETRY_DELAYS, sleep=time.sleep):
    """Try again from this web process after a few seconds, then minutes. The nightly job is behind it. Never raises."""
    try:
        with _worker['lock']:
            if _worker['thread'] is not None and _worker['thread'].is_alive():
                _worker['again'] = True
                return True
            _worker['again'] = False
            _worker['thread'] = threading.Thread(target=_run, args=(api, delays, sleep), daemon=True, name='wrong-lot-holds')
            _worker['thread'].start()
        return True
    except Exception:
        logger.exception('WRONG_LOT_HOLD could not start the retry; the nightly job tries again')
        return False


def _run(api, delays, sleep):
    while True:
        for delay in delays:
            sleep(delay)
            retry(api.get_transaction, api)
        with _worker['lock']:
            if not _worker['again']:
                _worker['thread'] = None
                return
            _worker['again'] = False


# ---------------------------------------------------------------------------
# 5. A voided Make or Pack that is brought back
# ---------------------------------------------------------------------------
def after_restore(api, cur, transaction_id, actor_id):
    """The void of a Make or Pack is undone, so its stock is here again: what is on hold because of the lots it used
    goes on hold with it, and a "Not sure" correction that passed it over because nothing was left now holds it.
    Not guarded: a restore that cannot be held is refused, since nothing else would stop that stock."""
    if not active(cur):
        return
    outputs = _known_outputs(cur, transaction_id)
    if not outputs:
        return
    _one_at_a_time(cur)
    # Lock what came of it and what it came from, and read again until nothing new appears: a Pack from one of
    # these lots either is seen here, or waits for this and then sees the hold.
    locked = set()
    while True:
        steps = _steps(cur)
        wanted = {i for out in outputs for i in _spread(steps, out['lot_id'])}
        wanted = (wanted | {s for s, targets in steps.items() if wanted & set(targets)}) - locked
        if not wanted:
            break
        try:
            cur.execute('SELECT id FROM lots WHERE id=ANY(%s) ORDER BY id FOR UPDATE NOWAIT', (sorted(wanted),))
        except psycopg2.errors.LockNotAvailable:
            raise HTTPException(409, 'One of these lots is being used right now. Nothing was changed; try again in a moment.')
        locked |= wanted
    for out in outputs:
        lots = _spread(steps, out['lot_id'])
        sources = [s for s, targets in steps.items() if out['lot_id'] in targets]
        roots = sorted({h['root_id'] for rows in lot_holds.open_holds(cur, sources).values() for h in rows})
        if roots:
            lot_holds._lock_roots(cur, roots)
            cur.execute('SELECT id, lot_id, reason_code FROM lot_holds WHERE id=ANY(%s) AND released_at IS NULL ORDER BY id', (roots,))
            for root in cur.fetchall():
                for lot_id in lots:
                    if lot_id != root['lot_id']:
                        lot_holds._insert(cur, lot_id, transaction_id, actor_id, {'restored_transaction_id': transaction_id},
                                          root_hold_id=root['id'], reason=root['reason_code'])
    cur.execute('''SELECT c.transaction_id FROM wrong_lot_corrections c JOIN wrong_lot_hold_checks k ON k.transaction_id=c.transaction_id
                   JOIN ledger_current_transactions t ON t.id=c.transaction_id AND t.effective_status='posted'
                   WHERE c.entry_transaction_id IS NULL AND k.outcome<>'failed' ORDER BY 1''')
    for correction in [r['transaction_id'] for r in cur.fetchall()]:
        facts = _facts(cur, correction)
        plan = survey(cur, facts)
        if not plan:
            continue
        cur.execute("SELECT lot_id FROM lot_holds WHERE reason_code=%s AND root_hold_id IS NULL AND detail->>'correction_transaction_id'=%s",
                    (REASON, str(correction)))
        done = {r['lot_id'] for r in cur.fetchall()}
        mine = {o['lot_id'] for o in outputs} - done
        plan['batches'] = [b for b in plan['batches'] if b['lot_id'] in mine and b['hold']]
        if plan['batches']:
            _place(cur, facts, plan)
            notice = {'subject': _subject(facts, plan), 'subject_es': _subject(facts, plan, 1),
                      'body': _email(facts, plan), 'body_es': _email(facts, plan, 1)}
            about = f'_restored:{transaction_id}'
            told = _tell(api, cur, facts, notice, about=about)
            cur.execute('''UPDATE wrong_lot_hold_checks SET outcome='held', told=told AND %s,
                               detail=jsonb_set(detail, '{restored}', COALESCE(detail->'restored','[]'::jsonb) || %s)
                           WHERE transaction_id=%s''', (told, Json([{'about': about, 'notice': notice}]), correction))
            if not told:
                logger.error('WRONG_LOT_HOLD restored transaction_id=%s is held; its notice is tried again', transaction_id)
                kick(api)


def mark_released(cur, holds):
    """The batches a review item lists, with released=True on each one this correction no longer holds."""
    ids = {i for b in holds.get('held') or [] for i in [b.get('hold_id'), *(b.get('carried_from_hold_ids') or [])] if i}
    cur.execute('SELECT id FROM lot_holds WHERE id=ANY(%s) AND released_at IS NULL', (sorted(ids),))
    still = {r['id'] for r in cur.fetchall()}
    return dict(holds, held=[b if {b.get('hold_id'), *(b.get('carried_from_hold_ids') or [])} & still else dict(b, released=True)
                             for b in holds.get('held') or []])


# ---------------------------------------------------------------------------
# 6. For the receipt of the correction, and for putting a batch back on hold
# ---------------------------------------------------------------------------
def certain_links(api, cur):
    """The corrections a hold follows: both lots and the entry known. False before 119 (a hold then follows
    recorded entries only)."""
    return [c for c in wrong_lot.corrections(cur, api) if c['link'] == 'corrected'] if active(cur) else False


# ---------------------------------------------------------------------------
# 7. Release every hold one correction placed, at once (Michael, 2026-12-16)
# ---------------------------------------------------------------------------
def _refuse(status, code, en, es):
    raise HTTPException(status, {'error_code': code, 'message': en, 'message_es': es})


def release_all_plan(cur, exception_id, lock=False):
    """Every hold the correction behind this review item placed and that is still open: the batches, with what was
    packed from each, and `hold_ids`, the exact rows a release would release. Never another correction's hold or a
    hold placed for another reason. Read-only (lock=True takes the row locks first, review items before holds, each
    in id order, as one release does)."""
    cur.execute('SELECT kind, transaction_id FROM exceptions WHERE id=%s', (exception_id,))
    item = cur.fetchone()
    if not item or item['kind'] != KIND:
        _refuse(404, 'CORRECTION_HOLD_NOT_FOUND', 'FL cannot find a correction hold with this number. Refresh the review list and check the number.',
                'FL no encuentra una retención por corrección con este número. Actualiza la lista de revisión y revisa el número.')
    tx = item['transaction_id']
    items = '''SELECT id, lot_id, detail, (detail->>'hold_id')::bigint AS hold_id FROM exceptions
               WHERE kind=%s AND transaction_id=%s AND status IN ('open','escalated') ORDER BY id'''
    cur.execute(items + (' FOR UPDATE' if lock else ''), (KIND, tx))
    batches = cur.fetchall()
    if lock:
        lot_holds._lock_roots(cur, [b['hold_id'] for b in batches])     # nothing joins these holds from here on
    cur.execute('''SELECT h.id, h.lot_id, COALESCE(h.root_hold_id, h.id) AS root_id, h.detail->>'correction_transaction_id' AS placed_by
                   FROM lot_holds h JOIN lot_holds root ON root.id=COALESCE(h.root_hold_id, h.id)
                   WHERE root.id=ANY(%s) AND root.reason_code=%s AND root.transaction_id=%s AND root.released_at IS NULL
                     AND h.released_at IS NULL ORDER BY h.id''', ([b['hold_id'] for b in batches], REASON, tx))
    rows = {}
    for h in cur.fetchall():
        rows.setdefault(h['root_id'], []).append(h)
    lot_ids = {h['lot_id'] for held in rows.values() for h in held}
    stock = _stock(cur, lot_ids)
    # A lot another correction put on one of these holds is not this correction's to release: that batch is left out
    # whole, and is released on its own as before.
    mine = {root: held for root, held in rows.items() if all(h['placed_by'] in (None, str(tx)) for h in held)}
    going = {h['id'] for held in mine.values() for h in held}
    still = {lot_id for lot_id, held in lot_holds.open_holds(cur, lot_ids).items() if any(h['id'] not in going for h in held)}
    listed, left_out = [], []
    for b in batches:
        held = rows.get(b['hold_id'])
        if not held:
            continue
        lots = [dict(stock[i], batch=i == b['lot_id'], stays_on_hold=i in still)
                for i in sorted({h['lot_id'] for h in held}, key=lambda i: (i != b['lot_id'], i))]
        (listed if b['hold_id'] in mine else left_out).append({
            'exception_id': b['id'], 'hold_id': b['hold_id'], 'lot_id': b['lot_id'], 'lot_code': stock[b['lot_id']]['lot_code'],
            'product_name': stock[b['lot_id']]['product_name'], 'made_on': b['detail'].get('made_on'),
            'certainty': b['detail'].get('certainty'), 'lots': lots})
    covered = {x['lot_id']: x for b in listed for x in b['lots']}.values()      # a lot of several batches counts once
    cur.execute('SELECT receipt_number FROM transactions WHERE id=%s', (tx,))
    pounds = lambda lots: round(sum(max(x['on_hand_lb'], 0) for x in lots), 4)     # a negative balance is not stock to ship
    return {'correction_receipt': cur.fetchone()['receipt_number'] or f'#{tx}', 'batches': listed, 'left_out': left_out,
            'hold_ids': sorted(going),
            'on_hand_lb': pounds(covered), 'can_ship_lb': pounds(x for x in covered if not x['stays_on_hold'])}


def release_all(cur, exception_id, hold_ids, release_one):
    """Release everything the plan lists, in the caller's transaction: all of it or nothing. `hold_ids` are the holds
    the person was shown; any difference refuses. `release_one(review item id)` is the ordinary release of one batch,
    with its own receipt, note and record of who pressed."""
    plan = release_all_plan(cur, exception_id, lock=True)
    if not plan['hold_ids'] and not plan['left_out']:
        _refuse(409, 'CORRECTION_HOLDS_RELEASED', 'This correction has no open holds. Nothing was changed. Check the lot history for other holds before shipping.',
                'Esta corrección no tiene retenciones pendientes. No se cambió nada. Revisa si hay otras retenciones en el historial del lote antes de enviar.')
    if sorted(set(hold_ids)) != plan['hold_ids'] or not plan['hold_ids']:
        _refuse(409, 'RELEASE_LIST_CHANGED', 'The list of held batches changed after you opened it. Nothing was released. '
                                             'Open it again and look at the new list.',
                'La lista de tandas retenidas cambió después de abrirla. No se liberó nada. Ábrela otra vez y revisa la lista nueva.')
    receipts = [release_one(b['exception_id'])['resolution_receipt_number'] for b in plan['batches']]
    n = len(plan['batches'])
    return dict(plan, receipt_numbers=receipts,
                message=f'Released {n} held batch{"es" if n != 1 else ""} from this correction. Stock did not change.',
                message_es=f'Se liber{"aron" if n != 1 else "ó"} {n} tanda{"s" if n != 1 else ""} retenida{"s" if n != 1 else ""} '
                           'por esta corrección. El inventario no cambió.')
