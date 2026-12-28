"""A3b: exceptions ENFORCEMENT on top of the 061 tables (design rev 3.7 §5 R2/R3,
§5.1, §7.1, §11 item 7; Michael's A3b decisions 2026-10-08).

One module, called from four named hook points:

* `ticket_actions.validate`  — reason codes (R2), correction thresholds, the
  "never add stock to cover a shortage" refusal, and the shortfall that make/pack
  post instead of blocking (R3);
* `ticket_actions.post`      — shortage flags + SHORTAGE exceptions in the same
  transaction as the ledger post; the review facts on the correction receipt;
* `write_tickets.execute_commit` — the > 500 lb photo gate: post (highlighted) with a
  photo, HOLD the ticket (`awaiting_approval`) without one;
* `register_routes`          — `/exceptions` list/view/resolve/approve/reject.

Rules (owner decisions, verbatim where it matters):
  CORRECTIONS (adjust / found) — `reason_code` REQUIRED from `correction_reasons`
  (8 fixed reasons; legacy values are translated through the 061 map during the
  overlap); `unknown` needs a note. Highlight when |lb| > 500 OR |lb| > 10 % of the
  lot's BOOK balance just before the correction (recomputed under lock at commit);
  book balance ≤ 0 → always highlighted; found: 500 lb rule only, always on the
  weekly view. > 500 lb needs a photo: with one it posts (highlighted); without one
  the ticket is held (`awaiting_approval`) + an owner-approval exception, and the
  hold never expires. Approval IS the commit: one transaction, the preparer stays
  `entered_by`, replay returns the original receipt, never posts twice.
  SHORTAGES (make / pack) — insufficient stock is the ONLY non-blocking condition.
  Prepare warns; commit recomputes under lock; the shortfall posts against the
  confirmed/pinned lot (negative) with ONE shortage_flags row + ONE SHORTAGE
  exception per short lot, due in 2 business days. Never add stock to cover: a
  positive adjust on a lot with an open shortage, or a found for that product, is
  409 SHORTAGE_OPEN_RESOLVE_INSTEAD. Closing a shortage needs EVIDENCE: `counted`
  posts the counted correction in the same transaction as the close, `missing_movement`
  names the committed receipt that put the missing pounds on the SAME lot after the
  shortage opened, `voided` needs the short posting itself voided. Writing off or
  waiving is the owner's call. A positive adjust by the same actor within 30 min
  before a make/pack on an ingredient it consumes is tagged `pre_make_adjust` (§5).

Owner decision 2026-11-18 (migration 096; the paragraph above describes the rules
that stay in force until its marker exists):
  DESTINATION — a ticket adjustment that REMOVES stock must use a `removal_allowed`
  reason. Five say where it went (`removal_destination`, one pick): shipped but not
  recorded (names the sales order), sent to Sunshine as bulk, used in production but
  not recorded, damaged or thrown out, count correction — cause unknown (note
  required). Two say it was never on this lot and need a note saying what
  happened: wrong lot used, data-entry error.
  The one exception is the physical_count ticket that closes a lot's open shortages.
  NO HOLD — a correction over 500 lb never waits for the owner and the photo is
  optional: it posts, stays highlighted, and `adjustment_alerts` emails the owner.
  Holds created before the switch can still be approved, rejected or committed.
"""
import json
from datetime import datetime, time, timedelta
from typing import Literal, Optional
from zoneinfo import ZoneInfo

from fastapi import Depends, HTTPException, Query, Request
from pydantic import StrictInt, model_validator, BaseModel, Field, field_validator
from psycopg2.extras import Json

import owner_press
import permissions
import pack_sources
import stock_by_hand
import stock_counts

PLANT_TIMEZONE = ZoneInfo('America/New_York')
LARGE_CORRECTION_LB = 500.0     # |Δ lb| above this → highlighted AND photo required
LARGE_CORRECTION_PCT = 0.10     # |Δ| above this share of the lot's book balance → highlighted
HELD = 'awaiting_approval'      # write_tickets.status (migration 069)
BUSINESS_DAYS = {'SHORTAGE': 2, 'UNIDENTIFIED_LOT': 7}   # Mon–Fri after entry day, due 23:59 plant time
PRE_MAKE_WINDOW = timedelta(minutes=30)   # §5 R3: a positive adjust this close before a make/pack is tagged
EPSILON = 0.0001                # = main.BALANCE_EPSILON
# Prepare refuses these outright (no ticket is issued), like A5's SUPPLIER_REQUIRED:
# a correction without a valid reason, or one that would cover an open shortage.
PREPARE_REFUSALS = frozenset({'REASON_CODE_REQUIRED', 'REASON_CODE_INVALID', 'NOTE_REQUIRED', 'REASON_WORDS_REQUIRED',
                              'REASON_SIGN_MISMATCH', 'SHORTAGE_OPEN_RESOLVE_INSTEAD',
                              'SHORTAGE_CLOSE_REASON', 'SHORTAGE_SET_CHANGED', 'COUNT_NEGATIVE',
                              'SALES_ORDER_REQUIRED', 'SALES_ORDER_NOT_FOUND', 'SALES_ORDER_CANCELLED',
                              'SALES_ORDER_NOT_APPLICABLE', 'USE_RECEIVE', 'NO_STOCK_BY_HAND', 'PAIRED_MOVE_REQUIRED',
                              'COUNT_UNAVAILABLE', 'COUNT_MATCHES', 'COUNT_STOCK_MOVED', 'PAIRED_MOVE_UNAVAILABLE', 'WRONG_LOT_SAME_PRODUCT', 'INVALID_PAIRED_MOVE', 'LOT_ALREADY_HAS_STOCK', 'BOL_REQUIRED', 'INVALID_QUANTITY',
                              'WRONG_LOT_UNAVAILABLE', 'WRONG_LOT_ONLY', 'WRONG_LOT_OTHER_LOT', 'WRONG_LOT_ENTRY'})
# Owner decision (Michael, 2026-11-18), switched on by migration 096's marker: a
# removal names where the stock went, and nothing over 500 lb is held any more.
# Until the marker exists every rule below behaves exactly as before (fail safe).
DESTINATION_MARKER = '096_adjust_destinations'
# "We do not know why": highlighted on the weekly view whatever the size (§5.1).
UNKNOWN_REASONS = frozenset({'unknown', 'count_unknown'})

# Named-actor routes; the two shared keys never reach them (A2: nothing new).
ACTOR_ROUTES = frozenset({
    ('GET', '/exceptions'),
    ('GET', '/exceptions/{exception_id}'),
    ('POST', '/exceptions/{exception_id}/resolve'),
    ('POST', '/exceptions/{exception_id}/resolve/prepare'),
    ('POST', '/exceptions/{exception_id}/approve'),
    ('POST', '/exceptions/{exception_id}/reject'),
    ('GET', '/exceptions/{exception_id}/hold-again'),     # migration 112: what a re-hold would hold
    ('POST', '/exceptions/{exception_id}/hold-again'),    # migration 112: owner puts a released batch back on hold
    ('GET', '/exceptions/{exception_id}/release-all'),    # every hold one wrong-lot correction placed
    ('POST', '/exceptions/{exception_id}/release-all'),   # owner releases all of them at once
})
# §4.3: large-correction approval, late-entry acceptance, proof waiver and the
# pre-make-adjust tag are the owner's to close. NO_SIGNED_COPY is Luz's own
# notice: she closes it through self_ack(); otherwise only the owner may.
OWNER_KINDS = frozenset({'KOSHER_ATTESTATION', 'LARGE_CORRECTION', 'LATE_ENTRY', 'SHIPMENT_PROOF_MISSING', 'BOL_PHOTO_MISSING', 'PRE_MAKE_ADJUST', 'ASSISTANT_OFFLINE',
                         'KOSHER_OVERRIDE', 'KOSHER_OATS_HOLD', 'NO_SIGNED_COPY', 'LOT_REHOLD', 'WRONG_LOT_HOLD'})
RESOLUTION_KINDS = {
    'SHORTAGE': ('counted', 'missing_movement', 'voided', 'unverified'),
    'NEGATIVE_BALANCE': ('counted', 'missing_movement', 'voided'),
    'UNIDENTIFIED_LOT': ('identified', 'written_off'),
    'LATE_ENTRY': ('acknowledged',),
    'SHIPMENT_PROOF_MISSING': ('photo_attached', 'waived'),
    'BOL_PHOTO_MISSING': ('photo_attached', 'waived'),
    'PRE_MAKE_ADJUST': ('acknowledged',),
    'KOSHER_OVERRIDE': ('acknowledged',),   # migration 101: owner reviews every kosher override
    'KOSHER_OATS_HOLD': ('released',),      # migration 105: Michael releases a wrong-oats batch to ship
    'LOT_REHOLD': ('released',),            # migration 112: Michael releases a batch he put back on hold
    'WRONG_LOT_HOLD': ('released',),        # migration 119: Michael releases a batch a wrong-lot correction held
    'ASSISTANT_OFFLINE': ('acknowledged',),
    # migration 107: Luz reviews every shipment with no signed copy. She closes it with the signed
    # paper's photo added later, or with one of the set reasons plus a typed note (Michael, 2026-12-09).
    'NO_SIGNED_COPY': ('photo_attached', 'acknowledged'),
    # 111: a delivery saved without its photo. Arturo closes it by attaching the photo.
    # Owner decision 2026-12-15: Michael, Luz or Arturo (not Miriam) may waive it, each with a
    # typed reason (named_waiver, waiver_reason). Shipping's photo items stay owner-only.
    'RECEIVE_PHOTO_MISSING': ('photo_attached', 'waived'),
    # 118: a wrong-lot correction with something not known, or between two kinds of lot. Reviewed, no
    # stock change; the Regular/Yoshon/kosher ones are Michael's to close (`_owner_only`).
    'WRONG_LOT_REVIEW': ('acknowledged',),
}
DEFAULT_RESOLUTIONS = ('resolved', 'waived')
# Inventory work: closed by Arturo or Michael, never Luz or Miriam (Michael, 2026-12-09).
OWNER_REVIEWS = frozenset({'STATUS_DIFFERS', 'PACKED_LOT_HELD', 'HOLD_FAILED', 'HOLD_SAVED_LATER'})      # on a WRONG_LOT_REVIEW item
INVENTORY_KINDS = frozenset({'SHORTAGE', 'NEGATIVE_BALANCE', 'UNIDENTIFIED_LOT', 'WRONG_LOT_REVIEW'})
# Why a shipment stays without a signed copy: one set reason, always with a typed note.
NO_SIGNED_COPY_REASONS = {
    'customer_confirmed': ('The customer confirmed the delivery', 'El cliente confirmó la entrega'),
    'carrier_has_copy': ('The carrier or driver kept the signed paper', 'El transportista o chofer se quedó con el papel firmado'),
    'paper_lost': ('The signed paper was lost', 'El papel firmado se perdió'),
    'nobody_signed': ('Nobody signed', 'Nadie firmó'),
    'other': ('Other: explained in the note', 'Otro: explicado en la nota'),
}
NO_SIGNED_COPY_NOTE_MIN = 5
WAIVE_KINDS = frozenset({'waived', 'written_off'})
OWNER_RESOLUTIONS = WAIVE_KINDS            # closing without evidence is the owner's call (any role may list)
EVIDENCE_KINDS = frozenset({'SHORTAGE', 'NEGATIVE_BALANCE'})   # closing needs a matching correction or receipt
# Owner decision (Michael, 2026-11-05): a SHORTAGE may also close WITHOUT a count.
# 'unverified' needs a note, changes no stock (the lot keeps its book balance) and
# stays marked unverified wherever the closed exception is shown. Migration 092 lets
# shortage_flags store it; until its marker exists the option is neither offered
# nor accepted (fail safe: nothing changes).
UNVERIFIED = 'unverified'
UNVERIFIED_MARKER = '092_shortage_unverified_close'
MAX_COUNTED_LB = 100_000.0                 # a physical count above this is a typo, not a count (P2: finite, sane, 422)
UNIT_TO_LB = {'lb': 1.0, 'lbs': 1.0, 'pound': 1.0, 'pounds': 1.0,
              'kg': 2.20462262185, 'kgs': 2.20462262185, 'kilogram': 2.20462262185, 'kilograms': 2.20462262185,
              'g': 1 / 453.59237, 'gram': 1 / 453.59237, 'grams': 1 / 453.59237,
              'oz': 1 / 16, 'ounce': 1 / 16, 'ounces': 1 / 16}


def fail(http_status, code, message, **extra):
    raise HTTPException(http_status, {'error_code': code, 'message': message, **extra})


# ---------------------------------------------------------------------------
# Business-day deadlines (C). Same clock as A5's unidentified-lot rule: count
# weekdays AFTER the local entry day, due 23:59 America/New_York. Plant-closure
# days are not skipped yet (FOLLOWUPS P1.12).
# ---------------------------------------------------------------------------
def business_deadline(entered_at, business_days):
    if entered_at.tzinfo is None:
        raise ValueError('entered_at must have a timezone')
    day = entered_at.astimezone(PLANT_TIMEZONE).date()
    remaining = int(business_days)
    while remaining > 0:
        day += timedelta(days=1)
        if day.weekday() < 5:
            remaining -= 1
    return datetime.combine(day, time(23, 59), tzinfo=PLANT_TIMEZONE)


def floor_owner_id(cur):
    """R1: the floor owns shortages; Arturo by name while he is the only floor actor (A5 rule)."""
    cur.execute("""SELECT id FROM actors WHERE role='floor' AND active
                   ORDER BY CASE WHEN lower(name)='arturo' THEN 0 ELSE 1 END, id LIMIT 1""")
    row = cur.fetchone()
    return row['id'] if row else None


# ---------------------------------------------------------------------------
# Units. Ticket quantities are in the product's ledger unit (pounds for every
# weight-labelled product). The 500 lb rules need pounds: convert through the
# catalog; a count-based product without a case weight has no lb equivalent,
# so only the 10 % rule applies to it (reported as lb_rule='not_applicable').
# ---------------------------------------------------------------------------
def to_lb(product, quantity, unit):
    unit = (unit or product.get('uom') or 'lb').strip().lower().rstrip('.')
    if unit in UNIT_TO_LB:
        return float(quantity) * UNIT_TO_LB[unit]
    if unit in ('case', 'cases', 'cs'):
        weight = product.get('case_size_lb') or product.get('default_case_weight_lb')
        return float(quantity) * float(weight) if weight else None
    if unit in ('bag', 'bags'):
        weight = product.get('pack_size_lbs')
        return float(quantity) * float(weight) if weight else None
    return None


# ---------------------------------------------------------------------------
# A. Reason codes (R2, §5.1)
# ---------------------------------------------------------------------------
_REASON_COLUMNS = '*'    # migration 096 adds removal_destination / sales_order_required; absent before it
_COUNT_LIKE = r'(physical.*count|physical inventory|inventory count|cycle count|count correction|recon)'


def normalise(value):
    return ' '.join(str(value or '').split()).lower()


def destination_rules(cur):
    """True once migration 096 is applied: removals need a destination, no > 500 lb hold."""
    cur.execute('SELECT 1 FROM migration_markers WHERE name=%s', (DESTINATION_MARKER,))
    return cur.fetchone() is not None


# Migration 098 changes policy in code only: applying its SQL under old code
# must leave the correction-reason catalog and legacy behavior untouched.
_ADDITION_LABELS = {
    'physical_count': ('Counted - same lot, FL was low', 'Contado - mismo lote, FL tenía menos'),
    'missing_production': ('Made or packed but not recorded', 'Producido o empacado pero no registrado'),
    'wrong_lot': ('Belongs on this lot - wrong lot was used', 'Pertenece a este lote - se usó otro lote'),
    'data_entry_error': ('Typing mistake in an earlier entry', 'Error de captura en una entrada anterior'),
}


def _valid_reasons(cur, source, *, delta_lb=None, destinations=False):
    """The reasons a client may offer. With `destinations` (096 applied, an ordinary
    adjust) the list follows the direction: removing stock → the `removal_allowed`
    reasons, destinations first; adding stock → every reason that may add; direction
    unknown → all, each flagged so the form can filter. Before 096 the list and its
    keys are unchanged."""
    cur.execute('SELECT * FROM correction_reasons WHERE active AND %s=ANY(applies_to) ORDER BY sort_order,code', (source,))
    rows = [dict(r) for r in cur.fetchall() if r['code'] != stock_counts.REASON]   # 116: never picked from the list
    keys = ['code', 'label_en', 'label_es', 'note_required', 'adjust_sign']
    if destinations:
        keys += ['removal_allowed', 'removal_destination', 'sales_order_required']
        if delta_lb is not None and float(delta_lb) < 0:
            # Wrong lot / data-entry error on a removal need a note (see resolve_reason).
            rows = sorted((dict(r, note_required=r['note_required'] or not r['removal_destination'])
                           for r in rows if r['removal_allowed']), key=lambda r: not r['removal_destination'])
        elif delta_lb is not None and float(delta_lb) > 0:
            rows = [r for r in rows if r['adjust_sign'] != 'negative']
    if source == 'adjust' and stock_by_hand.live_at(cur):
        rows = [dict(r, addition_allowed=r['code'] in _ADDITION_LABELS,
                     addition_label_en=_ADDITION_LABELS.get(r['code'], (None, None))[0],
                     addition_label_es=_ADDITION_LABELS.get(r['code'], (None, None))[1])
                for r in rows if r['code'] != 'missing_receipt']
        keys += ['addition_allowed', 'addition_label_en', 'addition_label_es']
        if delta_lb is not None and float(delta_lb)>0:
            rows = [r for r in rows if r.get('addition_allowed')]
    return [{k: r[k] for k in keys} for r in rows]


def destination_order(cur, sales_order_id, reason):
    """The sales order a "shipped but not recorded" removal names. It must exist and
    not be cancelled. Naming it explains the removal; it does not ship, allocate or
    close anything on the order."""
    if sales_order_id is None:
        fail(422, 'SALES_ORDER_REQUIRED', f'{reason["label_en"]} needs the sales order it shipped on.',
             message_es=f'{reason["label_es"]} necesita el pedido de venta con el que se envió.',
             reason_code=reason['code'])
    cur.execute("""SELECT so.id, so.order_number, so.status, so.state, c.name AS customer_name
                   FROM sales_orders so LEFT JOIN customers c ON c.id=so.customer_id WHERE so.id=%s""", (sales_order_id,))
    order = cur.fetchone()
    if not order:
        fail(422, 'SALES_ORDER_NOT_FOUND', 'No sales order has this id; pick the order it shipped on.',
             message_es='Ningún pedido de venta tiene ese id; elige el pedido con el que se envió.',
             sales_order_id=sales_order_id, reason_code=reason['code'])
    if 'cancelled' in (order['state'], order['status']):      # state is current; status is the pre-state spelling
        fail(422, 'SALES_ORDER_CANCELLED', f'{order["order_number"]} is cancelled; pick the order it shipped on.',
             message_es=f'{order["order_number"]} está cancelado; elige el pedido con el que se envió.',
             sales_order_id=sales_order_id, order_number=order['order_number'], reason_code=reason['code'])
    return {'id': order['id'], 'order_number': order['order_number'], 'customer_name': order['customer_name'],
            'state': order['state'], 'status': order['status']}


def destination_note(reason):
    """The note stored on the ledger row: the named order first, then what the person wrote."""
    order = ((reason or {}).get('destination') or {}).get('sales_order')
    note = (reason or {}).get('note')
    if not order:
        return note
    named = order['order_number'] + (f' ({order["customer_name"]})' if order.get('customer_name') else '')
    return f'{named} — {note}' if note else named


OWN_WORDS_MIN = 5


def require_own_words(note, **extra):
    """Card 03.3 (B10): a count correction says why, in the person's own words. Check
    only what the person typed, never a prefix or prefill FL adds."""
    if len((note or '').strip()) < OWN_WORDS_MIN:
        fail(422, 'REASON_WORDS_REQUIRED', 'Say why the amount is off, in your own words (a few words at least).',
             message_es='Di por qué la cantidad no cuadra, con tus propias palabras (al menos unas palabras).',
             min_length=OWN_WORDS_MIN, **extra)


def resolve_reason(cur, source, raw, *, note=None, delta_lb=None, sales_order_id=None, destination_exempt=False,
                   held_reason=None, counted=False):
    """The fixed-list reason for a ticket correction, or a 422.

    `source` is 'adjust' or 'found'. The codes are accepted as written
    (case/space-insensitive); a legacy value a client still sends during the
    overlap is translated through `correction_reason_legacy_codes` (§5.1) and the
    translation is reported. `unknown` (and any other note_required reason)
    needs a note; `adjust_sign` ('positive'/'negative') is enforced on the delta.

    With migration 096 applied, an adjust that REMOVES stock must use a
    `removal_allowed` reason (a destination, or wrong lot / data-entry error — those
    two then need a note saying what happened), and one that is `sales_order_required`
    must name
    an existing, uncancelled order (`sales_order_id`). `destination_exempt` marks
    the two entries whose reason rule is unchanged: the physical_count ticket that
    closes a lot's shortages, and a ticket held for approval before 096.

    `held_reason` is the reason code a HELD ticket was held with (its stored draft).
    A hold is judged by the list as it stood when the hold was made: that one code
    is still accepted after the list retires it (`active = false`), so the owner can
    approve the hold and it posts as prepared. Any other retired code, and every new
    draft, is refused as before.
    """
    destinations = source == 'adjust' and not destination_exempt and destination_rules(cur)
    removing = destinations and delta_lb is not None and float(delta_lb) < 0

    def valid():
        return _valid_reasons(cur, source, delta_lb=delta_lb, destinations=destinations)

    if raw is None or not str(raw).strip():
        if removing:
            fail(422, 'REASON_CODE_REQUIRED', 'Removing stock needs a reason that says where it went.',
                 message_es='Para quitar inventario elige un motivo que diga a dónde se fue.',
                 destination_required=True, valid_reasons=valid())
        fail(422, 'REASON_CODE_REQUIRED', 'The correction needs a reason. Choose one from the list.',
             message_es='Falta el motivo de la corrección. Elige uno de la lista.',
             valid_reasons=valid())
    norm = normalise(raw)
    if norm.replace(' ', '_') == stock_counts.REASON and not counted:
        fail(422, 'REASON_CODE_INVALID', 'This reason belongs to a counted amount. Use Count.',
             message_es='Este motivo es de una cantidad contada. Usa Contar.', reason_code=str(raw), valid_reasons=valid())
    additions = source == 'adjust' and stock_by_hand.live_at(cur) and not held_reason
    adding = additions and delta_lb is not None and float(delta_lb) > 0
    if additions and norm.replace(' ', '_') == 'missing_receipt':
        fail(422, 'USE_RECEIVE', 'This is a delivery; record it on Receive.', message_es='Esto es una entrega; regístrala en Recibir.')
    cur.execute(f'SELECT {_REASON_COLUMNS} FROM correction_reasons WHERE code=%s', (norm.replace(' ', '_'),))
    row = cur.fetchone()
    legacy = None
    if row is None:
        cur.execute('SELECT reason_code, note_prefill FROM correction_reason_legacy_codes '
                    'WHERE source=%s AND legacy_code=%s', (source, norm))
        legacy = cur.fetchone()
        if legacy:
            cur.execute(f'SELECT {_REASON_COLUMNS} FROM correction_reasons WHERE code=%s', (legacy['reason_code'],))
            row = cur.fetchone()
    usable = row is not None and (row['active'] or (held_reason is not None and row['code'] == held_reason))
    if not usable or source not in row['applies_to']:
        label = row['label_en'] if row else str(raw)
        fail(422, 'REASON_CODE_INVALID',
             f'{label!r} is not a correction reason for {source}; use one of the fixed list.',
             message_es=f'{label!r} no es un motivo de corrección para {source}; use uno de la lista fija.',
             reason_code=str(raw), valid_reasons=valid())
    if adding and row['code'] not in _ADDITION_LABELS and not counted:
        fail(422, 'REASON_CODE_INVALID', 'Choose where this stock came from. Unknown stock goes through Found as a new lot.',
             message_es='Elige de dónde vino el inventario. El inventario desconocido entra por Encontrado como lote nuevo.')
    if removing and not row.get('removal_allowed'):
        fail(422, 'REASON_CODE_INVALID',
             f'{row["label_en"]} cannot explain a removal. Choose where the stock went, or Wrong lot used / Data-entry error.',
             message_es=f'{row["label_es"]} no explica una salida. Elige a dónde se fue el inventario, o Lote equivocado / Error de captura.',
             reason_code=str(raw), destination_required=True, valid_reasons=valid())
    effective_note = (note or '').strip() or ((legacy or {}).get('note_prefill') or None)
    # Owner, 2026-11-18: a removal explained as "wrong lot" or "data-entry error" names
    # no destination, so the note has to say what happened. Removals only: the same
    # reasons on an addition, a void or a lot fix keep today's optional note.
    note_required = bool(row['note_required'] or (removing and not row.get('removal_destination')) or (adding and row['code'] in ('wrong_lot', 'data_entry_error')))
    if note_required and not effective_note:
        fail(422, 'NOTE_REQUIRED', f'{row["label_en"]} needs a note saying what happened.',
             message_es=f'{row["label_es"]} necesita una nota que explique qué pasó.', reason_code=row['code'])
    note_required = note_required or (source == 'adjust' and not held_reason)
    if delta_lb is not None:
        if row['adjust_sign'] == 'positive' and float(delta_lb) < 0:
            fail(422, 'REASON_SIGN_MISMATCH', f'{row["label_en"]} only adds stock; this correction removes {abs(float(delta_lb))}.',
                 message_es=f'{row["label_es"]} solo agrega inventario.', reason_code=row['code'])
        if row['adjust_sign'] == 'negative' and float(delta_lb) > 0:
            fail(422, 'REASON_SIGN_MISMATCH', f'{row["label_en"]} only removes stock; this correction adds {float(delta_lb)}.',
                 message_es=f'{row["label_es"]} solo quita inventario.', reason_code=row['code'])
    result = {'code': row['code'], 'label_en': row['label_en'], 'label_es': row['label_es'],
              'note_required': note_required, 'input': str(raw),
              'legacy_code': norm if legacy else None, 'note': effective_note}
    if destinations:
        # Only on the 096 rules, so receipts written before them keep their shape.
        order = None
        if row.get('sales_order_required'):
            order = destination_order(cur, sales_order_id, row)
        elif sales_order_id is not None:
            fail(422, 'SALES_ORDER_NOT_APPLICABLE',
                 f'{row["label_en"]} does not take a sales order; name one only for stock that shipped.',
                 message_es=f'{row["label_es"]} no lleva pedido de venta; indícalo solo si el inventario se envió.',
                 reason_code=row['code'])
        result['destination'] = ({'code': row['code'], 'label_en': row['label_en'], 'label_es': row['label_es'],
                                  'sales_order': order} if row.get('removal_destination') else None)
    # Card 03.3 (build list B10): every count correction carries the reason in the
    # person's own words. The list still sorts it; a prefilled legacy note does not
    # count. A held ticket is approved as it was prepared.
    if source == 'adjust' and not held_reason:
        require_own_words(note, reason_code=row['code'])
    if source == 'adjust' and not held_reason:
        result['note_required'] = True
    return result


def legacy_reason_code(cur, source, raw):
    """Direct (legacy) routes: stamp `transactions.reason_code` with the 061 backfill
    tiers (legacy map → already a code → count-like text → unknown) so no new row
    is left NULL (P1.8). Never raises and never changes the route's behaviour; None
    only when the 061 seed is absent (then the column stays NULL, as today)."""
    norm = normalise(raw)
    cur.execute('''SELECT (SELECT code FROM correction_reasons WHERE code = COALESCE(
                       m.reason_code, a.code,
                       CASE WHEN %s='adjust' AND %s ~* %s THEN 'physical_count' END,
                       'unknown')) AS code
                   FROM (SELECT 1) one
                   LEFT JOIN correction_reason_legacy_codes m ON m.source=%s AND m.legacy_code=%s
                   LEFT JOIN correction_reasons a ON a.code=%s''',
                (source, norm, _COUNT_LIKE, source, norm, norm.replace(' ', '_')))
    row = cur.fetchone()
    return row['code'] if row else None


# ---------------------------------------------------------------------------
# A. Correction thresholds (highlight / photo) and B. cover-up refusal
# ---------------------------------------------------------------------------
def correction_lb(api, action, product, quantity, uom=None):
    """(unit, pounds-equivalent or None) of a correction, for the 500 lb rule."""
    unit = uom or api.ledger_quantity_unit(product.get('uom'))
    # Adjust delta_lb and the book balance already contain pounds for weighted
    # cases. Only unweighted count-based stock retains container quantities.
    if action == 'adjust' and unit.strip().lower() in ('case', 'cases', 'cs') and (
            product.get('case_size_lb') or product.get('default_case_weight_lb')):
        unit = 'lb'
    return unit, to_lb(product, quantity, unit)


def is_large(lb):
    return lb is not None and abs(lb) > LARGE_CORRECTION_LB + EPSILON


def correction_review(api, action, product, quantity, *, book_balance_before=None, uom=None, reason_code=None,
                      immediate=False):
    """The facts the weekly view highlights on, computed from the state the caller
    read (prepare: current; commit: under FOR UPDATE on the lot). An "unknown"
    reason is highlighted whatever the size (§5.1).

    `immediate` = `destination_rules(cur)` (migration 096): over 500 lb is still
    highlighted, but no photo is required and nothing is held — the owner is
    emailed instead (`owner_email`)."""
    unit, lb = correction_lb(api, action, product, quantity, uom)
    review = {'action': action, 'quantity': float(quantity), 'unit': unit, 'lb_equivalent': lb,
              'book_balance_before': None if book_balance_before is None else float(book_balance_before),
              'pct_of_book': None, 'rules': [], 'lb_rule': 'applied' if lb is not None else 'not_applicable',
              'highlighted': False, 'photo_required': False, 'weekly_view': True}
    over_ten = False
    if action == 'adjust':
        from decimal import Decimal
        # Match the saved NUMERIC count exactly. Weighted case balances are
        # already pounds. Apply the same factor to counted bags on both sides.
        factor = Decimal(str(to_lb(product, 1, unit))) if lb is not None else Decimal(1)
        change = abs(Decimal(str(quantity))) * factor
        book = Decimal(str(book_balance_before or 0)) * factor
        over_ten = book_balance_before is not None and change > Decimal(str(LARGE_CORRECTION_PCT)) * abs(book)
        if book <= EPSILON:
            review['rules'].append('BOOK_BALANCE_NOT_POSITIVE')
        else:
            review['pct_of_book'] = float(round(change / book, 4))
            if over_ten:
                review['rules'].append('OVER_10_PERCENT_OF_BOOK')
    if is_large(lb):
        review['rules'].append('OVER_500_LB')
        if immediate:
            review['owner_email'] = True
        else:
            review['photo_required'] = True
    if reason_code in UNKNOWN_REASONS:
        review['rules'].append('REASON_UNKNOWN')
    review['reason_code'] = reason_code
    review['highlighted'] = bool(review['rules'])
    review['message'] = None
    import stock_counts
    if (immediate and action == 'adjust' and reason_code in stock_counts.COUNT_REASONS
            and lb is not None and change >= 25 and not is_large(lb)
            and over_ten):
        review['owner_email'] = True
        review['message'] = 'This count changes the lot by at least 25 lb and more than 10%. Michael gets an email.'
        review['message_es'] = 'Este conteo cambia el lote en al menos 25 lb y más del 10%. Michael recibe un correo.'
    elif review.get('owner_email'):
        review['message'] = (f'{product["name"]}: this correction is over {int(LARGE_CORRECTION_LB)} lb. It is recorded '
                             'right away and the owner gets an email. A photo is optional.')
        review['message_es'] = (f'{product["name"]}: esta corrección es de más de {int(LARGE_CORRECTION_LB)} lb. Se registra '
                                'de inmediato y el dueño recibe un correo. La foto es opcional.')
    elif review['photo_required']:
        review['message'] = (f'{product["name"]}: corrections over {int(LARGE_CORRECTION_LB)} lb need a photo; '
                             'without one the entry is held for the owner to approve.')
    elif review['highlighted']:
        review['message'] = f'{product["name"]}: this correction is highlighted on the owner\'s weekly view.'
    return review


def shortages_closed_by_count(cur, lot_id, named, reason_code, lock=False, *, new_balance_lb=None):
    """Cutover reset (Michael, 2026-10-13): a `physical_count` adjust ticket may name
    the lot's open SHORTAGE exceptions; its post then closes them as 'counted' in the
    same transaction (the count is the evidence, as in the `counted` resolution, but
    with a receipt number and the count time). The named set must be EXACTLY the
    lot's open shortages. Validation reads it FOR UPDATE before the lot lock (the
    resolve route's order) and again once the lot lock is held, so a shortage that a
    concurrent make/pack opened meanwhile makes the ticket stale instead of staying
    open behind the reset (Codex PR #108 review). A count is never negative."""
    if reason_code != 'physical_count':
        fail(422, 'SHORTAGE_CLOSE_REASON', 'This shortage needs a physical count. Count the lot and use the physical count option.',
             message_es='Este faltante requiere un conteo físico. Cuenta el lote y usa la opción de conteo físico.')
    if new_balance_lb is not None and float(new_balance_lb) < -EPSILON:
        fail(422, 'COUNT_NEGATIVE', f'This count would leave {float(new_balance_lb)} lb in the lot. Recount it and enter zero or more pounds.',
             message_es=f'El conteo dejaría {float(new_balance_lb)} lb en el lote. Vuelve a contarlo y escribe cero libras o más.', new_balance_lb=float(new_balance_lb))
    cur.execute("SELECT id FROM exceptions WHERE kind='SHORTAGE' AND lot_id=%s AND status IN ('open','escalated') "
                'ORDER BY id' + (' FOR UPDATE' if lock else ''), (lot_id,))
    open_ids = [row['id'] for row in cur.fetchall()]
    if len(named) != len(set(named)) or sorted(named) != open_ids:
        fail(409, 'SHORTAGE_SET_CHANGED', 'The selected shortages do not match the open ones. Refresh the list and prepare the count again.',
             message_es='Los faltantes elegidos no coinciden con los pendientes. Actualiza la lista y prepara el conteo de nuevo.',
             open_shortage_ids=open_ids, named_shortage_ids=sorted(named))
    return open_ids


def require_shortage_closer(actor):
    """Only the owner closes shortages through a count correction (Codex PR #108
    review); floor resolves one shortage at a time on the resolve route."""
    permissions.require('approve_exception', actor)


def close_shortages_by_count(api, cur, request, named, response, *, ticket_id, receipt_number, book_before_lb):
    """Close the named shortages as 'counted' after the count correction posted. Each
    gets its own XR decision receipt in the same transaction (PR #109); the exception's
    resolution_ticket_id stays the ADJ ticket that fixed the stock."""
    cur.execute('''SELECT w.actor_id AS id, w.operator_id AS name, w.key_kind, a.role
                   FROM write_tickets w LEFT JOIN actors a ON a.id=w.actor_id WHERE w.id=%s''', (ticket_id,))
    actor = dict(cur.fetchone())          # the preparer (owner) closes them
    # Last check, lot lock held since validation: exactly the named set is still open.
    shortages_closed_by_count(cur, response['lot_id'], named, 'physical_count', lock=True)
    closed = []
    for exception_id in sorted(named):
        cur.execute('SELECT short_lb FROM shortage_flags WHERE exception_id=%s', (exception_id,))
        flag = cur.fetchone()
        resolution = {'kind': 'counted', 'via': 'adjust_ticket', 'counted_lb': float(response['new_balance_lb']),
                      'book_before_lb': float(book_before_lb), 'delta_lb': float(response['adjustment_lb']),
                      'short_lb': float(flag['short_lb']) if flag and flag['short_lb'] is not None else None,
                      'transaction_id': response['transaction_id'], 'receipt_number': receipt_number,
                      'new_balance_lb': float(response['new_balance_lb'])}
        cur.execute('''UPDATE exceptions SET status='resolved', resolved_at=clock_timestamp(), resolved_by_actor_id=%s,
                           resolution_kind='counted', resolution_note=%s, resolution_ticket_id=%s,
                           detail = detail || %s::jsonb
                       WHERE id=%s AND kind='SHORTAGE' AND status IN ('open','escalated') RETURNING id''',
                    (actor['id'], f'Closed by physical count {receipt_number}', ticket_id,
                     json.dumps({'resolution': resolution}), exception_id))
        if not cur.fetchone():
            fail(409, 'SHORTAGE_SET_CHANGED', f'Shortage #{exception_id} is no longer open; prepare again.')
        cur.execute('''UPDATE shortage_flags SET status='resolved', resolution_kind='counted', resolved_at=clock_timestamp(),
                           resolved_by_actor_id=%s, resolution_ticket_id=%s
                       WHERE exception_id=%s AND status IN ('open','escalated')''', (actor['id'], ticket_id, exception_id))
        api._record_actor_write(cur, request, 'exceptions', exception_id)
        xr = _record_resolution(api, cur, _one(cur, exception_id), actor, 'counted')
        closed.append({'exception_id': exception_id, 'resolution': resolution,
                       'resolution_receipt_number': xr['resolution_receipt_number']})
    return closed


def refuse_cover_up(cur, action, product_id, lot_id, delta, closing=()):
    """R3 "never add stock to get around it": positive adjust on a lot with an open
    shortage, or found stock for a product with one → 409; resolve the shortage first.
    `closing` = the open shortages a physical_count ticket names and will close
    (already checked to be exactly the lot's open set by `shortages_closed_by_count`)."""
    if action == 'adjust':
        if float(delta) <= 0 or closing:
            return
        cur.execute("""SELECT e.id, e.due_at, f.short_lb FROM exceptions e
                       LEFT JOIN shortage_flags f ON f.exception_id=e.id
                       WHERE e.kind='SHORTAGE' AND e.lot_id=%s AND e.status IN ('open','escalated')
                       ORDER BY e.id LIMIT 1""", (lot_id,))
    elif action == 'found':
        cur.execute("""SELECT e.id, e.due_at, f.short_lb FROM exceptions e
                       LEFT JOIN shortage_flags f ON f.exception_id=e.id
                       WHERE e.kind='SHORTAGE' AND e.product_id=%s AND e.status IN ('open','escalated')
                       ORDER BY e.id LIMIT 1""", (product_id,))
    else:
        return
    row = cur.fetchone()
    if row:
        fail(409, 'SHORTAGE_OPEN_RESOLVE_INSTEAD',
             f'Shortage #{row["id"]} is open on this stock; resolve it (count, missing movement or void) '
             'instead of adding inventory.',
             message_es=f'El faltante #{row["id"]} está abierto; resuélvalo en vez de agregar inventario.',
             exception_id=row['id'], short_lb=float(row['short_lb']) if row['short_lb'] is not None else None)


# ---------------------------------------------------------------------------
# B. Shortfall assignment (prepare) and recomputation (commit)
# ---------------------------------------------------------------------------
def assign_shortfall(plan, product_id, shortfall, candidates, pinned_lot_id=None):
    """Put the uncovered pounds on ONE lot so the post balances and the flag names a lot.

    Pinned/confirmed lot → that lot. Otherwise the last FIFO lot already in the
    plan (the one that ran out), else the newest lot of the product. No lot at all
    → the caller keeps the INSUFFICIENT_STOCK blocker: there is nothing to go negative.
    """
    if shortfall <= EPSILON:
        return plan
    target = None
    if pinned_lot_id is not None:
        target = next((c for c in candidates if c['id'] == pinned_lot_id), None)
    if target is None:
        planned = [item for item in plan if item['product_id'] == product_id]
        if planned:
            target = next((c for c in candidates if c['id'] == planned[-1]['lot_id']), None)
    if target is None and candidates:
        target = candidates[-1]
    if target is None:
        return None
    for item in plan:
        if item['product_id'] == product_id and item['lot_id'] == target['id']:
            item['quantity_lb'] = float(item['quantity_lb']) + float(shortfall)
            item['short_lb'] = round(float(item.get('short_lb', 0.0)) + float(shortfall), 4)
            return plan
    plan.append({'product_id': product_id, 'lot_id': target['id'], 'quantity_lb': float(shortfall),
                 'short_lb': round(float(shortfall), 4)})
    return plan


def pack_shortfall(cur, source, draft, pinned, primary, kosher_tier=None):
    """Pack prepare with insufficient batch stock: return the source plan with the
    shortfall pinned. Explicit allocations each carry their own uncovered pounds
    (requested − positive balance); FIFO puts the remainder on the lot that ran out."""
    cur.execute('''SELECT id, lot_code FROM lots WHERE product_id=%s AND status IS DISTINCT FROM 'merged'
                   AND (%s::text IS NULL OR kosher_tier=%s)
                   ORDER BY COALESCE(received_at, created_at), id''', (source['id'],kosher_tier,kosher_tier))
    candidates = [dict(r) for r in cur.fetchall()]
    total = float(draft['total_lb'])
    if pinned:
        by_code = {c['lot_code'].lower(): c for c in candidates}
        result = []
        for entry in draft['allocations']:
            lot = by_code.get((entry.get('lot_code') or '').lower())
            if lot is None:
                fail(409, 'LOT_NOT_FOUND', f'{source["name"]} lot {entry.get("lot_code")} is missing; resolve an existing lot.')
            requested = float(entry['allocated_lb'])
            available = max(float(entry.get('available_lb') or 0.0), 0.0)
            item = {'product_id': source['id'], 'lot_id': lot['id'], 'quantity_lb': requested}
            if requested - available > EPSILON:
                item['short_lb'] = round(requested - available, 4)
            result.append(item)
        return result
    shortfall = total - sum(float(a['quantity_lb']) for a in primary)
    if shortfall > EPSILON and assign_shortfall(primary, source['id'], shortfall, candidates) is None:
        fail(409, 'INSUFFICIENT_STOCK', f'{source["name"]} needs {total} lb and has no lot to record the shortage against; make it first.')
    return primary


def shortfalls(input_plan, states):
    """Per plan item: what the post will leave uncovered given the balances just read."""
    lots = {s['id']: s for s in states}
    result = []
    for item in sorted(input_plan or [], key=lambda i: i['lot_id']):
        lot = lots[item['lot_id']]
        on_hand = float(lot['on_hand_lb'])
        short = float(item['quantity_lb']) - max(on_hand, 0.0)
        if short > EPSILON:
            result.append({'product_id': item['product_id'], 'product_name': lot['product_name'],
                           'lot_id': lot['id'], 'lot_code': lot['lot_code'],
                           'needed_lb': float(item['quantity_lb']), 'on_hand_lb': on_hand,
                           'short_lb': round(short, 4), 'balance_after_lb': round(on_hand - float(item['quantity_lb']), 4)})
    return result


def shortage_warnings(draft):
    """Prepare: "will create shortage" — a warning, never a blocker (R3).

    States the book balance before, the pounds this entry uses, the NEW shortage it
    adds and the book balance after, so a lot already below zero reads correctly
    (e.g. -25 lb before, 25 lb used, 25 lb more short, -50 lb after)."""
    quantity = lambda value: f'{float(value):.2f}'.rstrip('0').rstrip('.')
    days = BUSINESS_DAYS["SHORTAGE"]
    result = []
    for s in draft.get('shortages') or []:
        before, used, short = (quantity(s[k]) for k in ('on_hand_lb', 'needed_lb', 'short_lb'))
        after = quantity(s.get('balance_after_lb', float(s['on_hand_lb']) - float(s['needed_lb'])))
        name, code = s['product_name'], s['lot_code']
        if 'staged_lb' in s:
            staged = quantity(s['staged_lb'])
            en = f'{name} lot {code} has {staged} lb staged. This entry uses {used} lb, {short} lb over.'
            es = f'{name} lote {code} tiene {staged} lb preparadas. Se usan {used} lb, {short} lb de más.'
        elif float(s['on_hand_lb']) > 0:
            en = (f'{name} lot {code} has {before} lb on the books; this entry uses {used} lb, '
                  f'{short} lb more than the lot has.')
            es = (f'{name} lote {code} tiene {before} lb en el sistema; esta entrada usa {used} lb, '
                  f'{short} lb más de lo que tiene el lote.')
        else:
            en = (f'{name} lot {code} is already at {before} lb on the books (none available); '
                  f'this entry uses {used} lb, adding {short} lb of shortage.')
            es = (f'{name} lote {code} ya está en {before} lb en el sistema (nada disponible); '
                  f'esta entrada usa {used} lb y agrega {short} lb de faltante.')
        result.append({'code': 'WILL_CREATE_SHORTAGE', 'requires_ack': False,
             'message': f'{en} Book balance after: {after} lb. A shortage flag opens for the floor to resolve within {days} business days.',
             'message_es': f'{es} Saldo en el sistema después: {after} lb. Se abre un aviso de faltante que el piso debe resolver en {days} días hábiles.',
             'refs': {'lot_id': s['lot_id'], 'short_lb': s['short_lb'], 'on_hand_lb': s['on_hand_lb']}})
    return result


def record_shortages(cur, transaction_id, shortages, *, ticket_id, receipt_number, action, actor_id):
    """One shortage_flags row + one exceptions(SHORTAGE) per short lot, in the posting
    transaction. Replays never get here (the ticket returns its stored receipt); the
    069 unique indexes make a second row impossible anyway."""
    if not shortages:
        return []
    cur.execute('SELECT created_at FROM transactions WHERE id=%s', (transaction_id,))
    entered_at = cur.fetchone()['created_at']
    due_at = business_deadline(entered_at, BUSINESS_DAYS['SHORTAGE'])
    owner = floor_owner_id(cur)
    recorded = []
    for s in shortages:
        detail = {'short_lb': s['short_lb'], 'needed_lb': s['needed_lb'], 'on_hand_before_lb': s['on_hand_lb'],
                  'balance_after_lb': s['balance_after_lb'], 'action': action, 'entered_by_actor_id': actor_id,
                  'clock': f'{BUSINESS_DAYS["SHORTAGE"]} business days; Mon–Fri; entry date excluded; 23:59 America/New_York'}
        if 'staged_lb' in s:
            detail['staged_lb'] = s['staged_lb']
        cur.execute('''INSERT INTO exceptions(kind,status,severity,product_id,lot_id,transaction_id,receipt_number,
                           ticket_id,detail,owner_actor_id,opened_at,due_at)
                       VALUES ('SHORTAGE','open','warn',%s,%s,%s,%s,%s,%s,%s,%s,%s) RETURNING id''',
                    (s['product_id'], s['lot_id'], transaction_id, receipt_number, ticket_id, Json(detail),
                     owner, entered_at, due_at))
        exception_id = cur.fetchone()['id']
        cur.execute('''INSERT INTO shortage_flags(transaction_id,product_id,lot_id,short_lb,exception_id,
                           opened_at,due_at,owner_actor_id)
                       VALUES (%s,%s,%s,%s,%s,%s,%s,%s) RETURNING id''',
                    (transaction_id, s['product_id'], s['lot_id'], s['short_lb'], exception_id, entered_at, due_at, owner))
        recorded.append(dict(s, exception_id=exception_id, shortage_flag_id=cur.fetchone()['id'],
                             due_at=due_at, owner_actor_id=owner))
    return recorded


def pinned_lot_rows(cur, product_id, lot_ids):
    """Pack commit: pinned lots at or below zero are not in the FIFO list; shape them
    like `available_lots_for_product` rows so the shared posting core consumes them."""
    rows = []
    for lot_id in sorted(lot_ids):
        cur.execute('SELECT id, lot_code FROM lots WHERE id=%s AND product_id=%s FOR UPDATE', (lot_id, product_id))
        lot = cur.fetchone()
        if not lot:
            continue
        cur.execute('''SELECT COALESCE(SUM(tl.quantity_lb), 0) AS balance
                       FROM ledger_current_transaction_lines tl
                       JOIN ledger_current_transactions ct ON ct.id = tl.transaction_id
                       WHERE ct.effective_status = 'posted' AND tl.lot_id = %s''', (lot_id,))
        on_hand = float(cur.fetchone()['balance'])
        rows.append({'id': lot_id, 'lot_id': lot_id, 'lot_code': lot['lot_code'], 'on_hand': on_hand,
                     'available': on_hand, 'takeable': 0.0, 'reserved_lot_lb': 0.0, 'reserved_others_lot': 0.0,
                     'reserved_this_line_lot': 0.0, 'takeable_unpinned': 0.0, 'foreign_sku_shadow_lb': 0.0})
    return rows


# ---------------------------------------------------------------------------
# A. The photo gate at commit: hold, replay the hold, or release it
# ---------------------------------------------------------------------------
def hold_response(cur, ticket_id):
    cur.execute("SELECT id, status, due_at, detail FROM exceptions WHERE kind='LARGE_CORRECTION' AND ticket_id=%s", (ticket_id,))
    exc = cur.fetchone()
    return {'success': False, 'posted': False, 'held': True, 'status': HELD, 'ticket_id': ticket_id, 'exception_id': exc['id'] if exc else None,
            'exception_status': exc['status'] if exc else None,
            'error_code': 'PHOTO_REQUIRED',
            'message': (f'Corrections over {int(LARGE_CORRECTION_LB)} lb need a photo. Nothing was posted; the entry is '
                        'held for the owner to approve, or commit again with attachment_ref.'),
            'message_es': (f'Las correcciones de más de {int(LARGE_CORRECTION_LB)} lb necesitan foto. No se registró nada; '
                           'queda en espera de la aprobación del dueño, o vuelva a confirmar con attachment_ref.'),
            'correction_review': (exc['detail'] or {}).get('correction_review') if exc else None}


def hold_ticket(api, cur, row, actor, draft, acknowledged, payload_hash):
    """Nothing posts. Ticket → awaiting_approval (never expires), ONE
    exceptions(LARGE_CORRECTION, block) linked to ticket_id + payload_hash."""
    review = draft['correction_review']
    detail = {'payload_hash': payload_hash, 'action': row['action'], 'correction_review': review,
              'reason_code': draft.get('reason_code'), 'note': draft.get('note'),
              'product_id': draft.get('product_id'), 'lot_id': draft.get('lot_id'),
              'prepared_by_actor_id': row['actor_id'], 'prepared_by': row['operator_id'],
              'client_source': row['client_source'], 'happened_at': row['payload'].get('occurred_at')}
    cur.execute('''INSERT INTO exceptions(kind,status,severity,product_id,lot_id,ticket_id,detail,owner_actor_id)
                   VALUES ('LARGE_CORRECTION','open','block',%s,%s,%s,%s,%s)
                   ON CONFLICT (ticket_id) WHERE kind='LARGE_CORRECTION' DO NOTHING''',
                (draft.get('product_id'), draft.get('lot_id'), row['id'], Json(detail), permissions.owner_actor_id(cur)))
    cur.execute('''UPDATE write_tickets SET status=%s, acknowledged=%s,
                       draft = draft || jsonb_build_object('correction_review', %s::jsonb, 'held_at', clock_timestamp())
                   WHERE id=%s AND status IN ('prepared', %s)''',
                (HELD, Json(sorted(set(acknowledged))), json.dumps(review), row['id'], HELD))
    return hold_response(cur, row['id'])


def photo_required(draft):
    """A shared key (no named preparer) gets the plain refusal instead of a hold: there
    is nobody to post *for*, and the owner approves people, not keys. The ticket
    stays `prepared`; committing again with attachment_ref posts it."""
    review = draft['correction_review']
    message = (f'Corrections over {int(LARGE_CORRECTION_LB)} lb need a photo. Nothing was posted; commit again '
               'with attachment_ref (a shared key cannot hold an entry for owner approval — use your own key).')
    return {'detail': {'error_code': 'PHOTO_REQUIRED', 'message': message,
                       'message_es': (f'Las correcciones de más de {int(LARGE_CORRECTION_LB)} lb necesitan foto. No se '
                                      'registró nada; vuelva a confirmar con attachment_ref.'),
                       'held': False, 'blockers': [{'code': 'PHOTO_REQUIRED', 'message': message}],
                       'correction_review': review}}


def release_hold(cur, ticket_id, *, resolution_kind, actor_id, note, response, attachment_ref=None):
    """Close the LARGE_CORRECTION exception when the held post goes through (photo or approval)."""
    cur.execute("""UPDATE exceptions SET status='resolved', resolved_at=clock_timestamp(), resolved_by_actor_id=%s,
                       resolution_kind=%s, resolution_note=%s, resolution_ticket_id=%s,
                       transaction_id=%s, receipt_number=%s,
                       detail = detail || %s::jsonb
                   WHERE kind IN ('LARGE_CORRECTION','KOSHER_ATTESTATION') AND ticket_id=%s AND status IN ('open','escalated') RETURNING id""",
                (actor_id, resolution_kind, note, ticket_id, response.get('transaction_id'), response.get('receipt_number'),
                 json.dumps({'attachment_ref': attachment_ref, 'released_by': resolution_kind}), ticket_id))
    row = cur.fetchone()
    return row['id'] if row else None


def preparer_request(actor_row, ticket=None):
    """A Request whose identity is the PREPARER, so an owner's approval posts with
    entered_by = the person who prepared it (operator_id, entered_by_actor_id, trace).
    A preparer who only selected their name (091) stays a selection here too."""
    request = Request({'type': 'http', 'method': 'POST', 'path': '/exceptions/approve', 'headers': [],
                       'query_string': b'', 'route': None})
    actor = {k: actor_row[k] for k in ('id', 'name', 'role')}
    request.state.trusted_browser_id = None
    request.state.identity_via = None
    request.state.key_kind = 'actor'
    if ticket is not None and ticket.get('identity_via') == 'selection':
        actor.update(via='selection', trusted_browser_id=ticket.get('trusted_browser_id'))
        request.state.key_kind = 'selection'
        request.state.identity_via = 'selection'
        request.state.trusted_browser_id = ticket.get('trusted_browser_id')
    request.state.actor = actor
    return request


# ---------------------------------------------------------------------------
# B. The pre-make-adjust tag (§5 R3, weekly view item 3)
# ---------------------------------------------------------------------------
def record_pre_make_adjusts(cur, transaction_id, input_plan, *, ticket_id, receipt_number, action, actor_id, operator_id):
    """A POSITIVE adjust by the same actor on an ingredient this make/pack consumes,
    entered within 30 min before it, is `pre_make_adjust`: one exceptions(PRE_MAKE_ADJUST,
    info) per adjust posting (070 unique index — a second make never re-tags it), owner
    acknowledges on the weekly view. Same-actor = same entered_by_actor_id, or the same
    operator_id for the shared key. Clock = entry time (created_at), not occurred_at."""
    products = sorted({item['product_id'] for item in input_plan or []})
    if not products:
        return []
    cur.execute('SELECT created_at FROM transactions WHERE id=%s', (transaction_id,))
    entered_at = cur.fetchone()['created_at']
    consumed = {item['lot_id'] for item in input_plan or []}
    cur.execute('''SELECT t.id, t.created_at, t.receipt_number, t.ticket_id, tl.product_id, tl.lot_id,
                          l.lot_code, p.name AS product_name, tl.quantity_lb
                   FROM transactions t
                   JOIN ledger_current_transactions ct ON ct.id = t.id AND ct.effective_status = 'posted'
                   JOIN ledger_current_transaction_lines tl ON tl.transaction_id = t.id
                   JOIN lots l ON l.id = tl.lot_id
                   JOIN products p ON p.id = tl.product_id
                   WHERE t.type = 'adjust' AND tl.quantity_lb > 0 AND tl.product_id = ANY(%s)
                     -- A pack's batch yield difference (migration 110) is not a hand addition.
                     AND t.reason_code IS DISTINCT FROM 'yield_difference'
                     AND t.created_at >= %s - %s::interval AND t.created_at < %s
                     AND ((%s::int IS NOT NULL AND t.entered_by_actor_id = %s)
                          OR (%s::int IS NULL AND t.entered_by_actor_id IS NULL AND t.operator_id = %s))
                   ORDER BY t.id''',
                (products, entered_at, PRE_MAKE_WINDOW, entered_at, actor_id, actor_id, actor_id, operator_id))
    tagged = []
    for adj in cur.fetchall():
        minutes = round((entered_at - adj['created_at']).total_seconds() / 60, 1)
        detail = {'pre_make_adjust': True, 'adjust_lb': float(adj['quantity_lb']), 'minutes_before': minutes,
                  'same_lot': adj['lot_id'] in consumed, 'actor_id': actor_id, 'operator_id': operator_id,
                  'followed_by': {'action': action, 'transaction_id': transaction_id, 'receipt_number': receipt_number,
                                  'ticket_id': ticket_id},
                  'rule': f'positive adjust within {int(PRE_MAKE_WINDOW.total_seconds() // 60)} min before a {action} '
                          'on the same ingredient by the same actor (§5 R3)'}
        cur.execute('''INSERT INTO exceptions(kind,status,severity,product_id,lot_id,transaction_id,receipt_number,
                           ticket_id,detail,owner_actor_id,opened_at)
                       VALUES ('PRE_MAKE_ADJUST','open','info',%s,%s,%s,%s,%s,%s,%s,%s)
                       ON CONFLICT (transaction_id) WHERE kind='PRE_MAKE_ADJUST' DO NOTHING RETURNING id''',
                    (adj['product_id'], adj['lot_id'], adj['id'], adj['receipt_number'], adj['ticket_id'], Json(detail),
                     permissions.owner_actor_id(cur), entered_at))
        inserted = cur.fetchone()
        if inserted is None:
            cur.execute("SELECT id FROM exceptions WHERE kind='PRE_MAKE_ADJUST' AND transaction_id=%s", (adj['id'],))
            inserted = cur.fetchone()
        tagged.append({'exception_id': inserted['id'], 'adjust_transaction_id': adj['id'],
                       'adjust_receipt_number': adj['receipt_number'], 'product_id': adj['product_id'],
                       'product_name': adj['product_name'], 'lot_id': adj['lot_id'], 'lot_code': adj['lot_code'],
                       'adjust_lb': float(adj['quantity_lb']), 'minutes_before': minutes, 'same_lot': adj['lot_id'] in consumed})
    return tagged


# ---------------------------------------------------------------------------
# E. /exceptions routes
# ---------------------------------------------------------------------------
def _non_blank(value):
    if value is not None and not str(value).strip():
        raise ValueError('must not be blank')
    return value.strip() if isinstance(value, str) else value


def _trimmed(value):
    return value.strip() or None if isinstance(value, str) else value


class ResolveRequest(BaseModel):
    attachment_id: Optional[int] = Field(None, gt=0)

    @model_validator(mode='before')
    @classmethod
    def attachment_alias(cls, values):
        if values.get('attachment_id') is not None:
            if values.get('attachment_ref'):
                fail(422, 'AMBIGUOUS_ATTACHMENT', 'The attachment was specified twice. Choose the file once.',
                     message_es='Se indicó el adjunto dos veces. Elige el archivo una sola vez.')
            values['attachment_ref'] = str(values['attachment_id'])
        return values

    resolution_kind: str = Field(min_length=1, max_length=40)
    note: str = Field(min_length=1, max_length=2000)
    receipt_number: Optional[str] = Field(None, max_length=40)
    # 'counted': what is physically on the lot now — finite and sane, or 422 (NaN/±inf/1e400/absurd never reach SQL).
    counted_lb: Optional[float] = Field(None, ge=0, le=MAX_COUNTED_LB, allow_inf_nan=False)
    attachment_ref: Optional[str] = Field(None, min_length=1, max_length=500)   # photo for a > 500 lb counted correction
    reason_code: Optional[str] = Field(None, max_length=40)   # NO_SIGNED_COPY closed without a photo: one of the set reasons
    # Releasing a hold: who is pressing (migration 113, owner_press.check).
    pressed_by: Optional[Literal['michael', 'assistant']] = None
    go_ahead_words: Optional[str] = Field(None, max_length=2000)

    _strip = field_validator('note', 'receipt_number', 'attachment_ref')(_non_blank)
    _words = field_validator('go_ahead_words')(_trimmed)

    class Config:
        extra = 'forbid'


class ResolveWithSources(ResolveRequest):
    source_version: Optional[str] = Field(None, min_length=64, max_length=64)
    source_exclusions: Optional[dict[int, str]] = None
    possible_source_lot_ids: Optional[list[StrictInt]] = Field(None, min_length=1)


class DecisionRequest(BaseModel):
    attachment_ref: Optional[str] = Field(None, min_length=1, max_length=500)
    attachment_id: Optional[int] = Field(None, gt=0)
    note: Optional[str] = Field(None, max_length=2000)
    # Approving a held extra-kosher entry: who is pressing (migration 113, owner_press.check).
    pressed_by: Optional[Literal['michael', 'assistant']] = None
    go_ahead_words: Optional[str] = Field(None, max_length=2000)

    _trim = field_validator('note', 'go_ahead_words')(_trimmed)

    class Config:
        extra = 'forbid'


# ---------------------------------------------------------------------------
# E. Resolution evidence (Codex review of PR #94, item 1)
# ---------------------------------------------------------------------------
def _receipt_ticket(cur, receipt_number):
    cur.execute('SELECT id, action, status, committed_at FROM write_tickets WHERE receipt_number=%s', (receipt_number,))
    ticket = cur.fetchone()
    if not ticket:
        fail(404, 'RECEIPT_NOT_FOUND', 'FL found no receipt with that number. Check the number or look in Today’s entries.',
             message_es='FL no encontró ese recibo. Revisa el número o busca en las entradas de hoy.')
    return ticket


def shortage_evidence(api, cur, request, actor, row, body):
    """What closes a shortage. Returns (resolution_ticket_id, detail patch) or fails.

    counted          — `counted_lb` (the physical count now) is required; the counted
                       correction (reason physical_count, entered by the resolver) posts
                       HERE, in the same transaction as the close — the only way a
                       positive adjust ever reaches a lot with an open shortage. Over
                       500 lb it needs `attachment_ref` until migration 096; after
                       it the photo is optional and the owner is emailed.
    missing_movement — `receipt_number` of a COMMITTED receipt whose still-effective
                       posting put stock on the SAME lot after the shortage opened. Its
                       pounds are CONSUMED: `shortage_evidence_claims` (071) records how
                       much of each receipt every resolution used, under FOR UPDATE on the
                       receipt's ticket, so one 20 lb receipt can never close 26 lb of
                       shortages. A receipt that covers less than what is still open is
                       claimed in part and the shortage STAYS OPEN for the remainder
                       (returns closes=False). Anything else is RECEIPT_NOT_MATCHING.
    voided           — the short posting itself is no longer effective (voided).
    unverified       — owner decision 2026-11-05: close on the note alone. No count,
                       receipt or photo; nothing posts and the lot keeps its book
                       balance. Recorded as verified=false.
    Returns (resolution_ticket_id, detail patch, closes).
    """
    import resolution_receipts
    cur.execute('SELECT id, short_lb FROM shortage_flags WHERE exception_id=%s', (row['id'],))
    flag = cur.fetchone()
    short_lb = float(flag['short_lb']) if flag else None
    kind = body.resolution_kind
    if kind == 'counted':
        if body.counted_lb is None:
            fail(422, 'COUNT_REQUIRED', 'The physical count is missing. Enter the pounds actually in the lot now.',
                 message_es='Falta el conteo físico. Escribe las libras que hay en el lote ahora.')
        if row['lot_id'] is None:
            fail(409, 'LOT_REQUIRED', 'This item has no lot to count. Ask the office to check the entry before counting.',
                 message_es='Este caso no tiene un lote para contar. Pide a la oficina que revise la entrada antes de contar.')
        permissions.require('adjust', actor)
        require_own_words(body.note)          # B10: the person's words, not FL's "Shortage #n counted" prefix
        cur.execute('SELECT id, lot_code, product_id, status FROM lots WHERE id=%s FOR UPDATE', (row['lot_id'],))
        lot = cur.fetchone()
        if not lot or lot['status'] == 'merged':
            fail(409, 'LOT_NOT_FOUND', 'The lot is missing or was merged. Check the current lot number before resolving the shortage.',
                 message_es='El lote no aparece o se fusionó. Revisa el número de lote actual antes de resolver el faltante.')
        cur.execute('SELECT * FROM products WHERE id=%s', (lot['product_id'],))
        product = dict(cur.fetchone())
        book = float(api.lot_on_hand(cur, lot['id']))
        delta = round(float(body.counted_lb) - book, 4)
        review = correction_review(api, 'adjust', product, delta, book_balance_before=book, reason_code='physical_count',
                                   immediate=destination_rules(cur))
        resolution = {'kind': 'counted', 'counted_lb': float(body.counted_lb), 'book_before_lb': book, 'delta_lb': delta,
                      'short_lb': short_lb, 'correction_review': review, 'attachment_ref': body.attachment_ref,
                      'transaction_id': None, 'new_balance_lb': book}
        if body.attachment_ref:
            import attachments
            evidence = attachments.verified(cur, body.attachment_ref, actor, exception_id=row['id'], kinds=('correction_photo',), claim=True)
            attachments.load(api, evidence)
        adjustment = None
        if abs(delta) > EPSILON:
            if review['photo_required'] and not body.attachment_ref:
                fail(422, 'PHOTO_REQUIRED',
                     f'The counted correction is {abs(delta)} lb, over {int(LARGE_CORRECTION_LB)} lb: attach a photo (attachment_ref).',
                     message_es=f'La corrección contada es de {abs(delta)} lb, más de {int(LARGE_CORRECTION_LB)} lb: adjunte foto.',
                     correction_review=review)
            cur.execute("SELECT label_en, label_es FROM correction_reasons WHERE code='physical_count'")
            labels = cur.fetchone() or {'label_en': 'Physical count', 'label_es': 'Conteo físico'}
            req = api.AdjustRequest(mode='commit', product_name=product['name'], lot_code=lot['lot_code'], adjustment_lb=delta,
                                    reason=labels['label_en'], reason_es=labels['label_es'])
            adjustment = resolution_receipts.begin(api, cur, 'adjust', actor,
                {'lot_id': lot['id'], 'delta_lb': delta, 'reason_code': 'physical_count', 'note': body.note},
                {'product_id': product['id'], 'product_name': product['name'], 'lot_id': lot['id'],
                 'lot_code': lot['lot_code'], 'delta_lb': delta, 'correction_review': review, 'exception_id': row['id']})
            posted = api._adjust_commit_core(cur, req, request, api.get_plant_now(), 'database', product=product,
                                             lot_id=lot['id'], **adjustment, reason_code='physical_count',
                                             note=f'Shortage #{row["id"]} counted {float(body.counted_lb)} lb: {body.note}', count_to=body.counted_lb)
            if hasattr(posted, 'status_code'):
                fail(409, 'CORRECTION_BLOCKED', 'The product rules blocked this count correction. Ask the office to review the product and lot.',
                     message_es='Las reglas del producto impiden esta corrección de conteo. Pide a la oficina que revise el producto y el lote.',
                     blocked=json.loads(bytes(posted.body).decode()))
            if body.attachment_ref:
                cur.execute('UPDATE attachments SET transaction_id=%s WHERE id=%s', (posted['transaction_id'], evidence['id']))
            posted.update(**adjustment, replayed=False, correction_review=review, exception_id=row['id'], lot_id=lot['id'])
            import kosher_tiers
            kosher_tiers.snapshot_response(cur, posted, 'adjust', {'lot_id': lot['id']})
            resolution_receipts.finish(api, cur, adjustment, posted,
                {'transaction_ids': [posted['transaction_id']], 'lot_ids': [lot['id']]})
            resolution.update(transaction_id=posted['transaction_id'], new_balance_lb=float(posted['new_balance_lb']),
                              **adjustment)
        return adjustment['ticket_id'] if adjustment else None, {'resolution': resolution}, True
    if kind == 'missing_movement':
        if not body.receipt_number:
            fail(422, 'RECEIPT_REQUIRED', 'The missing movement needs a receipt. Enter the receipt number for the delivery or batch you recorded.',
                 message_es='Falta el recibo del movimiento pendiente. Escribe el número del recibo de la entrega o tanda que registraste.')
        ticket = _receipt_ticket(cur, body.receipt_number)
        # Every claim on this receipt is serialized on its ticket row (lock held to COMMIT),
        # so two resolutions cannot both spend the same pounds.
        cur.execute('SELECT id FROM write_tickets WHERE id=%s FOR UPDATE', (ticket['id'],))
        problems = []
        if ticket['status'] != 'committed':
            problems.append(f'receipt {body.receipt_number} is {ticket["status"]}, not committed')
        cur.execute('''SELECT t.id, t.created_at, COALESCE(SUM(tl.quantity_lb), 0) AS added_lb
                       FROM transactions t
                       JOIN ledger_current_transactions ct ON ct.id = t.id AND ct.effective_status = 'posted'
                       JOIN ledger_current_transaction_lines tl ON tl.transaction_id = t.id
                       WHERE t.ticket_id = %s AND tl.lot_id = %s AND tl.quantity_lb > 0
                       GROUP BY t.id, t.created_at ORDER BY t.id''', (ticket['id'], row['lot_id']))
        lines = cur.fetchall()
        added = sum(float(line['added_lb']) for line in lines)
        cur.execute('SELECT COALESCE(SUM(claimed_lb), 0) AS used FROM shortage_evidence_claims WHERE evidence_ticket_id=%s AND lot_id=%s',
                    (ticket['id'], row['lot_id']))
        used = float(cur.fetchone()['used'])
        available = round(added - used, 4)
        cur.execute('SELECT COALESCE(SUM(claimed_lb), 0) AS claimed FROM shortage_evidence_claims WHERE exception_id=%s', (row['id'],))
        already = float(cur.fetchone()['claimed'])
        remaining = None if short_lb is None else round(short_lb - already, 4)
        if not lines:
            problems.append('it puts no stock on the short lot (same lot required)')
        else:
            if any(line['created_at'] < row['opened_at'] for line in lines):
                problems.append('it was entered before the shortage opened, so it was already counted')
            if available <= EPSILON:
                problems.append(f'its {added} lb on this lot are already used by other shortage resolutions ({used} lb claimed)')
        if problems:
            fail(409, 'RECEIPT_NOT_MATCHING',
                 f'Receipt {body.receipt_number} does not explain shortage #{row["id"]}: ' + '; '.join(problems) + '.',
                 message_es=f'El recibo {body.receipt_number} no explica el faltante #{row["id"]}.',
                 problems=problems, receipt_number=body.receipt_number, short_lb=short_lb,
                 receipt_added_lb=added, receipt_used_lb=used, remaining_lb=remaining)
        claim = available if remaining is None else min(available, remaining)
        claim_id = None
        if claim > EPSILON:
            cur.execute('''INSERT INTO shortage_evidence_claims(exception_id, shortage_flag_id, evidence_ticket_id, evidence_receipt_number,
                               lot_id, claimed_lb, claimed_by_actor_id)
                           VALUES (%s,%s,%s,%s,%s,%s,%s) RETURNING id''',
                        (row['id'], flag['id'] if flag else None, ticket['id'], body.receipt_number, row['lot_id'], claim, actor['id']))
            claim_id = cur.fetchone()['id']
        left = None if remaining is None else round(remaining - claim, 4)
        closes = left is None or left <= EPSILON
        resolution = {'kind': 'missing_movement', 'receipt_number': body.receipt_number,
                      'transaction_ids': [line['id'] for line in lines], 'added_lb': added, 'receipt_used_before_lb': used,
                      'claimed_lb': claim, 'claim_id': claim_id, 'claimed_total_lb': round(already + claim, 4),
                      'short_lb': short_lb, 'remaining_lb': left, 'closes': closes,
                      'balance_now_lb': float(api.lot_on_hand(cur, row['lot_id']))}
        return ticket['id'], {'resolution' if closes else 'last_claim': resolution}, closes
    if kind == 'voided':
        status = None
        if row['transaction_id'] is not None:
            cur.execute('SELECT effective_status FROM ledger_current_transactions WHERE id=%s', (row['transaction_id'],))
            found = cur.fetchone()
            status = found['effective_status'] if found else None
        if status != 'voided':
            fail(409, 'POSTING_STILL_EFFECTIVE',
                 f'The short posting (transaction {row["transaction_id"]}) is {status or "unknown"}, not voided; void it first.',
                 message_es='El registro con faltante no está anulado; anúlelo primero.',
                 transaction_id=row['transaction_id'], effective_status=status)
        ticket_id = _receipt_ticket(cur, body.receipt_number)['id'] if body.receipt_number else None
        return ticket_id, {'resolution': {'kind': 'voided', 'transaction_id': row['transaction_id'], 'effective_status': status}}, True
    if kind == UNVERIFIED:
        require_unverified_close(cur)
        if body.counted_lb is not None or body.receipt_number or body.attachment_ref:
            fail(422, 'UNVERIFIED_NOTE_ONLY',
                 "Resolving without a count takes only a note. To record a count use 'counted'; "
                 "to link a receipt use 'missing_movement'.",
                 message_es="Resolver sin conteo solo lleva una nota. Para un conteo use 'contado'; "
                            "para vincular un recibo use 'movimiento faltante'.")
        balance = float(api.lot_on_hand(cur, row['lot_id'])) if row['lot_id'] is not None else None
        return None, {'resolution': {'kind': UNVERIFIED, 'verified': False, 'inventory_changed': False,
                                     'short_lb': short_lb, 'book_balance_lb': balance}}, True
    return None, {}, True


def unverified_close_enabled(cur):
    cur.execute('SELECT 1 FROM migration_markers WHERE name=%s', (UNVERIFIED_MARKER,))
    return cur.fetchone() is not None


def require_unverified_close(cur):
    if not unverified_close_enabled(cur):
        fail(503, 'UNVERIFIED_CLOSE_UNAVAILABLE',
             'Resolving without a count is not switched on yet (migration 092); nothing was recorded. Tell the office.',
             message_es='Resolver sin conteo aún no está activado (migración 092); no se registró nada. Avisa a la oficina.')


def identified_evidence(cur, row):
    """UNIDENTIFIED_LOT closes as `identified` only once the lot carries its identity (A5)."""
    cur.execute('SELECT identity_status FROM lots WHERE id=%s', (row['lot_id'],))
    lot = cur.fetchone()
    status = lot['identity_status'] if lot else None
    if status != 'identified':
        fail(409, 'LOT_NOT_IDENTIFIED', 'Identify the lot first (supplier lot); it is still ' + (status or 'unknown') + '.',
             message_es='Identifique el lote primero.', identity_status=status)
    return {'resolution': {'kind': 'identified', 'identity_status': status}}


def _nest(item, id_key, name_key, out_key, name_out='name'):
    id_, name = item.pop(id_key, None), item.pop(name_key, None)
    item[out_key] = {'id': id_, name_out: name} if id_ is not None else None


def allowed_actions(row, actor, *, unverified=True, cur=None):
    """The same A2 policy as the write gate; evidence is still checked on write.
    `unverified=False` (migration 092 not applied) hides the no-count close."""
    base = _allowed_actions(row, actor, unverified=unverified)
    if row['status'] in ('open', 'escalated') and 'waived' not in base and named_waiver(cur, row, actor, 'waived'):
        base = base + ['waived']
    return base


def needs_both_lots(row):
    """118: a correction whose other lot is not known leaves total stock wrong, so a note does not close
    it (Michael, 2026-12-16). Voiding the correction closes it; it is then entered again with both lots."""
    return row['kind'] == 'WRONG_LOT_REVIEW' and 'OTHER_LOT_UNKNOWN' in ((row.get('detail') or {}).get('review') or [])


def _owner_only(row):
    """Kinds only the owner closes, plus a wrong-lot correction between two kinds of lot (118) or with
    something about a hold (119)."""
    return row['kind'] in OWNER_KINDS or (row['kind'] == 'WRONG_LOT_REVIEW' and not OWNER_REVIEWS.isdisjoint(
        (row.get('detail') or {}).get('review') or []))


def _allowed_actions(row, actor, *, unverified=True):
    role = permissions.role_of(actor)
    if row['status'] in ('open', 'escalated') and self_ack(row, actor):
        return list(RESOLUTION_KINDS[row['kind']])
    if row['status'] not in ('open', 'escalated') or not permissions.allowed('resolve_exception', role):
        return []
    owner = permissions.allowed('approve_exception', role)
    if needs_both_lots(row) or (_owner_only(row) and not owner):
        return []
    if row['kind'] in INVENTORY_KINDS and not permissions.inventory_person(actor):
        return []
    if row['kind'] in ('LARGE_CORRECTION', 'KOSHER_ATTESTATION'):
        return ['approve', 'reject'] if row.get('ticket_status') == HELD and owner else []
    return [kind for kind in RESOLUTION_KINDS.get(row['kind'], DEFAULT_RESOLUTIONS)
            if (kind not in OWNER_RESOLUTIONS or owner) and (kind != UNVERIFIED or unverified)]


def _view(cur, row, actor=None, *, unverified=None, presses=None, press_on=None, source_detail=False):
    item = dict(row)
    # Only the recorded opening-balance source marks a historical stock item.
    item['is_opening_stock'] = (item.get('kind') == 'UNIDENTIFIED_LOT' and
                                (item.get('lot_entry_source_notes') or '').upper().startswith(('OPENING BALANCE ', 'STAGING OPENING STOCK ')))
    if actor and unverified is None and row['kind'] == 'SHORTAGE':
        unverified = unverified_close_enabled(cur)
    item['allowed_actions'] = allowed_actions(row, actor, unverified=bool(unverified), cur=cur) if actor else []
    # 113: the approve/release button asks who is pressing, and a closed item says who pressed it.
    if {'approve', 'released'} & set(item['allowed_actions']) and owner_press.asked(cur, item['kind'], on=press_on):
        item['press_choice_required'] = True
    item.update((owner_press.for_exceptions(cur, [row]) if presses is None else presses).get(row['id'], {}))
    # Closed on a note alone (owner decision 2026-11-05): never shown as verified.
    item['unverified'] = item.get('resolution_kind') == UNVERIFIED
    if item['unverified'] and item['kind'] == 'SHORTAGE':
        item['source_review'] = pack_sources.latest(cur, item['id'])
        if actor and permissions.allowed('approve_exception', permissions.role_of(actor)):
            cur.execute("SELECT 1 FROM ledger_current_transactions t JOIN products p ON p.id=%s "
                        "WHERE t.id=%s AND t.type='pack' AND t.effective_status='posted' AND p.type='batch'",
                        (row['product_id'], row['transaction_id']))
            item['can_review_sources'] = bool(cur.fetchone())
    item['overdue'] = bool(item['due_at'] and item['status'] in ('open', 'escalated')
                           and item['due_at'] < datetime.now(PLANT_TIMEZONE))
    if item['kind'] == 'WRONG_LOT_REVIEW' and (item['detail'] or {}).get('holds'):
        import wrong_lot_holds
        item['detail'] = dict(item['detail'], holds=wrong_lot_holds.mark_released(cur, item['detail']['holds']))
    _nest(item, 'product_id', 'product_name', 'product')
    _nest(item, 'lot_id', 'lot_code', 'lot', 'lot_code')
    _nest(item, 'owner_actor_id', 'owner_name', 'owner')
    _nest(item, 'resolved_by_actor_id', 'resolved_by_name', 'resolved_by')
    if item['kind'] in EVIDENCE_KINDS:
        cur.execute('SELECT id,short_lb,status,resolution_kind,resolved_at,due_at FROM shortage_flags WHERE exception_id=%s', (item['id'],))
        flag = cur.fetchone()
        item['shortage_flag'] = dict(flag) if flag else None
        cur.execute('''SELECT id, evidence_ticket_id, evidence_receipt_number, lot_id, claimed_lb, claimed_at, claimed_by_actor_id
                       FROM shortage_evidence_claims WHERE exception_id=%s ORDER BY id''', (item['id'],))
        claims = [dict(c) for c in cur.fetchall()]
        claimed = round(sum(float(c['claimed_lb']) for c in claims), 4)
        short = float(flag['short_lb']) if flag else None
        item['evidence'] = {'claimed_lb': claimed, 'remaining_lb': None if short is None else round(short - claimed, 4), 'claims': claims}
        if (flag and actor and permissions.allowed('approve_exception', permissions.role_of(actor))
                and (item.get('can_review_sources') or (source_detail and UNVERIFIED in item['allowed_actions']))):
            lots, ok = pack_sources.candidates(cur, dict(row, short_lb=flag['short_lb']))
            saved = item.get('source_review') or (item.get('detail') or {}).get('resolution') or {}
            if saved.get('possible_source_lots'):
                item['source_review_stale'] = not pack_sources.review_current(lots, ok, saved)
            if source_detail:
                item['possible_sources'] = lots
                item['source_version'] = pack_sources.source_version(lots, item.get('source_review'))
    return item


_SELECT = '''SELECT e.*, p.name AS product_name, l.lot_code, l.entry_source AS lot_entry_source, l.entry_source_notes AS lot_entry_source_notes, o.name AS owner_name, r.name AS resolved_by_name,
                    wt.status AS ticket_status, wt.receipt_number AS ticket_receipt_number,
                    fixing.receipt_number AS resolution_posting_receipt_number
             FROM exceptions e
             LEFT JOIN products p ON p.id=e.product_id
             LEFT JOIN lots l ON l.id=e.lot_id
             LEFT JOIN actors o ON o.id=e.owner_actor_id
             LEFT JOIN actors r ON r.id=e.resolved_by_actor_id
             LEFT JOIN write_tickets wt ON wt.id=e.ticket_id
             LEFT JOIN write_tickets fixing ON fixing.id=e.resolution_ticket_id'''


def _one(cur, exception_id, lock=False):
    if lock:
        cur.execute('SELECT id FROM exceptions WHERE id=%s FOR UPDATE', (exception_id,))
        if not cur.fetchone():
            fail(404, 'EXCEPTION_NOT_FOUND', 'FL cannot find this review item. Refresh the list and check the item number.',
                 message_es='FL no encuentra este caso. Actualiza la lista y revisa el número.')
    cur.execute(_SELECT + ' WHERE e.id=%s', (exception_id,))
    row = cur.fetchone()
    if not row:
        fail(404, 'EXCEPTION_NOT_FOUND', 'FL cannot find this review item. Refresh the list and check the item number.',
             message_es='FL no encuentra este caso. Actualiza la lista y revisa el número.')
    return row


def _record_resolution(api, cur, row, actor, kind, *, prepared=None):
    import resolution_receipts
    receipt = resolution_receipts.decision(api, cur, row, actor, kind, prepared=prepared)
    response = _view(cur, _one(cur, row['id']), actor)
    response['replayed'] = False
    if prepared is not None:
        response = {**receipt, 'replayed': False, 'exception': response,
                    'source_receipt_number': row['receipt_number'],
                    'adjustment_receipt_number': (response.get('detail') or {}).get('resolution', {}).get('receipt_number')
                    if kind == 'counted' else None}
    return resolution_receipts.finish(api, cur, receipt, response,
        {'exception_id': row['id'], 'transaction_ids': [], 'lot_ids': []})


# Owner decision 2026-12-08: Luz closes her own review items. An office person may close a
# NO_SIGNED_COPY item assigned to them (owner_actor_id), and nothing else; every other
# exception keeps the resolve_exception / approve_exception matrix.
SELF_ACK_KINDS = frozenset({'NO_SIGNED_COPY'})


def self_ack(row, actor, kind='acknowledged'):
    # The person the notice is assigned to, however she signed in: with her own office
    # key or approved browser (office role), or tapped on the four-name screen, which
    # gives every staff member the staff_selected role (Codex review of PR 266: that is
    # how Luz signs in every day). The assignment (owner_actor_id) is the real gate.
    return (row['kind'] in SELF_ACK_KINDS and kind in RESOLUTION_KINDS[row['kind']]
            and permissions.role_of(actor) in (permissions.OFFICE, permissions.SELECTED_STAFF)
            and actor.get('id') is not None and row.get('owner_actor_id') == actor.get('id'))


# Owner decision 2026-12-15: a receiving photo-missing item may be waived by the people behind
# these name buttons (however they signed in: name screen, own key or approved browser), each
# with a typed reason. Miriam and shared keys may not. Shipping's photo items are unchanged.
RECEIVE_WAIVERS = frozenset({'Michael', 'Luz', 'Arturo'})
WAIVER_REASON_MIN = 5


def named_waiver(cur, row, actor, kind):
    if (cur is None or row.get('kind') != 'RECEIVE_PHOTO_MISSING' or kind != 'waived'
            or not actor or actor.get('id') is None):
        return False
    import person_notices
    return person_notices.name_of(cur, actor['id']) in RECEIVE_WAIVERS


def waiver_reason(row, kind, note):
    """A receiving photo-missing item is never waived without a typed reason, whoever waives it."""
    if row.get('kind') == 'RECEIVE_PHOTO_MISSING' and kind == 'waived':
        reason = ' '.join((note or '').split())
        if len(reason) < WAIVER_REASON_MIN:
            fail(422, 'WAIVE_REASON_REQUIRED',
                 f'Type why the photo is being waived (at least {WAIVER_REASON_MIN} characters). Nothing was changed.')
        return reason
    return note


def no_signed_copy_reason(row, body):
    """Closing "No signed copy" without the photo needs one of the set reasons and a typed note
    (whoever closes it). Returns the resolution block kept on the item, or None for other closes."""
    if row.get('kind') != 'NO_SIGNED_COPY' or body.resolution_kind != 'acknowledged':
        if body.reason_code is not None:
            fail(422, 'REASON_NOT_USED', 'A set reason is only used to close "No signed copy" without a photo.')
        return None
    if body.reason_code not in NO_SIGNED_COPY_REASONS:
        fail(422, 'NO_SIGNED_COPY_REASON_REQUIRED',
             'Choose why there is no signed copy, or attach the photo of the signed paper. Nothing was changed.',
             message_es='Elige por qué no hay copia firmada, o adjunta la foto del papel firmado. No se cambió nada.',
             reasons=[{'code': code, 'label_en': en, 'label_es': es} for code, (en, es) in NO_SIGNED_COPY_REASONS.items()])
    if len(' '.join((body.note or '').split())) < NO_SIGNED_COPY_NOTE_MIN:
        fail(422, 'NO_SIGNED_COPY_NOTE_REQUIRED',
             f'Type what you found out (at least {NO_SIGNED_COPY_NOTE_MIN} characters). Nothing was changed.',
             message_es=f'Escribe lo que averiguaste (al menos {NO_SIGNED_COPY_NOTE_MIN} caracteres). No se cambió nada.')
    en, es = NO_SIGNED_COPY_REASONS[body.reason_code]
    return {'kind': 'acknowledged', 'reason_code': body.reason_code, 'reason': en, 'reason_es': es}


def require_resolver(actor):
    """Route-level gate before the exception is read: office may go on to the
    row check (`require_resolution`, which allows only `self_ack`); others need
    resolve_exception as before."""
    if permissions.role_of(actor) == permissions.OFFICE and actor.get('id') is not None:
        return permissions.OFFICE
    return permissions.require('resolve_exception', actor)


def require_resolution(row, actor, kind, cur=None):
    if row.get('kind') == 'LOT_REHOLD':
        permissions.require('rehold_lot', actor)
    if row.get('kind') == 'RECEIVE_PHOTO_MISSING' and kind == 'waived' and (not actor or actor.get('id') is None):
        fail(403, 'NAMED_PERSON_REQUIRED', 'A missing photo is waived by a named person (Michael, Luz or Arturo), not a shared key.')
    mine = self_ack(row, actor, kind) or named_waiver(cur, row, actor, kind)
    if not mine:
        permissions.require('resolve_exception', actor)
    if row['kind'] in INVENTORY_KINDS:
        what = (('identify a lot', 'identificar un lote') if row['kind'] == 'UNIDENTIFIED_LOT'
                else ('review a wrong-lot correction', 'revisar una corrección de lote') if row['kind'] == 'WRONG_LOT_REVIEW'
                else ('close an inventory shortage', 'cerrar un faltante de inventario'))
        permissions.require_inventory_person(actor, *what)
    if not mine and (_owner_only(row) or kind in OWNER_RESOLUTIONS):
        permissions.require('approve_exception', actor)
    if row['kind'] in ('LARGE_CORRECTION', 'KOSHER_ATTESTATION'):
        fail(409, 'USE_APPROVE_OR_REJECT', 'This correction is on hold. Ask the owner to approve or reject it.',
             message_es='Esta corrección está retenida. Pide al dueño que la apruebe o la rechace.',
             approve=f"/exceptions/{row['id']}/approve", reject=f"/exceptions/{row['id']}/reject")
    if row['status'] not in ('open', 'escalated'):
        fail(409, 'EXCEPTION_CLOSED', f'Review item #{row["id"]} is already {row["status"]}. Refresh the list and check its history.',
             message_es=f'El caso n.º {row["id"]} ya está cerrado. Actualiza la lista y revisa su historial.',
             status=row['status'], resolution_kind=row['resolution_kind'],
             resolved_at=row['resolved_at'].isoformat() if row['resolved_at'] else None)
    choices = RESOLUTION_KINDS.get(row['kind'], DEFAULT_RESOLUTIONS)
    if kind not in choices:
        fail(422, 'RESOLUTION_KIND_INVALID', f"{row['kind']} resolves as one of {', '.join(choices)}.", allowed=list(choices))
    if not mine and kind not in allowed_actions(row, actor, cur=cur):
        permissions.require('approve_exception', actor)


def lock_resolution(cur, exception_id):
    # Same order as attachment writes: shipment before exception, then lot.
    cur.execute('SELECT shipment_id,kind FROM exceptions WHERE id=%s', (exception_id,))
    head = cur.fetchone()
    if head and head['kind'] in ('BOL_PHOTO_MISSING', 'NO_SIGNED_COPY') and head['shipment_id'] is not None:
        cur.execute('SELECT id FROM shipments WHERE id=%s FOR UPDATE', (head['shipment_id'],))
    return _one(cur, exception_id, lock=True)


def resolve_in_transaction(api, cur, exception_id, body, request, actor, *, prepared=None):
    require_resolver(actor)   # the row check (require_resolution) follows under the lock
    import resolution_receipts
    actor = resolution_receipts.current_actor(cur, actor)
    row = lock_resolution(cur, exception_id)
    if needs_both_lots(row) and row['status'] in ('open', 'escalated') and permissions.inventory_person(actor):
        fail(409, 'WRONG_LOT_NEEDS_BOTH_LOTS',
             'This stays on the list until it is fixed: total stock is still wrong. Void the correction and enter it again with both lots.',
             message_es='Esto queda en la lista hasta que se corrija: el inventario total sigue mal. Anula la corrección y regístrala otra vez con los dos lotes.')
    supplement = pack_sources.followup(row, body)
    if not supplement:
        require_resolution(row, actor, body.resolution_kind, cur)
    press = owner_press.check(cur, row['kind'], body.resolution_kind, body,
                              client_source=prepared['client_source'] if prepared else None)
    note = waiver_reason(row, body.resolution_kind, body.note)
    no_copy = no_signed_copy_reason(row, body)
    unknown = pack_sources.validate(cur, row, body, actor)
    # Evidence: a shortage closes on a matching correction or receipt, never on a note
    # alone — except the explicit 'unverified' close (owner decision 2026-11-05).
    resolution_ticket_id, patch, closes = None, {}, True
    if row['kind'] in EVIDENCE_KINDS:
        resolution_ticket_id, patch, closes = shortage_evidence(api, cur, request, actor, row, body)
        if supplement:
            api._record_actor_write(cur, request, 'exceptions', exception_id)
            return pack_sources.record_review(api, cur, row, actor, body, unknown, prepared)
        if unknown:
            patch['resolution'].update(unknown)
    elif no_copy:
        patch = {'resolution': no_copy}
    elif row['kind'] == 'NO_SIGNED_COPY':
        if not body.attachment_ref:
            fail(422, 'PHOTO_REQUIRED', 'Upload and attach the photo of the signed paper.',
                 message_es='Sube y adjunta la foto del papel firmado.')
        import attachments, ship_proof
        patch = {'photo': attachments.attach_shipment(api, cur, row['shipment_id'], body.attachment_ref, actor)}
        if not ship_proof.is_proof(patch['photo']):
            fail(422, 'ATTACHMENT_KIND_INVALID', 'Attach a photo of the signed BOL, pickup receipt or packing slip.',
                 message_es='Adjunta una foto del BOL, recibo de recogida o nota de empaque firmados.')
    elif row['kind'] in ('BOL_PHOTO_MISSING', 'SHIPMENT_PROOF_MISSING') and body.resolution_kind == 'photo_attached':
        if not body.attachment_ref:
            fail(422, 'PHOTO_REQUIRED', 'Upload and attach the BOL photo.')
        import attachments
        patch = {'photo': attachments.attach_shipment(api, cur, row['shipment_id'], body.attachment_ref, actor)}
        if patch['photo']['kind'] != 'bol' or not patch['photo']['content_type'].startswith('image/'):
            fail(422, 'ATTACHMENT_KIND_INVALID', 'The attachment is missing a BOL photo. Upload a clear photo of the bill of lading.',
                 message_es='Falta la foto del BOL. Sube una foto clara del documento de transporte.')
    elif row['kind'] == 'RECEIVE_PHOTO_MISSING' and body.resolution_kind == 'photo_attached':
        import receive_matching
        patch = {'photo': receive_matching.attach_missing_photo(api, cur, row, body.attachment_ref, actor)}
    elif row['kind'] == 'UNIDENTIFIED_LOT' and body.resolution_kind == 'identified':
        patch = identified_evidence(cur, row)
    elif row['kind'] in ('KOSHER_OATS_HOLD', 'LOT_REHOLD', 'WRONG_LOT_HOLD'):
        import lot_holds
        if actor.get('id') is None:
            fail(403, 'NAMED_PERSON_REQUIRED', 'A shared sign-in cannot release a hold. Ask the owner to sign in under their own name.',
                 message_es='Un acceso compartido no puede liberar una retención. Pide al dueño que entre con su propio nombre.')
        if len(' '.join((body.note or '').split())) < 5:
            fail(422, 'RELEASE_NOTE_REQUIRED', 'Type why this batch may ship (at least 5 characters).')
        patch = {'release': lot_holds.release(cur, row, actor['id'], ' '.join(body.note.split()))}
    if body.receipt_number and resolution_ticket_id is None:
        resolution_ticket_id = _receipt_ticket(cur, body.receipt_number)['id']
    if not closes:
        # Partial coverage: the claim is recorded, the shortage stays open for the remainder.
        cur.execute('UPDATE exceptions SET detail = detail || %s::jsonb WHERE id=%s',
                    (json.dumps(patch, default=str), exception_id))
        api._record_actor_write(cur, request, 'exceptions', exception_id)
        return _record_resolution(api, cur, row, actor, body.resolution_kind, prepared=prepared)
    new_status = 'waived' if body.resolution_kind in WAIVE_KINDS else 'resolved'
    cur.execute('''UPDATE exceptions SET status=%s, resolved_at=clock_timestamp(), resolved_by_actor_id=%s,
                       resolution_kind=%s, resolution_note=%s, resolution_ticket_id=%s,
                       detail = detail || %s::jsonb WHERE id=%s''',
                (new_status, actor['id'], body.resolution_kind, note, resolution_ticket_id,
                 json.dumps(patch, default=str), exception_id))
    owner_press.record(cur, exception_id, body.resolution_kind, press, actor['id'])
    if row['kind'] == 'SHORTAGE':
        cur.execute('''UPDATE shortage_flags SET status='resolved', resolution_kind=%s, resolved_at=clock_timestamp(),
                           resolved_by_actor_id=%s, resolution_ticket_id=%s
                       WHERE exception_id=%s AND status IN ('open','escalated')''',
                    (body.resolution_kind, actor['id'], resolution_ticket_id, exception_id))
    api._record_actor_write(cur, request, 'exceptions', exception_id)
    return _record_resolution(api, cur, row, actor, body.resolution_kind, prepared=prepared)


def register_routes(app, api):
    import write_tickets

    def who(request):
        return write_tickets.identity(api, request)

    @app.get('/exceptions')
    def list_exceptions(request: Request, kind: Optional[str] = None,
                        status: Literal['open', 'escalated', 'resolved', 'waived', 'all'] = 'open',
                        overdue: Optional[bool] = None, owner_actor_id: Optional[int] = None,
                        product_id: Optional[int] = None, lot_id: Optional[int] = None,
                        resolution_kind: Optional[str] = Query(None, max_length=40),
                        limit: int = Query(200, ge=1, le=1000), _: bool = Depends(api.verify_api_key)):
        permissions.require('list_exceptions', who(request))
        kinds = [k.strip().upper() for k in kind.split(',')] if kind else None
        # 'open' is the queue: open AND escalated (escalated is still open, just overdue).
        statuses = {'open': ['open', 'escalated'], 'escalated': ['escalated'], 'resolved': ['resolved'],
                    'waived': ['waived'], 'all': None}[status]
        with api.get_transaction() as cur:
            cur.execute(_SELECT + '''
                WHERE (%s::text[] IS NULL OR e.kind = ANY(%s)) AND (%s::text[] IS NULL OR e.status = ANY(%s))
                  AND (%s::bool IS NULL OR (%s AND e.status IN ('open','escalated') AND e.due_at < clock_timestamp())
                       OR (NOT %s AND NOT (e.status IN ('open','escalated') AND e.due_at < clock_timestamp())))
                  AND (%s::int IS NULL OR e.owner_actor_id=%s) AND (%s::int IS NULL OR e.product_id=%s)
                  AND (%s::int IS NULL OR e.lot_id=%s) AND (%s::text IS NULL OR e.resolution_kind=%s)
                ORDER BY (e.status IN ('open','escalated')) DESC,
                  COALESCE(e.status IN ('open','escalated') AND e.due_at < clock_timestamp(), false) DESC,
                  CASE WHEN e.status IN ('open','escalated') AND e.due_at < clock_timestamp()
                       THEN e.due_at END ASC NULLS LAST,
                  (e.kind='UNIDENTIFIED_LOT' AND
                    (upper(COALESCE(l.entry_source_notes,'')) LIKE 'OPENING BALANCE %%'
                     OR upper(COALESCE(l.entry_source_notes,'')) LIKE 'STAGING OPENING STOCK %%')) ASC,
                  e.opened_at DESC, e.id DESC LIMIT %s''',
                (kinds, kinds, statuses, statuses, overdue, overdue, overdue, owner_actor_id, owner_actor_id,
                 product_id, product_id, lot_id, lot_id, resolution_kind, resolution_kind, limit))
            rows = cur.fetchall()
            unverified = unverified_close_enabled(cur)
            press_on = owner_press.active(cur)
            presses = owner_press.for_exceptions(cur, rows, on=press_on)
            return {'count': len(rows), 'status': status,
                    'exceptions': [_view(cur, r, who(request), unverified=unverified, presses=presses, press_on=press_on)
                                   for r in rows]}

    @app.get('/exceptions/{exception_id}')
    def get_exception(exception_id: int, request: Request, _: bool = Depends(api.verify_api_key)):
        permissions.require('list_exceptions', who(request))
        with api.get_transaction() as cur:
            row, actor = _one(cur, exception_id), who(request)
            item = _view(cur, row, actor, source_detail=True)
            return item

    @app.post('/exceptions/{exception_id}/resolve')
    def resolve_exception(exception_id: int, body: ResolveWithSources, request: Request, _: bool = Depends(api.verify_api_key)):
        actor = who(request)
        require_resolver(actor)
        with api.get_transaction() as cur:
            return resolve_in_transaction(api, cur, exception_id, body, request, actor)

    def _held(cur, exception_id):
        """Lock the TICKET first, then the exception — the order the photo-release commit
        already uses (write_tickets FOR UPDATE, then UPDATE exceptions) — so approve,
        reject and a concurrent commit on the same hold queue up instead of deadlocking.
        `ticket_id` never changes on an exception row, so the unlocked peek is safe."""
        cur.execute('SELECT kind, ticket_id FROM exceptions WHERE id=%s', (exception_id,))
        head = cur.fetchone()
        if not head:
            fail(404, 'EXCEPTION_NOT_FOUND', 'FL cannot find this review item. Refresh the list and check the item number.',
                 message_es='FL no encuentra este caso. Actualiza la lista y revisa el número.')
        if head['kind'] not in ('LARGE_CORRECTION','KOSHER_ATTESTATION'):
            fail(409, 'APPROVAL_NOT_APPLICABLE', f'{head["kind"]} is resolved, not approved.',
                 resolve=f'/exceptions/{exception_id}/resolve')
        ticket = None
        if head['ticket_id'] is not None:
            cur.execute('SELECT * FROM write_tickets WHERE id=%s FOR UPDATE', (head['ticket_id'],))
            ticket = cur.fetchone()
        if not ticket:
            fail(409, 'TICKET_NOT_FOUND', 'FL cannot find the held draft. Refresh the list and ask the owner to check the entry.',
                 message_es='FL no encuentra el borrador retenido. Actualiza la lista y pide al dueño que revise la entrada.')
        return _one(cur, exception_id, lock=True), ticket

    def _current_approver(cur, owner):
        """A2 at the decision: the approver's role and active flag as they are NOW, read
        FOR SHARE inside the transaction (the auth cache may still admit a key)."""
        if owner['id'] is not None and not permissions.name_only(owner):
            cur.execute('SELECT role, active FROM actors WHERE id=%s FOR SHARE', (owner['id'],))
            current = cur.fetchone()
            if not current or not current['active']:
                fail(403, 'ACTOR_INACTIVE', 'This account is inactive. Ask the owner to check access.',
                     message_es='Esta cuenta está inactiva. Pide al dueño que revise el acceso.')
            owner = {**owner, 'role': current['role']}
        permissions.require('approve_exception', owner)
        return owner

    def _stale(code, message):
        return api.JSONResponse(status_code=409, content={'detail': {
            'error_code': 'TICKET_STALE', 'message': 'The preparer can no longer post this; the hold stays open.',
            'blockers': [{'code': code, 'message': message}]}})

    def _current_preparer(cur, ticket):
        """The preparer as they are NOW (FOR SHARE): a named, active actor still allowed
        the ticket's action. Otherwise (preparer, row) is None and the 409 is returned
        — nothing posts and the hold stays the owner's to reject."""
        preparer_row = None
        if ticket['actor_id'] is not None:
            cur.execute('SELECT * FROM actors WHERE id=%s FOR SHARE', (ticket['actor_id'],))
            preparer_row = cur.fetchone()
        if not preparer_row:
            return None, _stale('PREPARER_UNKNOWN', 'The held ticket has no named preparer; reject it and prepare again with an actor key.')
        preparer = {'id': preparer_row['id'], 'name': preparer_row['name'], 'role': preparer_row['role'], 'key_kind': 'actor'}
        if ticket.get('identity_via') == 'selection':
            preparer.update(via='selection', trusted_browser_id=ticket.get('trusted_browser_id'))
            if ticket.get('trusted_browser_id') is None:
                preparer['name'] = ticket['operator_id']
        if not preparer_row['active'] and not permissions.name_only(preparer):
            return None, _stale('ACTOR_INACTIVE', 'The preparing actor is no longer active.')
        if permissions.name_only(preparer):
            # _as_preparer uses this row to post the held entry: preserve the
            # tapped-name snapshot, not a historical actor alias such as Blubber.
            preparer_row = {**preparer_row, 'name': preparer['name']}
        if not permissions.allowed(ticket['action'], permissions.role_of(preparer)):
            return None, _stale('ROLE_NOT_ALLOWED',
                                f'{preparer_row["name"]} ({preparer_row["role"]}) is no longer allowed to {permissions.label(ticket["action"])[0]}.')
        return (preparer, preparer_row), None

    class HoldAgainRequest(BaseModel):
        note: str = Field(..., max_length=2000)
        # Who is pressing (migration 113, owner_press.check_rehold).
        pressed_by: Optional[Literal['michael', 'assistant']] = None
        go_ahead_words: Optional[str] = Field(None, max_length=2000)
        _words = field_validator('go_ahead_words')(_trimmed)

    @app.get('/exceptions/{exception_id}/hold-again')
    def hold_again_preview(exception_id: int, request: Request, _: bool = Depends(api.verify_api_key)):
        """What putting this released batch back on hold would hold, and what already shipped. Changes nothing."""
        import lot_holds, resolution_receipts
        actor = who(request)
        permissions.require('rehold_lot', actor)
        with api.get_transaction() as cur:
            permissions.require('rehold_lot', resolution_receipts.current_actor(cur, actor))   # role and active as they are now
            plan = lot_holds.rehold_plan(api, cur, exception_id)
            if owner_press.active(cur):
                plan['press_choice_required'] = True
            return plan

    @app.post('/exceptions/{exception_id}/hold-again')
    def hold_again(exception_id: int, body: HoldAgainRequest, request: Request, _: bool = Depends(api.verify_api_key)):
        """Owner only (Michael, 2026-12-15): put a released batch back on hold with a required note.
        His name button is enough, as for his other owner-only buttons; the press choice is required."""
        import lot_holds, resolution_receipts
        actor = who(request)
        permissions.require('rehold_lot', actor)
        with api.get_transaction() as cur:
            actor = resolution_receipts.current_actor(cur, actor)   # role and active as they are now
            permissions.require('rehold_lot', actor)
            press = owner_press.check_rehold(cur, body)
            result = lot_holds.rehold(api, cur, exception_id, actor.get('id'), body.note)
            owner_press.record(cur, result['rehold_exception_id'], owner_press.HELD_AGAIN, press, actor.get('id'))
            api._record_actor_write(cur, request, 'exceptions', result['rehold_exception_id'])
            return result

    class ReleaseAllRequest(BaseModel):
        hold_ids: list[int] = Field(..., max_length=5000)   # exactly the holds the list showed
        note: str = Field(..., max_length=2000)
        # Who is pressing (migration 113, owner_press.check).
        pressed_by: Optional[Literal['michael', 'assistant']] = None
        go_ahead_words: Optional[str] = Field(None, max_length=2000)
        _words = field_validator('go_ahead_words')(_trimmed)

        class Config:
            extra = 'forbid'

    def _release_all_owner(cur, actor):
        import resolution_receipts
        actor = resolution_receipts.current_actor(cur, actor)   # role and active as they are now
        permissions.require('approve_exception', actor)
        return actor

    @app.get('/exceptions/{exception_id}/release-all')
    def release_all_preview(exception_id: int, request: Request, _: bool = Depends(api.verify_api_key)):
        """Every batch one press would release: the holds placed by the correction behind this item. Changes nothing."""
        import wrong_lot_holds
        actor = who(request)
        permissions.require('approve_exception', actor)
        with api.get_transaction() as cur:
            _release_all_owner(cur, actor)
            return dict(wrong_lot_holds.release_all_plan(cur, exception_id), press_choice_required=owner_press.active(cur))

    @app.post('/exceptions/{exception_id}/release-all')
    def release_all(exception_id: int, body: ReleaseAllRequest, request: Request, _: bool = Depends(api.verify_api_key)):
        """Owner only (Michael, 2026-12-16): release every hold one wrong-lot correction placed, with one note and one
        choice of who is pressing. Each batch is released and recorded as if released on its own; all or nothing."""
        import wrong_lot_holds
        actor = who(request)
        permissions.require('approve_exception', actor)
        if len(' '.join(body.note.split())) < 5:
            fail(422, 'RELEASE_NOTE_REQUIRED', 'Type why these batches may ship (at least 5 characters).',
                 message_es='Escribe por qué se pueden enviar estas tandas (al menos 5 caracteres).')
        one = ResolveWithSources(resolution_kind='released', note=body.note, pressed_by=body.pressed_by, go_ahead_words=body.go_ahead_words)
        with api.get_transaction() as cur:
            actor = _release_all_owner(cur, actor)
            return wrong_lot_holds.release_all(cur, exception_id, body.hold_ids, lambda item_id: resolve_in_transaction(
                api, cur, item_id, one, request, actor))

    @app.post('/exceptions/{exception_id}/approve')
    def approve_exception(exception_id: int, body: DecisionRequest, request: Request, _: bool = Depends(api.verify_api_key)):
        owner = who(request)
        permissions.require('approve_exception', owner)
        with api.get_transaction() as cur:
            row, ticket = _held(cur, exception_id)
            owner = _current_approver(cur, owner)
            if ticket['status'] == 'committed' and ticket['response']:
                # Approved already, or a photo released the hold first: same receipt, nothing posts twice.
                return {**ticket['response'], 'replayed': True}
            if row['status'] not in ('open', 'escalated'):
                fail(409, 'EXCEPTION_CLOSED', f'Exception #{exception_id} is already {row["status"]} ({row["resolution_kind"]}).',
                     status=row['status'], resolution_kind=row['resolution_kind'])
            if ticket['status'] != HELD:
                fail(409, 'TICKET_NOT_HELD', 'This draft is no longer waiting for approval. Refresh the list and check the decision.',
                     message_es='Este borrador ya no espera aprobación. Actualiza la lista y revisa la decisión.', ticket_status=ticket['status'])
            if ((row['detail'] or {}).get('payload_hash') != ticket['payload_hash']
                    or write_tickets.canonical_hash(ticket['payload']) != ticket['payload_hash']):
                fail(409, 'TICKET_PAYLOAD_MISMATCH', 'The held draft differs from the approval request. Reopen the item and review the current draft.',
                     message_es='El borrador retenido no coincide con la solicitud de aprobación. Abre el caso y revisa el borrador actual.')
            press = owner_press.check(cur, row['kind'], 'approved', body)
            current, stale = _current_preparer(cur, ticket)
            if stale:
                return stale
            preparer, preparer_row = current
            if row['kind']=='KOSHER_ATTESTATION':
                import kosher_tiers
                if not kosher_tiers.owner(cur, owner):
                    fail(403, 'KOSHER_ATTESTATION_REQUIRED', 'Only the owner can confirm this entry. Ask the owner to review it under their own name.',
                         message_es='Solo el dueño puede confirmar esta entrada. Pídele que la revise con su propio nombre.')
                cur.execute('SELECT clock_timestamp()>%s AS expired',(ticket['expires_at'],))
                if cur.fetchone()['expired']:
                    fail(409, 'TICKET_EXPIRED', 'The seven-day kosher hold expired; reject it and prepare again.')
            approval = {'kind':row['kind'], 'exception_id': exception_id, 'approved_by': {'id': owner['id'], 'name': owner['name'], 'role': owner['role']},
                        'note': body.note or None}
            if press:
                approval['press'] = press   # stored by execute_commit with the approval itself
            if permissions.name_only(owner):
                approval['approved_by'].update(via='selection', trusted_browser_id=None)
            result = write_tickets.execute_commit(
                api, cur, ticket, preparer, preparer_request(preparer_row, ticket),
                effective_payload=ticket['payload'] | ({'lot_confirmations':ticket['draft']['held_lot_confirmations']} if row['kind']=='KOSHER_ATTESTATION' else {}), acknowledged=list(ticket['acknowledged'] or []),
                attachment_ref=body.attachment_ref or (str(body.attachment_id) if body.attachment_id else None), approval=approval)
            if hasattr(result, 'status_code'):
                return result   # 409 TICKET_STALE: nothing posted, hold and exception untouched
            release_hold(cur, ticket['id'], resolution_kind='approved', actor_id=owner['id'], note=approval['note'],
                         response=result)
            api._record_actor_write(cur, request, 'exceptions', exception_id)
            return result

    @app.post('/exceptions/{exception_id}/reject')
    def reject_exception(exception_id: int, body: ResolveRequest, request: Request, _: bool = Depends(api.verify_api_key)):
        owner = who(request)
        permissions.require('approve_exception', owner)
        if body.resolution_kind != 'declined':
            fail(422, 'RESOLUTION_KIND_INVALID', 'This choice cannot reject a held correction. Use Reject and explain why.',
                 message_es='Esta opción no permite rechazar una corrección retenida. Elige Rechazar y explica el motivo.', allowed=['declined'])
        with api.get_transaction() as cur:
            row, ticket = _held(cur, exception_id)
            owner = _current_approver(cur, owner)
            if row['status'] == 'resolved' and row['resolution_kind'] == 'declined' and ticket['status'] == 'rejected':
                if row['resolution_receipt_number']:
                    cur.execute('SELECT response FROM write_tickets WHERE receipt_number=%s', (row['resolution_receipt_number'],))
                    return {**cur.fetchone()['response'], 'replayed': True}
                return {'rejected': True, 'replayed': True, 'exception_id': exception_id, 'ticket_id': ticket['id'],
                        'ticket_status': ticket['status']}
            if row['status'] not in ('open', 'escalated'):
                fail(409, 'ALREADY_APPROVED' if row['resolution_kind'] in ('approved', 'photo_attached') else 'EXCEPTION_CLOSED',
                     f'Exception #{exception_id} is already {row["status"]} ({row["resolution_kind"]}).',
                     status=row['status'], resolution_kind=row['resolution_kind'])
            if ticket['status'] != HELD:
                fail(409, 'TICKET_NOT_HELD', 'This draft is no longer waiting for approval. Refresh the list and check the decision.',
                     message_es='Este borrador ya no espera aprobación. Actualiza la lista y revisa la decisión.', ticket_status=ticket['status'])
            note = body.note
            cur.execute("""UPDATE exceptions SET status='resolved', resolved_at=clock_timestamp(), resolved_by_actor_id=%s,
                               resolution_kind='declined', resolution_note=%s WHERE id=%s""", (owner['id'], note, exception_id))
            cur.execute("UPDATE write_tickets SET status='rejected', reject_reason=%s WHERE id=%s",
                        (json.dumps([{'code': 'DECLINED_BY_OWNER', 'message': note, 'actor': owner['name']}]), ticket['id']))
            api._record_actor_write(cur, request, 'exceptions', exception_id)
            import resolution_receipts
            receipt = resolution_receipts.decision(api, cur, row, owner, 'declined')
            return resolution_receipts.finish(api, cur, receipt,
                {'rejected': True, 'replayed': False, 'exception_id': exception_id, 'ticket_id': ticket['id'],
                 'ticket_status': 'rejected', 'posted': False, 'declined_by': owner['name'], 'note': note,
                 'resolution_receipt_number': receipt['receipt_number']},
                {'exception_id': exception_id, 'transaction_ids': [], 'lot_ids': []})
