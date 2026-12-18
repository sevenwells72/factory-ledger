"""Kosher oats guard (owner decisions 2026-12-01, migration 101).

Which batches use which oats
  * From migration 126, a mark on either the product or the customer calls for
    Yoshon oats. Before 126 the extra_kosher tier and brand decide. Those batches may use ONLY extra-kosher lots of a
    kosher-controlled ingredient (products.kosher_controlled; only Oats, 11032).
  * Every other batch may use ANY oats (card 02.5, owner 2026-12-03: Yashan is a
    fact about a delivery, not a reserved stock). Its suggestions take regular
    lots first, oldest first, and extra-kosher lots only when regular runs out
    (owner 2026-12-08: each formula draws its own kind of oats first). Until then (#250) a regular batch was refused an
    extra-kosher lot (KOSHER_OATS_RESERVED / KOSHER_OATS_ONLY_KOSHER_IN_STOCK);
    those codes remain only to describe overrides already on record.
  * Oldest-first suggestions pick only among the allowed lots (`pick`). With no
    allowed stock FL blocks with a clear message; it never falls back silently.
  * A worker's own pick (lot override, bag on the Make screen, physical tag) of a
    lot the rule refuses is a blocker (`plan_blockers`); the posting cores check
    the lines actually written once more (`enforce_posted`), so no path skips it.
  * Packing a Sunshine or Setton product from a batch that does not use kosher
    oats is refused the same way (`pack_source_violation`).

Override
  Every refusal above carries `overridable: true`. Re-preparing with
  `kosher_override: {reason}` (typed, at least 5 characters, by a NAMED person,
  never a shared key) lets it through. The make/pack that posts with an override
  writes, in the posting transaction: one `kosher_overrides` row, a
  `kosher_override` lot event on the output lot (the batch is marked), one open
  KOSHER_OVERRIDE exception for Michael's review list, and one owner email
  (adjustment_alerts kind 'kosher_override', sent by the 096 outbox).

Lot upgrade
  `POST /lots/{lot_id}/kosher-upgrade` (Michael's own signed-in identity only):
  a regular lot of a controlled ingredient becomes extra_kosher once, attested,
  with a `kosher_upgrade` lot event. Never back; never batch or finished lots.

Hold instead of refuse (migration 105, card 02.5)
  With 105's marker, wrong oats in a kosher-oats batch (HOLD_RULES: a regular
  lot picked, or no extra-kosher stock) no longer block: the batch is saved and
  its output lot is held until Michael releases it (`lot_holds.py`). A regular
  batch taking extra-kosher oats, and the pack-source rule, still refuse.

Yashan season (migration 106, cards 02.5-06/-08)
  The rule above applies only in season (`yashan_season.in_season`). On and after
  the season's end date, until the next start, Sunshine/Setton batches may use
  regular oats too: no refusal, no hold; they still draw Yashan oats first.

Off until migration 101's marker exists: every function returns "no rule".
The caller owns the transaction.
"""
from typing import Optional, Literal

from fastapi import Depends, HTTPException, Request
from psycopg2.extras import Json
from pydantic import BaseModel, Field, StrictBool, field_validator

import kosher_tiers as a12
import permissions
import yashan_season

MARKER = '101_kosher_oats_guard'
BRANDS = ('Sunshine', 'Setton')
MIN_REASON = 5
EPSILON = 0.0001
REGULAR = 'regular'

# Refusal codes (all overridable).
REQUIRED = 'KOSHER_OATS_REQUIRED'                # kosher-oats batch, regular lot picked
RESERVED = 'KOSHER_OATS_RESERVED'                # retired (card 02.5): history only
NONE_IN_STOCK = 'KOSHER_OATS_NONE_IN_STOCK'      # kosher-oats batch, no extra-kosher stock
ONLY_KOSHER = 'KOSHER_OATS_ONLY_KOSHER_IN_STOCK' # retired (card 02.5): history only
PACK_SOURCE = 'KOSHER_PACK_SOURCE_REQUIRED'      # Sunshine/Setton product from a regular batch
RULES = (REQUIRED, RESERVED, NONE_IN_STOCK, ONLY_KOSHER, PACK_SOURCE)
# Card 02.5 (owner, 2026-12-03; migration 105): a kosher-oats batch made with oats
# that are not Yashan is saved and held, not refused. Off until 105 (lot_holds).
HOLD_RULES = (REQUIRED, NONE_IN_STOCK)


class KosherOverride(BaseModel):
    reason: str = Field(min_length=1, max_length=1000)

    @field_validator('reason')
    @classmethod
    def typed(cls, value):
        value = ' '.join(value.split())
        if len(value) < MIN_REASON:
            raise ValueError(f'type the reason for the override (at least {MIN_REASON} characters)')
        return value


def active(cur):
    cur.execute('SELECT 1 FROM migration_markers WHERE name=%s', (MARKER,))
    return cur.fetchone() is not None


def holds_on(cur):
    """True when a wrong-oats kosher batch is saved and held instead of refused (105)."""
    import lot_holds
    return active(cur) and lot_holds.active(cur)


def hold_violations(violations):
    return [v for v in violations if v['rule'] in HOLD_RULES]


def split(cur, violations):
    """(held, refused): the violations that put the batch on hold, and the rest."""
    if not violations or not holds_on(cur):
        return [], list(violations)
    return hold_violations(violations), [v for v in violations if v['rule'] not in HOLD_RULES]


def uses_kosher_oats(product):
    # Keep the existing protection for new products and later tier upgrades.
    return bool(product.get('needs_yoshon') or product.get('customer_needs_yoshon')
                or a12.tier(product) == a12.EXTRA or (product.get('brand') or '').strip() in BRANDS)


def _full(cur, product):
    """Some callers resolve products without brand/tier; read them when missing."""
    if product is None or 'needs_yoshon' in product or product.get('id') is None:
        return product
    cur.execute('''SELECT brand,kosher_tier,(to_jsonb(p)->>'needs_yoshon')::boolean AS needs_yoshon
                   FROM products p WHERE id=%s''', (product['id'],))
    row = cur.fetchone() or {}
    if row.get('needs_yoshon') is None and 'brand' in product and 'kosher_tier' in product:
        return product
    return dict(product, **row)


from contextvars import ContextVar

request_outputs = ContextVar('request_outputs', default=None)


def regular_output_ids(cur):
    cache = request_outputs.get()
    if cache is None:
        return _regular_outputs(cur)
    if 'lots' not in cache:
        cache['lots'] = _regular_outputs(cur)
    return cache['lots']


def explain_regular():
    _fail(409, 'YOSHON_REQUIRED',
          'This customer or product needs Yoshon in season. This lot was made with regular oats. Choose another lot.',
          'Este cliente o producto requiere avena Yoshon en temporada. Este lote se hizo con avena regular. Elige otro lote.')


def _regular_outputs(cur):
    """Positive evidence of regular oats in an in-season Make, including packed descendants.

    A stock Make may have no customer until Ship. Do not infer anything from a
    missing recipe or a finished lot's tier. Every received oats lot recorded as
    Regular counts, whatever its receiving date (Michael, 2026-12-18, issue 433);
    only Makes and Packs entered after 126 was applied are looked at. A released oats hold clears its own
    Make only. UNION stops at an already visited lot even for reworked stock.
    """
    cur.execute("SELECT applied_at FROM migration_markers WHERE name='126_yoshon_marks'")
    if not cur.fetchone() or not yashan_season.in_season(cur):
        return []
    import wrong_lot
    import wrong_lot_holds
    corrections = """
            UNION ALL
            SELECT c.entry_transaction_id, u.lot_id, u.quantity_lb, c.created_at
              FROM wrong_lot_corrections c
              JOIN ledger_current_transactions ct ON ct.id IN (c.transaction_id, c.second_transaction_id)
                   AND ct.effective_status='posted'
              JOIN ledger_current_transaction_lines u ON u.transaction_id=ct.id
             WHERE c.entry_transaction_id IS NOT NULL
    """ if wrong_lot.active(cur) else ""
    # Include both sides of a linked correction. A full correction replaces the
    # wrong input, a partial one leaves both lots in the recorded batch.
    cur.execute(f"""WITH RECURSIVE lines AS MATERIALIZED (
            SELECT eff.id, {wrong_lot_holds._DAY} AS made_on, i.lot_id, i.quantity_lb, raw.created_at
              FROM ledger_current_transactions eff JOIN transactions raw ON raw.id=eff.id
              JOIN ledger_current_transaction_lines i ON i.transaction_id=eff.id
             WHERE raw.created_at >= (SELECT applied_at FROM migration_markers WHERE name='126_yoshon_marks')
               AND eff.effective_status='posted' AND eff.type IN ('make','pack') AND i.lot_id IS NOT NULL
        ), inputs AS (
            SELECT id, lot_id, quantity_lb, created_at FROM lines WHERE quantity_lb<0
            {corrections}
        ), movements AS (
            SELECT o.id, o.made_on, i.lot_id AS input, o.lot_id AS output, max(i.created_at) AS evidence_at
              FROM lines o JOIN inputs i ON i.id=o.id
             WHERE o.quantity_lb>0
             GROUP BY o.id, o.made_on, i.lot_id, o.lot_id HAVING SUM(i.quantity_lb)<0
        ), regular(lot_id) AS (
            SELECT m.output FROM movements m
              JOIN lots l ON l.id=m.input
              JOIN products p ON p.id=l.product_id AND p.kosher_controlled
             WHERE l.kosher_tier='regular'
               AND l.entry_source='received'
               AND EXISTS (SELECT 1 FROM yashan_seasons s WHERE s.replaced_at IS NULL
                           AND s.starts_on<=m.made_on AND (s.ends_on IS NULL OR m.made_on<s.ends_on))
               AND NOT EXISTS (SELECT 1 FROM lot_holds h WHERE h.lot_id=m.output
                               AND h.reason_code IN ('KOSHER_OATS_NOT_YASHAN','OWNER_REHOLD','WRONG_LOT_CORRECTION') AND h.released_at >= m.evidence_at)
            UNION
            SELECT m.output FROM movements m JOIN regular r ON r.lot_id=m.input
        ) SELECT lot_id FROM regular""")
    return [r['lot_id'] for r in cur.fetchall()]


def override_of(value):
    """The validated override dict from a payload value, or None."""
    if not value:
        return None
    if isinstance(value, KosherOverride):
        return value.model_dump()
    return KosherOverride(**value).model_dump()


def _fail(status, code, en, es, **extra):
    raise HTTPException(status, {'error_code': code, 'message': en, 'message_es': es, **extra})


def require_named(actor_id, override):
    if override and actor_id is None:
        _fail(403, 'KOSHER_OVERRIDE_NAMED_PERSON_REQUIRED',
              'A kosher override must be entered by a named person, not a shared key. Nothing was recorded.',
              'Una excepción kosher la debe registrar una persona con nombre, no una clave compartida. No se registró nada.')


def _product(cur, product_id):
    cur.execute('SELECT id,name,type,brand,kosher_tier,kosher_controlled FROM products WHERE id=%s', (product_id,))
    return cur.fetchone()


def _controlled(cur, ids):
    ids = sorted({int(i) for i in ids if i is not None})
    if not ids:
        return {}
    cur.execute('SELECT id,name FROM products WHERE id=ANY(%s) AND kosher_controlled', (ids,))
    return {r['id']: r['name'] for r in cur.fetchall()}


def is_controlled(cur, product_id):
    """True for an ingredient the rule watches (Oats)."""
    return bool(_controlled(cur, [product_id]))


def required_tier(cur, batch, ingredient_id):
    """'extra_kosher' for a controlled ingredient of a kosher-oats batch, else None
    (no rule: a regular batch may use any oats, card 02.5; and out of Yashan season,
    migration 106, any batch may)."""
    if not active(cur) or not _controlled(cur, [ingredient_id]):
        return None
    return a12.EXTRA if uses_kosher_oats(_full(cur, batch)) and yashan_season.in_season(cur) else None


def preferred_tier(cur, batch, ingredient_id):
    """The oats kind this batch draws first: 'extra_kosher' for a kosher-oats batch,
    'regular' for any other batch; None when the ingredient is not controlled."""
    if not active(cur) or not _controlled(cur, [ingredient_id]):
        return None
    product = _full(cur, batch)
    if product.get('customer_needs_yoshon') and not yashan_season.in_season(cur):
        product = dict(product, customer_needs_yoshon=False)
    return a12.EXTRA if uses_kosher_oats(product) else REGULAR


def _label(batch):
    return batch.get('name') or 'this batch'


def _stock(row, key):
    value = row.get(key)
    if value is None:
        value = row.get('available', row.get('on_hand_lb', row.get('available_lb', 0)))
    return float(value or 0)


def _tiers(cur, rows, id_key):
    missing = [r[id_key] for r in rows if 'kosher_tier' not in r]
    if missing:
        cur.execute('SELECT id,kosher_tier FROM lots WHERE id=ANY(%s)', (missing,))
        tiers = {r['id']: r['kosher_tier'] for r in cur.fetchall()}
        rows = [dict(r, kosher_tier=tiers.get(r[id_key], REGULAR)) if 'kosher_tier' not in r else r for r in rows]
    return rows


def pick(cur, batch, ingredient_id, rows, *, override=None, id_key='id', stock_key=None, raise_on_empty=True,
         ingredient_name=None):
    """The candidate lots (oldest first, as given) a suggestion may use.

    Kosher-oats batch: extra-kosher lots only; none in stock -> NONE_IN_STOCK, or
    with an override (or with 105's hold) those lots then the regular ones.
    Regular batch: every lot, regular lots first (oldest first), then extra-kosher.
    `raise_on_empty=False` (previews) never raises.
    """
    required = required_tier(cur, batch, ingredient_id)
    if required is None:
        preferred = preferred_tier(cur, batch, ingredient_id)
        if preferred is None:
            return rows
        rows = _tiers(cur, list(rows), id_key)
        return sorted(rows, key=lambda r: (r.get('kosher_tier') or REGULAR) != preferred)   # stable: oldest first within each
    rows = _tiers(cur, list(rows), id_key)
    allowed = [r for r in rows if (r.get('kosher_tier') or REGULAR) == required]
    others = [r for r in rows if (r.get('kosher_tier') or REGULAR) != required]
    has = lambda group: any(_stock(r, stock_key) > EPSILON for r in group)
    if has(allowed):
        return allowed
    if override:
        return allowed + others
    if holds_on(cur):
        return allowed + others   # 105: no Yashan oats in stock -> use the rest; the batch is held
    if not raise_on_empty:
        return allowed
    name = ingredient_name or (_product(cur, ingredient_id) or {}).get('name') or 'Oats'
    _fail(409, NONE_IN_STOCK,
          f'{_label(batch)} must use Yoshon {name}, and none is in stock. Nothing was recorded. '
          f'Receive Yoshon {name} first, or use Override with a reason.',
          f'{_label(batch)} debe usar {name} Yoshon y no hay en inventario. No se registró nada. '
          f'Primero recibe {name} Yoshon, o usa Excepción con un motivo.',
          overridable=True, rules=[NONE_IN_STOCK], ingredient_product_id=ingredient_id,
          violations=[{'rule': NONE_IN_STOCK, 'ingredient_product_id': ingredient_id, 'ingredient_name': name}])


def lot_allowed(cur, batch, ingredient_id, lot_tier):
    required = required_tier(cur, batch, ingredient_id)
    return required is None or (lot_tier or REGULAR) == required


def lot_holds_batch(cur, batch, ingredient_id, lot_tier):
    """True when using this lot saves the batch ON HOLD (105) rather than needing Override."""
    required = required_tier(cur, batch, ingredient_id)
    return required == a12.EXTRA and (lot_tier or REGULAR) != required and holds_on(cur)


def plan_violations(cur, batch, items, *, on=None):
    """Plan lines whose lot tier the rule refuses: [{rule, lot_id, lot_code, ...}].
    `on`: the batch's plant date for the season check (default: the entry date, else today)."""
    if not active(cur) or not items or not uses_kosher_oats(_full(cur, batch)) or not yashan_season.in_season(cur, on):
        return []          # card 02.5: a regular batch may use any oats; out of season (106) every batch may
    names = _controlled(cur, [i['product_id'] for i in items])
    lines = [i for i in items if i['product_id'] in names and i.get('lot_id')]
    if not lines:
        return []
    cur.execute('SELECT id,lot_code,kosher_tier FROM lots WHERE id=ANY(%s)', (sorted({i['lot_id'] for i in lines}),))
    lots = {r['id']: r for r in cur.fetchall()}
    required = a12.EXTRA
    found = []
    for item in lines:
        lot = lots.get(item['lot_id'])
        tier = (lot or {}).get('kosher_tier') or REGULAR
        if tier == required:
            continue
        found.append({'rule': REQUIRED,
                      'ingredient_product_id': item['product_id'], 'ingredient_name': names[item['product_id']],
                      'lot_id': item['lot_id'], 'lot_code': (lot or {}).get('lot_code'), 'lot_tier': tier,
                      'required_tier': required, 'quantity_lb': round(abs(float(item.get('quantity_lb') or 0)), 4)})
    return found


def pack_source_violation(cur, source, target):
    if not active(cur):
        return None
    source, target = _full(cur, source), _full(cur, target)
    # Keep the original pack-source restriction outside the oats season.
    marked = (target.get('brand') or '').strip() in BRANDS
    if target.get('needs_yoshon') is not None and yashan_season.in_season(cur):
        marked = uses_kosher_oats(target)
    if not marked or uses_kosher_oats(source):
        return None
    return {'rule': PACK_SOURCE, 'source_product_id': source['id'], 'source_name': source['name'],
            'target_product_id': target['id'], 'target_name': target['name'], 'target_brand': target.get('brand')}


def describe(violation, lang='en'):
    rule = violation['rule']
    if rule == PACK_SOURCE:
        if not violation.get('target_brand'):
            return (f"{violation['target_name']} requiere una tanda con avena Yoshon." if lang == 'es' else
                    f"{violation['target_name']} requires a batch made with Yoshon oats.")
        if lang == 'es':
            return (f"{violation['target_name']} es de {violation['target_brand']} y debe empacarse de una tanda con avena "
                    f"Yoshon; {violation['source_name']} usa avena regular.")
        return (f"{violation['target_name']} is a {violation['target_brand']} product and must be packed from a batch made "
                f"with Yoshon oats; {violation['source_name']} uses regular oats.")
    name, code = violation.get('ingredient_name') or 'Oats', violation.get('lot_code')
    if rule == REQUIRED:
        return (f'{name} lot {code} es regular; esta tanda debe usar {name} Yoshon.' if lang == 'es' else
                f'{name} lot {code} is regular; this batch must use Yoshon {name}.')
    if rule == RESERVED:
        return (f'{name} lote {code} es Yoshon, reservado para Sunshine y Setton.' if lang == 'es' else
                f'{name} lot {code} is Yoshon, reserved for Sunshine and Setton.')
    return rule


def refusal(violations, batch):
    rules = sorted({v['rule'] for v in violations}, key=RULES.index)
    en = ' '.join(describe(v) for v in violations)
    es = ' '.join(describe(v, 'es') for v in violations)
    return HTTPException(409, {
        'error_code': rules[0], 'overridable': True, 'rules': rules, 'violations': violations,
        'message': f'{en} Nothing was recorded. Choose an allowed lot, or use Override with a reason.',
        'message_es': f'{es} No se registró nada. Elige un lote permitido, o usa Excepción con un motivo.'})


def blockers(violations, batch, override, *, lock):
    """Draft blockers for these violations; under the commit lock a refusal is raised."""
    if not violations or override:
        return []
    exc = refusal(violations, batch)
    if lock:
        raise exc
    return [{**exc.detail, 'code': exc.detail['error_code']}]


def draft_notice(violations, override):
    if not violations or not override:
        return None
    return {'reason': override['reason'], 'rules': sorted({v['rule'] for v in violations}, key=RULES.index),
            'violations': violations,
            'message': 'Kosher override: ' + ' '.join(describe(v) for v in violations) + f' Reason: {override["reason"]}. '
                       'Michael is emailed and the batch is marked "kosher override".',
            'message_es': 'Excepción kosher: ' + ' '.join(describe(v, 'es') for v in violations) +
                          f' Motivo: {override["reason"]}. Se avisa a Michael por correo y la tanda queda marcada "excepción kosher".'}


def posted_violations(cur, product, transaction_id, *, exclude_product_ids=()):
    """Violations among the input lines this transaction actually wrote."""
    if not active(cur):
        return []
    cur.execute('''SELECT product_id,lot_id,-quantity_lb AS quantity_lb FROM transaction_lines
                   WHERE transaction_id=%s AND quantity_lb<0 AND lot_id IS NOT NULL
                     AND NOT (product_id=ANY(%s))''',
                (transaction_id, list(exclude_product_ids) or [0]))
    lines = [dict(r) for r in cur.fetchall()]
    cur.execute('SELECT business_date FROM transactions WHERE id=%s', (transaction_id,))
    made = cur.fetchone()
    # PR 264 review: the season is judged on the day the batch was made (its business date).
    return plan_violations(cur, product, lines, on=made['business_date'] if made else None)


def enforce_posted(api, cur, *, action, product, transaction_id, output_lot_id, override, request, ticket_id=None,
                   receipt_number=None, exclude_product_ids=(), extra=()):
    """Final check inside the posting transaction. Refuses (rolls back the post)
    without an override; with one, records it everywhere it must be seen."""
    violations = list(extra) + posted_violations(cur, product, transaction_id, exclude_product_ids=exclude_product_ids)
    violations = split(cur, violations)[1]   # 105: wrong oats are held (lot_holds.after_post), not refused
    if not violations:
        return None
    if not override:
        raise refusal(violations, product)
    actor_id = api._entered_by_actor_id(request)
    require_named(actor_id, override)
    return record(api, cur, action=action, product=product, transaction_id=transaction_id, output_lot_id=output_lot_id,
                  violations=violations, override=override, actor_id=actor_id, operator_id=api._operator_id(request),
                  ticket_id=ticket_id, receipt_number=receipt_number)


def record(api, cur, *, action, product, transaction_id, output_lot_id, violations, override, actor_id, operator_id,
           ticket_id, receipt_number):
    rules = sorted({v['rule'] for v in violations}, key=RULES.index)
    pounds = round(sum(float(v.get('quantity_lb') or 0) for v in violations), 4)
    cur.execute('SELECT occurred_at,created_at FROM transactions WHERE id=%s', (transaction_id,))
    txn = cur.fetchone()
    cur.execute('''INSERT INTO kosher_overrides(transaction_id,action,product_id,output_lot_id,rules,violations,
                       overridden_lb,reason,actor_id,operator_id,ticket_id,receipt_number)
                   VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s) RETURNING id''',
                (transaction_id, action, product['id'], output_lot_id, rules, Json(violations), pounds,
                 override['reason'], actor_id, operator_id, ticket_id, receipt_number))
    override_id = cur.fetchone()['id']
    evidence = {'kosher_override': True, 'override_id': override_id, 'rules': rules, 'reason': override['reason'],
                'violations': violations, 'actor_id': actor_id, 'action': action}
    if output_lot_id is not None:
        cur.execute('''INSERT INTO lot_events(lot_id,event,old,new,happened_at,entered_by_actor_id,ticket_id,transaction_id)
                       VALUES (%s,'kosher_override',%s,%s,%s,%s,%s,%s)''',
                    (output_lot_id, Json({}), Json(evidence), txn['occurred_at'], actor_id, ticket_id, transaction_id))
    cur.execute('''INSERT INTO exceptions(kind,status,severity,product_id,lot_id,transaction_id,receipt_number,
                       ticket_id,detail,owner_actor_id,opened_at)
                   VALUES ('KOSHER_OVERRIDE','open','warn',%s,%s,%s,%s,%s,%s,%s,%s)
                   ON CONFLICT (transaction_id) WHERE kind='KOSHER_OVERRIDE' DO NOTHING RETURNING id''',
                (product['id'], output_lot_id, transaction_id, receipt_number, ticket_id,
                 Json(dict(evidence, product_name=product['name'], overridden_lb=pounds)),
                 permissions.owner_actor_id(cur), txn['created_at']))
    exception = cur.fetchone()
    import adjustment_alerts
    emailed = adjustment_alerts.queue_kosher_override(api, cur, transaction_id, action, pounds)
    return {'override_id': override_id, 'rules': rules, 'reason': override['reason'], 'violations': violations,
            'overridden_lb': pounds, 'exception_id': exception['id'] if exception else None,
            'owner_email': 'queued' if emailed else 'manual_check', 'marked': output_lot_id is not None}


# ---------------------------------------------------------------------------
# Receiving (migration 103): Oats need an explicit Regular / Yoshon choice.
# ---------------------------------------------------------------------------
RECEIVE_MARKER = '103_yoshon_receiving'
OATS_KINDS = ('regular', 'yoshon')
KIND_REQUIRED = 'RECEIVE_OATS_KIND_REQUIRED'


def yoshon_receiving(cur):
    cur.execute('SELECT 1 FROM migration_markers WHERE name=%s', (RECEIVE_MARKER,))
    return cur.fetchone() is not None


def automatic_yoshon(cur, product_id, occurred_at=None):
    if not yashan_season.active(cur) or not is_controlled(cur, product_id):
        return False
    day = yashan_season.plant_date(occurred_at) if occurred_at else yashan_season.today(cur)
    return not yashan_season.in_season(cur, day)


def receive_choice(cur, product, choice, occurred_at=None):
    """(tier, chosen) for a receipt of `product`. `tier` is the product's own, or
    for a kosher-controlled ingredient the receiver's explicit choice (no default);
    `chosen` is True when that choice decided the tier (Regular or Yoshon), so the
    caller checks an existing lot against it in BOTH directions.
    Before migration 103 the choice is ignored (fail safe: as 101)."""
    if not yoshon_receiving(cur):
        return a12.tier(product), False
    if not _controlled(cur, [product['id']]):
        if choice:
            _fail(422, 'RECEIVE_OATS_KIND_NOT_APPLICABLE',
                  f'{product["name"]} has no Regular/Yoshon choice; leave it out. Nothing was recorded.',
                  f'{product["name"]} no tiene la opción Regular/Yoshon; déjala vacía. No se registró nada.')
        return a12.tier(product), False
    if automatic_yoshon(cur, product['id'], occurred_at):
        return a12.EXTRA, True
    if choice not in OATS_KINDS:
        _fail(409, KIND_REQUIRED,
              f'Choose Regular or Yoshon for this {product["name"]} delivery (check the BOL: Semican 10KGFLOA50 '
              '"Kosher" is Yoshon, 10GFLOA50 is Regular). Nothing was recorded. '
              'If no Regular or Yoshon buttons show, reload this page and enter the delivery again.',
              f'Elige Regular o Yoshon para esta entrega de {product["name"]} (revisa el BOL: Semican 10KGFLOA50 '
              '"Kosher" es Yoshon, 10GFLOA50 es Regular). No se registró nada. '
              'Si no ves los botones Regular o Yoshon, recarga esta página y vuelve a ingresar la entrega.',
              choices=[{'value': 'regular', 'label': 'Regular', 'label_es': 'Regular'},
                       {'value': 'yoshon', 'label': a12.YOSHON, 'label_es': a12.YOSHON}])
    return (a12.EXTRA if choice == 'yoshon' else REGULAR), True


def found_notice(cur, product):
    """Found inventory of Oats after migration 103 (owner, 2026-12-09): always Regular,
    said on the draft. Found stock has no bill of lading to prove Yoshon; Michael
    upgrades a lot to Yoshon himself (the owner upgrade, with his reason)."""
    if not yoshon_receiving(cur) or not _controlled(cur, [product['id']]):
        return None
    return {'code': 'FOUND_OATS_REGULAR',
            'message': f'Found {product["name"]} is recorded as Regular. Only Michael can change a lot to Yoshon, '
                       'with the owner upgrade.',
            'message_es': f'{product["name"]} encontrada se registra como Regular. Solo Michael puede cambiar un lote '
                          'a Yoshon, con la aprobación del dueño.'}


def receive_lot_matches(cur, lot_id, tier, product):
    """Receiving onto an existing lot code: the lot must already be that tier."""
    cur.execute('SELECT lot_code,kosher_tier FROM lots WHERE id=%s', (lot_id,))
    lot = cur.fetchone()
    have = (lot or {}).get('kosher_tier') or REGULAR
    if have != tier:
        lot_is, delivery_is = a12.label(have, True), a12.label(tier, True)
        _fail(409, 'LOT_KOSHER_TIER_MISMATCH',
              f'{product["name"]} lot {lot["lot_code"]} is {lot_is}; this delivery is {delivery_is}. Use a new lot code. Nothing was recorded.',
              f'El lote {lot["lot_code"]} de {product["name"]} es {lot_is}; esta entrega es {delivery_is}. Usa un código de lote nuevo. No se registró nada.')


# ---------------------------------------------------------------------------
# Lot upgrade: regular -> extra_kosher, once, Michael only.
# ---------------------------------------------------------------------------
class UpgradeRequest(KosherOverride):
    """The owner's typed reason for upgrading the lot."""


def upgrade(api, cur, lot_id, reason, identity):
    if not active(cur):
        _fail(503, 'KOSHER_UPGRADE_UNAVAILABLE', 'Kosher lot upgrades are not switched on yet. Nothing changed.',
              'La aprobación kosher de lotes todavía no está activada. No se cambió nada.')
    attestation = a12.attest(cur, identity)
    cur.execute('''SELECT l.id,l.lot_code,l.kosher_tier,l.status,l.kosher_attested_by_actor_id,p.id AS product_id,
                          p.name AS product_name,p.type,p.kosher_controlled
                   FROM lots l JOIN products p ON p.id=l.product_id WHERE l.id=%s FOR UPDATE OF l''', (lot_id,))
    lot = cur.fetchone()
    if not lot:
        _fail(404, 'LOT_NOT_FOUND', 'Lot not found. Nothing changed.', 'Lote no encontrado. No se cambió nada.')
    label = f'{lot["product_name"]} lot {lot["lot_code"]}'
    if lot['type'] != 'ingredient' or not lot['kosher_controlled']:
        _fail(409, 'KOSHER_UPGRADE_NOT_ALLOWED', f'{label} is not a kosher-controlled ingredient; only those lots can be upgraded. Nothing changed.',
              f'{label} no es un ingrediente con control kosher; solo esos lotes se pueden aprobar. No se cambió nada.')
    if lot['status'] == 'merged':
        _fail(409, 'LOT_MERGED', f'{label} was merged. Nothing changed.', f'{label} fue fusionado. No se cambió nada.')
    if lot['kosher_tier'] == a12.EXTRA:
        _fail(409, 'KOSHER_ALREADY_EXTRA', f'{label} is already Yoshon. Nothing changed.',
              f'{label} ya es Yoshon. No se cambió nada.')
    cur.execute('''UPDATE lots SET kosher_tier=%s,kosher_attested_by_actor_id=%s,kosher_attested_at=%s
                   WHERE id=%s RETURNING kosher_tier,kosher_attested_by_actor_id,kosher_attested_at''',
                (a12.EXTRA, attestation['actor_id'], attestation['attested_at'], lot_id))
    after = dict(cur.fetchone())
    cur.execute('''INSERT INTO lot_events(lot_id,event,old,new,happened_at,entered_by_actor_id)
                   VALUES (%s,'kosher_upgrade',%s,%s,%s,%s) RETURNING id''',
                (lot_id, Json({'kosher_tier': REGULAR}),
                 Json({'kosher_tier': a12.EXTRA, 'reason': reason, 'attested_by_actor_id': attestation['actor_id']}),
                 attestation['attested_at'], attestation['actor_id']))
    event_id = cur.fetchone()['id']
    return {'success': True, 'lot_id': lot_id, 'lot_code': lot['lot_code'], 'product_id': lot['product_id'],
            'product_name': lot['product_name'], 'kosher_tier': after['kosher_tier'], 'kosher_label': a12.YOSHON,
            'kosher_attested_by_actor_id': after['kosher_attested_by_actor_id'],
            'kosher_attested_at': after['kosher_attested_at'], 'lot_event_id': event_id, 'reason': reason,
            'on_hand_lb': api.lot_on_hand(cur, lot_id),
            'message': f'{label} is now Yoshon (attested by {attestation["actor_name"]}).',
            'message_es': f'{label} ahora es Yoshon (aprobado por {attestation["actor_name"]}).'}


class MarkChange(BaseModel):
    needs_yoshon: StrictBool
    previous: StrictBool

    class Config:
        extra = 'forbid'


MarkKind = Literal['product', 'customer']


def mark_editor(cur, identity):
    owner = a12.owner(cur, identity)
    if not owner or not owner.get('id'):
        return False
    cur.execute("SELECT to_regclass('public.person_choices') AS installed")
    if cur.fetchone()['installed']:
        cur.execute("SELECT actor_id FROM person_choices WHERE display_name='Michael'")
        ids = [row['actor_id'] for row in cur.fetchall()]
        if ids:
            return ids == [owner['id']]
    return owner['name'] == 'Michael'


def can_edit_marks(cur, identity):
    if not mark_editor(cur, identity):
        return False
    cur.execute("SELECT 1 FROM migration_markers WHERE name='126_yoshon_marks'")
    return bool(cur.fetchone())


def yoshon_mark(cur, identity, kind, record_id, change=None):
    if not can_edit_marks(cur, identity):
        _fail(403, 'YOSHON_EDITOR_REQUIRED', 'Only Michael can change Yoshon marks.',
              'Solo Michael puede cambiar las marcas Yoshon.')
    table = {'product': 'products', 'customer': 'customers'}[kind]
    fields = ',brand,kosher_tier' if kind == 'product' else ''
    cur.execute(f'SELECT id,name,needs_yoshon{fields} FROM {table} WHERE id=%s' +
                (' FOR UPDATE' if change else ''), (record_id,))
    row = cur.fetchone()
    if not row:
        _fail(404, 'YOSHON_RECORD_MISSING', 'Select the record again.', 'Selecciona el registro de nuevo.')
    if change:
        if change.previous != row['needs_yoshon']:
            _fail(409, 'YOSHON_MARK_CHANGED', 'The mark changed. Select the record again.',
                  'La marca cambió. Selecciona el registro de nuevo.')
        if change.needs_yoshon != change.previous:
            cur.execute(f'UPDATE {table} SET needs_yoshon=%s WHERE id=%s', (change.needs_yoshon, record_id))
            cur.execute('''INSERT INTO yoshon_mark_changes(kind,record_id,needs_yoshon,actor_id)
                           VALUES (%s,%s,%s,%s)''', (kind, record_id, change.needs_yoshon, identity['id']))
            row['needs_yoshon'] = change.needs_yoshon
    return dict(id=record_id, name=row['name'], needs_yoshon=row['needs_yoshon'],
                protected_by_rule=kind == 'product' and uses_kosher_oats(dict(row, needs_yoshon=False)))


def register_routes(app, api):
    @app.get('/kosher/yoshon-marks')
    def marks_available(request: Request, _: bool = Depends(api.verify_api_key)):
        with api.get_transaction() as cur:
            return {'available': can_edit_marks(cur, api._actor_identity(request))}

    @app.get('/kosher/yoshon-marks/{kind}/{record_id}')
    def read_mark(kind: MarkKind, record_id: int, request: Request, _: bool = Depends(api.verify_api_key)):
        with api.get_transaction() as cur:
            return yoshon_mark(cur, api._actor_identity(request), kind, record_id)

    @app.post('/kosher/yoshon-marks/{kind}/{record_id}')
    def change_mark(kind: MarkKind, record_id: int, req: MarkChange, request: Request,
                    _: bool = Depends(api.verify_api_key)):
        with api.get_transaction() as cur:
            return yoshon_mark(cur, api._actor_identity(request), kind, record_id, req)

    @app.post('/lots/{lot_id}/kosher-upgrade')
    def kosher_upgrade(lot_id: int, req: UpgradeRequest, request: Request, _: bool = Depends(api.verify_api_key)):
        with api.get_transaction() as cur:
            return upgrade(api, cur, lot_id, req.reason, api._actor_identity(request))
