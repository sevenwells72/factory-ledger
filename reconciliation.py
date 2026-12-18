"""Daily inventory reconciliation (migration 094; docs/verification/daily-reconciliation-scoping.md).

A nightly books-integrity check. It snapshots every lot's posted balance, then
checks the business day (America/New_York):

  * make vs recipe      each make's ingredient pounds against batch_formulas x batches
  * balance roll-forward previous snapshot + what was entered = tonight's balance, per lot
  * pack provenance     packed more than was made / packed with no make, per batch lot
  * always listed       lots below zero; adjustments with reason "unknown" or no named
                        person; voids and late entries (information only)

It proves nothing moved a balance except entries it saw. It cannot see the
shelf: physical loss, miscounts and unrecorded use need a count.

READ-ONLY toward the ledger. The only statements that write are the three
INSERTs in `save_run`, and they target the three tables of migration 094
(inventory_snapshots, reconciliation_runs, reconciliation_flags), all
append-only. Nothing here posts, voids, adjusts, updates or deletes; a test
(tests/test_daily_reconciliation.py) pins that.

Shape: `load_window` reads the ledger into plain JSON-able data, `analyse` is a
pure function of that data (so a saved export replays without a database),
`render_email` turns the result into the owner email, `run_job` is the nightly
sequence. Feature-module rule: never imports main; routes reach it via `api`.
"""
import html as html_lib
import os
from collections import defaultdict
from datetime import date, datetime, time, timedelta
from zoneinfo import ZoneInfo

import httpx
from fastapi import Depends, HTTPException, Request
from psycopg2.extras import Json, execute_values

import permissions

PLANT_TIMEZONE = ZoneInfo('America/New_York')   # = main.PLANT_TIMEZONE
MARKER = '094_daily_reconciliation'
TOLERANCE_FLOOR_LB = 5.0
TOLERANCE_PCT = 0.02
COCONUT_YIELD_PCT = 0.02
# The coconut bulk batches whose small over-pack is expected yield: Batch Coconut
# Sweetened Fancy / Flake / Medium and Toasted Sweetened Flake. An explicit list,
# not a name match: products.product_category is empty for every product
# (checked in the 2026-11-09 production export), and a rename must not change
# the rule. A NEW coconut bulk batch product must be added here.
COCONUT_YIELD_PRODUCT_IDS = frozenset({125, 126, 127, 128})
# Coconut batch yield rule (migration 110, batch_yield.REASON): a pack's settled
# yield difference counts with what was made, never as stock "added by hand".
BATCH_YIELD_REASON = 'yield_difference'
# The record checks (trace, receive, ship, exact add-up) allow no difference:
# quantities are stored to 0.0001 lb. FLOAT_SLACK only absorbs float rounding.
EXACT_LB = 0.0001
# Supplier lot codes that mean "nothing was entered" (as lot_confirmation.unidentified treats them).
BLANK_SUPPLIER_CODES = ('', 'N/A', 'NA', 'UNKNOWN')
FLOAT_SLACK = 1e-9
_TICK = timedelta(microseconds=1)               # the resolution of a Postgres timestamp
EPS = 0.00005                                   # quantities are numeric(14,4)
# One run at a time. TRANSACTION-level advisory locks only: each is held by one
# transaction and released at its COMMIT or ROLLBACK, so it also holds through the
# Supabase transaction pooler (port 6543), where a session-level lock would not.
#
# RUN_LOCK_NAME is taken by the command (scripts/daily_reconciliation.py) on a
# separate GUARD connection BEFORE the job's own connection is even opened, and
# kept until after the job has committed. The job runs REPEATABLE READ, so its
# view of the saved runs is frozen at its first statement; taking the lock inside
# the job transaction would freeze that view first and could miss a run that
# committed just before the lock came free (a second email for the same day).
# JOB_LOCK_NAME is a second line of defence inside run_job itself.
RUN_LOCK_NAME = 'factory_ledger.daily_reconciliation'
JOB_LOCK_NAME = 'factory_ledger.daily_reconciliation.job'


def try_run_lock(cur):
    """Take the one-run-at-a-time lock in the caller's transaction. False = another run holds it."""
    cur.execute('SELECT pg_try_advisory_xact_lock(hashtext(%s)) AS held', (RUN_LOCK_NAME,))
    row = cur.fetchone()
    return bool(row['held'] if isinstance(row, dict) else row[0])


RESEND_URL = 'https://api.resend.com/emails'
# Resend's shared test sender delivers only to the Resend account's own address.
# Set RECONCILIATION_EMAIL_FROM once sevenwellsgranola.com is verified there.
DEFAULT_EMAIL_FROM = 'Factory Ledger <onboarding@resend.dev>'

ALARM, REVIEW, YIELD, INFO = 'alarm', 'review', 'yield', 'info'
ROUTES = frozenset({
    ('GET', '/verification/reconciliation/runs'),
    ('GET', '/verification/reconciliation/runs/{run_id}'),
    ('GET', '/verification/reconciliation/preview'),
})


# ---------------------------------------------------------------------------
# Reading the ledger. Everything below this banner only SELECTs.
# ---------------------------------------------------------------------------

def _rows(cur, sql, params=None):
    cur.execute(sql, params or {})
    names = [column[0] for column in cur.description]
    return [dict(row) if isinstance(row, dict) else dict(zip(names, row)) for row in cur.fetchall()]


# A transaction's status as it stood at a moment: the latest correction entered
# by then, on top of the row's own status (rows are append-only since 039, so
# the row itself never changes). Same rule as view ledger_current_transactions,
# with a time limit.
_STATUS_AT = """COALESCE((SELECT CASE c.event_type WHEN 'void' THEN 'voided' WHEN 'restore' THEN 'posted'
                                 ELSE COALESCE(c.replacement_values->>'status', t.status, 'posted') END
                          FROM ledger_corrections c
                          WHERE c.target_table = 'transactions' AND c.target_id = t.id
                            AND c.created_at <= %({at})s
                          ORDER BY c.created_at DESC, c.id DESC LIMIT 1), t.status, 'posted')"""

# Posted lines as they stood at %(at)s (line amendments entered by then applied).
_LINES_AT = """
    SELECT tl.id AS line_id, t.id AS transaction_id, t.type,
           COALESCE((lc.replacement_values->>'product_id')::integer, tl.product_id) AS product_id,
           COALESCE((lc.replacement_values->>'lot_id')::integer, tl.lot_id) AS lot_id,
           COALESCE((lc.replacement_values->>'quantity_lb')::numeric, tl.quantity_lb) AS quantity_lb
    FROM transactions t
    JOIN transaction_lines tl ON tl.transaction_id = t.id
    LEFT JOIN LATERAL (SELECT c.replacement_values FROM ledger_corrections c
                       WHERE c.target_table = 'transaction_lines' AND c.target_id = tl.id
                         AND c.created_at <= %(at)s
                       ORDER BY c.created_at DESC, c.id DESC LIMIT 1) lc ON true
    WHERE t.created_at <= %(at)s AND """ + _STATUS_AT.format(at='at') + """ = 'posted'
      AND (%(tx_ids)s::integer[] IS NULL OR t.id = ANY(%(tx_ids)s::integer[]))
"""


def _iso(value):
    return value.isoformat() if isinstance(value, (datetime, date)) else value


def _lines_at(cur, at, tx_ids=None):
    rows = _rows(cur, _LINES_AT + ' ORDER BY tl.id', {'at': at, 'tx_ids': tx_ids})
    for row in rows:
        row['quantity_lb'] = float(row['quantity_lb'])
    return rows


def balances_at(cur, at):
    """Posted balance per lot as it stood at a moment, rebuilt from entry and
    correction times. At 'now' this equals view v_lot_quantities."""
    rows = _rows(cur, 'SELECT x.lot_id, SUM(x.quantity_lb) AS quantity_lb FROM (' + _LINES_AT
                 + ') x GROUP BY x.lot_id HAVING SUM(x.quantity_lb) <> 0 ORDER BY x.lot_id',
                 {'at': at, 'tx_ids': None})
    return [[row['lot_id'], float(row['quantity_lb'])] for row in rows]


def current_balances(cur):
    """Tonight's posted, void-aware balance per lot, straight from the view."""
    rows = _rows(cur, 'SELECT lot_id, quantity_on_hand FROM v_lot_quantities '
                      'WHERE quantity_on_hand <> 0 ORDER BY lot_id')
    return [[row['lot_id'], float(row['quantity_on_hand'])] for row in rows]


def migration_applied(cur):
    cur.execute('SELECT 1 FROM migration_markers WHERE name = %s', (MARKER,))
    return cur.fetchone() is not None


def _negative_since(history_rows, negative_lots):
    """[[lot_id, iso]]: when each lot below zero last went below zero, by entry time.

    Walks the lot's posted lines (as they stood at the window end) in entry order,
    one transaction at a time. Lines voided since are not counted at all, so this
    is the moment the CURRENT books first show the lot below zero for good.
    """
    steps = defaultdict(float)
    for row in history_rows:
        if row['lot_id'] in negative_lots:
            steps[(row['lot_id'], row['created_at'], row['transaction_id'])] += float(row['quantity_lb'])
    balance, since = defaultdict(float), {}
    for (lot, created_at, _), quantity in sorted(steps.items(), key=lambda item: item[0]):
        was = balance[lot]
        balance[lot] += quantity
        if balance[lot] < -EPS and was >= -EPS:
            since[lot] = created_at
        elif balance[lot] >= -EPS:
            since.pop(lot, None)
    return [[lot, _iso(since[lot])] for lot in sorted(since)]


def _load_integrity(cur, transactions, after, at):
    """The side records of the window's posted make, pack, receive and ship entries.

    consumption: ingredient_lot_consumption rows (positive = pounds taken).
    trace:       trace_event_lots input/output rows of the make/pack trace event
                 (signed like transaction_lines: input < 0, output > 0).
    shipped:     shipment_lines pounds per (ship entry, product) (positive).
    supplier:    supplier lot facts of every lot a receive put stock into.
    no_lot_choice: receives whose committed write ticket records an explicit
                 "No supplier lot number found" (payload no_supplier_lot = true).
    prior:       per (receive, lot): posted lines (as they stand at `at`) of OTHER
                 entries on that lot entered before the receive.
    """
    live = {t['id']: t for t in transactions if t['in_window'] and t['posted_after']}
    transform = sorted(i for i, t in live.items() if t['type'] in ('make', 'pack'))
    ships = sorted(i for i, t in live.items() if t['type'] == 'ship')
    receives = sorted(i for i, t in live.items() if t['type'] == 'receive')
    consumption = _rows(cur, """
        SELECT transaction_id, ingredient_product_id AS product_id, ingredient_lot_id AS lot_id, quantity_lb
        FROM ingredient_lot_consumption WHERE transaction_id = ANY(%(ids)s::integer[]) ORDER BY id""",
                        {'ids': transform})
    trace = _rows(cur, """
        SELECT e.transaction_id, l.lot_id, l.role, l.quantity_lb
        FROM trace_events e JOIN trace_event_lots l ON l.trace_event_id = e.id
        WHERE e.transaction_id = ANY(%(ids)s::integer[]) AND e.event_type IN ('make', 'pack')
          AND l.role IN ('input', 'output')
        ORDER BY l.id""", {'ids': transform})
    shipped = _rows(cur, """
        SELECT transaction_id, product_id, SUM(quantity_lb) AS quantity_lb
        FROM shipment_lines WHERE transaction_id = ANY(%(ids)s::integer[])
        GROUP BY transaction_id, product_id ORDER BY transaction_id, product_id""", {'ids': ships})
    receive_lots = sorted({line['lot_id'] for line in after if line['transaction_id'] in live
                           and live[line['transaction_id']]['type'] == 'receive'})
    supplier = _rows(cur, """
        SELECT l.id AS lot_id, l.lot_code, l.supplier_lot_code, l.identity_status,
               EXISTS (SELECT 1 FROM lot_supplier_codes s WHERE s.lot_id = l.id
                         AND upper(btrim(COALESCE(s.supplier_lot_code, ''))) NOT IN %(blank)s) AS has_supplier_codes
        FROM lots l WHERE l.id = ANY(%(ids)s::integer[]) ORDER BY l.id""",
                     {'ids': receive_lots, 'blank': BLANK_SUPPLIER_CODES})
    # Receipts whose committed write ticket says staff chose "No supplier lot number found".
    no_lot_choice = _rows(cur, """
        SELECT DISTINCT (r.id)::integer AS transaction_id
        FROM write_tickets w CROSS JOIN LATERAL jsonb_array_elements_text(
                 COALESCE(w.result_ref->'transaction_ids', '[]'::jsonb)) AS r(id)
        WHERE w.action = 'receive' AND w.status = 'committed'
          AND w.payload->>'no_supplier_lot' = 'true'
          AND (r.id)::integer = ANY(%(ids)s::integer[]) ORDER BY 1""", {'ids': receives}) if receives else []
    lot_lines = _rows(cur, """
        SELECT x.lot_id, x.transaction_id, t.created_at
        FROM (""" + _LINES_AT + """) x JOIN transactions t ON t.id = x.transaction_id
        WHERE x.lot_id = ANY(%(lots)s::integer[]) ORDER BY t.created_at, t.id""",
                      {'at': at, 'tx_ids': None, 'lots': receive_lots}) if receive_lots else []
    prior = []
    for receive in receives:
        mine = live[receive]
        for lot in sorted({line['lot_id'] for line in after if line['transaction_id'] == receive}):
            earlier = [row for row in lot_lines if row['lot_id'] == lot and row['transaction_id'] != receive
                       and (row['created_at'], row['transaction_id']) < (mine['created_at'], receive)]
            if earlier:
                prior.append({'transaction_id': receive, 'lot_id': lot, 'lines': len(earlier),
                              'first_transaction_id': earlier[0]['transaction_id']})
    return {'consumption': consumption, 'trace': trace, 'shipped': shipped, 'supplier': supplier, 'prior': prior,
            'no_lot_choice': no_lot_choice}


def _unfinished_batches(cur, at):
    """Coconut batch yield rule (110): batch lots made after the rule went live that still
    hold stock more than batch_yield.UNFINISHED_BUSINESS_DAYS business days after their
    make. A lot finished and then restocked (a voided pack, a later make) shows too."""
    import batch_yield
    import exceptions_enforcement
    if not batch_yield.live(cur):
        return []
    rows = _rows(cur, """
        SELECT l.id AS lot_id, l.lot_code, p.id AS product_id, p.name AS product_name,
               sum(x.quantity_lb) AS balance_lb,
               sum(x.quantity_lb) FILTER (WHERE x.type = 'make' AND x.quantity_lb > 0) AS booked_lb,
               min(t.created_at) FILTER (WHERE x.type = 'make' AND x.quantity_lb > 0) AS made_at
        FROM (""" + _LINES_AT + """) x
        JOIN transactions t ON t.id = x.transaction_id
        JOIN lots l ON l.id = x.lot_id JOIN products p ON p.id = l.product_id
        WHERE p.batch_yield_factor IS NOT NULL
          -- Only batches made under the rule: older lots were never asked to be finished.
          AND EXISTS (SELECT 1 FROM migration_markers m WHERE m.name = %(marker)s)
          AND l.id IN (SELECT tl.lot_id FROM transaction_lines tl JOIN transactions mk ON mk.id = tl.transaction_id
                        WHERE mk.type = 'make' AND tl.quantity_lb > 0
                          AND mk.created_at >= (SELECT applied_at FROM migration_markers WHERE name = %(marker)s))
        GROUP BY l.id, l.lot_code, p.id, p.name
        HAVING sum(x.quantity_lb) > %(eps)s
           AND sum(x.quantity_lb) FILTER (WHERE x.type = 'make' AND x.quantity_lb > 0) > 0
        ORDER BY l.id""", {'at': at, 'tx_ids': None, 'lots': None, 'eps': EPS, 'marker': batch_yield.MARKER})
    return [dict(row, due_at=exceptions_enforcement.business_deadline(row['made_at'], batch_yield.UNFINISHED_BUSINESS_DAYS))
            for row in rows if exceptions_enforcement.business_deadline(
                row['made_at'], batch_yield.UNFINISHED_BUSINESS_DAYS) < at]


def load_window(cur, start, end, *, opening_run_id=None, reconstruct=False):
    """Read everything `analyse` needs for entries made in the window.

    Nightly (reconstruct=False): (start, end], where start is the moment the
    previous snapshot was taken, so consecutive nights meet with no gap and no
    overlap. Replay of a calendar day (reconstruct=True): [start, end), midnight
    to the next midnight, so an entry made at exactly midnight belongs to the day
    that is starting, and the opening and ending balances are the balances just
    before each midnight.

    The window is by ENTRY time (transactions.created_at) and correction time
    (ledger_corrections.created_at), not by business date, so nothing entered
    late or voided later can fall between two nights.

    opening_run_id: the earlier run whose stored snapshot is the opening balance
    (the nightly path). reconstruct=True rebuilds opening and ending balances
    from timestamps instead (replaying a past day; no snapshot needed).
    """
    # Every query below is written for (lo, hi]. Timestamps are whole microseconds,
    # so moving both bounds back by one microsecond turns that into [start, end).
    lo, hi = (start - _TICK, end - _TICK) if reconstruct else (start, end)
    window = {'start': lo, 'end': hi}
    corrections = _rows(cur, """
        SELECT c.target_table, c.event_type, c.reason, c.operator_id, c.created_at, a.name AS actor_name,
               CASE WHEN c.target_table = 'transactions' THEN c.target_id::integer
                    ELSE (SELECT tl.transaction_id FROM transaction_lines tl WHERE tl.id = c.target_id) END
                   AS transaction_id
        FROM ledger_corrections c LEFT JOIN actors a ON a.id = c.entered_by_actor_id
        WHERE c.created_at > %(start)s AND c.created_at <= %(end)s
        ORDER BY c.created_at, c.id""", window)
    created = _rows(cur, 'SELECT id FROM transactions WHERE created_at > %(start)s AND created_at <= %(end)s', window)
    tx_ids = sorted({row['id'] for row in created}
                    | {row['transaction_id'] for row in corrections if row['transaction_id'] is not None})
    transactions = _rows(cur, """
        SELECT t.id, t.type, t.created_at, t.business_date, t.operator_id, t.entered_by_actor_id AS actor_id,
               a.name AS actor_name, t.reason_code, t.receipt_number, left(t.notes, 200) AS notes,
               (t.created_at AT TIME ZONE 'America/New_York')::date AS entered_plant_date,
               t.created_at > %(start)s AS in_window,
               -- A make booked at its weighed output: its pans (ticket batches) give the recipe
               -- check, since output / batch size no longer equals the pans.
               (SELECT (w.payload->>'batches')::float FROM write_tickets w
                 WHERE w.id = t.ticket_id AND w.action = 'make'
                   AND (w.payload ? 'weighed_output_lb' OR w.payload->'specification' ? 'batch_output_lb'))
                   AS weighed_batches,
               (SELECT w.payload#>'{specification,daily_pack,partial_lots}' FROM write_tickets w
                 WHERE w.id=t.ticket_id AND w.action='pack'
                   AND EXISTS (SELECT 1 FROM migration_markers WHERE name='181_packing_day')) AS partial_lots,
               """ + _STATUS_AT.format(at='end') + """ = 'posted' AS posted_after
        FROM transactions t LEFT JOIN actors a ON a.id = t.entered_by_actor_id
        WHERE t.id = ANY(%(ids)s::integer[]) ORDER BY t.id""", {**window, 'ids': tx_ids})
    before = _lines_at(cur, lo, tx_ids)
    after = _lines_at(cur, hi, tx_ids)
    by_id = {t['id']: t for t in transactions}
    # Entered and voided inside the window: no balance effect, shown for information.
    voided_lines = _rows(cur, 'SELECT transaction_id, product_id, lot_id, quantity_lb FROM transaction_lines '
                              'WHERE transaction_id = ANY(%(ids)s::integer[]) ORDER BY id',
                         {'ids': [t['id'] for t in transactions if t['in_window'] and not t['posted_after']]})

    make_ids = [t['id'] for t in transactions if t['type'] == 'make' and t['in_window'] and t['posted_after']]
    output_products = sorted({line['product_id'] for line in after
                              if line['transaction_id'] in make_ids and line['quantity_lb'] > 0})
    recipes = _rows(cur, """
        SELECT product_id, ingredient_product_id, quantity_lb,
               COALESCE(exclude_from_inventory, false) AS exclude_from_inventory
        FROM batch_formulas WHERE product_id = ANY(%(ids)s::integer[])
        ORDER BY product_id, ingredient_product_id, id""", {'ids': output_products})
    substitutions = _rows(cur, """
        SELECT transaction_id, ingredient_product_id, substitute_product_id, reason_code
        FROM transaction_substitutions WHERE transaction_id = ANY(%(ids)s::integer[])
        ORDER BY transaction_id, ingredient_product_id""", {'ids': make_ids})

    if reconstruct:
        opening, ending = balances_at(cur, lo), balances_at(cur, hi)
    else:
        ending = current_balances(cur)
        opening = None
        if opening_run_id is not None:
            opening = [[row['lot_id'], float(row['quantity_lb'])] for row in _rows(
                cur, 'SELECT lot_id, quantity_lb FROM inventory_snapshots WHERE job_run_id = %(run)s ORDER BY lot_id',
                {'run': opening_run_id})]

    # Whole-life history of every lot a pack drew from in the window, and of every
    # lot below zero tonight (to tell a normal coconut over-pack from a real gap, and
    # to say since when the lot has been below zero).
    pack_lots = sorted({line['lot_id'] for line in after if line['quantity_lb'] < 0
                        and by_id[line['transaction_id']]['type'] == 'pack'
                        and by_id[line['transaction_id']]['in_window']})
    negative_lots = {lot for lot, quantity in ending if quantity < -EPS}
    history_lots = sorted(set(pack_lots) | negative_lots)
    history_rows = _rows(cur, """
        SELECT x.lot_id, x.transaction_id, x.type, x.quantity_lb, t.reason_code, t.operator_id,
               a.name AS actor_name, t.created_at
        FROM (""" + _LINES_AT + """) x
        JOIN transactions t ON t.id = x.transaction_id
        LEFT JOIN actors a ON a.id = t.entered_by_actor_id
        WHERE x.lot_id = ANY(%(lots)s::integer[]) ORDER BY x.transaction_id, x.line_id""",
                         {'at': hi, 'tx_ids': None, 'lots': history_lots}) if history_lots else []
    histories = {lot: {'lot_id': lot, 'made_lb': 0.0, 'packed_lb': 0.0, 'used_in_makes_lb': 0.0,
                       'other_in_lb': 0.0, 'other_out_lb': 0.0, 'yield_lb': 0.0, 'adjustments': []}
                 for lot in history_lots}
    for row in history_rows:
        history, quantity = histories[row['lot_id']], float(row['quantity_lb'])
        if row['type'] == 'adjust' and row['reason_code'] == BATCH_YIELD_REASON:
            # Coconut batch yield rule (110): the batch's settled yield, part of what was made.
            history['yield_lb'] += quantity
        elif row['type'] == 'make':
            history['made_lb' if quantity > 0 else 'used_in_makes_lb'] += abs(quantity)
        elif row['type'] == 'pack' and quantity < 0:
            history['packed_lb'] += -quantity
        else:
            history['other_in_lb' if quantity > 0 else 'other_out_lb'] += abs(quantity)
            if row['type'] == 'adjust':
                history['adjustments'].append({
                    'transaction_id': row['transaction_id'], 'quantity_lb': quantity,
                    'reason_code': row['reason_code'], 'actor_name': row['actor_name'],
                    'operator_id': row['operator_id'], 'created_at': _iso(row['created_at'])})
    negative_since = _negative_since(history_rows, negative_lots)
    integrity = _load_integrity(cur, transactions, after, hi)

    lot_ids = sorted({line['lot_id'] for line in before + after + voided_lines} | {lot for lot, _ in ending}
                     | {lot for lot, _ in (opening or [])}
                     | {row['lot_id'] for row in integrity['consumption'] + integrity['trace'] if row['lot_id']})
    lots = _rows(cur, 'SELECT id, lot_code, product_id FROM lots WHERE id = ANY(%(ids)s::integer[]) ORDER BY id',
                 {'ids': lot_ids})
    product_ids = sorted({lot['product_id'] for lot in lots} | {line['product_id'] for line in before + after}
                         | {r['ingredient_product_id'] for r in recipes} | set(output_products)
                         | {row['product_id'] for row in integrity['shipped'] + integrity['consumption']
                            if row['product_id'] is not None}
                         | {s[key] for s in substitutions
                            for key in ('ingredient_product_id', 'substitute_product_id') if s[key] is not None})
    products = _rows(cur, """SELECT id, name, type, default_batch_lb, COALESCE(yield_multiplier, 1.0) AS yield_multiplier
                             FROM products WHERE id = ANY(%(ids)s::integer[]) ORDER BY id""", {'ids': product_ids})

    import stock_by_hand
    rules_at = stock_by_hand.live_at(cur)
    purchased_ids, move_ids = [], []
    if rules_at:
        import lot_confirmation
        purchased_ids = [p['id'] for p in products if lot_confirmation.supplier_lot_identity_applies(cur, p['id'])]
        move_ids = [r['transaction_id'] for r in _rows(cur, 'SELECT transaction_id FROM paired_lot_moves WHERE transaction_id=ANY(%(ids)s::int[])', {'ids':tx_ids})]
    unfinished = _unfinished_batches(cur, hi)

    def plain(rows):
        return [{key: (float(value) if key.endswith('_lb') and value is not None else _iso(value))
                 for key, value in row.items()} for row in rows]

    plant_day = start.astimezone(PLANT_TIMEZONE).date() if reconstruct else \
        end.astimezone(PLANT_TIMEZONE).date() - timedelta(days=1)
    return {
        'plant_date': plant_day.isoformat(), 'window_start': _iso(start), 'window_end': _iso(end),
        'mode': 'replay' if reconstruct else 'nightly', 'opening_run_id': opening_run_id,
        'purchased_ingredient_ids': purchased_ids, 'paired_move_ids': move_ids,
        'transactions': plain(transactions), 'lines_before': before, 'lines_after': after,
        'voided_lines': plain(voided_lines),
        'corrections': plain(corrections), 'recipes': plain(recipes), 'substitutions': plain(substitutions),
        'lot_histories': [histories[lot] for lot in history_lots],
        'negative_since': negative_since,
        'integrity': {key: plain(rows) for key, rows in integrity.items()},
        'opening': opening, 'ending': ending, 'lots': lots, 'unfinished_batches': plain(unfinished),
        'products': [dict(p, default_batch_lb=float(p['default_batch_lb']) if p['default_batch_lb'] is not None else None,
                          yield_multiplier=float(p['yield_multiplier'])) for p in products],
    }


# ---------------------------------------------------------------------------
# The checks. Pure functions of the loaded data: no database, no clock.
# ---------------------------------------------------------------------------

def tolerance(movement_lb):
    """The one tolerance rule: the greater of 5 lb or 2% of the pounds that moved."""
    return max(TOLERANCE_FLOOR_LB, TOLERANCE_PCT * abs(movement_lb))


def expected_usage(output_lb, batch_lb, recipe, actual, substitutions=()):
    """Recipe pounds a make should have used, per ingredient product.

    Batch count is not stored: it is output / batch size. Water and any other
    `exclude_from_inventory` line is skipped. A recorded substitution is
    correct by definition: whatever the original ingredient fell short by moves
    to the substitute (or to nothing, when "not used" was recorded).
    Returns (batches, {ingredient_product_id: expected_lb}).
    """
    batches = output_lb / batch_lb
    expected = defaultdict(float)
    for row in recipe:
        if not row['exclude_from_inventory']:
            expected[row['ingredient_product_id']] += row['quantity_lb'] * batches
    for sub in substitutions:
        original, substitute = sub['ingredient_product_id'], sub['substitute_product_id']
        shortfall = max(expected.get(original, 0.0) - actual.get(original, 0.0), 0.0)
        expected[original] = expected.get(original, 0.0) - shortfall
        if substitute is not None:
            expected[substitute] += shortfall
    return batches, dict(expected)


def lb(value, signed=False):
    text = f'{value:+,.1f}' if signed else f'{value:,.1f}'
    return (text[:-2] if text.endswith('.0') else text).replace('-', '−') + ' lb'


def lb_exact(value, signed=False):
    """Pounds to the stored precision (up to 4 decimals), for differences smaller than 0.1 lb."""
    text = f'{value:+,.4f}' if signed else f'{value:,.4f}'
    return text.rstrip('0').rstrip('.').replace('-', '−') + ' lb'


def _when(iso, with_date=True):
    moment = datetime.fromisoformat(iso).astimezone(PLANT_TIMEZONE)
    clock = f'{moment.hour % 12 or 12}:{moment:%M} {"AM" if moment.hour < 12 else "PM"}'
    return f'{moment:%b} {moment.day} {clock}' if with_date else clock


NO_NAME = 'with no name on it'
_TYPE_WORDS = {'adjust': 'hand stock change', 'receive': 'receiving entry', 'make': 'make entry',
               'pack': 'packing entry', 'ship': 'shipping entry'}


def _who(actor_name, operator_id=None):
    """The person's name, or None when the entry carries none (made with the shared login)."""
    if actor_name:
        return actor_name
    if operator_id and operator_id != 'legacy-shared-key':
        return operator_id
    return None


def _by(actor_name, operator_id=None):
    name = _who(actor_name, operator_id)
    return f'by {name}' if name else NO_NAME


def _day(iso_date):
    day = date.fromisoformat(iso_date[:10]) if isinstance(iso_date, str) else iso_date
    return f'{day:%b} {day.day}'


def _batches(count):
    return f'{count:g} batch{"" if count == 1 else "es"}'


def _plural(count, word, many=None):
    return f'{count} {word if count == 1 else (many or word + "s")}'


def analyse(data):
    """Run every check over one window of loaded ledger data.

    Every flag carries plain-language parts in `detail`: `headline` (what happened
    and what to do), `facts` (the numbers), `ask` (who to ask, when someone should
    be asked), `refs` (transaction numbers), `summary` (a short to-do for the
    email's first sentence), and `new_today`. `message` joins them into one line
    (what the routes and a later carried-over email show).
    """
    products = {p['id']: p for p in data['products']}
    lots = {lot['id']: lot for lot in data['lots']}
    transactions = {t['id']: t for t in data['transactions']}
    histories = {h['lot_id']: h for h in data['lot_histories']}
    negative_since = {lot: since for lot, since in data.get('negative_since') or []}
    plant_day = date.fromisoformat(data['plant_date'])
    window_start = datetime.fromisoformat(data['window_start'])
    before, after = defaultdict(list), defaultdict(list)
    for line in data['lines_before']:
        before[line['transaction_id']].append(line)
    for line in data['lines_after']:
        after[line['transaction_id']].append(line)
    flags, makes = [], []

    def product_name(product_id):
        return products[product_id]['name'] if product_id in products else f'product {product_id}'

    def lot_parts(lot_id):
        lot = lots.get(lot_id)
        return (product_name(lot['product_id']), lot['lot_code']) if lot else ('Unknown product', str(lot_id))

    def lot_label(lot_id):
        product, code = lot_parts(lot_id)
        return f'{product}, lot {code}'

    def flag(kind, severity, headline, *, facts=(), ask=None, refs=(), summary=None, new_today=True,
             product_id=None, lot_id=None, transaction_id=None, expected=None, actual=None, tolerance_lb=None,
             **detail):
        if lot_id is not None and product_id is None and lot_id in lots:
            product_id = lots[lot_id]['product_id']
        message = ' '.join([headline] + [fact.rstrip('.') + '.' for fact in facts] + ([ask] if ask else []))
        if refs:
            message += ' (' + ', '.join(refs) + ')'
        flags.append({
            'kind': kind, 'severity': severity, 'product_id': product_id, 'lot_id': lot_id,
            'transaction_id': transaction_id, 'new': new_today,
            'expected_lb': None if expected is None else round(expected, 4),
            'actual_lb': None if actual is None else round(actual, 4),
            'difference_lb': None if expected is None or actual is None else round(actual - expected, 4),
            'tolerance_lb': None if tolerance_lb is None else round(tolerance_lb, 4),
            'detail': {'message': message, 'headline': headline, 'facts': list(facts), 'ask': ask,
                       'refs': list(refs), 'summary': summary, 'new_today': new_today, **detail}})

    # --- make vs recipe ----------------------------------------------------
    expected_ratio = {}        # (make id, ingredient product) -> expected / actual
    for tx in data['transactions']:
        if tx['type'] != 'make' or not tx['in_window'] or not tx['posted_after']:
            continue
        lines = after[tx['id']]
        output = defaultdict(float)
        actual = defaultdict(float)
        for line in lines:
            if line['quantity_lb'] > 0:
                output[line['product_id']] += line['quantity_lb']
            else:
                actual[line['product_id']] += -line['quantity_lb']
        out_product = max(output, key=output.get) if output else None
        recipe = [r for r in data['recipes'] if r['product_id'] == out_product]
        batch_lb = None
        if out_product in products and products[out_product]['default_batch_lb']:
            batch_lb = products[out_product]['default_batch_lb'] * products[out_product]['yield_multiplier']
        pname = product_name(out_product) if out_product else 'a product'
        maker = _who(tx['actor_name'], tx['operator_id'])
        ask_with = f'with {maker}' if maker else 'with whoever made it (the entry has no name on it)'
        ref = [f'TX{tx["id"]}']
        record = {'transaction_id': tx['id'], 'product_id': out_product,
                  'product': product_name(out_product) if out_product else None,
                  'output_lb': round(sum(output.values()), 4), 'batch_lb': batch_lb, 'batches': None,
                  'ingredients': [], 'substitutions': [], 'checked': False, 'why_not': None, 'made_by': maker}
        makes.append(record)
        why_not = ('it records nothing made' if not out_product
                   else 'there is no recipe on file for it' if not recipe
                   else 'there is no batch size on file for it' if not batch_lb else None)
        if why_not:
            record['why_not'] = why_not
            flag('MAKE_NO_RECIPE', ALARM,
                 f'A make of {pname} could not be checked against its recipe, because {why_not}. '
                 'Please add the missing details so it can be checked.',
                 refs=ref, summary=f'add the missing recipe details for {pname}',
                 product_id=out_product, transaction_id=tx['id'])
            continue
        subs = [s for s in data['substitutions'] if s['transaction_id'] == tx['id']]
        # Weighed output: the recipe check uses the pans entered, not output / batch size.
        recipe_output = (tx['weighed_batches'] * batch_lb if tx.get('weighed_batches')
                         else output[out_product])
        batches, expected = expected_usage(recipe_output, batch_lb, recipe, actual, subs)
        skipped = {r['ingredient_product_id'] for r in recipe if r['exclude_from_inventory']}
        record.update(batches=round(batches, 4), checked=True, substitutions=[
            {'ingredient': product_name(s['ingredient_product_id']),
             'substitute': product_name(s['substitute_product_id']) if s['substitute_product_id'] else None,
             'reason_code': s['reason_code']} for s in subs])
        for ingredient in sorted(set(expected) | set(actual)):
            if ingredient in skipped and ingredient not in expected:
                continue
            want, used = expected.get(ingredient, 0.0), actual.get(ingredient, 0.0)
            allowed = tolerance(want)
            unlisted = want <= EPS and used > EPS
            matches = not unlisted and abs(used - want) <= allowed + EPS
            record['ingredients'].append({'product_id': ingredient, 'product': product_name(ingredient),
                                          'expected_lb': round(want, 4), 'actual_lb': round(used, 4),
                                          'matches': matches, 'exact': abs(used - want) <= 0.05})
            if used > EPS:
                expected_ratio[(tx['id'], ingredient)] = want / used
            common = dict(product_id=ingredient, transaction_id=tx['id'], expected=want, actual=used,
                          tolerance_lb=allowed, batches=round(batches, 4), make_product=pname, made_by=maker,
                          refs=ref)
            name = product_name(ingredient)
            if unlisted:
                flag('MAKE_UNLISTED_INGREDIENT', ALARM,
                     f'A make of {pname} used {name}, which is not in the recipe. Please check {ask_with} '
                     'whether this was a swap that should be recorded.',
                     facts=[_batches(batches), f'{name} used: {lb(used)}', 'In the recipe: none'],
                     summary=f'check the {name} used in the {pname} make {ask_with}', **common)
            elif matches:
                continue
            elif used <= EPS:
                flag('MAKE_INGREDIENT_MISSING', ALARM,
                     f'A make of {pname} used no {name}, and no swap was recorded. Please check {ask_with} '
                     'whether it was left out or just not entered.',
                     facts=[_batches(batches), f'Recipe: {lb(want)}', 'Used: none'],
                     summary=f'check the missing {name} in the {pname} make {ask_with}', **common)
            else:
                flag('MAKE_OFF_RECIPE', ALARM,
                     f'A make of {pname} used {"more" if used > want else "less"} {name} than the recipe. '
                     f'Please check the amount {ask_with}.',
                     facts=[_batches(batches), f'Used: {lb(used)}', f'Recipe: {lb(want)}',
                            f'Difference: {lb(used - want, signed=True)} ({(used - want) / want * 100:+.1f}%)'],
                     summary=f'check the {name} amount in the {pname} make {ask_with}', **common)

    # --- movement per lot --------------------------------------------------
    book_move, expected_move, gross = defaultdict(float), defaultdict(float), defaultdict(float)
    moved = set()
    for tx_id, tx in transactions.items():
        if tx['in_window']:
            for line in after[tx_id]:           # empty when voided inside the window
                quantity = line['quantity_lb']
                ratio = expected_ratio.get((tx_id, line['product_id'])) if quantity < 0 else None
                want = quantity * ratio if ratio is not None else quantity
                book_move[line['lot_id']] += quantity
                expected_move[line['lot_id']] += want
                gross[line['lot_id']] += abs(want)
                moved.add(line['lot_id'])
        else:                                   # an earlier entry voided, restored or amended in the window
            delta = defaultdict(float)
            for line in after[tx_id]:
                delta[line['lot_id']] += line['quantity_lb']
            for line in before[tx_id]:
                delta[line['lot_id']] -= line['quantity_lb']
            for lot_id, change in delta.items():
                if abs(change) > EPS:
                    book_move[lot_id] += change
                    expected_move[lot_id] += change
                    gross[lot_id] += abs(change)
                    moved.add(lot_id)

    # --- balance roll-forward ----------------------------------------------
    ending = dict(map(tuple, data['ending']))
    opening = None if data['opening'] is None else dict(map(tuple, data['opening']))
    checked = set(moved)
    if opening is not None:
        checked |= {lot for lot in set(opening) | set(ending)
                    if abs(ending.get(lot, 0.0) - opening.get(lot, 0.0)) > EPS}
        for lot_id in sorted(checked):
            start_lb, end_lb = opening.get(lot_id, 0.0), ending.get(lot_id, 0.0)
            want = start_lb + expected_move.get(lot_id, 0.0)
            allowed = tolerance(gross.get(lot_id, 0.0))
            if abs(end_lb - want) <= allowed + EPS:
                continue
            unexplained = end_lb - (start_lb + book_move.get(lot_id, 0.0))
            recipe_gap = book_move.get(lot_id, 0.0) - expected_move.get(lot_id, 0.0)
            if abs(unexplained) > EPS:
                why = (f'{lb(unexplained, signed=True)} changed with no entry or cancellation we can see, '
                       'so something changed the records outside the normal screens')
            else:
                why = ('The entries add up; the gap comes from a make that used a different amount than its '
                       'recipe (listed above)')
            flag('BALANCE_DIFFERENCE', ALARM,
                 f'The stock for {lot_label(lot_id)} does not add up. Please ask the office to look into it.',
                 facts=[f'Start: {lb(start_lb)}', f'Expected end: {lb(want)}', f'Records show: {lb(end_lb)}',
                        f'Difference: {lb(end_lb - want, signed=True)}', why],
                 summary=f'have the office look at {lot_label(lot_id)}, whose stock does not add up',
                 lot_id=lot_id, expected=want, actual=end_lb, tolerance_lb=allowed,
                 opening_lb=round(start_lb, 4), entered_movement_lb=round(book_move.get(lot_id, 0.0), 4),
                 expected_movement_lb=round(expected_move.get(lot_id, 0.0), 4),
                 unexplained_lb=round(unexplained, 4), recipe_gap_lb=round(recipe_gap, 4))

    # --- exact add-up: start + entries = end, to the ten-thousandth of a pound --
    # Separate from BALANCE_DIFFERENCE above (which allows for the recipe and a
    # tolerance): any pound that moved with no entry or cancellation behind it.
    if opening is not None:
        for lot_id in sorted(checked):
            start_lb, end_lb = opening.get(lot_id, 0.0), ending.get(lot_id, 0.0)
            entered = book_move.get(lot_id, 0.0)
            unexplained = end_lb - (start_lb + entered)
            if abs(unexplained) <= EXACT_LB + FLOAT_SLACK:
                continue
            product, code = lot_parts(lot_id)
            flag('BALANCE_UNEXPLAINED', ALARM,
                 f'{product}, lot {code}: the stock changed by {lb_exact(unexplained, signed=True)} with no entry '
                 'or cancellation behind it. Please ask the office to look into it.',
                 facts=[f'Start: {lb_exact(start_lb)}', f'Entries today: {lb_exact(entered, signed=True)}',
                        f'Records show: {lb_exact(end_lb)}', f'Not explained: {lb_exact(unexplained, signed=True)}'],
                 summary=f'have the office look at {product}, lot {code}, which changed with no entry behind it',
                 lot_id=lot_id, expected=start_lb + entered, actual=end_lb, tolerance_lb=EXACT_LB,
                 opening_lb=round(start_lb, 4), entered_movement_lb=round(entered, 4),
                 unexplained_lb=round(unexplained, 4))

    # --- pack provenance (per batch lot packed from in the window) ---------
    last_pack, packs_today, packed_today = {}, defaultdict(list), defaultdict(float)
    for tx_id in sorted(transactions):
        tx = transactions[tx_id]
        if tx['type'] == 'pack' and tx['in_window'] and tx['posted_after']:
            for line in after[tx_id]:
                if line['quantity_lb'] < 0:
                    last_pack[line['lot_id']] = tx_id      # ids ascend: the pack that took the lot furthest
                    if tx_id not in packs_today[line['lot_id']]:
                        packs_today[line['lot_id']].append(tx_id)
                    packed_today[line['lot_id']] += -line['quantity_lb']
    covering = {}              # adjustment id -> the over-pack it covered
    packs_checked = 0
    for history in data['lot_histories']:
        lot_id = history['lot_id']
        lot = lots.get(lot_id)
        if lot_id not in last_pack or not lot or products.get(lot['product_id'], {}).get('type') != 'batch':
            continue
        packs_checked += 1
        product, code = lot_parts(lot_id)
        made, packed = history['made_lb'] + history.get('yield_lb', 0.0), history['packed_lb']
        refs = [f'TX{tx_id}' for tx_id in packs_today[lot_id]]
        packers = list(dict.fromkeys(name for name in (
            _who(transactions[t]['actor_name'], transactions[t]['operator_id']) for t in packs_today[lot_id]) if name))
        packer_phrase = (' and '.join(packers) + ' (packed it)') if packers else \
            'whoever packed it (no name on the entry)'
        common = dict(lot_id=lot_id, transaction_id=last_pack[lot_id], expected=made, actual=packed,
                      packed_in_window_lb=round(packed_today[lot_id], 4),
                      used_in_makes_lb=round(history['used_in_makes_lb'], 4),
                      adjustments=history['adjustments'], packed_by=packers, refs=refs)
        if made <= EPS:
            flag('PACK_NO_MAKE', ALARM,
                 f'{product} was packed from lot {code}, but no make was ever recorded for that lot. '
                 'Please find out which batch it really came from and record the make.',
                 facts=[f'Packed today: {lb(packed_today[lot_id])}', f'Packed in total: {lb(packed)}',
                        'Made: none recorded'],
                 ask=f'Ask {packer_phrase}: which batch did it come from?',
                 summary=f'find out which batch the {product} packed from lot {code} came from', **common)
            continue
        over = packed - made
        if over <= EPS:
            continue
        allowed = tolerance(made)
        share = f'{over / made * 100:.1f}%'
        if lot['product_id'] in COCONUT_YIELD_PRODUCT_IDS and over <= COCONUT_YIELD_PCT * made + EPS:
            balance = ending.get(lot_id, 0.0)
            flag('COCONUT_YIELD', YIELD,
                 f'{product}, lot {code}: packed {lb(over)} more than was made ({share}). '
                 'Normal for coconut; nothing to do.',
                 facts=[f'Made: {lb(made)}', f'Packed: {lb(packed)}']
                 + ([f'The lot now shows {lb(balance)}; that is expected'] if balance < -EPS else []),
                 tolerance_lb=allowed, lot_balance_lb=round(balance, 4), **common)
        elif over > allowed + EPS:
            added = [a for a in history['adjustments'] if a['quantity_lb'] > 0]
            facts = [f'Lot: {code}', f'Made: {lb(made)}', f'Packed: {lb(packed)}',
                     f'Difference: {lb(over)} more packed than made ({share})']
            for a in added:
                when = ''
                if a.get('created_at'):
                    moment = datetime.fromisoformat(a['created_at']).astimezone(PLANT_TIMEZONE)
                    when = f' at {_when(a["created_at"], with_date=moment.date() != plant_day)}'
                facts.append(f'Covered by: {lb(a["quantity_lb"])} added by hand{when}, reason '
                             f'"{a["reason_code"] or "none"}", {_by(a["actor_name"], a["operator_id"])} '
                             f'(TX{a["transaction_id"]})')
                covering[a['transaction_id']] = (product, over)
            people = [packer_phrase]
            adders = sorted({_who(a['actor_name'], a['operator_id']) for a in added} - {None} - set(packers))
            if adders:
                people.append(' and '.join(adders) + ' (added the extra stock)')
            unnamed = sum(a['quantity_lb'] for a in added if not _who(a['actor_name'], a['operator_id']))
            if unnamed > EPS:
                people.append(f'whoever added the {lb(unnamed)} (no name on it)')
            if added:
                ask = (f'Ask {" and ".join(people)}: where did the extra {lb(over)} come from? '
                       'If it came from another batch, record which one.')
            else:
                ask = (f'Ask {packer_phrase}: was {lb(over)} more really packed than was made? '
                       'If it came from another batch, record which one.')
            flag('PACK_EXCEEDS_MAKE', ALARM,
                 f'More {product} was packed than was made. Please find out where the extra {lb(over)} came from.',
                 facts=facts, ask=ask,
                 summary=f'find out where the extra {lb(over)} of {product} (lot {code}) came from',
                 tolerance_lb=allowed, **common)

    # --- coconut batches nobody finished (batch yield rule, migration 110) ----
    for row in data.get('unfinished_batches') or []:
        due = datetime.fromisoformat(row['due_at']).astimezone(PLANT_TIMEZONE)
        made_at = datetime.fromisoformat(row['made_at']).astimezone(PLANT_TIMEZONE)
        flag('BATCH_NOT_FINISHED', REVIEW,
             f'{row["product_name"]}, lot {row["lot_code"]}: {lb(row["balance_lb"])} is still on the books and '
             'no pack has finished the batch. If it is all packed, record the last pack with "This finishes '
             'the batch" ticked, or count the lot.',
             facts=[f'Booked: {lb(row["booked_lb"])}', f'Made {made_at:%b} {made_at.day}',
                    f'Should have been finished by {due:%b} {due.day}'],
             summary=f'finish or count {row["product_name"]}, lot {row["lot_code"]}',
             product_id=row['product_id'], lot_id=row['lot_id'], actual=row['balance_lb'], expected=0.0,
             new_today=False)

    # --- lots below zero: always listed ---------------------------------------
    coconut_today = {f['lot_id'] for f in flags if f['kind'] == 'COCONUT_YIELD'}
    for lot_id in sorted(ending):
        balance = ending[lot_id]
        if balance >= -EPS:
            continue
        product, code = lot_parts(lot_id)
        since = negative_since.get(lot_id)
        since_day = datetime.fromisoformat(since).astimezone(PLANT_TIMEZONE).date() if since else None
        days_open = (plant_day - since_day).days if since_day else None
        was = None if opening is None else opening.get(lot_id, 0.0)
        if was is not None:          # new = went below zero, or got worse, since the last delivered check
            new = was >= -EPS or balance < was - EPS
        else:
            new = since is None or datetime.fromisoformat(since) >= window_start
        details = dict(lot_id=lot_id, actual=balance, moved_in_window=lot_id in moved,
                       opening_lb=None if was is None else round(was, 4), below_zero_since=since,
                       days_open=days_open)
        # A coconut batch lot below zero ONLY because of an over-pack within the 2% yield.
        lot, history = lots.get(lot_id), histories.get(lot_id)
        if lot and lot['product_id'] in COCONUT_YIELD_PRODUCT_IDS and history and history['made_lb'] > EPS:
            made = history['made_lb'] + history.get('yield_lb', 0.0)
            over = history['packed_lb'] - made
            if over <= COCONUT_YIELD_PCT * made + EPS and -balance <= over + EPS:
                if lot_id not in coconut_today:
                    flag('COCONUT_BELOW_ZERO', YIELD,
                         f'{product}, lot {code}: still {lb(balance)} from packing {lb(over)} more than was made '
                         f'({over / made * 100:.1f}%). Normal; nothing to do.',
                         new_today=False, expected=0.0, made_lb=round(made, 4),
                         packed_lb=round(history['packed_lb'], 4), **details)
                continue
        since_text = f'since {since_day:%b} {since_day.day}' if since_day else 'since before this check'
        if new:
            if was is not None and was < -EPS:
                fact = f'It was {lb(was)} at the start of the day, so it went down {lb(was - balance)} today'
            elif since_day is not None and since_day < plant_day and was is None:
                fact = f'It has been below zero {since_text}'
            else:
                fact = 'It went below zero today'
            flag('NEGATIVE_LOT', ALARM,
                 f'{product}, lot {code}, shows less than zero ({lb(balance)}). '
                 'Please count it and correct the record.',
                 facts=[fact], summary=f'count {product}, lot {code}, which shows {lb(balance)}', **details)
        else:
            days_text = (f'Open {_plural(days_open, "day")} ({since_text})' if days_open is not None
                         else f'Open {since_text}')
            flag('NEGATIVE_LOT', ALARM, f'{product}, lot {code}: shows {lb(balance)}. Needs a count.',
                 facts=[days_text], new_today=False, **details)

    # --- hand stock changes, cancellations, late entries ----------------------
    def movement_text(lines):
        return '; '.join(f'{lb(line["quantity_lb"], signed=True)} {lot_label(line["lot_id"])}' for line in lines)

    for tx in data['transactions']:
        if not tx['in_window']:
            continue
        word = _TYPE_WORDS.get(tx['type'], tx['type'])
        ref = [f'TX{tx["id"]}']
        if not tx['posted_after']:
            voids = [c for c in data['corrections'] if c['transaction_id'] == tx['id']]
            last = voids[-1] if voids else None
            gone = [line for line in data['voided_lines'] if line['transaction_id'] == tx['id']]
            facts = [movement_text(gone) or 'no lines']
            if last:
                headline = f'A {word} was entered and then cancelled. No effect on stock.'
                facts += [f'Entered {_when(tx["created_at"])}, cancelled '
                          f'{_when(last["created_at"], with_date=False)} {_by(last["actor_name"], last["operator_id"])}',
                          f'Reason: "{last["reason"]}"']
            else:
                headline = f'A {word} was entered but is not counted. No effect on stock.'
                facts += [f'Entered {_when(tx["created_at"])}']
            flag('VOID_SAME_DAY', INFO, headline, facts=facts, refs=ref, transaction_id=tx['id'], lines=gone)
            continue
        if tx['business_date'] != tx['entered_plant_date']:
            flag('LATE_ENTRY', INFO,
                 f'A {word} for {_day(tx["business_date"])} was entered later, on '
                 f'{_day(tx["entered_plant_date"])}. Just so you know; nothing to do.',
                 facts=[f'Entered {_when(tx["created_at"])} {_by(tx["actor_name"], tx["operator_id"])}'],
                 refs=ref, transaction_id=tx['id'], business_date=tx['business_date'])
        if tx['type'] == 'adjust':
            additions = [l for l in after[tx['id']] if l['quantity_lb']>0 and l['product_id'] in data.get('purchased_ingredient_ids', [])]
            if additions:
                move = tx['id'] in data.get('paired_move_ids', [])
                flag('INGREDIENT_HAND_ADDITION', REVIEW,
                     ('Wrong-lot move' if move else 'Stock added by hand to a purchased ingredient') + ': please review.',
                     facts=[movement_text(after[tx['id']] if move else additions),
                            f"Who: {tx['actor_name'] or tx['operator_id'] or 'no name'}; reason: {tx['reason_code'] or 'none'}; receipt: {tx['receipt_number'] or 'none'}"],
                     refs=ref, transaction_id=tx['id'], lot_id=additions[0]['lot_id'], paired_move=move)
            reason = (tx['reason_code'] or '').strip().lower()
            no_reason, no_person = reason in ('', 'unknown'), tx['actor_id'] is None
            # Migration 096: "Count correction — cause unknown" names a person and carries a
            # note, but nobody knows where the stock went — the owner hears about it here too.
            unknown_cause = reason == 'count_unknown'
            if no_reason or no_person or unknown_cause:
                lines = after[tx['id']]
                if no_person:
                    missing = 'without a reason and with no name on it' if no_reason else 'with no name on it'
                    headline = f'Stock was changed by hand {missing}. Please find out who did it and why.'
                elif unknown_cause:
                    headline = (f'{tx["actor_name"]} removed stock after a count and could not say where it went. '
                                f'Please ask {tx["actor_name"]} about it.')
                else:
                    headline = (f'{tx["actor_name"]} changed stock by hand without giving a reason. '
                                f'Please ask {tx["actor_name"]} why.')
                facts = [f'{movement_text(lines)} at {_when(tx["created_at"], with_date=False)}',
                         f'Reason given: "{reason}"' if reason else 'No reason given']
                if unknown_cause and (tx['notes'] or '').strip():
                    facts.append(f'Note: {tx["notes"].strip()}')
                for line in lines:
                    if tx['id'] in covering and line['quantity_lb'] > 0:
                        facts.append(f'This is the {lb(line["quantity_lb"])} that covered the extra packing of '
                                     f'{covering[tx["id"]][0]} above')
                        break
                first = lot_label(lines[0]['lot_id']) if lines else 'a lot'
                flag('UNEXPLAINED_ADJUSTMENT', REVIEW, headline, facts=facts, refs=ref,
                     summary=f'find out who changed {first} by hand, and why',
                     transaction_id=tx['id'], lot_id=lines[0]['lot_id'] if lines else None,
                     actual=sum(line['quantity_lb'] for line in lines),
                     reason_code=tx['reason_code'], operator_id=tx['operator_id'], notes=tx['notes'],
                     no_reason=no_reason, no_named_person=no_person)
    for correction in data['corrections']:
        tx = transactions.get(correction['transaction_id'])
        if tx is None or tx['in_window']:
            continue
        verb = {'void': 'cancelled', 'restore': 'brought back', 'amend': 'changed'}[correction['event_type']]
        flag('VOID_OF_EARLIER_ENTRY', INFO,
             f'An earlier {_TYPE_WORDS.get(tx["type"], tx["type"])} (for {_day(tx["business_date"])}) was '
             f'{verb}. Its effect on stock is included in these numbers.',
             facts=[f'{verb.capitalize()} {_when(correction["created_at"])} '
                    f'{_by(correction["actor_name"], correction["operator_id"])}',
                    f'Reason: "{correction["reason"]}"'],
             refs=[f'TX{tx["id"]}'], transaction_id=tx['id'], event_type=correction['event_type'],
             business_date=tx['business_date'])

    integrity_counts = _check_records(data, after, transactions, lots, product_name, lot_parts, flag)

    order = {ALARM: 0, REVIEW: 1, YIELD: 2, INFO: 3}
    flags.sort(key=lambda f: (order[f['severity']], f['kind'], f['transaction_id'] or 0, f['lot_id'] or 0))
    counted = [f for f in flags if f['severity'] in (ALARM, REVIEW)]
    attention = sum(1 for f in counted if f['new'])
    still_open = sum(1 for f in counted if not f['new'])

    # --- findings an earlier run saved but that were never emailed ----------
    # They are shown as they were SAVED, whatever the books say tonight, with a
    # line on what has happened since. Nothing here is re-derived from the ledger.
    # The owner has not seen them, so they count as new unless tonight's own new
    # findings already count them.
    def same(a, b):
        return (a is None and b is None) or (a is not None and b is not None and abs(a - b) <= EPS)

    tonight = defaultdict(list)
    for f in flags:
        tonight[(f['kind'], f['product_id'], f['lot_id'], f['transaction_id'])].append(f)
    make_expected = {(m['transaction_id'], i['product_id']): i['expected_lb'] for m in makes for i in m['ingredients']}
    carried, seen = [], set()
    for old in data.get('carried') or []:
        key = (old['kind'], old['product_id'], old['lot_id'], old['transaction_id'])
        if (key, old['actual_lb'], old['difference_lb']) in seen:
            continue                                # the same finding saved by more than one run: show it once
        seen.add((key, old['actual_lb'], old['difference_lb']))
        matches = tonight.get(key, [])
        tx = transactions.get(old['transaction_id'])
        now_expected = make_expected.get((old['transaction_id'], old['product_id']))
        if any(same(m['actual_lb'], old['actual_lb']) and same(m['difference_lb'], old['difference_lb'])
               for m in matches):
            status, since = 'still_open', 'It is still the case: it is also listed below.'
        elif matches:
            status, since = 'changed', 'The numbers have changed since; see below.'
        elif tx is not None and not tx['posted_after']:
            status, since = 'voided', f'Since then that entry was cancelled (TX{tx["id"]}).'
        elif old['kind'] == 'NEGATIVE_LOT':
            status = 'corrected'
            since = f'Since then the lot was corrected. It now shows {lb(ending.get(old["lot_id"], 0.0))}.'
        elif old['kind'].startswith('MAKE_') and now_expected is not None and not same(now_expected, old['expected_lb']):
            status = 'recipe_changed'
            since = f'Since then the recipe on file changed. It now calls for {lb(now_expected)}.'
        else:
            status = 'no_longer_found'
            since = 'Today\'s check no longer finds this. It was corrected or changed since.'
        already = any(m['new'] and m['severity'] in (ALARM, REVIEW) for m in matches)
        carried.append({**old, 'status': status, 'since': since,
                        'counted': old['severity'] in (ALARM, REVIEW) and not already})
    carried_attention = sum(1 for c in carried if c['counted'])
    attention += carried_attention
    return {
        'plant_date': data['plant_date'], 'window_start': data['window_start'], 'window_end': data['window_end'],
        'mode': data['mode'], 'balance_checked': opening is not None,
        'entries_checked': sum(1 for t in data['transactions'] if t['in_window'] and t['posted_after']),
        'makes_checked': sum(1 for m in makes if m['checked']), 'lots_checked': len(checked),
        'packs_checked': packs_checked,
        'result': 'attention' if attention else 'all_clear', 'attention_count': attention,
        'new_count': attention, 'still_open_count': still_open,
        'flags': flags, 'makes': makes, 'undelivered': data.get('undelivered') or [],
        'carried': carried, 'carried_attention_count': carried_attention,
        'records_checked': integrity_counts,
    }


def _entry_words(tx):
    """'the make entry for Nov 16 (receipt R-123)': which entry, in plain words."""
    text = f'the {_TYPE_WORDS.get(tx["type"], tx["type"])} for {_day(tx["business_date"])}'
    return text + (f' (receipt {tx["receipt_number"]})' if tx.get('receipt_number') else '')


def _differs(a, b):
    return abs(a - b) > EXACT_LB + FLOAT_SLACK


def _check_records(data, after, transactions, lots, product_name, lot_parts, flag):
    """The record checks: trace, receive, ship, entry shape and pack yield.

    Run only when the loaded data carries the side records (`integrity`); an
    export saved before these checks existed replays without them. Returns the
    counts for "What we checked", or None when the checks did not run.
    """
    integrity = data.get('integrity')
    if integrity is None:
        return None
    live = [transactions[i] for i in sorted(transactions)
            if transactions[i]['in_window'] and transactions[i]['posted_after']]
    ask = 'Please have the office check it.'
    counts = {'makes_and_packs': 0, 'receives': 0, 'ships': 0}

    consumed, traced_in, traced_out = defaultdict(float), defaultdict(float), defaultdict(float)
    for row in integrity['consumption']:
        consumed[(row['transaction_id'], row['lot_id'])] += row['quantity_lb']
    for row in integrity['trace']:
        target = traced_in if row['role'] == 'input' else traced_out
        target[(row['transaction_id'], row['lot_id'])] += abs(row['quantity_lb'])
    shipped = defaultdict(float)
    for row in integrity['shipped']:
        shipped[(row['transaction_id'], row['product_id'])] += row['quantity_lb']
    supplier = {row['lot_id']: row for row in integrity['supplier']}
    no_lot_choice = {row['transaction_id'] for row in integrity.get('no_lot_choice') or ()}
    prior = {(row['transaction_id'], row['lot_id']): row for row in integrity['prior']}

    def lot_product(lot_id):
        lot = lots.get(lot_id)
        return lot['product_id'] if lot else None

    for tx in live:
        lines, entry, ref = after[tx['id']], _entry_words(tx), [f'TX{tx["id"]}']
        Entry = entry[0].upper() + entry[1:]
        if tx['type'] in ('make', 'pack'):
            counts['makes_and_packs'] += 1
            taken, put = defaultdict(float), defaultdict(float)
            for line in lines:
                # A signed zero-bag Pack line links a delivery for recall without
                # taking pounds. It can never count as packed output.
                if (tx['type'] == 'pack' and line['quantity_lb'] == 0
                        and line['lot_id'] in (tx.get('partial_lots') or [])):
                    taken[line['lot_id']] += 0
                else:
                    (taken if line['quantity_lb'] < 0 else put)[line['lot_id']] += abs(line['quantity_lb'])

            # --- shape: something out, something in, each line on its own product's lot
            problems = []
            if not taken:
                problems.append('it takes nothing out of stock')
            if not put:
                problems.append('it puts nothing into stock')
            wrong = [line for line in lines if lot_product(line['lot_id']) not in (None, line['product_id'])]
            for line in wrong:
                product, code = lot_parts(line['lot_id'])
                problems.append(f'it books lot {code} ({product}) as {product_name(line["product_id"])}')
            if problems:
                shape_lot = wrong[0]['lot_id'] if wrong else (next(iter(put), None) or next(iter(taken), None))
                flag('ENTRY_SHAPE', ALARM, f'{Entry} is not a complete entry: {"; ".join(problems)}. {ask}',
                     facts=[f'{lb(line["quantity_lb"], signed=True)} {lot_parts(line["lot_id"])[0]}, '
                            f'lot {lot_parts(line["lot_id"])[1]}' for line in lines] or ['No lines'],
                     refs=ref, summary=f'have the office check {entry}, which is not a complete entry',
                     transaction_id=tx['id'], lot_id=shape_lot, problems=problems)

            # --- trace: every lot taken from is in the ingredient-use record and the lot trace
            for lot_id in sorted(set(taken) | {lot for (t, lot) in consumed if t == tx['id']}
                                 | {lot for (t, lot) in traced_in if t == tx['id']}):
                product, code = lot_parts(lot_id)
                book = taken.get(lot_id, 0.0)
                use, trace = consumed.get((tx['id'], lot_id)), traced_in.get((tx['id'], lot_id))
                facts = [f'Entry: {lb_exact(book)} taken', f'Ingredient-use record: '
                         + (lb_exact(use) if use is not None else 'none'),
                         'Lot trace: ' + (lb_exact(trace) if trace is not None else 'none')]
                common = dict(facts=facts, refs=ref, transaction_id=tx['id'], lot_id=lot_id, actual=book,
                              tolerance_lb=EXACT_LB, consumption_lb=use, trace_lb=trace)
                if book > 0 and (use is None or trace is None):
                    missing = ' and '.join(name for name, value in (('ingredient-use record', use), ('lot trace', trace))
                                           if value is None)
                    flag('TRACE_MISSING', ALARM,
                         f'{product}, lot {code}: {entry} took {lb(book)} from this lot, but the {missing} '
                         f'does not show it, so the lot cannot be traced. {ask}',
                         summary=f'have the office fix the trace record for {product}, lot {code}', **common)
                elif _differs(book, use or 0.0) or _differs(book, trace or 0.0):
                    flag('TRACE_MISMATCH', ALARM,
                         f'{product}, lot {code}: the records of {entry} do not agree on how much was taken '
                         f'from this lot. {ask}',
                         summary=f'have the office fix the trace record for {product}, lot {code}', **common)
            # --- trace: every lot made or packed into is in the lot trace, with the same pounds
            for lot_id in sorted(set(put) | {lot for (t, lot) in traced_out if t == tx['id']}):
                product, code = lot_parts(lot_id)
                book, trace = put.get(lot_id, 0.0), traced_out.get((tx['id'], lot_id))
                if trace is not None and not _differs(book, trace):
                    continue
                flag('TRACE_MISMATCH', ALARM,
                     f'{product}, lot {code}: {entry} put {lb(book)} into this lot, but the lot trace '
                     + ('does not show it' if trace is None else f'shows {lb_exact(trace)}')
                     + f', so the lot cannot be traced. {ask}',
                     facts=[f'Entry: {lb_exact(book)} in', 'Lot trace: ' + (lb_exact(trace) if trace is not None
                                                                           else 'none')],
                     refs=ref, summary=f'have the office fix the trace record for {product}, lot {code}',
                     transaction_id=tx['id'], lot_id=lot_id, actual=book, tolerance_lb=EXACT_LB, trace_lb=trace)

            # --- pack yield: pounds packed out against pounds taken in
            if tx['type'] == 'pack' and sum(taken.values()) > 0 and put:
                total_in, total_out = sum(taken.values()), sum(put.values())
                over = total_out - total_in
                allowed = tolerance(total_in)
                coconut = all(lot_product(lot) in COCONUT_YIELD_PRODUCT_IDS for lot in taken)
                if abs(over) > allowed + EPS and not (coconut and 0 < over <= COCONUT_YIELD_PCT * total_in + EPS):
                    out_lot = max(put, key=put.get)
                    product, code = lot_parts(out_lot)
                    flag('PACK_YIELD', ALARM,
                         f'{product}, lot {code}: {entry} packed {lb(total_out)} from {lb(total_in)} taken out of '
                         f'stock ({lb(over, signed=True)}). Please check the case count and weights. {ask}',
                         facts=[f'Taken out: {lb(total_in)}', f'Packed: {lb(total_out)}',
                                f'Difference: {lb(over, signed=True)} ({over / total_in * 100:+.1f}%)',
                                f'Allowed: {lb(allowed)}'],
                         refs=ref, summary=f'check the pounds packed in {entry} ({product}, lot {code})',
                         transaction_id=tx['id'], lot_id=out_lot, expected=total_in, actual=total_out,
                         tolerance_lb=allowed)

        elif tx['type'] == 'receive':
            counts['receives'] += 1
            for lot_id in dict.fromkeys(line['lot_id'] for line in lines):
                product, code = lot_parts(lot_id)
                mine = [line for line in lines if line['lot_id'] == lot_id]
                problems = []
                for line in mine:
                    if line['quantity_lb'] <= EPS:
                        problems.append(f'it records {lb_exact(line["quantity_lb"], signed=True)}, not a positive amount')
                    if lot_product(lot_id) not in (None, line['product_id']):
                        problems.append(f'it is booked as {product_name(line["product_id"])}, '
                                        f'but the lot is {product}')
                earlier = prior.get((tx['id'], lot_id))
                if earlier:
                    problems.append(f'the lot already had {_plural(earlier["lines"], "stock entry", "stock entries")} '
                                    f'before this receipt (first TX{earlier["first_transaction_id"]})')
                facts = supplier.get(lot_id) or {}
                code_on_label = (facts.get('supplier_lot_code') or '').strip()
                if code_on_label.upper() in BLANK_SUPPLIER_CODES:
                    code_on_label = ''
                chosen = facts.get('identity_status') == 'unidentified' or tx['id'] in no_lot_choice
                if not code_on_label and not facts.get('has_supplier_codes'):
                    # Staff chose "No supplier lot number found": the app marks the lot unidentified (with no task
                    # since B09) or the receipt's ticket records no_supplier_lot. That is
                    # accepted as long as the receipt still has its own Factory Ledger lot. A blank field
                    # without that choice is still a problem.
                    if not chosen:
                        problems.append('no supplier lot code was recorded and "No supplier lot number found" was not selected')
                    elif not (facts.get('lot_code') or '').strip():
                        problems.append('it was marked "No supplier lot number found" but has no Factory Ledger lot code')
                if problems:
                    flag('RECEIVE_PROBLEM', ALARM,
                         f'{product}, lot {code}: {entry} has a problem: {"; ".join(problems)}. {ask}',
                         facts=[f'Received: {lb(sum(line["quantity_lb"] for line in mine))}',
                                f'Supplier lot: {code_on_label or ("No supplier lot number found" if chosen else "none")}'],
                         refs=ref, summary=f'have the office check the receipt of {product}, lot {code}',
                         transaction_id=tx['id'], lot_id=lot_id, actual=sum(line['quantity_lb'] for line in mine),
                         problems=problems)

        elif tx['type'] == 'ship':
            counts['ships'] += 1
            removed, first_lot = defaultdict(float), {}
            for line in lines:
                product, code = lot_parts(line['lot_id'])
                if line['quantity_lb'] > EPS:
                    flag('SHIP_MISMATCH', ALARM,
                         f'{product}, lot {code}: {entry} adds {lb(line["quantity_lb"])} to stock instead of '
                         f'taking it out. {ask}',
                         facts=[f'Entry line: {lb_exact(line["quantity_lb"], signed=True)}'], refs=ref,
                         summary=f'have the office check {entry}, which adds stock',
                         transaction_id=tx['id'], lot_id=line['lot_id'], actual=line['quantity_lb'],
                         tolerance_lb=EXACT_LB, positive_line=True)
                else:
                    removed[line['product_id']] += -line['quantity_lb']
                first_lot.setdefault(line['product_id'], line['lot_id'])
            for product_id in sorted(set(removed) | {p for (t, p) in shipped if t == tx['id']}):
                taken, recorded = removed.get(product_id, 0.0), shipped.get((tx['id'], product_id), 0.0)
                if not _differs(taken, recorded):
                    continue
                name = product_name(product_id)
                lot_id = first_lot.get(product_id)
                where = f'{name}, lot {lot_parts(lot_id)[1]}' if lot_id is not None else name
                flag('SHIP_MISMATCH', ALARM,
                     f'{where}: {entry} took {lb(taken)} out of stock, but the shipment record shows '
                     f'{lb(recorded)}. {ask}',
                     facts=[f'Taken out of stock: {lb_exact(taken)}', f'Shipment record: {lb_exact(recorded)}',
                            f'Difference: {lb_exact(recorded - taken, signed=True)}'],
                     refs=ref, summary=f'have the office check the shipment record of {entry} ({name})',
                     transaction_id=tx['id'], product_id=product_id, lot_id=lot_id, expected=taken,
                     actual=recorded, tolerance_lb=EXACT_LB)
    return counts


# ---------------------------------------------------------------------------
# The owner email: plain words, read quickly on a phone. New things first.
# ---------------------------------------------------------------------------

HOW_TO_READ = (
    '"New today" is anything that first showed up, or got worse, today. These are the ones to look at.',
    '"Still not fixed" was already there before today and has not changed. It stays on the list until '
    'someone fixes it.',
    'Small differences are allowed: an amount counts as matching if it is within 5 lb, or within 2% when '
    'more than 250 lb moved.',
    'Coconut usually packs out a little more than the system expects. Up to 2% more is normal and is listed '
    'only so you know.',
    '"No name on it" means the entry was made with the shared login, not with someone\'s own sign-in.',
    'This check compares the records with each other. It cannot see the shelves; only a count can.',
    'This email comes every night, even when all is well. No email means the check did not run.',
)


def _undelivered_notes(runs, plant_date):
    """One plain line per earlier run whose findings never reached the owner."""
    notes = []
    for run in runs:
        day = date.fromisoformat(run['plant_date'])
        label = f'{day:%a %b} {day.day}'
        if run['plant_date'] == plant_date:         # an earlier attempt at this same check
            notes.append(f'Note: an earlier run of this check at {_when(run["started_at"])} saved its findings, '
                         'but its email did not go out. They are listed below.')
        elif run['job_status'] != 'completed':
            notes.append(f'Note: the check for {label} did not finish, so no email went out for that day. '
                         'This email covers it too.')
        elif run['email_status'] == 'failed':
            notes.append(f'Note: the email for {label} did not go out. This email covers that day too.')
        else:
            notes.append(f'Note: an extra check ran at {_when(run["started_at"])} without sending an email. '
                         'This email includes everything it found.')
    return list(dict.fromkeys(notes))


def _entry(f, compact=False):
    """(first line, more lines) for one flag. Transaction numbers go at the end of the first line."""
    detail = f['detail']
    if 'headline' not in detail:                    # saved before the plain-language email
        return detail['message'], []
    refs = f' ({", ".join(detail["refs"])})' if detail.get('refs') else ''
    facts = list(detail.get('facts') or [])
    if compact:
        return ' '.join([detail['headline']] + [fact.rstrip('.') + '.' for fact in facts]) + refs, []
    return detail['headline'] + refs, facts + ([detail['ask']] if detail.get('ask') else [])


def _make_line(make):
    """One line of "What we checked" for one make."""
    tx = f' (TX{make["transaction_id"]})'
    if not make['checked']:
        return f'{make["product"] or "A make"}: could not be checked, because {make["why_not"]}.{tx}'
    count = len(make['ingredients'])
    off = [i for i in make['ingredients'] if not i.get('matches', True)]
    near = [i for i in make['ingredients'] if i.get('matches', True) and not i.get('exact', True)]
    if not off:
        text = f'all {_plural(count, "ingredient")} match the recipe'
        if near:
            text += ' (' + '; '.join(f'{i["product"]} {lb(i["actual_lb"] - i["expected_lb"], signed=True)}'
                                     for i in near) + ', within the small allowed difference)'
    else:
        text = (f'{count - len(off)} of {count} ingredients match the recipe. Different: '
                + '; '.join(f'{i["product"]} used {lb(i["actual_lb"])}, recipe {lb(i["expected_lb"])}'
                            for i in off))
    if make['substitutions']:
        text += '. Recorded swap: ' + ', '.join(
            f'{s["ingredient"]} replaced by {s["substitute"]}' if s['substitute'] else f'{s["ingredient"]} left out'
            for s in make['substitutions'])
    return f'{make["product"]}, {_batches(make["batches"])}: {text}.{tx}'


def render_email(analysis):
    """{'subject', 'text', 'html'} for one analysis. Sent every night, all-clear included."""
    day = date.fromisoformat(analysis['plant_date'])
    flags = analysis['flags']
    counted = [f for f in flags if f['severity'] in (ALARM, REVIEW)]
    new_items = [f for f in counted if f.get('new', True)]
    still = [f for f in counted if not f.get('new', True)]
    coconut = [f for f in flags if f['severity'] == YIELD]
    info = [f for f in flags if f['severity'] == INFO]
    carried = analysis.get('carried') or []
    new_count = analysis.get('new_count', analysis['attention_count'])
    still_count = analysis.get('still_open_count', len(still))

    # The one sentence a person could act on without reading further.
    if carried and any(c.get('counted') for c in carried):
        first = 'look at the findings from an earlier check that were never emailed (listed first)'
    else:
        first = next((f['detail'].get('summary') for f in new_items if f['detail'].get('summary')),
                     'see "New today" below')
    if new_count == 0 and still_count == 0:
        summary = 'Nothing new today, and nothing is waiting to be fixed: no action needed.'
    elif new_count == 0:
        summary = (f'Nothing new today; {_plural(still_count, "older item")} still '
                   f'{"needs" if still_count == 1 else "need"} a stock count (listed below).')
    elif new_count == 1:
        summary = f'1 new thing to check today: {first}.'
    else:
        summary = f'{new_count} new things to check today, starting with: {first}.'
    status = f'New today: {new_count}. Still not fixed: {still_count}.'
    tail = 'Nothing new today.' if new_count == 0 else f'{new_count} new to check.'
    tail += f' {still_count} still open.' if still_count else (' All clear.' if new_count == 0 else '')
    subject = f'Factory Ledger daily check, {day:%a %b} {day.day}: {tail}'

    notes = []
    if not analysis['balance_checked']:
        notes.append('First night: today\'s stock was saved as a starting point. From the next check on, '
                     'we also check that every lot\'s stock adds up.')
    notes += _undelivered_notes(analysis.get('undelivered') or [], analysis['plant_date'])

    # Blocks: (title, numbered entries [(first, more)], plain lines, text when empty)
    blocks = []
    if carried:
        blocks.append((f'Found earlier, not emailed until now ({len(carried)})',
                       [(c['message'], [f'Found {_when(c["saved_at"])}. {c["since"]}']) for c in carried], [], None))
    carried_new = any(c.get('counted') for c in carried)
    blocks.append((f'New today ({len(new_items)})', [_entry(f) for f in new_items], [],
                   'Nothing else new today.' if carried_new else 'Nothing new today.'))
    if still:
        blocks.append((f'Still not fixed ({len(still)})', [_entry(f, compact=True) for f in still], [], None))
    if coconut:
        blocks.append((f'Normal coconut difference ({len(coconut)})', [_entry(f, compact=True) for f in coconut],
                       [], None))
    if info:
        blocks.append((f'Cancelled or late entries ({len(info)})', [_entry(f, compact=True) for f in info], [],
                       None))
    entries = analysis['entries_checked']
    checked = [f'{_plural(entries, "entry", "entries")} made {_when(analysis["window_start"])} to '
               f'{_when(analysis["window_end"])} (Eastern time).']
    makes = analysis.get('makes') or []
    if makes:
        checked.append(f'Makes ({len(makes)}), each compared with its recipe:')
        checked += [f'- {_make_line(m)}' for m in makes]
    else:
        checked.append('Makes: none today.')
    packs = analysis.get('packs_checked')
    if packs is not None:
        checked.append(f'Packing: {_plural(packs, "batch lot")} packed from, each compared with how much '
                       'of it was made.' if packs else 'Packing: no batch lot packed from.')
    if not analysis['balance_checked']:
        checked.append('Stock: today\'s stock was saved as a starting point; the add-up check starts next time.')
    else:
        lots_checked = analysis['lots_checked']
        bad = sum(1 for f in flags if f['kind'] == 'BALANCE_DIFFERENCE')
        if not lots_checked:
            checked.append('Stock: no lot changed.')
        elif not bad:
            checked.append(f'Stock: all {_plural(lots_checked, "lot")} that changed add up '
                           '(start + what came in − what went out = end).')
        else:
            checked.append(f'Stock: {_plural(lots_checked, "lot")} that changed were checked; {bad} '
                           f'{"does" if bad == 1 else "do"} not add up (see "New today").')
        if lots_checked:
            exact = sum(1 for f in flags if f['kind'] == 'BALANCE_UNEXPLAINED')
            checked.append('Exact add-up: every lot that changed matches its entries to the pound.' if not exact else
                           f'Exact add-up: {exact} {"lot changed" if exact == 1 else "lots changed"} with no entry '
                           'behind the change (see "New today").')
    records = analysis.get('records_checked')
    if records is not None:
        record_kinds = ('TRACE_MISSING', 'TRACE_MISMATCH', 'ENTRY_SHAPE', 'PACK_YIELD', 'RECEIVE_PROBLEM',
                        'SHIP_MISMATCH')
        problems = sum(1 for f in flags if f['kind'] in record_kinds and f['severity'] == ALARM)
        checked.append(f'Records: {_plural(records["makes_and_packs"], "make or pack entry", "make and pack entries")} '
                       'checked against the ingredient-use record and the lot trace; '
                       f'{_plural(records["receives"], "receipt")} and {_plural(records["ships"], "shipment")} '
                       'checked against their lots and shipment records. '
                       + ('All match.' if not problems else f'{problems} found (see "New today").'))
    blocks.append(('What we checked', [], checked, None))
    blocks.append(('How to read this', [], [f'- {line}' for line in HOW_TO_READ], None))

    title = f'Factory Ledger daily check for {day:%A, %B} {day.day}, {day.year}'
    lines = [title, '', summary, status, *notes]
    for heading, numbered, plain, empty in blocks:
        lines += ['', heading]
        for n, (first_line, more) in enumerate(numbered, 1):
            lines.append(f'  {n}. {first_line}')
            lines += [f'     {extra}' for extra in more]
        lines += [f'  {line}' for line in plain]
        if not numbered and not plain and empty:
            lines.append(f'  {empty}')
    esc = html_lib.escape
    html = [f'<h2 style="font:600 18px sans-serif">{esc(title)}</h2>',
            f'<p style="font:600 16px sans-serif">{esc(summary)}</p>',
            f'<p style="font:14px sans-serif">{esc(status)}</p>'] + [
        f'<p style="font:14px sans-serif">{esc(n)}</p>' for n in notes]
    for heading, numbered, plain, empty in blocks:
        html.append(f'<h3 style="font:600 15px sans-serif;margin-top:20px">{esc(heading)}</h3>')
        if numbered:
            html.append('<ol style="font:14px sans-serif;padding-left:20px">' + ''.join(
                f'<li style="margin-bottom:8px">{esc(first_line)}'
                + ''.join(f'<br>{esc(extra)}' for extra in more) + '</li>' for first_line, more in numbered) + '</ol>')
        if plain:
            html.append('<p style="font:14px sans-serif">' + '<br>'.join(esc(line) for line in plain) + '</p>')
        if not numbered and not plain and empty:
            html.append(f'<p style="font:14px sans-serif">{esc(empty)}</p>')
    return {'subject': subject, 'text': '\n'.join(lines) + '\n', 'html': '\n'.join(html)}


def email_enabled(env=None):
    env = os.environ if env is None else env
    return env.get('RECONCILIATION_EMAIL_ENABLED', '').strip().lower() in ('1', 'true', 'yes', 'on')


def send_email(email, env=None):
    """One HTTPS POST to Resend. Never raises and never returns the API key.

    Returns {'status': 'sent' | 'failed', 'to', 'provider_id', 'error'}.
    """
    outcome = send_email_once(email, env)
    outcome.pop('http_status', None)
    return outcome


def email_envelope(env=None):
    """Sender and recipients as the settings give them now: {'from': str, 'to': [str, ...]}."""
    env = os.environ if env is None else env
    return {'from': env.get('RECONCILIATION_EMAIL_FROM', '').strip() or DEFAULT_EMAIL_FROM,
            'to': [a.strip() for a in env.get('ALERT_EMAIL_TO', '').split(',') if a.strip()]}


def send_email_once(email, env=None, idempotency_key=None):
    """`send_email` for a caller that retries: the same POST, plus three things.

    An `email` that carries its own 'from' and 'to' is sent to exactly those, and the
    current settings are not consulted for them: a retry must repeat the first
    attempt's whole payload, on whichever worker and under whatever settings it runs.

    `idempotency_key` goes out as Resend's `Idempotency-Key` header. For 24 hours
    Resend answers a repeat of the same key and body with its FIRST answer and sends
    nothing again (a different body under the same key is refused with 409), so a
    retry after a lost answer cannot produce a second email.
    The outcome also carries 'http_status': the status Resend answered with, or None
    when no answer arrived (then nobody knows whether the email went out).
    'status' is 'sent' only on a 2xx answer. Never raises, never returns the API key.
    """
    env = os.environ if env is None else env
    envelope = email_envelope(env)
    sender = email.get('from') or envelope['from']
    recipients = list(email.get('to') or envelope['to'])
    outcome = {'status': 'failed', 'to': ', '.join(recipients) or None, 'provider_id': None, 'error': None,
               'http_status': None}
    key = env.get('RESEND_API_KEY', '').strip()
    if not recipients or not key:
        outcome['error'] = 'ALERT_EMAIL_TO or RESEND_API_KEY is not set'
        return outcome
    stage = 'Could not reach the email service'
    try:
        headers = {'Authorization': f'Bearer {key}'}
        if idempotency_key:
            headers['Idempotency-Key'] = idempotency_key
        response = httpx.post(RESEND_URL, timeout=20.0, headers=headers, json={
            'from': sender, 'to': recipients, 'subject': email['subject'], 'text': email['text'], 'html': email['html']})
        outcome['http_status'] = response.status_code
        stage = 'Could not read the email service answer'
        accepted = 200 <= response.status_code < 300
        try:
            body = response.json()
        except ValueError:
            body = {}
        if not isinstance(body, dict):
            body = {}
        if accepted:
            return dict(outcome, status='sent', provider_id=str(body.get('id') or '') or None)
        outcome['error'] = f'Email service answered {response.status_code}: {str(body.get("message") or "")[:200]}'
    except Exception as exc:  # the send AND reading the answer: a failed send, never a failed job; name only, never the key
        outcome.update(status='failed', provider_id=None, error=f'{stage} ({type(exc).__name__})')
    return outcome


# ---------------------------------------------------------------------------
# The nightly sequence.
# ---------------------------------------------------------------------------

def _clock(cur):
    cur.execute('SELECT clock_timestamp() AS now')
    row = cur.fetchone()
    return row['now'] if isinstance(row, dict) else row[0]


def _start_of_plant_day(day):
    return datetime.combine(day, time.min, tzinfo=PLANT_TIMEZONE)


def replay(cur, day):
    """Check one past plant day from timestamps alone. Reads only; saves nothing."""
    analysis = analyse(load_window(cur, _start_of_plant_day(day), _start_of_plant_day(day + timedelta(days=1)),
                                   reconstruct=True))
    return {'analysis': analysis, 'email': render_email(analysis), 'run_id': None, 'email_status': 'not_attempted'}


def _plan(cur, end):
    """Where a run ending at `end` starts, and what earlier runs still owe the owner.

    baseline: the latest completed run for an EARLIER plant day whose findings
    were delivered (email sent, or email switched off). Its snapshot is the
    opening balance and its end is the window start.
    undelivered: every saved run whose findings were not delivered, in any order.
    carried: the flags those runs SAVED, as saved. A flag counts as delivered
    only once a send that included it succeeded, so it is excluded only when a
    sent run for the same plant day already held the same finding.
    """
    plant_day = end.astimezone(PLANT_TIMEZONE).date() - timedelta(days=1)
    baseline = _rows(cur, """SELECT id, window_end FROM reconciliation_runs
                             WHERE job_status = 'completed' AND plant_date < %(day)s
                               AND email_status IN ('sent', 'disabled')
                             ORDER BY window_end DESC, id DESC LIMIT 1""", {'day': plant_day})
    baseline_id = baseline[0]['id'] if baseline else None
    # Every saved run not yet delivered, WHENEVER it started or was saved: delivered
    # means the run's own email went out, or a later delivered run lists it in
    # summary.acknowledged (it showed that run's saved flags). Never inferred from
    # run ids or times, so a run saved out of order cannot be skipped.
    earlier = _rows(cur, """SELECT r.id, r.plant_date, r.job_status, r.email_status, r.started_at, r.window_start
                            FROM reconciliation_runs r
                            WHERE r.plant_date <= %(day)s
                              AND NOT (r.job_status = 'completed' AND r.email_status IN ('sent', 'disabled'))
                              AND NOT EXISTS (
                                  SELECT 1 FROM reconciliation_runs d
                                  WHERE d.job_status = 'completed' AND d.email_status IN ('sent', 'disabled')
                                    AND d.summary->'acknowledged' @> to_jsonb(r.id))
                            ORDER BY r.started_at, r.id""", {'day': plant_day})
    if baseline:
        start = baseline[0]['window_end']
    else:
        # Nothing delivered yet: go back to where the EARLIEST undelivered run began.
        # A failed job saved before window bounds were recorded counts from the
        # start of the day it was checking.
        start = min([run['window_start'] or _start_of_plant_day(run['plant_date']) for run in earlier]
                    + [_start_of_plant_day(plant_day)])
    carried = _rows(cur, """
        SELECT f.run_id, r.plant_date, r.started_at AS saved_at, f.kind, f.severity, f.product_id, f.lot_id,
               f.transaction_id, f.expected_lb, f.actual_lb, f.difference_lb, f.detail->>'message' AS message
        FROM reconciliation_flags f JOIN reconciliation_runs r ON r.id = f.run_id
        WHERE f.run_id = ANY(%(ids)s::bigint[]) AND NOT EXISTS (
            SELECT 1 FROM reconciliation_flags g JOIN reconciliation_runs s ON s.id = g.run_id
            WHERE s.plant_date = r.plant_date AND s.email_status = 'sent' AND s.id <> r.id
              AND g.kind = f.kind AND g.product_id IS NOT DISTINCT FROM f.product_id
              AND g.lot_id IS NOT DISTINCT FROM f.lot_id
              AND g.transaction_id IS NOT DISTINCT FROM f.transaction_id
              AND g.actual_lb IS NOT DISTINCT FROM f.actual_lb
              AND g.difference_lb IS NOT DISTINCT FROM f.difference_lb)
        ORDER BY f.run_id, f.id""", {'ids': [run['id'] for run in earlier]}) if earlier else []
    holding = {flag['run_id'] for flag in carried}
    # Worth a line in the email: a run that still holds an undelivered finding, or an
    # earlier day whose email or job failed. Not a repeat run that found nothing new,
    # and not an earlier attempt at tonight's own check that found nothing.
    undelivered = [run for run in earlier if run['id'] in holding or (
        run['plant_date'] < plant_day
        and not (run['job_status'] == 'completed' and run['email_status'] == 'already_sent'))]
    return {
        'plant_day': plant_day, 'baseline_id': baseline_id, 'start': start,
        'acknowledged': [run['id'] for run in earlier],
        'undelivered': [{'run_id': run['id'], 'plant_date': run['plant_date'].isoformat(),
                         'job_status': run['job_status'], 'email_status': run['email_status'],
                         'started_at': _iso(run['started_at'])} for run in undelivered],
        'carried': [{key: (float(value) if key.endswith('_lb') and value is not None else _iso(value))
                     for key, value in flag.items()} for flag in carried],
    }


def save_run(cur, *, started_at, baseline_id, data, analysis, email, delivery):
    """The ONLY writes in this module: three INSERTs into the 094 tables."""
    cur.execute("SELECT nextval(pg_get_serial_sequence('reconciliation_runs', 'id')) AS id")
    row = cur.fetchone()
    run_id = row['id'] if isinstance(row, dict) else row[0]
    lot_product = {lot['id']: lot['product_id'] for lot in data['lots']}
    execute_values(cur, """INSERT INTO inventory_snapshots (taken_at, plant_date, job_run_id, lot_id, product_id, quantity_lb)
                           VALUES %s""",
                   [(data['window_end'], data['plant_date'], run_id, lot, lot_product[lot], quantity)
                    for lot, quantity in data['ending']])
    execute_values(cur, """INSERT INTO reconciliation_flags (run_id, kind, severity, product_id, lot_id, transaction_id,
                                                             expected_lb, actual_lb, difference_lb, tolerance_lb, detail)
                           VALUES %s""",
                   [(run_id, f['kind'], f['severity'], f['product_id'], f['lot_id'], f['transaction_id'],
                     f['expected_lb'], f['actual_lb'], f['difference_lb'], f['tolerance_lb'], Json(f['detail']))
                    for f in analysis['flags']])
    summary = {key: analysis[key] for key in ('mode', 'makes', 'undelivered', 'carried', 'new_count',
                                              'still_open_count', 'packs_checked')}
    summary.update(acknowledged=data.get('acknowledged') or [], email_subject=email['subject'], email_text=email['text'],
                   snapshot_lots=len(data['ending']),
                   tolerance={'floor_lb': TOLERANCE_FLOOR_LB, 'pct_of_day_movement': TOLERANCE_PCT})
    cur.execute("""INSERT INTO reconciliation_runs
                       (id, started_at, plant_date, previous_run_id, window_start, window_end, job_status, result,
                        balance_checked, entries_checked, makes_checked, lots_checked, flag_count, attention_count,
                        email_status, email_to, email_sent_at, email_error, email_provider_id, summary)
                   VALUES (%s, %s, %s, %s, %s, %s, 'completed', %s, %s, %s, %s, %s, %s, %s, %s, %s,
                           CASE WHEN %s = 'sent' THEN clock_timestamp() END, %s, %s, %s)""",
                (run_id, started_at, data['plant_date'], baseline_id, data['window_start'], data['window_end'],
                 analysis['result'], analysis['balance_checked'], analysis['entries_checked'],
                 analysis['makes_checked'], analysis['lots_checked'], len(analysis['flags']),
                 analysis['attention_count'], delivery['status'], delivery.get('to'), delivery['status'],
                 delivery.get('error'), delivery.get('provider_id'), Json(summary)))
    return run_id


def run_job(cur, *, now=None, dry_run=False, sender=None, env=None, force_email=False):
    """Snapshot, check the business day, save the flags, email, record the send.

    The opening balance is the most recent snapshot from an EARLIER plant day
    whose findings were DELIVERED (email sent, or email switched off), whatever
    its date. So a missed night or a weekend needs no special handling, running
    twice in one night never moves the baseline, and a run whose email failed or
    was not sent (a second run for a day already emailed, a manual daytime run)
    is never the baseline: the next email covers its window again and says so
    (except for a repeat run that found nothing the sent email did not include).
    The flags those runs SAVED are shown again as saved, in their own section,
    until a send succeeds: rechecking the ledger alone would lose an alarm that
    was corrected, voided or changed in the meantime.
    A second run for the same plant day saves its own snapshot and flags but
    does not email again.

    Only one run at a time: a second run that starts while another is still in
    its transaction returns {'skipped': 'already_running'} and saves nothing.
    The command takes the outer lock on a guard connection before this
    transaction exists (see RUN_LOCK_NAME), so everything read here, including
    whether tonight's email already went out, is read after the lock is held.

    dry_run=True reads the same data and returns the same email, and writes
    nothing. The caller owns the transaction (commit / rollback).
    """
    env = os.environ if env is None else env
    if not dry_run:
        cur.execute('SELECT pg_try_advisory_xact_lock(hashtext(%s)) AS held', (JOB_LOCK_NAME,))
        row = cur.fetchone()
        if not (row['held'] if isinstance(row, dict) else row[0]):
            # Another run is inside its transaction right now. Save nothing, send nothing.
            return {'analysis': None, 'email': None, 'run_id': None, 'email_status': 'not_attempted',
                    'skipped': 'already_running'}
    started_at = _clock(cur)
    end = now or started_at
    plan = _plan(cur, end)
    plant_day, baseline_id = plan['plant_day'], plan['baseline_id']
    data = load_window(cur, plan['start'], end, opening_run_id=baseline_id)
    data['undelivered'], data['carried'], data['acknowledged'] = plan['undelivered'], plan['carried'], plan['acknowledged']
    analysis = analyse(data)
    email = render_email(analysis)
    outcome = {'analysis': analysis, 'email': email, 'run_id': None, 'email_status': 'not_attempted'}
    if dry_run:
        return outcome
    if not email_enabled(env):
        delivery = {'status': 'disabled'}
    else:
        cur.execute("SELECT 1 FROM reconciliation_runs WHERE plant_date = %s AND email_status = 'sent' LIMIT 1",
                    (plant_day,))
        if cur.fetchone() is not None and not force_email:
            delivery = {'status': 'already_sent'}
        else:
            try:
                delivery = (sender or send_email)(email, env)
            except Exception as exc:  # the run and its flags are saved whatever the email step does
                delivery = {'status': 'failed', 'error': f'Email step failed ({type(exc).__name__})'}
    outcome['run_id'] = save_run(cur, started_at=started_at, baseline_id=baseline_id, data=data,
                                 analysis=analysis, email=email, delivery=delivery)
    outcome['email_status'], outcome['email_error'] = delivery['status'], delivery.get('error')
    return outcome


def record_failed_run(cur, error_name, now=None):
    """Best-effort note that tonight's job failed (job_status is separate from the result).

    The window the job was attempting is saved with it, so the next run knows
    where the unchecked period begins even when nothing was ever delivered.
    """
    end = now or _clock(cur)
    plant_day = end.astimezone(PLANT_TIMEZONE).date() - timedelta(days=1)
    start = _start_of_plant_day(plant_day)
    cur.execute('SAVEPOINT reconciliation_failed_run')
    try:
        start = _plan(cur, end)['start']
    except Exception:  # the note matters more than the exact bound; the day's start is the safe fallback
        cur.execute('ROLLBACK TO SAVEPOINT reconciliation_failed_run')
    cur.execute("""INSERT INTO reconciliation_runs (started_at, plant_date, window_start, window_end, job_status,
                                                    job_error, email_status)
                   VALUES (%s, %s, %s, %s, 'failed', %s, 'not_attempted')""",
                (end, plant_day, start, end, error_name[:200]))


# ---------------------------------------------------------------------------
# Three read-only endpoints. Owner and office (and the master key); never in
# either GPT schema (include_in_schema=False; the office schema is at 30/30).
# ---------------------------------------------------------------------------

def _fail(status, code, message):
    raise HTTPException(status_code=status, detail={'error_code': code, 'message': message})


def _require(api, request, *, owner_only=False):
    role = permissions.role_of(api._actor_identity(request))
    allowed = {permissions.OWNER, permissions.SELECTED_OWNER, permissions.LEGACY_LEDGER}
    if not owner_only:
        allowed.add(permissions.OFFICE)
    if role not in allowed:
        _fail(403, 'ROLE_NOT_ALLOWED',
              'Only Michael can run the preview.' if owner_only
              else 'The reconciliation results are for the owner and the office.')


def _ready(cur):
    if not migration_applied(cur):
        _fail(503, 'RECONCILIATION_UNAVAILABLE', 'The daily reconciliation is not switched on yet.')


_RUN_COLUMNS = """id, started_at, finished_at, plant_date, previous_run_id, window_start, window_end, job_status,
                  job_error, result, balance_checked, entries_checked, makes_checked, lots_checked, flag_count,
                  attention_count, email_status, email_to, email_sent_at, email_error"""


def register_routes(app, api):
    @app.get('/verification/reconciliation/runs', include_in_schema=False)
    def reconciliation_runs(request: Request, limit: int = 30, _: bool = Depends(api.verify_api_key)):
        _require(api, request)
        with api.get_transaction() as cur:
            _ready(cur)
            cur.execute(f'SELECT {_RUN_COLUMNS} FROM reconciliation_runs ORDER BY id DESC LIMIT %s',
                        (max(1, min(limit, 200)),))
            return {'runs': [dict(row) for row in cur.fetchall()]}

    @app.get('/verification/reconciliation/runs/{run_id}', include_in_schema=False)
    def reconciliation_run(run_id: int, request: Request, _: bool = Depends(api.verify_api_key)):
        _require(api, request)
        with api.get_transaction() as cur:
            _ready(cur)
            cur.execute(f'SELECT {_RUN_COLUMNS}, summary FROM reconciliation_runs WHERE id = %s', (run_id,))
            run = cur.fetchone()
            if run is None:
                _fail(404, 'RUN_NOT_FOUND', f'No reconciliation run {run_id}.')
            cur.execute("""SELECT id, kind, severity, product_id, lot_id, transaction_id, expected_lb, actual_lb,
                                  difference_lb, tolerance_lb, detail, created_at
                           FROM reconciliation_flags WHERE run_id = %s ORDER BY id""", (run_id,))
            return {'run': dict(run), 'flags': [dict(row) for row in cur.fetchall()]}

    @app.get('/verification/reconciliation/preview', include_in_schema=False)
    def reconciliation_preview(request: Request, _: bool = Depends(api.verify_api_key)):
        """Tonight's check against the latest snapshot, as of now. Saves nothing, sends nothing."""
        _require(api, request, owner_only=True)
        with api.get_transaction() as cur:
            cur.execute('SET TRANSACTION READ ONLY')    # this transaction only; never a session setting
            _ready(cur)
            outcome = run_job(cur, dry_run=True)
            return {'saved': False, 'analysis': outcome['analysis'], 'email': outcome['email']}
