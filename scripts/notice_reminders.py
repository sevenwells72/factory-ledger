#!/usr/bin/env python3
"""Daily notice reminders (migration 109): 8 AM New York time, Monday to Friday.

Owner, 2026-12-11: a reminder repeats every weekday morning until its cause is
settled ("purchase request still not ordered" comes with purchase requests).
Owner, 2026-12-11 and 2026-12-16: while a purchase request is still not ordered,
Luz and Michael are reminded every weekday at 8 AM (`purchase_requests.reminders`,
migration 114; nothing before its marker).
Owner, 2026-12-15: every Monday, one short email with a link to last week's page
goes to Michael only (`weekly_view.monday_notice`).
Owner, 2026-12-16: Luz is reminded every weekday about orders still Ready to ship
after 3 working days (`order_notices.ready_reminders`).
Card B66: Luz is told once per order and shortage when an open order cannot be filled
in full by its date wanted (`order_notices.short_by_date_reminders`). Owner, 2026-12-17
(issue 410): the first run after release is one combined email with every short order;
after that one email per order, again every 14 days while the shortage lasts. This script runs every
rule once per plant day (`person_notices.run_reminders`), then sends the emails
it created.

Meant for a Railway cron service that runs at 12:00 and 13:00 UTC on weekdays
(`0 12,13 * * 1-5`): the script itself only acts when it is 8 AM in New York,
so one of the two runs does the work in both winter and summer time, and a
second run the same day adds nothing (each reminder is keyed by its date).
`--force` skips the clock check (manual runs, staging checks).

Same database guard as scripts/exceptions_sweep.py. Never schedules itself.
Explicit operation, never run by app startup.
"""
import argparse
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
import sys
import time

import psycopg2
from psycopg2.extras import RealDictCursor

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import order_notices  # noqa: E402
import order_drafts  # noqa: E402
import permissions  # noqa: E402
import person_notices  # noqa: E402
import purchase_requests  # noqa: E402
import ready_short  # noqa: E402
import weekly_view  # noqa: E402
sys.path.insert(0, str(Path(__file__).resolve().parent))
from exceptions_sweep import guarded_database_url  # noqa: E402

# Monday's link to the weekly view lives here, not in person_notices: that module knows no page.
WEEKLY_RULE = ('weekly_view', weekly_view.monday_notice)
# Purchase requests still not ordered (migration 114): kept here for the same reason.
PURCHASE_RULE = ('purchase_requests', purchase_requests.reminders)
# Orders still Ready after 3 working days: kept here for the same reason.
DRAFT_RULE = ('unfinished_orders', order_drafts.reminders)
READY_RULE = ('ready_waiting', order_notices.ready_reminders)
# Door notices (owner, 2026-12-18) that could not be written when the shortage was confirmed.
DOOR_RULE = ('short_at_door', ready_short.door_reminders)


def short_by_date(cur, today):
    """Orders that cannot be filled in full by their date. The count lives in main.py (the same one
    the orders screen reads), so it is loaded here, only for this rule. A fault in this rule is
    logged and leaves the other reminders as they are."""
    try:
        cur.execute('SAVEPOINT short_by_date_sp')
        import main as api
        found = order_notices.short_by_date_reminders(api, cur, today)
        cur.execute('RELEASE SAVEPOINT short_by_date_sp')
        return found
    except Exception as exc:
        # Never print a DSN or credential-bearing driver error.
        print(f'Short-by-date reminders failed ({type(exc).__name__})', file=sys.stderr)
        cur.execute('ROLLBACK TO SAVEPOINT short_by_date_sp')
        cur.execute('RELEASE SAVEPOINT short_by_date_sp')
        return []


SHORT_RULE = ('order_short_by_date', short_by_date)


def main(argv=None, pauses=(0, 45, 90), sleep=time.sleep):
    parser = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    parser.add_argument('--force', action='store_true', help='run even when it is not 8 AM on a weekday in New York')
    args = parser.parse_args(argv)
    now = datetime.now(timezone.utc)
    if not args.force and not person_notices.reminder_time(now):
        print('Not 8 AM on a weekday in New York; nothing to do')
        return 0
    url = guarded_database_url()

    @contextmanager
    def transaction():
        conn = psycopg2.connect(url)
        try:
            with conn, conn.cursor(cursor_factory=RealDictCursor) as cur:
                cur.execute("SET LOCAL lock_timeout='5s'")
                cur.execute("SET LOCAL statement_timeout='60s'")
                yield cur
        finally:
            conn.close()

    today = now.astimezone(permissions.PLANT_TIMEZONE).date()
    with transaction() as cur:
        counts = person_notices.run_reminders(None, cur, today,   # None: no web sender; sent below
                                              [*person_notices.REMINDER_RULES, WEEKLY_RULE, PURCHASE_RULE, READY_RULE, DRAFT_RULE,
                                               SHORT_RULE, DOOR_RULE])
    print(f'Reminders for {today}: ' + (', '.join(f'{k} {v}' for k, v in counts.items()) or 'no rules'))
    for pause in pauses:            # an email the service did not take is tried again this morning; after
        sleep(pause)                # that the nightly job (scripts/exceptions_sweep.py) keeps trying
        result = person_notices.deliver(transaction)
        print(f'Notice emails: {result["status"]} ({result["count"]})')
        if result['status'] not in ('failed', 'error'):
            break
    return 0


if __name__ == '__main__':
    try:
        sys.exit(main())
    except Exception as exc:
        # Never print a DSN or credential-bearing driver error.
        print(f'Notice reminders failed ({type(exc).__name__})', file=sys.stderr)
        sys.exit(1)
