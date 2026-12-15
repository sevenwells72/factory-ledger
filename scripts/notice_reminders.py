#!/usr/bin/env python3
"""Daily notice reminders (migration 109): 8 AM New York time, Monday to Friday.

Owner, 2026-12-11: a reminder repeats every weekday morning until its cause is
settled (the first rule, "purchase request still not ordered", comes with
purchase requests). This script runs every registered rule once per plant day
(`person_notices.run_reminders`), then sends the emails it created.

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

import psycopg2
from psycopg2.extras import RealDictCursor

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import permissions  # noqa: E402
import person_notices  # noqa: E402
sys.path.insert(0, str(Path(__file__).resolve().parent))
from exceptions_sweep import guarded_database_url  # noqa: E402


def main(argv=None):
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
        counts = person_notices.run_reminders(None, cur, today)   # None: no web sender; sent below
    print(f'Reminders for {today}: ' + (', '.join(f'{k} {v}' for k, v in counts.items()) or 'no rules'))
    result = person_notices.deliver(transaction)
    print(f'Notice emails: {result["status"]} ({result["count"]})')
    return 0


if __name__ == '__main__':
    try:
        sys.exit(main())
    except Exception as exc:
        # Never print a DSN or credential-bearing driver error.
        print(f'Notice reminders failed ({type(exc).__name__})', file=sys.stderr)
        sys.exit(1)
