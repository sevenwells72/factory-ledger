"""Yashan season dates (migration 106; cards 02.5-06 and 02.5-08, build list B04/B25).

Michael sets each year when the Yashan season starts and ends (owner, 2026-12-08:
this season ends Apr 20, 2027; the next starts Sep 25, 2027). In season, from a
start date up to (not including) its end date, a Sunshine/Setton/extra-kosher
batch must use Yashan (extra-kosher) oats (`kosher_oats`). On and after the end
date, until the next start, regular oats are usable for those batches too; they
still draw Yashan oats first.

Dates are never edited in place: `set_seasons` marks the current rows replaced
(who, when) and writes the new ones, so every past setting stays on record.
Before 106's marker the rule applies all year (as with migration 101 alone).
The caller owns the transaction.
"""
from contextlib import contextmanager
from contextvars import ContextVar
from datetime import date, datetime
from typing import List, Optional
from zoneinfo import ZoneInfo

from fastapi import Depends, HTTPException, Request
from pydantic import BaseModel, Field, field_validator

import kosher_tiers as a12

MARKER = '106_yashan_seasons'
# Read-only status for every signed-in person; PUT is Michael's (owner keys reach every route).
ROUTES = frozenset({('GET', '/kosher/yashan-seasons')})
MIN_NOTE = 5


def active(cur):
    cur.execute('SELECT 1 FROM migration_markers WHERE name=%s', (MARKER,))
    return cur.fetchone() is not None


def lock_for_posting(cur):
    """Keep one season setting from commit validation through the final hold
    check. SHARE allows concurrent postings, but conflicts with set_seasons'
    SHARE ROW EXCLUSIVE lock. Off before the marker/table exists."""
    if active(cur):
        cur.execute('LOCK TABLE yashan_seasons IN SHARE MODE')


def today(cur):
    cur.execute("SELECT (clock_timestamp() AT TIME ZONE 'America/New_York')::date AS d")
    return cur.fetchone()['d']


def current(cur):
    cur.execute('''SELECT s.id,s.starts_on,s.ends_on,s.note,s.set_at,a.name AS set_by
                   FROM yashan_seasons s LEFT JOIN actors a ON a.id=s.set_by_actor_id
                   WHERE s.replaced_at IS NULL ORDER BY s.starts_on''')
    return [dict(r) for r in cur.fetchall()]


PLANT_TZ = ZoneInfo('America/New_York')
# The plant date of the make/pack being drafted or posted (review of PR 264): an entry
# may be back-dated up to 14 days, and the season is judged on the day the batch was
# made, not the day it is typed in. Set per request (`entry_date`); posting checks pass
# the transaction's business_date explicitly.
_ENTRY_DATE = ContextVar('yashan_entry_date', default=None)


def plant_date(value):
    """Plant (New York) date of an occurred_at value; a naive value is plant time."""
    if isinstance(value, str):
        value = datetime.fromisoformat(value)
    if isinstance(value, datetime):
        return value.date() if value.tzinfo is None else value.astimezone(PLANT_TZ).date()
    return value


@contextmanager
def entry_date(value):
    token = _ENTRY_DATE.set(plant_date(value) if value else None)
    try:
        yield
    finally:
        _ENTRY_DATE.reset(token)


def set_entry_date(value):
    """For a route handler: the var lives in the request's own copied context."""
    _ENTRY_DATE.set(plant_date(value) if value else None)


def in_season(cur, on=None):
    """True when the kosher oats rule applies on this plant date: `on`, else the
    entry being drafted (`entry_date`), else today."""
    if not active(cur):
        return True
    on = on or _ENTRY_DATE.get() or today(cur)
    cur.execute('''SELECT 1 FROM yashan_seasons WHERE replaced_at IS NULL AND starts_on<=%s
                     AND (ends_on IS NULL OR %s<ends_on) LIMIT 1''', (on, on))
    return cur.fetchone() is not None


def status(cur):
    if not active(cur):
        return {'available': False, 'in_season': True,
                'message': 'Yoshon season dates are not switched on yet; the Yoshon oats rule applies all year.'}
    on = today(cur)
    seasons = current(cur)
    inside = in_season(cur, on)
    upcoming = next((s for s in seasons if s['starts_on'] > on), None)
    running = next((s for s in seasons if s['starts_on'] <= on and (s['ends_on'] is None or on < s['ends_on'])), None)
    if inside:
        message = ('In Yoshon season: Sunshine and Setton batches need Yoshon oats'
                   + (f' until {running["ends_on"]:%b %-d, %Y}.' if running and running['ends_on'] else '.'))
    else:
        message = ('Out of Yoshon season: regular oats may be used for Sunshine and Setton batches'
                   + (f' until {upcoming["starts_on"]:%b %-d, %Y}.' if upcoming else '.'))
    return {'available': True, 'today': on, 'in_season': inside, 'seasons': seasons, 'message': message}


class Season(BaseModel):
    starts_on: date
    ends_on: Optional[date] = None


class SeasonsRequest(BaseModel):
    seasons: List[Season] = Field(min_length=1, max_length=20)
    note: str = Field(min_length=1, max_length=1000)

    @field_validator('note')
    @classmethod
    def typed(cls, value):
        value = ' '.join(value.split())
        if len(value) < MIN_NOTE:
            raise ValueError(f'type why the dates change (at least {MIN_NOTE} characters)')
        return value


def _fail(status_code, code, message):
    raise HTTPException(status_code, {'error_code': code, 'message': message})


def set_seasons(cur, identity, seasons, note):
    """Michael only: replace the current season dates with these."""
    if not active(cur):
        _fail(503, 'YASHAN_SEASONS_UNAVAILABLE', 'Yoshon season dates are not switched on yet. Nothing changed.')
    owner = a12.owner(cur, identity)
    if not owner or owner.get('id') is None:
        _fail(403, 'OWNER_REQUIRED', 'Only Michael, signed in on his own account, sets the Yoshon season dates. Nothing changed.')
    ordered = sorted(seasons, key=lambda s: s.starts_on)
    for i, season in enumerate(ordered):
        if season.ends_on is not None and season.ends_on <= season.starts_on:
            _fail(422, 'SEASON_DATES_INVALID', f'The season starting {season.starts_on} must end after it starts. Nothing changed.')
        later = ordered[i + 1] if i + 1 < len(ordered) else None
        if later and (season.ends_on is None or season.ends_on > later.starts_on):
            _fail(422, 'SEASONS_OVERLAP', f'The season starting {season.starts_on} must end before the next one '
                                          f'starts ({later.starts_on}). Only the last season may have no end. Nothing changed.')
    cur.execute('LOCK TABLE yashan_seasons IN SHARE ROW EXCLUSIVE MODE')
    cur.execute('''UPDATE yashan_seasons SET replaced_at=clock_timestamp(),replaced_by_actor_id=%s
                   WHERE replaced_at IS NULL''', (owner['id'],))
    for season in ordered:
        cur.execute('INSERT INTO yashan_seasons(starts_on,ends_on,note,set_by_actor_id) VALUES (%s,%s,%s,%s)',
                    (season.starts_on, season.ends_on, note, owner['id']))
    return status(cur)


def register_routes(app, api):
    @app.get('/kosher/yashan-seasons')
    def get_yashan_seasons(_: bool = Depends(api.verify_api_key)):
        with api.get_transaction() as cur:
            return status(cur)

    @app.put('/kosher/yashan-seasons')
    def put_yashan_seasons(req: SeasonsRequest, request: Request, _: bool = Depends(api.verify_api_key)):
        with api.get_transaction() as cur:
            return set_seasons(cur, api._actor_identity(request), req.seasons, req.note)
