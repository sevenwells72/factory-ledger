"""Notices for each person (migration 109; plan pull request 1, owner 2026-12-09 to 2026-12-14).

A notice is one message to one of the three people who get them: Michael, Luz
and Arturo (Miriam gets none). Every notice is kept in that person's notices
list inside FL, and emailed to them right away, at any hour, when they have an
address:

* Michael: the address that already gets his hold emails (ALERT_EMAIL_TO on the
  service that sends; no address is stored).
* Luz: the address in `notice_people`.
* Arturo: no email. His notices are in his list only.

Recording a notice never gets in the way of the save that causes it:
`notify` runs inside a SAVEPOINT in the caller's transaction, swallows and logs
any failure, and returns the notice ids (or []). The email goes out afterwards,
on its own connections, with the same one-copy-only rules as the large-correction
emails (adjustment_alerts.py): a fixed idempotency key per notice, the whole
email (sender, recipients, text) fixed at the first attempt, retries that never
send a second copy, and 'unconfirmed' (left for a person to check) when Resend
never answered within 23 hours. The web process tries a few times right after
the notice; the nightly job (scripts/exceptions_sweep.py) sends whatever is
still pending.

Michael's existing emails (large correction, kosher override, wrong-oats hold,
kosher approval) keep coming from adjustment_alerts exactly as before; a copy of
each also appears in his notices list (`mirror_alert`, email_status 'none').

Daily reminders: `run_reminders` runs every registered rule once per plant day
(scripts/notice_reminders.py, meant for a cron at 8 AM New York, Monday to
Friday). No rule is registered yet: purchase requests add the first one.

Off until migration 109's marker exists: `notify` records nothing and the
routes answer "not switched on yet".
"""
import json
import logging
import os
import threading
import time
import uuid
from datetime import datetime
from html import escape
from typing import Literal, Optional

from fastapi import Depends, HTTPException, Query, Request
from pydantic import BaseModel

import permissions
import reconciliation

logger = logging.getLogger(__name__)

MARKER = '109_person_notices'
PEOPLE = ('Michael', 'Luz', 'Arturo')
_ROLES = {'Michael': 'owner', 'Luz': 'office', 'Arturo': 'floor'}
DEFAULT_DASHBOARD_URL = 'https://cns-factory-ledger.netlify.app'

RETRY_DELAYS = (5, 60, 300, 900)    # seconds between the web process's passes after a notice
CLAIM_COOLDOWN = '30 seconds'
CONFIRM_WINDOW = '23 hours'         # Resend keeps an Idempotency-Key for 24 hours
NO_ADDRESS_COOLDOWN = '10 minutes'
BATCH = 25
UNCONFIRMED_ERROR = ('No answer confirmed this email within 23 hours of the first attempt. It was not sent again, '
                     'so the person cannot get it twice; check whether it arrived.')

REMINDER_HOUR = 8                   # 8 AM New York, Monday to Friday (owner, 2026-12-11)
REMINDER_RULES = []                 # [(name, rule(cur, plant_date) -> [notice dict, ...])]
# Records kept in the notices table that are not notices to read: never emailed, never in a person's
# list or unread count. `order_short_told`: this order was in Luz's combined first notice about
# orders short by their date (order_notices._first_short_notices).
HIDDEN_KINDS = ('order_short_told',)

ROUTES = frozenset({
    ('GET', '/notices'),
    ('GET', '/notices/count'),
    ('POST', '/notices/{notice_id}/read'),
    ('POST', '/notices/read-all'),
    ('POST', '/notices/test'),
    ('GET', '/notices/office-contact'),
    ('POST', '/notices/office-contact'),
})

_worker = {'lock': threading.Lock(), 'thread': None, 'again': False}


def active(cur):
    cur.execute('SELECT 1 FROM migration_markers WHERE name=%s', (MARKER,))
    return cur.fetchone() is not None


# ---------------------------------------------------------------------------
# 1. Who a notice goes to
# ---------------------------------------------------------------------------
def recipient_actor(cur, name):
    """The actor behind a name button: the person_choices row first (the record the name
    screen signs that person in as); without exactly one, an active actor of that role
    with that name; for Michael, the owner. None when nobody fits."""
    cur.execute("SELECT to_regclass('public.person_choices') AS t")
    if cur.fetchone()['t']:
        cur.execute('SELECT actor_id FROM person_choices WHERE display_name=%s ORDER BY sort_order', (name,))
        rows = cur.fetchall()
        if len(rows) == 1:
            return rows[0]['actor_id']
    cur.execute('SELECT id FROM actors WHERE active AND role=%s AND lower(name)=lower(%s) ORDER BY id LIMIT 1',
                (_ROLES[name], name))
    row = cur.fetchone()
    if row:
        return row['id']
    return permissions.owner_actor_id(cur) if name == 'Michael' else None


def emails_to(cur, name):
    """True when this person gets notices by email (an address, or Michael's alert setting)."""
    cur.execute('SELECT email,use_alert_email_to FROM notice_people WHERE display_name=%s', (name,))
    row = cur.fetchone()
    return bool(row and (row['email'] or row['use_alert_email_to']))


def name_of(cur, actor_id):
    """Which of the three name buttons this actor is, or None."""
    if actor_id is None:
        return None
    for name in PEOPLE:
        if recipient_actor(cur, name) == actor_id:
            return name
    return None


# ---------------------------------------------------------------------------
# 2. Recording a notice (caller's transaction). Never raises.
# ---------------------------------------------------------------------------
def notify(api, cur, *, to, kind, source_key, subject, body, subject_es=None, body_es=None, link=None, email=True, body_limit=8000):
    """Record one notice for each named person. Returns the new notice ids.

    `to`: names from PEOPLE. `source_key` identifies what the notice is about: the
    same person never gets two notices with the same key (a replayed save does not
    notify twice). `link`: a dashboard page relative to the site, e.g.
    'receipt.html?number=RCV-261215-001'. `email=False` keeps it in the list only."""
    names = [n for n in dict.fromkeys(to or ()) if n in PEOPLE]
    if not names:
        return []
    try:
        cur.execute('SAVEPOINT person_notice_sp')
    except Exception:
        logger.exception('PERSON_NOTICE_FAILED kind=%s (save preserved)', kind)
        return []
    ids, pending = [], False
    try:
        if active(cur):
            for name in names:
                actor_id = recipient_actor(cur, name)
                if actor_id is None:
                    logger.warning('PERSON_NOTICE no actor for %s kind=%s source=%s', name, kind, source_key)
                    continue
                status = 'pending' if email and emails_to(cur, name) else 'none'
                cur.execute('''INSERT INTO notices(recipient_actor_id,recipient_name,kind,source_key,subject,body,
                                                   subject_es,body_es,link,email_status)
                               VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s)
                               ON CONFLICT (recipient_actor_id,source_key) DO NOTHING RETURNING id''',
                            (actor_id, name, kind, source_key[:200], subject[:300], body[:body_limit],
                             subject_es[:300] if subject_es else None, body_es[:body_limit] if body_es else None,
                             link, status))
                row = cur.fetchone()
                if row:
                    ids.append(row['id'])
                    pending = pending or status == 'pending'
        cur.execute('RELEASE SAVEPOINT person_notice_sp')
    except Exception:
        logger.exception('PERSON_NOTICE_FAILED kind=%s source=%s (save preserved)', kind, source_key)
        try:
            cur.execute('ROLLBACK TO SAVEPOINT person_notice_sp')
            cur.execute('RELEASE SAVEPOINT person_notice_sp')
        except Exception:
            logger.exception('PERSON_NOTICE_FAILED could not restore the savepoint, kind=%s', kind)
        return []
    if ids:
        logger.info('PERSON_NOTICE recorded kind=%s ids=%s', kind, ids)
    if pending and api is not None:      # api None: the caller sends afterwards itself (scripts)
        try:
            kick(api)
        except Exception:
            logger.exception('PERSON_NOTICE could not start the sender; the nightly job will send it')
    return ids


def _relative(link, env=None):
    """A dashboard link without the site's address, so the list works on staging too."""
    if not link:
        return None
    env = os.environ if env is None else env
    base = (env.get('DASHBOARD_URL', '').strip() or DEFAULT_DASHBOARD_URL).rstrip('/') + '/'
    if link.startswith(base):
        return link[len(base):]
    return None if ':' in link.split('/')[0] else link.lstrip('/')


def _mirror_kind(kind):
    """The kind of Michael's copy: 101's 'large_adjustment' (or none) is a large correction."""
    return 'large_correction' if kind in (None, '', 'large_adjustment') else kind


def mirror_alert(api, cur, alert):
    """Copy one of Michael's existing alert emails into his notices list (no second email).

    `alert`: {'kind', 'transaction_id' or 'ticket_id', 'action', 'lb'} as adjustment_alerts
    queued it. Uses the same text as that email, built now from the same ledger rows."""
    if not active_safe(cur):
        return []
    import adjustment_alerts
    kind = _mirror_kind(alert.get('kind'))
    ref = alert.get('transaction_id') if alert.get('transaction_id') is not None else alert.get('ticket_id')
    subject, body, link = None, None, None
    try:
        cur.execute('SAVEPOINT person_notice_mirror_sp')
        item = adjustment_alerts.facts(cur, alert)
        if item:
            email = adjustment_alerts.compose(item)
            subject, body = email['subject'], email['text']
            link = _relative(item.get('receipt_link') or item.get('approve_link'))
        cur.execute('RELEASE SAVEPOINT person_notice_mirror_sp')
    except Exception:
        logger.exception('PERSON_NOTICE mirror text failed kind=%s ref=%s; a short notice is recorded', kind, ref)
        try:
            cur.execute('ROLLBACK TO SAVEPOINT person_notice_mirror_sp')
            cur.execute('RELEASE SAVEPOINT person_notice_mirror_sp')
        except Exception:
            logger.exception('PERSON_NOTICE mirror could not restore the savepoint')
            return []
    titles = {'large_correction': 'Large inventory adjustment', 'kosher_override': 'Kosher override',
              'kosher_oats_hold': 'On hold, wrong oats', 'kosher_hold': 'Waiting for your kosher approval'}
    subject = subject or titles.get(kind, 'Factory Ledger alert')
    body = body or 'You were emailed about this too. Open the receipt in Factory Ledger for the details.'
    return notify(api, cur, to=['Michael'], kind=f'alert_{kind}', source_key=f'alert:{kind}:{ref}',
                  subject=subject, body=body, link=link, email=False)


def refresh_alert_mirror(api, cur, transaction_id):
    """Rebuild the copy in Michael's list once the correction photo is linked to the posting.

    The posting core queues the alert (and its copy) before the ticket links the photo, so the
    first copy would say no photo was attached. The email itself is composed at send time and
    is not affected. Never raises; changes nothing when there is no copy."""
    if transaction_id is None or not active_safe(cur):
        return False
    import adjustment_alerts
    try:
        cur.execute('SAVEPOINT person_notice_refresh_sp')
        # Only the large-correction alert mentions the photo. Migration 101 names that kind
        # 'large_adjustment' in adjustment_alerts; its copy in the list is 'large_correction'.
        cur.execute("""SELECT * FROM adjustment_alerts WHERE transaction_id = %s
                       AND coalesce(to_jsonb(adjustment_alerts)->>'kind', 'large_adjustment') = 'large_adjustment'
                       ORDER BY id LIMIT 1""", (transaction_id,))
        row = cur.fetchone()
        changed = False
        if row:
            alert = {'kind': None, 'transaction_id': transaction_id, 'action': row['action'], 'lb': row['lb']}
            kind = 'large_correction'
            item = adjustment_alerts.facts(cur, alert)
            if item:
                email = adjustment_alerts.compose(item)
                cur.execute("""UPDATE notices SET subject = %s, body = %s
                               WHERE source_key = %s AND kind = %s AND email_status = 'none'""",
                            (email['subject'][:300], email['text'][:8000], f'alert:{kind}:{transaction_id}', f'alert_{kind}'))
                changed = cur.rowcount > 0
        cur.execute('RELEASE SAVEPOINT person_notice_refresh_sp')
        return changed
    except Exception:
        logger.exception('PERSON_NOTICE mirror refresh failed transaction=%s (save preserved)', transaction_id)
        try:
            cur.execute('ROLLBACK TO SAVEPOINT person_notice_refresh_sp')
            cur.execute('RELEASE SAVEPOINT person_notice_refresh_sp')
        except Exception:
            logger.exception('PERSON_NOTICE mirror refresh could not restore the savepoint')
        return False


def active_safe(cur):
    try:
        cur.execute('SAVEPOINT person_notice_probe_sp')
        on = active(cur)
        cur.execute('RELEASE SAVEPOINT person_notice_probe_sp')
        return on
    except Exception:
        try:
            cur.execute('ROLLBACK TO SAVEPOINT person_notice_probe_sp')
            cur.execute('RELEASE SAVEPOINT person_notice_probe_sp')
        except Exception:
            pass
        return False


# ---------------------------------------------------------------------------
# 3. The email: built once, at the first attempt
# ---------------------------------------------------------------------------
def compose(notice, env=None):
    env = os.environ if env is None else env
    stage = env.get('ENVIRONMENT', '').strip().lower()
    tag = '' if stage in ('', 'production') else f'[{stage}] '
    base = (env.get('DASHBOARD_URL', '').strip() or DEFAULT_DASHBOARD_URL).rstrip('/')
    link = f'{base}/{notice["link"]}' if notice.get('link') else None
    footer = 'This notice is also in your notices list in Factory Ledger.'
    lines = [notice['body'], '']
    if link:
        lines += [f'Open: {link}', '']
    lines.append(footer)
    html = ''.join(f'<p style="font:14px sans-serif">{escape(p)}</p>\n' for p in notice['body'].split('\n\n') if p.strip())
    if link:
        html += f'<p style="font:14px sans-serif"><a href="{escape(link, quote=True)}">Open in Factory Ledger</a></p>\n'
    html += f'<p style="font:12px sans-serif;color:#555">{escape(footer)}</p>'
    return {'subject': tag + notice['subject'], 'text': '\n'.join(lines) + '\n', 'html': html}


def configured(env=None):
    env = os.environ if env is None else env
    return bool(env.get('RESEND_API_KEY', '').strip())


def _recipients(cur, name, env):
    env = os.environ if env is None else env
    cur.execute('SELECT email,use_alert_email_to FROM notice_people WHERE display_name=%s', (name,))
    row = cur.fetchone()
    if not row:
        return []
    if row['email']:
        return [row['email']]
    if row['use_alert_email_to']:
        return [a.strip() for a in env.get('ALERT_EMAIL_TO', '').split(',') if a.strip()]
    return []


def _claim(transaction, env):
    """Start one send attempt on the next due notice, in its own transaction (see adjustment_alerts._claim)."""
    with transaction() as cur:
        cur.execute("""SELECT id, recipient_name, subject, body, link, idempotency_key, message, unconfirmed_since,
                              (unconfirmed_since IS NOT NULL
                               AND unconfirmed_since <= clock_timestamp() - %s::interval) AS lapsed
                       FROM notices
                       WHERE email_status = 'pending' AND (last_attempt_at IS NULL
                             OR last_attempt_at < clock_timestamp() - %s::interval)
                       ORDER BY id LIMIT 1 FOR UPDATE SKIP LOCKED""", (CONFIRM_WINDOW, CLAIM_COOLDOWN))
        notice = cur.fetchone()
        if notice is None:
            return None
        if notice['lapsed']:
            cur.execute("""UPDATE notices SET email_status = 'unconfirmed', last_attempt_at = clock_timestamp(),
                               last_error = %s WHERE id = %s""", (UNCONFIRMED_ERROR, notice['id']))
            logger.error('PERSON_NOTICE_EMAIL unconfirmed notice=%s: not sent again, check by hand', notice['id'])
            return {'id': notice['id'], 'unconfirmed': True, 'error': UNCONFIRMED_ERROR}
        message = notice['message']
        if message is None:
            to = _recipients(cur, notice['recipient_name'], env)
            if not to:
                # This service has no address for the person (Michael's comes from ALERT_EMAIL_TO):
                # nothing is attempted; another pass, or the nightly job, may have it.
                error = f'No email address for {notice["recipient_name"]} on this service'
                cur.execute("""UPDATE notices SET last_error = %s,
                                   last_attempt_at = clock_timestamp() + %s::interval - %s::interval
                               WHERE id = %s""", (error, NO_ADDRESS_COOLDOWN, CLAIM_COOLDOWN, notice['id']))
                return {'id': notice['id'], 'error': error}
            message = {'from': reconciliation.email_envelope(env)['from'], 'to': to, **compose(notice, env)}
        cur.execute("""UPDATE notices SET attempts = attempts + 1, last_attempt_at = clock_timestamp(),
                           message = %s::jsonb, unconfirmed_since = COALESCE(unconfirmed_since, clock_timestamp())
                       WHERE id = %s RETURNING attempts""", (json.dumps(message), notice['id']))
        return {'id': notice['id'], 'key': notice['idempotency_key'], 'message': message,
                'attempt': cur.fetchone()['attempts'], 'fresh': notice['unconfirmed_since'] is None}


def _record(transaction, claim, outcome):
    answered = outcome.get('http_status')
    with transaction() as cur:
        if outcome.get('status') == 'sent':
            cur.execute("""UPDATE notices SET email_status = 'sent', sent_at = clock_timestamp(), email_to = %s,
                               provider_id = %s, last_error = NULL, unconfirmed_since = NULL
                           WHERE id = %s AND email_status <> 'sent'""",
                        (outcome.get('to'), outcome.get('provider_id'), claim['id']))
            return 'sent'
        refused = answered is not None and 400 <= int(answered) < 500
        cur.execute("""UPDATE notices SET last_error = %s,
                           unconfirmed_since = CASE WHEN %s AND attempts = %s THEN NULL ELSE unconfirmed_since END
                       WHERE id = %s AND email_status = 'pending'""",
                    ((outcome.get('error') or 'send failed')[:500], bool(refused and claim['fresh']), claim['attempt'],
                     claim['id']))
        return 'refused' if refused else 'unanswered'


def deliver(transaction, env=None, send=None):
    """One pass: send each due notice's one email and record the result. Never raises.

    Same contract as adjustment_alerts.deliver: status is unavailable | not_configured |
    nothing_pending | sent | failed | error."""
    send = send or reconciliation.send_email_once
    env = os.environ if env is None else env      # callers in production pass no env
    ids, sent, unconfirmed, unanswered, error, in_flight = [], [], [], 0, None, False
    try:
        if not configured(env):
            return {'status': 'not_configured', 'count': 0}
        with transaction() as cur:
            cur.execute("SELECT to_regclass('public.notices') AS relation")
            if cur.fetchone()['relation'] is None:
                return {'status': 'unavailable', 'count': 0}
        for _ in range(BATCH):
            claim = _claim(transaction, env)
            if claim is None:
                break
            ids.append(claim['id'])
            if 'key' not in claim:
                error = claim['error']
                if claim.get('unconfirmed'):
                    unconfirmed.append(claim['id'])
                continue
            in_flight = True
            outcome = send(claim['message'], env, idempotency_key=claim['key'])
            result = _record(transaction, claim, outcome)
            in_flight = False
            if result == 'sent':
                sent.append(claim['id'])
                logger.info('PERSON_NOTICE_EMAIL sent notice=%s attempt=%s', claim['id'], claim['attempt'])
            else:
                error = outcome.get('error') or 'send failed'
                unanswered += result == 'unanswered'
                logger.warning('PERSON_NOTICE_EMAIL failed notice=%s attempt=%s %s error=%s (will retry, same key)',
                               claim['id'], claim['attempt'], result, error)
        status = 'nothing_pending' if not ids else 'sent' if len(sent) == len(ids) else 'failed'
        return {'status': status, 'count': len(ids), 'notice_ids': ids, 'sent': len(sent),
                'unconfirmed': len(unconfirmed), 'unanswered': unanswered, 'error': error}
    except Exception as exc:
        logger.error('PERSON_NOTICE_EMAIL error notices=%s (%s); will retry', ids, type(exc).__name__)
        return {'status': 'error', 'count': 0, 'notice_ids': ids, 'sent': len(sent), 'unconfirmed': len(unconfirmed),
                'unanswered': unanswered + in_flight, 'error': type(exc).__name__}


def kick(api, delays=RETRY_DELAYS, sleep=time.sleep):
    """Start (or extend) the web process's sender thread. False when this service cannot send."""
    if not configured():
        return False
    with _worker['lock']:
        if _worker['thread'] is not None and _worker['thread'].is_alive():
            _worker['again'] = True
            return True
        _worker['again'] = False
        _worker['thread'] = threading.Thread(target=_run, args=(api, delays, sleep), daemon=True, name='person-notices')
        _worker['thread'].start()
    return True


def _run(api, delays, sleep):
    while True:
        for delay in delays:
            sleep(delay)
            deliver(api.get_transaction)
        with _worker['lock']:
            if not _worker['again']:
                _worker['thread'] = None
                return
            _worker['again'] = False


# ---------------------------------------------------------------------------
# 4. Daily reminders (8 AM New York, Monday to Friday)
# ---------------------------------------------------------------------------
def reminder_time(now):
    """True at 8:00-8:59 AM plant time on a weekday. `now` is an aware datetime."""
    local = now.astimezone(permissions.PLANT_TIMEZONE)
    return local.weekday() < 5 and local.hour == REMINDER_HOUR


def run_reminders(api, cur, today, rules=None):
    """Run every reminder rule once for this plant date. Each notice it returns is recorded
    with its source_key plus the date, so a second run the same day adds nothing.
    Returns {rule name: number of new notices}."""
    if not active(cur):
        return {}
    counts = {}
    for name, rule in (REMINDER_RULES if rules is None else rules):
        made = 0
        for item in rule(cur, today) or []:
            made += len(notify(api, cur, to=item['to'], kind=item['kind'],
                               source_key=f'{item["source_key"]}:{today.isoformat()}',
                               subject=item['subject'], body=item['body'], subject_es=item.get('subject_es'),
                               body_es=item.get('body_es'), link=item.get('link'), email=item.get('email', True)))
        counts[name] = made
    return counts


# ---------------------------------------------------------------------------
# 5. Routes: each person's own list
# ---------------------------------------------------------------------------
class OfficeContact(BaseModel, extra='forbid'):
    previous: Optional[str]
    email: str


def _contact_enabled(cur):
    cur.execute("SELECT 1 FROM migration_markers WHERE name='182_contact_audit'")
    return cur.fetchone() is not None


def _office_contact(api, request, change=None):
    # 109 stores just Luz's address. Michael uses service configuration,
    # Arturo has list-only notices and Miriam has no notice routing.
    from order_confirmation import address_ok
    me = _me(api, request)
    with api.get_transaction() as cur:
        if (permissions.role_of(me) != permissions.OWNER
                or me['id'] != recipient_actor(cur, 'Michael')):
            _fail(403, 'OWNER_REQUIRED', 'Only Michael can manage contacts.',
                  'Solo Michael puede administrar los contactos.')
        if not active(cur) or not _contact_enabled(cur):
            _fail(503, 'NOTICES_UNAVAILABLE', 'Contacts unavailable.', 'Contactos no disponibles.')
        if change is None:
            cur.execute("SELECT email FROM notice_people WHERE display_name='Luz' AND NOT use_alert_email_to")
        else:
            if not address_ok(change.email):
                _fail(422, 'INVALID_EMAIL', 'Enter one valid email address.',
                      'Escribe una sola dirección de correo válida.')
            target = recipient_actor(cur, 'Luz')
            if target is None:
                _fail(503, 'NOTICES_UNAVAILABLE', 'Contacts unavailable.', 'Contactos no disponibles.')
            cur.execute("""UPDATE notice_people SET email=%s, updated_at=clock_timestamp()
                           WHERE display_name='Luz' AND NOT use_alert_email_to
                             AND email IS NOT DISTINCT FROM %s RETURNING email""",
                        (change.email, change.previous))
        row = cur.fetchone()
        if not row:
            _fail(409, 'CONTACT_CHANGED', 'Reopen the contact and check the current address.',
                  'Vuelve a abrir el contacto y revisa el correo actual.')
        if change is not None and change.previous != row['email']:
            # The UPDATE matched the exact prior value. Fail the same transaction
            # if recording the change fails. Never include either address in notices.
            cur.execute('''INSERT INTO actor_write_audit
                           (actor_id, operator_id, method, route, target_table, target_id,
                            previous_email, new_email)
                           VALUES (%s, %s, 'POST', '/notices/office-contact', 'notice_people',
                                   %s, %s, %s)''',
                        (me['id'], me['name'], target, change.previous, row['email']))
        return {'email': row['email']}


class TestNotice(BaseModel):
    person: Literal['Michael', 'Luz', 'Arturo']


def _fail(status, code, en, es):
    raise HTTPException(status, {'error_code': code, 'message': en, 'message_es': es})


def _me(api, request):
    identity = api._actor_identity(request)
    if identity.get('id') is None:
        _fail(403, 'ACTOR_REQUIRED', 'Choose your name to see your notices.', 'Elige tu nombre para ver tus avisos.')
    return identity


def _unavailable(api, cur):
    if not active(cur):
        return {'available': False, 'unread': 0, 'notices': [],
                'message': 'Notices are not switched on yet.', 'message_es': 'Los avisos aún no están activados.'}
    return None


def _serialize(row):
    return {'id': row['id'], 'kind': row['kind'], 'subject': row['subject'], 'body': row['body'],
            'subject_es': row['subject_es'], 'body_es': row['body_es'], 'link': row['link'],
            'created_at': row['created_at'].isoformat(), 'read': row['read_at'] is not None,
            'read_at': row['read_at'].isoformat() if row['read_at'] else None,
            'emailed': row['email_status'] == 'sent', 'email_status': row['email_status']}


def register_routes(app, api):
    @app.get('/notices')
    def list_notices(request: Request, show: Literal['unread', 'all'] = 'all',
                     limit: int = Query(100, ge=1, le=500), _: bool = Depends(api.verify_api_key)):
        me = _me(api, request)
        with api.get_transaction() as cur:
            off = _unavailable(api, cur)
            if off:
                return off
            # One statement, so the cards and the unread count come from the same snapshot: a read
            # committed in between can never make the count disagree with the cards.
            cur.execute(f'''WITH c AS (SELECT count(*) AS unread_total FROM notices
                                       WHERE recipient_actor_id=%(me)s AND read_at IS NULL AND kind <> ALL(%(hidden)s))
                            SELECT c.unread_total, n.* FROM c LEFT JOIN LATERAL (
                                SELECT * FROM notices WHERE recipient_actor_id=%(me)s AND kind <> ALL(%(hidden)s)
                                {"AND read_at IS NULL" if show == 'unread' else ""}
                                ORDER BY id DESC LIMIT %(limit)s) n ON true''',
                        {'me': me['id'], 'limit': limit, 'hidden': list(HIDDEN_KINDS)})
            fetched = cur.fetchall()
            unread = fetched[0]['unread_total'] if fetched else 0
            rows = [_serialize(r) for r in fetched if r['id'] is not None]
            can_edit = (permissions.role_of(me) == permissions.OWNER
                        and me['id'] == recipient_actor(cur, 'Michael') and _contact_enabled(cur))
        return {'available': True, 'unread': unread, 'notices': rows, 'edit_contact': can_edit}

    @app.get('/notices/count')
    def count_notices(request: Request, _: bool = Depends(api.verify_api_key)):
        me = _me(api, request)
        with api.get_transaction() as cur:
            off = _unavailable(api, cur)
            if off:
                return {'available': False, 'unread': 0}
            cur.execute('SELECT count(*) AS n FROM notices WHERE recipient_actor_id=%s AND read_at IS NULL AND kind <> ALL(%s)',
                        (me['id'], list(HIDDEN_KINDS)))
            return {'available': True, 'unread': cur.fetchone()['n']}

    @app.post('/notices/{notice_id}/read')
    def read_notice(notice_id: int, request: Request, _: bool = Depends(api.verify_api_key)):
        me = _me(api, request)
        with api.get_transaction() as cur:
            if _unavailable(api, cur):
                _fail(503, 'NOTICES_UNAVAILABLE', 'Notices are unavailable. Contact the office directly for urgent updates.', 'Los avisos no están disponibles. Para asuntos urgentes comunícate con la oficina.')
            cur.execute('''UPDATE notices SET read_at=COALESCE(read_at, clock_timestamp())
                           WHERE id=%s AND recipient_actor_id=%s AND kind <> ALL(%s) RETURNING *''',
                        (notice_id, me['id'], list(HIDDEN_KINDS)))
            row = cur.fetchone()
            if not row:
                _fail(404, 'NOTICE_NOT_FOUND', 'This notice is outside your list. Refresh your notices and check the selected name.', 'Este aviso no está en tu lista. Actualiza los avisos y revisa el nombre elegido.')
            return {'notice': _serialize(row)}

    @app.post('/notices/read-all')
    def read_all_notices(request: Request, _: bool = Depends(api.verify_api_key)):
        me = _me(api, request)
        with api.get_transaction() as cur:
            if _unavailable(api, cur):
                _fail(503, 'NOTICES_UNAVAILABLE', 'Notices are unavailable. Contact the office directly for urgent updates.', 'Los avisos no están disponibles. Para asuntos urgentes comunícate con la oficina.')
            cur.execute('''UPDATE notices SET read_at=clock_timestamp()
                           WHERE recipient_actor_id=%s AND read_at IS NULL AND kind <> ALL(%s)''',
                        (me['id'], list(HIDDEN_KINDS)))
            return {'marked_read': cur.rowcount}

    @app.get('/notices/office-contact')
    def office_contact(request: Request, _: bool = Depends(api.verify_api_key)):
        return _office_contact(api, request)

    @app.post('/notices/office-contact')
    def update_office_contact(change: OfficeContact, request: Request, _: bool = Depends(api.verify_api_key)):
        return _office_contact(api, request, change)

    @app.post('/notices/test')
    def test_notice(req: TestNotice, request: Request, _: bool = Depends(api.verify_api_key)):
        """Michael only: send one test notice to a person (to check their email arrives)."""
        me = _me(api, request)
        if permissions.role_of(me) != permissions.OWNER:
            _fail(403, 'OWNER_REQUIRED', 'Only Michael sends test notices.', 'Solo Michael envía avisos de prueba.')
        with api.get_transaction() as cur:
            if _unavailable(api, cur):
                _fail(503, 'NOTICES_UNAVAILABLE', 'Notices are unavailable. Contact the office directly for urgent updates.', 'Los avisos no están disponibles. Para asuntos urgentes comunícate con la oficina.')
            stamp = datetime.now(permissions.PLANT_TIMEZONE).strftime('%b %-d, %Y %-I:%M %p ET')
            ids = notify(api, cur, to=[req.person], kind='test', source_key=f'test:{uuid.uuid4().hex}',
                         subject='Test notice from Factory Ledger',
                         body=f'This is a test notice Michael sent on {stamp}. Nothing needs doing.',
                         subject_es='Aviso de prueba de Factory Ledger',
                         body_es=f'Este es un aviso de prueba que Michael envió el {stamp}. No hay que hacer nada.',
                         link='notices.html')
            if not ids:
                _fail(409, 'NOTICE_NOT_RECORDED', f'No test notice could be recorded for {req.person}.',
                      f'No se pudo registrar el aviso de prueba para {req.person}.')
            cur.execute('SELECT email_status FROM notices WHERE id=%s', (ids[0],))
            status = cur.fetchone()['email_status']
        return {'notice_id': ids[0], 'person': req.person, 'emailed': status == 'pending',
                'message': (f'Test notice sent to {req.person}' + (' and emailed.' if status == 'pending'
                            else ' (in their notices list only; no email address).'))}
