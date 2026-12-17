"""Who pressed an owner-only button (board card A35, migration 113; Michael, 2026-12-15).

Five buttons ask for a choice: approving a held extra-kosher entry (KOSHER_ATTESTATION),
releasing a wrong-oats hold (KOSHER_OATS_HOLD), putting a released batch back on hold,
releasing that hold again (LOT_REHOLD), and releasing a hold a wrong-lot correction placed
(WRONG_LOT_HOLD, migration 119). Releasing every hold of one correction at once asks once and
keeps the same choice on each batch. Either Michael is pressing it himself,
or an assistant is pressing it on his instruction and pastes his exact go-ahead words.
The server refuses the decision without the choice, stores choice, words and time in
`owner_decision_presses` (never changed or deleted) in the same transaction, and shows
them on the exception, the receipts, the released holds and the trace report.

Sign-in is unchanged: this records what the person at the button said, it does not prove it.
Until the 113 marker exists nothing is asked, stored or shown. The caller owns the transaction.
"""
from fastapi import HTTPException

MARKER = '113_owner_press_choice'
# exception kind -> the resolution kind that asks for the choice
DECISIONS = {'KOSHER_ATTESTATION': 'approved', 'KOSHER_OATS_HOLD': 'released', 'LOT_REHOLD': 'released',
             'WRONG_LOT_HOLD': 'released'}
HELD_AGAIN = 'held_again'   # putting a batch back on hold; kept on the LOT_REHOLD item it opens
MICHAEL, ASSISTANT = 'michael', 'assistant'
FIELDS = ('pressed_by', 'go_ahead_words')
ASSISTANT_SOURCES = frozenset({'mcp', 'fl_assistant'})   # a ticket prepared there is never "myself"
LABELS = {MICHAEL: ('Pressed by Michael', 'Presionado por Michael'),
          ASSISTANT: ("Pressed by assistant on Michael's instruction",
                      'Presionado por un asistente por instrucción de Michael')}
NOT_RECORDED = ('Not recorded (before December 2026 change)', 'No registrado (antes del cambio de diciembre de 2026)')


def active(cur):
    cur.execute('SELECT 1 FROM migration_markers WHERE name=%s', (MARKER,))
    return cur.fetchone() is not None


def _fail(status, code, en, es):
    raise HTTPException(status, {'error_code': code, 'message': en, 'message_es': es})


def check(cur, exception_kind, resolution_kind, body, *, client_source=None):
    """The validated choice for this decision, or None where no choice is asked. Refuses a
    missing choice, an assistant without words, and a choice sent where it is not used."""
    if DECISIONS.get(exception_kind) != resolution_kind:
        if body.pressed_by is not None or body.go_ahead_words is not None:
            _fail(422, 'PRESS_CHOICE_NOT_USED', 'This decision does not take "who is pressing". Nothing was recorded.',
                  'Esta decisión no lleva "quién presiona". No se registró nada.')
        return None
    return _choice(cur, body, client_source)


def check_rehold(cur, body):
    """check() for putting a batch back on hold."""
    return _choice(cur, body, None)


def _choice(cur, body, client_source):
    pressed_by, words = body.pressed_by, body.go_ahead_words
    given = pressed_by is not None or words is not None
    # Migration 113 locks `exceptions` first, so it waits for this decision or this decision
    # waits for it: no decision can read "not switched on" and then commit after the switch.
    cur.execute('LOCK TABLE exceptions IN ROW SHARE MODE')
    if not active(cur):
        if given:
            _fail(503, 'PRESS_CHOICE_UNAVAILABLE',
                  'Recording who pressed the button is not switched on yet (migration 113). Nothing was recorded.',
                  'Registrar quién presionó el botón aún no está activado (migración 113). No se registró nada.')
        return None
    if pressed_by is None:
        _fail(422, 'PRESS_CHOICE_REQUIRED',
              'Choose who is pressing this button: Michael himself, or an assistant on his instruction. Nothing was recorded.',
              'Elige quién presiona este botón: Michael mismo, o un asistente por su instrucción. No se registró nada.')
    if pressed_by == MICHAEL:
        if client_source in ASSISTANT_SOURCES:
            _fail(422, 'PRESS_CHOICE_MISMATCH',
                  "This came through an assistant, so it cannot be recorded as Michael pressing it himself. Nothing was recorded.",
                  'Esto llegó por un asistente, así que no se puede registrar como presionado por Michael. No se registró nada.')
        if words is not None:
            _fail(422, 'GO_AHEAD_WORDS_NOT_USED',
                  "Michael's go-ahead words belong only with the assistant choice. Nothing was recorded.",
                  'Las palabras de autorización de Michael van solo con la opción del asistente. No se registró nada.')
        return {'pressed_by': MICHAEL, 'go_ahead_words': None}
    if words is None or not any(ch.isalnum() for ch in words):
        _fail(422, 'GO_AHEAD_WORDS_REQUIRED',
              "An assistant must paste Michael's exact go-ahead words for this batch or hold. Nothing was recorded.",
              'Un asistente debe pegar las palabras exactas con que Michael autorizó esta tanda o retención. No se registró nada.')
    return {'pressed_by': ASSISTANT, 'go_ahead_words': words}


def record(cur, exception_id, decision, press, actor_id):
    """Store a checked choice in the decision's own transaction (None: nothing was asked).
    `decision`: approved, released or held_again."""
    if press is None:
        return
    cur.execute('''INSERT INTO owner_decision_presses(exception_id,decision,pressed_by,go_ahead_words,actor_id)
                   VALUES (%s,%s,%s,%s,%s)''',
                (exception_id, decision, press['pressed_by'], press['go_ahead_words'], actor_id))


def asked(cur, kind, *, on=None):
    """True when this exception's approve/release button needs the choice."""
    return kind in DECISIONS and (active(cur) if on is None else on)


def for_exceptions(cur, rows, *, on=None):
    """{exception id: {'owner_press': ..., 'hold_press': ...}} for `rows` (id, kind,
    resolution_kind): how the approval or release was pressed, and for a batch put back on
    hold how that was pressed. An older one reads "Not recorded"; {} before 113."""
    wanted = {}
    for row in rows:
        decisions = {}
        if row['kind'] == 'LOT_REHOLD':
            decisions['hold_press'] = HELD_AGAIN
        if row.get('resolution_kind') and DECISIONS.get(row['kind']) == row['resolution_kind']:
            decisions['owner_press'] = row['resolution_kind']
        if decisions:
            wanted[row['id']] = decisions
    if not wanted or not (active(cur) if on is None else on):
        return {}
    cur.execute('''SELECT exception_id,decision,pressed_by,go_ahead_words,words_are_summary,pressed_at
                   FROM owner_decision_presses WHERE exception_id=ANY(%s)''', (list(wanted),))
    found = {(r['exception_id'], r['decision']): r for r in cur.fetchall()}
    return {id_: {field: _view(found.get((id_, decision))) for field, decision in decisions.items()}
            for id_, decisions in wanted.items()}


def _view(row):
    if row is None:
        return {'recorded': False, 'label': NOT_RECORDED[0], 'label_es': NOT_RECORDED[1]}
    label, label_es = LABELS[row['pressed_by']]
    return {'recorded': True, 'pressed_by': row['pressed_by'], 'label': label, 'label_es': label_es,
            'go_ahead_words': row['go_ahead_words'], 'words_are_summary': row['words_are_summary'],
            'pressed_at': row['pressed_at']}


def for_tickets(cur, tickets):
    """{ticket id: press} for a list of receipts (id, action, receipt_number, response): the
    approval that let an entry post, or the decision an XR receipt records. A list with no
    approval and no decision costs no query."""
    approved = [t['id'] for t in tickets if (t.get('response') or {}).get('approval')]
    decided = {t['receipt_number']: t['id'] for t in tickets if t['action'] == 'resolve_exception' and t['receipt_number']}
    if not (approved or decided) or not active(cur):
        return {}
    cur.execute('''SELECT id,kind,resolution_kind,ticket_id,resolution_receipt_number FROM exceptions
                   WHERE (ticket_id=ANY(%s) AND kind='KOSHER_ATTESTATION') OR resolution_receipt_number=ANY(%s)
                   ORDER BY id''', (approved, list(decided)))
    rows = cur.fetchall()
    presses, wanted, found = for_exceptions(cur, rows, on=True), set(approved), {}
    for row in rows:
        press = presses.get(row['id'], {}).get('owner_press')
        for ticket_id in (row['ticket_id'] if row['ticket_id'] in wanted else None,
                          decided.get(row['resolution_receipt_number'])):
            if press and ticket_id is not None:
                found.setdefault(ticket_id, press)
    return found


def for_receipt(cur, ticket):
    """The press one receipt shows, or None."""
    return for_tickets(cur, [ticket]).get(ticket['id'])


def for_holds(cur, holds):
    """Add how the buttons were pressed to these holds (and every hold carried from one), in
    place: `press` on a released one, `hold_press` on one Michael put back on hold."""
    ids = [h['hold_id'] for h in holds]
    if ids and active(cur):
        cur.execute('''SELECT h.id AS hold_id,e.id,e.kind,e.resolution_kind FROM lot_holds h
                       JOIN lot_holds root ON root.id=COALESCE(h.root_hold_id,h.id)
                       JOIN exceptions e ON CASE root.reason_code
                         WHEN 'KOSHER_OATS_NOT_YASHAN' THEN e.kind='KOSHER_OATS_HOLD'
                              AND e.transaction_id=root.transaction_id AND e.lot_id=root.lot_id
                         WHEN 'OWNER_REHOLD' THEN e.kind='LOT_REHOLD' AND e.detail->>'hold_id'=root.id::text
                         WHEN 'WRONG_LOT_CORRECTION' THEN e.kind='WRONG_LOT_HOLD' AND e.detail->>'hold_id'=root.id::text
                         ELSE false END
                       WHERE h.id=ANY(%s)''', (ids,))
        items = {r['hold_id']: r for r in cur.fetchall()}
        presses = for_exceptions(cur, list({r['id']: r for r in items.values()}.values()), on=True)
        for hold in holds:
            found = presses.get(items[hold['hold_id']]['id'], {}) if hold['hold_id'] in items else {}
            if 'hold_press' in found:
                hold['hold_press'] = found['hold_press']
            if hold['released_at'] and 'owner_press' in found:
                hold['press'] = found['owner_press']
    return holds
