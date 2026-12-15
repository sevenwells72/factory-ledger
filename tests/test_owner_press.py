"""Who pressed an owner-only button (board card A35, migration 113, owner_press.py).
LOCAL test database only.

Owner decision (Michael, 2026-12-15): approving a held extra-kosher entry, releasing a
wrong-oats hold, putting a released batch back on hold and releasing it again need a choice, "I am pressing this myself" or "An assistant is pressing this
on my instruction"; the second needs his exact go-ahead words. The server enforces it and
stores the choice, the words and the time.
"""
from pathlib import Path

from fastapi import HTTPException
import psycopg2
import pytest

import lot_holds
import main
import owner_press
from tests.test_actor_attribution import client, actors  # noqa: F401  (fixtures)
from tests.test_kosher_oats_guard import world  # noqa: F401
from tests.test_kosher_tiers import items, made  # noqa: F401
from tests.test_lot_holds import _make_held, _exception_id
from tests.test_trusted_browsers import migrated, people  # noqa: F401
from tests.test_write_tickets import headers, commit, posted_count

pytestmark = pytest.mark.db
ROOT = Path(__file__).parents[1]
MIGRATION = ROOT / 'migrations/113_owner_press_choice.sql'
DOWN = ROOT / 'migrations/down/113_owner_press_choice_down.sql'
NOTE = 'Setton confirmed these oats in writing'
WORDS = 'Yes, approve MK-261203-002.\nThe oven was on.'
MICHAEL = {'pressed_by': 'michael'}
ASSISTANT = {'pressed_by': 'assistant', 'go_ahead_words': WORDS}
OLDER = 'Not recorded (before December 2026 change)'


def _apply(cur, *names):
    for name in names:
        cur.execute((ROOT / 'migrations' / (name + '.sql')).read_text())


@pytest.fixture
def holds(db_cursor, world):
    _apply(db_cursor, '105_lot_holds', '112_lot_rehold', '113_owner_press_choice')
    return world


@pytest.fixture
def kosher(db_cursor, items):
    _apply(db_cursor, '101_kosher_oats_guard', '105_lot_holds', '113_owner_press_choice')
    return items


def code(response):
    return response.json()['detail']['error_code']


def presses(cur, exception_id):
    cur.execute('SELECT * FROM owner_decision_presses WHERE exception_id=%s', (exception_id,))
    return [dict(r) for r in cur.fetchall()]


def approve(client, held, actors, **body):
    return client.post(f"/exceptions/{held['exception_id']}/approve", json=body, headers=headers(actors['owner']['key']))


def held_batch(client, cur, world, actors):
    _, made_ = _make_held(client, world, actors)
    return made_, _exception_id(cur, made_['transaction_id'])


def release(client, exception_id, actors, *, prepare=False, **body):
    return client.post(f'/exceptions/{exception_id}/resolve' + ('/prepare' if prepare else ''),
                       json={'resolution_kind': 'released', 'note': NOTE, **body}, headers=headers(actors['owner']['key']))


BAD = [({}, 'PRESS_CHOICE_REQUIRED'),
       ({'go_ahead_words': WORDS}, 'PRESS_CHOICE_REQUIRED'),
       ({'pressed_by': 'assistant'}, 'GO_AHEAD_WORDS_REQUIRED'),
       ({'pressed_by': 'assistant', 'go_ahead_words': ' \n '}, 'GO_AHEAD_WORDS_REQUIRED'),
       ({'pressed_by': 'assistant', 'go_ahead_words': '...'}, 'GO_AHEAD_WORDS_REQUIRED'),
       ({'pressed_by': 'michael', 'go_ahead_words': WORDS}, 'GO_AHEAD_WORDS_NOT_USED')]


# ── Approving a held extra-kosher entry ─────────────────────────────────────

@pytest.mark.parametrize('body,expected', BAD)
def test_approval_without_a_valid_choice_is_refused_and_nothing_posts(client, db_cursor, kosher, actors, body, expected):
    prepared, held = made(client, kosher, actors)
    response = approve(client, held, actors, note='Oven was on', **body)
    assert response.status_code == 422 and code(response) == expected, response.text
    assert response.json()['detail']['message_es']
    assert posted_count(db_cursor, prepared) == 0 and presses(db_cursor, held['exception_id']) == []
    db_cursor.execute('SELECT status FROM exceptions WHERE id=%s', (held['exception_id'],))
    assert db_cursor.fetchone()['status'] == 'open'


def test_an_unknown_choice_is_refused(client, db_cursor, kosher, actors):
    prepared, held = made(client, kosher, actors)
    assert approve(client, held, actors, pressed_by='luz').status_code == 422
    assert posted_count(db_cursor, prepared) == 0


@pytest.mark.parametrize('body,label,words', [
    (MICHAEL, 'Pressed by Michael', None),
    (ASSISTANT, "Pressed by assistant on Michael's instruction", WORDS)])
def test_approval_stores_the_choice_and_shows_it_everywhere(client, db_cursor, kosher, actors, body, label, words):
    prepared, held = made(client, kosher, actors)
    key = headers(actors['owner']['key'])
    waiting = client.get(f"/exceptions/{held['exception_id']}", headers=key).json()
    assert waiting['press_choice_required'] is True and 'owner_press' not in waiting
    approved = approve(client, held, actors, note='Oven was on', **body)
    assert approved.status_code == 200, approved.text
    row, = presses(db_cursor, held['exception_id'])
    assert (row['pressed_by'], row['go_ahead_words'], row['decision'], row['source'], row['words_are_summary'], row['actor_id']) == \
        (body['pressed_by'], words, 'approved', 'button', False, actors['owner']['id'])
    assert row['pressed_at'] is not None
    assert approved.json()['approval']['press'] == {'pressed_by': body['pressed_by'], 'go_ahead_words': words}

    item = client.get(f"/exceptions/{held['exception_id']}", headers=key).json()
    listed = client.get('/exceptions?status=resolved&kind=KOSHER_ATTESTATION', headers=key).json()['exceptions']
    receipt = client.get('/receipts/' + approved.json()['receipt_number'], headers=key).json()
    xr = client.get('/receipts/' + approved.json()['resolution_receipt_number'], headers=key).json()
    for shown in (item, next(e for e in listed if e['id'] == item['id']), receipt, xr):
        press = shown['owner_press']
        assert (press['recorded'], press['label'], press['go_ahead_words']) == (True, label, words)
        assert press['pressed_at'] and press['label_es']
    assert 'press_choice_required' not in item
    # Same approval again, with another choice: the first answer, nothing new.
    again = approve(client, held, actors, pressed_by='assistant', go_ahead_words='other words')
    assert again.status_code == 200 and again.json()['replayed'] is True
    assert presses(db_cursor, held['exception_id']) == [row] and posted_count(db_cursor, prepared) == 1


def test_a_stale_approval_leaves_no_choice_behind(client, db_cursor, kosher, actors):
    prepared, held = made(client, kosher, actors)
    db_cursor.execute('UPDATE products SET active=false WHERE id=%s', (kosher['batch']['id'],))
    response = approve(client, held, actors, **MICHAEL)
    assert response.status_code == 409, response.text
    assert presses(db_cursor, held['exception_id']) == [] and posted_count(db_cursor, prepared) == 0


def test_rejecting_asks_nothing(client, db_cursor, kosher, actors):
    _, held = made(client, kosher, actors)
    path, key = f"/exceptions/{held['exception_id']}/reject", headers(actors['owner']['key'])
    rejected = client.post(path, json={'resolution_kind': 'declined', 'note': 'Oven was off'}, headers=key)
    assert rejected.status_code == 200, rejected.text
    assert presses(db_cursor, held['exception_id']) == []
    assert 'owner_press' not in client.get(f"/exceptions/{held['exception_id']}", headers=key).json()


# ── Releasing a wrong-oats hold ─────────────────────────────────────────────

@pytest.mark.parametrize('prepare', [False, True])
@pytest.mark.parametrize('body,expected', BAD)
def test_release_without_a_valid_choice_is_refused_and_the_hold_stays(client, db_cursor, holds, actors, body, expected, prepare):
    batch, exception_id = held_batch(client, db_cursor, holds, actors)
    response = release(client, exception_id, actors, prepare=prepare, **body)
    assert response.status_code == 422 and code(response) == expected, response.text
    assert batch['lot_id'] in lot_holds.open_holds(db_cursor, [batch['lot_id']])
    assert presses(db_cursor, exception_id) == []


@pytest.mark.parametrize('ticket', [False, True])
@pytest.mark.parametrize('body,label,words', [
    (MICHAEL, 'Pressed by Michael', None),
    (ASSISTANT, "Pressed by assistant on Michael's instruction", WORDS)])
def test_release_stores_the_choice_and_shows_it_everywhere(client, db_cursor, holds, actors, body, label, words, ticket):
    batch, exception_id = held_batch(client, db_cursor, holds, actors)
    key = headers(actors['owner']['key'])
    assert client.get(f'/exceptions/{exception_id}', headers=key).json()['press_choice_required'] is True
    if ticket:
        prepared = release(client, exception_id, actors, prepare=True, **body)
        assert prepared.status_code == 200, prepared.text
        assert prepared.json()['draft']['owner_press']['pressed_by'] == body['pressed_by']
        response = commit(client, prepared.json(), actors['owner']['key'])
    else:
        response = release(client, exception_id, actors, **body)
    assert response.status_code == 200, response.text
    assert lot_holds.open_holds(db_cursor, [batch['lot_id']]) == {}
    row, = presses(db_cursor, exception_id)
    assert (row['pressed_by'], row['go_ahead_words'], row['decision']) == (body['pressed_by'], words, 'released')

    item = client.get(f'/exceptions/{exception_id}', headers=key).json()
    make_receipt = client.get('/receipts/' + batch['receipt_number'], headers=key).json()
    xr = client.get('/receipts/' + item['resolution_receipt_number'], headers=key).json()
    trace = lot_holds.history(db_cursor, [batch['lot_id']])
    for press in (item['owner_press'], xr['owner_press'], xr['lot_holds'][0]['press'],
                  make_receipt['lot_holds'][0]['press'], trace[0]['press']):
        assert (press['recorded'], press['label'], press['go_ahead_words']) == (True, label, words)
    assert 'owner_press' not in make_receipt    # a release is shown on its hold line, not as an approval


def test_a_ticket_prepared_by_an_assistant_channel_is_never_michael_himself(client, db_cursor, holds, actors):
    _, exception_id = held_batch(client, db_cursor, holds, actors)
    for source in ('mcp', 'fl_assistant'):
        refused = release(client, exception_id, actors, prepare=True, client_source=source, **MICHAEL)
        assert refused.status_code == 422 and code(refused) == 'PRESS_CHOICE_MISMATCH', refused.text
    assert release(client, exception_id, actors, prepare=True, client_source='mcp', **ASSISTANT).status_code == 200


def test_a_ticket_prepared_before_the_switch_is_refused_at_record(client, db_cursor, world, actors):
    _apply(db_cursor, '105_lot_holds')
    batch, exception_id = held_batch(client, db_cursor, world, actors)
    prepared = release(client, exception_id, actors, prepare=True)
    assert prepared.status_code == 200, prepared.text
    _apply(db_cursor, '113_owner_press_choice')
    response = commit(client, prepared.json(), actors['owner']['key'])
    assert response.status_code == 422 and code(response) == 'PRESS_CHOICE_REQUIRED', response.text
    assert batch['lot_id'] in lot_holds.open_holds(db_cursor, [batch['lot_id']])


def test_the_four_name_buttons_work_as_before_and_need_the_choice(client, db_cursor, holds, actors, people):
    """Sign-in does not change: Michael's name still reaches the button, Luz's does not."""
    batch, exception_id = held_batch(client, db_cursor, holds, actors)
    path, body = f'/exceptions/{exception_id}/resolve', {'resolution_kind': 'released', 'note': NOTE}
    assert client.post(path, json={**body, **MICHAEL}, headers={'X-FL-Person': 'Luz'}).status_code == 403
    listed = client.get(f'/exceptions/{exception_id}', headers={'X-FL-Person': 'Luz'}).json()
    assert 'press_choice_required' not in listed
    missing = client.post(path, json=body, headers={'X-FL-Person': 'Michael'})
    assert missing.status_code == 422 and code(missing) == 'PRESS_CHOICE_REQUIRED'
    done = client.post(path, json={**body, **ASSISTANT}, headers={'X-FL-Person': 'Michael'})
    assert done.status_code == 200, done.text
    assert presses(db_cursor, exception_id)[0]['pressed_by'] == 'assistant'


# ── Putting a batch back on hold, and releasing it again ────────────────────

def released_batch(client, cur, world, actors):
    batch, exception_id = held_batch(client, cur, world, actors)
    assert release(client, exception_id, actors, **MICHAEL).status_code == 200
    return batch, exception_id


def hold_again(client, exception_id, who, note='Customer asked for a recheck', **body):
    return client.post(f'/exceptions/{exception_id}/hold-again', json={'note': note, **body}, headers=who)


@pytest.mark.parametrize('body,expected', BAD)
def test_back_on_hold_and_its_release_need_a_valid_choice(client, db_cursor, holds, actors, people, body, expected):
    batch, exception_id = released_batch(client, db_cursor, holds, actors)
    for who in ({'X-FL-Person': 'Michael'}, headers(actors['owner']['key'])):
        refused = hold_again(client, exception_id, who, **body)
        assert refused.status_code == 422 and code(refused) == expected, refused.text
    assert lot_holds.open_holds(db_cursor, [batch['lot_id']]) == {}
    db_cursor.execute("SELECT count(*) AS n FROM exceptions WHERE kind='LOT_REHOLD'")
    assert db_cursor.fetchone()['n'] == 0
    item = hold_again(client, exception_id, headers(actors['owner']['key']), **MICHAEL).json()['rehold_exception_id']
    for prepare in (False, True):
        refused = release(client, item, actors, prepare=prepare, **body)
        assert refused.status_code == 422 and code(refused) == expected, refused.text
    assert batch['lot_id'] in lot_holds.open_holds(db_cursor, [batch['lot_id']])
    assert [p['decision'] for p in presses(db_cursor, item)] == ['held_again']


@pytest.mark.parametrize('ticket', [False, True])
@pytest.mark.parametrize('person', [True, False])
def test_back_on_hold_and_its_release_store_and_show_both_choices(client, db_cursor, holds, actors, people, person, ticket):
    batch, exception_id = released_batch(client, db_cursor, holds, actors)
    key = {'X-FL-Person': 'Michael'} if person else headers(actors['owner']['key'])
    assert client.get(f'/exceptions/{exception_id}/hold-again', headers=key).json()['press_choice_required'] is True
    held = hold_again(client, exception_id, key, **ASSISTANT)
    assert held.status_code == 200, held.text
    item = held.json()['rehold_exception_id']
    shown = client.get(f'/exceptions/{item}', headers=key).json()
    assert shown['press_choice_required'] is True and 'owner_press' not in shown
    assert (shown['hold_press']['pressed_by'], shown['hold_press']['go_ahead_words']) == ('assistant', WORDS)
    open_hold = [h for h in lot_holds.history(db_cursor, [batch['lot_id']]) if h['reason_code'] == 'OWNER_REHOLD'][0]
    assert open_hold['hold_press']['pressed_by'] == 'assistant' and 'press' not in open_hold

    path, body = f'/exceptions/{item}/resolve', {'resolution_kind': 'released', 'note': NOTE, **MICHAEL}
    if ticket:
        draft = client.post(path + '/prepare', json=body, headers=key).json()
        done = client.post('/tickets/' + draft['ticket'] + '/commit', json={'payload_hash': draft['payload_hash']}, headers=key)
    else:
        done = client.post(path, json=body, headers=key)
    assert done.status_code == 200, done.text
    assert lot_holds.open_holds(db_cursor, [batch['lot_id']]) == {}
    assert {p['decision']: (p['pressed_by'], p['go_ahead_words'], p['actor_id']) for p in presses(db_cursor, item)} == {
        'held_again': ('assistant', WORDS, actors['owner']['id']), 'released': ('michael', None, actors['owner']['id'])}

    shown = client.get(f'/exceptions/{item}', headers=key).json()
    listed = client.get('/exceptions?status=resolved&kind=KOSHER_ATTESTATION,KOSHER_OATS_HOLD,LOT_REHOLD', headers=key).json()
    make_receipt = client.get('/receipts/' + batch['receipt_number'], headers=key).json()
    xr = client.get('/receipts/' + shown['resolution_receipt_number'], headers=key).json()
    for row in (shown, next(e for e in listed['exceptions'] if e['id'] == item)):
        assert (row['hold_press']['pressed_by'], row['owner_press']['pressed_by']) == ('assistant', 'michael')
    assert xr['owner_press']['pressed_by'] == 'michael' and xr['lot_holds'][0]['hold_press']['pressed_by'] == 'assistant'
    for rows in (make_receipt['lot_holds'], lot_holds.history(db_cursor, [batch['lot_id']])):
        first, second = sorted(rows, key=lambda h: h['hold_id'])
        assert first['press']['pressed_by'] == 'michael' and 'hold_press' not in first      # the wrong-oats hold
        assert (second['hold_press']['pressed_by'], second['press']['pressed_by']) == ('assistant', 'michael')


def test_a_refused_re_hold_leaves_no_choice_behind(client, db_cursor, holds, actors):
    _, exception_id = released_batch(client, db_cursor, holds, actors)
    key = headers(actors['owner']['key'])
    assert hold_again(client, exception_id, key, note='abc', **MICHAEL).status_code == 422
    assert hold_again(client, exception_id, key, **MICHAEL).status_code == 200
    assert hold_again(client, exception_id, key, **ASSISTANT).status_code == 409     # already held again
    db_cursor.execute("SELECT count(*) AS n FROM owner_decision_presses WHERE decision='held_again'")
    assert db_cursor.fetchone()['n'] == 1


def test_a_re_hold_from_before_the_switch_reads_not_recorded(client, db_cursor, world, actors):
    _apply(db_cursor, '105_lot_holds', '112_lot_rehold')
    batch, exception_id = held_batch(client, db_cursor, world, actors)
    assert release(client, exception_id, actors).status_code == 200
    key = headers(actors['owner']['key'])
    assert 'press_choice_required' not in client.get(f'/exceptions/{exception_id}/hold-again', headers=key).json()
    early = hold_again(client, exception_id, key, **MICHAEL)
    assert early.status_code == 503 and code(early) == 'PRESS_CHOICE_UNAVAILABLE'
    item = hold_again(client, exception_id, key).json()['rehold_exception_id']
    _apply(db_cursor, '113_owner_press_choice')
    shown = client.get(f'/exceptions/{item}', headers=key).json()
    assert shown['hold_press']['label'] == OLDER and 'owner_press' not in shown
    assert release(client, item, actors, **MICHAEL).status_code == 200
    shown = client.get(f'/exceptions/{item}', headers=key).json()
    assert shown['hold_press']['label'] == OLDER and shown['owner_press']['pressed_by'] == 'michael'


def test_other_decisions_refuse_the_choice_instead_of_dropping_it(client, db_cursor, holds, actors):
    db_cursor.execute("INSERT INTO exceptions(kind,status,severity,detail) VALUES ('PRE_MAKE_ADJUST','open','warn','{}') RETURNING id")
    other = db_cursor.fetchone()['id']
    path, body = f'/exceptions/{other}/resolve', {'resolution_kind': 'acknowledged', 'note': 'Seen'}
    key = headers(actors['owner']['key'])
    sent = client.post(path, json={**body, **MICHAEL}, headers=key)
    assert sent.status_code == 422 and code(sent) == 'PRESS_CHOICE_NOT_USED'
    assert client.post(path, json=body, headers=key).status_code == 200


# ── Before the switch, and older records ────────────────────────────────────

def test_before_the_migration_nothing_changes(client, db_cursor, world, actors):
    _apply(db_cursor, '105_lot_holds')
    batch, exception_id = held_batch(client, db_cursor, world, actors)
    key = headers(actors['owner']['key'])
    assert 'press_choice_required' not in client.get(f'/exceptions/{exception_id}', headers=key).json()
    early = release(client, exception_id, actors, **MICHAEL)
    assert early.status_code == 503 and code(early) == 'PRESS_CHOICE_UNAVAILABLE'
    assert release(client, exception_id, actors).status_code == 200
    item = client.get(f'/exceptions/{exception_id}', headers=key).json()
    receipt = client.get('/receipts/' + batch['receipt_number'], headers=key).json()
    assert 'owner_press' not in item and 'press' not in receipt['lot_holds'][0]
    # After the switch the same older release reads "Not recorded".
    _apply(db_cursor, '113_owner_press_choice')
    item = client.get(f'/exceptions/{exception_id}', headers=key).json()
    receipt = client.get('/receipts/' + batch['receipt_number'], headers=key).json()
    xr = client.get('/receipts/' + item['resolution_receipt_number'], headers=key).json()
    for press in (item['owner_press'], receipt['lot_holds'][0]['press'], xr['owner_press']):
        assert press == {'recorded': False, 'label': OLDER, 'label_es': owner_press.NOT_RECORDED[1]}


# ── Exception 144 and the table ─────────────────────────────────────────────

def _exception_144(cur, actors, receipt='MK-261203-002'):
    for number, action in ((receipt, 'make'), ('XR-261204-001', 'resolve_exception')):
        cur.execute("""INSERT INTO write_tickets(ticket_hash,action,client_source,payload,payload_hash,state_hash,draft,
                           receipt_number,actor_id,operator_id,key_kind,expires_at)
                       VALUES (md5(%s)||md5(%s),%s,'dashboard','{}',repeat('a',64),repeat('b',64),'{}',%s,%s,'Press test','actor',now())""",
                    (number, number, action, number, actors['owner']['id']))
    cur.execute('''INSERT INTO exceptions(id,kind,status,severity,detail,resolution_kind,resolution_note,resolved_at,
                       resolved_by_actor_id,receipt_number,resolution_receipt_number) OVERRIDING SYSTEM VALUE
                   VALUES (144,'KOSHER_ATTESTATION','resolved','block','{}','approved','Michael confirmed Dec 4, 2026',
                           '2026-12-04 10:19:23-05',%s,%s,'XR-261204-001')''', (actors['owner']['id'], receipt))
    cur.execute('SELECT * FROM exceptions WHERE id=144')
    return dict(cur.fetchone())


def test_exception_144_gets_its_label_and_is_not_touched(client, db_cursor, world, actors):
    _apply(db_cursor, '105_lot_holds')
    before = _exception_144(db_cursor, actors)
    _apply(db_cursor, '113_owner_press_choice', '113_owner_press_choice')     # applied twice: one row
    db_cursor.execute('SELECT * FROM exceptions WHERE id=144')
    assert dict(db_cursor.fetchone()) == before
    press = client.get('/exceptions/144', headers=headers(actors['owner']['key'])).json()['owner_press']
    assert press['pressed_by'] == 'assistant' and press['words_are_summary'] is True
    assert press['label'] == "Pressed by assistant on Michael's instruction"
    assert press['go_ahead_words'] == ('Summary, not exact words: on December 4, 2026 Michael told the assistant in chat '
                                       'that his messenger had turned on the oven.')
    row, = presses(db_cursor, 144)
    assert row['source'] == 'label' and row['pressed_at'] == before['resolved_at'] and row['recorded_at'] > row['pressed_at']


def test_another_exception_numbered_144_gets_no_label(db_cursor, world, actors):
    _apply(db_cursor, '105_lot_holds')
    _exception_144(db_cursor, actors, receipt='MK-261203-999')
    _apply(db_cursor, '113_owner_press_choice')
    assert presses(db_cursor, 144) == []


def test_a_recorded_choice_cannot_be_changed_or_deleted_and_the_undo_refuses(client, db_cursor, holds, actors):
    _, exception_id = held_batch(client, db_cursor, holds, actors)
    assert release(client, exception_id, actors, **ASSISTANT).status_code == 200
    for sql in ("UPDATE owner_decision_presses SET pressed_by='michael',go_ahead_words=NULL",
                'DELETE FROM owner_decision_presses', DOWN.read_text()):
        db_cursor.execute('SAVEPOINT try_change')
        with pytest.raises(psycopg2.Error):
            db_cursor.execute(sql)
        db_cursor.execute('ROLLBACK TO SAVEPOINT try_change')
    assert len(presses(db_cursor, exception_id)) == 1


@pytest.mark.parametrize('values', ["'assistant',NULL,false,'button'", "'assistant','  ',false,'button'",
                                    "'michael','words',false,'button'", "'assistant','words',true,'button'"])
def test_the_table_itself_refuses_a_bad_choice(client, db_cursor, holds, actors, values):
    _, exception_id = held_batch(client, db_cursor, holds, actors)
    db_cursor.execute('SAVEPOINT bad')
    with pytest.raises(psycopg2.errors.CheckViolation):
        db_cursor.execute('INSERT INTO owner_decision_presses(exception_id,decision,pressed_by,go_ahead_words,'
                          f"words_are_summary,source) VALUES (%s,'released',{values})", (exception_id,))
    db_cursor.execute('ROLLBACK TO SAVEPOINT bad')


def test_undo_with_nothing_recorded_runs_twice_then_apply_again(db_cursor, holds):
    db_cursor.execute(DOWN.read_text())
    db_cursor.execute(DOWN.read_text())
    assert owner_press.active(db_cursor) is False
    db_cursor.execute(MIGRATION.read_text())
    assert owner_press.active(db_cursor) is True
    db_cursor.execute("SELECT relrowsecurity FROM pg_class WHERE relname='owner_decision_presses'")
    assert db_cursor.fetchone()['relrowsecurity'] is True


def _lists(client, actors):
    """Today's entries and the shift summaries of the worker and of Michael, by receipt number."""
    today = client.get('/receipts?summary=true', headers=headers(actors['owner']['key']))
    assert today.status_code == 200, today.text
    rows, hashes = {}, []
    for role in ('floor', 'owner'):
        shift = client.get('/reports/shift-summary', headers=headers(actors[role]['key']))
        assert shift.status_code == 200, shift.text
        doc = shift.json()
        hashes.append(doc['summary_hash'])
        rows.update({r['receipt_number']: r for s in doc['sections'] if s['key'] == 'made' for r in s['rows']})
        rows.update({r['receipt_number']: r for r in (doc.get('other_receipts') or {}).get('rows', [])})
    return {r['receipt_number']: r for r in today.json()['receipts']}, rows, hashes


def test_todays_entries_and_the_shift_summary_show_an_approval(client, db_cursor, kosher, actors):
    _, held = made(client, kosher, actors)
    done = approve(client, held, actors, **ASSISTANT).json()
    today, shift, _ = _lists(client, actors)
    for number in (done['receipt_number'], done['resolution_receipt_number']):
        for rows in (today, shift):
            press = rows[number]['owner_press']
            assert (press['pressed_by'], press['go_ahead_words']) == ('assistant', WORDS) and press['pressed_at']


def test_labelling_an_older_approval_leaves_a_confirmed_shift_summary_unchanged(client, db_cursor, items, actors):
    _apply(db_cursor, '101_kosher_oats_guard', '105_lot_holds')
    _, held = made(client, items, actors)
    done = approve(client, held, actors).json()
    today, shift, before = _lists(client, actors)
    assert all('owner_press' not in rows[done['receipt_number']] for rows in (today, shift))
    _apply(db_cursor, '113_owner_press_choice')
    today, shift, after = _lists(client, actors)
    assert all(rows[done['receipt_number']]['owner_press']['label'] == OLDER for rows in (today, shift))
    assert after == before


def test_todays_entries_and_the_shift_summary_show_a_release(client, db_cursor, holds, actors):
    batch, exception_id = held_batch(client, db_cursor, holds, actors)
    xr = release(client, exception_id, actors, **MICHAEL).json()['resolution_receipt_number']
    today, shift, _ = _lists(client, actors)
    for rows in (today, shift):
        assert rows[xr]['owner_press']['pressed_by'] == 'michael' and 'owner_press' not in rows[batch['receipt_number']]


@pytest.mark.parametrize('after_insert', [False, True])
@pytest.mark.parametrize('error', [RuntimeError('the connection broke'),
                                   HTTPException(409, {'error_code': 'TEST_REFUSED', 'message': 'refused'})])
def test_a_choice_that_cannot_be_stored_stops_the_whole_approval(client, db_cursor, kosher, actors, monkeypatch,
                                                                 error, after_insert):
    prepared, held = made(client, kosher, actors)
    real, called = owner_press.record, []

    def fails(cur, *args):
        called.append(args)
        if after_insert:
            real(cur, *args)
        raise error
    monkeypatch.setattr(owner_press, 'record', fails)
    try:
        assert approve(client, held, actors, **MICHAEL).status_code >= 400
    except RuntimeError:
        pass
    assert len(called) == 1
    # Read as the failed request left it: no choice, no posting, still waiting for Michael.
    assert presses(db_cursor, held['exception_id']) == [] and posted_count(db_cursor, prepared) == 0
    db_cursor.execute('SELECT status FROM exceptions WHERE id=%s', (held['exception_id'],))
    assert db_cursor.fetchone()['status'] == 'open'
    monkeypatch.setattr(owner_press, 'record', real)
    assert approve(client, held, actors, **MICHAEL).status_code == 200
    assert len(presses(db_cursor, held['exception_id'])) == 1


def test_carried_holds_show_the_press_of_the_hold_they_came_from(client, db_cursor, holds, actors):
    """Two batches: each packed lot shows its own batch's presses, never the other's."""
    from tests.test_kosher_oats_guard import prepare
    from tests.test_lot_holds import _empty, _wrong_oats_body
    from tests.test_lot_rehold import _pack_held
    batch, exception_id = held_batch(client, db_cursor, holds, actors)
    _empty(db_cursor, holds['sun_lot']['id'], holds['sunshine']['id'])
    packed = _pack_held(client, holds, actors)
    assert release(client, exception_id, actors, **ASSISTANT).status_code == 200
    draft = prepare(client, '/make/prepare', _wrong_oats_body(holds), actors['floor']['key'])
    other = commit(client, draft, actors['floor']['key'], acknowledged_warnings=[w['code'] for w in draft['warnings']])
    assert other.status_code == 200, other.text
    other = other.json()
    other_id = _exception_id(db_cursor, other['transaction_id'])
    assert release(client, other_id, actors, **MICHAEL).status_code == 200
    item = hold_again(client, exception_id, headers(actors['owner']['key']), **MICHAEL).json()['rehold_exception_id']
    rows = lot_holds.history(db_cursor, [packed['output_lot_id'], other['lot_id']])
    carried = {h['reason_code']: h for h in rows if h['lot_id'] == packed['output_lot_id']}
    assert carried['KOSHER_OATS_NOT_YASHAN']['carried'] and carried['KOSHER_OATS_NOT_YASHAN']['press']['go_ahead_words'] == WORDS
    assert carried['OWNER_REHOLD']['hold_press']['pressed_by'] == 'michael' and 'press' not in carried['OWNER_REHOLD']
    alone, = [h for h in rows if h['lot_id'] == other['lot_id']]
    assert alone['press']['pressed_by'] == 'michael' and 'hold_press' not in alone
    assert presses(db_cursor, item)[0]['decision'] == 'held_again'


def test_a_name_picked_on_an_approved_browser_is_still_not_the_owner():
    """Migration 091's approved browsers (not the four name buttons): unchanged, like every owner decision."""
    import permissions
    picked = {'id': 1, 'name': 'Michael', 'role': 'owner', 'key_kind': 'actor', 'via': 'selection', 'trusted_browser_id': 7}
    for action in ('rehold_lot', 'approve_exception'):
        assert permissions.permissions_for(picked)[action] is False
        with pytest.raises(HTTPException) as refused:
            permissions.require(action, picked)
        assert refused.value.detail['error_code'] == 'OWNER_PROOF_REQUIRED'


def test_the_gpt_schema_is_untouched():
    """No Custom GPT operation approves or releases, so the 30-operation schema needs nothing."""
    text = (ROOT / 'openapi-gpt-v3.yaml').read_text()
    assert '/exceptions' not in text and 'pressed_by' not in text
