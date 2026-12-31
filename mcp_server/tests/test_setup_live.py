"""The live setup script with a fake Railway and a fake Factory Ledger.

Nothing real can be reached: every test replaces the Railway command, and any attempt to start
a program or open a web address that a test did not replace fails that test.
"""

import json
import subprocess
import sys
import threading
import urllib.error
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import pytest

from factory_ledger_mcp.config import PRODUCTION_LEDGER_ORIGIN, Settings

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import setup_live  # noqa: E402

REAL_FETCH = setup_live.fetch

HOST = "factory-ledger-mcp-production.up.railway.app"
URL = "https://" + HOST
LIVE = "synthetic-live-person-value"
MICHAEL = {"key_kind": "actor", "actor": {"id": 1, "name": "Blubber", "role": "owner"}}
APP = "11111111-1111-4111-8111-111111111111"
MINE = "22222222-2222-4222-8222-222222222222"
OTHER = "33333333-3333-4333-8333-333333333333"
CHANGING = {"add", "variable", "up", "down"}


@pytest.fixture(autouse=True)
def nothing_real(monkeypatch):
    def refuse(*args, **kwargs):
        raise AssertionError("a test tried to reach something real")

    monkeypatch.setattr(subprocess, "run", refuse)
    monkeypatch.setattr(setup_live, "fetch", refuse)


@pytest.fixture
def live(monkeypatch, tmp_path):
    class Live:
        calls = []
        who, project, made = MICHAEL, setup_live.PROJECT, MINE
        listed = {APP: "FastAPI", MINE: "factory-ledger-mcp"}
        hosts = [HOST]
        version, environment = "railway 5.91.2", setup_live.ENVIRONMENT
        add_answer = {"id": MINE, "name": "factory-ledger-mcp"}
        deployments = []  # one list of states per look; the last one repeats
        key_file, note, google = tmp_path / "owner", tmp_path / "note", tmp_path / "client.json"

        def write_google(self, uris):
            client = {"client_id": "id", "client_secret": "synthetic-secret", "redirect_uris": uris}
            self.google.write_text(json.dumps({"web": client}))

        def write_note(self, service=MINE, host=HOST):
            self.note.write_text(json.dumps({"service_id": service, "host": host}))

        def run(self, *args):
            monkeypatch.setattr(sys, "argv", ["setup_live.py", *args])
            setup_live.main()

        def configure(self, *extra):
            google = str(self.google)
            self.run("configure", "--google-file", google, "--email", "P@Example.invalid", *extra)

        @property
        def changes(self):
            return [
                c for c in self.calls
                if c[0][0] in CHANGING or (c[0][0] == "domain" and c[0][1] != "list")
            ]  # fmt: skip

    state = Live()
    state.calls, state.listed, state.deployments = [], dict(Live.listed), [["REMOVED"]]
    state.key_file.write_text(LIVE + "\n")
    state.key_file.chmod(0o600)
    state.write_google([URL + "/oauth/google/callback"])
    state.write_note()

    def railway(*args, value=None):
        state.calls.append((args, value))
        if args[0] == "--version":
            return state.version
        if args[0] == "environment":
            other = {"id": OTHER, "isLinked": state.environment != setup_live.ENVIRONMENT}
            mine = {"id": setup_live.ENVIRONMENT, "isLinked": not other["isLinked"]}
            return json.dumps({"environments": [mine, other]})
        if args[:2] == ("deployment", "list"):
            look = state.deployments
            now = look.pop(0) if len(look) > 1 else look[0]
            return now if isinstance(now, str) else json.dumps([{"status": s} for s in now])
        if args[0] == "status":
            return json.dumps({"id": state.project})
        if args[:2] == ("service", "list"):
            return json.dumps([{"id": k, "name": v} for k, v in state.listed.items()])
        if args[0] == "add":
            state.listed[state.made] = "factory-ledger-mcp"
            return json.dumps(state.add_answer)
        if args[:2] == ("domain", "list"):  # as Railway 5.91 answers
            return json.dumps({"domains": [{"domain": h, "type": "service"} for h in state.hosts]})
        return json.dumps({"domain": "https://" + state.hosts[0]}) if args[0] == "domain" else ""

    monkeypatch.setattr(setup_live, "railway", railway)
    monkeypatch.setattr(setup_live, "whoami", lambda key: state.who if key == LIVE else {})
    monkeypatch.setattr(setup_live, "KEY_FILE", state.key_file)
    monkeypatch.setattr(setup_live, "NOTE_FILE", state.note)
    monkeypatch.setattr(setup_live.time, "sleep", lambda seconds: None)
    return state


@pytest.mark.parametrize("command", ["create", "deploy", "turn-off", "configure"])
@pytest.mark.parametrize("flag", [(), ("--go",), ("--g",), ("--go-liv",)])
def test_nothing_changes_without_the_exact_go_live(live, command, flag):
    with pytest.raises(SystemExit):
        live.configure(*flag) if command == "configure" else live.run(command, *flag)
    assert live.calls == []


def test_check_changes_nothing(live, capsys):
    live.run("check")
    assert live.changes == [] and "Nothing was set up or changed" in capsys.readouterr().out


def test_create_notes_the_exact_service_it_made(live, capsys):
    live.note.unlink()
    del live.listed[MINE]
    live.run("create", "--go-live")
    assert [c[0][0] for c in live.changes] == ["add", "domain"]
    assert live.changes[1][0][-1] == MINE
    assert json.loads(live.note.read_text()) == {"service_id": MINE, "host": HOST}
    assert LIVE not in live.note.read_text()
    assert URL + "/oauth/google/callback" in capsys.readouterr().out


@pytest.mark.parametrize(
    "problem", ["exists", "noted", "project", "environment", "unreadable list", "old tool"]
)
def test_create_stops_on_a_surprise(live, problem):
    if problem != "noted":
        live.note.unlink()
    if problem != "exists":
        del live.listed[MINE]
    if problem == "project":
        live.project = "another-project"
    if problem == "environment":
        live.environment = "another-environment"
    if problem == "old tool":
        live.version = "railway 4.30.3"
    if problem == "unreadable list":
        live.listed = {}
    with pytest.raises(SystemExit):
        live.run("create", "--go-live")
    assert live.changes == []


@pytest.mark.parametrize(
    "problem", ["says A, list shows B", "no ID", "no name", "other name", "an old ID", "a twin"]
)
def test_create_trusts_only_the_id_railway_gives_back(live, problem, capsys):
    """Review 3, finding 2: another service with this name must never be the one noted."""
    live.note.unlink()
    del live.listed[MINE]
    if problem == "says A, list shows B":
        live.made = OTHER
    elif problem == "no ID":
        live.add_answer = {}
    elif problem == "no name":
        live.add_answer = {"id": MINE}
    elif problem == "other name":
        live.add_answer = {"id": MINE, "name": "FastAPI"}
    elif problem == "an old ID":
        live.add_answer = {"id": APP, "name": "factory-ledger-mcp"}
    else:
        live.made = OTHER
        live.listed[MINE] = "not-yet"  # becomes a second service with the same name
        live.add_answer = {"id": OTHER, "name": "factory-ledger-mcp"}
        real = setup_live.services
        looks = []

        def services():
            looks.append(1)
            if len(looks) == 2:
                live.listed[MINE] = "factory-ledger-mcp"
            return real()

        setup_live.services, restore = services, real
    try:
        with pytest.raises(SystemExit):
            live.run("create", "--go-live")
    finally:
        if problem == "a twin":
            setup_live.services = restore
    assert [c[0][0] for c in live.changes] == ["add"]  # no address was made for it
    assert not live.note.exists() and "redirect" not in capsys.readouterr().out


@pytest.mark.parametrize("command", ["check", "create", "configure", "deploy", "turn-off"])
def test_an_old_railway_tool_stops_before_the_key_is_read(live, monkeypatch, command):
    live.version = "railway 4.30.3"
    monkeypatch.setattr(setup_live, "live_key", lambda: pytest.fail("the key was read"))
    with pytest.raises(SystemExit):
        live.configure("--go-live") if command == "configure" else live.run(command, "--go-live")
    assert live.changes == []


def test_settings_reuse_the_live_key_and_start_the_real_service(live, capsys, monkeypatch):
    live.configure("--go-live")
    values = {args[2]: value for args, value in live.changes}
    assert values["MCP_ACTOR_KEY_MICHAEL"] == LIVE
    assert live.key_file.read_text() == LIVE + "\n"
    assert live.changes[-1][0][2] == "MCP_AUTH_MODE"
    for args, _ in live.changes:
        assert args[-2:] == ("--service", MINE) and "--skip-deploys" in args
    shown = capsys.readouterr().out + str([args for args, _ in live.changes])
    for name in ("MCP_ACTOR_KEY_MICHAEL", "MCP_GOOGLE_CLIENT_SECRET", "MCP_TOKEN_SECRET"):
        assert values[name] not in shown
    for name, value in values.items():
        monkeypatch.setenv(name, value)
    monkeypatch.setenv("RAILWAY_ENVIRONMENT_ID", "synthetic")
    settings = Settings.from_env()
    assert settings.environment == "production"
    assert settings.ledger_url == PRODUCTION_LEDGER_ORIGIN
    assert settings.drafts_enabled and not settings.writes_enabled


def service_problem(live, problem):
    if problem == "no note":
        live.note.unlink()
    elif problem == "damaged note":
        live.note.write_text('{"service_id": "factory-ledger-mcp", "host": "x"}')
    elif problem == "name moved to another service":
        live.listed = {APP: "FastAPI", OTHER: "factory-ledger-mcp"}
    elif problem == "renamed":
        live.listed[MINE] = "something-else"
    elif problem == "other address":
        live.hosts = ["someone-else.up.railway.app"]
    elif problem == "second address":
        live.hosts = [HOST, "someone-else.up.railway.app"]
    elif problem == "custom address":
        live.hosts = [HOST, "orders.example.invalid"]
    elif problem == "staging":
        live.write_note(host="factory-ledger-mcp-staging-production.up.railway.app")


SERVICE_PROBLEMS = [
    "no note", "damaged note", "name moved to another service", "renamed", "other address",
    "second address", "custom address", "staging",
]  # fmt: skip


@pytest.mark.parametrize("problem", SERVICE_PROBLEMS)
@pytest.mark.parametrize("command", ["configure", "deploy", "turn-off"])
def test_only_the_exact_noted_service_is_ever_touched(live, command, problem):
    service_problem(live, problem)
    with pytest.raises(SystemExit) as stopped:
        live.configure("--go-live") if command == "configure" else live.run(command, "--go-live")
    assert live.changes == []
    assert command != "turn-off" or "MAY STILL BE ON" in str(stopped.value)


@pytest.mark.parametrize(
    "problem", ["other person", "shared key", "open file", "link", "missing", "google"]
)
def test_configure_stops_before_any_change(live, problem, tmp_path):
    if problem == "other person":
        live.who = {"key_kind": "actor", "actor": {"id": 3, "name": "Luz", "role": "office"}}
    elif problem == "shared key":
        live.who = {"key_kind": "master", "actor": None}
    elif problem == "open file":
        live.key_file.chmod(0o644)
    elif problem == "link":
        live.key_file.rename(tmp_path / "real")
        live.key_file.symlink_to(tmp_path / "real")
    elif problem == "missing":
        live.key_file.unlink()
    else:
        live.write_google([URL + "/oauth/google/callback", "https://evil.example/callback"])
    with pytest.raises(SystemExit) as stopped:
        live.configure("--go-live")
    assert live.changes == [] and LIVE not in str(stopped.value)


def downs(live):
    return [args for args, _ in live.changes if args[0] == "down"]


def test_turn_off_locks_then_stops_it_and_checks(live, monkeypatch, capsys):
    live.deployments = [["SUCCESS", "REMOVED"], ["REMOVING", "REMOVED"], ["REMOVED", "FAILED"]]
    answers = iter([True, False, True, True, True])
    monkeypatch.setattr(setup_live, "is_off", lambda host: next(answers))
    live.run("turn-off", "--go-live")
    (lock, value), (down, _) = live.changes
    assert lock[2] == "MCP_AUTH_MODE" and value == "locked" and down[0] == "down"
    assert lock[-1] == down[-1] == MINE
    assert "is OFF" in capsys.readouterr().out and next(answers, "used up") == "used up"


def test_a_release_still_starting_is_waited_out_and_taken_down(live, monkeypatch, capsys):
    """Review 3, finding 3: A runs, B is building. Three quiet answers in between are not OFF."""
    building = [["BUILDING", "REMOVED"]] * 5 + [["DEPLOYING", "REMOVED"]] * 5
    live.deployments = [["BUILDING", "SUCCESS"], *building, ["SUCCESS", "REMOVED"], ["REMOVED"]]
    monkeypatch.setattr(setup_live, "is_off", lambda host: True)  # nothing answers all along
    live.run("turn-off", "--go-live")
    assert len(downs(live)) == 2 and live.deployments == [["REMOVED"]]
    assert "is OFF" in capsys.readouterr().out


@pytest.mark.parametrize(
    "state",
    ["BUILDING", "DEPLOYING", "INITIALIZING", "QUEUED", "WAITING", "NEEDS_APPROVAL", "SLEEPING",
     "CRASHED", "REMOVING", "SUCCESS", "SOMETHING_NEW"],
)  # fmt: skip
def test_never_off_while_any_deployment_could_still_come_up(live, monkeypatch, capsys, state):
    live.deployments = [[state, "REMOVED"]]
    monkeypatch.setattr(setup_live, "is_off", lambda host: True)
    with pytest.raises(SystemExit, match=f"MAY STILL BE ON.*{state}"):
        live.run("turn-off", "--go-live")
    assert "is OFF" not in capsys.readouterr().out


@pytest.mark.parametrize("unclear", ["not json", "{}", "[{}]", "[1]", "too many"])
def test_an_unclear_list_of_deployments_is_not_off(live, monkeypatch, unclear):
    if unclear == "too many":
        unclear = json.dumps([{"status": "REMOVED"}] * setup_live.MOST_DEPLOYMENTS)
    live.deployments = [unclear]
    monkeypatch.setattr(setup_live, "is_off", lambda host: True)
    with pytest.raises(SystemExit, match="MAY STILL BE ON"):
        live.run("turn-off", "--go-live")


def test_turn_off_says_so_loudly_when_it_is_still_on(live, monkeypatch):
    monkeypatch.setattr(setup_live, "is_off", lambda host: False)
    with pytest.raises(SystemExit, match="MAY STILL BE ON"):
        live.run("turn-off", "--go-live")


class Answer:
    def __init__(self, body):
        self.body = body

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return None

    def read(self, *args):
        return self.body


@pytest.mark.parametrize(
    "answer,off",
    [
        (Answer(b'{"auth": "locked"}'), True),
        (Answer(b'{"auth": "google"}'), False),
        (Answer(b"not json"), False),
        (Answer(b"[]"), False),
        (urllib.error.HTTPError(URL, 404, "", {}, None), True),
        (urllib.error.HTTPError(URL, 502, "", {}, None), False),
        (TimeoutError(), False),
    ],
)
def test_only_a_clear_answer_counts_as_off(monkeypatch, answer, off):
    def fetch(url):
        if isinstance(answer, Exception):
            raise answer
        return answer

    monkeypatch.setattr(setup_live, "fetch", fetch)
    assert setup_live.is_off(HOST) is off


def test_a_redirect_never_carries_the_key_anywhere(monkeypatch):
    seen = []

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            seen.append((self.server.server_port, self.headers.get("X-API-Key")))
            self.send_response(302)
            self.send_header("Location", f"http://localhost:{second.server_port}/stolen")
            self.end_headers()

        def log_message(self, *args):
            pass

    first, second = (HTTPServer(("127.0.0.1", 0), Handler) for _ in range(2))
    for server in (first, second):
        threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        monkeypatch.setattr(setup_live, "fetch", REAL_FETCH)  # to this computer only
        monkeypatch.setattr(setup_live, "LEDGER_URL", f"http://127.0.0.1:{first.server_port}")
        with pytest.raises(SystemExit) as stopped:
            setup_live.whoami(LIVE)
    finally:
        first.shutdown()
        second.shutdown()
    assert seen == [(first.server_port, LIVE)]
    assert LIVE not in str(stopped.value)
