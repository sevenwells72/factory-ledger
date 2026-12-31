"""The live setup script with a fake Railway and a fake Factory Ledger. Nothing real is reached."""

import json
import sys
from pathlib import Path

import pytest

from factory_ledger_mcp.config import PRODUCTION_LEDGER_ORIGIN, Settings

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import setup_live  # noqa: E402

URL = "https://factory-ledger-mcp-production.up.railway.app"
LIVE = "synthetic-live-person-value"
MICHAEL = {"key_kind": "actor", "actor": {"id": 1, "name": "Blubber", "role": "owner"}}


@pytest.fixture
def live(monkeypatch, tmp_path):
    class Live:
        calls, who, existing, project = [], MICHAEL, {"FastAPI"}, setup_live.PROJECT
        key_file = tmp_path / "owner"
        google = tmp_path / "client.json"

        def write_google(self, uris):
            client = {"client_id": "id", "client_secret": "synthetic-secret", "redirect_uris": uris}
            self.google.write_text(json.dumps({"web": client}))

        def run(self, *args):
            monkeypatch.setattr(sys, "argv", ["setup_live.py", *args])
            setup_live.main()

        def configure(self, *extra, url=URL):
            self.run(
                "configure", "--url", url, "--google-file", str(self.google),
                "--email", "Person@Example.invalid", *extra,
            )  # fmt: skip

        @property
        def changes(self):
            return [c for c in self.calls if c[0][0] in {"add", "domain", "variable", "up"}]

    state = Live()
    state.calls = []
    state.key_file.write_text(LIVE + "\n")
    state.key_file.chmod(0o600)
    state.write_google([URL + "/oauth/google/callback"])

    def railway(*args, value=None):
        state.calls.append((args, value))
        if args[0] == "status":
            return json.dumps({"id": state.project})
        if args[:2] == ("service", "list"):
            return json.dumps([{"name": name} for name in state.existing])
        return json.dumps({"domain": URL}) if args[0] == "domain" else ""

    monkeypatch.setattr(setup_live, "railway", railway)
    monkeypatch.setattr(setup_live, "whoami", lambda key: state.who if key == LIVE else {})
    monkeypatch.setattr(setup_live, "KEY_FILE", state.key_file)
    return state


@pytest.mark.parametrize("command", ["create", "deploy", "turn-off", "configure"])
def test_nothing_changes_without_go_live(live, command):
    with pytest.raises(SystemExit, match="GO LIVE"):
        live.configure() if command == "configure" else live.run(command)
    assert live.calls == []


def test_check_only_reads(live, capsys):
    live.run("check")
    assert live.changes == [] and "Nothing was changed" in capsys.readouterr().out


def test_create_makes_one_empty_service_and_prints_the_google_address(live, capsys):
    live.run("create", "--go-live")
    assert [c[0][:3] for c in live.changes] == [
        ("add", "--service", "factory-ledger-mcp"),
        ("domain", "--json", "--project"),
    ]
    assert URL + "/oauth/google/callback" in capsys.readouterr().out


@pytest.mark.parametrize("problem", ["exists", "project", "unreadable list"])
def test_create_stops_on_a_surprise(live, problem):
    if problem == "exists":
        live.existing = {"FastAPI", "factory-ledger-mcp"}
    elif problem == "unreadable list":
        live.existing = set()
    else:
        live.project = "another-project"
    with pytest.raises(SystemExit):
        live.run("create", "--go-live")
    assert live.changes == []


def test_settings_reuse_the_live_key_and_start_the_real_service(live, capsys, monkeypatch):
    live.configure("--go-live")
    values = {args[2]: value for args, value in live.changes}
    assert values["MCP_ACTOR_KEY_MICHAEL"] == LIVE
    assert live.key_file.read_text() == LIVE + "\n"
    assert live.changes[-1][0][2] == "MCP_AUTH_MODE"
    for args, _ in live.changes:
        assert args[-2:] == ("--service", "factory-ledger-mcp") and "--skip-deploys" in args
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


@pytest.mark.parametrize(
    "problem", ["other person", "shared key", "open file", "link", "missing", "google", "staging"]
)
def test_configure_stops_before_any_change(live, problem, tmp_path):
    url = URL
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
    elif problem == "google":
        live.write_google([URL + "/oauth/google/callback", "https://evil.example/callback"])
    else:
        url = "https://factory-ledger-mcp-staging-production.up.railway.app"
        live.write_google([url + "/oauth/google/callback"])
    with pytest.raises(SystemExit) as stopped:
        live.configure("--go-live", url=url)
    assert live.changes == [] and LIVE not in str(stopped.value)


def test_turn_off_locks_only_the_live_connector(live):
    live.run("turn-off", "--go-live")
    [(args, value)] = live.changes
    assert args[2] == "MCP_AUTH_MODE" and value == "locked" and "--skip-deploys" not in args
    assert args[-1] == "factory-ledger-mcp"
