"""The setup script against a fake `railway` command: right service, no secret on show."""

import hashlib
import json
import os
import stat
import subprocess
import sys
from pathlib import Path

import pytest

from factory_ledger_mcp.config import Settings

SCRIPT = Path(__file__).resolve().parents[1] / "scripts/setup_staging.py"
CALLBACK = "https://factory-ledger-mcp-staging-production.up.railway.app/oauth/google/callback"
FAKE = """#!/bin/sh
if [ "$4" = "" ] && [ "$3" = "--help" ]; then echo "--stdin"; exit 0; fi
printf '%s\\n' "$*" >> "$LOG/args"
if [ "$1" = "variable" ]; then cat > "$LOG/$3"; fi
"""


@pytest.fixture
def run(tmp_path):
    fake = tmp_path / "bin/railway"
    fake.parent.mkdir()
    fake.write_text(FAKE)
    fake.chmod(fake.stat().st_mode | stat.S_IXUSR)
    log = tmp_path / "log"
    log.mkdir()

    def call(*args):
        env = {"PATH": f"{fake.parent}:{os.defpath}", "LOG": str(log)}
        done = subprocess.run(
            [sys.executable, str(SCRIPT), *args], capture_output=True, text=True, env=env
        )
        return done, log

    return call


def google_file(tmp_path, uris=(CALLBACK,), kind="web"):
    path = tmp_path / "client.json"
    client = {"client_id": "synthetic-id", "client_secret": "synthetic-secret"}
    path.write_text(json.dumps({kind: client | {"redirect_uris": list(uris)}}))
    return str(path)


def test_values_start_the_real_service_and_no_secret_is_shown(run, tmp_path, monkeypatch):
    done, log = run(google_file(tmp_path), "Person@Example.invalid")
    assert done.returncode == 0, done.stderr
    values = {p.name: p.read_text() for p in log.iterdir() if p.name.startswith("MCP_")}
    commands = (log / "args").read_text().splitlines()
    assert len(commands) == len(values) == 11
    assert all("--service factory-ledger-mcp-staging" in c for c in commands)
    assert all("--skip-deploys" in c and "--stdin" in c for c in commands)
    assert "MCP_AUTH_MODE" in commands[-1]
    shown = done.stdout + done.stderr + "\n".join(commands)
    for name in ("MCP_GOOGLE_CLIENT_SECRET", "MCP_TOKEN_SECRET", "MCP_ACTOR_KEY_MICHAEL"):
        assert values[name] not in shown
    key = values["MCP_ACTOR_KEY_MICHAEL"]
    assert f"key_hash='{hashlib.sha256(key.encode()).hexdigest()}'" in done.stdout
    # The exact values it sets are accepted by the connector itself.
    for name, value in values.items():
        monkeypatch.setenv(name, value)
    monkeypatch.setenv("RAILWAY_ENVIRONMENT_ID", "synthetic")
    settings = Settings.from_env()
    assert settings.hosted and settings.drafts_enabled and not settings.writes_enabled
    assert list(settings.allowed_users) == ["person@example.invalid"]


@pytest.mark.parametrize(
    "kwargs,email",
    [
        ({"kind": "installed"}, "a@example.invalid"),
        ({"uris": ["https://evil.example/callback"]}, "a@example.invalid"),
        ({}, "not-an-email"),
    ],
)
def test_wrong_input_changes_nothing(run, tmp_path, kwargs, email):
    done, log = run(google_file(tmp_path, **kwargs), email)
    assert done.returncode != 0 and "STOPPED" in done.stderr
    assert list(log.iterdir()) == []


def test_deploy_uploads_only_the_connector_to_its_own_service(run):
    done, log = run("--deploy")
    assert done.returncode == 0, done.stderr
    command = (log / "args").read_text()
    assert command.startswith(f"up {SCRIPT.parents[1]} --path-as-root")
    assert "--service factory-ledger-mcp-staging" in command
