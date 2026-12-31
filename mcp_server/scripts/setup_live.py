#!/usr/bin/env python3
"""Set up the LIVE connector. Only after Michael's GO LIVE; every changing command needs --go-live.

    python3 mcp_server/scripts/setup_live.py check
    python3 mcp_server/scripts/setup_live.py create --go-live
    python3 mcp_server/scripts/setup_live.py configure --url https://NAME.up.railway.app \\
        --google-file FILE --email EMAIL --go-live
    python3 mcp_server/scripts/setup_live.py deploy --go-live
    python3 mcp_server/scripts/setup_live.py turn-off --go-live

It makes a separate Railway service. It never touches the FastAPI service, the database, the
test connector, or Michael's existing live key: that key is reused as it is, because approved
corrections depend on it (~/.config/factory-ledger/blubber_key). No key, secret or token is
printed, saved or put on a command line.
"""

import argparse
import json
import re
import secrets
import stat
import urllib.request
from pathlib import Path

from setup_staging import ENVIRONMENT, PACKAGE, PROJECT, railway, stop

SERVICE = "factory-ledger-mcp"
LEDGER_URL = "https://fastapi-production-b73a.up.railway.app"
KEY_FILE = Path.home() / ".config/factory-ledger/blubber_key"
# Checked read-only on the live database, 2026-12-31. FL shows this person as "Michael".
ACTOR = {"id": 1, "name": "Blubber", "role": "owner"}
TARGET = ["--project", PROJECT, "--environment", ENVIRONMENT, "--service", SERVICE]
CALLBACK_PATH = "/oauth/google/callback"
DOMAIN = re.compile(r"(?:https://)?([a-z0-9-]+\.up\.railway\.app)")


def live_key():
    if KEY_FILE.is_symlink() or not KEY_FILE.is_file():
        stop(f"the live key file is not on this Mac ({KEY_FILE}). Use the Mac that has it.")
    if stat.S_IMODE(KEY_FILE.stat().st_mode) & 0o077:
        stop("other users of this Mac can read the live key file. Fix that first (chmod 600).")
    key = KEY_FILE.read_text().strip()
    if not key:
        stop("the live key file is empty.")
    return key


def whoami(key):
    """Read-only: who does live Factory Ledger say this key belongs to?"""
    request = urllib.request.Request(LEDGER_URL + "/auth/whoami", headers={"X-API-Key": key})
    try:
        with urllib.request.urlopen(request, timeout=20) as response:
            return json.load(response)
    except (OSError, ValueError):
        # The error text is not shown because it could repeat what was sent.
        stop("live Factory Ledger did not accept the key, or could not be reached.")


def verified_key():
    key = live_key()
    who = whoami(key)
    if who.get("key_kind") != "actor" or who.get("actor") != ACTOR:
        stop("the live key does not belong to Michael's own record.")
    return key


def linked_project():
    try:
        return json.loads(railway("status", "--json")).get("id")
    except ValueError:
        stop("Railway's answer could not be read.")


def services():
    out = railway("service", "list", "--json", "--project", PROJECT, "--environment", ENVIRONMENT)
    try:
        found = json.loads(out)
    except ValueError:
        stop("Railway's list of services could not be read.")
    rows = found.get("services", []) if isinstance(found, dict) else found
    names = {row.get("name") for row in rows if isinstance(row, dict)}
    # The live app is always there. If it is missing, this answer is not what we think it is.
    if "FastAPI" not in names:
        stop("Railway's list does not show the live FastAPI service, so it cannot be trusted.")
    return names


def check():
    verified_key()
    print("OK   the live key on this Mac works and belongs to Michael. It will be reused.")
    linked = linked_project() == PROJECT
    print("OK  " if linked else "TODO", "this folder is linked to the gleaming-solace project")
    print("TODO create the service" if SERVICE not in services() else f"OK   {SERVICE} exists")
    print("Nothing was changed.")


def create():
    verified_key()
    if linked_project() != PROJECT:
        stop("link this folder to the gleaming-solace project first (railway link).")
    if SERVICE in services():
        stop(f"{SERVICE} already exists. Look at it before going on.")
    railway("add", "--service", SERVICE, "--json")
    match = DOMAIN.search(railway("domain", "--json", *TARGET))
    if not match:
        stop("the service was created, but its web address could not be read. Look in Railway.")
    print(f"Created {SERVICE}. It is empty and not running anything.")
    print(f"Address:              https://{match[1]}")
    print(f"Google redirect URI:  https://{match[1]}{CALLBACK_PATH}")


def google_client(path, callback):
    try:
        client = json.loads(Path(path).expanduser().read_text())["web"]
        client_id, secret = client["client_id"], client["client_secret"]
    except (OSError, ValueError, KeyError, TypeError):
        stop("that is not a Google 'Web application' client file.")
    if client.get("redirect_uris") != [callback]:
        stop(f"the Google client must list only this Authorized redirect URI: {callback}")
    return client_id, secret


def configure(url, google_file, email):
    url, email = url.strip().rstrip("/"), email.strip().lower()
    match = DOMAIN.fullmatch(url)
    if not match or not url.startswith("https://") or "staging" in url:
        stop("give the live connector's own https address, as printed by create.")
    if not re.fullmatch(r"[^@\s]+@[^@\s]+\.[^@\s]+", email):
        stop("give the Google email Michael signs in with.")
    client_id, client_secret = google_client(google_file, url + CALLBACK_PATH)
    key = verified_key()
    person = {
        "email": email,
        "role": "admin_office_floor",
        "actor_key_env": "MCP_ACTOR_KEY_MICHAEL",
        "actor_id": ACTOR["id"],
        "actor_name": ACTOR["name"],
        "actor_role": ACTOR["role"],
    }
    values = {
        "MCP_ENV": "production",
        "MCP_WRITES_ENABLED": "false",
        "MCP_DRAFTS_ENABLED": "true",
        "MCP_LEDGER_API_URL": LEDGER_URL,
        "MCP_PUBLIC_URL": url,
        "MCP_GOOGLE_CLIENT_ID": client_id,
        "MCP_GOOGLE_CLIENT_SECRET": client_secret,
        "MCP_TOKEN_SECRET": secrets.token_urlsafe(48),
        "MCP_ACTOR_KEY_MICHAEL": key,
        "MCP_ALLOWED_USERS": json.dumps([person]),
        "MCP_AUTH_MODE": "google",
    }
    for name, value in values.items():
        railway("variable", "set", name, "--stdin", "--skip-deploys", *TARGET, value=value)
        print("set", name)
    print("\nSettings are in place. Nothing is running yet. Next: deploy --go-live")


def deploy():
    railway("up", str(PACKAGE), "--path-as-root", "--detach", "--yes", *TARGET)
    print("Deploying the live connector. Then check its /health page: it should say")
    print('"environment":"production", "auth":"google", "actor_mappings_verified":true')


def turn_off():
    # Setting it without --skip-deploys restarts the service locked: every request is refused.
    railway("variable", "set", "MCP_AUTH_MODE", "--stdin", *TARGET, value="locked")
    print('Turning the live connector off. Check that /health says "auth":"locked".')


def main():
    parser = argparse.ArgumentParser(description="Set up the live connector.")
    parser.add_argument("command", choices=["check", "create", "configure", "deploy", "turn-off"])
    parser.add_argument("--go-live", action="store_true", help="Michael said GO LIVE")
    parser.add_argument("--url")
    parser.add_argument("--google-file")
    parser.add_argument("--email")
    args = parser.parse_args()
    if args.command == "check":
        return check()
    if not args.go_live:
        stop("this changes the live setup. It needs Michael's GO LIVE and --go-live.")
    if args.command == "configure":
        if not (args.url and args.google_file and args.email):
            parser.error("configure needs --url, --google-file and --email")
        return configure(args.url, args.google_file, args.email)
    return {"create": create, "deploy": deploy, "turn-off": turn_off}[args.command]()


if __name__ == "__main__":
    main()
