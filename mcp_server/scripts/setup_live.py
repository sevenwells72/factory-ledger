#!/usr/bin/env python3
"""Set up the LIVE connector. Only after Michael's GO LIVE; every changing command needs --go-live.

    python3 mcp_server/scripts/setup_live.py check
    python3 mcp_server/scripts/setup_live.py create --go-live
    python3 mcp_server/scripts/setup_live.py configure --google-file FILE --email EMAIL --go-live
    python3 mcp_server/scripts/setup_live.py deploy --go-live
    python3 mcp_server/scripts/setup_live.py turn-off --go-live

It makes a separate Railway service. It never touches the FastAPI service, the database, the
test connector, or Michael's existing live key: that key is reused as it is, because approved
corrections depend on it (~/.config/factory-ledger/blubber_key). No key, secret or token is
printed, saved or put on a command line. `create` notes the new service's ID and address in
~/.config/factory-ledger/live_connector.json (nothing secret), and every later step works only
on that exact service, after checking that Railway still shows the same ID, name and address.
"""

import argparse
import json
import re
import secrets
import stat
import time
import urllib.error
import urllib.request
from pathlib import Path

from setup_staging import ENVIRONMENT, PACKAGE, PROJECT, railway, stop

SERVICE = "factory-ledger-mcp"
LEDGER_URL = "https://fastapi-production-b73a.up.railway.app"
KEY_FILE = Path.home() / ".config/factory-ledger/blubber_key"
# Checked read-only on the live database, 2026-12-31. FL shows this person as "Michael".
ACTOR = {"id": 1, "name": "Blubber", "role": "owner"}
NOTE_FILE = Path.home() / ".config/factory-ledger/live_connector.json"
PLACE = ["--project", PROJECT, "--environment", ENVIRONMENT]
CALLBACK_PATH = "/oauth/google/callback"
DOMAIN = re.compile(r"\b([a-z0-9-]+\.up\.railway\.app)\b")
UUID = re.compile(r"[0-9a-f]{8}(-[0-9a-f]{4}){3}-[0-9a-f]{12}")


class NoRedirects(urllib.request.HTTPRedirectHandler):
    """A redirect would carry the live key to another address. None is ever followed."""

    def redirect_request(self, *args, **kwargs):
        return None


def fetch(request, timeout=20):
    return urllib.request.build_opener(NoRedirects).open(request, timeout=timeout)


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
    request = urllib.request.Request(LEDGER_URL + "/auth/whoami")
    request.add_unredirected_header("X-API-Key", key)
    try:
        with fetch(request) as response:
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
    """{service ID: name}, or stop. The live app must be in the list, or it is not believed."""
    try:
        found = json.loads(railway("service", "list", "--json", *PLACE))
    except ValueError:
        stop("Railway's list of services could not be read.")
    rows = found.get("services", []) if isinstance(found, dict) else found
    listed = {
        row["id"]: row["name"]
        for row in rows
        if isinstance(row, dict) and isinstance(row.get("id"), str) and row.get("name")
    }
    if "FastAPI" not in listed.values():
        stop("Railway's list does not show the live FastAPI service, so it cannot be trusted.")
    return listed


def pinned():
    """(service ID, address) of the service `create` made, checked against Railway right now."""
    try:
        note = json.loads(NOTE_FILE.read_text())
        service, host = note["service_id"], note["host"]
    except (OSError, ValueError, KeyError, TypeError):
        stop("there is no note of the live connector's service on this Mac. Run create first.")
    if not UUID.fullmatch(str(service)) or not DOMAIN.fullmatch(str(host)) or "staging" in host:
        stop("the note about the live connector's service is damaged.")
    if services().get(service) != SERVICE:
        stop("Railway does not show that service under the expected name any more.")
    domains = DOMAIN.findall(railway("domain", "list", "--json", *PLACE, "--service", service))
    if set(domains) != {host}:
        stop("that service's address is not the one noted when it was created.")
    return service, host


def check():
    verified_key()
    print("OK   the live key on this Mac works and belongs to Michael. It will be reused.")
    linked = linked_project() == PROJECT
    print("OK  " if linked else "TODO", "this folder is linked to the gleaming-solace project")
    exists = SERVICE in services().values()
    print(f"OK   {SERVICE} exists" if exists else "TODO create the service")
    print("Nothing was set up or changed. (Factory Ledger notes when a key was last used.)")


def create():
    verified_key()
    if linked_project() != PROJECT:
        stop("link this folder to the gleaming-solace project first (railway link).")
    before = services()
    if SERVICE in before.values() or NOTE_FILE.exists():
        stop(f"{SERVICE} already exists or was set up before. Look at it before going on.")
    railway("add", "--service", SERVICE, "--json")
    made = [key for key, name in services().items() if key not in before and name == SERVICE]
    if len(made) != 1 or not UUID.fullmatch(made[0]):
        stop("the new service could not be identified for certain. Look in Railway.")
    hosts = set(DOMAIN.findall(railway("domain", "--json", *PLACE, "--service", made[0])))
    if len(hosts) != 1:
        stop("the service was created, but its web address could not be read. Look in Railway.")
    host = hosts.pop()
    NOTE_FILE.parent.mkdir(parents=True, exist_ok=True)
    NOTE_FILE.write_text(json.dumps({"service_id": made[0], "host": host}) + "\n")
    print(f"Created {SERVICE}. It is empty and not running anything.")
    print(f"Address:              https://{host}")
    print(f"Google redirect URI:  https://{host}{CALLBACK_PATH}")


def google_client(path, callback):
    try:
        client = json.loads(Path(path).expanduser().read_text())["web"]
        client_id, secret = client["client_id"], client["client_secret"]
    except (OSError, ValueError, KeyError, TypeError):
        stop("that is not a Google 'Web application' client file.")
    if client.get("redirect_uris") != [callback]:
        stop(f"the Google client must list only this Authorized redirect URI: {callback}")
    return client_id, secret


def configure(google_file, email):
    email = email.strip().lower()
    if not re.fullmatch(r"[^@\s]+@[^@\s]+\.[^@\s]+", email):
        stop("give the Google email Michael signs in with.")
    service, host = pinned()
    url = "https://" + host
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
    at = [*PLACE, "--service", service]
    for name, value in values.items():
        railway("variable", "set", name, "--stdin", "--skip-deploys", *at, value=value)
        print("set", name)
    print("\nSettings are in place. Nothing is running yet. Next: deploy --go-live")


def deploy():
    service, host = pinned()
    at = [*PLACE, "--service", service]
    railway("up", str(PACKAGE), "--path-as-root", "--detach", "--yes", *at)
    print(f"Deploying the live connector. Then check https://{host}/health: it should say")
    print('"environment":"production", "auth":"google", "actor_mappings_verified":true')


def is_off(host):
    """True only if nobody can use it: no service answering, or one that says it is locked."""
    try:
        with fetch(f"https://{host}/health") as response:
            return json.load(response).get("auth") == "locked"
    except urllib.error.HTTPError as answer:
        return answer.code == 404  # Railway's own page when nothing is running there
    except (OSError, ValueError, AttributeError):
        return False  # unclear is not off


def turn_off():
    try:
        service, host = pinned()
        at = [*PLACE, "--service", service]
        # Locked first, so nothing can bring it back open; then take the running copy down.
        name = "MCP_AUTH_MODE"
        railway("variable", "set", name, "--stdin", "--skip-deploys", *at, value="locked")
        railway("down", "--yes", *at)
        sure = 0
        for _ in range(30):
            sure = sure + 1 if is_off(host) else 0
            if sure == 3:
                print("The live connector is OFF. Checked three times in a row.")
                return
            time.sleep(6)
        reason = "it still answers, or its answer is unclear."
    except SystemExit as stopped:
        reason = str(stopped)
    raise SystemExit(
        f"THE LIVE CONNECTOR MAY STILL BE ON ({reason}) Remove it in Claude (Plugins), and in "
        f"Railway open {SERVICE} and remove its active deployment."
    )


def main():
    parser = argparse.ArgumentParser(description="Set up the live connector.", allow_abbrev=False)
    parser.add_argument("command", choices=["check", "create", "configure", "deploy", "turn-off"])
    parser.add_argument("--go-live", action="store_true", help="Michael said GO LIVE")
    parser.add_argument("--google-file")
    parser.add_argument("--email")
    args = parser.parse_args()
    if args.command == "check":
        return check()
    if not args.go_live:
        stop("this changes the live setup. It needs Michael's GO LIVE and --go-live.")
    if args.command == "configure":
        if not (args.google_file and args.email):
            parser.error("configure needs --google-file and --email")
        return configure(args.google_file, args.email)
    return {"create": create, "deploy": deploy, "turn-off": turn_off}[args.command]()


if __name__ == "__main__":
    main()
