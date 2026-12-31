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
# Every command and answer below was read in this version's own source. 4.30.3 lacks several.
OLDEST_TOOL = (5, 90)
# A deployment in one of these can never serve again. Every other state, also an unknown one,
# is treated as able to come up. SUCCESS is the only one `railway down` can remove.
FINISHED = {"REMOVED", "FAILED", "SKIPPED"}
MOST_DEPLOYMENTS = 1000  # the most Railway lists at once
OFF_CHECKS, OFF_WAIT = 150, 6  # 15 minutes: a release that is still building is waited out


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


def right_tool():
    """Before anything else, and before the live key is read."""
    found = re.search(r"\b(\d+)\.(\d+)\.\d+\b", railway("--version"))
    if not found or tuple(map(int, found.groups())) < OLDEST_TOOL:
        stop("the Railway tool on this Mac is too old for these steps. Run: railway upgrade")


def answer(*args):
    try:
        return json.loads(railway(*args))
    except ValueError:
        stop(f"Railway's answer to '{' '.join(args[:2])}' could not be read.")


def linked_here():
    """Is this folder linked to the right project AND environment? `railway add` uses both."""
    status = answer("status", "--json")
    if not isinstance(status, dict) or status.get("id") != PROJECT:
        return False
    listed = answer("environment", "list", "--json")
    rows = listed.get("environments") if isinstance(listed, dict) else None
    linked = [r.get("id") for r in rows or [] if isinstance(r, dict) and r.get("isLinked") is True]
    return linked == [ENVIRONMENT]


def addresses(found):
    """Every address in Railway's answer, whole, custom ones too. Anything unfamiliar stops."""
    if not isinstance(found, dict) or not ({"domain", "domains"} & set(found)):
        stop("Railway's list of addresses could not be read.")
    rows = found["domains"] if "domains" in found else [found["domain"]]
    hosts = [row.get("domain") if isinstance(row, dict) else row for row in rows or []]
    if not all(isinstance(host, str) and host for host in hosts):
        stop("Railway's list of addresses could not be read.")
    return [host.removeprefix("https://") for host in hosts]


def services():
    """{service ID: name}, or stop. The live app must be in the list, or it is not believed."""
    found = answer("service", "list", "--json", *PLACE)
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
    if addresses(answer("domain", "list", "--json", *PLACE, "--service", service)) != [host]:
        stop("that service's address is not the one noted when it was created.")
    return service, host


def check():
    right_tool()
    verified_key()
    print("OK   the live key on this Mac works and belongs to Michael. It will be reused.")
    linked = linked_here()
    print("OK  " if linked else "TODO", "this folder is linked to gleaming-solace, production")
    exists = SERVICE in services().values()
    print(f"OK   {SERVICE} exists" if exists else "TODO create the service")
    print("Nothing was set up or changed. (Factory Ledger notes when a key was last used.)")


def create():
    right_tool()
    verified_key()
    if not linked_here():
        stop("link this folder to gleaming-solace and its production environment (railway link).")
    before = services()
    if SERVICE in before.values() or NOTE_FILE.exists():
        stop(f"{SERVICE} already exists or was set up before. Look at it before going on.")
    # Only the ID Railway gives back for THIS request counts. Never one found by its name.
    made = answer("add", "--service", SERVICE, "--json")
    service = made.get("id") if isinstance(made, dict) else None
    if not UUID.fullmatch(str(service)) or made.get("name") != SERVICE or service in before:
        stop("Railway did not say which service it made. Look in Railway before going on.")
    now = services()
    if [key for key, name in now.items() if name == SERVICE] != [service]:
        stop("the service Railway made is not the only one with that name there. Look in Railway.")
    hosts = addresses(answer("domain", "--json", *PLACE, "--service", service))
    if len(hosts) != 1 or not DOMAIN.fullmatch(hosts[0]):
        stop("the service was created, but its web address could not be read. Look in Railway.")
    host = hosts[0]
    NOTE_FILE.parent.mkdir(parents=True, exist_ok=True)
    NOTE_FILE.write_text(json.dumps({"service_id": service, "host": host}) + "\n")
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
    right_tool()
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
    right_tool()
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


def deployment_states(at):
    """The state of every deployment of this service, or stop."""
    rows = answer("deployment", "list", "--json", "--limit", str(MOST_DEPLOYMENTS), *at)
    if not isinstance(rows, list) or len(rows) >= MOST_DEPLOYMENTS:
        stop("Railway's list of deployments could not be read in full.")
    states = [row.get("status") if isinstance(row, dict) else None for row in rows]
    if not all(isinstance(state, str) and state for state in states):
        stop("Railway's list of deployments could not be read in full.")
    return states


def turn_off():
    try:
        right_tool()
        service, host = pinned()
        at = [*PLACE, "--service", service]
        # Locked first, so nothing started from here on can come up open.
        name = "MCP_AUTH_MODE"
        railway("variable", "set", name, "--stdin", "--skip-deploys", *at, value="locked")
        print("Locked. Taking it down, and waiting out any release still starting (up to 15 min).")
        sure, reason = 0, ""
        for _ in range(OFF_CHECKS):
            try:
                states = deployment_states(at)
                if "SUCCESS" in states:
                    railway("down", "--yes", *at)
                left = sorted(set(states) - FINISHED)
                quiet = not left and is_off(host)
                reason = f"still there: {', '.join(left)}." if left else "it still answers."
            except SystemExit as unclear:  # one unclear answer: ask again, but it is not OFF
                quiet, reason = False, str(unclear)
            sure = sure + 1 if quiet else 0
            if sure == 3:
                print("The live connector is OFF: every deployment is gone. Checked three times.")
                return
            time.sleep(OFF_WAIT)
    except SystemExit as stopped:
        reason = str(stopped)
    raise SystemExit(
        f"THE LIVE CONNECTOR MAY STILL BE ON ({reason}) Remove it in Claude (Plugins), and in "
        f"Railway open {SERVICE}, cancel any deployment in progress and remove the active one."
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
