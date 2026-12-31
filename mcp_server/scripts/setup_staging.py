#!/usr/bin/env python3
"""Turn on Google sign-in for the TEST-COPY connector. Run on Michael's Mac.

    python3 mcp_server/scripts/setup_staging.py ~/Downloads/client_secret_XXXX.json you@example.com

It never prints, saves or puts on a command line any password or key:

  1. checks the Google file is a web client that returns to this connector;
  2. makes a new personal key for Michael on the test copy, and a token secret;
  3. sends them straight to the connector's own Railway service (never to FL's);
  4. prints one line of SQL for the test database. It holds only the key's fingerprint
     (SHA-256), which cannot be turned back into the key.

After that SQL has run on fl-staging, deploy with --deploy. Nothing here can reach the
live system: every ID and address below belongs to the test copy.
"""

import argparse
import hashlib
import json
import re
import secrets
import subprocess
import sys
from pathlib import Path

PROJECT = "2206e070-d160-4528-a4f1-86a587ad88c3"
# Railway calls this environment "production"; it is where the staging services live.
ENVIRONMENT = "f4d219df-2fea-45e8-85de-466b36a86c07"
SERVICE = "factory-ledger-mcp-staging"
PUBLIC_URL = "https://factory-ledger-mcp-staging-production.up.railway.app"
LEDGER_URL = "https://fastapi-staging-production-dd7b.up.railway.app"
CALLBACK = PUBLIC_URL + "/oauth/google/callback"
# Checked read-only on fl-staging, 2026-12-31.
ACTOR = {"actor_id": 1000000028, "actor_name": "Michael", "actor_role": "owner"}
TARGET = ["--project", PROJECT, "--environment", ENVIRONMENT, "--service", SERVICE]
PACKAGE = Path(__file__).resolve().parents[1]


def stop(message):
    sys.exit("STOPPED, nothing more was changed: " + message)


def railway(*args, value=None):
    try:
        done = subprocess.run(["railway", *args], input=value, text=True, capture_output=True)
    except FileNotFoundError:
        stop("the Railway command-line tool is not installed on this Mac.")
    if done.returncode:
        # Railway's own output could repeat a value, so it is not shown.
        stop(f"Railway refused '{' '.join(args[:3])}'. Check that you are signed in to Railway.")
    return done.stdout


def google_client(path):
    try:
        client = json.loads(Path(path).expanduser().read_text())["web"]
        client_id, secret = client["client_id"], client["client_secret"]
    except (OSError, ValueError, KeyError, TypeError):
        stop("that is not a Google 'Web application' client file.")
    if CALLBACK not in client.get("redirect_uris", []):
        stop(f"the Google client must list this Authorized redirect URI: {CALLBACK}")
    return client_id, secret


def configure(path, email):
    email = email.strip().lower()
    if not re.fullmatch(r"[^@\s]+@[^@\s]+\.[^@\s]+", email):
        stop("give the Google email you will sign in with.")
    client_id, client_secret = google_client(path)
    if "--stdin" not in railway("variable", "set", "--help"):
        stop("this Railway tool is too old. Update it, then run this again.")
    key = secrets.token_urlsafe(32)
    person = ACTOR | {
        "email": email,
        "role": "admin_office_floor",
        "actor_key_env": "MCP_ACTOR_KEY_MICHAEL",
    }
    values = {
        "MCP_ENV": "staging",
        "MCP_WRITES_ENABLED": "false",
        "MCP_DRAFTS_ENABLED": "true",
        "MCP_LEDGER_API_URL": LEDGER_URL,
        "MCP_PUBLIC_URL": PUBLIC_URL,
        "MCP_GOOGLE_CLIENT_ID": client_id,
        "MCP_GOOGLE_CLIENT_SECRET": client_secret,
        "MCP_TOKEN_SECRET": secrets.token_urlsafe(48),
        "MCP_ACTOR_KEY_MICHAEL": key,
        "MCP_ALLOWED_USERS": json.dumps([person]),
        # Last: until everything else is in place the service stays locked.
        "MCP_AUTH_MODE": "google",
    }
    for name, value in values.items():
        railway("variable", "set", name, "--stdin", "--skip-deploys", *TARGET, value=value)
        print("set", name)
    fingerprint = hashlib.sha256(key.encode()).hexdigest()
    print("\nRun this once on the TEST database (fl-staging) only:\n")
    print(
        f"UPDATE actors SET key_hash='{fingerprint}' "
        f"WHERE id={ACTOR['actor_id']} AND name='{ACTOR['actor_name']}' AND role='owner';"
    )
    print("\nThen run this script again with --deploy.")


def deploy():
    railway("up", str(PACKAGE), "--path-as-root", "--detach", "--yes", *TARGET)
    print(f"Deploying. In a minute or two, check {PUBLIC_URL}/health")
    print('It should say "auth":"google" and "actor_mappings_verified":true')


def main():
    parser = argparse.ArgumentParser(
        description="Set up the test-copy connector.", allow_abbrev=False
    )
    parser.add_argument("google_file", nargs="?")
    parser.add_argument("email", nargs="?")
    parser.add_argument("--deploy", action="store_true", help="after the SQL has run")
    args = parser.parse_args()
    if args.deploy:
        deploy()
    elif args.google_file and args.email:
        configure(args.google_file, args.email)
    else:
        parser.error("give the Google file and your email, or --deploy")


if __name__ == "__main__":
    main()
