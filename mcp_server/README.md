# Factory Ledger connector (MCP)

A separate Python service. It turns 17 lookups, and optionally one "save an order draft"
action, into calls to Factory Ledger's existing HTTP endpoints for Claude. FL
supplies the results and business rules. The service has no database credentials.

Setup, status and go-live conditions: [docs/claude-connector.md](../docs/claude-connector.md).

## Safety contract

- `MCP_WRITES_ENABLED=false` is the only accepted value. Orders, stock, shipments and voids
  cannot be changed here. Calls to historical write names return `write_blocked` before any FL
  request, and unknown names never reach FL.
- `MCP_DRAFTS_ENABLED` (default `false`) adds `prepareOrderDraft` and `saveOrderDraft`
  (`drafts.py`) on `/mcp` only, for owner and office people whose sign-in includes the
  `drafts.save` scope. Preparing saves nothing. Saving takes only a ticket and always posts a new
  draft (version 0) to `/order-drafts`. It cannot edit, discard or finish one.
- `/mcp` exposes all **17** lookups. `/office/mcp` (14) and `/floor/mcp` (12) are lookups only.
- The only POST lookups are `/products/resolve` and
  `/sales/orders/{order_id}/ship/preview`. `shipOrder` means **preview only**.
- Google verifies the user's identity, then the exact email must be allowlisted. Each entry pins
  an independently checked FL actor ID, exact name and role and points to that person's own
  `MCP_ACTOR_KEY_*` secret. Before serving requests, every key must pass `GET /auth/whoami` with
  exactly those fields. Wrong, shared, inactive or duplicate mappings stop startup.
- Every FL call carries only the signed-in person's key. The MCP bearer token,
  client default headers, cookies and shared API keys are never forwarded.
- `MCP_ENV=staging` and `MCP_ENV=production` each accept only their own pinned FL address.
  Other addresses, and local stubs on Railway, are refused.
- Locked mode serves health only and denies every MCP request. There is no
  anonymous or shared-key fallback if Google or actor setup is incomplete.
- Responses are bounded at 2 MB. Redirects, non-JSON responses and upstream 5xx
  details are refused. Timeouts do not retry. Valid FL results and business
  refusals are relayed without interpretation or new business rules.

## OAuth and runtime

The service is the client's authorization server; Google is its identity provider. It supports
OAuth authorization code + PKCE S256, dynamic client registration, issuer/resource discovery,
refresh rotation and revocation. Google ID tokens are checked for signature, issuer, audience,
expiry, nonce and verified email. Registration accepts only Claude's exact callback
(`https://claude.ai/api/mcp/auth_callback`). ChatGPT is off unless `MCP_CHATGPT_CALLBACK` holds the
one exact callback of that connection. The Google
callback is `/oauth/google/callback`.

Run **one process / one replica**. Login and replay/revocation state is bounded
in memory. Client registration survives restarts while access/refresh tokens
and codes do not: users must reconnect after a deploy/restart. This deliberate
limitation avoids accepting replayed/revoked tokens after state loss without
introducing another database. Rotate `MCP_TOKEN_SECRET` to invalidate client
registrations too. Removing an allowlist entry and redeploying removes access.
Uvicorn access logging is disabled because OAuth callbacks contain secret codes.
Do not enable HTTP debug logging or copy Railway variable values into logs.

## Development and tests

Python 3.12 and PostgreSQL 17 are required. The connector and the FL backend keep separate
environments; do not install one into the other.

```sh
uv sync --project mcp_server --python python3.12 --frozen
uv venv --python python3.12 .venv-test
uv pip install --python .venv-test/bin/python -r requirements.txt -r tests/requirements-test.txt
cd mcp_server && .venv/bin/ruff check . && .venv/bin/python -m pytest -q
```

These tests are outside root `pytest.ini`, so GitHub's automatic tests do not run them. They start
the **real FL app** with synthetic people on a private throwaway database, exercise every lookup,
save drafts, and compare every public table and sequence before and after. Google is replaced by
a local fake.

After changing FL's GPT schemas, regenerate the lookup list with
`mcp_server/.venv/bin/python mcp_server/scripts/build_catalog.py`.
