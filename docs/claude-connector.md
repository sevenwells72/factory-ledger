# Factory Ledger connector for Claude

Lets Claude, including Claude Duet, look things up in Factory Ledger and save an unfinished
order draft. Built December 31, 2026 from the October read-only connector
(`feat/mcp-readonly`), which it replaces. Code: `mcp_server/`.

**Status: working on the test copy. Nothing live.** On December 31, 2026 Michael signed in with
Google from Claude and used it in Claude Duet: product and order lookups matched the test
database, and one draft was saved only after his yes (draft `40328154`). No sales order and no
stock entry was created.

## What it can and cannot do

| | |
|---|---|
| Looks up | products, stock, lots, lot tracing, formulas, history, day summary, customers, orders, and a shipment preview (17 lookups) |
| Saves | an unfinished order draft on the existing **Office → New order → Needs details** screen |
| Cannot | create, change, cancel or ship an order; hold stock; receive, make, pack, adjust or void; change or discard a draft |

- A draft must be opened, reviewed and turned into an order by a person. A draft holds no stock.
- The customer and every product are checked against Factory Ledger by ID **and** exact name. If they disagree, nothing is saved.
- Anything the person did not say stays blank and is listed as missing.
- Repeating the same save does not make a second draft. A draft a person has changed is never overwritten.
- Drafts are off unless `MCP_DRAFTS_ENABLED=true`, and Arturo's floor role cannot save them.
- Claude is told to show the draft and get a yes first, and the action is marked as one that saves something. Whether Claude asks each time also depends on the person's own Claude settings. The protection that does not depend on Claude is that only a draft can be saved.

## Try it on the test copy

1. **Google (Michael, once).** In [Google Cloud, Clients](https://console.cloud.google.com/auth/clients), create a client of type **Web application**, named `Factory Ledger connector (test)`, with this Authorized redirect URI:

   `https://factory-ledger-mcp-staging-production.up.railway.app/oauth/google/callback`

   Download its JSON file. If the project's audience is External and in Testing, add the Google account that will sign in as a test user.
2. **Set it up (Mac with the Railway tool).** From this branch:

   `python3 mcp_server/scripts/setup_staging.py <the JSON file> <the Google email>`

   This makes a new test-copy key for Michael. His old test-copy key stops working, which can affect a staging check script that still uses it.
3. **Test database.** Run the one line of SQL it prints on **fl-staging** only. It holds a fingerprint, not a key.
4. **Deploy.** Wait a minute, then run `python3 mcp_server/scripts/setup_staging.py --deploy`. `/health` must say `"auth":"google"` and `"actor_mappings_verified":true`.
5. **Connect.** At [claude.ai/plugins](https://claude.ai/plugins): **Add → Add custom connector**, URL `https://factory-ledger-mcp-staging-production.up.railway.app/mcp`. Sign in with the same Google account.
6. **Check in a Claude chat, then in Duet:** look up a product, look up a customer, save one draft marked TEST, see it under Needs details on the test site, discard it there.

To turn it off, set `MCP_AUTH_MODE=locked` on that service and redeploy.

## Before the live system

Needs Michael's GO LIVE, a clean review by a different agent, and the test above passing in Duet.

- Create a **separate** Railway service with `MCP_ENV=production`. That setting locks it to the live Factory Ledger address; the test service cannot be pointed there.
- Use a separate Google client and token secret.
- Start with `MCP_DRAFTS_ENABLED=false` (lookups only), then switch drafts on.
- **Do not replace Michael's live personal key without checking who uses it.** The live record (`actors` id 1, name `Blubber`) was last used on December 28, 2026.
- Requirement B44 (dictated sales orders become drafts) is what this delivers. Marking it done in the tracker is Michael's call after the live test.

## Known limits

- One copy of the service at a time. After every restart or deploy, reconnect in Claude and sign in again.
- Claude can keep old sign-in details for a connector. If the service's sign-in address ever changes, remove the connector in Claude and add it again; Connect alone may not be enough.
