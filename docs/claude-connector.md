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
| Saves | in two steps, prepare then save: an unfinished order draft on the existing **Office → New order → Needs details** screen |
| Cannot | create, change, cancel or ship an order; hold stock; receive, make, pack, adjust or void; change or discard a draft |

- A draft must be opened, reviewed and turned into an order by a person. A draft holds no stock.
- Every product, and the customer when one is given, is checked against Factory Ledger by ID **and** exact name. If they disagree, nothing is saved.
- An order can be saved with the customer blank, as on the existing screen. It is then listed as missing. That is deliberate: a blank is safer than a guess. A line without a product is not accepted.
- Anything the person did not say stays blank and is listed as missing.
- **Two steps, one ticket.** `prepareOrderDraft` checks everything and saves nothing. `saveOrderDraft` saves exactly what was shown, by its ticket, which is good for one day. Repeating a save with the same ticket can never make a second draft, even after someone changed, finished or discarded the first. The same order entered again on purpose gets a new ticket, and Claude is shown any drafts already waiting for that customer.
- Tickets are kept in memory. If the service restarts after an unclear save, look in Needs details before entering the order again.
- A price per pouch is refused. Factory Ledger's order screen turns pouches into cases but keeps the price number, so $2 a pouch would become $2 a case. Claude must ask for the number of cases and the price per case. Pouches without a price are accepted.
- Numbers with more than 4 decimal places are refused, never rounded. Looking someone up by email address is refused, because lookups are kept in the server log.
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

## Going live

Prepared December 31, 2026. **Nothing below has been done.** It needs all three first: a clean
review by a different agent, the reviewed version running and working on the test copy, and
Michael's GO LIVE for exactly these steps.

`mcp_server/scripts/setup_live.py` does the work on the Mac that holds the live key. Every
command that changes something refuses to run without `--go-live`.

| Step | Who | What |
|---|---|---|
| 1 | agent | `check`: sets up nothing. Confirms the live key works and what is missing. Factory Ledger notes when a key was last used |
| 2 | agent | `create`: makes a separate, empty Railway service `factory-ledger-mcp`, notes its exact ID on this Mac, and prints its address. Every later step works only on that ID |
| 3 | Michael | makes a separate Google client, `Factory Ledger connector (live)`, with the printed redirect address, and downloads its file |
| 4 | agent | `configure`, then `deploy`; `/health` must say `production`, `google` and `actor_mappings_verified: true` |
| 5 | Michael | adds the connector in Claude as `Factory Ledger`, and signs in |
| 6 | Michael | in Duet: compares two orders and one stock number with the live screens, saves one draft marked TEST, discards it on the live Needs details screen |

- **Michael's live key is reused, not replaced.** It is the file `~/.config/factory-ledger/blubber_key`, which approved corrections also use. No live database change is needed.
- **Railway tool:** version 5.90 or newer (`railway upgrade`). The script checks this before it reads the key. Its commands and answers were checked against the source of 5.90.6 and the option parser of 5.91.2, not against a signed-in Railway account. An unfamiliar answer stops it. The folder must be linked to gleaming-solace and its production environment.
- That key has owner rights in Factory Ledger. The connector's own code limits it to lookups and new drafts. It is stored as a variable on the connector's Railway service.
- Drafts are on from the start, because a draft holds no stock and creates no order.
- The live app, database, dashboard and staff screens are not deployed or changed.
- **To turn it off:** `python3 mcp_server/scripts/setup_live.py turn-off --go-live`. It locks the service, takes it down, waits out any release still starting (up to 15 minutes), and says OFF only when Railway shows no deployment that could still come up, three checks in a row. If it cannot be sure, it says so and what to do. Removing the connector in Claude also stops Claude using it.
- After it is proven, remove `Factory Ledger TEST` in Claude so the two are not confused.
- Requirement B44 (dictated sales orders become drafts) is what this delivers. Marking it done in the tracker is Michael's call after the live test.

## Known limits

- One copy of the service at a time. After every restart or deploy, reconnect in Claude and sign in again.
- Claude can keep old sign-in details for a connector. If the service's sign-in address ever changes, remove the connector in Claude and add it again; Connect alone may not be enough.
