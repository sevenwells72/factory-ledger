# E. Production access reference (links verified 2026-10-28; accounts and sign-in updated 2026-12-15)

No passwords, keys or PINs are included here, and none should ever be put in a document, chat or URL.

## Links

| Interface | Production |
|---|---|
| Dashboard | `https://cns-factory-ledger.netlify.app/` |
| Record entry | `https://cns-factory-ledger.netlify.app/entry.html` |
| Office | `https://cns-factory-ledger.netlify.app/office.html` |
| Exceptions | `https://cns-factory-ledger.netlify.app/exceptions.html` |
| My notices | `https://cns-factory-ledger.netlify.app/notices.html` |
| Unmatched deliveries | `https://cns-factory-ledger.netlify.app/unmatched-deliveries.html` |
| Week (Michael only) | `https://cns-factory-ledger.netlify.app/weekly.html` |
| Shift Summary | `https://cns-factory-ledger.netlify.app/shift-summary.html` |
| Receipt lookup / Today | `https://cns-factory-ledger.netlify.app/receipt.html` (`?view=today`) |
| History | `https://cns-factory-ledger.netlify.app/history.html` |
| Traceability | `https://cns-factory-ledger.netlify.app/traceability.html` |
| FL Assistant | `https://cns-factory-ledger.netlify.app/fl-assistant.html` |
| Server (not for people) | `https://fastapi-production-b73a.up.railway.app` |
| Floor GPT, Office GPT (reading only) | In ChatGPT → My GPTs. The links are not recorded here |

**Test copy (staging):** the same page names on any other Netlify address, for example `https://deploy-preview-<N>--cns-factory-ledger.netlify.app/`. Its server is `https://fastapi-staging-production-dd7b.up.railway.app`.

### What each one connects to

| Interface | Back end | Database |
|---|---|---|
| Production dashboard / Assistant / both GPTs | Railway **FastAPI** (production) | Supabase **MyFirstProject** (production) |
| Any Netlify preview address | Railway **FastAPI-staging** | Supabase **fl-staging** (test data, names start with "STAGING") |

The staging server refuses to start if it is ever pointed at the production database. That guard was checked when staging was set up on Oct 7.

### How to tell production from staging

- **Look at the address bar.** Production is exactly `cns-factory-ledger.netlify.app`. Anything with `deploy-preview-` or `--` in front, or any other `.netlify.app` name, is **staging**.
- **Look at the data.** Staging products and customers are named "STAGING Test …", and staging uses a test owner called "Michael (staging)".
- **Look for the banner.** The test system shows a red banner "STAGING — test system" and `[STAGING]` in the page title. The live system shows none.

## Accounts in production (checked 2026-12-15)

| Account name | Role | Person |
|---|---|---|
| Blubber | owner | Michael (the name button says **Michael**) |
| Arturo | floor | Arturo |
| Luz | office | Luz |
| Miriam | office | Miriam |

### What each person may do with the name buttons

Use your own name. These tasks include the December 17 changes.

| | Michael | Luz | Miriam | Arturo |
|---|---|---|---|---|
| Receive, Make, Pack, Ship | Yes | Yes | Yes | Yes |
| Adjust, Found, shortages, lots with no supplier code | Yes | No | No | Yes |
| Create an order or a customer, or mark an order ready | Yes | Yes | Yes | Yes |
| Cancel or close a whole order | Yes | Yes | Yes | No |
| Save or finish customer drafts and purchases | Yes | Yes | Yes | No |
| View finished purchases | Yes | Yes | Yes | Yes |
| Join suppliers or undo a join | Yes | No | No | No |
| Review a shipment void after the order changed or closed | Yes | No | No | No |
| Change an order's lines or header | Yes | Yes | Yes | No |
| Correct an ordered quantity after shipping | Yes | Yes | No | No |
| Reopen an order; close one as "shipped, not recorded" | Yes | No | No | No |
| Expected deliveries | Yes | Yes | Yes | Yes |
| Request other voids | Any day | Own, same day | Own, same day | Own, same day |
| Approve extra-kosher entries; release a hold; put a batch back on hold | Yes | No | No | No |
| Enter something more than 14 days back | Yes | No | No | No |

This is what the server **allows**. Who **normally** does each job is in [08](08-standard-operating-procedures.md), SOP-2.

## How people sign in

- **Everyone taps their own name.** No key, password or PIN is needed. Personal keys and PINs still work for those who have one.
- **Both ChatGPT assistants** use a shared key that can only read. They can no longer record anything (since November 24, 2026).

## Identity risks

1. **A name is not a proof.** Anyone who can open the page can tap any name, including Michael. This was decided on purpose: the names say who did it.
2. **Shared devices:** change the name when another person takes over.
3. **Test and live pages look alike**, apart from the red STAGING banner. Live is exactly `cns-factory-ledger.netlify.app`.
