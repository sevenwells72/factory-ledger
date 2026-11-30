# Trace display, real BOLs and A1 merge — validation

2026-11-30. Branch `fix/trace-display-bol`, base `a915df95ae2519315f535bfd701158d89b456c2e` (fresh `origin/main`).

| Check | Result |
| --- | --- |
| Full Python, pinned 3.12, isolated local PostgreSQL | 7,907 passed; 7 failures, all reproduced on unchanged main; 87 additional cases; no new failures |
| Full JavaScript (`npm test`) | 752 passed; 0 failures/skips |
| Real-HTTP Playwright, local FastAPI + PostgreSQL | 390 actual requests carried `X-API-Key`; supplier labels, literal text, missing supplier record, 1440/820/390 px, light/dark; existing history/report/text/PDF flows passed |
| Production-detail fixture Playwright | Column layout, linked supplier and supplier-lot labels, missing record, recorded-total warning, toggle, responsive behavior and API-key header passed |
| Existing production-trace Playwright | Four viewport/theme combinations; keyboard, nested trace, retry, units and literal text passed |
| Build/static checks | Python compilation, dashboard JS syntax, architecture map, key-literal guard and whitespace passed |
| GPT source contracts | Office 3.5.2, exactly 30 operations; Floor 4.3.1, 22 operations; shipping can supply the real BOL |
| Merge migration 100 | 10 SQL statements and 2 PL/pgSQL blocks parsed without execution; safety contract tests passed; audit table and marker absent in local test database |

The full main comparison used a separate local PostgreSQL server with the same checked-in schema. Its archive initially lacked Git metadata, causing an extra harness-only key-literal failure. After restoring the Git index, that check passed. The seven remaining product failures are identical to this branch:

- `tests.test_order_create_review::test_legacy_stuck_partial_order_finishes_without_new_shipment[False]`
- `tests.test_order_create_review::test_legacy_stuck_partial_order_finishes_without_new_shipment[True]`
- `tests.test_sales_order_state_model.TestNoDeadlock::test_multi_product_ship_and_exit_do_not_deadlock`
- `tests.test_ship_order_idempotency::test_before_migration_088_the_commit_runs_unguarded`
- `tests.test_ship_order_service_line::test_commit_route_preserves_already_fulfilled_409s`
- `tests.test_trusted_browsers::test_flag_on_without_migration_reports_mode_on_but_unavailable_and_blocks`
- `tests.test_write_tickets::test_migration_up_down_up_and_marker_stability`

They concern existing ship-replay/schema assumptions, deadlock-test cleanup,
person-selection configuration and an old migration-down dependency. No
unrelated behavior or schema snapshot was changed to hide them.

New BOL tests cover omitted/blank values and every requested placeholder,
case and whitespace normalization, all three shipping ticket actions and four
legacy commit routes, real BOL persistence, unchanged historical placeholder
records and compatibility with pre-BOL receipt retry hashes. Receipt-reader
tests insert independent append-only correction fixtures; they do not run the
merge migration.

Migration 100 has not been applied anywhere, including local test databases.
Its SQL/PLpgSQL syntax and non-executing safety contract were checked; runtime
rehearsal and hosted verification remain future separately approved work. See
`docs/deployments/a1-supplier-merge.md` for scope and safeguards. No merge,
production deploy, production database write or live GPT edit was performed. Production
`GET /health` returned healthy during the read-only handoff check.

Claude Code cross-review remains pending: the local read-only CLI attempt
could not authenticate because its login expired. The PR carries the review
request; no completed Claude review or approval is claimed.

## Automatic PR-preview cleanup

Opening draft PR #247 automatically created Netlify preview
`6b0dc273b531491fb2e9018a` despite the commit's skip marker. It was a
`deploy-preview` for `fix/trace-display-bol`, not the production deploy.
The preview was deleted (HTTP 204), then its API lookup returned 404.
Production's published deploy remained `6b077d5094bd1da71c4ff614` before and
after deletion. No production setting was changed.

Netlify uses the PR title to skip PR previews, so #247 now carries
`[skip netlify]`. Keep that title while this work is held. Any future approved
squash merge must use a custom subject without a skip marker, or remove the
marker from the title as part of the separately approved release. The local
application tests above were completed before this documentation-only follow-up.
