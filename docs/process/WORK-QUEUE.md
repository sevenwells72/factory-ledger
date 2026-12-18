# Work queue

Read `docs/process/COMPLETION-MODE.md` first. Take the first free job in your lane, write who and when, and mark it finished with the pull request number. Requirement numbers refer to `docs/process/MASTER-TRACKER.md`.

## Release groups (in this order)

| Group | Pull requests | Needs before release | State |
|---|---|---|---|
| 1 | 352 (six builds: practice recalls, clearer messages, join suppliers, paper type, week page) | Done | LIVE since 2026-12-17 (`ceceba12`, changelog row 418) |
| 2 | 361 (three urgent fixes: 357, 358, 359) | Done | LIVE since 2026-12-17 7:14 PM (`b05a0a1f`, changelog row 421) |
| 3 | 356 (test repairs), 351 (order drafts, database change 121) | Staging proof for 121, then Michael's one yes | LIVE 2026-12-17 7:46 PM ET (main `fda22007`, 121 applied) |
| 4 | 353 (purchase orders, 122), 354 (one receipt per delivery, 123), 355 (short shipments, 124) | Staging proof for 122 to 124, then Michael's one yes | Released through pull request 377 (this change) |

Groups 3 and 4 were already tested combined on the rehearsal branch, with database changes 121 to 124 run forward and back.

## Build lanes (start after group 2 is requested; all start from main)

| Lane | Jobs, in order | Builder | Reviewer | State |
|---|---|---|---|---|
| Pallets | B28 pallet entry, then B11, B67, B13, B29, B69, B65, then B27, B66, B54 | Claude Code | Codex | B28 built: pull request 365 (Claude Code, 2026-12-17), three Codex rounds done, needs staging proof for database change 125. B11 built: branch `feat/ready-from-pallets-b11` on top of B28, database change 130, no pull request yet (Claude Code, 2026-12-17). Next: B67 |
| Staging | B26, B55, B43, B56, B57, B40, B39, B41 | Codex, 2026-12-17 18:42 ET | Claude Code | Built, awaiting review and staging proof. B26 #370, B55 #371, B43 #372, B56 #373, B57 #374, B40 #375 updated for decisions #401–406. After #353 landed, B39 #413 and B41 #415. Only Arturo gets coconut bag discrepancy notices. |
| Small items | B36 low-stock levels, B24, B74, B77 (confirm, then build what is missing) | Codex, 2026-12-17 17:17 ET | Claude Code | Checked against main. B77 already works. B36, B24 and B74 need Michael’s decisions (see #362). |

## Process jobs

| Job | Who | State |
|---|---|---|
| Automatic tests on GitHub | Claude (cloud) | Running on every pull request since 2026-12-17. Python: 8,827 pass, 7 fail. The 7 are the tests pull request 356 repairs. JavaScript and browser: 1,020 of 1,021 pass |
| Browser test "Make screen: weighed batch output" passes on one run and fails on the next: find out why | Codex, 2026-12-17 17:17 ET | Fixed in #363 from main. Private test data, three parallel runs passed. |
| After 356 is live and the tests are green: require the "tests" check before any merge into main | Claude Code | Waits for 356 |
| Confirm the *to confirm* rows in the tracker, read-only | Codex | Free |
| Turn on Codex automatic review; install the Claude GitHub app | Michael, once | Asked |

## Waiting on people

| What | Who |
|---|---|
| Board cards A31, A36, A39, A56; requirements B15, B63, B64 | Arturo's answers (Michael sends the messages) |
| Board card A50 | Luz confirms the emails arrive |
| B01, B59, B60, and whether to defer B31, B35, B44, B46, B73 | Michael's decisions |
