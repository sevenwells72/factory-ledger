# Work queue

Read `docs/process/COMPLETION-MODE.md` first. Take the first free job in your lane, write who and when, and mark it finished with the pull request number. Requirement numbers refer to `docs/process/MASTER-TRACKER.md`. Everything that waits on a person is in `docs/process/WAITING-ON-PEOPLE.md`.

State as of December 18, 2026, 1:30 AM New York time.

## Release groups

### Live

| Group | Pull requests | Live since |
|---|---|---|
| 1 | 352 (practice recalls, clearer messages, join suppliers, paper type, week page) | December 17 (`ceceba12`, database changes 097 and 120) |
| 2 | 361 (three urgent fixes: 357, 358, 359) | December 17, 7:14 PM (`b05a0a1f`) |
| 3 | 351 with 356 (order drafts, test repairs; database change 121) | December 17, 7:46 PM (`fda22007`) |
| 4 | 377 (353 purchase orders, 354 one receipt per delivery, 355 short shipments; database changes 122 to 124) | December 17 (`aecc8b8f`) |
| — | 360 (Needs Attention counts) | December 17, 10:48 PM (`a3c28be8`) |

Undo proof for 121 to 124: run on staging on December 18 (3 seconds to undo, 4 to apply again, nothing lost). Written up on pull request 377.

### Waiting for Michael's yes, or being prepared

| Group | Release pull request | Holds | Still needs | Who prepares it |
|---|---|---|---|---|
| 5 | 428 | 392 (held-lot notice), 393 (Yoshon mark off season), 396 (driver's bill of lading), 397 (unmatched delivery photo). No database change | Release planned about 5 AM on December 18. GitHub's Python tests are red before 5 AM for a reason outside the group (see 430) | "Release groups 3/4" conversation (Claude Code) |
| Yoshon and counts | 434 (draft) | 366 (B74), 367 (B24), 390 (B59). Database change 126 | Reviews done, staging proof done, release request posted. Open: Michael's answer to issue 433; one more test run after 5 AM; bring up to date with main after group 5. Then Michael's yes | Night-jobs conversation (Claude Code) |
| 6 | 431 (draft) | Staging lane: 370 to 375, 413, 415 and the review fixes 425. Database changes 160 to 164 | Review of 425's last open item, GitHub's tests, staging proof for 160 to 164, release request | "Release groups 3/4" conversation |
| Pallets | 445 (draft) | 365, 384, 380, 398, 416, 418, 421 (the stack) and 385, 414, 394, 400. Database changes 125, 130 to 134 | Combined rehearsal found two faults at the door (398 with 418); fixes, GitHub's tests, staging proof, release request. Michael's answer to issue 429 | "Factory Ledger PR review" conversation (Claude Code) |

Order: 5 first. The other three touch different screens; whichever is ready next goes next, and each later one is brought up to date with main before its request.

## Lanes

| Lane | Built | Left | Builder / reviewer |
|---|---|---|---|
| Pallets and shipping papers | B28 (365), B11 (384), B13 (380), B65 (398), B29 (416), B69 (418), B27 (421), B54 (385, 414), B47 (394), B66 (400). All in group 445 | The two door faults; release. Nothing released yet | Claude Code / Codex |
| Staging | B26, B55, B43, B56, B57, B40, B39, B41 (370 to 375, 413, 415, fixes 425). All in group 431 | Last review item on 425; release | Codex / Claude Code |
| Small gaps | B23, B25, B70, B37 (group 5). B24, B59, B74 (group 434) | See "Built tonight by Codex" | Codex / Claude Code |
| Packing | B63 and B64 (435), built by Codex 2026-12-18 00:41 ET | Review faults open; Michael's answers to issues 432 and 448; staging proof | Codex / Claude Code |

### Built tonight by Codex, reviewed by Claude Code on December 18, not in any group yet

| Pull request | What | State |
|---|---|---|
| 435 | B63 and B64: find pouch packs by date, crumb repack loss | Faults found. Codex fixing on `codex/packing-day-fixes`. Needs issues 432 and 448 and a staging proof (it changes how Pack entries are calculated) |
| 437 | B08: one purchase match per delivery, one notice to Luz | Faults found. Conflicts with group 5 (397) in six files: waits until group 5 is live, then fixes |
| 440 | B36: Arturo proposes low-stock amounts, Michael approves | Faults found (database change must be 180, not 200). Codex fixing on `codex/stock-proposals-fixes`. Needs a staging proof |
| 444 | Clearer English and Spanish wording, 23 sentences | Faults fixed in 449; second review open. Wording needs Michael's yes |
| 441 | Tests for B15 and B16 | Clean; small fix under way. Questions 438 and 439 open |
| 443 | A test that walks one day on a phone in both languages | Clean; needs its change-log entry |
| 447 | Tracker rechecked | Clean; small corrections under way |

## Process jobs

| Job | Who | State |
|---|---|---|
| Six tests that fail on main every night between midnight and 5 AM New York | Codex built 430; Claude Code reviewed it clean | Waits for a merge. A session may not merge it without Michael (issue 436) |
| Require the "tests" check before any merge into main (Michael's yes, issue 407) | Claude Code | Waits for 430 to be merged and main to be green |
| Visual harness after the six releases | Claude Code | Done December 18. One changed screen, reported on 361: a failed save on Office shows its message twice. The harness's own step for the delivery form (S-45) is out of date |
| Branches on GitHub that are merged and safe to delete | Claude Code | 316 listed on December 18; none deleted |
| Turn on Codex automatic review; install the Claude GitHub app | Michael, once | Asked |

## Who is waiting on whom

| Waiting | On | For |
|---|---|---|
| Group 5 | The clock (5 AM) or a merge of 430 | Green tests |
| Group "Yoshon and counts" | Michael | Issue 433, then his yes |
| Pallets group | Michael | Issue 429 |
| 437 | Group 5 | To be live first |
| 435 | Michael | Issues 432 and 448 |
| 441 and the rest of B15, B16 | Michael | Issues 438 and 439 |
| Required tests check | Michael | Issue 436 (merge of 430) |
| Low-stock list (B36) | Arturo, then Michael | Arturo's amounts; Michael approves them |
| Pouch dates (B63) | Arturo | What the pouch machine prints |
| Recount corrections (cards A31, A36) | Arturo, then Michael | The count, then Michael's yes to the correction |
| Luz's emails (card A50) | Luz | To say the first email arrived |
