# Work queue

Read `docs/process/COMPLETION-MODE.md` first. Take the first free job in your lane, write who and when, and mark it finished with the pull request number. Requirement numbers refer to `docs/process/MASTER-TRACKER.md`. Everything that waits on a person is in `docs/process/WAITING-ON-PEOPLE.md`.

State as of December 19, 2026, 7:05 PM New York time.

## Release groups

### Live

| Group | Pull requests | Live since |
|---|---|---|
| 1 | 352 (practice recalls, clearer messages, join suppliers, paper type, week page) | December 17 (`ceceba12`, database changes 097 and 120) |
| 2 | 361 (three urgent fixes: 357, 358, 359) | December 17, 7:14 PM (`b05a0a1f`) |
| 3 | 351 with 356 (order drafts, test repairs; database change 121) | December 17, 7:46 PM (`fda22007`) |
| 4 | 377 (353 purchase orders, 354 one receipt per delivery, 355 short shipments; database changes 122 to 124) | December 17 (`aecc8b8f`) |
| — | 360 (Needs Attention counts) | December 17, 10:48 PM (`a3c28be8`) |
| 5 | 428 (392 held-lot notice, 393 Yoshon mark off season, 396 driver's bill of lading, 397 unmatched delivery photo) | December 18, 5:12 AM (`8548a521`) |
| Pallets | 445 (365, 384, 380, 398, 416, 418, 421, 385, 414, 394, 400) | December 18, 8:35 AM (`5450fccf`), code only |
| 6, staging area | 431 (370 to 375, 413, 415, fixes 425) | December 18, 9:09 AM (`11a1342e`), code only |
| Yoshon and counts | 434 (366, 367, 390; database change 126 applied the same morning) | December 18, 9:41 AM (`f18ffdd8`) |
| Codex night | 461 (435 with 467, 437, 440 with 466, 441, 443, 462). 444 (wording) left out | December 18 (`0241cd52`), code only |
| — | 473 (two Pallets links hidden while pallet entry is off) | December 18, 11:26 AM (`829f543b`) |
| — | 474 (a packing slip printed after Ready counts as the papers, issue 429) | December 18, 11:41 AM (`e3bc6470`) |

### Switched on

| When | What | On whose word |
|---|---|---|
| December 18, 9:44 AM | 126 (Yoshon marks) | Michael's standing yes |
| December 19, 6:40 to 6:45 PM | 160, 161, 162, 163, 164, 180, 181, 125, 130, 133, 131, 132, 134 | Michael's own yes of December 18 for Saturday evening |
| December 19, 7:01 PM | 182 (contact screen, only Michael) | Michael's own yes of December 19 |

Reports: pull request 477. The checks that evening were read-only. A walk-through of the six pallet steps passed on staging at the live version the same evening. Not yet proven together anywhere: the pallet switches with the staging-area, packing and low-stock switches. A Monday rehearsal on staging by the "Factory Ledger PR review" conversation is under way.

### Waiting for Michael's yes

| What | Pull request | Waits for |
|---|---|---|
| Clearer English and Spanish wording, 23 sentences | 444 (with 449) | Michael's approval of the sentences (issue 479) |
| Customer email sending (B47) | built, off | Michael's approval of the wording (issue 395) |

## Lanes

All four lanes (pallets and shipping papers, staging, small gaps, packing) are built, released and switched on. Nothing is left to build in them. The five deferred requirements (B31, B35, B44, B46, B73) stay deferred by Michael.

## Open jobs

| Job | Who | State |
|---|---|---|
| Stock redesign (Michael) | Codex, December 31, 8:49 AM New York | Finished all five layouts in #518 from af2cc5e8. Awaiting review. No release. |
| Enable the new layout for everyone (Michael) | Codex, December 30, 9:59 PM New York | Built in #517 from c23072d9. Enable the published changes in #513, #514 and #515 for all devices. |
| New layout follow-up (Michael) | Codex, December 30, 7:31 PM New York | Draft #515 fixes the five #514 findings and two tablet readability problems. Awaiting tablet feedback. Switch off. |
| New layout low stock and unsaved work (Michael) | Codex, December 30, 2:25 PM New York | Built in #514 from 84d9d631. Five review fixes added December 30 after 824ead72. Switch off. Awaiting re-review. |
| Dashboard redesign (Michael’s scope exception) | Codex, December 30, 11:14 AM New York | Built in #513, default off. Awaiting independent review and Michael’s GO LIVE |
| Review Customer PO line approval and pricing (Michael) | Codex, December 29, 12:30 PM New York | Built in #512. Awaiting Michael’s approval |
| Receive orders by product and readable order choices in both themes (Michael) | Codex, December 28, 12:22 PM New York | Built in #511. Awaiting review and Michael’s GO LIVE |
| Warning on the void screen when later entries still use the stock (issues 463 and 465, Michael's decision of December 18) | Claude Code builds, the "Factory Ledger PR review" conversation reviews | Started December 19. Needs a staging proof (it touches voids) |
| Two chance test failures (issues 480 and 481) | Claude Code, reviewed by another agent | Started December 19, tests only |
| Monday rehearsal on staging with production's switches | "Factory Ledger PR review" conversation | Started December 19; report goes on pull request 477 |
| Tell Luz and Arturo that Ready is set from the pallets and that the pickup email and bill of lading need pallets | Michael | Not sent; a message to staff needs his yes |

## Process jobs

| Job | Who | State |
|---|---|---|
| Six tests that fail on main every night between midnight and 5 AM New York | Codex built 430; Claude Code reviewed it clean | Done: 430 merged December 18 on Michael's decision (issue 436) |
| Require the "tests" check before any merge into main (Michael's yes, issue 407) | Claude Code | Still open: 430 is merged, but main is not yet protected (checked December 19). Do it after the two chance test failures are fixed (issues 480, 481) |
| Visual harness after the six releases | Claude Code | Done December 18. One changed screen, reported on 361: a failed save on Office shows its message twice. The harness's own step for the delivery form (S-45) is out of date |
| Branches on GitHub that are merged and safe to delete | Claude Code | 316 listed on December 18; none deleted |
| Turn on Codex automatic review; install the Claude GitHub app | Michael, once | Asked |

## Who is waiting on whom

| Waiting | On | For |
|---|---|---|
| Wording change 444 | Michael | Issue 479 |
| Customer email sending (B47) | Michael | Approval of the wording (issue 395) |
| Low-stock list (B36) | Arturo, then Michael | Arturo's amounts; Michael approves them |
| Pouch dates (B63) and the lot on repacked crumb cases (B64) | Arturo | What the pouch machine prints; what is stamped on the cases (issue 448) |
| Recount corrections (cards A31, A36) | Arturo, then Michael | The count, then Michael's yes to the correction |
| Luz's emails (card A50) | Luz | To say the first email arrived |
| Open questions | Michael | Issues 446, 458, 472 |
