# Completion mode (owner, 2026-12-17)

Michael approved these rules on December 17, 2026. Where they differ from older text in `CLAUDE.md`, `AGENTS.md` or earlier standing rules, these rules win. Everything this file does not mention stays as it was.

## 1. The goal

Finish and release the existing requirements. Do not look for new improvements.

- The one list of work is `docs/process/MASTER-TRACKER.md`.
- A new idea goes to `docs/process/PARKED-IDEAS.md` in one line. It is not built.
- The only new work allowed outside the tracker is a fault on the live system that damages records or stops people from working.
- No requirement becomes optional or dropped without Michael's approval. Agents may only recommend deferring one.

## 2. Who may do what

### Agents go ahead, and report afterwards

- Building any requirement in the tracker that Michael has already decided.
- Tests, test repairs, wording, screen layout, documents and records.
- Review, and fixing what a review finds (at most three rounds).
- Opening, updating and rebasing pull requests. Closing a pull request that another one replaced.
- Everything on staging, including staging database changes and staging tests.
- Reading the live database (read-only) to check facts.
- Choosing which finished builds go into which release group, and in what order.

### One yes from Michael for a whole release group

A release group is a set of finished pull requests released together. Michael gets one short request that lists:

- the pull requests and what staff will notice, in plain words;
- every production database change by number;
- every TEST entry that will be recorded and voided on the live system;
- how it is undone if something is wrong.

His yes covers exactly that list. Anything added later needs a new yes.

### Michael's own yes, each time

- A business rule: who may do what, kosher and Yoshon rules, what staff must enter.
- Any correction to stock or lots on the live system.
- Owner-only buttons.
- Keys, sign-in, and anything that costs money.
- Messages to staff.
- Deferring or dropping a requirement.

Decisions are collected and brought to him together, each with a recommendation first.

### Never, whatever the hurry

- No live step without `~/Backups/fl/fl-backup-and-verify.sh` ending "BACKUP OK".
- Never roll Railway back to a version from before 9:44 AM on December 16, 2026.
- Never edit or delete transactions. Never block a real physical count correction.
- Never point tests at production or staging.
- Staging proof first for: how postings or voids are calculated, database changes, sign-in.
- Two different agents on every change to postings, voids, shipping or tracing: one builds, the other reviews.

## 3. Releases

- **Evening slot:** after 6 PM, after 30 quiet minutes on the live system, started by 10:30 PM. Any release group.
- **Midday slot:** after 30 quiet minutes. Only groups with no database change and no change to postings, voids or sign-in.
- A group is ready when: every pull request in it starts from the live version, the automatic tests pass on the combined branch, the review is clean, and the staging proof exists where section 2 requires it.
- **Re-read the reviews before merging (owner, 2026-12-18):** immediately before every merge into main, the releasing session re-reads every review comment posted since its release request, and does not merge while any of them says not to release.
- After a release: check the live system, change the tracker rows to LIVE, write the change-log entries, and send Michael one short report.

## 4. Branches

- Every new build starts from `main`. No pull request is built on top of another unreleased one.
- If two builds must touch the same code, the second waits for the first to be released, or both go into one pull request.
- Pull requests that are already stacked (351 to 361) are released in their existing order and not restacked.
- **Database change numbers (owner-approved process, 2026-12-17).** Lanes were picking the same numbers. From now on each lane takes new numbers only from its own range: Pallets and shipping papers 140 to 159, Staging area 160 to 179, Small gaps 180 to 199, anything else 200 and up. Numbers already used in open pull requests stay as they are until release. The session that prepares a release group checks for two database changes with the same number before it builds the combined branch, renumbers the later one (file name, the name it records itself under, its undo file and its tests together), and says so in the release request.

## 5. Records

- One `CHANGE_LOG.md` entry per pull request, written with `scripts/log_change.py` as its last commit.
- One row in `FACTORY_LEDGER_CHANGELOG.md` and one line in the global log per release group, written by the session that releases it.
- No separate record-only pull requests.

## 6. How Claude Code and Codex work together without Michael in the middle

- **The pull request is the meeting place.** Findings, answers and results are written as comments on the pull request, never passed through Michael.
- **Automatic tests** (`.github/workflows/tests.yml`) run on every pull request. A red result is the builder's to fix.
- **Automatic review:** Codex reviews every pull request when "Automatic reviews" is on for this repository. Claude can be called on any pull request by writing `@claude` in a comment once the Claude GitHub app is installed.
- **The shared list** is `docs/process/WORK-QUEUE.md`. Each session reads it when it starts, takes the first free job in its lane, writes its name and the time beside it, and marks it finished with the pull request number.
- **Lanes run side by side.** A session never waits for another lane unless the queue names a dependency.
- **Limits on the office Mac stay:** at most two code sessions and one full local test run at a time. The automatic tests on GitHub do not count toward that.

## 7. What Michael receives

- One progress report a day: what went live, what is ready, what is blocked, tracker totals.
- One request per release group.
- One list of decisions when there are any, with a recommendation for each.

## 8. Questions never stop the work (owner, 2026-12-17)

Michael wants every job to keep running when he is away. No session waits in its chat for an answer.

**When you have a question:**

1. Open a GitHub issue in this repository. Title: `QUESTION: ` plus the question in one plain sentence. Label: `question`. In the body: the choices, your recommendation, which requirement or pull request it is about, and what you will do in the meantime.
2. Keep working. Take the next job in your lane. If the question blocks the only job you have, build the most cautious choice (the one that blocks nobody on the floor, changes no stock, and is easiest to undo) and say so in the pull request, or skip the job.
3. When you finish each job, look at your open `question` issues for an answer.

**The question desk** is a Claude session that runs every hour. It reads open `question` issues and answers from what Michael has already decided: this file, every `docs/process/DECISIONS-*.md` file (newest first; a newer decision wins over an older one), `docs/process/MASTER-TRACKER.md`, `docs/audits/`, `CLAUDE.md` and the change logs. An answer names the decision it comes from, and the issue gets the label `answered`. An answer from the question desk carries the same weight as the recorded decision it quotes, and no more.

**What the question desk never answers.** It labels these `needs-michael`, and they go into his daily report:

- a new business rule that no recorded decision covers;
- any release, and any production database change;
- any correction to stock or lots;
- owner-only buttons;
- messages to staff or to customers;
- keys, sign-in, or anything that costs money.

For a `needs-michael` question the cautious choice in step 2 still applies, so building continues; only the release of that piece waits.

Only issues opened by the repository owner's own login count. Issues from anyone else are ignored.
