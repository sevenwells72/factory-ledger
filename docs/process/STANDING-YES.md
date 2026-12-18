# Standing yes

Michael wrote this on December 18, 2026, at 9:25 AM New York time. It is recorded word for word. Where it differs from `COMPLETION-MODE.md` (for example the midday and evening slots, or one yes per release group), it wins until Michael says stop.

STANDING YES FROM MICHAEL, given December 18, 2026, 9:25 AM New York time. It holds until I say stop.

Any Claude Code session on the office Mac may release any finished work to the live system, and apply its database changes, at any hour of any day, without asking me, when ALL of these are true:
1. It is in docs/process/MASTER-TRACKER.md or fixes a fault in something already released. Nothing new.
2. Its latest review, by a different agent than its builder, is clean at the exact version being released. Immediately before the merge, the releasing session re-reads every review comment posted since the release request and does not merge while any says not to release.
3. GitHub's automatic tests pass with 0 failures on the exact version.
4. A staging proof passed for every database change and for anything that changes how postings or voids are calculated, forward and back.
5. The backup ends BACKUP OK immediately before the first live step.
6. The live system has been quiet for 30 minutes, and only one session touches production at a time.
7. It sends no new message to customers. Customer emails stay switched off.

What stays switched off until I say so: anything that changes Arturo's or Luz's daily routine. That means the pallet steps (database changes 125 and 130 to 134), the staging-area steps (160 to 164), packing entry and the low-stock approvals. Their code may be released switched off. A database change that changes nobody's routine, such as 126, may be applied.

After every release: check the live system. If a check fails, undo at once without asking me, by reversing the merge or running the undo file, and report.

Never under this yes: any correction to stock or lots, any owner-only button, any message to staff that I have not already approved, anything that costs money, the five deferred requirements, deleting any record, or switching off a safeguard.

Report every release as a comment on its pull request, and I will read the daily report.
