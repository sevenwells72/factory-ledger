# Weekly view (card A49): release steps

Nothing here is done yet. Each production step needs Michael's yes.

No migration. No new setting on the web service. The page works as soon as the code is live.

## 1. The code

Merge the pull request. Railway deploys the server and Netlify deploys the page. Check, read-only:

- `weekly.html` as Michael shows the current week; **Week before** works.
- `GET /reports/weekly` as Luz, Arturo and Miriam answers 403 `OWNER_ONLY`; with the shared keys it is refused.

## 2. The Monday email (a new Railway cron service)

`scripts/notice_reminders.py` exists since migration 109, but no service runs it. Create one:

| Setting | Value |
|---|---|
| Name | `notice-reminders` |
| Start command | `python scripts/notice_reminders.py` |
| Schedule (UTC) | `0 12,13 * * 1-5` |
| Variables, as references to the existing services | `DATABASE_URL`, `ENVIRONMENT`, `PRODUCTION_DATABASE_HOST`, `RESEND_API_KEY`, `ALERT_EMAIL_TO`, and, where set on the nightly service, `RECONCILIATION_EMAIL_FROM` and `DASHBOARD_URL` |
| Watch list (the service's own settings) | `/*.py`, `/scripts/*.py`, `/requirements.txt`, `/runtime.txt` |

- Railway schedules run in UTC, so it runs twice; the script acts only on the run that falls at 8 AM in New York, summer and winter.
- It makes one notice for Michael each Monday, with a link to last week's page. A second run the same day makes none.
- The email goes to `ALERT_EMAIL_TO`. Confirm it still holds only Michael's address.
- The same service carries any later weekday reminder. Today there is no other.
- It also retries personal notice emails still owed to anyone, with the same rules as the nightly job.

Check on the first Monday: the log says `Reminders for <date>: weekly_view 1`, and Michael has one email.

## Undo

- Delete the cron service: no new Monday notice is made. One already made but not yet sent can still go out with the nightly job.
- Revert the pull request: the page goes. Delete the cron service first, so no email links to a page that is gone.
- No ledger data to undo. The page changes nothing in the ledger; like every screen, opening it updates the sign-in's own "last used" time.
