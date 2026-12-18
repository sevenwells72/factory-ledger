# Saved customer orders and manual confirmation

Use migration 121 in a single transaction after the person choices (091), notices (109) and the usual order ticket schema. The application database owner reads the two private tables. No anonymous or authenticated web grants are needed. The protected source file is stored inside the database. Include the two tables in backup and retention planning. No bucket or inbound email configuration is needed.

## Before use

- Test the migration and the existing Office permission flow in an isolated environment. The dashboard needs its usual writes setting and a recognized office or owner identity. A name button has the same identity assurance as other Office writes. These actions do not add a PIN.
- Apply the marker before exposing the UI. The marker enables drafts independently of customer mail. The old New order path without a draft or source file still uses the existing rules.
- The existing weekday job runs `scripts/notice_reminders.py` at 8 AM New York time. It uses the existing notice people, email delivery and dashboard link settings. Keep the job and web application on the same release. Draft reminders count from the first save, with the first full working day ending at 11:59 PM. A Friday save appears Tuesday for the office and Wednesday for the owner. Editing does not restart the clock.
- The reminders contain a count and a link. They never contain an original, customer message, prices or a link that bypasses sign-in.

## Customer email is off by default

Set `ORDER_CONFIRMATION_EMAIL_ENABLED` to exactly `1` on the web application only after separate approval. Use the existing `RESEND_API_KEY` and `RECONCILIATION_EMAIL_FROM` for a verified sender. The reply address comes from the office lead's row in `notice_people`. The address must be valid and different from the sender. The existing staff sender also uses `ALERT_EMAIL_TO` for the owner and `DASHBOARD_URL` for links. Customer mail never falls back to those recipients. No additional scheduler is needed.

Before enabling, test using a fake transport. Review an order, check the customer and address, and check the English text against the ordered goods. Recording an order, loading the screen, reloading it and running the reminder job never send customer mail.

An attempt stores its reviewed envelope, actor and time before making the provider call. A successful result records the provider reference and time of acceptance. A previous success needs explicit repeat confirmation. A definitive failure allows a fresh preview. A timeout or interrupted request remains uncertain and blocks retries. Check the provider by attempt and time before considering any further action. There is no automated resend or operator override for uncertain delivery.

## The "ready for pickup" email

The second customer email uses the same module, the same switch (`ORDER_CONFIRMATION_EMAIL_ENABLED` and the other settings above), the same table and the same rules: a named office person or the owner reviews the text and clicks Send; nothing is scheduled, automatic or retried. There is no separate switch. Rows of this kind carry `"kind": "pickup"` inside the stored envelope; rows without it are confirmations. The marker is never sent to the mail provider. Send history, "already sent" and "uncertain" are kept apart for the two emails.

It may be sent only while the order is open, has a product line, is marked Ready to ship and still has something to ship. Otherwise the review screen gives the reason and the server refuses (`MAIL_NOT_READY`). The text holds the order number, the customer's PO if there is one, and per product only what is still to pick up: the ordered amount minus what posted shipments already took (the same rule as the Ready orders check, so a voided shipment counts back). A product with nothing left is left out. The rest is written in the unit of the order line when it is a whole number of them (cases stay cases), otherwise in pounds. When part of the order already left, one line says so before the list: "Part of this order was already picked up. Still to pick up:". An order with nothing shipped lists the products as ordered. A shipment recorded after the review screen was opened changes the text, so Send is refused (`MAIL_CHANGED`) until the screen is opened again. With the Pallets changes (125, 130, 131): while the order reads "Ready short: waiting for the office" the email is not offered and the server refuses (`MAIL_NOT_READY`), because nothing goes out until the office chooses. For the other Ready short cases ("ship as it is" chosen, the office rule off, corrected at the door) the list is what is on the pallets now, per product, not the ordered amount. The wording is not yet approved by the owner; he reviews it before customer email is turned on. It names no pickup hours or address; the customer replies to the office to arrange the pickup.

## Rollback

Turn off the customer switch, pause access to the new actions, allow pending sends to finish and check for unfinished work. In one transaction use `migrations/down/121_order_drafts_down.sql`. It removes the marker, dropping only empty tables. If either table contains evidence, both are retained under their existing restrictions. Roll back the UI and API together. Reapply the up file to restore access. No new order, shipment or stock record is reversed by this rollback.
