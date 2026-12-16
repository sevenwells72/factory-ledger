# Architecture map (code locator)

Where each part of Factory Ledger lives, so a session can open the right code and tests without scanning the repo. Product behaviour and staff workflows: `docs/operating-model/01-architecture.md`. Safety rules: `CLAUDE.md`.

Pointer syntax: file::text means search that file for that exact text (a section banner or `def` line). Never trust a line number written down anywhere. Get current lines with `grep -n 'RECEIVE ENDPOINTS' main.py`, then read about 200 lines from there. `scripts/check_architecture_map.py` fails if any path, file::text anchor or test glob below stops existing, or if a new `main.py` section or root module is missing from this map.

## Runtime shape

- **Backend:** one FastAPI app in `main.py`, about 21.1k lines, deployed to Railway. Railway redeploys only when root `*.py`, `Procfile`, `requirements.txt`, `runtime.txt` or `dashboard/dashboard_config.json` change. That watch list lives only in each repo-connected Railway service's own settings (Watch Paths); the old railway.json file was deleted (changelog row 363). The nightly jobs (exceptions-sweep, expire-tickets and their staging copies) also need `/scripts/**` there, or a script-only change does not redeploy them; `FOLLOWUPS.md` says which of them have it.
- **Feature modules:** files at the repo root expose `register_routes(app, api)`. Here `api` is the `main` module itself, so a feature module calls back into `main` as `api.<name>`. Before changing a `main.py` helper, run `grep -n 'api\.<name>' *.py`. Registration happens in `main.py::key_sessions.register_routes(app` and in the block near the end, `main.py::write_tickets.register_routes(app`.
- **Dashboard:** static HTML/JS in `dashboard/`, served by Netlify (`netlify.toml`, base `dashboard`). `dashboard/dashboard-runtime.js` picks the production or staging API.
- **Database:** Supabase Postgres. Changes go through `migrations/` (numbered NNN_name.sql files, reverts in `migrations/down/`). Older DDL still runs at startup, gated by marker rows: `main.py::# Connection pool (initialized on startup)`.
- **Custom GPTs:** schema `openapi-gpt-v3.yaml` (30-operation hard limit) and instructions `gpt-instructions-v3.md` (8,000-character limit), built with `build_gpt_instructions.py`. Floor and Office configs live in `gpt-configs/`.

## Modules

### Products, admin, health, audit
- Code:
  - `main.py::# PRODUCT SEARCH ENDPOINTS`, `main.py::# QUICK-CREATE PRODUCT ENDPOINTS`, `main.py::# PRODUCT VERIFICATION ENDPOINTS`
  - `main.py::# ADMIN PRODUCT & BOM MANAGEMENT`, `main.py::# REASON CODES ENDPOINT`
  - `main.py::# HEALTH & ROOT ENDPOINTS`, `main.py::# AUDIT / INTEGRITY CHECK ENDPOINT`
  - Supplies: `supplies.py` (`/supplies/inventory`, `/supplies/inventory/{product_id}/lots`, `/supply-requests` GET/POST/PATCH and the `SupplyRequestCreate` / `SupplyRequestUpdate` models; moved out of `main.py` in PR2). It is registered at `main.py::supplies.register_routes(app`, between the sales-order routes and `main.py::# SHIP ENDPOINTS`. It uses `api.verify_api_key`, `api.get_transaction`, `api.POSTED_LINES`, `api.fifo_lot_balances`, `api.ledger_quantity_unit` and `api.logger`. `main.py::def ledger_quantity_unit` stays in `main.py` because other dashboards and `exceptions_enforcement.py` use it. Inventory is read-only here; the supply-request writes touch only `supply_requests`, never transactions, lots or allocations.
  - Archive: `product_archive.py` (`POST /admin/products/archive` and `/unarchive`, Michael only, all-or-nothing; blocks an ingredient an active recipe still uses). Registered at `main.py::product_archive.register_routes(app`, right after `PUT /admin/products/{product_id}`. Archived = `products.active=false`; migration `migrations/093_product_archive.sql` adds only `archived_at` / `archived_by`. The on-hand lists (`/dashboard/api/inventory/finished-goods`, `/batches`, `/ingredients`) hide archived items unless `include_archived=true`; search keeps them, flagged. UI: `dashboard/archive.js` (Show archived toggle, row archive/restore, bulk, in-page confirm). One-off BS data step: `scripts/archive_bs_items.py` (dry run by default).
- Tests: `tests/test_archived_products_dashboard*`, `tests/test_product_archive.py`, `tests/test_archive_ui.js`, `tests/test_supplies.py`, `tests/test_health_v3.py`
- Risk: Medium; **High** for product flags used by ship or pack (case size, service lines)

### Inventory, lots, voids, history
- Code:
  - `main.py::# INVENTORY ENDPOINTS`, `main.py::# LOT ENDPOINTS`
  - `main.py::# ADJUST ENDPOINTS`, `main.py::# VOID TRANSACTION ENDPOINT`
  - `main.py::# TRANSACTION HISTORY ENDPOINTS`, `main.py::# LOT REASSIGNMENT ENDPOINTS`, `main.py::# FOUND INVENTORY ENDPOINTS`
  - `main.py::def void_transaction`
  - `lot_confirmation.py`, `supplier_lot_tickets.py`
- Rules: inventory sums only `transactions.status='posted'`. Never edit or delete transactions (see `VOID_SEMANTICS_RUNBOOK.md`). Never give pooled lots a single supplier lot.
- Hand additions: `stock_by_hand.py` (`live_at`, `receive`, `addition`, `require_paired_move`, `validate_pair`), migration `migrations/098_no_stock_by_hand.sql` and its down file. Shared posting cores and `ticket_actions.py` call the guards under lot locks. Lifetime allowance usage and paired-move identity use dedicated tables. Tests: `tests/test_no_stock_by_hand.py`; rollout: `docs/deployments/no-stock-by-hand.md`.
- Adjustment rules (migration `migrations/096_adjust_destinations.sql`, switched on by its marker): a ticket adjustment that removes stock picks one destination reason, or Wrong lot used / Data-entry error with a required note (`exceptions_enforcement.py::def resolve_reason`, `exceptions_enforcement.py::def destination_rules`, `exceptions_enforcement.py::def destination_order` for "Shipped but not recorded"); nothing over 500 lb is held (`exceptions_enforcement.py::def correction_review`). The owner email is `adjustment_alerts.py`: `adjustment_alerts.py::def queue_if_large` is called from `main.py::def _adjust_commit_core`, `main.py::def _found_commit_core` and the found-with-new-product route (savepoint, never raises), `adjustment_alerts.py::def deliver` sends one email per alert through `reconciliation.py::def send_email_once` (fixed `Idempotency-Key` and the whole stored payload per row, sender and recipients included; `sent` only on a confirmed answer, so a retry never sends a second copy); the shift summary words the email state from the outbox (`shift_summary.py::def owner_email_state`: emailed / pending / needs a manual check), and `scripts/exceptions_sweep.py::def send_adjustment_alerts` retries nightly. A HELD ticket keeps the reason it was held with even if the list retired it since (`held_reason` in `exceptions_enforcement.py::def resolve_reason`, passed from `write_tickets.py::def execute_commit`). Form: `dashboard/entry.js` with `dashboard/ledger-ui.js::function adjustReasons`. Tests: `tests/test_adjust_destinations.py`, `tests/test_adjust_destinations_browser.js`, `tests/visual/run-adjust-destinations.mjs`. Doc: `docs/deployments/adjust-destinations.md`.
- Count correction in own words (card 03.3, B10): every adjustment, any reason, carries at least 5 typed characters saying why (`REASON_WORDS_REQUIRED` at the end of `exceptions_enforcement.py::def resolve_reason`; a legacy note prefill does not count; a held ticket is approved as prepared). Form: the note box in `dashboard/entry.js` is always required. Tests: `tests/test_exceptions_enforcement.py`, `tests/test_pilot_entry_ui.js`.
- Tests:
  - `tests/test_void_*`, `tests/test_inventory_occurred_at.py`, `tests/test_lot_identity_047.py`
  - `tests/test_lot_confirmation.py`, `tests/test_batch_lot_balances_round_d.py`
  - `tests/test_phase1_ledger_integrity.py`, `tests/test_supplier_lot_tickets.py`
- Risk: **High**

### Receiving and expected receipts
- Code:
  - `main.py::# RECEIVE ENDPOINTS`, `main.py::def _receive_preview_core`, `main.py::def _receive_commit_core`
  - `expected_receipt_tickets.py`, `extraction.py`, `attachments.py`, `assistant_receive.py`
  - Prepare/commit tickets: `write_tickets.py`
  - PO-number matching, paperwork and late linking (`receive_matching.py`, migration `migrations/111_receive_po_matching.sql`): with the 111 marker the old "oldest open order" match is off (`main.py::def _receive_preview_core`, `_receive_commit_core`, `write_tickets.py::def validate_receive`). `receive_matching.py::def choose` matches by the picked order, else by PO number (same supplier and item, spaces/case/dashes ignored, exactly one order), else unmatched. `receive_matching.py::def after_receive` writes `receive_matches` (how it matched, paperwork: BOL photo / no paperwork with note / photo missing), opens a RECEIVE_PHOTO_MISSING exception (closed by `attach_missing_photo`, or waived with a typed reason by Michael, Luz or Arturo: `exceptions_enforcement.py::def named_waiver`, `def waiver_reason`) and sends notices through `person_notices.py`. Luz/Michael link later, to an open or closed order (`receive_order_links`, append-only, undo keeps the row; `order_was_closed` keeps a closed order closed on undo); received quantity counts dock matches and live links (`receive_matching.py::def received_filter`, used by `main.py::def expected_receipt_select_sql`, the settle query and `shift_summary.py`). Order oats mark `expected_receipts.oats_kind` (notice only). Routes `GET /receive/open-orders`, `GET /receive/unmatched`, `POST /receive/{transaction_id}/link`, `POST /receive/links/{link_id}/undo`.
- UI: `dashboard/receipt.js`, `dashboard/intake-logic.js`, `dashboard/entry.js`, PO/paperwork block `dashboard/receive-matching.js`, `dashboard/unmatched-deliveries.html` + `dashboard/unmatched-deliveries.js`, order oats mark in `dashboard/office.js`
- Tests:
  - `tests/test_receive_*`, `tests/test_expected_receipt*`, `tests/test_er_intake_logic*`
  - `tests/test_receive_po_matching.py`, `tests/test_receive_po_matching_concurrency.py`, `tests/test_receive_matching_ui.js`
  - `tests/test_final_receive_receipts.py`, `tests/test_floor_gpt_receive_contract.py`
- Risk: **High** for commit or lot rules; Medium for preview or UI

### Production (make), BOM, kosher, shift reports
- Code:
  - `main.py::# MAKE (PRODUCTION) ENDPOINTS`, `main.py::def _make_commit_core`
  - `main.py::# BOM ENDPOINTS`, `main.py::# PRODUCTION REQUIREMENTS`, `main.py::# PRODUCTION DAY SUMMARY`
  - `oat_bran_substitution.py`, `kosher_tiers.py`, `shift_summary.py`, `shift_receipts.py`
  - `kosher_oats.py` (kosher oats guard, migration `migrations/101_kosher_oats_guard.sql`, catalog data `migrations/102_kosher_oats_catalog.sql`): Sunshine/Setton/extra-kosher batches use only extra-kosher lots of `products.kosher_controlled` ingredients (Oats); other batches may use any oats, regular first (card 02.5; `preferred_tier` orders `pick` and the Make-screen list; `required_tier` is None for them, the old RESERVED/ONLY_KOSHER codes only describe past overrides); Sunshine/Setton products are not packed from other batches. Suggestions filter in `ticket_actions.choose_inputs`, `main.py::def _make_preview_core` and the legacy FIFO in `_make_commit_core`/`_pack_commit_core`; worker picks become overridable draft blockers in `ticket_actions.validate`; `kosher_oats.enforce_posted` re-checks the written lines in both posting cores. Overrides: `kosher_overrides` table, `kosher_override` lot event, KOSHER_OVERRIDE owner exception, owner email through `adjustment_alerts.py` (kind `kosher_override`). Owner-only `POST /lots/{lot_id}/kosher-upgrade` (registered last in `main.py`). UI: Override control in `dashboard/ledger-ticket.js`, lot labels in `dashboard/make-formula.js`. Off until the 101 marker exists.
  - Yoshon receiving (migration `migrations/103_yoshon_receiving.sql`): receiving a kosher-controlled ingredient needs `oats_kind` regular/yoshon (`kosher_oats.receive_tier`, called by `main.py::def _receive_preview_core` and `_receive_commit_core`); Yoshon creates the lot extra_kosher through `find_or_create_lot(kosher_tier=...)`, which the 103 trigger keeps. Extra-kosher ingredient lots are labelled "Yoshon" (`kosher_tiers.label`, `lot_fields`). UI: Regular/Yoshon buttons on the draft card (`dashboard/ledger-ticket.js`). Off until the 103 marker exists.
  - `yashan_season.py` (Yashan season dates, migration `migrations/106_yashan_seasons.sql`; cards 02.5-06/-08): `yashan_seasons` rows Michael sets (never edited; a change replaces the current rows). `lock_for_posting` takes a shared table lock before commit validation and in both legacy posting cores, serializing date edits with the whole posting. A newly required hold warning rejects the old ticket for fresh review. `kosher_oats.required_tier` and `kosher_oats.plan_violations` apply the Yashan rule only `in_season`; out of season Sunshine/Setton batches may use regular oats (still Yashan first via `preferred_tier`). Routes `GET /kosher/yashan-seasons` (everyone, `yashan_season.ROUTES` on the dashboard allowlist) and `PUT /kosher/yashan-seasons` (Michael's own key), registered after the kosher-upgrade route in `main.py`. Tests: `tests/test_yashan_season.py`, `tests/test_yashan_season_concurrency.py`.
  - `lot_holds.py` (lot holds, migration `migrations/105_lot_holds.sql`; card 02.5): with the 105 marker, a kosher-oats batch made with non-Yashan oats (rules in `kosher_oats.HOLD_RULES`) is saved, not refused. `kosher_oats.split` turns those violations into a `KOSHER_OATS_HOLD` acknowledgement (`ticket_actions.validate`, `write_tickets.py` warnings); `lot_holds.py::def after_post` (called before `kosher_oats.enforce_posted` in `_make_commit_core` and `_pack_commit_core`) holds the output lot, opens a KOSHER_OATS_HOLD owner exception, queues the owner email (`adjustment_alerts.py::def queue_kosher_oats_hold`, kind `kosher_oats_hold`) and carries holds from consumed lots. Held lots never ship: `kosher_tiers.py::def sale_lots` drops them, `lot_holds.py::def refuse` answers an explicit pick (`ship_tickets.py`, `main.py::def _sales_order_ship_plan`, legacy `/ship`), trigger `lot_hold_ship_guard` is the backstop. Carry and release lock the root hold rows in ID order and re-read after waiting; receipts report live per-lot hold state across all roots. Michael releases by resolving the exception as `released` (`exceptions_enforcement.py::def resolve_in_transaction`). Where the hold shows: `lot_holds.py::def mark` (lot pickers, receipt lots), `lot_holds.py::def flag` (Today's entries in `write_tickets.py::def receipt_summaries`; dashboard search, lot panel, Daily Entries and `/transactions/history` in `main.py`), `lot_holds.py::def flag_pairs` (rows that carry no lot id: the on-hand lot rows of `/dashboard/api/inventory/batches` and `/finished-goods`, `/dashboard/api/product/{id}/lots` and the lines of `/ledger/recent`, all in `main.py`; drawn by `renderBatchFamilyTable`, `renderFinishedGoodsPanels`, `openProductPanel` and `renderRecentEntries` in `dashboard/dashboard.js`), `lot_holds.py::def held_lots` (`GET /ship/lots` in `ship_tickets.py`), `lot_holds.py::def receipt_holds` (receipt `lot_holds`: held, or released by whom, when, with what note) and `lot_holds.py::def history` (trace report, `lot_trace.py::def report`); screens `dashboard/receipt.js`, `dashboard/entry.js`, `dashboard/shell.js`, `dashboard/history.js`, `dashboard/dashboard.js`, `dashboard/trace-report.js`. Tests: `tests/test_lot_holds.py`, `tests/test_lot_holds_concurrency.py`, `tests/test_lot_hold_markers_ui.js`.
  - Put a released batch back on hold (migration `migrations/112_lot_rehold.sql`, marker `112_lot_rehold`): `lot_holds.rehold_plan` (read-only: the batch and every lot made or packed from it via `lot_trace.forward`, on hand, shipped) and `lot_holds.rehold` (a new `OWNER_REHOLD` root hold on the batch, one carried row per downstream lot, and an open `LOT_REHOLD` review item). Routes `GET`/`POST /exceptions/{exception_id}/hold-again` in `exceptions_enforcement.py`, action `rehold_lot` in `permissions.py` (owner only; Michael's name button is enough, like `approve_exception`; not in `SELECTED_OWNER_ACTIONS`). Release: `LOT_REHOLD` is resolved as `released` with a note, like `KOSHER_OATS_HOLD`. Nothing in the ledger changes; shipped stock is only listed. Page: the owner-only "Released holds" group in `dashboard/exceptions.js`. Tests: `tests/test_lot_rehold.py`, `tests/test_background_startup_ui.js`.
  - `owner_press.py` (who pressed an owner-only button, migration `migrations/113_owner_press_choice.sql`, marker `113_owner_press_choice`; card A35): approving a held extra-kosher entry (`KOSHER_ATTESTATION`), releasing a wrong-oats hold (`KOSHER_OATS_HOLD`), putting a released batch back on hold and releasing that again (`LOT_REHOLD`) need `pressed_by` `michael` or `assistant`, and the assistant choice needs `go_ahead_words`. `owner_press.check` refuses a missing or unneeded choice in the approve route and `resolve_in_transaction` (`exceptions_enforcement.py`) and at prepare and commit of a resolve ticket (`resolution_receipts.py::def resolution_state`), and `owner_press.check_rehold` does it in the hold-again route; `owner_press.record` writes one append-only `owner_decision_presses` row per decision in the same transaction (the approval's row is written in `write_tickets.py::def execute_commit`). Shown as `owner_press` on exceptions and receipts, and as `press` on released holds (`lot_holds.history`, `receipt_holds`); `hold_press` says how a batch was put back on hold. Today's entries and the shift summary get it from `owner_press.for_tickets` (kept out of the shift summary's fingerprint). A decision locks `exceptions` in ROW SHARE mode before it reads the marker, so switching 113 on or undoing it never splits a decision. Nothing is asked or shown until the 113 marker exists. UI: the choice in `dashboard/exceptions.js`, the text in `dashboard/ledger-ui.js::function pressText`, `dashboard/receipt.js`, `dashboard/trace-report.js`, `dashboard/shift-summary.js`, `dashboard/assistant-display.js`. Tests: `tests/test_owner_press.py`, `tests/test_owner_press_concurrency.py`, `tests/test_owner_press_ui.js`.
- UI: `dashboard/runs.js`, `dashboard/shift-summary.js`, `dashboard/scheduler/`
- Tests:
  - `tests/test_production_*`, `tests/test_run_types.py`, `tests/test_oat_bran_*`, `tests/test_kosher_*`
  - `tests/test_recipe_corrections_078.py`, `tests/test_shift_*`
  - Weighed batch output (`weighed_output_lb` on `/make/prepare`, `main.py::def _make_weighed_output`): `tests/test_weighed_make_output.py`, `tests/test_weighed_make_browser.js` (`tests/visual/run-weighed-make.mjs`)
  - Coconut batch yield rule (`batch_yield.py`, migration `migrations/110_batch_yield.sql`): products with `products.batch_yield_factor` (the six coconut batches) book a Make at batches x formula total x factor (`main.py::batch_yield.per_batch_output`); the Pack form's "This finishes the batch" box (`finishes_batch`, `dashboard/entry.js`) and over-packs within 10% settle the named batch lot with a `yield_difference` adjustment linked in `batch_yield_differences` (`ticket_actions.validate` / `post`); voids follow the pack (`main.py::def _append_transaction_correction`), and a restore of a settling pack is refused when unsafe (`batch_yield.py::def refuse_unsafe_restore`); the Pack lot lists also offer finished batches (`/entry/lots?pack_source=true`, `resolution.py::def build_router`); daily review lists unfinished batches (`reconciliation.py::def _unfinished_batches`); weekly view flag in `shift_summary.py`. Off until the 110 marker exists. Tests: `tests/test_batch_yield.py`
- Risk: **High** (ingredient consumption)

### Packing
- Code: `main.py::def _pack_preview_core`, `main.py::def _pack_commit_core` (inside the MAKE section), `main.py::def _post_prepared_inputs`
- Rule: add-in ingredients are deducted at pack time.
- Pack screen source list: every batch, plus any item an active finished product names in `parent_batch_product_id` (`resolution.py::PACK_SOURCE_FILTER`; the form asks for `product_type: 'pack_source'` in `dashboard/entry.js`). The form retries with `'batch'` when an older API answers 422. Tests: `tests/test_resolution.py`, `tests/test_pack_bulk_source.py`, `tests/test_pilot_entry_ui.js`.
- Extra pack sources (migration 099, `product_pack_sources`): approved links that let a finished product be packed from another item beside its usual `parent_batch_product_id` batch, for example a regular SKU from its Extra-Kosher (SS) twin batch. Read by `resolution.py::def pack_links` (Packed product list, source list), `main.py::def resolve_pack_add_ins` (no mismatch warning) and the make response's `pack_needed`. Returns nothing until 099 is applied. Tests: `tests/test_pack_extra_source_link.py`.
- Lot list with no pounds (cards 04.3/04.5): a Pack ticket may send `source_lot_ids` instead of `lot_allocations`; `pack_lot_list.py` splits cases x case size over the listed lots at prepare (every listed lot gets a share; a lot with nothing on the books takes an equal share and is flagged short at Record; the rest goes by book stock; amounts marked as an estimate) (`ticket_actions.py` pack branch), the split is frozen in the input plan and the draft carries `lot_split` plus a PACK_LOT_SPLIT note. A coconut batch product (migration 110) with "This finishes the batch" ticked is split oldest batch first instead (`pack_lot_list.oldest_first`), and the listed batches count as named for `batch_yield.plan`. Pack form: blank pounds in `dashboard/entry.js`. Tests: `tests/test_pack_lot_list.py`, `tests/test_batch_yield.py`.
- UI: `dashboard/pallet-calculations.js`
- Tests: `tests/test_*packing_slip*`, `tests/test_assistant_pack_review_c.py`, `tests/test_pallet_calculations.js`
- Risk: **High** (consumption)

### Shipping
- Code:
  - `main.py::# SHIP ENDPOINTS`, `main.py::def _ship_order_commit_core`
  - Retry guard: `main.py::def _ship_order_retry_guard` (migration `migrations/088_ship_order_idempotency.sql`)
  - `ship_tickets.py`
  - `ship_proof.py` (migration `migrations/107_ship_proof_required.sql`): with the 107 marker a ship ticket records only with a photo of the signed BOL, pickup receipt or packing slip, or "No signed copy" plus a typed note (shipment `proof_status='no_signed_copy'`, NO_SIGNED_COPY exception owned by Luz). `main.py::def ship` and `main.py::def ship_order` refuse commit mode (`ship_proof.refuse_legacy`). UI: No signed copy choice in `dashboard/entry.js`. Off until the 107 marker exists.
- Tests: `tests/test_ship_*`
- Risk: **High**

### Sales orders and customers
- Code:
  - `main.py::@app.post("/customers"`, `main.py::def _create_sales_order_core`
  - Routes `/sales/*` and `/export/*` sit between `main.py::# REASON CODES ENDPOINT` and `main.py::# ADMIN PRODUCT & BOM MANAGEMENT`, with no section banner. Find them with `grep -n '^@app.*"/sales' main.py`.
  - `order_tickets.py`, `customer_tickets.py`, `sales_document_tickets.py`
- UI: `dashboard/so-list.js`, `dashboard/so-detail.css`, `dashboard/office.js`, `dashboard/office-logic.js`
- Tests:
  - `tests/test_sales_order_*`, `tests/test_order_*`, `tests/test_customer_tickets.py`, `tests/test_resolve_customer.py`
  - `tests/test_orders_matrix_export.py`, `tests/test_direct_order_close_guard.py`, `tests/test_so_list_actions_ui.js`, `tests/test_office_*`
- Cancel as duplicate: read-only `GET /sales/orders/{order_id}/duplicate-check` (`order_tickets.py::def duplicate_check`, `order_tickets.py::def duplicate_candidates`: same customer, not cancelled, within 7 days, customer PO then exact lines) feeds the Office panel (`dashboard/office.js::function duplicatePanel`, action `cancel_duplicate`). Confirm runs the ordinary `cancel_order` ticket (prepare, then commit). `main.py::def _validate_state_reason` refuses a duplicate whose original is cancelled (`RELATED_SO_CANCELLED`). Order pickers auto-select an exact order code (`dashboard/office-logic.js::function exactOrder`). Tests: `tests/test_cancel_duplicate.py`, `tests/test_office_ui.js`, `tests/test_office_customer_ui.js`, `tests/visual/run-cancel-duplicate.mjs` (person-selection fixture).
- Office "Update order header": the form sends only the fields that differ from the order it loaded (`dashboard/office-logic.js::function build`, `headerLoaded` in `dashboard/office.js`); a cleared field goes as null and the `update_order_header` ticket saves it empty (`order_tickets.py::def post`), while the direct `PATCH /sales/orders/{id}` keeps "null = not given". Clearing the customer is refused (`CUSTOMER_REQUIRED`), and so is an English note cleared while a Spanish one stays (`NOTES_ENGLISH_REQUIRED`), both in `order_tickets.py::def validate`. Tests: `tests/test_order_tickets.py`, `tests/test_office_ui.js`, `tests/visual/run-office-header-clear.mjs` (person-selection fixture).
- Cancel order inputs: only the reason is required; the note and related order are optional for every cancel reason, and a supplied related order is still validated in `main.py::def _validate_state_reason`. Tests: `tests/test_cancel_optional_fields.py`, `tests/visual/run-cancel-optional.mjs` (person-selection fixture), `tests/visual/run-so-exit-actions.mjs`.
- Edit on the order page: the order detail's Edit order / Save changes records quantity, price, ship-by date and notes in place through the same tickets as Office (`dashboard/dashboard.js::async function saveOrderEdits`, `dashboard/dashboard.js::async function recordOrderTicket`: prepare, then commit, under the selected person; a blocker or a warning needing acknowledgement records nothing). Cased lines show cases beside pounds and take either (`dashboard/dashboard.js::function syncOrderLineQuantity`; pounds is what is saved), and the price names its basis (`dashboard/dashboard.js::function orderLinePriceBasis`, mirroring `main.py::def _order_line_contract`: priced per the unit the line was entered in). Tests: `tests/test_order_create_review.js`.
- Order page: add a product, cancel a line, who may change an order (Michael, 2026-12-15). Edit order also offers Cancel line (only on a line with nothing shipped; a reason is required) and Add product (product search through `/resolve`, unit, quantity, price), with live amounts and the order total by the PR 263 rule (`dashboard/dashboard.js::function orderLineAmount`, `function recalcOrderEditTotals`, `function addOrderNewLine`, `function collectOrderLineCancels`, `function collectOrderNewLines`). The server refuses a cancel without a reason (`order_tickets.py::class CancelLineRequest`, `CANCEL_REASON_REQUIRED`; a name sign-in on the direct `PATCH …/lines/{line_id}/cancel` route, which has no reason, gets the same refusal). Every line change, on the tickets and the direct routes, needs an open order, and on a partly shipped line cancelling (`LINE_PARTLY_SHIPPED`) and a price change (`LINE_PRICE_LOCKED_SHIPPED`) are refused (`main.py::def _order_line_edit_guard`, called by `def _update_order_line_core`, `def _cancel_order_line_core` and `order_tickets.py::def validate`). The page's amounts use FL's exact cents (`dashboard/dashboard.js::function halfUpCents`, `function pyRound` for lines from before PR 263), and a save stops if another name is chosen meanwhile (`samePerson` in `async function saveOrderEdits`). A cancelled line stays on the order, crossed out, with who, when and why read from its committed cancel ticket (`main.py::def get_sales_order`, `cancelled`); cancelled lines count in no order total. On the four-name screen only Luz, Miriam and Michael may add, change or cancel lines or change the header; Arturo views only (`permissions.py::ORDER_EDIT_ACTIONS`, `def person_allowed`, `PERSON_NOT_ALLOWED`); the page reads the grants from `/auth/whoami` (`dashboard/dashboard.js::async function loadOrderGrants`) and shows "View only". Tests: `tests/test_order_page_edit.py`, `tests/test_order_create_review.js`, `tests/visual/run-order-page-edit.mjs`.
- Risk: Medium; **High** when it touches allocations, ship or close
- Contract: `docs/order-create-contract.md`

### Traceability
- Code: `main.py::# TRACE ENDPOINTS`; trace tables come from migration 048
- Existing GPT traces: `main.py::def trace_batch`, `main.py::def trace_ingredient`, `main.py::def trace_supplier_lot` and their helpers retain origin/main behavior and response shapes; `ingredients` keeps `ingredient_lot_consumption` per row 270. No complete forward payload is attached to those routes.
- Explicit audit API: `main.py::def dashboard_api_lot_report` serves `GET /dashboard/api/lot-report/{lot_code}` with version 1, completeness and direction; authentication required. `lot_trace.py::def forward` uses five set-based queries (recursive closure plus four batch reads), no date/depth/fanout cap. `lot_trace_backward.py::class BackwardTrace` supplies the corrected current-ledger backward tree only for audit reports.
- Lot history: `lot_trace.py::def history`, called by `main.py::def dashboard_api_lot_history`; `GET /dashboard/api/inventory/{product_id}/lot-history` includes depleted stock and all receipts/production. One marker-gated `lot_holds.flag` lookup adds live `on_hold` flags; `dashboard/lot-history.js` shows the same badge as dashboard lot rows, including depleted held lots. Both new endpoints require the dashboard API key.
- Audit workflow UI: `dashboard/lot-history.html`, `dashboard/lot-history.js`, `dashboard/lot-history.css` opens from inventory and supplies rows; `dashboard/trace-report.js` shares complete transaction evidence across screen, print/PDF and text. Tests: `tests/test_lot_history_trace.py`, `tests/test_trace_report.js`, `tests/visual/run-lot-history.mjs` (real local HTTP/PostgreSQL and API-key header assertions; no route stubs), invoked by `tests/test_lot_history_browser.js` in the default Node suite / npm test. Run JS after pytest, not concurrently against the local test database. The report page accepts only the versioned report shape, with a report-only 120-second timeout and visible building/error states.
- UI: `dashboard/traceability.html`; the Production calendar's Made/Packed drill-down (`GET /dashboard/api/production/trace`) renders in `dashboard/dashboard.js::function renderProductionTrace` (Made rows: Ingredient | Quantity | Lot Information table and the Summary / Full Traceability toggle, `localStorage` `fl-production-detail-view`; Packed rows keep the text lines). Each Made transaction also carries `recorded_inputs` from `main.py::def _recorded_make_inputs` (signed ticket `payload.specification.requirements`, else `ingredient_lot_consumption`; null when neither); `dashboard/dashboard.js::function reconcileIngredients` shows a warning icon when they differ from the lot lines, while Quantity stays the lots total
- Tests: `tests/test_trace_*`, `tests/test_production_trace.py`, `tests/visual/run-production-trace.mjs`, `tests/visual/run-production-detail.mjs` (real 2026-11-06 data in `tests/visual/fixtures/production-detail-2026-11-06.json`), `tests/test_trace_batch_input_tree.py`, `tests/visual/run-traceability-backward.mjs` (BB110927 report rendering and stale/incomplete API-shape refusal)
- Docs: `docs/traceability/`
- Risk: **High**

### Dashboard (Netlify)
- Shell: `dashboard/index.html`, `dashboard/dashboard.js`, `dashboard/shell.js`, `dashboard/dashboard-runtime.js`, `dashboard/ledger-ui.js`
- "Update available" notice: `dashboard/update-notice.js` (loaded with `defer` right after `dashboard/dashboard-runtime.js` on every staff page) re-reads its own page with `cache: 'no-store'` (20 s limit) on load, every 5 minutes while visible, and on focus. Only the same page counts: not a redirect, an error page, a non-HTML answer or a page with another `<title>` (`titleOf`). It shows an English and Spanish notice with Reload when a versioned script or stylesheet in the page folder (`?v=`) differs from the tab's (`htmlAssets`, `changed`), or when the page itself changed and still names its own versioned assets. It never reloads by itself. Reload works only while the page has not been used since it loaded (`pending`): no `input`, `change`, `paste`, `drop` or key press (Tab, Shift, Escape and modifier keys aside: `countsKey`), no click or tap except on navigation (`nav`, links, the tab bars) and the name screen (`counts`), and no POST, PUT, PATCH or DELETE (fetch or XMLHttpRequest) waiting for its answer. Otherwise it leaves the tab as it is and offers the new version in a new tab (or, if the browser blocks it, the address to open). A page that fills in work handed over from another page says so with a `change` event (Office, a ready-to-ship note from the dashboard: `dashboard/office.js`; Receive, the fields "Receive again" carries over: `dashboard/entry.js`). Screen changes only: a server-only deploy shows nothing. Tests: `tests/test_update_notice.js` (unit and a real browser over a local static copy of `dashboard/`).
- App shell layout (dashboard only, `html[data-fl-shell]`): sidebar / top bar / phone tab bar markup in `dashboard/index.html`, styles in `dashboard/app-shell.css`, behaviour in `dashboard/shell.js` (`initAppShell`) (collapse remembered in `localStorage` `fl-sidebar`, drawer below 900px, phone search and tab bar below 600px, user menu). The global search opens receipt numbers through `FLReceipts.open` in `dashboard/receipt-shell.js`, which draws no tool bar on the shell page. Other pages keep their own header, the receipt tool bar and the bottom mobile nav from `dashboard/shell.js`.
- Pages: `dashboard/history.js`, `dashboard/entry.js`, `dashboard/office.js`, `dashboard/exceptions.js`, `dashboard/pin.js`
- Way home (navigation only): every non-shell page's tool bar starts with "Dashboard / Panel" (`dashboard/receipt-shell.js`); recorded screens add "Back to dashboard" after the page's own "Another …" button via `ui.dashboardLink` (`dashboard/ledger-ticket.js`, also the Exceptions decision notice in `dashboard/exceptions.js`); brand links point to the dashboard home (`dashboard/index.html`). The four-name screen (`dashboard/person-select.js`) deliberately has no link. Tests: `tests/test_nav_links.js`, `tests/test_back_to_dashboard_browser.js` (`tests/visual/run-back-to-dashboard.mjs`, real local HTTP + throwaway local DB).
- Exceptions guidance (help panel, Explain, "Use when / Example / This will", confirmation line, Unverified badge): `dashboard/exceptions-guide.js`, `dashboard/exceptions.css`; tests `tests/test_exceptions_guide.js`. Its "This will" sentences describe `exceptions_enforcement.py::def shortage_evidence` and `supplier_lot_tickets.py::def post`; change them together.
- Backend for the pages: `main.py::# DASHBOARD ENDPOINTS` and `/dashboard/api/*` routes (`grep -n '"/dashboard/api' main.py`)
- Notes panel: `notes_api.py` (the five `/dashboard/api/notes` routes and the `NoteCreate` / `NoteUpdate` models; first module moved out of `main.py`, PR1). It is registered at `main.py::notes_api.register_routes(app`, the spot the section used to occupy, before the `/dashboard` static mount. It uses `api.verify_api_key`, `api.get_transaction`, `api._record_actor_write`, `api._is_readonly_error`, `api.format_timestamp` and `api.logger`; the key allowlist (`main.py::# Dashboard notes (the dashboard's own list and CRUD)`) and `permissions.py` stay where they were. Every route needs a key (the GET too) and writes by a named person are attributed; see `docs/security/notes-endpoints.md`.
- Tests:
  - `tests/test_dashboard_*`, `tests/test_*_ui.js`, `tests/test_nav_links.js`
  - Notes: `tests/test_notes_characterization.py`, `tests/test_notes_auth.py`
  - Visual: `tests/visual/` (Playwright, `package.json`)
- Run JS tests with `node --test tests/<file>.js`.
- Risk: Low for wording or CSS; Medium for flows that write

### Authentication, keys, roles
- Code:
  - `main.py::def _authorize_api_key`, `main.py::def verify_api_key`
  - `permissions.py`, `key_sessions.py`, `device_pins.py` (phone PIN, migration `migrations/089_device_pins.sql`), `staging_safety.py`
  - `trusted_browsers.py`: four-name human identity through `X-FL-Person`, with stable actor links from migration `migrations/091_trusted_browsers.sql`; legacy browser APIs remain for compatibility. Michael selection grants owner functions directly; machine keys retain their existing paths. Current contract and historical design: `docs/security/simple-user-selection.md`.
- UI: `dashboard/key-session.js`, `dashboard/pin.js`, `dashboard/person-select.js` (exactly four name buttons and Change user; every transport asks `FLDashboard.person()`), retired `dashboard/pin.html` and `dashboard/staff-access.html` redirect to the dashboard (their legacy credential-administration scripts are no longer loaded)
- CI: `.github/workflows/key-literal-guard.yml` runs `scripts/check_no_key_literals.py`
- Tests:
  - `tests/test_key_*`, `tests/test_roles_a2.py`, `tests/test_readonly_*`, `tests/test_named_actor_writes.py`
  - `tests/test_actor_attribution.py`, `tests/test_notes_auth.py`, `tests/test_staging_safety.py`
  - `tests/test_trusted_browsers*.py`, `tests/test_person_select.js`, browser checks `tests/visual/run-person-select.mjs`
- Docs: `docs/operating-model/06-access-reference.md`, `docs/named-actor-writes.md`
- Risk: **High**

### FL Assistant (in-app chat) and tickets
- Code:
  - `fl_assistant.py` (routes `/assistant/*`), `assistant_*.py`
  - `write_tickets.py` (`/…/prepare`, `/tickets/{ticket}/commit`, `/receipts`), `ticket_actions.py`
  - `resolution.py`, `resolution_receipts.py`, `exceptions_enforcement.py`
- UI: `dashboard/fl-assistant.js`, `dashboard/assistant-display.js`
- Tests: `tests/test_assistant_*`, `tests/test_fl_assistant*`, `tests/test_write_tickets*`, `tests/test_resolution*`, `tests/test_exceptions_*`, `tests/test_shortage_unverified_close.py` (no-count close, migration 092)
- Docs: `docs/resolution.md`
- Risk: Medium; **High** when the commit path changes

### Daily inventory reconciliation (nightly check and owner email)
- Code:
  - `reconciliation.py` (read the ledger, the checks, the email, three read-only `GET /verification/reconciliation/*` routes; its only writes are INSERTs into the three tables of `migrations/094_daily_reconciliation.sql`)
  - `scripts/daily_reconciliation.py` (the nightly command, `--dry-run`, `--date`); hooked from `scripts/exceptions_sweep.py::def run_daily_reconciliation` behind `RECONCILIATION_ENABLED`
- Docs: `docs/verification/daily-reconciliation-scoping.md`, `docs/deployments/daily-reconciliation.md`
- Tests: `tests/test_daily_reconciliation.py`, `tests/fixtures/reconciliation/` (Nov 5/6/9 replay)
- Risk: Medium (never writes to a ledger table; a test pins that). Not in either GPT schema.

### Notices for each person (in-FL list and email)
- Code:
  - `person_notices.py` (migration `migrations/109_person_notices.sql`): `person_notices.py::def notify` records one notice per person (Michael, Luz, Arturo) in the caller's transaction inside a savepoint and never raises; `person_notices.py::def deliver` emails each pending notice once through `reconciliation.py::def send_email_once` (same one-copy-only rules as `adjustment_alerts.py`); Luz's address is in `notice_people`, Michael's is `ALERT_EMAIL_TO`, Arturo has none (list only). `person_notices.py::def mirror_alert` copies Michael's existing alert emails into his list (called from `adjustment_alerts.py::def _mirror`, no second email). Routes `GET /notices`, `GET /notices/count`, `POST /notices/{notice_id}/read`, `POST /notices/read-all`, owner-only `POST /notices/test` (registered last in `main.py`).
  - Nightly retry `scripts/exceptions_sweep.py::def send_person_notices`; daily reminders `scripts/notice_reminders.py` (8 AM New York, weekdays; `person_notices.py::def run_reminders`, no rule registered yet).
- UI: `dashboard/notices.html`, `dashboard/notices.js`, unread count `dashboard/notices-badge.js` (index), link in `dashboard/receipt-shell.js`.
- Tests: `tests/test_person_notices.py`, `tests/test_notices_ui.js`
- Risk: Medium (no ledger table is read or written). Off until the 109 marker exists.

### Database and migrations
- Code: `migrations/` (numbered, idempotent, never edit an applied file), `migrations/down/`, `migrations/dry-runs/`
- Test schema: `tests/schema/schema.sql` (refresh with `scripts/dump_prod_schema.sh`)
- Supabase Data API lockdown (migration `migrations/108_close_data_api_exposure.sql`, test `tests/test_close_data_api_exposure_108.py`): nothing in `public` is reachable by Supabase's `anon` / `authenticated` roles. Factory Ledger does not use the Data API; the backend connects to Postgres as the table owner, and only Supabase Storage is called over the web (`attachments.py`, `main.py::PURCHASE_DOC_BUCKET`).
  - Every table has row level security on, not forced, with no policies. A migration that creates a table still enables it (`ALTER TABLE ... ENABLE ROW LEVEL SECURITY`).
  - Every view runs with the caller's rights. `CREATE OR REPLACE VIEW` clears that setting, so write `CREATE OR REPLACE VIEW name WITH (security_invoker = true) AS ...`; the test fails a later migration that does not.
  - New tables, sequences and functions are no longer granted to `anon` / `authenticated` by default.
- Tests:
  - `tests/test_startup_migrations.py`, `tests/test_*_0[0-9][0-9].py`
  - `tests/test_db_pool_wait.py`, `tests/test_audit_savepoints_lotcodes.py`
- Risk: **High**

### Deployment and operations
- Config: `Procfile`, `netlify.toml`, `requirements.txt`; deploy watch paths live in each Railway service's settings (FastAPI, exceptions-sweep, expire-tickets and their staging copies)
- Docs and checks:
  - `DEPLOYMENT.md`, `docs/deployments/`, `docs/staging.md`
  - Staging checks: `scripts/check_*_staging.py`, `scripts/seed_staging.py`
- Tests: `tests/test_server_keepalive.py`, `tests/test_health_v3.py`, `tests/test_seed_staging.py`, `tests/test_key_literal_guard.py`
- Risk: **High**

## Tests

- **Python:** `scripts/run_tests.sh tests/test_x.py -x -q`. It uses the `.venv-test` interpreter and the LOCAL database `factory_ledger_test` (`scripts/setup_test_db.sh`). `tests/conftest.py` refuses production hosts. Tests marked `db` skip when no test database is set.
- **Choosing tests:** run the module's tests above first, then `grep -l '<function or route>' tests/` for anything else that calls the changed code. The full suite (about 6,300 tests in each of two modes) is for High-risk changes and pre-merge only.
- **API contract snapshot:** `tests/test_route_contract.py` compares the live route table and a normalized OpenAPI document with `tests/fixtures/route_contract/`. It covers route order, methods, paths, names, parameters, dependencies, status codes and response models. It needs no database. A change that is not meant to alter the API must leave it green without regenerating. Regenerate only for a deliberate API change (`FL_UPDATE_ROUTE_CONTRACT=1`), and review the fixture diff line by line.

## Moving code out of main.py

The plan is to extract one section per PR. Done so far: Notes (`notes_api.py`, PR1), Supplies (`supplies.py`, PR2). For each extraction:

- **New module at the repo root.** Railway's `watchPatterns` only watch `/*.py`, so code in a subfolder would merge but never deploy.
- **Same interface as the existing modules.** Expose `register_routes(app, api)` and call it from `main.py` at the exact spot the section occupied, so route order does not change. Routes under `/dashboard/*` must register before the static mount.
- **Never import main.** Reach it as `api.<name>` at call time. `tests/test_feature_module_imports.py` enforces this and also checks that every `register_routes` is actually called.
- **Prove it changed nothing.** `tests/test_route_contract.py` must stay green without regenerating. Also run the section's characterization tests (Notes: `tests/test_notes_characterization.py`; Supplies: `tests/test_supplies.py`).
- **Update this map in the same PR**, then run `python3 scripts/check_architecture_map.py`.

## Where not to search by default

These hold evidence and history, not code. Exclude them from routine searches and open them only when the task is about that evidence:

- `docs/validation/`, `docs/design/audit/`, `audits/`, `archive/`, `tests/visual/` output
- `CHANGE_LOG.md` (about 1 MB)
- `FACTORY_LEDGER_CHANGELOG.md` (about 450 KB; search it, don't read it whole)

Example: `git grep -n 'supplier_lot' -- ':!docs' ':!audits' ':!archive' ':!*.md'`
