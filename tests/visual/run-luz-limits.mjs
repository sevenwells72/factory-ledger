// What Luz may and may not do (Michael, 2026-12-09), on the real pages in a real browser:
//   1. Exceptions: her "No signed copy" items close with a set reason plus a note, or with the photo
//      of the signed paper added later. A shortage shows "Arturo or Michael closes this one."
//   2. Order page → "Correct a quantity after shipping" → Office form: paperwork photo, reason,
//      draft in plain words, receipt with the photo; Michael's email is queued.
//   3. Record page: no Adjust or Found for Luz; Arturo keeps both.
// Real local FastAPI over a throwaway local PostgreSQL database, dropped afterwards. No route stubs,
// no email settings (nothing is sent), never staging or production.
import assert from 'node:assert/strict';
import {execFileSync, spawn} from 'node:child_process';
import fs from 'node:fs/promises';
import os from 'node:os';
import path from 'node:path';
import {fileURLToPath} from 'node:url';

const {chromium} = await import(process.env.PLAYWRIGHT_MODULE || 'playwright');
const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '../..');
const db = `factory_ledger_test_ui_luz_${process.pid}`, dbUrl = `postgresql://127.0.0.1:5432/${db}`;
const dir = await fs.mkdtemp(path.join(os.tmpdir(), 'fl-luz-limits-'));
const out = process.env.LUZ_LIMITS_OUT || path.join(dir, 'screens'); await fs.mkdir(out, {recursive: true});
const sh = (cmd, args) => execFileSync(cmd, args, {cwd: root, stdio: 'pipe'}).toString();
const sql = query => sh('psql', ['-h', '127.0.0.1', '-d', db, '-v', 'ON_ERROR_STOP=1', '-Atq', '-c', query]).trim();
const apply = name => sh('psql', ['-h', '127.0.0.1', '-d', db, '-v', 'ON_ERROR_STOP=1', '-q', '-f', 'migrations/' + name + '.sql']);
const png = Buffer.from('iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNk+M9QDwADhgGAWjR9awAAAABJRU5ErkJggg==', 'base64');

let server, browser;
const errors = [];
try {
  sh('createdb', ['-h', '127.0.0.1', db]);
  sql('CREATE EXTENSION IF NOT EXISTS pg_trgm');
  sh('psql', ['-h', '127.0.0.1', '-d', db, '-v', 'ON_ERROR_STOP=1', '-q', '-f', 'tests/schema/schema.sql']);
  let log = '';
  const env = {...process.env, TEST_DATABASE_URL: dbUrl, PERSON_BROWSER_PORT: '0', PERSON_BROWSER_FIXTURE_DIR: dir};
  delete env.RESEND_API_KEY; delete env.ALERT_EMAIL_TO;
  server = spawn(path.join(root, '.venv-test/bin/python'), ['tests/visual/person_selection_fixture.py'], {cwd: root, env, stdio: ['ignore', 'pipe', 'pipe']});
  server.stdout.on('data', c => { log += c; }); server.stderr.on('data', c => { log += c; });
  let origin;
  for (let i = 0; ; i++) {
    if (server.exitCode !== null) throw new Error('Local API exited: ' + log);
    try { origin ||= 'http://127.0.0.1:' + (await fs.readFile(path.join(dir, 'port'), 'utf8')).trim(); if ((await fetch(origin + '/health')).ok) break; } catch {}
    if (i > 120) throw new Error('Local API did not start: ' + log);
    await new Promise(r => setTimeout(r, 500));
  }
  for (const name of ['092_shortage_unverified_close', '107_ship_proof_required', '109_person_notices']) apply(name);
  const fixture = JSON.parse(await fs.readFile(path.join(dir, 'fixture.json'), 'utf8'));

  async function call(pathname, body, person = 'Luz') {
    const response = await fetch(origin + pathname, {method: body ? 'POST' : 'GET', headers: {'X-FL-Person': person, 'Content-Type': 'application/json'}, body: body ? JSON.stringify(body) : undefined});
    const json = await response.json(); assert.ok(response.ok, pathname + ' ' + JSON.stringify(json)); return json;
  }
  const record = async (path, body, person) => { const p = await call(path, {client_source: 'dashboard', ...body}, person);
    return call('/tickets/' + p.ticket + '/commit', {payload_hash: p.payload_hash, acknowledged_warnings: p.warnings.filter(w => w.requires_ack).map(w => w.code)}, person); };
  async function shippedOrder(cases) {
    const order = await record('/sales/orders/prepare', {customer_id: fixture.customer, customer_po: 'LUZ-' + cases,
      lines: [{product_id: fixture.products.Cases.id, quantity: cases, unit: 'cases', unit_price: 30}]});
    const lot = fixture.lots.Cases;
    const sent = await record(`/sales/orders/${order.order_id}/ship/prepare`, {bol_reference: 'BOL-' + cases, ship_all: true,
      lot_confirmations: [{lot_id: lot.id, method: 'full_code', value: lot.code}], no_signed_copy_note: 'Driver left before signing'}, 'Arturo');
    return {order, exception: sent.no_signed_copy.exception_id};
  }
  const first = await shippedOrder(3), second = await shippedOrder(4);
  const shortage = sql(`INSERT INTO exceptions(kind,severity,product_id,lot_id,due_at,detail) VALUES ('SHORTAGE','warn',${fixture.products.Cases.id},${fixture.lots.Cases.id},now()+interval '1 day','{}') RETURNING id`);

  browser = await chromium.launch({headless: true, ...(process.env.PLAYWRIGHT_CHANNEL ? {channel: process.env.PLAYWRIGHT_CHANNEL} : {})});
  async function openAs(person, url, viewport) {
    const context = await browser.newContext({viewport, timezoneId: 'America/New_York'}), page = await context.newPage();
    page.setDefaultTimeout(20000); page.on('pageerror', e => errors.push(person + ': ' + e.message));
    await page.route('**/*', r => new URL(r.request().url()).origin === origin ? r.continue() : r.abort());
    await page.goto(origin + '/dashboard/' + url);
    await page.getByRole('button', {name: person, exact: true}).click();
    return page;
  }

  // 1. Exceptions, as Luz.
  const page = await openAs('Luz', 'exceptions.html', {width: 1280, height: 900});
  const row = id => page.locator(`[data-exception-id="${id}"]`);
  await row(shortage).waitFor();
  assert.match(await row(shortage).innerText(), /Arturo or Michael closes this one\./);
  assert.equal(await row(shortage).locator('[data-resolve]').count(), 0);
  await page.locator(`[data-resolve="${first.exception}"]`).click();
  const form = page.locator('#resolution form'), kind = form.locator('select').first();
  await kind.waitFor();
  assert.deepEqual(await kind.locator('option').allTextContents(), ['Add the photo of the signed paper', 'Close without a photo (reason and note)']);
  await kind.selectOption('acknowledged');
  assert.deepEqual((await form.locator('[name=reason_code] option').allTextContents()).slice(1), ['The customer confirmed the delivery',
    'The carrier or driver kept the signed paper', 'The signed paper was lost', 'Nobody signed', 'Other: explained in the note']);
  await form.locator('[name=reason_code]').selectOption('customer_confirmed');
  await form.locator('[name=note]').fill('Ana at the customer confirmed by phone');
  await form.getByRole('button', {name: 'Review resolution', exact: true}).click();
  assert.match(await page.locator('.confirm-line').innerText(), /without a photo: The customer confirmed the delivery/);
  await page.screenshot({path: out + '/1-no-signed-copy-reason.png', fullPage: true});
  await page.getByRole('button', {name: 'Confirm resolution', exact: true}).click();
  await page.locator('#notice.good').waitFor();
  assert.equal(sql(`SELECT status||' '||resolution_kind||' '||(detail->'resolution'->>'reason_code') FROM exceptions WHERE id=${first.exception}`), 'resolved acknowledged customer_confirmed');
  await page.locator(`[data-resolve="${second.exception}"]`).click();
  await page.locator(`#resolution form`).waitFor();
  await form.locator('[name=note]').fill('The driver emailed it');
  await form.locator('[name=photo]').setInputFiles({name: 'bol.png', mimeType: 'image/png', buffer: png});
  await form.getByRole('button', {name: 'Review resolution', exact: true}).click();
  await page.getByRole('button', {name: 'Confirm resolution', exact: true}).click();
  await row(second.exception).waitFor({state: 'detached'});
  assert.equal(sql(`SELECT status||' '||resolution_kind FROM exceptions WHERE id=${second.exception}`), 'resolved photo_attached');
  // In Spanish nothing falls back to English.
  await page.locator('#language').click();
  await page.getByText('Arturo o Michael cierra este.').waitFor();
  await page.locator('#language').click();

  // 2. The order page leads to the correction form.
  await page.goto(origin + '/dashboard/index.html?searchRecord=' + encodeURIComponent(JSON.stringify({type: 'order', id: first.order.order_id})));
  const link = page.locator('.order-correct-shipped'); await link.waitFor();
  await page.screenshot({path: out + '/2-order-page.png', fullPage: true});
  await link.click();
  const office = page.locator('#office-form'), lines = office.locator('[name=line_id]');
  await page.waitForFunction(() => document.querySelector('#office-form [name=line_id]')?.options.length === 2);
  assert.match(await lines.locator('option').nth(1).innerText(), /ordered 15 lb · shipped 15 lb$/);
  await lines.selectOption({index: 1});
  await office.locator('[name=quantity_lb]').fill('20');
  await office.locator('[name=reason]').fill('The customer PO says 4 cases');
  await office.locator('[name=paperwork_photo]').setInputFiles({name: 'po.png', mimeType: 'image/png', buffer: png});
  await page.screenshot({path: out + '/3-correction-form.png', fullPage: true});
  await office.getByRole('button', {name: 'Prepare draft', exact: true}).click();
  const draft = page.locator('#resolution');
  await draft.getByRole('button', {name: 'Record', exact: true}).waitFor();
  const said = await draft.innerText();
  assert.match(said, /15 lb → 20 lb\. 15 lb shipped; the shipment and the stock do not change\./);
  assert.match(said, /Michael gets an email about this correction\./);
  assert.match(said, /The order goes back to Partly shipped/);
  await page.screenshot({path: out + '/4-correction-draft.png', fullPage: true});
  const posting = page.waitForResponse(r => /\/tickets\/[^/]+\/commit$/.test(new URL(r.url()).pathname));
  await draft.getByRole('button', {name: 'Record', exact: true}).click();
  const saved = await (await posting).json(); assert.match(saved.receipt_number, /^ORD-/);
  assert.equal(sql(`SELECT quantity_lb::int||' '||quantity_shipped_lb::int||' '||line_status FROM sales_order_lines WHERE sales_order_id=${first.order.order_id}`), '20 15 partial');
  assert.equal(sql("SELECT count(*) FROM notices WHERE kind='order_quantity_corrected' AND recipient_name='Michael'"), '1');
  await page.goto(origin + '/dashboard/receipt.html?number=' + saved.receipt_number);
  await page.getByRole('button', {name: 'View Correction'}).waitFor();
  assert.match(await page.locator('body').innerText(), /The customer PO says 4 cases/);
  await page.screenshot({path: out + '/5-receipt.png', fullPage: true});

  // 3. Record page: Luz is told who records counts; Arturo still has both.
  await page.goto(origin + '/dashboard/entry.html?action=adjust');
  await page.locator('#inventory-people').waitFor();
  assert.equal(await page.locator('#entry-form').count(), 0);
  await page.screenshot({path: out + '/6-record-page-luz.png', fullPage: true});
  await page.locator('#entry-action').selectOption('receive');
  await page.locator('#entry-form').waitFor();
  await page.waitForFunction(() => ![...document.querySelector('#entry-action').options].some(o => ['adjust', 'found'].includes(o.value)));
  const arturo = await openAs('Arturo', 'entry.html?action=adjust', {width: 390, height: 844});
  await arturo.locator('#entry-form').waitFor(); await arturo.waitForLoadState('networkidle');
  assert.equal(await arturo.locator('#inventory-people').count(), 0);
  assert.deepEqual(await arturo.locator('#entry-action option').evaluateAll(o => o.map(x => x.value)), ['receive', 'adjust', 'found', 'make', 'pack', 'ship']);
  await arturo.goto(origin + '/dashboard/index.html?searchRecord=' + encodeURIComponent(JSON.stringify({type: 'order', id: first.order.order_id})));
  await arturo.locator('.order-view-only').waitFor();
  assert.equal(await arturo.locator('.order-correct-shipped').count(), 0);

  assert.deepEqual(errors, []);
  console.log('PASS: Luz closes No signed copy with a reason and with a photo, corrects a shipped quantity with photo and email, and has no counts, found stock or shortages. Screens: ' + out);
} finally {
  await browser?.close(); if (server && server.exitCode === null) { server.kill(); await new Promise(r => server.once('exit', r)); }
  try { sh('dropdb', ['-h', '127.0.0.1', '--if-exists', db]); } catch (e) { console.error(e.message); }
}
