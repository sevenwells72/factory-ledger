// Order page "Edit order" → "Save changes", in a real browser against the real app (card A26).
// Self-starting: creates its own local database, loads tests/schema/schema.sql, serves the app with
// person_selection_fixture.py on a free port, and drops only that database at the end.
//   node tests/visual/run-order-page-save.mjs
// Needs local PostgreSQL, .venv-test and Playwright (PLAYWRIGHT_CHANNEL=chrome uses the installed
// Chrome). No hosted database, no other origin: every other address is aborted.
import { checkPurchases } from './purchase-orders.mjs';
import { checkOrderDrafts } from './order-drafts.mjs';
import assert from 'node:assert/strict';
import { execFile, spawn } from 'node:child_process';
import fs from 'node:fs/promises';
import { existsSync } from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { promisify } from 'node:util';
import { chromium } from 'playwright';

const run = promisify(execFile);
const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '../..');
const python = path.join(root, '.venv-test/bin/python');
// One exact form only, so no option or fragment can name another host to PostgreSQL.
const server = /^postgres(?:ql)?:\/\/((?:[\w.-]+(?::[\w.-]*)?@)?(?:localhost|127\.0\.0\.1)(?::\d+)?)\/[\w-]*$/.exec(process.env.TEST_DATABASE_URL || 'postgresql://localhost:5432/postgres')?.[1];
assert.ok(server, 'TEST_DATABASE_URL must be a plain local address: postgresql://localhost:5432/name');
// PGHOST, PGHOSTADDR, PGSERVICE and the like can also send a connection elsewhere: none is passed on.
const clean = Object.fromEntries(Object.entries(process.env).filter(([name]) => !name.startsWith('PG')));
delete clean.RESEND_API_KEY;
delete clean.ORDER_CONFIRMATION_EMAIL_ENABLED;
const dbName = `factory_ledger_test_ui_save_${process.pid}_${Date.now()}`;
const dbUrl = name => `postgresql://${server}/${name}`;
const psql = async (name, ...args) => (await run('psql', [dbUrl(name), '-X', '-q', '-At', '-v', 'ON_ERROR_STOP=1', ...args], { env: clean, maxBuffer: 16 * 1024 * 1024 })).stdout.trim();
const work = await fs.mkdtemp(path.join(os.tmpdir(), 'fl-order-page-save-'));

let base = null, app = null, appError = null, browser = null, creating = null, log = '', page = null, cleaning = null;
// Runs once, whether the test passed, failed or was told to stop (the parent test's time limit sends SIGTERM).
const cleanup = () => cleaning ??= (async () => {
  await Promise.race([browser?.close().catch(() => {}), new Promise(r => setTimeout(r, 5000).unref())]);
  if (app?.pid && app.exitCode == null && app.signalCode == null) {
    const gone = new Promise(r => app.once('exit', r)), hard = setTimeout(() => app.kill('SIGKILL'), 5000);
    app.kill('SIGTERM'); await gone; clearTimeout(hard);
  }
  // Wait for CREATE DATABASE to finish or fail first: a drop sent before it ends would find nothing.
  if (creating) { await creating.catch(() => {}); await psql('postgres', '-c', `DROP DATABASE IF EXISTS ${dbName} WITH (FORCE)`); }
  await fs.rm(work, { recursive: true, force: true });
})();
for (const signal of ['SIGTERM', 'SIGINT', 'SIGHUP']) process.once(signal, () => {
  console.error('Stopped by ' + signal + '; cleaning up.');
  cleanup().catch(error => console.error(error)).finally(() => process.exit(1));
});

async function startApp() {
  creating = psql('postgres', '-c', `CREATE DATABASE ${dbName}`);
  await creating;
  if (cleaning) throw new Error('Stopped.');
  await psql(dbName, '-c', 'CREATE EXTENSION IF NOT EXISTS pg_trgm', '-f', path.join(root, 'tests/schema/schema.sql'));
  const env = { ...clean, TEST_DATABASE_URL: dbUrl(dbName), PERSON_BROWSER_PORT: '0', PERSON_BROWSER_FIXTURE_DIR: work };
  // Same workaround as scripts/run_tests.sh for this Mac's Python.
  const expat = '/opt/homebrew/opt/expat/lib';
  try { await run(python, ['-c', 'import pyexpat'], { env }); }
  catch { if (existsSync(expat)) env.DYLD_LIBRARY_PATH = [expat, env.DYLD_LIBRARY_PATH].filter(Boolean).join(':'); }
  if (cleaning) throw new Error('Stopped.');
  app = spawn(python, ['tests/visual/person_selection_fixture.py'], { cwd: root, env, stdio: ['ignore', 'pipe', 'pipe'] });
  app.once('error', error => { appError = error; });
  const keep = chunk => { log = (log + chunk).slice(-8000); };
  app.stdout.on('data', keep); app.stderr.on('data', keep);
  const until = Date.now() + 60000;
  for (;;) {
    if (appError) throw new Error('The local app could not be started: ' + appError.message);
    if (app.exitCode != null || app.signalCode != null) throw new Error('The local app stopped while starting:\n' + log);
    // The app holds its port before it writes it down, so this address is always our own app.
    const port = await fs.readFile(path.join(work, 'port'), 'utf8').catch(() => '');
    if (port) { base = `http://127.0.0.1:${port}`; try { if ((await fetch(base + '/health')).ok) return; } catch { /* not up yet */ } }
    if (Date.now() > until) throw new Error('The local app did not start within 60 seconds:\n' + log);
    await new Promise(r => setTimeout(r, 250));
  }
}

async function call(url, body, person = 'Luz') {
  const response = await fetch(base + url, { method: body ? 'POST' : 'GET', headers: { 'X-FL-Person': person, 'Content-Type': 'application/json' }, body: body ? JSON.stringify(body) : undefined });
  const json = await response.json(); assert.ok(response.ok, url + ' ' + JSON.stringify(json)); return json;
}
async function ticket(url, body) {
  const draft = await call(url, { client_source: 'dashboard', ...body });
  return call('/tickets/' + draft.ticket + '/commit', { payload_hash: draft.payload_hash, acknowledged_warnings: draft.warnings.filter(w => w.requires_ack).map(w => w.code) });
}
let fixture, orders = 0;
// 3 cases (5 lb a case) at $30.00 a case = $90.00, and 20 lb at $2.00 a pound = $40.00.
async function newOrder() {
  const order = await ticket('/sales/orders/prepare', { customer_id: fixture.customer, customer_po: `SAVE-${Date.now()}-${++orders}`,
    lines: [{ product_id: fixture.products.Cases.id, quantity: 3, unit: 'cases', unit_price: 30 },
            { product_id: fixture.products.Ingredient.id, quantity: 20, unit: 'lb', unit_price: 2 }] });
  const [cases, pounds] = order.lines.map(l => l.line_id);
  return { id: order.order_id, number: order.order_number, cases, pounds };
}
// What Factory Ledger holds, read again through its own order route.
async function held(order) {
  const saved = await call('/sales/orders/' + order.id), lines = {};
  for (const name of ['cases', 'pounds']) {
    const line = saved.lines.find(l => l.line_id === order[name]);
    lines[name] = [Number(line.quantity_lb), Number(line.case_price), Number(line.amount)];
  }
  return lines;
}
// A recorded shipment, with the bill of lading and the lot check the server asks for.
async function shipCases(order, cases) {
  const body = { bol_reference: 'BOL-' + order.number, lines: [{ line_id: order.cases, quantity_lb: cases * 5 }] };
  const id = await psql(dbName, '-c', "SELECT id FROM lots WHERE lot_code='PS-CASES-001'");
  await ticket(`/sales/orders/${order.id}/ship/prepare`, { ...body, lot_confirmations: [{ lot_id: Number(id), method: 'full_code', value: 'PS-CASES-001' }] });
}
const unchanged = { cases: [15, 30, 90], pounds: [20, 2, 40] };
// Line changes recorded on this order, counted in the database: one recorded ticket = one change.
const recorded = async order => (await psql(dbName, '-c', `SELECT receipt_number FROM write_tickets WHERE action='update_order_line' AND status='committed' AND (payload->>'order_id')::int=${Number(order.id)} ORDER BY id`)).split('\n').filter(Boolean);

const calls = [], errors = [];
const message = () => page.locator('.order-edit-message');
const row = line => page.locator(`tr.order-line-edit-row[data-line-id="${line}"]`);
const money = text => text.replace(/[^0-9.]/g, '');
const posts = from => calls.slice(from).filter(c => c.method === 'POST' && /\/prepare$|\/commit$/.test(c.path));
async function edit(order) {
  await page.goto(base + '/dashboard/index.html?searchRecord=' + encodeURIComponent(JSON.stringify({ type: 'order', id: order.id })));
  const edit = page.locator('.order-edit-toggle-btn'), luz = page.getByRole('button', { name: 'Luz', exact: true });
  await edit.or(luz).first().waitFor();
  if (await luz.isVisible()) await luz.click();
  await edit.click(); await page.locator('.order-save-btn').waitFor();
}
const save = () => page.locator('.order-save-btn').click();
async function saved() { await page.locator('.order-edit-message.success').filter({ hasText: /^Saved/ }).waitFor(); return message().textContent(); }
async function notSaved() { await page.locator('.order-edit-message.error').filter({ hasText: /\S/ }).waitFor(); return message().textContent(); }
const parts = [];
async function part(name, check) { try { await check(); } catch (error) { error.message = `${name}: ${error.message}`; throw error; } await page.unroute('**/tickets/*/commit'); await page.unroute('**/update/prepare'); parts.push(name); }

try {
  await startApp();
  fixture = JSON.parse(await fs.readFile(path.join(work, 'fixture.json'), 'utf8'));
  browser = await chromium.launch(process.env.PLAYWRIGHT_CHANNEL ? { channel: process.env.PLAYWRIGHT_CHANNEL } : {});
  const context = await browser.newContext({ viewport: { width: 1440, height: 1000 } });
  page = await context.newPage();
  page.setDefaultTimeout(15000);
  page.on('pageerror', e => errors.push(e.message));
  page.on('request', r => calls.push({ path: new URL(r.url()).pathname, method: r.method(), body: r.headers()['content-type']?.includes('application/json') ? r.postDataJSON() : null }));
  await page.route('**/*', r => new URL(r.request().url()).origin === base ? r.fallback() : r.abort());

  let receipts, first;
  await part('a save of cases and pounds, with their price units', async () => {
    const order = first = await newOrder(); await edit(order);
    // The line sold by the case shows cases beside pounds and is priced per case; the other per pound.
    assert.equal(await row(order.cases).locator('.order-line-cases-input').inputValue(), '3');
    assert.match(await row(order.cases).locator('td[data-label^="Price"]').textContent(), /per case$/);
    assert.equal(await row(order.pounds).locator('.order-line-price-input').inputValue(), '2');
    assert.match(await row(order.pounds).locator('td[data-label^="Price"]').textContent(), /per lb$/);
    assert.equal(money(await page.locator('[data-edit-total]').textContent()), '130.00');
    await row(order.cases).locator('.order-line-cases-input').fill('4');
    assert.equal(await row(order.cases).locator('.order-line-qty-input').inputValue(), '20', '4 cases of 5 lb');
    await row(order.cases).locator('.order-line-price-input').fill('32.5');
    await row(order.pounds).locator('.order-line-qty-input').fill('25.5');
    await row(order.pounds).locator('.order-line-price-input').fill('2.25');
    // 4 cases × $32.50 = $130.00 (not 20 lb × $32.50); 25.5 lb × $2.25 = $57.375, shown as $57.38.
    assert.equal(money(await row(order.cases).locator('.order-line-amount').textContent()), '130.00');
    assert.equal(money(await row(order.pounds).locator('.order-line-amount').textContent()), '57.38');
    assert.equal(money(await page.locator('[data-edit-total]').textContent()), '187.38');
    const from = calls.length; await save(); const text = await saved();
    assert.deepEqual(posts(from).filter(c => c.path.endsWith('/prepare')).map(c => [c.path, c.body]), [
      [`/sales/orders/${order.id}/lines/${order.cases}/update/prepare`, { client_source: 'dashboard', quantity_lb: 20, unit_price: 32.5 }],
      [`/sales/orders/${order.id}/lines/${order.pounds}/update/prepare`, { client_source: 'dashboard', quantity_lb: 25.5, unit_price: 2.25 }]]);
    assert.deepEqual(await held(order), { cases: [20, 32.5, 130], pounds: [25.5, 2.25, 57.38] });
    assert.equal(money(await page.locator('.so-order-value').textContent()), '187.38');
    receipts = await recorded(order);
    assert.equal(receipts.length, 2);
    assert.equal(text, `Saved 2 changes. Receipts ${receipts.join(', ')}.`);
  });

  await part('the receipt shown opens and names the person', async () => {
    const tab = await context.newPage();
    tab.on('pageerror', e => errors.push('receipt: ' + e.message));
    await tab.route('**/*', r => new URL(r.request().url()).origin === base ? r.fallback() : r.abort());
    await tab.goto(base + '/dashboard/receipt.html?number=' + encodeURIComponent(receipts[0]));
    const luz = tab.getByRole('button', { name: 'Luz', exact: true }), number = tab.getByText(receipts[0]).first();
    await number.or(luz).first().waitFor(); if (await luz.isVisible()) await luz.click();
    await number.waitFor();
    const text = await tab.locator('main').innerText();
    assert.match(text, /Update order line/);
    assert.ok(text.includes(first.number), 'names the order');
    // What Factory Ledger saved (its own result, not the draft): 20 lb at $32.50 a case of 5 lb.
    const result = text.slice(text.indexOf('FL result'));
    assert.match(result, /^FL result\s/); assert.match(result, /Price per unit\s+32\.5\s/); assert.match(result, /\slb\s+20\s/); assert.match(result, /lb per case\s+5\s/);
    assert.match(text, /quantity 15 lb → 20 lb, unit price → 32\.5/, 'says what changed');
    assert.match(text, /Entered by\s+Name\s+Luz\s/);
    await tab.close();
  });

  await part('a value the page refuses is not sent', async () => {
    const order = await newOrder(); await edit(order);
    const from = calls.length;
    for (const [field, value, says] of [['qty', '0', /greater than zero/], ['qty', '1.00001', /at most 4 decimal places/], ['price', '', /cannot be blank/]]) {
      const box = row(order.pounds).locator(`.order-line-${field}-input`), was = await box.inputValue();
      await box.fill(value); await save(); assert.match(await notSaved(), says); await box.fill(was);
    }
    await save(); assert.match(await notSaved(), /Nothing was changed/);
    assert.deepEqual(posts(from), [], 'nothing was sent');
    assert.deepEqual(await held(order), unchanged);
  });

  await part('a save Factory Ledger refuses changes nothing and keeps what was typed', async () => {
    const order = await newOrder(); await edit(order);
    await ticket(`/sales/orders/${order.id}/cancel/prepare`, { reason: 'customer_cancelled', note: 'Cancelled on another screen' });
    await row(order.cases).locator('.order-line-cases-input').fill('7');
    const from = calls.length; await save();
    assert.match(await notSaved(), /^Not saved\. .*cancelled/i, 'the page says why');
    assert.deepEqual(posts(from).map(c => [c.path, c.body]), [[`/sales/orders/${order.id}/lines/${order.cases}/update/prepare`, { client_source: 'dashboard', quantity_lb: 35 }]], 'asked once; a refused draft is never recorded');
    assert.equal(await row(order.cases).locator('.order-line-cases-input').inputValue(), '7');
    assert.equal(await page.locator('.order-save-btn').isEnabled(), true);
    assert.deepEqual(await recorded(order), []);
  });

  await part('one change saved and the next refused says so', async () => {
    const order = await newOrder(); await edit(order);
    await ticket(`/sales/orders/${order.id}/lines/${order.pounds}/cancel/prepare`, { reason: 'Cancelled on another screen' });
    await row(order.cases).locator('.order-line-cases-input').fill('5');
    await row(order.pounds).locator('.order-line-qty-input').fill('30');
    await save();
    assert.match(await notSaved(), /^Saved 1 of 2 changes\. The next one was not saved: \S/);
    assert.equal((await recorded(order)).length, 1);
    assert.deepEqual((await held(order)).cases, [25, 30, 150]);
  });

  await part('no connection, then Save again records it once', async () => {
    const order = await newOrder(); await edit(order);
    let cut = true;
    await page.route('**/update/prepare', r => cut ? r.abort('connectionfailed') : r.fallback());
    await row(order.pounds).locator('.order-line-qty-input').fill('22');
    await save(); assert.match(await notSaved(), /^Not saved\. \S/);
    assert.equal(await row(order.pounds).locator('.order-line-qty-input').inputValue(), '22', 'what was typed is still there');
    assert.deepEqual(await held(order), unchanged);
    cut = false; await save(); const text = await saved(), numbers = await recorded(order);
    assert.equal(numbers.length, 1); assert.equal(text, `Saved. Receipt ${numbers[0]}.`);
    assert.deepEqual(await held(order), { ...unchanged, pounds: [22, 2, 44] });
  });

  await part('a lost answer to a recorded save is never recorded twice', async () => {
    // FL records the change but its answer never arrives: the page asks again and gets the same receipt.
    const order = await newOrder(); await edit(order);
    let lose = 1, tries = 0;
    await page.route('**/tickets/*/commit', async r => { tries += 1; if (lose-- > 0) { await r.fetch(); return r.abort('connectionreset'); } return r.fallback(); });
    await row(order.cases).locator('.order-line-cases-input').fill('6');
    await save(); const text = await saved(), numbers = await recorded(order);
    assert.equal(tries, 2); assert.equal(numbers.length, 1); assert.equal(text, `Saved. Receipt ${numbers[0]}.`);
    assert.deepEqual((await held(order)).cases, [30, 30, 180]);
    // Both answers lost: the page says it does not know, and shows the order as FL has it.
    await edit(order); lose = 2; tries = 0;
    await row(order.cases).locator('.order-line-cases-input').fill('8');
    await save();
    assert.match(await notSaved(), /^Factory Ledger did not answer, so the last change may or may not be saved\. This page now shows the order as Factory Ledger has it\./);
    assert.equal(tries, 2); assert.equal((await recorded(order)).length, 2);
    assert.deepEqual((await held(order)).cases, [40, 30, 240]);
    assert.equal(money(await page.locator('.so-order-value').textContent()), '280.00');
  });

  await part('dropping the rest of a line asks why, on the order page and in Office (card A53)', async () => {
    const order = await newOrder(), reason = () => page.locator(`.order-line-drop-row[data-line-id="${order.cases}"]`);
    await shipCases(order, 2);
    await edit(order);
    assert.equal(await reason().isVisible(), false);
    assert.equal(await page.locator('.order-line-cancel-row:visible').count(), 0, 'no cancel question before Cancel line is pressed');
    await page.setViewportSize({ width: 390, height: 800 });
    assert.equal(await page.locator('.order-line-cancel-row:visible, .order-line-drop-row:visible').count(), 0, 'nor on a phone');
    await page.setViewportSize({ width: 1440, height: 1000 });
    const before = calls.length;
    await row(order.cases).locator('.order-line-cases-input').fill('2');
    await reason().waitFor();
    if (process.env.SHOTS) await page.screenshot({ path: process.env.SHOTS + '/drop-ask.png', fullPage: true });
    await save();
    assert.match(await notSaved(), /^Type why the rest of .* will not ship, or put the quantity back\.$/);
    assert.equal(posts(before).length, 0, 'nothing sent without a reason');
    await row(order.cases).locator('.order-line-cases-input').fill('4');
    assert.equal(await reason().isVisible(), false, 'another quantity asks for nothing');
    await row(order.cases).locator('.order-line-cases-input').fill('2');
    await reason().locator('input').fill('  Customer took two cases ');
    await save(); await saved();
    assert.deepEqual(posts(before)[0].body, { client_source: 'dashboard', quantity_lb: 10, reason: 'Customer took two cases' });
    assert.match(await page.locator('.order-line-dropped-note').textContent(), /^Rest not shipped: 5 lb dropped by Luz · .+ · Reason: Customer took two cases$/);
    if (process.env.SHOTS) await page.screenshot({ path: process.env.SHOTS + '/drop-shown.png', fullPage: true });
    // Shipped after the page was loaded: FL refuses and the page then shows the reason box.
    const late = await newOrder(); await edit(late); await shipCases(late, 1);
    await row(late.cases).locator('.order-line-cases-input').fill('1'); await save();
    assert.match(await notSaved(), /^Not saved\. 5 lb of this line already shipped/);
    await page.locator(`.order-line-drop-row[data-line-id="${late.cases}"] input`).fill('Only one case wanted');
    await save(); await saved();
    // Office, "Update order line": the same question.
    const office = await newOrder(); await shipCases(office, 1);
    await page.goto(base + '/dashboard/office.html?action=update_order_line&order=' + office.id);
    await page.locator(`[name=line_id] option[value="${office.cases}"]`).waitFor({ state: 'attached' });
    await page.locator('[name=line_id]').selectOption(String(office.cases));
    assert.equal(await page.locator('[name=reason]').isVisible(), false);
    await page.locator('[name=quantity_lb]').fill('10'); assert.equal(await page.locator('[name=reason]').isVisible(), false);
    await page.locator('[name=quantity_lb]').fill('5'); await page.locator('[name=reason]').waitFor();
    await page.locator('[name=reason]').fill('Office reason');
    if (process.env.SHOTS) await page.screenshot({ path: process.env.SHOTS + '/drop-office.png', fullPage: true });
    await page.getByRole('button', { name: 'Prepare draft', exact: true }).click();
    await page.getByRole('button', { name: /^Record/ }).click();
    await page.getByRole('button', { name: 'Another office action' }).waitFor();
    const shown = (await call('/sales/orders/' + office.id)).lines.find(l => l.line_id === office.cases).dropped_rest;
    assert.deepEqual([shown.by, shown.reason, shown.dropped_lb], ['Luz', 'Office reason', 10]);
  });

  await part('Arturo is offered no Close, Cancel or Reopen; Luz keeps Close and Cancel (card A53)', async () => {
    const order = await newOrder();
    const open = async name => {
      const own = await browser.newContext({ viewport: { width: 1440, height: 1000 } }), page = await own.newPage();
      page.setDefaultTimeout(15000); page.on('pageerror', e => errors.push(e.message));
      // The order page is drawn before a name is chosen (nothing to end an order is offered then) and drawn
      // again once FL has said what the chosen person may do. The page asks that more than once (the page
      // frame and the order page each ask), and the buttons become visible on the first answer: reading them
      // then would read the page of before whenever the order page's own answer comes second. So wait until
      // every such question asked for this person has been answered, and a moment more for the drawing.
      const asks = { named: 0, open: 0 };
      const about = r => r.url().includes('/auth/whoami');
      page.on('request', r => { if (about(r)) { asks.open += 1; if (r.headers()['x-fl-person']) asks.named += 1; } });
      for (const done of ['requestfinished', 'requestfailed']) page.on(done, r => { if (about(r)) asks.open -= 1; });
      await page.goto(base + '/dashboard/index.html?searchRecord=' + encodeURIComponent(JSON.stringify({ type: 'order', id: order.id })));
      await page.getByRole('button', { name, exact: true }).click();
      await page.locator('.so-packing-slip-btn').waitFor();
      for (let quiet = 0, waited = 0; quiet < 3; waited += 1) {
        assert.ok(waited < 80, 'FL never finished saying what ' + name + ' may do');
        await page.waitForTimeout(150);
        quiet = asks.named > 0 && asks.open === 0 ? quiet + 1 : 0;
      }
      const actions = () => page.locator('#order-detail-view .so-exit-action').evaluateAll(all => all.map(b => b.dataset.action));
      const detail = await actions();
      if (process.env.SHOTS) await page.screenshot({ path: `${process.env.SHOTS}/order-${name}.png`, fullPage: true });
      await page.goto(base + '/dashboard/office.html');
      await page.locator('#office-action option').first().waitFor({ state: 'attached' });
      const office = await page.locator('#office-action option').evaluateAll(all => all.map(o => o.value));
      await own.close(); return [detail, office];
    };
    const ends = ['close_order', 'cancel_order', 'cancel_duplicate', 'reopen_order'];
    const [arturo, arturoOffice] = await open('Arturo');
    assert.deepEqual(arturo, []); assert.deepEqual(arturoOffice.filter(a => ends.includes(a)), []);
    for (const keeps of ['create_order', 'mark_order_ready']) assert.ok(arturoOffice.includes(keeps), keeps);
    const [luz, luzOffice] = await open('Luz');
    assert.deepEqual(luz, ['close', 'cancel', 'cancel_duplicate']);
    assert.deepEqual(luzOffice.filter(a => ends.includes(a)), ['close_order', 'cancel_order', 'cancel_duplicate']);
  });

  await psql(dbName, '-f', path.join(root, 'migrations/109_person_notices.sql'), '-f', path.join(root, 'migrations/121_order_drafts.sql'));
  await checkOrderDrafts(page, base);
  for(const name of ['101_kosher_oats_guard','103_yoshon_receiving','111_receive_po_matching','122_purchase_orders']){
    await psql(dbName,'-1','-f',path.join(root,'migrations',name+'.sql'));
  }
  await page.goto(base+'/dashboard/purchase-orders.html');
  await page.getByRole('button',{name:/New purchase order|Nuevo pedido de compra/}).click();
  const qty=page.locator('input[inputmode=decimal]').first();
  await qty.click();await page.keyboard.type('12,5');
  await page.keyboard.press('Escape');
  await page.getByRole('button',{name:/Save draft|Guardar borrador/}).click();
  const warning=page.locator('#fl-save-alert [role=alert]');
  await warning.waitFor();
  assert.match(await warning.textContent(),/point for decimals|punto para decimales/);
  assert.equal(await qty.inputValue(),'12,5');
  await checkPurchases(browser,base,call,query=>psql(dbName,'-c',query));
  assert.deepEqual(errors, []);
  for (const name of parts) console.log('  ok: ' + name);
  console.log(`PASS: order page save, ${parts.length} of 9 parts`);
} catch (error) {
  if (cleaning) await new Promise(() => {});   // told to stop: the signal path ends the process
  if (page) {
    const shot = path.join(os.tmpdir(), 'fl-order-page-save-failure.png');
    await page.screenshot({ path: shot, fullPage: true }).then(() => console.error('Screenshot: ' + shot), () => {});
    if (await message().count().catch(() => 0)) console.error('Message on the page: ' + await message().textContent());
  }
  if (log.trim()) console.error('Local app output:\n' + log);
  throw error;
} finally {
  await cleanup();
}
