// Office "Update order header": only changed fields are sent, a cleared field saves as empty, an
// untouched form is refused before any draft. Real browser at 390 × 844 against a LOCAL server
// (tests/visual/person_selection_fixture.py on a dedicated local DB; other origins aborted).
import assert from 'node:assert/strict';
import fs from 'node:fs/promises';
import { chromium } from 'playwright';
const base = process.env.PERSON_BROWSER_ORIGIN || 'http://127.0.0.1:8149';
assert.ok(['localhost', '127.0.0.1'].includes(new URL(base).hostname));
const fixture = JSON.parse(await fs.readFile('.venv-test/person-selection/fixture.json', 'utf8'));
const out = '.venv-test/office-header-clear-visual'; await fs.mkdir(out, { recursive: true });
const person = 'Luz';

async function call(path, body) {
  const response = await fetch(base + path, { method: body ? 'POST' : 'GET', headers: { 'X-FL-Person': person, 'Content-Type': 'application/json' }, body: body ? JSON.stringify(body) : undefined });
  const json = await response.json(); assert.ok(response.ok, path + ' ' + JSON.stringify(json)); return json;
}
const po = 'HDR-' + Date.now();
const prepared = await call('/sales/orders/prepare', { client_source: 'dashboard', customer_id: fixture.customer, customer_po: po,
  requested_ship_date: '2026-12-30', notes: 'Call before delivery', notes_es: 'Llamar antes de entregar',
  lines: [{ product_id: fixture.products.Cases.id, quantity: 3, unit: 'cases' }] });
const order = await call('/tickets/' + prepared.ticket + '/commit', { payload_hash: prepared.payload_hash, acknowledged_warnings: prepared.warnings.filter(w => w.requires_ack).map(w => w.code) });
const preparedB = await call('/sales/orders/prepare', { client_source: 'dashboard', customer_id: fixture.customer, customer_po: po + '-B',
  lines: [{ product_id: fixture.products.Cases.id, quantity: 4, unit: 'cases' }] });
const orderB = await call('/tickets/' + preparedB.ticket + '/commit', { payload_hash: preparedB.payload_hash, acknowledged_warnings: preparedB.warnings.filter(w => w.requires_ack).map(w => w.code) });

const browser = await chromium.launch({ channel: 'chrome', headless: true });
const page = await browser.newPage({ viewport: { width: 390, height: 844 } }), calls = [], errors = [];
page.on('pageerror', e => errors.push(e.message));
page.on('request', r => calls.push({ path: new URL(r.url()).pathname, method: r.method(), body: r.headers()['content-type']?.includes('application/json') ? r.postDataJSON() : null }));
await page.route('**/*', r => new URL(r.request().url()).origin === base ? r.continue() : r.abort());
const picker = name => page.locator(`[data-picker="${name}"]`);
const headerPrepares = () => calls.filter(c => c.method === 'POST' && c.path.endsWith('/header/prepare'));
async function pickOrder(number) {
  await picker('order').locator('input').fill(number);
  const loaded = page.waitForResponse(r => r.url().endsWith('/office-options'));
  await picker('order').getByRole('button', { name: 'Search', exact: true }).click(); await loaded;
}
async function openHeader() {
  await page.locator('#office-action').selectOption('update_order_header'); await page.locator('#office-form').waitFor();
  await picker('order').locator('input').fill(order.order_number);
  const loaded = page.waitForResponse(r => r.url().endsWith('/office-options'));
  await picker('order').getByRole('button', { name: 'Search', exact: true }).click(); await loaded;
}
async function prepareAndRecord() {
  await page.getByRole('button', { name: 'Prepare draft', exact: true }).click();
  await page.getByRole('heading', { name: 'Draft — review before recording', exact: true }).waitFor();
  for (const box of await page.locator('#resolution [data-warning]').all()) await box.check();
  await page.locator('#resolution').getByRole('button', { name: 'Record', exact: true }).click();
  await page.locator('#resolution .good a').waitFor();
}

try {
  await page.goto(base + '/dashboard/office.html');
  await page.getByRole('button', { name: person, exact: true }).click(); await page.locator('#office-action').waitFor();

  // 1. Clear the ship-by date only: just that field is sent (as null) and saved empty; the rest stay.
  await openHeader();
  await page.waitForFunction(() => document.querySelector('[name=notes]')?.value === 'Call before delivery');
  await page.locator('[name=requested_ship_date]').fill('');
  await prepareAndRecord();
  assert.deepEqual(headerPrepares().at(-1).body, { client_source: 'dashboard', requested_ship_date: null });
  let saved = await call('/sales/orders/' + order.order_id);
  assert.equal(saved.requested_ship_date, null);
  assert.equal(saved.notes, 'Call before delivery'); assert.equal(saved.notes_es, 'Llamar antes de entregar'); assert.equal(saved.customer_po, po);
  await page.screenshot({ path: out + '/cleared-date-390.png', fullPage: true });

  // 2. Clear both notes: both go as null and are saved empty.
  await page.locator('#office-action').selectOption('update_order_line'); await openHeader();
  await page.waitForFunction(() => document.querySelector('[name=notes]')?.value === 'Call before delivery');
  await page.locator('[name=notes]').fill(''); await page.locator('[name=notes_es]').fill('');
  await prepareAndRecord();
  assert.deepEqual(headerPrepares().at(-1).body, { client_source: 'dashboard', notes: null, notes_es: null });
  saved = await call('/sales/orders/' + order.order_id);
  assert.equal(saved.notes, null); assert.equal(saved.notes_es ?? null, null); assert.equal(saved.customer_po, po);

  // 3. Nothing changed: refused on the page, no draft is prepared.
  await page.locator('#office-action').selectOption('update_order_line'); await openHeader();
  await page.waitForFunction(p => document.querySelector('[name=customer_po]')?.value === p, po);
  const before = headerPrepares().length;
  await page.getByRole('button', { name: 'Prepare draft', exact: true }).click();
  await page.locator('#notice.bad').waitFor();
  assert.match(await page.locator('#notice').textContent(), /Nothing was changed/);
  assert.equal(headerPrepares().length, before);
  await page.screenshot({ path: out + '/nothing-changed-390.png', fullPage: true });

  // 3b. A customer chosen while order A was loaded is dropped when order B is picked (Codex review of PR 287).
  await page.locator('#office-action').selectOption('update_order_line'); await openHeader();
  await picker('customer').locator('input').fill('Person Browser Customer');
  await picker('customer').getByRole('button', { name: 'Search', exact: true }).click();
  await picker('customer').locator('.picker-options button').first().click();
  await picker('customer').getByText(/^Selected: /).waitFor();
  await pickOrder(orderB.order_number);
  await page.waitForFunction(p => document.querySelector('[name=customer_po]')?.value === p, po + '-B');
  assert.equal(await picker('customer').locator('input').inputValue(), '');
  const beforeB = headerPrepares().length;
  await page.getByRole('button', { name: 'Prepare draft', exact: true }).click();
  await page.locator('#notice.bad').waitFor();
  assert.match(await page.locator('#notice').textContent(), /Nothing was changed/);
  assert.equal(headerPrepares().length, beforeB, 'no customer change is sent for order B');

  // 4. Clearing the English note while the Spanish one stays is refused by FL with a clear message.
  await call('/sales/orders/' + order.order_id + '/header/prepare', { client_source: 'dashboard', notes: 'EN', notes_es: 'ES' })
    .then(t => call('/tickets/' + t.ticket + '/commit', { payload_hash: t.payload_hash, acknowledged_warnings: [] }));
  await page.locator('#office-action').selectOption('update_order_line'); await openHeader();
  await page.waitForFunction(() => document.querySelector('[name=notes]')?.value === 'EN');
  await page.locator('[name=notes]').fill('');
  await page.getByRole('button', { name: 'Prepare draft', exact: true }).click();
  await page.getByText(/The Spanish note needs the English note/).first().waitFor();
  assert.equal(await page.locator('#resolution').getByRole('button', { name: 'Record', exact: true }).isDisabled(), true);
  saved = await call('/sales/orders/' + order.order_id);
  assert.equal(saved.notes, 'EN');
  await page.screenshot({ path: out + '/english-note-required-390.png', fullPage: true });

  assert.deepEqual(errors, []);
  console.log(JSON.stringify({ ok: true, order: order.order_number }));
} catch (error) { await page.screenshot({ path: out + '/failure.png', fullPage: true }); if (await page.locator('#notice').count()) console.error('Visible notice:', await page.locator('#notice').textContent()); throw error; }
finally { await browser.close(); }
