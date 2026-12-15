// Order page editing: Luz cancels one line with a reason and adds a product; the cancelled line
// stays crossed out with who, when and why; the total follows the pricing rule; Arturo sees
// view only. Real browser at 1440 × 1000 against a LOCAL server
// (tests/visual/person_selection_fixture.py on a dedicated local DB; other origins aborted).
import assert from 'node:assert/strict';
import fs from 'node:fs/promises';
import { chromium } from 'playwright';
const base = process.env.PERSON_BROWSER_ORIGIN || 'http://127.0.0.1:8149';
assert.ok(['localhost', '127.0.0.1'].includes(new URL(base).hostname));
const fixture = JSON.parse(await fs.readFile('.venv-test/person-selection/fixture.json', 'utf8'));
const out = '.venv-test/order-page-edit-visual'; await fs.mkdir(out, { recursive: true });

async function call(path, body, person = 'Luz') {
  const response = await fetch(base + path, { method: body ? 'POST' : 'GET', headers: { 'X-FL-Person': person, 'Content-Type': 'application/json' }, body: body ? JSON.stringify(body) : undefined });
  const json = await response.json(); assert.ok(response.ok, path + ' ' + JSON.stringify(json)); return json;
}
// 3 cases at $30 a case (5 lb cases) and 20 lb at $2 a pound: $130.
const prepared = await call('/sales/orders/prepare', { client_source: 'dashboard', customer_id: fixture.customer, customer_po: 'EDIT-' + Date.now(),
  lines: [{ product_id: fixture.products.Cases.id, quantity: 3, unit: 'cases', unit_price: 30 },
          { product_id: fixture.products.Ingredient.id, quantity: 20, unit: 'lb', unit_price: 2 }] });
const order = await call('/tickets/' + prepared.ticket + '/commit', { payload_hash: prepared.payload_hash, acknowledged_warnings: prepared.warnings.filter(w => w.requires_ack).map(w => w.code) });
const [casesLine, poundsLine] = order.lines.map(l => l.line_id);

const browser = await chromium.launch({ channel: 'chrome', headless: true });
const errors = [], calls = [];
async function openAs(person) {
  const page = await browser.newPage({ viewport: { width: 1440, height: 1000 } });
  page.on('pageerror', e => errors.push(person + ': ' + e.message));
  page.on('request', r => calls.push({ person, path: new URL(r.url()).pathname, method: r.method(), body: r.headers()['content-type']?.includes('application/json') ? r.postDataJSON() : null }));
  await page.route('**/*', r => new URL(r.request().url()).origin === base ? r.continue() : r.abort());
  await page.goto(base + '/dashboard/index.html?searchRecord=' + encodeURIComponent(JSON.stringify({ type: 'order', id: order.order_id })));
  // The page asks who is there before anything can change.
  const name = page.getByRole('button', { name: person, exact: true });
  await name.waitFor(); await name.click();
  await page.locator(person === 'Arturo' ? '.order-view-only' : '.order-edit-toggle-btn').waitFor();
  return page;
}
const money = text => text.replace(/[^0-9.]/g, '');

try {
  // Luz: the order shows its total by the pricing rule and one Edit order button.
  const page = await openAs('Luz');
  await page.locator('.so-order-value').waitFor();
  assert.equal(money(await page.locator('.so-order-value').textContent()), '130.00');
  await page.locator('.order-edit-toggle-btn').click();
  await page.locator('.order-save-btn').waitFor();

  // Cancel the pounds line: the reason box appears, the total drops to $90; Save without a reason is refused.
  await page.locator(`.order-line-cancel-btn[data-line-id="${poundsLine}"]`).click();
  await page.locator(`.order-line-cancel-row[data-line-id="${poundsLine}"] .order-line-cancel-reason`).waitFor();
  assert.equal(money(await page.locator('[data-edit-total]').textContent()), '90.00');
  const before = calls.length;
  await page.locator('.order-save-btn').click();
  await page.locator('.order-edit-message.error').waitFor();
  assert.match(await page.locator('.order-edit-message').textContent(), /Type why .* is cancelled, or press Keep line\./);
  assert.equal(calls.slice(before).filter(c => c.method === 'POST').length, 0, 'nothing sent without a reason');
  // Keep line puts it back; cancel again and type the reason.
  await page.locator(`.order-line-keep-btn[data-line-id="${poundsLine}"]`).click();
  assert.equal(money(await page.locator('[data-edit-total]').textContent()), '130.00');
  await page.locator(`.order-line-cancel-btn[data-line-id="${poundsLine}"]`).click();
  await page.locator(`.order-line-cancel-row[data-line-id="${poundsLine}"] .order-line-cancel-reason`).fill('Customer has enough oats');

  // Add a product: 2 cases at $30 a case = $60; total $150.
  await page.locator('.order-add-line-btn').click();
  const added = page.locator('.order-new-line').first();
  await added.locator('.order-new-product-query').fill('PS-70');
  await added.locator('.order-new-product-search').click();
  await added.locator('.order-new-product-option').first().click();
  assert.equal(await added.locator('.order-new-unit').inputValue(), 'cases');
  await added.locator('.order-new-qty').fill('2');
  await added.locator('.order-new-price').fill('30');
  assert.equal(money(await added.locator('.order-new-amount').textContent()), '60.00');
  assert.equal(money(await page.locator('[data-edit-total]').textContent()), '150.00');
  await page.screenshot({ path: out + '/editing.png', fullPage: true });

  // Save: one cancel ticket with the reason, one add ticket; then the order shows the result.
  await page.locator('.order-save-btn').click();
  await page.locator('.order-edit-message.success').waitFor();
  const prepares = calls.filter(c => c.person === 'Luz' && c.method === 'POST' && c.path.endsWith('/prepare')).map(c => [c.path, c.body]);
  assert.deepEqual(prepares, [
    [`/sales/orders/${order.order_id}/lines/${poundsLine}/cancel/prepare`, { client_source: 'dashboard', reason: 'Customer has enough oats' }],
    [`/sales/orders/${order.order_id}/lines/prepare`, { client_source: 'dashboard', lines: [{ product_id: fixture.products.Cases.id, quantity: 2, unit: 'cases', unit_price: 30 }] }],
  ]);
  const cancelled = page.locator(`tr.so-line-cancelled[data-line-id="${poundsLine}"]`);
  await cancelled.waitFor();
  assert.match(await cancelled.locator('.order-line-cancelled-note').textContent(), /^Cancelled by Luz · .+ · Reason: Customer has enough oats$/);
  assert.equal(await cancelled.locator('td').first().evaluate(td => getComputedStyle(td).textDecorationLine), 'line-through');
  assert.equal(await cancelled.locator('.order-line-cancelled-note').evaluate(p => getComputedStyle(p).display), 'inline-block');
  assert.equal(money(await page.locator('.so-order-value').textContent()), '150.00');
  assert.equal(await page.locator('#so-detail-content tbody tr[data-line-id]').count(), 3, 'the cancelled line stays on the order');
  await page.screenshot({ path: out + '/saved.png', fullPage: true });

  // Arturo: view only, no Edit order button; FL refuses him anyway.
  const arturo = await openAs('Arturo');
  await arturo.locator('.order-view-only').waitFor();
  assert.equal(await arturo.locator('.order-view-only').textContent(), 'View only for Arturo: Luz, Miriam or Michael can change this order.');
  assert.equal(await arturo.locator('.order-edit-toggle-btn').count(), 0);
  const refused = await fetch(base + `/sales/orders/${order.order_id}/lines/${casesLine}/cancel/prepare`, { method: 'POST',
    headers: { 'X-FL-Person': 'Arturo', 'Content-Type': 'application/json' }, body: JSON.stringify({ client_source: 'dashboard', reason: 'test' }) });
  assert.equal(refused.status, 403);
  assert.equal((await refused.json()).detail.error_code, 'PERSON_NOT_ALLOWED');
  await arturo.screenshot({ path: out + '/arturo.png', fullPage: true });

  assert.deepEqual(errors, []);
  console.log(JSON.stringify({ order: order.order_number, screenshots: out }));
  console.log('PASS: Luz cancelled a line with a reason and added 2 cases ($130 → $150); the cancelled line stays crossed out with who, when and why; Arturo sees view only and FL refuses him');
} finally {
  await browser.close();
}
