// The Needs Attention counts and the lists they open, in a real browser on a stubbed API.
//   PLAYWRIGHT_CHANNEL=chrome node tests/visual/run-attention-counts.mjs
// FL_SHOTS=<folder> also saves a picture of each state at 390 and 1440 px.
import assert from 'node:assert/strict';
import fs from 'node:fs/promises';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { chromium } from 'playwright';
import { startStaticServer } from './lib/server.mjs';
import { installApiStub, buildTokenTable, loadFixture, API_HOST } from './lib/stub.mjs';

const DASHBOARD = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..', '..', 'dashboard');
const tokens = buildTokenTable();
const day = n => tokens.get(n ? `{{TODAY${n > 0 ? '+' : ''}${n}}}` : '{{TODAY}}');
const template = (await loadFixture('sales-orders-list.json', tokens)).orders[0];
const order = (id, extra) => ({ ...template, order_id: id, order_number: `SO-T-${id}`, state: 'open', fulfillment: 'unshipped', overdue: false, ready: true, dispatch_ready: true, ...extra });

// One ready, one short, one not ticked Ready, one shipped with records that disagree,
// and enough further unticked orders to pass the ordinary 200-order limit.
let orders = [
  order(1, {}),
  order(2, { dispatch_ready: false, shortage_lb: 50 }),
  order(3, { dispatch_ready: false, ready: false }),
  order(4, { dispatch_ready: false, fulfillment: 'shipped', state: 'closed', state_reason: 'completed' }),
  ...Array.from({ length: 230 }, (_, i) => order(100 + i, { dispatch_ready: false, ready: false })),
];
const COUNTED = 233;
const receipt = (id, extra) => ({ id, product_name: `Product ${id}`, odoo_code: `P${id}`, supplier_name: `Supplier ${id}`, expected_qty: 100, received_qty: 0, remaining: 100,
  expected_date: day(-2), is_overdue: true, days_overdue: 2, status: 'open', reference_number: `R${id}`, notes: null, ...extra });
let receipts = [receipt(1), receipt(2), receipt(3), receipt(4, { is_overdue: false, days_overdue: 0, expected_date: day(5) }), receipt(5, { status: 'closed', is_overdue: false, days_overdue: 0 })];
let lowItems = [
  { product_id: 1, name: 'Test Oats', category: 'ingredient', on_hand: 5, unit: 'lb', is_low: true, active: true },
  { product_id: 2, name: 'Test Case', category: 'packaging', on_hand: 1, unit: 'each', is_low: true, active: true },
  { product_id: 3, name: 'Test Granola', category: 'finished', on_hand: 1, unit: 'lb', is_low: true, active: true },
];

const server = await startStaticServer(DASHBOARD);
const browser = await chromium.launch({ headless: true, ...(process.env.PLAYWRIGHT_CHANNEL ? { channel: process.env.PLAYWRIGHT_CHANNEL } : {}) });
const shots = process.env.FL_SHOTS;
if (shots) await fs.mkdir(shots, { recursive: true });

async function open(width) {
  const context = await browser.newContext({ viewport: { width, height: width < 600 ? 844 : 900 }, timezoneId: 'America/New_York', locale: 'en-US', reducedMotion: 'reduce' });
  await installApiStub(context, tokens, {});
  const down = new Set();
  const old = { dispatch: false }, half = new Set(), hold = { on: false, release: null, path: '/dashboard/api/notes' };
  let halfSeen = false;
  await context.route(`**://${API_HOST}/**`, async route => {
    const url = new URL(route.request().url()), q = url.searchParams, p = url.pathname;
    if (p === hold.path && hold.on) await new Promise(done => { hold.release = done; });
    if (half.has('supplies') && p === '/expected-receipts' && (halfSeen = !halfSeen) === false) return route.fulfill({ status: 500, json: { error: 'down' } });
    if (down.has(p)) return route.fulfill({ status: 500, json: { error: 'down' } });
    if (p === '/sales/orders/fulfillment-check') return route.fulfill({ json: { summary: {}, orders: orders.map(o => ({ order_id: o.order_id, dispatch_ready: o.dispatch_ready })) } });
    if (p === '/sales/orders/counts') return route.fulfill({ json: { open: orders.filter(o => o.state === 'open').length, ready_to_ship: 2, overdue: 0, shipped: 0, closed: 1, cancelled: 0 } });
    if (p === '/sales/orders') {
      const review = q.get('dispatch_review') === 'true' && !old.dispatch;
      const rows = orders.filter(o => review ? !o.dispatch_ready : (!q.get('state') || o.state === q.get('state')) && q.get('overdue_only') !== 'true');
      const sent = review ? rows : rows.slice(0, Number(q.get('limit')));
      return route.fulfill({ json: { orders: sent, count: sent.length, ...(review ? { dispatch_review: true } : {}) } });
    }
    if (p === '/expected-receipts') {
      const status = q.get('status');
      return route.fulfill({ json: { expected_receipts: receipts.filter(r => status === 'all' || r.status === status) } });
    }
    if (p === '/supplies/inventory') return route.fulfill({ json: { items: lowItems } });
    return route.fallback();
  });
  const page = await context.newPage();
  const errors = [];
  page.on('pageerror', e => errors.push(e.message));
  // These assertions cover the classic bilingual attention chips.
  await page.goto(server.origin + '/index.html?layout=classic');
  await settled(page);
  return { page, down, old, half, hold, errors, close: () => context.close() };
}
const settled = page => page.waitForFunction(() => {
  const b = document.getElementById('refresh-btn');
  return document.querySelector('[data-attention="refreshFailures"]').dataset.state !== 'unknown' && !b.classList.contains('loading');
});
const refresh = async page => { await page.evaluate(() => document.getElementById('refresh-btn').click()); await settled(page); };
const chip = (page, key) => page.locator(`[data-attention="${key}"]`);
const count = (page, key) => chip(page, key).locator('[data-att-count]').textContent();
const press = (page, key) => page.evaluate(k => document.querySelector(`[data-attention="${k}"]`).click(), key);
const home = page => page.evaluate(() => document.querySelector('.tab[data-tab="operations"]').click());
const shot = async (page, name, width) => { if (shots) await page.screenshot({ path: path.join(shots, `${name}-${width}.png`) }); };
const noSideways = async (page, what) => assert.ok(await page.evaluate(() => document.documentElement.scrollWidth - innerWidth) <= 1, `${what}: page scrolls sideways`);

try {
  for (const width of [390, 1440]) {
    const { page, down, old, half, hold, errors, close } = await open(width);

    // 1. Orders to check before shipping opens exactly the counted orders.
    assert.equal(await count(page, 'dispatchBlocked'), String(COUNTED));
    await press(page, 'dispatchBlocked');
    await page.waitForFunction(n => document.querySelectorAll('.order-row').length === n, COUNTED);
    const ids = await page.locator('.order-row').evaluateAll(rows => rows.map(r => Number(r.dataset.orderId)).sort((a, b) => a - b));
    assert.deepEqual(ids, orders.filter(o => !o.dispatch_ready).map(o => o.order_id).sort((a, b) => a - b));
    assert.ok(ids.includes(4), 'the shipped order whose records disagree is in the list');
    const note = page.locator('#orders-dispatch-note');
    assert.ok(await note.isVisible());
    assert.match(await note.textContent(), /Showing only orders to check before shipping[\s\S]*Solo se muestran los pedidos que necesitan revisión de despacho/);
    assert.equal(await page.locator('[data-orders-tab][aria-selected="true"]').textContent(), `Orders to check before shipping ${COUNTED}`);
    assert.doesNotMatch(await page.locator('#orders-refinement-summary').textContent(), /first 200/);
    await noSideways(page, 'dispatch list');
    await page.evaluate(() => scrollTo(0, 0));
    await shot(page, 'dispatch-list', width);
    // An order fixed meanwhile leaves the list, and the count follows the list.
    orders = orders.map(o => o.order_id === 3 ? { ...o, dispatch_ready: true } : o);
    await page.evaluate(() => document.querySelector('[data-orders-tab="dispatch_review"]').click());
    await page.waitForFunction(n => document.querySelectorAll('.order-row').length === n, COUNTED - 1);
    assert.equal(await count(page, 'dispatchBlocked'), String(COUNTED - 1));
    orders = orders.map(o => o.order_id === 3 ? { ...o, dispatch_ready: false } : o);
    await page.locator('#orders-dispatch-clear').click();
    await page.waitForFunction(() => document.querySelector('.order-row[data-order-id="1"]'));
    assert.equal(await note.isVisible(), false);
    assert.equal(await page.locator('#so-tab-dispatch_review').isVisible(), false);
    assert.equal(await page.locator('#so-tab-open').getAttribute('aria-selected'), 'true');
    // With nothing typed, "Clear filters" also leaves the narrowed list.
    await press(page, 'dispatchBlocked');
    await page.waitForFunction(n => document.querySelectorAll('.order-row').length === n, COUNTED);
    await page.evaluate(() => document.getElementById('orders-clear-filters').click());
    await page.waitForFunction(() => document.querySelector('#so-tab-open').getAttribute('aria-selected') === 'true' && document.querySelector('.order-row[data-order-id="1"]'));
    // A server without the filter gives an error, never a wrong list.
    old.dispatch = true; await press(page, 'dispatchBlocked');
    await page.locator('#orders-error').waitFor({ state: 'visible' });
    assert.equal(await page.locator('.order-row').count(), 0);
    old.dispatch = false;
    // Back on Open: while the dispatch list is showing, that list itself keeps the count fresh.
    await page.locator('#orders-dispatch-clear').click();
    await home(page); await refresh(page);

    // 2. Overdue receipts clears the leftover status and search text.
    assert.equal(await count(page, 'erOverdue'), '3');
    await page.evaluate(() => document.querySelector('.tab[data-tab="expected"]').click());
    await page.locator('[aria-label="Purchase order status"] [data-value="closed"]').click();
    await page.waitForFunction(() => document.querySelectorAll('.er-row').length === 1);
    await page.locator('#er-text-filter').fill('Supplier 2');
    await page.waitForFunction(() => document.querySelectorAll('.er-row').length === 0);
    assert.equal(await count(page, 'erOverdue'), '3');
    await home(page); await press(page, 'erOverdue');
    await page.waitForFunction(() => document.querySelectorAll('.er-row').length === 3);
    assert.equal(await page.locator('#er-status-filter').inputValue(), 'open');
    assert.equal(await page.locator('[aria-label="Purchase order status"] [data-value="open"]').getAttribute('aria-pressed'), 'true');
    assert.equal(await page.locator('#er-text-filter').inputValue(), '');
    assert.equal(await page.locator('#er-overdue-only').isChecked(), true);
    assert.equal(await count(page, 'erOverdue'), '3');
    await noSideways(page, 'receipts list');
    await page.evaluate(() => scrollTo(0, 0));
    await shot(page, 'overdue-receipts', width);

    // 3. Low stock: ingredients and packaging, search box emptied.
    await home(page);
    assert.equal(await count(page, 'lowStock'), '2');
    assert.match(await chip(page, 'lowStock').getAttribute('aria-label'), /^2 low-stock ingredient or supply items/);
    await page.evaluate(() => { const s = document.getElementById('supplies-search'); s.value = 'zzz'; s.dispatchEvent(new Event('input')); });
    await press(page, 'lowStock');
    assert.equal(await page.locator('#supplies-search').inputValue(), '');
    assert.equal(await page.locator('.supply-item-row').count(), 2);
    await shot(page, 'low-stock', width);
    await home(page);

    // 4. Each count says so when its own refresh failed, and only then. The overdue
    // orders count is zero here, which a phone normally hides.
    const sources = { erOverdue: '/expected-receipts', ordersOverdue: '/sales/orders', dispatchBlocked: '/sales/orders/fulfillment-check', lowStock: '/supplies/inventory', supplyRequests: '/supply-requests', todosDue: '/dashboard/api/notes' };
    assert.equal(await count(page, 'ordersOverdue'), '0');
    assert.equal(await chip(page, 'ordersOverdue').isVisible(), width > 768);
    for (const [key, source] of Object.entries(sources)) {
      const before = await count(page, key), updated = await page.locator('#last-refreshed').textContent();
      assert.ok(updated);
      await page.waitForTimeout(1100); // the "Updated" time shows seconds
      down.add(source); await refresh(page);
      const stale = chip(page, key).locator('[data-att-stale]');
      assert.ok(await stale.isVisible(), `${key} at ${width}: no visible note`);
      assert.match(await stale.textContent(), /May be out of date, as of \d{1,2}:\d{2} [AP]M.*Puede no estar al día, dato: \d{1,2}:\d{2}/s);
      // STATUS-011: no sentence of 40 characters or more stands on the screen twice.
      for (const line of await stale.locator('span').allTextContents()) assert.ok(line.trim().length < 40, `${key}: "${line}" is too long to repeat`);
      assert.match(await chip(page, key).getAttribute('aria-label'), /May be out of date, as of/);
      assert.equal(await count(page, key), before, `${key} keeps its last number`);
      assert.equal(await count(page, 'refreshFailures'), '1', `${key} is counted as a refresh failure`);
      assert.equal(await page.locator('[data-att-stale]:not([hidden])').count(), 1, `only ${key} carries the note`);
      assert.equal(await page.locator('#last-refreshed').textContent(), updated, `${key}: "Updated" moved after a failed refresh`);
      if (key === 'ordersOverdue') {
        await noSideways(page, 'stale zero');
        // An export attempt clears the error line, not the fact that the count is old.
        await page.evaluate(() => document.getElementById('orders-export-btn').click());
        assert.ok(await stale.isVisible());
      }
      down.delete(source); await refresh(page);
      assert.equal(await stale.isVisible(), false, `${key}: note stays after a good refresh`);
      assert.equal(await count(page, 'refreshFailures'), '0');
      assert.notEqual(await page.locator('#last-refreshed').textContent(), updated, `${key}: "Updated" did not move after a good refresh`);
    }
    Object.values(sources).forEach(s => down.add(s)); await refresh(page);
    assert.equal(await page.locator('[data-att-stale]:not([hidden])').count(), 6);
    await noSideways(page, 'all counts old');
    await page.locator('.attention-strip').scrollIntoViewIfNeeded();
    await shot(page, 'old-counts', width);
    down.clear(); await refresh(page);

    // A good but narrowed load (Closed receipts, another kind of note) cannot refresh the
    // count, so the note stays until a load that covers it.
    for (const [key, tab, narrow, widen, source] of [
      ['erOverdue', 'expected', '[aria-label="Purchase order status"] [data-value="closed"]', '[aria-label="Purchase order status"] [data-value="open"]', '/expected-receipts'],
      ['todosDue', 'notes', '.notes-filter-btn[data-cat="reminder"]', '.notes-filter-btn[data-cat="all"]', '/dashboard/api/notes'],
    ]) {
      const note = chip(page, key).locator('[data-att-stale]'), before = await count(page, key);
      down.add(source); await refresh(page); down.delete(source);
      await page.evaluate(t => document.querySelector(`.tab[data-tab="${t}"]`).click(), tab);
      const answered = page.waitForResponse(r => new URL(r.url()).pathname === source && r.ok());
      await page.locator(narrow).click(); await answered;
      await page.waitForFunction(() => document.querySelector('[data-attention="refreshFailures"] [data-att-count]').textContent === '0');
      assert.equal(await note.getAttribute('hidden'), null, `${key}: a narrowed load cleared the note`);
      assert.equal(await count(page, key), before);
      await page.locator(widen).click();
      await page.waitForFunction(k => document.querySelector(`[data-attention="${k}"] [data-att-stale]`).hidden, key);
    }

    // Supplies loaded without its incoming deliveries: not a complete refresh.
    await home(page); await refresh(page);
    const complete = await page.locator('#last-refreshed').textContent();
    await page.waitForTimeout(1100);
    half.add('supplies'); await refresh(page);
    assert.equal(await page.locator('#last-refreshed').textContent(), complete, '"Updated" moved although incoming deliveries did not load');
    half.clear(); await refresh(page);
    assert.notEqual(await page.locator('#last-refreshed').textContent(), complete);

    // Two overlapping loads: the newer one failed, so the older answer arriving last is ignored.
    await page.evaluate(() => document.querySelector('.tab[data-tab="notes"]').click());
    hold.on = true;
    await page.locator('.notes-filter-btn[data-cat="todo"]').click();
    while (!hold.release) await page.waitForTimeout(20);
    hold.on = false; down.add('/dashboard/api/notes');
    await page.locator('.notes-filter-btn[data-cat="all"]').click();
    await page.waitForFunction(() => !document.querySelector('[data-attention="todosDue"] [data-att-stale]').hidden);
    down.clear(); hold.release(); hold.release = null;
    await page.waitForTimeout(400);
    assert.equal(await chip(page, 'todosDue').locator('[data-att-stale]').getAttribute('hidden'), null, 'an older answer cleared a newer failure');
    assert.equal(await count(page, 'refreshFailures'), '1');
    await home(page); await refresh(page);

    // Refresh pressed twice: the first one's Notes answer is replaced by the second's. "Updated"
    // waits for the second, and stays put when the second fails.
    const standing = await page.locator('#last-refreshed').textContent();
    const pressRefresh = () => page.evaluate(() => document.getElementById('refresh-btn').click());
    const twice = async secondFails => {
      await page.waitForTimeout(1100);
      hold.on = true; await pressRefresh();
      while (!hold.release) await page.waitForTimeout(20);
      const first = hold.release; hold.release = null;
      await pressRefresh();
      while (!hold.release) await page.waitForTimeout(20);
      const second = hold.release; hold.release = null; hold.on = false;
      first(); await page.waitForTimeout(500);
      assert.equal(await page.locator('#last-refreshed').textContent(), standing, '"Updated" moved while the newer refresh was still loading');
      if (secondFails) down.add('/dashboard/api/notes');
      second(); await settled(page); down.clear();
    };
    await twice(true);
    assert.equal(await page.locator('#last-refreshed').textContent(), standing);
    assert.equal(await count(page, 'refreshFailures'), '1');
    await twice(false);
    assert.notEqual(await page.locator('#last-refreshed').textContent(), standing);

    // The automatic orders reload does not replace a Refresh still loading the orders.
    await page.evaluate(() => document.querySelector('.tab[data-tab="orders"]').click());
    let asked = 0;
    const seen = r => { if (new URL(r.url()).pathname === '/sales/orders/counts') asked++; };
    page.on('request', seen);
    hold.on = true; hold.path = '/sales/orders/counts'; await pressRefresh();
    while (!hold.release) await page.waitForTimeout(20);
    hold.on = false;
    await page.evaluate(() => document.dispatchEvent(new Event('visibilitychange')));
    await page.waitForTimeout(200);
    assert.equal(asked, 1);
    hold.release(); hold.release = null; hold.path = '/dashboard/api/notes'; await settled(page);
    page.off('request', seen);

    // An orders answer that starts and then freezes ends as a failed refresh; the next
    // automatic reload runs and clears it. Only the 15-second body limit is shortened.
    await page.evaluate(() => {
      const realFetch = window.fetch, realTimeout = window.setTimeout;
      window.__undo = () => { window.fetch = realFetch; window.setTimeout = realTimeout; };
      window.setTimeout = (fn, ms, ...rest) => realTimeout(fn, ms === 15000 && String(fn).includes('stopped partway') ? 300 : ms, ...rest);
      window.fetch = async (url, options) => {
        const answer = await realFetch(url, options);
        if (new URL(url, location.href).pathname !== '/sales/orders/counts') return answer;
        return new Response(new ReadableStream({ start(c) { c.enqueue(new TextEncoder().encode('{"open":')); } }), { status: 200, headers: { 'content-type': 'application/json' } });
      };
    });
    const noteShown = shown => page.waitForFunction(on => document.querySelector('[data-attention="ordersOverdue"] [data-att-stale]').hidden !== on, shown, { timeout: 5000 });
    const reloadItself = () => page.evaluate(() => { document.activeElement?.blur(); document.dispatchEvent(new Event('visibilitychange')); });
    await reloadItself(); await noteShown(true);
    await page.evaluate(() => { window.__thaw = window.fetch; window.__undo(); });
    await reloadItself(); await noteShown(false);
    // The same freeze during a Refresh: "Updated" stays put.
    const beforeFreeze = await page.locator('#last-refreshed').textContent();
    await page.waitForTimeout(1100);
    await page.evaluate(() => { const f = window.__thaw, t = window.setTimeout; window.fetch = f; window.setTimeout = (fn, ms, ...rest) => t(fn, ms === 15000 && String(fn).includes('stopped partway') ? 300 : ms, ...rest); window.__undo2 = () => { window.setTimeout = t; window.__undo(); }; });
    await pressRefresh(); await noteShown(true); await settled(page);
    assert.equal(await page.locator('#last-refreshed').textContent(), beforeFreeze, '"Updated" moved although the orders answer froze');
    await page.evaluate(() => window.__undo2());
    await refresh(page);
    assert.equal(await count(page, 'refreshFailures'), '0');

    // The reload nobody asked for (every two minutes) also marks the count.
    await page.evaluate(() => document.querySelector('.tab[data-tab="orders"]').click());
    down.add('/sales/orders');
    await page.evaluate(() => document.dispatchEvent(new Event('visibilitychange')));
    await page.waitForFunction(() => !document.querySelector('[data-attention="ordersOverdue"] [data-att-stale]').hidden);
    assert.ok(await page.locator('.order-row').count() > 0, 'the list stays on screen');
    down.clear();
    await page.evaluate(() => document.dispatchEvent(new Event('visibilitychange')));
    await page.waitForFunction(() => document.querySelector('[data-attention="ordersOverdue"] [data-att-stale]').hidden);

    assert.deepEqual(errors, []);
    await close();
  }
  console.log('PASS: attention counts open exactly what they count, and old counts say so, at 390 and 1440');
} finally {
  await browser.close();
  await server.close();
}
