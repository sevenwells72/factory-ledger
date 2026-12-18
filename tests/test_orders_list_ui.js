// B49, B50, B12: order names, one search over all orders, late rows, and the hidden Reservations card.
const test = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const vm = require('node:vm');
const read = name => fs.readFileSync(path.join(__dirname, '../dashboard', name), 'utf8');
const dashboard = read('dashboard.js');
function fn(name) {
  const start = dashboard.search(new RegExp('  (?:async )?function ' + name + '\\('));
  assert.ok(start >= 0, name);
  return dashboard.slice(start, dashboard.indexOf('\n  }', start) + 4);
}
function list() {
  const ctx = vm.createContext({ document: { addEventListener() {} }, window: { addEventListener() {} }, FLDesign: { date: v => v },
    PalletCalculations: { calculateOrderPallets: () => ({ calculatedPallets: null }), calculateLinePallets: () => ({ calculatedPallets: null }) } });
  vm.runInContext(read('so-list.js'), ctx);
  return ctx.window.SOList;
}
const order = over => ({ order_id: 412, order_number: 'SO-261216-004', customer: 'Sun & Stone', customer_po: '4471', requested_ship_date: '2026-12-18',
  state: 'open', fulfillment: 'unshipped', health: {}, pallet_lines: [], remaining_effective_lb: 50, ...over });

test('an order is named customer, date wanted, short number', () => {
  const { orderName } = list();
  assert.equal(orderName(order()), 'Sun & Stone, Dec 18, order 412');
  assert.equal(orderName(order({ requested_ship_date: null })), 'Sun & Stone, no date wanted, order 412');
});

test('a row shows the short number, the full number and the customer PO, escaped, and only late orders stand out', () => {
  const { row } = list();
  const html = row(order({ customer_po: '<b>7</b>', overdue: true }));
  assert.match(html, /Order 412/); assert.match(html, /SO-261216-004/); assert.match(html, /PO &lt;b&gt;7/); assert.match(html, /Sun &amp; Stone/);
  assert.match(html, /class="order-row so-late"/);
  assert.doesNotMatch(row(order({ customer_po: null, overdue: false })), /so-late|PO /);
});

test('only an order with something left to ship is called overdue', () => {
  const { row } = list(), old = { requested_ship_date: '2026-01-05' };
  assert.match(row(order(old)), /days overdue/); assert.match(row(order({ ...old, fulfillment: 'partial' })), /days overdue/);
  for (const done of [{ fulfillment: 'shipped', nothing_to_ship: true }, { nothing_to_ship: true, remaining_effective_lb: 0 }]) {
    const html = row(order({ ...old, ...done })); assert.doesNotMatch(html, /overdue|so-late/); assert.match(html, /days ago/);
  }
});

function screen(tab = 'open') {
  const fields = { 'orders-customer-search': '', 'orders-product-filter': '', 'orders-date-from': '', 'orders-date-to': '' };
  const nodes = Object.fromEntries(Object.keys(fields).map(id => [id, { value: '' }]));
  const state = { ordersTab: tab }, chosen = [];
  const ctx = vm.createContext({ state, document: { getElementById: id => nodes[id] }, selectOrdersTab: t => { state.ordersTab = t; chosen.push(t); }, plantToday: () => '2026-12-16' });
  vm.runInContext(['ordersFilters', 'ordersSearchChanged', 'ordersTabClicked', 'clearOrdersFilters', 'getFilteredOrders'].map(fn).join('\n'), ctx);
  return { ctx, state, nodes, chosen };
}

test('typing searches all orders, a tab narrows, and an empty box goes back to the tab from before', () => {
  const { ctx, state, nodes } = screen('overdue');
  nodes['orders-customer-search'].value = 'honey'; ctx.ordersSearchChanged();
  assert.equal(state.ordersTab, 'all');
  state.ordersData = [order({ state: 'closed' }), order({ fulfillment: 'shipped' }), order({ state: 'cancelled' })];
  assert.equal(ctx.getFilteredOrders().length, 3, 'shipped, closed and cancelled orders are found too');
  state.ordersTab = 'closed'; nodes['orders-customer-search'].value = 'honey n'; ctx.ordersSearchChanged();
  assert.equal(state.ordersTab, 'closed', 'typing on keeps the tab that was chosen');
  assert.equal(ctx.getFilteredOrders().length, 1);
  state.ordersTab = 'all'; nodes['orders-customer-search'].value = ''; ctx.ordersSearchChanged();
  assert.equal(state.ordersTab, 'overdue');
});

test('a tab tapped while the typing has not settled', () => {
  const { ctx, state, nodes } = screen('overdue');
  nodes['orders-customer-search'].value = 'honey'; ctx.ordersTabClicked('closed');
  assert.equal(state.ordersTab, 'closed');
  ctx.ordersSearchChanged(); assert.equal(state.ordersTab, 'closed', 'the late search does not move the tab');
  ctx.ordersTabClicked('all'); assert.equal(state.ordersTab, 'all');
  nodes['orders-customer-search'].value = ''; ctx.ordersTabClicked('all');
  assert.equal(state.ordersTab, 'overdue', 'All orders is about to hide, so it is never left selected');
});

test('a product or date filter alone keeps the tab; Clear filters empties everything', () => {
  const { ctx, state, nodes } = screen();
  nodes['orders-product-filter'].value = 'cocoa'; nodes['orders-date-from'].value = '2026-12-01'; ctx.ordersSearchChanged();
  assert.equal(state.ordersTab, 'open');
  assert.deepEqual({ ...ctx.ordersFilters() }, { search: '', product: 'cocoa', date_from: '2026-12-01', date_to: '' });
  nodes['orders-customer-search'].value = 'x'; ctx.ordersSearchChanged(); assert.equal(state.ordersTab, 'all');
  ctx.clearOrdersFilters();
  assert.equal(state.ordersTab, 'open'); assert.ok(Object.values(nodes).every(n => n.value === ''));
});

test('the Reservations card shows only while a reservation is active', () => {
  const state = { currentOrderAllocations: { allocations: [] } };
  const ctx = vm.createContext({ state, SOList: list(), escHtml: String, escAttr: String, allocatableOrderLines: () => [], allocationSourceLabel: String, allocationStatusLabel: () => 'Active' });
  vm.runInContext(fn('renderAllocationSection'), ctx);
  assert.equal(ctx.renderAllocationSection({ state: 'open' }), '');
  state.currentOrderAllocations = { allocations: [{ id: 1, status: 'released' }] };
  assert.equal(ctx.renderAllocationSection({ state: 'open' }), '');
  state.currentOrderAllocations = { allocations: [{ id: 1, status: 'active', quantity_lb: 5 }] };
  assert.match(ctx.renderAllocationSection({ state: 'open' }), /Reservations.*Release/s);
});

// ---- Card B27: one order status, in FL's words ----
const STATUS = Object.fromEntries([['cancelled', 'Cancelled'], ['shipped_short', 'Shipped short (closed)'], ['shipped_not_recorded', 'Shipped, not recorded'],
  ['shipped', 'Shipped'], ['ready_short_waiting', 'Ready short: waiting for the office'], ['ready_short_approved', 'Ready short: ship as it is'],
  ['ready_short', 'Ready short'], ['ready', 'Ready'], ['partly_shipped', 'Partly shipped'], ['open', 'Open']].map(([code, en]) => [code, { code, en, es: 'es ' + en }]));
const statusCell = html => html.slice(html.indexOf('so-fulfillment-cell'), html.indexOf('so-health-cell'));

test('B27: the row prints the status FL sends, whatever it is, under the heading Status', () => {
  const { row } = list();
  for (const status of Object.values(STATUS)) {
    const html = statusCell(row(order({ order_status: status, state: ['cancelled'].includes(status.code) ? 'cancelled' : status.code.startsWith('shipped_') ? 'closed' : 'open' })));
    assert.match(html, /data-label="Status"/);
    assert.ok(html.includes('>' + status.en + '</button>') || html.includes('>' + status.en + '<'), status.code);
  }
  // A status the page has never heard of is printed as sent: the page has no list of its own.
  assert.match(statusCell(row(order({ order_status: { code: 'new_one', en: 'Brand new words', es: 'x' } }))), />Brand new words</);
  assert.match(statusCell(row(order({}))), />Status not loaded</);                      // an older answer: nothing is made up
  const source = read('so-list.js');
  for (const words of ['Shipped short', 'Partly shipped', 'Ready short', "'Partial", "'Ready, short", "'Shipped'", "'Open'"]) assert.ok(!source.includes(words), words);
  assert.match(dashboard, /<th>Ship by<\/th><th>Status<\/th><th>Health<\/th>/); assert.doesNotMatch(dashboard, /<th>Fulfillment<\/th>/);
});

test('B27: the pounds shipped stand beside the status as a fact, also beside Ready', () => {
  const { row } = list();
  const part = { fulfillment: 'partial', shipped_effective_lb: 25, ordered_lb: 100 };
  assert.match(statusCell(row(order({ ...part, order_status: STATUS.partly_shipped }))), />Partly shipped · 25 \/ 100 lb shipped</);
  assert.match(statusCell(row(order({ ...part, ready: true, order_status: STATUS.ready }))), />Ready · 25 \/ 100 lb shipped</);
  assert.doesNotMatch(statusCell(row(order({ order_status: STATUS.open }))), / · /);
});

test('B27: an open order that is fully shipped reads Shipped and offers no Ready tick, rule on or off', () => {
  const { row, workLeft, isReady } = list();
  const done = order({ fulfillment: 'shipped', ready: true, ready_by: 'Arturo', order_status: STATUS.shipped });
  for (const on of [false, true]) {
    const html = row({ ...done, ready_from_pallets: on });
    assert.doesNotMatch(html.slice(html.indexOf('order-ready-cell'), html.indexOf('order-identity-cell')), /checkbox|pallets\.html|so-ready-state/);
    assert.match(statusCell(html), />Shipped</);
  }
  assert.equal(workLeft(done), false); assert.equal(isReady(done), false);
  assert.equal(workLeft(order({ order_status: STATUS.partly_shipped })), true); assert.equal(isReady(order({ order_status: STATUS.ready_short_waiting })), true);
  assert.equal(workLeft(order({ state: 'closed', order_status: STATUS.shipped })), false);
  // An older answer without the status: the old reading, so nothing breaks while FL is being updated.
  assert.equal(workLeft(order({ fulfillment: 'shipped' })), false); assert.equal(workLeft(order()), true); assert.equal(isReady(order({ ready: true })), true);
});

test('B27: the tabs and the calendar dots count a fully shipped open order as Shipped, not as open', () => {
  const SOList = list();
  const orders = [order({ order_id: 1, order_status: STATUS.open }), order({ order_id: 2, ready: true, order_status: STATUS.ready }),
    order({ order_id: 3, fulfillment: 'shipped', ready: true, order_status: STATUS.shipped }),
    order({ order_id: 4, state: 'closed', order_status: STATUS.shipped_short }), order({ order_id: 5, state: 'cancelled', order_status: STATUS.cancelled }),
    order({ order_id: 6, fulfillment: 'partial', requested_ship_date: '2026-12-19', order_status: STATUS.partly_shipped })];
  const state = { ordersData: orders, ordersTab: 'open' };
  const ctx = vm.createContext({ state, SOList, plantToday: () => '2026-12-01' });
  const filtered = vm.runInContext('(' + fn('getFilteredOrders') + ')', ctx);
  const ids = tab => { state.ordersTab = tab; return filtered().map(o => o.order_id); };
  assert.deepEqual(ids('open'), [1, 2, 6]); assert.deepEqual(ids('ready_to_ship'), [2]); assert.deepEqual(ids('shipped'), [3]);
  assert.deepEqual(ids('closed'), [4]); assert.deepEqual(ids('cancelled'), [5]); assert.deepEqual(ids('all'), [1, 2, 3, 4, 5, 6]);
  let sent = null;
  const dots = vm.createContext({ state, SOList, window: { dispatchEvent: event => { sent = event.detail.counts; } }, CustomEvent: function (name, init) { this.detail = init.detail; } });
  vm.runInContext('(' + fn('updateShipByCalendarIndicators') + ')', dots)();
  assert.deepEqual(JSON.parse(JSON.stringify(sent)), { '2026-12-18': 2, '2026-12-19': 1 });       // orders 1, 2 and 6; not the shipped, closed or cancelled ones
});

test('B27: the order page shows one Status in place of State and Fulfillment, and no tick on a fully shipped order', () => {
  assert.match(dashboard, /data-dimension="status"><span class="so-dimension-label">Status<\/span>\$\{SOList\.trigger\('detail-status-' \+ data\.order_id, escHtml\(SOList\.statusWord\(data\)\)/);
  assert.doesNotMatch(dashboard, /data-dimension="state"|data-dimension="fulfillment"|stateLabel|fulfillmentLabel|'Unshipped'|partial: 'Partial', shipped/);
  assert.match(dashboard, /\$\{shippedFact \? `<span class="so-shipped-fact">\$\{escHtml\(shippedFact\)\}<\/span>` : ''\}/);
  assert.match(dashboard, /if \(data\.state !== 'open' \|\| workLeft\) html \+= `<div class="so-dimension" data-dimension="ready">/);
  assert.match(dashboard, /if \(SOList\.workLeft\(summary\)\) html \+= `<div class="order-ready-drawer">/);
  const index = read('index.html');
  assert.match(index, /dashboard\.js\?v=121/); assert.match(index, /so-list\.js\?v=16/); assert.match(read('runs.html'), /so-list\.js\?v=16/);
});
