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
