const test = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const vm = require('node:vm');
const path = require('node:path');
const source = fs.readFileSync(path.join(__dirname, '../dashboard/dashboard.js'), 'utf8');

const RENDER = ['orderExitGrant', 'orderLineDroppedText', 'dropsOrderLineRest', 'decimalOf', 'decimalDivide', 'halfUpCents', 'pyRound', 'orderLineQuantities', 'orderLinePriceBasis', 'orderLineCaseSize', 'orderCasesText', 'orderLineAmount', 'orderMoney',
  'orderTotal', 'orderLineShipped', 'orderLineCancelledText', 'renderPaperState', 'renderPapersPrinted', 'renderOrderDetail'];

function functionSource(name, async = false) {
  const start = source.indexOf(`  ${async ? 'async ' : ''}function ${name}(`);
  assert.ok(start >= 0);
  return source.slice(start, source.indexOf('\n  }', start) + 4);
}

test('edit mode renders service counts read-only and physical pounds editable', () => {
  const noop = () => '';
  const context = vm.createContext({
    state: { orderDetailEditMode: true, orderReadyWrites: new Set() },
    SOList: { closeExplanation: noop, number: String, paragraph: String,
      statusWord: order => order.order_status?.en || 'Status not loaded', workLeft: order => order.state === 'open' && order.order_status?.code !== 'shipped', isReady: order => String(order.order_status?.code || '').startsWith('ready'), shippedFact: () => '',
      explanation: () => ({ attrs: '', content: '' }), trigger: (id, label) => label,
      healthContent: noop, bindExplanations: noop },
    canEditOrderHeader: () => true, canEditOrderLines: () => true, canChangeOrder: () => true,
    canAddOrderLines: () => true, orderGrant: () => true, roundCents: v => Math.round((v + Number.EPSILON) * 100) / 100,
    orderDetailFlag: () => ({ ready: false, metadataKnown: true }),
    orderDetailShipDate: noop, escHtml: String, escAttr: String,
    PalletCalculations: { calculateLinePallets: () => ({ calculatedPallets: null }) },
    renderOrderEditActions: noop, renderShippedCorrection: noop, renderAllocationSection: noop, renderShippingPreviewSection: noop,
    bindOrderInventoryToggles: noop, bindOrderDetailEditControls: noop,
    bindOrderDetailActions: noop, bindAllocationControls: noop,
  });
  vm.runInContext(RENDER.map(name => functionSource(name)).join('\n'), context);
  const container = { innerHTML: '' };
  context.renderOrderDetail({ order_id: 1, state: 'open', lines: [
    { line_id: 11, product: 'Pallet', unit: 'each', quantity: 3, unit_quantity: 3,
      quantity_lb: 0, is_service: true, case_price: 12.5, line_status: 'pending' },
    { line_id: 12, product: 'Food', quantity_lb: 50, case_price: 30, line_status: 'pending' },
  ] }, container, true);
  const service = container.innerHTML.match(/<tr[^>]*data-line-id="11">([\s\S]*?)<\/tr>/)[1];
  assert.match(service, /data-label="Ordered units">3 units<\/td>/);
  assert.doesNotMatch(service, /order-line-qty-input/);
  assert.match(service, /order-line-price-input/);
  const physical = container.innerHTML.match(/<tr[^>]*data-line-id="12">([\s\S]*?)<\/tr>/)[1];
  assert.match(physical, /order-line-qty-input[^>]*value="50"/);
});

test('edit mode offers cases beside pounds and names what the price is per', () => {
  const noop = () => '';
  const context = vm.createContext({
    state: { orderDetailEditMode: true, orderReadyWrites: new Set() },
    SOList: { closeExplanation: noop, number: String, paragraph: String,
      statusWord: order => order.order_status?.en || 'Status not loaded', workLeft: order => order.state === 'open' && order.order_status?.code !== 'shipped', isReady: order => String(order.order_status?.code || '').startsWith('ready'), shippedFact: () => '',
      explanation: () => ({ attrs: '', content: '' }), trigger: (id, label) => label,
      healthContent: noop, bindExplanations: noop },
    canEditOrderHeader: () => true, canEditOrderLines: () => true, canChangeOrder: () => true,
    canAddOrderLines: () => true, orderGrant: () => true, roundCents: v => Math.round((v + Number.EPSILON) * 100) / 100,
    orderDetailFlag: () => ({ ready: false, metadataKnown: true }),
    orderDetailShipDate: noop, escHtml: String, escAttr: String,
    PalletCalculations: { calculateLinePallets: () => ({ calculatedPallets: null }) },
    renderOrderEditActions: noop, renderShippedCorrection: noop, renderAllocationSection: noop, renderShippingPreviewSection: noop,
    bindOrderInventoryToggles: noop, bindOrderDetailEditControls: noop,
    bindOrderDetailActions: noop, bindAllocationControls: noop,
  });
  vm.runInContext(RENDER.map(name => functionSource(name)).join('\n'), context);
  const order = { order_id: 1, state: 'open', lines: [
    { line_id: 21, product: 'Coconut 25 LB', quantity_lb: 375, case_size_lb: 25, unit: 'cases', case_price: 3.25, line_status: 'pending' },
    { line_id: 22, product: 'Bulk oats', quantity_lb: 80, case_size_lb: null, unit: 'lb', case_price: 1.1, line_status: 'pending' },
    { line_id: 24, product: 'Granola 10 LB', quantity_lb: 500, case_size_lb: 10, unit: 'lb', case_price: 1.69, line_status: 'pending' },
    { line_id: 25, product: 'Old order line 10 LB', quantity_lb: 500, case_size_lb: 10, case_price: 16.9, price_basis: 'per_case', line_status: 'pending' },
    { line_id: 23, product: 'Pallet', unit: 'each', quantity: 2, unit_quantity: 2, quantity_lb: 0, is_service: true, case_size_lb: 40, case_price: 12, line_status: 'pending' },
  ] };
  const container = { innerHTML: '' };
  context.renderOrderDetail(order, container, true);
  const row = id => container.innerHTML.match(new RegExp('<tr[^>]*data-line-id="' + id + '"[^>]*>([\\s\\S]*?)</tr>'))[0];
  assert.match(row(21), /data-case-size-lb="25"/);
  assert.match(row(21), /order-line-cases-input[^>]*value="15"/);
  assert.match(row(21), /order-line-qty-input[^>]*value="375"/);
  assert.match(row(21), /Price per case/);
  assert.doesNotMatch(row(22), /order-line-cases-input/);
  assert.match(row(22), /Price per lb/);
  assert.match(row(24), /order-line-cases-input[^>]*value="50"/);
  assert.match(row(24), /Price per lb/);
  assert.match(row(25), /Price per case/);
  assert.doesNotMatch(row(23), /order-line-cases-input|data-case-size-lb/);
  assert.match(row(23), /Price per unit/);
  context.renderOrderDetail(order, container, false);
  assert.match(row(21), /375 lb <span class="order-cases">· 15 cases<\/span>/);
  assert.doesNotMatch(row(22), /order-cases/);
});

test('typing cases fills pounds and typing pounds fills cases', () => {
  const context = vm.createContext({});
  vm.runInContext(functionSource('syncOrderLineQuantity'), context);
  const cases = { value: '25' }, pounds = { value: '375' };
  const row = { dataset: { caseSizeLb: '25' }, querySelector: selector => selector === '.order-line-cases-input' ? cases : pounds };
  context.syncOrderLineQuantity(row, cases);
  assert.equal(pounds.value, '625');
  pounds.value = '500'; context.syncOrderLineQuantity(row, pounds);
  assert.equal(cases.value, '20');
  cases.value = ''; context.syncOrderLineQuantity(row, cases);
  assert.equal(pounds.value, '');
});

function editContext(order, extra = {}) {
  const requests = [], messages = [], refreshed = [];
  const context = vm.createContext({
    encodeURIComponent, FLDashboard: { ready: Promise.resolve(true), writesEnabled: true },
    state: { currentOrderDetail: order, orderEditSaving: false },
    document: { getElementById: () => ({}) },
    canEditOrderHeader: () => true, apiErrorDetail: error => error?.detail || null,
    parseApiErrorMessage: () => 'generic', hideError() {},
    setOrderDetailMessage: (container, text) => messages.push(text),
    refreshOrderDetail: async (id, message) => refreshed.push(message),
    fetchSalesAPI: async (url, options) => {
      requests.push({ url, method: options.method, body: JSON.parse(options.body) });
      if (extra.respond) return extra.respond(url, requests.length);
      return url.endsWith('/commit') ? { receipt_number: 'ORD-261208-001', success: true }
        : { ticket: 'T' + requests.length, payload_hash: 'H' + requests.length, can_commit: true, warnings: [], blockers: [] };
    },
  });
  for (const name of ['recordOrderTicket', 'saveOrderEdits']) vm.runInContext(functionSource(name, true), context);
  for (const name of ['beyondFourPlaces', 'orderEditErrorMessage', 'collectOrderHeaderChanges', 'orderLineShipped', 'orderLineQuantities', 'dropsOrderLineRest', 'orderLineDropRow', 'syncOrderLineDrops', 'collectOrderLineChanges', 'collectOrderLineCancels', 'collectOrderNewLines']) vm.runInContext(functionSource(name), context);
  return { context, requests, messages, refreshed };
}
function editContainer(rows, fields = {}, newLines = []) {
  return { querySelectorAll: selector => selector === '.order-new-line' ? newLines
      : selector.includes('data-cancelling') ? rows.filter(row => row.dataset.cancelling === '1') : rows,
    querySelector: selector => fields[selector] || null };
}
const lineRow = (id, qty, price) => ({ dataset: { lineId: String(id) }, querySelector: selector =>
  selector === '.order-line-price-input' ? { value: price } : selector === '.order-line-qty-input' && qty != null ? { value: qty } : null });

test('service price is saved in place through a ticket, without a quantity', async () => {
  const { context, requests, refreshed, messages } = editContext({ order_id: 1, lines: [
    { line_id: 11, unit: 'each', quantity: 3, quantity_lb: 0, case_price: 12.5 }] });
  await context.saveOrderEdits(editContainer([lineRow(11, null, '0')]));
  assert.deepEqual(requests.map(r => r.url), ['/sales/orders/1/lines/11/update/prepare', '/tickets/T1/commit'], messages.join('; '));
  assert.deepEqual(requests[0].body, { client_source: 'dashboard', unit_price: 0 });
  assert.deepEqual(requests[1].body, { payload_hash: 'H1', acknowledged_warnings: [] });
  assert.deepEqual(refreshed, ['Saved. Receipt ORD-261208-001.']);
});

test('a changed quantity and ship date are recorded on the order page; untouched lines are not sent', async () => {
  const { context, requests, refreshed } = editContext({ order_id: 7, requested_ship_date: '2026-12-10', notes: 'x', lines: [
    { line_id: 21, quantity_lb: 500, case_price: 30 }, { line_id: 22, quantity_lb: 100, case_price: 9 }] });
  await context.saveOrderEdits(editContainer([lineRow(21, '750', '30'), lineRow(22, '100', '9')],
    { '.order-edit-ship-date': { value: '2026-12-12' }, '.order-edit-notes': { value: 'x' } }));
  assert.deepEqual(requests.map(r => r.url), ['/sales/orders/7/lines/21/update/prepare', '/tickets/T1/commit',
    '/sales/orders/7/header/prepare', '/tickets/T3/commit']);
  assert.deepEqual(requests[0].body, { client_source: 'dashboard', quantity_lb: 750 });
  assert.deepEqual(requests[2].body, { client_source: 'dashboard', requested_ship_date: '2026-12-12' });
  assert.ok(requests.every(r => r.method === 'POST'));
  assert.deepEqual(refreshed, ['Saved 2 changes. Receipts ORD-261208-001, ORD-261208-001.']);
});

test('nothing is recorded when FL blocks the draft, when nothing changed, or when a quantity is invalid', async () => {
  const order = { order_id: 7, lines: [{ line_id: 21, quantity_lb: 500, case_price: 30 }] };
  let run = editContext(order, { respond: () => ({ ticket: 'T', payload_hash: 'H', can_commit: false,
    blockers: [{ code: 'LINE_NOT_EDITABLE', message: 'Line #21 is already fulfilled.' }] }) });
  await run.context.saveOrderEdits(editContainer([lineRow(21, '750', '30')]));
  assert.equal(run.requests.length, 1);
  assert.equal(run.messages.at(-1), 'Not saved. Line #21 is already fulfilled.');
  assert.deepEqual(run.refreshed, []);
  run = editContext(order);
  await run.context.saveOrderEdits(editContainer([lineRow(21, '500', '30')]));
  assert.equal(run.requests.length, 0);
  run = editContext(order);
  await run.context.saveOrderEdits(editContainer([lineRow(21, '0', '30')]));
  assert.equal(run.requests.length, 0);
  assert.match(run.messages.at(-1), /greater than zero/);
});

test('cleared notes are sent as empty text; a cleared ship-by date is refused, not silently dropped', async () => {
  const order = { order_id: 7, requested_ship_date: '2026-12-10', notes: 'call first', lines: [] };
  let run = editContext(order);
  await run.context.saveOrderEdits(editContainer([], { '.order-edit-ship-date': { value: '2026-12-10' }, '.order-edit-notes': { value: '' } }));
  assert.deepEqual(run.requests[0].body, { client_source: 'dashboard', notes: '' });
  assert.deepEqual(run.refreshed, ['Saved. Receipt ORD-261208-001.']);
  run = editContext(order);
  await run.context.saveOrderEdits(editContainer([], { '.order-edit-ship-date': { value: '' }, '.order-edit-notes': { value: 'call first' } }));
  assert.equal(run.requests.length, 0);
  assert.match(run.messages.at(-1), /cannot be removed here/);
});

test('an unanswered commit is retried once, then reported as unknown and never as not saved', async () => {
  const order = { order_id: 7, lines: [{ line_id: 21, quantity_lb: 500, case_price: 30 }] };
  const draft = { ticket: 'T', payload_hash: 'H', can_commit: true };
  let commits = 0;
  let run = editContext(order, { respond: url => { if (!url.endsWith('/commit')) return draft;
    if (++commits === 1) throw new Error('timeout'); return { receipt_number: 'ORD-261208-009', replayed: true }; } });
  await run.context.saveOrderEdits(editContainer([lineRow(21, '750', '30')]));
  assert.equal(commits, 2);
  assert.deepEqual(run.refreshed, ['Saved. Receipt ORD-261208-009.']);
  run = editContext(order, { respond: url => { if (!url.endsWith('/commit')) return draft; throw Object.assign(new Error('down'), { status: 502 }); } });
  await run.context.saveOrderEdits(editContainer([lineRow(21, '750', '30')]));
  assert.equal(run.requests.filter(r => r.url.endsWith('/commit')).length, 2);
  assert.match(run.messages.at(-1), /may or may not be saved/);
  assert.doesNotMatch(run.messages.join(' '), /Not saved/);
  assert.equal(run.refreshed.length, 1);
  run = editContext(order, { respond: url => { if (!url.endsWith('/commit')) return draft;
    throw Object.assign(new Error('stale'), { status: 409, detail: { error_code: 'TICKET_STALE', message: 'The order changed; prepare again.' } }); } });
  await run.context.saveOrderEdits(editContainer([lineRow(21, '750', '30')]));
  assert.equal(run.requests.filter(r => r.url.endsWith('/commit')).length, 1);
  assert.equal(run.messages.at(-1), 'Not saved. The order changed; prepare again.');
});

test('a commit FL does not confirm is reported as not saved', async () => {
  const run = editContext({ order_id: 7, lines: [{ line_id: 21, quantity_lb: 500, case_price: 30 }] },
    { respond: url => url.endsWith('/commit') ? { held: true, receipt_number: 'ORD-1' } : { ticket: 'T', payload_hash: 'H', can_commit: true } });
  await run.context.saveOrderEdits(editContainer([lineRow(21, '750', '30')]));
  assert.match(run.messages.at(-1), /^Not saved\./);
  assert.deepEqual(run.refreshed, []);
});

// ---------------------------------------------------------------------------
// Order page editing (Michael, 2026-12-15): add a product, cancel a line with a reason,
// only the unshipped part of a partly shipped order changes, Arturo views only.
// ---------------------------------------------------------------------------
function renderContext(extra = {}) {
  const noop = () => '';
  const context = vm.createContext({
    state: { orderDetailEditMode: true, orderReadyWrites: new Set(), orderGrants: extra.grants ?? { update_order_line: true } },
    SOList: { closeExplanation: noop, number: v => String(v), paragraph: String, stamp: v => 'at ' + v,
      statusWord: order => order.order_status?.en || 'Status not loaded', workLeft: order => order.state === 'open' && order.order_status?.code !== 'shipped', isReady: order => String(order.order_status?.code || '').startsWith('ready'), shippedFact: () => '',
      explanation: () => ({ attrs: '', content: '' }), trigger: (id, label) => label, healthContent: noop, bindExplanations: noop },
    canEditOrderHeader: () => true, canEditOrderLines: () => true, canChangeOrder: () => extra.canChange ?? true,
    canAddOrderLines: () => true, orderGrant: action => extra.grant ? extra.grant(action) : true,
    roundCents: v => Math.round((v + Number.EPSILON) * 100) / 100,
    orderDetailFlag: () => ({ ready: false, metadataKnown: true }),
    orderDetailShipDate: noop, escHtml: String, escAttr: String,
    PalletCalculations: { calculateLinePallets: () => ({ calculatedPallets: null }) },
    renderOrderEditActions: noop, renderShippedCorrection: noop, renderAllocationSection: noop, renderShippingPreviewSection: noop,
    bindOrderInventoryToggles: noop, bindOrderDetailEditControls: noop, bindOrderDetailActions: noop, bindAllocationControls: noop,
  });
  vm.runInContext(RENDER.map(name => functionSource(name)).join('\n'), context);
  return context;
}
const rowHtml = (html, id) => html.match(new RegExp(`<tr[^>]*data-line-id="${id}"[^>]*>([\\s\\S]*?)</tr>`))[0];

test('amounts follow the live pricing rule (PR 263): pounds per pound, cases per case, services per unit', () => {
  const context = renderContext();
  const amount = (line, pounds, price) => context.orderLineAmount(line, pounds, price);
  assert.equal(amount({ unit: 'lb', case_size_lb: 25 }, 100, 2.5), 250);
  assert.equal(amount({ unit: 'cases', case_size_lb: 25 }, 50, 30), 60);
  assert.equal(amount({ case_size_lb: 25 }, 50, 30), 60, 'older line without a unit, product has a case weight');
  assert.equal(amount({ case_size_lb: null }, 40, 1.255), 50.2);
  assert.equal(amount({ unit: 'each', is_service: true, quantity: 3 }, 0, 12.5), 37.5);
  assert.equal(amount({ unit: 'lb' }, 1, 0.005), 0.01, 'half a cent rounds up');
  assert.equal(amount({ unit: 'lb' }, 10, ''), null, 'no price, no amount');
  // Boundaries: the same cents FL saves (Codex review of PR 290).
  assert.equal(amount({ unit: 'lb' }, 1, '10.075'), 10.08, 'Decimal half-up, not binary rounding');
  assert.equal(amount({ unit: 'lb' }, 1, 10.075), 10.08);
  assert.equal(amount({ unit: 'lb' }, '3', '1.005'), 3.02);
  assert.equal(amount({ unit: 'lb' }, 0.5, '0.01'), 0.01);
  assert.equal(amount({ unit: 'cases', case_size_lb: 25 }, 75, '33.3333'), 100);
  assert.equal(amount({ case_size_lb: 25 }, 62.5, 30), 60, 'older line: Python rounds 2.5 cases to 2');
  assert.equal(amount({ case_size_lb: 25 }, 87.5, 30), 120, 'older line: 3.5 cases to 4');
  assert.equal(amount({ case_size_lb: null }, 1, 0.125), 0.12, 'older line: round(0.125, 2) in Python');
  assert.equal(amount({ unit: 'lb' }, 1, -1), null, 'a negative price is never priced');
  // Codex re-check of PR 290: the server's other branches and inputs.
  assert.equal(amount({ case_size_lb: 25 }, 10, 30), 300, 'older line rounding to no case: pounds × price');
  assert.equal(amount({ case_size_lb: null }, 1, '2.675'), 2.67, 'Python round(2.675, 2)');
  assert.equal(amount({ case_size_lb: null }, 1, 0.375), 0.38, 'exact half: even neighbour');
  assert.equal(amount({ case_size_lb: null }, 1, 0.125), 0.12);
  assert.equal(amount({ unit: 'lb' }, 0.49999999999, '0.01'), 0, 'no truncation before rounding');
  assert.equal(amount({ unit: 'lb' }, 1e21, '1'), 1e21, 'exponent form');
  assert.equal(amount({ unit: 'lb' }, 'abc', '1'), null, 'not a number: no amount, no exception');
  assert.equal(context.halfUpCents('1e-7', '1'), 0);
  assert.equal(context.halfUpCents('', '1'), null);
  // Codex re-check 290-c: case counts are divided in decimal, as the server divides.
  assert.equal(amount({ unit: 'cases', case_size_lb: 2.2 }, 6.6, '1.005'), 3.02);
  assert.equal(amount({ unit: 'cases', case_size_lb: 1.1 }, 262.9, '0.005'), 1.2);
  assert.equal(amount({ unit: 'cases', case_size_lb: 3 }, 10, '3'), 10, '28 significant digits, then half-up');
  assert.equal(amount({ unit: 'cases', case_size_lb: 7 }, 100, '0.3333'), 4.76);
  assert.equal(amount({ unit: 'cases', case_size_lb: 0 }, 10, '1'), null);
  // Codex re-check 290-d: the product is rounded to 28 significant digits first, as Python does.
  assert.equal(amount({ unit: 'bags', case_size_lb: 3 }, 1, '30.015'), 10.01);
  assert.equal(amount({ unit: 'cases', case_size_lb: 3 }, 1, '30.015'), 10.01);
  // The order total counts every line that is not cancelled, at the amount FL saved.
  assert.equal(context.orderTotal([{ amount: 60 }, { line_value: 37.5 }, { amount: 99, line_status: 'cancelled' }, { amount: null }]), 97.5);
  assert.equal(context.orderTotal([{ amount: 5, line_status: 'cancelled' }]), null);
});

test('a cancelled line stays on the order, crossed out, with who, when and why; it counts in no total', () => {
  const context = renderContext();
  const container = { innerHTML: '' };
  context.renderOrderDetail({ order_id: 1, state: 'open', lines: [
    { line_id: 11, product: 'Granola', quantity_lb: 50, case_size_lb: 25, unit: 'cases', case_price: 30, amount: 60, line_status: 'pending' },
    { line_id: 12, product: 'Pallet', unit: 'each', quantity: 3, is_service: true, case_price: 12.5, amount: 37.5, line_status: 'cancelled',
      cancelled: { by: 'Luz', at: '2026-12-15T10:00:00Z', reason: 'Customer brings own pallets', receipt_number: 'ORD-261215-004' } },
    { line_id: 13, product: 'Oats', quantity_lb: 20, unit: 'lb', case_price: 2, amount: 40, line_status: 'cancelled', cancelled: null },
  ] }, container, false);
  const html = container.innerHTML;
  assert.match(html, /Order total 60</); // the two cancelled lines count nothing
  assert.match(rowHtml(html, 12), /class="[^"]*so-line-cancelled/);
  assert.match(rowHtml(html, 12), /Cancelled by Luz · at 2026-12-15T10:00:00Z · Reason: Customer brings own pallets/);
  assert.match(rowHtml(html, 13), /No reason was recorded/);
  assert.doesNotMatch(rowHtml(html, 11), /so-line-cancelled/);
});

test('edit mode: Cancel line only on lines with nothing shipped; a partly shipped line keeps its price and cannot go below what shipped', () => {
  const context = renderContext();
  const container = { innerHTML: '' };
  context.renderOrderDetail({ order_id: 1, state: 'open', status: 'partial_ship', lines: [
    { line_id: 21, product: 'Granola', quantity_lb: 100, shipped_effective_lb: 0, case_size_lb: 25, unit: 'cases', case_price: 30, amount: 120, line_status: 'pending' },
    { line_id: 22, product: 'Coconut', quantity_lb: 100, shipped_effective_lb: 40, unit: 'lb', case_price: 2, amount: 200, line_status: 'partial' },
  ] }, container, true);
  const html = container.innerHTML;
  assert.match(rowHtml(html, 21), /order-line-cancel-btn/);
  assert.doesNotMatch(rowHtml(html, 22), /order-line-cancel-btn/);
  assert.match(rowHtml(html, 22), /order-line-price-input[^>]*disabled/);
  assert.match(rowHtml(html, 22), /order-line-qty-input[^>]*min="40"/);
  assert.match(html, /order-line-cancel-row hidden" data-line-id="21"/);
  assert.match(html, /order-line-cancel-reason/);
  assert.match(html, /order-add-line-btn/);
  assert.match(html, /data-edit-total/);
});

test('without the cancel or add grant the page offers neither', () => {
  const context = renderContext({ grant: action => action === 'update_order_line' });
  const container = { innerHTML: '' };
  context.renderOrderDetail({ order_id: 1, state: 'open', lines: [
    { line_id: 21, product: 'Granola', quantity_lb: 100, unit: 'lb', case_price: 3, amount: 300, line_status: 'pending' }] }, container, true);
  assert.doesNotMatch(container.innerHTML, /order-line-cancel-btn|order-add-line-btn/);
});

test('view only for Arturo (and when FL cannot say who is signed in): no Edit order button', () => {
  const editable = { state: 'open', fulfillment: 'unshipped', status: 'confirmed', lines: [{ line_status: 'pending' }] };
  const context = vm.createContext({ state: { orderGrants: { update_order_line: false }, orderGrantsPerson: 'Arturo' }, escHtml: String });
  vm.runInContext(['orderGrant', 'canEditOrderHeader', 'canEditOrderLines', 'canChangeOrder', 'canAddOrderLines', 'renderOrderEditActions']
    .map(name => functionSource(name)).join('\n'), context);
  let html = context.renderOrderEditActions(editable, false);
  assert.match(html, /View only for Arturo: Luz, Miriam or Michael can change this order\./);
  assert.doesNotMatch(html, /order-edit-toggle-btn/);
  assert.equal(context.canChangeOrder(editable), false);
  context.state.orderGrants = null;
  assert.match(context.renderOrderEditActions(editable, false), /could not confirm who is signed in/);
  context.state.orderGrants = { update_order_line: true };
  assert.match(context.renderOrderEditActions(editable, false), /order-edit-toggle-btn/);
  assert.equal(context.renderOrderEditActions({ ...editable, state: 'closed' }, false), '', 'a closed order offers nothing');
});

const cancelRow = (id, reason) => ({ id, reason });
function cancelContainer(rows, cancels = [], newLines = []) {
  const byId = Object.fromEntries(cancels.map(c => [String(c.id), { querySelector: () => ({ value: c.reason }) }]));
  return {
    querySelectorAll: selector => selector === '.order-new-line' ? newLines
      : selector.includes('data-cancelling') ? rows.filter(row => row.dataset.cancelling === '1') : rows,
    querySelector: selector => { const m = selector.match(/order-line-cancel-row\[data-line-id="(\d+)"\]/); return m ? byId[m[1]] || null : null; },
  };
}
const newLine = (product, quantity, unit, price) => ({ _flProduct: product,
  querySelector: s => ({ '.order-new-qty': { value: quantity }, '.order-new-unit': { value: unit }, '.order-new-price': { value: price } })[s] || null });

test('Save sends the cancel with its reason and the added products through tickets', async () => {
  const order = { order_id: 1, lines: [{ line_id: 21, product: 'Granola', quantity_lb: 100, case_price: 30 }, { line_id: 22, product: 'Pallet', quantity_lb: 0, case_price: 12 }] };
  const { context, requests, messages } = editContext(order, {});
  context.CSS = { escape: String };
  const cancelling = { ...lineRow(22, null, '12'), dataset: { lineId: '22', cancelling: '1' } };
  await context.saveOrderEdits(cancelContainer([lineRow(21, '100', '30'), cancelling], [cancelRow(22, ' Customer brings own pallets ')],
    [newLine({ id: 9, name: 'Coconut' }, '40', 'lb', '2.5')]));
  assert.deepEqual(requests.filter(r => r.url.endsWith('/prepare')).map(r => [r.url, r.body]), [
    ['/sales/orders/1/lines/22/cancel/prepare', { client_source: 'dashboard', reason: 'Customer brings own pallets' }],
    ['/sales/orders/1/lines/prepare', { client_source: 'dashboard', lines: [{ product_id: 9, quantity: 40, unit: 'lb', unit_price: 2.5 }] }],
  ], messages.join('; '));
});

test('nothing is sent when a cancel has no reason or an added line is incomplete', async () => {
  const order = { order_id: 1, lines: [{ line_id: 22, product: 'Pallet', quantity_lb: 0, case_price: 12 }] };
  let run = editContext(order, {}); run.context.CSS = { escape: String };
  const cancelling = { ...lineRow(22, null, '12'), dataset: { lineId: '22', cancelling: '1' } };
  await run.context.saveOrderEdits(cancelContainer([cancelling], [cancelRow(22, '   ')]));
  assert.equal(run.requests.length, 0);
  assert.match(run.messages.join(' '), /Type why Pallet is cancelled, or press Keep line\./);
  run = editContext(order, {}); run.context.CSS = { escape: String };
  await run.context.saveOrderEdits(cancelContainer([], [], [newLine(null, '5', 'lb', '')]));
  assert.equal(run.requests.length, 0);
  assert.match(run.messages.join(' '), /Choose the product/);
  run = editContext(order, {}); run.context.CSS = { escape: String };
  await run.context.saveOrderEdits(cancelContainer([], [], [newLine({ id: 9, name: 'Coconut' }, '0', 'lb', '')]));
  assert.equal(run.requests.length, 0);
  assert.match(run.messages.join(' '), /greater than zero for Coconut/);
});

test('server refusals are shown in FL\'s own words (English / Spanish)', () => {
  const context = vm.createContext({ apiErrorDetail: e => e.detail });
  vm.runInContext(functionSource('parseApiErrorMessage'), context);
  assert.equal(context.parseApiErrorMessage({ status: 403, detail: { error_code: 'PERSON_NOT_ALLOWED', message: 'Arturo can view orders but not change them.', message_es: 'Arturo puede ver los pedidos.' } }),
    'Arturo can view orders but not change them. / Arturo puede ver los pedidos.');
  assert.match(context.parseApiErrorMessage({ status: 409, detail: { error_code: 'ORDER_NOT_OPEN', message: 'x' } }), /no longer open/);
});

test('a save stops when another name is chosen while saving; nothing more is recorded under the new name', async () => {
  const order = { order_id: 1, lines: [{ line_id: 21, product: 'Granola', quantity_lb: 100, case_price: 30 }, { line_id: 22, product: 'Oats', quantity_lb: 50, case_price: 20 }] };
  let commits = 0;
  const { context, requests, messages } = editContext(order, { respond: (url, n) => {
    if (url.endsWith('/commit')) { commits += 1; if (commits === 1) context.state.orderPersonEpoch = 1; return { receipt_number: 'ORD-261215-00' + commits, success: true }; }
    return { ticket: 'T' + n, payload_hash: 'H' + n, can_commit: true, warnings: [], blockers: [] };
  } });
  const rerendered = [];
  context.currentOrderGrants = async () => null;
  context.renderOrderDetail = (...args) => rerendered.push(args);
  context.document = { getElementById: () => ({ querySelector: () => ({ textContent: 'x', classList: { contains: () => false } }) }) };
  await context.saveOrderEdits(editContainer([lineRow(21, '125', '30'), lineRow(22, '75', '20')]));
  assert.deepEqual(requests.map(r => r.url), ['/sales/orders/1/lines/21/update/prepare', '/tickets/T1/commit'],
    'the second change is never prepared or committed');
  assert.match(messages.join('; '), /Saved 1 of 2 changes\. The next one was not saved: Another name was chosen at the top while saving/);
  assert.equal(rerendered.length, 1, 'the page shows what the new person may do');
  assert.equal(context.state.orderEditSaving, false);
});

test('a name change before a commit is sent reports not saved; after a commit went out, unknown', async () => {
  const order = { order_id: 1, lines: [{ line_id: 21, product: 'Granola', quantity_lb: 100, case_price: 30 }] };
  let current = null;   // the harness of the run in progress (its state is what respond changes)
  const run = async respond => {
    const harness = editContext(order, { respond });
    current = harness;
    harness.context.currentOrderGrants = async () => null;
    harness.context.renderOrderDetail = () => {};
    harness.context.document = { getElementById: () => ({ querySelector: () => ({ textContent: '', classList: { contains: () => false } }) }) };
    await harness.context.saveOrderEdits(editContainer([lineRow(21, '125', '30')]));
    return harness;
  };
  // Changed while preparing: the commit is never sent.
  let h = await run((url, n) => { current.context.state.orderPersonEpoch = 1; return { ticket: 'T' + n, payload_hash: 'H' + n, can_commit: true, warnings: [], blockers: [] }; });
  assert.deepEqual(h.requests.map(r => r.url), ['/sales/orders/1/lines/21/update/prepare']);
  assert.match(h.messages.join('; '), /(^|; )Not saved\. Another name was chosen/);
  // The commit went out unanswered, then the name changed before the retry: unknown, no retry.
  h = await run((url, n) => {
    if (url.endsWith('/commit')) { current.context.state.orderPersonEpoch = 1; const e = new Error('no answer'); throw e; }
    return { ticket: 'T' + n, payload_hash: 'H' + n, can_commit: true, warnings: [], blockers: [] };
  });
  assert.equal(h.requests.filter(r => r.url.endsWith('/commit')).length, 1, 'no retry under another name');
  assert.match(h.messages.join('; '), /Another name was chosen at the top while the last change was being saved, so it may or may not be saved/);
  // The retry raced the name change and FL refused it as another person's ticket: unknown, never "not saved".
  let commits = 0;
  h = await run((url, n) => {
    if (url.endsWith('/commit')) {
      commits += 1;
      if (commits === 1) throw new Error('no answer');
      const e = new Error('refused'); e.status = 409; e.payload = { detail: { error_code: 'TICKET_WRONG_USER' } }; e.detail = e.payload.detail; throw e;
    }
    return { ticket: 'T' + n, payload_hash: 'H' + n, can_commit: true, warnings: [], blockers: [] };
  });
  assert.match(h.messages.join('; '), /may or may not be saved/);
  assert.doesNotMatch(h.messages.join('; '), /Not saved/);
  // The retry fails for another reason (the sign-in expired): still unknown, never "not saved".
  commits = 0;
  h = await run((url, n) => {
    if (url.endsWith('/commit')) {
      commits += 1;
      if (commits === 1) throw new Error('no answer');
      const e = new Error('expired'); e.status = 401; e.payload = { detail: { error_code: 'SESSION_EXPIRED' } }; e.detail = e.payload.detail; throw e;
    }
    return { ticket: 'T' + n, payload_hash: 'H' + n, can_commit: true, warnings: [], blockers: [] };
  });
  assert.match(h.messages.join('; '), /may or may not be saved/);
  assert.doesNotMatch(h.messages.join('; '), /Not saved/);
});

// Codex 290-e: FL keeps pounds and prices to 4 decimals and works the amount out from what it kept.
// 1.000049 lb at $1,000 would show $1,000.05 but save $1,000.00, so a finer value is refused, not sent.
test('pounds or a price finer than 4 decimal places are refused before anything is sent', async () => {
  const order = { order_id: 7, lines: [{ line_id: 21, quantity_lb: 1, case_price: 1000 }] };
  for (const [qty, price, message] of [['1.000049', '1000', /Pounds can have at most 4 decimal places/],
                                       ['1', '1.00496', /Price can have at most 4 decimal places/],
                                       ['1', '1e-5', /Price can have at most 4 decimal places/]]) {
    const run = editContext(order);
    await run.context.saveOrderEdits(editContainer([lineRow(21, qty, price)]));
    assert.equal(run.requests.length, 0, qty + ' ' + price);
    assert.match(run.messages.at(-1), message);
  }
  const ok = editContext(order);   // 4 places, trailing zeros, and 10e-5 (= 0.0001) are fine
  await ok.context.saveOrderEdits(editContainer([lineRow(21, '1.12340000', '10e-5')]));
  assert.deepEqual(ok.requests[0].body, { client_source: 'dashboard', quantity_lb: 1.1234, unit_price: 0.0001 });
  const added = editContext({ order_id: 7, lines: [] });
  const product = { id: 5, name: 'Coconut' };
  const newLine = (qty, unit, price) => ({ _flProduct: product, querySelector: sel => ({ '.order-new-qty': { value: qty },
    '.order-new-unit': { value: unit }, '.order-new-price': { value: price } })[sel] });
  await added.context.saveOrderEdits(editContainer([], {}, [newLine('2.00001', 'lb', '3')]));
  assert.equal(added.requests.length, 0); assert.match(added.messages.at(-1), /Pounds can have at most 4 decimal places for Coconut/);
  await added.context.saveOrderEdits(editContainer([], {}, [newLine('2', 'cases', '3.12345')]));
  assert.equal(added.requests.length, 0); assert.match(added.messages.at(-1), /Price can have at most 4 decimal places for Coconut/);
});

// Codex 290-f: a price-only edit is priced on the quantity FL kept, not pounds ÷ case weight.
test('price-only edit uses the kept quantity; zero written as 0e-6 is not refused', () => {
  const context = renderContext();
  const bag = { unit: 'bags', case_size_lb: 0.5, quantity: 1.0001, quantity_lb: 0.5001 };
  assert.equal(context.orderLineAmount(bag, 0.5001, 100), 100.01, 'Python keeps 1.0001 bags and saves $100.01');
  assert.equal(context.orderLineAmount(bag, 1, 100), 200, 'a changed quantity is priced from the new pounds');
  // Codex 290-g: a stored 0.3333… bags (28 digits) travels as exact text; $30.015 saves $10.01.
  const third = { unit: 'bags', case_size_lb: 3, quantity: 0.3333333333333333, quantity_exact: '0.3333333333333333333333333333', quantity_lb: 1 };
  assert.equal(context.orderLineAmount(third, 1, '30.015'), 10.01);
  const pound = { unit: 'lb', quantity: 2.5, quantity_lb: 2.5 };
  assert.equal(context.orderLineAmount(pound, 2.5, 3), 7.5);
  const edit = editContext({ order_id: 7, lines: [{ line_id: 21, quantity_lb: 1, case_price: 1 }] });
  assert.equal(edit.context.beyondFourPlaces('0e-6'), false);
  assert.equal(edit.context.beyondFourPlaces('0.000000'), false);
  assert.equal(edit.context.beyondFourPlaces('0.00001'), true);
});

// Card A53 (Michael, 2026-12-16).
test('Close, Cancel and Reopen are offered only to a person FL lets use them', () => {
  const open = { order_id: 1, state: 'open', fulfillment: 'unshipped', lines: [] };
  const actions = html => [...html.matchAll(/data-action="(\w+)"/g)].map(m => m[1]);
  const shown = (order, grants) => {
    const context = renderContext({ grant: action => grants.includes(action) });
    const container = { innerHTML: '' };
    context.renderOrderDetail(order, container, false);
    vm.runInContext(functionSource('renderOrderLinesContent'), context);
    context.state.ordersData = [order];
    return [actions(container.innerHTML), actions(context.renderOrderLinesContent(order))];
  };
  assert.deepEqual(shown(open, ['create_order', 'mark_order_ready', 'ship_order']), [[], []], 'Arturo');
  const luz = ['close', 'cancel', 'cancel_duplicate'];
  assert.deepEqual(shown(open, ['cancel_order', 'close_order']), [luz, luz], 'Luz and Miriam');
  assert.deepEqual(shown({ ...open, state: 'closed' }, ['cancel_order', 'close_order']), [[], []]);
  assert.deepEqual(shown({ ...open, state: 'closed' }, ['cancel_order', 'close_order', 'reopen_order']), [['reopen'], ['reopen']], 'Michael');
});

test('lowering a line to exactly what shipped is the only change that asks why', () => {
  const context = renderContext();
  const line = { line_id: 5, unit: 'lb', quantity_lb: 100, shipped_effective_lb: 40 }, row = { dataset: {} };
  const drops = (pounds, l = line, r = row) => context.dropsOrderLineRest(r, l, pounds);
  assert.equal(drops(40), true);
  for (const other of [39, 40.0001, 41, 100, 120, NaN]) assert.equal(drops(other), false, String(other));
  assert.equal(drops(40, { ...line, quantity_lb: 40 }), false, 'nothing left to drop');
  assert.equal(drops(0.0001, { ...line, shipped_effective_lb: 0 }), false, 'nothing shipped');
  assert.equal(drops(60, line, { dataset: { shippedLb: '60' } }), true, 'what FL said has shipped meanwhile');
});

test('the dropped rest is shown on the line with who, when and why', () => {
  const context = renderContext();
  const container = { innerHTML: '' };
  context.renderOrderDetail({ order_id: 1, state: 'open', lines: [{ line_id: 31, product: 'Granola', quantity_lb: 50, shipped_effective_lb: 50, unit: 'lb', case_price: 2, amount: 100, line_status: 'partial',
    dropped_rest: { by: 'Luz', at: '2026-12-16T20:00:00Z', reason: 'Customer took two cases', dropped_lb: 25, receipt_number: 'ORD-261216-009' } }] }, container, false);
  assert.match(rowHtml(container.innerHTML, 31), /Rest not shipped: 25 lb dropped by Luz · at 2026-12-16T20:00:00Z · Reason: Customer took two cases/);
});

// The order page's Pallets button (card B28) shows only when FL says pallet entry is on (`pallet_entry`, migration 125).
test('order page: the Pallets button is absent when FL does not say or says off, and there for an open order when on', () => {
  const page = over => { const container = { innerHTML: '' };
    renderContext().renderOrderDetail({ order_id: 412, state: 'open', lines: [{ line_id: 11, product: 'Granola', quantity_lb: 50, case_size_lb: 25, unit: 'cases', line_status: 'pending' }], ...over }, container, false);
    return container.innerHTML; };
  const link = '<a data-fl-write-ui class="btn-secondary so-pallets-link" href="pallets.html?order=412" title="What is on each pallet (product, label date, count), compared with this order.">Pallets</a>';
  for (const over of [{}, { pallet_entry: false }, { pallet_entry: null }, { pallet_entry: 'true' }, { pallet_entry: 1 }]) {
    const html = page(over);
    assert.doesNotMatch(html, /pallets\.html|so-pallets-link/, JSON.stringify(over));
    assert.match(html, /so-packing-slip-btn/);                                // the rest of the buttons are there
  }
  assert.ok(page({ pallet_entry: true }).includes(link));
  for (const state of ['closed', 'cancelled']) assert.doesNotMatch(page({ pallet_entry: true, state }), /so-pallets-link/);
  // Markers absent (the live system on 2026-12-18): nothing of the lane's buttons shows on the order page.
  const off = page({ pallet_entry: false, ready_from_pallets: false, ready_short_approval: false, bill_of_lading_available: false, ship_from_pallets: false });
  assert.doesNotMatch(off, /pallets\.html|so-bill-btn|so-bill-form|Ship as it is|so-ready-pallets-link/);
  const dashboard = fs.readFileSync(path.join(__dirname, '../dashboard/dashboard.js'), 'utf8');
  assert.match(dashboard, /if \(data\.state === 'open' && data\.pallet_entry === true\) html \+= `<a data-fl-write-ui class="btn-secondary so-pallets-link"/);
  assert.match(fs.readFileSync(path.join(__dirname, '../dashboard/index.html'), 'utf8'), /"dashboard\.js\?v=127"/);
});
