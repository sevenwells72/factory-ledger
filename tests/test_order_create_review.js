const test = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const vm = require('node:vm');
const path = require('node:path');
const source = fs.readFileSync(path.join(__dirname, '../dashboard/dashboard.js'), 'utf8');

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
      explanation: () => ({ attrs: '', content: '' }), trigger: (id, label) => label,
      healthContent: noop, bindExplanations: noop },
    canEditOrderHeader: () => true, canEditOrderLines: () => true,
    orderDetailFlag: () => ({ ready: false, metadataKnown: true }),
    orderDetailShipDate: noop, escHtml: String, escAttr: String,
    PalletCalculations: { calculateLinePallets: () => ({ calculatedPallets: null }) },
    renderOrderEditActions: noop, renderAllocationSection: noop, renderShippingPreviewSection: noop,
    bindOrderInventoryToggles: noop, bindOrderDetailEditControls: noop,
    bindOrderDetailActions: noop, bindAllocationControls: noop,
  });
  vm.runInContext(['orderLineQuantities','orderLinePriceBasis','orderLineCaseSize','orderCasesText','renderOrderDetail'].map(name => functionSource(name)).join('\n'), context);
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
      explanation: () => ({ attrs: '', content: '' }), trigger: (id, label) => label,
      healthContent: noop, bindExplanations: noop },
    canEditOrderHeader: () => true, canEditOrderLines: () => true,
    orderDetailFlag: () => ({ ready: false, metadataKnown: true }),
    orderDetailShipDate: noop, escHtml: String, escAttr: String,
    PalletCalculations: { calculateLinePallets: () => ({ calculatedPallets: null }) },
    renderOrderEditActions: noop, renderAllocationSection: noop, renderShippingPreviewSection: noop,
    bindOrderInventoryToggles: noop, bindOrderDetailEditControls: noop,
    bindOrderDetailActions: noop, bindAllocationControls: noop,
  });
  vm.runInContext(['orderLineQuantities','orderLinePriceBasis','orderLineCaseSize','orderCasesText','renderOrderDetail'].map(name => functionSource(name)).join('\n'), context);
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
  for (const name of ['orderEditErrorMessage', 'collectOrderHeaderChanges', 'collectOrderLineChanges']) vm.runInContext(functionSource(name), context);
  return { context, requests, messages, refreshed };
}
function editContainer(rows, fields = {}) {
  return { querySelectorAll: () => rows, querySelector: selector => fields[selector] || null };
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
