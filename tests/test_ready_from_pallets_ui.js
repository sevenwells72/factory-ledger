// B11: Ready comes from the pallets (migration 130). The orders list and the order page show the state and a
// Pallets link instead of a box to tick; only a tick made by hand before the rule keeps its box, to untick.
const test = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const vm = require('node:vm');
const read = name => fs.readFileSync(path.join(__dirname, '../dashboard', name), 'utf8');
function list() {
  const ctx = vm.createContext({ document: { addEventListener() {} }, window: { addEventListener() {} }, FLDesign: { date: v => v },
    PalletCalculations: { calculateOrderPallets: () => ({ calculatedPallets: null }), calculateLinePallets: () => ({ calculatedPallets: null }) } });
  vm.runInContext(read('so-list.js'), ctx);
  return ctx.window.SOList;
}
const order = over => ({ order_id: 412, order_number: 'SO-261216-004', customer: 'Sun & Stone', customer_po: '4471', requested_ship_date: '2026-12-18',
  state: 'open', fulfillment: 'unshipped', health: {}, pallet_lines: [], remaining_effective_lb: 50, ready: false, ready_source: null, ...over });
// Card B27: the one status as FL sends it; the page prints its words.
const STATUS = { ready: { code: 'ready', en: 'Ready', es: 'Listo' }, ready_short: { code: 'ready_short', en: 'Ready short', es: 'Listo, incompleto' } };
const cell = html => html.slice(html.indexOf('order-ready-cell'), html.indexOf('order-identity-cell'));

test('while the rule is off the list keeps the box to tick', () => {
  const html = cell(list().row(order()));
  assert.match(html, /class="order-ready-checkbox" type="checkbox" data-order-id="412"/);
  assert.doesNotMatch(html, /so-ready-by-pallets|pallets\.html/);
  assert.match(cell(list().row(order({ ready: true, ready_by: 'Arturo' }))), /checked/);
});

test('with the rule on, an order that is not Ready shows "Not ready" and a Pallets link, and no box', () => {
  const html = cell(list().row(order({ ready_from_pallets: true })));
  assert.doesNotMatch(html, /type="checkbox"/);
  assert.match(html, /so-ready-state[^>]*>Not ready<\/button>/);
  assert.match(html, /<a class="so-ready-pallets-link" href="pallets\.html\?order=412">Pallets<\/a>/);
  assert.match(html, /Open Pallets and enter what is on each pallet/);
});

test('Ready from the pallets, and Ready going out short, are words with who and when', () => {
  const { row } = list();
  const match = cell(row(order({ order_status: STATUS.ready, ready_from_pallets: true, ready: true, ready_source: 'pallets', ready_by: 'Arturo', ready_at: '2026-12-17T20:00:00Z' })));
  assert.match(match, /data-ready-source="pallets"/); assert.match(match, />Ready<\/button>/);
  assert.match(match, /The pallets match the order · Arturo/); assert.doesNotMatch(match, /type="checkbox"/);
  const short = cell(row(order({ order_status: STATUS.ready_short, ready_from_pallets: true, ready: true, ready_source: 'pallets_short', ready_by: 'Arturo' })));
  assert.match(short, /data-ready-source="pallets_short"/); assert.match(short, />Ready short<\/button>/);
  assert.match(short, /Going out short, confirmed by Arturo on the Pallets page\./);
  // The time shown is when the order became Ready, said as such, not passed off as the confirmation time.
  assert.match(cell(row(order({ ready_from_pallets: true, ready: true, ready_source: 'pallets_short', ready_by: 'Arturo', ready_at: '2026-12-17T20:00:00Z' }))), /Ready since /); assert.match(short, /pallets\.html\?order=412/);
});

test('a tick made by hand before the rule keeps its box, ticked, so it can be taken off', () => {
  const html = cell(list().row(order({ ready_from_pallets: true, ready: true, ready_source: null, ready_by: 'Arturo' })));
  assert.match(html, /class="order-ready-checkbox" type="checkbox" data-order-id="412"[^>]*checked/);
  assert.match(html, /Ticked by hand by Arturo, before Ready came from the pallets/);
  assert.match(html, /It cannot be ticked again by hand/);
  assert.doesNotMatch(html, /so-ready-by-pallets/);
});

test('a closed order shows nothing in the Ready cell, rule on or off', () => {
  for (const on of [true, false]) assert.doesNotMatch(cell(list().row(order({ state: 'closed', ready_from_pallets: on, ready: true }))), /checkbox|pallets\.html|so-ready-state/);
});

test('the list takes the switch from FL and the order page draws from the order answer', () => {
  const dashboard = read('dashboard.js');
  assert.match(dashboard, /state\.readyFromPallets = Boolean\(data\.ready_from_pallets\)/);
  assert.match(dashboard, /ready_from_pallets: state\.readyFromPallets/);
  assert.match(dashboard, /const readyByPallets = Boolean\(data\.ready_from_pallets\)/);
  // Who, when, the note and the source come from the order answer alone, never joined with a cached list.
  assert.match(dashboard, /const flag = Object\.prototype\.hasOwnProperty\.call\(data, 'ready_note'\)\s+\? \{ ready: Boolean\(data\.ready\), ready_at: data\.ready_at, ready_by: data\.ready_by, note: data\.ready_note, metadataKnown: true \}\s+: orderDetailFlag\(data\);/);
  assert.match(dashboard, /const readyOldTick = readyByPallets && flag\.ready && !data\.ready_source/);
  // No box on the order page unless the rule is off or the tick is an old one; the Pallets link stands in for it.
  assert.match(dashboard, /readyByPallets && !readyOldTick \? '' : `<label class="so-ready-target"><input type="checkbox" class="order-ready-checkbox so-detail-ready-checkbox"/);
  assert.match(dashboard, /readyByPallets && !readyOldTick && data\.state === 'open' \? `<a class="so-ready-pallets-link" href="pallets\.html\?order=/);
  assert.match(dashboard, /SOList\.isReady\(data\) \? SOList\.statusWord\(data\) : 'Not ready'/);   // B27: the word is FL's status
  // Going out short names the person on the confirmation (ready_by holds the confirmer), with the Ready time apart.
  assert.match(dashboard, /'Going out short, confirmed by ' \+ flag\.ready_by \+ ' on the Pallets page\.'/);
});

test('the changed scripts and styles carry new version numbers', () => {
  const index = read('index.html');
  assert.match(index, /dashboard\.js\?v=120/); assert.match(index, /so-list\.js\?v=16/);
  assert.match(index, /so-list\.css\?v=13/); assert.match(index, /so-detail\.css\?v=11/);
  assert.match(read('runs.html'), /so-list\.js\?v=16/); assert.match(read('pallets.html'), /pallets\.js\?v=14/);
});
