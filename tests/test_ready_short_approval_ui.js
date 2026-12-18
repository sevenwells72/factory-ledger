// B65: "Ready, short" waits for the office's "Ship as it is" (migration 131). The Pallets page has the block and
// the button; the orders list, the order page and Office say "waiting for the office" or "ship as it is"; the
// packing slip button on the order page is switched off, with the reason, while the order waits.
const test = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const vm = require('node:vm');
const office = require('../dashboard/office-logic.js');
const read = name => fs.readFileSync(path.join(__dirname, '../dashboard', name), 'utf8');

// ---- Pallets page (the same small page harness as test_pallet_entry_ui.js) ----
function el(tag, text, parent) { const n = { tag, textContent: String(text ?? ''), children: [], dataset: {}, hidden: false, append(c) { n.children.push(c); }, replaceChildren() { n.children = []; }, querySelectorAll() { return walk(n).slice(1).filter(x => ['input', 'select', 'textarea', 'button'].includes(x.tag)); } }; if (parent) parent.children.push(n); return n; }
function walk(node, out = []) { out.push(node); node.children.forEach(c => walk(c, out)); return out; }
const tick = async () => { for (let i = 0; i < 4; i++) await new Promise(r => setImmediate(r)); };
const entry = { id: 5, pallet_number: 1, product_id: 11, product: 'Granola 25 LB', label_date: '2026-12-15', no_label_date: false, quantity: 3, unit: 'cases', entered_by: 'Arturo', entered_at: '2026-12-17T21:05:00Z' };
const page = over => ({ available: true, order: { id: 7, order_number: 'SO-261210-001', customer: 'Sun & Stone', customer_po: '4471', ship_date: '2026-12-18', state: 'open' }, can_write: false,
  products: [{ product_id: 11, name: 'Granola 25 LB', unit: 'cases', case_size_lb: 25, ordered: 4, on_pallets: 3, difference: -1 }, { product_id: 12, name: 'Coconut', unit: 'lb', ordered: 100, on_pallets: 60, difference: -40 },
    { product_id: 13, name: 'Oats 50 LB', unit: 'cases', case_size_lb: 50, ordered: 2, on_pallets: 2, difference: 0 }],
  pallets: [{ pallet_number: 1, lines: [entry] }], removed: [], status: 'short', version: 'v-seen', short_confirmed: { by: 'Arturo', at: '2026-12-17T21:10:00Z', note: null }, next_pallet_number: 2,
  ready_from_pallets: true, ready_source: 'pallets_short', ready_short_approval: true, short_waiting: true, short_approval: null, short_confirmation_id: 31, short_arturo_told: false, short_approver: false, can_approve_short: false, ...over });
async function run(first, post, lang = 'en') {
  const content = el('div'), notice = el('div'), sent = [], notes = [], good = []; let next = 0;
  const ui = { bind() {}, el, t: (en, es) => lang === 'es' ? es : en, lang, ready: Promise.resolve(true), formatNumber: n => String(n), failure(e) { notes.push(e.message); }, notice(m, kind) { (kind === 'good' ? good : notes).push(String(m)); },
    request: async (p, b) => { if (!b) return first; sent.push([p, JSON.parse(JSON.stringify(b))]); return post(sent.length); } };
  vm.runInNewContext(read('pallets.js'), { FLLedger: ui, URLSearchParams, document: { getElementById: id => id === 'content' ? content : notice },
    window: { location: { search: '?order=7' }, addEventListener() {}, crypto: { randomUUID: () => 'request-number-' + (++next) } }, Map, Set, Date, Promise, Number, String, Math });
  await tick();
  const find = key => walk(content).find(n => key in n.dataset);
  return { sent, notes, good, find, text: () => walk(content).map(n => n.textContent).join(' | ') };
}
const chosen = { by: 'Luz', at: '2026-12-17T21:30:00Z', note: 'Rest follows next week' };
// Card B27: the one status as FL sends it; the pages print its words and keep none of their own.
const STATUS = Object.fromEntries([['ready', 'Ready', 'Listo'], ['ready_short', 'Ready short', 'Listo, incompleto'],
  ['ready_short_waiting', 'Ready short: waiting for the office', 'Listo, incompleto: en espera de la oficina'],
  ['ready_short_approved', 'Ready short: ship as it is', 'Listo, incompleto: enviar como está']].map(([code, en, es]) => [code, { code, en, es }]));

test('Pallets page, Luz or Michael: what is missing, one button, and the choice is sent with the version the page showed', async () => {
  const waiting = page({ order_status: STATUS.ready_short_waiting, short_approver: true, can_approve_short: true });
  const p = await run(waiting, () => ({ replayed: false, ...waiting, order_status: STATUS.ready_short_approved, short_waiting: false, can_approve_short: false, short_approval: chosen, short_arturo_told: true }));
  assert.equal(p.find('office').dataset.office, 'waiting'); assert.equal(p.find('ready').textContent, 'Order status: Ready short: waiting for the office.'); assert.equal(p.find('orderStatus').dataset.orderStatus, 'ready_short_waiting');
  assert.match(p.text(), /This order is going out short\. Ship it as it is\?/);
  assert.match(p.text(), /Missing on the pallets: \|  \| Granola 25 LB: 1 case \| Coconut: 40 lb \| Nothing can be printed until you choose\./);
  assert.doesNotMatch(p.find('missing').children.map(n => n.textContent).join(' '), /Oats/);
  assert.equal(p.find('shipAsIs').textContent, 'Ship as it is');
  const note = p.find('asIsNote'); note.value = ' Rest follows next week '; note.oninput();
  await p.find('shipAsIs').onclick();
  assert.deepEqual(p.sent, [['/sales/orders/7/pallets/ship-as-is', { note: 'Rest follows next week', version: 'v-seen', confirmation_id: 31, client_request_id: 'request-number-1' }]]);
  assert.match(p.good[0], /Saved: ship as it is\. Arturo is told to print the papers\./);
  // After the choice: who and when, no button, and no "print" line for the office itself.
  assert.equal(p.find('office').dataset.office, 'approved'); assert.equal(p.find('shipAsIs'), undefined);
  assert.match(p.find('approved').textContent, /^Ship as it is: chosen by Luz, Dec 17, 4:30/); assert.match(p.text(), /Rest follows next week/);
  assert.equal(p.find('print'), undefined); assert.equal(p.find('ready').textContent, 'Order status: Ready short: ship as it is.');
  assert.equal(p.find('notTold'), undefined); assert.equal(p.notes.length, 0);
  // Without a note, none is sent.
  const q = await run(waiting, () => waiting); await q.find('shipAsIs').onclick(); assert.equal(q.sent[0][1].note, null);
  // The page says "Arturo is told" only when FL says his notice is on record; otherwise it says to tell him.
  const untold = await run(waiting, () => ({ ...waiting, short_waiting: false, can_approve_short: false, short_approval: chosen, short_arturo_told: false }));
  await untold.find('shipAsIs').onclick();
  assert.equal(untold.good.length, 0); assert.match(untold.notes[0], /^Saved: ship as it is\. FL could not send Arturo a notice\. Tell him to print the papers\.$/);
  assert.equal(untold.find('notTold').textContent, 'FL could not send Arturo a notice. Tell him to print the papers.');
  assert.match(read('pallets.js'), /confirmation_id:data\.short_confirmation_id/); assert.match(read('pallets.js'), /if\(r\.short_arturo_told\)/);
});

test('Pallets page, a lost answer is sent again with the same number; a refusal gets a new one', async () => {
  let status; const p = await run(page({ short_approver: true, can_approve_short: true }), () => { throw Object.assign(Error('x'), { status }); });
  await p.find('shipAsIs').onclick(); await p.find('shipAsIs').onclick();
  assert.equal(p.sent[0][1].client_request_id, p.sent[1][1].client_request_id);
  status = 409; await p.find('shipAsIs').onclick(); await p.find('shipAsIs').onclick();
  assert.equal(p.sent[1][1].client_request_id, p.sent[2][1].client_request_id); assert.notEqual(p.sent[2][1].client_request_id, p.sent[3][1].client_request_id);
});

test('Pallets page: a click answered as a replay for an order that has moved on gives no print words', async () => {
  const waiting = page({ order_status: STATUS.ready_short_waiting, short_approver: true, can_approve_short: true });
  // The first answer was lost; meanwhile the order changed and a new shortage was confirmed. The same click, sent
  // again, comes back as a replay with the order waiting and no current choice.
  const p = await run(waiting, () => ({ replayed: true, ...waiting, version: 'v-new', short_confirmation_id: 32, short_approval: null, short_arturo_told: false }));
  await p.find('shipAsIs').onclick();
  assert.equal(p.good.length, 0); assert.equal(p.notes.length, 1);
  assert.match(p.notes[0], /^Your earlier "Ship as it is" no longer applies: the pallets or the order changed since\. Nothing can be printed\. Look at what is missing now and choose again\.$/);
  assert.doesNotMatch(p.notes[0], /print the papers|Saved/);
  // The page shows the order as it is now: waiting, with the button, and nothing that says print.
  assert.equal(p.find('office').dataset.office, 'waiting'); assert.ok(p.find('shipAsIs')); assert.equal(p.find('approved'), undefined); assert.equal(p.find('print'), undefined);
  assert.match(read('pallets.js'), /Tu "Enviar como está" anterior ya no aplica/);
  // The next click names what the page shows now.
  await p.find('shipAsIs').onclick();
  assert.equal(p.sent[1][1].version, 'v-new'); assert.equal(p.sent[1][1].confirmation_id, 32);
});

test('Pallets page, Arturo: waiting for the office, then told to print; never a button', async () => {
  const waiting = await run(page({ can_write: true }), () => {});
  assert.equal(waiting.find('waiting').textContent, 'Waiting for the office. Nothing can be printed yet.');
  assert.equal(waiting.find('shipAsIs'), undefined); assert.equal(waiting.find('asIsNote'), undefined);
  const done = await run(page({ can_write: true, short_waiting: false, short_approval: chosen }), () => {});
  assert.match(done.find('approved').textContent, /^Ship as it is: chosen by Luz, Dec 17, 4:30/);
  assert.equal(done.find('print').textContent, 'The office chose ship as it is. Print the papers.'); assert.equal(done.find('shipAsIs'), undefined);
  // Spanish through the page's helper.
  const es = await run(page({ can_write: true }), () => {}, 'es');
  assert.equal(es.find('waiting').textContent, 'En espera de la oficina. Todavía no se puede imprimir nada.');
  const luz = await run(page({ short_approver: true, can_approve_short: true }), () => {}, 'es');
  assert.equal(luz.find('shipAsIs').textContent, 'Enviar como está'); assert.match(luz.text(), /Falta en las tarimas: \|  \| Granola 25 LB: 1 caja \| Coconut: 40 lb/);
  assert.match((await run(page({ can_write: true, short_waiting: false, short_approval: chosen }), () => {}, 'es')).find('print').textContent, /La oficina eligió enviar como está\. Imprime los papeles\./);
});

test('Pallets page: corrected at the door, no office step, for everyone and in both languages', async () => {
  // Owner, 2026-12-18: the papers were printed, a pallet came off, Arturo confirmed. FL says `short_at_door`.
  const door = { order_status: STATUS.ready_short, short_waiting: false, short_at_door: true, can_approve_short: false };
  for (const who of [{ can_write: true }, { short_approver: true }]) {
    const p = await run(page({ ...door, ...who }), () => {});
    assert.equal(p.find('atDoor').textContent, 'Going out short, corrected at the door. No office step is needed.');
    assert.equal(p.find('office').dataset.office, 'door');
    assert.equal(p.find('shipAsIs'), undefined); assert.equal(p.find('asIsNote'), undefined); assert.equal(p.find('waiting'), undefined);
    assert.equal(p.find('ready').textContent, 'Order status: Ready short.');     // FL's status word: never "waiting for the office" or "ship as it is"
    assert.doesNotMatch(p.text(), /waiting for the office|Nothing can be printed/i);
  }
  const es = await run(page({ ...door, short_approver: true }), () => {}, 'es');
  assert.equal(es.find('atDoor').textContent, 'Sale incompleto, corregido en la puerta. No hace falta ningún paso de la oficina.');
  assert.equal(es.find('shipAsIs'), undefined);
  assert.equal(es.find('ready').textContent, 'Estado del pedido: Listo, incompleto.');   // the status line in Spanish too
  // An office choice made earlier for this very confirmation still reads as chosen.
  const chosenBefore = await run(page({ ...door, short_at_door: false, short_approval: chosen }), () => {});
  assert.equal(chosenBefore.find('atDoor'), undefined); assert.ok(chosenBefore.find('approved'));
  assert.match(read('pallets.html'), /pallets\.js\?v=14/);
});

test('Pallets page: no block while the rule is off, or when the order is not Ready short', async () => {
  const off = await run(page({ order_status: STATUS.ready_short, ready_short_approval: false, short_waiting: false }), () => {});
  assert.equal(off.find('office'), undefined); assert.equal(off.find('ready').textContent, 'Order status: Ready short.');
  const before130 = await run({ ...page(), ready_short_approval: undefined, short_waiting: undefined, short_approval: undefined, short_approver: undefined, can_approve_short: undefined }, () => {});
  assert.equal(before130.find('office'), undefined);
  const match = await run(page({ order_status: STATUS.ready, status: 'matches', ready_source: 'pallets', short_confirmed: null, short_waiting: false, short_approver: true }), () => {});
  assert.equal(match.find('office'), undefined); assert.equal(match.find('ready').textContent, 'Order status: Ready.');
  // Short and confirmed under an old hand tick (no ready_source): nothing to decide.
  assert.equal((await run(page({ ready_source: null, short_waiting: false, short_approver: true }), () => {})).find('office'), undefined);
  assert.doesNotMatch(read('pallets.js'), /innerHTML/); assert.match(read('pallets.html'), /pallets\.js\?v=14/);
});

// ---- Orders list ----
function list() {
  const ctx = vm.createContext({ document: { addEventListener() {} }, window: { addEventListener() {} }, FLDesign: { date: v => v },
    PalletCalculations: { calculateOrderPallets: () => ({ calculatedPallets: null }), calculateLinePallets: () => ({ calculatedPallets: null }) } });
  vm.runInContext(read('so-list.js'), ctx);
  return ctx.window.SOList;
}
const order = over => ({ order_id: 412, order_number: 'SO-261216-004', customer: 'Sun & Stone', customer_po: '4471', requested_ship_date: '2026-12-18',
  state: 'open', fulfillment: 'unshipped', health: {}, pallet_lines: [], remaining_effective_lb: 50, ready_from_pallets: true, ready: true, ready_source: 'pallets_short', ready_by: 'Arturo', ...over });
const cell = html => html.slice(html.indexOf('order-ready-cell'), html.indexOf('order-identity-cell'));

test('orders list: "waiting for the office" and "ship as it is" are different words', () => {
  const { row } = list();
  const waiting = cell(row(order({ order_status: STATUS.ready_short_waiting, short_waiting: true, short_approval: null })));
  assert.match(waiting, /so-ready-state[^>]*>Ready short: waiting for the office<\/button>/);
  assert.match(waiting, /aria-label="Ready to ship: SO-261216-004, Ready short: waiting for the office"/);
  assert.match(waiting, /Waiting for the office: nothing can be printed until Luz or Michael chooses &quot;Ship as it is&quot; on the Pallets page\./);
  assert.match(waiting, /Going out short, confirmed by Arturo on the Pallets page\./); assert.match(waiting, /pallets\.html\?order=412/);
  const done = cell(row(order({ order_status: STATUS.ready_short_approved, short_waiting: false, short_approval: { by: 'Luz', at: '2026-12-17T21:30:00Z' } })));
  assert.match(done, /so-ready-state[^>]*>Ready short: ship as it is<\/button>/);
  assert.match(done, /Ship as it is: chosen by Luz, [^<]+\. The papers can be printed\./); assert.doesNotMatch(done, /Waiting for the office/);
  // The rule off (no fields in the answer): the words of before.
  const before = cell(row(order({ order_status: STATUS.ready_short })));
  assert.match(before, />Ready short<\/button>/); assert.doesNotMatch(before, /Waiting for the office|Ship as it is/);
  // Ready because the pallets match is untouched.
  assert.match(cell(row(order({ order_status: STATUS.ready, ready_source: 'pallets', short_waiting: false, short_approval: null }))), />Ready<\/button>/);
});

// ---- Office ----
test('Office: the Ready words say waiting for the office, or ship as it is and by whom', () => {
  const base = { order_id: 7, state: 'open', floor_ready: true, ready_from_pallets: true, ready_source: 'pallets_short' };
  const waiting = office.readyView({ ...base, order_status: STATUS.ready_short_waiting, short_waiting: true, short_approval: null });
  assert.equal(waiting.showBox, false); assert.equal(waiting.link, 'pallets.html?order=7');
  assert.match(waiting.words[0], /^Ready short: waiting for the office\. Nothing can be printed until Luz or Michael chooses "Ship as it is" on the Pallets page\.$/);
  assert.match(waiting.words[1], /^Listo, incompleto: en espera de la oficina\. .*"Enviar como está" en la página de Tarimas\.$/);
  const done = office.readyView({ ...base, order_status: STATUS.ready_short_approved, short_waiting: false, short_approval: { by: 'Luz', at: '2026-12-17T21:30:00Z' } });
  assert.equal(done.words[0], 'Ready short: ship as it is (chosen by Luz). The papers can be printed.');
  assert.equal(done.words[1], 'Listo, incompleto: enviar como está (elegido por Luz). Los papeles se pueden imprimir.');
  // The rule off: the words of before.
  assert.deepEqual(office.readyView({ ...base, order_status: STATUS.ready_short }).words, ['Ready short (confirmed on the Pallets page).', 'Listo, incompleto (confirmado en la página de Tarimas).']);
  // Corrected at the door (owner, 2026-12-18): the status is plain "Ready short", no office step, never "waiting for the office".
  const door = office.readyView({ ...base, order_status: STATUS.ready_short, short_waiting: false, short_approval: null, short_at_door: true });
  assert.equal(door.words[0], 'Ready short. Going out short, corrected at the door. No office step is needed.');
  assert.equal(door.words[1], 'Listo, incompleto. Sale incompleto, corregido en la puerta. No hace falta ningún paso de la oficina.');
  assert.equal(door.showBox, false); assert.equal(door.link, 'pallets.html?order=7');
  assert.match(read('office.html'), /office-logic\.js\?v=16/);
});

// ---- Order page ----
test('order page: the words, and the packing slip button switched off with the reason while waiting', () => {
  const dashboard = read('dashboard.js');
  assert.match(dashboard, /const shortWaiting = data\.state === 'open' && data\.ready_source === 'pallets_short' && Boolean\(data\.short_waiting\)/);
  assert.match(dashboard, /SOList\.isReady\(data\) \? SOList\.statusWord\(data\) : 'Not ready'/);      // B27: the words are FL's status
  assert.match(dashboard, /'Ship as it is: chosen by ' \+ \(shortChosen\.by \|\| 'the office'\)/);
  // Corrected at the door (owner, 2026-12-18): a plain line, the buttons stay on, and never the waiting words.
  assert.match(dashboard, /const shortAtDoor = data\.state === 'open' && data\.ready_source === 'pallets_short' && !shortWaiting && !shortChosen && Boolean\(data\.short_at_door\);/);
  assert.match(dashboard, /: shortAtDoor \? SOList\.paragraph\('Going out short, corrected at the door\. No office step is needed\.'\) : '';/);
  // Waiting: the button is disabled and the reason is on the page (not only in a tooltip).
  assert.match(dashboard, /class="btn-secondary so-packing-slip-btn"\$\{shortWaiting \? ` disabled aria-describedby="so-slip-locked-\$\{escAttr\(data\.order_id\)\}"` : ''\} title="\$\{shortWaiting \? escAttr\(PACKING_SLIP_LOCKED\) : /);
  assert.match(dashboard, /\$\{shortWaiting \? `<span class="so-slip-locked" id="so-slip-locked-\$\{escAttr\(data\.order_id\)\}">\$\{escHtml\(PACKING_SLIP_LOCKED\)\}<\/span>` : ''\}/);
  assert.match(dashboard, /const PACKING_SLIP_LOCKED = 'This order goes out short and the office has not chosen "Ship as it is" yet\. Nothing can be printed until then\./);
  // A page left open: FL's refusal (409) is shown as the same reason, never as "try again".
  assert.match(dashboard, /if \(response\.status === 409\) throw Object\.assign\(new Error\('Packing slip locked'\), \{ status: 409, locked: true \}\)/);
  assert.match(dashboard, /error\.locked \? PACKING_SLIP_LOCKED : 'Couldn’t open the packing slip\. Please try again\.'/);
  const index = read('index.html');
  assert.match(index, /dashboard\.js\?v=122/); assert.match(index, /so-list\.js\?v=16/); assert.match(index, /so-list\.css\?v=13/); assert.match(index, /so-detail\.css\?v=11/);
  assert.match(read('so-detail.css'), /\.so-slip-locked/);
});
