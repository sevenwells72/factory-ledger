// Migration 119: a hold from a wrong-lot correction says why, and whether it is certain or only possible, in both languages.
const test = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const vm = require('node:vm');
const ledger = require('../dashboard/ledger-ui.js');

const ROOT = path.resolve(__dirname, '..');
const settle = async () => { for (let i = 0; i < 12; i++) await new Promise(resolve => setImmediate(resolve)); };
const clone = value => JSON.parse(JSON.stringify(value));
function element(tag = 'div') {
  const node = {
    tag, children: [], dataset: {}, style: {}, value: '', hidden: false,
    append(...children) { this.children.push(...children.filter(c => typeof c === 'object')); },
    replaceChildren(...children) { this.children = children; },
    setAttribute(name, value) { this[name] = value; }, addEventListener() {}, focus() {}, scrollIntoView() {},
    remove() {} };
  // Like a browser: an untouched select has its first option's value.
  if (tag === 'select') { let chosen; Object.defineProperty(node, 'value', { get: () => chosen ?? node.children[0]?.value ?? '', set: v => { chosen = v; } }); }
  return node;
}
const descendants = node => [node, ...node.children.flatMap(descendants)];
function page(answer, search = '') {
  const els = new Map(), calls = [], notices = [];
  const get = id => { if (!els.has(id)) els.set(id, element(id)); return els.get(id); };
  const t = (en, es) => { const text = new String(en); text.en = en; text.es = es; return text; };
  const el = (tag, value, parent) => { const node = element(tag); if (value !== undefined) { node.textContent = String(value); if (value?.es) node.es = value.es; } parent?.append(node); return node; };
  const ui = { ...ledger, lang: 'en', bind() {}, ready: Promise.resolve(true), session: { token: 't', actor: { id: 1, name: 'Michael' } }, t, el,
    problem: message => Error(String(message)), setText: (n, v) => { n.textContent = String(v); },
    notice: (message, tone) => notices.push([String(message), tone]), failure: error => notices.push([error.message, 'error']),
    dashboardLink() {}, relabel() {}, translate() {},
    request: async (pathname, body) => { calls.push({ pathname, body }); return answer(pathname, body); } };
  const context = vm.createContext({ URL, URLSearchParams, FLLedger: ui, FLExceptionsGuide: require('../dashboard/exceptions-guide.js'),
    FLReceipts: { page: name => name, link: number => 'receipt:' + number }, FLDashboard: { writesEnabled: true },
    location: { search }, history: { replaceState() {} }, sessionStorage: { getItem() {}, setItem() {} },
    document: { getElementById: get, querySelector: () => null }, setTimeout, clearTimeout, console });
  context.window = context; context.addEventListener = () => {};
  return { calls, notices, get, run: name => vm.runInContext(fs.readFileSync(path.join(ROOT, 'dashboard', name), 'utf8'), context, { filename: name }) };
}

const batch = { lot_id: 9, lot_code: 'B-1', product_name: 'Sunshine <b>', made_on: '2026-12-02', certainty: 'possible', why: 'ONLY POSSIBLE: why', why_es: 'SOLO POSIBLE: por qué',
  on_hand_lb: 450, shipped_lb: 50, lots: [{ lot_id: 9, lot_code: 'B-1', product_name: 'Sunshine', on_hand_lb: 300 }, { lot_id: 10, lot_code: 'P-1', product_name: 'Sunshine 25 lb', on_hand_lb: 150 },
    { lot_id: 11, lot_code: 'P-0', product_name: 'Gone', on_hand_lb: 0 }],
  shipments: [{ customer_name: 'Customer One', order: 'PO-77', shipped_on: '2026-12-07', lot_code: 'P-1', quantity_lb: 50 }] };
const item = { id: 300, kind: 'WRONG_LOT_HOLD', status: 'open', allowed_actions: ['released'], press_choice_required: true, product: { name: 'Sunshine' }, lot: { id: 9, lot_code: 'B-1' },
  detail: { ...batch, message: 'ONLY POSSIBLE: why', message_es: 'SOLO POSIBLE: por qué' } };
const list = async rows => { const h = page(p => p.startsWith('/exceptions?status=open') ? { exceptions: rows, count: rows.length } : p.startsWith('/exceptions?') ? { exceptions: [] } : p === '/auth/whoami' ? { permissions: {} } : rows[0]);
  h.run('exceptions.js'); await settle(); return h; };
const words = nodes => nodes.flatMap(n => [n.textContent, n.es]).filter(Boolean);

test('a possible hold shows its badge, what is still here and every shipment, in both languages', async () => {
  const h = await list([item]), nodes = descendants(h.get('content')), box = nodes.find(n => n.dataset.holdCertainty), all = words(descendants(box));
  assert.equal(box.dataset.holdCertainty, 'possible');
  for (const text of ['ON HOLD: only POSSIBLE', 'RETENIDO: solo POSIBLE', 'Still here: 450 lb · Shipped: 50 lb', 'Aún aquí: 450 lb · Enviado: 50 lb',
    'Customer One · PO-77 · 2026-12-07 · lot P-1 · 50 lb', 'Customer One · PO-77 · 2026-12-07 · lote P-1 · 50 lb']) assert.ok(all.includes(text), text);
  assert.equal(all.some(text => text.includes('P-0')), false, 'a lot with nothing left is not listed as here');
});

test('the release form repeats it, asks who is pressing and releases only this hold', async () => {
  const h = await list([item]);
  await descendants(h.get('content')).find(n => n.dataset.resolve).onclick(); await settle();
  const form = () => descendants(h.get('resolution'));
  assert.ok(words(form()).includes('SOLO POSIBLE: por qué')); assert.equal(form().find(n => n.dataset.holdCertainty).children.find(n => n.tag === 'details').open, true);
  const michael = form().find(n => n.type === 'radio' && n.value === 'michael'); michael.checked = true; michael.onchange(); form().find(n => n.name === 'note').value = 'Bag tags checked';
  await form().find(n => n.tag === 'form').onsubmit({ preventDefault() {} }); await settle();
  await form().find(n => n.tag === 'button' && n.textContent === 'Confirm resolution').onclick(); await settle();
  assert.deepEqual(clone(h.calls.filter(c => c.body)), [{ pathname: '/exceptions/300/resolve', body: { resolution_kind: 'released', note: 'Bag tags checked', pressed_by: 'michael' } }]);
});

test('a certain hold says CERTAIN, and the review item lists held and shipped-out batches', async () => {
  const held = { ...batch, certainty: 'certain' }, gone = { ...batch, lot_code: 'B-GONE', held: false }, free = { ...batch, lot_code: 'B-FREE', released: true };
  const h = await list([{ ...item, kind: 'WRONG_LOT_REVIEW', detail: { review: ['PACKED_LOT_HELD'], message: 'm', message_es: 'm', holds: { held: [held, free], shipped_out: [gone] } } }]);
  const all = words(descendants(h.get('content')));
  for (const text of ['Holds from this correction: 2', 'Retenciones de esta corrección: 2', 'ON HOLD: CERTAIN', 'RETENIDO: SEGURO', 'RELEASED', 'LIBERADO', 'POSSIBLE, nothing left here to hold', 'POSIBLE, ya no queda nada aquí que retener']) assert.ok(all.includes(text), text);
});

test('the list badge helper shows both languages, escapes, and says nothing for other holds', () => {
  const source = fs.readFileSync(path.join(ROOT, 'dashboard/design-controls.js'), 'utf8'), from = source.indexOf('  const holdText ='), to = source.indexOf('  F.traceURL =');
  assert.ok(from > 0 && to > from);
  const F = vm.runInNewContext('const F={};' + source.slice(from, to) + ';F', {});
  assert.equal(F.holdWhy({ hold_why: 'only POSSIBLE <x>', hold_why_es: 'solo POSIBLE', hold_possible: true }),
    '<small data-hold-why data-hold-possible><span lang="en">only POSSIBLE &#60;x&#62;</span> / <span lang="es">solo POSIBLE</span></small>');
  assert.equal(F.holdWhy({ on_hold: true }), ''); assert.equal(F.holdWhy(null), '');
});

const plan = { correction_receipt: 'ADJ-1', hold_ids: [5, 6, 7], on_hand_lb: 950, can_ship_lb: 500, press_choice_required: true, left_out: [],
  batches: [{ exception_id: 300, hold_id: 5, lot_id: 9, lot_code: 'B-1', product_name: 'Sunshine', made_on: '2026-12-02', certainty: 'possible',
    lots: [{ lot_id: 9, lot_code: 'B-1', product_name: 'Sunshine', on_hand_lb: 300, batch: true, stays_on_hold: false }, { lot_id: 10, lot_code: 'P-1', product_name: 'Sunshine 25 lb', on_hand_lb: 150, batch: false, stays_on_hold: true }] },
  { exception_id: 301, hold_id: 7, lot_id: 12, lot_code: 'B-2', product_name: 'Setton', made_on: '2026-12-03', certainty: 'possible', lots: [{ lot_id: 12, lot_code: 'B-2', product_name: 'Setton', on_hand_lb: 500, batch: true, stays_on_hold: false }] }] };
const together = async (rows, owner, shown = plan) => { const h = page((p, body) => p.startsWith('/exceptions?status=open') ? { exceptions: rows, count: rows.length } : p.startsWith('/exceptions?') ? { exceptions: [] }
  : p === '/auth/whoami' ? { permissions: { rehold_lot: owner } } : p.endsWith('/release-all') ? (body ? { message: 'Released 2', message_es: 'Se liberaron 2' } : shown) : rows[0]);
  h.run('exceptions.js'); await settle(); return h; };
const two = [{ ...item, transaction_id: 70 }, { ...item, id: 301, transaction_id: 70 }, { ...item, id: 302, transaction_id: 71 }];
const releaseAll = h => descendants(h.get('content')).filter(n => n.dataset.releaseAll);

test('the release-all button is for Michael, and only where one correction holds several batches', async () => {
  const h = await together(two, true);
  assert.deepEqual(releaseAll(h).map(n => [n.dataset.releaseAll, n.textContent, n.es]).sort((a, b) => a[0] - b[0]), [300, 301].map(id => [id, 'Release all 2 from this correction', 'Liberar las 2 de esta corrección']));
  assert.equal(releaseAll(await together(two, false)).length, 0);
});

test('release all lists every batch, says what stays on hold, asks for one note and who is pressing, and sends exactly the list shown', async () => {
  const h = await together(two, true); await releaseAll(h).find(n => n.dataset.releaseAll === 300).onclick(); await settle();
  const panel = () => descendants(h.get('resolution')), all = words(panel());
  for (const text of ['Sunshine lot B-1, made 2026-12-02', 'Setton lote B-2, hecho el 2026-12-03', ' · STAYS ON HOLD because of another hold', ' · SIGUE RETENIDO por otra retención',
    'On hold here now: 950 lb · Can ship after this: 500 lb', 'Release all 2 batches', 'Liberar las 2 tandas']) assert.ok(all.includes(text), text);
  const confirm = panel().find(n => n.dataset.confirmReleaseAll), note = panel().find(n => n.name === 'note'), posts = () => clone(h.calls.filter(c => c.body));
  await confirm.onclick(); assert.equal(posts().length, 0); assert.match(h.notices.at(-1)[0], /at least 5 characters/);
  note.value = 'Bag tags checked'; await confirm.onclick(); assert.equal(posts().length, 0); assert.match(h.notices.at(-1)[0], /who is pressing/);
  const michael = panel().find(n => n.type === 'radio' && n.value === 'michael'); michael.checked = true; michael.onchange();
  await confirm.onclick(); await settle();
  assert.deepEqual(posts(), [{ pathname: '/exceptions/300/release-all', body: { hold_ids: [5, 6, 7], note: 'Bag tags checked', pressed_by: 'michael' } }]);
  assert.equal(h.notices.at(-1)[0], 'Released 2');
});

test('a batch another correction added to is shown as not released here', async () => {
  const h = await together(two, true, { ...plan, batches: [], left_out: [plan.batches[0]], hold_ids: [] }); await releaseAll(h).find(n => n.dataset.releaseAll === 300).onclick(); await settle();
  const panel = descendants(h.get('resolution'));
  assert.ok(words(panel).includes('Not released here') && words(panel).includes('No se libera aquí'));
  assert.equal(panel.some(n => n.dataset.confirmReleaseAll), false);
});
