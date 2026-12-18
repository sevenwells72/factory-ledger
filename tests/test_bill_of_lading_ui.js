// B29: the CNS bill of lading and the record of printed papers (migration 133). The Pallets page and the order page
// have a "Bill of lading" button that asks for the carrier's name on the page and opens the PDF; the order page
// lists the papers printed. Both hide the button unless FL says the feature is on and the order has pallets, and
// switch it off, with the reason, while a "Ready, short" order waits for the office.
const test = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const vm = require('node:vm');
const read = name => fs.readFileSync(path.join(__dirname, '../dashboard', name), 'utf8');

// ---- Pallets page (the same small page harness as test_ready_short_approval_ui.js) ----
function el(tag, text, parent) { const n = { tag, textContent: String(text ?? ''), children: [], dataset: {}, hidden: false, append(c) { n.children.push(c); }, replaceChildren() { n.children = []; }, querySelectorAll() { return walk(n).slice(1).filter(x => ['input', 'select', 'textarea', 'button'].includes(x.tag)); } }; if (parent) parent.children.push(n); return n; }
function walk(node, out = []) { out.push(node); node.children.forEach(c => walk(c, out)); return out; }
const tick = async () => { for (let i = 0; i < 4; i++) await new Promise(r => setImmediate(r)); };
const entry = { id: 5, pallet_number: 1, product_id: 11, product: 'Granola 25 LB', label_date: '2026-12-15', no_label_date: false, quantity: 4, unit: 'cases', entered_by: 'Arturo', entered_at: '2026-12-17T21:05:00Z' };
const page = over => ({ available: true, order: { id: 7, order_number: 'SO-261210-001', customer: 'Sun & Stone', customer_po: '4471', ship_date: '2026-12-18', state: 'open' }, can_write: true,
  products: [{ product_id: 11, name: 'Granola 25 LB', unit: 'cases', case_size_lb: 25, ordered: 4, on_pallets: 4, difference: 0 }],
  pallets: [{ pallet_number: 1, lines: [entry] }], removed: [], status: 'matches', version: 'v-seen', short_confirmed: null, next_pallet_number: 2,
  ready_from_pallets: true, ready_source: 'pallets', ready_short_approval: true, short_waiting: false, short_approval: null, bill_of_lading_available: true, can_print_papers: true, ...over });
async function run(first, answer, lang = 'en') {
  const content = el('div'), notice = el('div'), sent = [], notes = [], good = [], opened = [], urls = []; let next = 0;
  const ui = { bind() {}, el, t: (en, es) => lang === 'es' ? es : en, lang, ready: Promise.resolve(true), formatNumber: n => String(n), failure(e) { notes.push(e.message); }, notice(m, kind) { (kind === 'good' ? good : notes).push(String(m)); },
    request: async (p, b, options) => { if (!b) return first; sent.push([p, JSON.parse(JSON.stringify(b)), JSON.parse(JSON.stringify(options ?? null))]); return answer(sent.length); } };
  const sheet = () => { const w = { location: {}, closed: false, close() { w.closed = true; } }; opened.push(w); return w; };
  vm.runInNewContext(read('pallets.js'), { FLLedger: ui, URLSearchParams, document: { getElementById: id => id === 'content' ? content : notice },
    URL: { createObjectURL: file => { urls.push(file); return 'blob:bill-' + urls.length; }, revokeObjectURL() {} }, setTimeout: () => 0,
    window: { location: { search: '?order=7', assign() {} }, addEventListener() {}, open: sheet, crypto: { randomUUID: () => 'request-number-' + (++next) } }, Map, Set, Date, Promise, Number, String, Math });
  await tick();
  const find = key => walk(content).find(n => key in n.dataset);
  return { sent, notes, good, opened, urls, find, text: () => walk(content).map(n => n.textContent).join(' | ') };
}
const type = (p, value) => { const box = p.find('billCarrier'); box.value = value; box.oninput(); };

test('Pallets page: the button asks for the carrier on the page, sends it with a number and opens the PDF', async () => {
  const p = await run(page(), () => 'the-pdf');
  assert.equal(p.find('billOpen').textContent, 'Bill of lading'); assert.equal(p.find('billCarrier'), undefined);
  assert.match(p.text(), /No lot numbers\. Two copies print: one for CNS, one for the driver\./);
  p.find('billOpen').onclick();
  assert.equal(p.find('billCarrier').maxLength, 80); assert.equal(p.find('billPrint').textContent, 'Print bill of lading');
  // Without a carrier nothing is sent and no window opens.
  await p.find('billPrint').onclick();
  assert.equal(p.sent.length, 0); assert.equal(p.opened.length, 0); assert.match(p.notes[0], /^Type the carrier’s name\. Nothing was printed\.$/);
  type(p, '  Fast   Freight ');
  await p.find('billPrint').onclick();
  assert.deepEqual(p.sent, [['/sales/orders/7/bill-of-lading', { carrier: 'Fast Freight', client_request_id: 'request-number-1' }, { binary: true }]]);
  assert.deepEqual(p.urls, ['the-pdf']); assert.equal(p.opened[0].location.href, 'blob:bill-1'); assert.equal(p.opened[0].closed, false);
  assert.match(p.good[0], /^Bill of lading opened: two copies, one for CNS and one for the driver\.$/);
  // The form closes; the next print is a new click with a new number.
  assert.equal(p.find('billCarrier'), undefined); p.find('billOpen').onclick(); type(p, 'Fast Freight'); await p.find('billPrint').onclick();
  assert.equal(p.sent[1][1].client_request_id, 'request-number-2');
  // "Not now" closes the form without sending.
  p.find('billOpen').onclick(); p.find('billCancel').onclick(); assert.equal(p.find('billCarrier'), undefined); assert.equal(p.sent.length, 2);
});

test('Pallets page: a lost answer is sent again with the same number; a refusal or another carrier gets a new one', async () => {
  let status; const p = await run(page(), () => { throw Object.assign(Error('refused'), { status }); });
  p.find('billOpen').onclick(); type(p, 'Fast Freight');
  await p.find('billPrint').onclick(); await p.find('billPrint').onclick();
  assert.equal(p.sent[0][1].client_request_id, p.sent[1][1].client_request_id);
  assert.ok(p.opened.every(w => w.closed)); assert.equal(p.notes.length, 2); assert.equal(p.good.length, 0);
  assert.equal(p.find('billCarrier').value, 'Fast Freight');                // what was typed stays
  type(p, 'Other Lines'); await p.find('billPrint').onclick();
  assert.notEqual(p.sent[2][1].client_request_id, p.sent[1][1].client_request_id);
  status = 409; await p.find('billPrint').onclick(); await p.find('billPrint').onclick();
  assert.equal(p.sent[3][1].client_request_id, p.sent[2][1].client_request_id); assert.notEqual(p.sent[4][1].client_request_id, p.sent[3][1].client_request_id);
});

test('Pallets page: a PDF whose body is lost on the way keeps the number, so the retry is the same record', async () => {
  // ui.request reads the whole body before it answers: a body that fails arrives here as an error with no status.
  let n = 0; const p = await run(page(), () => { if (++n === 1) throw new TypeError('network error while reading the body'); return 'the-pdf'; });
  p.find('billOpen').onclick(); type(p, 'Fast Freight');
  await p.find('billPrint').onclick();
  assert.equal(p.urls.length, 0); assert.equal(p.opened[0].closed, true); assert.equal(p.good.length, 0);
  await p.find('billPrint').onclick();
  assert.equal(p.sent[1][1].client_request_id, p.sent[0][1].client_request_id);
  assert.deepEqual(p.urls, ['the-pdf']); assert.equal(p.opened[1].location.href, 'blob:bill-1'); assert.equal(p.good.length, 1);
});

test('Pallets page: while the answer is on its way the form is locked and a second click sends nothing', async () => {
  let release; const p = await run(page(), () => new Promise(r => { release = r; }));
  p.find('billOpen').onclick(); type(p, 'Fast Freight');
  const going = p.find('billPrint').onclick();
  assert.equal(p.find('billPrint').disabled, true); assert.equal(p.find('billCarrier').disabled, true); assert.equal(p.find('billCancel').disabled, true);
  await p.find('billPrint').onclick(); assert.equal(p.sent.length, 1);
  release('the-pdf'); await going; assert.equal(p.good.length, 1);
});

test('Pallets page: no button unless FL says it is on, the person may enter and a pallet is entered', async () => {
  assert.equal((await run(page({ bill_of_lading_available: false }), () => {})).find('bill'), undefined);
  assert.equal((await run({ ...page(), bill_of_lading_available: undefined }, () => {})).find('bill'), undefined);   // an answer from before 133
  assert.ok((await run(page({ can_write: false }), () => {})).find('bill'));                                          // Luz may not enter pallets, but FL lets her print
  assert.equal((await run(page({ can_print_papers: false }), () => {})).find('bill'), undefined);                     // FL says who may print
  assert.equal((await run(page({ pallets: [], status: 'none' }), () => {})).find('bill'), undefined);
  assert.ok((await run(page(), () => {})).find('bill'));
});

test('Pallets page: switched off with the reason while a Ready, short order waits for the office', async () => {
  const waiting = await run(page({ status: 'short', ready_source: 'pallets_short', short_confirmed: { by: 'Arturo', at: '2026-12-17T21:10:00Z', note: null }, short_waiting: true }), () => {});
  assert.equal(waiting.find('billOpen').disabled, true); assert.equal(waiting.find('billOpen').onclick, undefined);
  assert.equal(waiting.find('billLocked').textContent, 'This order goes out short and the office has not chosen "Ship as it is" yet. Nothing can be printed until then.');
  const es = await run(page({ status: 'short', ready_source: 'pallets_short', short_waiting: true }), () => {}, 'es');
  assert.equal(es.find('billLocked').textContent, 'Este pedido sale incompleto y la oficina aún no ha elegido "Enviar como está". No se puede imprimir nada hasta entonces.');
  // Once the office chose, it prints.
  const chosen = await run(page({ status: 'short', ready_source: 'pallets_short', short_waiting: false, short_approval: { by: 'Luz', at: '2026-12-17T21:30:00Z', note: null } }), () => {});
  assert.equal(Boolean(chosen.find('billOpen').disabled), false); assert.equal(chosen.find('billLocked'), undefined);
});

test('Pallets page: Spanish through the page helper, and no HTML is built from text', async () => {
  const p = await run(page(), () => 'the-pdf', 'es');
  assert.equal(p.find('billOpen').textContent, 'Conocimiento de embarque'); p.find('billOpen').onclick();
  assert.equal(p.find('billPrint').textContent, 'Imprimir conocimiento de embarque'); assert.equal(p.find('billCancel').textContent, 'Ahora no');
  await p.find('billPrint').onclick(); assert.match(p.notes[0], /^Escribe el nombre del transportista\. No se imprimió nada\.$/);
  type(p, 'Fletes Rápidos'); await p.find('billPrint').onclick();
  assert.match(p.good[0], /^Conocimiento de embarque abierto: dos copias, una para CNS y una para el chofer\.$/);
  assert.doesNotMatch(read('pallets.js'), /innerHTML|prompt\(/); assert.match(read('pallets.html'), /pallets\.js\?v=11/);
});

test('Pallets page: a customer without an address is flagged before the click and after the print, in both languages', async () => {
  const words = /^This customer has no address on file\. Write the delivery address on both copies by hand, and tell the office to add the address to the customer’s record\. Then print again\.$/;
  const p = await run(page({ ship_to_missing: true }), () => 'the-pdf');
  assert.match(p.find('shipToMissing').textContent, words);                   // before the click, beside the button
  p.find('billOpen').onclick(); assert.match(p.find('shipToMissing').textContent, words); type(p, 'Fast Freight');
  await p.find('billPrint').onclick();
  assert.equal(p.opened[0].location.href, 'blob:bill-1');                     // it prints all the same
  assert.equal(p.good.length, 0);                                             // and is not announced as a plain success
  assert.match(p.notes[0], /^Bill of lading opened: two copies\. This customer has no address on file\. Write the delivery address on both copies by hand/);
  const es = await run(page({ ship_to_missing: true }), () => 'the-pdf', 'es');
  assert.equal(es.find('shipToMissing').textContent, 'Este cliente no tiene dirección registrada. Escribe a mano la dirección de entrega en las dos copias y avisa a la oficina para que la agregue al registro del cliente. Luego imprime de nuevo.');
  assert.equal((await run(page(), () => 'the-pdf')).find('shipToMissing'), undefined);
  assert.equal((await run(page({ ship_to_missing: false }), () => 'the-pdf')).find('shipToMissing'), undefined);
});

// ---- Order page ----
const dashboard = read('dashboard.js');
function papers(data) {
  // The list is built by the page's own function, taken from the source and run with the page's helpers.
  const source = dashboard.slice(dashboard.indexOf('  function renderPapersPrinted('), dashboard.indexOf('  // The pick sheet (pick-sheet.js)'));
  const esc = v => String(v ?? '').replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;').replace(/"/g, '&quot;');
  return vm.runInNewContext(source + '; renderPapersPrinted', { escHtml: esc, escAttr: esc, Array, Number, SOList: { stamp: v => 'at ' + v.slice(11, 16) } })(data);
}

test('order page: "Papers printed" lists document, version, when, who and the carrier', () => {
  const html = papers({ bill_of_lading_available: true, papers_printed: [
    { document: 'bill_of_lading', version: 2, printed_at: '2026-12-17T21:30:00+00:00', printed_by: 'Arturo', carrier: 'Fast <Freight>', copies: 2 },
    { document: 'packing_slip', version: 1, printed_at: '2026-12-17T21:20:00+00:00', printed_by: 'Luz', carrier: null, copies: 1 }] });
  assert.match(html, /<h3>Papers printed<\/h3>/);
  assert.match(html, /<li data-document="bill_of_lading"><strong>Bill of lading<\/strong> · version 2 · at 21:30 · Arturo · Carrier: Fast &lt;Freight&gt; · 2 copies<\/li>/);
  assert.match(html, /<li data-document="packing_slip"><strong>Packing slip<\/strong> · version 1 · at 21:20 · Luz<\/li>/);
  assert.ok(html.indexOf('bill_of_lading') < html.indexOf('packing_slip'));   // in the order FL sends them: the newest first
  // On and nothing printed yet: the section says so. Off (or an answer from before 133): no section.
  assert.match(papers({ bill_of_lading_available: true, papers_printed: [] }), /<p class="so-papers-none">None yet\.<\/p>/);
  assert.equal(papers({ bill_of_lading_available: false, papers_printed: [] }), ''); assert.equal(papers({}), '');
  assert.match(dashboard, /renderAllocationSection\(data\) \+ renderShippingPreviewSection\(data\) \+ renderPapersPrinted\(data\)/);
});

test('order page: the button shows only when FL says so, with an inline carrier form and the slip\'s lock', () => {
  assert.match(dashboard, /const billOffered = data\.state !== 'cancelled' && Boolean\(data\.bill_of_lading_available\) && Boolean\(data\.bill_of_lading_pallets\);/);
  // Switched off, with the reason already on the page for the slip, while the order waits for the office.
  assert.match(dashboard, /if \(billOffered\) html \+= `<button type="button" data-fl-write-ui class="btn-secondary so-bill-btn" aria-expanded="false"\$\{shortWaiting \? ` disabled aria-describedby="so-slip-locked-\$\{escAttr\(data\.order_id\)\}"` : ''\} title="\$\{shortWaiting \? escAttr\(PACKING_SLIP_LOCKED\) : /);
  assert.match(dashboard, />Bill of lading<\/button>`;/);
  // The carrier is typed in a form on the page, never in a browser prompt.
  assert.match(dashboard, /if \(billOffered && !shortWaiting\) html \+= `<form class="so-bill-form" data-fl-write-ui hidden novalidate><label class="order-edit-field">Carrier’s name <input type="text" class="order-edit-input so-bill-carrier" maxlength="80" autocomplete="off" required><\/label>/);
  assert.doesNotMatch(dashboard.slice(dashboard.indexOf('async function printBillOfLading'), dashboard.indexOf('function renderPapersPrinted')), /prompt\(/);
  assert.match(dashboard, /bindBillOfLading\(container, order\);/);
});

test('order page: the print is one POST with the carrier and a number, FL\'s refusal is shown in its own words', () => {
  const print = dashboard.slice(dashboard.indexOf('async function printBillOfLading'), dashboard.indexOf('function bindBillOfLading'));
  assert.match(print, /setOrderDetailMessage\(container, 'Type the carrier’s name\. Nothing was printed\.', 'error'\)/);
  assert.match(print, /'\/bill-of-lading', \{\s+method: 'POST', headers: \{ 'X-API-Key': await FLDashboard\.key\(\), 'Content-Type': 'application\/json' \},\s+body: JSON\.stringify\(\{ carrier, client_request_id: billRequest\.key \}\)/);
  // A lost answer keeps the number; a refusal, another carrier or another order gets a new one.
  assert.match(print, /if \(!billRequest \|\| billRequest\.orderId !== order\.order_id \|\| billRequest\.carrier !== carrier\)/);
  assert.match(print, /if \(response\.status < 500\) billRequest = null;/);
  assert.match(print, /typeof error\.refusal === 'string' \? error\.refusal : 'Couldn’t open the bill of lading\. Nothing was printed\. Please try again\.'/);
  // The page is read again afterwards, so the print shows under "Papers printed".
  assert.match(print, /const opened = order\.ship_to_missing \? 'Bill of lading opened: two copies\. ' \+ SHIP_TO_MISSING : 'Bill of lading opened: two copies, one for CNS and one for the driver\.';\s+await refreshOrderDetail\(order\.order_id, opened\)/);
  // No address on file: the form says so before the click (and the message after the print), in FL's flag's words.
  assert.match(dashboard, /const SHIP_TO_MISSING = 'This customer has no address on file\. Write the delivery address on both copies by hand, and tell the office to add the address to the customer’s record\. Then print again\.';/);
  assert.match(dashboard, /\$\{data\.ship_to_missing \? `<span class="so-bill-warning" role="alert">\$\{escHtml\(SHIP_TO_MISSING\)\}<\/span>` : ''\}<\/form>`;/);
  assert.match(read('so-detail.css'), /\.so-bill-warning/);
  const index = read('index.html');
  assert.match(index, /dashboard\.js\?v=117/); assert.match(index, /so-detail\.css\?v=11/);
  assert.match(read('so-detail.css'), /\.so-bill-form\[hidden\] \{ display:none; \}/); assert.match(read('so-detail.css'), /\.so-papers-list/);
});

// The order page's own print function, taken from the source and run with a made-up network.
async function orderPagePrint(answers) {
  const source = dashboard.slice(dashboard.indexOf('  let billRequest = null;'), dashboard.indexOf('  function bindBillOfLading('));
  const sent = [], messages = [], sheets = [], urls = []; let next = 0, refreshed = 0;
  const context = { SALES_API_BASE: 'https://api.test', FLDashboard: { key: async () => 'page-key' }, encodeURIComponent, JSON, Object, Error, Date, Math, String,
    FL: { fetchWithTimeout: async (url, options) => { sent.push([url, options.method, JSON.parse(options.body)]); return answers(sent.length); } },
    URL: { createObjectURL: file => { urls.push(file); return 'blob:bill-' + urls.length; }, revokeObjectURL() {} }, setTimeout: () => 0, location: { assign() {} },
    window: { open: () => { const w = { location: {}, closed: false, close() { w.closed = true; } }; sheets.push(w); return w; }, crypto: { randomUUID: () => 'click-' + (++next) } },
    setOrderDetailMessage: (container, message, kind) => { if (message) messages.push([kind, message]); },
    refreshOrderDetail: async () => { refreshed++; } };
  const print = vm.runInNewContext(source + '; printBillOfLading', context);
  const input = { value: 'Fast Freight', focus() {} }, button = { disabled: false };
  const form = { hidden: false, querySelector: q => q === '.so-bill-carrier' ? input : button };
  return { sent, messages, sheets, urls, input, button, refreshed: () => refreshed, click: () => print({ order_id: 7 }, form, {}) };
}
const pdfAnswer = { ok: true, status: 200, blob: async () => 'the-pdf' };

test('order page: the number is kept until the PDF body has arrived and is open', async () => {
  // The headers arrive (200) but the body fails while it downloads: nothing opened, so the next click must be
  // the same click for FL (the same number, the same record), not a new version.
  const p = await orderPagePrint(n => n === 1 ? { ok: true, status: 200, blob: async () => { throw new TypeError('network error'); } } : pdfAnswer);
  await p.click();
  assert.deepEqual(p.sent[0], ['https://api.test/sales/orders/7/bill-of-lading', 'POST', { carrier: 'Fast Freight', client_request_id: 'click-1' }]);
  assert.equal(p.urls.length, 0); assert.equal(p.sheets[0].closed, true); assert.equal(p.refreshed(), 0);
  assert.deepEqual(p.messages, [['error', 'Couldn’t open the bill of lading. Nothing was printed. Please try again.']]);
  assert.equal(p.button.disabled, false);
  await p.click();
  assert.equal(p.sent[1][2].client_request_id, 'click-1');
  assert.deepEqual(p.urls, ['the-pdf']); assert.equal(p.sheets[1].location.href, 'blob:bill-1'); assert.equal(p.refreshed(), 1);
  // Opened: the next print is a new click.
  await p.click(); assert.equal(p.sent[2][2].client_request_id, 'click-2');
});

test('order page: a lost answer keeps the number; a refusal, another carrier or a server fault are told apart', async () => {
  const refusal = { ok: false, status: 409, json: async () => ({ detail: { error_code: 'PRINT_LOCKED', message: 'Nothing can be printed until then.', message_es: 'x' } }) };
  const p = await orderPagePrint(n => { if (n === 1) throw new Error('offline'); if (n === 2) return { ok: false, status: 503, json: async () => ({}) }; if (n === 3) return refusal; return pdfAnswer; });
  await p.click(); await p.click(); await p.click();
  assert.deepEqual(p.sent.map(x => x[2].client_request_id), ['click-1', 'click-1', 'click-1']);     // lost, then a server fault: the same click
  assert.deepEqual(p.messages[2], ['error', 'Nothing can be printed until then.']);                  // FL's refusal in its own words
  await p.click(); assert.equal(p.sent[3][2].client_request_id, 'click-2');                          // after a refusal: a new click
  p.input.value = '  Other   Lines '; await p.click();
  assert.deepEqual(p.sent[4][2], { carrier: 'Other Lines', client_request_id: 'click-3' });
  // No carrier: nothing is sent and no window opens.
  p.input.value = '   '; await p.click();
  assert.equal(p.sent.length, 5); assert.equal(p.sheets.length, 5); assert.deepEqual(p.messages.at(-1), ['error', 'Type the carrier’s name. Nothing was printed.']);
});
