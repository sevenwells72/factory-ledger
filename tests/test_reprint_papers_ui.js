// B69: prompt, log and enforce reprints. FL says for each paper whether it was printed and whether the order
// changed since; the Pallets page (English and Spanish) and the order page (English) show one line per paper,
// the words "Ready. Print the packing slip and the bill of lading." when FL says so, and the two print buttons.
const test = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const vm = require('node:vm');
const read = name => fs.readFileSync(path.join(__dirname, '../dashboard', name), 'utf8');

// ---- Pallets page (the small page harness of test_bill_of_lading_ui.js; here a GET can be the slip or the page) ----
function el(tag, text, parent) { const n = { tag, textContent: String(text ?? ''), children: [], dataset: {}, hidden: false, focused: 0, focus() { n.focused++; }, append(c) { n.children.push(c); }, replaceChildren() { n.children = []; }, querySelectorAll() { return walk(n).slice(1).filter(x => ['input', 'select', 'textarea', 'button'].includes(x.tag)); }, querySelector(q) { const key = q.replace(/^\[data-(.*)\]$/, '$1').replace(/-(.)/g, (_, c) => c.toUpperCase()); return walk(n).slice(1).find(x => key in x.dataset) || null; } }; if (parent) parent.append(n); return n; }
function walk(node, out = []) { out.push(node); node.children.forEach(c => walk(c, out)); return out; }
const tick = async () => { for (let i = 0; i < 6; i++) await new Promise(r => setImmediate(r)); };
const entry = { id: 5, pallet_number: 1, product_id: 11, product: 'Granola 25 LB', label_date: '2026-12-15', no_label_date: false, quantity: 4, unit: 'cases', entered_by: 'Arturo', entered_at: '2026-12-17T21:05:00Z' };
const never = { state: 'never', version: null, printed_by: null, printed_at: null };
const paper = (state, version = 2, by = 'Arturo') => ({ state, version, printed_by: by, printed_at: '2026-12-17T20:10:00+00:00' });
const page = over => ({ available: true, order: { id: 7, order_number: 'SO-261210-001', customer: 'Sun & Stone', customer_po: '4471', ship_date: '2026-12-18', state: 'open' }, can_write: true,
  products: [{ product_id: 11, name: 'Granola 25 LB', unit: 'cases', case_size_lb: 25, ordered: 4, on_pallets: 4, difference: 0 }],
  pallets: [{ pallet_number: 1, lines: [entry] }], removed: [], shipped: [], status: 'matches', version: 'v-seen', short_confirmed: null, next_pallet_number: 2,
  ready_from_pallets: true, ready_source: 'pallets', ready_short_approval: true, short_waiting: false, short_approval: null, bill_of_lading_available: true, can_print_papers: true,
  papers: { packing_slip: never, bill_of_lading: never }, papers_prompt: true, papers_enforced: false, ...over });
async function run(pages, { lang = 'en', slip = () => 'the-slip', post = () => 'the-bill' } = {}) {
  const content = el('div'), notice = el('div'), gets = [], sent = [], notes = [], good = [], opened = [], urls = []; let next = 0, shown = 0;
  const ui = { bind() {}, el, t: (en, es) => lang === 'es' ? es : en, lang, ready: Promise.resolve(true), formatNumber: n => String(n), failure(e) { notes.push(e.message); }, notice(m, kind) { (kind === 'good' ? good : notes).push(String(m)); },
    request: async (p, b, options) => {
      if (b !== undefined) { sent.push([p, JSON.parse(JSON.stringify(b))]); return post(p, b); }
      gets.push([p, JSON.parse(JSON.stringify(options ?? null))]);
      if (p.endsWith('/packing-slip')) return slip();
      return pages[Math.min(shown++, pages.length - 1)]; } };
  const sheet = () => { const w = { location: {}, closed: false, close() { w.closed = true; } }; opened.push(w); return w; };
  vm.runInNewContext(read('pallets.js'), { FLLedger: ui, URLSearchParams, document: { getElementById: id => id === 'content' ? content : notice },
    URL: { createObjectURL: file => { urls.push(file); return 'blob:paper-' + urls.length; }, revokeObjectURL() {} }, setTimeout: () => 0,
    window: { location: { search: '?order=7', assign() {} }, addEventListener() {}, open: sheet, crypto: { randomUUID: () => 'request-number-' + (++next) } }, Map, Set, Date, Promise, Number, String, Math, Object });
  await tick();
  const find = key => walk(content).find(n => key in n.dataset);
  const lines = () => walk(content).filter(n => 'paper' in n.dataset).map(n => [n.dataset.paper, n.dataset.state, n.textContent]);
  return { gets, sent, notes, good, opened, urls, find, lines, order: () => walk(content).map(n => Object.keys(n.dataset)[0]).filter(Boolean), text: () => walk(content).map(n => n.textContent).join(' | ') };
}

test('Pallets page: a Ready order asks for the papers, with one line per paper and both print buttons', async () => {
  const p = await run([page()]);
  assert.equal(p.find('papersPrompt').textContent, 'Ready. Print the packing slip and the bill of lading.');
  assert.deepEqual(p.lines(), [['packing_slip', 'never', 'Packing slip: not printed yet.'], ['bill_of_lading', 'never', 'Bill of lading: not printed yet.']]);
  assert.equal(p.find('slipPrint').textContent, 'Print packing slip'); assert.equal(p.find('papersBill').textContent, 'Print bill of lading');
  assert.equal(p.find('slipPrint').className, 'primary'); assert.equal(p.find('papersBill').className, 'primary');
  assert.equal(p.find('papersEnforced'), undefined);
  // The papers stand right above the bill's own section and below the comparison.
  const order = p.order(); assert.ok(order.indexOf('status') < order.indexOf('papers') && order.indexOf('papers') < order.indexOf('bill'));
  // The bill's button opens the carrier form that is already on the page.
  assert.equal(p.find('billCarrier'), undefined); p.find('papersBill').onclick();
  assert.equal(p.find('billCarrier').maxLength, 80); assert.equal(p.find('billCarrier').focused, 1);
});

test('Pallets page: the words in Spanish', async () => {
  const p = await run([page({ papers: { packing_slip: paper('changed'), bill_of_lading: paper('current', 3, 'Michael') }, papers_enforced: true })], { lang: 'es' });
  assert.equal(p.find('papersPrompt').textContent, 'Listo. Imprime la lista de empaque y el conocimiento de embarque.');
  const [slip, bill] = p.lines();
  assert.equal(slip[2], 'Lista de empaque: el pedido cambió después de imprimir. Imprime de nuevo.');
  assert.match(bill[2], /^Conocimiento de embarque: se imprimió .+ por Michael, versión 3\.$/);
  assert.equal(p.find('papersEnforced').textContent, 'FL no registrará el envío hasta que se impriman de nuevo los papeles que cambiaron.');
  assert.equal(p.find('slipPrint').textContent, 'Imprimir lista de empaque'); assert.equal(p.find('papersBill').textContent, 'Imprimir conocimiento de embarque');
  assert.equal(p.find('slipPrint').className, 'primary'); assert.notEqual(p.find('papersBill').className, 'primary');   // only the paper that waits stands out
  const none = await run([page({ pallets: [], status: 'none', papers: { packing_slip: never, bill_of_lading: { ...never, state: 'none' } }, papers_prompt: true })], { lang: 'es' });
  assert.equal(none.find('papersPrompt').textContent, 'Listo. Imprime la lista de empaque.');   // no pallet on the floor: no bill to ask for
  assert.deepEqual(none.lines().map(l => l[2]), ['Lista de empaque: aún no se imprime.', 'Conocimiento de embarque: nada que imprimir, no hay tarimas en el piso.']);
});

test('Pallets page: printed papers say when, who and which version; no prompt then', async () => {
  const p = await run([page({ papers: { packing_slip: paper('current', 2), bill_of_lading: paper('current', 1, 'Michael') }, papers_prompt: false })]);
  assert.equal(p.find('papersPrompt'), undefined); assert.match(p.text(), /Shipping papers/);
  const [slip, bill] = p.lines();
  assert.match(slip[2], /^Packing slip: printed Dec 17, 3:10 PM by Arturo, version 2\.$/);
  assert.match(bill[2], /^Bill of lading: printed Dec 17, 3:10 PM by Michael, version 1\.$/);
  assert.notEqual(p.find('slipPrint').className, 'primary');                 // the buttons stay for a reprint, quietly
  // A slip that went with a shipment reads as printed.
  const left = await run([page({ pallets: [], status: 'none', papers: { packing_slip: paper('shipped', 1), bill_of_lading: { ...paper('none', 1) } }, papers_prompt: false })]);
  assert.match(left.lines()[0][2], /^Packing slip: printed .+ by Arturo, version 1\.$/);
  assert.equal(left.lines()[1][2], 'Bill of lading: nothing to print, no pallet is on the floor.');
  assert.equal(left.find('papersBill'), undefined);                          // no pallet on the floor: no bill button
});

test('Pallets page: a changed paper says "Print it again", and with 134 that Ship waits', async () => {
  const changed = { packing_slip: paper('changed'), bill_of_lading: paper('changed', 1) };
  const p = await run([page({ papers: changed, papers_enforced: true })]);
  assert.deepEqual(p.lines().map(l => l[2]), ['Packing slip: the order changed after printing. Print it again.', 'Bill of lading: the order changed after printing. Print it again.']);
  assert.equal(p.find('papersEnforced').textContent, 'FL will not record the shipment until the changed papers are printed again.');
  const quiet = await run([page({ papers: changed, papers_enforced: false })]);
  assert.equal(quiet.find('papersEnforced'), undefined);                     // without 134 nothing is refused, so nothing says so
  // Not Ready (a pallet was taken out at the door): no "Ready." words, but the lines and the buttons are there.
  const door = await run([page({ papers: changed, papers_prompt: false, status: 'short', ready_source: null })]);
  assert.equal(door.find('papersPrompt'), undefined); assert.equal(door.lines().length, 2);
  assert.ok(door.find('slipPrint') && door.find('papersBill'));
});

test('Pallets page: the answer of a pallet save shows "print again" at once', async () => {
  const before = page({ papers: { packing_slip: paper('current'), bill_of_lading: paper('current', 1) }, papers_prompt: false });
  const after = page({ replayed: false, papers: { packing_slip: paper('changed'), bill_of_lading: paper('changed', 1) }, papers_prompt: true });
  const p = await run([before], { post: () => after });
  assert.deepEqual(p.lines().map(l => l[1]), ['current', 'current']);
  p.find('remove').onclick();
  const reason = p.find('removeReason'); reason.value = 'Damaged at the door'; reason.oninput?.();
  await p.find('removeConfirm').onclick(); await tick();
  assert.equal(p.sent[0][0], '/sales/orders/7/pallets/5/remove');
  assert.deepEqual(p.lines().map(l => l[1]), ['changed', 'changed']);
  assert.equal(p.find('papersPrompt').textContent, 'Ready. Print the packing slip and the bill of lading.');
});

test('Pallets page: the packing slip opens from here and the page is read again', async () => {
  const printed = page({ papers: { packing_slip: paper('current', 1), bill_of_lading: never } });
  const p = await run([page(), printed]);
  await p.find('slipPrint').onclick(); await tick();
  assert.deepEqual(p.gets.map(g => g[0]), ['/sales/orders/7/pallets', '/sales/orders/7/packing-slip', '/sales/orders/7/pallets']);
  assert.deepEqual(p.gets[1][1], { binary: true });
  assert.deepEqual(p.urls, ['the-slip']); assert.equal(p.opened[0].location.href, 'blob:paper-1'); assert.equal(p.opened[0].closed, false);
  assert.deepEqual(p.good, ['Packing slip opened.']); assert.equal(p.sent.length, 0);
  assert.deepEqual(p.lines()[0].slice(0, 2), ['packing_slip', 'current']);  // the fresh page says it is printed
  // A refusal (the slip is locked, or FL is away): the window closes and FL's words are shown.
  const refused = await run([page()], { slip: () => { throw Object.assign(Error('locked'), { status: 409 }); } });
  await refused.find('slipPrint').onclick(); await tick();
  assert.equal(refused.opened[0].closed, true); assert.deepEqual(refused.notes, ['locked']); assert.equal(refused.good.length, 0);
});

test('Pallets page: after the bill is printed the page is read again', async () => {
  const printed = page({ papers: { packing_slip: never, bill_of_lading: paper('current', 1) } });
  const p = await run([page(), printed]);
  p.find('papersBill').onclick(); const box = p.find('billCarrier'); box.value = 'Fast Freight'; box.oninput();
  await p.find('billPrint').onclick(); await tick();
  assert.deepEqual(p.sent, [['/sales/orders/7/bill-of-lading', { carrier: 'Fast Freight', client_request_id: 'request-number-1' }]]);
  assert.deepEqual(p.gets.map(g => g[0]), ['/sales/orders/7/pallets', '/sales/orders/7/pallets']);
  assert.deepEqual(p.lines()[1].slice(0, 2), ['bill_of_lading', 'current']);
});

test('Pallets page: nothing while 133 is off, for an order that is not open, or while the office has not chosen', async () => {
  const off = await run([page({ bill_of_lading_available: false, papers: null, papers_prompt: false })]);
  assert.equal(off.find('papers'), undefined); assert.equal(off.find('slipPrint'), undefined);
  const before = await run([(({ papers, papers_prompt, papers_enforced, ...rest }) => rest)(page())]);   // an answer from before this card
  assert.equal(before.find('papers'), undefined);
  const closed = await run([page({ order: { ...page().order, state: 'closed' }, can_write: false, papers: null, papers_prompt: false })]);
  assert.equal(closed.find('papers'), undefined);
  // "Ready, short" waits for the office: the lines show, no button, and the reason.
  const waiting = await run([page({ ready_source: 'pallets_short', short_waiting: true, status: 'short', papers_prompt: false })]);
  assert.equal(waiting.lines().length, 2); assert.equal(waiting.find('slipPrint'), undefined); assert.equal(waiting.find('papersBill'), undefined);
  assert.equal(waiting.find('papersLocked').textContent, 'Waiting for the office. Nothing can be printed yet.');
  // "Ready, short", waiting, with changed papers: FL does not refuse Ship then, so the page does not say that it will.
  const stuck = await run([page({ ready_source: 'pallets_short', short_waiting: true, status: 'short', papers_prompt: false, papers_enforced: false,
    papers: { packing_slip: paper('changed'), bill_of_lading: paper('changed', 1) } })]);
  assert.equal(stuck.find('papersEnforced'), undefined); assert.ok(stuck.find('papersLocked'));
  // Luz may not enter pallets but may print both papers: FL says who may print, and the button and the carrier form follow it.
  const luz = await run([page({ can_write: false })]);
  assert.ok(luz.find('slipPrint') && luz.find('papersBill'));
  luz.find('papersBill').onclick(); assert.equal(luz.find('billCarrier').maxLength, 80); assert.ok(luz.find('billPrint'));
  const nobody = await run([page({ can_print_papers: false })]);
  assert.ok(nobody.find('slipPrint')); assert.equal(nobody.find('papersBill'), undefined); assert.equal(nobody.find('bill'), undefined);
  assert.doesNotMatch(read('pallets.js'), /innerHTML|prompt\(/); assert.match(read('pallets.html'), /pallets\.js\?v=14/);
});

test('Ship ticket: a draft blocked by changed papers has "Check again", which prepares the same entry once more', () => {
  const ticket = read('ledger-ticket.js');
  assert.match(ticket, /if\(b\.code==='PAPERS_CHANGED'\)\{const again=ui\.el\('button',ui\.t\('I printed them again\. Check again','Ya los imprimí\. Verificar otra vez'\),card\);again\.type='button';again\.className='primary';again\.dataset\.papersAgain='';again\.onclick=\(\)=>prepare\(\{refresh:true\}\);\}/);
  // It stands with the blocker's own words, inside the list of blockers of the draft.
  assert.ok(ticket.indexOf("p.dataset.blocker=b.code||''") < ticket.indexOf("b.code==='PAPERS_CHANGED'"));
  // Record refused because a paper changed after the draft was prepared: FL's words go on the ticket as that
  // blocker, so the button they name ("I printed them again. Check again") is there. Nothing was recorded.
  // (Since the rehearsal of 2026-12-18 the same place also takes SHIP_NOT_AS_PALLETS, since issue 496 SHIP_SHORT_NOT_CONFIRMED, and FL's own list of blockers when it sends one.)
  assert.match(ticket, /else if\(\['PAPERS_CHANGED','SHIP_NOT_AS_PALLETS','SHIP_SHORT_NOT_CONFIRMED'\]\.includes\(codeOf\(error\)\)\)\{const d=error\.result\?\.detail\|\|\{\};prepared=\{\.\.\.prepared,can_commit:false,blockers:Array\.isArray\(d\.blockers\)&&d\.blockers\.length\?d\.blockers:\[\{code:codeOf\(error\),message:d\.message,message_es:d\.message_es,papers:d\.papers\}\]\};document\.getElementById\('notice'\)\.hidden=true;render\(\);/);
  assert.ok(ticket.indexOf("else if(['PAPERS_CHANGED','SHIP_NOT_AS_PALLETS','SHIP_SHORT_NOT_CONFIRMED'].includes(codeOf(error)))") < ticket.indexOf('else if(!make){failure(error);}'));
  for (const name of ['entry.html', 'office.html', 'exceptions.html', 'receipt.html']) assert.match(read(name), /ledger-ticket\.js\?v=45"/);
});

test('Pallets page: a slip that opened without its print record says so, from FL\'s own answer, whatever the refresh does', async () => {
  const unrecorded = () => ({ paperRecorded: 'no' });                         // the file as ui.request hands it over, with FL's header
  const changed = page({ papers: { packing_slip: paper('changed', 1), bill_of_lading: paper('current', 1) } });
  const p = await run([changed, changed], { slip: unrecorded });
  await p.find('slipPrint').onclick(); await tick();
  assert.equal(p.opened[0].location.href, 'blob:paper-1');                    // the paper is open
  assert.deepEqual(p.notes, ['The packing slip opened, but FL could not record this print. Print it again in a moment.']); assert.equal(p.good.length, 0);
  assert.deepEqual(p.lines()[0].slice(0, 2), ['packing_slip', 'changed']);    // and the line still asks for it
  assert.equal(p.find('slipPrint').disabled, false);                          // the button is free for the next try
  const es = await run([page(), page()], { lang: 'es', slip: unrecorded });
  await es.find('slipPrint').onclick(); await tick();
  assert.deepEqual(es.notes, ['La lista de empaque se abrió, pero FL no pudo registrar esta impresión. Imprímela de nuevo en un momento.']);
  // The refresh after the print fails: the warning is shown all the same, never "Packing slip opened".
  let reads = 0;
  const lost = await run({ get length() { return 1; }, get 0() { if (reads++) throw Error('FL is away'); return changed; } }, { slip: unrecorded });
  await lost.find('slipPrint').onclick(); await tick();
  assert.equal(reads, 2);
  assert.deepEqual(lost.notes, ['The packing slip opened, but FL could not record this print. Print it again in a moment.']); assert.equal(lost.good.length, 0);
  // Recorded, or nothing to record (a key without a person): the plain words, whatever the page says afterwards.
  for (const header of ['yes', 'not-applicable', null]) {
    const fine = await run([changed, changed], { slip: () => ({ paperRecorded: header }) });
    await fine.find('slipPrint').onclick(); await tick();
    assert.deepEqual(fine.good, ['Packing slip opened.']); assert.equal(fine.notes.length, 0);
  }
  // ui.request carries the header on the file it hands back; every other caller gets the file as before.
  assert.match(read('ledger-ui.js'), /binary&&response\.ok\?response\.blob\(\)\.then\(file=>\{try\{file\.paperRecorded=response\.headers\.get\('X-FL-Paper-Recorded'\);\}catch\(error\)\{[^}]*\}return file;\}\):response\.json\(\)/);
  assert.match(read('pallets.js'), /if\(file\?\.paperRecorded==='no'\)ui\.notice\(/);
  assert.match(read('pallets.html'), /ledger-ui\.js\?v=50"/); assert.match(read('pallets.html'), /pallets\.js\?v=14"/);
});

// ---- Order page ----
const dashboard = read('dashboard.js');
function state(data) {
  const source = dashboard.slice(dashboard.indexOf('  function renderPaperState('), dashboard.indexOf('  // "Papers printed" (card B29)'));
  const esc = v => String(v ?? '').replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;').replace(/"/g, '&quot;');
  return vm.runInNewContext(source + '; renderPaperState', { escHtml: esc, escAttr: esc, Object, SOList: { stamp: v => 'at ' + v.slice(11, 16) } })(data);
}

test('order page: one line per paper, and the Ready words when FL says so', () => {
  const html = state({ papers: { packing_slip: never, bill_of_lading: never }, papers_prompt: true, papers_enforced: false });
  assert.match(html, /^<div class="so-paper-state so-paper-state-due" role="status"><strong class="so-papers-prompt">Ready\. Print the packing slip and the bill of lading\.<\/strong>/);
  assert.match(html, /<span class="so-paper-line" data-paper="packing_slip" data-state="never">Packing slip: not printed yet\.<\/span>/);
  assert.match(html, /<span class="so-paper-line" data-paper="bill_of_lading" data-state="never">Bill of lading: not printed yet\.<\/span>/);
  assert.doesNotMatch(html, /will not record/);
  const printed = state({ papers: { packing_slip: paper('current', 2), bill_of_lading: paper('none', 1) }, papers_prompt: false, papers_enforced: true });
  assert.match(printed, /^<div class="so-paper-state" role="status"><span/); assert.doesNotMatch(printed, /Ready\./);
  assert.match(printed, />Packing slip: printed at 20:10 by Arturo, version 2\.<\/span>/);
  assert.match(printed, />Bill of lading: nothing to print, no pallet is on the floor\.<\/span>/);
  assert.doesNotMatch(printed, /will not record/);                            // nothing changed: nothing is refused
  // Ready by an older hand tick, no pallet on the floor: there is no bill to ask for.
  assert.match(state({ papers: { packing_slip: never, bill_of_lading: { ...never, state: 'none' } }, papers_prompt: true }), /<strong class="so-papers-prompt">Ready\. Print the packing slip\.<\/strong>/);
  assert.match(state({ papers: { packing_slip: paper('shipped', 1), bill_of_lading: paper('none', 1) } }), />Packing slip: printed at 20:10 by Arturo, version 1\.<\/span>/);
});

test('order page: a changed paper says "Print it again", and with 134 that Ship waits', () => {
  const changed = { packing_slip: paper('changed'), bill_of_lading: paper('changed', 1, 'A <b>') };
  const html = state({ papers: changed, papers_prompt: true, papers_enforced: true });
  assert.match(html, /data-paper="packing_slip" data-state="changed">Packing slip: the order changed after printing\. Print it again\.<\/span>/);
  assert.match(html, /data-paper="bill_of_lading" data-state="changed">Bill of lading: the order changed after printing\. Print it again\.<\/span>/);
  assert.match(html, /<span class="so-paper-line so-papers-enforced">FL will not record the shipment until the changed papers are printed again\.<\/span><\/div>$/);
  assert.doesNotMatch(state({ papers: changed, papers_prompt: true, papers_enforced: false }), /will not record/);
  assert.match(state({ papers: { packing_slip: paper('current', 1, 'A <b>'), bill_of_lading: never } }), /by A &lt;b&gt;, version 1\./);
});

test('order page: nothing without a state, and the lines stand under the two print buttons', () => {
  assert.equal(state({}), ''); assert.equal(state({ papers: null, papers_prompt: false }), '');
  // Inside the row of actions, right after the bill's carrier form: the Packing slip and Bill of lading buttons are above it.
  const detail = dashboard.slice(dashboard.indexOf('so-packing-slip-btn"${shortWaiting'), dashboard.indexOf('<div class="so-case-facts">'));
  assert.ok(detail.indexOf('so-bill-btn') < detail.indexOf('html += renderPaperState(data);'));
  assert.ok(detail.indexOf('so-bill-form') < detail.indexOf('html += renderPaperState(data);'));
  // After the slip is opened the page is read again (FL recorded the print), but never while the order is being edited.
  const slip = dashboard.slice(dashboard.indexOf('async function openPackingSlip'), dashboard.indexOf('let billRequest'));
  assert.match(slip, /if \(order\.papers && !state\.orderDetailEditMode\) await refreshOrderDetail\(order\.order_id\)\.catch\(\(\) => \{\}\);/);
  // FL's answer says when the slip opened without its print record: the page says so, after the fresh read, as an error.
  assert.match(dashboard, /const SLIP_NOT_RECORDED = 'The packing slip opened, but FL could not record this print\. Print it again in a moment\.';/);
  assert.match(slip, /if \(response\.headers\.get\('X-FL-Paper-Recorded'\) === 'no'\) setOrderDetailMessage\(document\.getElementById\('order-detail-container'\) \|\| container, SLIP_NOT_RECORDED, 'error'\);/);
  assert.ok(slip.indexOf('await refreshOrderDetail(order.order_id)') < slip.indexOf("=== 'no'"));
  const index = read('index.html');
  assert.match(index, /dashboard\.js\?v=127/); assert.match(index, /so-detail\.css\?v=11/);
  const css = read('so-detail.css');
  assert.match(css, /\.so-case-actions \.so-paper-state \{ flex-basis:100%;/); assert.match(css, /\.so-paper-line\[data-state="changed"\]/);
});
