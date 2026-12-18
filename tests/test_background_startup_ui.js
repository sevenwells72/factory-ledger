const test = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const vm = require('node:vm');

const ROOT = path.resolve(__dirname, '..');
const settle = async () => { for (let i = 0; i < 6; i++) await new Promise(resolve => setImmediate(resolve)); };
function element(tag = 'div') {
  return { tag, isConnected: true, children: [], listeners: {}, dataset: {}, style: {}, value: '', hidden: false,
    append(...children) { children.forEach(child => child.parentElement = this); this.children.push(...children); },
    replaceChildren(...children) { this.children = children; },
    setAttribute(name, value) { this[name] = value; },
    addEventListener(name, callback) { (this.listeners[name] ||= []).push(callback); },
    async fire(name, event = {}) { for (const callback of this.listeners[name] || []) await callback({ preventDefault() {}, target: this, ...event }); },
    querySelector(selector) { return this.children.find(child => child.tag === selector) || element(selector); },
    querySelectorAll() { return []; }, focus() {}, scrollIntoView() {}, remove() {} };
}
function harness(search = '') {
  const els = new Map(), events = new Map(), calls = [];
  const get = id => { if (!els.has(id)) els.set(id, element(id)); return els.get(id); };
  const ui = { bind() {}, ready: Promise.resolve(true), session: { token: 'fls_test-startup', actor: { id: 7 } },
    adjustReasons: require('../dashboard/ledger-ui.js').adjustReasons,
    problem: value => Error(String(value)),
    setText: (node, value) => { node.textContent = String(value); },
    t: en => en, el: (tag, value, parent) => { const node = element(tag); if (value !== undefined) node.textContent = String(value); parent?.append(node); return node; },
    request: async (pathname, body, options = {}) => {
      calls.push({ pathname, body, options });
      if (pathname.startsWith('/receipts/')) return { receipt_number: 'RCV-TEST', status: 'committed', transactions: [] };
      if (pathname.startsWith('/exceptions')) return { exceptions: [], count: 0 };
      if (pathname === '/resolve') return { outcome: 'match', match: { id: 22, label: 'Selected order', customer_name:'Sunny Mill', requested_ship_date:'2027-01-25', customer_po:'PO-110' } };
      return { order_id: 17, order_number: 'SO-TEST', lines: [] };
    },
    exceptionQueue: require('../dashboard/ledger-ui.js').exceptionQueue, openingStock: require('../dashboard/ledger-ui.js').openingStock, groups: () => [], receiveLotHtml: require('../dashboard/ledger-ui.js').receiveLotHtml, receiptData: require('../dashboard/ledger-ui.js').receiptData, receiptState: () => ({ state: 'recorded', tone: 'good' }), voidChoices: () => [], draftHtml: () => '',
    notice() {}, failure(error) { throw error; }, relabel() {}, translate() {} };
  const context = vm.createContext({ setTimeout, clearTimeout, URL, URLSearchParams, FLLedger: ui, FLReceipts: { page: name => name, link: name => name },
    FLExceptionsGuide: require('../dashboard/exceptions-guide.js'),
    FLDashboard: { writesEnabled: true }, location: { search, href: 'https://fl.local/entry.html' + search }, history: { replaceState() {} },
    document: { getElementById: get }, console });
  context.window = context;
  context.addEventListener = (name, callback) => { if (!events.has(name)) events.set(name, []); events.get(name).push(callback); };
  return { calls, ui, get, context,
    run: name => vm.runInContext(fs.readFileSync(path.join(ROOT, 'dashboard', name), 'utf8'), context, { filename: name }),
    fire: async name => { for (const callback of events.get(name) || []) await callback({ type: name }); } };
}
function descendants(node) { return [node, ...node.children.flatMap(descendants)]; }

test('receipt initial restoration is background; explicit sign-in reload is user activity', async () => {
  const h = harness('?number=RCV-TEST'); h.run('receipt.js'); await settle();
  assert.equal(h.calls[0].options.background, true);
  assert.equal(h.calls[0].options.read, true);
  await h.fire('ledger-auth'); await settle();
  assert.equal(h.calls.at(-1).options.background, false);
});

test('exceptions restore in background while Refresh and sign-in remain user activity', async () => {
  const h = harness(); h.run('exceptions.js'); await settle();
  assert.equal(h.calls[0].options.background, true);
  // The open queue follows the trigger; the read-only "closed without a count" list is always background.
  const openQueue = () => h.calls.filter(call => call.pathname.startsWith('/exceptions?status=open')).at(-1);
  const refresh = descendants(h.get('content')).find(node => node.tag === 'button' && node.textContent === 'Refresh exceptions');
  await refresh.onclick({ type: 'click' });
  assert.equal(openQueue().options.background, false);
  const unverified = h.calls.filter(call => call.pathname === '/exceptions?status=resolved&resolution_kind=unverified&limit=50').at(-1);
  assert.equal(unverified.options.background, true);
  // Migration 112: the owner check and the released-holds list are background reads too.
  assert.equal(h.calls.filter(call => call.pathname === '/auth/whoami').at(-1).options.background, true);
  await h.fire('ledger-auth');
  assert.equal(openQueue().options.background, false);
});

function reholdHarness(canRehold) {
  const h = harness(), base = h.ui.request, notices = [];
  const released = { id: 41, kind: 'KOSHER_OATS_HOLD', resolution_kind: 'released', resolution_note: 'Setton OK in writing',
                     product: { name: 'Sunshine granola' }, lot: { lot_code: 'B261210-001' } };
  const plan = { lots: [{ lot_id: 1, lot_code: 'B261210-001', product_name: 'Sunshine granola', on_hand_lb: 40, shipped_lb: 0, batch: true },
                        { lot_id: 2, lot_code: 'P261211-001', product_name: 'Sunshine 12x10', on_hand_lb: 60, shipped_lb: 20, batch: false }],
                 shipments: [{ lot_code: 'P261211-001', quantity_lb: 20, customer_name: 'Sunshine', order_numbers: ['SO-261211-001'] }],
                 message: 'What already shipped is not changed.', message_es: 'Lo ya enviado no cambia.' };
  h.ui.exceptionLabel = kind => kind;
  h.ui.notice = (message, tone) => notices.push([String(message), tone]);
  h.ui.request = async (pathname, body, options = {}) => {
    if (pathname === '/auth/whoami') { h.calls.push({ pathname, body, options }); return { permissions: { rehold_lot: canRehold } }; }
    if (pathname.startsWith('/exceptions?status=resolved&resolution_kind=released')) {
      h.calls.push({ pathname, body, options }); return { exceptions: [released, { ...released, id: 42, kind: 'UNIDENTIFIED_LOT' }] };
    }
    if (pathname === '/exceptions/41/hold-again') {
      h.calls.push({ pathname, body, options });
      return body === undefined ? plan : { message: 'Put back on hold.', message_es: 'Retenida de nuevo.' };
    }
    return base(pathname, body, options);
  };
  return { h, notices };
}

test('owner: released holds are listed and Put back on hold shows what shipped, then needs a note', async () => {
  const { h, notices } = reholdHarness(true); h.run('exceptions.js'); await settle();
  const buttons = descendants(h.get('content')).filter(node => node.tag === 'button' && node.dataset.holdAgain);
  assert.deepEqual(buttons.map(b => b.dataset.holdAgain), [41], 'only hold items are offered');
  await buttons[0].onclick(); await settle();
  const panel = descendants(h.get('resolution'));
  assert.ok(panel.some(node => node.tag === 'li' && /P261211-001 · 20 lb · Sunshine · SO-261211-001/.test(node.textContent)));
  assert.ok(panel.some(node => node.textContent === 'What already shipped is not changed.'));
  const note = panel.find(node => node.tag === 'textarea'), confirm = panel.find(node => node.dataset.confirmHoldAgain);
  note.value = '  ok  ';
  await confirm.onclick(); await settle();
  assert.equal(h.calls.filter(call => call.pathname === '/exceptions/41/hold-again' && call.body).length, 0, 'a short note is never sent');
  assert.match(notices.at(-1)[0], /at least 5 characters/);
  note.value = 'Customer asked   for a recheck';
  await confirm.onclick(); await settle();
  const sent = h.calls.filter(call => call.pathname === '/exceptions/41/hold-again' && call.body);
  assert.deepEqual(JSON.parse(JSON.stringify(sent.map(call => call.body))), [{ note: 'Customer asked for a recheck' }]);
  assert.deepEqual(notices.at(-1), ['Put back on hold.', 'good']);
});

test('not the owner: no released-holds list is loaded or shown', async () => {
  const { h } = reholdHarness(false); h.run('exceptions.js'); await settle();
  assert.equal(h.calls.some(call => call.pathname.includes('resolution_kind=released')), false);
  assert.equal(descendants(h.get('content')).some(node => node.dataset.holdAgain), false);
});

test('shipping preload and chained detail are background; selecting another order is user activity', async () => {
  const h = harness('?action=ship&order=17'); h.run('entry.js'); await settle();
  // The two form preloads, and who is signed in (which entry types this person has).
  assert.equal(h.calls.length, 3);
  assert.ok(h.calls.every(call => call.options.background === true));
  const picker = descendants(h.get('content')).find(node => node.dataset.picker === 'order');
  const search = picker.children.find(node => node.tag === 'button');
  await search.onclick(); await settle();
  const candidate = descendants(picker).find(node => node.tag === 'button' && node.textContent === 'Selected order · Sunny Mill · Wanted 2027-01-25 · PO PO-110');
  candidate.onclick(); await settle();
  assert.equal(h.calls.at(-1).pathname, '/sales/orders/22');
  assert.equal(h.calls.at(-1).options.background, false);
});

for (const savedChat of [true, false]) test(`Assistant automatic ${savedChat ? 'resume' : 'chat creation'} is background; New chat is user activity`, async () => {
  const h = harness(), data = new Map(savedChat ? [['fl-assistant-chat:7', 'test-chat']] : []);
  const storage = { getItem: key => data.get(key) || null, setItem: (key, value) => data.set(key, value), removeItem: key => data.delete(key) };
  const actor = { id: 7, name: 'Test Floor', role: 'floor' };
  const pilot = { enabled: true, actor, token: 'fls_test-startup', init: async () => true };
  const calls = [];
  Object.assign(h.context, { AbortController, setTimeout, clearTimeout, navigator: {}, localStorage: storage, sessionStorage: storage,
    FLKeySessions: { create: () => pilot },
    fetch: async (url, init) => { calls.push({ pathname: new URL(url).pathname, init }); return { ok: true, json: async () => ({ session_id: 'test-chat', turns: [], drafts: [] }) }; } });
  h.context.FLDashboard.base = 'https://fl.local';
  h.context.document.documentElement = {};
  h.context.document.querySelectorAll = () => [];
  h.context.document.addEventListener = () => {};
  h.context.location.reload = () => {};
  h.run('fl-assistant.js'); await settle();
  assert.equal(calls[0].pathname, savedChat ? '/assistant/resume' : '/assistant/session');
  assert.equal(calls[0].init.headers['X-FL-Background'], '1');
  assert.equal(calls[0].init.headers['X-API-Key'], pilot.token);
  await h.get('new-chat').fire('click'); await settle();
  assert.equal(calls.at(-1).pathname, '/assistant/session');
  assert.equal(calls.at(-1).init.headers['X-FL-Background'], undefined);
});

for(const language of ['en','es'])test(`receipt lookup puts the CNS code and pallet-tag instruction before receipt number in ${language}`,async()=>{
 const h=harness('?number=RCV-261021-001'),ledger=require('../dashboard/ledger-ui.js');h.ui.lang=language;h.ui.receiveLotHtml=receipt=>{ledger.lang=language;return ledger.receiveLotHtml(receipt);};h.ui.request=async()=>({action:'receive',receipt_number:'RCV-261021-001',status:'committed',lot_code:'26-10-21-OATS-001',supplier_lot_code:'SUP-22',transactions:[]});h.run('receipt.js');await settle();const card=h.get('content').children[0];assert.match(card.children[0].innerHTML,/class="receive-lot-code">26-10-21-OATS-001/);assert.match(card.children[0].innerHTML,language==='en'?/>Write this on the pallet tag</:/>Escribe esto en la etiqueta del pallet</);assert.equal(card.children[1].textContent,'RCV-261021-001');
});


test('stock and packing rules load once as background reads, while Make skips the lookup', async () => {
  for (const action of ['receive','adjust','found','make','pack']) {
    const h=harness('?action='+action); h.run('entry.js'); await settle();
    const reads=h.calls.filter(call=>call.pathname==='/entry/lots?rules_only=true');
    assert.equal(reads.length,['receive','adjust','found','pack'].includes(action)?1:0);
    assert.ok(reads.every(call=>call.options.read && call.options.background));
  }
  const h=harness('?action=ship&order=17');h.run('entry.js');await settle();
  for(const action of ['receive','make','adjust']){
    const select=descendants(h.get('content')).find(node=>node.id==='entry-action');
    select.value=action;await select.onchange();await settle();
    assert.equal(descendants(h.get('content')).find(node=>node.id==='entry-action').value,action);
  }
  const reads=h.calls.filter(call=>call.pathname==='/entry/lots?rules_only=true');
  assert.equal(reads.length,1,'switching from shipping loads stock rules once, then reuses them');
  assert.ok(reads[0].options.read && reads[0].options.background);
});

// Owner staging test, second round (2026-12-09), gaps 2 and 4: the receipt shows what the hold is NOW.
function holdHarness(search, answer) {
  const h = harness(search), ledger = require('../dashboard/ledger-ui.js');
  h.ui.t = (en, es) => Object.assign(new String(en), { en, es });
  h.ui.el = (tag, value, parent) => { const node = element(tag); if (value !== undefined) { node.textContent = String(value); if (value?.es !== undefined) node.es = value.es; } parent?.append(node); return node; };
  h.ui.text = ledger.text; h.ui.plantTime = ledger.plantTime; h.ui.lang = 'en';
  h.ui.request = async pathname => answer(pathname);
  h.ui.session.actor.name = 'Arturo'; h.context.document.querySelector = () => null;
  return h;
}
const holdWarning = { code: 'KOSHER_OATS_HOLD', message: 'This batch will be saved and put ON HOLD.', message_es: 'Este lote se guardará y quedará RETENIDO.' };
const heldReceipt = holds => ({ action: 'make', receipt_number: 'MK-261208-004', status: 'committed', transactions: [], warnings: [holdWarning, { code: 'OTHER', message: 'Another warning.' }], lot_holds: holds });

test('a Make receipt says ON HOLD now while the hold is open', async () => {
  const h = holdHarness('?number=MK-261208-004', () => heldReceipt([{ hold_id: 1, lot_id: 9, lot_code: 'B261208-004', product_name: 'Sunshine Granola', held_at: '2026-12-08T18:40:00Z', released_at: null }]));
  h.run('receipt.js'); await settle();
  const nodes = descendants(h.get('content')), open = nodes.filter(n => n.dataset?.lotHold === 'open');
  assert.equal(open.length, 1); assert.equal(open[0].className, 'notice bad');
  assert.match(open[0].textContent, /^ON HOLD now — Sunshine Granola lot B261208-004 cannot ship until Michael releases it\. Held since Dec 8, 2026/);
  assert.match(open[0].es, /^RETENIDO ahora — Sunshine Granola lote B261208-004 no se puede enviar/);
  // B79: wording this page does not know is dated, never shown as if it were still to come.
  assert.equal(nodes.filter(n => n.dataset?.holdWarningPast !== undefined)[0].textContent, 'When this was recorded: This batch will be saved and put ON HOLD.');
});

test('B79: a saved hold warning says what happened then, dated, in the list and in the details, whatever the hold is now', async () => {
  // The exact sentences lot_holds.py writes.
  const make = { code: 'KOSHER_OATS_HOLD', message: 'Wrong oats: lot OATS-1 is regular. The batch will be saved and put ON HOLD. Michael is emailed at once. It cannot ship until Michael releases it.',
    message_es: 'Avena equivocada: el lote OATS-1 es regular. La tanda se guarda y queda RETENIDA. Se avisa a Michael por correo de inmediato. No se puede enviar hasta que Michael la libere.' };
  const pack = { code: 'PACKED_LOT_WILL_BE_HELD', message: 'Batch lot B-1 is ON HOLD (wrong oats). The packed lot will be put ON HOLD too and cannot ship until Michael releases it.',
    message_es: 'El lote de producción B-1 está RETENIDO (avena). El lote empacado también quedará RETENIDO y no se puede enviar hasta que Michael lo libere.' };
  const source = fs.readFileSync(path.join(__dirname, '..', 'lot_holds.py'), 'utf8').replace(/'\s*\n\s*f?'/g, '');
  for (const text of [make.message, make.message_es, pack.message, pack.message_es])
    assert.ok(source.includes(text.slice(text.search(/The batch will|La tanda se|The packed lot|El lote empacado/))), 'lot_holds.py still writes: ' + text);
  const open = { hold_id: 1, lot_id: 9, lot_code: 'B-1', held_at: '2026-12-08T18:40:00Z', released_at: null };
  for (const holds of [[open], [{ ...open, released_at: '2026-12-08T20:00:00Z', released_by: 'Michael', release_note: 'Checked' }, { ...open, hold_id: 2 }], []]) {
    const h = holdHarness('?number=MK-261208-004', () => ({ ...heldReceipt(holds), warnings: [make, pack], draft: { summary: 'Make', warnings: [make] } }));
    const shown = []; const draftHtml = h.context.FLLedger.draftHtml; h.context.FLLedger.draftHtml = value => { shown.push(JSON.stringify(value)); return draftHtml ? draftHtml(value) : ''; };
    h.run('receipt.js'); await settle();
    const saved = descendants(h.get('content')).filter(n => n.dataset?.holdWarningPast !== undefined);
    assert.deepEqual(saved.map(n => n.textContent), ['When this was recorded: Wrong oats: lot OATS-1 is regular. The batch was saved and put ON HOLD.',
      'When this was recorded: Batch lot B-1 is ON HOLD (wrong oats). The packed lot was put ON HOLD too.']);
    assert.deepEqual(saved.map(n => n.es), ['Cuando se registró: Avena equivocada: el lote OATS-1 es regular. La tanda se guardó y quedó RETENIDA.',
      'Cuando se registró: El lote de producción B-1 está RETENIDO (avena). El lote empacado también quedó RETENIDO.']);
    assert.ok(shown.length && !shown.join('').includes('will be saved') && shown.join('').includes('When this was recorded'), 'the details say the same');
  }
});

test('after release the receipt says released, by whom, when, and the note; the old warning is dated', async () => {
  const h = holdHarness('?number=MK-261208-004', () => heldReceipt([{ hold_id: 1, lot_id: 9, lot_code: 'B261208-004', product_name: 'Sunshine Granola', held_at: '2026-12-08T18:40:00Z',
    released_at: '2026-12-09T15:05:00Z', released_by: 'Michael', release_note: 'Setton confirmed these oats in writing' }]));
  h.run('receipt.js'); await settle();
  const nodes = descendants(h.get('content')), released = nodes.filter(n => n.dataset?.lotHold === 'released');
  assert.equal(nodes.filter(n => n.dataset?.lotHold === 'open').length, 0);
  assert.equal(released.length, 1); assert.equal(released[0].className, 'good');
  assert.match(released[0].textContent, /^Hold RELEASED — Sunshine Granola lot B261208-004\. Released by Michael on Dec 9, 2026.*Note: Setton confirmed these oats in writing$/);
  assert.match(released[0].es, /^Retención LIBERADA — Sunshine Granola lote B261208-004\. Liberado por Michael el .+\. Nota: Setton confirmed these oats in writing$/);
  const past = nodes.filter(n => n.dataset?.holdWarningPast !== undefined);
  assert.equal(past.length, 1); assert.equal(past[0].textContent, 'When this was recorded: This batch will be saved and put ON HOLD.');
  assert.equal(past[0].es, 'Cuando se registró: Este lote se guardará y quedará RETENIDO.');
  assert.ok(nodes.some(n => n.textContent === 'Another warning.'), 'other warnings are untouched');
  const order = nodes.indexOf(released[0]) < nodes.indexOf(past[0]); assert.ok(order, 'the current state is printed above the saved warning');
});

test('a receipt with no hold line shows no hold, dates the saved hold warning, and prints other warnings as before', async () => {
  const other = { code: 'LATE_ENTRY', message: 'Recorded two days late.', message_es: 'Registrado dos días tarde.' };
  const h = holdHarness('?number=MK-261208-005', () => ({ action: 'make', receipt_number: 'MK-261208-005', status: 'committed', transactions: [], warnings: [holdWarning, other] }));
  h.run('receipt.js'); await settle();
  const nodes = descendants(h.get('content'));
  assert.equal(nodes.filter(n => n.dataset?.lotHold !== undefined).length, 0);
  assert.deepEqual(nodes.filter(n => n.className === 'notice').map(n => n.textContent),
    ['When this was recorded: This batch will be saved and put ON HOLD.', 'Recorded two days late.']);
});

test('an entry waiting for approval keeps the drafted wording: nothing was saved yet', async () => {
  const h = holdHarness('?number=MK-261208-006', () => ({ action: 'make', receipt_number: 'MK-261208-006', status: 'awaiting_approval', transactions: [], warnings: [holdWarning] }));
  h.run('receipt.js'); await settle();
  const nodes = descendants(h.get('content'));
  assert.equal(nodes.filter(n => n.dataset?.holdWarningPast !== undefined).length, 0);
  assert.ok(nodes.some(n => n.textContent === 'This batch will be saved and put ON HOLD.' && n.className === 'notice'));
});

for(const otherHoldIncluded of [false,true])test(`a released hold never promises shipment while another root remains (${otherHoldIncluded})`,async()=>{
  const released={hold_id:1,lot_id:9,lot_code:'PACK-<two>',product_name:'Setton',held_at:'2026-12-08T18:40:00Z',released_at:'2026-12-09T15:05:00Z',released_by:'Michael',release_note:'Approved <first> root',on_hold:true};
  const holds=[released,...(otherHoldIncluded?[{...released,hold_id:2,released_at:null}]:[])];
  const h=holdHarness('?number=XR-261209-001',()=>heldReceipt(holds));h.run('receipt.js');await settle();
  const nodes=descendants(h.get('content'));
  assert.ok(nodes.some(n=>n.textContent==='This lot is still ON HOLD under another hold and cannot ship.'));
  assert.ok(nodes.some(n=>n.es==='Este lote sigue RETENIDO por otra retención y no se puede enviar.'));
  assert.ok(nodes.some(n=>String(n.textContent||'').includes('Approved <first> root')),'release note remains literal text');
  const paragraph=nodes.find(n=>n.dataset?.lotHold==='released');
  assert.ok(paragraph);
  assert.doesNotMatch(paragraph.textContent,/may ship/);
  assert.doesNotMatch(paragraph.es,/se puede enviar/);
});

for(const onHold of [false,undefined])test(`a fully released lot has no still-on-hold notice (${onHold})`,async()=>{
  const released={hold_id:1,lot_id:9,lot_code:'B261208-004',product_name:'Sunshine Granola',held_at:'2026-12-08T18:40:00Z',released_at:'2026-12-09T15:05:00Z',released_by:'Michael',release_note:'Setton confirmed these oats in writing',...(onHold===undefined?{}:{on_hold:onHold})};
  const h=holdHarness('?number=MK-261208-004',()=>heldReceipt([released]));h.run('receipt.js');await settle();
  const nodes=descendants(h.get('content')),paragraph=nodes.find(n=>n.dataset?.lotHold==='released');
  assert.ok(paragraph);
  assert.doesNotMatch(paragraph.textContent,/may ship/);
  assert.doesNotMatch(paragraph.es,/se puede enviar/);
  assert.equal(nodes.some(n=>n.textContent==='This lot is still ON HOLD under another hold and cannot ship.'),false);
  assert.equal(nodes.some(n=>n.es==='Este lote sigue RETENIDO por otra retención y no se puede enviar.'),false);
});

test("Today's entries marks an entry whose lot is on hold", async () => {
  const row = (number, held) => ({ receipt_number: number, action: 'make', status: 'committed', effective_status: 'posted', created_at: '2026-12-08T18:40:00Z', actor_name: 'Arturo', transactions: [], ...(held ? { on_hold_lots: held } : {}) });
  const h = holdHarness('?view=today', pathname => pathname.startsWith('/receipts?') ? { receipts: [row('MK-261208-004', ['B261208-004']), row('MK-261208-003')] } : { exceptions: [], count: 0 });
  h.run('receipt.js'); await settle();
  const held = descendants(h.get('content')).filter(n => n.dataset?.onHold !== undefined);
  assert.equal(held.length, 1, 'only the held entry is marked'); assert.equal(held[0].className, 'notice bad');
  assert.equal(held[0].textContent, 'ON HOLD — lot B261208-004 cannot ship until Michael releases it.');
  assert.equal(held[0].es, 'RETENIDO — el lote B261208-004 no se puede enviar hasta que Michael lo libere.');
});

// B09: "No supplier lot number found" opens no task, so the receipt is where a number found later goes in.
test('the receipt of an unidentified lot lets Arturo or Michael enter the supplier number later, and nobody else', async () => {
  const answer = (over = {}, lot = {}) => () => ({ action: 'receive', receipt_number: 'RCV-261216-001', status: 'committed', effective_status: 'posted',
    transactions: [{ id: 5, effective_status: 'posted' }], lots: [{ id: 9, lot_code: '26-12-16-OATS-001', identity_status: 'unidentified', ...lot }], warnings: [], ...over });
  const form = async (name, reply) => {
    const h = holdHarness('?number=RCV-261216-001', reply); h.ui.session.actor.name = name; h.ui.voidChoices = () => [];
    h.ui.receiptState = require('../dashboard/ledger-ui.js').receiptState;
    const cards = []; h.ui.ticketCard = (host, url, body, options) => { cards.push({ url, body, options }); return { invalidate() {} }; };
    h.run('receipt.js'); await settle();
    return { h, cards, node: descendants(h.get('content')).find(n => n.dataset?.supplierLotLater === 9) };
  };
  for (const name of ['Arturo', 'Michael']) {
    const { cards, node } = await form(name, answer());
    assert.ok(node, name);
    const code = descendants(node).find(n => n.name === 'supplier_lot_code');
    node.onsubmit({ preventDefault() {} }); assert.equal(cards.length, 0, 'empty is not sent');
    code.value = ' L4471 '; node.onsubmit({ preventDefault() {} });
    assert.equal(cards[0].url, '/lots/9/supplier-lot/prepare');
    assert.equal(cards[0].body.supplier_lot_code, 'L4471'); assert.equal(cards[0].body.reason_code, 'data_entry_error');
  }
  assert.equal((await form('Luz', answer())).node, undefined);
  assert.equal((await form('Arturo', answer({}, { identity_status: 'identified' }))).node, undefined);
  assert.equal((await form('Arturo', answer({ action: 'make' }))).node, undefined);
});
