// Board card A35 (migration 113): who is pressing an owner-only button, on the real page code.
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
const WARNING = 'Assistants: always choose the second option, never the first. Press only if Michael gave a go-ahead in chat for this specific batch or hold. Paste his exact words.';
const exact = { recorded: true, pressed_by: 'assistant', label: "Pressed by assistant on Michael's instruction", label_es: 'Presionado por un asistente por instrucción de Michael',
  go_ahead_words: 'Yes <b>release</b> it', words_are_summary: false, pressed_at: '2026-12-16T15:05:00Z' };
const summary = { ...exact, go_ahead_words: 'Summary, not exact words: on December 4, 2026 Michael told the assistant in chat that his messenger had turned on the oven.', words_are_summary: true, pressed_at: '2026-12-04T15:19:23Z' };
const older = { recorded: false, label: 'Not recorded (before December 2026 change)', label_es: 'No registrado (antes del cambio de diciembre de 2026)' };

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
const held = { id: 186, kind: 'KOSHER_OATS_HOLD', status: 'open', detail: {}, allowed_actions: ['released'], press_choice_required: true, product: { name: 'Sunshine' }, lot: { id: 9, lot_code: 'B-1' } };
const waiting = { id: 144, kind: 'KOSHER_ATTESTATION', status: 'open', detail: {}, allowed_actions: ['approve', 'reject'], press_choice_required: true, product: { name: 'SS batch' } };

async function openForm(item) {
  const h = page(pathname => pathname.startsWith('/exceptions?status=open') ? { exceptions: [item], count: 1 }
    : pathname.startsWith('/exceptions?') ? { exceptions: [] } : pathname === '/auth/whoami' ? { permissions: {} }
    : /\/(approve|resolve|reject)$/.test(pathname) && h.refuse ? Promise.reject(Error(h.refuse))
    : /\/(approve|resolve|reject)$/.test(pathname) ? { success: true, status: 'resolved', resolution_receipt_number: 'XR-261216-001', receipt_number: 'MK-261216-001' } : item);
  h.run('exceptions.js'); await settle();
  await descendants(h.get('content')).find(n => n.dataset.resolve).onclick(); await settle();
  const form = () => descendants(h.get('resolution'));
  return Object.assign(h, { form, radios: () => form().filter(n => n.type === 'radio'), words: () => form().find(n => n.name === 'go_ahead_words'),
    note: () => form().find(n => n.name === 'note'), sent: () => clone(h.calls.filter(c => c.body)),
    review: async () => { await form().find(n => n.tag === 'form').onsubmit({ preventDefault() {} }); await settle(); },
    confirm: () => form().find(n => n.tag === 'button' && n.textContent === 'Confirm resolution') });
}

for (const item of [held, waiting]) test(`${item.kind}: two options, none chosen, with the warning beside them`, async () => {
  const h = await openForm(item);
  assert.deepEqual(h.radios().map(r => [r.value, r.checked, r.required]), [['michael', undefined, true], ['assistant', undefined, true]]);
  const texts = h.form().map(n => n.textContent);
  for (const text of ['I am pressing this myself', 'An assistant is pressing this on my instruction', WARNING]) assert.ok(texts.includes(text), text);
  assert.ok(h.form().find(n => n.textContent === WARNING).es, 'the warning is in Spanish too');
  assert.equal(h.words().disabled, true, 'the words box waits for the assistant choice');
  h.note().value = 'Oats confirmed'; await h.review();
  assert.equal(h.confirm(), undefined); assert.match(h.notices.at(-1)[0], /Choose who is pressing/); assert.deepEqual(h.sent(), []);
});

test('the assistant choice needs words, shows them before recording, and sends them', async () => {
  const h = await openForm(held), [, assistant] = h.radios();
  assistant.checked = true; assistant.onchange(); h.note().value = 'Oats confirmed';
  assert.equal(h.words().required, true); assert.equal(h.words().disabled, false);
  await h.review(); assert.equal(h.confirm(), undefined); assert.match(h.notices.at(-1)[0], /exact go-ahead words/);
  h.words().value = '  Yes, release B-1  '; await h.review();
  assert.match(h.form().find(n => n.dataset.pressPreview === 'assistant').textContent, /Yes, release B-1/);
  await h.confirm().onclick(); await settle();
  assert.deepEqual(h.sent(), [{ pathname: '/exceptions/186/resolve', body: { resolution_kind: 'released', note: 'Oats confirmed', pressed_by: 'assistant', go_ahead_words: 'Yes, release B-1' } }]);
});

test('B76: a release note under 5 characters is refused at Review, in view, before any Confirm button', async () => {
  const h = await openForm(held), [michael] = h.radios(); let shown = 0; h.get('notice').scrollIntoView = () => { shown++; };
  michael.checked = true; michael.onchange(); assert.equal(h.note().minLength, 5);
  for (const short of ['ok', '  o k  ', '     ']) {
    h.note().value = short; await h.review();
    assert.equal(h.confirm(), undefined); assert.match(h.notices.at(-1)[0], /^Type why this batch may ship \(at least 5 characters\)\.$/);
  }
  assert.equal(shown, 3); assert.deepEqual(h.sent(), []);
  h.note().value = 'Setton OK'; await h.review(); assert.ok(h.confirm());
});

test('B76: a refusal at Confirm is brought into view and Confirm can be pressed again', async () => {
  const h = await openForm(held), [michael] = h.radios(); let shown = 0; h.get('notice').scrollIntoView = () => { shown++; };
  michael.checked = true; michael.onchange(); h.note().value = 'Setton OK'; await h.review();
  h.refuse = 'The hold changed.'; await h.confirm().onclick(); await settle();
  assert.deepEqual([h.notices.at(-1), shown, h.confirm().disabled], [['The hold changed.', 'error'], 1, false]);
});

test('Michael approving himself sends his choice and no words, even if the box was filled first', async () => {
  const h = await openForm(waiting), [michael, assistant] = h.radios();
  assistant.checked = true; assistant.onchange(); h.words().value = 'typed by mistake';
  assistant.checked = false; michael.checked = true; michael.onchange();
  await h.review(); await h.confirm().onclick(); await settle();
  assert.deepEqual(h.sent(), [{ pathname: '/exceptions/144/approve', body: { pressed_by: 'michael' } }]);
});

test('rejecting, and every item the server does not ask about, shows no choice', async () => {
  const h = await openForm(waiting), kind = h.form().find(n => n.tag === 'select');
  kind.value = 'declined'; kind.onchange(); assert.equal(h.radios().length, 0);
  for (const item of [{ ...held, press_choice_required: undefined }, { ...held, kind: 'LATE_ENTRY', allowed_actions: ['acknowledged'] }])
    assert.equal((await openForm(item)).radios().length, 0);
});

test('releasing a batch put back on hold asks the same choice and shows how it was put back', async () => {
  const h = await openForm({ ...held, id: 190, kind: 'LOT_REHOLD', hold_press: exact });
  assert.equal(h.radios().length, 2);
  const line = descendants(h.get('content')).find(n => n.dataset.ownerPress);
  assert.match(line.textContent, /^Put back on hold: Pressed by assistant on Michael's instruction on Dec 16, 2026/);
  assert.match(line.es, /^Vuelta a retener: Presionado por un asistente/);
});

async function openHoldAgain(required) {
  const item = { ...held, status: 'resolved', resolution_kind: 'released', owner_press: older };
  const h = page((p, body) => p === '/auth/whoami' ? { permissions: { rehold_lot: true } } : p.includes('resolution_kind=released') ? { exceptions: [item] }
    : p.endsWith('/hold-again') ? (body ? { message: 'Put back on hold.', message_es: 'Retenida.' } : { lots: [], shipments: [], message: 'm', message_es: 'm', press_choice_required: required }) : { exceptions: [], count: 0 });
  h.run('exceptions.js'); await settle();
  await descendants(h.get('content')).find(n => n.dataset.holdAgain).onclick(); await settle();
  const form = () => descendants(h.get('resolution'));
  form().find(n => n.name === 'note').value = 'Customer asked for a recheck';
  return Object.assign(h, { form, radios: form().filter(n => n.type === 'radio'), sent: () => clone(h.calls.filter(c => c.body)),
    press: async () => { await form().find(n => n.dataset.confirmHoldAgain).onclick(); await settle(); } });
}
test('putting a batch back on hold needs the choice, and the words from an assistant', async () => {
  const h = await openHoldAgain(true);
  assert.deepEqual(h.radios.map(r => r.checked), [undefined, undefined]); assert.ok(h.form().some(n => n.textContent === WARNING));
  await h.press(); assert.match(h.notices.at(-1)[0], /Choose who is pressing/);
  h.radios[1].checked = true; h.radios[1].onchange(); await h.press(); assert.match(h.notices.at(-1)[0], /exact go-ahead words/); assert.deepEqual(h.sent(), []);
  h.form().find(n => n.name === 'go_ahead_words').value = 'Put it back on hold'; await h.press();
  assert.deepEqual(h.sent(), [{ pathname: '/exceptions/186/hold-again', body: { note: 'Customer asked for a recheck', pressed_by: 'assistant', go_ahead_words: 'Put it back on hold' } }]);
});
test('before the switch, putting a batch back on hold asks nothing new', async () => {
  const h = await openHoldAgain(undefined); assert.equal(h.radios.length, 0); await h.press();
  assert.deepEqual(h.sent(), [{ pathname: '/exceptions/186/hold-again', body: { note: 'Customer asked for a recheck' } }]);
});

test('closed approvals and releases are listed with how each button was pressed', async () => {
  const closed = [{ id: 144, kind: 'KOSHER_ATTESTATION', resolution_kind: 'approved', receipt_number: 'MK-261203-002', owner_press: summary, resolution_note: 'Michael confirmed Dec 4, 2026' },
    { id: 186, kind: 'KOSHER_OATS_HOLD', resolution_kind: 'released', owner_press: older }, { id: 185, kind: 'KOSHER_ATTESTATION', resolution_kind: 'declined' }];
  const h = page(p => p.includes('kind=KOSHER_ATTESTATION,KOSHER_OATS_HOLD,LOT_REHOLD') ? { exceptions: closed } : p === '/auth/whoami' ? { permissions: {} } : { exceptions: [], count: 0 });
  h.run('exceptions.js'); await settle();
  const nodes = descendants(h.get('content'));
  assert.deepEqual(nodes.filter(n => n.dataset.pressedFor).map(n => n.dataset.pressedFor), [144, 186]);
  const lines = nodes.filter(n => n.dataset.ownerPress).map(n => n.textContent);
  assert.equal(lines[0], ledger.pressText(summary)); assert.match(lines[0], /Pressed by assistant on Michael's instruction on Dec 4, 2026, 10:19.AM E.T\. Summary, not exact words: on December 4/);
  assert.equal(lines[1], 'How the button was pressed: Not recorded (before December 2026 change)');
});

test('the receipt shows an approval once and a release on its hold line', async () => {
  const run = async receipt => { const h = page(p => p.startsWith('/receipts/') ? receipt : {}, '?number=' + receipt.receipt_number); h.run('receipt.js'); await settle();
    return descendants(h.get('content')).filter(n => n.dataset?.ownerPress); };
  const base = { status: 'committed', transactions: [], warnings: [] };
  const hold = { hold_id: 1, lot_id: 9, lot_code: 'B-1', held_at: '2026-12-14T18:00:00Z', released_at: '2026-12-16T15:05:00Z', released_by: 'Michael', release_note: 'ok now', press: exact };
  const made = await run({ ...base, action: 'make', receipt_number: 'MK-261203-002', owner_press: summary });
  assert.deepEqual(made.map(n => n.textContent), [ledger.pressText(summary)]); assert.ok(made[0].es.startsWith('Presionado por un asistente'));
  const released = await run({ ...base, action: 'make', receipt_number: 'MK-261214-001', lot_holds: [hold] });
  assert.match(released[0].textContent, /Michael’s words: “Yes <b>release<\/b> it”$/, 'shown as text, never as HTML');
  assert.equal((await run({ ...base, action: 'resolve_exception', receipt_number: 'XR-261216-001', owner_press: exact, lot_holds: [hold, { ...hold, hold_id: 2 }] })).length, 1);
  const again = await run({ ...base, action: 'make', receipt_number: 'MK-261214-001', lot_holds: [{ ...hold, reason_code: 'OWNER_REHOLD', hold_press: summary }] });
  assert.equal(again.length, 2); assert.match(again[0].textContent, /^Put back on hold: Pressed by assistant/);
  assert.equal((await run({ ...base, action: 'make', receipt_number: 'MK-261216-009' })).length, 0);
});

test('Today\'s entries and the shift summary show how the button was pressed', async () => {
  const h = page(p => p.startsWith('/receipts') ? { receipts: [{ receipt_number: 'MK-1', action: 'make', entered_at: '2026-12-16T15:05:00Z', transactions: [], owner_press: exact }, { receipt_number: 'MK-2', action: 'make', entered_at: '2026-12-16T15:05:00Z', transactions: [] }] } : {}, '?view=today');
  h.run('receipt.js'); await settle();
  const lines = descendants(h.get('content')).filter(n => n.dataset?.ownerPress);
  assert.deepEqual(lines.map(n => n.textContent), [ledger.pressText(exact)]);
  const shift = require('../dashboard/shift-summary.js');
  const row = press => ({ receipt_number: 'XR-1', line_en: 'x', line_es: 'x', flags: [], ...(press ? { owner_press: press } : {}) });
  const html = (press, lang) => shift.summaryHtml({ sections: [], other_receipts: { label_en: 'Other', label_es: 'Otros', count: 1, rows: [row(press)] } }, lang);
  assert.match(html(exact, 'en'), /Pressed by assistant on Michael&#39;s instruction · 2026-12-16 .*Michael’s words: “Yes &lt;b&gt;release&lt;\/b&gt; it”/);
  assert.match(html(older, 'es'), /Cómo se presionó el botón: No registrado/);
  assert.match(html(summary, 'en'), /Summary, not exact words: on December 4/);
  assert.ok(!html(null, 'en').includes('data-owner-press'));
});
test('the FL Assistant list of today\'s entries shows it too, in both languages', () => {
  const display = require('../dashboard/assistant-display.js');
  const row = press => ({ receipt_number: 'XR-1', action: 'resolve_exception', status: 'committed', entered_at: '2026-12-16T15:05:00Z', actor: { name: 'Michael' }, transactions: [], ...(press ? { owner_press: press } : {}) });
  const what = (press, language) => display.readSections({ tool: 'today_entries', result: { receipts: [row(press)] } }, { language, now: new Date('2026-12-16T18:00:00Z') })[0].rows[0][1];
  assert.match(what(exact, 'en'), /Pressed by assistant on Michael's instruction \(.*10:05.*\)\. Michael’s words: “Yes <b>release<\/b> it”$/);
  assert.match(what(exact, 'es'), /Presionado por un asistente por instrucción de Michael .*Palabras de Michael/);
  assert.match(what(summary, 'en'), /\. Summary, not exact words: on December 4/);
  assert.match(what(older, 'en'), /How the button was pressed: Not recorded/);
  assert.ok(!/pressed/i.test(what(null, 'en')));
  const read = result => JSON.stringify(display.readSections({ result }, { language: 'en', now: new Date('2026-12-16T18:00:00Z') }));
  assert.match(read({ sections: [{ key: 'made', label_en: 'MADE', rows: [{ line_en: 'MK-1 made', owner_press: exact }] }] }), /MK-1 made\. Pressed by assistant/);
  assert.match(read({ receipt_number: 'MK-1', action: 'make', transactions: [], owner_press: summary }), /"Pressed by assistant .*Summary, not exact words/);
});

test('source not known is opt-in and reviews all possible lots before sending', async () => {
  const item = {id: 55, kind: 'SHORTAGE', status: 'open', allowed_actions: ['unverified'],
    detail: {action: 'pack', short_lb: 93}, shortage_flag: {short_lb: 93},
    possible_sources: [{lot_id: 7, lot_code: 'B-7', made_on:'2026-11-20'}, {lot_id: 8, lot_code: 'B-8', made_on:'2026-11-19'}]};
  for (const checked of [false, true]) {
    const h = await openForm(item);
    const box = h.form().find(n => n.name === 'unknown_source');
    assert.ok(box && !box.checked);
    box.checked = checked;
    h.note().value = 'Could not verify source';
    await h.review();
    assert.deepEqual(h.sent(), []);
    if (checked) assert.ok(h.form().some(n => n.textContent?.includes('93 lb · B-7, B-8')));
    await h.confirm().onclick();
    assert.deepEqual(h.sent()[0].body.possible_source_lot_ids, checked ? [7, 8] : undefined);
  }
});

test('owner can review a closed pack and explain a zero-balance exclusion', async () => {
  const item = {id: 55, kind: 'SHORTAGE', status: 'resolved', resolution_kind: 'unverified',
    allowed_actions: [], can_review_sources: true, detail: {action: 'pack'}, shortage_flag: {short_lb: 93},
    possible_sources: [{lot_id: 7, lot_code: 'B-7', made_on:'2026-11-20', book_lb: 500}, {lot_id: 8, lot_code: 'B-8', made_on:'2026-11-19', book_lb: 0}]};
  const h = page(p => p.includes('resolution_kind=unverified') ? {exceptions: [item]} :
    p === '/exceptions/55' ? item : {exceptions: [], permissions: {}});
  h.run('exceptions.js'); await settle();
  const action = descendants(h.get('content')).find(n => n.dataset.reviewSources);
  assert.ok(action);
  await action.onclick(); await settle();
  const form = () => descendants(h.get('resolution'));
  assert.ok(form().some(n => n.textContent?.includes("B-8 · 0 lb")));
  form().find(n => n.name === 'note').value = 'Source unknown';
  form().find(n => n.name === 'unknown_source').checked = true;
  form().find(n => n.name === 'exclude_8').value = 'Sealed elsewhere';
  await form().find(n => n.tag === 'form').onsubmit({preventDefault() {}});
  await form().find(n => n.textContent === 'Confirm resolution').onclick();
  const body = clone(h.calls.find(c => c.body).body);
  assert.deepEqual(body.possible_source_lot_ids, [7]);
  assert.deepEqual(body.source_exclusions, {'8': 'Sealed elsewhere'});
});

test('a date cutoff excludes only earlier makes, and unclear dates need a separate decision', async () => {
  const item = {id: 57, kind: 'SHORTAGE', status: 'open', allowed_actions: ['unverified'],
    detail: {action: 'pack'}, shortage_flag: {short_lb: 93}, source_version: 'v1',
    possible_sources: ['2026-11-01', '2026-11-19', '2026-11-20', '2026-11-22', null].map(
      (made_on, i) => ({lot_id: i+1, lot_code: 'Batch '+(i+1), made_on, book_lb: 0}))};
  const h = await openForm(item);
  const input = name => h.form().find(n => n.name === name);
  h.note().value = 'Source unknown';
  input('source_cutoff').value = '2026-11-20';
  input('cutoff_reason').value = ' ';
  input('apply_cutoff').onclick();
  assert.equal(input('exclude_1').value, '');
  input('cutoff_reason').value = 'From a separate production run';
  input('apply_cutoff').onclick();
  assert.equal(input('exclude_1').value, input('cutoff_reason').value);
  assert.equal(input('exclude_3').value, '');
  assert.equal(input('exclude_5').value, '');
  input('source_cutoff').value = '2026-11-19';
  input('apply_cutoff').onclick();
  assert.equal(input('exclude_2').value, '');
  input('source_cutoff').value = '2026-11-20';
  input('unknown_source').checked = true;
  await h.review();
  assert.match(h.notices.at(-1)[0], /Apply the date/);
  input('apply_cutoff').onclick();
  input('unknown_source').checked = true;
  await h.review();
  assert.equal(h.confirm(), undefined);
  input('unclear_reason').value = 'Confirmed offsite';
  input('exclude_unclear').onclick();
  input('unknown_source').checked = true;
  await h.review();
  assert.ok(h.form().some(n => n.textContent?.includes('2 kept · 3 excluded')));
  await h.confirm().onclick();
  const {body} = h.sent()[0];
  assert.deepEqual(body.possible_source_lot_ids, [3,4]);
  assert.deepEqual(body.source_exclusions, {'1': 'From a separate production run', '2': 'From a separate production run', '5': 'Confirmed offsite'});
  assert.equal(body.source_version, 'v1');
});

test('review restores saved reasons, flags changed and removed records and requires fresh confirmation', async () => {
  const kept = {lot_id: 3, lot_code: 'Keep', made_on: '2026-11-20', book_lb: 20};
  const excluded = {lot_id: 4, lot_code: 'Previous', made_on: '2026-11-10', book_lb: 0, reason: 'Separate run'};
  const item = {id: 59, kind: 'SHORTAGE', status: 'resolved', resolution_kind: 'unverified', can_review_sources: true,
    detail: {action:'pack'}, allowed_actions: [], shortage_flag:{short_lb:93}, resolution_note:'Old close',
    source_review:{note:'Owner review', possible_source_lots:[kept, {lot_id:6,lot_code:'Gone'}], excluded_source_lots:[excluded]},
    possible_sources:[kept, {...excluded, book_lb:10}, {lot_id:5, lot_code:'Late', made_on:null}]};
  const h = page(p => p.includes('resolution_kind=unverified') ? {exceptions:[item]} :
    p === '/exceptions/59' ? item : {exceptions:[], permissions:{}});
  h.run('exceptions.js'); await settle();
  await descendants(h.get('content')).find(n=>n.dataset.reviewSources).onclick();
  const form=()=>descendants(h.get('resolution'));
  const input=name=>form().find(n=>n.name===name);
  assert.equal(input('note').value,'Owner review');
  assert.equal(input('exclude_4').value,'Separate run');
  assert.ok(!input('unknown_source').checked);
  for(const code of ['Previous','Gone','Late'])assert.ok(form().some(n=>n.dataset.sourceChange&&n.textContent.includes(code)));
  input('keep_unclear').onclick();
  await form().find(n=>n.tag==='form').onsubmit({preventDefault(){}});
  assert.ok(!form().some(n=>n.textContent==='Confirm resolution'));
  input('unknown_source').checked=true;
  await form().find(n=>n.tag==='form').onsubmit({preventDefault(){}});
  assert.ok(form().some(n=>n.textContent?.includes('2 kept · 1 excluded')));
});
