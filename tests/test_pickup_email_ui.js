// Review screen for the two customer emails (B47): order-confirmation.js with and without kind=pickup.
// No browser, no API: the page script runs against a small stand-in for the page and for FLLedger.
const test = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const vm = require('node:vm');

const read = file => fs.readFileSync(path.join(__dirname, '../dashboard', file), 'utf8');
function el(tag, text, parent) {
  const n = { tag, textContent: String(text ?? ''), children: [], dataset: {}, style: {}, hidden: false, value: '',
    append(c) { if (typeof c === 'string') n.textContent += c; else n.children.push(c); },
    replaceChildren() { n.children = []; }, setAttribute() {}, reportValidity: () => true };
  if (parent) parent.children.push(n);
  return n;
}
const walk = (node, out = []) => { out.push(node); node.children.forEach(c => walk(c, out)); return out; };
const tick = async () => { for (let i = 0; i < 4; i++) await new Promise(r => setImmediate(r)); };
const view = (over = {}) => ({ order: 'SO-261217-001', preview: 'p'.repeat(64), address: 'customer@example.invalid',
  reply_to: 'desk@example.invalid', subject: 'Subject line', text: 'Body text', enabled: true, ready: true,
  source: null, history: [], uncertain: false, already_sent: false, can_check: false, ...over });

async function open(search, data, lang = 'en') {
  const content = el('div'), notice = el('div'), heading = el('h1', 'Confirmation email'), asked = [], sent = [];
  const document = { title: 'Order confirmation · Factory Ledger', getElementById: id => (id === 'content' ? content : notice),
    querySelector: sel => (sel === 'h1' ? heading : null) };
  const ui = { bind() {}, el, lang, t: (en, es) => (lang === 'es' ? es : en), ready: Promise.resolve(true),
    session: { token: 'x' }, failure(e) { throw e; }, plantTime: () => 'time', relabel() {},
    request: async (p, body) => { if (body) { sent.push([p, JSON.parse(JSON.stringify(body))]); return { delivery: 'sent' }; } asked.push(p); return data; } };
  vm.runInNewContext(read('order-confirmation.js'), { FLLedger: ui, FLDashboard: { writesEnabled: true }, FLOrderDrafts: { original() {} },
    document, location: { search }, window: { addEventListener() {} }, URLSearchParams, Number, JSON, encodeURIComponent, confirm: () => true });
  await tick();
  const nodes = () => walk(content);
  return { heading, document, asked, sent, nodes, text: () => nodes().map(n => n.textContent).join(' | '),
    button: () => nodes().find(n => n.tag === 'button' && n.className === 'primary') };
}

test('the page loads the raised script version and the order page links both emails', () => {
  assert.match(read('order-confirmation.html'), /<script defer src="order-confirmation\.js\?v=3"/);
  const dash = read('dashboard.js');
  assert.match(dash, /href="order-confirmation\.html\?order='/);
  const link = dash.split('\n').findIndex(line => line.includes('order-confirmation.html?kind=pickup&amp;order='));
  assert.ok(link > 0, 'pickup link');
  const rule = dash.split('\n')[link - 1];
  assert.ok(dash.indexOf('const shortWaiting =') < dash.indexOf(rule), 'the waiting mark is read before the link');
  for (const part of ['data.confirmation_available', "orderGrant('update_order_header')", "data.state === 'open'", 'flag.ready', "data.fulfillment !== 'shipped'", '!shortWaiting']) assert.ok(rule.includes(part), part);
  assert.doesNotMatch(read('order-confirmation.js'), /innerHTML|setInterval|setTimeout/);
});

test('without kind the screen is the order confirmation, exactly as before', async () => {
  const p = await open('?order=7', view());
  assert.deepEqual(p.asked, ['/order-confirmations/7']);
  assert.equal(p.heading.textContent, 'Confirmation email');
  assert.equal(p.document.title, 'Confirmation email · Factory Ledger');
  assert.equal(p.button().textContent, 'Send confirmation');
  await p.button().onclick();
  assert.deepEqual(p.sent, [['/order-confirmations/7/send', { address: 'customer@example.invalid', preview: 'p'.repeat(64), confirm_resend: false }]]);
});

test('an unknown kind is the order confirmation too', async () => {
  const p = await open('?order=7&kind=other', view());
  assert.deepEqual(p.asked, ['/order-confirmations/7']);
});

test('kind=pickup changes the title, the button and the routes, in both languages', async () => {
  const p = await open('?kind=pickup&order=7', view());
  assert.deepEqual(p.asked, ['/order-pickup-emails/7']);
  assert.equal(p.heading.textContent, 'Ready for pickup email');
  assert.equal(p.heading.dataset.es, 'Correo de listo para recoger');
  assert.equal(p.document.title, 'Ready for pickup email · Factory Ledger');
  assert.equal(p.button().textContent, 'Send ready for pickup email');
  assert.equal(p.button().disabled, false);
  assert.equal(p.sent.length, 0, 'opening the screen never sends');
  await p.button().onclick();
  assert.deepEqual(p.sent, [['/order-pickup-emails/7/send', { address: 'customer@example.invalid', preview: 'p'.repeat(64), confirm_resend: false }]]);
  const es = await open('?kind=pickup&order=7', view(), 'es');
  assert.equal(es.heading.textContent, 'Correo de listo para recoger');
  assert.equal(es.button().textContent, 'Enviar correo de listo para recoger');
});

test('a pickup email that may not be sent shows the reason and no Send button', async () => {
  const blocked = view({ ready: false, subject: '', text: '', blocked: 'not_ready',
    blocked_message: 'This order is not marked Ready to ship yet.', blocked_message_es: 'Este pedido todavía no está marcado como listo para enviar.' });
  const p = await open('?kind=pickup&order=7', blocked);
  assert.match(p.text(), /not marked Ready to ship yet/);
  assert.equal(p.button(), undefined);
  const es = await open('?kind=pickup&order=7', blocked, 'es');
  assert.match(es.text(), /todavía no está marcado como listo/);
  const old = await open('?order=7', view({ ready: false }));
  assert.match(old.text(), /not cancelled and has products and a date wanted/);
});

test('with the switch off the pickup text shows and Send is disabled', async () => {
  const p = await open('?kind=pickup&order=7', view({ enabled: false }));
  assert.match(p.text(), /Body text/);
  assert.match(p.text(), /Sending is off/);
  assert.equal(p.button().disabled, true);
  await p.button().onclick();
  assert.equal(p.sent.length, 0);
});
