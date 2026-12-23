// Issue 490 item 6: the pages remember the language on that phone or computer until someone
// presses the language button. One key in localStorage ('fl-language') is shared by every page.
const { test } = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs'), os = require('node:os'), path = require('node:path'), http = require('node:http'), vm = require('node:vm');
const root = path.resolve(__dirname, '..');
const read = name => fs.readFileSync(path.join(root, 'dashboard', name), 'utf8');

function store(initial = {}) {
  const data = { ...initial };
  return { data, getItem: key => (key in data ? data[key] : null), setItem: (key, value) => { data[key] = String(value); } };
}
const refused = { getItem() { throw new Error('SecurityError'); }, setItem() { throw new Error('SecurityError'); } };
// The real ledger-ui.js, loaded the way a page loads it, with the storage the test gives it.
function ledger({ local, session } = {}) {
  const node = () => ({ children: [], dataset: {}, append() {}, replaceChildren() {} });
  const document = { documentElement: {}, createElement: node, createTextNode: value => ({ nodeValue: value }), getElementById: () => node(), querySelectorAll: () => [] };
  const window = { document, fetch() {}, FLDashboard: { base: 'http://127.0.0.1', ready: Promise.resolve(false), accessMessage: () => '' } };
  const context = { window, document, FLKeySessions: { create: () => ({ clear() {} }) }, setTimeout, clearTimeout };
  if (local) context.localStorage = local;
  if (session) { context.sessionStorage = session; window.sessionStorage = session; }
  vm.runInNewContext(read('ledger-ui.js'), context);
  return window.FLLedger;
}

test('a device that never chose starts in English, as before', () => {
  assert.equal(ledger({ local: store(), session: store() }).lang, 'en');
});
test('the language chosen on this device is used in a new tab (nothing in the tab yet)', () => {
  assert.equal(ledger({ local: store({ 'fl-language': 'es' }), session: store() }).lang, 'es');
});
test('the device language wins over what an older tab still holds', () => {
  assert.equal(ledger({ local: store({ 'fl-language': 'en' }), session: store({ 'fl-ledger-language': 'es' }) }).lang, 'en');
});
test('a tab opened before this change keeps its own language until someone chooses', () => {
  assert.equal(ledger({ local: store(), session: store({ 'fl-ledger-language': 'es' }) }).lang, 'es');
});
test('anything other than en or es is passed over, and the next place is still asked', () => {
  assert.equal(ledger({ local: store({ 'fl-language': 'fr' }), session: store({ 'fl-ledger-language': '' }) }).lang, 'en');
  assert.equal(ledger({ local: store({ 'fl-language': 'fr' }), session: store({ 'fl-ledger-language': 'es' }) }).lang, 'es', 'a bad device value does not hide the tab\'s own choice');
  assert.equal(ledger({ local: store({ 'fl-language': 'es' }), session: store({ 'fl-ledger-language': 'fr' }) }).lang, 'es');
});
test('choosing a language is kept for the device and for the tab', () => {
  const local = store(), session = store(), ui = ledger({ local, session });
  ui.rememberLanguage('es');
  assert.deepEqual(local.data, { 'fl-language': 'es' }); assert.deepEqual(session.data, { 'fl-ledger-language': 'es' });
  assert.equal(ledger({ local, session: store() }).lang, 'es', 'the next tab starts in it');
});
test('storage that refuses every call, or is missing, never makes the language code throw: English, and the tab still remembers when it can', () => {
  assert.equal(ledger({ local: refused, session: refused }).lang, 'en');
  assert.equal(ledger({}).lang, 'en', 'no storage at all');
  const session = store(), ui = ledger({ local: refused, session });
  assert.doesNotThrow(() => ui.rememberLanguage('es')); assert.deepEqual(session.data, { 'fl-ledger-language': 'es' });
  assert.equal(ledger({ local: refused, session }).lang, 'es');
  assert.doesNotThrow(() => ledger({ local: refused, session: refused }).rememberLanguage('es'));
});
test('the language button of every page goes through the shared key, and no page reads storage unguarded for it', () => {
  assert.match(read('ledger-ui.js'), /getElementById\('language'\)\.onclick=\(\)=>\{api\.lang=api\.lang==='en'\?'es':'en';api\.rememberLanguage\(api\.lang\);/);
  assert.match(read('fl-assistant.js'), /\$\('language'\)\.addEventListener\('click', \(\) => \{ language = language === 'en' \? 'es' : 'en'; rememberLanguage\(language, true\);/);
  assert.match(read('shift-summary.js'), /\$\('language'\)\.addEventListener\('click', \(\) => \{ language = language === 'en' \? 'es' : 'en'; rememberLanguage\(language\);/);
  for (const name of ['ledger-ui.js', 'fl-assistant.js', 'shift-summary.js', 'so-list-actions.js']) {
    const source = read(name);
    assert.ok(source.includes("'fl-language'"), name + ' uses the shared key');
    for (const line of source.split('\n')) if (/(fl-language|fl-ledger-language|fl-assistant-language|fl-shift-language)/.test(line) && /Storage\.(getItem|setItem)/.test(line)) assert.match(line, /try\s*\{/, name + ': ' + line.trim().slice(0, 80));
  }
});

test('real browser: a language chosen on one page is the language of every page in a new tab, until changed; odd and refused storage', { timeout: 120000 }, async () => {
  let chromium;
  try { ({ chromium } = require(process.env.PLAYWRIGHT_MODULE || 'playwright')); } catch (e) { assert.fail('playwright is required: ' + e.message); }
  const site = path.join(root, 'dashboard');
  const server = http.createServer((req, res) => {
    const file = path.join(site, decodeURIComponent(new URL(req.url, 'http://x').pathname));
    if (!file.startsWith(site) || !fs.existsSync(file) || fs.statSync(file).isDirectory()) { res.writeHead(404); res.end('not found'); return; }
    const type = file.endsWith('.html') ? 'text/html' : file.endsWith('.js') ? 'text/javascript' : file.endsWith('.css') ? 'text/css' : 'application/octet-stream';
    res.writeHead(200, { 'Content-Type': type, 'Cache-Control': 'no-store' }); res.end(fs.readFileSync(file));
  });
  await new Promise(resolve => server.listen(0, '127.0.0.1', resolve));
  const origin = 'http://127.0.0.1:' + server.address().port;
  const browser = await chromium.launch({ channel: process.env.PLAYWRIGHT_CHANNEL || 'chrome', headless: true });
  const LEDGER = ['entry.html?action=receive', 'entry.html?action=ship', 'office.html', 'receipt.html', 'exceptions.html', 'pallets.html', 'notices.html'];
  const OWN = ['shift-summary.html', 'fl-assistant.html'];
  try {
    // Only the pages themselves are served: FL is never reached.
    // A name is already chosen on the device (the four-name screen covers the page until one is), except where the test says otherwise.
    async function device(init, { named = true } = {}) {
      const context = await browser.newContext({ viewport: { width: 390, height: 844 } });
      if (named) await context.addInitScript(() => localStorage.setItem('fl-person', JSON.stringify({ display_name: 'Arturo' })));
      if (init) await context.addInitScript(init);
      await context.route('**/*', r => new URL(r.request().url()).origin === origin ? r.continue() : r.abort());
      const errors = [];
      async function tab(name) {
        const page = await context.newPage(); page.on('pageerror', e => errors.push(name + ': ' + e.message));
        await page.goto(origin + '/' + name); await page.waitForFunction(() => /^(EN|ES)$/.test(document.getElementById('language')?.textContent || ''));
        return page;
      }
      const shows = async page => [await page.evaluate(() => document.documentElement.lang), await page.locator('#language').textContent()];
      return { context, errors, tab, shows };
    }

    const d = await device();
    // Never chose: every page starts in English, as today.
    for (const name of [...LEDGER, ...OWN]) { const page = await d.tab(name); assert.deepEqual(await d.shows(page), ['en', 'ES'], name); await page.close(); }
    // Spanish chosen on Receive...
    const receive = await d.tab('entry.html?action=receive');
    await receive.locator('#language').click();
    assert.deepEqual(await d.shows(receive), ['es', 'EN']);
    assert.equal(await receive.evaluate(() => localStorage.getItem('fl-language')), 'es');
    // ...is the language of every page opened in a new tab, the Assistant and the shift summary too.
    for (const name of [...LEDGER, ...OWN]) { const page = await d.tab(name); assert.deepEqual(await d.shows(page), ['es', 'EN'], name + ' in a new tab'); await page.close(); }
    // The button is where it was and one press switches back, from any page, for all of them.
    for (const [from, want] of [['shift-summary.html', 'en'], ['fl-assistant.html', 'es'], ['office.html', 'en']]) {
      const page = await d.tab(from); await page.locator('#language').click();
      assert.equal((await d.shows(page))[0], want, from);
      for (const name of ['entry.html?action=ship', 'shift-summary.html', 'fl-assistant.html']) { const next = await d.tab(name); assert.equal((await d.shows(next))[0], want, name + ' after ' + from); await next.close(); }
      await page.close();
    }
    assert.deepEqual(d.errors, []);
    await d.context.close();

    // A device that had chosen Spanish only on the Assistant or the shift summary before this change keeps that there.
    const old = await device(() => { if (!localStorage.getItem('fl-language')) { localStorage.setItem('fl-assistant-language', 'es'); localStorage.setItem('fl-shift-language', 'es'); } });
    for (const name of OWN) { const page = await old.tab(name); assert.deepEqual(await old.shows(page), ['es', 'EN'], name); await page.close(); }
    const entry = await old.tab('entry.html?action=receive'); assert.deepEqual(await old.shows(entry), ['en', 'ES'], 'the other pages start as today');
    await old.context.close();

    // A stored value that is neither en nor es is passed over by every reader: the next place is still asked.
    const odd = await device(() => { localStorage.setItem('fl-language', 'fr'); localStorage.setItem('fl-assistant-language', 'es'); localStorage.setItem('fl-shift-language', 'es'); sessionStorage.setItem('fl-ledger-language', 'es'); });
    for (const name of ['entry.html?action=receive', ...OWN]) { const next = await odd.tab(name); assert.deepEqual(await odd.shows(next), ['es', 'EN'], name + ' with fl-language=fr'); await next.close(); }
    // The order dialogs (so-list-actions.js, loaded by the dashboard) read the same two places in the same way.
    const dialogTitle = async (deviceValue, tabValue) => {
      const page = await odd.context.newPage(); await page.goto(origin + '/legal/privacy.html');
      await page.evaluate(([d, t]) => { localStorage.setItem('fl-language', d); sessionStorage.setItem('fl-ledger-language', t); document.documentElement.lang = ''; }, [deviceValue, tabValue]);
      await page.addScriptTag({ path: path.join(site, 'so-list-actions.js') });
      const title = await page.evaluate(() => window.SOListActions.open({ id: 12, order_number: 'SO-26-012', state: 'open' }, { action: 'close', format: String, request: async () => ({}) }).querySelector('h2, h3, [id$="title"]').textContent);
      await page.close(); return title;
    };
    const [english, spanish] = [await dialogTitle('en', 'es'), await dialogTitle('es', 'en')];
    assert.notEqual(english, spanish, 'the device language decides: ' + english + ' / ' + spanish);
    assert.equal(await dialogTitle('fr', 'es'), spanish, 'a bad device value falls through to the tab\'s own choice');
    assert.equal(await dialogTitle('fr', 'de'), english, 'two bad values: English');
    await odd.context.close();

    // A browser that throws on merely reading window.localStorage / sessionStorage (site data blocked).
    // The shift summary works and its button switches.
    const blocked = await device(() => {
      const deny = { get() { throw new DOMException('denied', 'SecurityError'); } };
      Object.defineProperty(window, 'localStorage', deny); Object.defineProperty(window, 'sessionStorage', deny);
    }, { named: false });
    const page = await blocked.context.newPage(); const failures = []; page.on('pageerror', e => failures.push(e.message));
    await page.goto(origin + '/shift-summary.html');
    assert.equal(await page.evaluate(() => { try { window.localStorage; return 'open'; } catch (_) { return 'refused'; } }), 'refused');
    await page.waitForFunction(() => document.getElementById('language')?.textContent === 'ES');
    await page.locator('.fl-person-overlay button', { hasText: 'Arturo' }).click();
    await page.locator('#language').click(); assert.deepEqual(await blocked.shows(page), ['es', 'EN']);
    await page.locator('#language').click(); assert.deepEqual(await blocked.shows(page), ['en', 'ES']);
    assert.deepEqual(failures, []);
    // Ledger pages and the Assistant do NOT work in such a browser, on main either: their sign-in client
    // (key-session.js, deviceStorage default; not changed here) reads window.localStorage unguarded and
    // startup stops there, before the language button is wired. This only pins that the language code
    // added for issue 490 is not what throws, and that the visible result is the one main has
    // (same page errors, button not wired): the fault is neither fixed nor made worse here.
    for (const [name, expected] of [['entry.html?action=receive', ['denied', 'ui.bind is not a function']], ['fl-assistant.html', ['denied']]]) {
      const stopped = await blocked.context.newPage(); const errors = []; stopped.on('pageerror', e => errors.push(e.message));
      await stopped.goto(origin + '/' + name); await stopped.waitForLoadState('load'); await stopped.waitForTimeout(500);
      assert.deepEqual(errors, expected, name + ': the same page errors as on main');
      assert.equal(await stopped.evaluate(() => { const b = document.getElementById('language'); b.click(); return document.documentElement.lang + '/' + b.textContent; }), 'en/ES', name + ': button not wired, as on main');
      if (name.startsWith('entry')) assert.deepEqual(await stopped.evaluate(() => { const ui = window.FLLedger; ui.rememberLanguage('es'); return [ui.lang, ui.savedLanguage()]; }), ['en', 'en'], 'the language code ran to its end and still does not throw');
      await stopped.close();
    }
    await blocked.context.close();

    // The device storage refuses every write (a full or private-mode store): a ledger page works, the
    // button switches, and the tab still remembers.
    const partly = await device(() => {
      const set = Storage.prototype.setItem;
      Storage.prototype.setItem = function (key, value) { if (this === window.localStorage) throw new DOMException('full', 'QuotaExceededError'); return set.call(this, key, value); };
    }, { named: false });
    const ledgerPage = await partly.context.newPage(); const ledgerFailures = []; ledgerPage.on('pageerror', e => ledgerFailures.push(e.message));
    await ledgerPage.goto(origin + '/pallets.html'); await ledgerPage.waitForFunction(() => document.documentElement.lang === 'en');
    await ledgerPage.locator('.fl-person-overlay button', { hasText: 'Arturo' }).click();
    await ledgerPage.locator('#language').click(); assert.deepEqual(await partly.shows(ledgerPage), ['es', 'EN']);
    assert.equal(await ledgerPage.evaluate(() => localStorage.getItem('fl-language')), null);
    await ledgerPage.reload(); await ledgerPage.waitForFunction(() => document.documentElement.lang === 'es');
    assert.deepEqual(ledgerFailures, []);
    await partly.context.close();
  } finally { await browser.close(); await new Promise(resolve => server.close(resolve)); }
});
test('every page loads the new version of the scripts that changed', () => {
  const pages = fs.readdirSync(path.join(root, 'dashboard')).filter(name => name.endsWith('.html'));
  const loads = {};
  for (const [script, version, count] of [['ledger-ui.js', 50, 16], ['ledger-ticket.js', 45, 4], ['fl-assistant.js', 27, 1], ['shift-summary.js', 18, 1], ['so-list-actions.js', 8, 1]]) {
    loads[script] = pages.filter(name => new RegExp('(^|[^a-z-])' + script.replace('.', '\\.') + '\\?v=').test(read(name)));
    assert.equal(loads[script].length, count, script + ' is on ' + loads[script].join(', '));
    for (const name of loads[script]) assert.ok(new RegExp('"' + script.replace('.', '\\.') + '\\?v=' + version + '"').test(read(name)), name + ' loads ' + script + '?v=' + version);
  }
});
test('the Assistant following the conversation keeps its own key only; its button sets the device language', () => {
  const source = read('fl-assistant.js');
  assert.equal(source.match(/rememberLanguage\(language\);/g)?.length, 2);
  assert.equal(source.match(/rememberLanguage\(language, true\);/g)?.length, 1);
  assert.equal(/localStorage\.setItem\('fl-(assistant-)?language'/.test(source), false);
});
