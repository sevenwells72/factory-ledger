// "Update available" notice. Unit checks of the comparison, plus a real browser against a local
// static copy of dashboard/ (no API, no database, other origins aborted): the copy is "published"
// again with a raised version while the tab is open.
const test = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const os = require('node:os');
const path = require('node:path');
const http = require('node:http');
const notice = require('../dashboard/update-notice.js');

const root = path.resolve(__dirname, '..');
const PAGES = ['entry', 'exceptions', 'fl-assistant', 'history', 'index', 'lot-history', 'office', 'process-flow',
  'receipt', 'runs', 'sankey', 'shift-summary', 'traceability'];

test('only versioned scripts and stylesheets in the page folder count', () => {
  const html = '<head><script src="dashboard-runtime.js?v=8"></script><script src="https://cdn.example/d3.js?v=7"></script>' +
    '<link rel="stylesheet" href="ledger.css?v=3"><link rel="icon" href="favicon.png?v=2"><script src="plain.js"></script>' +
    '<script src="../other.js?v=1"></script><script src="/root.js?v=1"></script><script src="sub/x.js?v=1"></script><script src="./dot.js?v=1"></script>' +
    "<script defer src='office.js?v=12'></script></head>";
  assert.deepEqual(notice.htmlAssets(html), { 'dashboard-runtime.js': 'dashboard-runtime.js?v=8', 'ledger.css': 'ledger.css?v=3', 'office.js': "office.js?v=12" });
});

test('a raised, new or removed-then-renamed version means updated; extra assets the tab added do not', () => {
  const running = notice.versions(['a.js?v=1', 'b.css?v=2', 'added-by-script.js?v=9']);
  assert.equal(notice.changed(running, notice.versions(['a.js?v=1', 'b.css?v=2'])), false);
  assert.equal(notice.changed(running, notice.versions(['a.js?v=2', 'b.css?v=2'])), true);
  assert.equal(notice.changed(running, notice.versions(['a.js?v=1', 'b.css?v=2', 'c.js?v=1'])), true);
  assert.equal(notice.changed(running, {}), false, 'an empty or broken page never counts as an update');
});

test('unsaved work: a field that differs from its saved value, still on the page and not disabled', () => {
  const box = (value, defaultValue = '', extra = {}) => ({ isConnected: true, value, defaultValue, ...extra });
  const saved = new Map();
  assert.equal(notice.unsaved([], saved), false);
  assert.equal(notice.unsaved([box('  ')], saved), false, 'spaces only');
  assert.equal(notice.unsaved([box('120')], saved), true, 'typed into an empty field');
  assert.equal(notice.unsaved([box('120', '', { isConnected: false })], saved), false, 'removed from the page');
  assert.equal(notice.unsaved([box('120', '', { disabled: true })], saved), false, 'a recorded entry disables its form');
  assert.equal(notice.unsaved([box('120', '', { hidden: true })], saved), true, 'a hidden draft under review still counts');
  // An existing note erased without saving is unsaved work: compare with the value it held.
  const note = box('', '');
  saved.set(note, 'Call the customer');
  assert.equal(notice.unsaved([note], saved), true);
  note.value = 'Call the customer\r\n'; assert.equal(notice.unsaved([note], saved), false, 'line ends and trailing space ignored');
  // After a successful save the saved value is what is on the page.
  note.value = 'Call Monday'; saved.set(note, 'Call Monday'); assert.equal(notice.unsaved([note], saved), false);
  // Drawn values: the page's own value attribute, default checkbox state, default option.
  assert.equal(notice.unsaved([box('50', '50')], new Map()), false);
  assert.equal(notice.unsaved([{ isConnected: true, type: 'checkbox', checked: true, defaultChecked: false }], new Map()), true);
  assert.equal(notice.unsaved([{ isConnected: true, type: 'checkbox', checked: false, defaultChecked: false }], new Map()), false);
  const options = [{ value: 'a', defaultSelected: false }, { value: 'b', defaultSelected: false }];
  assert.equal(notice.unsaved([{ isConnected: true, tagName: 'SELECT', options, selectedOptions: [options[0]] }], new Map()), false);
  assert.equal(notice.unsaved([{ isConnected: true, tagName: 'SELECT', options, selectedOptions: [options[1]] }], new Map()), true);
  assert.equal(notice.unsaved([{ isConnected: true, type: 'file', files: [{}] }], new Map()), true, 'a chosen file');
  assert.equal(notice.unsaved([{ isConnected: true, isContentEditable: true, textContent: 'note' }], new Map()), true);
});

test('a completed write settles the page; drafts, look-ups, uploads, dictation and sign-in do not', () => {
  for (const [method, url] of [['POST', '/tickets/abc/commit'], ['POST', 'https://api.example/notes'], ['PATCH', '/notes/4'],
    ['DELETE', '/notes/4'], ['PUT', '/x']]) assert.equal(notice.recordedWrite(method, url, true), true, url);
  for (const [method, url, ok] of [['POST', '/tickets/abc/commit', false], ['GET', '/notes', true], ['POST', '/sales/orders/4/lines/prepare', true],
    ['POST', '/resolve', true], ['POST', '/assistant/transcribe', true], ['POST', '/attachments', true], ['POST', '/auth/session', true]])
    assert.equal(notice.recordedWrite(method, url, ok), false, url);
});

test('search, filter and receipt look-up boxes never count as unsaved work; entry fields do', () => {
  const field = (attrs = {}, inside = null) => ({ id: attrs.id || '', name: attrs.name || '', className: attrs.className || '',
    getAttribute: k => attrs[k] ?? null, closest: sel => (inside && sel.includes(inside) ? {} : null) });
  for (const el of [field({ id: 'global-search' }), field({ id: 'orders-customer-search' }), field({ 'aria-label': 'Filter customers' }),
    field({ placeholder: 'Buscar producto' }), field({}, 'form.receipt-lookup'), field({}, '[role=search]')]) assert.equal(notice.lookup(el), true);
  for (const el of [field({ name: 'notes' }), field({ name: 'quantity_lb' }), field({ id: 'typing-test' }), field({ name: 'customer_po' })]) assert.equal(notice.lookup(el), false);
});

test('English and Spanish text; the script never reloads except from the Reload button', () => {
  for (const pair of Object.values(notice.TEXT)) { assert.equal(pair.length, 2); assert.ok(pair[0] && pair[1] && pair[0] !== pair[1]); }
  const source = fs.readFileSync(path.join(root, 'dashboard/update-notice.js'), 'utf8');
  assert.equal(source.match(/location\.reload\(/g).length, 1);
  assert.match(source, /if\(pending\(\)\)\{message\.textContent=both\(TEXT\.unsaved\)[^\n]*return;\}\s*location\.reload\(\);/);
  assert.match(source, /const pending=\(\)=>unsaved\(tracked,saved\)\|\|\[\.\.\.checks\]\.some\(/);
  assert.doesNotMatch(source, /location\.(assign|replace|href\s*=)/);
});

test('every staff page loads the notice once', () => {
  for (const page of PAGES) {
    const html = fs.readFileSync(path.join(root, 'dashboard', page + '.html'), 'utf8');
    assert.equal(html.match(/<script defer src="update-notice\.js\?v=1"><\/script>/g)?.length, 1, page);
  }
});

test('real browser: notice appears after a publish, Reload refuses while a field is filled in, then reloads', { timeout: 120000 }, async (t) => {
  let chromium;
  try { ({ chromium } = require(process.env.PLAYWRIGHT_MODULE || 'playwright')); } catch (e) { assert.fail('playwright is required: ' + e.message); }
  const site = fs.mkdtempSync(path.join(os.tmpdir(), 'fl-update-notice-'));
  fs.cpSync(path.join(root, 'dashboard'), site, { recursive: true });
  const requests = [];
  const server = http.createServer((req, res) => {
    const url = new URL(req.url, 'http://x'); requests.push({ path: url.pathname, cache: req.headers['cache-control'] || '' });
    const file = path.join(site, decodeURIComponent(url.pathname));
    if (!file.startsWith(site) || !fs.existsSync(file) || fs.statSync(file).isDirectory()) { res.writeHead(404); res.end('not found'); return; }
    const type = file.endsWith('.html') ? 'text/html' : file.endsWith('.js') ? 'text/javascript' : file.endsWith('.css') ? 'text/css' : 'application/octet-stream';
    res.writeHead(200, { 'Content-Type': type }); res.end(fs.readFileSync(file));
  });
  await new Promise(resolve => server.listen(0, '127.0.0.1', resolve));
  const origin = 'http://127.0.0.1:' + server.address().port;
  const browser = await chromium.launch({ channel: process.env.PLAYWRIGHT_CHANNEL || 'chrome', headless: true });
  try {
    const page = await browser.newPage({ viewport: { width: 390, height: 844 } });
    const errors = []; page.on('pageerror', e => { if (/update-notice/.test(e.stack || '')) errors.push(e.message); });
    await page.route('**/*', r => new URL(r.request().url()).origin === origin ? r.continue() : r.abort());
    let loads = 0; page.on('load', () => { loads += 1; });
    await page.goto(origin + '/receipt.html'); await page.waitForFunction(() => window.FLUpdateNotice);
    await page.waitForFunction(() => performance.getEntriesByType('resource').some(e => e.name.endsWith('/receipt.html')));
    assert.ok(requests.filter(r => r.path === '/receipt.html').length >= 2, 'the page re-reads itself');
    // Nothing published yet: no notice.
    assert.equal(await page.evaluate(() => FLUpdateNotice.check()), false);
    assert.equal(await page.locator('[data-update-notice]').count(), 0);

    // Publish: raise one version in the served copy.
    const file = path.join(site, 'receipt.html');
    fs.writeFileSync(file, fs.readFileSync(file, 'utf8').replace('update-notice.js?v=1', 'update-notice.js?v=2'));
    // The person is typing into a field when the update is noticed.
    await page.evaluate(() => { const box = document.createElement('textarea'); box.id = 'typing-test'; box.style.cssText = 'position:fixed;top:8px;left:8px;width:200px;height:40px;z-index:2147483646;display:block'; document.documentElement.append(box); });
    await page.locator('#typing-test').fill('120 lb of oats, lot 26-12-10');
    assert.equal(await page.evaluate(() => FLUpdateNotice.check()), true);
    const shown = page.locator('[data-update-notice]');
    await shown.waitFor();
    assert.equal(await shown.getAttribute('role'), 'status');
    assert.equal(await shown.locator('[data-update-message]').textContent(), notice.TEXT.ready.join(' / '));
    assert.equal(await shown.locator('[data-update-reload]').textContent(), 'Reload / Recargar');
    await page.screenshot({ path: path.join(site, 'notice.png') });

    // It never reloads by itself.
    await page.waitForTimeout(1500); assert.equal(loads, 1);
    // Reload refuses while the typed text is on the page, and keeps it.
    await shown.locator('[data-update-reload]').click();
    assert.equal(await shown.locator('[data-update-message]').textContent(), notice.TEXT.unsaved.join(' / '));
    await page.waitForTimeout(800); assert.equal(loads, 1);
    assert.equal(await page.locator('#typing-test').inputValue(), '120 lb of oats, lot 26-12-10');
    await page.locator('#typing-test').fill('');
    assert.equal(await page.evaluate(() => FLUpdateNotice.pending()), false, 'emptied again: nothing to lose');

    // Real-life cases (Codex review of PR 289), each checked without reloading.
    const pending = () => page.evaluate(() => FLUpdateNotice.pending());
    const add = html => page.evaluate(h => { const d = document.createElement('div'); d.className = 'case'; d.style.cssText = 'position:fixed;top:60px;left:8px;z-index:2147483647;background:#fff'; d.innerHTML = h; document.documentElement.append(d); }, html);
    const clear = () => page.evaluate(() => document.querySelectorAll('.case').forEach(n => n.remove()));
    // 1. Text a script puts in a field (Assistant dictation fires input) is unsent work.
    await add('<textarea id="dictated"></textarea>');
    await page.evaluate(() => { const m = document.getElementById('dictated'); m.value = 'received 6 cases of oats'; m.dispatchEvent(new Event('input', { bubbles: true })); });
    assert.equal(await pending(), true, 'dictated text'); await clear(); assert.equal(await pending(), false);
    // 2. An existing note erased without saving is unsaved; typed back, it is not.
    await add('<textarea id="note-body">Call the customer</textarea>');
    await page.locator('#note-body').fill('');
    assert.equal(await pending(), true, 'erased note');
    await page.locator('#note-body').fill('Call the customer'); assert.equal(await pending(), false); await clear();
    // 3. A successful save settles the page; a draft (prepare) or a failed save does not.
    await page.route(origin + '/api/**', r => r.fulfill({ status: r.request().url().includes('fail') ? 500 : 200, contentType: 'application/json', body: '{}' }));
    await add('<input id="po" value="">');
    await page.locator('#po').fill('PO-77');
    await page.evaluate(o => fetch(o + '/api/sales/orders/4/header/prepare', { method: 'POST', body: '{}' }), origin);
    assert.equal(await pending(), true, 'a draft is not recorded');
    await page.evaluate(o => fetch(o + '/api/fail/commit', { method: 'POST', body: '{}' }), origin);
    assert.equal(await pending(), true, 'a failed save is not recorded');
    await page.evaluate(o => fetch(o + '/api/tickets/t1/commit', { method: 'POST', body: '{}' }), origin);
    assert.equal(await pending(), false, 'recorded'); await clear();
    // 4. Cancel that puts the form away drops it; Record that hides a form for review does not.
    await add('<div id="modal"><input id="title"><button type="button" id="cancel-btn" onclick="document.getElementById(\'modal\').style.display=\'none\'">Cancel</button></div>');
    await page.locator('#title').fill('Order more labels'); assert.equal(await pending(), true);
    await page.locator('#cancel-btn').click(); await page.waitForTimeout(50);
    assert.equal(await pending(), false, 'cancelled'); await clear();
    await add('<form id="entry"><input id="qty"><button type="button" id="record-btn" onclick="document.getElementById(\'entry\').hidden=true">Record</button></form>');
    await page.locator('#qty').fill('120'); await page.locator('#record-btn').click(); await page.waitForTimeout(50);
    assert.equal(await pending(), true, 'draft under review keeps its form');
    // 5. A recorded entry disables its form: nothing left to lose.
    await page.evaluate(() => { document.getElementById('qty').disabled = true; });
    assert.equal(await pending(), false); await clear();
    // 6. A page that holds work outside fields (photos waiting to be sent).
    await page.evaluate(() => { window.photoWaiting = true; FLUpdateNotice.holdsWork(() => window.photoWaiting); });
    assert.equal(await pending(), true, 'photo waiting');
    await shown.locator('[data-update-reload]').click(); await page.waitForTimeout(500); assert.equal(loads, 1);
    await page.evaluate(() => { window.photoWaiting = false; });
    assert.equal(await pending(), false);

    // Nothing left unrecorded: Reload loads the new version.
    await Promise.all([page.waitForEvent('load'), shown.locator('[data-update-reload]').click()]);
    assert.equal(loads, 2);
    assert.ok(await page.evaluate(() => [...document.scripts].some(s => s.getAttribute('src') === 'update-notice.js?v=2')));
    await page.waitForFunction(() => window.FLUpdateNotice);
    assert.equal(await page.evaluate(() => FLUpdateNotice.check()), false, 'the new version shows no notice');
    assert.equal(await page.locator('[data-update-notice]').count(), 0);

    // Phone shell pages: the notice sits above the bottom tab bar, not over it.
    await page.goto(origin + '/index.html'); await page.waitForFunction(() => window.FLUpdateNotice);
    const index = path.join(site, 'index.html');
    fs.writeFileSync(index, fs.readFileSync(index, 'utf8').replace('update-notice.js?v=1', 'update-notice.js?v=3'));
    assert.equal(await page.evaluate(() => FLUpdateNotice.check()), true);
    await page.locator('[data-update-notice]').waitFor();
    const overlap = await page.evaluate(() => {
      const n = document.querySelector('[data-update-notice]').getBoundingClientRect();
      const bar = [...document.querySelectorAll('.fl-tabbar,.mobile-nav')].map(b => b.getBoundingClientRect()).find(b => b.height);
      return bar ? n.bottom > bar.top : false;
    });
    assert.equal(overlap, false);
    assert.deepEqual(errors, []);
    t.diagnostic('screenshot: ' + path.join(site, 'notice.png'));
  } finally {
    await browser.close(); server.close();
  }
});
