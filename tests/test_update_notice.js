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

test('unsaved work: an entry field whose value differs from what the page drew, hidden or disabled too', () => {
  const box = (value, defaultValue = '', extra = {}) => ({ isConnected: true, value, defaultValue, ...extra });
  assert.equal(notice.unsaved([]), false);
  assert.equal(notice.unsaved([box('  ')]), false, 'spaces only');
  assert.equal(notice.unsaved([box('120')]), true, 'typed or filled in by script');
  assert.equal(notice.unsaved([box('120', '', { isConnected: false })]), false, 'removed from the page');
  assert.equal(notice.unsaved([box('120', '', { disabled: true })]), true, 'disabled while it is being recorded');
  assert.equal(notice.unsaved([box('120', '', { hidden: true })]), true, 'a hidden draft under review');
  assert.equal(notice.unsaved([box('', 'Call the customer')]), true, 'an existing note erased');
  assert.equal(notice.unsaved([box('Call the customer\r\n', 'Call the customer')]), false, 'line ends and trailing space ignored');
  assert.equal(notice.unsaved([box('50', '50')]), false);
  assert.equal(notice.unsaved([{ isConnected: true, type: 'checkbox', checked: true, defaultChecked: false }]), true);
  assert.equal(notice.unsaved([{ isConnected: true, type: 'checkbox', checked: false, defaultChecked: false }]), false);
  const options = [{ value: 'a', defaultSelected: false, selected: false }, { value: 'b', defaultSelected: false, selected: true }];
  assert.equal(notice.unsaved([{ isConnected: true, tagName: 'SELECT', options, selectedOptions: [options[0]] }]), false);
  const select = { isConnected: true, tagName: 'SELECT', options, selectedOptions: [options[1]] };
  assert.equal(notice.unsaved([select]), true);
  assert.equal(notice.unsaved([{ isConnected: true, type: 'file', files: [{}] }]), true, 'a chosen file');
  assert.equal(notice.unsaved([{ isConnected: true, isContentEditable: true, textContent: 'note' }]), true);
  // draw: what is in the field now becomes what the page drew (a loaded record, a finished save).
  const note = box('Call Monday', '');
  notice.drawField(note); assert.equal(notice.unsaved([note]), false);
  note.value = ''; assert.equal(notice.unsaved([note]), true);
  notice.drawField(select); assert.equal(notice.unsaved([select]), false);
  const tick = { isConnected: true, type: 'checkbox', checked: true, defaultChecked: false };
  notice.drawField(tick); assert.equal(notice.unsaved([tick]), false);
});

test('a page answering at this address with another title is not an update', () => {
  assert.equal(notice.titleOf('<head><title> Office · Factory Ledger </title></head>'), 'Office · Factory Ledger');
  assert.equal(notice.titleOf('<html></html>'), '');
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
  assert.match(source, /const pending=\(\)=>writing>0\|\|unsaved\(entries\(\)\)\|\|\[\.\.\.checks\]\.some\(/);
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

    // Real-life cases (Codex reviews of PR 289), each checked without reloading.
    const pending = () => page.evaluate(() => FLUpdateNotice.pending());
    const add = html => page.evaluate(h => { const d = document.createElement('div'); d.className = 'case'; d.style.cssText = 'position:fixed;top:60px;left:8px;z-index:2147483647;background:#fff'; d.innerHTML = h; document.documentElement.append(d); }, html);
    const clear = () => page.evaluate(() => document.querySelectorAll('.case').forEach(n => n.remove()));
    // 1. Text a script puts in a field, with or without an event (dictation, a picker), is unsent work.
    await add('<textarea id="dictated"></textarea><input id="lot-picker">');
    await page.evaluate(() => { document.getElementById('lot-picker').value = 'LOT-261210-002'; });
    assert.equal(await pending(), true, 'picker filled by script without an event');
    await page.evaluate(() => { document.getElementById('lot-picker').value = ''; document.getElementById('dictated').value = 'received 6 cases of oats'; });
    assert.equal(await pending(), true, 'dictated text'); await clear(); assert.equal(await pending(), false);
    // 2. A note loaded into a reused form: loaded text is not work; erasing it is; the next note's
    //    text is compared with that note, not the first one.
    await add('<div id="notes"><input id="note-title"><textarea id="note-body"></textarea><select id="note-priority"><option>normal</option><option>high</option></select></div>');
    const load = (title, body, priority) => page.evaluate(([t, b, p]) => { document.getElementById('note-title').value = t; document.getElementById('note-body').value = b; document.getElementById('note-priority').value = p; FLUpdateNotice.draw(document.getElementById('notes')); }, [title, body, priority]);
    await load('', '', 'normal');
    await page.locator('#note-body').fill('half typed'); assert.equal(await pending(), true);
    await page.evaluate(() => FLUpdateNotice.draw(document.getElementById('notes')));   // Cancel puts it away
    await load('Labels', 'Call the customer', 'high');
    assert.equal(await pending(), false, 'a loaded note is not unsaved work');
    await page.locator('#note-body').fill(''); assert.equal(await pending(), true, 'erased note');
    await page.locator('#note-body').fill('Call the customer'); assert.equal(await pending(), false); await clear();
    // 3. A save on its way: Reload waits for the answer (fetch and XMLHttpRequest).
    let release; const held = new Promise(resolve => { release = resolve; });
    await page.route(origin + '/api/**', async r => { await held; await r.fulfill({ status: 200, contentType: 'application/json', body: '{}' }); });
    await page.evaluate(o => { window.saving = fetch(o + '/api/tickets/t1/commit', { method: 'POST', body: '{}' }); }, origin);
    assert.equal(await pending(), true, 'fetch save on its way');
    release(); await page.evaluate(() => window.saving); assert.equal(await pending(), false);
    await page.evaluate(o => new Promise(resolve => { const x = new XMLHttpRequest(); x.open('POST', o + '/api/attachments'); x.onloadend = resolve; x.send('photo'); window.xhrPending = FLUpdateNotice.pending(); }), origin);
    assert.equal(await page.evaluate(() => window.xhrPending), true, 'upload on its way');
    assert.equal(await pending(), false);
    // 4. A form being recorded is disabled but still counts; once recorded the page draws it.
    await add('<form id="entry"><input id="qty"><button type="button" id="record-btn" onclick="document.getElementById(\'entry\').hidden=true">Record</button></form>');
    await page.locator('#qty').fill('120'); await page.locator('#record-btn').click();
    assert.equal(await pending(), true, 'draft under review keeps its form');
    await page.evaluate(() => { document.getElementById('qty').disabled = true; });
    assert.equal(await pending(), true, 'disabled while recording');
    await page.evaluate(() => FLUpdateNotice.draw(document.getElementById('entry')));
    assert.equal(await pending(), false, 'recorded'); await clear();
    // 5. A page that holds work outside fields (photos waiting to be sent).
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

    // Another page answering at this address (a rewrite) is not an update.
    const receiptHtml = fs.readFileSync(file, 'utf8');
    fs.writeFileSync(file, receiptHtml.replace(/<title>[^<]*<\/title>/, '<title>Dashboard · Factory Ledger</title>').replace('update-notice.js?v=2', 'update-notice.js?v=4'));
    await page.goto(origin + '/receipt.html'); await page.waitForFunction(() => window.FLUpdateNotice);
    fs.writeFileSync(file, receiptHtml);
    await page.waitForTimeout(300);
    fs.writeFileSync(file, receiptHtml.replace(/<title>[^<]*<\/title>/, '<title>Dashboard · Factory Ledger</title>').replace('update-notice.js?v=2', 'update-notice.js?v=4'));
    assert.equal(await page.evaluate(() => FLUpdateNotice.check()), false, 'another page at this address');
    fs.writeFileSync(file, receiptHtml);

    // Every staff page, freshly loaded, holds no unsaved work (no refusal when nothing was typed).
    for (const name of PAGES) {
      await page.goto(origin + '/' + name + '.html'); await page.waitForFunction(() => window.FLUpdateNotice);
      await page.waitForTimeout(300);
      assert.equal(await page.evaluate(() => FLUpdateNotice.pending()), false, name);
    }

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

test('pages mark a loaded or saved form as drawn: Notes on load and close, Entry once recorded; view dates are ignored', () => {
  const dash = fs.readFileSync(path.join(root, 'dashboard/dashboard.js'), 'utf8');
  assert.match(dash, /resetNoteReference\(note\);\s*\/\/[^\n]*\n\s*window\.FLUpdateNotice\?\.draw\?\.\(document\.getElementById\('note-modal-overlay'\)\);/);
  assert.match(dash, /function closeNoteModal\(\) \{\s*\/\/[^\n]*\n\s*window\.FLUpdateNotice\?\.draw\?\.\(document\.getElementById\('note-modal-overlay'\)\);/);
  const entry = fs.readFileSync(path.join(root, 'dashboard/entry.js'), 'utf8');
  assert.match(entry, /onRecorded:\(\)=>\{form\.querySelectorAll\('input,select,textarea,button'\)\.forEach\(c=>c\.disabled=true\);window\.FLUpdateNotice\?\.draw\?\.\(form\);window\.FLUpdateNotice\?\.draw\?\.\(draft\);/);
  const assistant = fs.readFileSync(path.join(root, 'dashboard/fl-assistant.js'), 'utf8');
  assert.match(assistant, /FLUpdateNotice\?\.holdsWork\?\.\(\(\) => attachments\.some\(a => \['choose', 'uploading', 'attached'\]\.includes\(a\.state\)\)\)/);
  for (const [page, id] of [['index', 'daily-entries-date'], ['history', 'history-day'], ['shift-summary', 'date']])
    assert.match(fs.readFileSync(path.join(root, 'dashboard', page + '.html'), 'utf8'), new RegExp(`<input[^>]*id="${id}"[^>]*data-update-ignore`), page);
  for (const [page, asset] of [['index', 'dashboard.js?v=92'], ['entry', 'entry.js?v=23'], ['fl-assistant', 'fl-assistant.js?v=23']])
    assert.ok(fs.readFileSync(path.join(root, 'dashboard', page + '.html'), 'utf8').includes(asset), page);
});
