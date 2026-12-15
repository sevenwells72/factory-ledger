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

test('only versioned same-folder scripts and stylesheets count', () => {
  const html = '<head><script src="dashboard-runtime.js?v=8"></script><script src="https://cdn.example/d3.js?v=7"></script>' +
    '<link rel="stylesheet" href="ledger.css?v=3"><link rel="icon" href="favicon.png?v=2"><script src="plain.js"></script>' +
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

test('typed, still-present, non-empty fields are unsaved work; emptied or removed ones are not', () => {
  assert.equal(notice.unsaved([]), false);
  assert.equal(notice.unsaved([{ isConnected: true, value: '  ' }]), false);
  assert.equal(notice.unsaved([{ isConnected: false, value: '120' }]), false);
  assert.equal(notice.unsaved([{ isConnected: true, value: '120' }]), true);
  assert.equal(notice.unsaved([{ isConnected: true, type: 'checkbox', value: 'on' }]), true);
  assert.equal(notice.unsaved([{ isConnected: true, isContentEditable: true, textContent: 'note' }]), true);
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
  assert.match(source, /if\(unsaved\(touched\)\)\{message\.textContent=both\(TEXT\.unsaved\)[^}]*return;\}\s*location\.reload\(\);/);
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
    // Once the field is recorded (here: emptied), Reload loads the new version.
    await page.locator('#typing-test').fill('');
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
