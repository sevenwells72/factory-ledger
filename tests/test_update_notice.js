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
const PAGES = ['entry', 'exceptions', 'fl-assistant', 'history', 'index', 'lot-history', 'notices', 'office', 'order-confirmation', 'process-flow',
  'receipt', 'runs', 'sankey', 'shift-summary', 'traceability', 'unmatched-deliveries', 'weekly', 'purchase-orders', 'supplier-joins', 'purchase-requests', 'to-make', 'counts', 'stock-levels', 'ready-check', 'pallets'];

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

test('what counts as entering work: everything on the page except the notice; clicks on navigation and the name screen do not', () => {
  const el = (...inside) => ({ nodeType: 1, closest: sel => (inside.some(i => sel.split(',').includes(i)) ? {} : null) });
  for (const type of ['input', 'change', 'paste', 'drop', 'keydown', 'pointerdown']) {
    assert.equal(notice.counts(el(), type), true, type);
    assert.equal(notice.counts(el('[data-update-notice]'), type), false, 'notice ' + type);
  }
  for (const inside of ['nav', 'a[href]', '.fl-tabbar', '.mobile-nav', '.fl-person-overlay', '.fl-person-chip']) {
    assert.equal(notice.counts(el(inside), 'pointerdown'), false, inside);
    assert.equal(notice.counts(el(inside), 'input'), true, 'typing in ' + inside + ' still counts');
  }
  assert.equal(notice.counts({ nodeType: 3, parentElement: el() }, 'input'), true);
  assert.equal(notice.counts(null, 'paste'), true);
  for (const key of [' ', 'a', 'Enter', 'Backspace', 'ArrowDown']) assert.equal(notice.countsKey({ key }), true, key);
  for (const key of ['Tab', 'Shift', 'Escape', 'Meta']) assert.equal(notice.countsKey({ key }), false, key);
});

test('a page answering at this address with another title is not an update', () => {
  assert.equal(notice.titleOf('<head><title> Office · Factory Ledger </title></head>'), 'Office · Factory Ledger');
  assert.equal(notice.titleOf('<html></html>'), '');
});

test('English and Spanish text; the script never reloads except from the Reload button', () => {
  for (const pair of Object.values(notice.TEXT)) { assert.equal(pair.length, 2); assert.ok(pair[0] && pair[1] && pair[0] !== pair[1]); }
  const source = fs.readFileSync(path.join(root, 'dashboard/update-notice.js'), 'utf8');
  assert.equal(source.match(/location\.reload\(/g).length, 1);
  assert.match(source, /if\(pending\(\)\)\{\s*message\.textContent=both\(TEXT\.kept\)[\s\S]*?return;\s*\}\s*location\.reload\(\);/);
  assert.match(source, /const pending=\(\)=>entered\|\|writing>0;/);
  assert.match(source, /for\(const type of \['input','change','paste','drop','keydown','pointerdown'\]\)document\.addEventListener\(type,mark,true\);/);
  assert.doesNotMatch(source, /location\.(assign|replace|href\s*=)/);
});

test('every staff page loads the notice once', () => {
  // Every page that loads dashboard-runtime.js is a staff page; a new one cannot be missed.
  const staff = fs.readdirSync(path.join(root, 'dashboard')).filter(f => f.endsWith('.html'))
    .filter(f => fs.readFileSync(path.join(root, 'dashboard', f), 'utf8').includes('dashboard-runtime.js')).map(f => f.slice(0, -5)).sort();
  assert.deepEqual(staff, [...PAGES].sort());
  for (const page of PAGES) {
    const html = fs.readFileSync(path.join(root, 'dashboard', page + '.html'), 'utf8');
    assert.equal(html.match(/<script defer src="update-notice\.js\?v=2"><\/script>/g)?.length, 1, page);
  }
});

test('real browser: notice after a publish; Reload refuses once anything was entered and offers a new tab; reloads otherwise', { timeout: 120000 }, async (t) => {
  let chromium;
  try { ({ chromium } = require(process.env.PLAYWRIGHT_MODULE || 'playwright')); } catch (e) { assert.fail('playwright is required: ' + e.message); }
  const site = fs.mkdtempSync(path.join(os.tmpdir(), 'fl-update-notice-'));
  fs.cpSync(path.join(root, 'dashboard'), site, { recursive: true });
  const requests = [];
  const server = http.createServer((req, res) => {
    const url = new URL(req.url, 'http://x'); requests.push({ path: url.pathname, cache: req.headers['cache-control'] || '' });
    // As on the live site, the new To make link lands on the dashboard root.
    const file = path.join(site, url.pathname === '/' ? 'index.html' : decodeURIComponent(url.pathname));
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
    fs.writeFileSync(file, fs.readFileSync(file, 'utf8').replace('update-notice.js?v=2', 'update-notice.js?v=3'));
    // The person is typing into a field when the update is noticed.
    await page.evaluate(() => { const box = document.createElement('textarea'); box.id = 'typing-test'; box.style.cssText = 'position:fixed;top:8px;left:8px;width:200px;height:40px;z-index:2147483646;display:block'; document.documentElement.append(box); });
    await page.locator('#typing-test').fill('120 lb of oats, lot 26-12-10');
    assert.equal(await page.evaluate(() => FLUpdateNotice.check()), true);
    const shown = page.locator('[data-update-notice]');
    await shown.waitFor();
    assert.equal(await shown.getAttribute('role'), 'status');
    // The new menu shows the device language. Classic shows both languages.
    const enabled = fs.readFileSync(path.join(site, 'layout-default.js'), 'utf8').includes('window.FL_NEW_LAYOUT = true;');
    const expectedText = pair => enabled ? pair[0] : pair.join(' / ');
    assert.equal(await shown.locator('[data-update-message]').textContent(), expectedText(notice.TEXT.ready));
    assert.equal(await shown.locator('[data-update-reload]').textContent(), expectedText(notice.TEXT.reload));
    await page.screenshot({ path: path.join(site, 'notice.png') });

    // It never reloads by itself.
    await page.waitForTimeout(1500); assert.equal(loads, 1);
    // Reload refuses once anything was entered, even after the field is emptied again, keeps the
    // tab as it is and offers the new version in a new tab.
    await shown.locator('[data-update-reload]').click();
    assert.equal(await shown.locator('[data-update-message]').textContent(), expectedText(notice.TEXT.kept));
    await page.waitForTimeout(800); assert.equal(loads, 1);
    assert.equal(await page.locator('#typing-test').inputValue(), '120 lb of oats, lot 26-12-10');
    await page.locator('#typing-test').fill('');
    assert.equal(await page.evaluate(() => FLUpdateNotice.pending()), true, 'once entered, always kept');
    const [tab] = await Promise.all([page.context().waitForEvent('page'), shown.locator('[data-update-new-tab]').click()]);
    await tab.waitForLoadState(); assert.equal(new URL(tab.url()).pathname, '/receipt.html');
    assert.ok(await tab.evaluate(() => [...document.scripts].some(s => s.getAttribute('src') === 'update-notice.js?v=3')), 'the new tab runs the new version');
    await tab.close(); assert.equal(loads, 1);

    // Each kind of entering, on a fresh copy of the page (Codex reviews of PR 289).
    const fresh = async () => { await page.goto(origin + '/receipt.html'); await page.waitForFunction(() => window.FLUpdateNotice); loads = 0; };
    const pending = () => page.evaluate(() => FLUpdateNotice.pending());
    const add = html => page.evaluate(h => { const d = document.createElement('div'); d.className = 'case'; d.style.cssText = 'position:fixed;top:60px;left:8px;z-index:2147483647;background:#fff'; d.innerHTML = h; document.documentElement.append(d); }, html);
    const kinds = {
      'typed then emptied': async () => { await add('<input id="q">'); await page.locator('#q').fill('5'); await page.locator('#q').fill(''); },
      'dictation (a script fills the box and fires input)': async () => { await add('<textarea id="m"></textarea>'); await page.evaluate(() => { const m = document.getElementById('m'); m.value = 'received 6 cases'; m.dispatchEvent(new Event('input', { bubbles: true })); }); },
      'a pick from a list (change)': async () => { await add('<select id="s"><option>a</option><option>b</option></select>'); await page.locator('#s').selectOption('b'); },
      'a photo chosen': async () => { await add('<input type="file" id="f">'); await page.locator('#f').setInputFiles({ name: 'bol.jpg', mimeType: 'image/jpeg', buffer: Buffer.from('x') }); },
      'a paste': async () => { await add('<div id="p" tabindex="0"></div>'); await page.evaluate(() => document.getElementById('p').dispatchEvent(new Event('paste', { bubbles: true }))); },
      'a drop': async () => { await add('<div id="d"></div>'); await page.evaluate(() => document.getElementById('d').dispatchEvent(new Event('drop', { bubbles: true }))); },
      'a field that a re-render later replaces': async () => { await add('<div id="r"><input id="x"></div>'); await page.locator('#x').fill('7'); await page.evaluate(() => { document.getElementById('r').innerHTML = '<input id="x" value="7">'; }); },
      'a click-only pick from a list (Entry product, Assistant choice)': async () => { await add('<ul><li><button id="pick" type="button">Granola Classic</button></li></ul>'); await page.locator('#pick').click(); },
      'a recording started with Space': async () => { await add('<button id="mic" type="button">Dictate</button>'); await page.locator('#mic').focus(); await page.keyboard.down(' '); assert.equal(await pending(), true); await page.keyboard.up(' '); },
      'typing in the site search bar, then pasting a picture there': async () => { await add('<input id="global-search">'); await page.locator('.case #global-search').focus(); await page.keyboard.type('o'); },
      'a paste anywhere': async () => { await add('<input id="global-search">'); await page.evaluate(() => document.querySelector('.case #global-search').dispatchEvent(new Event('paste', { bubbles: true }))); }
    };
    for (const [name, act] of Object.entries(kinds)) { await fresh(); assert.equal(await pending(), false, 'fresh: ' + name); await act(); assert.equal(await pending(), true, name); }
    // A ready-to-ship note handed from the dashboard to Office is unsaved work from the start.
    await page.goto(origin + '/index.html'); await page.evaluate(() => sessionStorage.setItem('fl-order-ready-draft', JSON.stringify({ order_id: 5, ready: true, note: 'Pallet 2 wrapped' })));
    await page.goto(origin + '/office.html?action=mark_order_ready&order=5'); await page.waitForFunction(() => window.FLUpdateNotice);
    assert.equal(await page.evaluate(() => sessionStorage.getItem('fl-order-ready-draft')), null, 'Office took the note');
    assert.equal(await pending(), true, 'handed-over note');
    await page.goto(origin + '/office.html?action=mark_order_ready&order=5'); await page.waitForFunction(() => window.FLUpdateNotice);
    assert.equal(await pending(), false, 'the same page with no handed-over note');
    // Fields carried over by "Receive again" are unsaved work from the start too.
    await page.goto(origin + '/index.html'); await page.evaluate(() => sessionStorage.setItem('fl-receive-carry', JSON.stringify({ lot_code: 'RCV-AGAIN', bol_reference: 'BOL-9' })));
    await page.goto(origin + '/entry.html?action=receive'); await page.waitForFunction(() => window.FLUpdateNotice);
    await page.waitForFunction(() => sessionStorage.getItem('fl-receive-carry') === null);
    assert.equal(await pending(), true, 'carried Receive fields');
    await page.goto(origin + '/entry.html?action=receive'); await page.waitForFunction(() => window.FLUpdateNotice);
    assert.equal(await pending(), false, 'Receive with nothing carried');
    // Not work: moving around (a link, a tab bar, Tab), the name screen, the notice itself.
    await fresh();
    await add('<nav><a href="#exceptions" id="go">Exceptions</a></nav><div class="fl-tabbar"><button id="tab" type="button">Orders</button></div>' +
      '<div class="fl-person-overlay"><button id="name" type="button">Luz</button></div>');
    for (const id of ['#go', '#tab', '#name']) await page.locator(id).dispatchEvent('pointerdown'); await page.keyboard.press('Tab');
    assert.equal(await pending(), false, 'navigation and choosing a name are not work');
    // A save on its way (fetch and XMLHttpRequest): Reload waits for the answer.
    let release; const held = new Promise(resolve => { release = resolve; });
    await page.route(origin + '/api/**', async r => { await held; await r.fulfill({ status: 200, contentType: 'application/json', body: '{}' }); });
    await page.evaluate(o => { window.saving = fetch(o + '/api/tickets/t1/commit', { method: 'POST', body: '{}' }); }, origin);
    assert.equal(await pending(), true, 'fetch save on its way');
    release(); await page.evaluate(() => window.saving); assert.equal(await pending(), false);
    await page.evaluate(o => new Promise(resolve => { const x = new XMLHttpRequest(); x.open('POST', o + '/api/attachments'); x.onloadend = resolve; x.send('photo'); window.xhrPending = FLUpdateNotice.pending(); }), origin);
    assert.equal(await page.evaluate(() => window.xhrPending), true, 'upload on its way');
    assert.equal(await pending(), false);

    // Nothing entered: Reload loads the new version.
    fs.writeFileSync(file, fs.readFileSync(file, 'utf8').replace('update-notice.js?v=3', 'update-notice.js?v=4'));
    assert.equal(await page.evaluate(() => FLUpdateNotice.check()), true);
    await page.locator('[data-update-notice]').waitFor();
    await Promise.all([page.waitForEvent('load'), page.locator('[data-update-reload]').click()]);
    assert.equal(loads, 1);
    assert.ok(await page.evaluate(() => [...document.scripts].some(s => s.getAttribute('src') === 'update-notice.js?v=4')));
    await page.waitForFunction(() => window.FLUpdateNotice);
    assert.equal(await page.evaluate(() => FLUpdateNotice.check()), false, 'the new version shows no notice');
    assert.equal(await page.locator('[data-update-notice]').count(), 0);

    // Another page answering at this address (a rewrite) is not an update.
    //   Checked on the very first read too: the first answer is compared with the running page.
    const receiptHtml = fs.readFileSync(file, 'utf8');
    const other = receiptHtml.replace(/<title>[^<]*<\/title>/, '<title>Dashboard · Factory Ledger</title>').replace('update-notice.js?v=4', 'update-notice.js?v=5');
    await page.route(origin + '/receipt.html', async r => {
      const first = r.request().resourceType() === 'document';   // the page load itself; the checks are fetches
      await r.fulfill({ status: 200, contentType: 'text/html', body: first ? receiptHtml : other });
    });
    await page.goto(origin + '/receipt.html'); await page.waitForFunction(() => window.FLUpdateNotice);
    await page.waitForTimeout(500);
    assert.equal(await page.locator('[data-update-notice]').count(), 0, 'first read answered by another page');
    assert.equal(await page.evaluate(() => FLUpdateNotice.check()), false, 'another page at this address');
    await page.unroute(origin + '/receipt.html');

    // Every staff page, freshly loaded, holds no entered work (no refusal when nothing was done).
    for (const name of PAGES) {
      await page.goto(origin + '/' + name + '.html'); await page.waitForFunction(() => window.FLUpdateNotice);
      await page.waitForTimeout(300);
      assert.equal(await page.evaluate(() => FLUpdateNotice.pending()), false, name);
    }

    // Phone shell pages: the notice sits above the bottom tab bar, not over it.
    await page.goto(origin + '/index.html'); await page.waitForFunction(() => window.FLUpdateNotice);
    const index = path.join(site, 'index.html');
    fs.writeFileSync(index, fs.readFileSync(index, 'utf8').replace('update-notice.js?v=2', 'update-notice.js?v=4'));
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

test('dictation and the Office and Receive handovers tell the page it holds work; versions raised', () => {
  const assistant = fs.readFileSync(path.join(root, 'dashboard/fl-assistant.js'), 'utf8');
  assert.match(assistant, /\$\('message'\)\.value = \[[^\n]*\n[^\n]*\n\s*\$\('message'\)\.dispatchEvent\(new Event\('input', \{ bubbles: true \}\)\);/);
  assert.ok(fs.readFileSync(path.join(root, 'dashboard/fl-assistant.html'), 'utf8').includes('fl-assistant.js?v=27'));
  const office = fs.readFileSync(path.join(root, 'dashboard/office.js'), 'utf8');
  assert.match(office, /sessionStorage\.removeItem\('fl-order-ready-draft'\);\s*\/\/[^\n]*\n\s*if\(readyIntent\)document\.dispatchEvent\(new Event\('change'\)\);/);
  assert.ok(fs.readFileSync(path.join(root, 'dashboard/office.html'), 'utf8').includes('office.js?v=30'));
  const entry = fs.readFileSync(path.join(root, 'dashboard/entry.js'), 'utf8');
  assert.match(entry, /syncReceiveLotControl\(\);\s*\/\/[^\n]*\n\s*document\.dispatchEvent\(new Event\('change'\)\);/);
  assert.ok(fs.readFileSync(path.join(root, 'dashboard/entry.html'), 'utf8').includes('entry.js?v=57'));
});
