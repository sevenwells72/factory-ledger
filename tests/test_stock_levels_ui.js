const test = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const vm = require('node:vm');
const source = fs.readFileSync('dashboard/dashboard.js', 'utf8');

function fn(name) {
  const start = source.search(new RegExp('  (?:async )?function ' + name + '\\('));
  assert.ok(start >= 0, name);
  return source.slice(start, source.indexOf('\n  }', start) + 4);
}

function harness() {
  const link = { hidden: true, style: { display: 'none' } };
  const container = { innerHTML: '' };
  const calls = [];
  let answer = {}, failed = false, current = true;
  const context = vm.createContext({
    document: { getElementById: id => id === 'stock-levels-link' ? link : container },
    state: { supplies: { inventoryLoaded: false } }, SUPPLY_CATEGORIES: new Set(),
    beginLoad: () => () => current, hideError() {}, markRefreshed() {},
    populateSupplyProductSelector() {}, updateSupplyLowStockBadges() {}, renderSuppliesInventory() {},
    fetchSalesAPI: async path => {
      calls.push(path);
      if (path === '/supplies/inventory') {
        if (failed) throw Error('Offline');
        return answer;
      }
      return { expected_receipts: [] };
    },
    window: {}, showError() {}, setRefreshFailed() {}, supplyApiErrorMessage: String,
  });
  vm.runInContext(['updateStockLevelsLink', 'refreshSuppliesInventory'].map(fn).join('\n'), context);
  return { link, calls, async refresh(data, options = {}) {
    answer = data; failed = options.failed || false; current = options.current !== false;
    await context.refreshSuppliesInventory();
  } };
}

test('Low stock starts hidden, including when navigation CSS sets display:flex; script version is raised', () => {
  const html = fs.readFileSync('dashboard/index.html', 'utf8');
  const link = html.match(/<a\b[^>]*href="stock-levels\.html"[^>]*>/g);
  assert.equal(link.length, 1);
  assert.match(link[0], /\bid="stock-levels-link"/);
  assert.match(link[0], /\bhidden\b/);
  assert.match(link[0], /style="display:none"/);
  // 111 introduced the hidden link. Later builds also refresh the cached script.
  const version = html.match(/<script\b[^>]*\bsrc="dashboard\.js\?v=(\d+)"/);
  assert.ok(version && Number(version[1]) >= 111, 'load dashboard.js v111 or later');
});

test('the existing supplies response shows Low stock only with 180, and hides it again after undo', async () => {
  const h = harness();
  for (const [data, hidden] of [
    [{ stock_levels_available: false }, true],
    [{ stock_levels_available: true }, false],
    [{ stock_levels_available: false }, true],
    [{}, true],
    [{ stock_levels_available: 'true' }, true],
  ]) {
    await h.refresh(data);
    assert.equal(h.link.hidden, hidden);
    assert.equal(h.link.style.display, hidden ? 'none' : '');
  }
  assert.deepEqual([...new Set(h.calls)], ['/supplies/inventory', '/expected-receipts?status=open&limit=500']);
});

test('a failed read hides Low stock, and an obsolete response cannot reveal it', async () => {
  const h = harness();
  await h.refresh({ stock_levels_available: true });
  await h.refresh({}, { failed: true });
  assert.equal(h.link.hidden, true);
  assert.equal(h.link.style.display, 'none');
  await h.refresh({ stock_levels_available: true }, { current: false });
  assert.equal(h.link.hidden, true);
});

test('an item with no level reads "none set", never an amount FL does not use (issue 490, item 7)', () => {
  const page = fs.readFileSync('dashboard/stock-levels.js', 'utf8');
  assert.doesNotMatch(page, /\?100:/);
  assert.match(page, /const none=row\.current===null\|\|row\.current===undefined;/);
  assert.match(page, /'Current amount: '\+\(none\?'none set':row\.current\),'Cantidad actual: '\+\(none\?'sin definir':row\.current\)/);
  assert.match(fs.readFileSync('dashboard/stock-levels.html', 'utf8'), /stock-levels\.js\?v=2"/);
});
