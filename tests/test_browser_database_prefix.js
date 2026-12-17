'use strict';
const test = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');

test('browser database overrides reject unrelated or unsafe identifiers', async () => {
  const { browserPrefix } = await import('./visual/browser-database.mjs');
  const original = process.env.TEST_DB_PREFIX;
  try {
    delete process.env.TEST_DB_PREFIX;
    assert.equal(browserPrefix('factory_ledger_test_b3_'), 'factory_ledger_test_b3_');
    assert.throws(() => browserPrefix('unrelated_'));
    for (const value of ['', 'other_', 'factory_ledger_test/other', 'factory_ledger_test?dbname=x',
                         'factory_ledger_test_' + 'x'.repeat(30)]) {
      process.env.TEST_DB_PREFIX = value;
      assert.throws(() => browserPrefix('factory_ledger_test_b3_'));
    }
    process.env.TEST_DB_PREFIX = 'factory_ledger_test_codex_';
    assert.equal(browserPrefix('factory_ledger_test_c_'), 'factory_ledger_test_codex_');
  } finally {
    if (original === undefined) delete process.env.TEST_DB_PREFIX;
    else process.env.TEST_DB_PREFIX = original;
  }
});

test('every browser runner that creates databases uses an approved name', () => {
  const dir = path.join(__dirname, 'visual');
  const files = fs.readdirSync(dir).filter(name => /^run-.*\.mjs$/.test(name));
  assert.ok(files.length > 0);
  for (const name of files) {
    const source = fs.readFileSync(path.join(dir, name), 'utf8');
    if (!/createdb|CREATE DATABASE/.test(source)) continue;
    assert.match(source, /const db(?:Name)?\s*=\s*`(?:factory_ledger_test|\$\{browserPrefix\('factory_ledger_test)/, name);
  }
});
