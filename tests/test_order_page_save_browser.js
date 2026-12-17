// Included by the default node --test tests/*.js suite: saving on the order page, in a real browser
// against the real app on its own throwaway local database (created and dropped by the runner).
const test = require('node:test');
const assert = require('node:assert/strict');
const { execFile } = require('node:child_process');
const { promisify } = require('node:util');
const path = require('node:path');

test('order page save: saved, refused, retried after a failure, price units, receipts, dropped rest and who ends an order', { timeout: 240000 }, async t => {
  const { stdout } = await promisify(execFile)(process.execPath, ['tests/visual/run-order-page-save.mjs'], {
    cwd: path.resolve(__dirname, '..'), timeout: 230000, maxBuffer: 2 * 1024 * 1024
  });
  assert.match(stdout, /^PASS: order page save, 9 of 9 parts$/m);
  t.diagnostic(stdout.trim());
});
