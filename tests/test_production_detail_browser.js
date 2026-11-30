// Label, layout and authentication regressions are part of npm test.
const test = require('node:test');
const assert = require('node:assert/strict');
const {execFile} = require('node:child_process');
const {promisify} = require('node:util');
test('production detail labels suppliers and supplier lots with authenticated requests', {timeout:180000}, async () => {
  const {stdout} = await promisify(execFile)(process.execPath, [
    'tests/visual/run-production-detail.mjs', 'dashboard', 'work/production-detail'
  ], {timeout:170000, maxBuffer:2*1024*1024});
  assert.match(stdout, /PASS:/);
});
