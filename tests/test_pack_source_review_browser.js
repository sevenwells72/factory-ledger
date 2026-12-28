const test = require('node:test');
const assert = require('node:assert/strict');
const {execFile} = require('node:child_process');
const {promisify} = require('node:util');
const path = require('node:path');

test('owner reviews dated and unclear batches and renews a stale list on a phone', {timeout:180000}, async () => {
  const {stdout} = await promisify(execFile)(process.execPath,['tests/visual/run-pack-source-review.mjs'],{
    cwd:path.resolve(__dirname,'..'), timeout:170000
  });
  assert.match(stdout,/PASS phone batch review/);
});
