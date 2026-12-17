// Included by the default node --test tests/*.js suite. Real local HTTP and a throwaway local
// PostgreSQL DB (migrations 096, 109 and 118 applied to that DB only), never route stubs.
const test=require('node:test');
const assert=require('node:assert/strict');
const {execFile}=require('node:child_process');
const {promisify}=require('node:util');
const path=require('node:path');
test('Wrong lot used: both lots in one entry, the recall names the shipment, the second side only warns', {timeout:180000}, async(t)=>{
  const {stdout}=await promisify(execFile)(process.execPath,['tests/visual/run-wrong-lot.mjs'],{
    cwd:path.resolve(__dirname,'..'),timeout:170000,maxBuffer:2*1024*1024
  });
  assert.match(stdout,/PASS: a wrong-lot correction records both lots in one entry/);
  t.diagnostic(stdout.trim());
});
