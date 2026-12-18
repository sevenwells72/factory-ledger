// Included by the default node --test tests/*.js suite. Stubbed API, no database.
const test=require('node:test');
const assert=require('node:assert/strict');
const {execFile}=require('node:child_process');
const {promisify}=require('node:util');
const path=require('node:path');
test('Needs Attention counts open exactly the records they count, and old counts say so', {timeout:240000}, async(t)=>{
  const {stdout}=await promisify(execFile)(process.execPath,['tests/visual/run-attention-counts.mjs'],{
    cwd:path.resolve(__dirname,'..'),timeout:230000,maxBuffer:2*1024*1024
  });
  assert.match(stdout,/PASS: attention counts open exactly what they count/);
  t.diagnostic(stdout.trim());
});
