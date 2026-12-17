// Included by the default node --test tests/*.js suite. Real local HTTP and a throwaway local
// PostgreSQL DB (the hold migrations up to 119 applied to that DB only), never route stubs.
const test=require('node:test');
const assert=require('node:assert/strict');
const {execFile}=require('node:child_process');
const {promisify}=require('node:util');
const path=require('node:path');
test('After a wrong-lot correction the batches go on hold, say why in English and Spanish, and Michael releases them', {timeout:180000}, async(t)=>{
  const {stdout}=await promisify(execFile)(process.execPath,['tests/visual/run-wrong-lot-hold.mjs'],{
    cwd:path.resolve(__dirname,'..'),timeout:170000,maxBuffer:2*1024*1024
  });
  assert.match(stdout,/PASS: a wrong-lot correction puts the batches on hold/);
  t.diagnostic(stdout.trim());
});
