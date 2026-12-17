// Included by the default node --test tests/*.js suite. Real local HTTP and a throwaway local PostgreSQL DB.
const test=require('node:test'),assert=require('node:assert/strict'),path=require('node:path');
const {execFile}=require('node:child_process'),{promisify}=require('node:util');
test('A03: the Make screen starts on the last granola Make\'s coconut and one tap switches it',{timeout:180000},async t=>{
  const {stdout}=await promisify(execFile)(process.execPath,['tests/visual/run-coconut-choice.mjs'],{cwd:path.resolve(__dirname,'..'),timeout:170000,maxBuffer:2*1024*1024});
  assert.match(stdout,/PASS: coconut choice on the Make screen/);t.diagnostic(stdout.trim());
});
