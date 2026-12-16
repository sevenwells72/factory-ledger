const test=require('node:test');
const assert=require('node:assert/strict');
const {execFile}=require('node:child_process');
const {promisify}=require('node:util');
const path=require('node:path');
test('Luz: No signed copy, a quantity after shipping, and no counts or shortages, on the real screens',{timeout:180000},async t=>{
 const {stdout}=await promisify(execFile)(process.execPath,['tests/visual/run-luz-limits.mjs'],{cwd:path.resolve(__dirname,'..'),timeout:170000,maxBuffer:2*1024*1024});
 assert.match(stdout,/PASS: Luz closes/);t.diagnostic(stdout.trim());
});
