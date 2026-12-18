// Included by the default node --test tests/*.js suite. Real local HTTP and a throwaway local
// PostgreSQL DB, never route stubs. Run after pytest, not concurrently against its DB.
const test=require('node:test');
const assert=require('node:assert/strict');
const {execFile}=require('node:child_process');
const {promisify}=require('node:util');
const path=require('node:path');
const fs=require('node:fs/promises');
const os=require('node:os');
test('Make screen: weighed batch output is booked on the lot, blank keeps pans x pan lb, a typo is refused', {timeout:180000}, async(t)=>{
  // A sibling can have a fixture without coconut products. The weighed run
  // must neither depend on that file nor replace it, regardless of timing.
  const sibling=await fs.mkdtemp(path.join(os.tmpdir(),'fl-sibling-'));
  t.after(()=>fs.rm(sibling,{recursive:true,force:true}));
  const file=path.join(sibling,'fixture.json'), other=JSON.stringify({products:{}});
  await fs.writeFile(file,other);
  const {stdout}=await promisify(execFile)(process.execPath,['tests/visual/run-weighed-make.mjs'],{
    env:{...process.env,PERSON_BROWSER_FIXTURE_DIR:sibling},
    cwd:path.resolve(__dirname,'..'),timeout:170000,maxBuffer:2*1024*1024
  });
  assert.equal(await fs.readFile(file,'utf8'),other);
  assert.match(stdout,/PASS: Make screen books a weighed 4,365 lb on 12 coconut pans with recipe x 12 ingredients \(MK-\d{6}-\d{3,}\), keeps 360 lb when blank \(MK-\d{6}-\d{3,}\), and refuses a 43,650 lb typo/);
  t.diagnostic(stdout.trim());
});
