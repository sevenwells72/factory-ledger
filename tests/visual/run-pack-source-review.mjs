// Exercise the real owner page and API against a disposable local database at phone width.
import assert from 'node:assert/strict';
import {execFileSync, spawn} from 'node:child_process';
import fs from 'node:fs/promises';
import path from 'node:path';
import {fileURLToPath} from 'node:url';

const {chromium} = await import(process.env.PLAYWRIGHT_MODULE || 'playwright');
const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '../..');
const port = Number(process.env.PACK_REVIEW_PORT || 8396), origin = `http://127.0.0.1:${port}`;
const db = `factory_ledger_test_ui_possible_${process.pid}`, dbUrl = `postgresql://127.0.0.1:5432/${db}`;
const out = path.join(root, '.venv-test/pack-review');
const sh = (cmd, args) => execFileSync(cmd, args, {cwd: root, stdio: 'pipe'}).toString();
const sql = query => sh('psql', ['-h', '127.0.0.1', '-d', db, '-v', 'ON_ERROR_STOP=1', '-At', '-c', query]).trim();
await fs.mkdir(out, {recursive: true});

let server, browser, page, created=false;
const errors = [];
try {
  sh('createdb', ['-h', '127.0.0.1', db]); created=true;
  sh('psql', ['-h', '127.0.0.1', '-d', db, '-v', 'ON_ERROR_STOP=1', '-q', '-c', 'CREATE EXTENSION IF NOT EXISTS pg_trgm']);
  sh('psql', ['-h', '127.0.0.1', '-d', db, '-v', 'ON_ERROR_STOP=1', '-q', '-f', 'tests/schema/schema.sql']);
  let log = '';
  const env = {...process.env, PERSON_BROWSER_FIXTURE_DIR: out, TEST_DATABASE_URL: dbUrl, PERSON_BROWSER_PORT: String(port)};
  delete env.RESEND_API_KEY; delete env.ALERT_EMAIL_TO;          // the email is queued, never sent, from a test
  server = spawn(path.join(root, '.venv-test/bin/python'), ['tests/visual/person_selection_fixture.py'], {cwd: root, env, stdio: ['ignore', 'pipe', 'pipe']});
  server.stdout.on('data', c => { log += c; });
  server.stderr.on('data', c => { log += c; });
  for (let i = 0; ; i++) {
    if (server.exitCode !== null) throw new Error('Local API exited: ' + log);
    try { if ((await fetch(origin + '/health')).ok) break; } catch {}
    if (i > 120) throw new Error('Local API did not start: ' + log);
    await new Promise(r => setTimeout(r, 500));
  }
  sh('psql', ['-h', '127.0.0.1', '-d', db, '-v', 'ON_ERROR_STOP=1', '-q', '-1', ...['096_adjust_destinations', '101_kosher_oats_guard', '103_yoshon_receiving', '105_lot_holds',
    '106_yashan_seasons', '109_person_notices', '112_lot_rehold', '113_owner_press_choice', '118_wrong_lot_corrections', '119_wrong_lot_holds'].flatMap(m => ['-f', `migrations/${m}.sql`])]);
  const id = query => sql(query + ' RETURNING id').split('\n')[0];
  const product = (name,type) => id(`INSERT INTO products(name,type,uom,active) VALUES ('${name}','${type}','lb',true)`);
  const lot = (pid,code) => ({pid,id:id(`INSERT INTO lots(product_id,lot_code) VALUES (${pid},'${code}')`)});
  function post(type,lines,days){
    const tx=id(`INSERT INTO transactions(type,timestamp,status) VALUES ('${type}',now()-interval '${days} days','posted')`);
    for (const [l,lb] of lines) sql(`INSERT INTO transaction_lines(transaction_id,product_id,lot_id,quantity_lb)
      VALUES (${tx},${l.pid},${l.id},${lb})`);
    return tx;
  }

  sh('psql',['-h','127.0.0.1','-d',db,'-v','ON_ERROR_STOP=1','-q','-f','migrations/092_shortage_unverified_close.sql']);
  const batch=product('Test mix','batch'), cases=product('Test cartons','finished');
  sql(`UPDATE products SET case_size_lb=25 WHERE id=${cases}`);
  const primary=lot(batch,'BATCH-A'), packed=lot(cases,'PACKED');
  const ingredient=lot(product('Synthetic input','ingredient'),'INPUT');
  const old=lot(batch,'EARLY'), boundary=lot(batch,'BOUNDARY');
  const early=post('make',[[ingredient,-100],[old,100]],8);
  const start=post('make',[[ingredient,-100],[boundary,100]],5);
  const cutoff=sql(`SELECT business_date FROM transactions WHERE id=${start}`);
  const recent=post('make',[[ingredient,-100],[lot(batch,'RECENT'),100]],4);
  // A long list must be usable without opening every individual reason field.
  for(const [tx,n] of [[early,94],[recent,6]]){
    sql(`WITH extra AS (
      INSERT INTO lots(product_id,lot_code,entry_source)
      SELECT ${batch},'SAMPLE-'||${tx}||'-'||i,'production_output' FROM generate_series(1,${n}) i RETURNING id
    ) INSERT INTO transaction_lines(transaction_id,product_id,lot_id,quantity_lb)
      SELECT ${tx},${batch},id,1 FROM extra`);
  }
  sql(`INSERT INTO lots(product_id,lot_code,entry_source,received_at)
    SELECT ${batch},'UNCLEAR-'||i,'production_output',now()-interval '7 days' FROM generate_series(1,3) i`);
  post('make',[[primary,2907]],4);
  post('pack',[[primary,-1500],[packed,1500]],3);
  const last=post('pack',[[primary,-1500],[packed,1500]],2);
  const item=id(`INSERT INTO exceptions(kind,severity,product_id,lot_id,transaction_id,due_at,detail) VALUES('SHORTAGE','warn',${batch},${primary.id},${last},now()+interval '1 day','{"short_lb":93,"action":"pack","needed_lb":1500,"on_hand_before_lb":1407,"balance_after_lb":-93}')`);
  sql(`INSERT INTO shortage_flags(transaction_id,product_id,lot_id,short_lb,exception_id,due_at) VALUES (${last},${batch},${primary.id},93,${item},now()+interval '1 day')`);
  browser = await chromium.launch({headless: true, ...(process.env.PLAYWRIGHT_CHANNEL ? {channel: process.env.PLAYWRIGHT_CHANNEL} : {})});
  const context = await browser.newContext({viewport: {width: 390, height: 844}, timezoneId: 'America/New_York'});
  page = await context.newPage();
  page.setDefaultTimeout(30000);
  page.on('pageerror', e => errors.push(e.message));
  await page.route('**/*', r => new URL(r.request().url()).origin === origin ? r.continue() : r.abort());

  await page.goto(origin+'/dashboard/exceptions.html');
  await page.getByRole('button',{name:'Michael',exact:true}).click();
  await page.locator(`[data-resolve="${item}"]`).click();
  const form=page.locator('#resolution');
  await form.locator('select').first().selectOption('unverified');
  const field=name=>form.locator(`[name="${name}"]`);
  const review=()=>form.getByRole('button',{name:'Review resolution',exact:true}).click();
  const confirm=form.getByRole('button',{name:'Confirm resolution',exact:true});
  const fits=async()=>assert.equal(await page.evaluate(()=>document.documentElement.scrollWidth>innerWidth),false);
  const balances=()=>sql(`select string_agg(lot_id||'='||balance,',' order by lot_id) from (
    select i.lot_id,sum(i.quantity_lb) balance from ledger_current_transaction_lines i
    join ledger_current_transactions t on t.id=i.transaction_id where t.effective_status='posted' group by i.lot_id) b`);
  const before=balances();
  await field('source_cutoff').scrollIntoViewIfNeeded();
  await page.screenshot({path:out+'/controls.png'});
  await field('note').fill('Test only. Source unknown.');
  await field('source_cutoff').fill(cutoff);
  await field('cutoff_reason').fill('Separate production run');
  await field('apply_cutoff').click();
  assert.equal(await field('exclude_'+old.id).inputValue(),'Separate production run');
  assert.equal(await field('exclude_'+boundary.id).inputValue(),'');
  assert.equal(await form.locator('.source-unclear select').count(),3);
  await fits();
  await field('unknown_source').check();
  await review();
  assert.equal(await confirm.count(),0);
  await field('unclear_reason').fill('Confirmed at another site');
  await field('exclude_unclear').click();
  await field('unknown_source').check();
  await review();
  await form.getByRole('heading',{name:'8 kept · 98 excluded'}).waitFor();
  assert.equal(await form.locator('.source-review li').count(),106);
  await fits();
  await form.locator('.source-review h3').last().scrollIntoViewIfNeeded();
  await page.screenshot({path:out+'/preview.png'});
  const response=page.waitForResponse(r=>r.url().endsWith('/resolve')&&r.request().method()==='POST');
  await confirm.click();
  const saved=await response;
  assert.equal(saved.status(),200,await saved.text());
  const decision=(await saved.json()).detail.resolution;
  assert.deepEqual(decision.excluded_source_lots.map(l=>l.reason),
    [...Array(95).fill('Separate production run'),...Array(3).fill('Confirmed at another site')]);
  assert.equal(balances(),before);

  await page.locator('.closed-unverified summary').first().waitFor();
  post('make',[[ingredient,-50],[lot(batch,'LATE-ENTRY'),50]],4);
  await page.getByRole('button',{name:'Refresh exceptions',exact:true}).click();
  await page.getByText(/Batch list changed/).waitFor();
  await page.locator('[data-review-sources]').click();
  await form.locator('[data-source-change=new]').filter({hasText:'LATE-ENTRY'}).waitFor({timeout:5000});
  assert.equal(await field('exclude_'+old.id).inputValue(),'Separate production run');
  assert.equal(await form.locator('.source-unclear input[name^=exclude_]').first().inputValue(),'Confirmed at another site');
  assert.equal(await field('note').inputValue(),'Test only. Source unknown.');
  assert.equal(await field('unknown_source').isChecked(),false);
  await review();
  assert.equal(await confirm.count(),0);
  await field('unknown_source').check();
  await review();
  await form.getByRole('heading',{name:'9 kept · 98 excluded'}).waitFor();
  assert.equal(await form.locator('.source-review li').count(),107);
  await fits();
  assert.deepEqual(errors,[]);
  console.log('PASS phone batch review, exclusions and stale choices');
} catch (error) {
  await page?.screenshot({path: out + '/failure.png', fullPage: true}).catch(() => {});
  console.error('Page errors:', errors);
  throw error;
} finally {
  await browser?.close().catch(() => {});
  if (server && server.exitCode === null) { server.kill(); await new Promise(r => server.once('exit', r)); }
  try { if(created)sh('dropdb', ['-h', '127.0.0.1', '--if-exists', db]); } catch (e) { console.error('dropdb failed for ' + db + ': ' + e.message); }
}
