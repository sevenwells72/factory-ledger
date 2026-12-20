import assert from 'node:assert/strict';
import { execFile, spawn } from 'node:child_process';
import fs from 'node:fs/promises';
import { existsSync } from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { promisify } from 'node:util';
import { chromium } from 'playwright';

const run = promisify(execFile);
const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '../..');
const python = path.join(root, '.venv-test/bin/python');
// One exact form only, so no option or fragment can name another host to PostgreSQL.
const server = /^postgres(?:ql)?:\/\/((?:[\w.-]+(?::[\w.-]*)?@)?(?:localhost|127\.0\.0\.1)(?::\d+)?)\/[\w-]*$/.exec(process.env.TEST_DATABASE_URL || 'postgresql://localhost:5432/postgres')?.[1];
assert.ok(server, 'TEST_DATABASE_URL must be a plain local address: postgresql://localhost:5432/name');
// PGHOST, PGHOSTADDR, PGSERVICE and the like can also send a connection elsewhere: none is passed on.
const clean = Object.fromEntries(Object.entries(process.env).filter(([name]) => !name.startsWith('PG')));
delete clean.RESEND_API_KEY;
delete clean.ORDER_CONFIRMATION_EMAIL_ENABLED;
const dbName = `factory_ledger_test_ui_day_${process.pid}_${Date.now()}`;
const dbUrl = name => `postgresql://${server}/${name}`;
const psql = async (name, ...args) => (await run('psql', [dbUrl(name), '-X', '-q', '-At', '-v', 'ON_ERROR_STOP=1', ...args], { env: clean, maxBuffer: 16 * 1024 * 1024 })).stdout.trim();
const work = await fs.mkdtemp(path.join(os.tmpdir(), 'fl-phone-day-'));

let base = null, app = null, appError = null, browser = null, creating = null, log = '', page = null, cleaning = null;
// Runs once, whether the test passed, failed or was told to stop (the parent test's time limit sends SIGTERM).
const cleanup = () => cleaning ??= (async () => {
  await Promise.race([browser?.close().catch(() => {}), new Promise(r => setTimeout(r, 5000).unref())]);
  if (app?.pid && app.exitCode == null && app.signalCode == null) {
    const gone = new Promise(r => app.once('exit', r)), hard = setTimeout(() => app.kill('SIGKILL'), 5000);
    app.kill('SIGTERM'); await gone; clearTimeout(hard);
  }
  // Wait for CREATE DATABASE to finish or fail first: a drop sent before it ends would find nothing.
  if (creating) { await creating.catch(() => {}); await psql('postgres', '-c', `DROP DATABASE IF EXISTS ${dbName} WITH (FORCE)`); }
  await fs.rm(work, { recursive: true, force: true });
})();
for (const signal of ['SIGTERM', 'SIGINT', 'SIGHUP']) process.once(signal, () => {
  console.error('Stopped by ' + signal + '; cleaning up.');
  cleanup().catch(error => console.error(error)).finally(() => process.exit(1));
});

async function startApp() {
  creating = psql('postgres', '-c', `CREATE DATABASE ${dbName}`);
  await creating;
  if (cleaning) throw new Error('Stopped.');
  await psql(dbName, '-c', 'CREATE EXTENSION IF NOT EXISTS pg_trgm', '-f', path.join(root, 'tests/schema/schema.sql'));
  const env = { ...clean, EMPTY_PHONE_DAY: '1', TEST_DATABASE_URL: dbUrl(dbName), PERSON_BROWSER_PORT: '0', PERSON_BROWSER_FIXTURE_DIR: work };
  // Same workaround as scripts/run_tests.sh for this Mac's Python.
  const expat = '/opt/homebrew/opt/expat/lib';
  try { await run(python, ['-c', 'import pyexpat'], { env }); }
  catch { if (existsSync(expat)) env.DYLD_LIBRARY_PATH = [expat, env.DYLD_LIBRARY_PATH].filter(Boolean).join(':'); }
  if (cleaning) throw new Error('Stopped.');
  app = spawn(python, ['tests/visual/person_selection_fixture.py'], { cwd: root, env, stdio: ['ignore', 'pipe', 'pipe'] });
  app.once('error', error => { appError = error; });
  const keep = chunk => { log = (log + chunk).slice(-8000); };
  app.stdout.on('data', keep); app.stderr.on('data', keep);
  const until = Date.now() + 60000;
  for (;;) {
    if (appError) throw new Error('The local app could not be started: ' + appError.message);
    if (app.exitCode != null || app.signalCode != null) throw new Error('The local app stopped while starting:\n' + log);
    // The app holds its port before it writes it down, so this address is always our own app.
    const port = await fs.readFile(path.join(work, 'port'), 'utf8').catch(() => '');
    if (port) { base = `http://127.0.0.1:${port}`; try { if ((await fetch(base + '/health')).ok) return; } catch { /* not up yet */ } }
    if (Date.now() > until) throw new Error('The local app did not start within 60 seconds:\n' + log);
    await new Promise(r => setTimeout(r, 250));
  }
}

async function call(url, body, person = 'Luz') {
  const response = await fetch(base + url, { method: body ? 'POST' : 'GET', headers: { 'X-FL-Person': person, 'Content-Type': 'application/json' }, body: body ? JSON.stringify(body) : undefined });
  const json = await response.json(); assert.ok(response.ok, url + ' ' + JSON.stringify(json)); return json;
}

const lang=process.argv[2];
assert.ok(['en','es'].includes(lang));
const t=(en,es)=>lang==='es'?es:en;
const sql=q=>psql(dbName,'-c',q);
const btn=name=>page.getByRole('button',{name,exact:true});
const field=name=>page.locator('[name="'+name+'"]');
// A picker has no list of its own: typing starts a search and the answer fills the options. Two things made the
// first one fail by chance on a slow runner (issue 481): the page draws the form again when its first background
// reads end, which empties the box that was just typed in, and the search itself can be slow. So: type, wait for
// the options, and type again only if the box was emptied by a new form. Up to 60 seconds, not 20.
const choose=async(name,value)=>{
  const box=page.locator('[data-picker="'+name+'"]'),input=box.locator('input'),first=box.locator('.picker-options button').first();
  const until=Date.now()+60000;
  for(;;){
    if(await input.inputValue()!==value)await input.fill(value);
    try{await first.waitFor({timeout:5000});break;}
    catch(error){if(Date.now()>until)throw error;}
  }
  await first.click();
};
async function open(person,route){
  if(page)await page.context().close();
  const context=await browser.newContext({viewport:{width:390,height:844},timezoneId:'America/New_York',isMobile:true,hasTouch:true});
  await context.route('**/*',r=>new URL(r.request().url()).origin===base?r.continue():r.abort());
  await context.addInitScript(language=>sessionStorage.setItem('fl-ledger-language',language),lang);
  page=await context.newPage();
  page.setDefaultTimeout(20000);
  await page.goto(base+'/dashboard/'+route);
  await btn(person).click();
  // An entry form can be drawn twice: on the name change, and again when the page's first background reads
  // (the rules, who this is) end. Start typing in the final form, not the temporary one: wait until no
  // request is still out. Receive needs this as much as Pack does (issue 481).
  if (route.startsWith('entry.html')) await page.waitForLoadState('networkidle',{timeout:60000});
}
async function post(suffix,click){
  const [r]=await Promise.all([page.waitForResponse(r=>r.request().method()==='POST'&&r.url().endsWith(suffix)),click()]);
  const result=await r.json();
  assert.ok(r.ok(),JSON.stringify(result));
  return result;
}
async function record(){
  const button=btn(t('Record','Registrar'));
  await button.waitFor();
  for(const box of await page.locator('#resolution input[type=checkbox]:visible:enabled').all())await box.check();
  return post('/commit',()=>button.click());
}
async function prepare(action){
  const name=action==='make'?t('Show ingredients and lots','Ver ingredientes y lotes'):t('Prepare draft','Preparar borrador');
  const draft=await post('/prepare',()=>btn(name).click());
  await btn(t('Record','Registrar')).waitFor();
  for(const tap of await page.locator('#resolution [data-lot-confirm]:not(.confirmed):enabled').all())await tap.click();
  const rows=page.locator('#resolution .lot-confirmation-row');
  for(let i=0;i<await rows.count();i++){
    const row=rows.nth(i);
    await row.locator('select').selectOption('full_code');
    await row.locator('input').fill(draft.draft.input_plan[i].lot_code);
  }
  if(await rows.count())await post('/prepare',()=>btn(t('Check confirmations → new draft','Verificar confirmaciones → nuevo borrador')).click());
  return record();
}
async function undo(receipt){
  await open('Michael','receipt.html?number='+encodeURIComponent(receipt));
  await page.locator('[data-void-note]').first().fill('Reverse synthetic phone day');
  await post('/prepare',()=>page.locator('button[data-void]').first().click());
  await record();
}
const stock=()=>sql("SELECT l.id,sum(i.quantity_lb)::float FROM ledger_current_transaction_lines i JOIN ledger_current_transactions t ON t.id=i.transaction_id JOIN lots l ON i.lot_id=l.id WHERE t.effective_status='posted' GROUP BY l.id HAVING sum(i.quantity_lb)<>0 ORDER BY l.id");
try{
  await startApp();
  for(const migration of ['101_kosher_oats_guard','103_yoshon_receiving','107_ship_proof_required','109_person_notices',
    '111_receive_po_matching','121_order_drafts','122_purchase_orders','123_receive_delivery','124_ship_balances']){
    await psql(dbName,'-1','-f',path.join(root,'migrations',migration+'.sql'));
  }
  const f=JSON.parse(await fs.readFile(path.join(work,'fixture.json'),'utf8'));
  const extra=Number(await sql("INSERT INTO products(name,odoo_code,type,uom,active) VALUES('Day test flour','DAY-02','ingredient','lb',true) RETURNING id"));
  const po=await call('/purchase-orders',{id:crypto.randomUUID(),revision:0,finish:true,form:{
    supplier:f.supplier,number:'DAY-PO',buyer:'Test Office',channel:'phone',
    items:[f.products.Ingredient.id,extra].map(product=>({product,quantity:'10',unit:'lb'}))}});
  const initial=await stock();
  assert.equal(initial,'');
  browser=await chromium.launch(process.env.PLAYWRIGHT_CHANNEL ? {channel:process.env.PLAYWRIGHT_CHANNEL} : {});
  await open('Arturo','entry.html?action=receive');
  await choose('product','PS-01');
  await choose('supplier','Person Browser Supplier');
  for(const [key,value] of Object.entries({cases:'1',case_size_lb:'10',bol_reference:'DAY-1',supplier_lot_code:'DAY-A',po_number:'DAY-PO'}))
    await field(key).fill(value);
  await field('photo_wont_upload').check();
  await btn(t('Add product to delivery','Agregar producto a la entrega')).click();
  await choose('delivery_product','DAY-02');
  const box=page.locator('fieldset').filter({has:page.locator('[data-picker=delivery_product]')}).first();
  await box.locator('input[type=number]').nth(0).fill('1');
  await box.locator('input[type=number]').nth(1).fill('10');
  await box.getByLabel(t('Supplier lot','Lote del proveedor'),{exact:true}).fill('DAY-B');
  const reviewed=page.locator('#resolution button.primary[hidden]').nth(1);
  await btn(t('Prepare draft','Preparar borrador')).click();
  await reviewed.waitFor({state:'attached'});
  for(const b of await page.locator('#resolution input[type=checkbox]:visible:enabled').all())await b.check();
  const truck=await post('/receive/delivery',()=>btn(t('Record whole delivery','Registrar toda la entrega')).click());
  assert.deepEqual(truck.items.map(r=>r.order_match.expected_receipt_id),po.expected);
  const received=await stock();
  await open('Arturo','entry.html?action=make');
  await choose('product','PS-90');
  await field('batches').fill('1');
  await field('confirmed_sku').check();
  const made=await prepare('make');
  await open('Arturo','entry.html?action=pack');
  await choose('source','PS-90');
  await choose('target','PS-70');
  await page.locator('[data-recent-lot="'+made.lot_id+'"]').click();
  await field('cases').fill('2');
  const packed=await prepare('pack');
  const beforeShip=await stock();
  assert.match(beforeShip,new RegExp('^'+Number(packed.output_lot_id)+'[|]10$','m'));
  await open('Luz','office.html?action=create_order');
  await field('source_note').fill('Phone day fixture');
  await post('/order-drafts',()=>btn(t('Save as draft','Guardar como borrador')).click());
  await choose('customer','Person Browser Customer');
  await choose('product','Person Browser Cases');
  await field('quantity').fill('2');
  await field('customer_po').fill('PHONE-DAY');
  await field('requested_ship_date').fill(await sql("SELECT ((now() AT TIME ZONE 'America/New_York')::date+7)::text"));
  const order=await prepare('order');
  assert.ok(order.order_id);
  await open('Arturo','entry.html?action=ship');
  await choose('order',order.order_number);
  const line=page.locator('[data-shipment-line-id]').first();
  await line.locator('input[type=number]').first().fill('5');
  await line.locator('[name=shipment_lot_mode]').selectOption('manual');
  await line.locator('[name=shipment_lot_id]').selectOption(String(packed.output_lot_id));
  await line.locator('[name=shipment_lot_quantity]').fill('5');
  await field('paper_type').selectOption('bol');
  await field('bol_reference').fill('PHONE-SHIP');
  await field('no_signed_copy').check();
  await field('no_signed_copy_note').fill('Synthetic driver kept original');
  const shipped=await prepare('ship');
  const child=Number(shipped.balance_order.id);
  assert.equal(await sql("SELECT state FROM sales_orders WHERE id="+child),'open');
  assert.equal(await sql("SELECT quantity_lb::float FROM sales_order_lines WHERE sales_order_id="+child),'5');
  assert.match(await stock(),new RegExp('^'+Number(packed.output_lot_id)+'[|]5$','m'));
  await undo(shipped.receipt_number);
  assert.equal(await stock(),beforeShip);
  assert.equal(await sql("SELECT state FROM sales_orders WHERE id="+child),'cancelled');
  await undo(packed.receipt_number);
  await undo(made.receipt_number);
  assert.equal(await stock(),received);
  for(const item of truck.items.toReversed())await undo(item.receipt_number);
  assert.equal(await stock(),initial);
  console.log('Opening balances restored in '+lang);
} catch(e){
  if(page)console.error((await page.locator('body').innerText().catch(()=>'' )).slice(-950));
  throw e;
} finally {await cleanup();}
