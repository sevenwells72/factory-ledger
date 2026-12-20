// Wrong-lot corrections (migration 118), on the real Adjust form in a real browser at phone width, as Arturo:
//   1. "Wrong lot used" asks which lot was really used and which shipment was recorded wrong (EN and ES).
//   2. One entry records both sides; draft and receipt show both lots, before and after.
//   3. The recall page names the shipment as corrected from the lot really used.
//   4. The second side typed by hand: a clear note, no tick, and it can still be recorded.
//   5. The lot really used first, the other lot not known: saved, on the review list.
// Real local FastAPI over a throwaway local PostgreSQL DB, dropped afterwards. No route stubs, no email.
import assert from 'node:assert/strict';
import {execFileSync, spawn} from 'node:child_process';
import fs from 'node:fs/promises';
import path from 'node:path';
import {fileURLToPath} from 'node:url';

const {chromium} = await import(process.env.PLAYWRIGHT_MODULE || 'playwright');
const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '../..');
const port = Number(process.env.WRONG_LOT_PORT || 8143), origin = `http://127.0.0.1:${port}`;
const db = `factory_ledger_test_ui_wronglot_${process.pid}`, dbUrl = `postgresql://127.0.0.1:5432/${db}`;
const out = path.join(root, '.venv-test/wrong-lot');
const sh = (cmd, args) => execFileSync(cmd, args, {cwd: root, stdio: 'pipe'}).toString();
const sql = query => sh('psql', ['-h', '127.0.0.1', '-d', db, '-v', 'ON_ERROR_STOP=1', '-At', '-c', query]).trim();
const person = 'Arturo';
await fs.mkdir(out, {recursive: true});

let server, browser, page;
const errors = [];
try {
  sh('createdb', ['-h', '127.0.0.1', db]);
  sh('psql', ['-h', '127.0.0.1', '-d', db, '-v', 'ON_ERROR_STOP=1', '-q', '-c', 'CREATE EXTENSION IF NOT EXISTS pg_trgm']);
  sh('psql', ['-h', '127.0.0.1', '-d', db, '-v', 'ON_ERROR_STOP=1', '-q', '-f', 'tests/schema/schema.sql']);
  let log = '';
  const env = {...process.env, TEST_DATABASE_URL: dbUrl, PERSON_BROWSER_PORT: String(port)};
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
  // The migration under test, on the throwaway database only (one transaction, as its header says).
  sh('psql', ['-h', '127.0.0.1', '-d', db, '-v', 'ON_ERROR_STOP=1', '-q', '-1', '-f', 'migrations/096_adjust_destinations.sql',
    '-f', 'migrations/109_person_notices.sql', '-f', 'migrations/118_wrong_lot_corrections.sql']);
  const fixture = JSON.parse(await fs.readFile(path.join(root, '.venv-test/person-selection/fixture.json'), 'utf8'));
  const lot = fixture.lots.Ingredient;

  // A second lot of the same ingredient, and a shipment recorded on the first one.
  const product = sql(`SELECT product_id FROM lots WHERE id=${lot.id}`), other = 'REALLY-USED-1';
  const usedId = sql(`INSERT INTO lots(product_id,lot_code,entry_source) VALUES (${product},'${other}','received') RETURNING id`).split('\n')[0];
  const post = (type, lotId, lb, customer = '') => {
    const id = sql(`INSERT INTO transactions(type,timestamp,status,customer_name) VALUES ('${type}',now(),'posted',NULLIF('${customer}','')) RETURNING id`).split('\n')[0];
    sql(`INSERT INTO transaction_lines(transaction_id,product_id,lot_id,quantity_lb) VALUES (${id},${product},${lotId},${lb})`); return id;
  };
  post('receive', usedId, 1000);
  const shipment = post('ship', lot.id, -300, 'Harbor Bakery');
  const stock = id => Number(sql(`SELECT COALESCE(SUM(l.quantity_lb),0) FROM transaction_lines l WHERE l.lot_id=${id}`));
  const first = stock(lot.id);

  browser = await chromium.launch({headless: true, ...(process.env.PLAYWRIGHT_CHANNEL ? {channel: process.env.PLAYWRIGHT_CHANNEL} : {})});
  const context = await browser.newContext({viewport: {width: 390, height: 844}, timezoneId: 'America/New_York'});
  page = await context.newPage();
  page.setDefaultTimeout(30000);
  page.on('pageerror', e => errors.push(e.message));
  await page.route('**/*', r => new URL(r.request().url()).origin === origin ? r.continue() : r.abort());
  const choose = async (picker, query) => {
    const box = page.locator('[data-picker="' + picker + '"]');
    await box.locator('input').fill(query);
    await box.getByRole('button', {name: 'Search', exact: true}).click();
    const selected = box.getByText(/^(Selected|Seleccionado): /), option = box.locator('.picker-options button').first();
    await selected.or(option).first().waitFor();
    if (!(await selected.isVisible())) await option.click();
    await selected.waitFor();
  };
  const reason = page.locator('#entry-form [name=reason_code]'), delta = page.locator('#entry-form [name=delta_lb]');
  await page.goto(origin + '/dashboard/entry.html?action=adjust');
  // A fresh browser always starts on the four-name screen (the form is in the page but hidden).
  await page.getByRole('button', {name: person, exact: true}).click();
  await page.locator('#entry-form').waitFor();

  const box = page.locator('[data-wrong-lot]'), draft = page.locator('#resolution');
  const prepare = () => page.getByRole('button', {name: 'Prepare draft', exact: true}).click();
  const record = async () => {
    const committed = page.waitForResponse(r => /\/tickets\/[^/]+\/commit$/.test(new URL(r.url()).pathname));
    await draft.getByRole('button', {name: 'Record', exact: true}).click();
    const response = await committed, receipt = await response.json();
    assert.equal(response.status(), 200, JSON.stringify(receipt)); await draft.locator('.good a').waitFor(); return receipt;
  };
  // 1. The questions.
  await choose('lot', lot.code); await delta.fill('300');
  assert.ok(await box.isHidden());
  await reason.selectOption('wrong_lot');
  assert.equal(await box.locator('h3').textContent(), 'Which lot was really used?');
  assert.match(await box.innerText(), /Do not enter a separate correction for the other lot/);
  await box.locator('[name=wrong_entry][value="' + shipment + '"]').waitFor();
  assert.match(await box.innerText(), /Shipment #\d+ · Harbor Bakery · 300 lb/);
  await page.locator('#language').click();
  assert.equal(await box.locator('h3').textContent(), '¿Qué lote se usó realmente?');
  assert.match(await box.innerText(), /No estoy seguro/); assert.match(await box.innerText(), /No registres otra corrección para el otro lote/);
  await page.locator('#language').click();
  await page.locator('#entry-form [name=note]').fill('Wrong tag was read at the dock');
  await prepare(); await page.locator('#notice').getByText(/Choose the other lot/).waitFor();
  await choose('other_lot', other);
  await box.locator('[name=wrong_entry][value="' + shipment + '"]').check();
  await page.screenshot({path: out + '/form-390.png', fullPage: true});
  // 2. One entry, both sides.
  await prepare(); await draft.locator('[data-wrong-lot-sides]').waitFor();
  const said = await draft.innerText();
  for (const text of ['Both sides in one entry', 'Really used: lot ' + other, '1,000 lb → 700 lb', 'Harbor Bakery', 'Do not enter a separate correction for the other lot']) assert.ok(said.includes(text), text + ' in ' + said);
  assert.equal(await draft.locator('[data-warning]').count(), 0, 'nothing to tick');
  await page.screenshot({path: out + '/draft-390.png', fullPage: true});
  const receipt = await record();
  assert.deepEqual([stock(lot.id), stock(usedId)], [first + 300, 700]);
  await page.goto(origin + '/dashboard/receipt.html?number=' + receipt.receipt_number);
  await page.locator('[data-wrong-lot-sides]').getByText('Both sides are recorded. Do not enter a separate correction for the other lot.').waitFor();
  await page.screenshot({path: out + '/receipt-390.png', fullPage: true});
  // 3. The recall page, from the lot really used.
  await page.goto(origin + '/dashboard/traceability.html?' + new URLSearchParams({lot: other, product_id: product, direction: 'forward'}));
  await page.locator('[data-wrong-lot]').first().waitFor({state: 'attached'});
  const recall = await page.locator('body').innerText();
  assert.match(recall, /Wrong-lot corrections: 1/); assert.match(recall, /CORRECTED/); assert.ok(recall.includes('Harbor Bakery')); assert.ok(recall.includes(lot.code));
  await page.screenshot({path: out + '/recall-390.png', fullPage: true});
  // 4. The second side by hand: a note, no tick, still recordable.
  await page.goto(origin + '/dashboard/entry.html?action=adjust'); await page.locator('#entry-form').waitFor();
  await choose('lot', other); await delta.fill('-300'); await reason.selectOption('data_entry_error');
  await page.locator('#entry-form [name=note]').fill('Taking the other side off'); await prepare();
  await draft.locator('[data-warning-info=WRONG_LOT_ALREADY_BOTH_SIDES]').waitFor();
  assert.match(await draft.innerText(), /already recorded BOTH sides/);
  assert.equal(await draft.locator('[data-warning=WRONG_LOT_ALREADY_BOTH_SIDES]').count(), 0);
  await page.screenshot({path: out + '/second-half-390.png', fullPage: true});
  for (const tick of await draft.locator('[data-warning]').all()) await tick.check();
  await record(); assert.equal(stock(usedId), 400);
  // 5. From the lot really used, the other lot not known.
  await page.goto(origin + '/dashboard/entry.html?action=adjust'); await page.locator('#entry-form').waitFor();
  await choose('lot', other); await delta.fill('-50'); await reason.selectOption('wrong_lot');
  assert.equal(await box.locator('h3').textContent(), `Lot ${other} was really used. Which lot was recorded by mistake?`);
  await box.locator('[name=other_lot_unknown]').check();
  await page.locator('#entry-form [name=note]').fill('Tag was gone already'); await prepare();
  await draft.locator('[data-warning-info=WRONG_LOT_OTHER_LOT_UNKNOWN]').waitFor();
  await record();
  assert.equal(sql("SELECT count(*) FROM exceptions WHERE kind='WRONG_LOT_REVIEW' AND status='open'"), '1');
  await page.goto(origin + '/dashboard/exceptions.html'); await page.getByText('Wrong-lot correction to review').first().waitFor();
  await page.getByText('Stays here until it is fixed: void the correction').waitFor();

  assert.deepEqual(errors, []);
  console.log('PASS: a wrong-lot correction records both lots in one entry, names the shipment in the recall, and the second side only warns (' + receipt.receipt_number + ')');
} catch (error) {
  await page?.screenshot({path: out + '/failure.png', fullPage: true}).catch(() => {});
  console.error('Page errors:', errors);
  throw error;
} finally {
  await browser?.close().catch(() => {});
  if (server && server.exitCode === null) { server.kill(); await new Promise(r => server.once('exit', r)); }
  try { sh('dropdb', ['-h', '127.0.0.1', '--if-exists', db]); } catch (e) { console.error('dropdb failed for ' + db + ': ' + e.message); }
}
