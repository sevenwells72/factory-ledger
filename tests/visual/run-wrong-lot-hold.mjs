// The hold after a wrong-lot correction (migration 119), on the real pages in a real browser at phone width:
//   1. Arturo corrects the oats lot of a known Sunshine batch: the draft says it will go on hold, the receipt that it did.
//   2. The batch that is not known: every batch is on hold, only possible, in English and Spanish.
//   3. Michael sees why, certain or possible, and every shipment on the review list, and releases one batch.
// Real local FastAPI over a throwaway local PostgreSQL DB, dropped afterwards. No route stubs, no email.
import assert from 'node:assert/strict';
import {execFileSync, spawn} from 'node:child_process';
import fs from 'node:fs/promises';
import path from 'node:path';
import {fileURLToPath} from 'node:url';

const {chromium} = await import(process.env.PLAYWRIGHT_MODULE || 'playwright');
const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '../..');
const port = Number(process.env.WRONG_LOT_HOLD_PORT || 8144), origin = `http://127.0.0.1:${port}`;
const db = `factory_ledger_test_ui_wrongloth_${process.pid}`, dbUrl = `postgresql://127.0.0.1:5432/${db}`;
const out = path.join(root, '.venv-test/wrong-lot-hold');
const sh = (cmd, args) => execFileSync(cmd, args, {cwd: root, stdio: 'pipe'}).toString();
const sql = query => sh('psql', ['-h', '127.0.0.1', '-d', db, '-v', 'ON_ERROR_STOP=1', '-At', '-c', query]).trim();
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
  sh('psql', ['-h', '127.0.0.1', '-d', db, '-v', 'ON_ERROR_STOP=1', '-q', '-1', ...['096_adjust_destinations', '101_kosher_oats_guard', '103_yoshon_receiving', '105_lot_holds',
    '106_yashan_seasons', '109_person_notices', '112_lot_rehold', '113_owner_press_choice', '118_wrong_lot_corrections', '119_wrong_lot_holds'].flatMap(m => ['-f', `migrations/${m}.sql`])]);
  const owner = sql("SELECT actor_id FROM person_choices WHERE display_name='Michael'");
  if (sql('SELECT count(*) FROM yashan_seasons WHERE replaced_at IS NULL') === '0') sql(`INSERT INTO yashan_seasons(starts_on,ends_on,note,set_by_actor_id) VALUES ('2020-01-01','2099-01-01','test',${owner})`);
  else sql("ALTER TABLE yashan_seasons DISABLE TRIGGER USER; UPDATE yashan_seasons SET starts_on='2020-01-01', ends_on='2099-01-01' WHERE replaced_at IS NULL; ALTER TABLE yashan_seasons ENABLE TRIGGER USER");
  const id = query => sql(query + ' RETURNING id').split('\n')[0];
  const product = (name, type, extra = 'NULL') => id(`INSERT INTO products(name,type,uom,active,brand,kosher_controlled) VALUES ('${name}','${type}','lb',true,${extra},${name === 'Test Oats'})`);
  const lot = (pid, code, yoshon = false) => ({pid, code, id: id(`INSERT INTO lots(product_id,lot_code,entry_source,kosher_tier,kosher_attested_by_actor_id,kosher_attested_at) VALUES (${pid},'${code}','received',${yoshon ? `'extra_kosher',${owner},now()` : `'regular',NULL,NULL`})`)});
  const post = (type, lines, days, customer) => {
    const t = id(`INSERT INTO transactions(type,timestamp,status,customer_name,order_reference) VALUES ('${type}',now()-interval '${days} days','posted',${customer ? `'${customer}','PO-77'` : 'NULL,NULL'})`);
    for (const [l, lb] of lines) sql(`INSERT INTO transaction_lines(transaction_id,product_id,lot_id,quantity_lb) VALUES (${t},${l.pid},${l.id},${lb})`); return t;
  };
  const oats = product('Test Oats', 'ingredient'), batch = product('Test Sunshine Batch', 'batch', "'Sunshine'"), boxes = product('Test Sunshine Case', 'finished', "'Sunshine'");
  const yoshon = lot(oats, 'OATS-YOSHON', true), regular = lot(oats, 'OATS-REGULAR'), one = lot(batch, 'SUN-ONE'), two = lot(batch, 'SUN-TWO'), packed = lot(boxes, 'CASE-ONE');
  post('receive', [[yoshon, 5000]], 9); post('receive', [[regular, 5000]], 9);
  const make = post('make', [[yoshon, -500], [one, 500]], 5); post('make', [[yoshon, -500], [two, 500]], 4);
  post('pack', [[one, -200], [packed, 200]], 3); post('ship', [[packed, -50]], 2, 'Harbor Bakery');
  const stock = () => sql('SELECT lot_id, SUM(quantity_lb) FROM transaction_lines GROUP BY 1 ORDER BY 1');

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
  await page.getByRole('button', {name: 'Arturo', exact: true}).click();
  await page.locator('#entry-form').waitFor();

  const box = page.locator('[data-wrong-lot]'), draft = page.locator('#resolution');
  const prepare = () => page.getByRole('button', {name: 'Prepare draft', exact: true}).click();
  const record = async () => {
    const committed = page.waitForResponse(r => /\/tickets\/[^/]+\/commit$/.test(new URL(r.url()).pathname));
    await draft.getByRole('button', {name: 'Record', exact: true}).click();
    const response = await committed, receipt = await response.json();
    assert.equal(response.status(), 200, JSON.stringify(receipt)); await draft.locator('.good a').waitFor(); return receipt;
  };
  const start = async () => { await page.goto(origin + '/dashboard/entry.html?action=adjust'); await page.locator('#entry-form').waitFor(); };
  const shot = name => page.screenshot({path: out + '/' + name + '-390.png', fullPage: true});
  const fits = async () => assert.ok(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth + 1), 'no sideways scrolling at phone width');
  const fill = async lb => { await choose('lot', yoshon.code); await delta.fill(String(lb)); await reason.selectOption('wrong_lot'); await choose('other_lot', regular.code); await page.locator('#entry-form [name=note]').fill('Wrong tag was read'); };
  // 1. The batch is known.
  await fill(300); await box.locator('[name=wrong_entry][value="' + make + '"]').check(); await prepare();
  await draft.locator('[data-warning-info=WRONG_LOT_HOLD]').waitFor(); assert.match(await draft.innerText(), /SUN-ONE/); await shot('draft');
  for (const tick of await draft.locator('[data-warning]').all()) await tick.check();
  const first = await record(); await shot('recorded');
  assert.match(await draft.innerText(), /ON HOLD/);
  await page.goto(origin + '/dashboard/receipt.html?number=' + first.receipt_number);
  await page.locator('[data-lot-hold=open][data-hold-certainty=certain]').first().waitFor(); assert.equal(await page.locator('[data-lot-hold=open]').count(), 2);
  assert.match(await page.locator('[data-lot-hold=open]').first().innerText(), /CERTAIN/); await fits(); await shot('receipt');
  await page.locator('#language').click(); assert.match(await page.locator('[data-lot-hold=open]').first().innerText(), /SEGURO/); await shot('receipt-es'); await page.locator('#language').click();
  // 2. The batch is not known.
  await start(); await fill(120); await prepare(); await draft.locator('[data-warning-info=WRONG_LOT_HOLD]').waitFor();
  for (const tick of await draft.locator('[data-warning]').all()) await tick.check();
  await record(); const kept = stock();
  assert.equal(sql("SELECT count(*) FROM lot_holds WHERE released_at IS NULL AND root_hold_id IS NULL"), '3');
  // 3. Michael.
  const michael = await browser.newContext({viewport: {width: 390, height: 844}, timezoneId: 'America/New_York'}); page = await michael.newPage(); page.setDefaultTimeout(30000);
  page.on('pageerror', e => errors.push(e.message)); await page.route('**/*', r => new URL(r.request().url()).origin === origin ? r.continue() : r.abort());
  await page.goto(origin + '/dashboard/exceptions.html'); await page.getByRole('button', {name: 'Michael', exact: true}).click();
  await page.locator('[data-hold-certainty=possible]').first().waitFor(); assert.equal(await page.locator('#content [data-hold-certainty=certain]').count() >= 1, true);
  await fits(); await shot('review-list');
  const item = sql(`SELECT id FROM exceptions WHERE kind='WRONG_LOT_HOLD' AND lot_id=${two.id} AND status='open'`);
  await page.locator(`[data-resolve="${item}"]`).click(); const form = page.locator('#resolution');
  await form.locator('[data-hold-certainty=possible]').waitFor(); await shot('release');
  await page.locator('#language').click(); assert.match(await page.locator('#resolution, #content').first().innerText() + await form.innerText(), /SOLO POSIBLE|solo POSIBLE/); await shot('release-es'); await page.locator('#language').click();
  if (!(await form.locator('input[type=radio][value=michael]').count())) await page.locator(`[data-resolve="${item}"]`).click();
  await form.locator('input[type=radio][value=michael]').check(); await form.locator('[name=note]').fill('Bag tags checked');
  await form.getByRole('button', {name: /Review/}).click(); await form.getByRole('button', {name: 'Confirm resolution', exact: true}).click();
  for (let i = 0; sql(`SELECT status FROM exceptions WHERE id=${item}`) !== 'resolved'; i++) { assert.ok(i < 40, 'the release was recorded'); await new Promise(r => setTimeout(r, 250)); }
  assert.equal(sql(`SELECT count(*) FROM lot_holds WHERE released_at IS NULL AND lot_id=${two.id}`), '0');
  assert.equal(sql(`SELECT count(*) FROM lot_holds WHERE released_at IS NULL AND lot_id=${one.id}`), '2'); assert.equal(stock(), kept, 'holding and releasing move no stock');

  // 4. One button releases everything one correction placed; the holds of the other corrections stay.
  const staff = page; page = await context.newPage(); page.setDefaultTimeout(30000); page.on('pageerror', e => errors.push(e.message));
  await page.route('**/*', r => new URL(r.request().url()).origin === origin ? r.continue() : r.abort());
  const reasonNow = page.locator('#entry-form [name=reason_code]');
  await page.goto(origin + '/dashboard/entry.html?action=adjust'); await page.locator('#entry-form').waitFor();
  const pickNow = async (picker, query) => { const b = page.locator('[data-picker="' + picker + '"]'); await b.locator('input').fill(query); await b.getByRole('button', {name: 'Search', exact: true}).click();
    const sel = b.getByText(/^(Selected|Seleccionado): /), opt = b.locator('.picker-options button').first(); await sel.or(opt).first().waitFor(); if (!(await sel.isVisible())) await opt.click(); await sel.waitFor(); };
  await pickNow('lot', yoshon.code); await page.locator('#entry-form [name=delta_lb]').fill('90'); await reasonNow.selectOption('wrong_lot'); await pickNow('other_lot', regular.code);
  await page.locator('#entry-form [name=note]').fill('Third tag was read'); await page.getByRole('button', {name: 'Prepare draft', exact: true}).click();
  const third = page.locator('#resolution'); await third.locator('[data-warning-info=WRONG_LOT_HOLD]').waitFor(); for (const tick of await third.locator('[data-warning]').all()) await tick.check();
  await third.getByRole('button', {name: 'Record', exact: true}).click(); await third.locator('.good a').waitFor();
  const placed = sql("SELECT max(transaction_id) FROM exceptions WHERE kind='WRONG_LOT_HOLD'"), before = stock();
  const open = where => sql(`SELECT count(*) FROM lot_holds h JOIN lot_holds r ON r.id=COALESCE(h.root_hold_id,h.id) WHERE h.released_at IS NULL AND r.transaction_id${where}${placed}`);
  assert.equal(open('='), '3'); const others = open('<>');
  await page.close(); page = staff; await page.reload(); await page.locator('[data-release-all]').first().waitFor();
  assert.equal(await page.locator('[data-release-all]').count(), 2, 'only on the batches of the correction that holds several');
  await fits(); await shot('release-all-list'); await page.locator('[data-release-all]').first().click();
  const all = page.locator('.release-all'); await all.waitFor(); const words = await all.innerText();
  for (const text of ['SUN-ONE', 'SUN-TWO', 'CASE-ONE', 'STAYS ON HOLD', 'Release all 2 batches']) assert.ok(words.includes(text), text + ' in ' + words);
  await fits(); await shot('release-all'); await page.locator('#language').click(); assert.match(await all.innerText(), /SIGUE RETENIDO[\s\S]*Liberar las 2 tandas/); await shot('release-all-es'); await page.locator('#language').click();
  await all.locator('[name=note]').fill('Bag tags checked on both'); await page.locator('[data-confirm-release-all]').click();
  await page.locator('#notice', {hasText: 'who is pressing'}).waitFor(); assert.equal(open('='), '3', 'nothing released without the choice');
  await all.locator('input[type=radio][value=michael]').check(); await page.locator('[data-confirm-release-all]').click();
  await page.locator('#notice', {hasText: 'Released 2 held batches'}).waitFor(); await shot('release-all-done');
  assert.equal(open('='), '0'); assert.equal(open('<>'), others, 'holds of the other corrections stay'); assert.equal(stock(), before, 'releasing all moves no stock');

  assert.deepEqual(errors, []);
  console.log('PASS: a wrong-lot correction puts the batches on hold, says why in both languages, and Michael releases them one by one or all of one correction at once (' + first.receipt_number + ')');
} catch (error) {
  await page?.screenshot({path: out + '/failure.png', fullPage: true}).catch(() => {});
  console.error('Page errors:', errors);
  throw error;
} finally {
  await browser?.close().catch(() => {});
  if (server && server.exitCode === null) { server.kill(); await new Promise(r => server.once('exit', r)); }
  try { sh('dropdb', ['-h', '127.0.0.1', '--if-exists', db]); } catch (e) { console.error('dropdb failed for ' + db + ': ' + e.message); }
}
