// Card A03 on the real Make screen at phone size: the coconut card, the one-tap switch, the other taps
// kept, Record, and the next Make starting on the coconut just used.
// Real local FastAPI over a throwaway local PostgreSQL database, dropped afterwards. No route stubs.
import assert from 'node:assert/strict';
import {execFileSync, spawn} from 'node:child_process';
import fs from 'node:fs/promises';
import os from 'node:os';
import path from 'node:path';
import {fileURLToPath} from 'node:url';

const {chromium} = await import(process.env.PLAYWRIGHT_MODULE || 'playwright');
const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '../..');
const db = `factory_ledger_test_ui_coco_${process.pid}`, dbUrl = `postgresql://127.0.0.1:5432/${db}`;
const dir = await fs.mkdtemp(path.join(os.tmpdir(), 'fl-coconut-choice-'));
const out = process.env.COCONUT_CHOICE_OUT || path.join(dir, 'screens'); await fs.mkdir(out, {recursive: true});
const sh = (cmd, args) => execFileSync(cmd, args, {cwd: root, stdio: 'pipe'}).toString();
const sql = query => sh('psql', ['-h', '127.0.0.1', '-d', db, '-v', 'ON_ERROR_STOP=1', '-Atq', '-c', query]).trim();

let server, browser;
const errors = [];
try {
  sh('createdb', ['-h', '127.0.0.1', db]);
  sql('CREATE EXTENSION IF NOT EXISTS pg_trgm');
  sh('psql', ['-h', '127.0.0.1', '-d', db, '-v', 'ON_ERROR_STOP=1', '-q', '-f', 'tests/schema/schema.sql']);
  let log = '';
  const env = {...process.env, TEST_DATABASE_URL: dbUrl, PERSON_BROWSER_PORT: '0', PERSON_BROWSER_FIXTURE_DIR: dir};
  delete env.RESEND_API_KEY; delete env.ALERT_EMAIL_TO;
  server = spawn(path.join(root, '.venv-test/bin/python'), ['tests/visual/person_selection_fixture.py'], {cwd: root, env, stdio: ['ignore', 'pipe', 'pipe']});
  server.stdout.on('data', c => { log += c; }); server.stderr.on('data', c => { log += c; });
  let origin;
  for (let i = 0; ; i++) {
    if (server.exitCode !== null) throw new Error('Local API exited: ' + log);
    try { origin ||= 'http://127.0.0.1:' + (await fs.readFile(path.join(dir, 'port'), 'utf8')).trim(); if ((await fetch(origin + '/health')).ok) break; } catch {}
    if (i > 120) throw new Error('Local API did not start: ' + log);
    await new Promise(r => setTimeout(r, 500));
  }

  // A granola pan of 80 lb oats (the fixture's ingredient) and 20 lb Macaroon; a small old lot and a big one of each coconut.
  sql(`UPDATE products SET name='Batch Browser Granola', default_batch_lb=100 WHERE odoo_code='PS-90'`);
  sql(`UPDATE batch_formulas SET quantity_lb=80 WHERE product_id=(SELECT id FROM products WHERE odoo_code='PS-90')`);
  const id = {};
  for (const [type, code] of [['MACAROON', '11013'], ['MEDIUM', '11014']]) {
    id[type] = Number(sql(`INSERT INTO products(name,odoo_code,type,uom,active) VALUES('Coconut ${type} Desiccated','${code}','ingredient','lb',true) RETURNING id`));
    for (const [days, lb] of [[40, 15], [20, 900]]) sql(`WITH l AS (INSERT INTO lots(product_id,lot_code,received_at) VALUES(${id[type]},'${type}-${days}',now()-interval '${days} days') RETURNING id),
      t AS (INSERT INTO transactions(type,notes) VALUES('receive','Coconut browser fixture') RETURNING id) INSERT INTO transaction_lines(transaction_id,product_id,lot_id,quantity_lb) SELECT t.id,${id[type]},l.id,${lb} FROM l,t`);
  }
  sql(`INSERT INTO batch_formulas(product_id,ingredient_product_id,quantity_lb) VALUES((SELECT id FROM products WHERE odoo_code='PS-90'),${id.MACAROON},20)`);

  browser = await chromium.launch({headless: true, ...(process.env.PLAYWRIGHT_CHANNEL ? {channel: process.env.PLAYWRIGHT_CHANNEL} : {})});
  const page = await (await browser.newContext({viewport: {width: 390, height: 844}, isMobile: true, hasTouch: true, timezoneId: 'America/New_York'})).newPage();
  page.setDefaultTimeout(20000); page.on('pageerror', e => errors.push(e.message));
  await page.route('**/*', r => new URL(r.request().url()).origin === origin ? r.continue() : r.abort());
  let drafts = 0; page.on('request', r => { if (r.url().endsWith('/make/prepare')) drafts++; });
  const answer = async (end, action) => {
    const wait = page.waitForResponse(r => end.test(new URL(r.url()).pathname) && r.request().method() === 'POST');
    await action(); const r = await wait, body = await r.json(); assert.ok(r.ok(), JSON.stringify(body)); return body;
  };
  const card = page.locator('#resolution .formula-ingredient:has([data-coconut])');
  const type = name => page.locator(`#resolution [data-coconut="${id[name]}"]`);
  const oats = page.locator('#resolution .formula-ingredient:not(:has([data-coconut])) [data-lot-confirm]');
  async function startMake() {
    const picker = page.locator('[data-picker="product"]');
    await picker.locator('input').fill('PS-90');
    await picker.getByRole('button', {name: 'Search', exact: true}).click();
    await picker.locator('.picker-options button').first().click();
    await page.locator('[name=batches]').fill('2');
    await page.locator('[name=confirmed_sku]').check();
    return answer(/^\/make\/prepare$/, () => page.getByRole('button', {name: 'Show ingredients and lots', exact: true}).click());
  }
  await page.goto(origin + '/dashboard/entry.html?action=make');
  await page.getByRole('button', {name: 'Arturo', exact: true}).click();
  await startMake();
  assert.equal(await card.count(), 1);
  assert.equal(await type('MACAROON').getAttribute('aria-checked'), 'true', 'no granola Make yet: the recipe');
  await card.screenshot({path: out + '/1-start.png'});
  await oats.click();
  // Put the tap target clear of both sticky bars before measuring. Otherwise
  // Playwright can scroll to expose the button between measurement and tap.
  await card.evaluate(el => el.scrollIntoView({block: 'center', behavior: 'instant'}));
  const top = (await card.boundingBox()).y;
  await answer(/^\/make\/prepare$/, () => type('MEDIUM').click());
  await page.locator(`#resolution [data-coconut="${id.MEDIUM}"][aria-checked=true]`).waitFor();
  assert.equal(drafts, 2, 'one tap, one new draft');
  assert.ok(Math.abs((await card.boundingBox()).y - top) < 4, 'the card stays under the thumb');
  assert.match(await oats.getAttribute('class'), /confirmed/, 'the other tap is kept');
  assert.match(await card.locator('[data-lot-confirm]').innerText(), /MEDIUM · MEDIUM-20/);
  await card.screenshot({path: out + '/2-medium.png'});
  await card.locator('summary').click(); await card.screenshot({path: out + '/3-lots.png'});
  assert.equal(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth), true, 'no side scroll');
  await card.locator('[data-lot-confirm]').click();
  const made = await answer(/\/commit$/, () => page.getByRole('button', {name: 'Record', exact: true}).click());
  assert.deepEqual([made.coconut_choice.product_id, made.coconut_choice.used_lb], [id.MEDIUM, 40]);
  assert.equal(sql(`SELECT l.lot_code||' '||tl.quantity_lb::int FROM transaction_lines tl JOIN lots l ON l.id=tl.lot_id WHERE tl.transaction_id=${made.transaction_id} AND tl.product_id IN (${id.MACAROON},${id.MEDIUM})`), 'MEDIUM-20 -40');
  assert.equal(sql(`SELECT ingredient_product_id||' '||substitute_product_id||' '||reason_code FROM transaction_substitutions WHERE transaction_id=${made.transaction_id}`), `${id.MACAROON} ${id.MEDIUM} coconut_choice`);

  // The next Make starts on it; a new number of pans keeps a switch; Spanish has its own words.
  await page.goto(origin + '/dashboard/entry.html?action=make');
  await startMake();
  assert.equal(await type('MEDIUM').getAttribute('aria-checked'), 'true');
  await card.getByText(/^Same as the last granola Make/).waitFor();
  await answer(/^\/make\/prepare$/, () => type('MACAROON').click());
  await page.locator(`#resolution [data-coconut="${id.MACAROON}"][aria-checked=true]`).waitFor();
  await page.getByRole('button', {name: 'Edit entry', exact: true}).click();
  await page.locator('[name=batches]').fill('3');
  await answer(/^\/make\/prepare$/, () => page.getByRole('button', {name: 'Show ingredients and lots', exact: true}).click());
  await page.locator(`#resolution [data-coconut="${id.MACAROON}"][aria-checked=true]`).waitFor();
  await page.locator('#language').click();
  await card.getByText('Toca el coco que usaste. Cualquiera de los dos está bien.').waitFor();
  await card.screenshot({path: out + '/4-spanish.png'});
  assert.deepEqual(errors, []);
  console.log('PASS: coconut choice on the Make screen (' + made.receipt_number + ')');
} finally {
  await browser?.close(); if (server && server.exitCode === null) { server.kill(); await new Promise(r => server.once('exit', r)); }
  try { sh('dropdb', ['-h', '127.0.0.1', '--if-exists', db]); } catch (e) { console.error(e.message); }
}
