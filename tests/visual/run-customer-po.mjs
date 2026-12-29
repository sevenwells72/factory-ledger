// Synthetic paperwork and intercepted API calls only. No real PO in screenshots.
import assert from 'node:assert/strict';
import fs from 'node:fs/promises';
import path from 'node:path';
import { chromium } from 'playwright';
import { startStaticServer } from './lib/server.mjs';
import { installApiStub, buildTokenTable, API_HOST } from './lib/stub.mjs';

const output = process.env.BROWSER_OUTPUT || '.venv-test/po-review';
await fs.mkdir(output, {recursive:true});
const server = await startStaticServer(path.resolve('dashboard'));
const browser = await chromium.launch({headless:true, channel:process.env.BROWSER_CHANNEL || 'chrome'});
const product = {product_id:9, name:'Granola Wheat Free 25 LB', case_size_lb:25, prior_sales:true};
const line = {description:'Granola, Wheat Free', quantity:1000, unit:'lb', unit_price:1.89,
  match_source:'fuzzy', confidence:0.594, product, candidates:[product]};
const customer = {id:4, name:'Sample Market'};
const extraction = {customer_name:customer.name, po_number:'000123', document_date:'2026-12-01',
  requested_ship_date:'2026-12-09', lines:[line]};
try {
  const paper = await browser.newPage({viewport:{width:780,height:860}});
  await paper.setContent(`<style>
    body{margin:0;padding:52px;font:21px/1.6 Arial;color:#243a49}
    header{display:flex;align-items:start;justify-content:space-between;border-bottom:3px solid;padding-bottom:26px}
    h1{font:700 40px Georgia;margin:0} strong{font-size:25px} aside{text-align:right}
    main{display:flex;gap:130px;margin:40px 0} table{width:100%;border-collapse:collapse;text-align:right}
    th{background:#e9eef2;font-size:17px}td,th{padding:14px 10px}td{border-bottom:1px solid #bbc7cf}
    td:first-child,th:first-child{text-align:left} footer{margin-top:170px;color:#546876;font-size:17px}
  </style><header><h1>Sample Market</h1><aside>PURCHASE ORDER<br><strong>#000123</strong></aside></header>
  <main><div>Order date<br><b>Dec 1, 2026</b></div><div>Ship by<br><b>Dec 9, 2026</b></div></main>
  <table><tr><th>Description</th><th>Weight</th><th>Price / lb</th><th>Amount</th></tr>
  <tr><td>Granola, Wheat Free<br>40 cases × 25 lb</td><td>1,000 lb</td><td>$1.89</td><td>$1,890.00</td></tr></table>
  <aside><p>Total &nbsp; <strong>$1,890.00</strong></p></aside><footer>SAMPLE DOCUMENT &nbsp; / &nbsp; FOR TRAINING ONLY</footer>`);
  const image = await paper.screenshot();
  await paper.close();
  for (const [width,theme] of [[1440,'light'],[390,'dark']]) {
    const page = await browser.newPage({viewport:{width,height:960},colorScheme:theme});
    page.setDefaultTimeout(6000);
    const errors=[], prepared=[];
    page.on('pageerror',e=>errors.push(e.message));
    await page.addInitScript(t=>localStorage.setItem('dashboard-theme',t),theme);
    await page.route('**/*',r=>new URL(r.request().url()).origin===server.origin?r.continue():r.abort());
    await installApiStub(page,buildTokenTable(),{unmatched:new Set()});
    await page.route(server.origin+'/sample.png',r=>r.fulfill({contentType:'image/png',body:image}));
    let current = line;
    await page.route(`https://${API_HOST}/**`,async r=>{
      const req=r.request(), url=new URL(req.url()), reply=json=>r.fulfill({json});
      switch(url.pathname){
        case '/auth/whoami': return reply({actor:{role:'office'},permissions:{create_order:true}});
        case '/customers': return reply({customers:[customer]});
        case '/sales/orders/extract': return reply({document_id:902});
        case '/purchase-documents/902/extract': return reply({document_id:902,extraction:{...extraction,lines:[current]}});
        case '/purchase-documents/902/url': return reply({url:server.origin+'/sample.png'});
        case '/sales/orders/match': return reply({customer:{match:{customer_id:4,name:customer.name}},
          prior_sales_product_ids:[9],lines:[current]});
        case '/products/search': return reply({products:[{...product,id:9}]});
        case '/sales/orders/extract/approve/prepare':
          prepared.push(req.postDataJSON());
          return reply({ticket:'sample',payload_hash:'sample',can_commit:true,expires_at:'2026-12-01T18:00:00Z',
            draft:{summary:'Sample draft',lines:prepared.at(-1).lines}});
        default:
          if(req.method()!=='GET')errors.push('Unexpected write '+url.pathname);
          return r.fallback();
      }
    });
    await page.goto(server.origin+'/?section=orders');
    await page.locator('#so-new-btn').click();
    const upload=()=>page.locator('#so-file-input').setInputFiles({name:'sample.png',mimeType:'image/png',buffer:image});
    await upload();
    const modal=page.locator('.so-modal'), approve=modal.locator('.so-line-approve'), next=modal.locator('#so-review-approve');
    await modal.getByText('Please confirm').waitFor();
    assert.equal(await modal.locator('.so-summary').textContent(),'40 cases x 25 lb = 1,000 lb of Granola Wheat Free 25 LB, $1,890.00');
    assert.equal(await next.isDisabled(),true);
    assert.equal(await modal.locator('#so-preview img').isVisible(),width>1000);
    assert.doesNotMatch(await modal.innerText(),/Save alias|Fuzzy|needs lb/);
    const capture=async name=>{
      assert.ok(await modal.locator('.note-modal-body').evaluate(e=>e.scrollWidth<=e.clientWidth+1));
      await modal.screenshot({path:path.join(output,`${name}-${width}.png`)});
    };
    await capture('review');
    await approve.click();
    assert.ok(await next.isEnabled());
    await modal.locator('.so-line-change').click();
    assert.ok(await next.isDisabled());
    const field=name=>modal.locator('[data-field="'+name+'"]');
    await field('quantity').fill('40');
    await field('unit').selectOption('cases');
    assert.equal(await field('caseSize').inputValue(),'25');
    assert.equal(await modal.locator('.so-line-lb').innerText(),'1,000');
    await capture('change');
    await modal.locator('.so-line-search').fill('different product');
    assert.ok(await approve.isDisabled());
    await modal.locator('.so-line-search').clear();
    await field('priceBasis').selectOption('per_case');
    await field('unit_price').fill('45');
    await approve.click();
    await next.click();
    await page.getByRole('button',{name:'Record',exact:true}).waitFor();
    assert.equal(prepared.length,1);
    assert.equal(prepared[0].customer_po,'000123');
    assert.deepEqual(prepared[0].lines,[{product_id:9,quantity:40,unit:'cases',case_size_lb:25,quantity_lb:1000,
      unit_price:45,customer_item_code:null,customer_description:line.description,save_alias:true}]);
    await page.getByRole('button',{name:'Edit entry'}).click();
    await modal.getByText(/1,800.00/).waitFor();
    await modal.locator('#so-review-back').click();
    current={...line,unit:null,product:null,candidates:[],match_source:'none'};
    await upload();
    await modal.locator('.so-line-search').fill('granola');
    await modal.locator('.so-results button').click();
    assert.match(await modal.locator('#so-missing').innerText(),/Choose Cases or Pounds/);
    assert.ok(await approve.isDisabled());
    await modal.locator('.so-line-change').click();
    await field('unit').selectOption('lb');
    await field('priceBasis').selectOption('per_lb');
    assert.ok(await approve.isEnabled());
    assert.deepEqual(errors,[]);
    await page.close();
    console.log('PO review and Office handoff passed at',width);
  }
} finally {
  await browser.close();
  await server.close();
}
