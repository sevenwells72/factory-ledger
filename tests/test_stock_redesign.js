const test=require('node:test');
const assert=require('node:assert/strict');
const path=require('node:path');
const {chromium}=require('playwright');
const stock=require('../dashboard/stock.js');

test('Ship dates use plant calendar days, including DST, leap day and unknown dates',()=>{
  for(const [date,today,delta] of [
    ['2031-03-10','2031-03-09',1],['2031-11-02','2031-11-03',-1],
    ['2032-03-01','2032-02-28',2],['2031-02-29','2031-02-28',null],
    [null,'2031-03-01',null],['2030-12-31','2031-01-01',-1]
  ])assert.equal(stock.daysFrom(date,today),delta);
  assert.equal(stock.orderCount([{order_id:1},{order_id:2},{order_id:1}]),2);
});

test('Sample lots, affected orders and the stock covering each shortage agree',async()=>{
  const {stockFixture}=await import('./visual/stock-fixture.mjs');
  const {buildTokenTable}=await import('./visual/lib/stub.mjs');
  const {catalog,items}=stockFixture(buildTokenTable());
  for(const p of catalog){
    assert.equal(p.lots.reduce((sum,l)=>sum+l.lb,0),p.on_hand_lb+p.held_lb);
    assert.ok(Number.isFinite(p.packable_lb));
  }
  for(const item of items){
    const p=catalog.find(r=>r.product_id===item.product_id);
    assert.equal(item.orders.reduce((sum,o)=>sum+o.remaining_lb,0),p.owed_lb);
    assert.equal(item.orders.reduce((sum,o)=>sum+o.short_lb,0),item.short_lb);
    assert.equal(item.short_lb,p.owed_lb-p.on_hand_lb);
    assert.equal(item.short_cases,Math.ceil(item.short_lb/p.case_size_lb));
    assert.equal(p.packable_lb,Math.min(item.short_lb,item.source?.free_lb??0));
    if(item.source){
      const source=catalog.find(r=>r.product_id===item.source.product_id);
      assert.equal(item.batches,Math.ceil((item.short_lb-p.packable_lb)/source.batch_lb));
    }
  }
  assert.ok(items.some(i=>i.source&&i.short_lb<i.source.free_lb));
});

async function openStock(t,lang='en',person='Michael',clock=false){
  const {startStaticServer}=await import('./visual/lib/server.mjs');
  const {installApiStub,buildTokenTable,loadFixture,API_HOST}=await import('./visual/lib/stub.mjs');
  const {stockFixture}=await import('./visual/stock-fixture.mjs');
  const tokens=buildTokenTable(new Date('2031-06-18T03:59:59Z'));
  const response=stockFixture(tokens);
  const server=await startStaticServer(path.resolve(__dirname,'../dashboard'));
  t.after(()=>server.close());
  const browser=await chromium.launch();
  t.after(()=>browser.close());
  const context=await browser.newContext({viewport:{width:1440,height:980},timezoneId:'Asia/Tokyo'});
  await context.route('**/*',route=>route.request().url().startsWith(server.origin+'/')?route.continue():route.abort());
  await installApiStub(context,tokens,{});
  await context.addInitScript(({lang,person})=>{
    localStorage.setItem('fl-person',JSON.stringify({id:person,display_name:person}));
    localStorage.setItem('fl-language',lang);localStorage.setItem('dashboard-theme','dark');
  },{lang,person});
  const page=await context.newPage(),errors=[];
  page.on('pageerror',e=>errors.push(e.message));
  t.after(()=>assert.deepEqual(errors,[]));
  page.setDefaultTimeout(5000);
  if(clock)await page.clock.install();
  await page.route('**://'+API_HOST+'/production/to-make?stock=true',route=>
    route.fulfill({json:response,headers:{'Access-Control-Allow-Origin':'*'}}));
  await page.route('**://'+API_HOST+'/supplies/inventory*',async route=>
    route.fulfill({json:{...await loadFixture('supplies-inventory.json',tokens),stock_levels_available:person==='Michael'}}));
  await page.route('**://'+API_HOST+'/dashboard/api/inventory/20/lot-history',route=>
    route.fulfill({json:{product_id:20,product_name:'Halo coconut curls',product_type:'ingredient',unit:'lb',
      lots:[{lot_code:'00J31',remaining:1321.25},{lot_code:'00K74',remaining:82100}]}}));
  await page.goto(server.origin+'/?section=stock&view=fill');
  await page.waitForSelector('.stock-short');
  return {page,response,view:key=>page.locator('.stock-views [data-view='+key+']').click()};
}

test('Shortages show verified supply, blockers, units and affected order detail',async t=>{
  const {page,response}=await openStock(t);
  assert.equal(await page.locator('#tab-stock h3').first().innerText(),'Shortages (8)');
  const rows=page.locator('.stock-short tbody tr:has(details)');
  assert.equal(await rows.count(),response.items.length);
  assert.equal(await page.locator('.stock-short thead th').count(),6);
  for(const [i,pattern] of [/Ingredients available.*1 batch to make/s,/No open purchase order/,
    /Earliest.*456 cases.*7,296 lb.*288 cases.*4,608 lb/s,
    /8 batches blocked.*168 lb short of 264 lb required.*112 lb available/s,
    /Due today.*Enough to pack.*13,739.5 lb in stock.*73.5 lb covers this shortage/s,/Due tomorrow.*Delivery date missing/s,
    /Due Jun 21.*Delivery expected/s,/Date unknown.*Delivery overdue/s].entries())
    assert.match(await rows.nth(i).innerText(),pattern);
  assert.equal(await page.locator('#stock-time').textContent(),'Updated 11:59 PM');
  const box=rows.nth(2).locator('details'),summary=box.locator('summary');
  assert.equal(await summary.innerText(),'View 4 affected orders');
  await summary.press('Enter');
  const detail=page.locator('.stock-orders');
  await detail.waitFor();
  assert.equal(await summary.innerText(),'Hide affected orders');
  assert.equal(await summary.getAttribute('aria-controls'),await detail.getAttribute('id'));
  const lines=detail.locator('[role=row]');
  assert.equal(await lines.count(),5);
  assert.deepEqual(await lines.first().locator('[role=columnheader]').allInnerTexts(),['Order','Customer','Due','Short']);
  assert.match(await detail.innerText(),/Jun 8.*Jun 11/s);
  const cells=lines.nth(1).locator('[role=cell]');
  assert.equal(await cells.count(),4);
  assert.equal(await cells.last().locator('strong').innerText(),'26 cases');
  assert.match(await cells.last().innerText(),/416 lb/);
  await summary.press('Space');
  await detail.waitFor({state:'detached'});
  assert.equal(await summary.getAttribute('aria-controls'),null);
  assert.equal(await summary.innerText(),'View 4 affected orders');
  assert.ok(await summary.evaluate(e=>e===document.activeElement));
});

test('Remaining is one nine-column table with grouped headings and exact zero and nonzero pairs',async t=>{
  const {page,response}=await openStock(t);
  const table=page.locator('.stock-remaining'),rows=table.locator('tbody tr');
  const model=stock.groups(response);
  assert.equal(await table.count(),1);
  assert.equal(await rows.count(),model.enough.length+model.extra.length);
  assert.deepEqual(await table.locator('thead tr:first-child th').evaluateAll(cells=>cells.map(c=>[c.colSpan,c.rowSpan])),
    [[1,2],[2,1],[2,1],[2,1],[1,2],[1,2]]);
  assert.deepEqual(await table.locator('thead tr:last-child th').allTextContents(),['Cases','lb','Cases','lb','Cases','lb']);
  const values=i=>rows.nth(i).locator('td').allInnerTexts();
  assert.deepEqual((await values(0)).slice(0,6),['31','496','11','176','20','320']);
  assert.deepEqual(await values(1),['137','2,192','0','0','137','2,192','Halo coconut spirals','0']);
  assert.deepEqual((await values(2)).slice(0,6),['42','675','0','0','42','675']);
  assert.deepEqual(await values(3),['261','2,088','0','0','261','2,088','Lunar Lattice #61','3,231.25']);
  const colors=()=>table.evaluate(e=>[e.rows[0].cells[3],...Array.from(e.rows[1].cells).slice(4),
    ...Array.from(e.rows[3].cells).slice(5,7)].map(cell=>getComputedStyle(cell).backgroundColor));
  assert.deepEqual(await colors(),[...Array(3).fill('rgb(50, 75, 57)'),...Array(2).fill('rgb(34, 54, 41)')]);
  await rows.nth(1).hover();
  assert.deepEqual((await colors()).slice(3),Array(2).fill('rgb(43, 67, 50)'));
});

test('Coverage uses raw urgency and discloses every open order before any reorder instruction',async t=>{
  const {page,response,view}=await openStock(t);
  await view('buy');
  const row=label=>page.locator('.stock-ingredients tbody tr').filter({has:page.getByRole('rowheader',{name:label,exact:true})});
  for(const [name,days,action] of [['Starfall petals','0','Order required'],['Snowbell crisps','Less than 1 day','Order required'],
    ['Skyfruit peel','5.9','Order required'],['Prism seeds','12','Delivery date missing'],
    ['Ember kernels','17','Order soon'],['Halo coconut curls','No use','—'],['Moonroot meal','576','Short now 168 lb']]){
    assert.equal(await row(name).locator('td').nth(2).innerText(),days);
    assert.ok((await row(name).locator('td').last().innerText()).includes(action));
  }
  const missing=await row('Prism seeds').innerText();
  assert.match(missing,/82.75 lb · PO 00F517.*Ask Fablemoon Supply/s);
  assert.doesNotMatch(missing,/Order required/);
  assert.match(await row('Comet oil').innerText(),/Delivery overdue.*PO 00F401.*Delivery expected.*PO 00F689/s);
  assert.equal(await page.locator('.stock-heading span').count(),1);
  const oil=response.catalog.find(p=>p.product_id===17);
  oil.deliveries[0].outstanding_lb=0.0364;
  response.catalog[0].used_lb=null;
  await page.reload();
  assert.match(await row('Comet oil').innerText(),/0.0364 lb/);
  assert.match(await row('Skyfruit peel').innerText(),/Unknown/);
});

test('Follow aligns packed subrows and keeps each family total when empty recipes are shown',async t=>{
  const {page,view,response}=await openStock(t);
  await view('follow');
  const table=page.locator('.stock-recipes').first();
  assert.equal(await table.locator('thead th').count(),5);
  assert.equal(await table.locator('.stock-designation').count(),3);
  const set=table.locator('tbody').nth(2);
  assert.equal(await set.locator('tr').count(),3);
  assert.equal(await set.locator('th[scope=rowgroup]').getAttribute('rowspan'),'3');
  assert.match(await set.innerText(),/3,231.25 lb.*About 11.2 batches.*2,088.*261.*344.*43.*2,688.*168/s);
  assert.match(await table.locator('tbody').nth(5).innerText(),/About 7 batches.*None packed/s);
  assert.ok(!(await table.innerText()).includes('7.0 batches'));
  const totals=page.locator('.stock-total strong');
  const expected=response.catalog.filter(p=>p.kind==='batch'&&p.family==='granola').reduce((sum,p)=>sum+p.on_hand_lb,0);
  assert.deepEqual(await totals.allInnerTexts(),[expected.toLocaleString('en-US')+' lb','0 lb','0 lb']);
  const toggle=page.locator('.stock-recipe-summary button');
  await toggle.press('Space');
  assert.equal(await toggle.getAttribute('aria-pressed'),'true');
  assert.equal(await page.getByText('Driftwood carton').count(),1);
  assert.equal(await totals.first().innerText(),expected.toLocaleString('en-US')+' lb');
  await toggle.press('Enter');
  assert.equal(await page.getByText('Driftwood carton').count(),0);
});

test('Stock filters work together, count products and restore the list after lot history',async t=>{
  const {page,response,view}=await openStock(t);
  await view('all');
  const rows=page.locator('.stock-all tbody tr'),search=page.locator('.stock-search input');
  const visible=stock.inventoryRows(response.catalog,{});
  const count=page.locator('.stock-results');
  assert.equal(await count.innerText(),visible.length+' products');
  assert.deepEqual(await rows.locator('td:nth-child(2)').allTextContents(),visible.map(p=>p.sku));
  assert.deepEqual(await rows.locator('td:nth-child(4) strong').allTextContents(),
    visible.map(p=>(p.on_hand_lb+p.held_lb).toLocaleString('en-US')));
  assert.deepEqual((await rows.nth(3).locator('td').allInnerTexts()).slice(2,5),['23,485.875','8,947','62.1']);
  assert.match(await rows.first().innerText(),/—.*—.*View 2 lots/s);
  for(const group of await page.locator('.stock-filters [role=group]').all()){
    const buttons=group.locator('button');
    for(const button of await buttons.all()){
      await button.click();
      assert.equal(await button.getAttribute('aria-pressed'),'true');
      assert.equal(await group.locator('[aria-pressed=true]').count(),1);
    }
    await buttons.first().click();
  }
  await search.fill(' 00K74 ');
  await page.locator('.stock-filters button[value=ingredient]').click();
  await page.locator('.stock-filters button[value=coconut]').click();
  assert.equal(await count.innerText(),'1 of '+visible.length+' products');
  assert.equal(await rows.count(),1);
  const lot=rows.locator('summary');
  await lot.press('Enter');
  assert.equal(await rows.locator('.lot-link:visible').count(),2);
  await rows.locator('.lot-link').first().click();
  await page.waitForSelector('#lot-panel-overlay:not(.hidden)');
  await page.locator('#lot-panel-close').click();
  await lot.press('Space');
  assert.equal(await rows.locator('.lot-link:visible').count(),0);
  await rows.locator('a').click();
  await page.waitForURL('**/lot-history.html?product_id=20');
  await page.waitForSelector('#historyContent table');
  assert.match(await page.locator('#historyTitle').innerText(),/Halo coconut curls/);
  await page.goBack();
  await page.waitForSelector('.stock-all');
  assert.equal(await search.inputValue(),' 00K74 ');
  assert.deepEqual(await page.locator('.stock-filters [aria-pressed=true]').evaluateAll(b=>b.map(x=>x.value)),['ingredient','coconut']);
  await search.fill('nothing matches');
  assert.equal(await rows.count(),0);
  assert.match(await count.innerText(),/^0 of /);
  await page.locator('.stock-filters button[value=sprinkles]').click();
  await search.fill('0023');
  assert.equal(await rows.count(),0);
  await page.locator('.stock-zero input').check();
  assert.equal(await rows.count(),1);
  assert.match(await rows.innerText(),/0 lots/);
  await search.fill('petals');
  assert.equal(await rows.count(),1);
});

test('Manage stock preserves owner-only commands, archive marks and the minimums link',async t=>{
  const {page,view}=await openStock(t);
  await view('buy');
  await page.locator('.stock-levels').click();
  await page.waitForURL('**/stock-levels.html');
  await page.goBack();
  await view('all');
  const manage=page.locator('.stock-tools summary');
  await manage.press('Enter');
  const toggle=page.locator('[data-archive-toggle=stock]');
  await toggle.check();
  await page.locator('.stock-zero input').check();
  const tag=page.locator('.stock-all .archived-tag');
  assert.equal(await tag.innerText(),'Archived');
  const bulk=page.locator('[data-archive-bulk=stock]');
  assert.ok(await bulk.isDisabled());
  await page.locator('.stock-admin .archive-select').first().check();
  assert.ok(await bulk.isEnabled());
  await bulk.click();
  await page.locator('[data-archive-cancel]').click();
  await page.locator('.stock-admin [data-archive-one]').first().click();
  await page.keyboard.press('Escape');
  await page.locator('.stock-admin [data-archive-restore]').click();
  await page.locator('[data-archive-cancel]').click();
  await manage.press('Space');
  assert.ok(await tag.isVisible());
  assert.equal(await page.locator('.stock-admin button:visible').count(),0);
});

test('Spanish Stock keeps floor permissions and one-click choices at phone width',async t=>{
  const {page,view}=await openStock(t,'es','Arturo');
  await page.setViewportSize({width:390,height:820});
  assert.match(await page.locator('.stock-short').innerText(),/Ingredientes disponibles/);
  for(const key of ['fill','buy','follow','all']){
    await view(key);
    assert.equal(await page.evaluate(()=>document.documentElement.scrollWidth-innerWidth),0);
    const issues=await page.locator('.stock-grid').evaluateAll(tables=>tables.flatMap(table=>{
      const wrap=table.parentElement;
      wrap.scrollLeft=wrap.scrollWidth;wrap.scrollTop=80;
      const row=table.tBodies[0].rows[0];
      const name=row.cells[0].getBoundingClientRect(),end=row.cells[row.cells.length-1].getBoundingClientRect();
      const region=wrap.getBoundingClientRect(),header=table.tHead.getBoundingClientRect();
      return Math.abs(header.top-region.top)>1||Math.abs(name.left-region.left)>1||name.right>end.left+1?
        [table.className]:[];
    }));
    assert.deepEqual(issues,[]);
    if(key==='buy')assert.equal(await page.locator('.stock-levels:visible').count(),0);
    if(key==='follow')assert.match(await page.locator('.stock-total').first().innerText(),/Total por empacar/);
  }
  assert.equal(await page.locator('.stock-filters button:visible').count(),11);
  assert.match(await page.locator('.stock-tools').innerText(),/Incluir inventario en cero.*Administrar inventario/s);
  await page.locator('.stock-tools summary').click();
  assert.equal(await page.locator('[data-archive-bulk=stock],.stock-admin button').count(),0);
  await page.locator('[data-archive-toggle=stock]').check();
  await page.locator('.stock-zero input').check();
  assert.equal(await page.locator('.stock-all .archived-tag').innerText(),'Archivado');
});

test('Stock distinguishes packable weight, multiple blockers, missing data and out-of-scope items',async t=>{
  const {page,response,view}=await openStock(t);
  const item=response.items[3];
  response.catalog.find(p=>p.product_id===item.product_id).packable_lb=64;
  const oil=response.catalog.find(p=>p.product_id===17);
  response.catalog.find(p=>p.product_id===item.source.product_id).recipe.push(oil.product_id);
  item.missing.push({product_id:oil.product_id,product:oil.name,short_lb:40,needed_lb:952,
    next_delivery:oil.deliveries[0],yoshon_only:false});
  const peel=response.catalog.find(p=>p.product_id===11);
  peel.owed_lb=129;
  const buy=response.items[1];
  response.items.push({...buy,product_id:peel.product_id,product:peel.name,sku:peel.sku,
    on_hand_lb:peel.on_hand_lb,owed_lb:peel.owed_lb,short_lb:41.625,short_cases:null,
    orders:[{...buy.orders[0],order_id:6901,order_number:'DEMO-A7',remaining_lb:peel.owed_lb,short_lb:41.625}]},
    {...buy,product:'Quasar sleeves',product_id:888,sku:'TEST-X',
      orders:[{...buy.orders[0],order_id:8332,order_number:'DEMO-B8'}],
      next_delivery:{reference_number:'00F891',supplier:'Demo Cartons',expected_lb:361,expected_date:null}});
  response.items[0].ingredients='unknown';
  response.as_of=null;
  await page.reload();
  await page.waitForSelector('.stock-short');
  assert.match(await page.locator('.stock-short tbody tr:has(details)').nth(3).innerText(),
    /8 batches blocked.*Moonroot meal.*Comet oil.*PO 00F401.*PO 00F689.*112 lb in stock.*64 lb covers part of this shortage/s);
  assert.match(await page.locator('.stock-body').innerText(),/Quasar sleeves.*Outside the Stock catalog.*PO 00F891.*Incomplete recipe/s);
  assert.equal(await page.locator('#stock-time').innerText(),'');
  await view('buy');
  assert.match(await page.locator('.stock-ingredients').first().innerText(),/Short now 41.625 lb · Orders/);
  response.catalog=null;
  await page.reload();
  await page.getByText('Stock failed to load. Refresh to retry.').waitFor();
  assert.equal(await page.locator('.stock-grid').count(),0);
});

test('A pending read has no zero or stale action, and a failed response can recover',async t=>{
  const {page,response}=await openStock(t);
  let release;
  const gate=new Promise(resolve=>{release=resolve;});
  const pattern='**/production/to-make?stock=true';
  await page.route(pattern,async route=>{
    await gate;
    await route.fulfill({json:{},headers:{'Access-Control-Allow-Origin':'*'}});
  });
  await page.reload({waitUntil:'domcontentloaded'});
  await page.locator('.stock-body').getByText('Loading…').waitFor();
  assert.equal(await page.locator('.stock-grid').count(),0);
  release();
  await page.locator('.stock-body').getByText('Stock failed to load. Refresh to retry.').waitFor();
  await page.unroute(pattern);
  await page.route(pattern,route=>route.fulfill({json:response,headers:{'Access-Control-Allow-Origin':'*'}}));
  await page.locator('#refresh-btn').click();
  await page.waitForSelector('.stock-short');
  assert.equal(await page.locator('.stock-short tbody tr:has(details)').count(),8);
});

test('A table click and two-axis scrolling keep the two-minute update and the same position',async t=>{
  const {page,response,view}=await openStock(t,'en','Michael',true);
  await view('all');
  const wrap=page.locator('.stock-scroll:has(.stock-all)');
  const position=()=>wrap.evaluate(e=>[scrollY,e.scrollLeft,document.activeElement===e]);
  for(const width of [1440,390]){
    await page.setViewportSize({width,height:720});
    await page.locator('.stock-all tbody th').first().click();
    await wrap.focus();
    await wrap.evaluate(e=>{e.scrollLeft=317;scrollTo(0,643);});
    const before=await position();
    assert.deepEqual(before,[643,width===390?317:0,true]);
    const name='Demo label '+width;
    response.catalog.find(p=>p.product_id===20).name=name;
    await page.clock.fastForward(120000);
    await page.getByRole('rowheader',{name,exact:true}).waitFor();
    assert.deepEqual(await position(),before);
  }
});

test('Quiet refresh waits for search, open details, menus and an in-flight save',async t=>{
  const {page,view}=await openStock(t,'en','Michael',true);
  let reads=0;
  page.on('request',r=>{if(r.url().endsWith('/production/to-make?stock=true'))reads++;});
  const paused=async()=>{
    await page.clock.fastForward(120000);
    await page.evaluate(()=>new Promise(resolve=>requestAnimationFrame(()=>resolve())));
    assert.equal(reads,0);
  };
  const orders=page.locator('.stock-short summary').first();
  await orders.click();
  await paused();
  await orders.click();
  await view('all');
  const field=page.locator('.stock-search input');
  await field.fill('lunar');
  await paused();
  await field.fill('');
  const menu=page.locator('.stock-tools summary');
  await menu.click();
  await paused();
  let finish;
  const saving=new Promise(resolve=>{finish=resolve;});
  await page.route('**/admin/products/archive',async route=>{
    await saving;
    await route.fulfill({json:{ok:true},headers:{'Access-Control-Allow-Origin':'*'}});
  });
  await page.locator('.stock-admin [data-archive-one]').first().click();
  await page.locator('[data-archive-ok]').click();
  await page.waitForFunction(()=>FLArchive.isSaving());
  await menu.click();
  await paused();
  finish();
  await page.waitForFunction(()=>!FLArchive.isSaving());
  await page.waitForSelector('.stock-all');
});

test('Desktop uses the page scrollbar, pinned headings and keyboard-only navigation outlines',async t=>{
  const {page,view}=await openStock(t);
  const selected=page.locator('.stock-views button[aria-pressed=true]');
  await view('fill');
  const outline=locator=>locator.evaluate(e=>getComputedStyle(e).outlineStyle);
  assert.equal(await outline(selected),'none');
  await page.keyboard.press('Tab');
  await page.keyboard.press('Shift+Tab');
  assert.equal(await outline(selected),'solid');
  const colors=await page.evaluate(()=>['#tab-stock','.stock-short tbody th','.stock-short thead th',
    '.stock-views [aria-pressed=true]'].map(s=>getComputedStyle(document.querySelector(s)).backgroundColor));
  assert.deepEqual(colors,['rgb(23, 31, 26)','rgb(28, 38, 32)','rgb(41, 59, 48)','rgb(49, 85, 59)']);
  assert.deepEqual(await page.locator('.stock-remaining tbody tr').nth(1).evaluate(row=>
    [0,7].map(i=>+getComputedStyle(row.cells[i]).fontWeight>=700)),[true,true]);
  for(const key of ['fill','buy','follow','all']){
    await view(key);
    assert.ok(await page.locator('.stock-scroll').evaluateAll(els=>els.every(el=>el.scrollHeight===el.clientHeight)));
    const table=page.locator('.stock-grid').first();
    await table.evaluate(el=>scrollBy(0,el.getBoundingClientRect().top+60));
    await page.waitForFunction(()=>Math.abs(document.querySelector('.stock-grid thead').getBoundingClientRect().top-
      document.querySelector('.fl-topbar').getBoundingClientRect().bottom)<1);
  }
});

for(const language of ['en','es']){
  const es=language==='es';
  test('Open purchases, current needs and neutral expected dates in '+language,async t=>{
    const {page,response,view}=await openStock(t,language);
    const rows=page.locator('.stock-short tbody tr:has(details)');
    const late=es?'Después de la fecha necesaria':'After needed-by date';
    assert.ok((await rows.nth(6).innerText()).includes(late));
    assert.equal(await rows.nth(6).locator('.stock-status .stock-symbol,.stock-ready').count(),0);
    assert.equal(await rows.nth(6).locator('.stock-po-gap').count(),0);
    assert.equal(await rows.nth(5).locator('.stock-po-gap').innerText(),es?
      '37.25 lb en pedido · menos de las 144 lb que faltan':'37.25 lb on order · less than the 144 lb short');
    assert.ok((await rows.nth(4).innerText()).includes(es?'73.5 lb cubren este faltante':'73.5 lb covers this shortage'));
    await view('buy');
    const list=page.locator('.stock-ingredients tbody tr');
    assert.match(await list.first().innerText(),/Moonroot meal.*576.*168 lb.*Cloudcap Squares/s);
    assert.ok(await list.first().locator('.stock-symbol').isVisible());
    assert.ok((await list.first().innerText()).includes(es?'Se requiere pedido':'Order required'));
    const original=await list.locator('th').allInnerTexts();
    response.catalog.find(p=>p.product_id===54).packable_lb=0;
    const meal=response.catalog.find(p=>p.product_id===19);
    const po=(ref,qty)=>({reference_number:ref,supplier:'Demo Aether',expected_lb:qty,outstanding_lb:qty,
      expected_date:response.items[6].first_date});
    meal.deliveries=[po('NX-A',3.1746),po('NX-B',19.76)];
    meal.used_lb=0;
    const direct=response.catalog.find(p=>p.product_id===21);
    direct.owed_lb=direct.on_hand_lb+71.5;
    const purchase=response.items[1];
    const extra=(id,name,owed,onHand,ref)=>({...purchase,product_id:id,product:name,sku:ref,
      short_cases:null,short_lb:owed-onHand,owed_lb:owed,on_hand_lb:onHand,
      orders:[{...purchase.orders[0],order_number:ref,order_id:id+8200,remaining_lb:owed,short_lb:owed-onHand}]});
    response.items.push(extra(direct.product_id,direct.name,direct.owed_lb,direct.on_hand_lb,'DM-R'),
      {...extra(801,'Demo paper crowns',71.5,0,'DM-U'),deliveries:meal.deliveries,next_delivery:meal.deliveries[0]});
    await page.reload();
    await list.first().waitFor();
    const promoted=await list.locator('th').allInnerTexts();
    assert.deepEqual(promoted.slice(0,2),[meal.name,direct.name]);
    assert.deepEqual(promoted.slice(2),original.filter(s=>s!==meal.name&&s!==direct.name));
    assert.match(await list.first().innerText(),/22\.9346 lb.*168 lb.*NX-A.*NX-B/s);
    assert.ok((await list.first().innerText()).includes(late));
    assert.ok((await list.nth(1).innerText()).includes(es?'Faltan ahora 71.5 lb':'Short now 71.5 lb'));
    await view('fill');
    assert.match(await page.locator('.stock-outside').innerText(),/Demo paper crowns.*22\.9346 lb.*71\.5 lb.*NX-A.*NX-B/s);
    assert.match(await rows.nth(3).innerText(),/22\.9346 lb.*168 lb.*NX-A.*NX-B/s);
    assert.ok((await rows.nth(3).innerText()).includes(es?'0 lb para este faltante':'0 lb toward this shortage'));
  });

  test('Order detail focus, partial cases and lot history alignment in '+language,async t=>{
    const {page,response,view}=await openStock(t,language);
    const item=response.items[2];
    // Split a case across two orders. Their combined short weight stays fixed.
    for(const [i,change] of [[0,-0.25],[1,0.25]]){
      item.orders[i].short_lb+=change;
      item.orders[i].remaining_lb+=change;
    }
    await page.reload();
    const link=page.locator('.stock-short summary').nth(2);
    await link.press('Enter');
    const panel=page.locator('.stock-orders');
    await panel.waitFor();
    assert.equal(await link.innerText(),es?'Ocultar pedidos afectados':'Hide affected orders');
    assert.deepEqual(await panel.locator('[role=columnheader]').allInnerTexts(),
      es?['Pedido','Cliente','Fecha','Falta']:['Order','Customer','Due','Short']);
    assert.equal(await panel.locator('[role=row]').nth(1).locator('[role=cell]').last().innerText(),'415.75 lb');
    assert.ok(await link.evaluate(el=>{
      const css=getComputedStyle(el);
      return parseFloat(css.outlineOffset)>0&&parseFloat(css.paddingLeft)>=4&&parseFloat(css.paddingBlockStart)>=4;
    }));
    await link.press('Space');
    await panel.waitFor({state:'detached'});
    await view('all');
    await page.locator('.stock-zero input').check();
    const links=page.locator('.stock-lots a');
    for(const width of [1440,1280,390]){
      await page.setViewportSize({width,height:850});
      const positions=await links.evaluateAll(els=>els.map(el=>el.getBoundingClientRect().left));
      assert.ok(positions.length>2&&Math.max(...positions)-Math.min(...positions)<1);
    }
  });
}
