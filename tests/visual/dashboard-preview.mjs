// Local only. All API calls are intercepted and answered from synthetic fixtures.
import path from 'node:path';
import fs from 'node:fs/promises';
import assert from 'node:assert/strict';
import {chromium} from 'playwright';
import {startStaticServer} from './lib/server.mjs';
import {installApiStub,buildTokenTable,loadFixture,API_HOST} from './lib/stub.mjs';

const output=process.argv[2];
assert(output,'Supply a screenshot directory outside the repository');
await fs.mkdir(output,{recursive:true});
const server=await startStaticServer(path.resolve('dashboard'));
const browser=await chromium.launch();
const tokens=buildTokenTable(),today=tokens.get('{{TODAY}}');
const product=(product_id,name,kind,on_hand_lb,extra={})=>({
  product_id,name,kind,on_hand_lb,family:'granola',held_lb:0,recipe:[],owed_lb:0,used_lb:0,deliveries:[],
  lots:on_hand_lb?[{code:'TEST-'+product_id,lb:on_hand_lb}]:[],...extra
});
const catalog=[
  product(1,'Apple & maple clusters with whole rolled grains · resealable family pouch','finished',210,{case_size_lb:10,parent:2,owed_lb:390,packable_lb:160}),
  product(2,'Apple and maple oat batch — extra toasted','batch',160,{batch_lb:80,recipe:[3,4]}),
  product(3,'Rolled oats','ingredient',120,{used_lb:600}),
  product(4,'Dried apples — unsweetened thin slices','ingredient',144,{used_lb:240,deliveries:[{expected_lb:37,expected_date:null}]}),
  product(5,'Cinnamon','ingredient',18,{used_lb:66,deliveries:[{expected_lb:55,expected_date:tokens.get('{{TODAY+2}}')}]}),
  product(6,'Shredded coconut','ingredient',415,{family:'coconut'}),
  product(7,'Coconut batch','batch',0,{family:'coconut',recipe:[6]}),
  product(8,'Coconut flakes','finished',350,{family:'coconut',case_size_lb:25,parent:7,owed_lb:150}),
  product(9,'Vanilla sprinkles','finished',320,{family:'sprinkles',case_size_lb:10})
];
// Deterministic sample catalog. No actual products, customers or balances are fetched.
const flavors=['Orchard fruit and pumpkin seed','Maple pecan and sea salt','Vanilla bean and toasted rice',
  'Spiced pear and brown sugar','Cocoa nib and hazelnut','Apricot, ginger and oat clusters'];
for(let i=0;i<26;i++){
  const family=['granola','granola','coconut','graham','chips','sprinkles'][i%6];
  const id=100+i*5,flavor=flavors[i%flavors.length],suffix=' · '+(i+1);
  const batch=family==='coconut'||i%3===1?0:37*(i+2);
  catalog.push(product(id,flavor+' '+family+' batch'+suffix,'batch',batch,
    {family,recipe:[family==='coconut'?6:id+1],batch_lb:112}));
  catalog.push(product(id+1,flavor+' concentrate'+suffix,'ingredient',i%3?0:i*57,
    {family,used_lb:i%3?0:31*i}));
  for(let j=0;j<3;j++){
    const size=[8,12,20][j],qty=i%3!==1&&j===0?(i+3)*size:0;
    catalog.push(product(id+2+j,flavor+' '+family+' · '+['bulk carton','single portion snack pouches','display tray'][j]+suffix,
      'finished',qty,{family,parent:id,case_size_lb:size,sku:'DEMO-'+id+'-'+j}));
  }
}
catalog.push(product(701,'Unsweetened flakes · fine cut','ingredient',-9,{family:'coconut'}),
  product(702,'Toasted oat clusters · trial batch','batch',0,{held_lb:126,lots:[{code:'TEST-HOLD',lb:126,held:true}]}));
const items=[{product_id:1,product:catalog[0].name,owed_lb:390,short_lb:180,short_cases:18,on_hand_lb:210,held_lb:0,
  first_date:today,source:{product_id:2,product:catalog[1].name,free_lb:160},ingredients:'enough',how:'make',batches:1,missing:[],
  orders:[{order_number:'TEST',remaining_lb:390,short_lb:180,requested_ship_date:today}]}];
const devices={computer:[1440,960],landscape:[1180,820],portrait:[820,1180],phone:[390,844]};
const errors=[];
async function capture(device,lang,theme){
  const [width,height]=devices[device],mobile=device!=='computer';
  const context=await browser.newContext({viewport:{width,height},hasTouch:mobile,isMobile:mobile,timezoneId:'America/New_York'});
  await context.route('**/*',route=>route.request().url().startsWith(server.origin+'/')?route.continue():route.abort());
  await installApiStub(context,tokens,{});
  await context.addInitScript(({theme,lang,mobile})=>{
    localStorage.setItem('fl-person',JSON.stringify({id:mobile?'Arturo':'Michael'}));
    localStorage.setItem('dashboard-theme',theme);localStorage.setItem('fl-language',lang);
  },{theme,lang,mobile});
  const page=await context.newPage();
  page.setDefaultTimeout(4500);
  page.on('pageerror',e=>{errors.push(String(e));console.error(e.stack);});
  await page.route('**://'+API_HOST+'/**',async route=>{
    const pathname=new URL(route.request().url()).pathname;
    if(route.request().method()!=='GET')return route.fallback();
    const mock={
      '/production/to-make':{catalog,items,today,next_due:today,as_of:tokens.get('{{NOW}}')},
      '/notices/count':{available:true,unread:2},
      '/supplies/inventory':{...await loadFixture('supplies-inventory.json',tokens),stock_levels_available:true}
    };
    if(!mock[pathname])return route.fallback();
    await route.fulfill({json:mock[pathname],headers:{'Access-Control-Allow-Origin':'*'}});
  });
  const prefix=[device,lang,theme].join('-');
  async function shot(key,fullPage=false){
    await page.evaluate(()=>document.fonts.ready);
    await page.evaluate(()=>new Promise(done=>requestAnimationFrame(()=>requestAnimationFrame(()=>done()))));
    const diff=await page.evaluate(()=>document.documentElement.scrollWidth-innerWidth);
    if(diff>1)errors.push(prefix+' '+key+' overflow '+diff);
    await page.screenshot({path:path.join(output,prefix+'-'+key+'.png'),fullPage,animations:'disabled'});
  }
  try{
    if(device==='computer'&&theme==='light'&&lang==='en'){
      const flag='**/layout-default.js*';
      let enabled=false;
      await page.route(flag,route=>route.fulfill({contentType:'text/javascript',body:'window.FL_NEW_LAYOUT='+enabled+';'}));
      await page.goto(server.origin+'/');
      await page.evaluate(()=>localStorage.setItem('fl-layout','new'));
      await page.reload();
      assert.equal(await page.locator('html').getAttribute('data-layout'),null);
      enabled=true;
      await page.reload();
      assert.equal(await page.locator('html').getAttribute('data-layout'),'new');
      enabled=false;
      await page.evaluate(()=>localStorage.setItem('fl-layout','new'));
      await page.reload();
      assert.equal(await page.locator('html').getAttribute('data-layout'),null);
      await page.unroute(flag);
    }
    await page.goto(server.origin+'/?layout=new');
    await page.waitForFunction(()=>document.querySelector('#count-fill')?.textContent==='1'&&!document.querySelector('#refresh-btn.loading'));
    if(mobile){
      const actions=await page.locator('.floor-primary a,.floor-secondary a').evaluateAll(links=>
        links.map(a=>[new URL(a.href).searchParams.get('action'),a.getBoundingClientRect().height]));
      assert.deepEqual(actions.map(([action])=>action),['pack','make','ship','receive','count','adjust','found']);
      assert.ok(actions.every(([,height])=>height>=48));
      assert.equal(await page.locator('#list-alerts #health-badge').count(),0);
    }
    assert.equal(await page.locator('#count-buy').textContent(),'2');
    assert.equal(await page.locator('#global-search').getAttribute('placeholder'),lang==='en'?
      'Search SKU, lot, order, customer, receipt…':'Buscar SKU, lote, pedido, cliente, recibo…');
    await shot('home');
    if(mobile){
      await page.locator('#floor-pack').evaluate(e=>e.scrollIntoView({block:'center',behavior:'instant'}));
      await shot('packing');
      await page.evaluate(()=>scrollTo({top:0,behavior:'instant'}));
      const due=await page.locator('#floor-due strong').first().textContent();
      assert.equal(await page.locator('#fl-tabbar [data-count=ship]').textContent(),due);
      assert.equal(due,'3');
      await page.locator('#fl-tabbar a').nth(2).click();
      await page.waitForSelector('#so-tab-overdue[aria-selected=true]');
      await page.waitForSelector('#orders-table-container .order-row');
      assert.equal(await page.locator('#orders-table-container .order-row').count(),Number(due));
      assert.equal(await page.locator('#fl-tabbar [data-count=ship]').textContent(),due);
      await page.locator('#fl-tabbar a').first().click();
      await page.waitForFunction(()=>document.querySelector('#count-fill')?.textContent==='1'&&!document.querySelector('#refresh-btn.loading'));
    }else{
      assert.ok(!(await page.locator('.day-card.today').innerText()).includes('Classic Granola'));
      await page.locator('.day-card.today').click();
      assert.ok((await page.locator('#production-calendar-detail').innerText()).includes('Classic Granola'));
      await page.locator('.day-card.today').click();
    }
    await page.evaluate(()=>scrollTo({top:0,behavior:'instant'}));
    await page.locator('.reference-calendar summary').click();
    assert.equal(await page.locator('.mini-calendar-month').count(),3);
    assert.ok(await page.locator('[data-ship-count]:not([data-ship-count="0"])').count()>0);
    await shot('calendar');
    await page.locator('.reference-calendar summary').click();
    if(mobile)await page.locator('#fl-tabbar button').last().click();
    else await page.locator('[data-group=purchasing]').click();
    await shot('menu',false);
    if(mobile)await page.locator('#fl-drawer-close').click();
    await page.locator(mobile?'#fl-tabbar a:nth-child(2)':'[data-group=stock]').click();
    await page.locator('.stock-grid').first().waitFor();
    assert.equal(await page.locator('.stock-views [aria-pressed=true]').getAttribute('data-view'),mobile?'follow':'fill');
    for(const view of ['fill','buy','follow','all']){
      await page.locator('.stock-views [data-view='+view+']').click();
      if(view==='all'&&width<=520){
        const family=page.locator('.stock-filters select').last();
        assert.ok((await family.boundingBox()).width>width*0.7,'Family filter needs room for Spanish');
      }
      await shot(view);
      if(view==='buy'){
        const check=page.locator('.stock-check-order').first();
        await check.evaluate(e=>e.scrollIntoView({block:'center',behavior:'instant'}));
        await shot('open-order');
        await page.evaluate(()=>scrollTo({top:0,behavior:'instant'}));
      }
      if(view==='follow'){
        const coconut=page.locator('.stock-body h3.category-coconut');
        await coconut.evaluate(e=>e.scrollIntoView({block:'center',behavior:'instant'}));
        await shot('coconut');
        await page.evaluate(()=>scrollTo({top:0,behavior:'instant'}));
      }
    }
    assert.equal(await page.locator('.stock-grid tbody tr').count(),catalog.filter(p=>p.held_lb||p.on_hand_lb).length);
    assert.equal(await page.locator('.stock-filters button:visible').count()>0,width>=600);
    await page.locator('.stock-tools .stock-choice').click();
    assert.equal(await page.locator('.stock-grid tbody tr').count(),catalog.length);
    await page.locator('.stock-tools input[type=search]').fill('Vanilla sprinkles');
    assert.equal(await page.locator('.stock-grid tbody tr').count(),1);
    if(process.env.SMOKE){
      if(!mobile){
        for(const file of await fs.readdir('dashboard')){
          if(!file.endsWith('.html')||['staff-access.html','pin.html','index.html'].includes(file))continue;
          await page.goto(server.origin+'/'+file+'?layout=new');
          await page.waitForSelector('.fl-sidebar [data-group=home]');
          assert.equal(await page.locator('.fl-sidebar [data-group]').count(),8,file);
          if(file==='to-make.html')assert.match(page.url(),/section=stock&view=fill/);
          console.log(file,'loaded');
        }
        await page.goto(server.origin+'/?layout=new&section=orders&show=new');
        await page.waitForSelector('#so-modal-overlay:not(.hidden)');
        await page.goto(server.origin+'/?layout=new&section=operations&show=health');
        await page.waitForSelector('dialog[open]');
        await page.goto(server.origin+'/?layout=classic');
        assert.equal(await page.locator('html').getAttribute('data-layout'),null);
        await page.goto(server.origin+'/?layout=new');
        await page.waitForSelector('#count-fill');
        await page.route('**/sales/orders/fulfillment-check*',route=>route.abort());
        await page.locator('#refresh-btn').click();
        await page.waitForSelector('[data-attention=dispatchBlocked][data-check=failed]');
        assert.equal(await page.locator('#clear-line [data-attention=dispatchBlocked]').count(),0);
      }
      await page.goto(server.origin+'/entry.html?layout=new&action=pack');
      await page.waitForSelector('#fl-topbar');
      await shot('entry',false);
      await page.goto(server.origin+'/history.html?layout=new');
      await page.waitForSelector('#fl-topbar');
      await shot('history',false);
    }
    console.log(prefix,'done');
  }catch(e){
    console.error(prefix,e.message);errors.push(prefix);await shot('error',false);
    console.log((await page.locator('body').innerText()).slice(0,850));
  }finally{await context.close();}
}
try{
  if(process.env.CHECK_LAYOUT){
    await capture('computer','en','light');
    await capture('phone','es','dark');
  }else for(const device of Object.keys(devices)){
    if(process.env.SMOKE&&!['computer','phone'].includes(device))continue;
    for(const lang of (process.env.SMOKE?['es']:['en','es'])){
      for(const theme of (process.env.SMOKE?['dark']:['light','dark']))await capture(device,lang,theme);
    }
  }
}finally{await browser.close();await server.close();}
assert.deepEqual(errors,[]);
