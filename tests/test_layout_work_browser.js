/* Real pages and browser navigation. Block the network outside the local
   dashboard and the synthetic API, including all attempted writes. */
const {test,before,after}=require('node:test');
const assert=require('node:assert/strict');
const {chromium}=require('playwright');
const path=require('node:path');
let browser,server,api,tokens;

before(async()=>{
  const {startStaticServer}=await import('./visual/lib/server.mjs');
  api=await import('./visual/lib/stub.mjs');
  tokens=api.buildTokenTable();
  server=await startStaticServer(path.resolve('dashboard'));
  browser=await chromium.launch();
});
after(async()=>{await browser?.close();await server?.close();});

const warning={en:'You have unsaved changes. Leave without saving?',es:'Tienes cambios sin guardar. ¿Salir sin guardar?'};
async function visit(t,url,{person='Michael',lang='en',phone=false,tablet=false,switchOff=false,shellReady=null}={}){
  const viewport=phone?{width:390,height:844}:tablet?{width:820,height:1180}:{width:1440,height:940};
  const context=await browser.newContext({viewport,hasTouch:phone||tablet});
  const errors=[],dialogs=[],state={low:true,fail:false,accept:false};
  t.after(async()=>{await context.close();assert.deepEqual(errors,[]);assert.deepEqual(dialogs,[]);});
  await context.route('**/*',route=>route.request().url().startsWith(server.origin+'/')?route.continue():route.abort());
  await api.installApiStub(context,tokens,{});
  // Exercise rollback and personal previews even when the published default is on.
  if(switchOff)await context.route('**/layout-default.js*',route=>route.fulfill({
    contentType:'text/javascript',body:'window.FL_NEW_LAYOUT = false;'
  }));
  await context.addInitScript(({person,lang})=>{
    localStorage.setItem('fl-person',JSON.stringify({id:person}));
    localStorage.setItem('fl-language',lang);
  },{person,lang});
  const page=await context.newPage();
  page.setDefaultTimeout(7000);
  page.on('pageerror',e=>errors.push(e.message));
  page.on('dialog',async d=>{
    dialogs.push([d.type(),d.message()]);
    if(state.accept)await d.accept();else await d.dismiss();
  });
  await page.route('**://'+api.API_HOST+'/**',route=>{
    const req=route.request(),key=new URL(req.url()).pathname;
    const reply=(json,status=200)=>route.fulfill({status,json,headers:{'Access-Control-Allow-Origin':'*'}});
    if(req.method()==='OPTIONS')return route.fallback();
    if(key==='/receive/open-orders')return reply({available:true,orders:[]});
    if(key==='/auth/whoami')return reply({permissions:{create_order:true,update_order_header:true,update_order_line:true,receive:true}});
    if(key==='/production/to-make')return reply({catalog:[],items:[],as_of:tokens.get('{{NOW}}'),today:tokens.get('{{TODAY}}')});
    if(key==='/supplies/inventory'){
      if(state.fail)return reply({},503);
      const item=(product_id,category,is_low=state.low,active=true)=>({product_id,name:'Example '+product_id,category,is_low,active,on_hand:10,unit:'lb'});
      return reply({items:[item(1,'ingredient'),item(1,'ingredient'),item(2,'packaging'),item(3,'consumable'),
        item(4,'ingredient',false),item(5,'ingredient',true,false),item(6,'finished',true)]});
    }
    if(key==='/dashboard/api/search')return reply({orders:[{order_id:102,order_number:'SAMPLE',customer:'Test buyer'}]});
    if(key==='/purchase-orders')return reply({orders:[],edit:true,batch:true});
    if(key==='/order-drafts')return reply({version:1,missing:[],drafts:[]});
    if(key==='/sales/orders/101/header/prepare')return reply({ticket:'fixture',payload_hash:'fixture',can_commit:true});
    if(key==='/tickets/fixture/commit')return reply({receipt_number:'ORD-270101-001',success:true});
    if(key==='/dashboard/api/notes'&&req.method()==='POST'&&state.fail)return reply({},503);
    return route.fallback();
  });
  if(shellReady)await page.route('**/shell.js*',async route=>{await shellReady;await route.continue();});
  await page.goto(server.origin+url);
  await page.waitForSelector('#fl-topbar');
  const warned=()=>assert.deepEqual(dialogs.splice(0),[['confirm',warning[lang]]]);
  return {page,state,warned,dialogs};
}

test('Low stock uses the existing all-supplies check, opens just those rows and folds only a fresh zero',async t=>{
  const {page,state}=await visit(t,'/?layout=new');
  const chip=page.locator('[data-attention=lowStock]');
  await page.waitForSelector('[data-attention=lowStock][data-check=attention]');
  assert.equal(await chip.locator('[data-att-count]').textContent(),'3');
  await page.waitForSelector('#refresh-btn:not(.loading)');
  const clear=page.locator('#clear-line summary');
  const before=parseInt(await clear.innerText());
  await chip.click();
  assert.deepEqual(await page.locator('#tab-supplies.active .supply-product-name').allTextContents(),['Example 1','Example 2','Example 3']);
  await page.click('[data-supply-tab=all]');
  assert.equal(await page.locator('.supply-item-row').count(),4);
  await page.click('[data-group=home]');
  state.low=false;
  await page.click('#refresh-btn');
  await page.waitForSelector('#clear-line [data-attention=lowStock]',{state:'attached'});
  await page.waitForSelector('#refresh-btn:not(.loading)');
  assert.equal(await chip.isVisible(),false);
  assert.equal(parseInt(await clear.innerText()),before+1);
  state.fail=true;
  await page.click('#refresh-btn');
  await page.waitForSelector('[data-attention=lowStock][data-check=failed]');
  assert.equal(await page.locator('#clear-line [data-attention=lowStock]').count(),0);
});

async function editOrder(page){
  await page.click('.order-expand-toggle[data-order-id="101"]');
  await page.locator('.so-open-detail[data-order-id="101"]').click();
  await page.click('.order-edit-toggle-btn');
  const notes=page.locator('.order-edit-notes');
  await notes.fill('Keep these edits');
  return notes;
}

test('Menu keeps a sales edit, guards replacement search and receipt results, and clears only on save',async t=>{
  const {page,warned,dialogs}=await visit(t,'/?layout=new&section=orders');
  const notes=await editOrder(page);
  await page.click('[data-group=home]');
  await page.click('#home-stock a:last-child');
  await page.waitForSelector('#tab-stock.active [data-view=buy][aria-pressed=true]');
  await page.click('[data-group=sales]');
  await page.click('#list-sales a:first-child');
  assert.equal(await notes.inputValue(),'Keep these edits');
  assert.deepEqual(dialogs,[]);
  await page.fill('#global-search','sample');
  await page.click('.shell-search-result');
  warned();
  await page.fill('#global-search','RCV-270101-001');
  await page.press('#global-search','Enter');
  warned();
  await page.click('.fl-record-btn');
  warned();
  assert.equal(await notes.inputValue(),'Keep these edits');
  await page.click('.order-save-btn');
  await page.waitForSelector('.order-edit-message.success');
  await page.click('.fl-record-btn');
  await page.waitForURL('**/entry.html*');
});

test('Arturo can return through bottom navigation without losing text and must confirm leaving Record entry in Spanish',async t=>{
  const {page,state,warned,dialogs}=await visit(t,'/?layout=new&section=orders',{person:'Arturo',lang:'es',phone:true});
  const notes=await editOrder(page);
  const links=page.locator('#fl-tabbar a');
  await links.nth(1).click();
  await page.waitForSelector('#tab-stock.active');
  await links.nth(0).click();
  await links.nth(2).click();
  assert.equal(await notes.inputValue(),'Keep these edits');
  assert.deepEqual(dialogs,[]);
  await page.click('.order-cancel-edit-btn');
  await page.click('.fl-record-btn');
  const cases=page.locator('#entry-form [name=cases]');
  await cases.fill('12');
  await links.nth(0).click();
  warned();
  assert.equal(await cases.inputValue(),'12');
  state.accept=true;
  await links.nth(1).click();
  warned();
  await page.waitForSelector('#tab-stock.active');
});

test('Note editor retains a failed save, then stops warning after a successful save',async t=>{
  const {page,state,warned,dialogs}=await visit(t,'/?layout=new&section=notes');
  await page.click('#notes-add-btn');
  await page.fill('#note-title','Test note');
  // The dialog covers the sidebar. Trigger its actual navigation handler
  // without dismissing the dialog first.
  const leave=()=>page.locator('.fl-record-btn').evaluate(a=>a.click());
  await leave();warned();
  state.fail=true;
  await page.click('#note-save-btn');
  await page.waitForSelector('#note-save-btn:enabled');
  assert.equal(dialogs.shift()?.[0],'alert');
  await leave();warned();
  assert.equal(await page.inputValue('#note-title'),'Test note');
  state.fail=false;
  await page.click('#note-save-btn');
  await page.waitForSelector('#note-modal-overlay.hidden',{state:'attached'});
  await page.click('.fl-record-btn');
  await page.waitForURL('**/entry.html*');
});

test('A new Office order warns on a search result until the draft is saved',async t=>{
  const {page,warned}=await visit(t,'/office.html?layout=new&action=create_order');
  await page.fill('#office-form [name=customer_po]','EXAMPLE');
  await page.fill('#global-search','sample');
  await page.click('.shell-search-result');
  warned();
  assert.equal(await page.inputValue('[name=customer_po]'),'EXAMPLE');
  await page.getByRole('button',{name:'Save as draft'}).click();
  await page.getByText(/Saved draft/).first().waitFor();
  await page.click('[data-group=home]');
  await page.waitForSelector('#tab-operations.active');
});

test('Purchase order cancels navigation, then saves without leaving a warning',async t=>{
  const {page,warned}=await visit(t,'/purchase-orders.html?layout=new');
  const create=page.getByRole('button',{name:'New purchase order'});
  await create.click();
  const quantity=page.getByLabel('Quantity',{exact:true});
  await quantity.fill('12');
  await page.getByRole('button',{name:'Add product'}).click();
  await page.getByRole('button',{name:'Remove line'}).last().click();
  await page.click('[data-group=stock]');
  warned();
  assert.equal(await quantity.inputValue(),'12');
  const number=page.getByLabel('PO number',{exact:true});
  await number.fill('TEST-PO');
  await page.click('[data-group=stock]');
  warned();
  assert.equal(await number.inputValue(),'TEST-PO');
  await page.getByRole('button',{name:'Save draft'}).click();
  await create.waitFor();
  await page.click('[data-group=stock]');
  await page.waitForSelector('#tab-stock.active');
});

test('Opening a form, editing then restoring a value, and using search do not create unsaved work',async t=>{
  const {page}=await visit(t,'/entry.html?layout=new');
  const input=page.locator('#entry-form [name=cases]');
  await input.fill('1');
  await input.fill('');
  await page.fill('#global-search','sample');
  await page.click('.shell-search-result');
  await page.waitForURL('**/*searchRecord*');
});

test('Record entry stays protected through review and clears the warning only after recording',async t=>{
  const {page,warned}=await visit(t,'/entry.html?layout=new&action=receive');
  await page.route('**/resolve',route=>route.fulfill({json:{outcome:'match',match:{id:10,label:'Test option'}}}));
  await page.route('**/receive/prepare',route=>route.fulfill({json:{
    draft:{},warnings:[],blockers:[],can_commit:true,ticket:'sample',payload_hash:'fixture',expires_at:tokens.get('{{NOW+36H}}')
  }}));
  await page.route('**/tickets/sample/commit',route=>route.fulfill({json:{receipt_number:'RCV-270101-001',success:true}}));
  for(const key of ['product','supplier']){
    const picker=page.locator('#entry-form [data-picker='+key+']');
    await picker.locator('input').fill('Sample');
    await picker.locator('.picker-options button').click();
  }
  for(const [key,text] of Object.entries({cases:'2',case_size_lb:'7',bol_reference:'SAMPLE',supplier_lot_code:'TEST'})){
    await page.fill('#entry-form [name='+key+']',text);
  }
  await page.check('[name=photo_wont_upload]');
  await page.click('#entry-form button[type=submit]');
  const record=page.locator('#resolution').getByRole('button',{name:'Record',exact:true});
  await record.waitFor();
  await page.click('[data-group=home]');
  warned();
  await record.click();
  await page.getByText('RCV-270101-001',{exact:true}).waitFor();
  await page.click('[data-group=home]');
  await page.waitForSelector('#tab-operations.active');
});

test('An untouched form leaves silently, but a line removed after a draft save is a new edit',async t=>{
  const {page,warned}=await visit(t,'/entry.html?layout=new');
  await page.waitForSelector('#entry-form');
  await page.click('[data-group=home]');
  await page.waitForSelector('#tab-operations.active');
  await page.goto(server.origin+'/office.html?layout=new&action=create_order');
  await page.getByRole('button',{name:'Add line',exact:true}).click();
  await page.getByRole('button',{name:'Save as draft'}).click();
  await page.getByText(/Saved draft/).first().waitFor();
  await page.getByRole('button',{name:'Remove line'}).last().click();
  await page.click('[data-group=home]');
  warned();
  assert.equal(await page.locator('#office-form input[name=quantity]').count(),1);
});

// Additional flows share the same offline server, browser and network boundary.
for(const name of ['office','purchase','dates','pallets']){
  require('./layout-cases/'+name+'.cjs')({test,assert,visit});
}

test('Ordinary addresses follow the shared layout setting on desktop, tablet and phone',async t=>{
  const enabled=require('node:fs').readFileSync('dashboard/layout-default.js','utf8').includes('window.FL_NEW_LAYOUT = true;');
  for(const device of [{},{person:'Arturo',tablet:true},{person:'Arturo',phone:true,lang:'es'}]){
    const {page}=await visit(t,'/',device);
    for(const path of ['/','/office.html','/purchase-orders.html','/pallets.html','/entry.html']){
      if(path!=='/')await page.goto(server.origin+path);
      assert.equal(new URL(page.url()).searchParams.has('layout'),false);
      assert.deepEqual(await page.evaluate(()=>[window.FL_NEW_LAYOUT,!!window.FLLayout,document.documentElement.dataset.layout==='new']),
        [enabled,enabled,enabled],path);
      if(enabled&&device.person)await page.locator('#fl-tabbar a').first().waitFor();
    }
    await page.goto(server.origin+'/?layout=classic');
    assert.equal(await page.locator('html').getAttribute('data-layout'),null);
  }
});

test('The calendar stays inside its menu while the phone toolbar loads',async t=>{
  let finish;
  const shellReady=new Promise(resolve=>{finish=resolve;});
  try{
    const {page}=await visit(t,'/order-confirmation.html?layout=new',{phone:true,shellReady});
    await page.locator('.fl-topbar-tools > [data-mini-calendar] .mini-calendar-month').first().waitFor({state:'attached'});
    await page.click('#language');
    assert.ok(await page.evaluate(()=>document.body.scrollWidth<=innerWidth));
    finish();
    await page.locator('.fl-topbar .reference-calendar summary').click();
    await page.locator('.reference-calendar-panel .mini-calendar-month').first().waitFor();
    assert.ok(await page.evaluate(()=>document.body.scrollWidth<=innerWidth));
  }finally{finish();}
});

test('The phone toolbar fits wider system fonts in both languages',async t=>{
  for(const lang of ['en','es']){
    const {page}=await visit(t,'/entry.html?layout=new',{phone:true,person:'Arturo',lang});
    await page.locator('#fl-topbar .fl-user-btn').waitFor();
    await page.addStyleTag({content:'.fl-topbar .fl-record-short,.fl-topbar .rc-label {font-family:Verdana,sans-serif;letter-spacing:1px}'});
    for(const width of [360,375,390]){
      await page.setViewportSize({width,height:844});
      assert.ok(await page.evaluate(()=>document.documentElement.scrollWidth<=innerWidth &&
        document.querySelector('#fl-topbar .fl-user-btn').getBoundingClientRect().right<=innerWidth),lang+' '+width);
    }
  }
});

test('With the switch off, ordinary addresses keep classic navigation and leave the preview warnings inactive',async t=>{
  const {page}=await visit(t,'/',{switchOff:true});
  for(const path of ['/','/office.html','/purchase-orders.html','/pallets.html','/entry.html']){
    await page.evaluate(()=>localStorage.setItem('fl-layout','new'));
    await page.goto(server.origin+path);
    assert.deepEqual(await page.evaluate(()=>[window.FL_NEW_LAYOUT,!!window.FLLayout,document.documentElement.dataset.layout==='new']),
      [false,false,false],path);
    if(path==='/office.html'){
      await page.fill('#office-form [name=customer_po]','SAMPLE');
      await page.click('[data-office-start=create_order]');
      assert.equal(await page.inputValue('#office-form [name=customer_po]'),'');
    }
    if(path==='/purchase-orders.html'){
      await page.getByRole('button',{name:'New purchase order'}).click();
      await page.getByLabel('Internal note').fill('Example');
      await page.getByRole('button',{name:'Back to list'}).click();
      await page.getByRole('button',{name:'New purchase order'}).waitFor();
    }
  }
});
