module.exports=({test,assert,visit})=>{
  async function fixture(t,options={}){
    const session=await visit(t,'/pallets.html?layout=new',options);
    const {page,state}=session;
    const item=id=>({product_id:id,name:'Sample '+id,unit:'cases',ordered:6,on_pallets:0,difference:-6});
    const data={available:true,order:{id:7,order_number:'SAMPLE',customer:'Test buyer',state:'open'},
      products:[item(1),item(2)],can_write:true,status:'none',next_pallet_number:2,pallets:[],removed:[]};
    await page.route('**/sales/orders/7/pallets**',route=>{
      const req=route.request();
      if(req.method()==='OPTIONS')return route.fallback();
      if(req.method()==='POST'&&state.fail)return route.fulfill({status:503,json:{}});
      return route.fulfill({json:data});
    });
    async function open(){
      await page.goto(new URL('/pallets.html?layout=new&order=7',page.url()).href);
      await page.waitForSelector('[data-add-form]');
    }
    return {...session,data,open};
  }

  test('Pallet edits survive product and no-date redraws and failed saves, then leave silently after saving',async t=>{
    const {page,state,warned,open}=await fixture(t,{person:'Arturo',lang:'es',phone:true});
    const leave=()=>page.locator('#fl-tabbar a').first().click();
    await open();
    await page.fill('[data-quantity]','3');
    await page.selectOption('[data-product]','1');
    await page.check('[data-no-date]');
    await leave();
    warned();
    assert.equal(await page.inputValue('[data-quantity]'),'3');
    state.fail=true;
    await page.click('[data-save]');
    await page.click('#fl-save-alert button');
    await leave();
    warned();
    state.fail=false;
    await page.click('[data-save]');
    await page.getByText(/Guardado: tarima/).waitFor();
    await leave();
    await page.waitForSelector('#tab-operations.active');
  });

  test('Pallet notes and removal reasons are separate edits, while automatic defaults are clean',async t=>{
    const {page,data,open,warned}=await fixture(t);
    data.products.pop();
    data.status='short';
    data.pallets=[{pallet_number:1,lines:[{id:11,product:'Sample 1',quantity:1,unit:'cases',no_label_date:true,
      entered_by:'Test',entered_at:'2026-01-01T12:00:00Z'}]}];
    await open();
    const leave=()=>page.click('[data-group=home]');
    await leave();
    await page.waitForSelector('#tab-operations.active');
    await open();
    await page.fill('[data-short-note]','Short note');
    await leave();
    warned();
    await page.fill('[data-short-note]','');
    await page.click('[data-remove]');
    await page.fill('[data-remove-reason]','Example reason');
    await page.check('[data-no-date]');
    await page.uncheck('[data-no-date]');
    await leave();
    warned();
    assert.equal(await page.inputValue('[data-remove-reason]'),'Example reason');
    await page.click('[data-remove-confirm]');
    await page.waitForSelector('[data-remove]');
    await leave();
    await page.waitForSelector('#tab-operations.active');
    Object.assign(data,{ready_short_approval:true,ready_source:'pallets_short',short_waiting:true,can_approve_short:true,
      short_confirmed:{by:'Test',at:'2026-01-01T12:00:00Z'}});
    await open();
    await page.fill('[data-as-is-note]','Office note');
    await leave();
    warned();
    data.short_approval={by:'Test',at:'2026-01-01T12:00:00Z'};
    data.short_arturo_told=true;
    await page.click('[data-ship-as-is]');
    await page.waitForSelector('[data-approved]');
    await leave();
    await page.waitForSelector('#tab-operations.active');
  });

  test('Pallets warns on an unprinted carrier after redraw or print failure, until discarded or printed',async t=>{
    const {page,data,open,warned,state}=await fixture(t);
    data.bill_of_lading_available=true;
    data.can_print_papers=true;
    data.pallets=[{pallet_number:1,lines:[{id:11,product:'Sample 1',quantity:1,unit:'cases',no_label_date:true,
      entered_by:'Test',entered_at:'2026-01-01T12:00:00Z'}]}];
    await page.route('**/sales/orders/7/bill-of-lading',route=>{
      if(route.request().method()==='OPTIONS')return route.fallback();
      return state.fail?route.fulfill({status:503,json:{}}):route.fulfill({contentType:'application/pdf',body:'%PDF-1.4\n%%EOF'});
    });
    const home=()=>page.click('[data-group=home]');
    const carrier=page.locator('[data-bill-carrier]');
    await open();
    await page.click('[data-bill-open]');
    await home();
    await page.waitForSelector('#tab-operations.active');

    await open();
    await page.click('[data-bill-open]');
    await carrier.fill('Sample carrier');
    await home();
    warned();
    await page.check('[data-no-date]');
    await page.uncheck('[data-no-date]');
    await home();
    warned();
    assert.equal(await carrier.inputValue(),'Sample carrier');
    await page.click('[data-bill-cancel]');
    await home();
    await page.waitForSelector('#tab-operations.active');

    await open();
    await page.click('[data-bill-open]');
    await carrier.fill('Second carrier');
    state.fail=true;
    await page.click('[data-bill-print]');
    await page.click('#fl-save-alert button');
    await home();
    warned();
    assert.equal(await carrier.inputValue(),'Second carrier');
    state.fail=false;
    await page.click('[data-bill-print]');
    await page.waitForSelector('[data-bill-open]');
    await home();
    await page.waitForSelector('#tab-operations.active');
  });

  test('Pallet instructions and headings have a background over the tablet wallpaper',async t=>{
    const {page,open}=await fixture(t,{person:'Arturo',tablet:true});
    await open();
    const surfaces=await page.locator('main > .muted,#content > h2').evaluateAll(nodes=>
      nodes.map(node=>getComputedStyle(node).backgroundColor));
    assert.ok(surfaces.length>=3);
    for(const color of surfaces)assert.notEqual(color,'rgba(0, 0, 0, 0)');
  });

  test('A failed Pallets refresh cannot dismiss the unfinished short note',async t=>{
    const {page,data,open,warned}=await fixture(t);
    data.status='short';
    await open();
    await page.fill('[data-short-note]','Example short note');
    await page.route('**/sales/orders/7/pallets',route=>route.request().method()==='GET'?
      route.fulfill({status:503,json:{}}):route.fallback());
    await page.locator('#content').getByRole('button',{name:'Refresh',exact:true}).click();
    await page.locator('[data-short-note]').waitFor({state:'detached'});
    await page.click('[data-group=home]');
    warned();
  });

  test('Pallets warns for a short note only until the saved pallets match the order',async t=>{
    const {page,data,open,warned,dialogs}=await fixture(t,{person:'Arturo',lang:'es',tablet:true});
    const home=page.locator('#fl-tabbar a').first();
    data.products.pop();
    data.status='short';
    const product=data.products[0];
    const line=id=>({id,product:product.name,quantity:2,unit:'cases',no_label_date:true,entered_by:'Test',entered_at:'2026-01-01T12:00:00Z'});
    data.pallets=[{pallet_number:1,lines:[line(1)]}];
    Object.assign(product,{on_pallets:2,difference:-4});
    await open();
    await page.fill('[data-short-note]','One pallet missing');
    async function addPallet(number){
      await page.check('[data-no-date]');
      await page.fill('[data-quantity]','2');
      data.pallets.push({pallet_number:number,lines:[line(number)]});
      data.next_pallet_number=number+1;
      product.on_pallets+=2;
      product.difference+=2;
      if(!product.difference)data.status='matches';
      await page.click('[data-save]');
      await page.waitForSelector('[data-pallet-card="'+number+'"]');
    }
    await addPallet(2);
    await home.tap();
    warned();
    assert.equal(await page.inputValue('[data-short-note]'),'One pallet missing');
    await addPallet(3);
    assert.equal(await page.locator('[data-short-note]').count(),0);
    await home.tap();
    assert.deepEqual(dialogs,[]);
    await page.waitForSelector('#tab-operations.active');
  });
};
