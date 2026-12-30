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
};
