module.exports=({test,assert,visit})=>{
  const intakeLogic=require('../../dashboard/intake-logic.js');
  const office='/office.html?layout=new';
  const respond=(page,url,result)=>page.route(url,route=>
    route.request().method()==='OPTIONS'?route.fallback():route.fulfill({json:result}));
  async function reviewed(t,options={}){
    const session=await visit(t,office,options);
    const {page}=session;
    // Same one-time handoff as Sales Orders, with a correction to the PO and line.
    const source={description:'Sample item',quantity:3,unit:'cs',unit_price:45,
      match_source:'exact',product:{product_id:9,name:'Test product',case_size_lb:25}};
    const line=intakeLogic.soBuildReviewLine(source);
    line.approved=true;
    line.quantity=4;
    const intake={customerId:4,customerPo:'CORRECTED',documentId:6,lines:[line],
      match:{customer:{match:{name:'Test buyer'}}},extraction:{lines:[source]}};
    const payload={document_id:6,customer_id:4,customer_po:intake.customerPo,
      lines:[intakeLogic.soApproveLinePayload(line)]};
    await page.evaluate(data=>sessionStorage.setItem('fl-reviewed-po',JSON.stringify(data)),
      {review:'example',intake,payload});
    await respond(page,'**/sales/orders/extract/approve/prepare',{
      ticket:'fixture',payload_hash:'fixture',draft:payload,warnings:[],blockers:[],can_commit:true
    });
    await page.goto(new URL(office+'&action=approve_so&document=6&review=example',page.url()).href);
    await page.waitForSelector('#resolution button.secondary');
    assert.equal(await page.evaluate(()=>sessionStorage.getItem('fl-reviewed-po')),null);
    return session;
  }

  test('Reviewed customer PO protects every Office exit until the order has a receipt',async t=>{
    const {page,warned}=await reviewed(t);
    await page.click('[data-group=home]');
    warned();
    await page.fill('#global-search','sample');
    await page.click('.shell-search-result');
    warned();
    await page.click('[data-office-start=create_order]');
    warned();
    await page.selectOption('#office-action','create_order');
    warned();
    assert.equal(await page.inputValue('#office-action'),'approve_so');
    const record=page.locator('#resolution').getByRole('button',{name:'Record',exact:true});
    await page.route('**/tickets/fixture/commit',r=>r.fulfill({json:{success:false}}),{times:1});
    await record.click();
    await page.locator('#notice').getByText(/NOT recorded/).waitFor();
    await page.click('[data-group=home]');
    warned();
    await record.click();
    await page.locator('#resolution .good').waitFor();
    await page.click('#language');
    await page.click('[data-group=home]');
    await page.waitForSelector('#tab-operations.active');
  });

  test('Reviewed PO language changes keep corrections and still protect real exits',async t=>{
    const {page,warned,dialogs}=await reviewed(t);
    await page.click('#language');
    assert.deepEqual(dialogs,[]);
    assert.equal(await page.locator('html').getAttribute('lang'),'es');
    await page.click('[data-group=home]');
    assert.deepEqual(dialogs.splice(0),[['confirm','Tienes cambios sin guardar. ¿Salir sin guardar?']]);
    await page.click('#language');
    assert.deepEqual(dialogs,[]);
    assert.equal(await page.locator('html').getAttribute('lang'),'en');
    await page.click('[data-group=home]');
    warned();
    await page.locator('#resolution').getByRole('button',{name:'Edit entry'}).click();
    await page.waitForSelector('#so-review-po');
    assert.equal(await page.inputValue('#so-review-po'),'CORRECTED');
    assert.equal(await page.inputValue('.so-po-line [data-field=quantity]'),'4');
  });

  test('Reviewed PO on Arturo’s phone warns in Spanish and deliberate cancellation releases it',async t=>{
    const {page,warned}=await reviewed(t,{lang:'es',person:'Arturo',phone:true});
    const home=page.locator('#fl-tabbar a').first();
    await home.click();
    warned();
    await page.click('#resolution button.secondary');
    await page.waitForSelector('#office-form');
    await page.click('#language');
    await home.click();
    await page.waitForSelector('#tab-operations.active');
  });

  test('Edit takes the corrected PO back to Sales Orders and both handoffs stay in preview without warning',async t=>{
    const {page,warned}=await reviewed(t,{switchOff:true});
    await page.locator('#resolution').getByRole('button',{name:'Edit entry'}).click();
    await page.waitForSelector('#so-review-po');
    assert.equal(new URL(page.url()).searchParams.get('layout'),'new');
    assert.equal(await page.inputValue('#so-review-po'),'CORRECTED');
    assert.equal(await page.inputValue('.so-po-line [data-field=quantity]'),'4');
    await page.click('#so-review-approve');
    await page.waitForSelector('#resolution button.secondary');
    assert.equal(new URL(page.url()).searchParams.get('layout'),'new');
    await page.click('[data-group=home]');
    warned();
  });

  async function openAction(t,action,order=''){
    const session=await visit(t,office);
    const {page}=session;
    await respond(page,'**/auth/whoami',{actor:{role:'owner'},permissions:{create_order:true,cancel_order:true}});
    await respond(page,'**/kosher/yoshon-marks',{available:true});
    await respond(page,'**/resolve',{match:{id:21,label:'Example option'}});
    const duplicate={order_id:21,order_number:'SAMPLE-2',customer:'Example buyer',lines:[]};
    await respond(page,'**/sales/orders/21',duplicate);
    await respond(page,'**/sales/orders/21/duplicate-check',{order:duplicate,
      suggestion:{...duplicate,order_id:20,order_number:'SAMPLE-1'}});
    await respond(page,'**/sales/orders/21/cancel/prepare',{ticket:'fixture',payload_hash:'fixture',
      draft:{reservations_released:[]},can_commit:true});
    await page.goto(new URL(office+'&action='+action+order,page.url()).href);
    return session;
  }

  test('A duplicate note alone is protected, including when the commit has no confirmed answer',async t=>{
    const {page,warned}=await openAction(t,'cancel_duplicate','&order=21');
    const submit=page.locator('[data-duplicate-confirm]');
    await page.waitForSelector('[data-duplicate-confirm]:enabled');
    const note=page.locator('#duplicate-cancel textarea');
    await note.fill('Example reason');
    await page.click('[data-group=home]');
    warned();
    await page.route('**/tickets/fixture/commit',r=>r.abort(),{times:1});
    await submit.click();
    await page.locator('[data-duplicate-result]').getByText(/NOT CONFIRMED/).waitFor();
    await page.click('[data-group=home]');
    warned();
    assert.equal(await note.inputValue(),'Example reason');
    await submit.click();
    await page.waitForSelector('[data-duplicate-result] .good');
    await page.click('[data-group=home]');
    await page.waitForSelector('#tab-operations.active');
  });

  test('A refused duplicate cancellation warns until the order and note are both cleared',async t=>{
    const {page,warned,dialogs}=await openAction(t,'cancel_duplicate');
    const order=page.locator('[data-picker=order] input');
    const note=page.locator('#duplicate-cancel textarea');
    await order.fill('Example');
    await page.click('[data-picker=order] .picker-options button');
    await page.waitForSelector('[data-duplicate-confirm]:enabled');
    await note.fill('Example reason');
    await respond(page,'**/sales/orders/21/cancel/prepare',{ticket:'fixture',payload_hash:'fixture',
      can_commit:false,blockers:[{message:'Example refusal'}]});
    await page.click('[data-duplicate-confirm]');
    await page.waitForSelector('[data-duplicate-result] .bad');
    await order.clear();
    await page.click('[data-group=home]');
    warned();
    assert.equal(await note.inputValue(),'Example reason');
    await note.clear();
    await page.click('[data-group=home]');
    assert.deepEqual(dialogs,[]);
    await page.waitForSelector('#tab-operations.active');
  });

  test('Cancel as duplicate clears the selected order warning only after a confirmed receipt',async t=>{
    const {page,warned,dialogs}=await openAction(t,'cancel_duplicate');
    await page.fill('[data-picker=order] input','Example');
    await page.click('[data-picker=order] .picker-options button');
    await page.waitForSelector('[data-duplicate-confirm]:enabled');
    await page.route('**/tickets/fixture/commit',r=>r.fulfill({json:{success:false}}),{times:1});
    await page.click('[data-duplicate-confirm]');
    await page.waitForSelector('[data-duplicate-result] .bad');
    await page.click('[data-group=home]');
    warned();
    await page.click('[data-duplicate-confirm]');
    await page.waitForSelector('[data-duplicate-result] .good');
    await page.click('[data-group=home]');
    assert.deepEqual(dialogs,[]);
    await page.waitForSelector('#tab-operations.active');
  });

  for(const kind of ['product','customer'])test('Needs Yoshon for a '+kind+' stays protected until the requested mark is confirmed',async t=>{
    const {page,warned,dialogs}=await openAction(t,'mark_'+kind);
    let failure='http';
    await page.route('**/kosher/yoshon-marks/'+kind+'/21',route=>{
      if(route.request().method()==='OPTIONS')return route.fallback();
      const saving=route.request().method()==='POST';
      if(saving && failure==='http')return route.fulfill({status:503,json:{}});
      return route.fulfill({json:{id:21,name:'Example option',needs_yoshon:saving&&!failure}});
    });
    const box=page.locator('#content input[type=checkbox]');
    const lookup=async()=>{
      await page.fill('[data-picker='+kind+'] input','Example');
      await page.click('.picker-options button');
      await box.waitFor();
    };
    for(failure of (kind==='product'?['http','unconfirmed',null]:['http',null])){
      await lookup();
      await box.check();
      await page.click('[data-group=home]');
      warned();
      await page.getByRole('button',{name:'Save mark'}).click();
      if(failure){
        await page.waitForSelector('#notice:not([hidden])');
        await page.click('[data-group=home]');
        warned();
      }
    }
    await page.getByText('Mark saved',{exact:true}).waitFor();
    assert.equal(await box.isChecked(),true);
    await box.uncheck();
    await page.click('[data-group=home]');
    warned();
    await box.check();
    await page.click('[data-group=home]');
    assert.deepEqual(dialogs,[]);
    await page.waitForSelector('#tab-operations.active');
  });

  test('Looking up a mark without changing it leaves silently',async t=>{
    const {page,dialogs}=await openAction(t,'mark_product');
    await respond(page,'**/kosher/yoshon-marks/product/21',{id:21,name:'Example option',needs_yoshon:false});
    await page.fill('[data-picker=product] input','Example');
    await page.click('.picker-options button');
    await page.waitForSelector('#content input[type=checkbox]');
    await page.click('[data-group=home]');
    assert.deepEqual(dialogs,[]);
    await page.waitForSelector('#tab-operations.active');
  });
};
