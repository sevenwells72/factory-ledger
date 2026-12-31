module.exports=({test,assert,visit})=>{
  const url='/purchase-orders.html?layout=new';
  async function openSample(page,finished){
    const order={id:'example',revision:1,version:1,status:'open',states:['open'],
      finished_at:finished?'2026-10-09T12:00:00Z':null,
      form:{name:'Example supplier',number:'TEST-PO',expected:'2027-01-15',
        items:[{id:17,name:'Example product',status:'open',quantity:'2',unit:'lb',factor:1,total:2,received:0,containers:[]}]}};
    if(!finished){
      Object.assign(order.form.items[0],{product:17,unit:'cases',weight:'3'});
      await page.route('**/purchase-orders?product=17',route=>route.fulfill({
        json:{units:['cases'],suggestions:{cases:{weight:'3',source:'product'}}},headers:{'Access-Control-Allow-Origin':'*'}
      }));
    }
    await page.route('**/purchase-orders?batch=1&order=example',route=>route.fulfill({
      json:{orders:[order],edit:true,batch:true},headers:{'Access-Control-Allow-Origin':'*'}
    }));
    await page.goto(new URL(url+'&order=example',page.url()).href);
  }

  for(const kind of ['new','draft'])test('A '+kind+' purchase order keeps its text and warning through ES and EN',async t=>{
    const {page,warned,dialogs}=await visit(t,url);
    if(kind==='draft'){
      await openSample(page,false);
      await page.getByLabel('lb per case').fill('4');
    }else await page.getByRole('button',{name:'New purchase order'}).click();
    await page.getByLabel('Internal note').fill('Example note');
    await page.click('#language');
    assert.equal(await page.getByLabel('Nota interna').inputValue(),'Example note');
    await page.getByText('Línea 1',{exact:true}).waitFor();
    if(kind==='draft'){
      assert.equal(await page.getByLabel('lb por cajón').inputValue(),'4');
      assert.equal(await page.locator('.pack-weight strong').innerText(),'2 cajones × 4 lb = 8 lb');
    }
    await page.click('[data-group=home]');
    assert.deepEqual(dialogs.splice(0),[['confirm','Tienes cambios sin guardar. ¿Salir sin guardar?']]);
    await page.click('#language');
    assert.equal(await page.getByLabel('Internal note').inputValue(),'Example note');
    if(kind==='draft')assert.equal(await page.getByLabel('lb per case').inputValue(),'4');
    await page.click('[data-group=home]');
    warned();
    await page.getByRole('button',{name:'Save draft'}).click();
    await page.getByRole('button',{name:'New purchase order'}).waitFor();
    await page.click('[data-group=home]');
    await page.waitForSelector('#tab-operations.active');
  });

  test('The suggested purchase weight and its units follow the draft language without losing confirmation',async t=>{
    const {page,warned}=await visit(t,url);
    await openSample(page,false);
    const source=page.locator('.pack-weight small');
    assert.equal(await source.innerText(),'3 lb per case, saved on the product');
    await page.getByLabel('Confirm this weight').check();
    await page.click('#language');
    assert.equal(await source.innerText(),'3 lb por cajón, guardado en el producto');
    assert.equal(await page.getByLabel('lb por cajón').inputValue(),'3');
    assert.equal(await page.getByLabel('Confirmar este peso').isChecked(),true);
    assert.equal(await page.locator('.pack-weight strong').innerText(),'2 cajones × 3 lb = 6 lb');
    await page.click('#language');
    assert.equal(await source.innerText(),'3 lb per case, saved on the product');
    await page.click('[data-group=home]');
    warned();
  });

  test('The suggested weight uses the same readable input colors as quantity on a dark tablet',async t=>{
    const {page}=await visit(t,url,{tablet:true});
    await openSample(page,false);
    const colors=field=>field.evaluate(el=>{
      const style=getComputedStyle(el);
      return [style.color,style.backgroundColor];
    });
    assert.deepEqual(await colors(page.getByLabel('lb per case')),await colors(page.getByLabel('Quantity',{exact:true})));
  });

  test('Changing language cannot silently discard edits to a finished purchase order',async t=>{
    const {page,warned}=await visit(t,url);
    await openSample(page,true);
    const edit=page.getByRole('button',{name:'Edit order'});
    await edit.click();
    await page.getByLabel('Quantity · lb').fill('7');
    await page.getByLabel('Optional note').fill('Example correction');
    await page.click('#language');
    warned();
    assert.equal(await page.locator('html').getAttribute('lang'),'en');
    assert.equal(await page.evaluate(()=>localStorage.getItem('fl-language')),'en');
    assert.equal(await page.getByLabel('Quantity · lb').inputValue(),'7');
    assert.equal(await page.getByLabel('Optional note').inputValue(),'Example correction');
    await page.click('[data-group=home]');
    warned();
    await page.getByRole('button',{name:'Save changes'}).click();
    await edit.waitFor();
    await page.click('#language');
    await page.getByRole('button',{name:'Editar pedido'}).waitFor();
    await page.click('[data-group=home]');
    await page.waitForSelector('#tab-operations.active');
  });

  test('Changing purchase order language twice on an untouched draft does not cause a warning',async t=>{
    const {page}=await visit(t,url);
    await openSample(page,false);
    await page.getByLabel('Internal note').waitFor();
    await page.click('#language');
    await page.click('#language');
    await page.click('[data-group=home]');
    await page.waitForSelector('#tab-operations.active');
  });
};
