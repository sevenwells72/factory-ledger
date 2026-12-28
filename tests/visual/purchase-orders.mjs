// Only called with the disposable local database and app in run-order-page-save.
import assert from 'node:assert/strict';
import path from 'node:path';
import { randomUUID } from 'node:crypto';

export async function checkPurchases(browser,base,call,sql){
  const supplier=Number(await sql("INSERT INTO suppliers(name,short_code) VALUES('A1 Bakery Supply','ABKS') RETURNING id"));
  const receive=async (product,code,order_id)=>{
    const draft=await call('/receive/prepare',{product_id:product,supplier_id:supplier,order_id,
      cases:1,case_size_lb:30,bol_reference:code,supplier_lot_code:code,lot_code:code,photo_wont_upload:true},'Arturo');
    assert.ok(draft.can_commit,JSON.stringify(draft.blockers));
    await call('/tickets/'+draft.ticket+'/commit',{payload_hash:draft.payload_hash,
      acknowledged_warnings:draft.warnings.filter(w=>w.requires_ack).map(w=>w.code)},'Arturo');
  };
  for(const width of [390,1440])for(const lang of ['en','es']){
    const t=(en,es)=>lang==='es'?es:en;
    // Separate products keep the delivery history independent in each run.
    const productName='Raisins '+width+' '+lang.toUpperCase();
    const initialWeight=lang==='en'?30:25;
    const product=Number(await sql(`INSERT INTO products(name,odoo_code,type,uom,active,case_size_lb)
      VALUES('${productName}','RAI-${width}-${lang}','ingredient','lb',true,${initialWeight}) RETURNING id`));
    const context=await browser.newContext({viewport:{width,height:width===390?844:1000},hasTouch:width===390,timezoneId:'America/New_York'});
    await context.route('**/*',r=>new URL(r.request().url()).origin===base?r.continue():r.abort());
    await context.addInitScript(l=>localStorage.setItem('fl-language',l),lang);
    const page=await context.newPage();
    page.setDefaultTimeout(6500);
    const errors=[];
    page.on('pageerror',e=>errors.push(e.message));
    const btn=(en,es)=>page.getByRole('button',{name:t(en,es),exact:true});
    const field=(en,es)=>page.getByLabel(t(en,es),{exact:true});
    const shot=async name=>{
      assert.equal(await page.evaluate(()=>document.documentElement.scrollWidth<=innerWidth),true,name+' overflows at '+width);
      if(process.env.SHOTS)await page.screenshot({path:path.join(process.env.SHOTS,name+'-'+lang+'-'+width+'.png'),fullPage:true});
    };
    const number='TEST-'+width+'-'+lang.toUpperCase();
    try{
      await page.goto(base+'/dashboard/purchase-orders.html');
      await btn('Luz','Luz').click();
      await btn('New purchase order','Nuevo pedido de compra').click();
      for(const [label,spanish,query] of [['Supplier','Proveedor','A1 Baker'],['Product','Producto',productName]]){
        const input=field(label,spanish);
        await input.fill(query);
        await page.locator('.matches button').first().waitFor();
        await input.press('ArrowDown');
        await page.keyboard.press('Enter');
      }
      await field('PO number','Número de pedido').fill(number);
      await field('Expected date','Fecha prevista').fill('2027-01-06');
      await field('Who ordered','Quién pidió').fill('Luz');
      await field('Quantity','Cantidad').fill('10');
      await page.getByRole('combobox',{name:t('Unit','Unidad'),exact:true}).selectOption('cases');
      await page.getByText('× '+initialWeight+' lb = '+(10*initialWeight)+' lb').waitFor();
      const confirmed=field('Confirm this weight','Confirmar este peso');
      assert.equal(await confirmed.isChecked(),false);
      await confirmed.check();
      const unit=page.getByRole('combobox',{name:t('Unit','Unidad'),exact:true});
      await unit.selectOption('boxes');
      assert.equal(await confirmed.isChecked(),false);
      await unit.selectOption('cases');
      assert.equal(await confirmed.isChecked(),false);
      await confirmed.check();
      // The source changes even when the delivery and catalog weights agree.
      await page.getByText(t(/saved on the product/,/guardado en el producto/)).waitFor();
      await receive(product,'TEST-SOURCE-'+width+lang.toUpperCase());
      page.once('dialog',dialog=>dialog.accept());
      await btn('Finish purchase order','Finalizar pedido de compra').click();
      await page.getByText(t(/from the .* delivery/,/de la entrega del/)).waitFor();
      await page.getByText(/× 30 lb = 300 lb/).waitFor();
      assert.equal(await confirmed.isChecked(),false);
      assert.equal(await field('Quantity','Cantidad').inputValue(),'10');
      assert.equal(await field('PO number','Número de pedido').inputValue(),number);
      assert.equal((await call('/purchase-orders')).orders.some(o=>o.form.number===number),false);
      await shot('weight-refreshed');
      await confirmed.check();
      await shot('weight');
      page.once('dialog',dialog=>dialog.accept());
      await btn('Finish purchase order','Finalizar pedido de compra').click();
      await btn('Edit order','Editar pedido').click();
      await field('Quantity · Cases','Cantidad · Cajones').fill('11');
      await field('Optional note','Nota opcional').fill('TEST');
      await shot('edit');
      await btn('Save changes','Guardar cambios').click();
      await page.getByText('TEST',{exact:true}).waitFor();
      await shot('order');
      const order=(await call('/purchase-orders')).orders.find(o=>o.form.number===number);
      assert.equal(order.form.items[0].total,'330');
      const floor=await browser.newContext({viewport:page.viewportSize(),hasTouch:width===390});
      await floor.route('**/*',r=>new URL(r.request().url()).origin===base?r.continue():r.abort());
      await floor.addInitScript(l=>localStorage.setItem('fl-language',l),lang);
      const dock=await floor.newPage();
      dock.setDefaultTimeout(6500);
      await dock.goto(base+'/dashboard/entry.html?action=receive');
      await dock.getByRole('button',{name:'Arturo',exact:true}).click();
      await dock.waitForLoadState('networkidle');
      for(const [field,query] of [['product',productName],['supplier','A1 Bakery Supply']]){
        const box=dock.locator('[data-picker='+field+']');
        await box.locator('input').fill(query);
        await box.locator('.picker-options button').first().click();
      }
      const match=dock.locator('.purchase-match');
      await match.getByText(/330 lb/).first().waitFor();
      assert.ok((await match.textContent()).includes(number));
      assert.equal(await match.locator('[aria-pressed=true]').count(),0);
      assert.ok(await match.evaluate(e=>e.scrollWidth<=e.clientWidth && document.documentElement.scrollWidth<=innerWidth));
      if(process.env.SHOTS)await dock.screenshot({path:path.join(process.env.SHOTS,'receive-'+lang+'-'+width+'.png'),fullPage:true});
      await match.locator('button').first().click();
      await dock.locator('[data-picker=product] input').fill('');
      assert.equal(await match.locator('button').count(),0);
      const chooseRaisins=async()=>{
        const picker=dock.locator('[data-picker=product]');
        await picker.locator('input').fill(productName);
        await picker.locator('.picker-options button').first().click();
      };
      const other=randomUUID();
      await call('/purchase-orders',{purchase:{id:other,revision:0,finish:true,form:{
        supplier,buyer:'Luz',number:number+'-B',items:[{product,unit:'lb',quantity:'15'}]}}});
      await chooseRaisins();
      await match.getByText(t('None of these','Ninguno de estos'),{exact:true}).waitFor();
      assert.equal(await match.locator('button').count(),3);
      assert.equal(await match.locator('[aria-pressed=true]').count(),0);
      assert.ok(await match.evaluate(e=>e.scrollWidth<=e.clientWidth));
      const second=(await call('/purchase-orders?order='+other)).orders[0];
      await call('/purchase-orders',{id:other,version:second.version,operation:'cancel'});
      await dock.locator('[data-picker=product] input').fill('');
      // The old by-product page must describe a pending cancellation without
      // changing the line, even if the staff member goes back to the order.
      await page.goto(base+'/dashboard/office.html?action=cancel_expected_receipt&expected='+order.form.items[0].id);
      await page.locator('#office-form').getByText(productName,{exact:true}).first().waitFor();
      await btn('Review cancellation','Revisar cancelación').click();
      await btn('Cancel this order','Cancelar este pedido').waitFor();
      await page.getByText(t('This order will be cancelled when you click the button below.',
        'Este pedido se cancelará cuando pulses el botón de abajo.'),{exact:true}).waitFor();
      await shot('product-review');
      await btn('Go back, keep the order','Volver y conservar el pedido').click();
      await page.goto(base+'/dashboard/purchase-orders.html?order='+order.id);
      await btn('Cancel order','Cancelar pedido').click();
      await shot('cancel');
      await receive(product,'TEST-RAI-'+width+lang.toUpperCase(),order.form.items[0].id);
      await btn('Cancel this order','Cancelar este pedido').click();
      await page.getByText(/Will be closed|Se cerrará/).waitFor();
      await shot('cancel-updated');
      await btn('Cancel this order','Cancelar este pedido').click();
      await page.locator('article').getByText(/Closed|Cerrado/).first().waitFor();
      await chooseRaisins();
      await match.getByText(/No open purchase orders|No hay pedidos de compra abiertos/).waitFor();
      assert.equal(await match.locator('button').count(),0);
      await floor.close();
      // Older servers ignore the new query parameters. The new screen must
      // refuse their unversioned list before offering any action.
      await page.route(/\/purchase-orders\?batch=1&offset=0$/,route=>route.fulfill({json:{edit:true,orders:[]}}));
      await btn('Back to list','Volver a la lista').click();
      await page.locator('#notice').filter({hasText:/Purchase orders are updating|Se están actualizando/}).waitFor();
      assert.equal(await btn('New purchase order','Nuevo pedido de compra').count(),0);
      assert.deepEqual(errors,[]);
    }catch(e){
      console.error((await page.locator('body').innerText()).slice(-950),errors);
      throw e;
    }finally{await context.close();}
  }
  await checkReceiveChoices(browser,base,sql);
}

// Real order search and supplier picker on the disposable local app.
async function checkReceiveChoices(browser,base,sql){
  await sql(`INSERT INTO suppliers(name) VALUES ('North Mill'),('Lake Foods');
    INSERT INTO products(name,odoo_code,type,uom,active) VALUES
      ('Rolled Oats','DOCK-01','ingredient','lb',true),('Oat Bran','DOCK-02','ingredient','lb',true);
    INSERT INTO expected_receipts(product_id,supplier_id,reference_number,expected_qty,expected_date,oats_kind)
      SELECT p.id,s.id,v.ref,v.qty,v.due::date,v.mark FROM (VALUES
        ('DOCK-01','North Mill','7210',1250,'2027-01-04','regular'),
        ('DOCK-01','Lake Foods','7211',625,'2027-01-05','yoshon'),
        ('DOCK-02','Lake Foods','7212',450,'2027-01-06','regular')
      ) v(code,mill,ref,qty,due,mark) JOIN products p ON p.odoo_code=v.code JOIN suppliers s ON s.name=v.mill`);
  for(const width of [390,1440])for(const lang of ['en','es']){
    const context=await browser.newContext({viewport:{width,height:width===390?844:1000},hasTouch:width===390});
    try{
      await context.route('**/*',r=>new URL(r.request().url()).origin===base?r.continue():r.abort());
      await context.addInitScript(l=>localStorage.setItem('fl-language',l),lang);
      const page=await context.newPage();
      page.setDefaultTimeout(8500);
      await page.goto(base+'/dashboard/entry.html?action=receive');
      await page.getByRole('button',{name:'Arturo',exact:true}).click();
      // Choosing a person rebuilds the form. Wait for that render before typing.
      await page.waitForLoadState('networkidle');
      const match=page.locator('.purchase-match'), supplier=page.locator('[data-picker=supplier] input');
      const choose=async(field,query)=>{
        const box=page.locator('[data-picker='+field+']');
        await box.locator('input').fill(query);
        await box.locator('input').press('Enter');
        await box.locator('.picker-options button').filter({hasText:query}).first().click().catch(async error=>{
          throw Error([width,lang,query,await box.innerText(),error.message].join(' / '));
        });
      };
      const check=async(name)=>{
        for(const colorScheme of ['light','dark']){
          await page.emulateMedia({colorScheme});
          const ratios=await match.locator('button:visible').evaluateAll(buttons=>buttons.map(b=>{
            const light=rgb=>rgb.match(/\d+/g).slice(0,3).map(n=>Number(n)/255)
              .map(c=>c<=.04045?c/12.92:((c+.055)/1.055)**2.4)
              .reduce((sum,c,i)=>sum+c*[.2126,.7152,.0722][i],.05);
            const style=getComputedStyle(b),ratio=light(style.color)/light(style.backgroundColor);
            return Math.max(ratio,1/ratio);
          }));
          assert.ok(ratios.length && ratios.every(r=>r>=4.5),name+' '+colorScheme+' '+ratios);
          assert.ok(await match.evaluate(e=>e.scrollWidth<=e.clientWidth && document.documentElement.scrollWidth<=innerWidth));
          if(process.env.SHOTS){
            const scroll=await page.evaluate(()=>window.scrollY);
            const top=await page.locator('[data-picker=product]').boundingBox(), bottom=await match.boundingBox();
            await page.screenshot({path:path.join(process.env.SHOTS,`orders-${name}-${lang}-${width}-${colorScheme}.png`),
              fullPage:true,clip:{x:top.x-8,y:scroll+top.y-6,width:bottom.width+16,height:bottom.y+bottom.height-top.y+12}});
          }
        }
      };
      await choose('product','Rolled Oats');
      await match.getByText(/Lake Foods.*Yoshon/).waitFor();
      assert.match(await match.innerText(),/North Mill.*Regular/);
      assert.equal(await supplier.inputValue(),'');
      assert.equal(await match.locator('[aria-pressed=true]').count(),0);
      await check('all');
      await match.locator('button').filter({hasText:'7211'}).click();
      assert.equal(await supplier.inputValue(),'Lake Foods');
      assert.doesNotMatch(await match.innerText(),/North Mill/);
      await match.locator('button[value=none]').click();
      await match.locator('[value=none][aria-pressed=true]').waitFor();
      assert.equal(await supplier.inputValue(),'');
      await choose('supplier','North Mill');
      await match.locator('[value=none][aria-pressed=true]').waitFor();
      assert.doesNotMatch(await match.innerText(),/Lake Foods/);
      await match.locator('section button').click();
      await choose('supplier','Lake Foods');
      await match.getByText(/Lake Foods.*Yoshon/).waitFor();
      assert.equal(await match.locator('[aria-pressed=true]').count(),0);
      await match.locator('section button').click();
      await choose('product','Oat Bran');
      await match.getByText(/7212/).waitFor();
      assert.equal(await match.locator('[aria-pressed=true]').count(),0);
      await supplier.fill('');
      await match.getByText(/7212/).waitFor();
      assert.equal(await supplier.inputValue(),'');
      assert.equal(await match.locator('[aria-pressed=true]').count(),0);
      await check('single');
      await match.locator('section button').click();
      assert.equal(await supplier.inputValue(),'Lake Foods');
      assert.equal(await match.locator('section [aria-pressed=true]').count(),1);
      await check('selected');
    }finally{await context.close();}
  }
}
