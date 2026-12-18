'use strict';
const test=require('node:test');
const assert=require('node:assert/strict');
const {receiptWarnings}=require('../dashboard/receipt.js');

test('a recorded receipt does not repeat the earlier proof refusal in either language',()=>{
  const warnings=[{code:'SHIP_PROOF_REQUIRED',message:'Nothing was recorded.',message_es:'No se registró nada.'},
    {code:'OTHER',message:'Check the lot.'}];
  for(const attachments of [[],[{id:25}]]){
    const receipt={warnings,attachments,status:'committed'};
    assert.deepEqual(receiptWarnings(receipt),[warnings[1]]);
    for(const status of ['rejected','awaiting_approval'])
      assert.equal(receiptWarnings({...receipt,status})[0].code,'SHIP_PROOF_REQUIRED');
    assert.equal(receipt.warnings.length,2);
  }
});

const {chromium}=require('playwright');
const fs=require('node:fs');
let browser;
test.before(async()=>{browser=await chromium.launch({channel:process.env.PLAYWRIGHT_CHANNEL||undefined});});
test.after(async()=>{await browser?.close();});
for(const action of ['fill','hide','focus','view','remove','fresh']){
  test('comma guard at review / '+action,async t=>{
    const page=await browser.newPage();
    t.after(()=>page.close());
    await page.setContent('<input type=number id=qty><button type=button class=primary id=save>Review</button><button id=view>View record</button>');
    await page.addScriptTag({path:'dashboard/save-feedback.js'});
    await page.evaluate(()=>{window.clicked=false;document.onclick=()=>window.clicked=true;});
    await page.locator('#qty').pressSequentially('1,0');
    await page.evaluate(a=>{
      if(a==='fill')qty.value=50;
      if(a==='hide')qty.hidden=true;
      if(a==='remove')qty.remove();
      if(a==='fresh'){qty.value='5';qty.dispatchEvent(new Event('input'));qty.type='text';qty.inputMode='decimal';qty.value='1,0';}
    },action);
    await page.click(action==='view'?'#view':'#save');
    const blocked=['focus','fresh'].includes(action);
    assert.equal(await page.evaluate(()=>window.clicked),!blocked);
    if(blocked)assert.equal(await page.evaluate(()=>document.activeElement.id),'qty');
    else if(action==='fill')assert.equal(await page.locator('#qty').evaluate(e=>e.validity.valid),true);
  });
}
for(const down of [true,false]){
  test('trace handles '+(down?'supplier lookup failure':'a number shared by two lots'),async t=>{
    const page=await browser.newPage();
    t.after(()=>page.close());
    const src=fs.readFileSync('dashboard/traceability.html','utf8');
    await page.setContent(src.replace(/<script[\s\S]*?<\/script>/g,'').replace(/<link[^>]*>/g,''));
    const fn=src.slice(src.indexOf('async function runTrace()'),src.indexOf('function showDisambiguation('));
    await page.addScriptTag({content:`
      let selectedLotCode=null,selectedProductId=null,searchInput={value:'MAPLE-903'},debounceTimer,lotIndex=[],direction;
      let dropdown=document.createElement('div'),lookupGeneration=0;
      function filterLots(){window.choices=true;}function showSupplierOptions(){window.choices=true;}
      function setStatus(){}function updateURL(){}function renderDetailPanel(){}
      async function loadAuditReport(code){window.opened=code;}
      async function supplierOptions(){if(${down})throw Error();return {lots:[{exact:true,lot_id:1},{exact:true,lot_id:2}]};}
      ${fn}`});
    await page.evaluate(()=>runTrace());
    if(down){
      assert.equal(await page.evaluate(()=>window.opened),'MAPLE-903');
      assert.match(await page.innerText('body'),/supplier search unavailable/i);
    }else assert.deepEqual(await page.evaluate(()=>[!!window.choices,!!window.opened]),[true,false]);
  });
}

test('phone alert leaves the final button reachable and restores the page on dismissal',async t=>{
  const page=await browser.newPage({viewport:{width:390,height:720}});
  t.after(()=>page.close());
  await page.setContent('<body style="margin:0;padding-bottom:8px"><div style="height:940px"></div><button style="height:44px">Refresh this product</button></body>');
  await page.addScriptTag({path:'dashboard/save-feedback.js'});
  const height=()=>page.evaluate(()=>document.documentElement.scrollHeight);
  const before=await height();
  for(const text of ['Check this product.', 'Revisa este producto antes de seguir. '.repeat(12)]){
    await page.evaluate(msg=>{window.FLFeedback.show(msg);window.scrollTo(0,document.body.scrollHeight);},text);
    const last=await page.locator('body > button').boundingBox();
    const alert=await page.locator('#fl-save-alert').boundingBox();
    assert.ok(last.y+last.height<=alert.y,JSON.stringify({last,alert}));
  }
  await page.keyboard.press('Escape');
  assert.equal(await height(),before);
});
