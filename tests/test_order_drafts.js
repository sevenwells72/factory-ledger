const test=require('node:test');
const assert=require('node:assert/strict');
const {chromium}=require(process.env.PLAYWRIGHT_MODULE||'playwright');

let browser;
test.before(async()=>{browser=await chromium.launch({channel:process.env.PLAYWRIGHT_CHANNEL||'chrome'});});
test.after(async()=>{await browser?.close();});

async function form(t,failures){
  const page=await browser.newPage();
  t.after(()=>page.close());
  await page.setContent('<header></header><form><section></section></form>');
  await page.evaluate(lost=>{
    crypto.randomUUID=()=> '132d0aa0-db1b-4d68-adaf-166eff159b45';
    window.calls=[];window.errors=[];
    window.FLLedger={
      t:(en,es)=>({en,es}),setText:(el,msg)=>el.textContent=msg.en,
      el(tag,label,parent){
        const e=document.createElement(tag);
        if(label)e.textContent=label.en;
        parent.append(e);return e;
      },
      failure:e=>errors.push(e.message),
      async request(path,data){
        calls.push(structuredClone(data));
        if(lost-->0)throw Object.assign(Error('lost response'),{transport:true});
        return {id:data.id,version:data.version+1,missing:[]};
      }
    };
  },failures);
  await page.addScriptTag({path:'dashboard/order-drafts.js'});
  await page.evaluate(()=>{
    const form=document.querySelector('form');
    const controls={};
    for(const key of ['customer_po','no_po','requested_ship_date','order_date','notes','notes_es']){
      controls[key]=document.createElement('input');controls[key].name=key;form.append(controls[key]);
    }
    window.finishDraft=FLOrderDrafts.mount({form,starts:document.querySelector('header'),
      fields:document.querySelector('section'),controls,rows:()=>[],customer:{input:{value:''}},
      editingCustomer:()=>false,busy:()=>{}});
    window.saveDraft=()=>Array.from(form.querySelectorAll('button')).find(b=>b.textContent==='Save as draft').onclick();
  });
  return page;
}

for(const action of ['save','finish','unchanged','lost twice']){
  test('recover a lost save before '+action,async t=>{
    const page=await form(t,action==='lost twice'?2:1);
    const notes=page.locator('[name=notes]');
    await notes.fill('Blue');
    await page.evaluate(()=>saveDraft());
    assert.deepEqual(await page.evaluate(()=>errors),['lost response']);
    if(action!=='unchanged')await notes.fill('Blue and green');
    if(action==='lost twice'){
      await page.evaluate(()=>saveDraft());
      await notes.fill('Blue and gold');
    }
    const body=await page.evaluate(async finish=>{
      const body={requested_ship_date:'2029-04-15'};
      if(finish)await finishDraft(body);
      else await saveDraft();
      return body;
    },action==='finish');
    const calls=await page.evaluate(()=>calls);
    assert.deepEqual(calls[1],calls[0]);
    if(action==='lost twice')assert.deepEqual(calls[2],calls[0]);
    if(action==='unchanged')assert.equal(calls.length,2);
    else{
      assert.equal(calls.at(-1).form.notes,await notes.inputValue());
      assert.equal(calls.at(-1).version,1);
      assert.equal(calls.at(-1).id,calls[0].id);
      if(action==='finish')assert.deepEqual(body.saved_draft,{id:calls[0].id,version:2});
    }
  });
}
