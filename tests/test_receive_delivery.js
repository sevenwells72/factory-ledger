const test=require('node:test');
const assert=require('node:assert/strict');
function screen(){
  const buttons=[],calls=[];
  const ui={t:s=>s,el:(tag,text,parent)=>{
    const node={value:'',text,parentElement:parent,scrollIntoView(){},replaceChildren(){},remove(){this.hidden=true;},focus(){}};
    if(tag==='button')buttons.push(node);
    return node;
  },supplierLotRows:()=>({apply(){}}),failure(){},request:async()=>{throw {result:{detail:{line:2}}};},
    ticketCard(parent,path,body,options){
      function prepare(){calls.push({...body});options.deliveryLine(()=>({ticket:'test'}));}
      prepare();return {refresh:prepare};
    }
  };
  require('node:vm').runInNewContext(require('node:fs').readFileSync('dashboard/receive-delivery.js','utf8'),
    {window:{FLLedger:ui},crypto:{randomUUID:()=>1}});
  const api=ui.deliveryLines({fields:{},picker:()=>({id:()=>2}),invalidate(){}});
  return {api,buttons,calls,ui};
}
test('wait for the server before offering another product',()=>{
  const {api,buttons}=screen();
  assert.equal(buttons[0].hidden,true);
  api.available(true);assert.equal(buttons[0].hidden,false);
  api.available(false);assert.equal(buttons[0].hidden,true);
});
test('refresh only the rejected product without losing the others',async()=>{
  const {api,buttons,calls,ui}=screen();
  api.available?.(true);
  buttons[0].onclick();
  api.review({first:{supplier_id:55,product_id:1,note:'keep',photo_wont_upload:true},form:{},draft:ui.el(),selector:{}});
  await buttons.find(b=>b.text==='Record whole delivery').onclick();
  const refresh=buttons.find(b=>!b.hidden&&b.text==='Refresh this product');
  assert.ok(refresh);
  refresh.onclick();
  assert.deepEqual(calls.map(c=>c.product_id),[1,2,2]);
  assert.deepEqual(calls.map(c=>c.delivery_position),[0,1,1]);
  assert.equal(calls[2].note,'keep');
  assert.ok(calls.every(c=>c.photo_wont_upload===true));
});

test('the bill photo is available to every product review and refresh',async()=>{
  const {api,buttons,calls,ui}=screen();
  api.available(true);
  buttons[0].onclick();
  api.review({first:{supplier_id:15,product_id:1},photo:{attachment_id:824},form:{},draft:ui.el(),selector:{}});
  await buttons.find(b=>b.text==='Record whole delivery').onclick();
  buttons.find(b=>!b.hidden&&b.text==='Refresh this product').onclick();
  assert.deepEqual(calls.map(c=>c.attachment_ids?.[0]),[824,824,824]);
});
