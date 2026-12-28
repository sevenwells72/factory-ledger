const test=require('node:test');const assert=require('node:assert/strict');const fs=require('node:fs');const path=require('node:path');const vm=require('node:vm');
// Receive form (migration 111): PO number, open order, BOL photo / "No paperwork came" / photo will not upload.
const {plan}=require('../dashboard/receive-matching.js');
const read=file=>fs.readFileSync(path.join(__dirname,'../dashboard',file),'utf8');
const bol={kind:'bol',content_type:'image/png'},label={kind:'lot_tag',content_type:'image/png'};

test('before FL switches it on the form adds nothing and refuses nothing',()=>{
 assert.deepEqual(plan({on:false,po:'PO 1',pick:'none'}),{});
});

test('PO number, picked order and None of these go to FL as typed',()=>{
 assert.deepEqual(plan({on:true,po:'  PO-12 ',pick:'',attachment:bol}),{po_number:'PO-12'});
 assert.deepEqual(plan({on:true,po:'',pick:'7',attachment:bol}),{order_id:7});
 assert.deepEqual(plan({on:true,po:'',pick:'none',attachment:bol}),{no_order_match:true});
});

test('a BOL photo is required unless the photo will not upload',()=>{
 assert.throws(()=>plan({on:true,pick:''}),e=>/BOL photo/.test(e.en)&&/foto del BOL/.test(e.es));
 assert.throws(()=>plan({on:true,pick:'',attachment:label}),e=>/BOL photo/.test(e.en),'a label photo is not the BOL');
 assert.deepEqual(plan({on:true,pick:'',photoWontUpload:true}),{photo_wont_upload:true});
});

test('No paperwork came needs a note and a pallet or label photo (or the photo-will-not-upload tick)',()=>{
 assert.throws(()=>plan({on:true,noPaperwork:true,note:' no ',attachment:label}),e=>/at least 5/.test(e.en));
 assert.throws(()=>plan({on:true,noPaperwork:true,note:'Driver had nothing'}),e=>/pallet or label/.test(e.en));
 assert.deepEqual(plan({on:true,noPaperwork:true,note:'Driver   had nothing',attachment:label}),{no_paperwork_note:'Driver had nothing'});
 assert.deepEqual(plan({on:true,noPaperwork:true,note:'Driver had nothing',photoWontUpload:true}),{photo_wont_upload:true,no_paperwork_note:'Driver had nothing'});
});

test('entry page loads the receive matching script before entry.js and entry.js still works without it',()=>{
 const html=read('entry.html');
 assert.ok(html.indexOf('receive-matching.js?v=')>0&&html.indexOf('receive-matching.js?v=')<html.indexOf('entry.js?v='));
 assert.match(read('entry.js'),/ui\.receiveMatching\)receiveMatching=ui\.receiveMatching\(/);
});

function el(tag,text,parent){const n={tag,textContent:text||'',children:[],dataset:{},hidden:false,value:'',append(c){n.children.push(c);},replaceChildren(){n.children=[];},setAttribute(){}};if(parent)parent.children.push(n);return n;}
function walk(node,out=[]){out.push(node);node.children.forEach(c=>walk(c,out));return out;}

test('the receive form shows the PO box only when FL says it is on, and lists the supplier\'s open orders',async()=>{
 const requests=[];let answer={available:true,orders:[{id:4,product_name:'Oats',reference_number:'PO-4',remaining:500,oats_kind:'yoshon'}]};
 const ui={el,t:(en)=>en,setText:(n,v)=>{n.textContent=v;},formatNumber:String,problem:m=>new Error(m),request:async p=>{requests.push(p);return answer;}};
 vm.runInNewContext(read('receive-matching.js'),{window:{FLLedger:ui},URLSearchParams,Number,String,Object});
 const fields=el('div');const form=ui.receiveMatching({fields,invalidate(){},supplier:()=>({id:9}),product:()=>({id:3})});
 const box=fields.children[0];assert.equal(box.hidden,true);
 await form.reload();
 assert.equal(requests[0],'/receive/open-orders?supplier_id=9&product_id=3');
 assert.equal(box.hidden,false);
 const buttons=()=>walk(box).filter(n=>n.tag==='button');
 assert.deepEqual(buttons().map(o=>o.value),['4','none']);
 assert.match(walk(box).map(n=>n.textContent).join(' '),/500 lb still expected.*Yoshon/);
 const delivery=()=>{const data={};form.apply(data,bol);return data;};
 assert.deepEqual(delivery(),{});
 buttons()[0].onclick();assert.deepEqual(delivery(),{order_id:4});
 answer.orders.push({id:8,remaining:60});await form.reload();
 assert.deepEqual(delivery(),{});
 assert.deepEqual(buttons().map(o=>o.value),['4','8','none']);
 buttons()[2].onclick();assert.deepEqual(delivery(),{no_order_match:true});
 answer.orders=[];await form.reload();assert.deepEqual(delivery(),{});
 assert.ok(walk(box).some(n=>/No open purchase orders/.test(n.textContent)));
 answer={available:false,orders:[]};await form.reload();assert.equal(box.hidden,true);
});

test('unmatched deliveries page: Luz sees the order choice and Link; others see the list only',async()=>{
 const html=read('unmatched-deliveries.html');assert.match(html,/<script defer src="unmatched-deliveries\.js\?v=\d+"/);
 assert.match(read('receipt-shell.js'),/\['unmatched-deliveries\.html','Unmatched deliveries \/ Entregas sin pedido'\]/);
 assert.doesNotMatch(read('unmatched-deliveries.js'),/innerHTML/);
 const run=async canLink=>{const content=el('div'),notice=el('div');const sent=[];
  const ui={bind(){},el,t:(en)=>en,lang:'en',formatNumber:String,ready:Promise.resolve(true),notice(){},failure(){},
   request:async(p,body)=>{if(body){sent.push([p,body]);return {};}return {available:true,can_link:canLink,
    deliveries:[{transaction_id:11,product_name:'Oats',quantity_lb:500,supplier_name:'Mill',occurred_at:'2026-12-15T12:00:00Z',receipt_number:'RCV-1',match_how:'po_number',po_number:'PO-X',paperwork:'bol_photo',orders:[{id:4,reference_number:'PO-4',remaining:500}]}],links:[]};}};
  vm.runInNewContext(read('unmatched-deliveries.js'),{FLLedger:ui,document:{getElementById:id=>id==='content'?content:notice},window:{addEventListener(){}},Date,Promise,Number,String});
  await new Promise(r=>setImmediate(r));await new Promise(r=>setImmediate(r));return {content,sent};};
 const luz=await run(true);const nodes=walk(luz.content);
 const select=nodes.find(n=>n.tag==='select');const link=nodes.find(n=>n.tag==='button'&&n.dataset.linkDelivery==='');
 assert.ok(select&&link);select.value='4';link.onclick();await new Promise(r=>setImmediate(r));
 assert.deepEqual(JSON.parse(JSON.stringify(luz.sent[0])),['/receive/11/link',{expected_receipt_id:4}]);
 const arturo=await run(false);
 assert.equal(walk(arturo.content).some(n=>n.tag==='button'&&n.dataset.linkDelivery===''),false);
 assert.ok(walk(arturo.content).some(n=>/Only Luz or Michael/.test(n.textContent)));
});

test('product search ignores stale answers and keeps None of these through supplier selection and a lookup failure',async()=>{
 const requests=[];
 const ui={el,t:en=>en,formatNumber:String,request:path=>new Promise((resolve,reject)=>requests.push({path,resolve,reject}))};
 vm.runInNewContext(read('receive-matching.js'),{window:{FLLedger:ui},URLSearchParams});
 let product={id:10},supplier=null;
 const fields=el('div');
 const form=ui.receiveMatching({fields,invalidate(){},product:()=>product,supplier:()=>supplier,
   supplierPicker:{set(c){supplier=c;},clear(){supplier=null;form.reload('supplier');}}});
 const button=id=>walk(fields).find(n=>n.tag==='button'&&n.value===String(id));
 const body=()=>{const data={};form.apply(data,bol);return data;};
 const stale=form.reload();
 product={id:11};
 const current=form.reload();
 assert.equal(requests[1].path,'/receive/open-orders?product_id=11');
 const answer={available:true,orders:[{id:5,supplier_id:2,supplier_name:'Mill',remaining:60,reference_number:'881'}]};
 requests[1].resolve(answer);await current;
 requests[0].resolve({available:true,orders:[]});await stale;
 assert.deepEqual(body(),{});
 button(5).onclick();
 assert.equal(supplier.id,2);assert.equal(form.pickedReference,'881');
 assert.deepEqual(body(),{order_id:5});
 button('none').onclick();
 assert.equal(supplier,null);
 requests[2].resolve(answer);await new Promise(r=>setImmediate(r));
 walk(fields).find(n=>n.name==='po_number').value='881';
 supplier={id:2};
 const filtered=form.reload('supplier');
 assert.equal(requests[3].path,'/receive/open-orders?supplier_id=2&product_id=11');
 requests[3].reject(new Error('offline'));await filtered;
 assert.deepEqual(body(),{po_number:'881',no_order_match:true});
 button('none').onclick();
 assert.deepEqual(body(),{po_number:'881'});
});
