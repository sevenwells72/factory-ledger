const test=require('node:test');const assert=require('node:assert/strict');const fs=require('node:fs');const path=require('node:path');const vm=require('node:vm');
// Purchase requests page (migration 114): Arturo's form, the "already asked for" warning, and who sees which buttons.
const read=file=>fs.readFileSync(path.join(__dirname,'../dashboard',file),'utf8');
function el(tag,text,parent){const n={tag,textContent:text||'',children:[],dataset:{},hidden:false,value:'',append(c){n.children.push(c);},replaceChildren(){n.children=[];},remove(){},setAttribute(){}};if(parent)parent.children.push(n);return n;}
function walk(node,out=[]){out.push(node);node.children.forEach(c=>walk(c,out));return out;}
const tick=()=>new Promise(r=>setImmediate(r));

async function run(answer,post){
 const content=el('div'),notice=el('div');const sent=[],notes=[];
 const ui={bind(){},el,t:(en)=>en,lang:'en',formatNumber:String,ready:Promise.resolve(true),notice(m){notes.push(m);},failure(e){notes.push('FAIL '+e.message);},
  request:async(p,body)=>{if(body){sent.push([p,JSON.parse(JSON.stringify(body))]);return post?post(p,body,sent.length):{};}return answer;}};
 vm.runInNewContext(read('purchase-requests.js'),{FLLedger:ui,document:{getElementById:id=>id==='content'?content:notice},
  window:{addEventListener(){},location:{search:''},crypto:{randomUUID:()=>'0123456789abcdef'}},URLSearchParams,Date,Promise,Number,String,Math});
 await tick();await tick();return {content,sent,notes,nodes:()=>walk(content)};}

const request=(over={})=>({id:5,status:'not_ordered',item:'Coconut',qty:500,unit:'lb',note:null,requested_by:'Arturo',created_at:'2026-12-15T12:00:00Z',order:null,delivery:null,cancelled:null,orders_on_the_way:[],...over});

test('page loads its script, never writes HTML, and is in the dashboard menu',()=>{
 assert.match(read('purchase-requests.html'),/<script defer src="purchase-requests\.js\?v=\d+"/);
 assert.doesNotMatch(read('purchase-requests.js'),/innerHTML/);
 assert.match(read('index.html'),/href="purchase-requests\.html"/);
});

test('home page: once FL says the list moved, Supplies links to the new page and Request Supply goes there',()=>{
 const js=read('dashboard.js');
 assert.match(js,/state\.supplies\.movedTo = typeof data\.moved_to === 'string'/);
 assert.match(js,/if \(state\.supplies\.movedTo\) \{ window\.location\.href = state\.supplies\.movedTo; return; \}/);
 assert.match(read('index.html'),/dashboard\.js\?v=\d+/);
});

test('Arturo sees the form; the same key is sent again when he adds his anyway after the warning',async()=>{
 const found={open_requests:[request({id:3,requested_by:'Arturo'})],orders_on_the_way:[{id:8,reference_number:'PO-8',supplier_name:'Mill',remaining:200}]};
 const page=await run({available:true,me:'Arturo',can_enter:true,can_order:false,requests:[request()],products:[{id:2,name:'Coconut'}]},
  (p,body,n)=>{if(n===1){const e=Error('exists');e.status=409;e.result={detail:{error_code:'PURCHASE_REQUEST_EXISTS',message:'Already',message_es:'Ya',existing:found}};throw e;}return {};});
 const select=page.nodes().find(n=>n.dataset.product==='');select.value='2';select.onchange();
 const qty=page.nodes().find(n=>n.dataset.qty==='');qty.value='40';qty.oninput();
 page.nodes().find(n=>n.dataset.saveRequest==='').onclick();await tick();await tick();
 assert.deepEqual(page.sent[0],['/purchase-requests',{product_id:2,client_request_id:'0123456789abcdef',acknowledged_existing:false,client_source:'purchase-requests',qty:40}]);
 assert.ok(page.nodes().some(n=>n.dataset.existing===''),'the open request and the order on the way are shown');
 assert.ok(page.nodes().some(n=>/PO PO-8 · Mill · 200 lb still expected/.test(n.textContent)));
 const again=page.nodes().find(n=>n.dataset.saveRequest==='');assert.equal(again.textContent,'Add mine anyway');
 again.onclick();await tick();await tick();
 assert.equal(page.sent[1][1].acknowledged_existing,true);assert.equal(page.sent[1][1].client_request_id,'0123456789abcdef');
 // Arturo has no link button; he may cancel his own while it is not ordered.
 assert.equal(page.nodes().some(n=>n.dataset.linkRequest===''),false);
 assert.ok(page.nodes().some(n=>n.dataset.cancelRequest===''));
});

test('Luz links a request to an order on the way and has no form',async()=>{
 const page=await run({available:true,me:'Luz',can_enter:false,can_order:true,products:[],
  requests:[request({orders_on_the_way:[{id:8,reference_number:'PO-8',remaining:200}]}),request({id:6,status:'ordered',linked_order_id:9,order:{id:9,how:'linked',reference_number:'PO-9',linked_by:'Michael'}})]});
 assert.equal(page.nodes().some(n=>n.dataset.requestForm===''),false);
 const select=page.nodes().find(n=>n.dataset.linkOrder==='');select.value='8';
 page.nodes().find(n=>n.dataset.linkRequest==='').onclick();await tick();
 assert.deepEqual(page.sent[0],['/purchase-requests/5/link',{order_id:8}]);
 const card=page.nodes().find(n=>n.dataset.requestId===6);const reason=walk(card).find(n=>n.dataset.reason==='');
 walk(card).find(n=>n.dataset.unlinkRequest==='').onclick();assert.match(page.notes.at(-1),/at least 5/);
 reason.value='Wrong order for this';walk(card).find(n=>n.dataset.unlinkRequest==='').onclick();await tick();
 assert.deepEqual(page.sent[1],['/purchase-requests/6/unlink',{note:'Wrong order for this'}]);
});

test('a request closed through a hand-made link can still have that link undone; nothing else on closed cards',async()=>{
 const page=await run({available:true,me:'Michael',can_enter:false,can_order:true,products:[],
  requests:[request({id:7,status:'closed',linked_order_id:9,order:{id:9,how:'linked',reference_number:'PO-9'},delivery:{receipt_number:'RCV-1'}}),
            request({id:8,status:'closed',order:{id:10,how:'placed',reference_number:'PO-10'},delivery:{receipt_number:'RCV-2'}})]});
 const linked=page.nodes().find(n=>n.dataset.requestId===7),placed=page.nodes().find(n=>n.dataset.requestId===8);
 assert.ok(walk(linked).some(n=>n.dataset.unlinkRequest===''));
 assert.equal(walk(linked).some(n=>n.dataset.cancelRequest===''),false);
 assert.equal(walk(placed).some(n=>n.tag==='button'),false);
});

test('a link to an order cancelled since still shows Undo link; closed orders are offered to link',async()=>{
 const page=await run({available:true,me:'Luz',can_enter:false,can_order:true,products:[],
  requests:[request({id:9,linked_order_id:4,order:null}),request({id:10,orders_on_the_way:[{id:5,reference_number:'PO-5',closed:true}]})]});
 const cancelled=page.nodes().find(n=>n.dataset.requestId===9);
 assert.ok(walk(cancelled).some(n=>n.dataset.unlinkRequest===''));
 assert.ok(walk(cancelled).some(n=>/order #4, which was cancelled/.test(n.textContent)));
 const other=page.nodes().find(n=>n.dataset.requestId===10);
 assert.ok(walk(other).some(n=>n.tag==='option'&&/PO PO-5 · closed/.test(n.textContent)));
});

test('before FL switches it on the page says so and shows nothing else',async()=>{
 const page=await run({available:false,requests:[]});
 assert.ok(page.nodes().some(n=>/Purchase requests are unavailable.*contact the office/.test(n.textContent)));
 assert.equal(page.nodes().some(n=>n.tag==='button'),false);
});
