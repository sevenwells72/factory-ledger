const test=require('node:test');const assert=require('node:assert/strict');const fs=require('node:fs');const path=require('node:path');const vm=require('node:vm');
// Purchase requests page (migration 114): Arturo enters, FL warns about an open request or order on the way and the
// request can still be added; Luz or Michael mark it ordered or cancel it. FL enforces every rule.
const read=file=>fs.readFileSync(path.join(__dirname,'../dashboard',file),'utf8');

function el(tag,text,parent){const n={tag,textContent:text||'',children:[],dataset:{},hidden:false,value:'',append(c){n.children.push(c);},replaceChildren(){n.children=[];},setAttribute(){}};if(parent)parent.children.push(n);return n;}
function walk(node,out=[]){out.push(node);node.children.forEach(c=>walk(c,out));return out;}
const tick=()=>new Promise(r=>setImmediate(r));

const request={id:7,product_id:3,display_name:'Oats',unit:'lb',qty:500,requested_by:'Arturo',orderer:'Luz',state:'open',status:'open',created_at:'2026-12-16T12:00:00Z',
  open_orders:[{id:4,reference:'PO-4',supplier:'Mill',expected_qty:1000,received_qty:0}]};

async function run(me,{answerPost}={}){
  const content=el('div'),notice=el('div');const sent=[],notes=[];
  const list={available:true,me,can_enter:['Arturo','Michael'].includes(me),can_order:['Luz','Michael'].includes(me),
    products:['Arturo','Michael'].includes(me)?[{id:3,name:'Oats',unit:'lb'}]:[],purchase_requests:[me==='Arturo'?{...request,open_orders:undefined}:request]};
  const ui={bind(){},el,t:(en)=>en,lang:'en',formatNumber:String,ready:Promise.resolve(true),notice(m){notes.push(m);},failure(e){notes.push(e.message);},
    request:async(p,body)=>{if(body){sent.push([p,JSON.parse(JSON.stringify(body))]);if(answerPost)return answerPost(p,body,sent.length);return {};}return list;}};
  vm.runInNewContext(read('purchase-requests.js'),{FLLedger:ui,document:{getElementById:id=>id==='content'?content:notice},window:{addEventListener(){},location:{hash:''}},Date,Promise,Number,String,Object});
  await tick();await tick();return {content,sent,notes,nodes:()=>walk(content)};
}

test('page wiring: own script, no innerHTML, linked from the home page and checked for updates',()=>{
  assert.match(read('purchase-requests.html'),/<script defer src="purchase-requests\.js\?v=\d+"/);
  assert.doesNotMatch(read('purchase-requests.js'),/innerHTML/);
  assert.match(read('index.html'),/href="purchase-requests\.html"/);
});

test('Arturo enters a request; a warning shows what is on the way and he can still add it',async()=>{
  const dup={result:{detail:{error_code:'PURCHASE_REQUEST_ALREADY_ON_THE_WAY',requests:[request],orders:request.open_orders}}};
  const page=await run('Arturo',{answerPost:(p,body,n)=>{if(n===1)throw Object.assign(new Error('dup'),dup);return {};}});
  const nodes=page.nodes();
  assert.equal(nodes.some(n=>n.dataset.markOrdered===''),false,'Arturo does not mark ordered');
  const item=nodes.find(n=>n.dataset.item==='');const qty=nodes.find(n=>n.dataset.qty==='');const add=nodes.find(n=>n.dataset.addRequest==='');
  add.onclick();assert.equal(page.sent.length,0);assert.match(page.notes[0],/Choose the item/);
  item.value='3';qty.value='250';add.onclick();await tick();await tick();
  assert.deepEqual(page.sent[0],['/purchase-requests',{product_id:3,qty:250}]);
  const warn=page.nodes().find(n=>n.dataset.duplicateWarning==='');assert.ok(warn,'the warning is shown');
  assert.ok(walk(warn).some(n=>/Request #7/.test(n.textContent)));
  assert.ok(walk(warn).some(n=>/Order on the way: PO PO-4/.test(n.textContent)));
  page.nodes().find(n=>n.dataset.confirmDuplicate==='').onclick();await tick();
  assert.deepEqual(page.sent[1],['/purchase-requests',{product_id:3,qty:250,confirm_duplicate:true}]);
});

test('a not-listed item is typed; the orderer is sent only when picked',async()=>{
  const page=await run('Arturo');const nodes=page.nodes();
  nodes.find(n=>n.dataset.item==='').value='other';nodes.find(n=>n.dataset.itemText==='').value='  Pallet wrap ';
  nodes.find(n=>n.dataset.orderer==='').value='Michael';nodes.find(n=>n.dataset.addRequest==='').onclick();await tick();
  assert.deepEqual(page.sent[0],['/purchase-requests',{item_text:'Pallet wrap',orderer:'Michael'}]);
});

test('Luz marks a request ordered against an FL order, or with a note, and cancels with a reason',async()=>{
  const page=await run('Luz');const nodes=page.nodes();
  assert.equal(nodes.some(n=>n.dataset.addRequest===''),false,'Luz does not enter requests');
  assert.ok(nodes.some(n=>/Arturo enters purchase requests/.test(n.textContent)));
  const pick=nodes.find(n=>n.dataset.orderPick==='');const go=nodes.find(n=>n.dataset.markOrdered==='');
  go.onclick();assert.equal(page.sent.length,0);assert.match(page.notes[0],/Pick the FL order/);
  pick.value='4';go.onclick();await tick();
  assert.deepEqual(page.sent[0],['/purchase-requests/7/ordered',{expected_receipt_id:4}]);
  await tick();
  const again=page.nodes();again.find(n=>n.dataset.orderedNote==='').value='Called Mill, PO by phone';
  again.find(n=>n.dataset.markOrdered==='').onclick();await tick();
  assert.deepEqual(page.sent[1],['/purchase-requests/7/ordered',{note:'Called Mill, PO by phone'}]);
  await tick();
  const c=page.nodes();c.find(n=>n.dataset.cancelReason==='').value='no';c.find(n=>n.dataset.cancelRequest==='').onclick();
  assert.equal(page.sent.length,2);
  c.find(n=>n.dataset.cancelReason==='').value='Bought locally';c.find(n=>n.dataset.cancelRequest==='').onclick();await tick();
  assert.deepEqual(page.sent[2],['/purchase-requests/7/cancel',{reason:'Bought locally'}]);
});

test('the home page points to the new page once FL hides the old list',()=>{
  const js=read('dashboard.js');
  assert.match(js,/requestsMovedTo = data\.hidden && data\.moved_to/);
  assert.match(js,/href="purchase-requests\.html"/);
});
