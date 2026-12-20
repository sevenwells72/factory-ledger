const test=require('node:test');const assert=require('node:assert/strict');const fs=require('node:fs');const path=require('node:path');const vm=require('node:vm');
// Ready orders check page (migration 117).
const read=file=>fs.readFileSync(path.join(__dirname,'../dashboard',file),'utf8');
function el(tag,text,parent){const n={tag,textContent:String(text??''),children:[],dataset:{},hidden:false,append(c){n.children.push(c);},replaceChildren(){n.children=[];}};if(parent)parent.children.push(n);return n;}
function walk(node,out=[]){out.push(node);node.children.forEach(c=>walk(c,out));return out;}
const tick=async()=>{for(let i=0;i<4;i++)await new Promise(r=>setImmediate(r));};
const order=(over={})=>({id:7,order_number:'SO-261210-001',customer:'Setton',customer_po:'4471',ship_date:'2026-12-18',late:false,ready_at:'2026-12-15T18:00:00Z',said_shipped_on:null,today:null,...over});
const answer=(a,by='Arturo')=>({answer:a,checked_by:by,checked_at:'2026-12-16T21:05:00Z'});
async function run(first,post){
 const content=el('div'),notice=el('div'),sent=[],notes=[],on={},asked=[];let next=0;const answers=Array.isArray(first)?first:[first];
 const ui={bind(){},el,t:en=>en,lang:'en',ready:Promise.resolve(true),failure(e){notes.push(e.message);},request:async(p,b)=>{if(!b){asked.push(p);return answers[Math.min(asked.length,answers.length)-1];}sent.push([p,JSON.parse(JSON.stringify(b))]);return post(sent.length);}};
 vm.runInNewContext(read('ready-check.js'),{FLLedger:ui,setInterval(f){on.minute=f;},document:{hidden:false,addEventListener(n,f){on[n]=f;},getElementById:id=>id==='content'?content:notice},window:{addEventListener(n,f){on[n]=f;},crypto:{randomUUID:()=>'request-number-'+(++next)}},Map,Date,Promise,Number,String,Math});
 await tick();return {content,sent,notes,on,asked,nodes:()=>walk(content),text:()=>walk(content).map(n=>n.textContent).join(' | '),button:a=>walk(content).find(n=>n.dataset.answer===a)};}
const page=(orders,history=[])=>({available:true,day:new Date().toLocaleDateString('en-CA',{timeZone:'America/New_York'}),orders,to_check:orders.filter(o=>!o.today).length,history});

test('the page is in the menu and never writes HTML',()=>{
 assert.match(read('ready-check.html'),/<script defer src="ready-check\.js\?v=\d+"/);assert.doesNotMatch(read('ready-check.js'),/innerHTML/);assert.match(read('index.html'),/href="ready-check\.html"/);
});
test('each order has the two answers; a tap records one and redraws from what FL returns',async()=>{
 const p=await run(page([order()]),()=>page([order({today:answer('in_ready_area')})],[{day:'2026-12-16',order_id:7,order_number:'SO-261210-001',customer:'Setton',...answer('in_ready_area')}]));
 assert.match(p.text(),/Setton · Dec 18/);assert.match(p.text(),/Still to check today: 1 of 1/);
 await p.button('in_ready_area').onclick();assert.deepEqual(p.sent,[['/ready-check/7',{answer:'in_ready_area',client_request_id:'request-number-1'}]]);
 assert.match(p.text(),/Today: Still in the ready area · Arturo · 4:05/);assert.match(p.text(),/All Ready orders have been checked today/);assert.ok(p.button('shipped'));assert.equal(p.button('in_ready_area'),undefined);
});
test('Shipped stays on the list with a link to the Ship form',async()=>{
 const p=await run(page([order({said_shipped_on:'2026-12-15'})]),()=>{});
 assert.match(p.text(),/Answered Shipped on Dec 15\. The shipment is not in FL yet/);assert.ok(p.button('shipped'));assert.equal(p.nodes().find(n=>n.tag==='a').href,'entry.html?action=ship&order=7');
});
test('a lost answer is sent again with the same number; a refusal gets a new one',async()=>{
 let status;const p=await run(page([order()]),()=>{throw Object.assign(Error('x'),{status});});
 await p.button('shipped').onclick();await p.button('shipped').onclick();assert.equal(p.sent[0][1].client_request_id,p.sent[1][1].client_request_id);
 status=409;await p.button('shipped').onclick();await p.button('shipped').onclick();assert.notEqual(p.sent[2][1].client_request_id,p.sent[3][1].client_request_id);assert.equal(p.notes.length,4);
});
test('an answer that comes back after the person changed is not drawn',async()=>{
 let done;const p=await run(page([order()]),()=>new Promise(r=>{done=r;}));const waiting=p.button('shipped').onclick();
 p.on['ledger-signout']();done(page([order({today:answer('shipped')})]));await waiting;assert.equal(p.content.children.length,0);
});
test('after another answer is in, an earlier lost tap is not repeated with its old number',async()=>{
 let n=0;const p=await run(page([order()]),()=>{if(++n===1)throw Error('lost');return page([order({today:answer(n===2?'in_ready_area':'shipped')})]);});
 await p.button('shipped').onclick();await p.button('in_ready_area').onclick();await p.button('shipped').onclick();
 assert.notEqual(p.sent[0][1].client_request_id,p.sent[2][1].client_request_id);assert.match(p.text(),/Today: Shipped/);
});
test('Refresh waits while an answer is being saved, so the saved answer shows',async()=>{
 let done;const p=await run(page([order()]),()=>new Promise(r=>{done=r;}));const waiting=p.button('shipped').onclick();
 await p.nodes().find(n=>n.textContent==='Refresh').onclick();assert.equal(p.asked.length,1);
 done(page([order({today:answer('shipped')})]));await waiting;assert.match(p.text(),/Today: Shipped/);
});
test('the next day the page asks FL again by itself',async()=>{
 const old={...page([order({today:answer('in_ready_area')})]),day:'2026-01-01'};const p=await run([old,page([order()])],()=>{});
 assert.match(p.text(),/All Ready orders have been checked today/);p.on.visibilitychange();await tick();assert.match(p.text(),/Still to check today: 1 of 1/);p.on.minute();await tick();assert.equal(p.asked.length,2);
});
test('after a refresh a lost tap gets a new number',async()=>{
 const p=await run([page([order()]),page([order({today:answer('in_ready_area','Michael')})])],()=>{throw Error('lost');});
 await p.button('shipped').onclick();await p.nodes().find(n=>n.textContent==='Refresh').onclick();await p.button('shipped').onclick();
 assert.notEqual(p.sent[0][1].client_request_id,p.sent[1][1].client_request_id);
});
test('another person chosen while an answer is saved gets their own list',async()=>{
 let done;const p=await run(page([order()]),()=>new Promise(r=>{done=r;}));const waiting=p.button('shipped').onclick();
 p.on['ledger-auth']();await tick();assert.equal(p.asked.length,2);assert.ok(p.button('shipped'));
 done(page([order({today:answer('shipped')})]));await waiting;assert.doesNotMatch(p.text(),/Today:/);assert.ok(p.button('shipped'));
});
test('saving one order ends lost taps on the others, and an old person’s refusal leaves the new person’s tap alone',async()=>{
 let n=0;const two=[order(),order({id:8})],p=await run(page(two),()=>{if(++n===1)throw Error('lost');return page(two);});
 const tap=(id,a)=>walk(p.nodes().find(x=>x.dataset.orderId===id)).find(x=>x.dataset.answer===a).onclick();
 await tap(7,'shipped');await tap(8,'shipped');await tap(7,'shipped');assert.notEqual(p.sent[0][1].client_request_id,p.sent[2][1].client_request_id);
 let refuse,m=0;const q=await run(page([order()]),()=>{if(++m===1)return new Promise((_,no)=>{refuse=no;});throw Error('lost');});
 const old=q.button('shipped').onclick();q.on['ledger-auth']();await tick();await q.button('shipped').onclick();
 refuse(Object.assign(Error('no'),{status:409}));await old;await q.button('shipped').onclick();assert.equal(q.sent[1][1].client_request_id,q.sent[2][1].client_request_id);
});
test('switched off says so',async()=>{const p=await run({available:false,message:'The Ready check is not switched on yet.',message_es:''},()=>{});assert.match(p.text(),/not switched on yet/);});
// The Pallets link shows only when FL says pallet entry is on (`pallet_entry`, migration 125).
test('the Pallets link of each order: absent when FL does not say, absent when off, there when on',async()=>{
 const links=p=>p.nodes().filter(n=>n.dataset.pallets!==undefined);
 for(const answer of [page([order()]),{...page([order()]),pallet_entry:false},{...page([order()]),pallet_entry:'yes'}]){
  const p=await run(answer,()=>{});assert.deepEqual(links(p),[]);assert.doesNotMatch(p.text(),/Pallets/);assert.ok(p.button('in_ready_area')&&p.button('shipped'));}
 const on=await run({...page([order(),order({id:8,order_number:'SO-261210-002'})]),pallet_entry:true},()=>({...page([order({today:answer('in_ready_area')})]),pallet_entry:false}));
 assert.deepEqual(links(on).map(n=>[n.tag,n.textContent,n.href]),[['a','Pallets','pallets.html?order=7'],['a','Pallets','pallets.html?order=8']]);
 // The page draws from each answer of FL: an answer that says off takes the link away.
 await on.button('in_ready_area').onclick();assert.deepEqual(links(on),[]);
 assert.match(read('ready-check.js'),/if\(data\.pallet_entry===true\)\{const pallets=ui\.el\('a',ui\.t\('Pallets','Tarimas'\),actions\);/);
 assert.equal((read('ready-check.js').match(/pallets\.html/g)||[]).length,1);
 assert.match(read('ready-check.html'),/<script defer src="ready-check\.js\?v=4"/);
});
