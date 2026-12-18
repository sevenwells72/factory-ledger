const test=require('node:test');const assert=require('node:assert/strict');const fs=require('node:fs');const path=require('node:path');const vm=require('node:vm');
// Pallets of an order page (migration 125; card B28).
const read=file=>fs.readFileSync(path.join(__dirname,'../dashboard',file),'utf8');
function el(tag,text,parent){const n={tag,textContent:String(text??''),children:[],dataset:{},hidden:false,append(c){n.children.push(c);},replaceChildren(){n.children=[];},querySelectorAll(){return walk(n).slice(1).filter(x=>['input','select','textarea','button'].includes(x.tag));}};if(parent)parent.children.push(n);return n;}
function walk(node,out=[]){out.push(node);node.children.forEach(c=>walk(c,out));return out;}
const tick=async()=>{for(let i=0;i<4;i++)await new Promise(r=>setImmediate(r));};
const today=()=>new Date().toLocaleDateString('en-CA',{timeZone:'America/New_York'});
const granola=(on=0,ordered=4)=>({product_id:11,name:'Granola 25 LB',unit:'cases',case_size_lb:25,ordered,on_pallets:on,difference:on-ordered});
const coconut=(on=0)=>({product_id:12,name:'Coconut',unit:'lb',ordered:100,on_pallets:on,difference:on-100});
const entry=(over={})=>({id:5,pallet_number:1,product_id:11,product:'Granola 25 LB',label_date:'2026-12-15',no_label_date:false,quantity:3,unit:'cases',entered_by:'Arturo',entered_at:'2026-12-17T21:05:00Z',...over});
function page(over={}){const lines=over.lines||[];const pallets=[...new Set(lines.map(l=>l.pallet_number))].map(n=>({pallet_number:n,lines:lines.filter(l=>l.pallet_number===n)}));
 return {available:true,order:{id:7,order_number:'SO-261210-001',customer:'Setton',customer_po:'4471',ship_date:'2026-12-18',state:'open'},can_write:true,
  products:[granola()],pallets,removed:[],status:'none',version:'v-seen',short_confirmed:null,next_pallet_number:lines.length?Math.max(...lines.map(l=>l.pallet_number))+1:1,...over,lines:undefined};}
async function run(first,post,search='?order=7'){
 const content=el('div'),notice=el('div'),sent=[],notes=[],good=[],on={},asked=[];let next=0;const answers=Array.isArray(first)?first:[first];
 const ui={bind(){},el,t:en=>en,lang:'en',ready:Promise.resolve(true),formatNumber:n=>String(n),failure(e){notes.push(e.message);},notice(m,kind){(kind==='good'?good:notes).push(String(m));},
  request:async(p,b)=>{if(!b){asked.push(p);return answers[Math.min(asked.length,answers.length)-1];}sent.push([p,JSON.parse(JSON.stringify(b))]);return post(sent.length);}};
 vm.runInNewContext(read('pallets.js'),{FLLedger:ui,URLSearchParams,document:{getElementById:id=>id==='content'?content:notice},
  window:{location:{search},addEventListener(n,f){on[n]=f;},crypto:{randomUUID:()=>'request-number-'+(++next)}},Map,Set,Date,Promise,Number,String,Math});
 await tick();
 const find=key=>walk(content).find(n=>key in n.dataset);
 return {content,sent,notes,good,on,asked,find,nodes:()=>walk(content),text:()=>walk(content).map(n=>n.textContent).join(' | '),
  fill(values){for(const [key,value] of Object.entries(values)){const input=find(key);if(key==='noDate'){input.checked=value;input.onchange();}else{input.value=String(value);(key==='product'?input.onchange:input.oninput)();}}},
  save:()=>find('save').onclick()};}

test('the page loads its script, never writes HTML, and is reached from the order page and the Ready check',()=>{
 assert.match(read('pallets.html'),/<script defer src="pallets\.js\?v=\d+"/);assert.doesNotMatch(read('pallets.js'),/innerHTML/);
 assert.match(read('pallets.html'),/<script defer src="update-notice\.js\?v=1"><\/script>/);assert.match(read('pallets.html'),/href="index\.html"/);
 assert.match(read('ready-check.js'),/pallets\.html\?order='\+o\.id/);assert.match(read('dashboard.js'),/pallets\.html\?order=/);
});
test('the order, the comparison in words and the pallets are shown',async()=>{
 const p=await run(page({products:[granola(3),coconut(120),{product_id:13,name:'Oats 50 LB',unit:'cases',ordered:2,on_pallets:2,difference:0}],lines:[entry(),entry({id:6,pallet_number:2,product_id:12,product:'Coconut',quantity:120,unit:'lb',label_date:null,no_label_date:true})],status:'over'}),()=>{});
 assert.deepEqual(p.asked,['/sales/orders/7/pallets']);assert.match(p.text(),/Setton · Dec 18, 2026/);assert.match(p.text(),/SO-261210-001 · PO 4471/);
 assert.match(p.text(),/Product \| Ordered \| On pallets \| Difference/);
 assert.match(p.text(),/Granola 25 LB \| 4 cases \| 3 cases \| short by 1 case/);assert.match(p.text(),/Coconut \| 100 lb \| 120 lb \| over by 20 lb/);assert.match(p.text(),/Oats 50 LB \| 2 cases \| 2 cases \| matches/);
 assert.equal(p.find('status').dataset.status,'over');assert.match(p.text(),/Over: the pallets hold more than the order\. Fix the entry\./);
 assert.match(p.text(),/Pallet 1 \| .*Granola 25 LB · 3 cases · label Dec 15, 2026 · Arturo/);assert.match(p.text(),/Pallet 2 \| .*Coconut · 120 lb · No date on label · Arturo/);
 assert.equal(p.find('confirmShort'),undefined,'over is fixed, never confirmed');assert.equal(p.nodes().find(n=>n.tag==='a').href,'index.html');
});
test('Add to a pallet sends the label date and whole cases, then redraws from what FL returns',async()=>{
 const p=await run(page(),()=>({replayed:false,...page({products:[granola(3)],lines:[entry()],status:'short'})}));
 assert.equal(p.find('pallet').value,'1');assert.equal(p.find('product').value,'11','the only product is chosen');assert.equal(p.find('labelDate').max,today());
 assert.match(p.text(),/Cases on the pallet/);
 await p.save();assert.equal(p.sent.length,0);assert.match(p.notes[0],/Enter the date written on the pallet label, or choose "No date on label"\. Nothing was recorded\./);
 p.fill({labelDate:'2026-12-15',quantity:'2.5'});await p.save();assert.match(p.notes[1],/whole cases/);assert.equal(p.sent.length,0);
 p.fill({quantity:'3'});await p.save();
 assert.deepEqual(p.sent,[['/sales/orders/7/pallets',{pallet_number:1,product_id:11,label_date:'2026-12-15',no_label_date:false,quantity:3,unit:'cases',case_size_lb:25,client_request_id:'request-number-1'}]]);
 assert.match(p.good[0],/Saved: pallet 1 · Granola 25 LB · 3 cases/);assert.equal(p.find('status').dataset.status,'short');
 assert.equal(p.find('pallet').value,'2','the next pallet number is offered');assert.equal(p.find('quantity').value,'');
});
test('No date on label switches the date off; pounds may have decimals; the product must be chosen',async()=>{
 const p=await run(page({products:[granola(),coconut()]}),()=>page({products:[granola(),coconut(60.5)]}));
 assert.equal(p.find('product').value,'');p.fill({quantity:'60.5',noDate:true});assert.equal(p.find('labelDate').disabled,true);
 await p.save();assert.match(p.notes[0],/Choose the product/);
 p.fill({product:'12'});assert.match(p.text(),/Pounds on the pallet/);assert.equal(p.find('quantity').value,'60.5','what was typed stays');
 p.fill({pallet:'4'});await p.save();
 assert.deepEqual(p.sent[0][1],{pallet_number:4,product_id:12,label_date:null,no_label_date:true,quantity:60.5,unit:'lb',case_size_lb:null,client_request_id:'request-number-1'});
});
test('a lost Save is sent again with the same number; a refusal or a change gets a new one',async()=>{
 let status;const p=await run(page(),()=>{throw Object.assign(Error('x'),{status});});
 p.fill({labelDate:'2026-12-15',quantity:'3'});await p.save();await p.save();assert.equal(p.sent[0][1].client_request_id,p.sent[1][1].client_request_id);
 p.fill({quantity:'4'});await p.save();assert.notEqual(p.sent[1][1].client_request_id,p.sent[2][1].client_request_id);
 status=409;await p.save();await p.save();assert.equal(p.sent[2][1].client_request_id,p.sent[3][1].client_request_id);assert.notEqual(p.sent[3][1].client_request_id,p.sent[4][1].client_request_id);
 assert.equal(p.notes.length,5);assert.equal(p.find('quantity').value,'4','a refused entry stays in the form');
});
test('Remove asks for a reason first',async()=>{
 const p=await run(page({products:[granola(5)],lines:[entry({quantity:5})],status:'over'}),()=>page({removed:[{...entry({quantity:5}),reason:'Counted wrong',removed_by:'Arturo',removed_at:'2026-12-17T21:10:00Z'}]}));
 assert.equal(p.find('removeReason'),undefined);p.find('remove').onclick();assert.ok(p.find('removeReason'));
 await p.find('removeConfirm').onclick();assert.equal(p.sent.length,0);assert.match(p.notes[0],/why this line is removed\. Nothing was changed\./);
 p.find('removeCancel').onclick();assert.equal(p.find('removeReason'),undefined);
 p.find('remove').onclick();const reason=p.find('removeReason');reason.value=' Counted wrong ';reason.oninput();await p.find('removeConfirm').onclick();
 assert.deepEqual(p.sent,[['/sales/orders/7/pallets/5/remove',{reason:'Counted wrong',client_request_id:'request-number-1'}]]);
 assert.equal(p.find('status').dataset.status,'none');assert.match(p.text(),/Removed lines: 1/);assert.match(p.text(),/removed by Arturo · .*: Counted wrong/);
});
test('short: confirm going out short with an optional note; confirmed shows who and when',async()=>{
 const short=page({products:[granola(3)],lines:[entry()],status:'short'});
 const p=await run(short,()=>({...short,short_confirmed:{by:'Arturo',at:'2026-12-17T21:20:00Z',note:'Customer agreed'}}));
 assert.match(p.text(),/Short: the pallets hold less than the order/);const note=p.find('shortNote');note.value=' Customer agreed ';note.oninput();
 await p.find('confirmShort').onclick();assert.deepEqual(p.sent,[['/sales/orders/7/pallets/confirm-short',{note:'Customer agreed',version:'v-seen',client_request_id:'request-number-1'}]]);
 assert.match(p.text(),/Going out short: confirmed by Arturo · Dec 17, 4:20/);assert.match(p.text(),/Customer agreed/);assert.equal(p.find('confirmShort'),undefined);
 const q=await run(short,()=>short);await q.find('confirmShort').onclick();assert.equal(q.sent[0][1].note,null);
 for(const status of ['none','matches','over'])assert.equal((await run(page({status,lines:[entry()]}),()=>{})).find('confirmShort'),undefined,status);
});
test('B11: the page says when FL made the order Ready from these pallets',async()=>{
 const lines=[entry({quantity:4})];
 const none=await run(page({lines,products:[granola(4)],status:'matches',ready_from_pallets:false,ready_source:null}));
 assert.equal(none.find('ready'),undefined);assert.doesNotMatch(none.text(),/Ready to ship/);
 const match=await run(page({lines,products:[granola(4)],status:'matches',ready_from_pallets:true,ready_source:'pallets',order_status:{code:'ready',en:'Ready',es:'Listo'}}));
 // Card B27: the words are the order's one status, as FL sends it.
 assert.equal(match.find('ready').dataset.ready,'pallets');assert.equal(match.find('ready').textContent,'Order status: Ready.');assert.equal(match.find('orderStatus').dataset.orderStatus,'ready');
 const short=await run(page({lines:[entry()],products:[granola(3)],status:'short',short_confirmed:{by:'Arturo',at:'2026-12-17T21:10:00Z',note:null},ready_from_pallets:true,ready_source:'pallets_short',order_status:{code:'ready_short',en:'Ready short',es:'Listo, incompleto'}}));
 assert.equal(short.find('ready').textContent,'Order status: Ready short.');
 // On, and these pallets do not make it Ready: nothing is claimed.
 assert.equal((await run(page({lines:[entry()],products:[granola(3)],status:'short',ready_from_pallets:true,ready_source:null}))).find('ready'),undefined);
 // Spanish comes from FL too; the page has no status words of its own.
 assert.match(read('pallets.js'),/ui\.t\('Order status: '\+status\.en\+'\.','Estado del pedido: '\+\(status\.es\|\|status\.en\)\+'\.'\)/);assert.doesNotMatch(read('pallets.js'),/Listo, sale incompleto|Ready, going out short\.|Ready, short: (waiting|ship)/);
 // An order that is not Ready shows its status as well, without the Ready mark (an open order that is fully shipped reads Shipped).
 const done=await run(page({lines,products:[granola(4)],status:'matches',ready_from_pallets:true,ready_source:null,order_status:{code:'shipped',en:'Shipped',es:'Enviado'}}));
 assert.equal(done.find('ready'),undefined);assert.equal(done.find('orderStatus').textContent,'Order status: Shipped.');
});
test('B11: when the Ready mark could not be read the pallets are shown and the page says so in both languages',async()=>{
 const p=await run(page({lines:[entry()],products:[granola(3)],status:'short',ready_from_pallets:null,ready_source:null,ready_unavailable:true}));
 assert.equal(p.find('ready'),undefined);assert.equal(p.find('readyUnavailable').textContent,'FL could not read whether this order is Ready. The pallets below are saved. Refresh the page in a moment.');
 assert.match(p.text(),/Granola 25 LB \| 4 cases \| 3 cases \| short by 1 case/);
 assert.match(read('pallets.js'),/FL no pudo leer si este pedido está listo\. Las tarimas de abajo están guardadas\. Actualiza la página en un momento\./);
 assert.equal((await run(page({ready_unavailable:false}))).find('readyUnavailable'),undefined);
});
test('people who may not enter see everything and no form or button',async()=>{
 const p=await run(page({can_write:false,products:[granola(3)],lines:[entry()],status:'short'}),()=>{});
 assert.match(p.text(),/Arturo or Michael enter the pallets\. You can look\./);assert.match(p.text(),/Granola 25 LB · 3 cases/);
 for(const key of ['addForm','save','remove','confirmShort'])assert.equal(p.find(key),undefined,key);
 const closed=await run({...page({can_write:false,lines:[entry()]}),order:{...page().order,state:'closed'}},()=>{});
 assert.match(closed.text(),/closed or cancelled\. Pallets can only be looked at/);assert.equal(closed.find('addForm'),undefined);
});
test('an answer that comes back after the person changed is not drawn, and the new person gets their own page',async()=>{
 let done;const p=await run([page(),page({can_write:false})],()=>new Promise(r=>{done=r;}));p.fill({labelDate:'2026-12-15',quantity:'3'});const waiting=p.save();
 p.on['ledger-auth']();await tick();assert.equal(p.asked.length,2);assert.equal(p.find('addForm'),undefined);
 done(page({lines:[entry()],status:'short'}));await waiting;assert.equal(p.find('status').dataset.status,'none');assert.equal(p.good.length,0);
 p.on['ledger-signout']();assert.equal(p.content.children.length,0);
});
test('Refresh waits while an entry is being saved, so the saved entry shows',async()=>{
 let done;const p=await run(page(),()=>new Promise(r=>{done=r;}));p.fill({labelDate:'2026-12-15',quantity:'3'});const waiting=p.save();
 await p.nodes().find(n=>n.textContent==='Refresh').onclick();assert.equal(p.asked.length,1);
 done(page({lines:[entry()],status:'short'}));await waiting;assert.equal(p.find('status').dataset.status,'short');
});
test('switched off, or opened without an order, says so',async()=>{
 const off=await run({available:false,message:'Pallet entry is not switched on yet.',message_es:''},()=>{});assert.match(off.text(),/not switched on yet/);
 const lost=await run(page(),()=>{},'');assert.match(lost.text(),/Open this page from an order/);assert.equal(lost.asked.length,0);
});
test('nothing can be typed while a Save is on its way, and a refusal gives the form back',async()=>{
 let done,fail;const p=await run(page(),()=>new Promise((r,x)=>{done=r;fail=x;}));p.fill({labelDate:'2026-12-15',quantity:'3'});const waiting=p.save();await tick();
 assert.equal(p.find('quantity').disabled,true);assert.equal(p.find('save').disabled,true);
 fail(Object.assign(new Error('refused'),{status:422}));await waiting;
 assert.notEqual(p.find('quantity').disabled,true);assert.equal(p.find('quantity').value,'3');
});
test('a language switch while a Save is on its way keeps the form locked, so nothing typed is lost to the answer',async()=>{
 let done;const p=await run(page(),()=>new Promise(r=>{done=r;}));p.fill({labelDate:'2026-12-15',quantity:'3'});const waiting=p.save();await tick();
 p.on['ledger-language']();assert.equal(p.find('quantity').disabled,true);assert.equal(p.find('save').disabled,true);
 done({replayed:false,...page({lines:[entry()],products:[granola(3)],status:'short'})});await waiting;
 assert.notEqual(p.find('quantity').disabled,true);assert.equal(p.find('status').dataset.status,'short');
});
test('a comma in the count is refused on the page and never sent; the page loads the shared comma check',async()=>{
 const p=await run(page(),()=>{throw new Error('must not be sent');});p.fill({labelDate:'2026-12-15',quantity:'12,5'});await p.save();
 assert.equal(p.sent.length,0);assert.match(p.notes.at(-1),/no comma for thousands/);assert.equal(p.find('quantity').value,'12,5');
 assert.match(read('pallets.html'),/<script defer src="save-feedback\.js\?v=2"><\/script>/);
});
