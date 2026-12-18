const test=require('node:test');const assert=require('node:assert/strict');const fs=require('node:fs');const path=require('node:path');const vm=require('node:vm');
// Enough or short beside each open order (so-list.js) and the To make page (cards B51, B52).
const read=file=>fs.readFileSync(path.join(__dirname,'../dashboard',file),'utf8');
function el(tag,text,parent){const n={tag,textContent:text||'',children:[],dataset:{},hidden:false,className:'',append(c){n.children.push(c);},replaceChildren(){n.children=[];}};if(parent)parent.children.push(n);return n;}
const walk=(node,out=[])=>{out.push(node);node.children.forEach(c=>walk(c,out));return out;};
const tick=()=>new Promise(r=>setImmediate(r));

async function page(answers,lang='en'){
 const content=el('div'),notice=el('div'),calls=[],notes=[],events={};let n=0;
 const ui={bind(){},el,t:(en,es)=>lang==='es'?es:en,lang,formatNumber:v=>Number(v).toLocaleString('en-US'),ready:Promise.resolve(true),failure(e){notes.push(e.message);},
  request:async(p,body,options)=>{calls.push([p,options&&options.background]);const a=answers[Math.min(n++,answers.length-1)];if(a instanceof Error)throw a;return a;}};
 const window={addEventListener(){},setInterval:fn=>{events.timer=fn;return 1;}};
 vm.runInNewContext(read('to-make.js'),{FLLedger:ui,window,document:{hidden:false,getElementById:id=>id==='content'?content:notice,addEventListener(){}},Date,Number,String,Math,Promise});
 await tick();await tick();return {content,calls,notes,events,text:()=>walk(content).map(x=>x.textContent).join(' | '),find:f=>walk(content).filter(f)};}
const item=(over={})=>({product_id:1,product:'Classic 25 LB',short_lb:16275,short_cases:651,owed_lb:25000,on_hand_lb:8725,held_lb:0,planned_lb:0,first_date:'2026-12-18',
 how:'make',ingredients:'enough',batches:51,source:{product_id:9,product:'Batch',free_lb:120},missing:[],next_delivery:null,
 orders:[{order_id:4,order_number:'SO-1',customer:'Sunny Foods',requested_ship_date:'2026-12-18',remaining_lb:5000,short_lb:1275}],...over});
const answer=(...items)=>({items,as_of:'2026-12-16T15:00:00Z'});

test('a product shows how much is short, by when, the batches, and that ingredients are enough',async()=>{
 const p=await page([answer(item())]);const t=p.text();
 assert.match(t,/Classic 25 LB · short 16,275 lb \(651 cases\)/);assert.match(t,/Wanted first on Dec 18 · 25,000 lb still to ship · 8,725 lb in stock/);
 assert.match(t,/51 batches to make, after using 120 lb already made/);assert.match(t,/Ingredients: enough/);
 assert.match(t,/1 order is short/);assert.match(t,/Sunny Foods · Dec 18 · SO-1 · short 1,275 lb of 5,000 lb/);
 assert.deepEqual(p.calls,[['/production/to-make',false]]);
});

test('a short ingredient names the amount and the next delivery; bought items and held stock say so',async()=>{
 const p=await page([answer(item({ingredients:'short',held_lb:60,missing:[
   {product_id:7,product:'Oats',needed_lb:900,short_lb:300,next_delivery:{expected_date:'2026-12-20',expected_lb:2000,supplier:'Mill',reference_number:'88'}},
   {product_id:8,product:'Honey',needed_lb:40,short_lb:4.5,next_delivery:null},
   {product_id:6,product:'Salt',needed_lb:40,short_lb:40,next_delivery:{expected_date:null,expected_lb:50,supplier:null,reference_number:null}}]}),
  item({product_id:2,product:'Sprinkles',how:'buy',ingredients:'buy',batches:null,source:null,first_date:null,short_cases:null}))]);
 const t=p.text();
 assert.match(t,/Ingredients: short/);assert.match(t,/Oats: short 300 lb of 900 lb · next delivery Dec 20, 2,000 lb · Mill · PO 88/);
 assert.match(t,/Honey: short 4\.5 lb of 40 lb · no delivery expected yet/);assert.match(t,/Salt.* 50 lb ordered, no date given/);
 assert.match(t,/60 lb more on hold, not counted/);assert.match(t,/Bought, not made here: no delivery expected yet/);assert.match(t,/No date wanted/);
});

test('unknown recipe, nothing to make, and Spanish',async()=>{
 assert.match((await page([answer(item({ingredients:'unknown',batches:null}))])).text(),/cannot check every ingredient/);
 assert.match((await page([answer()])).text(),/Nothing to make/);
 const es=(await page([answer(item({ingredients:'short',missing:[{product_id:7,product:'Oats',needed_lb:9,short_lb:3,next_delivery:null}]}))],'es')).text();
 assert.match(es,/faltan 16,275 lb \(651 cajas\)/);assert.match(es,/Oats: faltan 3 lb de 9 lb · aún no se espera entrega/);
});

test('it reloads by itself in the background, and a failed reload keeps the list',async()=>{
 const p=await page([answer(item()),Error('offline'),answer(item({short_lb:100,short_cases:4}))]);
 p.events.timer();await tick();await tick();
 assert.deepEqual(p.calls[1],['/production/to-make',true]);assert.match(p.text(),/16,275/);assert.deepEqual(p.notes,[]);
 p.events.timer();await tick();await tick();assert.match(p.text(),/short 100 lb \(4 cases\)/);
});

test('a first load that fails says so',async()=>{const p=await page([Error('offline')]);assert.deepEqual(p.notes,['offline']);});

test('the page is in the menu, loads its script and never writes HTML',()=>{
 assert.match(read('index.html'),/href="to-make\.html"/);assert.match(read('to-make.html'),/<script defer src="to-make\.js\?v=\d+"/);assert.doesNotMatch(read('to-make.js'),/innerHTML/);
});

function list(){
 const window={addEventListener(){}};const ctx=vm.createContext({window,document:{addEventListener(){}},Intl,Date,FLDesign:{date:String},PalletCalculations:{calculateOrderPallets:()=>({calculatedPallets:null}),calculateLinePallets:()=>({calculatedPallets:null})}});
 vm.runInContext(read('so-list.js'),ctx);return window.SOList;}
const order=(over={})=>({order_id:4,order_number:'SO-1',customer:'Sunny',state:'open',fulfillment:'unshipped',requested_ship_date:'2026-12-18',remaining_effective_lb:500,shortage_lb:0,ordered_lb:500,health:{},pallet_lines:[],...over});

test('the order list says enough or short beside every open order with something left to ship',()=>{
 const {row,stockText}=list();
 assert.equal(stockText(order()),'Enough stock');assert.equal(stockText(order({shortage_lb:300})),'Short 300 lb');assert.equal(stockText(order({shortage_lb:0.4})),'Short 1 lb');
 assert.equal(stockText(order({remaining_effective_lb:0})),'');
 const html=row(order({shortage_lb:300,pallet_lines:[{product:'Bar <b>',shortage_lb:300,remaining_lb:400},{product:'Bag',shortage_lb:0,remaining_lb:100}]}));
 assert.match(html,/so-stock-short/);assert.match(html,/Bar &lt;b&gt;: short 300 lb of 400 lb still to ship/);assert.doesNotMatch(html,/Bag: short/);assert.match(html,/to-make\.html/);
 assert.doesNotMatch(row(order({state:'closed'})),/so-stock/);
});

test('the order list reloads by itself only when nobody is using it',()=>{
 const js=read('dashboard.js'),from=js.indexOf('function ordersListInUse'),src=js.slice(from,js.indexOf('async function refreshOrders('));
 const run=over=>{let n=0;const view={offsetParent:{},contains:()=>false,querySelector:()=>null,...over.view};
  const ctx=vm.createContext({state:{ordersLoaded:true,orderReadyWrites:new Set(),...over.state},document:{hidden:false,getElementById:()=>view,...over.document},BACKGROUND_READ:{headers:{'X-FL-Background':'1'}},refreshOrders:o=>{n++;assert.equal(o.quiet,true);assert.equal(o.headers['X-FL-Background'],'1');}});
  vm.runInContext(src+'\nrefreshOrdersQuietly()',ctx);return n;};
 assert.equal(run({}),1);assert.equal(run({document:{hidden:true}}),0);assert.equal(run({view:{offsetParent:null}}),0);assert.equal(run({view:{contains:()=>true}}),0);
 assert.equal(run({view:{querySelector:()=>({})}}),0);assert.equal(run({state:{ordersLoaded:false}}),0);assert.equal(run({state:{loads:{'orders-error':{pending:{}}}}}),0,'a load already running is never replaced');assert.equal(run({state:{orderReadyWrites:new Set(['4'])}}),0);
});

test('a reload nobody asked for is dropped when the list came into use, or a tick was saved, while it loaded',async()=>{
 const js=read('dashboard.js'),src=js.slice(js.indexOf('async function refreshOrders('),js.indexOf('function updateOrdersTabs'));
 const run=async(quiet,during)=>{let drawn=0,busy=false;const state={ordersLoaded:true,ordersTab:'open',ordersScope:'open:',orderReadyWrites:new Set(),ordersData:['old']};
  const node={setAttribute(){},removeAttribute(){},value:''};
  const ctx=vm.createContext({state,URLSearchParams,String,Boolean,Promise,document:{getElementById:()=>node},hideError(){},SOList:{closeExplanation(){}},ordersListInUse:()=>busy,
   fetchSalesAPI:async()=>{during({state,use:()=>{busy=true;}});return {orders:[{order_id:1}]};},updateOrdersTabs(){},updateShipByCalendarIndicators(){},renderOrdersList(){drawn++;},renderAttentionStrip(){},markRefreshed(){},beginLoad:()=>()=>true,finishLoad(){},setRefreshFailed(){},showError(){},showLoadError(){}});
  vm.runInContext(src,ctx);await ctx.refreshOrders({quiet});return drawn;};
 assert.equal(await run(true,()=>{}),1);assert.equal(await run(true,c=>c.use()),0);assert.equal(await run(true,c=>{c.state.orderReadyWriteCount=1;}),0);
 assert.equal(await run(false,c=>c.use()),1,'a reload the person asked for is always drawn');
 assert.equal((js.match(/orderReadyWriteCount = \(state\.orderReadyWriteCount \|\| 0\) \+ 1/g)||[]).length,3);
});

test('what is left of a batch above is named, and a Yoshon shortage says so',async()=>{
 const p=await page([answer(item({batches:0,leftover_lb:40,source:{free_lb:0},ingredients:'enough'}),item({product_id:2,ingredients:'short',leftover_lb:0,missing:[{product_id:7,product:'Oats',yoshon_only:true,needed_lb:9,short_lb:3,next_delivery:{expected_date:'2026-12-20',expected_lb:2000,supplier:'Mill',reference_number:'88',oats_kind:'yoshon'}}]}))]);
 assert.match(p.text(),/Uses 40 lb left over from the batches above/);assert.doesNotMatch(p.text(),/Enough already made/);assert.match(p.text(),/Oats \(Yoshon\): short 3 lb of 9 lb · next delivery Dec 20, 2,000 lb · Mill · PO 88 · Yoshon/);
});
