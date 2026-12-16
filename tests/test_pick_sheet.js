const test=require('node:test');const assert=require('node:assert/strict');const fs=require('node:fs');const path=require('node:path');const vm=require('node:vm');
// The printed pick sheet (card B53).
const read=file=>fs.readFileSync(path.join(__dirname,'../dashboard',file),'utf8');
const window={};vm.runInNewContext(read('pick-sheet.js'),{window,Intl,Date,Number,Math});const sheet=window.FLPickSheet;
const line=(over={})=>({line_id:1,product:'Classic 25 LB',quantity_lb:1000,case_size_lb:25,case_price:61.5,amount:2460,line_status:'confirmed',is_service:false,readiness:{ordered_lb:1000,shipped_effective_lb:0,remaining_lb:1000},...over});
const order=(over={})=>({order_id:412,order_number:'SO-261218-001',customer:'Sunny <b>Foods</b>',requested_ship_date:'2026-12-18',notes:'price $5 each',state:'open',lines:[line()],...over});
function doc(){const make=tag=>({tag,textContent:'',className:'',children:[],append(...c){this.children.push(...c);},replaceChildren(){this.children=[];},addEventListener(type,fn){this['on'+type]=fn;}});
 const d={createElement:make,head:make('head'),body:make('body'),documentElement:{},defaultView:{printed:0,print(){this.printed++;}}};return d;}
const walk=(n,out=[])=>{out.push(n);n.children.forEach(c=>walk(c,out));return out;};
const text=d=>walk(d.body).map(n=>n.textContent).join('|');

test('the sheet has the order name, products, cases and pounds, and blank pallet numbers',()=>{
 const d=doc();sheet.build(d,order());const t=text(d);
 assert.match(t,/Sunny <b>Foods<\/b>, Dec 18, order 412/);assert.match(t,/SO-261218-001/);assert.match(t,/Classic 25 LB\|40\|1,000/);
 assert.match(t,/Pallet \/ Tarima/);assert.equal(walk(d.body).filter(n=>n.className==='blank').length,2);
 walk(d.body).find(n=>n.tag==='button').onclick();assert.equal(d.defaultView.printed,1);
});
test('a long order becomes several pages, each with the name, the number and the pallet line',()=>{
 const d=doc();sheet.build(d,order({lines:Array.from({length:25},(_,i)=>line({product:'P'+i}))}));
 const pages=walk(d.body).filter(n=>n.className==='page');assert.equal(pages.length,3);
 pages.forEach((p,i)=>{const t=walk(p).map(n=>n.textContent).join('|');assert.match(t,/order 412/);assert.match(t,/SO-261218-001/);assert.match(t,/Pallet/);assert.match(t,new RegExp('page / página '+(i+1)+' of / de 3'));});
 assert.equal(walk(d.body).filter(n=>/^P\d+$/.test(n.textContent)).length,25);assert.match(read('pick-sheet.js'),/\.page\+\.page\{break-before:page\}/);
});
test('longer names mean fewer lines on a page, and one line always fits somewhere',()=>{
 const pages=(n,length,title='A, Dec 18, order 1')=>sheet.paginate(Array.from({length:n},()=>({product:'W'.repeat(length)})),title);const sizes=(...a)=>Array.from(pages(...a),p=>p.length);
 assert.deepEqual(sizes(7,60),[7]);assert.deepEqual(sizes(7,90),[5,2]);assert.deepEqual(sizes(2,900),[1,1]);assert.deepEqual(sizes(0,1),[0]);assert.ok(sizes(9,60,'C'.repeat(130))[0]<7);
});
test('no price, amount or note is ever on it',()=>{const d=doc();sheet.build(d,order());assert.doesNotMatch(text(d),/61\.5|2,?460|\$|price/i);assert.doesNotMatch(read('pick-sheet.js'),/innerHTML|case_price|\.amount|unit_price|\.notes/);});
test('only what is left to ship: shipped, cancelled and service lines stay off',()=>{
 const rows=sheet.rows(order({lines:[line({readiness:{ordered_lb:1000,shipped_effective_lb:400,remaining_lb:600}}),line({product:'Done',readiness:{ordered_lb:50,shipped_effective_lb:50,remaining_lb:0}}),line({product:'Gone',line_status:'cancelled'}),line({product:'Freight',is_service:true})]}));
 assert.deepEqual(rows.map(r=>[r.product,r.cases,r.pounds]),[['Classic 25 LB','24',600]]);
 const d=doc();sheet.build(d,order({lines:[line({readiness:{ordered_lb:1000,shipped_effective_lb:400,remaining_lb:600}})]}));assert.match(text(d),/Part of this order already shipped/);
 const whole=doc();sheet.build(whole,order());assert.doesNotMatch(text(whole),/already shipped/);
});
test('cases: whole, loose pounds, and products without a case size',()=>{
 assert.equal(sheet.cases(1000,25),'40');assert.equal(sheet.cases(1010,25),'40 + 10 lb');assert.equal(sheet.cases(10,25),'10 lb');assert.equal(sheet.cases(700,NaN),'');
 assert.equal(sheet.cases(10.5,3.5),'3');assert.equal(sheet.cases(0.3,0.1),'3');assert.equal(sheet.cases(25.0123,25),'1 + 0.0123 lb');
 assert.deepEqual(sheet.rows(order({lines:[line({readiness:{ordered_lb:25,shipped_effective_lb:24.99,remaining_lb:0.01}}),line({readiness:{ordered_lb:25,shipped_effective_lb:25,remaining_lb:0.00005}})]})).map(r=>r.pounds),[0.01]);assert.equal(sheet.orderName(order({requested_ship_date:null})),'Sunny <b>Foods</b>, no date wanted, order 412');
});
test('the button is on open orders with something left, and the order is read again before printing',async()=>{
 const js=read('dashboard.js');assert.match(js,/data\.state === 'open' && data\.fulfillment !== 'shipped'\) html \+= '<button type="button" data-fl-write-ui class="btn-secondary so-pick-sheet-btn"/);
 const src=js.slice(js.indexOf('async function openPickSheet'),js.indexOf('function bindOrderDetailActions'));
 const run=async(fresh,open=true)=>{const said=[],calls=[];let closed=false,built=null;const win={document:{},focus(){},close(){closed=true;}};
  const ctx=vm.createContext({window:{open:()=>open?win:null},encodeURIComponent,SALES_API_BASE:'',setOrderDetailMessage:(c,m)=>{if(m)said.push(m);},fetchSalesAPI:async p=>{calls.push(p);if(fresh instanceof Error)throw fresh;return fresh;},FLPickSheet:{rows:sheet.rows,build:(d,o)=>{built=o;}},Object,Error});
  vm.runInContext(src,ctx);const button={};await ctx.openPickSheet({order_id:412},button,{});return {said,calls,closed,built,button};};
 let r=await run(order());assert.deepEqual(r.calls,['/sales/orders/412']);assert.ok(r.built);assert.equal(r.button.disabled,false);assert.deepEqual(r.said,[]);
 r=await run(order({state:'closed'}));assert.ok(r.closed);assert.match(r.said[0],/Nothing is left/);
 r=await run(Error('offline'));assert.ok(r.closed);assert.match(r.said[0],/try again/);
 r=await run(order(),false);assert.match(r.said[0],/blocked/);assert.deepEqual(r.calls,[]);
});
test('the dashboard loads pick-sheet.js before dashboard.js',()=>{const h=read('index.html');assert.ok(h.indexOf('pick-sheet.js?v=')>0&&h.indexOf('pick-sheet.js?v=')<h.indexOf('src="dashboard.js?v='));});
