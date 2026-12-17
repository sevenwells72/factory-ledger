const test=require('node:test');const assert=require('node:assert/strict');const fs=require('node:fs');const path=require('node:path');const vm=require('node:vm');
// Receive screen: several supplier lots, expected deliveries, find by paperwork number (cards B21, B36, B38).
const {plan,soon}=require('../dashboard/receive-extras.js');
const read=file=>fs.readFileSync(path.join(__dirname,'../dashboard',file),'utf8');
function el(tag,text,parent){const n={tag,textContent:text||'',children:[],dataset:{},hidden:false,value:'',append(c){c.parent=n;n.children.push(c);},replaceChildren(){n.children=[];},setAttribute(){},focus(){},remove(){n.parent.children.splice(n.parent.children.indexOf(n),1);}};if(parent)parent.append(n);return n;}
const walk=(node,out=[])=>{out.push(node);node.children.forEach(c=>walk(c,out));return out;};
const tick=()=>new Promise(r=>setImmediate(r));
function ui(request,lang='en'){const u={el,t:(en,es)=>lang==='es'?es:en,lang,setText:(n,v)=>{n.textContent=v;},formatNumber:v=>Number(v).toLocaleString('en-US'),request};
 const window={FLLedger:u,FLReceipts:{link:n=>'receipt.html?r='+n}};vm.runInNewContext(read('receive-extras.js'),{window,URLSearchParams,Number,String,Object,Intl,Date,Array});return u;}

test('one number stays the lot\'s own, several are listed, repeats and blanks fall away',()=>{
 assert.deepEqual(plan(['',' ']),{});assert.deepEqual(plan([' A1 ','a1','']),{supplier_lot_code:'A1'});
 assert.deepEqual(plan(['A1','B2','a1']),{supplier_lot_entries:[{supplier_lot_code:'A1'},{supplier_lot_code:'B2'}]});
 assert.deepEqual(plan(['','B2']),{supplier_lot_code:'B2'});
 // Two suppliers on one delivery: each number keeps its own supplier, also when the numbers are the same.
 assert.deepEqual(plan(['X',{code:'X',supplier_id:2}]),{supplier_lot_entries:[{supplier_lot_code:'X'},{supplier_lot_code:'X',supplier_id:2}]});
 assert.deepEqual(plan(['',{code:'Y',supplier_id:2}]),{supplier_lot_entries:[{supplier_lot_code:'Y',supplier_id:2}]});
});

test('rows can be added, removed and hidden; the body carries what is left',()=>{
 const u=ui(async()=>({})),fields=el('div'),first={value:'A1'};let changed=0;
 const rows=u.supplierLotRows({fields,first,invalidate:()=>changed++}),box=fields.children[0];
 const add=walk(box).find(n=>n.textContent==='Add another supplier lot');add.onclick();add.onclick();
 const inputs=()=>walk(box).filter(n=>n.tag==='input');inputs()[0].value='B2';inputs()[1].value='C3';assert.equal(rows.count(),2);
 const body={supplier_lot_code:'A1',cases:2};rows.apply(body);
 assert.equal(JSON.stringify(body),JSON.stringify({cases:2,supplier_lot_entries:[{supplier_lot_code:'A1'},{supplier_lot_code:'B2'},{supplier_lot_code:'C3'}]}));
 walk(box).find(n=>n.textContent==='Remove').onclick();assert.equal(inputs().length,1);assert.equal(inputs()[0].value,'C3');assert.equal(changed,3);
 rows.show(false);assert.equal(box.hidden,true);const none={no_supplier_lot:true};rows.apply(none);assert.deepEqual(none,{no_supplier_lot:true},'No lot on label: typed rows are not sent');
 rows.show(true);rows.set(['D4']);assert.equal(rows.count(),2);
 for(let i=0;i<30;i++)add.onclick();assert.equal(inputs().length,32,'a long delivery is never stopped');assert.notEqual(add.hidden,true);
});

const er=(over)=>({id:1,status:'open',remaining:500,expected_date:'2026-12-18',product_name:'Oats',supplier_name:'Mill',reference_number:'88',is_overdue:false,...over});
test('expected: late first, then seven days, then no date; later ones only counted',()=>{
 const {list,later}=soon([er({id:1,expected_date:null}),er({id:2,expected_date:'2026-12-23'}),er({id:3,expected_date:'2026-12-24'}),er({id:4,expected_date:'2026-12-01'}),er({id:5,remaining:0}),er({id:6,status:'closed'})],'2026-12-16');
 assert.deepEqual(list.map(r=>r.id),[4,2,1]);assert.equal(later,1);assert.equal(soon([],'2026-12-31').list.length,0);assert.deepEqual(soon([er({expected_date:'2027-01-07'})],'2026-12-31').list.length,1);
});

test('the Receive screen lists expected deliveries and finds a past one',async()=>{
 const asked=[];const u=ui(async(p)=>{asked.push(p);return p.startsWith('/expected')?{as_of:'2026-12-16',expected_receipts:[er({expected_date:'2026-12-10',is_overdue:true}),er({id:2,expected_date:'2027-02-01'})]}:
  {deliveries:[{receipt_number:'RCV-261201-001',received_on:'2026-12-01',product_name:'Coconut',quantity_lb:2500,supplier_name:'Isle',bol_reference:'77-1',po_number:'88',lot_code:'26-12-01-ISLE-001',supplier_lots:['A1','B2']}],more:false};});
 const host=el('div'),box=u.deliveries(host);await tick();await tick();const text=()=>walk(box).map(n=>n.textContent).join(' | ');
 assert.equal(asked[0],'/expected-receipts?status=open');assert.match(text(),/was expected Dec 10 · Oats · 500 lb · Mill · PO 88/);assert.match(text(),/1 more is expected later/);
 const input=walk(box).find(n=>n.dataset.findDelivery!==undefined),go=walk(box).find(n=>n.textContent==='Find');
 input.value='7-';await go.onclick();assert.match(text(),/at least 3/);assert.equal(asked.length,1);
 input.value='77-1';await go.onclick();assert.equal(asked[1],'/receive/by-paperwork?number=77-1');
 assert.match(text(),/Dec 1 · Coconut · 2,500 lb/);assert.match(text(),/Isle · BOL 77-1 · PO 88 · CNS lot 26-12-01-ISLE-001 · supplier lots A1, B2/);
 assert.equal(walk(box).find(n=>n.tag==='a').href,'receipt.html?r=RCV-261201-001');
});

test('a failed load or search says so, in Spanish too',async()=>{
 const u=ui(async()=>{throw Error('offline');},'es'),box=u.deliveries(el('div'));await tick();await tick();
 walk(box).find(n=>n.dataset.findDelivery!==undefined).value='7712';await walk(box).find(n=>n.textContent==='Buscar').onclick();
 const t=walk(box).map(n=>n.textContent).join(' | ');assert.match(t,/No se pudieron cargar las entregas esperadas/);assert.match(t,/No se pudo buscar/);
});

test('the entry page loads it before entry.js, and every screen names all the numbers',()=>{
 const html=read('entry.html');assert.ok(html.indexOf('receive-extras.js?v=')>0&&html.indexOf('receive-extras.js?v=')<html.indexOf('entry.js?v='));
 assert.doesNotMatch(read('receive-extras.js'),/innerHTML/);
 assert.match(read('entry.js'),/supplierLots\?\.apply\(body\)/);assert.match(read('receipt.js'),/more_supplier_lots:\[\.\.\.codes\.slice\(1\),\.\.\.others\]/);
 assert.match(read('make-formula.js'),/'supplier lots '\+s\.codes\.join\(', '\)\+' \(pooled\)'/);assert.match(read('ledger-ui.js'),/supplier_lots:\['Supplier lots/);
 const window={};vm.runInNewContext(read('trace-report.js'),{window,globalThis:window,module:undefined,URLSearchParams});
});

test('Receive again with a corrected list asks FL for a new CNS lot; the same list keeps the old one',()=>{
 const start=(codes)=>{const u=ui(async()=>({})),first={value:codes[0]},rows=u.supplierLotRows({fields:el('div'),first,invalidate(){}});rows.set(codes.slice(1));rows.carried('OLD-1');return {rows,first};};
 const sent=({rows},lot='OLD-1')=>{const body={lot_code:lot};rows.apply(body);return body.lot_code;};
 assert.equal(sent(start(['A','B'])),'OLD-1');let s=start(['A','B']);s.first.value='C';assert.equal(sent(s),undefined);assert.equal(sent(s,'TYPED-2'),'TYPED-2');
 s=start(['A']);s.first.value='C';assert.equal(sent(s),'OLD-1','one number behaves as before');s=start(['A']);s.rows.set(['B']);assert.equal(sent(s),undefined);
});
test('Assistant cards name every supplier lot',()=>{
 const display=require('../dashboard/assistant-display.js'),lots='A-100, B-200';
 assert.deepEqual(display.receiptEvidence({response:{supplier_lots:lots,supplier_lot_code:null}},'en')[0],['Supplier lots',lots]);
 assert.deepEqual(display.receiptEvidence({response:{supplier_lot_code:'S'}},'en')[0],['Supplier lot','S']);
 assert.ok(JSON.stringify(display.draftFields({draft:{supplier_lots:lots}},{language:'es'})).includes('Lotes del proveedor'));
});
