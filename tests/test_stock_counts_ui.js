const test=require('node:test');const assert=require('node:assert/strict');const fs=require('node:fs');const path=require('node:path');const vm=require('node:vm');
// Counts (migration 116): the Count entry form, the "it matches" card and the count-differences page.
const read=file=>fs.readFileSync(path.join(__dirname,'../dashboard',file),'utf8');
function el(tag,text,parent){const n={tag,textContent:String(text??''),children:[],dataset:{},hidden:false,value:'',append(c){n.children.push(c);},replaceChildren(){n.children=[];},setAttribute(){}};if(parent)parent.children.push(n);return n;}
function walk(node,out=[]){out.push(node);node.children.forEach(c=>walk(c,out));return out;}
const tick=async()=>{for(let i=0;i<4;i++)await new Promise(r=>setImmediate(r));};

async function run(answers){
 const content=el('div'),notice=el('div'),asked=[],notes=[];
 const ui={bind(){},el,t:en=>en,lang:'en',formatNumber:String,ready:Promise.resolve(true),failure(e){notes.push(e.message);},
  request:async(p,body)=>{asked.push(body===undefined?p:[p,JSON.parse(JSON.stringify(body))]);const a=answers[p];if(a instanceof Error)throw a;return typeof a==='function'?a(body):a||{};}};
 vm.runInNewContext(read('counts.js'),{FLLedger:ui,FLReceipts:{link:n=>'receipt.html?r='+n},document:{getElementById:id=>id==='content'?content:notice},window:{addEventListener(){}},Map,Date,Promise,Number,String});
 await tick();return {content,asked,notes,nodes:()=>walk(content),text:()=>walk(content).map(n=>n.textContent).join(' | ')};}
const count=(over={})=>({id:4,item:'Rolled Oats',lot_code:'L-1',counted_at:'2026-12-15T13:00:00Z',counted_by:'Arturo',expected_lb:500,counted_lb:460,difference_lb:-40,reason:'One bag was torn',receipt_number:'ADJ-1',transaction_id:9,status:'not_reviewed',in_a_row:1,flagged:false,reviewed_by:null,review_note:null,reviewed_at:null,...over});

test('the page is in the menu, never writes HTML, and loads what it needs',()=>{
 assert.match(read('counts.html'),/receipt-shell\.js\?v=\d+"><\/script><script defer src="counts\.js\?v=\d+"/);
 assert.doesNotMatch(read('counts.js'),/innerHTML/);assert.match(read('index.html'),/href="counts\.html"/);
});
test('the introduction distinguishes posted corrections from pending staging counts in both languages',()=>{
 const intro=read('counts.html').match(/<p class="muted" data-en="([^"]+)" data-es="([^"]+)">([^<]+)<\/p>/);
 assert.ok(intro);
 const [,en,es,initial]=intro;
 assert.equal(initial,en);
 assert.match(en,/Posted corrections .*changed stock/);
 assert.match(en,/Pending staging counts leave stock unchanged/);
 assert.match(en,/whole lot in storage and staging.*save the total/);
 assert.match(es,/Las correcciones aplicadas .*cambiaron el inventario/);
 assert.match(es,/Los conteos de preparación pendientes no cambian el inventario/);
 assert.match(es,/todo el lote en el almacén y en el área de preparación.*guarda el total/);
});
test('a difference shows expected, counted, who, when and why; flagged ones come first; marking reviewed sends the note',async()=>{
 const page=await run({'/stock-counts?show=open':{available:true,counts:[count(),count({id:5,item:'Cashews',in_a_row:3,flagged:true})]}});
 const text=page.text();assert.match(text,/Rolled Oats · -40 lb/);assert.match(text,/FL expected 500 lb · counted 460 lb · lot L-1/);assert.match(text,/counted by Arturo/);assert.match(text,/Reason: One bag was torn/);
 assert.match(text,/Off 3 counts in a row/);assert.ok(text.indexOf('Cashews')<text.indexOf('Rolled Oats'));
 const card=page.nodes().find(n=>n.dataset.countId===4),note=walk(card).find(n=>n.dataset.reviewNote!==undefined);note.value=' Bag found ';note.oninput();
 await walk(card).find(n=>n.dataset.review!==undefined).onclick();assert.deepEqual(page.asked.filter(Array.isArray),[['/stock-counts/4/review',{note:'Bag found'}]]);assert.equal(page.asked.at(-1),'/stock-counts?show=open');
});
test('the batches since the count before open on a tap and name the ones entered too late',async()=>{
 const page=await run({'/stock-counts?show=open':{available:true,counts:[count()]},'/stock-counts/4/batches':{since:'2026-12-08T13:00:00Z',more:false,batches:[{transaction_id:1,receipt_number:'MK-1',when:'2026-12-14T13:00:00Z',product:'Granola',lot_code:'DEC 14 2026',used_lb:200,entered_after_count:true}]}});
 await page.nodes().find(n=>n.dataset.batches!==undefined).onclick();const text=page.text();
 assert.match(text,/since the count before/);assert.match(text,/MK-1/);assert.match(text,/Granola · DEC 14 2026 · 200 lb/);assert.match(text,/entered in FL after the count/);assert.match(text,/Count this item again/);
 await page.nodes().find(n=>n.dataset.batches!==undefined).onclick();assert.doesNotMatch(page.text(),/MK-1/);
 // Refresh forgets the opened answer, so a batch typed in meanwhile shows.
 await page.nodes().find(n=>n.dataset.batches!==undefined).onclick();assert.match(page.text(),/MK-1/);
 page.nodes().find(n=>n.textContent==='Refresh').onclick();await tick();assert.doesNotMatch(page.text(),/MK-1/);
});
test('matched, voided and reviewed counts have nothing to mark; switched off says so',async()=>{
 const page=await run({'/stock-counts?show=open':{available:true,counts:[count({id:1,status:'matched',transaction_id:null,difference_lb:0}),count({id:2,status:'voided'}),count({id:3,status:'reviewed',reviewed_by:'Michael',reviewed_at:'2026-12-16T13:00:00Z'})]}});
 assert.equal(page.nodes().filter(n=>n.dataset.review!==undefined).length,0);assert.match(page.text(),/Reviewed by Michael/);
 const off=await run({'/stock-counts?show=open':{available:false,counts:[],message:'Counts are not switched on yet.',message_es:''}});assert.match(off.text(),/not switched on yet/);
});
test('the entry form sends the counted amount alone, and a matching count is offered to be kept',()=>{
 const entry=read('entry.js'),ticket=read('ledger-ticket.js');
 assert.match(entry,/if\(action==='count'\)\{path='\/adjust\/prepare';body\.lot_id=choices\.lot\.id\(\);\}/);
 assert.match(entry,/v!=='count'\|\|countsOn!==false/);assert.match(ticket,/codeOf\(error\)==='COUNT_MATCHES'/);assert.match(ticket,/ui\.request\('\/stock-counts',\{lot_id:payload\.lot_id,counted_lb:payload\.counted_lb,movements:detail\.movements/);
});

test('an unresolved staging observation directs staff to Count without a dismiss button',async()=>{
 const staging={item:'Rolled Oats',lot_code:'L-1',count_id:5,recorded_at:'2026-12-22T12:00:00Z',counted_by:'Arturo',
  book_lb:5,staged_lb:20,observed_lb:0,delta_lb:-20,reason:'Empty shelf',resolved_by_count:null};
 const render=review=>run({'/stock-counts?show=open':{available:true,counts:[],staging_reviews:[review]}});
 const page=await render(staging);
 assert.match(page.text(),/Staged 20 lb · found 0 lb · Empty shelf/);
 assert.match(page.text(),/Whole lot in FL at the time 5 lb · change not posted -20 lb/);
 assert.doesNotMatch(page.text(),/Nothing to review|Mark as reviewed/);
 assert.equal(page.nodes().find(n=>n.tag==='a').href,'entry.html?action=count');
 const done=await render({...staging,resolved_by_count:10});
 assert.match(done.text(),/Resolved by whole-lot count #10/);
 assert.doesNotMatch(done.text(),/Pending/);
});
