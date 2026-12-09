// Owner staging test, second round (2026-12-09), gap 2: the ON HOLD marker on the dashboard lists.
// Daily Entries and the lot panel run from dashboard.js itself; Ledger History runs whole; search is checked in shell.js.
const test=require('node:test');
const assert=require('node:assert/strict'),fs=require('node:fs'),vm=require('node:vm');
const dashboard=fs.readFileSync('dashboard/dashboard.js','utf8');
const esc=value=>String(value??'').replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
function slice(from,to){const start=dashboard.indexOf(from),end=dashboard.indexOf(to,start);assert.ok(start>=0&&end>start,from);return dashboard.slice(start,end);}
function run(source,name){
  const context={escHtml:esc,escAttr:esc,fmt:value=>Number(value).toLocaleString('en-US'),operationalLabel:value=>String(value),receiptIdentity:t=>esc(t.receipt_number||''),lateLagText:()=>'',createdAtMeta:()=>'',
    fmtQtyCases:value=>Number(value).toLocaleString('en-US')+' lb',FLDesign:{date:value=>String(value),dateSortKey:()=>'',traceURL:()=>'trace.html'}};
  vm.runInNewContext(source+'\nthis.fn='+name+';',context);return context.fn;
}
const entry=lines=>({date:'2026-12-08',entries:[{transaction_id:1,receipt_number:'MK-261208-004',type:'make',created_date:'2026-12-08',created_time:'1:40 PM',lines}]});

test('Daily Entries marks the line whose lot is on hold, and only that line',()=>{
  const render=run(slice('function renderDailyEntries(','// ── Lot Detail Panel ──'),'renderDailyEntries'),box={};
  render(entry([{product_name:'Oats',sku:'OATS',lot_code:'OATS-<1>',lot_id:5,quantity_lb:-200},{product_name:'Sunshine Granola',sku:'SUN',lot_code:'B261208-<004>',lot_id:9,quantity_lb:340,on_hold:true}]),box);
  assert.equal(box.innerHTML.split('data-on-hold').length-1,1);
  assert.match(box.innerHTML,/<td>Sunshine Granola <span class="badge stock-critical" data-on-hold>ON HOLD — lot B261208-&lt;004&gt;<\/span><\/td>/);
  assert.match(box.innerHTML,/<td>Oats<\/td>/);
  render(entry([{product_name:'Sunshine Granola',sku:'SUN',lot_code:'B261208-004',lot_id:9,quantity_lb:340}]),box);
  assert.equal(box.innerHTML.includes('ON HOLD'),false,'a released or never-held lot shows no marker');
});

test('the lot panel shows ON HOLD as the lot status only while the lot is held',()=>{
  const render=run(slice('function renderLotPanel(','function closeLotPanel('),'renderLotPanel'),body={};
  const lot={lot_code:'B261208-004',product_name:'Sunshine Granola',entry_source:'make',original_quantity_lbs:340,on_hand_lbs:340,timeline:[]};
  render({...lot,on_hold:true},body);
  assert.match(body.innerHTML,/<dt>Status<\/dt><dd><span class="badge stock-critical" data-on-hold>ON HOLD — cannot ship until Michael releases it<\/span><\/dd>/);
  render(lot,body);assert.equal(body.innerHTML.includes('ON HOLD'),false);assert.equal(body.innerHTML.includes('<dt>Status</dt>'),false);
});

test('dashboard search labels a held lot ON HOLD',()=>{
  const source=fs.readFileSync('dashboard/shell.js','utf8');
  const label=source.match(/\(data\.lots\|\|\[\]\)\.map\(l=>\(\{type:'lot',id:l\.product_id,name:l\.lot_code,label:([^}]+)\}\)\)/);
  assert.ok(label,'the lot result label is built in one place');
  const build=vm.runInNewContext('(l=>'+label[1]+')');
  assert.equal(build({lot_code:'B261208-004',product_name:'Sunshine Granola',on_hold:true}),'Lot: B261208-004 — Sunshine Granola — ON HOLD');
  assert.equal(build({lot_code:'B261207-001',product_name:'Sunshine Granola'}),'Lot: B261207-001 — Sunshine Granola');
});

test('Ledger History marks a held lot on its line',async()=>{
  const nodes=[];
  const make=tag=>{const node={tag,children:[],dataset:{},textContent:'',className:'',append(...kids){node.children.push(...kids);},replaceChildren(...kids){node.children=kids;},addEventListener(){},checkValidity:()=>true,focus(){},scrollIntoView(){}};nodes.push(node);return node;};
  const byId={};const get=id=>byId[id]||(byId[id]=make(id));
  const lines=[{product_name:'Oats',product_id:5,product_type:'ingredient',lot_id:5,lot_code:'OATS-1',quantity_lb:-200},{product_name:'Sunshine Granola',product_id:7,product_type:'batch',lot_id:9,lot_code:'B261208-004',quantity_lb:340,on_hold:true}];
  const context={URL,URLSearchParams,Error,location:{search:'?day=2026-12-08',href:'https://fl.local/history.html?day=2026-12-08'},history:{replaceState(){}},
    document:{getElementById:get,createElement:make},FLDashboard:{key:async()=>'k'},FLDesign:{date:v=>v,time:v=>String(v),traceURL:()=>'trace.html'},FLReceipts:{link:n=>n},
    FL:{fetchWithTimeout:async()=>({ok:true,json:async()=>({transactions:[{id:1,type:'make',status:'posted',receipt_number:'MK-261208-004',date:'2026-12-08',time:'1:40 PM',created_at:'2026-12-08T18:40:00Z',lines}]})})}};
  vm.runInNewContext(fs.readFileSync('dashboard/history.js','utf8'),context);
  for(let i=0;i<6;i++)await new Promise(resolve=>setImmediate(resolve));
  const items=nodes.filter(node=>node.tag==='li');
  assert.deepEqual(items.map(node=>node.textContent),['Oats · -200 lb · Lot OATS-1','Sunshine Granola · 340 lb · Lot B261208-004 · ON HOLD']);
  assert.deepEqual(items.map(node=>node.dataset.onHold),[undefined,'']);
});
