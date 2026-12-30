// Owner staging test, second round (2026-12-09), gap 2: the ON HOLD marker on the dashboard lists.
// Daily Entries and the lot panel run from dashboard.js itself; Ledger History runs whole; search is checked in shell.js.
const test=require('node:test');
const assert=require('node:assert/strict'),fs=require('node:fs'),vm=require('node:vm');
const dashboard=fs.readFileSync('dashboard/dashboard.js','utf8');
const holdWhy=row=>row?.hold_why?'<small data-hold-why>'+row.hold_why+' / '+row.hold_why_es+'</small>':'';
const esc=value=>String(value??'').replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
function slice(from,to){const start=dashboard.indexOf(from),end=dashboard.indexOf(to,start);assert.ok(start>=0&&end>start,from);return dashboard.slice(start,end);}
function run(source,name){
  const context={escHtml:esc,escAttr:esc,fmt:value=>Number(value).toLocaleString('en-US'),operationalLabel:value=>String(value),receiptIdentity:t=>esc(t.receipt_number||''),lateLagText:()=>'',createdAtMeta:()=>'',
    fmtQtyCases:value=>Number(value).toLocaleString('en-US')+' lb',FLDesign:{holdWhy,date:value=>String(value),dateSortKey:()=>'',traceURL:()=>'trace.html'}};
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
  const build=vm.runInNewContext('(l=>'+label[1]+')',{t:en=>en});
  const spanish=vm.runInNewContext('(l=>'+label[1]+')',{t:(en,es)=>es});
  assert.equal(spanish({lot_code:'TEST',product_name:'Granola',on_hold:true,hold_possible:true}),'Lote: TEST — Granola — RETENIDO (solo posible)');
  assert.equal(build({lot_code:'B261208-004',product_name:'Sunshine Granola',on_hold:true}),'Lot: B261208-004 — Sunshine Granola — ON HOLD');
  assert.equal(build({lot_code:'B261207-001',product_name:'Sunshine Granola'}),'Lot: B261207-001 — Sunshine Granola');
});

test('Ledger History marks a held lot on its line',async()=>{
  const nodes=[];
  const make=tag=>{const node={tag,children:[],dataset:{},textContent:'',className:'',append(...kids){node.children.push(...kids);},replaceChildren(...kids){node.children=kids;},addEventListener(){},checkValidity:()=>true,focus(){},scrollIntoView(){}};nodes.push(node);return node;};
  const byId={};const get=id=>byId[id]||(byId[id]=make(id));
  const lines=[{product_name:'Oats',product_id:5,product_type:'ingredient',lot_id:5,lot_code:'OATS-1',quantity_lb:-200},{product_name:'Sunshine Granola',product_id:7,product_type:'batch',lot_id:9,lot_code:'B261208-004',quantity_lb:340,on_hold:true}];
  const context={URL,URLSearchParams,Error,location:{search:'?day=2026-12-08',href:'https://fl.local/history.html?day=2026-12-08'},history:{replaceState(){}},
    document:{getElementById:get,createElement:make},FLDashboard:{key:async()=>'k'},FLDesign:{holdWhy,date:v=>v,time:v=>String(v),traceURL:()=>'trace.html'},FLReceipts:{link:n=>n},
    FL:{fetchWithTimeout:async()=>({ok:true,json:async()=>({transactions:[{id:1,type:'make',status:'posted',receipt_number:'MK-261208-004',date:'2026-12-08',time:'1:40 PM',created_at:'2026-12-08T18:40:00Z',lines}]})})}};
  vm.runInNewContext(fs.readFileSync('dashboard/history.js','utf8'),context);
  for(let i=0;i<6;i++)await new Promise(resolve=>setImmediate(resolve));
  const items=nodes.filter(node=>node.tag==='li');
  assert.deepEqual(items.map(node=>node.textContent),['Oats · -200 lb · Lot OATS-1','Sunshine Granola · 340 lb · Lot B261208-004 · ON HOLD']);
  assert.deepEqual(items.map(node=>node.dataset.onHold),[undefined,'']);
});

// Owner staging retest (2026-12-11), test 6: the marker was missing on the on-hand lot rows and on Recent Entries.
const HOLD_BADGE=' <span class="badge stock-critical" data-on-hold>ON HOLD</span>';
const archive={canArchive:()=>false,toolbar:()=>'',rowClass:()=>'',rowCheckbox:()=>'',rowControls:()=>'',tag:()=>'',bind(){}};
const count=(html,needle)=>html.split(needle).length-1;

for(const type of ['batch','finished'])test(`product Lot history marks only held ${type} lots, including zero stock`,async()=>{
  async function render(lots){
    const nodes={};
    const get=id=>nodes[id]||(nodes[id]={innerHTML:'',textContent:'',hidden:false,replaceChildren(){this.innerHTML='';},addEventListener(){}});
    const context={URLSearchParams,location:{search:'?product_id=145'},document:{getElementById:get},
      FLTraceReport:require('../dashboard/trace-report.js'),FLDesign:{holdWhy,date:v=>String(v)},
      FLDashboard:{base:'https://staging.example',key:async()=>'screen-test-key'},
      FL:{fetchWithTimeout:async(url,options)=>{
        assert.equal(url,'https://staging.example/dashboard/api/inventory/145/lot-history');
        assert.equal(options.headers['X-API-Key'],'screen-test-key');
        return {ok:true,json:async()=>({product_name:'Sunshine <Granola>',product_type:type,unit:'lb',lots})};
      }}};
    vm.runInNewContext(fs.readFileSync('dashboard/lot-history.js','utf8'),context);
    for(let i=0;i<6;i++)await new Promise(resolve=>setImmediate(resolve));
    assert.equal(get('historyRetry').hidden,true,get('historyStatus').textContent);
    return get('historyContent').innerHTML;
  }
  const lots=[{lot_id:9,lot_code:'B26-1211-<002>',remaining:340,on_hold:true},
    {lot_id:10,lot_code:'HELD-ZERO',remaining:0,on_hold:true},
    {lot_id:11,lot_code:'RELEASED',remaining:20,on_hold:false},
    {lot_id:12,lot_code:'ORDINARY',remaining:20}];
  const html=await render(lots);
  assert.equal(count(html,'data-on-hold'),2);
  for(const code of ['B26-1211-&lt;002&gt;','HELD-ZERO'])assert.ok(html.includes('>'+code+'</a>'+HOLD_BADGE),code);
  for(const code of ['RELEASED','ORDINARY'])assert.ok(html.includes('>'+code+'</a></td>'),code);
  assert.equal(html.includes('B26-1211-<002>'),false,'lot codes remain escaped');
  assert.equal(count(await render(lots.map(({on_hold,...lot})=>lot)),'data-on-hold'),0,'released and never-held history has no badge');
});

test('Batch Inventory On-Hand marks the held lot row, and only that row',()=>{
  const context={FLDesign:{holdWhy},escHtml:esc,fmt:value=>Number(value).toLocaleString('en-US'),FLArchive:archive};
  vm.runInNewContext(slice('function estimatedBatchesOnHand(','function renderBatchInventory(')+'\nthis.fn=renderBatchFamilyTable;',context);
  const batch=lots=>[{product_id:7,product_name:'Sunshine Granola',on_hand_lbs:680,batch_count:2,lots}];
  const html=context.fn(batch([{lot_code:'B261211-<001>',product_id:7,on_hand_lbs:340,batch_count:1,on_hold:true},{lot_code:'B261210-002',product_id:7,on_hand_lbs:340,batch_count:1}]));
  assert.equal(count(html,'data-on-hold'),1);
  assert.ok(html.includes('data-product-id="7">B261211-&lt;001&gt;</span>'+HOLD_BADGE+'</td>'),'the marker sits beside the held lot code');
  assert.ok(html.includes('data-product-id="7">B261210-002</span></td>'),'the other lot row is unchanged');
  assert.equal(context.fn(batch([{lot_code:'B261211-001',product_id:7,on_hand_lbs:340,batch_count:1}])).includes('ON HOLD'),false,'a released or never-held lot shows no marker');
});

test('Finished goods on-hand marks the held lot row, and only that row',()=>{
  const context={FLDesign:{holdWhy},escHtml:esc,fmt:value=>Number(value).toLocaleString('en-US'),fmtInt:value=>String(value),fmtWt:value=>String(value),fmtPallets:()=>'',FLArchive:archive,CASES_PER_PALLET:{},
    isPanelExpanded:()=>true,inventoryUnitCount:(lb,wt)=>wt?Math.floor(lb/wt):null,caseBadgeClass:()=>'stock-healthy',lotHistoryLink:()=>'',bindCollapsibles(){},bindExpandableRows(){},bindLotLinks(){},refreshFinishedGoods(){},showArchiveError(){}};
  vm.runInNewContext(slice('function renderFinishedGoodsPanels(','function showArchiveError(')+'\nthis.fn=renderFinishedGoodsPanels;',context);
  const panel=lots=>({panels:[{id:'setton',title:'Setton',case_weight_lb:10,products:[{product_id:11,product_name:'Setton Granola 10 LB',on_hand_lbs:40,lots}],missing_skus:[]}]}),box={};
  context.fn(panel([{lot_code:'P261211-001',product_id:11,on_hand_lbs:20,unit_count:2,on_hold:true},{lot_code:'P261209-004',product_id:11,on_hand_lbs:20,unit_count:2}]),box);
  assert.equal(count(box.innerHTML,'data-on-hold'),1);
  assert.ok(box.innerHTML.includes('data-product-id="11">P261211-001</span>'+HOLD_BADGE+'</td>'));
  assert.ok(box.innerHTML.includes('data-product-id="11">P261209-004</span></td>'));
  context.fn(panel([{lot_code:'P261211-001',product_id:11,on_hand_lbs:20,unit_count:2}]),box);
  assert.equal(box.innerHTML.includes('ON HOLD'),false);
});

test("a product's lot list marks the held lot, with stock or without",async()=>{
  const body={querySelectorAll:()=>[]},other={classList:{remove(){}}};
  const lots=[{lot_code:'B261211-001',entry_source:'make',on_hand_lbs:340,on_hold:true},{lot_code:'B261210-002',entry_source:'make',on_hand_lbs:340},
    {lot_code:'B261208-004',entry_source:'make',on_hand_lbs:0,on_hold:true},{lot_code:'B261207-001',entry_source:'make',on_hand_lbs:0}];
  const context={escHtml:esc,escAttr:esc,fmt:value=>Number(value).toLocaleString('en-US'),operationalLabel:value=>String(value),FLDesign:{holdWhy,setRecord(){},traceURL:code=>'trace.html?lot='+code},
    document:{getElementById:id=>id==='lot-panel-body'?body:other},openLotPanel(){},
    fetchAPI:async()=>({product_name:'Sunshine Granola',product_type:'batch',lots})};
  vm.runInNewContext(slice('async function openProductPanel(','function openSearchRecord(')+'\nthis.fn=openProductPanel;',context);
  await context.fn(7,'Sunshine Granola');
  assert.equal(count(body.innerHTML,'data-on-hold'),2,'both held lots, and no other, are marked');
  for(const code of ['B261211-001','B261208-004'])assert.ok(body.innerHTML.includes('<button type="button" class="lot-link">'+code+'</button>'+HOLD_BADGE+'<a class="record-link lot-trace-link"'),code);
  for(const code of ['B261210-002','B261207-001'])assert.ok(body.innerHTML.includes('<button type="button" class="lot-link">'+code+'</button><a class="record-link lot-trace-link"'),code);
});

test('Recent Entries shows ON HOLD on the card and on the held line only',()=>{
  const feed={};
  const context={escHtml:esc,escAttr:esc,fmt:value=>Number(value).toLocaleString('en-US'),Intl,URLSearchParams,Date,Math,Number,String,Array,Set,
    receiptIdentity:t=>esc(t.receipt_number||''),FLDesign:{holdWhy,filterCards(){}},document:{getElementById:id=>id==='recent-entries-feed'?feed:{}}};
  vm.runInNewContext(slice('function formatBusinessDate(','async function refreshRecentEntries(')+'\nthis.fn=renderRecentEntries;',context);
  const event=(id,number,lines)=>({event_id:'TX-'+id,event_kind:'transaction',transaction_id:id,receipt_number:number,transaction_type:'make',direction:'produced',effective_status:'posted',
    business_date:'2026-12-11',occurred_at:'2026-12-11T15:00:00+00:00',entered_at:'2026-12-11T15:00:00+00:00',lines,correction:null});
  context.fn([event(2,'MK-261211-002',[{product_name:'Oats',quantity:-200,unit:'lb',lot_code:'OATS-1'},{product_name:'Sunshine Granola',quantity:340,unit:'lb',lot_code:'B261211-<002>',on_hold:true}]),
    event(1,'MK-261211-001',[{product_name:'Oats',quantity:-200,unit:'lb',lot_code:'OATS-1'},{product_name:'CNS Granola',quantity:340,unit:'lb',lot_code:'B261211-001'}])]);
  const cards=feed.innerHTML.split('<article ').slice(1);
  assert.equal(cards.length,2);
  assert.equal(count(cards[0],'data-on-hold-card'),1);assert.equal(count(cards[0],'data-on-hold>'),1);
  assert.match(cards[0],/<p class="recent-summary">.* <span class="badge stock-critical" data-on-hold-card>ON HOLD — lot B261211-&lt;002&gt;<\/span><\/p>/,'the card says ON HOLD and names the lot without opening the lines');
  assert.ok(cards[0].includes('<span class="recent-line-lot">Lot: B261211-&lt;002&gt;'+HOLD_BADGE+'</span>'),'the held line is marked');
  assert.ok(cards[0].includes('<span class="recent-line-lot">Lot: OATS-1</span>'),'the oats line is not');
  assert.equal(cards[1].includes('ON HOLD'),false,'an entry with no held lot is unchanged');
});
