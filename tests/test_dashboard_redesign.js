const test = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const dashboard = path.resolve(__dirname,'../dashboard');
const read = file => fs.readFileSync(path.join(dashboard,file),'utf8');
const {menu,sections,useNewLayout} = require('../dashboard/layout.js');
const {checkState,recentDays,familyTotals} = require('../dashboard/home.js');
const {groups,buying,inventoryRows,recipeGroups} = require('../dashboard/stock.js');

for (const person of ['Michael','Luz','Miriam','Arturo',null]) {
  test('Dashboard navigation for '+(person || 'unselected user'),()=>{
    const m=menu(person), floor=person==='Arturo';
    assert.deepEqual(Object.keys(m),floor?['home','alerts','stock','production','ship','more']:
      ['home','alerts','sales','purchasing','stock','production','trace','more']);
    const entries=Object.values(m).flat();
    for (const [label,spanish,url] of entries) {
      assert.ok(spanish && !label.includes(' / '));
      if(url.endsWith('.html'))assert.ok(fs.existsSync(path.join(dashboard,url)),url);
    }
    const labels=entries.map(e=>e[0]);
    for(const name of ['Week','Join suppliers'])assert.equal(labels.includes(name),person==='Michael');
    for(const name of ['Health score','New order','Office'])assert.equal(labels.includes(name),!floor);
    if(floor){
      assert.deepEqual(m.ship.map(e=>e[0]),['All orders','Ready orders check']);
      assert.deepEqual(m.more.map(e=>e[0]),['Purchase orders (view only)','Purchase requests','Supplies','Traceability','Recent Entries','Shift summary','Notes']);
    }
  });
}
test('Legacy pages and email targets still exist, including detail and sign-in routes',()=>{
  const standalone='counts entry exceptions fl-assistant history lot-history notices office order-confirmation pallets pin process-flow purchase-orders purchase-requests ready-check receipt runs sankey shift-summary staff-access stock-levels supplier-joins to-make traceability unmatched-deliveries weekly'.split(' ');
  const links=Object.values(menu('Michael')).flat().map(e=>e[2]).concat(sections.home[3]);
  for(const page of standalone){
    const file=page+'.html',html=read(file);
    if(['pin','staff-access'].includes(page))continue;
    assert.match(html,/src="layout\.js\?v=/,file);
    if(!['lots','order-confirmation','pallets','receipt','to-make'].includes(page))
      assert.ok(links.includes(file)||read('index.html').includes('href="'+file+'"')||read('stock.js').includes(file),file);
  }
  for(const section of ['operations','recent','activity','notes','orders','expected','supplies']){
    assert.ok(read('index.html').includes('data-tab="'+section+'"'));
    assert.ok(links.includes('?section='+section));
  }
  const layout=read('layout.js');
  assert.ok(layout.indexOf('if(!preview)return;') < layout.indexOf("if(file==='to-make')"));
  assert.match(layout,/file==='to-make'[\s\S]*?set\('view','fill'\)[\s\S]*?location.replace/);
});
test('Only a fresh loaded zero folds into clear checks',()=>{
  assert.equal(checkState(0,false,false),'clear');
  for(const n of [null,undefined,NaN,0,4]){
    assert.equal(checkState(n,true,false),'failed');
    assert.equal(checkState(n,false,true),'unknown');
  }
  assert.equal(checkState(null,false,false),'unknown');
  assert.equal(checkState(4,false,false),'attention');
});
test('Production includes today and skips empty days when paging backwards',()=>{
  const days=['01','02','03','04','07','08','09'].map((day,i)=>({date:'2026-01-'+day,batches:i===5?[]:[{}],finished_goods:[]}));
  assert.deepEqual(recentDays(days,'2026-01-10',0).map(d=>d.date.slice(-2)),['10','09','07']);
  assert.deepEqual(recentDays(days,'2026-01-10',-1).map(d=>d.date.slice(-2)),['04','03','02']);
});
test('Ingredient coverage uses unrounded days, includes both cutoffs and excludes open POs from order now',()=>{
  const catalog=[0,14,14.01,30,30.01,38,1].map((lb,i)=>({kind:'ingredient',on_hand_lb:lb,used_lb:i===5?0:30,deliveries:i===6?[{expected_date:'2027-02-01'}]:[]}));
  assert.deepEqual(buying(catalog,'2027-02-01').map(i=>i.status),['now','ordered','now','soon','soon','','']);
});
test('Stock uses the original shortage and includes unconfigured products with only held stock',()=>{
  const items=[{product_id:1,short_lb:0.45}];
  const catalog=[{product_id:1,owed_lb:5},{product_id:2,owed_lb:3},{product_id:3,kind:'finished',held_lb:4}];
  const result=groups({items,catalog});
  assert.strictEqual(result.short[0],items[0]);
  assert.deepEqual(result.enough,[catalog[1]]);
  assert.deepEqual(result.extra,[catalog[2]]);
});

test('The shared switch defaults safely to classic when missing and supports a personal preview',()=>{
  assert.match(read('layout-default.js'),/FL_NEW_LAYOUT = (?:false|true);/);
  for(const page of fs.readdirSync(dashboard).filter(file=>file.endsWith('.html')&&read(file).includes('layout.js?v='))){
    assert.match(read(page),/layout-default\.js\?v=\d+"><\/script><script src="layout\.js\?v=/,page);
  }
  assert.equal(useNewLayout(undefined,null),false);
  assert.equal(useNewLayout(true,null),true);
  assert.equal(useNewLayout(true,'classic'),false);
  assert.equal(useNewLayout(false,null),false);
  assert.equal(useNewLayout(false,'new'),true);
  assert.equal(useNewLayout('false',null),false);
});

test('A stale or undated PO cannot clear a buying warning or its Home count',()=>{
  const today='2027-01-01',past='2026-12-31',future='2027-01-06';
  const item=(days,...dates)=>({kind:'ingredient',name:'Test',on_hand_lb:days,used_lb:30,
    deliveries:dates.map(expected_date=>({expected_date,expected_lb:23}))});
  for(const [days,dates,status,check,action] of [
    [6,[past],'now',true,true],[18,[null],'soon',true,true],[18,[past,null],'soon',true,true],
    [14,[today],'ordered',false,false],[2,[past,future],'ordered',false,false],
    [30,[],'soon',false,false],[31,[null],'',true,false],[2,[],'now',false,true]
  ]){
    const [row]=buying([item(days,...dates)],today);
    assert.deepEqual([row.status,row.checkOrder,row.needsAction],[status,check,action]);
    if(check)assert.deepEqual(row.deliveries.map(d=>d.expected_date),dates);
    if(status==='ordered')assert.ok(row.deliveries.every(d=>d.expected_date>=today));
  }
});

test('Default inventory keeps held, negative and offsetting balances and sorts by total pounds',()=>{
  const stock=(name,on_hand_lb,held_lb=0,lots=[])=>({name,on_hand_lb,held_lb,lots,kind:'batch',family:'granola'});
  const catalog=[stock('Empty',0),stock('Held',0,35),stock('Negative',-9),stock('Available',14),
    {...stock('Offset',0,0,[{lb:-2,code:'TEST-A'},{lb:2,code:'TEST-B'}]),archived:true},stock('Both',15,5)];
  assert.deepEqual(inventoryRows(catalog,{}).map(p=>p.name),['Held','Both','Available','Offset','Negative']);
  assert.equal(inventoryRows(catalog,{zero:true}).length,catalog.length);
  assert.equal(inventoryRows(catalog,{search:'test-b',kind:'batch',family:'granola'}).length,1);
  assert.equal(inventoryRows(catalog,{kind:'ingredient'}).length,0);
});

test('Follow groups waiting batches separately from direct packs, held goods and empty recipes',()=>{
  const row=(product_id,on_hand_lb,extra={})=>({product_id,on_hand_lb,name:String(product_id),kind:'batch',
    family:'granola',recipe:[],held_lb:0,lots:[],...extra});
  const catalog=[row(1,12),row(2,0),row(3,32),row(4,0,{parent:1,kind:'finished'}),
    row(5,0,{family:'coconut'}),row(6,0,{parent:5,kind:'finished',family:'coconut',held_lb:7}),
    row(7,9,{family:'graham'}),row(8,100,{recipe:[20],kind:'finished'})];
  const {sections,waiting}=recipeGroups(catalog,false);
  assert.equal(waiting,44);
  assert.deepEqual(sections.granola.map(r=>r.pounds),[32,12,0]);
  assert.equal(sections.granola[1].goods.length,0);
  assert.equal(sections.coconut[0].goods[0].product_id,6);
  assert.equal(sections.other.length,1);
  const all=recipeGroups(catalog,true).sections.granola;
  assert.equal(all.length,4);
  assert.equal(all[1].goods.length,1);
});

test('Family totals never combine pounds, pans, batches and cases',()=>{
  const day={batches:[{family:'granola',count:2},{family:'granola',count:3},{family:'coconut',count:8}],
    finished_goods:[{family:'granola',count:11},{family:'granola',count:8},{family:'granola',total_lbs:37}]};
  const {groups,rows}=familyTotals(day,{getProductCategory:p=>p.family,productionBatchCount:p=>p.count,productionUnitCount:p=>p.count});
  assert.deepEqual(groups.map(g=>[g.family,g.unit,g.value]),[
    ['granola','batch',5],['coconut','pan',8],['granola','case',19],['granola','lb',37]]);
  assert.equal(rows.length,6);
});

test('Browser checks rollback, overdue Home and badge against the opened rows, and both stock filter layouts',{timeout:90000},async()=>{
  const {promisify}=require('node:util');
  const {execFile}=require('node:child_process');
  const dir=fs.mkdtempSync(path.join(require('node:os').tmpdir(),'fl-layout-'));
  try{
    await promisify(execFile)(process.execPath,['tests/visual/dashboard-preview.mjs',dir],
      {cwd:path.dirname(dashboard),env:{...process.env,CHECK_LAYOUT:'1'},timeout:80000});
  }finally{fs.rmSync(dir,{recursive:true,force:true});}
});
