const test = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const dashboard = path.resolve(__dirname,'../dashboard');
const read = file => fs.readFileSync(path.join(dashboard,file),'utf8');
const {menu,sections} = require('../dashboard/layout.js');
const {checkState,recentDays} = require('../dashboard/home.js');
const {groups,buying} = require('../dashboard/stock.js');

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
  const catalog=[0,14,14.01,30,30.01,38,1].map((lb,i)=>({kind:'ingredient',on_hand_lb:lb,used_lb:i===5?0:30,deliveries:i===6?[{}]:[]}));
  assert.deepEqual(buying(catalog).map(i=>i.status),['now','ordered','now','soon','soon','','']);
});
test('Stock uses the original shortage and includes unconfigured products with only held stock',()=>{
  const items=[{product_id:1,short_lb:0.45}];
  const catalog=[{product_id:1,owed_lb:5},{product_id:2,owed_lb:3},{product_id:3,kind:'finished',held_lb:4}];
  const result=groups({items,catalog});
  assert.strictEqual(result.short[0],items[0]);
  assert.deepEqual(result.enough,[catalog[1]]);
  assert.deepEqual(result.extra,[catalog[2]]);
});
