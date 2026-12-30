const {test}=require('node:test');const assert=require('node:assert/strict');
const office=require('../dashboard/office-logic.js'),ui=require('../dashboard/ledger-ui.js');
const fs=require('node:fs');
test('office visibility fails closed with flag off or missing FL permission',()=>{
  const all=Object.fromEntries(office.actions.map(([a])=>[office.permission(a),true]));
  assert.equal(office.permitted(all,false).length,0);assert.equal(office.permitted({},true).length,0);
  assert.deepEqual(office.permitted({create_order:true},true).map(([a])=>a),['create_order','approve_so']);
});
const common={order_id:10,line_id:2,customer_id:3,product_id:4,supplier_id:5,expected_receipt_id:6,document_id:7,customer_po:'000123',lines:[{product_id:4,quantity:2,unit:'each'}],reason:'short_closed',note:'reason',status:'in_production',quantity_lb:20,unit_price:0,expected_qty:50,related_so_id:11};
for(const [action] of office.actions)test('A7 route and no direct write: '+action,()=>{
  const built=office.build(action,common);assert.ok(built.path.endsWith('/prepare'));assert.equal(built.body.client_source,'dashboard');
  assert.ok(['ORD','ER','CUS'].includes(built.prefix));assert.ok(!('mode' in built.body));assert.ok(!('created_by' in built.body));assert.ok(!('customer_name' in built.body));
});
test('PO keeps leading zeroes and No PO is explicit null',()=>{
  assert.equal(office.build('create_order',common).body.customer_po,'000123');
  assert.equal(office.build('create_order',{...common,no_po:true}).body.customer_po,null);
  assert.ok(!office.build('create_order',common).body.allow_duplicate_po,'override requires FL warning acknowledgement');
});
test('header and ER updates preserve explicit clear intent; zero price survives',()=>{
 assert.equal(office.build('update_order_line',common).body.unit_price,0);
 assert.deepEqual(office.build('update_order_header',{...common,notes:'',notes_es:'',requested_ship_date:''}).body,{client_source:'dashboard',customer_po:'000123',notes:null,notes_es:null,requested_ship_date:null,customer_id:3});
 assert.equal(office.build('update_expected_receipt',{...common,reference_number:''}).body.reference_number,null);
});
test('pouches use FL returned cases and reject ambiguous or foreign product drafts',()=>{
 assert.deepEqual(office.resolvedLine({outcome:'match',draft:{product_id:4,quantity:2,unit:'cases'}},4,24,'pouches'),{product_id:4,quantity:2,unit:'cases'});
 for(const result of [{outcome:'ambiguous',ask:'Remainder pouches'}, {outcome:'match',draft:{product_id:5,quantity:2,unit:'cases'}}])assert.throws(()=>office.resolvedLine(result,4,24,'pouches'));
 assert.throws(()=>office.resolvedLine({outcome:'match',draft:{product_id:4,quantity:9,unit:'each'}},4,2,'each'));
});
test('missing receipt is neutral and ticket outcomes remain fail closed',()=>{
 const source=fs.readFileSync('dashboard/receipt.js','utf8');assert.match(source,/No receipt with this number/);assert.match(source,/'neutral'/);
 assert.equal(ui.recorded({success:true}),false);assert.equal(ui.recorded({receipt_number:'ORD-261014-001',success:false}),false);
 const ticket=fs.readFileSync('dashboard/ledger-ticket.js','utf8');assert.match(ticket,/receiptPrefix/);
});

const vm=require('node:vm'),source=fs.readFileSync('dashboard/dashboard.js','utf8');
for(const [name,args] of [['erSetStatus',[4,'cancelled',{}]],['openErModal',[{id:4}]],['saveEr',[]],['erApprove',[]]])test('flag-on legacy '+name+' opens the office ticket screen without a direct write',async()=>{
 const start=source.indexOf('  async function '+name+'('),code=source.slice(start,source.indexOf('\n  }',start)+4),visited=[];
 const context=vm.createContext({FLDashboard:{ready:Promise.resolve(true),writesEnabled:true},FLReceipts:{page:(page,params)=>({page,params})},location:{assign:value=>visited.push(value)},state:{currentOrderDetail:{order_id:3},erEditing:{id:4},erIntake:{documentId:5},soIntake:{documentId:6}},fetchSalesAPI:()=>{throw Error('Direct route called');}});
 vm.runInContext(code,context);await context[name](...args);assert.equal(visited.length,1);assert.equal(visited[0].page,'office.html');
});


test('expected cases calculate pounds without accepting missing or zero package sizes',()=>{
 assert.equal(office.expectedPounds(10,25),250);assert.equal(office.expectedPounds(1.5,2.2),3.3);
 for(const [count,size] of [[0,25],[10,0],[-1,25],[10,Infinity],[NaN,25]])assert.throws(()=>office.expectedPounds(count,size));
});
test('expected delivery validation uses the same distinct Spanish case word',()=>{
 assert.throws(()=>office.expectedPounds(0,25),/Enter cases and lb per case \/ Ingresa cajones y lb por cajón/);
});
for(const language of ['en','es'])test('shared Office draft and receipt keep case and box wording distinct in '+language,()=>{
 const previous=ui.lang;ui.lang=language;
 try{
  const draft={cases:2,case_size_lb:25,lines:[{quantity:2,unit:'cases'},{quantity:3,unit:'boxes'}]},receipt={action:'create_order',draft};
  for(const value of [draft,ui.receiptData(receipt)]){
   const html=ui.draftHtml(value),text=html.replace(/<[^>]+>/g,' ');
   assert.match(text,language==='es'?/Cajones/:/Cases/);assert.match(text,language==='es'?/Cajas/:/Boxes/);assert.match(text,language==='es'?/lb por cajón/:/lb per case/);
   assert.match(html,/data-en="Cases" data-es="Cajones"/);assert.match(html,/data-en="Boxes" data-es="Cajas"/);
  }
 }finally{ui.lang=previous;}
});
test('product choices put regular first and preserve every explicit extra-kosher identity',()=>{
 const rows=[{id:2,kosher_tier:'extra_kosher'},{id:3,kosher_tier:'extra_kosher'},{id:1,kosher_tier:'regular'}];
 assert.deepEqual(office.productChoices(rows).map(row=>row.id),[1,2,3]);assert.equal(rows[0].id,2);
});
test('cancel as duplicate is the cancel_order ticket with reason Duplicate and a required original',()=>{
 assert.equal(office.permission('cancel_duplicate'),'cancel_order');
 assert.deepEqual(office.permitted({cancel_order:true},true).map(([a])=>a),['cancel_order','cancel_duplicate']);
 assert.deepEqual(office.build('cancel_duplicate',{order_id:5,related_so_id:4,note:'Duplicate of SO-261116-001',reason:'other'}),
  {path:'/sales/orders/5/cancel/prepare',prefix:'ORD',body:{client_source:'dashboard',reason:'duplicate',related_so_id:4,note:'Duplicate of SO-261116-001'}});
 assert.throws(()=>office.build('cancel_duplicate',{order_id:5}),/Choose a record/);
 assert.equal(office.duplicateNote('SO-261116-001'),'Duplicate of SO-261116-001');
});
test('exact order code selects only one exact order number, never a PO or part of a code',()=>{
 const rows=[{id:1,order_number:'SO-261116-004',customer_po:'SO-261116-0'},{id:2,order_number:'SO-261116-0041'}];
 assert.equal(office.exactOrder(rows,'  so-261116-004 ').id,1);
 assert.equal(office.exactOrder(rows,'SO-261116-00'),null);
 assert.equal(office.exactOrder(rows,'SO-261116-0'),null,'a customer PO never auto-selects');
 assert.equal(office.exactOrder([{id:1,order_number:'SO-1'},{id:2,order_number:'so-1'}],'SO-1'),null,'two hits stay a choice');
 assert.equal(office.exactOrder(rows,''),null);
});
test('duplicate confirm is blocked by shipped/closed orders, a missing original, self or a cancelled original',()=>{
 const check={blockers:[]};
 assert.deepEqual(office.duplicateBlockers(check,{problems:[]}),[]);
 assert.deepEqual(office.duplicateBlockers(check,null).map(b=>b.code),['ORIGINAL_REQUIRED']);
 assert.deepEqual(office.duplicateBlockers({blockers:[{code:'ORDER_ALREADY_SHIPPED',message:'x'}]},{problems:[]}).map(b=>b.code),['ORDER_ALREADY_SHIPPED']);
 assert.deepEqual(office.duplicateBlockers(check,{problems:[{code:'RELATED_SO_INVALID',blocks:true},{code:'DIFFERENT_CUSTOMER',blocks:false}]}).map(b=>b.code),['RELATED_SO_INVALID']);
 assert.deepEqual(office.duplicateBlockers(check,{problems:[{code:'RELATED_SO_CANCELLED',blocks:true}]}).map(b=>b.code),['RELATED_SO_CANCELLED']);
 assert.equal(office.duplicateBlockers(null,null)[0].code,'LOADING');
});
test('order list and detail offer Cancel as duplicate only on open, unshipped orders',()=>{
 const source=fs.readFileSync('dashboard/dashboard.js','utf8');
 assert.match(source,/open && summary\.fulfillment === 'unshipped' && orderExitGrant\('cancel'\)\) html \+= `<button[^`]*data-action="cancel_duplicate"/);
 assert.match(source,/data\.state === 'open' && data\.fulfillment === 'unshipped' && orderExitGrant\('cancel'\)\) html \+= `<button[^`]*so-detail-exit-action[^`]*data-action="cancel_duplicate"/);
});
test('cancel order line sends the typed reason, trimmed; the form asks for it (required, English and Spanish)',()=>{
  assert.deepEqual(office.build('cancel_order_line',{order_id:10,line_id:2,reason:'  Customer brings own pallets \n'}),
    {path:'/sales/orders/10/lines/2/cancel/prepare',prefix:'ORD',body:{client_source:'dashboard',reason:'Customer brings own pallets'}});
  const source=fs.readFileSync(require('node:path').join(__dirname,'../dashboard/office.js'),'utf8');
  assert.match(source,/if\(action==='cancel_order_line'\)field\('reason','Why is this line cancelled\? \(required\)','¿Por qué se cancela esta línea\? \(requerido\)','textarea',true\);/);
  const html=fs.readFileSync(require('node:path').join(__dirname,'../dashboard/office.html'),'utf8');
  assert.match(html,/office-logic\.js\?v=17"/);assert.match(html,/office\.js\?v=28"/);
});

test('update order header sends only what the person changed; a cleared field goes as null', () => {
  const loaded = { order_id: 10, customer_po: '000123', requested_ship_date: '2026-12-20', notes: 'Call first', notes_es: 'Llamar antes' };
  const form = { order_id: 10, customer_po: '000123', no_po: false, requested_ship_date: '2026-12-20', notes: 'Call first', notes_es: 'Llamar antes', loaded };
  // Untouched fields are left out entirely.
  assert.deepEqual(office.build('update_order_header', { ...form, requested_ship_date: '2026-12-24' }).body,
    { client_source: 'dashboard', requested_ship_date: '2026-12-24' });
  // A cleared optional field is sent as null (FL saves it as empty); the rest stay out.
  assert.deepEqual(office.build('update_order_header', { ...form, requested_ship_date: '' }).body,
    { client_source: 'dashboard', requested_ship_date: null });
  assert.deepEqual(office.build('update_order_header', { ...form, notes: '', notes_es: '' }).body,
    { client_source: 'dashboard', notes: null, notes_es: null });
  assert.deepEqual(office.build('update_order_header', { ...form, notes_es: '   ' }).body,
    { client_source: 'dashboard', notes_es: null });
  // No PO, or a blanked PO box, clears the PO.
  assert.deepEqual(office.build('update_order_header', { ...form, no_po: true, customer_po: '' }).body,
    { client_source: 'dashboard', customer_po: null });
  assert.deepEqual(office.build('update_order_header', { ...form, customer_po: '' }).body,
    { client_source: 'dashboard', customer_po: null });
  // A new customer is sent only when one is chosen.
  assert.deepEqual(office.build('update_order_header', { ...form, customer_id: 3 }).body,
    { client_source: 'dashboard', customer_id: 3 });
  // Nothing changed: nothing is sent, and the person is told why.
  assert.throws(() => office.build('update_order_header', form), /Nothing was changed/);
  assert.throws(() => office.build('update_order_header', { ...form, notes: ' Call first ' }), /Nothing was changed/);
  // Line endings the browser normalises are not a change (Codex review of PR 287).
  const crlf = { ...form, notes: 'Line 1\nLine 2', loaded: { ...loaded, notes: 'Line 1\r\nLine 2' } };
  assert.throws(() => office.build('update_order_header', crlf), /Nothing was changed/);
  // A loaded order with No PO ticked and an empty box stays No PO.
  const noPo = { ...form, customer_po: '', no_po: true, loaded: { ...loaded, customer_po: '', no_po: true } };
  assert.throws(() => office.build('update_order_header', noPo), /Nothing was changed/);
});

test('office form loads the header it compares against and refuses before the order is loaded', () => {
  const source = fs.readFileSync('dashboard/office.js', 'utf8');
  // The snapshot is read back from the populated controls, and a customer picked for one order is cleared on the next.
  assert.match(source, /headerLoaded=\{order_id:selected\.id,no_po:controls\.no_po\.checked\};for\(const name of \['customer_po','requested_ship_date','notes','notes_es'\]\)headerLoaded\[name\]=controls\[name\]\.value;/);
  assert.match(source, /headerLoaded=null;\n\s*\/\/ A new customer chosen for one order never carries over to the next order picked\.\n\s*if\(action==='update_order_header'&&choices\.customer\)\{choices\.customer\.input\.value='';choices\.customer\.clear\(\);\}\n\s*if\(!selected\)return;/);
  assert.match(source, /action==='update_order_header'\)\{if\(!headerLoaded\|\|headerLoaded\.order_id!==v\.order_id\)throw/);
  assert.match(fs.readFileSync('dashboard/office.html', 'utf8'), /office-logic\.js\?v=17"/);
  assert.match(fs.readFileSync('dashboard/office.html', 'utf8'), /office\.js\?v=28"/);
});

test('correct a quantity after shipping: only shipped physical lines, and the photo and reason go with it', () => {
  const lines = [
    { line_id: 1, line_status: 'fulfilled', quantity_lb: 100, readiness: { shipped_effective_lb: 100 } },
    { line_id: 2, line_status: 'pending', quantity_lb: 50, shipped_lb: 0 },
    { line_id: 3, line_status: 'cancelled', quantity_lb: 50, shipped_lb: 50 },
    { line_id: 4, line_status: 'fulfilled', quantity_lb: 3, shipped_lb: 3, is_service: true },
    { line_id: 5, line_status: 'partial', quantity_lb: 60, shipped_lb: 20 },
    // A voided shipment counts by what is still shipped, not by the stored total.
    { line_id: 6, line_status: 'pending', quantity_lb: 60, shipped_lb: 60, readiness: { shipped_effective_lb: 0 } },
  ];
  assert.deepEqual(office.shippedLines(lines).map(l => l.line_id), [1, 5]);
  assert.deepEqual(office.shippedLines(null), []);
  assert.deepEqual(office.build('correct_shipped_quantity', { order_id: 10, line_id: 5, quantity_lb: 75, attachment_id: 9, reason: '  PO says 75 lb ' }),
    { path: '/sales/orders/10/lines/5/correct-shipped/prepare', prefix: 'ORD', body: { client_source: 'dashboard', quantity_lb: 75, attachment_id: 9, reason: 'PO says 75 lb' } });
  assert.equal(office.actions.filter(a => a[0] === 'correct_shipped_quantity').length, 1);
});
test('B11: the Ready form shows words and a Pallets link when Ready comes from the pallets; the box stays only for an old hand tick',()=>{
  const order=over=>({order_id:7,state:'open',floor_ready:false,ready_from_pallets:true,ready_source:null,...over});
  // Rule off: the box, as before.
  assert.deepEqual(office.readyView(order({ready_from_pallets:false,floor_ready:true})),{byPallets:false,showBox:true,ready:true,words:null,link:null});
  const not=office.readyView(order());
  assert.equal(not.showBox,false);assert.equal(not.ready,false);assert.equal(not.link,'pallets.html?order=7');
  assert.match(not.words[0],/^Not ready\. Ready is set from the pallets/);assert.match(not.words[1],/abre Tarimas en este pedido/);
  // Card B27: the first words are the order's one status, as FL sends it; the page keeps none of its own.
  const match=office.readyView(order({floor_ready:true,ready_source:'pallets',order_status:{code:'ready',en:'Ready',es:'Listo'}}));
  assert.equal(match.showBox,false);assert.equal(match.ready,true);assert.deepEqual(match.words,['Ready: the pallets match the order.','Listo: las tarimas coinciden con el pedido.']);
  const short=office.readyView(order({floor_ready:true,ready_source:'pallets_short',order_status:{code:'ready_short',en:'Ready short',es:'Listo, incompleto'}}));
  assert.equal(short.showBox,false);assert.deepEqual(short.words,['Ready short (confirmed on the Pallets page).','Listo, incompleto (confirmado en la página de Tarimas).']);
  assert.match(office.readyView(order({floor_ready:true,ready_source:'pallets'})).words[0],/^Status not loaded: /);      // an answer without the status never gets a word made up here
  // An open order with every line shipped in full reads Shipped: no box to tick, rule on or off.
  for(const on of [true,false]){const done=office.readyView(order({ready_from_pallets:on,floor_ready:true,order_status:{code:'shipped',en:'Shipped',es:'Enviado'}}));
    assert.equal(done.showBox,false);assert.equal(done.link,null);assert.deepEqual(done.words,['Shipped. Nothing is left to ship on this order, so it cannot be marked Ready.','Enviado. No queda nada por enviar en este pedido, así que no se puede marcar como listo.']);}
  assert.deepEqual(office.statusWords({order_status:{code:'open',en:'Open',es:'Abierto'}}),['Open','Abierto']);
  // A tick made by hand before the rule keeps its box, so it can be taken off.
  const old=office.readyView(order({floor_ready:true}));
  assert.equal(old.showBox,true);assert.equal(old.link,null);assert.match(old.words[0],/ticked by hand before Ready came from the pallets/);assert.match(old.words[1],/No se puede volver a marcar a mano/);
  // A closed order gets no link; the list answer's `ready` works like the detail's `floor_ready`.
  assert.equal(office.readyView(order({state:'closed'})).link,null);assert.equal(office.readyView({order_id:7,state:'open',ready:true,ready_from_pallets:true}).showBox,true);
  // A hidden box is sent as Ready is now, so only the note changes.
  assert.deepEqual(office.build('mark_order_ready',{order_id:7,ready:match.ready,note:'Dock 2'}).body,{client_source:'dashboard',ready:true,note:'Dock 2'});
  const source=fs.readFileSync('dashboard/office.js','utf8');
  // Visibility and value come from one answer: the order answer, or (older server) the one list row.
  assert.match(source,/latest=order;/);assert.match(source,/mark=\{ready:Boolean\(order\.ready\),note:order\.ready_note\}/);
  assert.match(source,/latest=\{\.\.\.mark,ready_from_pallets:Boolean\(result\.ready_from_pallets\)\}/);
  assert.match(source,/const view=logic\.readyView\(latest\)/);assert.match(source,/controls\.ready\.parentElement\.hidden=!view\.showBox/);
  assert.match(source,/controls\.ready\.checked=view\.showBox\?Boolean\(mark\.ready\):view\.ready/);assert.doesNotMatch(source,/readyView\(order\)/);
  // A list row (older server) reads the same way as the order answer.
  assert.equal(office.readyView({order_id:7,state:'open',ready:true,ready_source:'pallets_short',ready_from_pallets:true}).showBox,false);assert.match(source,/ui\.t\('Pallets','Tarimas'\)/);
  const html=fs.readFileSync('dashboard/office.html','utf8');assert.match(html,/office\.js\?v=28/);assert.match(html,/office-logic\.js\?v=17/);
});

test('B27: the duplicate panel prints the order status FL sends, with the reason beside a cancelled order',()=>{
  const source=fs.readFileSync('dashboard/office.js','utf8');
  assert.match(source,/const status=logic\.statusWords\(order\),why=order\.state==='cancelled'\?reasonText\[order\.state_reason\]:null;row\('Status','Estado',ui\.t\(status\[0\]\+\(why\?' \('\+why\[0\]\+'\)':''\),status\[1\]\+\(why\?' \('\+why\[1\]\+'\)':''\)\)\);/);
  assert.doesNotMatch(source,/row\('State','Estado'/);
  assert.deepEqual(office.statusWords({order_status:{code:'shipped_short',en:'Shipped short (closed)',es:'Enviado incompleto (cerrado)'}}),['Shipped short (closed)','Enviado incompleto (cerrado)']);
  assert.deepEqual(office.statusWords({}),['Status not loaded','Estado no cargado']);
});

test('a reviewed PO transfers approved lines to Office without calling the direct approval route',async()=>{
  const start=source.indexOf('  async function soApprove('),code=source.slice(start,source.indexOf('\n  }',start)+4);
  const logic=require('../dashboard/intake-logic.js'),visited=[],storage=new Map();
  const line=logic.soBuildReviewLine({description:'Sample granola',quantity:3,unit:'cs',unit_price:45,
    match_source:'exact',product:{product_id:9,case_size_lb:25}});
  const intake={customerId:4,customerPo:'000123',documentId:6,lines:[line,{...line,include:false}]};
  const context=vm.createContext({FLDashboard:{ready:Promise.resolve(true),writesEnabled:true},
    FLReceipts:{page:(page,params)=>({page,params})},location:{assign:value=>visited.push(value)},
    state:{soIntake:intake},ERIntake:logic,document:{getElementById:()=>({})},hideError(){},
    crypto:{randomUUID:()=> 'test-review'},sessionStorage:{setItem:(key,value)=>storage.set(key,value)},
    fetchSalesAPI:()=>{throw Error('Direct route called');}});
  vm.runInContext(code,context);
  await context.soApprove();assert.equal(visited.length,0);
  line.approved=true;await context.soApprove();
  assert.equal(visited[0].page,'office.html');
  const saved=JSON.parse(storage.get('fl-reviewed-po'));
  assert.equal(visited[0].params.review,saved.review);
  const request=office.build('approve_so',saved.payload);
  assert.equal(request.path,'/sales/orders/extract/approve/prepare');
  assert.equal(request.body.customer_po,'000123');
  assert.deepEqual(request.body.lines,[logic.soApproveLinePayload(line)]);
});
