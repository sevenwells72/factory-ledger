const {test}=require('node:test');
const assert=require('node:assert/strict'),fs=require('node:fs'),vm=require('node:vm');
const source=fs.readFileSync('dashboard/entry.js','utf8');
const flush=async()=>{for(let i=0;i<4;i++)await new Promise(resolve=>setImmediate(resolve));};
class Element{
  constructor(tag,text=''){this.tag=tag;this.textContent=String(text??'');this.children=[];this.parent=null;this.dataset={};this.value='';this.hidden=false;this.disabled=false;this.type='';this.required=false;this.checked=false;this.events={};}
  append(child){child.parent=this;this.children.push(child);}
  replaceChildren(...children){this.children.forEach(child=>child.parent=null);this.children=[];children.forEach(child=>this.append(child));}
  remove(){if(this.parent)this.parent.children=this.parent.children.filter(child=>child!==this);this.parent=null;}
  get parentElement(){return this.parent;}
  get isConnected(){return this.root||!!this.parent?.isConnected;}
  setAttribute(name,value){this[name]=value;}
  addEventListener(name,callback){this.events[name]=callback;}
  querySelectorAll(){return descendants(this).filter(node=>['input','select','textarea','button'].includes(node.tag));}
  scrollIntoView(){}
}
const descendants=root=>[root,...root.children.flatMap(descendants)];
const plain=value=>JSON.parse(JSON.stringify(value));
async function harness(action='ship',language='en',{role='floor',carry=null,receiveMatching=null,packingDayAvailable=false}={}){const dispatched=[];
  const root=new Element('document');root.root=true;
  for(const id of ['content','resolution','notice','language','sign-out']){const node=new Element('div');node.id=id;root.append(node);}
  const find=(predicate,scope=root)=>descendants(scope).find(predicate),all=(predicate,scope=root)=>descendants(scope).filter(predicate),byId=id=>find(node=>node.id===id);
  const tickets=[],requests=[],failures=[],uploads=[],timers=new Map(),delays=[];let nextTimer=0,resolver=null;
  const lots=[{lot_id:11,lot_code:'OPEN261014-P1561',available_lb:50},{lot_id:12,lot_code:'PACK261019-001',available_lb:80}];
  let stock=async()=>({product_id:1561,product:'Classic Granola',lots});
  const order={order_id:5,order_number:'SO-PILOT',lines:[{line_id:101,product_id:1561,product:'Classic Granola',remaining_lb:60,line_status:'open'},{line_id:102,product_id:9,product:'Pallet',remaining_lb:0,is_service:true,line_status:'open'},{line_id:103,product_id:1561,product:'Cancelled',remaining_lb:10,line_status:'cancelled'},{line_id:104,product_id:1561,product:'Fulfilled',remaining_lb:0,line_status:'fulfilled'}]};
  const labelled=new Set(),events={};const label=(node,value)=>{node.textContent=String(value??'');if(value?.en!==undefined){node.labels=[value.en,value.es];labelled.add(node);}else{delete node.labels;labelled.delete(node);}return node;};
  const shared=require('../dashboard/ledger-ui.js');
  const ui={problem:value=>Error(String(value)),lang:language,correctionReasons:shared.correctionReasons,adjustReasons:shared.adjustReasons,adjustNoteRequired:shared.adjustNoteRequired,orderDestination:shared.orderDestination,noteRequiredReasons:shared.noteRequiredReasons,session:{actor:{role}},async upload(file,kind){const attached={attachment_id:88,kind};uploads.push({file,kind,attached});return attached;},formatNumber:require('../dashboard/ledger-ui.js').formatNumber,bind(){},ready:Promise.resolve(true),setText:label,relabel(){for(const node of labelled)if(node.isConnected)node.textContent=node.labels[ui.lang==='es'?1:0];},t:(en,es)=>Object.assign(new String(ui.lang==='es'?es:en),{en,es}),el(tag,text,parent){const node=label(new Element(tag),text);parent?.append(node);return node;},failure(error){failures.push(error.message);},
    async request(path,body,options){if(path==='/entry/lots?rules_only=true')return {no_stock_by_hand:false,packing_day_available:packingDayAvailable};requests.push({path,body,options});if(path==='/entry/lots?'+new URLSearchParams({product_id:'1561'}))return stock(path);if(path.startsWith('/entry/lots?'))return stock(path);if(path.startsWith('/entry/make-products?')){if(resolver)return resolver({kind:'make_product',query:new URLSearchParams(path.split('?')[1]).get('query')});return {products:[{id:1561,name:'make_product',label:'make_product',type:'batch',default_batch_lb:323}],has_more:false};}if(path==='/resolve'){if(resolver)return resolver(body);return {outcome:'match',match:{id:body.kind==='order'?5:body.kind==='customer'?7:body.kind==='supplier'?8:1561,label:body.kind,type:body.kind==='product'?'ingredient':undefined,supplier_lot_required:body.kind==='product',case_size_lb:25}};}if(path.startsWith('/sales/orders/'))return order;if(path.startsWith('/ship/lots?'))return stock(path);throw Error('Unexpected request '+path);},
    ticketCard(host,path,body,options){const ticket={host,path,body:plain(body),options};tickets.push(ticket);return {invalidate(){ticket.invalidated=true;}};}
  };
  if(receiveMatching)ui.receiveMatching=receiveMatching;
  vm.runInNewContext(fs.readFileSync('dashboard/make-formula.js','utf8'),{window:{FLLedger:ui}});
  vm.runInNewContext(source,{setTimeout(callback,ms){const id=++nextTimer;timers.set(id,callback);delays.push(ms);return id;},clearTimeout(id){timers.delete(id);},FLLedger:ui,FLDashboard:{writesEnabled:true},URL,URLSearchParams,location:{search:'?action='+action,href:'https://example.test/entry.html?action='+action},history:{replaceState(){}},sessionStorage:{getItem(){return carry?JSON.stringify(carry):null;},removeItem(){carry=null;}},document:{getElementById:byId,dispatchEvent(event){dispatched.push(event.type);return true;}},Event:class{constructor(type){this.type=type;}},window:{addEventListener(name,callback){events[name]=callback;}}});await flush();
  const shipMode=find(node=>node.name==='ship_mode');if(shipMode){shipMode.value='order';find(node=>node.name==='paper_type').value='bol';}
  const field=(name,scope=root)=>find(node=>node.name===name,scope),button=(text,scope=root)=>find(node=>node.tag==='button'&&node.textContent===text,scope);
  async function pick(name){const scope=find(node=>node.dataset.picker===name);find(node=>node.tag==='input',scope).value=name;await find(node=>node.tag==='button',scope).onclick();find(node=>node.className==='picker-options',scope).children[0].onclick();if(name==='supplier')field('supplier_lot_code').value='SUP-LOT-123';await flush();}
  function submit(){byId('entry-form').onsubmit({preventDefault(){}});}
  async function standalone(){field('paper_type').value='bol';field('ship_mode').value='standalone';field('ship_mode').onchange();await pick('customer');await pick('ship_product');field('quantity_lb').value='40';field('order_reference').value='PO-100';field('bol_reference').value='BOL-1';}
  function manual(scope){const mode=field('shipment_lot_mode',scope);mode.value='manual';mode.onchange();return scope;}
  function selectLot(id,quantity,scope){const select=field('shipment_lot_id',scope);select.value=String(id);select.onchange();field('shipment_lot_quantity',scope).value=String(quantity);}
  return {dispatched,root,find,all,byId,field,button,pick,switchLanguage(lang){ui.lang=lang;events['ledger-language']();},submit,standalone,manual,selectLot,tickets,requests,failures,uploads,timers,delays,async runTimers(){const pending=[...timers.values()];timers.clear();pending.forEach(callback=>callback());await flush();},setResolver(fn){resolver=fn;},setUpload(fn){ui.upload=fn;},order,lots,setStock(fn){stock=fn;}};
}
for(const action of ['receive','make','pack'])test(`${action} optional note is sent verbatim with its draft`,async()=>{
  const h=await harness(action);if(action==='pack'){await h.pick('source');await h.pick('target');}else await h.pick('product');if(action==='receive')await h.pick('supplier');
  const note=h.field('note');assert.equal(note.tag,'textarea');assert.equal(note.required,false);assert.equal(note.maxLength,2000);note.value='Keep for Wednesday <sample>.';h.submit();
  assert.equal(h.tickets[0].body.note,note.value);assert.deepEqual(h.failures,[]);
});
test('make asks for pans and sends a formula-driven draft request',async()=>{
  const h=await harness('make');await h.pick('product');const pans=h.field('batches');
  assert.equal(String(h.find(node=>node.children.includes(pans)).textContent),'Number of pans');assert.equal(pans.min,'1');
  assert.equal(h.button('Choose a different ingredient lot'),undefined);
  pans.value='3';h.submit();assert.deepEqual(h.failures,[]);const body=h.tickets[0].body;
  assert.equal(body.batches,3);assert.equal(body.formula_entry,true);assert.deepEqual(body.ingredient_lines,[]);assert.equal('ingredient_lots' in body,false);
});
test('make substitution reason comes from the fixed list and Other needs a note',async()=>{
  const h=await harness('make');await h.pick('product');h.button('Add substitution').onclick();for(const name of ['original','substitute','substitute-lot'])await h.pick(name);
  const reason=h.field('substitution_reason');assert.equal(reason.value,'substituted');
  assert.deepEqual(reason.children.slice(1).map(o=>o.value),['out_of_stock','not_used','substituted','quality_problem','owner_instruction','other']);
  reason.value='other';h.submit();assert.equal(h.tickets.length,0);assert.match(h.failures[0],/note/i);
  h.field('substitution_note').value='Supplier swap approved';h.submit();
  assert.deepEqual(h.tickets[0].body.substitutions,[{ingredient_product_id:1561,substitute_product_id:1561,lot_id:11,reason_code:'other',note:'Supplier swap approved'}]);
});
test('blank optional note is omitted from receive request',async()=>{const h=await harness('receive');await h.pick('product');await h.pick('supplier');h.submit();assert.equal('note' in h.tickets[0].body,false);});
test('the Ship form calls the suggestion Suggested lots and says what it follows, in both languages (issue 490)',()=>{
  const source=fs.readFileSync('dashboard/entry.js','utf8');
  assert.ok(source.includes("['fifo','Suggested lots','Lotes sugeridos']"));
  assert.ok(source.includes('those made on the pallet label dates first when every pallet has a date, otherwise the oldest first'));
  assert.ok(source.includes('primero los hechos en las fechas de las etiquetas de las tarimas cuando cada tarima tiene fecha; si no, los más antiguos primero'));
  assert.ok(source.includes('or switch back to Suggested lots.')&&source.includes('o vuelve a Lotes sugeridos.'));
  for(const old of ['Suggested FIFO (oldest first)','FIFO is the default','FIFO es la opción predeterminada','switch back to Suggested FIFO','vuelve a FIFO sugerido'])assert.equal(source.includes(old),false,old);
});
for(const language of ['en','es'])test(`standalone defaults to FIFO, exposes available lots and sends the actual chosen lot in ${language}`,async()=>{
  const h=await harness('ship',language);await h.standalone();const scope=h.find(node=>node.dataset.shipLots==='1561');
  assert.equal(h.field('shipment_lot_mode').value,'fifo');h.submit();assert.equal('lot_allocations' in h.tickets[0].body,false);h.tickets[0].options.onEdit();
  h.manual(scope);assert.equal(h.field('shipment_lot_id',scope).value,'11');assert.equal(h.field('shipment_lot_quantity',scope).value,'');
  const option=h.find(node=>node.tag==='option'&&node.value==='12',scope);assert.match(option.textContent,/PACK261019-001.*80 lb/);
  h.selectLot(12,40,scope);assert.equal(h.field('shipment_lot_quantity',scope).max,'80');assert.match(h.find(node=>node.dataset.selectedShipLot!==undefined,scope).children[0].textContent,/PACK261019-001.*80 lb/);h.submit();
  assert.deepEqual(h.tickets.at(-1).body.lot_allocations,[{lot_id:12,quantity_lb:40}]);assert.deepEqual(h.failures,[]);
});
test('manual shipping can split quantities across lots and restore default FIFO',async()=>{
  const h=await harness();await h.standalone();h.field('quantity_lb').value='70';const scope=h.manual(h.find(node=>node.dataset.shipLots));
  assert.equal(h.field('shipment_lot_quantity',scope).value,'');h.selectLot(11,50,scope);h.button('Add another shipped lot',scope).onclick();h.all(node=>node.name==='shipment_lot_quantity',scope)[1].value='20';h.submit();
  assert.deepEqual(h.tickets[0].body.lot_allocations,[{lot_id:11,quantity_lb:50},{lot_id:12,quantity_lb:20}]);h.tickets[0].options.onEdit();
  h.field('shipment_lot_mode').value='fifo';h.field('shipment_lot_mode').onchange();h.submit();assert.equal('lot_allocations' in h.tickets.at(-1).body,false);
});
for(const [name,mutate,message] of [
  ['total mismatch',h=>h.field('shipment_lot_quantity').value='20',/add up/],
  ['over available quantity',h=>{h.field('quantity_lb').value='51';h.field('shipment_lot_quantity').value='51';},/fewer pounds available.*Check the lot label/],
  ['zero quantity',h=>h.field('shipment_lot_quantity').value='0',/positive/],
  ['duplicate lot',h=>{h.button('Add another shipped lot').onclick();const fields=h.all(node=>node.name==='shipment_lot_id');fields[1].value='11';fields[1].onchange();const qty=h.all(node=>node.name==='shipment_lot_quantity');qty[0].value='20';qty[1].value='20';},/once/],
  ['empty lot selection',h=>h.button('Remove shipped lot').onclick(),/positive/],
])test(`manual shipping refuses ${name} before preparing a draft`,async()=>{const h=await harness();await h.standalone();h.manual(h.find(node=>node.dataset.shipLots));mutate(h);h.submit();assert.equal(h.tickets.length,0);assert.match(h.failures.at(-1),message);});
test('ship-all preserves its default API path; manual choice expands remaining physical and service lines',async()=>{
  const h=await harness();await h.pick('order');h.button('Fill all remaining quantities').onclick();h.submit();assert.equal(h.tickets[0].body.ship_all,true);assert.equal('lines' in h.tickets[0].body,false);h.tickets[0].options.onEdit();
  assert.equal(h.all(node=>node.dataset.shipLots).length,1,'cancelled, fulfilled and service lines do not get lot selectors');
  const stock=h.requests.find(request=>request.path.startsWith('/ship/lots?'));assert.equal(new URL('https://local'+stock.path).searchParams.get('line_id'),'101');
  const scope=h.manual(h.find(node=>node.dataset.shipLots));h.selectLot(12,60,scope);h.submit();
  assert.equal(h.tickets.at(-1).path,'/sales/orders/5/ship/prepare');assert.deepEqual(h.tickets.at(-1).body.lines,[{line_id:101,quantity_lb:60,lot_allocations:[{lot_id:12,quantity_lb:60}]},{line_id:102,quantity_lb:0}]);assert.equal(h.tickets.at(-1).body.ship_all,false);
});
test('partial order shipment supplies allocations only for the selected line',async()=>{
  const h=await harness();await h.pick('order');const scope=h.find(node=>node.dataset.shipLots),qty=h.find(node=>node.tag==='input'&&node.dataset.lineId===101);qty.value='30';h.manual(scope);h.selectLot(12,30,scope);h.submit();
  assert.deepEqual(h.tickets[0].body.lines,[{line_id:101,quantity_lb:30,lot_allocations:[{lot_id:12,quantity_lb:30}]}]);assert.deepEqual(h.failures,[]);
});
test('failed stock read blocks manual selection, allows FIFO and can be retried',async()=>{
  const h=await harness();h.setStock(async()=>{throw Error('offline');});await h.standalone();h.manual(h.find(node=>node.dataset.shipLots));h.submit();assert.equal(h.tickets.length,0);assert.match(h.failures.at(-1),/Load the available/);
  h.field('shipment_lot_mode').value='fifo';h.field('shipment_lot_mode').onchange();h.submit();assert.equal('lot_allocations' in h.tickets[0].body,false);h.tickets[0].options.onEdit();
  h.setStock(async()=>({lots:h.lots}));await h.button('Retry available lots').onclick();h.manual(h.find(node=>node.dataset.shipLots));h.selectLot(12,40,h.find(node=>node.dataset.shipLots));h.submit();assert.equal(h.tickets.at(-1).body.lot_allocations[0].lot_id,12);
});
test('changing the selected product discards previous manual lot choices',async()=>{
  const h=await harness();await h.standalone();h.manual(h.find(node=>node.dataset.shipLots));h.selectLot(12,40,h.find(node=>node.dataset.shipLots));
  const picker=h.find(node=>node.dataset.picker==='ship_product'),input=h.find(node=>node.tag==='input',picker);input.value='Different';input.oninput();assert.equal(h.find(node=>node.dataset.shipLots),undefined);await h.pick('ship_product');assert.equal(h.field('shipment_lot_mode').value,'fifo');h.submit();assert.equal('lot_allocations' in h.tickets[0].body,false);
});
test('late stock response for a removed product never restores its lot selector',async()=>{
  const h=await harness();let resolve;h.setStock(()=>new Promise(done=>resolve=done));await h.standalone();const picker=h.find(node=>node.dataset.picker==='ship_product'),input=h.find(node=>node.tag==='input',picker);input.value='Different';input.oninput();resolve({lots:h.lots});await flush();assert.equal(h.find(node=>node.dataset.shipLots),undefined);assert.deepEqual(h.failures,[]);
});

test('FIFO and other shipment modes keep hidden manual controls disabled, including after busy state',async()=>{
  const h=await harness();await h.standalone();const scope=h.manual(h.find(node=>node.dataset.shipLots));h.field('shipment_lot_quantity',scope).value='999';
  h.field('shipment_lot_mode',scope).value='fifo';h.field('shipment_lot_mode',scope).onchange();assert.equal(h.field('shipment_lot_quantity',scope).disabled,true);h.submit();h.tickets[0].options.onBusy(false);assert.equal(h.field('shipment_lot_quantity',scope).disabled,true);h.tickets[0].options.onEdit();
  h.manual(scope);h.field('ship_mode').value='order';h.field('ship_mode').onchange();assert.equal(h.field('shipment_lot_quantity',scope).disabled,true);assert.equal(h.field('shipment_lot_mode',scope).disabled,true);
  h.field('ship_mode').value='standalone';h.field('ship_mode').onchange();assert.equal(h.field('shipment_lot_quantity',scope).disabled,false);
});

test('manual lots require a deliberate quantity rather than guessing reserved-stock preference',async()=>{
  const h=await harness();await h.pick('order');h.button('Fill all remaining quantities').onclick();const scope=h.manual(h.find(node=>node.dataset.shipLots));assert.equal(h.field('shipment_lot_quantity',scope).value,'');h.submit();assert.equal(h.tickets.length,0);assert.match(h.failures.at(-1),/Type the lb shipped from each chosen lot \(total 60 lb\)/);
  assert.equal(h.all(node=>node.dataset.lineId!==undefined).every(node=>node.tag==='input'),true);
});

test('standalone product and total quantity precede actual lot choices',async()=>{
  const h=await harness();await h.standalone();const nodes=descendants(h.root),product=h.find(node=>node.dataset.picker==='ship_product'),quantity=h.field('quantity_lb'),lots=h.find(node=>node.dataset.shipLots);assert.ok(nodes.indexOf(product)<nodes.indexOf(quantity));assert.ok(nodes.indexOf(quantity)<nodes.indexOf(lots));
});

test('fill-remaining fills editable boxes; shipping less than remaining sends only the typed lines (9 of 10 cases)',async()=>{
  const h=await harness();h.order.lines[0].remaining_lb=250;h.order.lines[0].case_size_lb=25;await h.pick('order');
  const qty=h.find(node=>node.tag==='input'&&node.dataset.lineId===101),cases=h.find(node=>node.dataset.shipCases==='101');
  assert.match(cases.textContent,/^10 cases remaining \(25 lb each\)/);assert.equal(h.find(node=>node.name==='ship_all'),undefined,'the ship-all checkbox is gone');
  h.button('Fill all remaining quantities').onclick();assert.equal(qty.value,'250');assert.match(cases.textContent,/shipping 10 cases/);
  qty.value='225';qty.oninput();assert.match(cases.textContent,/10 cases remaining · shipping 9 cases/);h.submit();
  assert.equal(h.tickets[0].body.ship_all,false);assert.deepEqual(h.tickets[0].body.lines,[{line_id:101,quantity_lb:225},{line_id:102,quantity_lb:0}]);assert.deepEqual(h.failures,[]);
});
test('typing every remaining quantity by hand is the same as ship-all',async()=>{
  const h=await harness();await h.pick('order');h.find(node=>node.tag==='input'&&node.dataset.lineId===101).value='60';h.find(node=>node.tag==='input'&&node.dataset.lineId===102).value='0';h.submit();
  assert.equal(h.tickets[0].body.ship_all,true);assert.equal('lines' in h.tickets[0].body,false);
});
test('a shipped-lot row left blank is ignored when another lot carries the lb',async()=>{
  const h=await harness();await h.standalone();const scope=h.manual(h.find(node=>node.dataset.shipLots));h.selectLot(12,40,scope);h.button('Add another shipped lot',scope).onclick();
  assert.equal(h.all(node=>node.name==='shipment_lot_quantity',scope)[1].value,'');h.submit();
  assert.deepEqual(h.failures,[]);assert.deepEqual(h.tickets[0].body.lot_allocations,[{lot_id:12,quantity_lb:40}]);
});
test('a lot total that does not add up names both amounts',async()=>{
  const h=await harness();await h.standalone();const scope=h.manual(h.find(node=>node.dataset.shipLots));h.selectLot(12,30,scope);h.submit();
  assert.equal(h.tickets.length,0);assert.match(h.failures.at(-1),/lots add up to 30 lb, shipping 40 lb/);
});
test('sales order and ship-all choice precede its line and lot controls',async()=>{
  const h=await harness();await h.pick('order');const nodes=descendants(h.root),order=h.find(node=>node.dataset.picker==='order'),all=h.find(node=>node.dataset.fillRemaining!==undefined),lots=h.find(node=>node.dataset.shipLots);assert.ok(nodes.indexOf(order)<nodes.indexOf(all));assert.ok(nodes.indexOf(all)<nodes.indexOf(lots));
});

for(const language of ['en','es'])test(`live search waits for two characters, debounces, and keeps Enter working in ${language}`,async()=>{
  const h=await harness('receive',language),scope=h.find(node=>node.dataset.picker==='product'),input=h.find(node=>node.tag==='input',scope);
  input.value='O';input.oninput();await h.runTimers();assert.equal(h.requests.length,0);
  input.value='Oa';input.oninput();input.value='Oats';input.oninput();assert.equal(h.timers.size,1);await h.runTimers();assert.equal(h.requests.length,1);assert.equal(h.requests[0].body.query,'Oats');assert.equal(h.requests[0].options.background,true);
  input.value='Su';input.oninput();input.onkeydown({key:'Enter',preventDefault(){}});await flush();assert.equal(h.timers.size,0);assert.equal(h.requests.at(-1).body.query,'Su');
});
test('typing clears stale selection and leaves Search available after an abandoned response',async()=>{
  const h=await harness('receive'),scope=h.find(node=>node.dataset.picker==='product'),input=h.find(node=>node.tag==='input',scope),search=h.find(node=>node.tag==='button',scope);let finish;h.setResolver(()=>new Promise(resolve=>finish=resolve));
  input.value='Oats';const pending=search.onclick();assert.equal(search.disabled,true);input.value='O';input.oninput();finish({outcome:'match',match:{id:1,label:'old'}});await pending;assert.equal(search.disabled,false);assert.equal(h.find(node=>node.className==='picker-options',scope).children.length,0);
});
for(const language of ['en','es'])test(`Regular products are first and extra-kosher options carry a distinct tag in ${language}`,async()=>{
  const h=await harness('receive',language);h.setResolver(()=>({outcome:'ambiguous',candidates:[{id:2,label:'Granola SS Classic 25 EXTRA-KOSHER',kosher_tier:'extra_kosher'},{id:1,label:'Granola Classic 25 Regular',kosher_tier:'regular'}]}));
  const scope=h.find(node=>node.dataset.picker==='product');h.find(node=>node.tag==='input',scope).value='Granola Classic 25';await h.find(node=>node.tag==='button',scope).onclick();const options=h.find(node=>node.className==='picker-options',scope).children;assert.match(options[0].textContent,/Regular/);assert.equal(options[1].children[0].className,'tier-tag');assert.equal(options[1].children[0].textContent,'EXTRA-KOSHER');
});
for(const action of ['receive','ship'])test(`${action} form photo passes the existing evidence kind and attachment into the draft`,async()=>{
  const h=await harness(action);if(action==='ship')await h.standalone();else{await h.pick('product');await h.pick('supplier');}
  const photo=h.field('entry_photo');assert.equal(photo.accept,'image/jpeg,image/png,image/webp');photo.files=[{name:'tag.png'}];await photo.onchange();h.submit();assert.equal(h.uploads[0].kind,'bol');assert.deepEqual(plain(h.tickets[0].options.initialAttachment),{attachment_id:88,kind:'bol'});assert.equal(h.tickets[0].options.photoKind,'bol');assert.equal('entry_photo' in h.tickets[0].body,false);
});
test('Cancel discards the draft and returns an empty entry form',async()=>{
  const h=await harness('receive');await h.pick('product');await h.pick('supplier');h.field('bol_reference').value='OLD-BOL';h.submit();h.tickets[0].options.onCancel();assert.equal(h.tickets[0].invalidated,true);assert.equal(h.field('bol_reference').value,'');assert.equal(h.byId('entry-form').hidden,false);
});
for(const role of ['floor','office','owner'])test(`Owner backfill visibility respects ${role} role`,async()=>{
  const h=await harness('receive','en',{role}),backfill=h.field('backfill');assert.equal(backfill.parent.hidden,role!=='owner');assert.equal(backfill.disabled,role!=='owner');await h.pick('product');await h.pick('supplier');h.submit();assert.equal('backfill' in h.tickets[0].body,role==='owner');h.tickets[0].options.onBusy(false);assert.equal(backfill.disabled,role!=='owner');
});
test('Adjust product-name search shows exact full lots; Found known lot fills only its code',async()=>{
  for(const action of ['adjust','found']){const h=await harness(action);h.setStock(async()=>({lots:[{id:11,lot_id:11,lot_code:'OATS-001',product_id:1561,product_name:'Oats',available_lb:12}]}));if(action==='found')await h.pick('product');const scope=h.find(node=>node.dataset.picker===(action==='found'?'known_lot':'lot'));h.find(node=>node.tag==='input',scope).value='oats';await h.find(node=>node.tag==='button',scope).onclick();const choice=h.find(node=>node.className==='picker-options',scope).children[0];assert.match(choice.textContent,/OATS-001.*Oats.*12 lb/);choice.onclick();assert.equal(new URL('https://local'+h.requests.at(-1).path).searchParams.get('include_empty'),'true');if(action==='found')assert.equal(h.field('lot_code').value,'OATS-001');else{h.submit();assert.equal(h.tickets[0].body.lot_id,11);}}
});
test('Pack batch search and recent lot selection pin the chosen lot but add no tag confirmation',async()=>{
  const h=await harness('pack');h.setStock(async()=>({lots:[{id:21,lot_id:21,lot_code:'BATCH-TODAY',available_lb:323},{id:20,lot_id:20,lot_code:'BATCH-OLD',available_lb:300}]}));await h.pick('source');assert.equal(h.requests.find(r=>r.path==='/resolve').body.context.product_type,'pack_source');const recent=h.all(node=>node.dataset.recentLot);assert.equal(recent[0].dataset.recentLot,'21');recent[0].onclick();await h.pick('target');h.field('cases').value='4';h.submit();assert.deepEqual(h.tickets[0].body.lot_allocations,[{lot_id:21,quantity_lb:100}]);assert.equal('lot_confirmations' in h.tickets[0].body,false);h.tickets[0].options.onEdit();h.button('Use suggested FIFO (oldest first)').onclick();h.submit();assert.equal('lot_allocations' in h.tickets.at(-1).body,false);
});

for(const language of ['en','es'])test(`Crumb bag mode keeps the Output lot field; pouches use the packing date in ${language}`,async()=>{
  const h=await harness('pack',language,{packingDayAvailable:true});await h.pick('source');
  h.setResolver(async()=>({outcome:'match',match:{id:9,label:'Graham Crumbs 10 LB',name:'Graham Crumbs 10 LB',type:'finished',case_size_lb:10}}));await h.pick('target');
  const output=h.field('target_lot_code'),bags=h.find(node=>node.type==='checkbox'&&node.parent.textContent===({en:'Count emptied 50 lb bags by delivery',es:'Contar bolsas vaciadas de 50 lb por entrega'})[language]);
  assert.equal(bags.checked,true);assert.equal(output.disabled,false);assert.equal(output.parent.hidden,false);
  assert.equal(h.find(node=>node.textContent===({en:'The lot is the packing date. List all baking dates or deliveries below.',es:'El lote es la fecha de empaque. Agrega todas las fechas de horneado o entregas abajo.'})[language]).hidden,true);
  h.button(language==='en'?'Add a source lot (baking date or delivery)':'Agregar un lote de origen (fecha de horneado o entrega)').onclick();await h.pick('allocation-lot');
  h.find(node=>node.tag==='input'&&node.parent.tag==='label'&&node.parent.textContent===({en:'50 lb bags emptied from this delivery',es:'Bolsas de 50 lb vaciadas de esta entrega'})[language]).value='2';
  output.value='CASE-STAMP-TEST';h.field('cases').value='9';h.submit();
  assert.deepEqual(h.failures,[]);assert.equal(h.tickets[0].body.target_lot_code,'CASE-STAMP-TEST');assert.equal(h.tickets[0].body.emptied_bags[0].bags,2);
  const hint=h.find(node=>node.textContent===({en:'Enter 0 for a partly used bag. This links the delivery without taking pounds. Count the bag when empty. Untick for the usual pounds entry.',es:'Escribe 0 si usaste parte de una bolsa. Así se vincula la entrega sin descontar libras. Cuenta la bolsa cuando se vacíe. Quita la marca para ingresar libras como antes.'})[language]);
  assert.equal(hint.hidden,false);const siblings=bags.parent.parent.children;assert.equal(siblings.indexOf(hint),siblings.indexOf(bags.parent)+1);
  h.tickets[0].options.onEdit();
  const count=h.find(node=>node.tag==='input'&&node.min==='0'&&node.required&&node.value==='2');
  count.value='0';h.submit();assert.equal(h.tickets.at(-1).body.emptied_bags[0].bags,0);
  h.tickets.at(-1).options.onEdit();bags.checked=false;bags.onchange();
  assert.equal(hint.hidden,false);assert.equal(output.disabled,false);
  h.button(language==='en'?'Add a source lot (baking date or delivery)':'Agregar un lote de origen (fecha de horneado o entrega)').onclick();await h.pick('allocation-lot');
  h.find(node=>node.tag==='input'&&node.parent.tag==='label'&&node.parent.textContent===({en:'lb from this lot (optional)',es:'lb de este lote (opcional)'})[language]).value='10';
  h.field('cases').value='1';h.submit();assert.equal('emptied_bags' in h.tickets.at(-1).body,false);assert.equal(h.tickets.at(-1).body.lot_allocations[0].quantity_lb,10);
  h.tickets.at(-1).options.onEdit();
  h.setResolver(async()=>({outcome:'match',match:{id:10,label:'Example Pouch 12x10 OZ',name:'Example Pouch 12x10 OZ',type:'finished',case_size_lb:7.5}}));await h.pick('target');
  assert.equal(output.disabled,true);assert.equal(output.parent.hidden,true);assert.equal(hint.hidden,true);h.submit();assert.equal('target_lot_code' in h.tickets.at(-1).body,false);
});

test('a form photo upload finishing after changing entry type never leaks into the new form',async()=>{
  const h=await harness('receive');let finish;h.setUpload(()=>new Promise(resolve=>finish=resolve));const photo=h.field('entry_photo');photo.files=[{name:'old-tag.png'}];const pending=photo.onchange();h.byId('entry-action').value='ship';await h.byId('entry-action').onchange();h.byId('entry-action').value='receive';await h.byId('entry-action').onchange();finish({attachment_id:99});await pending;await h.pick('product');await h.pick('supplier');h.submit();assert.equal(h.tickets[0].options.initialAttachment,null);
});
// Coconut batch yield rule (migration 110, owner decision 2026-12-10 b): the box shows only when
// the server says the batch product follows the rule, is ticked by default, and its state is sent.
test('Pack "This finishes the batch" box: hidden and not sent for other products, ticked by default for a coconut batch, sent ticked or unticked',async()=>{
  const h=await harness('pack'),lots=[{lot_id:21,lot_code:'BATCH-TODAY',available_lb:323}];
  const box=()=>h.find(node=>node.dataset.finishBatch!==undefined),input=()=>h.field('finishes_batch');
  const fill=async()=>{h.find(node=>node.dataset.recentLot==='21').onclick();await h.pick('target');h.field('cases').value='4';h.submit();return h.tickets.at(-1).body;};
  h.setStock(async()=>({lots}));await h.pick('source');assert.equal(box().hidden,true);
  assert.equal('finishes_batch' in await fill(),false);
  h.tickets.at(-1).options.onEdit();h.setStock(async()=>({lots,finishes_batch_applies:true}));await h.pick('source');
  assert.equal(box().hidden,false);assert.equal(input().type,'checkbox');assert.equal(input().checked,true);
  assert.equal(h.all(node=>node.textContent==='This finishes the batch').length,1);
  let body=await fill();assert.equal(body.finishes_batch,true);assert.deepEqual(body.lot_allocations,[{lot_id:21,quantity_lb:100}]);
  h.tickets.at(-1).options.onEdit();input().checked=false;input().onchange();h.submit();assert.equal(h.tickets.at(-1).body.finishes_batch,false);
  h.tickets.at(-1).options.onEdit();await h.pick('source');assert.equal(input().checked,true);   // a new batch choice starts ticked again
  h.setStock(async()=>({lots}));await h.pick('source');assert.equal(box().hidden,true);await h.pick('target');h.field('cases').value='4';h.submit();assert.equal('finishes_batch' in h.tickets.at(-1).body,false);
  assert.deepEqual(h.failures,[]);
});

// Pack form tidy-up (owner list 2026-12-15): open batches first, finished ones named, box beside its words, Cancel keeps the form.
for(const language of ['en','es'])test(`Pack recent batches list open ones first and name the finished ones in ${language}`,async()=>{
  const es=language==='es',h=await harness('pack',language);
  h.setStock(async()=>({finishes_batch_applies:true,lots:[{lot_id:30,lot_code:'DEC 15',available_lb:0},{lot_id:29,lot_code:'DEC 14',available_lb:-10},{lot_id:28,lot_code:'DEC 12',available_lb:728.36},{lot_id:27,lot_code:'DEC 10',available_lb:0.001,on_hold:true},{lot_id:26,lot_code:'DEC 09',available_lb:5}]}));
  await h.pick('source');const rows=h.all(node=>node.dataset.recentLot);
  assert.deepEqual(rows.map(r=>r.dataset.recentLot),['28','26','30','29','27']);
  assert.deepEqual(rows.map(r=>r.dataset.finishedBatch!==undefined),[false,false,true,false,true]);
  assert.match(rows[2].textContent,es?/DEC 15 · 0 lb · Terminado$/:/DEC 15 · 0 lb · Finished$/);
  assert.match(rows[3].textContent,/DEC 14 · -10 lb$/);                     // below zero is not "finished"
  assert.match(rows[4].textContent,es?/Terminado · RETENIDO$/:/Finished · ON HOLD$/);
  h.switchLanguage(es?'en':'es');assert.match(rows[2].textContent,es?/Finished$/:/Terminado$/);
  // A finished batch can still be named, and is sent exactly as before.
  rows[2].onclick();await h.pick('target');h.field('cases').value='4';h.submit();assert.deepEqual(h.tickets[0].body.lot_allocations,[{lot_id:30,quantity_lb:100}]);assert.deepEqual(h.failures,[]);
});
test('Pack recent batches: an open batch is never pushed off the list of eight by newer finished ones',async()=>{
  const h=await harness('pack');h.setStock(async()=>({finishes_batch_applies:true,lots:[...Array.from({length:9},(_,i)=>({lot_id:50-i,lot_code:'DONE-'+i,available_lb:0})),{lot_id:7,lot_code:'OPEN',available_lb:360}]}));
  await h.pick('source');const rows=h.all(node=>node.dataset.recentLot);assert.equal(rows.length,8);assert.equal(rows[0].dataset.recentLot,'7');
});
test('Pack "This finishes the batch" box sits on one line with its words',async()=>{
  const h=await harness('pack');h.setStock(async()=>({lots:h.lots,finishes_batch_applies:true}));await h.pick('source');assert.equal(h.field('finishes_batch').parentElement.className,'check');
});
test('Cancel on a Pack draft brings the filled-in form back and records nothing',async()=>{
  const h=await harness('pack');h.setStock(async()=>({lots:[{lot_id:21,lot_code:'BATCH-TODAY',available_lb:323}],finishes_batch_applies:true}));
  await h.pick('source');h.find(node=>node.dataset.recentLot==='21').onclick();await h.pick('target');h.field('cases').value='4';h.field('note').value='Second shift';h.field('finishes_batch').checked=false;h.submit();
  const first=h.tickets[0],form=h.byId('entry-form');assert.equal(form.hidden,true);first.options.onCancel();
  assert.equal(h.byId('entry-form'),form);assert.equal(form.hidden,false);assert.equal(first.invalidated,true);assert.equal(h.field('cases').value,'4');assert.equal(h.field('note').value,'Second shift');
  h.submit();assert.deepEqual(h.tickets[1].body,first.body);assert.equal(h.tickets.length,2);assert.deepEqual(h.failures,[]);
});

// PR 269 lot list + coconut rule (owner 2026-12-14): batches listed with blank pounds still send the box.
test('Pack "This finishes the batch" box is sent with a lot list whose pounds are blank',async()=>{
  const h=await harness('pack'),input=()=>h.field('finishes_batch');
  h.setStock(async()=>({lots:h.lots,finishes_batch_applies:true}));await h.pick('source');await h.pick('target');h.field('cases').value='2';
  h.button('Add a source lot (baking date or delivery)').onclick();const [row]=h.all(node=>node.dataset.picker==='allocation-lot');
  h.find(node=>node.tag==='input',row).value='allocation-lot';await h.find(node=>node.tag==='button',row).onclick();h.find(node=>node.className==='picker-options',row).children[0].onclick();
  h.submit();let body=h.tickets.at(-1).body;assert.equal(body.source_lot_ids.length,1);assert.equal('lot_allocations' in body,false);assert.equal(body.finishes_batch,true);
  h.tickets.at(-1).options.onEdit();input().checked=false;input().onchange();h.submit();body=h.tickets.at(-1).body;
  assert.equal(body.source_lot_ids.length,1);assert.equal(body.finishes_batch,false);
  assert.deepEqual(h.failures,[]);
});
test('Pack lot lists ask for finished coconut batches too (pack_source); Adjust does not',async()=>{
  const h=await harness('pack');h.setStock(async()=>({lots:h.lots,finishes_batch_applies:true}));await h.pick('source');
  const recent=h.requests.filter(r=>r.path.startsWith('/entry/lots?')).at(-1);assert.equal(new URL('https://local'+recent.path).searchParams.get('pack_source'),'true');
  h.button('Add a source lot (baking date or delivery)').onclick();const [row]=h.all(node=>node.dataset.picker==='allocation-lot');
  h.find(node=>node.tag==='input',row).value='allocation-lot';await h.find(node=>node.tag==='button',row).onclick();
  const search=new URL('https://local'+h.requests.filter(r=>r.path.startsWith('/entry/lots?')).at(-1).path).searchParams;
  assert.equal(search.get('pack_source'),'true');assert.equal(search.get('include_empty'),'false');
  const a=await harness('adjust');a.setStock(async()=>({lots:a.lots}));const scope=a.find(node=>node.dataset.picker==='lot');a.find(node=>node.tag==='input',scope).value='oats';await a.find(node=>node.tag==='button',scope).onclick();
  assert.equal(new URL('https://local'+a.requests.at(-1).path).searchParams.get('pack_source'),null);
  assert.deepEqual(h.failures,[]);
});
test('Pack recent choice uses an explicit case-weight override and clears when the source changes',async()=>{
  const h=await harness('pack');h.setStock(async()=>({lots:[{lot_id:21,lot_code:'BATCH-TODAY',available_lb:323}]}));await h.pick('source');h.find(node=>node.dataset.recentLot==='21').onclick();await h.pick('target');h.field('cases').value='4';h.field('case_weight_lb').value='20';h.submit();assert.equal(h.tickets[0].body.case_weight_lb,20);assert.deepEqual(h.tickets[0].body.lot_allocations,[{lot_id:21,quantity_lb:80}]);h.tickets[0].options.onEdit();await h.pick('source');await h.pick('target');h.submit();assert.equal('lot_allocations' in h.tickets.at(-1).body,false);
});

for(const action of ['receive','ship'])test(`${action} draft replacement photo survives Edit/change/Prepare and Cancel clears it`,async()=>{
  const h=await harness(action);if(action==='ship')await h.standalone();else{await h.pick('product');await h.pick('supplier');}
  const photo=h.field('entry_photo');photo.files=[{name:'form-A.png'}];await photo.onchange();h.submit();const first=h.tickets[0],kind='bol';assert.deepEqual(plain(first.options.initialAttachment),{attachment_id:88,kind});first.options.onAttachment({attachment_id:89,kind});assert.ok(h.find(node=>node.textContent==='Photo attached'));first.options.onEdit();if(action==='ship')h.field('bol_reference').value='EDITED-BOL';else h.field('note').value='Edited note';h.byId('entry-form').events.input();first.options.onAttachment({attachment_id:99});h.submit();assert.deepEqual(plain(h.tickets[1].options.initialAttachment),{attachment_id:89,kind});assert.equal(h.uploads.length,1);h.tickets[1].options.onCancel();first.options.onAttachment({attachment_id:100});if(action==='ship')await h.standalone();else{await h.pick('product');await h.pick('supplier');}h.submit();assert.equal(h.tickets[2].options.initialAttachment,null);assert.equal(h.uploads.length,1);
});

for(const language of ['en','es'])test(`Receive allows BOL or lot-tag form photos and preserves the uploaded kind in ${language}`,async()=>{
  const h=await harness('receive',language);await h.pick('product');await h.pick('supplier');const type=h.field('entry_photo_kind');assert.equal(type.value,'bol');type.value='bol';type.onchange();const photo=h.field('entry_photo');photo.files=[{name:'delivery.png'}];await photo.onchange();h.submit();assert.equal(h.uploads[0].kind,'bol');assert.deepEqual(plain(h.tickets[0].options.initialAttachment),{attachment_id:88,kind:'bol'});assert.equal(h.tickets[0].options.photoKind,'bol');assert.equal('entry_photo_kind' in h.tickets[0].body,false);h.tickets[0].options.onEdit();h.tickets[0].options.onAttachment({attachment_id:100,kind:'lot_tag'});assert.equal(type.value,'bol','stale callback cannot change the edited form');
});
test('Receive reuploads the same attached image when its photo type changes and cannot prepare during upload',async()=>{
  const h=await harness('receive');await h.pick('product');await h.pick('supplier');let finish;const uploads=[];h.setUpload((file,kind)=>{uploads.push({file,kind});return new Promise(resolve=>finish=resolve);});const type=h.field('entry_photo_kind'),photo=h.field('entry_photo'),file={name:'label.png'};type.value='lot_tag';photo.files=[file];const first=photo.onchange();assert.equal(type.disabled,true);finish({attachment_id:89,kind:'lot_tag'});await first;
  assert.equal(type.disabled,false);type.value='bol';const changed=type.onchange();assert.equal(type.disabled,true);h.submit();assert.equal(h.tickets.length,0);assert.equal(uploads[1].file,file);assert.equal(uploads[1].kind,'bol');finish({attachment_id:90,kind:'bol'});await changed;h.submit();assert.deepEqual(plain(h.tickets[0].options.initialAttachment),{attachment_id:90,kind:'bol'});assert.equal(h.tickets[0].options.initialPhoto,file);
});
test('failed form photo type change preserves the original attachment and restores its selected type',async()=>{
  const h=await harness('receive');await h.pick('product');await h.pick('supplier');const photo=h.field('entry_photo'),type=h.field('entry_photo_kind');type.value='lot_tag';photo.files=[{name:'label.png'}];await photo.onchange();h.setUpload(async()=>{throw Error('offline');});type.value='bol';await type.onchange();assert.equal(type.value,'lot_tag');h.submit();assert.deepEqual(plain(h.tickets[0].options.initialAttachment),{attachment_id:88,kind:'lot_tag'});assert.equal(h.tickets[0].options.photoKind,'lot_tag');
});
test('changing languages refreshes selected records and attached photo status while keeping form values',async()=>{
  const h=await harness('receive');await h.pick('product');await h.pick('supplier');h.field('note').value='Keep this note';const photo=h.field('entry_photo');photo.files=[{name:'label.png'}];await photo.onchange();h.switchLanguage('es');assert.ok(h.find(node=>node.textContent==='Seleccionado: product · ID 1561'));assert.ok(h.find(node=>node.textContent==='Foto adjunta — incluida con el borrador y el recibo.'));assert.equal(h.field('note').value,'Keep this note');h.switchLanguage('en');assert.ok(h.find(node=>node.textContent==='Selected: product · ID 1561'));assert.ok(h.find(node=>node.textContent==='Photo attached — included with the draft and receipt.'));assert.equal(h.uploads.length,1);
});
test('changing languages refreshes selected batch status without changing the selected source lot',async()=>{
  const h=await harness('pack');await h.pick('source');h.find(node=>node.dataset.recentLot==='12').onclick();h.switchLanguage('es');assert.ok(h.find(node=>node.textContent==='Lote seleccionado: PACK261019-001'));h.switchLanguage('en');assert.ok(h.find(node=>node.textContent==='Selected batch: PACK261019-001'));await h.pick('target');h.field('cases').value='4';h.submit();assert.deepEqual(h.tickets[0].body.lot_allocations,[{lot_id:12,quantity_lb:100}]);
});

const reasons=[['physical_count','Physical count','Conteo físico'],['missing_receipt','Missing receipt','Recepción no registrada'],['missing_production','Missing production','Producción no registrada'],['wrong_lot','Wrong lot used','Lote equivocado'],['damage_disposal','Damage/disposal','Daño o desecho'],['unrecorded_usage','Unrecorded usage','Uso no registrado'],['data_entry_error','Data-entry error','Error de captura'],['unknown','Unknown','Desconocido']];
// Migration 096 (owner, 2026-11-18): where removed stock went. The two old removal-only
// reasons are retired for new entries but keep their labels for old receipts.
const destinations=[['shipped_unrecorded','Shipped but not recorded','Enviado pero no registrado'],['sent_to_sunshine_bulk','Sent to Sunshine as bulk','Enviado a Sunshine a granel'],['used_in_production','Used in production but not recorded','Usado en producción pero no registrado'],['damaged_thrown_out','Damaged or thrown out','Dañado o desechado'],['count_unknown','Count correction — cause unknown','Corrección de conteo — causa desconocida']];
const retired=['damage_disposal','unrecorded_usage'],additions=reasons.filter(([code])=>!retired.includes(code));
// On a removal the five destinations come first, then the two "never on this lot" reasons (note required).
const neverThere=reasons.filter(([code])=>['wrong_lot','data_entry_error'].includes(code)),removals=[...destinations,...neverThere];
const offered=h=>h.field('reason_code').children.slice(1).map(option=>option.value);
const setDelta=(h,value)=>{const delta=h.field('delta_lb');delta.value=String(value);delta.oninput();};
for(const language of ['en','es'])for(const [code,en,es] of [...reasons,...destinations])test(`correction reason ${code} agrees on the form and draft in ${language}`,async()=>{
  const h=await harness('adjust',language),label=language==='es'?es:en,removes=destinations.some(([c])=>c===code);
  await h.pick('lot');setDelta(h,removes?-5:5);
  const option=h.find(node=>node.tag==='option'&&node.value===code,h.field('reason_code'));
  if(retired.includes(code)){
    // Retired for new entries: offered in neither direction, still labelled on old receipts.
    assert.equal(option,undefined);setDelta(h,-5);assert.equal(offered(h).includes(code),false);
  }else{
    assert.equal(option.textContent,label);h.field('reason_code').value=code;h.field('reason_code').onchange();
    if(code==='shipped_unrecorded')await h.pick('destination_order');
    h.submit();assert.deepEqual(h.failures,[]);assert.equal(h.tickets[0].body.reason_code,code);
  }
  const ledger=require('../dashboard/ledger-ui.js');ledger.lang=language;
  assert.equal(ledger.draftHtml(code,'reason_code').replace(/<[^>]+>/g,''),label);
  assert.equal(ledger.draftHtml({code,label_en:en,label_es:es},'reason').replace(/<[^>]+>/g,''),label);
  const display=require('../dashboard/assistant-display.js');assert.equal(display.plainLabel(code,language),label);assert.equal(display.plainMessage(code,language),label);
});
for(const language of ['en','es'])test(`Adjust reasons follow the direction of the change in ${language}`,async()=>{
  const h=await harness('adjust',language),pair=([code,en,es])=>[code,language==='es'?es:en],shown=()=>h.field('reason_code').children.slice(1).map(option=>[option.value,option.textContent]);
  // Nothing typed yet: no reason can be picked, and the placeholder says what to do first.
  assert.deepEqual(shown(),[]);assert.equal(h.field('reason_code').children[0].textContent,language==='es'?'Primero escribe el cambio en lb':'Enter the change in lb first');
  // Removing stock: the five destinations in the owner's order — the pick IS where it went —
  // then Wrong lot used and Data-entry error for stock that was never on this lot.
  setDelta(h,-40);assert.deepEqual(shown(),removals.map(pair));
  assert.equal(h.field('reason_code').children[0].textContent,language==='es'?'Elige motivo':'Choose reason');
  assert.equal(h.find(node=>node.dataset.adjustHint==='').textContent,language==='es'?'Para quitar inventario: elige a dónde se fue. Si en realidad nunca estuvo en este lote, elige Lote equivocado o Error de captura y escribe una nota.':'Removing stock: choose where it went. If it was never really on this lot, choose Wrong lot used or Data-entry error and write a note.');
  // Adding stock: the reasons that can add; never a destination.
  setDelta(h,40);assert.deepEqual(shown(),additions.map(pair));
  assert.equal(h.find(node=>node.dataset.adjustHint==='').textContent,language==='es'?'Para agregar inventario: elige el motivo.':'Adding stock: choose why.');
  // A pick that no longer fits the direction is cleared, never sent.
  h.field('reason_code').value='physical_count';setDelta(h,-40);assert.equal(h.field('reason_code').value,'');
  h.field('reason_code').value='damaged_thrown_out';setDelta(h,-41);assert.equal(h.field('reason_code').value,'damaged_thrown_out');
});
test('Shipped but not recorded asks for the sales order in the same step and sends it',async()=>{
  const h=await harness('adjust'),box=h.find(node=>node.dataset.destinationOrder==='');await h.pick('lot');
  assert.equal(box.hidden,true);setDelta(h,-60);assert.equal(box.hidden,true);
  h.field('reason_code').value='shipped_unrecorded';h.field('reason_code').onchange();assert.equal(box.hidden,false);
  // No order chosen: nothing is prepared and the form says what is missing.
  h.submit();assert.equal(h.tickets.length,0);assert.match(h.failures[0],/Sales order it shipped on/);
  await h.pick('destination_order');assert.equal(h.requests.find(r=>r.path==='/resolve'&&r.body.kind==='order').body.kind,'order');
  h.submit();assert.equal(h.tickets.length,1);assert.equal(h.tickets[0].body.sales_order_id,5);assert.equal(h.tickets[0].body.delta_lb,-60);
  // Another destination hides the order and never sends one, even though one was picked.
  h.field('reason_code').value='sent_to_sunshine_bulk';h.field('reason_code').onchange();assert.equal(box.hidden,true);
  h.submit();assert.equal('sales_order_id' in h.tickets[1].body,false);assert.equal(h.tickets[1].body.reason_code,'sent_to_sunshine_bulk');
});
test('Count correction — every reason needs the why in the person\'s own words (card 03.3, B10)',async()=>{
  const h=await harness('adjust');setDelta(h,-3);const note=h.field('note'),reason=h.field('reason_code');
  for(const delta of [-3,3])for(const code of ['damaged_thrown_out','count_unknown','unknown','physical_count','wrong_lot','data_entry_error']){
    setDelta(h,delta);reason.value=code;reason.onchange();assert.equal(note.required,true,code+' '+delta);}
  assert.equal(note.minLength,5);
});
test('when FL refuses the reason and sends its own list, the form offers exactly that list',async()=>{
  // An API still on the old rules (migration 096 not applied yet) answers with the old reasons.
  const h=await harness('adjust');await h.pick('lot');setDelta(h,-5);h.field('reason_code').value='damaged_thrown_out';h.submit();
  const form=h.byId('entry-form');form.hidden=true;
  h.tickets[0].options.onFailure({result:{detail:{error_code:'REASON_CODE_INVALID',valid_reasons:[{code:'physical_count',label_en:'Physical count',label_es:'Conteo físico'},{code:'damage_disposal',label_en:'Damage/disposal',label_es:'Daño o desecho'}]}}});
  assert.deepEqual(offered(h),['physical_count','damage_disposal']);assert.equal(h.field('reason_code').value,'');assert.equal(form.hidden,false);
  // Any other failure leaves the list alone.
  setDelta(h,-5);h.tickets[0].options.onFailure({result:{detail:{error_code:'LOT_NOT_FOUND'}}});assert.deepEqual(offered(h),removals.map(([code])=>code));
});
for(const language of ['en','es'])test(`Found offers exactly its four supported translated reasons in ${language}`,async()=>{
  const h=await harness('found',language),allowed=['physical_count','missing_receipt','missing_production','unknown'];
  assert.deepEqual(h.field('reason_code').children.slice(1).map(option=>[option.value,option.textContent]),reasons.filter(([code])=>allowed.includes(code)).map(([code,en,es])=>[code,language==='es'?es:en]));
});
for(const language of ['en','es'])for(const action of ['make','pack','receive','adjust','found'])test(`${action} form and shared draft photo permission in ${language}`,async()=>{
  const h=await harness(action,language);
  if(action==='pack'){await h.pick('source');await h.pick('target');}else if(action==='adjust')await h.pick('lot');else await h.pick('product');
  if(action==='receive')await h.pick('supplier');
  h.submit();assert.deepEqual(h.failures,[]);assert.equal(h.tickets[0].options.allowPhoto,!['make','pack'].includes(action));
  if(['make','pack'].includes(action))assert.equal(h.find(node=>node.type==='file'),undefined);
});

for(const action of ['receive','pack'])test(`Spanish ${action} case wording matches shared drafts through language switches`,async()=>{
  const h=await harness(action,'es'),ledger=require('../dashboard/ledger-ui.js');
  const weight=action==='receive'?'case_size_lb':'case_weight_lb';
  const labels=action==='receive'
    ?{en:['Cases / containers received','lb per case / container'],es:['Cajones / envases recibidos','lb por cajón / envase']}
    :{en:['Cases to pack','lb per case (optional override)'],es:['Cajones para empacar','lb por cajón (opcional)']};
  h.field('cases').value='4';h.field(weight).value='25';
  for(const language of ['es','en','es']){
    h.switchLanguage(language);ledger.lang=language;
    assert.equal(h.field('cases').parentElement.textContent,labels[language][0]);
    assert.equal(h.field(weight).parentElement.textContent,labels[language][1]);
    assert.equal(h.field('cases').value,'4');assert.equal(h.field(weight).value,'25');
    const headings=[...ledger.draftHtml({cases:4,[weight]:25}).matchAll(/<dt[^>]*>([^<]+)<\/dt>/g)].map(match=>match[1]);
    assert.deepEqual(headings,language==='es'?['Cajones','lb por cajón']:['Cases','lb per case']);
    assert.equal(ledger.codeText('boxes','es'),'Cajas','Office boxes retain their distinct Spanish unit');
  }
});
test('Spanish Pack missing case weight warning agrees with its form and prepares no draft',async()=>{
  const h=await harness('pack','es');
  h.setResolver(body=>({outcome:'match',match:{id:1561,label:body.kind}}));
  await h.pick('source');h.find(node=>node.dataset.recentLot==='12').onclick();await h.pick('target');
  h.field('cases').value='4';h.submit();
  assert.equal(h.tickets.length,0);
  assert.deepEqual(h.failures,['Escribe lb por cajón para usar el lote seleccionado.']);
});

for(const language of ['en','es'])test(`ingredient receive requires supplier lot or explicit no-label flag in ${language}`,async()=>{
 const h=await harness('receive',language);await h.pick('product');await h.pick('supplier');const lot=h.field('supplier_lot_code'),flag=h.field('no_supplier_lot');lot.value='   ';assert.equal(lot.required,true);assert.equal(flag.checked,false);h.submit();assert.equal(h.tickets.length,0);assert.match(h.failures.at(-1),language==='en'?/Enter the supplier lot.*No supplier lot number found/:/Escribe el lote.*No se encontró número de lote del proveedor/);
 flag.checked=true;flag.onchange();assert.equal(lot.required,false);h.submit();assert.equal(h.tickets[0].body.no_supplier_lot,true);assert.equal(h.tickets[0].body.supplier_id,8);h.tickets[0].options.onEdit();flag.checked=false;flag.onchange();assert.equal(lot.required,true);
});
test('normal ingredient receipt preserves supplier lot and sends the explicit flag as false',async()=>{const h=await harness('receive');await h.pick('product');await h.pick('supplier');h.submit();assert.equal(h.tickets[0].body.supplier_lot_code,'SUP-LOT-123');assert.equal(h.tickets[0].body.no_supplier_lot,false);});
test('packaging receipt keeps supplier lot optional and no-label flag hidden after busy state',async()=>{const h=await harness('receive');h.setResolver(body=>({outcome:'match',match:{id:body.kind==='supplier'?8:99,label:body.kind,type:'packaging'}}));await h.pick('product');await h.pick('supplier');h.field('supplier_lot_code').value='';assert.equal(h.field('supplier_lot_code').required,false);assert.equal(h.field('no_supplier_lot').parent.hidden,true);h.submit();h.tickets[0].options.onBusy(false);assert.equal(h.field('no_supplier_lot').disabled,true);assert.equal('no_supplier_lot' in h.tickets[0].body,false);});
test('language switch retains supplier lot and explicit no-label decision',async()=>{const h=await harness('receive');await h.pick('product');await h.pick('supplier');const flag=h.field('no_supplier_lot');flag.checked=true;flag.onchange();h.switchLanguage('es');assert.ok(h.find(node=>node.textContent==='No se encontró número de lote del proveedor'));assert.equal(flag.checked,true);assert.equal(h.field('supplier_lot_code').value,'SUP-LOT-123');});

test('non-purchased ingredient does not acquire a client supplier-lot requirement',async()=>{const h=await harness('receive');h.setResolver(body=>({outcome:'match',match:{id:body.kind==='supplier'?8:99,label:body.kind,type:'ingredient',supplier_lot_required:false}}));await h.pick('product');await h.pick('supplier');h.field('supplier_lot_code').value='';assert.equal(h.field('supplier_lot_code').required,false);assert.equal(h.field('no_supplier_lot').parent.hidden,true);h.submit();assert.equal(h.tickets.length,1);});
// PR #173 staging: Make search stayed on "Searching…" for a signed-out worker; the
// real error only reached the page notice. Searches are reads and always end.
for(const [action,picker,path] of [['make','product','/entry/make-products?'],['receive','product','/resolve'],['adjust','lot','/entry/lots?']])test(`${action} ${picker} search is a read that needs no sign-in`,async()=>{
  const h=await harness(action),scope=h.find(node=>node.dataset.picker===picker);h.find(node=>node.tag==='input',scope).value='Classic';await h.find(node=>node.tag==='button',scope).onclick();
  const request=h.requests.find(r=>r.path.startsWith(path));assert.ok(request,path);assert.equal(request.options.read,true);assert.deepEqual(h.failures,[]);
});
for(const action of ['make','receive'])test(`${action} search failure ends in the field with Try again, never "Searching…"`,async()=>{
  const h=await harness(action),scope=h.find(node=>node.dataset.picker==='product'),input=h.find(node=>node.tag==='input',scope),search=h.find(node=>node.tag==='button',scope);
  let calls=0;h.setResolver(()=>{calls++;if(calls===1)throw Error('Sign in before recording.');return action==='make'?{products:[{id:107,label:'Batch Classic Granola #9 (90002)',default_batch_lb:323}]}:{outcome:'match',match:{id:1,label:'Oats'}};});
  input.value='90002';await search.onclick();const status=scope.children.find(node=>node.tag==='p');
  assert.equal(status.textContent,'Search failed: Sign in before recording.');assert.equal(status.className,'notice');assert.equal(search.disabled,false);assert.deepEqual(h.failures,[]);
  const options=h.find(node=>node.className==='picker-options',scope);assert.equal(options.children[0].textContent,'Try again');
  await options.children[0].onclick();assert.notEqual(status.textContent,'Searching…');assert.equal(status.className,'');assert.equal(options.children.length,1);assert.notEqual(options.children[0].textContent,'Try again');
});
test('an unreachable server during search says to try again, not to press Record',async()=>{
  const h=await harness('make'),scope=h.find(node=>node.dataset.picker==='product');h.setResolver(()=>{throw Object.assign(Error('Could not reach FL — this is NOT confirmed. Press Record again.'),{transport:true});});
  h.find(node=>node.tag==='input',scope).value='classic';await h.find(node=>node.tag==='button',scope).onclick();const status=scope.children.find(node=>node.tag==='p');
  assert.equal(status.textContent,'Search failed: Could not reach FL. Check the connection, then tap Try again.');assert.doesNotMatch(status.textContent,/Record/);
});
test('a search that never answers stops after the time limit with a clear message',async()=>{
  const h=await harness('make'),scope=h.find(node=>node.dataset.picker==='product'),input=h.find(node=>node.tag==='input',scope),search=h.find(node=>node.tag==='button',scope);
  h.setResolver(()=>new Promise(()=>{}));input.value='classic';const pending=search.onclick();await flush();const status=scope.children.find(node=>node.tag==='p');assert.equal(status.textContent,'Searching…');
  await h.runTimers();await pending;assert.match(status.textContent,/took too long/);assert.equal(search.disabled,false);
});
for(const language of ['en','es'])test(`make product autocomplete lists recipe products with pan weight as you type in ${language}`,async()=>{
  const h=await harness('make',language),scope=h.find(node=>node.dataset.picker==='product'),input=h.find(node=>node.tag==='input',scope);const queries=[];
  h.setResolver(({query})=>{queries.push(query);return {products:[{id:107,name:'Batch Classic Granola #9',label:'Batch Classic Granola #9 (90002)',default_batch_lb:'323.0000',kosher_tier:'regular'},{id:283,name:'Batch Classic Granola #9 — EXTRA-KOSHER (SS)',label:'Batch Classic Granola #9 — EXTRA-KOSHER (SS) (90025)',default_batch_lb:'323.0000',kosher_tier:'extra_kosher'}],has_more:false};});
  assert.equal(input.role,'combobox');input.onfocus();await flush();assert.deepEqual(queries,['']);
  input.value='9';input.oninput();assert.equal(queries.length,1);await h.runTimers();assert.deepEqual(queries,['','9']);
  const options=h.find(node=>node.className==='picker-options',scope).children;assert.equal(options.length,2);assert.equal(options[0].role,'option');
  assert.match(options[0].textContent,language==='es'?/323 lb por bandeja/:/323 lb per pan/);assert.equal(options[1].children[0].textContent,'EXTRA-KOSHER');
  assert.match(options[0].textContent,/^Batch Classic Granola #9 \(90002\) · ID 107 · /);
  await options[0].onclick();assert.equal(input.value,'Batch Classic Granola #9 (90002) · ID 107');h.field('batches').value='2';h.submit();assert.deepEqual(h.failures,[]);assert.equal(h.tickets[0].body.product_id,107);
});
for(const language of ['en','es'])test(`TRIAL items carry a distinct tag and every product choice shows its ID in ${language}`,async()=>{
  const h=await harness('make',language),scope=h.find(node=>node.dataset.picker==='product'),input=h.find(node=>node.tag==='input',scope);
  h.setResolver(()=>({products:[{id:114,name:'Batch SS Chocolate Chip Granola #2',label:'Batch SS Chocolate Chip Granola #2 (90011)',default_batch_lb:'393.0000',kosher_tier:'regular'},{id:295,name:'Batch SS Chocolate Chip Granola #2 — TRIAL',label:'Batch SS Chocolate Chip Granola #2 — TRIAL',default_batch_lb:'388.0000',kosher_tier:'regular'}],has_more:false}));
  input.value='ss choc';input.oninput();await h.runTimers();
  const options=h.find(node=>node.className==='picker-options',scope).children;
  assert.match(options[0].textContent,/ · ID 114 · /);assert.notEqual(options[0].className,'trial-choice');assert.equal(options[0].children.length,0);
  assert.match(options[1].textContent,/ · ID 295 · /);assert.equal(options[1].className,'trial-choice');assert.equal(options[1].children[0].className,'trial-tag');assert.equal(options[1].children[0].textContent,language==='es'?'PRUEBA':'TRIAL');
});
test('Pack target choices show the product ID and tag a TRIAL case',async()=>{
  const h=await harness('pack');h.setResolver(body=>body.context.product_id?{outcome:'match',match:{id:296,name:'Granola SS Chocolate Chip 32x10 OZ Case — TRIAL',label:'Granola SS Chocolate Chip 32x10 OZ Case — TRIAL'}}:{outcome:'match',match:{id:295,name:'Batch SS Chocolate Chip Granola #2 — TRIAL',label:'Batch SS Chocolate Chip Granola #2 — TRIAL'}});
  await h.pick('source');const scope=h.find(node=>node.dataset.picker==='target');h.find(node=>node.tag==='input',scope).value='ss';await h.find(node=>node.tag==='button',scope).onclick();
  const option=h.find(node=>node.className==='picker-options',scope).children[0];
  assert.equal(option.textContent.startsWith('Granola SS Chocolate Chip 32x10 OZ Case — TRIAL · ID 296'),true);assert.equal(option.children[0].textContent,'TRIAL');
});
test('make search with no recipe match explains how to search',async()=>{
  const h=await harness('make'),scope=h.find(node=>node.dataset.picker==='product');h.setResolver(()=>({products:[],has_more:false}));
  h.find(node=>node.tag==='input',scope).value='clasic';await h.find(node=>node.tag==='button',scope).onclick();
  assert.match(scope.children.find(node=>node.tag==='p').textContent,/No product with a recipe matches/);
});

// Search failures and timeouts on every entry-screen picker (PR #173 staging follow-up).
const pickerOf=(h,name)=>{const scope=h.find(node=>node.dataset.picker===name);return {scope,input:h.find(node=>node.tag==='input',scope),search:h.find(node=>node.tag==='button',scope),status:()=>scope.children.find(node=>node.tag==='p'),options:()=>h.find(node=>node.className==='picker-options',scope).children};};
for(const [action,name,feed] of [['make','product','resolver'],['receive','product','resolver'],['receive','supplier','resolver'],['adjust','lot','stock']])test(`${action} ${name} search is capped at 25 s and ends in its own field`,async()=>{
  const h=await harness(action),p=pickerOf(h,name);const never=()=>new Promise(()=>{});if(feed==='stock')h.setStock(never);else h.setResolver(never);
  p.input.value='classic';const pending=p.search.onclick();await flush();assert.equal(String(p.status().textContent),'Searching…');assert.ok(h.delays.includes(25000),JSON.stringify(h.delays));
  await h.runTimers();await pending;assert.match(String(p.status().textContent),/^Search failed: The search took too long/);assert.equal(p.search.disabled,false);
  assert.equal(String(p.options()[0].textContent),'Try again');assert.deepEqual(h.failures,[],'no page-level error for a search');
});
test('lot search failure offers Try again and the retry lists lots',async()=>{
  const h=await harness('adjust'),p=pickerOf(h,'lot');let calls=0;h.setStock(async()=>{if(++calls===1)throw Object.assign(Error('HTTP 500'),{labels:['FL had a problem reading lots.','FL tuvo un problema leyendo los lotes.']});return {lots:h.lots};});
  p.input.value='OPEN';await p.search.onclick();assert.equal(String(p.status().textContent),'Search failed: FL had a problem reading lots.');assert.equal(p.status().className,'notice');
  await p.options()[0].onclick();assert.equal(p.status().className,'');assert.equal(p.options().length,2);assert.match(String(p.options()[0].textContent),/^OPEN261014-P1561/);
});
test('a server error message is shown in Spanish when the page is in Spanish',async()=>{
  const h=await harness('make','es'),p=pickerOf(h,'product');h.setResolver(()=>{throw Object.assign(Error('500'),{labels:['FL had a problem.','FL tuvo un problema.']});});
  p.input.value='clasico';await p.search.onclick();assert.equal(String(p.status().textContent),'La búsqueda falló: FL tuvo un problema.');assert.equal(String(p.options()[0].textContent),'Intentar de nuevo');
});
test('autocomplete while typing fails quietly into the field, never a page error',async()=>{
  const h=await harness('make'),p=pickerOf(h,'product');h.setResolver(()=>{throw Object.assign(Error('offline'),{transport:true});});
  p.input.value='clas';p.input.oninput();await h.runTimers();
  assert.equal(String(p.status().textContent),'Search failed: Could not reach FL. Check the connection, then tap Try again.');assert.deepEqual(h.failures,[]);
  assert.equal(h.requests.at(-1).options.background,true);
});
test('a late answer to a timed-out search never replaces the newer result',async()=>{
  const h=await harness('make'),p=pickerOf(h,'product');let late;let calls=0;
  h.setResolver(()=>++calls===1?new Promise(resolve=>{late=resolve;}):{products:[{id:2,label:'Batch Vanilla Almond (90010)',default_batch_lb:380}],has_more:false});
  p.input.value='batch';const first=p.search.onclick();await flush();await h.runTimers();await first;assert.match(String(p.status().textContent),/took too long/);
  await p.options()[0].onclick();assert.match(String(p.options()[0].textContent),/^Batch Vanilla Almond/);
  late({products:[{id:1,label:'Batch Classic Granola #9 (90002)',default_batch_lb:323}],has_more:false});await flush();
  assert.equal(p.options().length,1);assert.match(String(p.options()[0].textContent),/^Batch Vanilla Almond/);assert.doesNotMatch(String(p.status().textContent),/failed/);
});
test('typing during a search abandons it; its later failure is not shown',async()=>{
  const h=await harness('make'),p=pickerOf(h,'product');let fail;h.setResolver(()=>new Promise((_,reject)=>{fail=reject;}));
  p.input.value='classic';const pending=p.search.onclick();await flush();
  p.input.value='vanilla';p.input.oninput();fail(Error('Server error'));await pending;await flush();
  assert.doesNotMatch(String(p.status().textContent),/failed/);assert.deepEqual(h.failures,[]);
});
test('a server error (5xx) shows plain wording in the field, never the database text',async()=>{
  for(const [lang,expected] of [['en','Search failed: FL had a problem answering. Tap Try again; if it keeps failing, tell the office.'],['es','La búsqueda falló: FL tuvo un problema al responder. Toca Intentar de nuevo; si sigue fallando, avisa a la oficina.']]){
    const h=await harness('make',lang),p=pickerOf(h,'product');h.setResolver(()=>{throw Object.assign(Error('canceling statement due to statement timeout'),{status:500});});
    p.input.value='classic';await p.search.onclick();assert.equal(String(p.status().textContent),expected);assert.doesNotMatch(String(p.status().textContent),/statement/);
  }
});

test('Pack source search falls back to batches when an older API rejects pack_source',async()=>{
  const h=await harness('pack');const asked=[];
  h.setResolver(async body=>{asked.push(body.context.product_type);if(body.context.product_type==='pack_source')throw Object.assign(Error('Unprocessable'),{status:422});return {outcome:'match',match:{id:1561,label:'product',type:'batch',case_size_lb:25}};});
  await h.pick('source');assert.deepEqual(asked,['pack_source','batch']);assert.deepEqual(h.failures,[]);
});
test('Pack source search does not retry on other failures',async()=>{
  const h=await harness('pack');const asked=[];
  h.setResolver(async body=>{asked.push(body.context.product_type);throw Object.assign(Error('down'),{status:503});});
  const scope=h.find(node=>node.dataset.picker==='source');h.find(node=>node.tag==='input',scope).value='x';await h.find(node=>node.tag==='button',scope).onclick();
  assert.deepEqual(asked,['pack_source']);assert.ok(h.find(node=>String(node.textContent).startsWith('Search failed')));
});

test('Receive again: the PO and paperwork block loads the carried supplier and product at once',async()=>{
  // Codex review of 4a98829 (P2): carried choices were set before the block existed, so it stayed hidden.
  const seen=[];const block=opts=>({reload(){seen.push([opts.supplier()?.id,opts.product()?.id]);},on:true,apply(){}});
  const h=await harness('receive','en',{carry:{product_id:1561,product_name:'Coconut',supplier_id:7,supplier_name:'Mill',pounds:2400},receiveMatching:block});
  assert.deepEqual(seen,[[7,1561]]);
  assert.deepEqual(h.dispatched,['change'],'carried fields count as work for the update notice (PR 289)');
});
test('delivery redirect carries the product without inventing a receipt pack size',async()=>{
  const h=await harness('receive','en',{carry:{product_id:1561,product_name:'Coconut',pounds:2400}});
  assert.equal(h.field('cases').value,'');assert.equal(h.field('case_size_lb').value,'');
  assert.equal(h.find(node=>node.dataset.picker==='product').children.some(node=>String(node.textContent).includes('Coconut')),true);
});
for(const language of ['en','es'])test(`pack in ${language}: listed lots with blank pounds go as source_lot_ids; typed pounds stay allocations; mixed is refused`,async()=>{
  const h=await harness('pack',language);await h.pick('source');await h.pick('target');h.field('cases').value='2';
  const add=h.button(language==='en'?'Add a source lot (baking date or delivery)':'Agregar un lote de origen (fecha de horneado o entrega)');add.onclick();add.onclick();
  const rows=h.all(node=>node.dataset.picker==='allocation-lot');assert.equal(rows.length,2);
  // Two different lots, as on the floor: the first listed option in row one, the second in row two.
  for(const [index,scope] of rows.entries()){h.find(node=>node.tag==='input',scope).value='allocation-lot';await h.find(node=>node.tag==='button',scope).onclick();h.find(node=>node.className==='picker-options',scope).children[index].onclick();}
  const qty=h.all(node=>node.name===undefined&&node.tag==='input'&&node.type==='number'&&node.step==='any'&&node.parent?.tag==='label'&&(language==='en'?/lb from this lot \(optional\)/:/lb de este lote \(opcional\)/).test(String(node.parent.textContent)));
  assert.equal(qty.length,2);assert.equal(qty[0].required,false);
  h.submit();assert.deepEqual(h.failures,[]);assert.equal(h.tickets.length,1);const listed=h.tickets[0].body.source_lot_ids;
  assert.equal(listed.length,2);assert.notEqual(listed[0],listed[1]);assert.equal(listed.every(id=>Number.isInteger(id)&&id>0),true);assert.equal('lot_allocations' in h.tickets[0].body,false);
  qty[0].value='4';h.submit();assert.equal(h.tickets.length,1);assert.match(h.failures.at(-1),language==='en'?/^Type pounds for every listed lot, or leave them all blank so FL splits the total\.$/:/^Escribe las libras de cada lote listado, o déjalas todas en blanco/);
  qty[1].value='6';h.submit();assert.equal(h.tickets.length,2);assert.deepEqual(h.tickets[1].body.lot_allocations,[{lot_id:listed[0],quantity_lb:4},{lot_id:listed[1],quantity_lb:6}]);assert.equal('source_lot_ids' in h.tickets[1].body,false);
});
test('ship: No signed copy sends the typed note, needs 5 characters and refuses a photo too',async()=>{
  const h=await harness();await h.standalone();
  const choice=h.field('no_signed_copy'),note=h.field('no_signed_copy_note');
  assert.equal(choice.type,'checkbox');assert.equal(note.parent.hidden,true);
  h.submit();assert.equal('no_signed_copy_note' in h.tickets[0].body,false);
  choice.checked=true;choice.onchange();assert.equal(note.parent.hidden,false);
  note.value='ok';h.submit();assert.equal(h.tickets.length,1);assert.match(h.failures.at(-1),/5 characters/);
  note.value='  Driver left before signing ';h.submit();assert.equal(h.tickets.at(-1).body.no_signed_copy_note,'Driver left before signing');
  choice.checked=false;choice.onchange();assert.equal(note.value,'');assert.equal(note.parent.hidden,true);
});
// Owner staging test, second round (2026-12-09), gap 3: "Choose actual lot(s)" says which lots are ON HOLD.
for(const language of ['en','es'])test(`Ship lot choice lists held lots as not shippable in ${language}`,async()=>{
  const h=await harness('ship',language);h.setStock(async()=>({product_id:1561,product:'Classic Granola',lots:h.lots,held_lots:[{lot_id:13,lot_code:'B261208-HELD',on_hand_lb:340}]}));
  await h.standalone();await flush();const scope=h.find(node=>node.dataset.shipLots),note=h.find(node=>node.dataset.heldShipLots!==undefined,scope);
  assert.equal(note.hidden,false);assert.equal(note.className,'notice bad');
  assert.match(String(note.children[0].textContent),language==='en'?/^ON HOLD, cannot ship: lot B261208-HELD \(340 lb\)\..*Michael must release it/:/^RETENIDO, no se puede enviar: lote B261208-HELD \(340 lb\)\..*Michael debe liberarlo/);
  h.manual(scope);const held=h.all(node=>node.tag==='option'&&node.dataset.onHold!==undefined,scope);
  assert.equal(held.length,1);assert.equal(held[0].disabled,true,'a held lot can be seen but not chosen');assert.equal(held[0].value,'held-13');
  assert.match(String(held[0].textContent),language==='en'?/^B261208-HELD · ON HOLD — cannot ship$/:/^B261208-HELD · RETENIDO — no se puede enviar$/);
  h.selectLot(12,40,scope);h.submit();assert.deepEqual(h.failures,[]);assert.deepEqual(h.tickets.at(-1).body.lot_allocations,[{lot_id:12,quantity_lb:40}]);
});
test('Ship lot choice shows no hold line when nothing is on hold',async()=>{
  const h=await harness();await h.standalone();await flush();const scope=h.find(node=>node.dataset.shipLots);
  assert.equal(h.find(node=>node.dataset.heldShipLots!==undefined,scope).hidden,true);h.manual(scope);
  assert.equal(h.all(node=>node.tag==='option'&&node.dataset.onHold!==undefined,scope).length,0);
});

// Cases keep the lot of their baking date (cards 04.1/04.2, build queue 8).
test('Pack asks a bulk case for the baking date on the case, finds that batch, and never asks for pouches',async()=>{
  const h=await harness('pack'),today={id:21,lot_id:21,lot_code:'DEC 14 2026',available_lb:300},older={id:20,lot_id:20,lot_code:'DEC 01 2026',available_lb:0};
  let answer={lots:[today],baking_date_applies:true};const asked=[];h.setStock(async path=>{asked.push(path);return /baked_on/.test(path)?answer:{lots:[today,older],baking_date_applies:true};});
  await h.pick('source');await h.pick('target');h.field('cases').value='4';h.submit();assert.equal(h.tickets.length,0);assert.match(h.failures.at(-1),/Enter the baking date on the cases/);
  const input=h.find(node=>node.dataset.bakingDate!==undefined),text=()=>h.all(node=>node.textContent).map(node=>node.textContent).join(' | ');
  const day=async(value,next)=>{answer=next;input.value=value;await input.onchange();};
  await day('2026-12-01',{lots:[older],baked_on:'2026-12-01'});assert.match(asked.at(-1),/product_id=1561&pack_source=true&baked_on=2026-12-01/);assert.match(text(),/Selected batch: DEC 01 2026/);
  h.submit();assert.deepEqual(h.tickets.at(-1).body.lot_allocations,[{lot_id:20,quantity_lb:100}]);h.tickets.at(-1).options.onEdit();
  await day('2026-12-02',{lots:[],baked_on:'2026-12-02'});assert.match(text(),/No batch of this product was baked that day/);const before=h.tickets.length;h.submit();assert.equal(h.tickets.length,before,'the batch of the earlier date is not kept');
  await day('2026-12-14',{lots:[today,older]});assert.match(text(),/No batch of this product/,'a server that does not know baking dates never picks a lot');
  await day('2026-12-14',{lots:[today,{...older,on_hold:true}],baked_on:'2026-12-14'});assert.match(text(),/more than one batch/);h.all(node=>node.dataset.bakedLot).at(0).onclick();h.submit();assert.deepEqual(h.tickets.at(-1).body.lot_allocations,[{lot_id:21,quantity_lb:100}]);
  h.tickets.at(-1).options.onEdit();h.button('Use suggested FIFO (oldest first)').onclick();h.submit();assert.equal('lot_allocations' in h.tickets.at(-1).body,false);
});
test('A tap on a batch wins over a slower baking-date answer, and a failed batch list never means FIFO by itself',async()=>{
  const h=await harness('pack'),today={id:21,lot_id:21,lot_code:'DEC 14 2026',available_lb:300},older={id:20,lot_id:20,lot_code:'DEC 01 2026',available_lb:500};let answer;
  h.setStock(path=>/baked_on/.test(path)?new Promise(done=>{answer=done;}):Promise.resolve({lots:[today,older],baking_date_applies:true}));
  await h.pick('source');await h.pick('target');h.field('cases').value='4';const input=h.find(node=>node.dataset.bakingDate!==undefined);
  input.value='2026-12-14';const waiting=input.onchange();h.find(node=>node.dataset.recentLot==='20').onclick();answer({lots:[today],baked_on:'2026-12-14'});await waiting;
  h.submit();assert.equal(h.tickets.at(-1).body.lot_allocations[0].lot_id,20);
  const failed=await harness('pack');failed.setResolver(async()=>({outcome:'match',match:{id:1561,label:'product',type:'batch',case_size_lb:25}}));failed.setStock(async()=>{throw new Error('offline');});await failed.pick('source');await failed.pick('target');failed.field('cases').value='4';
  failed.submit();assert.equal(failed.tickets.length,0);failed.button('Use suggested FIFO (oldest first)').onclick();failed.submit();assert.equal(failed.tickets.length,1);
});
test('A new baking date cancels an earlier FIFO tap, and an answer for a form that is gone changes nothing',async()=>{
  const h=await harness('pack'),lot={id:21,lot_id:21,lot_code:'DEC 14 2026',available_lb:300};let answer;
  h.setStock(path=>/baked_on/.test(path)?new Promise(done=>{answer=done;}):Promise.resolve({lots:[lot],baking_date_applies:true}));
  await h.pick('source');await h.pick('target');h.field('cases').value='4';h.button('Use suggested FIFO (oldest first)').onclick();
  const input=h.find(node=>node.dataset.bakingDate!==undefined);input.value='2026-12-02';const waiting=input.onchange();
  h.submit();assert.equal(h.tickets.length,0);assert.match(h.failures.at(-1),/Still looking for that baking date/);answer({lots:[],baked_on:'2026-12-02'});await waiting;h.submit();assert.equal(h.tickets.length,0);
  input.value='2026-12-14';const late=input.onchange(),select=h.byId('entry-action');select.value='make';await select.onchange();await new Promise(setImmediate);await h.pick('product');h.field('batches').value='1';h.submit();assert.equal(h.tickets.length,1);
  answer({lots:[lot],baked_on:'2026-12-14'});await late;assert.equal(h.tickets[0].invalidated,undefined,'the Make draft stays');
});
test('A pouch chosen while the baking date is still being looked up keeps its draft',async()=>{
  const h=await harness('pack'),lot={id:21,lot_id:21,lot_code:'DEC 14 2026',available_lb:300};let answer;
  h.setStock(path=>/baked_on/.test(path)?new Promise(done=>{answer=done;}):Promise.resolve({lots:[lot],baking_date_applies:true}));await h.pick('source');
  const input=h.find(node=>node.dataset.bakingDate!==undefined);input.value='2026-12-14';const late=input.onchange();
  h.setResolver(async()=>({outcome:'match',match:{id:9,label:'Classic 12x10 OZ Case',name:'Classic 12x10 OZ Case',type:'finished',case_size_lb:7.5}}));await h.pick('target');h.field('cases').value='4';h.submit();assert.equal(h.tickets.length,1);
  answer({lots:[lot],baked_on:'2026-12-14'});await late;assert.equal(h.tickets[0].invalidated,undefined);assert.equal('lot_allocations' in h.tickets[0].body,false);
});
test('A pouch with a baking date still being looked up makes no draft until the answer is there',async()=>{
  const h=await harness('pack'),lot={id:21,lot_id:21,lot_code:'DEC 14 2026',available_lb:300};let answer,fail;
  h.setStock(path=>/baked_on/.test(path)?new Promise((done,no)=>{answer=done;fail=no;}):Promise.resolve({lots:[lot],baking_date_applies:true}));await h.pick('source');
  h.setResolver(async()=>({outcome:'match',match:{id:9,label:'Classic 12x10 OZ Case',name:'Classic 12x10 OZ Case',type:'finished',case_size_lb:7.5}}));await h.pick('target');h.field('cases').value='4';
  const input=h.find(node=>node.dataset.bakingDate!==undefined);input.value='2026-12-14';let late=input.onchange();h.submit();
  assert.equal(h.tickets.length,0);assert.match(h.failures.at(-1),/Still looking for that baking date/);
  answer({lots:[lot],baked_on:'2026-12-14'});await late;h.submit();assert.equal(h.tickets.length,1);assert.deepEqual(JSON.parse(JSON.stringify(h.tickets[0].body.lot_allocations)),[{lot_id:21,quantity_lb:30}]);
  late=input.onchange();fail(new Error('gone'));await late;h.submit();assert.equal(h.tickets.length,2,'a failed lookup never blocks a pouch');
  late=input.onchange();input.value='';await input.onchange();h.submit();assert.equal(h.tickets.length,3,'clearing the date frees the form');
});
test('A source lot added and removed, a batch or FIFO tapped during a baking-date lookup never leaves Pack waiting',async()=>{
  const h=await harness('pack'),lot={id:21,lot_id:21,lot_code:'DEC 14 2026',available_lb:300};let answer,fail;
  h.setStock(path=>/baked_on/.test(path)?new Promise((done,no)=>{answer=done;fail=no;}):Promise.resolve({lots:[lot],baking_date_applies:true}));await h.pick('source');
  h.setResolver(async()=>({outcome:'match',match:{id:9,label:'Classic 12x10 OZ Case',name:'Classic 12x10 OZ Case',type:'finished',case_size_lb:7.5}}));await h.pick('target');h.field('cases').value='4';
  const input=h.find(node=>node.dataset.bakingDate!==undefined),text=()=>h.all(node=>node.textContent).map(node=>node.textContent).join(' | ');
  const addAndRemove=()=>{h.button('Add a source lot (baking date or delivery)').onclick();h.button('Remove allocation').onclick();};
  for(const end of [()=>answer({lots:[lot],baked_on:'2026-12-14'}),()=>fail(new Error('gone'))]){
    input.value='2026-12-14';const late=input.onchange();h.submit();assert.match(h.failures.at(-1),/Still looking/);
    const tickets=h.tickets.length;addAndRemove();assert.equal(input.value,'','the date is typed again if it is still wanted');assert.doesNotMatch(text(),/Looking for that day/);
    h.submit();assert.equal(h.tickets.length,tickets+1,'free at once, before the answer');assert.equal('lot_allocations' in h.tickets.at(-1).body,false);
    end();await late;assert.equal(h.tickets.at(-1).invalidated,undefined,'the late answer changes nothing');h.submit();assert.equal(h.tickets.length,tickets+2);
  }
  input.value='2026-12-14';let late=input.onchange();addAndRemove();input.value='2026-12-14';const again=input.onchange();answer({lots:[lot],baked_on:'2026-12-14'});await again;
  h.submit();assert.equal(h.tickets.at(-1).body.lot_allocations[0].lot_id,21,'a new lookup still works');
  for(const tap of [()=>h.find(node=>node.dataset.recentLot==='21').onclick(),()=>h.button('Use suggested FIFO (oldest first)').onclick()]){
    input.value='2026-12-14';late=input.onchange();tap();assert.doesNotMatch(text(),/Looking for that day/);const n=h.tickets.length;h.submit();assert.equal(h.tickets.length,n+1,'the tap alone frees the form');addAndRemove();h.submit();assert.equal(h.tickets.length,n+2);
    answer({lots:[lot],baked_on:'2026-12-14'});await late;}
});
test('Pack of a bought bulk item keeps FIFO without a question',async()=>{
  const h=await harness('pack');h.setStock(async()=>({lots:[{id:21,lot_id:21,lot_code:'26-11-02-CREA-001',available_lb:300}]}));await h.pick('source');await h.pick('target');h.field('cases').value='4';
  assert.equal(h.find(node=>node.dataset.bakingDate!==undefined),undefined);h.submit();assert.equal(h.tickets.length,1);
});

test('After "Receive as a new lot" the form has no FL lot code either, and keeps the rest',async()=>{
  const h=await harness('receive');await h.pick('product');await h.pick('supplier');h.field('lot_code').value='SHARED-1';h.field('bol_reference').value='BOL-9';h.field('note').value='wet corner';h.submit();
  const first=h.tickets[0];assert.equal(first.body.lot_code,'SHARED-1');first.options.onNewLot();assert.equal(first.invalidated,undefined,'the draft on screen stays');
  assert.equal(h.field('lot_code').value,'');first.options.onEdit();h.submit();const {lot_code,...rest}=first.body;assert.deepEqual(h.tickets[1].body,rest);
});

for(const lang of ['en','es'])test('Ship sends paper choices separately from proof in '+lang,async()=>{
  const h=await harness('ship',lang);await h.standalone();
  h.field('paper_type').value='pickup_receipt';h.field('bol_reference').value='NO BOL';
  h.submit();assert.equal(h.tickets.length,0);
  h.field('bol_reference').value='RC-88';h.submit();
  assert.equal(h.tickets[0].body.paper_type,'pickup_receipt');assert.equal(h.tickets[0].body.bol_reference,'RC-88');
  const none=h.field('no_paper_number');none.checked=true;none.onchange();h.submit();
  const b=h.tickets.at(-1).body;assert.equal(b.no_paper_number,true);
  assert.equal('bol_reference' in b,false);assert.equal('no_signed_copy_note' in b,false);
  none.checked=false;none.onchange();assert.equal(h.field('bol_reference').required,true);
});

test('driver BOL has its own number and photo and clears on cancel',async()=>{
  const h=await harness('ship');await h.standalone();
  h.field('driver_bol_reference').value='D-45';
  const photo=h.field('driver_bol_photo');photo.files=[{name:'driver.png'}];await photo.onchange();h.submit();
  assert.equal(h.uploads[0].kind,'truck_photo');
  assert.equal(h.tickets[0].body.driver_bol_reference,'D-45');
  assert.equal(h.tickets[0].body.driver_bol_attachment_id,88);
  assert.equal(h.tickets[0].options.initialAttachment,null);
  h.tickets[0].options.onCancel();await h.standalone();h.submit();
  assert.equal(h.tickets[1].body.driver_bol_attachment_id,undefined);
});

for(const language of ['en','es'])test(`Pack switched off keeps the main controls and sends no daily fields in ${language}`,async()=>{
  const h=await harness('pack',language);await h.pick('source');
  for(const product of [
    {id:9,name:'Graham Crumbs 10 LB',case_size_lb:10},
    {id:10,name:'Example Pouch 12x10 OZ',case_size_lb:7.5},
    {id:11,name:'Example Bagged Product',pack_format:'bagged',case_size_lb:5},
  ]){
    h.setResolver(async()=>({outcome:'match',match:{...product,label:product.name,type:'finished'}}));await h.pick('target');
    assert.equal(h.field('best_by'),undefined);assert.equal(h.field('undated'),undefined);
    for(const text of ['Count emptied 50 lb bags by delivery','Contar bolsas vaciadas de 50 lb por entrega',
      'Enter 0 for a partly used bag. This links the delivery without taking pounds. Count the bag when empty. Untick for the usual pounds entry.','Escribe 0 si usaste parte de una bolsa. Así se vincula la entrega sin descontar libras. Cuenta la bolsa cuando se vacíe. Quita la marca para ingresar libras como antes.',
      'The lot is the packing date. List all baking dates or deliveries below.','El lote es la fecha de empaque. Agrega todas las fechas de horneado o entregas abajo.',
      'Find packs by date','Buscar empaques por fecha'])assert.equal(h.find(node=>node.textContent===text),undefined,text);
    const output=h.field('target_lot_code');assert.equal(output.disabled,false);assert.equal(output.parent.hidden,false);
    output.value='STAMP-TEST';h.field('cases').value='1';h.submit();assert.deepEqual(h.failures,[]);
    const request=h.tickets.at(-1).body;assert.equal(request.target_lot_code,'STAMP-TEST');
    for(const field of ['best_by','undated','emptied_bags'])assert.equal(field in request,false);
    h.tickets.at(-1).options.onEdit();
  }
  assert.equal(h.requests.some(r=>r.path.startsWith('/entry/packed')),false);
});

// B54: bags sold as they arrived. The Ship lot list shows the supplier lot beside the CNS lot code and finds a lot by it.
const b54Lots=()=>[
  {lot_id:21,lot_code:'26-09-24-ABCD-001',available_lb:1250,supplier_lot:{kind:'supplier',code:'4471B'}},
  {lot_id:22,lot_code:'26-10-02-ABCD-001',available_lb:500,supplier_lot:{kind:'supplier',code:'4471B'}},
  {lot_id:23,lot_code:'26-10-09-ABCD-001',available_lb:300,supplier_lot:{kind:'no_lot'}},
  {lot_id:24,lot_code:'26-10-16-ABCD-001',available_lb:200},
  {lot_id:25,lot_code:'26-10-23-ABCD-001',available_lb:900,supplier_lot:{kind:'pooled',codes:['77-A','88-B']}}];
const b54Merged={lot_id:26,lot_code:'26-10-30-ABCD-001',available_lb:700,supplier_lot:{kind:'pooled',codes:['A-100'],others_not_recorded:true}};
async function b54(){const h=await harness();h.setStock(async()=>({lots:b54Lots()}));await h.standalone();const scope=h.manual(h.find(node=>node.dataset.shipLots));
  const select=()=>h.field('shipment_lot_id',scope),search=h.field('shipment_lot_search',scope),type=text=>{search.value=text;search.oninput();},note=()=>h.find(node=>node.dataset.shipLotSearch!==undefined,scope).children[0]?.labels;
  return {h,scope,select,search,type,note,ids:()=>select().children.map(option=>option.value)};}
test('ship lot list shows the supplier lot beside the CNS lot code, in both languages',async()=>{
  const {h,scope,select}=await b54(),texts=select().children.map(option=>option.labels);
  assert.deepEqual(texts[0],['26-09-24-ABCD-001 · supplier lot 4471B · 1,250 lb available','26-09-24-ABCD-001 · lote del proveedor 4471B · 1,250 lb disponibles']);
  assert.deepEqual(texts[2],['26-10-09-ABCD-001 · No lot on label · 300 lb available','26-10-09-ABCD-001 · Sin lote en la etiqueta · 300 lb disponibles']);
  assert.deepEqual(texts[3],['26-10-16-ABCD-001 · 200 lb available','26-10-16-ABCD-001 · 200 lb disponibles'],'no supplier lot information: nothing extra, nothing made up');
  assert.deepEqual(texts[4],['26-10-23-ABCD-001 · supplier lots 77-A, 88-B (pooled) · 900 lb available','26-10-23-ABCD-001 · lotes del proveedor 77-A, 88-B (mezclado) · 900 lb disponibles'],'pooled stock lists every number');
  assert.deepEqual(select().children.map(option=>option.value),['21','22','23','24','25'],'the order FL sent (oldest first) is kept');
  assert.deepEqual(h.find(node=>node.dataset.selectedShipLot!==undefined,scope).children[0].labels,texts[0]);
});
test('typing a supplier lot number finds every CNS lot that carries it and picks nothing by itself',async()=>{
  const {h,select,type,note,ids}=await b54();h.selectLot(24,40,h.find(node=>node.dataset.shipLots));
  type('4471b');assert.deepEqual(ids(),['21','22','24'],'both lots with that number, plus the lot already chosen');assert.equal(select().value,'24','the search never changes the chosen lot');
  assert.match(note()[0],/^2 lots have that number/);assert.match(note()[1],/^2 lotes tienen ese número/);
  type('88 b');assert.deepEqual(ids(),['25','24'].sort(),'a number on a pooled lot finds it');assert.match(note()[0],/^1 lot has that number/);
  type('10-09');assert.deepEqual(ids(),['23','24'],'the CNS lot code still works');
  type('label');assert.deepEqual(ids(),['21','22','23','24','25'],'"No lot on label" is not a number to search');assert.match(note()[0],/^No available lot/);
  type('');assert.deepEqual(ids(),['21','22','23','24','25']);assert.equal(note(),undefined);assert.equal(select().value,'24');
  h.submit();assert.deepEqual(h.failures,[]);assert.deepEqual(h.tickets[0].body.lot_allocations,[{lot_id:24,quantity_lb:40}],'the draft request carries only the lot and pounds, as before');
});
test('the lot found by its supplier number is recorded only after the person chooses it',async()=>{
  const {h,select,type}=await b54(),scope=h.find(node=>node.dataset.shipLots);type('4471B');assert.equal(select().value,'21');
  h.selectLot(22,40,scope);h.submit();assert.deepEqual(h.failures,[]);assert.deepEqual(h.tickets[0].body.lot_allocations,[{lot_id:22,quantity_lb:40}]);
  assert.equal(JSON.stringify(h.tickets[0].body).includes('4471B'),false,'the supplier lot is never sent with the shipment');
});
test('merged stock with a lot whose supplier number is not on file says so and is still found by the known number',async()=>{
  const h=await harness();h.setStock(async()=>({lots:[...b54Lots(),b54Merged]}));await h.standalone();const scope=h.manual(h.find(node=>node.dataset.shipLots)),select=h.field('shipment_lot_id',scope),search=h.field('shipment_lot_search',scope);
  assert.deepEqual(select.children.at(-1).labels,['26-10-30-ABCD-001 · supplier lots A-100 and others not recorded (pooled) · 700 lb available','26-10-30-ABCD-001 · lotes del proveedor A-100 y otros no registrados (mezclado) · 700 lb disponibles']);
  search.value='a100';search.oninput();assert.deepEqual(select.children.map(option=>option.value),['21','26']);assert.equal(select.value,'21');
});
test('one number from two suppliers on merged stock is shown as pooled, and searching it leaves the chosen lot and pounds alone',async()=>{
  const two={lot_id:27,lot_code:'26-11-06-ABCD-001',available_lb:140,supplier_lot:{kind:'pooled',codes:['4471B'],several_suppliers:true}},part={lot_id:28,lot_code:'26-11-13-ABCD-001',available_lb:90,supplier_lot:{kind:'pooled',codes:['4471B'],supplier_not_recorded:true}};
  const h=await harness();h.setStock(async()=>({lots:[...b54Lots(),two,part]}));await h.standalone();const scope=h.manual(h.find(node=>node.dataset.shipLots)),select=h.field('shipment_lot_id',scope),search=h.field('shipment_lot_search',scope);
  assert.deepEqual(select.children.at(-2).labels,['26-11-06-ABCD-001 · supplier lot 4471B from more than one supplier (pooled) · 140 lb available','26-11-06-ABCD-001 · lote del proveedor 4471B de más de un proveedor (mezclado) · 140 lb disponibles']);
  assert.deepEqual(select.children.at(-1).labels,['26-11-13-ABCD-001 · supplier lot 4471B, supplier not recorded for part of it (pooled) · 90 lb available','26-11-13-ABCD-001 · lote del proveedor 4471B, proveedor no registrado en una parte (mezclado) · 90 lb disponibles']);
  h.selectLot(24,40,scope);const pounds=h.field('shipment_lot_quantity',scope);
  search.value='4471B';search.oninput();
  assert.deepEqual(select.children.map(option=>option.value),['21','22','24','27','28'],'every CNS lot with that number, plus the lot already chosen');
  assert.equal(select.value,'24');assert.equal(pounds.value,'40');
  h.submit();assert.deepEqual(h.failures,[]);assert.deepEqual(h.tickets[0].body.lot_allocations,[{lot_id:24,quantity_lb:40}]);
});

// Ship follows the pallets (rehearsal of 2026-12-18): with pallets on the floor FL says how much of each line is on them.
test('fill-remaining fills what is on the pallets when FL says the pallets decide, and says so in both languages',async()=>{
  for(const [language,label,words] of [['en','Classic Granola · remaining lb: 10 · on the pallets: 5 lb','Filled from the pallets: 5 lb. The order has 10 lb left; what is not on the pallets is not on this shipment.'],
                                         ['es','Classic Granola · lb pendientes: 10 · en las tarimas: 5 lb','Llenado según las tarimas: 5 lb. Al pedido le quedan 10 lb; lo que no está en las tarimas no va en este envío.']]){
    const h=await harness('ship',language);h.order.ship_from_pallets=true;Object.assign(h.order.lines[0],{remaining_lb:10,case_size_lb:5,on_pallets_lb:5});await h.pick('order');
    const qty=h.find(node=>node.tag==='input'&&node.dataset.lineId===101),note=h.find(node=>node.dataset.filledFromPallets!==undefined);
    assert.equal(qty.parentElement.textContent.startsWith(label),true,qty.parentElement.textContent);assert.equal(note.hidden,true);
    h.find(node=>node.dataset.fillRemaining!==undefined).onclick();
    assert.equal(qty.value,'5');assert.equal(note.hidden,false);assert.equal(note.textContent,words);
    assert.deepEqual(note.labels,['Filled from the pallets: 5 lb. The order has 10 lb left; what is not on the pallets is not on this shipment.','Llenado según las tarimas: 5 lb. Al pedido le quedan 10 lb; lo que no está en las tarimas no va en este envío.']);
    assert.equal(h.find(node=>node.tag==='input'&&node.dataset.lineId===102).value,'0');     // the pallet charge: as before
    h.submit();assert.deepEqual(h.failures,[]);
    assert.deepEqual(h.tickets[0].body.lines.find(line=>line.line_id===101).quantity_lb,5);assert.notEqual(h.tickets[0].body.ship_all,true);
  }
});
test('fill-remaining from the pallets: several lines, a line with nothing on the pallets, never above the line, and the whole order',async()=>{
  const h=await harness();h.order.ship_from_pallets=true;
  Object.assign(h.order.lines[0],{remaining_lb:50,on_pallets_lb:50});
  h.order.lines.push({line_id:105,product_id:1561,product:'Classic Granola',remaining_lb:50,on_pallets_lb:25,line_status:'open'},
                     {line_id:106,product_id:1562,product:'Coconut',remaining_lb:40,on_pallets_lb:0,line_status:'open'},
                     {line_id:107,product_id:1563,product:'Oats',remaining_lb:30,on_pallets_lb:45,line_status:'open'});
  await h.pick('order');const box=id=>h.find(node=>node.tag==='input'&&node.dataset.lineId===id),note=h.find(node=>node.dataset.filledFromPallets!==undefined);
  box(106).value='40';                                                                  // typed before: nothing of it is on a pallet
  h.find(node=>node.dataset.fillRemaining!==undefined).onclick();
  assert.deepEqual([101,105,106,107].map(id=>box(id).value),['50','25','','30']);
  assert.equal(note.textContent,'Filled from the pallets: 105 lb. The order has 170 lb left; what is not on the pallets is not on this shipment.');
  // Another order whose pallets hold all of it: the short words are gone. Then an order without pallets: as before, no words.
  const whole=await harness();whole.order.ship_from_pallets=true;whole.order.lines[0].on_pallets_lb=60;await whole.pick('order');
  whole.find(node=>node.dataset.fillRemaining!==undefined).onclick();
  assert.equal(whole.find(node=>node.tag==='input'&&node.dataset.lineId===101).value,'60');
  assert.equal(whole.find(node=>node.dataset.filledFromPallets!==undefined).textContent,'Filled from the pallets: 60 lb.');
  const plainOrder=await harness();plainOrder.order.lines[0].on_pallets_lb=5;await plainOrder.pick('order');   // no ship_from_pallets: the number is ignored
  plainOrder.find(node=>node.dataset.fillRemaining!==undefined).onclick();
  assert.equal(plainOrder.find(node=>node.tag==='input'&&node.dataset.lineId===101).value,'60');
  assert.equal(plainOrder.find(node=>node.dataset.filledFromPallets!==undefined).hidden,true);
  assert.equal(plainOrder.find(node=>node.tag==='input'&&node.dataset.lineId===101).parentElement.textContent.includes('on the pallets'),false);
  const html=fs.readFileSync('dashboard/entry.html','utf8');assert.match(html,/"entry\.js\?v=54"/);assert.match(html,/ledger-ticket\.js\?v=44"/);
});
