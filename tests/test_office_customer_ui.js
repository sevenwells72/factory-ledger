const {test}=require('node:test');
const assert=require('node:assert/strict'),fs=require('node:fs'),vm=require('node:vm');
const office=require('../dashboard/office-logic.js');
const source=fs.readFileSync('dashboard/office.js','utf8');
const flush=()=>new Promise(resolve=>setImmediate(resolve));
class Element{
 constructor(tag,text=''){this.tag=tag;this.textContent=String(text??'');this.children=[];this.parent=null;this.dataset={};this.value='';this.hidden=false;this.disabled=false;this.type='';this.required=false;this.events={};}
 get textContent(){return this._textContent;}
 set textContent(value){this._textContent=String(value??'');}
 append(child){child.parent=this;this.children.push(child);}
 replaceChildren(...children){for(const child of this.children)child.parent=null;this.children=[];for(const child of children)this.append(child);}
 remove(){if(this.parent)this.parent.children=this.parent.children.filter(child=>child!==this);this.parent=null;}
 get isConnected(){return this.root||!!this.parent?.isConnected;}
 setAttribute(name,value){this[name]=value;}
 addEventListener(name,callback){this.events[name]=callback;}
 reportValidity(){return !this.required||!!this.value.trim();}
 scrollIntoView(){}
}
function descendants(root){return [root,...root.children.flatMap(descendants)];}
async function harness({on=true,create=true,language='en',permissions={},owner=false}={}){
 const documentRoot=new Element('document');documentRoot.root=true;
 for(const id of ['content','resolution','notice','language','sign-out']){const node=new Element('div');node.id=id;documentRoot.append(node);}
 let nextTimer=0;const timers=new Map();
 const nodes=()=>descendants(documentRoot),byId=id=>nodes().find(node=>node.id===id),tickets=[],requests=[],failures=[],events={};
 let resolveRequest=body=>body.kind==='customer'?{outcome:'none',candidates:[]}:
  body.kind==='product'?{outcome:'match',match:{id:44,name:'Test product'}}:
  {outcome:'match',draft:{product_id:body.context.product_id,quantity:body.quantity,unit:body.query}};
 const labelled=new Set();
 const ui={problem:value=>Error(String(value)),setText(node,value){node.textContent=String(value??'');if(value?.en!==undefined){node.labels=[value.en,value.es];labelled.add(node);}else{delete node.labels;labelled.delete(node);}return node;},bind(){},session:{token:'session'},ready:Promise.resolve(on),lang:language,codeText:require('../dashboard/ledger-ui.js').codeText,t:(en,es)=>Object.assign(new String(ui.lang==='es'?es:en),{en,es}),relabel(){for(const element of labelled){if(!element.isConnected){labelled.delete(element);continue;}element.textContent=element.labels[ui.lang==='es'?1:0];}},
  el(tag,text,parent){const element=new Element(tag,text);if(text?.en!==undefined){element.labels=[text.en,text.es];labelled.add(element);}parent?.append(element);return element;},
  notice(message){byId('notice').textContent=message;},failure(error){failures.push(error);},
  async request(path,body){requests.push({path,body});if(path==='/kosher/yoshon-marks')return {available:owner};return path==='/auth/whoami'?{actor:{role:owner?'owner':'office'},permissions:{create_order:true,create_expected_receipt:true,...(create?{create_customer:true}:{}),...permissions}}:resolveRequest(body);},
  ticketCard(host,path,body,options){const ticket={host,path,body,options,invalidated:false};tickets.push(ticket);return {invalidate(){ticket.invalidated=true;host.replaceChildren();}};}
 };
 const context={setTimeout(fn,ms){const key=++nextTimer;timers.set(key,{fn,ms});return key;},clearTimeout(key){timers.delete(key);},FLLedger:ui,FLOffice:office,FLDashboard:{writesEnabled:on},URLSearchParams,location:{search:''},sessionStorage:{getItem(){return null;},removeItem(){}},document:{getElementById:byId},window:{addEventListener(name,callback){events[name]=callback;}}};
 vm.runInNewContext(source,context);await flush();await flush();
 const find=(test,root=documentRoot)=>descendants(root).find(test),button=(text,root)=>find(node=>node.tag==='button'&&node.textContent===text,root);
 async function search(kind,query){const box=find(node=>node.dataset.picker===kind);find(node=>node.tag==='input',box).value=query;await button(language==='es'?'Buscar':'Search',box).onclick();return box;}
 async function open(){await search('customer','New Account');button("Add 'New Account' as a new customer").onclick();}
 return {ui,nodes,find,button,byId,tickets,requests,failures,events,search,open,timers,context,switchLanguage(next){language=ui.lang=next;events['ledger-language']();},async tick(){for(const [key,timer] of [...timers]){timers.delete(key);await timer.fn();}await flush();},setResolver(fn){resolveRequest=fn;}};
}
test('customer prepare sends exactly direct-route fields through its own CUS ticket',()=>{
 const fields={name:'New Account',contact_name:'Pat',email:'pat@example.test',phone:'555-0123',address:'1 Example Road',notes:'Call first',notes_es:'Llamar primero',customer_id:99,active:true};
 assert.deepEqual(office.build('create_customer',fields),{path:'/customers/prepare',prefix:'CUS',body:{client_source:'dashboard',name:fields.name,contact_name:fields.contact_name,email:fields.email,phone:fields.phone,address:fields.address,notes:fields.notes,notes_es:fields.notes_es}});
});
test('existing customer suggestions accept both prepare blockers and commit refusals',()=>{
 const existing={id:12,name:'Existing',active:true};
 assert.deepEqual(office.existingCustomer({blockers:[{code:'CUSTOMER_ALREADY_EXISTS',existing_customer:existing}]}),{...existing,label:'Existing'});
 assert.deepEqual(office.existingCustomer({detail:{error_code:'CUSTOMER_ALREADY_EXISTS',existing_customer:existing}}),{...existing,label:'Existing'});
 assert.equal(office.customerChoice({customer:{id:-1,name:'Wrong'}}),null);
});
test('new customer is hidden when sessions are off or create-customer permission is absent',async()=>{
 const off=await harness({on:false});assert.equal(off.byId('office-form'),undefined);assert.equal(off.requests.length,0);
 const denied=await harness({create:false});await denied.search('customer','Unknown');assert.equal(denied.find(n=>n.dataset.newCustomer!==undefined),undefined);
});
for(const outcome of ['match','ambiguous'])test('office offers a new customer beside similar '+outcome+' suggestions',async()=>{
 const h=await harness(),existing={id:88,name:'Sunshine Bakery'};
 h.setResolver(()=>outcome==='match'?{outcome,match:existing}:{outcome,candidates:[existing]});
 const picker=await h.search('customer','Sunrise Bakery');
 assert.ok(h.button('Sunshine Bakery',picker),'The existing customer remains an option');
 const add=h.button("Add 'Sunrise Bakery' as a new customer",picker);
 assert.ok(add,'The first search page offers the typed name as a new customer');
 add.onclick();assert.equal(h.find(n=>n.name==='name').value,'Sunrise Bakery');
 assert.equal(h.tickets.length,0,'Choosing Add only opens the customer form');
});
test('inline customer prepares separately, keeps order fields and selects only after Record',async()=>{
 const h=await harness();h.find(n=>n.name==='customer_po').value='000NEW';h.find(n=>n.name==='quantity').value='2';h.find(n=>n.name==='unit').value='cases';
 await h.open();h.find(n=>n.name==='contact_name').value='Pat';h.button('Prepare customer').onclick();
 const customer=h.tickets[0];assert.equal(customer.path,'/customers/prepare');assert.equal(customer.body.contact_name,'Pat');assert.equal(customer.options.receiptPrefix,'CUS');assert.equal(h.button("Add 'New Account' as a new customer").disabled,true);
 assert.equal(h.requests.some(request=>request.path.endsWith('/commit')),false);assert.ok(!h.find(n=>n.dataset.picker==='customer').children.at(-1).textContent.startsWith('Selected:'));
 customer.options.onRecorded({customer_id:77,name:'New Account',customer:{id:77,name:'New Account'},receipt_number:'CUS-261015-001'});
 assert.equal(h.find(n=>n.dataset.picker==='customer').children.at(-1).textContent,'Selected: New Account');
 assert.equal(h.find(n=>n.name==='customer_po').value,'000NEW');assert.equal(h.find(n=>n.name==='quantity').value,'2');
 const product=await h.search('product','Test');h.find(n=>n.tag==='button'&&n.textContent==='Test product',product).onclick();
 await h.byId('office-form').onsubmit({preventDefault(){}});assert.equal(h.tickets[1].path,'/sales/orders/prepare');assert.equal(h.tickets[1].body.customer_id,77);assert.equal(h.tickets[1].body.customer_po,'000NEW');
 assert.equal(h.tickets[1].body.lines[0].quantity,2);assert.deepEqual(h.failures,[]);
});
test('duplicate suggests existing customer and inactive customers stay unavailable',async()=>{
 const h=await harness();await h.open();h.button('Prepare customer').onclick();const ticket=h.tickets[0];
 ticket.options.onPrepared({blockers:[{code:'CUSTOMER_ALREADY_EXISTS',existing_customer:{id:88,name:'Existing Account',active:false}}]});assert.equal(h.button('Use existing customer: Existing Account'),undefined);
 ticket.options.onFailure({result:{detail:{existing_customer:{id:88,name:'Existing Account',active:true}}}});h.button('Use existing customer: Existing Account').onclick();
 assert.equal(ticket.invalidated,true);assert.equal(h.find(n=>n.dataset.picker==='customer').children.at(-1).textContent,'Selected: Existing Account');assert.equal(h.button('Prepare draft').disabled,false);
});
test('changing customer search cancels a pending draft and ignores its late receipt',async()=>{
 const h=await harness();await h.open();h.button('Prepare customer').onclick();const ticket=h.tickets[0],input=h.find(n=>n.tag==='input',h.find(n=>n.dataset.picker==='customer'));
 input.value='Different';input.oninput();assert.equal(ticket.invalidated,true);ticket.options.onRecorded({customer:{id:99,name:'Old choice'}});
 assert.equal(input.value,'Different');assert.equal(h.button('Prepare draft').disabled,false);
});

test('signing out removes inline controls and ignores the previous draft receipt',async()=>{
 const h=await harness();await h.open();h.button('Prepare customer').onclick();const ticket=h.tickets[0];h.ui.session.token=null;await h.events['ledger-signout']();
 ticket.options.onRecorded({customer:{id:99,name:'Old choice'}});assert.equal(h.byId('office-form'),undefined);assert.equal(h.find(n=>n.dataset.newCustomer!==undefined),undefined);
});

test('customer review displays contact details before Record',()=>{
 const ledger=require('../dashboard/ledger-ui.js'),html=ledger.draftHtml({customer:{name:'New Account',contact_name:'Pat',email:'pat@example.test',phone:'555-0123',address:'1 Example Road'}});
 for(const detail of ['Contact name','Pat','Email','pat@example.test','Phone','555-0123','Address','1 Example Road'])assert.ok(html.includes(detail),detail);
});


test('prominent New customer opens an empty customer form without a search',async()=>{
 const h=await harness();h.button('New customer').onclick();
 assert.equal(h.byId('office-action').value,'create_customer');assert.equal(h.find(n=>n.name==='name').value,'');
 assert.equal(h.requests.some(request=>request.path==='/resolve'),false);assert.equal(h.find(n=>n.dataset.picker==='customer'),undefined);
 h.find(n=>n.name==='name').value='New Account';await h.byId('office-form').onsubmit({preventDefault(){}});
 assert.equal(h.tickets[0].path,'/customers/prepare');assert.equal(h.tickets[0].body.name,'New Account');
 h.tickets[0].options.onCancel();assert.equal(h.tickets[0].invalidated,true);assert.equal(h.find(n=>n.name==='name').value,'');
});
test('exact Setton Farms Add opens editor and duplicate refusal offers existing selection',async()=>{
 const h=await harness(),existing={id:5,name:'Setton Farms',active:true};h.setResolver(()=>({outcome:'match',match:existing}));
 const box=await h.search('customer','Setton Farms');const add=h.button("Add 'Setton Farms' as a new customer",box);
 assert.equal(add.className,'new-customer-option secondary');assert.ok(h.find(n=>n.tag==='hr',box));assert.ok(h.button('Setton Farms',box));
 add.onclick();assert.equal(h.find(n=>n.name==='name').value,'Setton Farms');assert.equal(h.tickets.length,0);
 h.button('Prepare customer').onclick();const ticket=h.tickets[0];assert.equal(ticket.body.name,'Setton Farms');
 ticket.options.onPrepared({can_commit:false,blockers:[{code:'CUSTOMER_ALREADY_EXISTS',message_en:"Customer 'Setton Farms' already exists",existing_customer:existing}]});
 h.button('Use existing customer: Setton Farms').onclick();assert.equal(ticket.invalidated,true);
 assert.equal(h.find(n=>n.dataset.picker==='customer').children.at(-1).textContent,'Selected: Setton Farms');assert.equal(h.tickets.length,1);
});
test('typing the first character debounces once (150 ms); Enter cancels the queued search',async()=>{
 const h=await harness(),box=h.find(n=>n.dataset.picker==='customer'),input=h.find(n=>n.tag==='input',box);
 input.value='S';input.oninput();assert.equal(h.timers.size,1);assert.equal([...h.timers.values()][0].ms,150);
 input.value='Se';input.oninput();input.value='Set';input.oninput();
 assert.equal(h.timers.size,1);assert.equal(h.requests.filter(r=>r.path==='/resolve').length,0);
 await h.tick();assert.equal(h.requests.filter(r=>r.path==='/resolve').length,1);assert.equal(h.requests.at(-1).body.query,'Set');
 input.value='Setton';input.oninput();await input.onkeydown({key:'Enter',preventDefault(){}});await flush();
 assert.equal(h.timers.size,0);assert.equal(h.requests.filter(r=>r.path==='/resolve').length,2);
 input.value='  ';input.oninput();assert.equal(h.timers.size,0,'Blank text never searches');
});
test('narrowing keeps earlier suggestions visible but unclickable until new ones arrive',async()=>{
 const h=await harness(),box=h.find(n=>n.dataset.picker==='customer'),input=h.find(n=>n.tag==='input',box);
 const all=[{id:1,name:'Sunshine Granola'},{id:2,name:'Sunshine Bakery'},{id:3,name:'Setton Farms'}];
 h.setResolver(body=>({outcome:'ambiguous',candidates:all.filter(c=>c.name.toLowerCase().startsWith(body.query.toLowerCase()))}));
 input.value='S';input.oninput();await h.tick();
 assert.ok(h.button('Setton Farms',box)&&h.button('Sunshine Bakery',box));
 input.value='Sun';input.oninput();
 const stale=h.button('Setton Farms',box),add=h.find(n=>n.dataset.newCustomer!==undefined,box);
 assert.ok(stale&&stale.disabled,'Earlier suggestion stays visible but disabled');assert.ok(add&&add.disabled,'Stale Add-as-new is disabled');
 await h.tick();assert.equal(h.button('Setton Farms',box),undefined);
 assert.equal(h.button('Sunshine Granola',box).disabled,false);assert.ok(h.find(n=>n.dataset.newCustomer!==undefined&&!n.disabled,box));
 input.value='';input.oninput();assert.equal(box.children.find(n=>n.className==='picker-options').children.length,0);
});
test('a single confident match is still listed with every other suggestion',async()=>{
 const h=await harness(),box=h.find(n=>n.dataset.picker==='customer'),farm={id:7,name:'Big Farm Supply'};
 h.setResolver(()=>({outcome:'match',match:farm,candidates:[farm,{id:8,name:'Farmhouse Co'}]}));
 await h.search('customer','farm');
 assert.ok(h.button('Big Farm Supply',box)&&h.button('Farmhouse Co',box));
 assert.notEqual(box.children.at(-1).textContent,'Selected: Big Farm Supply','Nothing is chosen without a tap');
});
test('arrow keys move between suggestions and back to the search box',async()=>{
 const h=await harness(),box=h.find(n=>n.dataset.picker==='customer'),input=h.find(n=>n.tag==='input',box),doc=h.context.document;
 h.setResolver(()=>({outcome:'ambiguous',candidates:[{id:1,name:'Sunshine Granola'},{id:2,name:'Sunshine Bakery'}]}));
 await h.search('customer','sun');const list=box.children.find(n=>n.className==='picker-options');
 for(const node of [input,...list.children])node.focus=()=>{doc.activeElement=node;};
 const key=(target,name)=>{let stopped=false;target({key:name,preventDefault(){stopped=true;}});return stopped;};
 assert.ok(key(input.onkeydown,'ArrowDown'));assert.equal(doc.activeElement.textContent,'Sunshine Granola');
 key(list.onkeydown,'ArrowDown');assert.equal(doc.activeElement.textContent,'Sunshine Bakery');
 key(list.onkeydown,'ArrowUp');key(list.onkeydown,'ArrowUp');assert.equal(doc.activeElement,input);
 key(input.onkeydown,'ArrowDown');key(list.onkeydown,'Escape');assert.equal(doc.activeElement,input);
});
test('a pending search cannot replace the worker selected customer',async()=>{
 const h=await harness();let finish;h.setResolver(()=>new Promise(resolve=>{finish=resolve;}));
 const box=h.find(n=>n.dataset.picker==='customer'),input=h.find(n=>n.tag==='input',box);input.value='Setton';const pending=h.button('Search',box).onclick();
 input.value='Different';input.oninput();finish({outcome:'match',match:{id:5,name:'Setton Farms'}});await pending;
 assert.equal(h.button('Setton Farms',box),undefined);assert.equal(input.value,'Different');
});
test('expected delivery cases show calculated pounds and send only existing expected pounds contract',async()=>{
 const h=await harness();h.find(n=>n.dataset.officeStart==='create_expected_receipt').onclick();
 h.setResolver(body=>({outcome:'match',match:{id:body.kind==='supplier'?12:44,name:body.kind==='supplier'?'Supplier':'Sunflower Seeds'}}));
 for(const [kind,query] of [['supplier','Supplier'],['product','Sunflower']]){const box=await h.search(kind,query);h.find(n=>n.tag==='button'&&n.textContent===(kind==='supplier'?'Supplier':'Sunflower Seeds'),box).onclick();}
 const mode=h.find(n=>n.name==='expected_unit');mode.value='cases';mode.onchange();
 const cases=h.find(n=>n.name==='expected_cases'),size=h.find(n=>n.name==='expected_case_size');cases.value='10';size.value='25';size.oninput();
 assert.equal(h.find(n=>n.name==='expected_qty').value,250);await h.byId('office-form').onsubmit({preventDefault(){}});
 assert.equal(h.tickets[0].body.expected_qty,250);assert.equal(h.tickets[0].body.expected_cases,undefined);
});


for(const language of ['en','es'])test('direct new-customer start and duplicate choice are translated in '+language,async()=>{
 const h=await harness({language}),spanish=language==='es';h.button(spanish?'Cliente nuevo':'New customer').onclick();
 h.find(n=>n.name==='name').value='Setton Farms';await h.byId('office-form').onsubmit({preventDefault(){}});
 assert.ok(h.button(spanish?'Preparar cliente':'Prepare customer'));const ticket=h.tickets[0];
 ticket.options.onPrepared({blockers:[{code:'CUSTOMER_ALREADY_EXISTS',existing_customer:{id:5,name:'Setton Farms',active:true}}]});
 h.button((spanish?'Usar cliente existente: ':'Use existing customer: ')+'Setton Farms').onclick();
 assert.equal(h.byId('office-action').value,'create_order');assert.equal(h.find(n=>n.dataset.picker==='customer').children.at(-1).textContent,(spanish?'Seleccionado: ':'Selected: ')+'Setton Farms');
});

for(const language of ['en','es'])for(const action of ['create_order','add_order_lines'])test(action+' distinguishes cases and boxes on every order line in '+language,async()=>{
 const h=await harness({language,permissions:{add_order_lines:true}}),spanish=language==='es';
 const selector=h.byId('office-action');selector.value=action;selector.onchange();
 h.button(spanish?'Agregar línea':'Add line').onclick();
 const units=h.nodes().filter(node=>node.name==='unit');assert.equal(units.length,2);
 for(const unit of units){
  const label=value=>unit.children.find(option=>option.value===value).textContent;
  assert.equal(label('cases'),spanish?'Cajones':'Cases');assert.equal(label('boxes'),spanish?'Cajas':'Boxes');
  assert.notEqual(label('cases'),label('boxes'));assert.equal(label('pouches'),spanish?'Bolsitas → cajones':'Pouches → cases');
 }
});
for(const language of ['en','es'])test('expected delivery uses the same case word for mode, quantity, size and help in '+language,async()=>{
 const h=await harness({language}),spanish=language==='es';h.find(node=>node.dataset.officeStart==='create_expected_receipt').onclick();
 const mode=h.find(node=>node.name==='expected_unit'),cases=h.find(node=>node.name==='expected_cases'),size=h.find(node=>node.name==='expected_case_size');
 assert.equal(mode.children.find(option=>option.value==='cases').textContent,spanish?'Cajones':'Cases');
 assert.equal(cases.parent.textContent,spanish?'Cajones':'Cases');assert.equal(size.parent.textContent,spanish?'Tamaño de cajón (lb cada uno)':'Case size (lb each)');
 mode.value='cases';mode.onchange();
 const help=spanish?'Ingresa cajones y lb por cajón para calcular el total.':'Enter cases and lb per case to calculate the total.';
 assert.ok(h.find(node=>node.textContent===help));cases.value='10';size.value='25';size.oninput();
 assert.ok(h.find(node=>node.textContent===(spanish?'Total esperado: ':'Expected total: ')+'250 lb'));
});
for(const language of ['en','es'])test('pouch conversion uses the same case word on the form and Office draft in '+language,async()=>{
 const h=await harness({language}),spanish=language==='es';
 h.setResolver(body=>body.kind==='unit'?{outcome:'match',draft:{product_id:44,quantity:2,unit:'cases'},conversion:{from_quantity:24}}:{outcome:'match',match:{id:body.kind==='customer'?12:44,name:body.kind==='customer'?'Customer':'Product'}});
 for(const kind of ['customer','product']){const box=await h.search(kind,kind);h.button(kind==='customer'?'Customer':'Product',box).onclick();}
 h.find(node=>node.name==='quantity').value='24';h.find(node=>node.name==='unit').value='pouches';
 await h.byId('office-form').onsubmit({preventDefault(){}});
 assert.deepEqual(h.failures,[]);assert.equal(h.tickets[0].body.lines[0].quantity,2);assert.equal(h.tickets[0].body.lines[0].unit,'cases');
 const expected=spanish?'24 bolsitas → 2 cajones':'24 pouches → 2 cases';
 assert.equal(h.nodes().filter(node=>node.textContent===expected).length,2,'The line and draft both explain the same conversion');
});
test('switching Office languages relabels pouch conversion in place without changing the draft',async()=>{
 const h=await harness();
 h.setResolver(body=>body.kind==='unit'?{outcome:'match',draft:{product_id:44,quantity:2,unit:'cases'},conversion:{from_quantity:24}}:{outcome:'match',match:{id:body.kind==='customer'?12:44,name:body.kind==='customer'?'Customer':'Product'}});
 for(const kind of ['customer','product']){const box=await h.search(kind,kind);h.button(kind==='customer'?'Customer':'Product',box).onclick();}
 const quantity=h.find(node=>node.name==='quantity'),unit=h.find(node=>node.name==='unit');quantity.value='24';unit.value='pouches';
 await h.byId('office-form').onsubmit({preventDefault(){}});const ticket=h.tickets[0],body=JSON.stringify(ticket.body),form=h.byId('office-form');
 for(const [language,expected,cases,boxes] of [['es','24 bolsitas → 2 cajones','Cajones','Cajas'],['en','24 pouches → 2 cases','Cases','Boxes']]){
  h.switchLanguage(language);assert.equal(h.nodes().filter(node=>node.textContent===expected).length,2);
  assert.equal(unit.children.find(option=>option.value==='cases').textContent,cases);assert.equal(unit.children.find(option=>option.value==='boxes').textContent,boxes);
  assert.equal(h.byId('office-form'),form);assert.equal(form.hidden,true);assert.equal(quantity.value,'24');assert.equal(unit.value,'pouches');assert.equal(h.tickets.length,1);assert.equal(ticket.invalidated,false);assert.equal(JSON.stringify(ticket.body),body);
 }
});
test('switching Office languages relabels expected-delivery help and calculated total without clearing quantities',async()=>{
 const h=await harness();h.find(node=>node.dataset.officeStart==='create_expected_receipt').onclick();
 const mode=h.find(node=>node.name==='expected_unit'),cases=h.find(node=>node.name==='expected_cases'),size=h.find(node=>node.name==='expected_case_size'),pounds=h.find(node=>node.name==='expected_qty');mode.value='cases';mode.onchange();
 h.switchLanguage('es');assert.ok(h.find(node=>node.textContent==='Ingresa cajones y lb por cajón para calcular el total.'));assert.equal(cases.parent.textContent,'Cajones');assert.equal(size.parent.textContent,'Tamaño de cajón (lb cada uno)');
 h.switchLanguage('en');assert.ok(h.find(node=>node.textContent==='Enter cases and lb per case to calculate the total.'));
 cases.value='10';size.value='25';size.oninput();
 for(const [language,total] of [['es','Total esperado: 250 lb'],['en','Expected total: 250 lb']]){h.switchLanguage(language);assert.ok(h.find(node=>node.textContent===total));assert.equal(cases.value,'10');assert.equal(size.value,'25');assert.equal(pounds.value,250);assert.equal(mode.value,'cases');}
 assert.equal(h.tickets.length,0);
});
for(const action of ['approve_so','approve_er'])test(action+' distinguishes extracted case and box units and relabels them in place',async()=>{
 const h=await harness(),selector=h.byId('office-action');selector.value=action;selector.onchange();
 const lines=[{description:'Case product',quantity:3,unit:'cases',quantity_lb:75},{description:'Box product',quantity:4,unit:'boxes',quantity_lb:100}];
 h.setResolver(()=>({status:'extracted',document_kind:action==='approve_so'?'sales':'purchase',original_filename:'packing-list.pdf',extraction:{lines}}));
 h.find(node=>node.name==='document_id').value='41';await h.button('Load extracted document').onclick();
 for(const [language,caseText,boxText] of [['en','Extracted: 3 Cases','Extracted: 4 Boxes'],['es','Extraído: 3 Cajones','Extraído: 4 Cajas'],['en','Extracted: 3 Cases','Extracted: 4 Boxes']]){
  h.switchLanguage(language);assert.ok(h.find(node=>node.textContent===caseText));assert.ok(h.find(node=>node.textContent===boxText));
  assert.deepEqual(h.nodes().filter(node=>node.name==='quantity_lb').map(node=>node.value),[75,100]);
 }
 assert.deepEqual(lines.map(line=>line.unit),['cases','boxes']);assert.equal(h.tickets.length,0);assert.deepEqual(h.failures,[]);
});

test('Office selected-record status refreshes in both languages without changing the selected customer',async()=>{
 const h=await harness();h.setResolver(()=>({outcome:'match',match:{id:7,label:'Setton Farms'}}));const box=await h.search('customer','Setton');h.find(node=>node.tag==='button',h.find(node=>node.className==='picker-options',box)).onclick();assert.ok(h.find(node=>node.textContent==='Selected: Setton Farms'));h.ui.lang='es';h.events['ledger-language']();assert.ok(h.find(node=>node.textContent==='Seleccionado: Setton Farms'));h.ui.lang='en';h.events['ledger-language']();assert.ok(h.find(node=>node.textContent==='Selected: Setton Farms'));
});

// ---------------------------------------------------------------------------
// Order picker: an exact order code selects; nothing selected marks the picker.
// ---------------------------------------------------------------------------
const orderRows=[{id:41,name:'SO-261116-001',label:'SO-261116-001',order_number:'SO-261116-001',customer_po:'PO-9'},{id:44,name:'SO-261116-004',label:'SO-261116-004',order_number:'SO-261116-004',customer_po:'PO-9'}];
function orderResolver(h,extra={}){
 const base=h.ui.request;
 h.ui.request=async(path,body)=>{h.requests.push({path,body});
  if(path==='/auth/whoami')return {permissions:{cancel_order:true,create_order:true}};
  if(path==='/resolve'&&body.kind==='order')return {outcome:'ambiguous',candidates:orderRows.filter(r=>r.order_number.includes(body.query.trim().toUpperCase())||r.customer_po===body.query.trim())};
  if(extra[path])return extra[path](body);
  if(/^\/sales\/orders\/\d+(\/office-options)?$/.test(path))return {order_id:44,order_number:'SO-261116-004',lines:[]};
  return base(path,body);};
}
async function officeAction(h,action){const selector=h.find(n=>n.id==='office-action');selector.value=action;selector.onchange();await flush();}
test('typing an exact order code and pressing Search selects it without a click',async()=>{
 const h=await harness({permissions:{cancel_order:true}});orderResolver(h);await officeAction(h,'cancel_order');
 const box=await h.search('order','SO-261116-004');await flush();
 assert.equal(h.find(n=>n.tag==='input',box).value,'SO-261116-004');
 assert.ok(h.nodes().some(n=>n.textContent==='Selected: SO-261116-004'),'shows Selected: CODE like the related picker');
 assert.ok(h.requests.some(r=>r.path==='/sales/orders/44'),'loads the chosen order');
 assert.equal(h.find(n=>n.className==='picker-options',box).children.length,0,'no result left to click');
});
test('Enter runs Search and an exact code auto-selects; a PO or part of a code does not',async()=>{
 const h=await harness({permissions:{cancel_order:true}});orderResolver(h);await officeAction(h,'cancel_order');
 const box=h.find(n=>n.dataset.picker==='order'),input=h.find(n=>n.tag==='input',box);
 input.value='SO-261116-00';input.oninput();await input.onkeydown({key:'Enter',preventDefault(){}});await flush();
 assert.equal(h.timers.size,0,'Enter replaced the queued typeahead search');
 assert.ok(!h.nodes().some(n=>String(n.textContent).startsWith('Selected:')),'part of a code is still a choice');
 assert.equal(h.find(n=>n.className==='picker-options',box).children.length,2);
 input.value='PO-9';input.oninput();await input.onkeydown({key:'Enter',preventDefault(){}});await flush();
 assert.ok(!h.nodes().some(n=>String(n.textContent).startsWith('Selected:')),'a customer PO is never an exact order code');
 input.value='so-261116-001';input.oninput();await input.onkeydown({key:'Enter',preventDefault(){}});await flush();
 assert.ok(h.nodes().some(n=>n.textContent==='Selected: SO-261116-001'));
});
test('Prepare with no order chosen marks the order picker with the message',async()=>{
 const h=await harness({permissions:{cancel_order:true}});orderResolver(h);await officeAction(h,'cancel_order');
 const box=h.find(n=>n.dataset.picker==='order'),input=h.find(n=>n.tag==='input',box);
 input.value='SO-261116-00';
 await h.find(n=>n.id==='office-form').onsubmit({preventDefault(){}});await flush();
 const status=box.children.find(n=>n.role==='status');
 assert.equal(status.className,'bad');
 assert.match(status.textContent,/^Choose the sales order: tap a search result, or type its full code/);
 assert.equal(input['aria-invalid'],'true');
 assert.equal(h.failures.length,1,'the banner says NOT recorded too');
 assert.ok(!h.requests.some(r=>/\/prepare$/.test(r.path)),'nothing was prepared');
 input.value='SO-261116-004';input.oninput();assert.equal(status.className,'','typing clears the mark');
});

// ---------------------------------------------------------------------------
// Cancel as duplicate panel: suggestion, both sides, one Confirm -> prepare + commit.
// ---------------------------------------------------------------------------
const side=(id,code,extra={})=>({order_id:id,order_number:code,customer_id:7,customer:'Hialeah',customer_po:'PO-9',state:'open',state_reason:null,created_date:'11/16/26',created_time:'9:00 AM',created_by:'Luz',fulfillment:'unshipped',shipped_lb:0,lines:[{product:'Granola',quantity:2,unit:'cases',quantity_lb:50,line_status:'pending'}],...extra});
function duplicateHarness(h,{check,original,prepared,saved,delay}){
 h.context.FLReceipts={link:number=>'receipt.html?number='+number};
 h.ui.errorText=(result)=>(result.blockers||[]).map(b=>b.message).join('\n')||result.detail?.message||'failed';
 h.ui.recorded=result=>typeof result?.receipt_number==='string';
 orderResolver(h,{
  '/sales/orders/44/duplicate-check':()=>delay?delay.then(()=>check):check,
  '/sales/orders/44/duplicate-check?original=41':()=>({...check,original}),
  '/sales/orders/44/cancel/prepare':()=>prepared,
  '/tickets/T1/commit':body=>typeof saved==='function'?saved(body):saved});
}
test('duplicate panel suggests the original, prefills the note and confirms with prepare then commit',async()=>{
 const h=await harness({permissions:{cancel_order:true}});
 duplicateHarness(h,{check:{order:side(44,'SO-261116-004'),blockers:[],cancellable:true,reservations:{count:1,quantity_lb:50},suggestion:{...side(41,'SO-261116-001'),matches:['customer_po','lines']},candidates:[],window_days:7},
  prepared:{ticket:'T1',payload_hash:'h',blockers:[],warnings:[],can_commit:true,draft:{reservations_released:[{id:1,quantity_lb:50}]}},
  saved:{receipt_number:'ORD-261116-009',reservations_released:[{id:1}]}});
 await officeAction(h,'cancel_duplicate');
 await h.search('order','SO-261116-004');await flush();
 const panel=h.find(n=>n.id==='duplicate-cancel'),text=()=>h.nodes().map(n=>n.textContent).join('\n');
 assert.ok(panel);
 assert.match(text(),/Cancel this order \(duplicate\)/);assert.match(text(),/Keep this order \(original\)/);
 assert.match(text(),/Suggested: same customer and same customer PO and same items and quantities/);
 assert.match(text(),/SO-261116-004 holds 1 stock reservation\(s\), 50 lb\. Cancelling releases them/);
 assert.equal(h.find(n=>n.name==='note').value,'Duplicate of SO-261116-001');
 assert.ok(h.nodes().some(n=>n.textContent==='Reason: Duplicate'));
 const confirm=h.find(n=>n.dataset.duplicateConfirm!==undefined);
 assert.equal(confirm.disabled,false);assert.equal(confirm.textContent,'Confirm: cancel SO-261116-004 as a duplicate of SO-261116-001');
 await confirm.onclick();await flush();
 const writes=h.requests.filter(r=>r.body!==undefined&&r.path!=='/resolve');
 assert.deepEqual(writes.map(r=>r.path),['/sales/orders/44/cancel/prepare','/tickets/T1/commit']);
 assert.deepEqual(writes[0].body,{client_source:'dashboard',reason:'duplicate',related_so_id:41,note:'Duplicate of SO-261116-001'});
 assert.equal(JSON.stringify(writes[1].body),JSON.stringify({payload_hash:'h',acknowledged_warnings:[]}));
 assert.match(text(),/Cancelled SO-261116-004 as a duplicate of SO-261116-001\./);
 assert.match(text(),/SO-261116-001 stays as it was\. 1 reservation\(s\) on SO-261116-004 were released\./);
 assert.ok(h.nodes().some(n=>n.textContent==='ORD-261116-009'&&n.href==='receipt.html?number=ORD-261116-009'));
 assert.equal(confirm.hidden,true,'one confirm only');
});
test('duplicate panel blocks shipped orders and a cancelled or self original, and never commits a blocked draft',async()=>{
 const shipped=await harness({permissions:{cancel_order:true}});
 duplicateHarness(shipped,{check:{order:side(44,'SO-261116-004',{fulfillment:'partial',shipped_lb:25}),blockers:[{code:'ORDER_ALREADY_SHIPPED',message:'SO-261116-004 has recorded shipments (25 lb); an order with shipped pounds cannot be cancelled. Close it instead.'}],cancellable:false,reservations:{count:0,quantity_lb:0},suggestion:{...side(41,'SO-261116-001'),matches:['lines']},candidates:[],window_days:7}});
 await officeAction(shipped,'cancel_duplicate');await shipped.search('order','SO-261116-004');await flush();
 assert.equal(shipped.find(n=>n.dataset.duplicateConfirm!==undefined).disabled,true);
 assert.ok(shipped.nodes().some(n=>n.dataset.problem==='ORDER_ALREADY_SHIPPED'&&/cannot be cancelled/.test(n.textContent)));

 const h=await harness({permissions:{cancel_order:true}});
 duplicateHarness(h,{check:{order:side(44,'SO-261116-004'),blockers:[],cancellable:true,reservations:{count:0,quantity_lb:0},suggestion:null,candidates:[],window_days:7},
  original:{...side(41,'SO-261116-001',{state:'cancelled'}),problems:[{code:'RELATED_SO_CANCELLED',blocks:true,message:'SO-261116-001 is already cancelled. Choose the order that stays.'}]},
  prepared:{ticket:'T1',payload_hash:'h',blockers:[{code:'RELATED_SO_CANCELLED',message:'already cancelled'}],warnings:[],can_commit:false}});
 await officeAction(h,'cancel_duplicate');await h.search('order','SO-261116-004');await flush();
 assert.ok(h.nodes().some(n=>/^No likely original found/.test(n.textContent)));
 const confirm=h.find(n=>n.dataset.duplicateConfirm!==undefined);
 assert.equal(confirm.disabled,true,'no original yet');
 await h.search('original','SO-261116-001');await flush();
 assert.ok(h.nodes().some(n=>n.dataset.problem==='RELATED_SO_CANCELLED'));
 assert.equal(confirm.disabled,true);
 await confirm.onclick();await flush();
 assert.ok(!h.requests.some(r=>/\/prepare$|\/commit$/.test(r.path)),'a blocked panel sends nothing');
});

const ready=(extra={})=>({order:side(44,'SO-261116-004'),blockers:[],cancellable:true,reservations:{count:0,quantity_lb:0},suggestion:{...side(41,'SO-261116-001'),matches:['customer_po']},candidates:[],window_days:7,...extra});
test('reservations added after the panel loaded stop the cancel and ask again (no silent release)',async()=>{
 const h=await harness({permissions:{cancel_order:true}});let commits=0;
 duplicateHarness(h,{check:ready(),prepared:{ticket:'T1',payload_hash:'h',blockers:[],warnings:[],can_commit:true,draft:{reservations_released:[{id:9,quantity_lb:25}]}},saved:()=>{commits++;return {receipt_number:'ORD-261116-010',reservations_released:[{id:9}]};}});
 await officeAction(h,'cancel_duplicate');await h.search('order','SO-261116-004');await flush();
 const confirm=h.find(n=>n.dataset.duplicateConfirm!==undefined);
 await confirm.onclick();await flush();
 assert.equal(commits,0,'nothing committed');
 assert.ok(h.nodes().some(n=>/^NOT cancelled yet — stock reservations on SO-261116-004 changed/.test(n.textContent)&&/releases 1 reservation\(s\), 25 lb/.test(n.textContent)));
 assert.ok(h.nodes().some(n=>n.dataset.reservations!==undefined&&/holds 1 stock reservation\(s\), 25 lb/.test(n.textContent)),'the panel now shows the new facts');
 await confirm.onclick();await flush();
 assert.equal(commits,1,'the second, informed Confirm cancels');
});
test('a lost commit answer keeps the same ticket: Check again re-sends it and never prepares twice',async()=>{
 const h=await harness({permissions:{cancel_order:true}});let attempts=0;
 duplicateHarness(h,{check:ready(),prepared:{ticket:'T1',payload_hash:'h',blockers:[],warnings:[],can_commit:true,draft:{reservations_released:[]}},
  saved:()=>{attempts++;if(attempts===1){const e=Error('Network');e.transport=true;throw e;}return {receipt_number:'ORD-261116-011',reservations_released:[],replayed:true};}});
 await officeAction(h,'cancel_duplicate');await h.search('order','SO-261116-004');await flush();
 const confirm=h.find(n=>n.dataset.duplicateConfirm!==undefined);
 await confirm.onclick();await flush();
 assert.ok(h.nodes().some(n=>/^NOT CONFIRMED — the connection dropped/.test(n.textContent)));
 assert.ok(!h.nodes().some(n=>/^NOT cancelled/.test(n.textContent)),'never claims it failed');
 assert.equal(confirm.textContent,'Check again');assert.equal(confirm.disabled,false);
 assert.equal(h.find(n=>n.name==='note').disabled,true,'inputs frozen while the outcome is unknown');
 await confirm.onclick();await flush();
 assert.equal(h.requests.filter(r=>/\/prepare$/.test(r.path)).length,1,'prepared once');
 assert.equal(h.requests.filter(r=>r.path==='/tickets/T1/commit').length,2,'same ticket re-sent');
 assert.ok(h.nodes().some(n=>/^Cancelled SO-261116-004 as a duplicate of SO-261116-001\./.test(n.textContent)));
});
test('typing an original while the duplicate is still loading does not lose the duplicate',async()=>{
 const h=await harness({permissions:{cancel_order:true}});let release;const delay=new Promise(r=>{release=r;});
 duplicateHarness(h,{check:ready({suggestion:null}),delay,original:{...side(41,'SO-261116-001'),problems:[]}});
 await officeAction(h,'cancel_duplicate');
 const pending=h.search('order','SO-261116-004');await flush();
 const input=h.find(n=>n.tag==='input',h.find(n=>n.dataset.picker==='original'));input.value='SO-26';input.oninput();
 release();await pending;await flush();await flush();
 assert.ok(h.nodes().some(n=>/^No likely original found/.test(n.textContent)),'duplicate facts arrived');
 await h.search('original','SO-261116-001');await flush();
 const confirm=h.find(n=>n.dataset.duplicateConfirm!==undefined);
 assert.equal(confirm.disabled,false);assert.equal(confirm.textContent,'Confirm: cancel SO-261116-004 as a duplicate of SO-261116-001');
});

// Cancel order: only the reason is required (Michael, 2026-11-17).
async function cancelWithRelated(related,reason='duplicate'){
 const h=await harness({permissions:{cancel_order:true}});orderResolver(h);await officeAction(h,'cancel_order');
 await h.search('order','SO-261116-004');await flush();
 h.find(n=>n.name==='reason').value=reason;
 assert.equal(h.find(n=>n.name==='note').required,false,'Reason note is optional');
 const input=h.find(n=>n.tag==='input',h.find(n=>n.dataset.picker==='related'));
 if(related!==undefined)input.value=related;
 await h.byId('office-form').onsubmit({preventDefault(){}});await flush();
 return h;
}
test('cancel order prepares with the reason alone for every reason, related order and note blank',async()=>{
 for(const reason of ['customer_cancelled','cns_declined','duplicate','superseded','other']){
  const h=await cancelWithRelated(undefined,reason);
  assert.equal(h.failures.length,0,reason);assert.equal(h.tickets.length,1,reason);
  assert.equal(h.tickets[0].path,'/sales/orders/44/cancel/prepare');
  assert.equal(h.tickets[0].body.reason,reason);
  assert.equal('related_so_id' in h.tickets[0].body,false,reason);
  assert.notEqual(h.find(n=>n.tag==='input',h.find(n=>n.dataset.picker==='related'))['aria-invalid'],'true',reason);
 }
});
test('typed related order text that was never matched is flagged, not silently dropped',async()=>{
 const h=await cancelWithRelated('SO-NOT-FOUND');
 assert.equal(h.tickets.length,0,'nothing prepared');
 assert.equal(h.failures.length,1);
 assert.match(String(h.failures[0].message),/related order/i);
 assert.equal(h.find(n=>n.tag==='input',h.find(n=>n.dataset.picker==='related'))['aria-invalid'],'true');
 // Clearing the text lets the cancel prepare with the reason alone.
 const cleared=await cancelWithRelated('   ');
 assert.equal(cleared.tickets.length,1);assert.equal('related_so_id' in cleared.tickets[0].body,false);
});

for(const kind of ['product','customer'])test('Michael can set and clear the '+kind+' mark in Office',async()=>{
 const name=kind==='product'?'Products · Needs Yoshon':'Customers · Needs Yoshon';
 assert.equal((await harness()).button(name),undefined);
 const h=await harness({owner:true});
 const item={id:21,name:'Chosen record'};
 h.setResolver(body=>body?.kind?{match:item}:{...item,needs_yoshon:body?.needs_yoshon??false,protected_by_rule:kind==='product'});
 h.button(name).onclick();
 await h.search(kind,'Chosen');h.button(item.name).onclick();await flush();
 for(const state of [true,false]){
   const box=h.find(n=>n.type==='checkbox');assert.equal(box.checked,!state);
   box.checked=state;box.onchange();await h.button('Save mark').onclick();
   const request=h.requests.at(-1);
   assert.equal(request.path,'/kosher/yoshon-marks/'+kind+'/21');
   assert.equal(request.body.needs_yoshon,state);assert.equal(request.body.previous,!state);
 }
 if(kind==='product')assert.ok(h.find(n=>n.textContent.includes('even if you clear')));
});
