const {test}=require('node:test');
const assert=require('node:assert/strict'),fs=require('node:fs'),vm=require('node:vm');
const source=fs.readFileSync('dashboard/ledger-ticket.js','utf8'),ledger=require('../dashboard/ledger-ui.js');
const flush=async()=>{for(let i=0;i<5;i++)await new Promise(resolve=>setImmediate(resolve));};
class Element{
  constructor(tag,text=''){this.tag=tag;this.textContent=String(text??'');this.children=[];this.dataset={};this.value='';this.disabled=false;this.hidden=false;this.checked=false;}
  append(node){node.parent=this;this.children.push(node);}
  replaceChildren(...nodes){this.children=[];nodes.forEach(node=>this.append(node));}
  remove(){if(this.parent)this.parent.children=this.parent.children.filter(node=>node!==this);}
  setAttribute(name,value){this[name]=value;}
}
const descendants=node=>[node,...node.children.flatMap(descendants)];
const plain=value=>JSON.parse(JSON.stringify(value));
async function harness({formula=false,language='en',path='/make/prepare',draft={},canCommit=true,onPrepare,initialAttachment=null,initialConfirmations=[],initialPhoto=null,photoKind='correction_photo',payload={},result={receipt_number:'MK-261020-001',success:true}}={}){
  const host=new Element('main'),notice=new Element('div'),requests=[],failures=[],uploads=[],busy=[],attachments=[];let cancelled=0,edited=0,newLots=0;
  const labelled=new Set();
  const label=(node,value)=>{node.textContent=String(value??'');if(value?.en!==undefined){node.labels=[value.en,value.es];labelled.add(node);}else{delete node.labels;labelled.delete(node);}return node;};
  const ui={...ledger,lang:language,t:(en,es)=>Object.assign(new String(ui.lang==='es'?es:en),{en,es}),setText:label,relabel(){for(const node of labelled)if(descendants(host).includes(node))node.textContent=node.labels[ui.lang==='es'?1:0];},el(tag,text,parent){const node=label(new Element(tag),text);parent?.append(node);return node;},makeDraftHtml:()=>'',draftHtml:()=>'',autoSubstitutionsHtml:()=>'',plantTime:(value,lang)=>value?'['+lang+' '+value+']':'',problem:message=>Error(String(message)),failure(error){failures.push(error.message);},notice(){},
    async upload(file,kind){uploads.push({file,kind});return {attachment_id:91,kind};},
    async request(url,body){requests.push({url,body:plain(body)});if(url.includes('/commit'))return plain(result);return {ticket:'ticket-1',payload_hash:'hash-1',draft:plain(draft),actor:{name:'Arturo'},can_commit:canCommit,...(onPrepare?onPrepare(body):{})};}};
  const root={FLLedger:ui,addEventListener(){},matchMedia:()=>({matches:true})};if(formula)vm.runInNewContext(fs.readFileSync('dashboard/make-formula.js','utf8'),{window:root});vm.runInNewContext(source,{window:root,document:{getElementById:()=>notice},FLReceipts:{link:receipt=>'receipt.html?number='+receipt,page:name=>name}});
  const controller=ui.ticketCard(host,path,{client_source:'dashboard',...plain(payload)},{initialAttachment,initialPhoto,initialConfirmations,photoKind,onAttachment(attachment){attachments.push(attachment);},onCancel(){cancelled++;},onEdit(){edited++;},onNewLot(){newLots++;},onBusy(value){busy.push(value);}});await flush();
  const all=predicate=>descendants(host).filter(predicate),find=predicate=>all(predicate)[0],button=text=>find(node=>node.tag==='button'&&node.textContent===text);
  return {host,ui,controller,requests,failures,uploads,busy,attachments,all,find,button,switchLanguage(lang){ui.lang=lang;ui.relabel();},get cancelled(){return cancelled;},get edited(){return edited;},get newLots(){return newLots;}};
}
test('Cancel closes the draft without a commit',async()=>{
  const h=await harness();h.button('Cancel').onclick();assert.equal(h.cancelled,1);assert.equal(h.host.children.length,0);assert.equal(h.requests.length,1);assert.equal(h.requests[0].url,'/make/prepare');
});
for(const [path,photoKind,array] of [['/adjust/prepare','correction_photo',false],['/receive/prepare','lot_tag',true],['/receive/prepare','bol',true],['/ship/prepare','bol',true]])test(`form ${path} ${photoKind} attachment is carried to the exact commit request`,async()=>{
  const h=await harness({path,photoKind,initialAttachment:{attachment_id:88,kind:photoKind}});assert.ok(h.find(node=>node.textContent==='Photo attached'));await h.button('Record').onclick();const body=h.requests.at(-1).body;assert.deepEqual(array?body.attachment_ids:[body.attachment_id],[88]);assert.equal(array?'attachment_id' in body:'attachment_ids' in body,false);assert.equal(h.uploads.length,0);
});
test('an unfinished draft upload disables Record and blocks Cancel until it finishes',async()=>{
  const h=await harness({path:'/adjust/prepare'});let finish;h.ui.upload=()=>new Promise(resolve=>finish=resolve);const photo=h.find(node=>node.type==='file');photo.files=[{name:'tag.png'}];const uploading=photo.onchange();assert.equal(h.button('Record').disabled,true);h.button('Cancel').onclick();assert.equal(h.cancelled,0);await h.button('Record').onclick();assert.equal(h.requests.length,1);finish({attachment_id:91});await uploading;await h.button('Record').onclick();assert.equal(h.requests.at(-1).body.attachment_id,91);
});
const makeDraft={input_plan:[{product_id:1,product_name:'Oats',lot_id:11,lot_code:'OATS-A-001'},{product_id:2,product_name:'Sunflower Seeds',lot_id:21,lot_code:'SUN-SUN1'}],lot_confirmation_group:{ingredients:[{product_id:1,candidates:[{lot_id:11,lot_code:'OATS-A-001'},{lot_id:12,lot_code:'OATS-B-001'}]},{product_id:2,candidates:[{lot_id:21,lot_code:'SUN-SUN1'}]}]}};
function fillTags(h,{sun=true}={}){const methods=h.all(node=>node.tag==='select'),inputs=h.all(node=>node.tag==='input'&&node.autocomplete==='off');methods.forEach(node=>node.value='last4');inputs[0].value='-001';inputs[0].oninput();if(sun){inputs[1].value='SUN1';inputs[1].oninput();}}
test('lot confirmation list only sends typed codes: no lot picker, no lot override (Make uses the bag cards)',async()=>{
  const h=await harness({draft:makeDraft,canCommit:false});fillTags(h);await h.button('Check confirmations → new draft').onclick();await flush();assert.equal(h.find(node=>node.dataset.confirmLot!==undefined),undefined);const body=h.requests[1].body;assert.equal('ingredient_lots' in body,false);assert.deepEqual(body.lot_confirmations,[{lot_id:11,method:'last4',value:'-001'},{lot_id:21,method:'last4',value:'SUN1'}]);
});
for(const language of ['en','es'])test(`zero-stock draft warning is obvious and respects FL's permission to record in ${language}`,async()=>{
  const h=await harness({language,draft:{shortages:[{product_name:'Coconut Macaroon',on_hand_lb:0,short_lb:10}]}});const warning=h.find(node=>node.dataset.shortageWarning!==undefined);assert.match(warning.textContent,language==='en'?/Only 0 lb of Coconut Macaroon.*shortage/:/Solo hay 0 lb de Coconut Macaroon.*faltante/);assert.equal(h.button(language==='en'?'Record':'Registrar').disabled,false);
});

test('Edit cannot discard a draft while its replacement photo is uploading',async()=>{
  const h=await harness({path:'/adjust/prepare'});let finish;h.ui.upload=()=>new Promise(resolve=>finish=resolve);const photo=h.find(node=>node.type==='file');photo.files=[{name:'replacement.png'}];const pending=photo.onchange();h.button('Edit entry').onclick();assert.equal(h.edited,0);finish({attachment_id:92});await pending;h.button('Edit entry').onclick();assert.equal(h.edited,1);
});

test('a replacement draft upload notifies the form once and commits the new attachment',async()=>{
  const h=await harness({path:'/receive/prepare',photoKind:'lot_tag',initialAttachment:{attachment_id:88,kind:'lot_tag'}}),photo=h.find(node=>node.type==='file');photo.files=[{name:'draft-B.png'}];await photo.onchange();assert.deepEqual(h.attachments,[{attachment_id:91,kind:'lot_tag'}]);assert.equal(h.uploads.length,1);await h.button('Record').onclick();assert.deepEqual(h.requests.at(-1).body.attachment_ids,[91]);assert.equal('attachment_id' in h.requests.at(-1).body,false);
});
test('an invalidated draft never reports a late photo upload back to the form',async()=>{
  const h=await harness({path:'/adjust/prepare'});let finish;h.ui.upload=()=>new Promise(resolve=>finish=resolve);const photo=h.find(node=>node.type==='file');photo.files=[{name:'late.png'}];const pending=photo.onchange();h.controller.invalidate();finish({attachment_id:92});await pending;assert.deepEqual(h.attachments,[]);assert.equal(h.requests.length,1);
});


for(const kind of ['lot_tag','bol'])test(`Receive draft uploads ${kind} with the existing evidence type and commits an attachment array`,async()=>{
  const h=await harness({path:'/receive/prepare',photoKind:'lot_tag'}),type=h.find(node=>node.name==='draft_photo_kind'),photo=h.find(node=>node.type==='file');type.value=kind;type.onchange();photo.files=[{name:'receive.png'}];await photo.onchange();assert.equal(h.uploads[0].kind,kind);assert.deepEqual(h.attachments,[{attachment_id:91,kind}]);await h.button('Record').onclick();assert.deepEqual(h.requests.at(-1).body.attachment_ids,[91]);assert.equal('attachment_id' in h.requests.at(-1).body,false);
});

for(const language of ['en','es'])for(const path of ['/make/prepare','/pack/prepare'])test(`${path} shared card never creates a photo control in ${language}`,async()=>{
  const h=await harness({language,path,initialAttachment:{attachment_id:88,kind:'correction_photo'}});
  assert.equal(h.find(node=>node.type==='file'),undefined);
  assert.equal(h.find(node=>/Attach photo|Adjuntar foto/.test(node.textContent)),undefined);
  await h.button(language==='en'?'Record':'Registrar').onclick();const body=h.requests.at(-1).body;
  assert.equal('attachment_id' in body,false);assert.equal('attachment_ids' in body,false);assert.equal(h.uploads.length,0);
});
for(const language of ['en','es'])for(const path of ['/receive/prepare','/adjust/prepare','/inventory/found/prepare'])test(`${path} keeps working photo upload and Record in ${language}`,async()=>{
  const h=await harness({language,path}),photo=h.find(node=>node.type==='file');assert.ok(photo);assert.equal(photo.parent.hidden,false);photo.files=[{name:'evidence.png'}];await photo.onchange();
  const kind=path==='/receive/prepare'?'lot_tag':'correction_photo';assert.equal(h.uploads[0].kind,kind);
  await h.button(language==='en'?'Record':'Registrar').onclick();const body=h.requests.at(-1).body;
  if(path==='/receive/prepare')assert.deepEqual(body.attachment_ids,[91]);else assert.equal(body.attachment_id,91);
  assert.ok(h.find(node=>node.className==='good'));assert.deepEqual(h.failures,[]);
});

for(const language of ['en','es'])test(`Receive draft changes the attached photo kind and commits the replacement in ${language}`,async()=>{
  const file={name:'same-label.png'},h=await harness({language,path:'/receive/prepare',initialAttachment:{attachment_id:88,kind:'lot_tag'},initialPhoto:file}),type=h.find(node=>node.name==='draft_photo_kind');
  let finish;h.ui.upload=(selected,kind)=>{h.uploads.push({file:selected,kind});return new Promise(resolve=>finish=resolve);};
  type.value='bol';const pending=type.onchange();assert.equal(h.button(language==='en'?'Record':'Registrar').disabled,true);h.button(language==='en'?'Cancel':'Cancelar').onclick();assert.equal(h.cancelled,0);await h.button(language==='en'?'Record':'Registrar').onclick();assert.equal(h.requests.length,1);
  assert.equal(h.uploads[0].file,file);assert.equal(h.uploads[0].kind,'bol');finish({attachment_id:92,kind:'bol'});await pending;
  assert.deepEqual(h.attachments,[{attachment_id:92,kind:'bol'}]);await h.button(language==='en'?'Record':'Registrar').onclick();assert.deepEqual(h.requests.at(-1).body.attachment_ids,[92]);
});
test('failed photo reclassification keeps the attached evidence and restores its kind',async()=>{
  const h=await harness({path:'/receive/prepare',initialAttachment:{attachment_id:88,kind:'lot_tag'},initialPhoto:{name:'label.png'}}),type=h.find(node=>node.name==='draft_photo_kind');h.ui.upload=async()=>{throw Error('offline');};type.value='bol';await type.onchange();assert.equal(type.value,'lot_tag');assert.deepEqual(h.attachments,[]);assert.match(h.find(node=>/previous type/.test(node.textContent)).textContent,/not changed/);await h.button('Record').onclick();assert.deepEqual(h.requests.at(-1).body.attachment_ids,[88]);
});
test('switching language refreshes physical-tag legends, actor and photo status without clearing the draft',async()=>{
  const h=await harness({path:'/receive/prepare',draft:makeDraft}),photo=h.find(node=>node.type==='file');photo.files=[{name:'label.png'}];await photo.onchange();
  h.switchLanguage('es');assert.ok(h.find(node=>node.textContent==='Foto adjunta'));assert.ok(h.find(node=>node.tag==='legend'&&node.textContent==='Confirma lote físico: Oats · OATS-A-001'));assert.ok(h.find(node=>node.textContent==='Registrando como Arturo'));assert.ok(h.button('Registrar'));
  h.switchLanguage('en');assert.ok(h.find(node=>node.textContent==='Photo attached'));assert.ok(h.find(node=>node.tag==='legend'&&node.textContent==='Confirm physical lot: Oats · OATS-A-001'));assert.equal(h.uploads.length,1);assert.equal(h.requests.length,1);
});

for(const language of ['en','es'])test(`receive success card puts the large CNS code before the receipt in ${language}`,async()=>{const h=await harness({language,path:'/receive/prepare',result:{receipt_number:'RCV-261021-001',success:true,lot_code:'26-10-21-OATS-001',supplier_lot_code:'SUP-22'}});h.ui.receiveLotHtml=receipt=>{ledger.lang=language;return ledger.receiveLotHtml(receipt);};await h.button(language==='en'?'Record':'Registrar').onclick();const card=h.host.children[0],tag=card.children[0];assert.match(tag.innerHTML,/class="receive-lot-code">26-10-21-OATS-001/);assert.match(tag.innerHTML,language==='en'?/>Write this on the pallet tag</:/>Escribe esto en la etiqueta del pallet</);assert.equal(card.children[1].className,'good');});
// Formula-driven Make (make-formula.js): ingredient cards replace the per-lot rows.
const formulaDraft=confirmed=>({...makeDraft,formula_entry:{pans:2,pan_lb:100,output_lb:200,tolerance_pct:10,ingredients:[{product_id:1,product_name:'Oats',standard_lb:160,bags:[{lot_id:11,lot_code:'OATS-A-001',quantity_lb:160,confirmed}],candidates:[{lot_id:11,lot_code:'OATS-A-001',available_lb:500},{lot_id:12,lot_code:'OATS-B-001',available_lb:90}]}]}});
// Make-entry simplification PR-1: lots are confirmed by a tap (no typed code), the draft
// says plainly whether anything was recorded, and Record cannot post one Make twice.
const allText=node=>descendants(node).map(n=>String(n.textContent)).join('');
const lotButton=h=>h.find(node=>node.dataset.lotConfirm!==undefined);
const choice=(h,id)=>h.find(node=>node.dataset.lotId===String(id));
test('a tapped lot enables Record without a re-check and is sent as the selection',async()=>{
  const h=await harness({formula:true,draft:formulaDraft(false),canCommit:false,payload:{formula_entry:true,ingredient_lines:[]},onPrepare:()=>({blockers:[{code:'LOT_NOT_CONFIRMED',message:'Confirm Oats lot OATS-A-001'}]})});
  assert.equal(h.find(node=>node.name==='bag_code'),undefined,'no typed code');
  assert.equal(h.all(node=>node.dataset.blocker==='LOT_NOT_CONFIRMED').length,0,'untapped lots are counted, not listed as blockers');
  assert.equal(h.button('Record').disabled,true);
  assert.match(String(h.find(node=>node.dataset.pendingLots!==undefined).textContent),/^1 lot still needs a tap/);
  assert.match(String(lotButton(h).textContent),/^Tap to confirm: OATS-A-001/);
  lotButton(h).onclick();
  assert.match(String(lotButton(h).textContent),/^✓ OATS-A-001/);
  assert.equal(h.button('Record').disabled,false);assert.equal(h.requests.length,1,'no re-check for a tap');
  await h.button('Record').onclick();
  assert.deepEqual(h.requests.at(-1).body.lot_confirmations,[{lot_id:11,method:'selected',value:'OATS-A-001'}]);
  assert.match(allText(h.find(node=>node.dataset.entryStatus==='good')),/^RECORDED ✓ MK-261020-001/);
});
test('the draft says NOT RECORDED YET until Record succeeds',async()=>{
  const h=await harness({formula:true,draft:formulaDraft(true),payload:{formula_entry:true}});
  assert.match(allText(h.find(node=>node.dataset.entryStatus==='draft')),/^NOT RECORDED YET/);
});
test('changing pounds or the lot needs a re-check; the re-check sends lines and taps',async()=>{
  const h=await harness({formula:true,draft:formulaDraft(true),payload:{formula_entry:true,ingredient_lines:[]}});
  assert.equal(h.button('Record').disabled,false);
  const lb=h.find(node=>node.name==='bag_lb');lb.value='70';lb.oninput();
  assert.equal(h.button('Record').disabled,true,'pounds changed: FL must check first');
  choice(h,12).onclick();
  assert.match(String(lotButton(h).textContent),/^✓ OATS-B-001/,'a lot tapped in the list is an intentional selection');
  await h.button('Check lots and pounds → new draft').onclick();await flush();
  const body=h.requests[1].body;
  assert.deepEqual(body.ingredient_lines,[{ingredient_product_id:1,bags:[{lot_id:12,quantity_lb:70}],reason_code:null,note:null}]);
  assert.deepEqual(body.lot_confirmations,[{lot_id:12,method:'selected',value:'OATS-B-001'}]);
});
test('a re-check FL refused keeps the cards and Record off',async()=>{
  let calls=0;const h=await harness({formula:true,draft:formulaDraft(true),payload:{formula_entry:true},onPrepare:()=>(++calls>1?{draft:{},can_commit:false,blockers:[{code:'MAKE_REASON_REQUIRED',message:'Choose a reason for Salt.'}]}:{})});
  const lb=h.find(node=>node.name==='bag_lb');lb.value='120';lb.oninput();
  await h.button('Check lots and pounds → new draft').onclick();await flush();
  assert.ok(h.find(node=>node.name==='bag_lb'),'cards are still shown');assert.ok(h.find(node=>String(node.textContent).includes('Choose a reason for Salt')));
  assert.equal(h.button('Record').disabled,true);
});
test('other blockers still show on a formula draft',async()=>{
  const h=await harness({formula:true,draft:formulaDraft(false),canCommit:false,payload:{formula_entry:true},onPrepare:()=>({blockers:[{code:'LOT_NOT_CONFIRMED',message:'x'},{code:'MAKE_REASON_REQUIRED',message:'Choose a reason for Salt.'}]})});
  assert.deepEqual(h.all(node=>node.dataset.blocker!==undefined).map(node=>node.dataset.blocker),['MAKE_REASON_REQUIRED']);
  lotButton(h).onclick();assert.equal(h.button('Record').disabled,true,'a tap never clears another blocker');
});
test('outside the Make lot cards each confirmation blocker is still listed',async()=>{
  const blockers=[{code:'LOT_NOT_CONFIRMED',message:'Confirm Oats lot OATS-A-001'},{code:'LOT_NOT_CONFIRMED',message:'Confirm Oats lot OATS-B-001'}];
  const h=await harness({draft:makeDraft,canCommit:false,onPrepare:()=>({blockers})});
  assert.equal(h.all(node=>node.dataset.blocker==='LOT_NOT_CONFIRMED').length,2);
});
test('Make warnings that need no tick are notes; ticked warnings and FL shortage text are unchanged',async()=>{
  const warnings=[{code:'INGREDIENT_OFF_RECIPE',requires_ack:true,message:'More than 10% off the recipe.'},{code:'INGREDIENT_CHANGED',requires_ack:false,message:'Not used or swapped.'},{code:'WILL_CREATE_SHORTAGE',requires_ack:false,message:'Honey lot H-1 has 30 lb; posting 40 lb leaves it short 10 lb.'}];
  const h=await harness({formula:true,draft:{...formulaDraft(true),shortages:[{product_name:'Honey',on_hand_lb:30,short_lb:10}]},payload:{formula_entry:true},onPrepare:()=>({warnings})});
  assert.deepEqual(h.all(node=>node.dataset.warning!==undefined).map(node=>node.dataset.warning),['INGREDIENT_OFF_RECIPE']);
  assert.deepEqual(h.all(node=>node.dataset.warningInfo!==undefined).map(node=>node.dataset.warningInfo),['INGREDIENT_CHANGED','WILL_CREATE_SHORTAGE']);
  const shortage=h.all(node=>node.dataset.shortageWarning!==undefined);assert.equal(shortage.length,1);assert.match(String(shortage[0].textContent),/short 10 lb/);
  h.find(node=>node.dataset.warning==='INGREDIENT_OFF_RECIPE').checked=true;await h.button('Record').onclick();
  assert.deepEqual(h.requests.at(-1).body.acknowledged_warnings,['INGREDIENT_OFF_RECIPE']);
});
test('a lot with fewer book pounds says how to add a second lot or record a shortage',async()=>{
  const draft=formulaDraft(true);draft.formula_entry.ingredients[0].bags[0].lot_id=12;draft.formula_entry.ingredients[0].bags[0].lot_code='OATS-B-001';
  const h=await harness({formula:true,draft,payload:{formula_entry:true}});
  const short=h.find(node=>node.dataset.bagShort!==undefined);assert.equal(short.hidden,false);assert.match(String(short.textContent),/^This lot shows only 90 lb on the books\. Using 160 lb is 70 lb more than it has \(recorded as a shortage on this lot\); book balance after: -70 lb\./);
});
test('the re-check button sits in the record bar and appears only after an edit',async()=>{
  const h=await harness({formula:true,draft:formulaDraft(true),payload:{formula_entry:true}});
  const bar=h.find(node=>node.className==='record-bar sticky'),check=h.button('Check lots and pounds → new draft'),hint=h.find(node=>node.dataset.updateHint!==undefined);
  assert.ok(bar.children.includes(check)&&bar.children.includes(h.button('Record')));
  assert.equal(check.hidden,true);assert.equal(hint.hidden,true);assert.equal(h.button('Record').disabled,false);
  h.find(node=>node.name==='bag_lb').value='120';h.find(node=>node.name==='bag_lb').oninput();
  assert.equal(check.hidden,false);assert.equal(check.className,'primary');assert.equal(hint.hidden,false);assert.equal(h.button('Record').disabled,true);
});
test('re-checking keeps the draft on screen, and a failed re-check keeps it with Record off',async()=>{
  let release;const h=await harness({formula:true,draft:formulaDraft(true),payload:{formula_entry:true}});
  const original=h.ui.request;h.ui.request=(url,body)=>url==='/make/prepare'?new Promise((resolve,reject)=>{release=reject;}):original(url,body);
  h.find(node=>node.name==='bag_lb').value='120';h.find(node=>node.name==='bag_lb').oninput();
  h.button('Check lots and pounds → new draft').onclick();await flush();
  assert.equal(h.host.children[0]['aria-busy'],'true');assert.ok(h.find(node=>node.name==='bag_lb'),'cards stay while FL checks');assert.equal(h.find(node=>node.textContent==='Preparing…'),undefined);
  release(Object.assign(Error('Could not reach FL'),{transport:true}));await flush();
  assert.equal(h.host.children[0]['aria-busy'],'false');assert.equal(h.find(node=>node.name==='bag_lb').value,'120');assert.equal(h.button('Record').disabled,true);
  assert.equal(h.button('Try prepare again'),undefined);
  assert.match(allText(h.find(node=>node.dataset.entryStatus==='bad')),/^NOT RECORDED/);
});
function failingCommit(h,errors){const original=h.ui.request;h.ui.request=async(url,body)=>{if(url.includes('/commit')&&errors.length){h.requests.push({url,body:plain(body)});throw errors.shift();}return original(url,body);};}
test('Record with no answer says NOT CONFIRMED, keeps entries, and retries the same ticket',async()=>{
  const h=await harness({formula:true,draft:formulaDraft(true),payload:{formula_entry:true}});
  failingCommit(h,[Object.assign(Error('Could not reach FL'),{transport:true})]);
  await h.button('Record').onclick();
  assert.match(allText(h.find(node=>node.dataset.entryStatus==='bad')),/^NOT CONFIRMED — FL did not answer.*will not record the same Make twice/);
  assert.equal(h.button('Record').disabled,false);assert.equal(h.find(node=>node.name==='bag_lb').value,'160');
  await h.button('Record').onclick();
  const commits=h.requests.filter(r=>r.url.includes('/commit'));assert.equal(commits.length,2);assert.equal(new Set(commits.map(r=>r.url)).size,1,'the retry uses the same ticket');
  assert.ok(h.find(node=>node.dataset.entryStatus==='good'));
});
test('an expired draft keeps entries and "Check again" re-prepares with them',async()=>{
  const h=await harness({formula:true,draft:formulaDraft(true),payload:{formula_entry:true,ingredient_lines:[]}});
  failingCommit(h,[Object.assign(Error('expired'),{status:409,result:{detail:{error_code:'TICKET_EXPIRED',message:'Ticket expired; prepare again.'}}})]);
  await h.button('Record').onclick();
  const box=h.find(node=>node.dataset.entryStatus==='bad');assert.match(allText(box),/^NOT RECORDED — Ticket expired/);
  await h.button('Check again (keeps my entries)').onclick();await flush();
  const again=h.requests.at(-1);assert.equal(again.url,'/make/prepare');
  assert.deepEqual(again.body.ingredient_lines,[{ingredient_product_id:1,bags:[{lot_id:11,quantity_lb:160}],reason_code:null,note:null}]);
  assert.deepEqual(again.body.lot_confirmations,[{lot_id:11,method:'selected',value:'OATS-A-001'}]);
});
test('a Make FL already recorded shows its receipt and never records again',async()=>{
  const h=await harness({formula:true,draft:formulaDraft(true),payload:{formula_entry:true}});
  failingCommit(h,[Object.assign(Error('dup'),{status:409,result:{detail:{error_code:'MAKE_ALREADY_RECORDED',message:'already',receipt_number:'MK-261102-007'}}})]);
  await h.button('Record').onclick();
  assert.match(allText(h.find(node=>node.dataset.entryStatus==='good')),/^Already RECORDED as MK-261102-007/);
  assert.equal(h.button('Record').disabled,true);
});
test('a draft for a Make already recorded says so at the top',async()=>{
  const h=await harness({formula:true,draft:{...formulaDraft(true),already_recorded:{receipt_number:'MK-261102-007',status:'committed'}},canCommit:false,payload:{formula_entry:true}});
  assert.match(allText(h.find(node=>node.dataset.entryStatus==='good')),/^Already RECORDED as MK-261102-007/);
  assert.equal(h.button('Record').disabled,true);
});
test('a double tap on Record sends one commit',async()=>{
  const h=await harness({formula:true,draft:formulaDraft(true),payload:{formula_entry:true}});
  const record=h.button('Record');await Promise.all([record.onclick(),record.onclick()]);
  assert.equal(h.requests.filter(r=>r.url.includes('/commit')).length,1);
});
test('the entries on the draft can be carried back to the form',async()=>{
  const h=await harness({formula:true,draft:formulaDraft(false),canCommit:false,payload:{formula_entry:true}});
  lotButton(h).onclick();const kept=plain(h.controller.entries());
  assert.deepEqual(kept.lines,[{ingredient_product_id:1,bags:[{lot_id:11,quantity_lb:160}],reason_code:null,note:null}]);
  assert.deepEqual(kept.confirmations,[{lot_id:11,method:'selected',value:'OATS-A-001'}]);
});
test('Record stays off while an amount is negative, with the reason next to it',async()=>{
  const h=await harness({formula:true,draft:formulaDraft(true),payload:{formula_entry:true}});
  assert.equal(h.button('Record').disabled,false);
  const lb=h.find(node=>node.name==='bag_lb');lb.value='-5';lb.oninput();
  assert.equal(h.button('Record').disabled,true);
  assert.match(String(h.find(node=>node.dataset.pendingLots!==undefined).textContent),/^Record is off: 1 amount is negative/);
  await h.button('Record').onclick();assert.equal(h.requests.filter(r=>r.url.includes('/commit')).length,0);
  const check=h.button('Check lots and pounds → new draft');
  assert.equal(check.disabled,true,'Check is disabled too');assert.equal(check.hidden,false,'and visible, so the reason is clear');
  await check.onclick();assert.equal(h.requests.length,1,'no re-check is sent either');
  lb.value='450';lb.oninput();assert.equal(check.disabled,false,'fixing the amount re-enables Check');assert.equal(h.button('Record').disabled,true,'Record waits for the re-check');
  await check.onclick();await flush();assert.equal(h.requests.at(-1).url,'/make/prepare');
  assert.deepEqual(h.requests.at(-1).body.ingredient_lines[0].bags,[{lot_id:11,quantity_lb:450}]);
});
for(const language of ['en','es'])test(`a Make held for the owner says it is saved, hides Record, shows the hold deadline and keeps Edit entry (${language})`,async()=>{
  const h=await harness({language,formula:true,draft:formulaDraft(true),payload:{formula_entry:true},result:{receipt_number:'MK-261102-009',posted:false,held:true,status:'awaiting_approval',expires_at:'2026-12-10T21:15:17Z',message:"HELD — waiting for Michael's kosher approval. Nothing was posted."}});
  const record=h.button(language==='en'?'Record':'Registrar');await record.onclick();
  const box=h.find(node=>node.dataset.entryStatus==='held');
  assert.match(allText(box),language==='en'?/^Saved\. Waiting for Michael's approval\. Nothing more for you to do\./:/^Guardado\. Espera la aprobación de Michael\. No tienes que hacer nada más\./);
  const deadline=h.find(node=>node.dataset.holdExpires!==undefined);assert.ok(deadline,'the hold deadline is shown');
  assert.match(deadline.textContent,language==='en'?/^Michael can approve it until \[en 2026-12-10T21:15:17Z\]\.$/:/^Michael puede aprobarla hasta el \[es 2026-12-10T21:15:17Z\]\.$/);
  assert.equal(h.find(node=>node.dataset.draftExpires!==undefined).hidden,true,'the 30-minute draft expiry is hidden');
  assert.equal(record.parent.hidden,true,'the Record bar is hidden');
  assert.equal(h.find(node=>/approval queue|cola de aprobación/.test(node.textContent)),undefined,'no queue link for the floor');
  assert.equal(h.find(node=>node.dataset.entryStatus==='bad'),undefined,'nothing red');
  assert.equal(record.disabled,true);await record.onclick();
  assert.equal(h.requests.filter(r=>r.url.includes('/commit')).length,1,'no second commit');
  h.button(language==='en'?'Edit entry':'Editar entrada').onclick();assert.equal(h.edited,1);
});
test('a draft of a Make already waiting for the owner says so',async()=>{
  const h=await harness({formula:true,draft:{...formulaDraft(true),already_recorded:{receipt_number:'MK-261102-009',status:'awaiting_approval',hold_expires_at:'2026-12-10T21:15:17Z'}},canCommit:false,payload:{formula_entry:true},onPrepare:()=>({blockers:[{code:'MAKE_ALREADY_RECORDED',message:'already waiting'}]})});
  assert.match(allText(h.find(node=>node.dataset.entryStatus==='held')),/^Saved\. Waiting for Michael's approval\. Nothing more for you to do\.Michael can approve it until \[en 2026-12-10T21:15:17Z\]\.$/);
  assert.equal(h.button('Record').disabled,true);assert.equal(h.button('Record').parent.hidden,true,'Record bar hidden');
  assert.equal(h.find(node=>node.dataset.draftExpires!==undefined).hidden,true);
  assert.equal(h.find(node=>node.dataset.blocker==='MAKE_ALREADY_RECORDED'),undefined,'no red blocker for a saved Make');
});
// PR 253 (migration 103): Receive Oats asks Regular or Yoshon with nothing pre-selected; Found Oats say Regular.
const oatsBlocker={code:'RECEIVE_OATS_KIND_REQUIRED',message:'Choose Regular or Yoshon for this Oats delivery.',message_es:'Elige Regular o Yoshon.',choices:[{value:'regular',label:'Regular',label_es:'Regular'},{value:'yoshon',label:'Yoshon',label_es:'Yoshon'}]};
for(const [language,kind] of [['en','yoshon'],['es','regular']])test(`receiving Oats shows Regular and Yoshon buttons with no default, in ${language}, and sends the ${kind} choice`,async()=>{
  const h=await harness({language,path:'/receive/prepare',canCommit:false,onPrepare:body=>body.oats_kind?{blockers:[],can_commit:true}:{blockers:[oatsBlocker],can_commit:false}});
  const box=h.find(node=>node.className==='oats-kind-choice');assert.ok(box,'choice box shown');assert.equal(box.dataset.oatsKind,'');
  assert.deepEqual(box.children.map(node=>node.dataset.oatsKindValue),['regular','yoshon']);assert.equal(h.button(language==='es'?'Registrar':'Record').disabled,true);
  // Owner rule (2026-12-14): one plain line right above the two buttons says how to decide from the bill of lading.
  const hint=h.find(node=>node.dataset.oatsKindHint!==undefined);assert.ok(hint,'hint shown');assert.equal(hint.tag,'p');assert.equal(hint.className,'muted');
  assert.equal(String(hint.textContent),language==='es'?'El BOL dice Kosher o Yoshon: elige Yoshon. No dice ninguno: elige Regular.':'Bill of lading says Kosher or Yoshon: choose Yoshon. Says neither: choose Regular.');
  assert.equal(hint.parent,box.parent);assert.equal(box.parent.children.indexOf(box)-box.parent.children.indexOf(hint),1,'hint sits directly above the buttons');
  box.children.find(node=>node.dataset.oatsKindValue===kind).onclick();await flush();
  assert.equal(h.requests.at(-1).url,'/receive/prepare');assert.equal(h.requests.at(-1).body.oats_kind,kind);assert.equal(h.find(node=>node.className==='oats-kind-choice'),undefined);assert.equal(h.find(node=>node.dataset.oatsKindHint!==undefined),undefined,'hint goes away with the buttons');
});
for(const language of ['en','es'])test(`a Found Oats draft says it is recorded as Regular, in ${language}`,async()=>{
  const h=await harness({language,path:'/inventory/found/prepare',draft:{oats_found_notice:{code:'FOUND_OATS_REGULAR',message:'Found Oats is recorded as Regular.',message_es:'Avena encontrada se registra como Regular.'}}});
  const note=h.find(node=>node.dataset.oatsFoundNotice!==undefined);assert.ok(note);assert.equal(note.className,'notice');assert.equal(h.find(node=>node.dataset.oatsKindHint!==undefined),undefined,'no bill of lading hint on Found');
  assert.equal(String(note.textContent),language==='es'?'Avena encontrada se registra como Regular.':'Found Oats is recorded as Regular.');
});
// Owner staging test item 3 (2026-12-08): the Recorded screen says the batch or pack is ON HOLD.
test('the Recorded screen says ON HOLD when FL put the saved lot on hold',async()=>{
  const lot_hold={on_hold:true,message:'Saved and put ON HOLD: it cannot ship until Michael releases it.',message_es:'Guardado y RETENIDO: no se puede enviar hasta que Michael lo libere.'};
  for(const path of ['/make/prepare','/pack/prepare']){
    const h=await harness({path,result:{receipt_number:path==='/make/prepare'?'MK-261208-001':'PK-261208-001',success:true,lot_hold}});
    h.ui.receiveLotHtml=()=> '';
    await h.button('Record').onclick();
    const hold=h.find(node=>node.dataset.lotHold!==undefined);
    assert.ok(hold,path);assert.match(String(hold.textContent),/^ON HOLD — Saved and put ON HOLD/);
  }
  const plain=await harness({result:{receipt_number:'MK-261208-002',success:true}});plain.ui.receiveLotHtml=()=> '';
  await plain.button('Record').onclick();
  assert.equal(plain.find(node=>node.dataset.lotHold!==undefined),undefined);
});

// Pack form tidy-up (owner list 2026-12-15): a warning that needs no tick is a note; held and shortage boxes stay.
const packWarnings=[{code:'BATCH_YIELD_DIFFERENCE',requires_ack:false,message:'lot A: the batch ends at zero.',message_es:'lote A: queda en cero.'},{code:'PACK_LOT_SPLIT',requires_ack:false,message:'FL split the pounds.',message_es:'FL repartió las libras.'},{code:'WILL_CREATE_SHORTAGE',requires_ack:false,message:'Short 5 lb.',message_es:'Faltan 5 lb.'},{code:'SOURCE_LOT_ON_HOLD',requires_ack:true,message:'This lot is on hold.',message_es:'Este lote está retenido.'},{code:'NO_FLAG',message:'Unknown kind.',message_es:'Tipo desconocido.'}];
for(const language of ['en','es'])test(`Pack draft: information is a note, only real questions keep a box in ${language}`,async()=>{
  const h=await harness({path:'/pack/prepare',language,onPrepare:()=>({ticket:'ticket-1',payload_hash:'hash-1',draft:{},can_commit:true,warnings:packWarnings}),result:{receipt_number:'PK-261020-001',success:true}});
  assert.deepEqual(h.all(node=>node.dataset.warning!==undefined).map(node=>node.dataset.warning),['WILL_CREATE_SHORTAGE','SOURCE_LOT_ON_HOLD','NO_FLAG']);
  const notes=h.all(node=>node.dataset.warningInfo!==undefined);assert.deepEqual(notes.map(node=>node.dataset.warningInfo),['BATCH_YIELD_DIFFERENCE','PACK_LOT_SPLIT']);
  assert.equal(notes[0].textContent,language==='es'?'lote A: queda en cero.':'lot A: the batch ends at zero.');
  h.find(node=>node.dataset.warning==='SOURCE_LOT_ON_HOLD').checked=true;await (h.button('Record')||h.button('Registrar')).onclick();
  assert.deepEqual(h.requests.at(-1).body.acknowledged_warnings,['SOURCE_LOT_ON_HOLD']);
});
test('Other entry types keep a box for every warning',async()=>{
  const h=await harness({path:'/ship/prepare',onPrepare:()=>({ticket:'ticket-1',payload_hash:'hash-1',draft:{},can_commit:true,warnings:packWarnings})});
  assert.equal(h.all(node=>node.dataset.warning!==undefined).length,5);assert.equal(h.all(node=>node.dataset.warningInfo!==undefined).length,0);
});
// Card A03: one tap on the other coconut re-drafts with it and keeps every other card.
const coconutDraft=(chosen=14)=>{const lots={14:{lot_id:41,lot_code:'MED-41'},13:{lot_id:31,lot_code:'MAC-31'}};return {input_plan:[],formula_entry:{pans:2,pan_lb:100,output_lb:200,tolerance_pct:10,ingredients:[
  {product_id:1,product_name:'Oats',standard_lb:160,bags:[{lot_id:11,lot_code:'OATS-A-001',quantity_lb:160,confirmed:false}],candidates:[{lot_id:11,lot_code:'OATS-A-001',product_id:1,available_lb:500}]},
  {product_id:chosen,product_name:'Coconut',standard_lb:40,coconut:{chosen_product_id:chosen,recipe_product_id:13,recipe_type:'MACAROON',from_last_make:true,options:[{product_id:13,type:'MACAROON'},{product_id:14,type:'MEDIUM'}]},
   bags:[{...lots[chosen],quantity_lb:40,confirmed:false}],candidates:[{...lots[14],product_id:14,coconut_type:'MEDIUM',available_lb:900},{...lots[13],product_id:13,coconut_type:'MACAROON',available_lb:1000}]}]}};};
const coconutButton=(h,id)=>h.find(node=>node.dataset.coconut===String(id));
test('A03: one tap switches the coconut, keeps the other taps, and Record needs no extra check',async()=>{
  const h=await harness({formula:true,draft:coconutDraft(),payload:{formula_entry:true,ingredient_lines:[]},onPrepare:body=>({draft:coconutDraft(body.coconut_product_id||14)})});
  h.all(node=>node.dataset.lotConfirm!==undefined).forEach(node=>node.onclick());
  coconutButton(h,13).onclick();await flush();
  const body=h.requests[1].body;assert.equal(body.coconut_product_id,13);
  assert.deepEqual(body.ingredient_lines,[{ingredient_product_id:1,bags:[{lot_id:11,quantity_lb:160}],reason_code:null,note:null}],'the tapped oats lot is sent, so a stock change cannot swap it');
  assert.deepEqual(body.lot_confirmations,[{lot_id:11,method:'selected',value:'OATS-A-001'}],'the old coconut lot is not sent as confirmed');
  assert.equal(h.requests.length,2);assert.equal(coconutButton(h,13).className,'coconut-type selected');
  assert.equal(h.controller.entries().coconut,13,'Edit entry keeps it');
});
test('A03: with nothing tapped yet, a switch sends no lines and FL suggests every lot again',async()=>{
  const h=await harness({formula:true,draft:coconutDraft(),payload:{formula_entry:true,ingredient_lines:[]}});
  coconutButton(h,13).onclick();await flush();
  assert.deepEqual(h.requests[1].body.ingredient_lines,[]);assert.equal(h.requests[1].body.lot_confirmations?.length||0,0);
});
test('A03: pounds the worker changed stay when the coconut is switched',async()=>{
  const h=await harness({formula:true,draft:coconutDraft(),payload:{formula_entry:true,ingredient_lines:[]}});
  const lb=h.all(node=>node.name==='bag_lb')[1];lb.value='42';lb.oninput();
  coconutButton(h,13).onclick();await flush();
  assert.deepEqual(h.requests[1].body.ingredient_lines,[{ingredient_product_id:1,bags:[{lot_id:11,quantity_lb:160}],reason_code:null,note:null},{ingredient_product_id:13,bags:[{lot_id:31,quantity_lb:42}],reason_code:null,note:null}]);
});
test('A03: changed pounds also stay when the other coconut has no stock: they go on the lot FL would mark short',async()=>{
  const draft=coconutDraft(),card=draft.formula_entry.ingredients[1];card.candidates=card.candidates.filter(c=>c.product_id===14);card.coconut.options[0].short_lot_id=39;
  const h=await harness({formula:true,draft,payload:{formula_entry:true,ingredient_lines:[]}});
  const lb=h.all(node=>node.name==='bag_lb')[1];lb.value='42';lb.oninput();
  coconutButton(h,13).onclick();await flush();
  assert.deepEqual(h.requests[1].body.ingredient_lines[1],{ingredient_product_id:13,bags:[{lot_id:39,quantity_lb:42}],reason_code:null,note:null});
});
test('A03: "Not used" and its reason stay when the coconut is switched',async()=>{
  const h=await harness({formula:true,draft:coconutDraft(),payload:{formula_entry:true,ingredient_lines:[]}});
  h.all(node=>node.tag==='button'&&node.textContent==='Not used (0 lb)').at(-1).onclick();
  const reason=h.all(node=>node.name==='ingredient_reason').at(-1);reason.value='out_of_stock';reason.onchange();
  coconutButton(h,13).onclick();await flush();
  assert.deepEqual(h.requests[1].body.ingredient_lines[1],{ingredient_product_id:13,bags:[],reason_code:'out_of_stock',note:null});
});
test('A03: a negative coconut amount is never dropped by a switch: nothing is sent and it stays on screen',async()=>{
  const h=await harness({formula:true,draft:coconutDraft(),payload:{formula_entry:true,ingredient_lines:[]}});
  const lb=h.all(node=>node.name==='bag_lb')[1];lb.value='-5';lb.oninput();
  coconutButton(h,13).onclick();await flush();
  assert.equal(h.requests.length,1);assert.equal(h.all(node=>node.name==='bag_lb')[1].value,'-5');assert.equal(coconutButton(h,13).disabled,false);
});
test('A03: a coconut picked from the lot list is the one "Edit entry" carries',async()=>{
  const h=await harness({formula:true,draft:coconutDraft(),payload:{formula_entry:true,ingredient_lines:[]}});
  h.all(node=>node.dataset.lotId==='31').at(-1).onclick();
  assert.equal(h.requests.length,1);assert.equal(h.controller.entries().coconut,13);
});
test('A03: a switch FL could not check leaves the draft as it was',async()=>{
  const h=await harness({formula:true,draft:coconutDraft(),payload:{formula_entry:true,ingredient_lines:[]}});
  const request=h.ui.request;h.ui.request=async()=>{throw Error('offline');};
  coconutButton(h,13).onclick();await flush();
  assert.equal(coconutButton(h,13).disabled,false);assert.match(allText(h.find(node=>node.dataset.entryStatus==='bad')),/^NOT RECORDED/);
  assert.equal(h.controller.entries().coconut,14);h.ui.request=request;
  h.all(node=>node.dataset.lotConfirm!==undefined).forEach(node=>node.onclick());await h.button('Record').onclick();
  assert.deepEqual(h.requests.at(-1).body.lot_confirmations.map(c=>c.lot_id),[11,41]);
});

// "Receive as a new lot" (receive_new_lot.py): the refusal in words, and the same delivery without its FL lot code.
const lotRefusals={LOT_IDENTITY_MISMATCH:'a and b: another or no supplier lot number',LOT_IDENTITY_REQUIRES_CORRECTION:'c: the lot waits for its number',LOT_SUPPLIER_MISMATCH:'d: another supplier',LOT_KOSHER_TIER_MISMATCH:'Regular or Yoshon',LOT_MERGED:'merged',LOT_CODE_TAKEN:'just made',LOT_CODE_ALMOST_THE_SAME:'almost the same',LOT_CODE_INVALID:'not a lot code'};
const refusal=code=>({code,error_code:code,message:'Why '+code,message_es:'Por qué '+code,receive_as_new_lot:true});
const full={product_id:1,supplier_id:2,cases:3,case_size_lb:50,lot_code:'SHARED-1',bol_reference:'BOL-9',po_number:'PO-77',order_id:12,note:'wet corner',oats_kind:'yoshon',occurred_at:'2026-12-16T08:00',supplier_lot_entries:[{supplier_lot_code:'A'},{supplier_lot_code:'B',supplier_id:5}]};
const {lot_code:_,...withoutLot}=full;
for(const language of ['en','es'])for(const code of Object.keys(lotRefusals))for(const when of ['prepare','save'])test(`${code} on ${when}: one button makes a new draft with everything else kept, and saves only on Record (${language})`,async()=>{
  const name=language==='en'?'Receive as a new lot':'Recibir como lote nuevo',record=language==='en'?'Record':'Registrar';let refused=true;
  const h=await harness({language,path:'/receive/prepare',payload:full,photoKind:'bol',initialAttachment:{attachment_id:88,kind:'bol'},onPrepare:body=>when==='prepare'&&body.lot_code?{can_commit:false,blockers:[refusal(code)]}:{can_commit:true,blockers:[]}});
  const request=h.ui.request;h.ui.request=async(url,body)=>{if(when==='save'&&url.includes('/commit')&&refused){refused=false;h.requests.push({url,body});throw Object.assign(Error('409'),{result:{detail:{error_code:'TICKET_STALE',message:'Draft no longer valid; prepare again.',blockers:[refusal(code)]}}});}return request(url,body);};
  if(when==='save'){assert.equal(h.button(name),undefined);await h.button(record).onclick();assert.deepEqual(h.failures,[],'no second message at the top');}
  const line=h.find(node=>node.dataset.blocker===code);assert.equal(line.textContent,(language==='en'?'Why ':'Por qué ')+code);
  assert.equal(h.all(node=>node.dataset.receiveNewLot!==undefined).length,1);assert.equal(h.button(record).disabled,true);
  const commits=()=>h.requests.filter(r=>r.url.includes('/commit')).length,before=commits(),count=h.requests.length,go=h.button(name);
  go.onclick();go.onclick();await flush();
  assert.equal(h.requests.length,count+1,'two taps make one draft');assert.equal(commits(),before,'it never saves by itself');
  assert.deepEqual(h.requests.at(-1),{url:'/receive/prepare',body:{client_source:'dashboard',...withoutLot}});assert.equal(h.newLots,1);
  assert.equal(h.button(name),undefined);assert.ok(h.find(node=>node.textContent===(language==='en'?'Photo attached':'Foto adjunta')));assert.equal(h.uploads.length,0);
  await h.button(record).onclick();assert.equal(commits(),before+1);assert.deepEqual(h.requests.at(-1).body.attachment_ids,[88]);assert.ok(h.find(node=>node.className==='good'));
});
test('a photo added on the refused draft and the choice Regular or Yoshon made there stay too',async()=>{
  const h=await harness({path:'/receive/prepare',payload:{product_id:1,lot_code:'OATS-1'},onPrepare:body=>!body.oats_kind?{can_commit:false,blockers:[{code:'RECEIVE_OATS_KIND_REQUIRED',message:'Choose',choices:[{value:'regular',label:'Regular'},{value:'yoshon',label:'Yoshon'}]}]}:body.lot_code?{can_commit:false,blockers:[refusal('LOT_KOSHER_TIER_MISMATCH')]}:{can_commit:true,blockers:[]}});
  h.button('Yoshon').onclick();await flush();const type=h.find(node=>node.name==='draft_photo_kind'),photo=h.find(node=>node.type==='file');type.value='bol';type.onchange();
  let finish;h.ui.upload=(file,kind)=>new Promise(resolve=>finish=()=>resolve({attachment_id:91,kind}));photo.files=[{name:'bol.png'}];const pending=photo.onchange(),sent=h.requests.length;
  h.button('Receive as a new lot').onclick();assert.equal(h.requests.length,sent,'it waits for the photo');finish();await pending;
  h.button('Receive as a new lot').onclick();await flush();assert.deepEqual(h.requests.at(-1).body,{client_source:'dashboard',product_id:1,oats_kind:'yoshon'});
  assert.equal(h.find(node=>node.name==='draft_photo_kind').value,'bol');await h.button('Record').onclick();assert.deepEqual(h.requests.at(-1).body.attachment_ids,[91]);
});
test('a refusal that comes back as an error of the draft itself has the button; a lost connection keeps Try again',async()=>{
  let fail=null;const h=await harness({path:'/receive/prepare',payload:full,onPrepare:()=>{if(fail)throw fail;return {};}});
  for(const error of [{result:{detail:refusal('LOT_ALREADY_HAS_STOCK')}},{message:'offline',transport:true}]){fail=Object.assign(Error('x'),error);const g=await harness({path:'/receive/prepare',payload:full,onPrepare:body=>{if(body.lot_code||error.transport)throw fail;return {};}});
    if(error.transport){assert.equal(g.button('Receive as a new lot'),undefined);assert.ok(g.button('Try prepare again'));continue;}
    assert.ok(g.button('Edit entry'));g.button('Receive as a new lot').onclick();await flush();assert.equal(g.button('Record').disabled,false);}
});
for(const path of ['/adjust/prepare','/inventory/found/prepare','/pack/prepare'])test(`${path} never offers the delivery button`,async()=>{
  const h=await harness({path,canCommit:false,onPrepare:()=>({blockers:[refusal('LOT_CODE_TAKEN')]})});assert.equal(h.button('Receive as a new lot'),undefined);
});

function shortYoshon(){
  const draft=formulaDraft(true),ing=draft.formula_entry.ingredients[0];
  Object.assign(ing.candidates[0],{kosher_tier:'extra_kosher',book_lb:100});
  Object.assign(ing.candidates[1],{kosher_tier:'regular',kosher_hold:true,kosher_allowed:false});
  return draft;
}
test('B74 keeps the full amount on Yoshon until a regular lot and actual lb are confirmed',async()=>{
  const h=await harness({formula:true,draft:shortYoshon(),payload:{formula_entry:true}});
  const lot=h.find(n=>n.name==='regular_oats_lot'),lb=h.find(n=>n.name==='regular_oats_lb');
  const apply=h.button('Confirm regular oats'),check=h.button('Check lots and pounds → new draft');
  assert.equal(lot.value,'');assert.equal(lb.value,'');assert.equal(h.button('Record').disabled,false);
  assert.deepEqual(plain(h.controller.entries().lines[0].bags),[{lot_id:11,quantity_lb:160}]);
  lot.value='12';lot.onchange();assert.equal(h.button('Record').disabled,true);
  for(const bad of ['','0','-1','12.345','161','bad']){
    lb.value=bad;lb.oninput();assert.equal(apply.disabled,true);check.onclick();assert.equal(h.requests.length,1);
  }
  lb.value='27.25';lb.oninput();assert.equal(apply.disabled,false);apply.onclick();
  assert.equal(h.button('Record').disabled,true);
  check.onclick();await flush();
  assert.deepEqual(h.requests[1].body.ingredient_lines[0].bags,[{lot_id:11,quantity_lb:132.75},{lot_id:12,quantity_lb:27.25}]);
  assert.deepEqual(h.requests[1].body.lot_confirmations.map(c=>c.lot_id),[11,12]);
});
test('B74 Spanish all-regular choice removes the empty Yoshon line',async()=>{
  const h=await harness({formula:true,language:'es',draft:shortYoshon(),payload:{formula_entry:true}});
  const lot=h.find(n=>n.name==='regular_oats_lot'),lb=h.find(n=>n.name==='regular_oats_lb');
  lot.value='12';lot.onchange();lb.value='160';lb.oninput();h.button('Confirmar avena regular').onclick();
  assert.deepEqual(plain(h.controller.entries().lines[0].bags),[{lot_id:12,quantity_lb:160}]);
});
test('B74 no split prompt out of season or with enough Yoshon',async()=>{
  for(const change of [i=>i.candidates[0].book_lb=200,i=>i.candidates[1].kosher_hold=false]){
    const draft=shortYoshon();change(draft.formula_entry.ingredients[0]);
    const h=await harness({formula:true,draft,payload:{formula_entry:true}});
    assert.equal(h.find(n=>n.dataset.yoshonShort!==undefined),undefined);
  }
});
test('B74 switching a short lot or removing Yoshon cannot assign extra pounds to regular oats',async()=>{
  const h=await harness({formula:true,draft:shortYoshon(),payload:{formula_entry:true}});
  choice(h,12).onclick();
  const lb=h.find(n=>n.name==='regular_oats_lb');
  assert.equal(lb.value,'');
  assert.ok(h.controller.entries().issue);
  lb.value='27.25';lb.oninput();h.button('Confirm regular oats').onclick();
  h.button('Remove this lot').onclick();
  assert.deepEqual(plain(h.controller.entries().lines[0].bags),[{lot_id:12,quantity_lb:27.25}]);
});
test('B74 changing the original lot with a second row requires actual regular pounds',async()=>{
  const h=await harness({formula:true,draft:shortYoshon(),payload:{formula_entry:true}});
  h.button('Add another lot').onclick();choice(h,12).onclick();
  const lb=h.find(n=>n.name==='bag_lb');
  assert.equal(lb.value,'');assert.ok(h.controller.entries().issue);
  lb.value='39';lb.oninput();
  assert.deepEqual(plain(h.controller.entries().lines[0].bags),[{lot_id:12,quantity_lb:39}]);
});
test('B74 an empty row does not inherit Yoshon pounds before a regular lot is chosen',async()=>{
  const h=await harness({formula:true,draft:shortYoshon(),payload:{formula_entry:true}});
  h.button('Add another lot').onclick();h.button('Remove this lot').onclick();choice(h,12).onclick();
  assert.equal(h.find(n=>n.name==='bag_lb').value,'');
  assert.ok(h.controller.entries().issue);
  assert.deepEqual(plain(h.controller.entries().lines[0].bags),[]);
});
// 132 (owner, 2026-12-17): a shipped lot may be confirmed by the supplier lot number on the bag, only where the draft allows it.
test('the supplier lot number is offered only for the lots the draft marks, and is sent as typed',async()=>{
  const draft={input_plan:[{product_id:1,product_name:'Crumbs 50 LB',lot_id:11,lot_code:'26-09-24-ABCD-001',supplier_lot_confirm:true},{product_id:1,product_name:'Crumbs 50 LB',lot_id:12,lot_code:'26-10-02-ABCD-001'},{product_id:1,product_name:'Crumbs 50 LB',lot_id:13,lot_code:'26-10-09-ABCD-001',supplier_lot_confirm:false}]};
  const h=await harness({path:'/ship/prepare',draft,canCommit:false}),methods=h.all(node=>node.tag==='select'&&node.children.some(o=>o.value==='last4')),values=h.all(node=>node.tag==='input'&&node.autocomplete==='off');
  assert.deepEqual(methods.map(m=>m.children.map(o=>o.value)),[['last4','full_code','pallet','supplier_lot'],['last4','full_code','pallet'],['last4','full_code','pallet']]);
  assert.deepEqual(methods[0].children.at(-1).labels,['Supplier lot number on the bag','Número de lote del proveedor en la bolsa']);
  methods[0].value='supplier_lot';values[0].value=' 4471b ';methods[1].value='full_code';values[1].value='26-10-02-ABCD-001';methods[2].value='last4';values[2].value='-001';
  await h.button('Check confirmations → new draft').onclick();await flush();
  assert.deepEqual(h.requests[1].body.lot_confirmations,[{lot_id:11,method:'supplier_lot',value:' 4471b '},{lot_id:12,method:'full_code',value:'26-10-02-ABCD-001'},{lot_id:13,method:'last4',value:'-001'}]);
});
test('the words above the box follow the chosen way, in both languages',async()=>{
  const draft={input_plan:[{product_id:1,product_name:'Crumbs 50 LB',lot_id:11,lot_code:'26-09-24-ABCD-001',supplier_lot_confirm:true},{product_id:1,product_name:'Crumbs 50 LB',lot_id:12,lot_code:'26-10-02-ABCD-001'}]};
  const h=await harness({path:'/ship/prepare',draft,canCommit:false}),methods=h.all(node=>node.tag==='select'&&node.children.some(o=>o.value==='last4'));
  const code=['Type the code from the lot label','Escribe el código de la etiqueta'],bag=['Type the supplier lot number from the bag','Escribe el número de lote del proveedor de la bolsa'];
  const prompts=()=>h.all(node=>node.tag==='span'&&node.labels&&(node.labels[0]===code[0]||node.labels[0]===bag[0])).map(node=>[...node.labels]);
  assert.deepEqual(prompts(),[code,code]);
  methods[0].value='supplier_lot';methods[0].oninput();
  assert.deepEqual(prompts(),[bag,code]);
  methods[0].value='full_code';methods[0].oninput();
  assert.deepEqual(prompts(),[code,code]);
  // A draft that comes back with the supplier number already chosen opens with the right words.
  const again=await harness({path:'/ship/prepare',draft,canCommit:false,initialConfirmations:[{lot_id:11,method:'supplier_lot',value:'4471B'}]});
  assert.deepEqual(again.all(node=>node.tag==='span'&&node.labels&&(node.labels[0]===code[0]||node.labels[0]===bag[0])).map(node=>[...node.labels]),[bag,code]);
});
// Seam of B69 (papers recheck) and 132 (supplier lot number): "Check again" keeps the ticket when FL refuses.
async function papersTicket(){
  const draft={input_plan:[{product_id:1,product_name:'Crumbs 50 LB',lot_id:11,lot_code:'26-09-24-ABCD-001',supplier_lot_confirm:true}]};
  const papers={blockers:[{code:'PAPERS_CHANGED',message:'The papers changed. Print them again.',message_es:'Los papeles cambiaron. Imprímelos otra vez.'}]};
  const h=await harness({path:'/ship/prepare',draft,canCommit:false,initialConfirmations:[{lot_id:11,method:'supplier_lot',value:'4471B'}],onPrepare:()=>papers});
  const answer=h.ui.request,again=()=>h.find(node=>node.dataset.papersAgain!==undefined);
  const refuse=(code,message)=>{h.ui.request=async(url,body)=>{h.requests.push({url,body:plain(body)});throw Object.assign(Error(message),{result:{detail:{error_code:code,message}}});};};
  const method=()=>h.find(node=>node.tag==='select'&&node.children.some(o=>o.value==='last4')),value=()=>h.find(node=>node.tag==='input'&&node.autocomplete==='off');
  return {h,answer,again,refuse,method,value,papers};
}
test('"Check again" refused for the supplier lot number keeps the lot controls, so the worker can switch to the CNS code',async()=>{
  const {h,answer,again,refuse,method,value}=await papersTicket();
  assert.ok(again());assert.equal(method().value,'supplier_lot');assert.equal(h.button('Record').disabled,true);
  refuse('SUPPLIER_LOT_ON_SEVERAL_LOTS','This supplier lot number is on more than one lot. Type the full CNS code.');
  await again().onclick();await flush();
  assert.deepEqual(h.requests.at(-1).body.lot_confirmations,[{lot_id:11,method:'supplier_lot',value:'4471B'}]);
  assert.deepEqual(h.failures,['This supplier lot number is on more than one lot. Type the full CNS code.']);
  // The ticket stands: the lot controls, their check button, Cancel and Edit; no dead-end "Try prepare again"; Record stays off.
  assert.ok(method()&&value()&&h.button('Check confirmations → new draft')&&h.button('Cancel')&&h.button('Edit entry'));
  assert.equal(h.button('Try prepare again'),undefined);assert.equal(h.button('Record').disabled,true);assert.equal(h.host.children[0]['aria-busy'],'false');
  // The worker switches to the full CNS code and prepares again: FL gets the new confirmation.
  h.ui.request=answer;method().value='full_code';value().value='26-09-24-ABCD-001';method().oninput();
  await h.button('Check confirmations → new draft').onclick();await flush();
  assert.deepEqual(h.requests.at(-1).body.lot_confirmations,[{lot_id:11,method:'full_code',value:'26-09-24-ABCD-001'}]);
  assert.equal(method().value,'full_code');assert.ok(again());
});
test('"Check again" with the papers printed leads to Record; with the papers still changed it keeps its button',async()=>{
  const {h,again,papers}=await papersTicket();
  await again().onclick();await flush();
  assert.equal(h.requests.length,2);assert.equal(h.requests[1].url,'/ship/prepare');assert.ok(again());assert.equal(h.button('Record').disabled,true);
  assert.deepEqual(again().labels,['I printed them again. Check again','Ya los imprimí. Verificar otra vez']);
  delete papers.blockers;papers.can_commit=true;
  await again().onclick();await flush();
  assert.equal(again(),undefined);assert.equal(h.button('Record').disabled,false);
  await h.button('Record').onclick();assert.match(h.requests.at(-1).url,/\/commit$/);
});
test('a receipt says a lot was confirmed by the supplier lot number, what was typed and what is on file',()=>{
  for(const [language,words,title] of [['en','Confirmed by supplier lot number 4471b (on file: 4471B)','Confirmed by'],['es','Confirmado con el número de lote del proveedor 4471b (registrado: 4471B)','Confirmado con']]){
    ledger.lang=language;const html=ledger.draftHtml({lot_confirmations:[{method:'supplier_lot',value:'4471b',matched_supplier_lot:'4471B',confirmed_by:'Confirmed by supplier lot number 4471b (on file: 4471B)',confirmed_by_es:'Confirmado con el número de lote del proveedor 4471b (registrado: 4471B)'}]});
    assert.ok(html.includes('data-en="Confirmed by supplier lot number 4471b (on file: 4471B)" data-es="Confirmado con el número de lote del proveedor 4471b (registrado: 4471B)">'+words+'</span>'),html);
    assert.ok(html.includes('>'+title+'</dt>'),html);assert.ok(!html.includes('confirmed_by_es'));}
  ledger.lang='en';
});
test('a Make or Pack draft never offers the supplier lot number',async()=>{
  const h=await harness({draft:makeDraft,canCommit:false});
  assert.equal(h.all(node=>node.tag==='option'&&node.value==='supplier_lot').length,0);
});

// Ship follows the pallets (rehearsal of 2026-12-18): the ticket says when it is not what is on the pallets.
const NOT_AS_PALLETS={code:'SHIP_NOT_AS_PALLETS',message:'This ticket does not ship what is on the pallets. Granola: on the pallets 5 lb (1 case), on this ticket 10 lb (2 cases).',message_es:'Este envío no lleva lo que está en las tarimas. Granola: en las tarimas 5 lb (1 caja), en este envío 10 lb (2 cajas).'};
test('a ticket that is not what is on the pallets: the blocker in both languages with its own "Check again", and Record stays off',async()=>{
  for(const [language,words] of [['en',NOT_AS_PALLETS.message],['es',NOT_AS_PALLETS.message_es]]){
    const answer={blockers:[NOT_AS_PALLETS]},h=await harness({language,path:'/ship/prepare',draft:{},canCommit:false,onPrepare:()=>answer});
    const record=()=>h.find(node=>node.tag==='button'&&node.labels?.[0]==='Record'),blocker=h.find(node=>node.dataset.blocker==='SHIP_NOT_AS_PALLETS'),again=()=>h.find(node=>node.dataset.palletsAgain!==undefined);
    assert.equal(blocker.textContent,words);assert.equal(blocker.className,'bad');assert.equal(record().disabled,true);
    assert.deepEqual(again().labels,['I corrected the pallets. Check again','Ya corregí las tarimas. Verificar otra vez']);
    assert.equal(h.find(node=>node.dataset.papersAgain!==undefined),undefined);
    // The pallets are corrected on the Pallets page: FL is asked again with the same entry, and the draft can be recorded.
    delete answer.blockers;answer.can_commit=true;
    await again().onclick();await flush();
    assert.equal(h.requests.at(-1).url,'/ship/prepare');assert.equal(again(),undefined);assert.equal(record().disabled,false);
  }
});
test('Record refused because a pallet came off after the draft: FL\'s blockers stand on the ticket, the papers and the load together',async()=>{
  const h=await harness({path:'/ship/prepare',draft:{},canCommit:true});
  const papers={code:'PAPERS_CHANGED',message:'The papers changed. Print them again.',message_es:'Los papeles cambiaron. Imprímelos otra vez.',papers:['packing_slip']};
  const refuse=detail=>{h.ui.request=async(url,body)=>{h.requests.push({url,body:plain(body)});throw Object.assign(Error(detail.message),{status:409,result:{detail}});};};
  refuse({error_code:'PAPERS_CHANGED',message:papers.message,message_es:papers.message_es,papers:papers.papers,blockers:[papers,NOT_AS_PALLETS]});
  await h.button('Record').onclick();await flush();
  assert.deepEqual(h.all(node=>node.dataset.blocker!==undefined&&node.dataset.blocker!=='').map(node=>node.dataset.blocker),['PAPERS_CHANGED','SHIP_NOT_AS_PALLETS']);
  assert.ok(h.find(node=>node.dataset.papersAgain!==undefined));assert.ok(h.find(node=>node.dataset.palletsAgain!==undefined));
  assert.equal(h.button('Record').disabled,true);assert.deepEqual(h.failures,[]);
  // Only the load differs (a server answer without the list still shows its words).
  const only=await harness({path:'/ship/prepare',draft:{},canCommit:true});
  only.ui.request=async(url,body)=>{only.requests.push({url,body:plain(body)});throw Object.assign(Error(NOT_AS_PALLETS.message),{status:409,result:{detail:{error_code:'SHIP_NOT_AS_PALLETS',message:NOT_AS_PALLETS.message,message_es:NOT_AS_PALLETS.message_es}}});};
  await only.button('Record').onclick();await flush();
  assert.equal(only.find(node=>node.dataset.blocker==='SHIP_NOT_AS_PALLETS').textContent,NOT_AS_PALLETS.message);
  assert.ok(only.find(node=>node.dataset.palletsAgain!==undefined));assert.equal(only.find(node=>node.dataset.papersAgain!==undefined),undefined);
});
test('without the shipment check the same words are a plain note on the ticket: no tick box, Record stays on',async()=>{
  const h=await harness({path:'/ship/prepare',draft:{},canCommit:true,onPrepare:()=>({warnings:[{...NOT_AS_PALLETS,requires_ack:false}]})});
  const note=h.find(node=>node.dataset.warningInfo==='SHIP_NOT_AS_PALLETS');
  assert.equal(note.textContent,NOT_AS_PALLETS.message);assert.equal(note.className,'notice');
  assert.equal(h.find(node=>node.dataset.warning==='SHIP_NOT_AS_PALLETS'),undefined);assert.equal(h.button('Record').disabled,false);
  assert.equal(h.find(node=>node.dataset.palletsAgain!==undefined),undefined);
});
// Issue 496 (owner, 2026-12-20): pallets short of the order and "going out short" not confirmed: refused, with the way to the Pallets page.
const SHORT_NOT_CONFIRMED={code:'SHIP_SHORT_NOT_CONFIRMED',message:'This order is going out short and that is not confirmed yet. Confirm it on the Pallets page, then ship. Nothing was recorded.',message_es:'Este pedido sale incompleto y eso aún no está confirmado. Confírmalo en la página de Tarimas y luego envía. No se registró nada.',link:'pallets.html?order=7'};
test('a short load that is not confirmed: the blocker in both languages, the link to the Pallets page and its own "Check again"',async()=>{
  for(const [language,words] of [['en',SHORT_NOT_CONFIRMED.message],['es',SHORT_NOT_CONFIRMED.message_es]]){
    const answer={blockers:[SHORT_NOT_CONFIRMED]},h=await harness({language,path:'/ship/prepare',draft:{order_id:7},canCommit:false,onPrepare:()=>answer});
    const record=()=>h.find(node=>node.tag==='button'&&node.labels?.[0]==='Record'),blocker=h.find(node=>node.dataset.blocker==='SHIP_SHORT_NOT_CONFIRMED'),again=()=>h.find(node=>node.dataset.shortAgain!==undefined),link=()=>h.find(node=>node.dataset.shortPallets!==undefined);
    assert.equal(blocker.textContent,words);assert.equal(blocker.className,'bad');assert.equal(record().disabled,true);
    assert.deepEqual(again().labels,['I confirmed it. Check again','Ya lo confirmé. Verificar otra vez']);
    assert.deepEqual(link().labels,['Open the Pallets page','Abrir la página de Tarimas']);
    assert.equal(link().tag,'a');assert.equal(link().href,'pallets.html');assert.equal(link().target,'_blank');assert.equal(link().rel,'noopener');
    assert.equal(h.find(node=>node.dataset.papersAgain!==undefined),undefined);assert.equal(h.find(node=>node.dataset.palletsAgain!==undefined),undefined);
    // Confirmed on the Pallets page: FL is asked again with the same entry, and the draft can be recorded.
    delete answer.blockers;answer.can_commit=true;
    await again().onclick();await flush();
    assert.equal(h.requests.at(-1).url,'/ship/prepare');assert.equal(again(),undefined);assert.equal(link(),undefined);assert.equal(record().disabled,false);
  }
});
test('Record refused because the confirmation ended after the draft: the same words, link and button stand on the ticket',async()=>{
  const h=await harness({path:'/ship/prepare',draft:{order_id:7},canCommit:true});
  h.ui.request=async(url,body)=>{h.requests.push({url,body:plain(body)});throw Object.assign(Error(SHORT_NOT_CONFIRMED.message),{status:409,result:{detail:{error_code:'SHIP_SHORT_NOT_CONFIRMED',message:SHORT_NOT_CONFIRMED.message,message_es:SHORT_NOT_CONFIRMED.message_es,blockers:[SHORT_NOT_CONFIRMED]}}});};
  await h.button('Record').onclick();await flush();
  assert.equal(h.find(node=>node.dataset.blocker==='SHIP_SHORT_NOT_CONFIRMED').textContent,SHORT_NOT_CONFIRMED.message);
  assert.ok(h.find(node=>node.dataset.shortAgain!==undefined));assert.ok(h.find(node=>node.dataset.shortPallets!==undefined));
  assert.equal(h.button('Record').disabled,true);assert.deepEqual(h.failures,[]);
});
// Issue 490 (owner, 2026-12-20): Ship suggests the lots of the pallet label dates; when none matches it says so.
const OLDEST_FIRST={code:'SHIP_LOTS_OLDEST_FIRST',requires_ack:false,message:'Granola: FL has no lot, or not enough, made on December 19 (the date on the pallet labels). For those pounds FL suggests the oldest lots, as before. Check the lot on the cases; if it is another one, choose the actual lots on the Ship form.',message_es:'Granola: FL no tiene un lote, o no tiene suficiente, hecho el 19 de diciembre (la fecha de las etiquetas de las tarimas). Para esas libras FL sugiere los lotes más antiguos, como antes. Revise el lote en las cajas; si es otro, elija los lotes reales en el formulario de Enviar.'};
test('the suggestion fell back to the oldest lots: a plain note in both languages, no tick box, Record stays on',async()=>{
  for(const [language,words] of [['en',OLDEST_FIRST.message],['es',OLDEST_FIRST.message_es]]){
    const h=await harness({language,path:'/ship/prepare',draft:{},canCommit:true,onPrepare:()=>({warnings:[OLDEST_FIRST]})});
    const note=h.find(node=>node.dataset.warningInfo==='SHIP_LOTS_OLDEST_FIRST');
    assert.equal(note.textContent,words);assert.equal(note.className,'notice');
    assert.equal(h.find(node=>node.dataset.warning==='SHIP_LOTS_OLDEST_FIRST'),undefined);assert.equal(h.find(node=>node.tag==='button'&&node.labels?.[0]==='Record').disabled,false);
  }
});
// Issue 490 item 2: the "no photo yet" box is not shown once the draft holds the photo it asks for.
// FL's own words for the two warnings (ship_proof.py, receive_matching.py); neither needs a tick.
const shipProof={code:'SHIP_PROOF_REQUIRED',requires_ack:false,message:'Attach a photo of the signed BOL, pickup receipt or packing slip, or choose "No signed copy" and type what happened. Nothing was recorded.',message_es:'Adjunta una foto del BOL, recibo de recogida o nota de empaque firmados, o elige "Sin copia firmada" y escribe qué pasó. No se registró nada.'};
const receivePhoto={code:'RECEIVE_PHOTO_REQUIRED',requires_ack:false,message:'No photo attached. Add the photo of the BOL.',message_es:'Sin foto. Agrega la foto del BOL.'};
const otherDay={code:'NOT_SAME_DAY',requires_ack:true,message:'Shipped on another day.',message_es:'Enviado otro día.'};
const unmatched={code:'DELIVERY_UNMATCHED',requires_ack:false,message:'No order chosen.',message_es:'No se eligió pedido.'};
const photoDraft=async(path,warnings,extra={})=>{const h=await harness({path,photoKind:'bol',result:{receipt_number:'SHP-261220-001',success:true},onPrepare:()=>({warnings}),...extra});
  // FL's answer to an upload carries the content type (attachments.py public()); the phone camera gives an image.
  h.ui.upload=async(file,kind)=>{h.uploads.push({file,kind});return {attachment_id:91,kind,content_type:file.type||'image/jpeg'};};return h;};
const box=(h,code)=>h.find(node=>node.dataset.warning===code),shown=(h,code)=>box(h,code).parent.hidden!==true;
const sent=async h=>{await h.button(h.ui.lang==='es'?'Registrar':'Record').onclick();return h.requests.at(-1).body;};
for(const language of ['en','es'])test(`Ship: a photo attached on the form hides the "attach a photo" box and Record sends what an unticked box sent, in ${language}`,async()=>{
  const h=await photoDraft('/ship/prepare',[shipProof,otherDay],{language,initialAttachment:{attachment_id:88,kind:'bol',content_type:'image/jpeg'}});
  assert.equal(shown(h,'SHIP_PROOF_REQUIRED'),false);assert.equal(shown(h,'NOT_SAME_DAY'),true,'every other box stays');
  assert.ok(h.find(node=>node.textContent===(language==='es'?'Foto adjunta':'Photo attached')));
  box(h,'NOT_SAME_DAY').checked=true;
  assert.deepEqual(await sent(h),{payload_hash:'hash-1',acknowledged_warnings:['NOT_SAME_DAY'],attachment_ids:[88]});
});
test('Ship: with no photo the box is there as before, ticked or not, and Record sends the tick as before',async()=>{
  const plain=await photoDraft('/ship/prepare',[shipProof]);assert.equal(shown(plain,'SHIP_PROOF_REQUIRED'),true);
  assert.deepEqual(await sent(plain),{payload_hash:'hash-1',acknowledged_warnings:[]});
  const ticked=await photoDraft('/ship/prepare',[shipProof]);box(ticked,'SHIP_PROOF_REQUIRED').checked=true;
  assert.deepEqual(await sent(ticked),{payload_hash:'hash-1',acknowledged_warnings:['SHIP_PROOF_REQUIRED']});
});
test('Ship: a photo added on the draft hides the box at once; a tick made before it is not sent',async()=>{
  const h=await photoDraft('/ship/prepare',[shipProof,otherDay]);box(h,'SHIP_PROOF_REQUIRED').checked=true;box(h,'NOT_SAME_DAY').checked=true;
  const photo=h.find(node=>node.type==='file');photo.files=[{name:'signed.png'}];await photo.onchange();
  assert.equal(shown(h,'SHIP_PROOF_REQUIRED'),false);assert.equal(box(h,'SHIP_PROOF_REQUIRED').checked,false);assert.equal(shown(h,'NOT_SAME_DAY'),true);
  assert.deepEqual(await sent(h),{payload_hash:'hash-1',acknowledged_warnings:['NOT_SAME_DAY'],attachment_ids:[91]});
});
test('Ship: a photo that did not upload leaves the box',async()=>{
  const h=await photoDraft('/ship/prepare',[shipProof]);h.ui.upload=async()=>{throw Error('offline');};
  const photo=h.find(node=>node.type==='file');photo.files=[{name:'signed.png'}];await photo.onchange();
  assert.equal(shown(h,'SHIP_PROOF_REQUIRED'),true);assert.equal('attachment_ids' in await sent(h),false);
});
for(const language of ['en','es'])test(`Receive: the BOL photo hides the "no photo attached" box; the other notes keep their boxes, in ${language}`,async()=>{
  const h=await photoDraft('/receive/prepare',[unmatched,receivePhoto],{language,initialAttachment:{attachment_id:88,kind:'bol',content_type:'image/jpeg'}});
  assert.equal(shown(h,'RECEIVE_PHOTO_REQUIRED'),false);assert.equal(shown(h,'DELIVERY_UNMATCHED'),true);
  assert.deepEqual(await sent(h),{payload_hash:'hash-1',acknowledged_warnings:[],attachment_ids:[88]});
});
test('Receive: "No paperwork came" with any photo hides the box',async()=>{
  const h=await photoDraft('/receive/prepare',[receivePhoto],{photoKind:'lot_tag',payload:{no_paperwork_note:'Driver had no papers'},initialAttachment:{attachment_id:88,kind:'lot_tag',content_type:'image/png'}});
  assert.equal(shown(h,'RECEIVE_PHOTO_REQUIRED'),false);
});
test('Receive: a lot-tag photo where FL still wants the BOL keeps the box; changing the photo to BOL hides it',async()=>{
  const h=await photoDraft('/receive/prepare',[receivePhoto],{photoKind:'lot_tag',initialAttachment:{attachment_id:88,kind:'lot_tag',content_type:'image/png'},initialPhoto:{name:'label.png'}});
  assert.equal(shown(h,'RECEIVE_PHOTO_REQUIRED'),true,'FL will still open a "photo missing" item, so it still says so');
  const type=h.find(node=>node.name==='draft_photo_kind');type.value='bol';await type.onchange();
  assert.equal(shown(h,'RECEIVE_PHOTO_REQUIRED'),false);assert.deepEqual((await sent(h)).attachment_ids,[91]);
});
test('Receive: with no photo the box is there as before, and one added on the draft as BOL hides it',async()=>{
  const h=await photoDraft('/receive/prepare',[receivePhoto]);assert.equal(shown(h,'RECEIVE_PHOTO_REQUIRED'),true);
  const photo=h.find(node=>node.type==='file');photo.files=[{name:'bol.png'}];await photo.onchange();
  assert.deepEqual(h.uploads.map(u=>u.kind),['bol']);assert.equal(shown(h,'RECEIVE_PHOTO_REQUIRED'),false);
});
test('a photo warning FL does need a tick for is never hidden, and its tick is sent',async()=>{
  const h=await photoDraft('/ship/prepare',[{...shipProof,requires_ack:true}],{initialAttachment:{attachment_id:88,kind:'bol',content_type:'image/jpeg'}});
  assert.equal(shown(h,'SHIP_PROOF_REQUIRED'),true);box(h,'SHIP_PROOF_REQUIRED').checked=true;
  assert.deepEqual((await sent(h)).acknowledged_warnings,['SHIP_PROOF_REQUIRED']);
});
// Only an image is photo evidence for FL (ship_proof.is_proof, receive_matching._image): a PDF of the paper keeps the box.
for(const [path,code,warning,payload] of [['/ship/prepare','SHIP_PROOF_REQUIRED',shipProof,{}],['/receive/prepare','RECEIVE_PHOTO_REQUIRED',receivePhoto,{}],['/receive/prepare','RECEIVE_PHOTO_REQUIRED',receivePhoto,{no_paperwork_note:'Driver had no papers'}]])
 test(`${path}${payload.no_paperwork_note?' with "No paperwork came"':''}: a PDF keeps the box, on the form or added on the draft; an image then hides it`,async()=>{
  const form=await photoDraft(path,[warning],{payload,initialAttachment:{attachment_id:88,kind:'bol',content_type:'application/pdf'}});
  assert.equal(shown(form,code),true,'PDF attached on the form');box(form,code).checked=true;
  assert.deepEqual(await sent(form),{payload_hash:'hash-1',acknowledged_warnings:[code],attachment_ids:[88]},'and its tick is sent as before');
  const h=await photoDraft(path,[warning],{payload}),photo=h.find(node=>node.type==='file');
  photo.files=[{name:'bol.pdf',type:'application/pdf'}];await photo.onchange();assert.equal(shown(h,code),true,'PDF added on the draft');
  photo.files=[{name:'bol.jpg',type:'image/jpeg'}];await photo.onchange();assert.equal(shown(h,code),false,'image added on the draft');
  photo.files=[{name:'bol.pdf',type:'application/pdf'}];await photo.onchange();assert.equal(shown(h,code),true,'replaced by a PDF again');
});
test('an attachment whose answer names no content type keeps the box (FL counts it as no image)',async()=>{
  for(const [path,code,warning] of [['/ship/prepare','SHIP_PROOF_REQUIRED',shipProof],['/receive/prepare','RECEIVE_PHOTO_REQUIRED',receivePhoto]]){
    const h=await photoDraft(path,[warning],{initialAttachment:{attachment_id:88,kind:'bol'}});assert.equal(shown(h,code),true,path);}
});
test('Ship: an image that is not the signed paper (truck photo) keeps the box',async()=>{
  const h=await photoDraft('/ship/prepare',[shipProof],{photoKind:'truck_photo',initialAttachment:{attachment_id:88,kind:'truck_photo',content_type:'image/jpeg'}});
  assert.equal(shown(h,'SHIP_PROOF_REQUIRED'),true);
});
test('Receive: a "No paperwork came" note of spaces only does not count as a note',async()=>{
  const h=await photoDraft('/receive/prepare',[receivePhoto],{photoKind:'lot_tag',payload:{no_paperwork_note:'   '},initialAttachment:{attachment_id:88,kind:'lot_tag',content_type:'image/png'}});
  assert.equal(shown(h,'RECEIVE_PHOTO_REQUIRED'),true);
});
// Issue 490 item 8: after a new order is recorded the screen shows the order number (SO-...) with the receipt number (ORD-...).
const orderResult={success:true,receipt_number:'ORD-261220-001',order_id:5,order_number:'SO-261220-001'};
const recordedLine=h=>h.find(node=>node.tag==='p'&&node.children.some(child=>child.tag==='a'&&child.textContent==='ORD-261220-001'));
const text=node=>node.textContent+node.children.map(text).join('');
for(const language of ['en','es'])test(`a recorded new order shows the order number beside the receipt number in ${language}`,async()=>{
  const spanish=language==='es',h=await harness({path:'/sales/orders/prepare',language,result:orderResult});await h.button(spanish?'Registrar':'Record').onclick();
  const line=recordedLine(h);assert.equal(text(line),spanish?'Registrado — recibo ORD-261220-001 · Número de pedido SO-261220-001':'Recorded — receipt ORD-261220-001 · Order number SO-261220-001');
  const also=h.find(node=>node.dataset.orderNumber!==undefined);assert.equal(also.parent,line,'on the same line as the receipt number');
  assert.deepEqual(also.children.map(node=>[node.tag,node.textContent]),[['strong','SO-261220-001']]);
  h.switchLanguage(spanish?'en':'es');assert.equal(text(line),spanish?'Recorded — receipt ORD-261220-001 · Order number SO-261220-001':'Registrado — recibo ORD-261220-001 · Número de pedido SO-261220-001');
  assert.equal(h.requests.length,2,'prepare and Record only: nothing more is asked of FL');assert.deepEqual(h.requests.at(-1).body,{payload_hash:'hash-1',acknowledged_warnings:[]});
});
test('an order approved from an uploaded customer PO shows its order number too',async()=>{
  const h=await harness({path:'/sales/orders/extract/approve/prepare',result:orderResult});await h.button('Record').onclick();
  assert.equal(text(recordedLine(h)),'Recorded — receipt ORD-261220-001 · Order number SO-261220-001');
});
test('no order number when FL sent none, and never on another entry type',async()=>{
  const none=await harness({path:'/sales/orders/prepare',result:{success:true,receipt_number:'ORD-261220-001'}});await none.button('Record').onclick();
  assert.equal(none.find(node=>node.dataset.orderNumber!==undefined),undefined);assert.equal(text(recordedLine(none)),'Recorded — receipt ORD-261220-001');
  for(const path of ['/ship/prepare','/sales/orders/5/lines/prepare','/sales/orders/5/status/prepare']){const h=await harness({path,result:orderResult});await h.button('Record').onclick();assert.equal(h.find(node=>node.dataset.orderNumber!==undefined),undefined,path);}
});

test('only purchase cancellation replaces the shared draft buttons, in both languages', async()=>{
  for(const path of ['/make/prepare','/pack/prepare','/ship/prepare','/sales/orders/8/cancel/prepare']){
    const h=await harness({path});
    assert.ok(h.button('Cancel') && h.button('Record'));
    h.switchLanguage('es');
    assert.ok(h.button('Cancelar') && h.button('Registrar'));
  }
  const path='/expected-receipts/8/cancel/prepare';
  for(const single_product of [false,true]){
    const h=await harness({path,draft:{single_product}});
    assert.ok(h.button(single_product?'Go back, keep the product':'Go back, keep the order'));
    assert.ok(h.button(single_product?'Cancel this product':'Cancel this order'));
    assert.equal(h.button('Record'),undefined);
    h.switchLanguage('es');
    h.button(single_product?'Volver y conservar el producto':'Volver y conservar el pedido').onclick();
    assert.equal(h.requests.length,1);
  }
  const old=await harness({path,draft:{status:'cancelled'}});
  assert.equal(old.button('Cancel this order'),undefined);
  assert.equal(old.button('Record'),undefined);
});
