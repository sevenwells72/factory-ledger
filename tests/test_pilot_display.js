const {test}=require('node:test');
const assert=require('node:assert/strict');
const ui=require('../dashboard/ledger-ui.js');
for(const lang of ['en','es'])test(`completed ship receipt uses current proof everywhere (${lang})`,()=>{
 ui.lang=lang;
 const receipt={shipment:{proof_status:'complete',proof_due_at:'2026-10-22T03:59:00Z'},draft:{photo:'pending'},response:{proof_status:'photo_pending',proof_due_at:'2026-10-22T03:59:00Z',lots_used:[{lot_code:'JUST-PACKED',quantity_lb:15}]}};
 const html=ui.draftHtml(ui.receiptData(receipt));
 assert.ok(html.includes(lang==='en'?'Photo attached ✓':'Foto adjunta ✓'));
 assert.doesNotMatch(html,/Photo pending|Photo due|Foto pendiente|Fecha límite de foto|11:59/);
 assert.match(html,/JUST-PACKED/);assert.match(html,/15/);
 assert.equal(receipt.draft.photo,'pending');assert.equal(receipt.response.proof_status,'photo_pending');
});
// PR 266 (migration 107), Codex review: "No signed copy" is shown as such, with the worker's own words, in both languages.
for(const lang of ['en','es'])test(`a No signed copy shipment says so and shows what happened, on the draft and the receipt (${lang})`,()=>{
 ui.lang=lang;const note='Driver left before signing';
 const draft=ui.draftHtml({bol_reference:'BOL-7',photo:'no_signed_copy',no_signed_copy_note:note});
 const receipt=ui.draftHtml(ui.receiptData({shipment:{proof_status:'no_signed_copy'},draft:{photo:'no_signed_copy',no_signed_copy_note:note},response:{proof_status:'no_signed_copy',no_signed_copy_note:note}}));
 for(const html of [draft,receipt]){
  assert.ok(html.includes('>'+(lang==='en'?'No signed copy':'Sin copia firmada')+'<'),html);
  assert.ok(html.includes('>'+(lang==='en'?'No signed copy: what happened':'Sin copia firmada: qué pasó')+'<'),html);
  assert.ok(html.includes(note));
  assert.doesNotMatch(html,/Photo pending|Foto pendiente|>pending<|>no_signed_copy</);
 }
});
test('pending ship proof keeps the pending state and deadline',()=>{
 ui.lang='en';const html=ui.draftHtml(ui.receiptData({shipment:{proof_status:'photo_pending',proof_due_at:'2026-10-22T03:59:00Z'}}));
 assert.match(html,/Photo pending/);assert.match(html,/Photo due/);assert.doesNotMatch(html,/Photo attached ✓/);
});
test('make shows chosen plan first and preserves every other lot behind Show more lots',()=>{
 ui.lang='en';const lots=Array.from({length:65},(_,i)=>({lot_code:`LOT-${i}`,available_lb:20}));
 const draft={ingredients:[{ingredient_id:1,ingredient_name:'Oats',needed_lb:25,lots}],input_plan:[{product_id:1,lot_id:60,lot_code:'LOT-59',quantity_lb:20,confirmed:false},{product_id:1,lot_id:61,lot_code:'LOT-60',quantity_lb:5,confirmed:false}]};
 const before=JSON.stringify(draft),phone=ui.makeDraftHtml(draft,true),desktop=ui.makeDraftHtml(draft,false);
 assert.match(phone,/<details class="more-lots">/);assert.match(desktop,/<details class="more-lots" open>/);
 assert.ok(phone.indexOf('LOT-59')<phone.indexOf('<details'));assert.ok(phone.indexOf('LOT-60')<phone.indexOf('<details'));
 assert.ok(phone.indexOf('LOT-0')>phone.indexOf('<details'));
 for(const lot of lots)assert.ok(phone.includes(lot.lot_code));
 assert.equal(JSON.stringify(draft),before);assert.equal(draft.input_plan.every(lot=>!lot.confirmed),true);
});
test('pilot details and notes render escaped on draft and receipt',()=>{
 ui.lang='en';const html=ui.draftHtml({found_location:'Dry storage rack 3',target_product:'Classic Granola 12 oz',note:'<b>private note</b>',lines:[{product:'Classic',lots:[{lot_code:'PACKED-TODAY',quantity_lb:12}]}]});
 for(const label of ['Found location','Dry storage rack 3','Packed product','Classic Granola 12 oz','Note','PACKED-TODAY'])assert.ok(html.includes(label));
 assert.doesNotMatch(html,/<b>/);assert.match(html,/&lt;b&gt;/);
});
test('void note remains optional and passes the exact trimmed note to prepare',()=>{
 assert.deepEqual(ui.voidRequest(12,'   ').body,{reason:'data_entry_error',client_source:'dashboard'});
 assert.equal(ui.voidRequest(12,' Wrong entry after recount ').body.note,'Wrong entry after recount');
});

for(const action of ['create_customer','create_order'])test(`${action} receipt replaces historical midnight snapshot with actual entry time`,()=>{
 ui.lang='en';const original={action,happened_at:'2026-10-19T19:37:00-04:00',draft:{happened_at:'2026-10-19T00:00:00-04:00'},response:{entry_timing:{happened_at:'2026-10-19T00:00:00-04:00'}}};
 const html=ui.draftHtml(ui.receiptData(original));assert.match(html,/7:37 PM/);assert.doesNotMatch(html,/12:00 AM/);
 assert.equal(original.draft.happened_at,'2026-10-19T00:00:00-04:00');
});

for(const [code,en,es] of [['floor','Floor','Piso'],['office','Office','Oficina'],['owner','Owner','Propietario']])test(`actor role ${code} has bilingual draft and Assistant display labels`,()=>{
 const display=require('../dashboard/assistant-display.js');for(const [lang,label] of [['en',en],['es',es]]){ui.lang=lang;const html=ui.draftHtml({actor:{role:code}});assert.ok(html.includes('>'+label+'</span>'));assert.equal(display.plainLabel(code,lang),label);assert.match(html,/data-en=/);assert.match(html,/data-es=/);}
});

for(const lang of ['en','es'])test('driver paper shown separately on draft '+lang,()=>{
 ui.lang=lang;
 const html=ui.draftHtml({driver_bol_reference:'D-45',driver_bol_attachment_id:98765,photo:'pending'});
 assert.match(html,/D-45/);assert.doesNotMatch(html,/98765/);
 assert.ok(html.includes(lang==='en'?'Driver’s BOL photo':'Foto del BOL del conductor'));
 assert.match(html,/>pending</);
 assert.ok(html.includes(lang==='en'?'Photo attached ✓':'Foto adjunta ✓'));
});
