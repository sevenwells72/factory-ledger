const {test}=require('node:test');
const assert=require('node:assert/strict');
const ui=require('../dashboard/ledger-ui.js');
test('void controls fail closed and rely on per-entry FL actions',()=>{
 const receipt={transactions:[{id:12,allowed_actions:['void']},{id:13,allowed_actions:[]},{id:14}]};
 for(const flag of [false,undefined,null,1,'true'])assert.deepEqual(ui.voidChoices(receipt,flag),[]);
 assert.deepEqual(ui.voidChoices(receipt,true).map(t=>t.id),[12]);
 assert.deepEqual(ui.voidChoices({},true),[]);
});
test('void submits the fixed reason only through prepare',()=>{
 assert.deepEqual(ui.voidRequest(12),{path:'/void/12/prepare',body:{reason:'data_entry_error',client_source:'dashboard'}});
 for(const id of [0,-1,'12',NaN])assert.throws(()=>ui.voidRequest(id));
});
test('voided original preserves exact VD backlink',()=>{
 assert.deepEqual(ui.receiptState({status:'committed',transactions:[{id:12,effective_status:'voided',void_receipt_number:'VD-261014-001'}]}),
 {tone:'voided',state:'voided',voidReceipt:'VD-261014-001'});
});
test('void warning: one link per later entry that has a receipt, and it is a note, never a tick',()=>{
 const warning={code:'VOID_LATER_ENTRIES',requires_ack:false,entries:[
  {transaction_id:9,type:'ship',receipt_number:'SHP-261219-001',used_lb:15},
  {transaction_id:8,type:'pack',receipt_number:'PK-261219-001',used_lb:30},
  {transaction_id:7,type:'adjust',receipt_number:null,used_lb:1}]};
 assert.deepEqual(ui.voidLaterItems(warning),[
  {text:'SHP-261219-001',href:'receipt.html?number=SHP-261219-001'},
  {text:'PK-261219-001',href:'receipt.html?number=PK-261219-001'}]);
 assert.deepEqual(ui.voidLaterItems({}),[]);assert.deepEqual(ui.voidLaterItems(null),[]);
 assert.equal(ui.voidLaterItems({entries:[{receipt_number:'A&B #1'}]})[0].href,'receipt.html?number=A%26B%20%231');
 const ticket=require('node:fs').readFileSync('dashboard/ledger-ticket.js','utf8');
 assert.match(ticket,/const noteOnly=w=>w\.requires_ack===false&&\(w\.code==='VOID_LATER_ENTRIES'\|\|/);
 assert.match(ticket,/if\(w\.code==='VOID_LATER_ENTRIES'\)ui\.voidLaterLinks\(card,w\);return;\}/);
});
