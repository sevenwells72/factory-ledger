'use strict';
const test=require('node:test');
const assert=require('node:assert/strict');
const {receiptWarnings}=require('../dashboard/save-feedback.js');

test('a recorded receipt does not repeat the earlier proof refusal in either language',()=>{
  const warnings=[{code:'SHIP_PROOF_REQUIRED',message:'Nothing was recorded.',message_es:'No se registró nada.'},
    {code:'OTHER',message:'Check the lot.'}];
  for(const attachments of [[],[{id:25}]]){
    const receipt={warnings,attachments,status:'committed'};
    assert.deepEqual(receiptWarnings(receipt),[warnings[1]]);
    for(const status of ['rejected','awaiting_approval'])
      assert.equal(receiptWarnings({...receipt,status})[0].code,'SHIP_PROOF_REQUIRED');
    assert.equal(receipt.warnings.length,2);
  }
});
