const test=require('node:test');const assert=require('node:assert/strict');const fs=require('node:fs');const path=require('node:path');
// Wrong-lot corrections (migration 118): the words on the recall report, and the form's wiring.
const report=require('../dashboard/trace-report.js');
const read=file=>fs.readFileSync(path.join(__dirname,'../dashboard',file),'utf8');
const note=(link,extra={})=>({link,receipt_number:'ADJ-1',transaction_id:9,quantity_lb:300,other_lot:{lot_code:'U-1'},...extra});

test('a recorded line says corrected, possible or other lot not known, and names the other lot',()=>{
 assert.match(report.marks({wrong_lot:[note('corrected')]}),/CORRECTED \(ADJ-1\): 300 lb really came from lot U-1/);
 assert.match(report.marks({corrected:true,wrong_lot:[note('corrected',{other_lot:{lot_code:'R-1'}})]}),/CORRECTED \(ADJ-1\): really used here, recorded as lot R-1/);
 assert.match(report.marks({wrong_lot:[note('possible')]}),/POSSIBLE \(ADJ-1\): may really be lot U-1/);
 assert.match(report.marks({wrong_lot:[note('other_lot_unknown',{other_lot:null})]}),/OTHER LOT NOT KNOWN/);
 assert.equal(report.marks({}),'');
});
test('the form and the receipt load it, it never writes HTML, and the old single-lot box hides once it is on',()=>{
 for(const page of ['entry.html','receipt.html'])assert.match(read(page),/ledger-ticket\.js\?v=\d+"><\/script>[^]*wrong-lot\.js\?v=\d+"/);
 const form=read('wrong-lot.js');assert.doesNotMatch(form,/innerHTML/);
 for(const words of ['Which lot was really used?','¿Qué lote se usó realmente?','Not sure','No estoy seguro'])assert.ok(form.includes(words),words);
 assert.match(read('entry.js'),/pairBox\.hidden=bothSides\|\|/);assert.match(read('entry.js'),/if\(bothSides\)wrongLot=ui\.wrongLotForm/);
 assert.match(read('ledger-ticket.js'),/startsWith\('WRONG_LOT_'\)/);
});
