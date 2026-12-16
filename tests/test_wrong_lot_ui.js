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
test('corrected pounds are never a second amount, and one graph node gathers the notes of every make',()=>{
 const input=(id,lb,extra={})=>({lot_id:1,lot_code:'A',quantity:lb,...extra});
 const origin={transactions:[{transaction_id:10,inputs:[input(1,400)]},{transaction_id:11,inputs:[input(1,300,{wrong_lot:[note('corrected')],other_lots:[{lot_id:2,link:'corrected',corrected_lb:100}]})]},
  {transaction_id:12,inputs:[input(1,200,{wrong_lot:[note('corrected',{transaction_id:13})],other_lots:[{lot_id:2,link:'corrected',corrected_lb:50}]})]}]};
 const [lot]=report.inputsByLot(origin);assert.equal(lot.quantity,900);assert.deepEqual(lot.txns,[10,11,12]);assert.equal(lot.notes.length,2);assert.equal(lot.others[0].corrected_lb,150);
 assert.match(read('traceability.html'),/FLTraceReport\.inputsByLot\(origin\)/);
 assert.match(read('trace-report.js'),/qty\(sh\.quantity_lb,n\.unit\) \+ partOf\(sh\)/);assert.match(read('trace-report.js'),/part of the amount recorded on lot/);
});
test('the backward graph goes on from the lot really used to its own ingredients and supplier',()=>{
 const vm=require('node:vm');const html=read('traceability.html');const cut=(from,to)=>html.slice(html.indexOf(from),html.indexOf(to));
 const sandbox={graphNodes:[],graphLinks:[],FLTraceReport:report,FLDesign:{date:String},fmtQty:(q,u)=>q+' '+(u||'lb'),mismatchText:()=>'',Map,Set};
 vm.createContext(sandbox);vm.runInContext(cut('function applyMadeOrigin(','async function traceBackwardTree(')+cut('function addNode(','// ═══════════════════════════════════════════════════════\n// STATUS'),sandbox);
 const got=(id,name)=>({kind:'received',transaction_id:id,supplier_name:name,quantity_lb:1000});
 const made={kind:'made',also_received:[{kind:'received',transaction_id:3,supplier_name:'Second Supplier',quantity_lb:20}],transactions:[{transaction_id:5,inputs:[{lot_id:9,lot_code:'C',product_name:'Oats',quantity:300,origin:got(1,'Right Supplier')}]}]};
 const origin={kind:'made',transactions:[{transaction_id:7,inputs:[{lot_id:2,lot_code:'R',product_name:'Batch',quantity:300,wrong_lot:[note('corrected')],
  origin:got(2,'Wrong Supplier'),other_lots:[{lot_id:3,lot_code:'U',product_name:'Batch',link:'corrected',corrected_lb:300,origin:made}]}]}]};
 sandbox.addNode({id:'start',layer:0});sandbox.addTreeInputs('start',origin,-1,{confirmed:0,gaps:0,mismatches:[]});
 const labels=sandbox.graphNodes.map(n=>n.label);for(const name of ['R','U','C','Right Supplier','Second Supplier','Wrong Supplier'])assert.equal(labels.filter(l=>l===name).length,1,name);
 assert.ok(sandbox.graphLinks.some(l=>l.source==='ing-9'&&l.target==='batch-3'));assert.ok(sandbox.graphLinks.some(l=>l.source==='batch-3'&&l.target==='start'));
 assert.match(sandbox.graphNodes.find(n=>n.label==='R').detail,/CORRECTED/);
});
