const test=require('node:test');
const assert=require('node:assert/strict');
const fs=require('node:fs');
const path=require('node:path');
const report=require('../dashboard/trace-report.js');
const fixture=JSON.parse(fs.readFileSync(path.join(__dirname,'visual/fixtures/trace-BB110927.json')));

test('BB110927 preserves every batch association, estimated share and actual gap count in screen and text',()=>{
  const data=report.build(fixture,'backward');
  const inputs=data.sections[0].rows;
  assert.equal(inputs.filter(r=>r[1]==='make #2947').length,7,'all seven recorded ingredients');
  const oats=inputs.filter(r=>r[3].includes('Oats'));
  assert.deepEqual(oats.map(r=>r[1]),['make #2926','make #2927','make #2936','make #2947','make #2965']);
  assert.deepEqual(oats.map(r=>r[6]),['87.1549 lb','217.8871 lb','458 lb','1,374 lb','109.2557 lb']);
  assert.equal(data.gaps.length,2);
  const html=report.html(data),text=report.text(data);
  for(const value of ['Trace gaps: 2','1,374 lb','109.2557 lb','Nation Harvest','National Harvest','not physically verified']) {
    assert(html.includes(value),`screen includes ${value}`);assert(text.includes(value),`text includes ${value}`);
  }
  assert(!text.includes('Legacy Gaps:     0'));
  assert(text.includes('Remaining quantity: 3,855 lb'));
});

test('shared upstream lots stay attached to each path and untrusted strings stay text',()=>{
  const changed=structuredClone(fixture);
  changed.forward_trace.lots[0].product_name='<img src=x onerror=alert(1)>';
  const r=report.build(changed,'backward');
  assert(report.html(r).includes('&lt;img'));
  assert(!report.html(r).includes('<img'));
  assert(report.text(r).includes('<img'));
  assert.equal(r.sections[0].rows.filter(row=>row[3].includes('(lot ID 616)')).length,5);
  assert.equal(r.gaps.filter(row=>row[0].includes('(lot ID 616)')).length,1,'unique origin gaps, not traversal count');
});

test('multiple outputs allocate a labelled proportional share without changing recorded use',()=>{
  const changed=structuredClone(fixture);
  const root=changed.input_tree;
  root.output_lb=1927.5;
  root.transactions[0].lot_output_lb=1927.5;
  const r=report.build(changed,'backward');
  const oats=r.sections[0].rows.find(row=>row[1]==='make #2947' && row[3].includes('Oats'));
  assert.equal(oats[5],'1,374 lb');assert.equal(oats[6],'687 lb');
});

test('pooled identity and historical notes never imply one verified supplier lot',()=>{
  const data=structuredClone(fixture);
  const input=data.input_tree.transactions[0].inputs[0].origin.transactions[0].inputs[0];
  input.entry_source_notes='POOLED opening stock; PROVISIONAL FIFO, not read from labels';
  const r=report.build(data,'backward');
  const html=report.html(r),text=report.text(r);
  assert(html.includes('Pooled inventory — no single supplier lot'));
  assert(text.includes('Pooled inventory — no single supplier lot'));
  assert(text.includes('PROVISIONAL FIFO, not read from labels'));
  assert(text.includes('Historical notes are recorded claims, not new physical verification.'));
});

test('commingled source entries are listed separately from receipts and never reduced to one lot',()=>{
  const data=structuredClone(fixture);
  const input=data.input_tree.transactions[0].inputs[0].origin.transactions[0].inputs[0];
  input.lot_type='commingled';
  input.supplier_lot_entries=[{supplier_lot_code:'SUP-A',supplier_name:'Source A',quantity_lb:20},{supplier_lot_code:'SUP-B',supplier_name:'Source B',quantity_lb:30}];
  const r=report.build(data,'backward');
  const entries=r.sections.find(s=>s.title==='Recorded supplier-lot entries').rows;
  assert.deepEqual(entries.map(e=>e[2]),['SUP-A','SUP-B']);
  for(const output of [report.html(r),report.text(r)])for(const value of ['Source A','Source B','SUP-A','SUP-B','Pooled inventory — no single supplier lot','not an allocation to individual receipts'])assert(output.includes(value));
});

test('multi-output makes show consumption once and label every repeated row',()=>{
  const data=structuredClone(fixture),n=data.forward_trace.lots[0];
  data.forward_trace.consumption=[1,2].map(id=>({source_lot_id:n.lot_id,lot_id:n.lot_id,type:'make',transaction_id:99,quantity_used:80,unit:'lb',output_quantity:40,produced_date:'2026-11-09'}));
  const r=report.build(data,'forward'),rows=r.sections.find(s=>s.title==='Forward — every consuming make and pack').rows;
  assert.equal(rows[0][3],'80 lb');assert.equal(rows[1][3],'Same consumption as above, do not add');
  assert(report.text(r).includes('Recorded quantity used: Same consumption as above, do not add'));
});

test('a wrong-lot correction is its own labelled section and both lots appear in the backward rows',()=>{
  const changed=structuredClone(fixture);
  const input=changed.input_tree.transactions[0].inputs[0];
  const move={transaction_id:9001,receipt_number:'ADJ-261124-009',corrected_date:'2026-11-24',product_name:input.product_name,
    restored_lot_id:input.lot_id,restored_lot_code:input.lot_code,used_lot_id:777001,used_lot_code:'26-11-20-OTHR-002',quantity_lb:40,
    label:'Wrong-lot correction ADJ-261124-009'};
  input.paired_moves=[{...move,other_lot:{lot_id:777001,lot_code:'26-11-20-OTHR-002',role:'corrected_to'}}];
  input.paired_lots=[{lot_id:777001,lot_code:'26-11-20-OTHR-002',product_id:input.product_id,product_name:input.product_name,
    supplier_lot_code:'OTHER-SUP-LOT',origin:{kind:'received',transaction_id:9000,supplier_name:'Other Supplier',receipt_number:'RCV-261120-002',quantity_lb:500,received_date:'2026-11-20'}}];
  changed.paired_moves=[move];
  const r=report.build(changed,'backward');
  const section=r.sections.find(s=>s.title.startsWith('Wrong-lot corrections: 1'));
  assert(section,'the correction has its own section');
  assert(section.note.includes('includes both lots') && section.note.includes('not physical verification'));
  assert.deepEqual(section.rows[0].slice(0,1).concat(section.rows[0].slice(3)),
    ['ADJ-261124-009',`${input.lot_code} (lot ID ${input.lot_id})`,'26-11-20-OTHR-002 (lot ID 777001)','40 lb']);
  const inputs=r.sections[0].rows;
  assert(inputs.some(row=>row[3].includes(`(lot ID ${input.lot_id})`) && row[3].includes('WRONG-LOT CORRECTION: also lot 26-11-20-OTHR-002')));
  const other=inputs.find(row=>row[3].includes('(lot ID 777001)'));
  assert(other && other[3].includes('WRONG-LOT CORRECTION: linked to lot') && other[4]==='OTHER-SUP-LOT' && other[6]==='Not determinable');
  assert(report.text(r).includes('WRONG-LOT CORRECTIONS: 1') && report.html(r).includes('Wrong-lot corrections: 1'));
  // The other lot's supplier receipt is traced too.
  assert(r.sections.find(s=>s.title==='Supplier receipts').rows.some(row=>row[0].includes('(lot ID 777001)')));
  // Without a correction nothing is added.
  assert(!report.build(fixture,'backward').sections.some(s=>s.title.startsWith('Wrong-lot corrections')));
});
// Owner staging test, second round (2026-12-09), gap 2: the trace report lists holds, open and released.
test('holds on traced lots are listed with status, who released, when and the note',()=>{
  const held=structuredClone(fixture);
  held.lot_holds=[{hold_id:1,lot_id:616,lot_code:'B-HELD',product_name:'Sunshine <b>Granola</b>',reason_code:'KOSHER_OATS_NOT_YASHAN',carried:false,held_at:'2026-12-08T18:40:00Z',held_by:'Arturo',released_at:null,released_by:null,release_note:null},
    {hold_id:2,lot_id:700,lot_code:'P-FREED',product_name:'Setton 25 lb',reason_code:'KOSHER_OATS_NOT_YASHAN',carried:true,held_at:'2026-12-08T19:00:00Z',held_by:'Arturo',released_at:'2026-12-09T15:05:00Z',released_by:'Michael',release_note:'Setton confirmed in writing'}];
  const data=report.build(held,'backward'),section=data.sections.find(s=>s.title.startsWith('Lots on hold'));
  assert.equal(data.sections[0],section,'holds come first');assert.equal(section.title,'Lots on hold: 1 now, 1 released');assert.equal(data.holdsOpen,1);
  assert.deepEqual(section.rows.map(r=>r[1]),['ON HOLD','Released']);
  assert.equal(section.rows[0][2],'Made with oats that are not Yoshon');assert.match(section.rows[1][2],/carried from the batch/);
  assert.deepEqual(section.rows[1].slice(5),['Dec 9, 2026, 10:05 AM ET','Michael','Setton confirmed in writing']);
  assert.deepEqual(section.rows[0].slice(5),['Not released','','']);
  const html=report.html(data),text=report.text(data);
  for(const value of ['ON HOLD: 1 traced lot cannot ship until released','Setton confirmed in writing','P-FREED'])assert(html.includes(value)&&text.includes(value),value);
  assert(html.includes('Sunshine &lt;b&gt;Granola')&&!html.includes('<b>Granola'),'hold text stays text');
  const freed=structuredClone(held);freed.lot_holds=[held.lot_holds[1]];const after=report.build(freed,'backward');
  assert.equal(after.holdsOpen,0);assert(!report.html(after).includes('data-on-hold')&&!/^ON HOLD: /m.test(report.text(after)));assert(report.text(after).toLowerCase().includes('lots on hold: 0 now, 1 released'));assert(/^ON HOLD: 1 traced lot cannot ship until released\.$/m.test(text));
});
// Migration 113: how the release button was pressed, only where FL says so.
test('a released hold says how the button was pressed',()=>{
  const held=structuredClone(fixture),base={lot_id:616,lot_code:'B-HELD',product_name:'Sunshine',reason_code:'KOSHER_OATS_NOT_YASHAN',carried:false,held_at:'2026-12-08T18:40:00Z',held_by:'Arturo',released_at:'2026-12-16T15:05:00Z',released_by:'Michael',release_note:'ok now'};
  held.lot_holds=[{...base,hold_id:1,press:{recorded:true,label:"Pressed by assistant on Michael's instruction",go_ahead_words:'Yes <b>release</b>',words_are_summary:false,pressed_at:'2026-12-16T15:05:00Z'}},
    {...base,hold_id:2,press:{recorded:false,label:'Not recorded (before December 2026 change)'}},{...base,hold_id:3,reason_code:'OWNER_REHOLD',hold_press:{recorded:true,label:'Pressed by Michael',pressed_at:'2026-12-15T15:05:00Z'},press:{recorded:false,label:'Not recorded (before December 2026 change)'}}];
  const data=report.build(held,'backward'),section=data.sections.find(s=>s.title.startsWith('Lots on hold'));
  assert.equal(section.headers.at(-1),'How the button was pressed');
  assert.deepEqual(section.rows.map(r=>r.at(-1)),["Pressed by assistant on Michael's instruction (Dec 16, 2026, 10:05 AM ET). His words: “Yes <b>release</b>”",'Not recorded (before December 2026 change)','Put back on hold: Pressed by Michael (Dec 15, 2026, 10:05 AM ET). Released: Not recorded (before December 2026 change)']);
  assert(!report.html(data).includes('<b>release'),'the words stay text');
});
test('a trace with no holds reads exactly as before',()=>{
  const data=report.build(fixture,'backward');
  assert.equal(data.sections.some(s=>s.title.startsWith('Lots on hold')),false);
  assert(!report.html(data).includes('ON HOLD')&&!report.text(data).includes('ON HOLD'));
});

// Migration 112 (Codex 293-a note 5): a batch the owner put back on hold reads in plain words, with his note.
test('a re-hold reads as put back on hold by the owner, with the note typed',()=>{
  const held=structuredClone(fixture);
  held.lot_holds=[{hold_id:9,lot_id:616,lot_code:'B-HELD',product_name:'Sunshine Granola',reason_code:'OWNER_REHOLD',hold_note:'Customer reported <i>possible</i> contamination',carried:false,held_at:'2026-12-15T18:40:00Z',held_by:'Michael',released_at:null,released_by:null,release_note:null},
    {hold_id:10,lot_id:700,lot_code:'P-HELD',product_name:'Setton 25 lb',reason_code:'OWNER_REHOLD',hold_note:null,carried:true,held_at:'2026-12-15T18:40:00Z',held_by:'Michael',released_at:null,released_by:null,release_note:null}];
  const data=report.build(held,'backward'),section=data.sections.find(s=>s.title.startsWith('Lots on hold'));
  assert.equal(section.rows[0][2],'Put back on hold by the owner: Customer reported <i>possible</i> contamination');
  assert.equal(section.rows[1][2],'Put back on hold by the owner (carried from the batch it was made or packed from)');
  assert(!JSON.stringify(section.rows).includes('OWNER_REHOLD'),'never the raw code');
  const html=report.html(data);assert(html.includes('&lt;i&gt;possible')&&!html.includes('<i>possible'),'the note stays text');
});
