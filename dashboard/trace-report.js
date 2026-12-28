/* One evidence model for screen, print/PDF and text; graph deduplication never
   determines which transactions an auditor sees. */
(function(root) {
  'use strict';
  const esc = x => String(x ?? '').replace(/[&<>"']/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
  const number = x => Number(x).toLocaleString('en-US', {maximumFractionDigits:4});
  const qty = (x, unit='lb') => x == null ? 'Not determinable' : `${number(x)} ${unit}`;
  const lot = n => `${n.lot_code || 'Unidentified lot'} · ${n.product_name || ''} (lot ID ${n.lot_id ?? 'missing'})`;
  const supplierLot = n => (n.lot_type === 'commingled' || (n.supplier_lot_entries || []).length > 1 || /pooled/i.test(n.entry_source_notes || '')) ? 'Pooled inventory — no single supplier lot' + (codes => codes.length ? ` (${codes.join(', ')})` : '')([...new Set([n.supplier_lot_code, ...(n.supplier_lot_entries || []).map(e => e.supplier_lot_code)].filter(Boolean))]) : n.supplier_lot_code || 'Not recorded';
  // Wrong-lot corrections (118): what is said next to a recorded line, shipment or lot.
  const other = n => n.other_lot?.lot_code || 'not known';
  const marks = x => (x.wrong_lot || []).map(n => x.corrected ? ` · CORRECTED (${n.receipt_number || '#' + n.transaction_id}): really used here, recorded as lot ${other(n)}`
    : n.link === 'corrected' ? ` · CORRECTED (${n.receipt_number || '#' + n.transaction_id}): ${number(n.quantity_lb)} lb really came from lot ${other(n)}`
    : n.link === 'possible' ? ` · POSSIBLE (${n.receipt_number || '#' + n.transaction_id}): may really be lot ${other(n)}`
    : ` · OTHER LOT NOT KNOWN (${n.receipt_number || '#' + n.transaction_id}): ${number(n.quantity_lb)} lb`).join('');
  // The corrected pounds are part of what was recorded on the other lot: never a second amount.
  const partOf = x => x.corrected ? ` (part of the amount recorded on lot ${[...new Set((x.wrong_lot || []).map(other))].join(' and ')}, do not add)` : '';
  // One node per consumed lot: pounds, entries and wrong-lot notes of every make or pack that used it.
  const inputsByLot = origin => {
    const lots = new Map();
    for (const t of origin.transactions || []) for (const input of t.inputs || []) {
      const entry = lots.get(input.lot_id) || { input, quantity: 0, txns: [], notes: new Map(), others: new Map() };
      entry.quantity += input.quantity; entry.txns.push(t.transaction_id);
      for (const n of input.wrong_lot || []) entry.notes.set(n.transaction_id, n);
      for (const o of input.other_lots || []) {
        const seen = entry.others.get(o.lot_id);
        if (!seen) entry.others.set(o.lot_id, { ...o });
        else if (o.link === 'corrected') Object.assign(seen, { link: 'corrected', corrected_lb: (seen.corrected_lb || 0) + o.corrected_lb });
      }
      lots.set(input.lot_id, entry);
    }
    return [...lots.values()].map(e => ({ ...e, notes: [...e.notes.values()], others: [...e.others.values()] }));
  };
  const named = n => (n.possible ? 'POSSIBLE · ' : '') + lot(n);
  const date = x => root.FLDesign ? root.FLDesign.date(x) : (x || 'Not recorded');
  function link(n, direction='backward') {
    return 'traceability.html?' + new URLSearchParams({lot:n.lot_code, product_id:n.product_id, direction});
  }
  function build(data, direction) {
    const forward = data.forward_trace;
    const start = forward.lots.find(n => n.lot_id === forward.start_lot_id);
    const report = {title:`Lot trace — ${start.lot_code}`, product:start.product_name,
      productId:start.product_id, direction, sections:[], gaps:[],
      generated:new Date().toLocaleString('en-US', {timeZone:'America/New_York'}) + ' ET'};
    const inputs=[], receipts=[], checks=[], notes=new Map(), sources=new Map(), receiptKeys=new Set(), gapKeys=new Set();
    function gap(n, reason, txn) {
      const key = `${n.lot_id}:${reason}:${txn || ''}`;
      if (gapKeys.has(key)) return;
      gapKeys.add(key); report.gaps.push([lot(n), txn ? `Txn #${txn}` : 'No transaction', reason]);
    }
    function receipt(n, r) {
      const key = `${n.lot_id}:${r.transaction_id}`;
      if (receiptKeys.has(key)) return;
      receiptKeys.add(key);
      const name = r.kind === 'received' ? r.supplier_name : r.kind === 'found_inventory' ? 'Found inventory — no supplier receipt' : 'Supplier not named';
      receipts.push([lot(n), r.transaction_id ? `Txn #${r.transaction_id}` : 'No receipt',
        date(r.received_date), name, supplierLot(n),
        r.bol_reference || 'Not recorded', r.receipt_number || 'Not recorded', qty(r.quantity_lb, n.unit)]);
      if (r.kind !== 'received') gap(n, name, r.transaction_id);
    }
    function recordSources(n) {
      for (const [i,e] of (n.supplier_lot_entries || []).entries())
        sources.set(`${n.lot_id}:${i}`,[lot(n),e.supplier_name || 'Not recorded',e.supplier_lot_code || 'Not recorded',qty(e.quantity_lb,n.unit),e.notes || '']);
    }
    function walk(n, origin, scope, path) {
      recordSources(n);
      if (n.entry_source_notes) notes.set(n.lot_id,[lot(n),n.entry_source_notes]);
      if (!origin) { gap(n, 'No posted origin'); return; }
      if (origin.truncated) { gap(n, `Trace stops: ${origin.truncated}`); return; }
      if (origin.kind !== 'made') {
        const all = origin.receipts || (origin.transaction_id ? [origin] : []);
        all.forEach(r => receipt(n,r));
        if (!all.length) gap(n, origin.kind === 'found_inventory' ? 'Found inventory — no supplier receipt' : 'No posted origin');
        return;
      }
      const extra = origin.also_received || [];
      extra.forEach(r => receipt(n,r));
      const total = Number(origin.output_lb || 0) + extra.reduce((s,r) => s + Number(r.quantity_lb || 0),0);
      const fraction = total > 0 && scope != null ? scope / total : null;
      for (const t of origin.transactions || []) {
        const outputFraction = t.output_lb > 0 ? (t.lot_output_lb ?? t.output_lb) / t.output_lb : null;
        if (t.inputs_mismatch) checks.push([lot(n), `Txn #${t.transaction_id}`, qty(t.inputs_total_lb), qty(t.output_lb), 'Recorded ingredients outside 80–120% of output']);
        if (!(t.inputs || []).length) gap(n, 'No ingredient lines recorded', t.transaction_id);
        for (const i of t.inputs || []) {
          const share = fraction == null || outputFraction == null ? null : i.quantity * fraction * outputFraction;
          inputs.push([path, `${t.type} #${t.transaction_id}${marks(i)}`, date(t.produced_date), lot(i),
            supplierLot(i), qty(i.quantity,i.unit), qty(share,i.unit)]);
          walk(i, i.origin, share, `${path} ← ${i.lot_code || 'Unidentified lot'}`);
          for (const o of i.other_lots || []) {
            const word = o.link === 'corrected' ? 'CORRECTED' : 'POSSIBLE';
            inputs.push([path, `${t.type} #${t.transaction_id} · ${word}: ${o.link === 'corrected' ? 'really used' : 'may have been used'} instead of lot ${i.lot_code}`,
              date(t.produced_date), lot(o), supplierLot(o), o.link === 'corrected' ? qty(o.corrected_lb, i.unit) : 'Not determinable', 'Not determinable']);
            walk(o, o.origin, null, `${path} ← ${word} ${o.lot_code}`);
          }
        }
      }
    }
    if (direction === 'backward') {
      const origin = data.input_tree || data.origin;
      const total = Number(origin?.output_lb || 0) + (origin?.also_received || []).reduce((s,r)=>s+Number(r.quantity_lb || 0),0);
      walk(start, origin, total, start.lot_code);
      for (const p of data.possible_lots || []) walk(p, p.origin, null, `POSSIBLE ${p.lot_code}`);
      report.sections.push({title:'Backward — recorded inputs and estimated share',
        note:'Recorded use is the whole make/pack amount. Estimated share assumes proportional mixing across all recorded production and receipts into each lot; it is not physically verified. Multiple makes, later receipts, losses and missing records can prevent exact attribution. Every possible supplier origin remains in the trace.',
        headers:['Output path','Transaction','Date (ET)','Input lot / product','Supplier lot','Recorded use','Estimated share for selected lot'], rows:inputs});
    } else {
      start.receipts.forEach(r => receipt(start,r));
      if (!start.receipts.length && start.product_type==='ingredient') gap(start, start.entry_source==='found_inventory' ? 'Found inventory — no supplier receipt' : 'No posted supplier receipt');
    }
    // 105: every hold on a traced lot, open or released, before anything else an auditor reads.
    const holds=data.lot_holds||[],when=x=>x?new Date(x).toLocaleString('en-US',{timeZone:'America/New_York',year:'numeric',month:'short',day:'numeric',hour:'numeric',minute:'2-digit'})+' ET':'';
    // 113: Michael himself, or an assistant with his words. Holds he placed himself do not ask.
    const anyPress=holds.some(h=>h.press||h.hold_press),pressed=p=>!p?'':!p.recorded?p.label:p.label+' ('+when(p.pressed_at)+')'+(p.go_ahead_words?(p.words_are_summary?'. ':'. His words: “')+p.go_ahead_words+(p.words_are_summary?'':'”'):'');
    report.holdsOpen=holds.filter(h=>!h.released_at).length;
    if(holds.length) report.sections.unshift({title:`Lots on hold: ${report.holdsOpen} now, ${holds.length-report.holdsOpen} released`,
      note:'A lot on hold cannot ship until the owner releases it. Released holds stay listed with who released them, when, and the note typed at release.',
      headers:['Lot / product','Status','Reason','Held (ET)','Held by','Released (ET)','Released by','Release note',...(anyPress?['How the button was pressed']:[])],
      rows:holds.map(h=>[`${h.lot_code} · ${h.product_name||''} (lot ID ${h.lot_id})`,h.released_at?'Released':'ON HOLD',
        (h.reason_code==='KOSHER_OATS_NOT_YASHAN'?'Made with oats that are not Yoshon':h.reason_code==='OWNER_REHOLD'?'Put back on hold by the owner'+(h.hold_note?': '+h.hold_note:''):h.why?h.why+' / '+h.why_es:h.reason_code)+(h.carried?' (carried from the batch it was made or packed from)':''),
        when(h.held_at),h.held_by||'Not recorded',h.released_at?when(h.released_at):'Not released',h.released_by||(h.released_at?'Not recorded':''),h.release_note||'',...(anyPress?[[h.hold_press&&'Put back on hold: '+pressed(h.hold_press),h.press&&(h.hold_press?'Released: ':'')+pressed(h.press)].filter(Boolean).join('. ')]:[])])});
    const fixes = data.wrong_lot_corrections || [];
    report.wrongLots = fixes.length;
    if (fixes.length) report.sections.unshift({title:`Wrong-lot corrections: ${fixes.length}`,
      note:'Pounds that were recorded on one lot and really came from another. Corrected: the batch or shipment is known. Possible: it is not known, so everything linked to either lot is included. What was recorded stays listed below.',
      headers:['Receipt','Date (ET)','Product','Pounds','Recorded lot','Really used lot','What it means','En español'],
      rows:fixes.map(c=>[c.receipt_number || `Txn #${c.transaction_id}`, date(c.corrected_date), c.product_name, qty(c.quantity_lb),
        c.recorded_lot?.lot_code || 'Not known', c.used_lot?.lot_code || 'Not known', c.label, c.label_es])});
    report.sections.push({title:'Supplier receipts', note:'Names and supplier lots are shown as recorded. Different spellings are not merged.',
      headers:['Lot / product','Transaction','Received (ET)','Supplier / origin','Supplier lot','BOL','Receipt','Received quantity'], rows:receipts});
    for (const n of forward.lots) {
      recordSources(n);
      if(n.entry_source_notes) notes.set(n.lot_id,[lot(n),n.entry_source_notes]);
    }
    if(data.staged_coconut?.length) report.sections.push({
      title:'Coconut bag labels by batch',
      note:'First staged, first used is an assumption. Recall every label present. Any excess remains unidentified. The receipt may contain other supplier lots.',
      headers:['Make','Ingredient lot','Placement','Assumed label','All possible labels','Pounds used'],
      rows:data.staged_coconut.map(r=>['#'+r.transaction_id,r.lot_code,r.placement?'#'+r.placement:'Unknown',r.bag_label||'Not recorded',(r.possible_labels||[]).join(', '),r.quantity_lb==null?'Unknown':qty(r.quantity_lb)])});
    if(sources.size) report.sections.push({title:'Recorded supplier-lot entries',note:'Lot-level source metadata as recorded, not an allocation to individual receipts or physical verification. Pooled inventory is not one supplier lot.',headers:['Lot / product','Supplier','Supplier lot','Recorded quantity','Recorded note'],rows:[...sources.values()]});
    if(notes.size) report.sections.push({title:'Recorded lot notes and assumptions',note:'Historical notes are recorded claims, not new physical verification.',headers:['Lot / product','Recorded note'],rows:[...notes.values()]});
    if (forward.wider_recall?.length) report.sections.unshift({
      title:'Wider recall required · source not known',
      note:'The unresolved pounds are still short. The possible lots are alternatives. No pounds have been assigned to them. Include all cases and shipments of the finished lot.',
      headers:['Exception','Unresolved','Possible source lots','Finished lot','Pack entries','All cases','All packed pounds'],
      rows:forward.wider_recall.map(s=>['#'+s.exception_id,qty(s.unresolved_lb),s.possible_source_lots.map(l=>l.lot_code).join(', '),
        s.finished_lot,s.pack_ids.map(id=>'#'+id).join(', '),s.cases==null?'Unknown':number(s.cases),qty(s.packed_lb)])});
    const byId = new Map(forward.lots.map(n=>[n.lot_id,n]));
    const shownConsumption=new Set();
    report.sections.push({title:'Forward — every consuming make and pack', note:forward.quantity_basis + ' Each input amount is shown once per consuming transaction; other output rows explicitly refer to that same consumption.',
      headers:['Consumed lot / product','Transaction','Date (ET)','Recorded quantity used','Output lot / product','Output quantity'],
      rows:forward.consumption.map(e=>{
        const key=`${e.source_lot_id}:${e.transaction_id}${e.corrected ? ':' + e.wrong_lot?.[0]?.transaction_id : ''}`, repeated=shownConsumption.has(key);shownConsumption.add(key);
        return [named(byId.get(e.source_lot_id)), `${e.type} #${e.transaction_id}${marks(e)}`,date(e.produced_date),repeated ? 'Same consumption as above, do not add' : qty(e.quantity_used,e.unit) + partOf(e),
        e.lot_id == null ? 'No identified output lot' : named(byId.get(e.lot_id)), qty(e.output_quantity,byId.get(e.lot_id)?.unit)];})});
    const shipped=[];
    for (const n of forward.lots) for (const sh of n.shipments) {
      shipped.push([named(n),`Txn #${sh.transaction_id}${marks(sh)}`, date(sh.shipped_date), sh.customer_name || 'Customer not named',
        sh.sales_orders.map(o=>o.order_number).join(', ') || sh.order_reference || 'Not recorded',
        sh.shipment_ids.join(', ') || 'Not recorded',sh.bol_reference || 'Not recorded',qty(sh.quantity_lb,n.unit) + partOf(sh)]);
      if (!sh.customer_name) gap(n,'Shipment customer not named',sh.transaction_id);
    }
    for (const g of forward.gaps) gap(byId.get(g.lot_id),g.reason,g.transaction_id);
    report.sections.push({title:'Forward — shipments and customers',note:'Quantities are recorded shipments from potentially exposed lots, not the weight of the starting ingredient. References do not multiply shipped quantity.',
      headers:['Lot / product','Transaction','Shipped (ET)','Customer','Sales order / reference','Shipment ID','Shipping paper','Shipped quantity'],rows:shipped});
    report.sections.push({title:'Remaining stock — every traced lot',note:'Current posted-ledger balance, including zero and negative balances.',
      headers:['Lot / product','Remaining quantity','Remaining cases'],rows:forward.lots.map(n=>[named(n),qty(n.on_hand,n.unit),n.case_size_lb ? number(n.on_hand/n.case_size_lb) : 'Not applicable'])});
    if (checks.length) report.sections.push({title:'Input checks',note:'Display only; nothing was changed.',headers:['Lot / product','Transaction','Recorded inputs','Output','Check'],rows:checks});
    report.sections.push({title:`Trace gaps: ${report.gaps.length}`,headers:['Lot / product','Transaction','Gap'],rows:report.gaps});
    return report;
  }
  function html(r) {
    return `<h3>${esc(r.title)}</h3><p>${esc(r.product)} · ${esc(r.generated)}</p>${r.holdsOpen ? `<p data-on-hold><strong>ON HOLD: ${r.holdsOpen} traced lot${r.holdsOpen === 1 ? '' : 's'} cannot ship until released. See "Lots on hold" below.</strong></p>` : ''}${r.wrongLots ? `<p data-wrong-lot><strong>Wrong-lot corrections: ${r.wrongLots}. Both lots are included; look for CORRECTED and POSSIBLE below.</strong></p>` : ''}<p><strong>Trace gaps: ${r.gaps.length}</strong> · ${r.direction === 'backward' ? 'Backward to suppliers and forward to customers' : 'Forward to batches, packed lots and customers'}</p>` +
      r.sections.map(s=>`<section class="audit-section"><h4>${esc(s.title)}</h4>${s.note ? `<p>${esc(s.note)}</p>` : ''}${s.rows.length ?
        `<div class="audit-table-scroll" tabindex="0" role="region" aria-label="${esc(s.title)}"><table class="detail-table"><thead><tr>${s.headers.map(h=>`<th scope="col">${esc(h)}</th>`).join('')}</tr></thead><tbody>${s.rows.map(row=>`<tr>${row.map((v,i)=>`<td data-label="${esc(s.headers[i])}">${esc(v)}</td>`).join('')}</tr>`).join('')}</tbody></table></div>` : '<p>No records in this section.</p>'}</section>`).join('');
  }
  function text(r) {
    return `LOT TRACEABILITY AUDIT REPORT\n${r.title}\n${r.product}\nGenerated: ${r.generated}\n${r.holdsOpen ? `ON HOLD: ${r.holdsOpen} traced lot${r.holdsOpen === 1 ? '' : 's'} cannot ship until released.\n` : ''}${r.wrongLots ? `WRONG-LOT CORRECTIONS: ${r.wrongLots}. Both lots are included; look for CORRECTED and POSSIBLE.\n` : ''}Trace gaps: ${r.gaps.length}\n` +
      r.sections.map(s=>`\n${s.title.toUpperCase()}\n${s.note || ''}\n${s.rows.length ? s.rows.map(row=>row.map((v,i)=>`${s.headers[i]}: ${v}`).join('\n')).join('\n\n') : 'No records in this section.'}\n`).join('');
  }
  const api={build,html,text,link,esc,qty,supplierLot,marks,inputsByLot};
  if(typeof module!=='undefined')module.exports=api;
  root.FLTraceReport=api;
})(typeof window==='undefined'?globalThis:window);
