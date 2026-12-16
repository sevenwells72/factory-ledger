/* Receive screen (cards B21, B36, B38): more than one supplier lot on one delivery, the deliveries
   expected soon, and a search for a past delivery by its paperwork number. FL decides; this only
   collects and shows. */
(function(root){
  'use strict';
  const SOON_DAYS=7,MAX_CODES=20,MIN_SEARCH=3;
  // Pure: what the typed supplier lots add to the receive body. One number stays the lot's own;
  // several are listed one by one and the stock is pooled. A number brought back by "Receive again"
  // may belong to another supplier than the delivery: it keeps that supplier.
  function plan(values){
    const lots=[];
    for(const value of values){const code=String((value?.code??value)||'').trim(),supplier=value?.supplier_id||null;
      if(code&&!lots.some(l=>l.code.toLowerCase()===code.toLowerCase()&&l.supplier===supplier))lots.push({code,supplier});}
    if(!lots.length)return {};
    return lots.length===1&&!lots[0].supplier?{supplier_lot_code:lots[0].code}:{supplier_lot_entries:lots.map(l=>({supplier_lot_code:l.code,...(l.supplier?{supplier_id:l.supplier}:{})}))};
  }
  const addDays=(iso,days)=>new Date(Date.parse(iso+'T12:00:00Z')+days*86400000).toISOString().slice(0,10);
  // Late ones first, then the next seven days, then orders without a date. Later ones are only counted.
  function soon(rows,today){
    const last=addDays(today,SOON_DAYS),open=(rows||[]).filter(r=>r.status==='open'&&Number(r.remaining)>0);
    const dated=open.filter(r=>r.expected_date&&r.expected_date<=last).sort((a,b)=>a.expected_date.localeCompare(b.expected_date)||a.id-b.id);
    return {list:[...dated,...open.filter(r=>!r.expected_date)],later:open.filter(r=>r.expected_date&&r.expected_date>last).length};
  }
  function attach(ui){
    const day=iso=>new Intl.DateTimeFormat(ui.lang==='es'?'es-US':'en-US',{month:'short',day:'numeric',timeZone:'UTC'}).format(new Date(iso.slice(0,10)+'T12:00:00Z'));
    const lb=value=>ui.formatNumber(Number(value))+' lb';
    // "Add another supplier lot" under the supplier lot box.
    ui.supplierLotRows=function({fields,first,invalidate}){
      const box=ui.el('div',undefined,fields);box.className='wide supplier-lot-rows';box.dataset.supplierLots='';
      const rows=ui.el('div',undefined,box);rows.className='fields';
      const add=ui.el('button',ui.t('Add another supplier lot','Agregar otro lote del proveedor'),box);add.type='button';
      const note=ui.el('p',ui.t('FL lists every number on this one delivery. Type each number once.','FL guarda todos los números en esta entrega. Escribe cada número una vez.'),box);note.className='muted';note.hidden=true;
      const list=[];
      const sync=()=>{note.hidden=!list.length;add.hidden=list.length>=MAX_CODES-1;};
      function row(value=''){const label=ui.el('label',ui.t('Another supplier lot','Otro lote del proveedor'),rows),input=ui.el('input',undefined,label);input.name='more_supplier_lot';input.autocomplete='off';input.value=value?.code??value;
        const supplier=value?.supplier_id?{supplier_id:value.supplier_id}:null;if(supplier)ui.el('small',ui.t('From '+value.supplier_name,'De '+value.supplier_name),label);
        const drop=ui.el('button',ui.t('Remove','Quitar'),label);drop.type='button';const entry={input,label,supplier};
        drop.onclick=()=>{list.splice(list.indexOf(entry),1);label.remove();sync();invalidate();};list.push(entry);sync();return input;}
      add.onclick=()=>{row().focus?.();invalidate();};
      let on=true,before=null;
      const lots=()=>[first.value,...list.map(r=>r.supplier?{code:r.input.value,...r.supplier}:r.input.value)];
      const typed=()=>lots().map(v=>[String(v.code??v).trim().toLowerCase(),v.supplier_id||'']).filter(v=>v[0]).map(v=>v.join('#')).sort();
      return {set(codes){for(const code of codes||[])row(code);},
        show(value){on=value;box.hidden=!value;},
        count(){return on?list.filter(r=>r.input.value.trim()).length:0;},
        // "Receive again" brings the old CNS lot. With a corrected list of numbers the delivery needs a new one.
        carried(lot){before={lot,codes:typed()};},
        apply(body){if(!on)return;const planned=plan(lots());delete body.supplier_lot_code;Object.assign(body,planned);
          const now=typed();if(before?.lot&&body.lot_code===before.lot&&(before.codes.length>1||now.length>1)&&now.join('|')!==before.codes.join('|'))delete body.lot_code;}};
    };
    // The two read-only lists above the Receive form.
    ui.deliveries=function(host){
      const box=ui.el('section',undefined,host);box.className='panel';box.dataset.deliveries='';
      const coming=ui.el('details',undefined,box);coming.open=true;ui.el('summary',ui.t('Expected deliveries','Entregas esperadas'),coming);
      const comingStatus=ui.el('p',ui.t('Loading…','Cargando…'),coming);comingStatus.className='muted';comingStatus.setAttribute('role','status');const comingList=ui.el('ul',undefined,coming);
      (async()=>{try{const data=await ui.request('/expected-receipts?status=open',undefined,{read:true,background:true});const {list,later}=soon(data.expected_receipts,data.as_of);
          for(const r of list){const when=!r.expected_date?ui.t('no date given','sin fecha'):r.is_overdue?ui.t('was expected '+day(r.expected_date),'se esperaba el '+day(r.expected_date)):day(r.expected_date);
            ui.el('li',[when,r.product_name,lb(r.remaining),r.supplier_name,r.reference_number?'PO '+r.reference_number:''].filter(Boolean).join(' · '),comingList);}
          ui.setText(comingStatus,(list.length?'':ui.t('Nothing expected in the next 7 days. ','Nada esperado en los próximos 7 días. '))+(later?ui.t(later===1?'1 more is expected later.':later+' more are expected later.',later===1?'Se espera 1 más después.':'Se esperan '+later+' más después.'):''));
        }catch(_){ui.setText(comingStatus,ui.t('Could not load the expected deliveries.','No se pudieron cargar las entregas esperadas.'));}})();
      const find=ui.el('details',undefined,box);ui.el('summary',ui.t('Find a delivery by its paperwork number','Buscar una entrega por el número de sus papeles'),find);
      const label=ui.el('label',ui.t('BOL, delivery or PO number','Número de BOL, entrega o PO'),find),input=ui.el('input',undefined,label);input.type='search';input.autocomplete='off';input.dataset.findDelivery='';
      const go=ui.el('button',ui.t('Find','Buscar'),find);go.type='button';const status=ui.el('p','',find);status.setAttribute('role','status');const results=ui.el('ul',undefined,find);let asked=0;
      async function search(){const number=input.value.trim(),mine=++asked;results.replaceChildren();
        if(number.replace(/[^\p{L}\p{N}]/gu,'').length<MIN_SEARCH){ui.setText(status,ui.t('Type at least 3 letters or numbers.','Escribe al menos 3 letras o números.'));return;}
        ui.setText(status,ui.t('Searching…','Buscando…'));
        try{const data=await ui.request('/receive/by-paperwork?'+new URLSearchParams({number}),undefined,{read:true});if(mine!==asked)return;
          const found=data.deliveries||[];ui.setText(status,found.length?data.more?ui.t('The newest '+found.length+' are shown. Type more of the number.','Se muestran las '+found.length+' más recientes. Escribe más del número.'):'':ui.t('No delivery has that number.','Ninguna entrega tiene ese número.'));
          for(const d of found){const li=ui.el('li',undefined,results),lot=d.supplier_lots.length?ui.t(d.supplier_lots.length>1?'supplier lots ':'supplier lot ',d.supplier_lots.length>1?'lotes del proveedor ':'lote del proveedor ')+d.supplier_lots.join(', '):ui.t('no supplier lot recorded','sin lote del proveedor registrado');
            const title=ui.el(d.receipt_number?'a':'strong',[day(d.received_on),d.product_name,lb(d.quantity_lb)].join(' · '),li);if(d.receipt_number)title.href=root.FLReceipts.link(d.receipt_number);
            ui.el('small',' · '+[d.supplier_name,'BOL '+(d.bol_reference||'—'),d.po_number?'PO '+d.po_number:'',ui.t('CNS lot ','lote CNS ')+(d.lot_code||'—'),lot].filter(Boolean).join(' · '),li).className='muted';}
        }catch(error){if(mine===asked)ui.setText(status,ui.t('Could not search. Check the connection and try again.','No se pudo buscar. Revisa la conexión y vuelve a intentar.'));}}
      go.onclick=search;input.onkeydown=event=>{if(event.key==='Enter'){event.preventDefault();search();}};
      return box;
    };
  }
  const api={plan,soon};
  if(typeof module!=='undefined'&&module.exports)module.exports=api;
  if(root.FLLedger)attach(root.FLLedger);
  root.FLReceiveExtras=api;
})(typeof window==='undefined'?globalThis:window);
