/* Michael's weekly view (card A49): one read-only list for one week, newest first. FL decides who may
   see it, which lines it holds and which are highlighted; this page only shows them. */
(() => {
  const ui=FLLedger;ui.bind();
  const content=document.getElementById('content');
  const KINDS={adjust:['Correction','Corrección'],found:['Found stock','Inventario encontrado'],make:['Make','Producción'],pack:['Pack','Empaque'],
    void:['Voided','Anulado'],restore:['Void undone','Anulación deshecha'],amend:['Changed','Cambiado'],
    review_opened:['Review item opened','Asunto de revisión abierto'],review_closed:['Review item closed','Asunto de revisión cerrado'],review_waived:['Review item waived','Asunto de revisión dispensado'],
    unfinished:['Batch not finished','Lote sin terminar'],close_order:['Order closed','Pedido cerrado'],cancel_order:['Order cancelled','Pedido cancelado'],
    reopen_order:['Order reopened','Pedido reabierto'],order_changed:['Order changed','Pedido cambiado'],order_quantity_corrected:['Quantity corrected after shipping','Cantidad corregida después del envío'],
    shift_confirmed:['Shift confirmed','Turno confirmado'],shift_missing:['Shift: something is missing','Turno: falta algo']};
  const REASONS={shipped_recorded:['Shipped, shipment recorded','Enviado, envío registrado'],shipped_not_recorded:['Shipped, but no shipment recorded','Enviado, pero sin envío registrado'],short_closed:['Closed short','Cerrado incompleto'],
    duplicate:['Duplicate','Duplicado'],customer_cancelled:['Cancelled by the customer','Cancelado por el cliente'],cns_declined:['Declined by CNS','Rechazado por CNS'],superseded:['Replaced by another order','Reemplazado por otro pedido'],other:['Other','Otro']};
  const DAY=/^\d{4}-\d{2}-\d{2}$/;
  let data=null,refused=null,loading=false,revision=0;
  let week=(value=>DAY.test(value||'')?value:null)(new URLSearchParams(location.search).get('week'));
  const locale=lang=>lang==='es'?'es-US':'en-US';
  const both=make=>ui.t(make('en'),make('es'));
  const stamp=(value,options)=>both(lang=>new Date(value).toLocaleString(locale(lang),{timeZone:'America/New_York',...options}));
  const moment=value=>stamp(value,{weekday:'short',month:'short',day:'numeric',hour:'numeric',minute:'2-digit'});
  // A plain calendar day ("2026-12-07"): noon UTC is that day everywhere, so no time zone can move it.
  const day=(value,lang)=>new Date(value+'T12:00:00Z').toLocaleDateString(locale(lang),{timeZone:'UTC',month:'short',day:'numeric',year:'numeric'});
  const line=(parent,value,className)=>{const p=ui.el('p',value,parent);if(className)p.className=className;return p;};
  function button(parent,label,target,id){const b=ui.el('button',label,parent);b.type='button';b.id=id;b.disabled=!target;b.onclick=()=>go(target);return b;}
  function reasonText(row){
    const known=REASONS[row.reason_code],label=row.reason_en?[row.reason_en,row.reason_es]:known||(row.reason_code?['en','es'].map(lang=>ui.codeText(row.reason_code,lang)):null);
    if(!label&&!row.note)return null;
    const join=i=>[label?.[i],row.note].filter(Boolean).join(': ');
    const how=row.kind==='review_closed'||row.kind==='review_waived';     // the way it was closed, then the typed note
    return ui.t((how?'How: ':'Reason: ')+join(0),(how?'Cómo: ':'Motivo: ')+join(1));
  }
  function card(row){
    const box=ui.el('article',undefined,content);box.className='week-row'+(row.highlighted?' highlighted':'');box.dataset.key=row.key;
    const head=line(box,undefined,'week-when');ui.el('time',moment(row.at),head).dateTime=row.at;
    ui.el('strong',ui.t(row.who_en,row.who_es),head);
    const kind=KINDS[row.kind]||[row.kind,row.kind],item=row.exception_kind;
    ui.el('h2',both(lang=>{const i=lang==='es'?1:0;return kind[i]+(item?' — '+ui.exceptionLabel(item,lang):'')+(row.voided?(i?' (anulado después)':' (voided later)'):'');}),box);
    if(row.what_en)line(box,ui.t(row.what_en,row.what_es),'week-what');
    for(const detail of row.details)line(box,ui.t(detail.en,detail.es),'week-detail');
    if(row.happened_at){const when=moment(row.happened_at);line(box,ui.t('Happened '+when.en,'Ocurrió '+when.es),'week-detail');}
    const reason=reasonText(row);if(reason)line(box,reason,'week-reason');
    if(row.highlighted)line(box,ui.t('Highlighted: '+row.why.map(w=>w.en).join('; '),'Resaltado: '+row.why.map(w=>w.es).join('; ')),'week-why');
    if(row.receipt_number){const a=ui.el('a',ui.t('Receipt '+row.receipt_number,'Recibo '+row.receipt_number),box);a.href='receipt.html?number='+encodeURIComponent(row.receipt_number);}
  }
  function render(){
    content.replaceChildren();
    if(refused){line(content,refused,'bad');return;}
    if(!data){if(loading)line(content,ui.t('Loading…','Cargando…'),'muted');return;}
    const w=data.week,bar=ui.el('div',undefined,content);bar.className='week-bar';
    button(bar,ui.t('← Week before','← Semana anterior'),w.previous,'week-previous');
    ui.el('strong',both(lang=>day(w.start,lang)+' – '+day(w.end,lang)),bar).id='week-label';
    button(bar,ui.t('Week after →','Semana siguiente →'),w.next,'week-next');
    line(content,w.current?ui.t('This week so far. Monday to Sunday, New York time.','Esta semana hasta ahora. De lunes a domingo, hora de Nueva York.'):ui.t('Monday to Sunday, New York time.','De lunes a domingo, hora de Nueva York.'),'muted');
    line(content,ui.t(data.count+(data.count===1?' line, ':' lines, ')+data.highlighted+' highlighted. Newest first.',data.count+(data.count===1?' línea, ':' líneas, ')+data.highlighted+(data.highlighted===1?' resaltada':' resaltadas')+'. Lo más nuevo primero.')).id='week-count';
    const waiting=line(content,ui.t('Review items open right now: '+data.open_now.open+', past their date: '+data.open_now.overdue+'. ','Asuntos de revisión abiertos en este momento: '+data.open_now.open+', vencidos: '+data.open_now.overdue+'. '),'week-open');
    ui.el('a',ui.t('Open Exceptions','Abrir Excepciones'),waiting).href='exceptions.html';
    if(!data.rows.length)line(content,ui.t('Nothing to show for this week.','Nada que mostrar esta semana.'));
    data.rows.forEach(card);
  }
  async function load(){
    const mine=++revision;data=null;refused=null;loading=true;document.getElementById('notice').hidden=true;render();
    try{const answer=await ui.request('/reports/weekly'+(week?'?week='+week:''));if(mine!==revision)return;data=answer;}
    catch(error){if(mine!==revision)return;
      const detail=error.result?.detail;
      // FL's own words for "only Michael"; anything else says the page could not be loaded.
      refused=detail?.error_code==='OWNER_ONLY'?ui.t(detail.message,detail.message_es):both(lang=>(lang==='es'?'No se pudo cargar la semana: ':'Could not load the week: ')+(error.result?ui.errorText(error.result,lang):error.transport&&ui.transportText(error.cause,lang)||error.message||error));}
    if(mine===revision){loading=false;render();}
  }
  function go(target){if(!target)return;week=target;history.replaceState(null,'','?week='+encodeURIComponent(target));load();}
  // Another name (or none) was chosen: the list on the screen goes away at once. ledger-ui.js turns a
  // name change into these two events, one after the other.
  function clear(){revision++;data=null;refused=null;loading=false;render();}
  window.addEventListener('ledger-language',render);
  window.addEventListener('ledger-signout',clear);window.addEventListener('ledger-auth',load);
  ui.ready.then(on=>{if(on&&ui.session.token)load();}).catch(()=>{});
})();
