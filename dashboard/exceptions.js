(() => {
  const ui=FLLedger,G=FLExceptionsGuide;ui.bind();let rows=[],closedUnverified=[],released=[],ownerPressed=[],releasedCut=false,canRehold=false,selected,helpOpen=false;
  const content=document.getElementById('content'),resolution=document.getElementById('resolution');
  // Render only the actor-specific allowed_actions returned by FL.
  const labels={counted:['Counted adjustment','Ajuste contado'],missing_movement:['Link missing movement receipt','Vincular recibo de movimiento faltante'],voided:['Posting was voided','Registro anulado'],unverified:['Resolve without count','Resolver sin conteo'],identified:['Identify supplier lot','Identificar lote de proveedor'],written_off:['Owner write-off','Baja por propietario'],approved:['Owner approve','Aprobar como propietario'],declined:['Owner reject','Rechazar como propietario'],photo_attached:['Attach BOL photo','Adjuntar foto BOL'],waived:['Owner waive','Eximir como propietario'],acknowledged:['Acknowledge','Reconocer'],released:['Release hold','Liberar retención'],resolved:['Resolve','Resolver']};
  const both=(fn,...args)=>ui.t(fn(...args,'en'),fn(...args,'es'));
  // Hover shows the title; on touch screens a "?" next to the control shows the same text.
  function tipped(host,tag,label,name){const wrap=ui.el('span',undefined,host);wrap.className='tip-wrap';const control=ui.el(tag,label,wrap);if(tag==='button')control.type='button';
    const text=both(G.tip,name);control.title=String(text);const toggle=ui.el('button','?',wrap);toggle.type='button';toggle.className='tip-toggle';toggle.setAttribute('aria-label',String(ui.t('What does this do?','¿Qué hace esto?')));toggle.setAttribute('aria-expanded','false');
    const hint=ui.el('span',text,wrap);hint.className='tip-text';hint.hidden=true;toggle.onclick=()=>{hint.hidden=!hint.hidden;toggle.setAttribute('aria-expanded',String(!hint.hidden));};return control;}
  function unverifiedBadge(host){const b=ui.el('span',ui.t('Unverified','Sin verificar'),host);b.className='badge-unverified';b.title=String(ui.t('Closed without a count. Stock was not checked.','Cerrada sin conteo. No se revisó el inventario.'));return b;}
  function renderHelp(host){const panel=ui.el('section',undefined,host);panel.className='panel guide-panel';panel.id='exceptions-help';ui.el('h2',ui.t('How this works','Cómo funciona'),panel);
    const en=G.help('en'),es=G.help('es');en.forEach((s,i)=>{ui.el('h3',ui.t(s.title,es[i].title),panel);s.lines.forEach((line,j)=>ui.el('p',ui.t(line,es[i].lines[j]),panel));});}
  function render(){content.replaceChildren();const bar=ui.el('div',undefined,content);bar.className='exceptions-toolbar';
    const refresh=tipped(bar,'button',ui.t('Refresh exceptions','Actualizar excepciones'),'refresh');refresh.onclick=load;
    const howto=tipped(bar,'button',ui.t('How this works','Cómo funciona'),'help');howto.setAttribute('aria-controls','exceptions-help');howto.setAttribute('aria-expanded',String(helpOpen));howto.onclick=()=>{helpOpen=!helpOpen;render();};
    if(helpOpen)renderHelp(content);
    if(!rows.length)ui.el('p',ui.t('No open exceptions.','No hay excepciones abiertas.'),content);
    // An overdue opening-stock item needs attention now; never hide it in the collapsed group.
    const ordered=ui.exceptionQueue(rows),recent=ordered.filter(item=>item.overdue||!ui.openingStock(item)),opening=ordered.filter(item=>!item.overdue&&ui.openingStock(item));
    function renderRows(items,host){for(const item of items){const row=ui.el('article',undefined,host);row.dataset.exceptionId=item.id;row.className='exception-row'+(item.overdue?' overdue':'');
      const desc=ui.el('div',undefined,row),number=item.receipt_number||item.ticket_receipt_number;
      ui.el('h3',ui.exceptionLabel(item.kind,ui.lang),desc);
      if(number){const a=ui.el('a',number,desc);a.href=FLReceipts.link(number);a.className='record-id';}
      ui.el('p',[item.product?.name,item.lot?.lot_code].filter(Boolean).join(' · '),desc);
      const note=ui.lang==='es'?item.detail?.message_es:item.detail?.message;if(note)ui.el('p',note,desc);heldBatches(desc,item);pressLine(desc,item.hold_press,true);
      const explanation=ui.el('p',both(G.explain,item),desc);explanation.className='neutral exception-explain';explanation.hidden=true;explanation.id='explain-'+item.id;
      ui.el('div',ui.t('Owner: ','Responsable: ')+(item.owner?.name||ui.t('Unassigned','Sin asignar')),row);
      ui.el('div',(item.overdue?ui.t('Overdue · ','Vencido · '):'')+(item.due_at?new Date(item.due_at).toLocaleString(ui.lang==='es'?'es-US':'en-US',{timeZone:'America/New_York'}):ui.t('No deadline','Sin fecha límite')),row);
      const actions=ui.el('div',undefined,row);actions.className='row-actions';
      const explain=tipped(actions,'button',ui.t('Explain','Explicar'),'explain');explain.dataset.explain=item.id;explain.setAttribute('aria-controls',explanation.id);explain.setAttribute('aria-expanded','false');
      explain.onclick=()=>{explanation.hidden=!explanation.hidden;explain.setAttribute('aria-expanded',String(!explanation.hidden));};
      if(ui.resolutionChoices(item).length){const button=tipped(actions,'button',ui.t('Resolve','Resolver'),'resolve');button.dataset.resolve=item.id;button.onclick=()=>open(item.id);}
      // Shortages and unidentified lots stay with Arturo or Michael (Michael, 2026-12-09); FL refuses anyone else.
      else if(Array.isArray(item.allowed_actions)&&['SHORTAGE','NEGATIVE_BALANCE','UNIDENTIFIED_LOT','WRONG_LOT_REVIEW'].includes(item.kind))ui.el('p',(item.detail?.review||[]).includes('OTHER_LOT_UNKNOWN')?ui.t('Stays here until it is fixed: void the correction and enter it again with both lots.','Queda aquí hasta que se corrija: anula la corrección y regístrala otra vez con los dos lotes.'):(item.detail?.review||[]).some(r=>['STATUS_DIFFERS','PACKED_LOT_HELD','HOLD_FAILED','HOLD_SAVED_LATER'].includes(r))?ui.t('Michael closes this one.','Michael cierra este.'):ui.t('Arturo or Michael closes this one.','Arturo o Michael cierra este.'),actions).className='muted inventory-people';
      const together=sameCorrection(item);if(canRehold&&together>1){const all=tipped(actions,'button',ui.t('Release all '+together+' from this correction','Liberar las '+together+' de esta corrección'),'release_all');all.dataset.releaseAll=item.id;all.onclick=()=>openReleaseAll(item.id);}
    }}
    if(recent.length){const section=ui.el('section',undefined,content);section.className='panel';ui.el('h2',ui.t('Needs follow-up','Necesita seguimiento')+' · '+recent.length,section);renderRows(recent,section);}
    if(opening.length){const group=ui.el('details',undefined,content);group.className='panel opening-stock';ui.el('summary',ui.t('Opening-stock items','Elementos del inventario inicial')+' · '+opening.length,group);renderRows(opening,group);}
    if(closedUnverified.length){const group=ui.el('details',undefined,content);group.className='panel closed-unverified';ui.el('summary',ui.t('Closed without a count','Cerradas sin conteo')+' · '+closedUnverified.length,group);
      ui.el('p',ui.t('These shortages were closed without a count. Stock was not checked. The owner reviews them.','Estos faltantes se cerraron sin conteo. No se revisó el inventario. El dueño los revisa.'),group).className='muted';
      for(const item of closedUnverified){const row=ui.el('article',undefined,group);row.className='exception-row';row.dataset.exceptionId=item.id;const desc=ui.el('div',undefined,row);
        const h=ui.el('h3',ui.exceptionLabel(item.kind,ui.lang)+' #'+item.id+' ',desc);unverifiedBadge(h);
        ui.el('p',[item.product?.name,item.lot?.lot_code].filter(Boolean).join(' · '),desc);if(item.resolution_note)ui.el('p',item.resolution_note,desc);
        const source=item.source_review||item.detail?.resolution;
        if(item.source_review)ui.el('p',[source.receipt_number,source.actor_name,source.note].join(' · '),desc);
        for(const x of source?.excluded_source_lots||[])ui.el('p',ui.t('Excluded ','Excluido ')+x.lot_code+' · '+x.reason,desc);
        if(source?.possible_source_lots?.length)ui.el('p',ui.t('Source not known. Unresolved weight in lb and possible lots','Origen desconocido. Peso sin aclarar en lb y lotes posibles')+' · '+source.unresolved_lb+' lb · '+source.possible_source_lots.map(l=>l.lot_code).join(', '),desc);
        ui.el('div',ui.t('Closed by: ','Cerrada por: ')+(item.resolved_by?.name||'—'),row);
        ui.el('div',item.resolved_at?new Date(item.resolved_at).toLocaleString(ui.lang==='es'?'es-US':'en-US',{timeZone:'America/New_York'}):'',row);
        const cell=ui.el('div',undefined,row);if(item.resolution_receipt_number){const a=ui.el('a',item.resolution_receipt_number,cell);a.href=FLReceipts.link(item.resolution_receipt_number);}
        if(item.can_review_sources){
          const review=ui.el('button',ui.t('Review possible batches','Revisar tandas posibles'),cell);
          review.dataset.reviewSources=item.id;review.onclick=()=>open(item.id);
        }
      }}
    renderReleased();renderOwnerPressed();
  }
  // Migration 112 (owner only): a released batch can be put back on hold with a note. The server
  // decides who may (Michael, his name button included); the page only hides the list from others.
  const HOLD_KINDS=['KOSHER_OATS_HOLD','LOT_REHOLD','WRONG_LOT_HOLD'];
  // Migration 119: a hold from a wrong-lot correction. Certain or only possible, what is still here, and every shipment.
  function heldBatch(host,b,open){const possible=b.certainty==='possible',box=ui.el('div',undefined,host);box.className='held-batch';box.dataset.holdCertainty=b.certainty;
    ui.el('strong',b.released?ui.t('RELEASED','LIBERADO'):b.held===false?ui.t('POSSIBLE, nothing left here to hold','POSIBLE, ya no queda nada aquí que retener'):possible?ui.t('ON HOLD: only POSSIBLE','RETENIDO: solo POSIBLE'):ui.t('ON HOLD: CERTAIN','RETENIDO: SEGURO'),box);
    ui.el('span',ui.t(' '+b.product_name+' lot '+b.lot_code+(b.made_on?', made '+b.made_on:''),' '+b.product_name+' lote '+b.lot_code+(b.made_on?', hecho el '+b.made_on:'')),box);
    const lb=n=>ui.formatNumber(Number(n))+' lb',here=(b.lots||[]).filter(x=>Number(x.on_hand_lb)>0.005),more=ui.el('details',undefined,box);more.open=open;
    ui.el('summary',ui.t('Still here: '+lb(b.on_hand_lb)+' · Shipped: '+lb(b.shipped_lb),'Aún aquí: '+lb(b.on_hand_lb)+' · Enviado: '+lb(b.shipped_lb)),more);
    if(here.length){const list=ui.el('ul',undefined,more);for(const x of here)ui.el('li',ui.t(x.product_name+' lot '+x.lot_code+': '+lb(x.on_hand_lb)+' on hold when this was recorded',x.product_name+' lote '+x.lot_code+': '+lb(x.on_hand_lb)+' retenidas al registrarse'),list);}
    if((b.shipments||[]).length){ui.el('p',ui.t('Already shipped. Nothing was changed and no customer was contacted:','Ya enviado. No se cambió nada y no se contactó a ningún cliente:'),more);const list=ui.el('ul',undefined,more);list.className='hold-again-shipments';
      for(const s of b.shipments)ui.el('li',ui.t([s.customer_name||'customer not named',s.order,s.shipped_on,'lot '+s.lot_code,lb(s.quantity_lb)].filter(Boolean).join(' · '),[s.customer_name||'cliente sin nombre',s.order,s.shipped_on,'lote '+s.lot_code,lb(s.quantity_lb)].filter(Boolean).join(' · ')),list);}
    else ui.el('p',ui.t('Nothing from this batch has shipped.','Nada de esta tanda se ha enviado.'),more);}
  function heldBatches(host,item,open=false){const d=item.detail||{};
    if(item.kind==='WRONG_LOT_HOLD')heldBatch(host,d,open);
    else if(item.kind==='WRONG_LOT_REVIEW'&&d.holds){const all=[...(d.holds.held||[]),...(d.holds.shipped_out||[])];if(!all.length)return;
      const box=ui.el('details',undefined,host);box.open=open;box.dataset.correctionHolds='';ui.el('summary',ui.t('Holds from this correction: '+(d.holds.held||[]).length,'Retenciones de esta corrección: '+(d.holds.held||[]).length),box);all.forEach(b=>heldBatch(box,b,open));}}
  function renderReleased(){if(!canRehold||!released.length)return;
    const group=ui.el('details',undefined,content);group.className='panel released-holds';ui.el('summary',ui.t('Released holds','Retenciones liberadas')+' · '+released.length,group);
    ui.el('p',ui.t('Batches the owner released to ship. Only the owner can put one back on hold.','Tandas que el dueño liberó para enviar. Solo el dueño puede volver a retener una.'),group).className='muted';
    if(releasedCut)ui.el('p',ui.t('Only the latest 1,000 released holds are shown.','Solo se muestran las últimas 1.000 retenciones liberadas.'),group).className='muted';
    for(const item of released){const row=ui.el('article',undefined,group);row.className='exception-row';row.dataset.exceptionId=item.id;const desc=ui.el('div',undefined,row);
      ui.el('h3',ui.exceptionLabel(item.kind,ui.lang)+' #'+item.id,desc);ui.el('p',[item.product?.name,item.lot?.lot_code].filter(Boolean).join(' · '),desc);
      if(item.resolution_note)ui.el('p',ui.t('Released: ','Liberada: ')+item.resolution_note,desc);pressLine(desc,item.hold_press,true);pressLine(desc,item.owner_press);
      const actions=ui.el('div',undefined,row);actions.className='row-actions';const button=ui.el('button',ui.t('Put back on hold','Volver a retener'),actions);button.type='button';button.dataset.holdAgain=item.id;button.onclick=()=>openHoldAgain(item.id);}}
  // 113: how Michael's approvals and releases were pressed. Read only, for everyone who sees exceptions.
  function pressLine(host,press,heldAgain=false){if(!press)return;const p=ui.el('p',ui.t(ui.pressText(press,'en',heldAgain),ui.pressText(press,'es',heldAgain)),host);p.className='press-line';p.dataset.ownerPress=press.pressed_by||'not_recorded';}
  function renderOwnerPressed(){if(!ownerPressed.length)return;
    const group=ui.el('details',undefined,content);group.className='panel owner-pressed';ui.el('summary',ui.t('Kosher approvals and releases','Aprobaciones y liberaciones kosher')+' · '+ownerPressed.length,group);
    for(const item of ownerPressed){const row=ui.el('article',undefined,group);row.className='exception-row';row.dataset.pressedFor=item.id;const desc=ui.el('div',undefined,row);
      ui.el('h3',(item.resolution_kind==='approved'?ui.t('Extra-kosher entry approved','Entrada extra kosher aprobada'):item.kind==='LOT_REHOLD'?ui.t('Batch put back on hold, then released','Tanda vuelta a retener y luego liberada'):item.kind==='WRONG_LOT_HOLD'?ui.t('Hold from a wrong-lot correction released','Retención por corrección de lote liberada'):ui.t('Wrong-oats hold released','Retención por avena equivocada liberada'))+' #'+item.id,desc);
      const number=item.receipt_number||item.ticket_receipt_number;if(number){const a=ui.el('a',number,desc);a.href=FLReceipts.link(number);a.className='record-id';}
      ui.el('p',[item.product?.name,item.lot?.lot_code||item.detail?.lot_code].filter(Boolean).join(' · '),desc);
      if(item.resolution_note)ui.el('p',ui.t('Note: ','Nota: ')+item.resolution_note,desc);pressLine(desc,item.hold_press,true);pressLine(desc,item.owner_press);
      const cell=ui.el('div',undefined,row);if(item.resolution_receipt_number){const a=ui.el('a',item.resolution_receipt_number,cell);a.href=FLReceipts.link(item.resolution_receipt_number);}}}
  // 113: who is pressing an owner-only button. Nothing is preselected; the words box opens only for the assistant.
  function pressField(host){const set=ui.el('fieldset',undefined,host);set.className='wide press-choice';ui.el('legend',ui.t('Who is pressing this button? (required)','¿Quién presiona este botón? (obligatorio)'),set);
    const options=ui.el('div',undefined,set);options.className='press-options';
    const radios=[['michael','I am pressing this myself','Yo mismo presiono este botón'],['assistant','An assistant is pressing this on my instruction','Un asistente presiona este botón por mi instrucción']].map(([value,en,es])=>{const l=ui.el('label',undefined,options),r=ui.el('input',undefined,l);r.type='radio';r.name='pressed_by';r.value=value;r.required=true;ui.el('span',ui.t(en,es),l);return r;});
    const tip=ui.el('p',ui.t('Assistants: always choose the second option, never the first. Press only if Michael gave a go-ahead in chat for this specific batch or hold. Paste his exact words.','Asistentes: elijan siempre la segunda opción, nunca la primera. Presionen solo si Michael dio su autorización en el chat para esta tanda o retención específica. Peguen sus palabras exactas.'),set);tip.className='press-warning';
    const box=ui.el('label',ui.t("Michael's exact go-ahead words (required)",'Palabras exactas de la autorización de Michael (obligatorio)'),set),words=ui.el('textarea',undefined,box);words.name='go_ahead_words';words.maxLength=2000;
    const sync=()=>{const on=radios[1].checked;box.hidden=!on;words.required=on;words.disabled=!on;};radios.forEach(r=>{r.onchange=sync;});sync();
    return ()=>{const chosen=radios.find(r=>r.checked)?.value,typed=words.value.trim();
      if(!chosen)throw ui.problem(ui.t('Choose who is pressing this button.','Elige quién presiona este botón.'));
      if(chosen==='assistant'&&!typed)throw ui.problem(ui.t("Paste Michael's exact go-ahead words.",'Pega las palabras exactas de la autorización de Michael.'));
      return {pressed_by:chosen,...(chosen==='assistant'?{go_ahead_words:typed}:{})};};}
  async function openHoldAgain(id){selected=null;resolution.replaceChildren();let plan;
    try{plan=await ui.request('/exceptions/'+id+'/hold-again');}catch(error){refused(error);return;}
    const panel=ui.el('section',undefined,resolution);panel.className='panel hold-again';panel.dataset.holdAgainFor=id;
    ui.el('h2',ui.t('Put back on hold','Volver a retener'),panel);ui.el('p',ui.t(plan.message,plan.message_es),panel);
    const table=ui.el('table',undefined,panel),head=ui.el('tr',undefined,ui.el('thead',undefined,table));
    for(const [en,es] of [['Lot','Lote'],['Product','Producto'],['On hand (lb)','En existencia (lb)'],['Shipped (lb)','Enviado (lb)']])ui.el('th',ui.t(en,es),head);
    const tbody=ui.el('tbody',undefined,table);
    for(const lot of plan.lots){const tr=ui.el('tr',undefined,tbody);ui.el('td',lot.lot_code+(lot.batch?String(ui.t(' (batch)',' (tanda)')):''),tr);ui.el('td',lot.product_name||'',tr);ui.el('td',String(lot.on_hand_lb),tr);ui.el('td',String(lot.shipped_lb),tr);}
    if(plan.shipments.length){ui.el('h3',ui.t('Already shipped: not changed. Follow up with the customer.','Ya enviado: no cambia. Habla con el cliente.'),panel);const list=ui.el('ul',undefined,panel);list.className='hold-again-shipments';
      for(const s of plan.shipments)ui.el('li',[s.lot_code,s.quantity_lb+' lb',s.customer_name,(s.order_numbers||[]).join(', ')||s.order_reference].filter(Boolean).join(' · '),list);}
    else ui.el('p',ui.t('Nothing from this batch has shipped.','Nada de esta tanda se ha enviado.'),panel);
    const label=ui.el('label',ui.t('Why does it go back on hold? (required)','¿Por qué vuelve a quedar retenida? (obligatorio)'),panel),note=ui.el('textarea',undefined,label);note.name='note';note.required=true;note.maxLength=2000;
    const press=plan.press_choice_required?pressField(panel):null;
    const actions=ui.el('div',undefined,panel);actions.className='row-actions';
    const confirm=ui.el('button',ui.t('Put back on hold','Volver a retener'),actions);confirm.type='button';confirm.className='primary';confirm.dataset.confirmHoldAgain=id;
    const cancel=ui.el('button',ui.t('Cancel','Cancelar'),actions);cancel.type='button';cancel.onclick=()=>resolution.replaceChildren();
    confirm.onclick=async()=>{const text=note.value.split(/\s+/).filter(Boolean).join(' ');
      if(text.length<5){ui.notice(ui.t('Type why the batch goes back on hold (at least 5 characters).','Escribe por qué la tanda vuelve a quedar retenida (al menos 5 caracteres).'));note.focus({preventScroll:true});inView();return;}
      let choice={};try{if(press)choice=press();}catch(error){refused(error);return;}
      confirm.disabled=true;
      try{const result=await ui.request('/exceptions/'+id+'/hold-again',{note:text,...choice});resolution.replaceChildren();ui.notice(ui.t(result.message,result.message_es),'good');await load();}
      catch(error){refused(error);confirm.disabled=false;}};
    resolution.scrollIntoView({block:'start'});}
  // Release every hold one wrong-lot correction placed (owner only; the server decides). Other holds are never touched.
  function sameCorrection(item){return item.kind==='WRONG_LOT_HOLD'?rows.filter(r=>r.kind==='WRONG_LOT_HOLD'&&r.transaction_id===item.transaction_id).length:0;}
  async function openReleaseAll(id){selected=null;resolution.replaceChildren();let plan;
    try{plan=await ui.request('/exceptions/'+id+'/release-all');}catch(error){refused(error);await load();return;}
    const n=plan.batches.length,lb=v=>ui.formatNumber(Number(v))+' lb',panel=ui.el('section',undefined,resolution);panel.className='panel release-all';panel.dataset.releaseAllFor=id;
    ui.el('h2',ui.t('Release all holds from correction '+plan.correction_receipt,'Liberar todas las retenciones de la corrección '+plan.correction_receipt),panel);
    function list(batches,host){const ul=ui.el('ul',undefined,host);ul.className='release-all-batches';for(const b of batches){const li=ui.el('li',undefined,ul);li.dataset.batch=b.lot_id;
      ui.el('strong',ui.t(b.product_name+' lot '+b.lot_code+(b.made_on?', made '+b.made_on:''),b.product_name+' lote '+b.lot_code+(b.made_on?', hecho el '+b.made_on:'')),li);
      ui.el('span',b.certainty==='possible'?ui.t(' · only POSSIBLE',' · solo POSIBLE'):ui.t(' · CERTAIN',' · SEGURO'),li);
      const lots=ui.el('ul',undefined,li);for(const x of b.lots){const here=lb(x.on_hand_lb),row=ui.el('li',ui.t((x.batch?'Batch':x.product_name+' lot '+x.lot_code)+': '+here+' here',(x.batch?'Tanda':x.product_name+' lote '+x.lot_code)+': '+here+' aquí'),lots);
        if(x.stays_on_hold)ui.el('strong',ui.t(' · STAYS ON HOLD because of another hold',' · SIGUE RETENIDO por otra retención'),row);}}}
    if(n){ui.el('p',n===1?ui.t('This releases 1 batch and everything packed from it. Holds placed by another correction or for another reason stay. Stock does not change.','Esto libera 1 tanda y todo lo empacado con ella. Las retenciones de otra corrección o por otro motivo siguen. El inventario no cambia.'):ui.t('This releases these '+n+' batches and everything packed from them. Holds placed by another correction or for another reason stay. Stock does not change.','Esto libera estas '+n+' tandas y todo lo empacado con ellas. Las retenciones de otra corrección o por otro motivo siguen. El inventario no cambia.'),panel);
      list(plan.batches,panel);const p=ui.el('p',ui.t('On hold here now: '+lb(plan.on_hand_lb)+' · Can ship after this: '+lb(plan.can_ship_lb),'Retenido aquí ahora: '+lb(plan.on_hand_lb)+' · Se podrá enviar después: '+lb(plan.can_ship_lb)),panel);p.className='notice';}
    if(plan.left_out.length){ui.el('h3',ui.t('Not released here','No se libera aquí'),panel);ui.el('p',ui.t('Another correction also put a lot on these holds. Release them one by one with Resolve.','Otra corrección también puso un lote en estas retenciones. Libéralas una por una con Resolver.'),panel);list(plan.left_out,panel);}
    const cancelTo=host=>{const c=ui.el('button',ui.t('Cancel','Cancelar'),host);c.type='button';c.onclick=()=>resolution.replaceChildren();};
    if(!n){if(!plan.left_out.length)ui.el('p',ui.t('Nothing from this correction is on hold anymore.','Ya no hay nada retenido por esta corrección.'),panel);const actions=ui.el('div',undefined,panel);actions.className='row-actions';cancelTo(actions);resolution.scrollIntoView({block:'start'});return;}
    const label=ui.el('label',ui.t('Why may all of these ship? (required)','¿Por qué se puede enviar todo esto? (obligatorio)'),panel),note=ui.el('textarea',undefined,label);note.name='note';note.required=true;note.maxLength=2000;
    const press=plan.press_choice_required?pressField(panel):null,actions=ui.el('div',undefined,panel);actions.className='row-actions';
    const confirm=ui.el('button',n===1?ui.t('Release 1 batch','Liberar 1 tanda'):ui.t('Release all '+n+' batches','Liberar las '+n+' tandas'),actions);confirm.type='button';confirm.className='primary';confirm.dataset.confirmReleaseAll=id;cancelTo(actions);
    confirm.onclick=async()=>{const text=note.value.split(/\s+/).filter(Boolean).join(' ');
      if(text.length<5){ui.notice(ui.t('Type why these batches may ship (at least 5 characters).','Escribe por qué se pueden enviar estas tandas (al menos 5 caracteres).'));note.focus({preventScroll:true});inView();return;}
      let choice={};try{if(press)choice=press();}catch(error){refused(error);return;}
      confirm.disabled=true;
      try{const result=await ui.request('/exceptions/'+id+'/release-all',{hold_ids:plan.hold_ids,note:text,...choice});resolution.replaceChildren();ui.notice(ui.t(result.message,result.message_es),'good');inView();await load();}
      catch(error){refused(error);confirm.disabled=false;}};
    resolution.scrollIntoView({block:'start'});}
  const byReceipt=list=>{const number=new URLSearchParams(location.search).get('receipt');return number?list.filter(r=>(r.receipt_number||r.ticket_receipt_number)===number):list;};
  async function load({background=false}={}){try{const result=await ui.request('/exceptions?status=open&limit=1000',undefined,{background});rows=byReceipt(result.exceptions||[]);
    // Keep earlier closures available for owner follow-up without hiding the open queue.
    try{const closed=await ui.request('/exceptions?status=resolved&resolution_kind=unverified&limit=50',undefined,{background:true});const history=closed.count===50?await ui.request('/exceptions?status=resolved&resolution_kind=unverified&limit=1000',undefined,{background:true}):closed;closedUnverified=byReceipt((history.exceptions||[]).filter(r=>r.resolution_kind==='unverified'));}catch{closedUnverified=[];}
    try{const who=await ui.request('/auth/whoami',undefined,{background:true});canRehold=Boolean(who.permissions?.rehold_lot);
      const list=canRehold?await ui.request('/exceptions?status=resolved&resolution_kind=released&kind='+HOLD_KINDS.join(',')+'&limit=1000',undefined,{background:true}):{exceptions:[]};releasedCut=(list.exceptions||[]).length>=1000;
      released=byReceipt((list.exceptions||[]).filter(r=>HOLD_KINDS.includes(r.kind)&&r.resolution_kind==='released'));}catch{canRehold=false;released=[];}
    // A failure here never hides the open queue.
    try{const list=await ui.request('/exceptions?status=resolved&kind=KOSHER_ATTESTATION,KOSHER_OATS_HOLD,LOT_REHOLD,WRONG_LOT_HOLD&limit=1000',undefined,{background:true});ownerPressed=byReceipt((list.exceptions||[]).filter(r=>r.owner_press));}catch{ownerPressed=[];}
    render();if(result.count>=1000)ui.notice(ui.t('First 1,000 items shown.','Se muestran los primeros 1.000 elementos.'),'notice');}catch(error){ui.failure(error);}}
  // B76: the message box is at the top of the page; a refusal pressed further down is brought into view.
  function inView(){document.getElementById('notice').scrollIntoView?.({block:'center'});}
  function refused(error){ui.failure(error);inView();}
  async function open(id){try{selected=await ui.request('/exceptions/'+id);renderForm();resolution.scrollIntoView({block:'start'});}catch(error){ui.failure(error);}}
  function renderForm(){resolution.replaceChildren();const item=selected;if(!item)return;
    const panel=ui.el('section',undefined,resolution);panel.className='panel';ui.el('h2',ui.t('Resolve ','Resolver ')+ui.exceptionLabel(item.kind,ui.lang)+' #'+item.id,panel);
    const why=ui.el('p',both(G.explain,item),panel);why.className='neutral exception-explain';
    if(item.kind==='WRONG_LOT_HOLD'){const p=ui.el('p',ui.t(item.detail.message,item.detail.message_es),panel);p.className='notice';}
    heldBatches(panel,item,true);
    const detail=ui.el('div',undefined,panel);if(item.kind!=='WRONG_LOT_HOLD')detail.innerHTML=ui.draftHtml(item.detail);
    const form=ui.el('form',undefined,panel);form.className='fields';
    const followup=item.can_review_sources===true;
    const choices=followup?['unverified']:ui.resolutionChoices(item);
    if(!choices.length){const p=ui.el('p',ui.t('You cannot resolve this one. The owner decides it.','No puedes resolver esta. La decide el propietario.'),panel);p.className='neutral';form.remove();return;}
    const label=ui.el('label',ui.t('Resolution','Resolución'),form),kind=ui.el('select',undefined,label);label.title=G.field('resolution',ui.lang);const receivePhoto=item.kind==='RECEIVE_PHOTO_MISSING',noCopy=item.kind==='NO_SIGNED_COPY';choices.forEach(k=>{const own=followup?['Add a batch review','Agregar revisión de tandas']:receivePhoto&&k==='waived'?['Waive (type why)','Eximir (escribe por qué)']:noCopy&&k==='photo_attached'?['Add the photo of the signed paper','Agregar la foto del papel firmado']:noCopy&&k==='acknowledged'?['Close without a photo (reason and note)','Cerrar sin foto (motivo y nota)']:labels[k];const o=ui.el('option',own?ui.t(...own):k,kind);o.value=k;});
    ui.el('small',both(G.field,'resolution'),label).className='field-help';
    const guide=ui.el('div',undefined,form);guide.className='wide option-guide';guide.setAttribute('aria-live','polite');
    const fields=ui.el('div',undefined,form);fields.className='wide fields';
    function field(name,en,es,type='text',help=name){const l=ui.el('label',ui.t(en,es),fields),i=ui.el(type==='textarea'?'textarea':'input',undefined,l);i.name=name;if(type!=='textarea')i.type=type;
      const text=both(G.field,help);l.title=String(text);const small=ui.el('small',text,l);small.className='field-help';return i;}
    let note,count,receipt,photo,code,reason,press,unknown;
    let exclusions=[];
    const sourceNames=(item.possible_sources||[]).map(l=>l.lot_code).join(', ');
    function renderGuide(){guide.replaceChildren();
      if(followup){ui.el('p',ui.t('This adds a new receipt. The original closure and stock stay unchanged.', 'Esto agrega un recibo. El cierre original y el inventario se conservan.'),guide);return;}
      const help=['en','es'].map(lang=>G.option(kind.value,lang,item.kind));if(!help[0])return;
      for(const [key,en,es] of [['use','Use when: ','Úsalo cuando: '],['example','Example: ','Ejemplo: '],['effect','This will: ','Esto hará: ']]){const p=ui.el('p',undefined,guide);p.dataset.guide=key;ui.el('strong',ui.t(en,es),p);ui.el('span',ui.t(help[0][key],help[1][key]),p);}}
    function update(){fields.replaceChildren();renderGuide();const required=ui.noteRequired(kind.value);const words=ui.ownWordsMin(kind.value);note=words?field('note','Why is it off? In your own words (required)','¿Por qué no cuadra? Con tus propias palabras (obligatoria)','textarea','note'):required?field('note','Note (required)','Nota (obligatoria)','textarea',kind.value==='unverified'?'note_unverified':'note'):field('note','Note (optional)','Nota (opcional)','textarea');note.required=required;if(words)note.minLength=words;if((receivePhoto&&kind.value==='waived')||kind.value==='released')note.minLength=5;count=receipt=photo=code=reason=press=null;
      unknown=null;exclusions=[];
      if(kind.value==='unverified'&&sourceNames){
        const l=ui.el('label',undefined,fields);l.className='wide';
        unknown=ui.el('input',undefined,l);unknown.type='checkbox';unknown.name='unknown_source';
        unknown.required=followup;
        ui.el('span',ui.t('Source not known. I have reviewed every batch through pack day, including zero balances.', 'Origen desconocido. Revisé cada tanda hasta el día del empaque, incluso las de saldo cero.'),l);
        const list=ui.el('div',undefined,fields);list.className='wide';
        ui.el('p',ui.t('Leave a reason blank to include that batch. To exclude it, explain why it was impossible. Pounds are the book balance before packing.', 'Deja el motivo en blanco para incluir la tanda. Para excluirla, explica por qué era imposible. Las libras son el saldo registrado antes de empacar.'),list);
        for(const lot of item.possible_sources){
          const label=ui.el('label',lot.lot_code+' · '+lot.book_lb+' lb',list);
          if(lot.has_inputs===false)ui.el('small',ui.t('No complete batch input record. Recall stays NO if included.', 'Faltan datos de los ingredientes. Si se incluye, el retiro queda en NO.'),label);
          const reason=ui.el('input',undefined,label);reason.name='exclude_'+lot.lot_id;reason.type='text';reason.maxLength=500;
          reason.placeholder=String(ui.t('Reason to exclude (optional)','Motivo para excluir (opcional)'));
          exclusions.push({lot,reason});
        }
        if(!followup)ui.el('small',ui.t('The shortage stays unresolved. Include the whole finished lot in any recall of these batches. Leave unchecked if the list is incomplete.', 'El faltante sigue sin aclarar. Incluye todo el lote terminado en cualquier retiro de estas tandas. No marques la casilla si la lista está incompleta.'),l);
      }
      if(item.press_choice_required&&['approved','released'].includes(kind.value))press=pressField(fields);
      if(noCopy){fields.replaceChildren();
        if(kind.value==='acknowledged'){const l=ui.el('label',ui.t('Why is there no signed copy? (required)','¿Por qué no hay copia firmada? (obligatorio)'),fields);reason=ui.el('select',undefined,l);reason.name='reason_code';reason.required=true;ui.el('option',ui.t('Choose','Elige'),reason).value='';for(const [v,en,es] of ui.noSignedCopyReasons)ui.el('option',ui.t(en,es),reason).value=v;ui.el('small',both(G.field,'no_copy_reason'),l).className='field-help';
          note=field('note','What did you find out? (required)','¿Qué averiguaste? (obligatorio)','textarea','note_no_copy');note.required=true;note.minLength=5;note.maxLength=2000;}
        else note=field('note','Note (required)','Nota (obligatoria)','textarea');note.required=true;}
      if(kind.value==='counted'){count=field('counted_lb','Physically counted lb','Libras contadas físicamente','number');count.step='any';count.min='0';count.required=true;}
      if(kind.value==='missing_movement'){receipt=field('receipt_number','Evidence Receipt #','Recibo de evidencia #');receipt.required=true;}
      if(kind.value==='identified'){code=field('supplier_lot_code','Supplier lot code','Código de lote del proveedor');code.required=true;const l=ui.el('label',ui.t('Reason','Motivo'),fields);reason=ui.el('select',undefined,l);[['data_entry_error','Data-entry error / Error de captura'],['wrong_lot','Wrong lot used / Lote equivocado']].forEach(([v,t])=>{const o=ui.el('option',t,reason);o.value=v;});const text=both(G.field,'reason');l.title=String(text);ui.el('small',text,l).className='field-help';}
      if(['counted','photo_attached'].includes(kind.value)){photo=field('photo','Photo','Foto','file',kind.value==='photo_attached'?(noCopy?'photo_signed':'photo_bol'):'photo');photo.accept='image/jpeg,image/png,image/webp';if(kind.value==='photo_attached')photo.required=true;}
      preview.replaceChildren();
    }
    const button=tipped(form,'button',ui.t('Review resolution','Revisar resolución'),'review');button.type='submit';button.className='primary';const preview=ui.el('div',undefined,panel);kind.onchange=update;update();form.oninput=()=>preview.replaceChildren();
    const confirm=values=>{const p=ui.el('p',undefined,preview);p.className='notice confirm-line';p.dataset.confirm=kind.value;ui.el('strong',followup?ui.t('Record a new review without changing the original closure.', 'Registrar una nueva revisión sin cambiar el cierre original.'):both(G.confirmLine,item,kind.value,values),p);};
    form.onsubmit=async event=>{event.preventDefault();button.disabled=true;preview.replaceChildren();try{
      // B76: the server refuses a release note under 5 characters; say so now, not after Confirm.
      if(kind.value==='released'&&note.value.split(/\s+/).filter(Boolean).join(' ').length<5)throw ui.problem(ui.t('Type why this batch may ship (at least 5 characters).','Escribe por qué se puede enviar esta tanda (al menos 5 caracteres).'));
      if(kind.value==='identified'){confirm({supplier_lot_code:code.value.trim()});const host=ui.el('div',undefined,preview);ui.ticketCard(host,'/lots/'+item.lot.id+'/supplier-lot/prepare',{supplier_lot_code:code.value,reason_code:reason.value,...(note.value.trim()?{note:note.value}:{}),client_source:'dashboard'},{onRecorded:result=>{form.remove();const ids=result.resolved_exception_ids||[];const p=ui.el('p',ids.length?ui.t('Resolved exception ','Excepción resuelta ')+ids.map(id=>'#'+id).join(', '):ui.t('No open exception was closed by this correction.','Esta corrección no cerró ninguna excepción abierta.'),preview);p.className='neutral';p.dataset.resolved=ids.join(',');load();}});return;}
      const extra={};if(count)extra.counted_lb=Number(count.value);if(receipt)extra.receipt_number=receipt.value;if(noCopy&&reason)extra.reason_code=reason.value;
      if(photo?.files[0])extra.attachment_id=(await ui.upload(photo.files[0],kind.value==='photo_attached'?'bol':'correction_photo')).attachment_id;
      const excluded=exclusions.filter(x=>x.reason.value?.trim());
      if((followup||excluded.length)&&!unknown?.checked)throw ui.problem(ui.t('Confirm the batch review first.', 'Confirma la revisión de tandas primero.'));
      if(unknown?.checked){
        extra.possible_source_lot_ids=exclusions.filter(x=>!x.reason.value?.trim()).map(x=>x.lot.lot_id);
        if(!extra.possible_source_lot_ids.length)throw ui.problem(ui.t('Include at least one possible batch.', 'Incluye al menos una tanda posible.'));
        if(excluded.length)extra.source_exclusions=Object.fromEntries(excluded.map(x=>[x.lot.lot_id,x.reason.value.trim()]));
      }
      if(press)Object.assign(extra,press());
      const {action,body}=ui.decisionRequest(kind.value,note.value,extra);
      // Use FL's compatible explicit decision routes; its response identifies the XR action receipt.
      // Show the latest FL snapshot and exact submitted evidence before the decision.
      const current=await ui.request('/exceptions/'+item.id);if(followup?!current.can_review_sources:!ui.resolutionChoices(current).includes(kind.value)){selected=current;renderForm();await load();return;}
      confirm({counted_lb:extra.counted_lb,receipt_number:extra.receipt_number,reason:noCopy&&reason?reason.selectedOptions?.[0]?.textContent:undefined});
      ui.el('h3',ui.t('Review — no decision recorded yet','Revisa — aún no se ha registrado la decisión'),preview);const data=ui.el('div',undefined,preview);data.innerHTML=(current.kind==='WRONG_LOT_HOLD'?'':ui.draftHtml(current.detail))+ui.draftHtml(body.resolution_kind&&labels[body.resolution_kind]?{...body,resolution_kind:String(ui.t(...labels[body.resolution_kind]))}:body);
      if(extra.possible_source_lot_ids){
        if(JSON.stringify(current.possible_sources)!==JSON.stringify(item.possible_sources)){
          selected=current;renderForm();throw ui.problem(ui.t('Possible lots changed. Review again.', 'Cambiaron los lotes posibles. Revisa de nuevo.'));
        }
        for(const x of excluded)ui.el('p',ui.t('Excluded ','Excluido ')+x.lot.lot_code+' · '+x.reason.value.trim(),preview);
        const included=item.possible_sources.filter(l=>extra.possible_source_lot_ids.includes(l.lot_id));
        ui.el('p',ui.t('Source not known. No stock change. Unresolved weight and possible lots','Origen desconocido. Sin cambios de inventario. Peso sin aclarar y lotes posibles')+' · '+item.shortage_flag.short_lb+' lb · '+included.map(l=>l.lot_code).join(', '),preview).className='notice';
      }
      if(extra.pressed_by){const p=ui.el('p',extra.pressed_by==='assistant'?ui.t('Will be recorded as: pressed by assistant on Michael’s instruction. Michael’s words: “'+extra.go_ahead_words+'”','Se registrará como: presionado por un asistente por instrucción de Michael. Palabras de Michael: “'+extra.go_ahead_words+'”'):ui.t('Will be recorded as: pressed by Michael himself.','Se registrará como: presionado por Michael mismo.'),preview);p.className='notice';p.dataset.pressPreview=extra.pressed_by;}
      const record=tipped(preview,'button',ui.t('Confirm resolution','Confirmar resolución'),'confirm');record.className='primary';const chosen=kind.value;record.onclick=async()=>{record.disabled=true;
        try{const result=await ui.request('/exceptions/'+item.id+'/'+action,body),outcome=ui.decisionOutcome(action,result);
          if(outcome.tone==='good'){showOutcome(outcome,result.resolution_kind||chosen);selected=null;resolution.replaceChildren();}
          else ui.failure(Error(ui.errorText(result,ui.lang)));await load();preview.replaceChildren();
        }catch(error){refused(error);record.disabled=false;}};
    }catch(error){refused(error);}finally{button.disabled=false;}};
  }
  function showOutcome(outcome,kind){
    ui.notice(ui.t('Recorded decision — receipt ','Decisión registrada — recibo '),'good');const box=document.getElementById('notice');
    const link=ui.el('a',outcome.receipt,box);link.href=FLReceipts.link(outcome.receipt);
    const home=ui.el('p',undefined,box);ui.dashboardLink(home);
    if(outcome.postingReceipt){const p=ui.el('p',ui.t('Stock posting receipt: ','Recibo del movimiento de inventario: '),box);const a=ui.el('a',outcome.postingReceipt,p);a.href=FLReceipts.link(outcome.postingReceipt);}
    if(outcome.status==='still_open')ui.el('p',ui.t('Evidence recorded; this exception is still open.','Evidencia registrada; esta excepción sigue abierta.'),box);
    if(outcome.status==='declined')ui.el('p',ui.t('Rejected; no stock was posted.','Rechazada; no se registró movimiento de inventario.'),box);
    if(kind==='unverified'&&outcome.status==='resolved'){const p=ui.el('p',undefined,box);unverifiedBadge(p);p.append(' ');ui.el('span',ui.t('Closed without a count. No stock was changed.','Cerrada sin conteo. No se cambió el inventario.'),p);}
  }
  window.addEventListener('ledger-auth',load);window.addEventListener('ledger-language',()=>{render();if(selected)renderForm();});window.addEventListener('ledger-signout',()=>{rows=[];closedUnverified=[];ownerPressed=[];selected=null;content.replaceChildren();resolution.replaceChildren();});ui.ready.then(()=>{if(ui.session.actor)load({background:true});}).catch(()=>{});
})();
