(() => {
  function receiptWarnings(receipt){
    return receipt.status==='committed'
      ? (receipt.warnings||[]).filter(w=>w.code!=='SHIP_PROOF_REQUIRED')
      : receipt.warnings;
  }
  if(typeof module!=='undefined'){module.exports={receiptWarnings};return;}
  const ui=FLLedger,initial=new URLSearchParams(location.search);if(['en','es'].includes(initial.get('lang'))){ui.lang=initial.get('lang');sessionStorage.setItem('fl-ledger-language',ui.lang);}ui.bind();let stockRules=false;let bolPhotos=[];let receipt,generation=0,ticket=null,busy=false,missing=false;const voidNotes=new Map();
  const content=document.getElementById('content');
  const resolution=document.getElementById('resolution');
  function render(){if(!receipt)return;content.replaceChildren();const card=ui.el('section',undefined,content);card.className='panel';const tag=ui.el('div',undefined,card);tag.innerHTML=ui.receiveLotHtml(receipt);ui.el('h2',receipt.receipt_number,card);const state=ui.receiptState(receipt);
    const headline={recorded:ui.t('Recorded','Registrado'),voided:ui.t('VOIDED — recorded, then voided. It no longer counts in stock.','ANULADO — se registró y luego se anuló. Ya no cuenta en el inventario.'),partly_voided:ui.t('PARTLY VOIDED — some entries on this receipt were voided.','ANULADO EN PARTE — algunas entradas de este recibo se anularon.')}[state.state]||ui.t('NOT recorded — ','NO registrado — ')+receipt.status;
    const status=ui.el('p',headline,card);status.className=state.tone;status.dataset.state=state.state;
    if(receipt.delivery){
      const group=ui.el('section',undefined,card);
      ui.el('h3',ui.t('Whole delivery','Entrega completa')+' · '+receipt.delivery.receipt_number,group);
      ui.el('p',ui.t('Open one product to review or void just that entry.','Abre un producto para revisar o anular solo esa entrada.'),group);
      for(const item of receipt.delivery.items){
        const text=ui.el('p',ui.t(item.receipt_text,item.receipt_text_es),group);
        text.style.whiteSpace='pre-line';
        const link=ui.el('a',item.receipt_number,text);link.href=FLReceipts.link(item.receipt_number);
        link.style.display='block';
        if(item.effective_status==='voided')ui.el('strong',ui.t(' · VOIDED',' · ANULADO'),text);
      }
    }
    // A shortage closed on a note alone (owner decision 2026-11-05) never reads as verified.
    if(receipt.action==='resolve_exception'&&receipt.draft?.resolution_kind==='unverified'){const p=ui.el('p',undefined,card);p.className='notice';p.dataset.unverified='';const b=ui.el('span',ui.t('Unverified','Sin verificar'),p);b.className='badge-unverified';p.append(' ');ui.el('span',ui.t('Closed without a count. No stock was changed.','Cerrada sin conteo. No se cambió el inventario.'),p);}
    if(stockRules&&receipt.action==='receive'&&state.state==='voided'){
      const again=ui.el('button',ui.t('Receive again','Recibir de nuevo'),card);again.type='button';
      again.onclick=()=>{const d=receipt.draft||{},r=receipt.response||{};sessionStorage.setItem('fl-receive-carry',JSON.stringify({product_id:d.product_id||r.product_id,product_name:d.product_name||r.product_name,supplier_id:d.supplier_id||r.supplier_id,supplier_name:d.supplier_name||r.supplier_name,lot_code:r.lot_code||d.lot_code,...(()=>{const own=d.supplier_id||r.supplier_id,listed=(r.supplier_lot_entries||d.supplier_lot_entries||[]).filter(e=>e.supplier_lot_code),mine=e=>!e.supplier_id||e.supplier_id===own;if(listed.length){const codes=listed.filter(mine).map(e=>e.supplier_lot_code),others=listed.filter(e=>!mine(e)).map(e=>({code:e.supplier_lot_code,supplier_id:e.supplier_id,supplier_name:e.supplier_name}));return {supplier_lot_code:codes[0]||'',more_supplier_lots:[...codes.slice(1),...others]};}return {supplier_lot_code:r.supplier_lot_code||d.supplier_lot_code};})(),no_supplier_lot:d.no_supplier_lot||r.identity_status==='unidentified'||d.identity_status==='unidentified'||['N/A','NO LOT ON LABEL'].includes(String(r.supplier_lot_code||d.supplier_lot_code).toUpperCase()),bol_reference:r.bol_reference||d.bol_reference}));location.href=FLReceipts.page('entry.html',{action:'receive'});};
    }
    if(receipt.response?.restored_transaction_id)ui.el('p',ui.t('Restored shipment entry #','Entrada de envío restaurada #')+receipt.response.restored_transaction_id,card);
    if(state.voidReceipt){const p=ui.el('p',ui.t('Voided by receipt ','Anulado por el recibo '),card);const a=ui.el('a',state.voidReceipt,p);a.href=FLReceipts.link(state.voidReceipt);}
    // Proof can arrive between Prepare and Record. Preserve the stored review
    // but don't replay its pre-commit refusal in either warnings or details.
    const visibleWarnings=receiptWarnings(receipt);
    const data={action:receipt.action,status:receipt.status,actor:receipt.actor,happened_at:receipt.happened_at,entered_at:receipt.entered_at,supplier_lot_code:receipt.supplier_lot_code,bol_reference:receipt.bol_reference,transactions:receipt.transactions,lots:receipt.lots,shipment:receipt.shipment,order:receipt.order,warnings:visibleWarnings,acknowledged:receipt.acknowledged,draft:receipt.draft,response:receipt.response};
    // Label only new shipping references. A signed draft stays as it was reviewed.
    if(receipt.response?.paper_type){
      data.paper_type=receipt.response.paper_type;
      if(data.shipment)data.shipment={...data.shipment,paper_type:data.paper_type};
    }
    // 105: what the hold is NOW (held, or released by whom, when, with what note), above the warnings saved when it was recorded.
    // 113: who pressed the owner's approval (or, on the XR receipt, the release) this receipt records.
    const pressLine=(press,heldAgain=false)=>{const p=ui.el('p',ui.t(ui.pressText(press,'en',heldAgain),ui.pressText(press,'es',heldAgain)),card);p.className='press-line';p.dataset.ownerPress=press.pressed_by||'not_recorded';};
    if(receipt.owner_press)pressLine(receipt.owner_press);
    const holds=receipt.lot_holds||[];
    holds.forEach(h=>{const name=(h.product_name?h.product_name+' ':''),who=h.released_by||'—';
      const p=h.released_at?ui.el('p',ui.t('Hold RELEASED — '+name+'lot '+h.lot_code+'. Released by '+who+' on '+ui.plantTime(h.released_at,'en')+'. Note: '+(h.release_note||'—'),'Retención LIBERADA — '+name+'lote '+h.lot_code+'. Liberado por '+who+' el '+ui.plantTime(h.released_at,'es')+'. Nota: '+(h.release_note||'—')),card)
        :ui.el('p',ui.t('ON HOLD now — '+name+'lot '+h.lot_code+' cannot ship until Michael releases it. Held since '+ui.plantTime(h.held_at,'en')+'.'+(h.reason_code==='OWNER_REHOLD'?' Put back on hold by Michael: '+(h.hold_note||'—'):h.why?' '+h.why:''),'RETENIDO ahora — '+name+'lote '+h.lot_code+' no se puede enviar hasta que Michael lo libere. Retenido desde '+ui.plantTime(h.held_at,'es')+'.'+(h.reason_code==='OWNER_REHOLD'?' Michael la volvió a retener: '+(h.hold_note||'—'):h.why_es?' '+h.why_es:'')),card);
      if(h.released_at&&h.on_hold){ui.el('p',ui.t('This lot is still ON HOLD under another hold and cannot ship.','Este lote sigue RETENIDO por otra retención y no se puede enviar.'),card).className='notice bad';}p.className=h.released_at?'good':'notice bad';p.dataset.lotHold=h.released_at?'released':'open';if(h.certainty)p.dataset.holdCertainty=h.certainty;if(h.hold_press)pressLine(h.hold_press,true);if(h.press&&!(receipt.action==='resolve_exception'&&receipt.owner_press))pressLine(h.press);});
    // B79: a saved "will be put ON HOLD" warning tells what happened then, with its date. What the hold is NOW is said only by the lines above.
    // An entry still waiting for approval (or rejected) was not recorded: its wording stays as drafted.
    const holdWarnings=receipt.status==='committed'?['KOSHER_OATS_HOLD','PACKED_LOT_WILL_BE_HELD']:[];
    const asRecorded=text=>String(text||'')
      .replace('The batch will be saved and put ON HOLD. Michael is emailed at once. It cannot ship until Michael releases it.','The batch was saved and put ON HOLD.')
      .replace('The packed lot will be put ON HOLD too and cannot ship until Michael releases it.','The packed lot was put ON HOLD too.')
      .replace('La tanda se guarda y queda RETENIDA. Se avisa a Michael por correo de inmediato. No se puede enviar hasta que Michael la libere.','La tanda se guardó y quedó RETENIDA.')
      .replace('El lote empacado también quedará RETENIDO y no se puede enviar hasta que Michael lo libere.','El lote empacado también quedó RETENIDO.');
    const dated=value=>Array.isArray(value)?value.map(dated):!value||typeof value!=='object'?value:holdWarnings.includes(value.code)
      ?{...value,message:'When this was recorded: '+asRecorded(ui.text(value,'en')),message_es:'Cuando se registró: '+asRecorded(ui.text(value,'es'))}
      :Object.fromEntries(Object.entries(value).map(([key,item])=>[key,dated(item)]));
    // 119: "will go on hold" is said by what happened (WRONG_LOT_HOLD_SAVED) and the live lines above once it is recorded.
    const holdSaved=(receipt.response?.warnings||[]).some(w=>w?.code==='WRONG_LOT_HOLD_SAVED');
    dated(visibleWarnings||[]).filter(w=>!(holdSaved&&w?.code==='WRONG_LOT_HOLD')).forEach(w=>{const past=holdWarnings.includes(w?.code);const p=ui.el('p',past?ui.t(w.message,w.message_es):ui.text(w,ui.lang),card);p.className='notice';if(past)p.dataset.holdWarningPast='';});
    if(state.state!=='voided')(receipt.response?.warnings||[]).filter(w=>String(w?.code||'').startsWith('WRONG_LOT_')&&!(receipt.warnings||[]).some(x=>x.code===w.code)).forEach(w=>{const p=ui.el('p',ui.t(w.message,w.message_es||w.message),card);p.className='notice bad';});
    ui.wrongLotSides?.(card,receipt.response?.wrong_lot?receipt.response:receipt.draft||{},receipt.status!=='committed',state.state==='voided');
    const view=ui.el('div',undefined,card);view.innerHTML=ui.draftHtml(ui.receiptData(dated(data)));
    const photos=receipt.attachments||receipt.response?.attachments||[];
    if(photos.length){const section=ui.el('section',undefined,card);section.className='receipt-photos';ui.el('h3',ui.t('Receipt photos','Fotos del recibo'),section);
      const names={lot_tag:['Lot tag','Etiqueta de lote'],bol:['BOL','BOL'],truck_photo:['Truck','Camión'],signed_packing_slip:['Signed packing slip','Nota de empaque firmada'],correction_photo:['Correction','Corrección']};
      for(const photo of photos){const id=photo.id||photo.attachment_id;if(!Number.isSafeInteger(id))continue;const name=id===receipt.response?.driver_bol_attachment_id?ui.t('Driver’s BOL','BOL del conductor'):ui.t(...(names[photo.kind]||['Attached photo','Foto adjunta']));const button=ui.el('button',ui.t('View ','Ver ')+name,section);button.type='button';button.onclick=async()=>{button.disabled=true;try{const blob=await ui.request('/attachments/'+id+'/file',undefined,{read:true,binary:true});const url=URL.createObjectURL(blob),dialog=ui.el('dialog',undefined,document.body),image=ui.el('img',undefined,dialog);image.src=url;image.alt=String(name);image.style.maxWidth='min(85vw,800px)';image.style.maxHeight='75vh';const close=ui.el('button',ui.t('Close','Cerrar'),dialog);close.onclick=()=>dialog.close();dialog.addEventListener('close',()=>{URL.revokeObjectURL(url);dialog.remove();});dialog.showModal();}catch(error){ui.failure(error);}finally{button.disabled=false;}};}
    }
    // BOL photos from the receiving Form (Google Drive), linked to this receipt by the nightly match.
    // Streamed through the API for a signed-in, named person; nothing is stored.
    if(bolPhotos.length){const section=ui.el('section',undefined,card);section.className='receipt-photos';section.dataset.bolPhotos='';ui.el('h3',ui.t('From the receiving form','Del formulario de recepción'),section);
      bolPhotos.forEach((photo,index)=>{if(!Number.isSafeInteger(photo.photo_id))return;const name=ui.t('BOL photo','Foto del BOL')+(bolPhotos.length>1?' '+(index+1):'');const button=ui.el('button',name,section);button.type='button';button.dataset.bolPhoto=String(photo.photo_id);
        button.onclick=async()=>{button.disabled=true;try{const blob=await ui.request('/receipts/'+encodeURIComponent(receipt.receipt_number)+'/bol-photos/'+photo.photo_id+'/file',undefined,{read:true,binary:true});const url=URL.createObjectURL(blob);
          // A PDF (or a phone format the page cannot draw) opens in its own tab instead of the picture box.
          if(!/^image\/(jpeg|png|webp|gif)$/.test(String(blob.type||''))){window.open(url,'_blank','noopener');setTimeout(()=>URL.revokeObjectURL(url),60000);return;}
          const dialog=ui.el('dialog',undefined,document.body),image=ui.el('img',undefined,dialog);image.src=url;image.alt=String(name);image.style.maxWidth='min(85vw,800px)';image.style.maxHeight='75vh';const close=ui.el('button',ui.t('Close','Cerrar'),dialog);close.onclick=()=>dialog.close();dialog.addEventListener('close',()=>{URL.revokeObjectURL(url);dialog.remove();});dialog.showModal();}catch(error){ui.failure(error);}finally{button.disabled=false;}};});
    }
    const restores=FLDashboard.writesEnabled===true?(receipt.transactions||[]).filter(t=>t.type==='ship'&&t.effective_status==='voided'&&t.allowed_actions?.includes('restore')):[];
    if(ui.session.token)for(const txn of [...ui.voidChoices(receipt,FLDashboard.writesEnabled),...restores]){
      const restore=restores.includes(txn);
      const controls=ui.el('div',undefined,card);controls.dataset.flWriteUi='';
      if(restore)ui.el('p',ui.t('Restoring this shipment takes the product out of stock again.','Restaurar este envío vuelve a descontar el producto del inventario.'),controls);
      else ui.el('p',ui.t('Void reason: data-entry error. This removes entry #','Motivo: error de captura. Esto anula la entrada #')+txn.id+ui.t(' from stock totals.',' de los totales de inventario.'),controls);
      const noteLabel=ui.el('label',ui.t('Note (optional)','Nota (opcional)'),controls),note=ui.el('textarea',undefined,noteLabel);note.name='note';note.dataset.voidNote=txn.id;note.maxLength=2000;note.value=voidNotes.get(txn.id)||'';note.disabled=busy;note.oninput=()=>{voidNotes.set(txn.id,note.value);ticket?.invalidate();ticket=null;resolution.replaceChildren();};
      noteLabel.hidden=restore;
      const label=restore?ui.t('Review restore for entry #','Revisar restauración de entrada #'):ui.t('Prepare void for entry #','Preparar anulación de entrada #');
      const button=ui.el('button',label+txn.id,controls);
      button.type='button';button.disabled=busy;button.dataset[restore?'restore':'void']=txn.id;
      button.onclick=()=>{
        if(busy||!ui.session.token||!FLDashboard.writesEnabled)return;
        ticket?.invalidate();resolution.replaceChildren();
        const request=ui.voidRequest(txn.id,note.value);
        if(restore)request.body.event_type='restore';
        ticket=ui.ticketCard(resolution,request.path,request.body,{receiptPrefix:'VD',allowPhoto:false,
          onBusy(value){busy=value;document.getElementById('sign-out').disabled=value;render();},
          onRecorded(result){
            const left=result.shipment_remaining;
            if(left)ui.el('p',ui.t(left.message,left.message_es),resolution).setAttribute('role','status');
            load();
          }});
        resolution.scrollIntoView({block:'start',behavior:'smooth'});
      };
    }
    // "No supplier lot number found" opens no task (B09): if the number turns up later, Arturo or Michael enter it here.
    if(ui.session.token&&FLDashboard.writesEnabled&&receipt.action==='receive'&&state.state==='recorded'&&['arturo','michael'].includes(String(ui.session.actor?.name||'').toLowerCase()))
      for(const lot of (receipt.lots||[]).filter(l=>l.identity_status==='unidentified')){
        const form=ui.el('form',undefined,card);form.className='fields';form.dataset.flWriteUi='';form.dataset.supplierLotLater=lot.id;
        ui.el('p',ui.t('Found the supplier’s lot number for lot '+lot.lot_code+' later? Enter it here.','¿Encontraste después el número de lote del proveedor para el lote '+lot.lot_code+'? Escríbelo aquí.'),form);
        const label=ui.el('label',ui.t('Supplier lot number','Número de lote del proveedor'),form),code=ui.el('input',undefined,label);code.name='supplier_lot_code';code.required=true;code.maxLength=200;code.disabled=busy;
        const go=ui.el('button',ui.t('Review the number','Revisar el número'),form);go.type='submit';go.disabled=busy;
        form.onsubmit=event=>{event.preventDefault();if(busy||!code.value.trim())return;
          ticket?.invalidate();resolution.replaceChildren();
          ticket=ui.ticketCard(resolution,'/lots/'+lot.id+'/supplier-lot/prepare',{supplier_lot_code:code.value.trim(),reason_code:'data_entry_error',note:'Supplier lot number found after receiving',client_source:'dashboard'},{receiptPrefix:'LOT',allowPhoto:false,
            onBusy(value){busy=value;document.getElementById('sign-out').disabled=value;render();},onRecorded(){load();}});
          resolution.scrollIntoView({block:'start',behavior:'smooth'});};
      }
    const link=ui.el('a',ui.t('Open exceptions','Ver excepciones'),card);link.dataset.flWriteUi='';link.href=FLReceipts.page('exceptions.html',{receipt:receipt.receipt_number});
  }
  async function today({background=false}={}){
    const current=++generation;receipt=null;missing=false;content.replaceChildren();
    const title=document.querySelector('main h1');if(title){title.dataset.en="Today's entries";title.dataset.es='Entradas de hoy';title.textContent=ui.t("Today's entries",'Entradas de hoy');}
    const card=ui.el('section',undefined,content);card.className='panel';card.dataset.todayEntries='';
    ui.el('p',ui.t("Loading today's entries…",'Cargando las entradas de hoy…'),card);
    try{
      const date=new Intl.DateTimeFormat('en-CA',{timeZone:'America/New_York',year:'numeric',month:'2-digit',day:'2-digit'}).format(new Date());
      const rows=[];let offset=0;
      for(;;){const result=await ui.request('/receipts?'+new URLSearchParams({date,summary:'true',limit:'500',offset:String(offset)}),undefined,{read:true,background});if(current!==generation)return;rows.push(...(result.receipts||[]));if(!result.has_more)break;const next=result.next_offset;if(!Number.isSafeInteger(next)||next<=offset)throw Error(ui.t('Could not load the next page. Try again.','No se pudo cargar la siguiente página. Inténtalo de nuevo.'));offset=next;}
      card.replaceChildren();document.getElementById('notice').hidden=true;
      ui.el('h2',ui.t("Today's entries",'Entradas de hoy'),card);
      const actor=ui.session.actor,own=rows.filter(row=>actor&&(String(row.actor?.id||row.actor_id||'')===String(actor.id)||((row.actor?.name||row.actor_name||row.actor)===actor.name))).length;
      ui.el('p',ui.t('Your entries: '+own+' · Team entries: '+rows.length,'Tus entradas: '+own+' · Entradas del equipo: '+rows.length),card);
      if(!rows.length)ui.el('p',ui.t('No entries recorded today.','No hay entradas registradas hoy.'),card);
      rows.sort((a,b)=>new Date(b.entered_at||b.happened_at)-new Date(a.entered_at||a.happened_at));
      for(const row of rows){const item=ui.el('article',undefined,card);item.className='today-entry';const link=ui.el('a',row.receipt_number,item);link.href=FLReceipts.link(row.receipt_number);ui.el('p',ui.plantTime(row.entered_at||row.happened_at,ui.lang),item);const person=typeof row.actor==='string'?row.actor:row.actor?.name||row.actor_name;if(person)ui.el('p',person,item);const draft=row.draft||{},names={receive:['Received','Recibido'],make:['Made','Producido'],pack:['Packed','Empacado'],adjust:['Adjusted','Ajustado'],found:['Found inventory','Inventario encontrado'],ship_order:['Shipped order','Pedido enviado'],ship_standalone:['Shipped','Enviado'],ship_bulk:['Shipped','Enviado'],create_order:['New order','Pedido nuevo'],create_customer:['New customer','Cliente nuevo'],create_expected_receipt:['Expected delivery','Entrega esperada'],void:['Voided entry','Entrada anulada']};const action=names[row.action]||['Entry recorded','Entrada registrada'];const subject=draft.product_name||draft.target_product||draft.customer?.name||(typeof draft.customer==='string'?draft.customer:'')||draft.product;const summary=ui.lang==='es'?(row.summary_es||draft.summary_es||row.summary||draft.summary):(row.summary||draft.summary||row.summary_es||draft.summary_es);ui.el('p',summary||ui.t(...action)+(typeof subject==='string'?' · '+subject:''),item);if(['voided','partially_voided'].includes(row.effective_status)){const state=ui.el('p',row.effective_status==='voided'?ui.t('VOIDED — no longer counts in stock.','ANULADO — ya no cuenta en el inventario.'):ui.t('PARTLY VOIDED','ANULADO EN PARTE'),item);state.className='voided';}if(row.owner_press){const p=ui.el('p',ui.t(ui.pressText(row.owner_press,'en'),ui.pressText(row.owner_press,'es')),item);p.className='press-line';p.dataset.ownerPress=row.owner_press.pressed_by||'not_recorded';}if(row.on_hold_lots?.length){const codes=row.on_hold_lots.join(', '),hold=ui.el('p',ui.t('ON HOLD — lot '+codes+' cannot ship until Michael releases it.','RETENIDO — el lote '+codes+' no se puede enviar hasta que Michael lo libere.'),item);hold.className='notice bad';hold.dataset.onHold='';}}
    }catch(error){if(current!==generation)return;card.replaceChildren();ui.el('p',error.message||String(error),card);const retry=ui.el('button',ui.t('Try again','Intentar de nuevo'),card);retry.type='button';retry.onclick=()=>today();}
  }
  // Which BOL photos the receiving Form holds for this receipt. Asked quietly after the receipt is shown;
  // when the answer is no (not signed in as a person, nothing linked, not switched on) there is simply no button.
  // Factory Ledger's own delivery photo comes first: with one, the Form's photo is not asked for or shown.
  async function loadBolPhotos(current){
    if(!receipt||receipt.action!=='receive'||!receipt.receipt_number)return;
    if((receipt.attachments||receipt.response?.attachments||[]).some(photo=>['bol','lot_tag','truck_photo'].includes(photo?.kind)))return;
    try{const result=await ui.request('/receipts/'+encodeURIComponent(receipt.receipt_number)+'/bol-photos',undefined,{read:true,background:true});
      if(current!==generation||!receipt)return;bolPhotos=Array.isArray(result?.photos)?result.photos:[];if(bolPhotos.length)render();
    }catch(error){bolPhotos=[];}
  }
  async function load({background=false}={}){
    if(initial.get('view')==='today')return today({background});
    const current=++generation,number=new URLSearchParams(location.search).get('number');
    if(!number){ui.notice(ui.t('Enter a Receipt # above.','Ingresa un número de recibo arriba.'),'notice');return;}
    try{try{stockRules=!!(await ui.request('/entry/lots?rules_only=true',undefined,{read:true,background:true})).no_stock_by_hand;}catch(_){}const data=await ui.request('/receipts/'+encodeURIComponent(number),undefined,{read:true,background});
      if(current!==generation)return;receipt=data;missing=false;bolPhotos=[];document.getElementById('notice').hidden=true;render();loadBolPhotos(current);
    }catch(error){if(current!==generation)return;receipt=null;content.replaceChildren();
      missing=error.status===404&&error.result?.detail?.error_code==='RECEIPT_NOT_FOUND';
      if(missing)ui.notice(ui.t('No receipt with this number. Check the number or look in Today’s entries.','No hay recibo con este número. Revisa el número o busca en las entradas de hoy.'),'neutral');
      else if(error.accessUnavailable){ui.notice(error.message,'neutral');FLDashboard.renderAccess(document.getElementById('notice'),load,ui.lang);}
      else ui.notice(error.message,'neutral');
    }
  }
  function authChanged(){ticket?.invalidate();ticket=null;resolution.replaceChildren();receipt=null;bolPhotos=[];content.replaceChildren();load();}
  window.addEventListener('ledger-language',()=>{if(!receipt&&!missing)load();render();ui.relabel();ui.translate();if(missing)ui.notice(ui.t('No receipt with this number. Check the number or look in Today’s entries.','No hay recibo con este número. Revisa el número o busca en las entradas de hoy.'),'neutral');});
  window.addEventListener('ledger-auth',authChanged);window.addEventListener('ledger-signout',authChanged);load({background:true});
})();
