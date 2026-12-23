/* The draft is FL's response; the browser never calculates permission or stock rules. */
(function(root){
  const ui=root.FLLedger;
  // Commit failures where FL wants a fresh draft; the Make screen re-checks with the entries kept.
  const STALE=['TICKET_EXPIRED','TICKET_STALE','TICKET_NOT_COMMITTABLE','INPUT_PLAN_CHANGED','LOT_IDENTITY_CHANGED','LOT_CODE_TAKEN','DRAFT_BLOCKED'];
  // Every recorded screen ends with a way home, placed after the page's own "Another …" button.
  ui.dashboardLink=function(host){if(!host||host.querySelector?.('[data-fl-dashboard]'))return null;const a=ui.el('a',ui.t('Back to dashboard','Volver al panel'),host);a.className='nav-button';a.dataset.flDashboard='';a.href=root.FLReceipts?root.FLReceipts.page('index.html'):'index.html';return a;};
  ui.ticketCard=function(host,path,payload,{onRecorded=()=>{},onPrepared=()=>{},onFailure=()=>{},onBusy=()=>{},onEdit=null,onCancel=null,onNewLot=()=>{},onAttachment=()=>{},initialAttachment=null,initialPhoto=null,photoKind='correction_photo',receiptPrefix=null,deliveryLine=null,allowPhoto=true,initialConfirmations=[]}={}){
    allowPhoto=allowPhoto&&!['/make/prepare','/pack/prepare'].includes(path);
    if(!allowPhoto)initialAttachment=null;
    if(path==='/receive/prepare')photoKind=['bol','lot_tag'].includes(initialAttachment?.kind)?initialAttachment.kind:['bol','lot_tag'].includes(photoKind)?photoKind:'lot_tag';
    let prepared=null,busy=false,finished=false,locked=false,attachment=initialAttachment,photoFile=initialPhoto,uploading=false,confirmations=[...initialConfirmations],lastLots=[],lastFormula=null,anchor=null,formulaApi=null,statusBox=null,held=false,recordBar=null,expiryLine=null,syncPhotoBoxes=()=>{};
    const make=path==='/make/prepare',pack=path==='/pack/prepare';
    // A warning FL does not need a tick for is a note. On Pack a shortage keeps its box.
    // Wrong-lot corrections (118): plain notes; none needs a tick and none stops the entry.
    const noteOnly=w=>w.requires_ack===false&&(w.code==='VOID_LATER_ENTRIES'||w.code==='SHIP_OTHERS_RECORDED'||w.code==='SHIP_NOT_AS_PALLETS'||w.code==='SHIP_LOTS_OLDEST_FIRST'||make||String(w.code||'').startsWith('WRONG_LOT_')||(pack&&w.code!=='WILL_CREATE_SHORTAGE'));
    // Issue 490 item 8: a new order (typed in Office, or approved from an uploaded customer PO) shows its
    // order number (SO-...) on the same line as the receipt number (ORD-...). FL's answer already
    // carries it; nothing is stored or asked again, and no other entry type shows it.
    function orderNumber(line,result){if(!['/sales/orders/prepare','/sales/orders/extract/approve/prepare'].includes(path)||typeof result?.order_number!=='string'||!result.order_number)return;
      const also=ui.el('span',ui.t(' · Order number ',' · Número de pedido '),line);also.dataset.orderNumber='';ui.el('strong',result.order_number,also);}
    // Make: one status line at the top of the draft that never leaves doubt whether it was recorded.
    // A Make held for the owner's kosher approval is SAVED: say so plainly, hide the Record
    // bar and show the hold's own deadline (7 days), not the 30-minute draft expiry.
    function waitingForOwner(expiresAt){held=true;status('held',"Saved. Waiting for Michael's approval. Nothing more for you to do.",'Guardado. Espera la aprobación de Michael. No tienes que hacer nada más.',expiresAt?box=>{const p=ui.el('p',ui.t('Michael can approve it until '+ui.plantTime(expiresAt,'en')+'.','Michael puede aprobarla hasta el '+ui.plantTime(expiresAt,'es')+'.'),box);p.dataset.holdExpires='';}:null);syncHeld();}
    function syncHeld(){if(!held)return;if(recordBar)recordBar.hidden=true;if(expiryLine)expiryLine.hidden=true;}
    function status(kind,en,es,extra){if(!statusBox||(statusBox.parentNode??statusBox.parent)!==card){statusBox=ui.el('div');statusBox.setAttribute('role','status');statusBox.dataset.entryStatus='';card.prepend?card.prepend(statusBox):card.append(statusBox);}
      statusBox.className='entry-status '+kind;statusBox.dataset.entryStatus=kind;statusBox.replaceChildren();ui.el('strong',ui.t(en,es),statusBox);if(extra)extra(statusBox);statusBox.scrollIntoView?.({block:'nearest'});}
    function codeOf(error){const d=error?.result?.detail||error?.result||{};return d.error_code||d.code||'';}
    function receiptLink(number){return box=>{const a=ui.el('a',number,box);a.href=FLReceipts.link(number);};}
    const card=ui.el('section',undefined,host);card.className='panel';
    const cancellingPurchase=/^\/expected-receipts\/\d+\/cancel\/prepare$/.test(path);
    const productOnly=()=>prepared?.draft?.single_product===true;
    function editButton(){const cancel=ui.el('button',cancellingPurchase?
      (productOnly()?ui.t('Go back, keep the product','Volver y conservar el producto'):ui.t('Go back, keep the order','Volver y conservar el pedido')):
      ui.t('Cancel','Cancelar'),card);cancel.type='button';cancel.className='secondary';cancel.onclick=()=>{if(busy||uploading||finished)return;finished=true;card.remove();document.getElementById('notice').hidden=true;if(onCancel)onCancel();else if(onEdit)onEdit();};if(onEdit){const edit=ui.el('button',ui.t('Edit entry','Editar entrada'),card);edit.type='button';edit.onclick=()=>{if(!busy&&!uploading&&!finished)onEdit();};}}
    function failure(error){ui.failure(error);onFailure(error);}
    function invalidate(){finished=true;card.replaceChildren();ui.el('p',ui.t('Draft cleared. Prepare again after signing in.','Borrador borrado. Prepara de nuevo tras iniciar sesión.'),card);}
    window.addEventListener('ledger-signout',invalidate,{once:true});
    async function prepare({refresh=false,failed}={}){if(busy||finished)return;busy=true;
      // refresh: an edited Make draft stays on screen (dimmed) while FL re-checks it.
      if(refresh){card.setAttribute('aria-busy','true');card.classList?.add('updating');}else{card.replaceChildren();ui.el('p',ui.t('Preparing…','Preparando…'),card);}
      try{const next=await ui.request(path,{...payload,...(confirmations.length?{lot_confirmations:confirmations}:{})});if(finished)return;if(!next.ticket||!next.payload_hash||!next.draft)throw Error('FL could not load the draft. Check your entries and prepare it again. / FL no pudo cargar el borrador. Revisa los datos y vuelve a prepararlo.');prepared=next;document.getElementById('notice').hidden=true;render();keepInView();onPrepared(prepared);}
      catch(error){if(finished)return;if(codeOf(error)==='COUNT_MATCHES'){countMatches(error.result?.detail||{});return;}
        const lotRefusal=newLotRefusals(error.result)[0];if(lotRefusal){document.getElementById('notice').hidden=true;card.replaceChildren();editButton();newLot(lotRefusal);return;}
       if(make)onFailure(error);else failure(error);if(refresh){anchor=null;failed?.();if(make)status('bad','NOT RECORDED — the check did not finish: '+ui.errorText(error.result||{detail:{message:error.message}},'en')+' Your lots and pounds are kept; try again.','NO REGISTRADO — la verificación no terminó: '+ui.errorText(error.result||{detail:{message:error.message}},'es')+' Tus lotes y libras se conservan; intenta de nuevo.');return;}card.replaceChildren();
        if(make)status('bad','NOT RECORDED — FL could not prepare the draft: '+(error.transport?error.message:ui.errorText(error.result||{detail:{message:error.message}},'en'))+' Your entries are kept.','NO REGISTRADO — FL no pudo preparar el borrador: '+(error.transport?error.message:ui.errorText(error.result||{detail:{message:error.message}},'es'))+' Tus datos se conservan.');
        const retry=ui.el('button',ui.t('Try prepare again','Preparar de nuevo'),card);retry.type='button';retry.onclick=()=>prepare();editButton();}finally{busy=false;if(refresh){card.setAttribute('aria-busy','false');card.classList?.remove('updating');}}}
    // 116: the counted amount equals the books. Nothing to post; the count itself is kept.
    function countMatches(detail){card.replaceChildren();const key=root.crypto?.randomUUID?.()||'ct-'+Date.now().toString(36)+'-'+Math.random().toString(36).slice(2,12);
      ui.el('h2',ui.t('The count matches FL','El conteo coincide con FL'),card);countLines({expected_lb:detail.expected_lb,counted_lb:detail.counted_lb,difference_lb:0});
      ui.el('p',ui.t('No stock changes. Record it so FL knows this lot was counted.','El inventario no cambia. Regístralo para que FL sepa que este lote se contó.'),card);
      const save=ui.el('button',ui.t('Record the count','Registrar el conteo'),card);save.type='button';save.className='primary';save.dataset.recordCount='';
      save.onclick=async()=>{if(busy||finished)return;busy=true;save.disabled=true;onBusy(true);
        try{await ui.request('/stock-counts',{lot_id:payload.lot_id,counted_lb:payload.counted_lb,movements:detail.movements,...(payload.occurred_at?{occurred_at:payload.occurred_at}:{}),client_request_id:key,client_source:'dashboard'});
          if(finished)return;finished=true;card.replaceChildren();document.getElementById('notice').hidden=true;ui.el('h2',ui.t('Count recorded','Conteo registrado'),card);ui.el('p',ui.t('It matches FL. No stock changed.','Coincide con FL. El inventario no cambió.'),card);onBusy(false);onRecorded({});}
        catch(error){if(finished)return;onBusy(false);failure(error);if(codeOf(error)==='COUNT_BOOK_CHANGED'||codeOf(error)==='COUNT_STOCK_MOVED')save.hidden=true;else save.disabled=false;}finally{busy=false;}};
      editButton();}
    function countLines(count){const list=ui.el('dl',undefined,card);list.dataset.count='';
      for(const [en,es,value] of [['FL expected','FL esperaba',count.expected_lb],['Counted','Contado',count.counted_lb],['Difference','Diferencia',count.difference_lb]]){ui.el('dt',ui.t(en,es),list);ui.el('dd',(en==='Difference'&&Number(value)>0?'+':'')+ui.formatNumber(Number(value))+' lb',list);}}
    function keepInView(){if(!anchor)return;const box=[...(card.querySelectorAll?.('.formula-ingredient')||[])].find(b=>b.dataset.productId===anchor.id),top=box?.getBoundingClientRect?.().top;if(top!=null&&anchor.top!=null)root.scrollBy?.(0,top-anchor.top);anchor=null;}
    // Kosher oats guard (migration 101): a refused pick can be overridden with a typed reason by a named
    // person. FL records who and why, emails the owner and marks the batch; the browser decides nothing.
    function kosherOverride(blocker){const box=ui.el('div',undefined,card);box.className='kosher-override';box.dataset.kosherOverrideFor=blocker.code||'';
      const open=ui.el('button',ui.t('Override','Excepción'),box);open.type='button';open.className='secondary';open.dataset.kosherOverrideOpen='';
      const form=ui.el('div',undefined,box);form.hidden=true;
      const label=ui.el('label',ui.t('Why is this override needed? (required — Michael is emailed)','¿Por qué se necesita esta excepción? (obligatorio — se avisa a Michael por correo)'),form);
      const reason=ui.el('textarea',undefined,label);reason.rows=2;reason.maxLength=1000;reason.dataset.kosherOverrideReason='';
      const go=ui.el('button',ui.t('Override and check again','Aplicar excepción y verificar'),form);go.type='button';go.className='primary';go.disabled=true;go.dataset.kosherOverrideApply='';
      reason.oninput=()=>{go.disabled=reason.value.trim().length<5;};
      open.onclick=()=>{form.hidden=false;open.hidden=true;reason.focus?.();};
      go.onclick=()=>{const typed=reason.value.trim();if(typed.length<5||busy||finished||uploading)return;payload.kosher_override={reason:typed};prepare(make?{refresh:true}:{});};}
    // Receiving Oats (migration 103): FL asks Regular or Yoshon; nothing is pre-selected.
    // Owner rule (2026-12-14): the bill of lading decides. The hint sits right above the two buttons.
    function oatsKind(blocker){const hint=ui.el('p',ui.t('Bill of lading says Kosher or Yoshon: choose Yoshon. Says neither: choose Regular.','El BOL dice Kosher o Yoshon: elige Yoshon. No dice ninguno: elige Regular.'),card);hint.className='muted';hint.dataset.oatsKindHint='';
      const box=ui.el('div',undefined,card);box.className='oats-kind-choice';box.dataset.oatsKind='';
      blocker.choices.forEach(choice=>{const b=ui.el('button',ui.t(choice.label,choice.label_es||choice.label),box);b.type='button';b.className='primary';b.dataset.oatsKindValue=choice.value;
        b.onclick=()=>{if(busy||finished||uploading)return;payload.oats_kind=choice.value;prepare();};});}
    // A delivery refused because of its FL lot code (receive_new_lot.py): the same delivery again without that
    // code. Everything else, also what was chosen or attached on this draft, stays. It only makes a new draft.
    const newLotRefusals=result=>path!=='/receive/prepare'?[]:[result?.detail,...(result?.detail?.blockers||[]),...(result?.blockers||[])].filter(b=>b?.receive_as_new_lot);
    function newLot(blocker){const p=ui.el('p',ui.t(ui.text(blocker,'en'),ui.text(blocker,'es')),card);p.className='bad';p.dataset.blocker=blocker.error_code||blocker.code||'';newLotButton();}
    function newLotButton(){const b=ui.el('button',ui.t('Receive as a new lot','Recibir como lote nuevo'),card);b.type='button';b.className='primary';b.dataset.receiveNewLot='';
      b.onclick=()=>{if(busy||finished||uploading)return;delete payload.lot_code;onNewLot();prepare();};}
    function render(){card.replaceChildren();statusBox=null;held=false;recordBar=null;expiryLine=null;
      if(make){const done=prepared.draft.already_recorded;if(done?.receipt_number&&done.status==='committed')status('good','Already RECORDED as '+done.receipt_number+'. Nothing new will be recorded.','Ya REGISTRADO como '+done.receipt_number+'. No se registrará nada nuevo.',receiptLink(done.receipt_number));else if(done?.status==='awaiting_approval')waitingForOwner(done.hold_expires_at);else status('draft','NOT RECORDED YET — this is a draft. Inventory changes only when you tap Record.','AÚN NO REGISTRADO — esto es un borrador. El inventario cambia solo cuando tocas Registrar.');}
      editButton();ui.el('h2',cancellingPurchase?ui.t('Review cancellation','Revisar cancelación'):ui.t('Draft — review before recording','Borrador — revisa antes de registrar'),card);ui.el('p',ui.t('Recording as '+(prepared.actor?.name||prepared.draft.actor?.name||'—'),'Registrando como '+(prepared.actor?.name||prepared.draft.actor?.name||'—')),card);expiryLine=ui.el('p',ui.t('Expires: '+ui.plantTime(prepared.expires_at,'en'),'Vence: '+ui.plantTime(prepared.expires_at,'es')),card);expiryLine.dataset.draftExpires='';
      if(prepared.draft.count)countLines(prepared.draft.count);
      ui.wrongLotSides?.(card,prepared.draft,true);
      const view=ui.el('div',undefined,card);view.className='draft-data';if(cancellingPurchase && prepared.can_commit && typeof prepared.draft.single_product!=='boolean'){
        ui.el('p',ui.t('Refresh before cancelling.','Actualiza antes de cancelar.'),view);return;
      }
      view.innerHTML=path==='/make/prepare'?ui.makeDraftHtml(prepared.draft,root.matchMedia?.('(max-width: 520px)').matches!==false):ui.draftHtml(prepared.draft);
      // Make (phone): FL's own warnings already name each short lot; a warning that needs
      // no tick is shown as a note, never as a checkbox (commit checks only requires_ack).
      if(make && prepared.draft.unstaged_lots?.length)ui.el("p",ui.t("Nothing staged for ","Nada preparado para ")+prepared.draft.unstaged_lots.join(", "),card);
      const serverShortage=(prepared.warnings||[]).some(w=>w.code==='WILL_CREATE_SHORTAGE');
      if(make&&!serverShortage)for(const shortage of prepared.draft.shortages||[]){
        const name=shortage.product_name||ui.t('this ingredient','este ingrediente'),amount=ui.formatNumber(shortage.on_hand_lb??shortage.available_lb??0);
        const warning=ui.el('p',ui.t('Only '+amount+' lb of '+name+' on hand — this will be recorded as a shortage.','Solo hay '+amount+' lb de '+name+' — se registrará como un faltante.'),card);warning.className='notice';warning.dataset.shortageWarning='';
      }
      const ack=[];let evidenceDirty=false,ownerReason=null;
      // Issue 490 item 2: FL writes the "no photo yet" warning before it has seen the photo (the photo
      // goes with Record), so its box stayed beside "Photo attached". The box is not shown, and never
      // sent as ticked, while the draft holds the photo that warning asks for: on Ship any photo of the
      // signed paper; on Receive the BOL photo, or any photo with "No paperwork came". A lot-tag photo
      // where FL still wants the BOL keeps the box, because FL still opens a "photo missing" item.
      // Display only: FL never needs a tick for these two (requires_ack is false) and decides on the photo itself.
      const photoBoxes=[];
      // What counts is FL's own test, mirrored here: only an IMAGE is photo evidence (a PDF of the paper is
      // not, and FL would still refuse or open the item). Ship: ship_proof.py is_proof (kind bol or
      // signed_packing_slip, content type image/...). Receive: receive_matching.py _image and after_receive
      // (an image of kind bol; with "No paperwork came", any image). No content type on the answer = not an image.
      const isImage=()=>String(attachment?.content_type||'').startsWith('image/');
      const photoAnswers=code=>!!attachment&&isImage()&&(code==='SHIP_PROOF_REQUIRED'?['bol','signed_packing_slip'].includes(photoKind):code==='RECEIVE_PHOTO_REQUIRED'&&(photoKind==='bol'||!!String(payload.no_paperwork_note||'').trim()));
      syncPhotoBoxes=()=>{for(const [label,input,code] of photoBoxes){const answered=photoAnswers(code);label.hidden=answered;if(answered)input.checked=false;}};
      const review=(prepared.warnings||[]).find(w=>w.code==='SHIP_OWNER_CONFIRM');
      if(review){
        const details=ui.el('p',ui.t(review.message,review.message_es),card);
        details.style.whiteSpace='pre-line';details.style.overflowWrap='anywhere';
        const label=ui.el('label',ui.t('Reason for this shipment correction (required)','Motivo de esta corrección del envío (obligatorio)'),card);
        ownerReason=ui.el('textarea',undefined,label);
        ownerReason.name='correction_reason';ownerReason.maxLength=2000;ownerReason.required=true;
        ownerReason.oninput=()=>syncRecord();
      }
      (prepared.warnings||[]).forEach(w=>{if(noteOnly(w)){const note=ui.el('p',ui.t(ui.text(w,'en'),ui.text(w,'es')),card);note.className='notice';note.dataset.warningInfo=w.code;if(w.code==='WILL_CREATE_SHORTAGE')note.dataset.shortageWarning='';if(w.code==='VOID_LATER_ENTRIES')ui.voidLaterLinks(card,w);return;}const label=ui.el('label',undefined,card);label.className='check notice';const input=ui.el('input',undefined,label);input.type='checkbox';input.dataset.warning=w.code;ui.el('span',w===review?ui.t('I confirm this change','Confirmo este cambio'):ui.t(ui.text(w,'en'),ui.text(w,'es')),label);if(w===review)input.onchange=()=>syncRecord();ack.push([input,w.code]);if(w.requires_ack===false&&['SHIP_PROOF_REQUIRED','RECEIVE_PHOTO_REQUIRED'].includes(w.code))photoBoxes.push([label,input,w.code]);});
      syncPhotoBoxes();
      // Formula Make: untapped lots are shown on each lot and counted next to Record, not as blockers.
      const tapLater=make&&prepared.draft.formula_entry,otherBlockers=held?[]:(prepared.blockers||[]).filter(b=>!(tapLater&&b.code==='LOT_NOT_CONFIRMED'));
      if(prepared.can_commit!==true&&(!tapLater||otherBlockers.length)){const state=ui.el('p',ui.t('NOT recorded. Fix the items below and prepare the draft again.','NO se registró. Corrige los puntos de abajo y vuelve a preparar el borrador.'),card);state.className='bad';}
      const blockers=otherBlockers;
      blockers.forEach(b=>{const p=ui.el('p',ui.t(ui.text(b,'en'),ui.text(b,'es')),card);p.className='bad';p.dataset.blocker=b.code||'';if(b.overridable)kosherOverride(b);if(Array.isArray(b.choices)&&b.code==='RECEIVE_OATS_KIND_REQUIRED')oatsKind(b);if(path==='/receive/prepare'&&b.receive_as_new_lot)newLotButton();
        // Card B69: the papers are printed again on the order or Pallets page; this button asks FL again and, when the papers are current, the draft can be recorded. Photo and entries are kept.
        // The ticket stays while FL checks: if FL refuses (a supplier lot number that no longer confirms, 132), the lot controls are still there to correct it.
        if(b.code==='PAPERS_CHANGED'){const again=ui.el('button',ui.t('I printed them again. Check again','Ya los imprimí. Verificar otra vez'),card);again.type='button';again.className='primary';again.dataset.papersAgain='';again.onclick=()=>prepare({refresh:true});}
        // Ship follows the pallets: the pallets are corrected on the Pallets page (or the quantity on the form, then Prepare); this asks FL again with the same entry.
        if(b.code==='SHIP_NOT_AS_PALLETS'){const again=ui.el('button',ui.t('I corrected the pallets. Check again','Ya corregí las tarimas. Verificar otra vez'),card);again.type='button';again.className='primary';again.dataset.palletsAgain='';again.onclick=()=>prepare({refresh:true});}
        // Issue 496: the pallets are short and "going out short" is not confirmed. It is confirmed on the order's Pallets page (opened beside this one, so the entry stays); this asks FL again with the same entry.
        if(b.code==='SHIP_SHORT_NOT_CONFIRMED'){if(prepared.draft?.order_id){const open=ui.el('a',ui.t('Open the Pallets page','Abrir la página de Tarimas'),card);open.href=FLReceipts.page('pallets.html',{order:prepared.draft.order_id});open.target='_blank';open.rel='noopener';open.className='secondary';open.dataset.shortPallets='';}
          const again=ui.el('button',ui.t('I confirmed it. Check again','Ya lo confirmé. Verificar otra vez'),card);again.type='button';again.className='primary';again.dataset.shortAgain='';again.onclick=()=>prepare({refresh:true});}});
      // Found Oats (migration 103) are recorded Regular; the draft says so (owner, 2026-12-09).
      const foundOats=prepared.draft.oats_found_notice;if(foundOats){const note=ui.el('p',ui.t(foundOats.message,foundOats.message_es||foundOats.message),card);note.className='notice';note.dataset.oatsFoundNotice='';}
      // Kosher oats guard (migration 101): an override FL accepted is shown on the draft, with a way back.
      const accepted=prepared.draft.kosher_override;if(accepted){const note=ui.el('p',ui.t(accepted.message,accepted.message_es||accepted.message),card);note.className='notice';note.dataset.kosherOverride='';
        const undo=ui.el('button',ui.t('Remove the override','Quitar la excepción'),card);undo.type='button';undo.className='secondary';undo.dataset.kosherOverrideRemove='';undo.onclick=()=>{if(busy||finished||uploading)return;delete payload.kosher_override;prepare(make?{refresh:true}:{});};}
      if(prepared.draft.input_plan?.length)lastLots=prepared.draft.input_plan;
      // Formula-driven Make: ingredient cards replace the per-lot rows (make-formula.js).
      if(prepared.draft.formula_entry){lastFormula=prepared.draft.formula_entry;const coconut=lastFormula.ingredients.find(i=>i.coconut);if(coconut)payload.coconut_product_id=coconut.product_id;}const formula=path==='/make/prepare'&&ui.formulaEntry?lastFormula:null;
      // The re-check button lives in the record bar (sticky on a phone) and shows once something changed.
      const actions=ui.el('div');recordBar=actions;actions.className=formula?'record-bar sticky':'record-bar';let updateHint=null;
      let record=null,pendingNote=null;
      formulaApi=formula?ui.formulaEntry(card,formula,{confirmations,checkHost:actions,changed:()=>syncRecord(),dirty:()=>{evidenceDirty=true;syncRecord();syncUpdate();},switchCoconut:(to,from,total,restore)=>{if(busy||finished||uploading||held)return restore();
        // One tap: FL drafts again with its suggested lot of the other coconut; every other card is kept as it is.
        const {lines,issue}=formulaApi.read();if(issue){restore();ui.failure(ui.problem(issue));return;}
        const ing=lastFormula.ingredients.find(i=>i.product_id===from),ids=ing.coconut.options.map(o=>o.product_id),mine=new Set([...ing.candidates,...(ing.unstocked_lots||[]),...ing.bags].map(c=>c.lot_id)),old={lines:payload.ingredient_lines,confirmations,wanted:payload.coconut_product_id};
        // A lot already tapped on another card stays that lot, even if its stock changed meanwhile.
        const keep=formulaApi.selections().filter(c=>!mine.has(c.lot_id));
        const next=(evidenceDirty||keep.length?lines:old.lines||[]).filter(l=>!ids.includes(l.ingredient_product_id));
        // What the worker entered stays. "Not used" keeps its reason. Changed pounds go on the oldest lot of the other
        // coconut that covers them (the rule FL uses), or on the lot FL would mark short when it has no stock.
        const mineLine=lines.find(l=>l.ingredient_product_id===from);
        if(mineLine&&!mineLine.bags.length)next.push({...mineLine,ingredient_product_id:to});
        else if(Math.abs(total-ing.standard_lb)>0.005){const stocked=ing.candidates.filter(c=>c.product_id===to),lot=(stocked.find(c=>c.available_lb>=total)||stocked[0])?.lot_id??ing.coconut.options.find(o=>o.product_id===to)?.short_lot_id;if(lot)next.push({ingredient_product_id:to,bags:[{lot_id:lot,quantity_lb:total}],reason_code:null,note:null});}
        payload.ingredient_lines=next;payload.coconut_product_id=to;confirmations=keep;
        const box=[...(card.querySelectorAll?.('.formula-ingredient')||[])].find(n=>n.dataset.productId===String(from));anchor=box?{id:String(to),top:box.getBoundingClientRect?.().top}:null;
        prepare({refresh:true,failed(){payload.ingredient_lines=old.lines;confirmations=old.confirmations;if(old.wanted===undefined)delete payload.coconut_product_id;else payload.coconut_product_id=old.wanted;restore();}});},update:(lines,next)=>{if(busy||finished||uploading)return;payload.ingredient_lines=lines;confirmations=next;const at=formulaApi.anchor();anchor=at?{id:at.dataset.productId,top:at.getBoundingClientRect?.().top}:null;prepare({refresh:true});}}):null;
      for (const ing of formula?.ingredients || []) {
        if (held) continue;
        const used = payload.substitutions?.find(s=>s.note==='Confirmed from staging' && s.substitute_product_id===ing.product_id);
        if (used) {
          const undo=ui.el('button',ui.t('Undo substitution of '+ing.product_name,'Deshacer sustitución de '+ing.product_name),card);
          undo.type='button';
          undo.onclick=()=>{
            if(busy||finished||uploading)return;
            const old={lines:payload.ingredient_lines,swaps:payload.substitutions,confirmations};
            const current=formulaApi.read();
            payload.ingredient_lines=current.lines.filter(l=>l.ingredient_product_id!==ing.product_id);
            payload.substitutions=old.swaps.filter(s=>s!==used);
            const kept=new Set(payload.ingredient_lines.flatMap(l=>l.bags.map(b=>b.lot_id)));
            confirmations=current.confirmations.filter(c=>kept.has(c.lot_id));
            prepare({refresh:true,failed(){
              payload.ingredient_lines=old.lines;payload.substitutions=old.swaps;confirmations=old.confirmations;
            }});
          };
        }
        if (!ing.other_staged_lots?.length) continue;
        const group = ui.el('details',undefined,card);
        ui.el('summary',ui.t(ing.product_name+' is not staged. Did you use something else?',
          ing.product_name+' no está preparado. ¿Usaste otra cosa?'),group);
        const label = ui.el('label',ui.t('Other staged lots','Otros lotes preparados'),group);
        const select = ui.el('select',undefined,label);
        ui.el('option',ui.t('Keep recipe','Conservar receta'),select).value='';
        for(const lot of ing.other_staged_lots)
          ui.el('option',lot.name+' · '+lot.lot_code+' · '+lot.staged_lb+' lb',select).value=lot.lot_id;
        const confirm=ui.el('button',ui.t('Confirm substitution','Confirmar sustitución'),group);
        confirm.type='button';
        confirm.onclick=()=>{
          if(busy||finished||uploading||!select.value)return;
          const lot=ing.other_staged_lots.find(r=>r.lot_id===Number(select.value));
          const {lines,confirmations:chosen,issue}=formulaApi.read();
          if(issue){ui.failure(ui.problem(issue));return;}
          const old={lines:payload.ingredient_lines,swaps:payload.substitutions,confirmations};
          payload.ingredient_lines=lines.filter(l=>l.ingredient_product_id!==ing.product_id);
          const kept=new Set(payload.ingredient_lines.flatMap(l=>l.bags.map(b=>b.lot_id)));
          confirmations=chosen.filter(c=>kept.has(c.lot_id));
          payload.substitutions=[...(old.swaps||[]),{ingredient_product_id:ing.product_id,
            substitute_product_id:lot.product_id,lot_id:lot.lot_id,reason_code:'substituted',
            note:'Confirmed from staging'}];
          prepare({refresh:true,failed(){
            payload.ingredient_lines=old.lines;payload.substitutions=old.swaps;confirmations=old.confirmations;
          }});
        };
      }
      function syncUpdate(){if(!formulaApi)return;formulaApi.check.hidden=!evidenceDirty;formulaApi.check.disabled=formulaApi.invalid()>0;formulaApi.check.className=evidenceDirty?'primary':'secondary';if(updateHint)updateHint.hidden=!evidenceDirty;}
      // Formula Make: unconfirmed lots are tapped on this screen and sent with Record, so
      // "lots not confirmed" is the only draft blocker the browser may clear (FL re-checks).
      function committable(){if(locked||(formulaApi&&formulaApi.invalid()>0))return false;if(prepared.can_commit===true)return true;if(!formulaApi||evidenceDirty||prepared.draft.already_recorded)return false;return (prepared.blockers||[]).every(b=>b.code==='LOT_NOT_CONFIRMED')&&formulaApi.pending()===0;}
      function syncRecord(){if(formulaApi)formulaApi.check.disabled=formulaApi.invalid()>0;if(!record)return;record.disabled=finished||uploading||evidenceDirty||!committable()||!!(ownerReason&&(!ownerReason.value.trim()||!ack.find(([,code])=>code===review.code)[0].checked));
        if(pendingNote){const bad=formulaApi?formulaApi.invalid():0,n=formulaApi?formulaApi.pending():0;pendingNote.hidden=!bad&&(!n||evidenceDirty);pendingNote.className=bad?'bad':'muted';
          if(bad)ui.setText(pendingNote,ui.t('Record is off: '+bad+(bad===1?' amount is':' amounts are')+' negative. Fix '+(bad===1?'it':'them')+' first.','Registrar está apagado: '+bad+(bad===1?' cantidad es negativa':' cantidades son negativas')+'. Corrígelas primero.'));
          else ui.setText(pendingNote,ui.t(n+(n===1?' lot still needs a tap':' lots still need a tap')+' before Record.',(n===1?'Falta tocar 1 lote':'Falta tocar '+n+' lotes')+' antes de Registrar.'));}}
      const lots=new Map(formula?[]:lastLots.map(l=>[l.lot_id,l]));const inputs=[];
      lots.forEach(lot=>{const field=ui.el('fieldset',undefined,card);field.className='lot-confirmation-row';field.dataset.productId=lot.product_id;
        ui.el('legend',ui.t('Confirm physical lot: '+(lot.product_name?lot.product_name+' · ':'')+lot.lot_code,'Confirma lote físico: '+(lot.product_name?lot.product_name+' · ':'')+lot.lot_code),field);
        const controls=ui.el('div',undefined,field);controls.className='lot-confirmation-controls';
        const label=ui.el('label',ui.t('Confirmation method','Método de confirmación'),controls),method=ui.el('select',undefined,label);
        [['last4',ui.t('Last 4 characters (include hyphen)','Últimos 4 caracteres (incluye guion)')],['full_code',ui.t('Full code','Código completo')],['pallet',ui.t('Pallet — full code, moved to production','Palé — código completo, movido a producción')],
          // 132: only when the draft says this lot is one supplier lot and no other lot of the product carries its number.
          ...(lot.supplier_lot_confirm===true?[['supplier_lot',ui.t('Supplier lot number on the bag','Número de lote del proveedor en la bolsa')]]:[])].forEach(([v,t])=>{const o=ui.el('option',t,method);o.value=v;});
        const label2=ui.el('label',undefined,controls),prompt=ui.el('span',undefined,label2),value=ui.el('input',undefined,label2);value.autocomplete='off';const prev=confirmations.find(c=>c.lot_id===lot.lot_id);if(prev){method.value=prev.method;value.value=prev.value;}
        // 132: the words above the box follow the chosen way.
        const ask=()=>ui.setText(prompt,method.value==='supplier_lot'?ui.t('Type the supplier lot number from the bag','Escribe el número de lote del proveedor de la bolsa'):ui.t('Type the code from the lot label','Escribe el código de la etiqueta'));ask();
        const choices=ui.el('div',undefined,field);choices.className='lot-confirmation-choices';
        const input={lot,method,value,choices,read:()=>({lot_id:lot.lot_id,method:method.value,value:value.value})};inputs.push(input);
        for(const control of [method,value])control.oninput=()=>{ask();choices.replaceChildren();evidenceDirty=true;record.disabled=true;};
      });
      if(lots.size){const check=ui.el('button',ui.t('Check confirmations → new draft','Verificar confirmaciones → nuevo borrador'),card);check.type='button';check.onclick=async()=>{
        // Make bags (and their ambiguous last-4 check) live in make-formula.js; this list only sends typed codes.
        if(busy||finished||uploading)return;
        confirmations=inputs.map(input=>input.read());prepare();
      };}
      if(allowPhoto){
      let photoType=null;if(path==='/receive/prepare'){const kindLabel=ui.el('label',ui.t('Photo type','Tipo de foto'),card);photoType=ui.el('select',undefined,kindLabel);photoType.name='draft_photo_kind';for(const [value,en,es] of [['lot_tag','Label / lot tag','Etiqueta / etiqueta de lote'],['bol','BOL','BOL']]){const option=ui.el('option',ui.t(en,es),photoType);option.value=value;}photoType.value=photoKind;}
      const uploadLabel=ui.el('label',ui.t('Attach photo','Adjuntar foto'),card),photo=ui.el('input',undefined,uploadLabel);photo.type='file';photo.accept='image/jpeg,image/png,image/webp';photo.setAttribute('capture','environment');
      const uploadStatus=ui.el('p',attachment?ui.t('Photo attached','Foto adjunta'):'',card);
      async function uploadPhoto(file,kind,{retype=false}={}){if(!file||busy||finished||uploading)return;const previousKind=photoKind;uploading=true;photo.disabled=true;if(photoType)photoType.disabled=true;onBusy(true);record.disabled=true;ui.setText(uploadStatus,ui.t('Uploading photo…','Subiendo foto…'));try{const uploaded=await ui.upload(file,kind);if(finished)return;attachment=uploaded;photoFile=file;photoKind=kind;syncPhotoBoxes();onAttachment(attachment,photoFile);ui.setText(uploadStatus,ui.t('Photo attached','Foto adjunta'));}catch(error){if(!finished){if(retype){photoKind=previousKind;photoType.value=previousKind;ui.setText(uploadStatus,ui.t('Photo type was not changed. The attached photo keeps its previous type.','No se cambió el tipo de foto. La foto adjunta conserva su tipo anterior.'));}else ui.setText(uploadStatus,attachment?ui.t('Photo attached','Foto adjunta'):ui.t('Photo was not attached. Try again.','La foto no se adjuntó. Intenta de nuevo.'));failure(error);}}finally{uploading=false;photo.disabled=false;if(photoType)photoType.disabled=false;if(!finished)onBusy(false);record.disabled=busy||finished||evidenceDirty||prepared.can_commit!==true;}}
      if(photoType)photoType.onchange=()=>{if(busy||finished||uploading)return;if(attachment){if(photoFile)return uploadPhoto(photoFile,photoType.value,{retype:true});photoType.value=photoKind;ui.setText(uploadStatus,ui.t('Choose the photo again to change its type.','Elige la foto de nuevo para cambiar su tipo.'));return;}photoKind=photoType.value;};
      photo.onchange=()=>uploadPhoto(photo.files?.[0],photoType?.value||photoKind);
      }
      card.append(actions);if(formulaApi){pendingNote=ui.el('p','');pendingNote.className='muted';pendingNote.dataset.pendingLots='';actions.append(pendingNote);updateHint=ui.el('p',ui.t('You changed a lot or pounds. Check them first, then Record.','Cambiaste un lote o libras. Verifícalos primero y luego Registra.'));updateHint.className='muted';updateHint.dataset.updateHint='';actions.append(updateHint);}
      record=ui.el('button',cancellingPurchase?
        (productOnly()?ui.t('Cancel this product','Cancelar este producto'):ui.t('Cancel this order','Cancelar este pedido')):
        ui.t('Record','Registrar'),actions);record.type='button';record.className='primary';syncRecord();syncUpdate();syncHeld();
      if(deliveryLine){
        record.hidden=true;
        deliveryLine(()=>busy||finished||locked||record.disabled||!record.isConnected||!prepared?.can_commit?null:{
          ticket:prepared.ticket,payload_hash:prepared.payload_hash,
          acknowledged_warnings:ack.filter(([input])=>input.checked).map(([,code])=>code)
        });
      }
      record.onclick=async()=>{if(deliveryLine||busy||finished||locked||uploading||record.disabled)return;busy=true;onBusy(true);record.disabled=true;const body={payload_hash:prepared.payload_hash,acknowledged_warnings:ack.filter(([input])=>input.checked).map(([,code])=>code)};
        if(ownerReason)body.correction_reason=ownerReason.value.trim();
        if(formulaApi){body.lot_confirmations=formulaApi.selections();if(make)status('draft','Recording… do not close this page.','Registrando… no cierres esta página.');}
        if(attachment){if(path==='/receive/prepare'||photoKind==='bol')body.attachment_ids=[attachment.attachment_id];else body.attachment_id=attachment.attachment_id;}
        try{const result=await ui.request('/tickets/'+encodeURIComponent(prepared.ticket)+'/commit',body);if(finished)return;
          if(!ui.recorded(result)||(receiptPrefix&&!new RegExp('^'+receiptPrefix+'-\\d{6}-\\d{3,}$').test(result.receipt_number))){const isHeld=result.held||result.status==='awaiting_approval';
            if(make&&isHeld){locked=true;record.disabled=true;waitingForOwner(result.expires_at);return;}
            ui.notice(ui.t('NOT recorded — '+ui.errorText(result,'en'),'NO registrado — '+ui.errorText(result,'es')));if(make)status('bad','NOT RECORDED — '+ui.errorText(result,'en'),'NO REGISTRADO — '+ui.errorText(result,'es'));if(isHeld){finished=true;const a=ui.el('a',ui.t('Open owner approval queue','Ver cola de aprobación'),card);a.href=FLReceipts.page('exceptions.html');}return;}
          finished=true;formulaApi=null;document.getElementById('notice').hidden=true;card.replaceChildren();statusBox=null;if(make)status('good','RECORDED ✓ '+result.receipt_number+(result.replayed?' (FL had already saved it; nothing was recorded twice)':''),'REGISTRADO ✓ '+result.receipt_number+(result.replayed?' (FL ya lo tenía guardado; no se registró dos veces)':''));const tag=ui.el('div',undefined,card);tag.innerHTML=ui.receiveLotHtml(result);const p=ui.el('p',ui.t('Recorded — receipt ','Registrado — recibo '),card);p.className='good';const a=ui.el('a',result.receipt_number,p);a.href=FLReceipts.link(result.receipt_number);orderNumber(p,result);const substitutions=ui.el('div',undefined,card);substitutions.innerHTML=ui.autoSubstitutionsHtml(result.auto_substitutions);if(result.lot_hold?.on_hold){const hold=ui.el('p',ui.t('ON HOLD — '+result.lot_hold.message,'RETENIDO — '+(result.lot_hold.message_es||result.lot_hold.message)),card);hold.className='notice bad';hold.dataset.lotHold='';if(make)status('held','RECORDED ✓ '+result.receipt_number+' — ON HOLD: it cannot ship until Michael releases it.','REGISTRADO ✓ '+result.receipt_number+' — RETENIDO: no se puede enviar hasta que Michael lo libere.');}(result.warnings||[]).filter(w=>String(w?.code||'').startsWith('WRONG_LOT_')).forEach(w=>{const note=ui.el('p',ui.t(w.message,w.message_es||w.message),card);note.className='notice bad';note.dataset.recordedWarning=w.code;});onRecorded(result);ui.dashboardLink(host);
        }catch(error){const refusals=newLotRefusals(error.result);
          // Refused when saving (the lot changed since the draft): the same message and button, Record stays off.
          if(refusals.length){prepared={...prepared,can_commit:false,warnings:[],blockers:refusals};document.getElementById('notice').hidden=true;render();card.scrollIntoView?.({block:'start'});}
          // Refused when saving because a printed paper changed (card B69): FL's words stand on the ticket with the
          // "Check again" button they name, so the same entry goes on after the reprint. Nothing was recorded.
          else if(['PAPERS_CHANGED','SHIP_NOT_AS_PALLETS','SHIP_SHORT_NOT_CONFIRMED'].includes(codeOf(error))){const d=error.result?.detail||{};prepared={...prepared,can_commit:false,blockers:Array.isArray(d.blockers)&&d.blockers.length?d.blockers:[{code:codeOf(error),message:d.message,message_es:d.message_es,papers:d.papers}]};document.getElementById('notice').hidden=true;render();card.scrollIntoView?.({block:'start'});}
          else if(!make){failure(error);}else{onFailure(error);const code=codeOf(error),detail=error.result?.detail||{};
            if(error.transport)status('bad','NOT CONFIRMED — FL did not answer, so this Make may or may not be recorded. Tap Record again: FL will not record the same Make twice.','SIN CONFIRMAR — FL no respondió; esta producción puede o no estar registrada. Toca Registrar otra vez: FL no registrará la misma producción dos veces.');
            else if(code==='MAKE_ALREADY_RECORDED'){finished=true;formulaApi=null;status('good','Already RECORDED as '+(detail.receipt_number||'—')+'. Nothing new was recorded.','Ya REGISTRADO como '+(detail.receipt_number||'—')+'. No se registró nada nuevo.',detail.receipt_number?receiptLink(detail.receipt_number):null);onRecorded({receipt_number:detail.receipt_number,replayed:true});ui.dashboardLink(host);}
            else{const stale=STALE.includes(code)&&formulaApi;status('bad','NOT RECORDED — '+ui.errorText(error.result,'en')+' Your lots and pounds are kept.'+(stale?' Tap "Check again" for a fresh draft.':''),'NO REGISTRADO — '+ui.errorText(error.result,'es')+' Tus lotes y libras se conservan.'+(stale?' Toca "Verificar otra vez" para un borrador nuevo.':''),stale?box=>{const again=ui.el('button',ui.t('Check again (keeps my entries)','Verificar otra vez (conserva mis datos)'),box);again.type='button';again.className='primary';again.onclick=()=>{if(busy||finished)return;const {lines}=formulaApi.read();payload.ingredient_lines=lines;confirmations=formulaApi.selections();prepare({refresh:true});};}:null);}}
        }finally{busy=false;onBusy(false);if(!finished)syncRecord();else record.disabled=true;}};
    }
    // Make: what the worker entered on the draft, so "Edit entry" + Prepare keeps it (entry.js).
    function entries(){return formulaApi?{...formulaApi.read(),stagedSwaps:payload.substitutions?.filter(s=>s.note==='Confirmed from staging'),confirmations:formulaApi.selections(),coconut:formulaApi.coconut()}:null;}
    prepare();return {invalidate,entries,refresh:()=>prepare()};
  };
})(window);
