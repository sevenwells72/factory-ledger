/* Receive form: PO number, open order, paperwork photo (migration 111).
   Owner 2026-12-10/11: Arturo types the PO number from the BOL or picks one of the supplier's open
   orders ("None of these" saves it unmatched and Luz links it later); a BOL photo on every delivery,
   or "No paperwork came" with a photo of the pallet or label and a note. When the photo will not
   upload the delivery still saves and a "photo missing" item opens. FL decides; this only collects.
   Hidden until FL answers that PO matching is switched on. */
(function(root){
  'use strict';
  const MIN_NOTE=5;
  // Pure: what the form adds to the receive body, or a refusal {en,es} before anything is sent.
  function plan({on,po,pick,noPaperwork,note,photoWontUpload,attachment}){
    if(!on)return {};
    const body=photoWontUpload?{photo_wont_upload:true}:{};const typed=String(po||'').trim();if(typed)body.po_number=typed.slice(0,100);
    if(pick==='none')body.no_order_match=true;else if(pick)body.order_id=Number(pick);
    const image=attachment&&String(attachment.content_type||'image/').startsWith('image/');
    if(noPaperwork){const words=String(note||'').trim().replace(/\s+/g,' ');
      if(words.length<MIN_NOTE)throw {en:'"No paperwork came": type what happened (at least 5 characters).',es:'"No llegaron papeles": escribe qué pasó (al menos 5 caracteres).'};
      body.no_paperwork_note=words;
      if(!image&&!photoWontUpload)throw {en:'Attach a photo of the pallet or label, or tick "The photo will not upload".',es:'Adjunta una foto de la tarima o la etiqueta, o marca "La foto no sube".'};
      return body;}
    if(!(image&&attachment.kind==='bol')&&!photoWontUpload)throw {en:'Attach the BOL photo (Photo shows: BOL / delivery paperwork), choose "No paperwork came", or tick "The photo will not upload".',es:'Adjunta la foto del BOL (La foto muestra: BOL / documento de entrega), elige "No llegaron papeles" o marca "La foto no sube".'};
    return body;
  }
  function orderLabel(order,ui){
    const ref=order.reference_number?'PO '+order.reference_number:'#'+order.id;
    const open=ui.formatNumber?ui.formatNumber(Number(order.remaining)):String(order.remaining);
    const oats=order.oats_kind?(order.oats_kind==='yoshon'?' · Yoshon':' · Regular'):'';
    return ui.t(ref+' · '+order.product_name+' · '+open+' lb still expected'+oats,ref+' · '+order.product_name+' · faltan '+open+' lb'+oats);
  }
  function attach(ui){
    ui.receiveMatching=function({fields,invalidate,supplier,product,deliveryAvailable=()=>{}}){
      const box=ui.el('div',undefined,fields);box.className='wide fields receive-matching';box.hidden=true;box.dataset.receiveMatching='';
      const hint=ui.el('p',ui.t('A photo of the BOL is required on every delivery.','Se requiere una foto del BOL en cada entrega.'),box);hint.className='wide muted';
      const poLabel=ui.el('label',ui.t('PO number on the BOL (if it shows one)','Número de PO en el BOL (si lo muestra)'),box);const po=ui.el('input',undefined,poLabel);po.name='po_number';po.maxLength=100;po.autocomplete='off';
      const pickLabel=ui.el('label',ui.t('Or pick the order','O elige el pedido'),box);const pick=ui.el('select',undefined,pickLabel);pick.name='order_pick';
      const pickStatus=ui.el('p','',box);pickStatus.className='wide muted';pickStatus.setAttribute('role','status');
      const npLabel=ui.el('label',ui.t('No paperwork came','No llegaron papeles'),box);npLabel.className='check wide';const np=ui.el('input',undefined,npLabel);np.type='checkbox';np.name='no_paperwork';
      const noteLabel=ui.el('label',ui.t('What happened? Then attach a photo of the pallet or label (Luz is told)','¿Qué pasó? Luego adjunta una foto de la tarima o la etiqueta (se avisa a Luz)'),box);noteLabel.className='wide';noteLabel.hidden=true;const note=ui.el('textarea',undefined,noteLabel);note.name='no_paperwork_note';note.maxLength=1000;
      const wontLabel=ui.el('label',ui.t('The photo will not upload: save without it (a "photo missing" item opens for you, due 23:59 today; Luz is told)','La foto no sube: guardar sin ella (se abre un pendiente de "falta foto" para ti, para las 23:59 de hoy; se avisa a Luz)'),box);wontLabel.className='check wide';const wont=ui.el('input',undefined,wontLabel);wont.type='checkbox';wont.name='photo_wont_upload';
      np.onchange=()=>{noteLabel.hidden=!np.checked;if(!np.checked)note.value='';invalidate();};
      let on=false,generation=0,available=[];
      function fill(orders){available=orders;pick.replaceChildren();const first=ui.el('option',ui.t('Choose an order (optional)','Elige un pedido (opcional)'),pick);first.value='';
        for(const order of orders){const option=ui.el('option',orderLabel(order,ui),pick);option.value=String(order.id);}
        const none=ui.el('option',ui.t('None of these','Ninguno de estos'),pick);none.value='none';
        ui.setText(pickStatus,orders.length?'':ui.t('This supplier has no open order for this item. Type the PO number if the BOL shows one.','Este proveedor no tiene pedido abierto para este artículo. Escribe el número de PO si el BOL lo muestra.'));}
      async function reload(){const mine=++generation;const s=supplier(),p=product();pick.replaceChildren();deliveryAvailable(false);if(!s?.id)return;
        try{const params=new URLSearchParams({supplier_id:String(s.id)});if(p?.id)params.set('product_id',String(p.id));
          const result=await ui.request('/receive/open-orders?'+params,undefined,{background:true,read:true});if(mine!==generation)return;
          deliveryAvailable(result.delivery_available===true);
          on=result.available===true;box.hidden=!on;if(on)fill(result.orders||[]);}
        catch(error){if(mine!==generation)return;on=true;box.hidden=false;ui.setText(pickStatus,ui.t('Could not load the open orders. You can still type the PO number.','No se pudieron cargar los pedidos abiertos. Aún puedes escribir el número de PO.'));}}
      return {reload,get pickedReference(){return available.find(o=>String(o.id)===pick.value)?.reference_number;},get on(){return on;},apply(body,attachment){
        try{Object.assign(body,plan({on,po:po.value,pick:pick.value,noPaperwork:np.checked,note:note.value,photoWontUpload:wont.checked,attachment}));}
        catch(refusal){if(refusal&&refusal.en)throw ui.problem(ui.t(refusal.en,refusal.es));throw refusal;}}};
    };
  }
  const api={plan,orderLabel};
  if(typeof module!=='undefined'&&module.exports)module.exports=api;
  if(root.FLLedger)attach(root.FLLedger);
  root.FLReceiveMatching=api;
})(typeof window==='undefined'?globalThis:window);
