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
    ui.receiveMatching=function({fields,orderHost,invalidate,supplier,supplierPicker,product,deliveryAvailable=()=>{}}){
      const box=ui.el('div',undefined,fields);box.className='wide fields receive-matching';box.hidden=true;box.dataset.receiveMatching='';
      const hint=ui.el('p',ui.t('A photo of the BOL is required on every delivery.','Se requiere una foto del BOL en cada entrega.'),box);hint.className='wide muted';
      const poLabel=ui.el('label',ui.t('PO number on the BOL (if it shows one)','Número de PO en el BOL (si lo muestra)'),box);const po=ui.el('input',undefined,poLabel);po.name='po_number';po.maxLength=100;po.autocomplete='off';
      const choices=orderHost||ui.el('div',undefined,box);
      choices.setAttribute('aria-live','polite');
      const npLabel=ui.el('label',ui.t('No paperwork came','No llegaron papeles'),box);npLabel.className='check wide';const np=ui.el('input',undefined,npLabel);np.type='checkbox';np.name='no_paperwork';
      const noteLabel=ui.el('label',ui.t('What happened? Then attach a photo of the pallet or label (Luz is told)','¿Qué pasó? Luego adjunta una foto de la tarima o la etiqueta (se avisa a Luz)'),box);noteLabel.className='wide';noteLabel.hidden=true;const note=ui.el('textarea',undefined,noteLabel);note.name='no_paperwork_note';note.maxLength=1000;
      const wontLabel=ui.el('label',ui.t('The photo will not upload: save without it (a "photo missing" item opens for you, due 23:59 today; Luz is told)','La foto no sube: guardar sin ella (se abre un pendiente de "falta foto" para ti, para las 23:59 de hoy; se avisa a Luz)'),box);wontLabel.className='check wide';const wont=ui.el('input',undefined,wontLabel);wont.type='checkbox';wont.name='photo_wont_upload';
      np.onchange=()=>{noteLabel.hidden=!np.checked;if(!np.checked)note.value='';invalidate();};
      let on=false,generation=0,available=[];
      let picked='',supplierId;
      function fill(orders,s,failed=false){
        choices.replaceChildren();choices.hidden=false;
        if(failed){
          ui.el('p',ui.t('Could not load purchase orders. You can still type the PO number.',
            'No se pudieron cargar los pedidos de compra. Aún puedes escribir el número de PO.'),choices);
        }else if(!orders.length){
          ui.el('p',s?.id?ui.t('No open purchase orders for this product and supplier.','No hay pedidos de compra abiertos para este producto y proveedor.'):
            ui.t('No open purchase orders for this product.','No hay pedidos de compra abiertos para este producto.'),choices);
        }
        if(!orders.length && picked!=='none')return;
        const single=orders.length===1, buttons=[], sections=[];
        function offer(host,label,order){
          const b=ui.el('button',label,host);b.type='button';b.value=order?String(order.id):'none';
          buttons.push(b);b.setAttribute('aria-pressed',String(b.value===picked));
          b.onclick=()=>{
            picked=picked===b.value?'':b.value;
            invalidate();
            if(order && picked && !supplierId){
              supplierPicker.set({id:order.supplier_id,label:order.supplier_name},{fromOrder:true});
              supplierId=order.supplier_id;
            }else if(!s?.id && supplierId && (!order || !picked)){
              supplierPicker.clear(); // Reload all suppliers, keeping an explicit "None of these".
              return;
            }
            for(const option of buttons)option.setAttribute('aria-pressed',String(option.value===picked));
            for(const {item,id} of sections)item.hidden=!!supplierId && id!==supplierId;
          };
        }
        if(orders.length>1)ui.el('strong',ui.t('Open purchase orders','Pedidos de compra abiertos'),choices);
        for(const o of orders){
          const item=ui.el('section',undefined,choices);
          sections.push({item,id:o.supplier_id??s?.id});
          const ref=o.reference_number?'PO '+o.reference_number:'#'+o.id;
          const amount=ui.formatNumber(Number(o.remaining))+(o.each?ui.t(' each',' unidades'):' lb');
          ui.el('strong',single?ui.t('Open order found: '+ref+', '+amount+'. Is this it?',
            'Pedido abierto: '+ref+', '+amount+'. ¿Es este?'):ref,item);
          const name=o.supplier_name||s?.name||s?.label||'';
          const date=o.expected_date||'—', mark=o.oats_kind==='yoshon'?'Yoshon':o.oats_kind?'Regular':'—';
          ui.el('p',ui.t(name+' · '+amount+' still expected · Expected date: '+date+' · Oats: '+mark,
            name+' · Faltan '+amount+' · Fecha prevista: '+date+' · Avena: '+mark),item);
          offer(item,single?ui.t('Yes, use this order','Sí, usar este pedido'):ui.t('Use '+ref,'Usar '+ref),o);
        }
        offer(choices,ui.t('None of these','Ninguno de estos'));
      }
      async function reload(changed){
        const s=supplier(),p=product();
        // Typing a supplier fires a reset on every keystroke. Only the first one changes the filter.
        if(changed==='supplier' && !s?.id && !supplierId)return;
        const mine=++generation;
        supplierId=s?.id;
        // An explicit opt-out must survive the next supplier search, even with a PO typed.
        if(changed!=='supplier' || picked!=='none')picked='';
        available=[];choices.replaceChildren();choices.hidden=true;deliveryAvailable(false);
        if(!s?.id && !p?.id)return;
        try{
          const params=new URLSearchParams();
          if(s?.id)params.set('supplier_id',String(s.id));
          if(p?.id)params.set('product_id',String(p.id));
          const result=await ui.request('/receive/open-orders?'+params,undefined,{background:true,read:true});
          if(mine!==generation)return;
          deliveryAvailable(result.delivery_available===true);
          on=result.available===true;box.hidden=!on;if(on && p?.id){available=result.orders||[];fill(available,s);}
        }catch(error){
          if(mine!==generation)return;
          on=true;box.hidden=false;if(p?.id)fill([],s,true);
        }
      }
      return {reload,get pickedReference(){return available.find(o=>String(o.id)===picked)?.reference_number;},get on(){return on;},apply(body,attachment){
        try{Object.assign(body,plan({on,po:po.value,pick:picked,noPaperwork:np.checked,note:note.value,photoWontUpload:wont.checked,attachment}));}
        catch(refusal){if(refusal&&refusal.en)throw ui.problem(ui.t(refusal.en,refusal.es));throw refusal;}}};
    };
  }
  const api={plan,orderLabel};
  if(typeof module!=='undefined'&&module.exports)module.exports=api;
  if(root.FLLedger)attach(root.FLLedger);
  root.FLReceiveMatching=api;
})(typeof window==='undefined'?globalThis:window);
