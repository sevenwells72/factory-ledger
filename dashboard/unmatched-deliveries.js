/* Unmatched deliveries (migration 111): deliveries saved without an order. Luz or Michael link each one
   to an order of the same supplier and item (open, or already closed: it stays closed), and can undo a
   wrong link with a reason. FL checks every rule; the page only shows what FL returns. */
(() => {
  const ui=FLLedger;ui.bind();let data=null,revision=0,busy=false;
  const content=document.getElementById('content');
  const lb=n=>(ui.formatNumber?ui.formatNumber(Number(n)):String(n))+' lb';
  const when=value=>{try{return new Date(value).toLocaleString(ui.lang==='es'?'es-US':'en-US',{timeZone:'America/New_York',month:'short',day:'numeric',hour:'numeric',minute:'2-digit'});}catch(e){return value;}};
  const paperwork={bol_photo:['BOL photo','Foto del BOL'],no_paperwork:['No paperwork came','No llegaron papeles'],photo_missing:['Photo missing','Falta la foto']};
  const how={po_number:['PO typed','PO escrito'],picked:['Purchase order picked','Pedido de compra elegido'],none_of_these:['"None of these" chosen','Se eligió "Ninguno de estos"'],no_po:['No PO given','Sin PO'],older_route:['Older entry route','Ruta de entrada anterior']};
  function line(parent,en,es){const p=ui.el('p',ui.t(en,es),parent);p.className='notice-meta';return p;}
  function orderText(o){const ref=o.reference_number?'PO '+o.reference_number:'#'+o.id;return ref+' · '+(o.status==='closed'?ui.t('closed (stays closed)','cerrado (sigue cerrado)'):lb(o.remaining)+ui.t(' still expected',' pendientes'))+(o.oats_kind?' · '+(o.oats_kind==='yoshon'?'Yoshon':'Regular'):'');}
  async function send(path,body,done){if(busy)return;busy=true;const mine=revision;
    try{await ui.request(path,body);if(mine!==revision)return;document.getElementById('notice').hidden=true;done&&done();await load();}
    catch(error){if(mine===revision)ui.failure(error);}finally{busy=false;}}
  function delivery(d){const card=ui.el('article',undefined,content);card.className='notice-item unread';card.dataset.transactionId=d.transaction_id;
    ui.el('h2',d.product_name+' · '+lb(d.quantity_lb)+' · '+(d.supplier_name||ui.t('unknown supplier','proveedor desconocido')),card);
    line(card,when(d.occurred_at)+(d.receipt_number?' · '+d.receipt_number:'')+(d.lot_code?' · lot '+d.lot_code:'')+(d.bol_reference?' · BOL '+d.bol_reference:''),when(d.occurred_at)+(d.receipt_number?' · '+d.receipt_number:'')+(d.lot_code?' · lote '+d.lot_code:'')+(d.bol_reference?' · BOL '+d.bol_reference:''));
    const h=how[d.match_how]||[d.match_how,d.match_how],pw=paperwork[d.paperwork]||[d.paperwork,d.paperwork];
    line(card,h[0]+(d.po_number?': '+d.po_number:'')+' · '+pw[0]+(d.oats_kind?' · received as '+(d.oats_kind==='yoshon'?'Yoshon':'Regular'):''),h[1]+(d.po_number?': '+d.po_number:'')+' · '+pw[1]+(d.oats_kind?' · recibido como '+(d.oats_kind==='yoshon'?'Yoshon':'Regular'):''));
    if(d.no_paperwork_note){const p=ui.el('p',d.no_paperwork_note,card);p.className='notice-body';}
    if(d.receipt_number){const a=ui.el('a',ui.t('Open receipt','Abrir recibo'),card);a.href=root.FLReceipts?FLReceipts.link(d.receipt_number):'receipt.html?number='+encodeURIComponent(d.receipt_number);}
    if(!data.can_link)return;
    const actions=ui.el('div',undefined,card);actions.className='notice-actions';
    if(!d.orders.length){ui.el('span',ui.t('No open or closed purchase order of this supplier for this item.','Ningún pedido de compra abierto o cerrado de este proveedor para este artículo.'),actions).className='notice-meta';return;}
    const label=ui.el('label',ui.t('Purchase order','Pedido de compra'),actions),select=ui.el('select',undefined,label);select.dataset.linkOrder='';
    const first=ui.el('option',ui.t('Choose the purchase order','Elige el pedido de compra'),select);first.value='';
    for(const o of d.orders){const option=ui.el('option',orderText(o),select);option.value=String(o.id);}
    const noteLabel=ui.el('label',ui.t('Note (optional)','Nota (opcional)'),actions),note=ui.el('input',undefined,noteLabel);note.maxLength=1000;
    const go=ui.el('button',ui.t('Link to this purchase order','Vincular a este pedido de compra'),actions);go.type='button';go.className='primary';go.dataset.linkDelivery='';
    go.onclick=()=>{if(!select.value)return ui.notice(ui.t('Choose the purchase order first.','Primero elige el pedido de compra.'));
      send('/receive/'+d.transaction_id+'/link',{expected_receipt_id:Number(select.value),...(note.value.trim()?{note:note.value.trim()}:{})});};}
  function link(l){const card=ui.el('article',undefined,content);card.className='notice-item '+(l.undone?'read':'unread');card.dataset.linkId=l.link_id;
    ui.el('h2',(l.receipt_number||'#'+l.transaction_id)+' → '+(l.reference_number?'PO '+l.reference_number:'#'+l.expected_receipt_id),card);
    line(card,l.product_name+' · '+(l.supplier_name||'')+' · linked by '+(l.linked_by||'?')+' '+when(l.linked_at)+(l.closed_order?' · closed the purchase order':'')+(l.order_was_closed?' · purchase order was already closed':''),l.product_name+' · '+(l.supplier_name||'')+' · vinculado por '+(l.linked_by||'?')+' '+when(l.linked_at)+(l.closed_order?' · cerró el pedido de compra':'')+(l.order_was_closed?' · el pedido de compra ya estaba cerrado':''));
    if(l.link_note){const p=ui.el('p',l.link_note,card);p.className='notice-body';}
    if(l.undone){line(card,'Undone by '+(l.undone_by||'?')+' '+when(l.undone_at)+(l.reopened_order?' · purchase order reopened':''),'Deshecho por '+(l.undone_by||'?')+' '+when(l.undone_at)+(l.reopened_order?' · pedido de compra reabierto':''));const p=ui.el('p',l.undo_note||'',card);p.className='notice-body';return;}
    if(!data.can_link)return;
    const actions=ui.el('div',undefined,card);actions.className='notice-actions';
    const noteLabel=ui.el('label',ui.t('Why was this link wrong?','¿Por qué estaba mal este vínculo?'),actions),note=ui.el('input',undefined,noteLabel);note.maxLength=1000;
    const undo=ui.el('button',ui.t('Undo link','Deshacer vínculo'),actions);undo.type='button';undo.dataset.undoLink='';
    undo.onclick=()=>{if(note.value.trim().length<5)return ui.notice(ui.t('Type why the link was wrong (at least 5 characters).','Escribe por qué el vínculo estaba mal (al menos 5 caracteres).'));send('/receive/links/'+l.link_id+'/undo',{note:note.value.trim()});};}
  function render(){content.replaceChildren();if(!data)return;
    if(!data.available){ui.el('p',ui.t('PO matching is unavailable. Keep the paperwork and ask the office to check the delivery.','No se pueden vincular pedidos de compra ahora. Conserva los documentos y pide a la oficina que revise la entrega.'),content);return;}
    const refresh=ui.el('button',ui.t('Refresh','Actualizar'),content);refresh.type='button';refresh.onclick=load;
    if(!data.can_link)ui.el('p',ui.t('Only Luz or Michael link deliveries to purchase orders.','Solo Luz o Michael vinculan entregas a pedidos de compra.'),content).className='notice-meta';
    ui.el('h2',ui.t('Waiting for a purchase order ('+data.deliveries.length+')','Esperando pedido de compra ('+data.deliveries.length+')'),content);
    if(!data.deliveries.length)ui.el('p',ui.t('Every delivery is linked to its purchase order.','Cada entrega está vinculada a su pedido de compra.'),content);
    data.deliveries.forEach(delivery);
    if(data.links.length){ui.el('h2',ui.t('Recent late links','Vínculos recientes'),content);data.links.forEach(link);}}
  const root=window;
  async function load(){const mine=++revision;try{const r=await ui.request('/receive/unmatched');if(mine!==revision)return;data=r;document.getElementById('notice').hidden=true;render();}
    catch(error){if(mine===revision)ui.failure(error);}}
  function switched(){revision++;data=null;render();load();}
  window.addEventListener('ledger-language',render);window.addEventListener('ledger-auth',switched);window.addEventListener('ledger-signout',()=>{revision++;data=null;render();});
  if(window.FLPersonSelect&&typeof window.FLPersonSelect.on==='function')window.FLPersonSelect.on(switched);
  ui.ready.then(on=>{if(on)load();}).catch(()=>{});
})();
