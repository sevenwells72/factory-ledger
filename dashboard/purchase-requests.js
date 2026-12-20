/* Purchase requests (migration 114). Arturo enters what is running short; if the item already has an
   open request or an order on the way, FL shows it and he can still add his. Luz and Michael link a
   request to an order already on the way, undo a wrong link, or cancel; Arturo cancels his own while it
   is not ordered. Only Arturo, Luz and Michael see the list: FL refuses everyone else, and checks every
   rule. The page only shows what FL returns. */
(() => {
  const ui=FLLedger;ui.bind();let data=null,revision=0,busy=false,show='open',draft=null;
  const content=document.getElementById('content');
  const wanted=(()=>{try{return Number(new URLSearchParams(window.location.search).get('id'))||null;}catch(e){return null;}})();
  const qty=(n,unit)=>(ui.formatNumber?ui.formatNumber(Number(n)):String(n))+' '+(unit||'lb');
  const when=value=>{try{return new Date(value).toLocaleString(ui.lang==='es'?'es-US':'en-US',{timeZone:'America/New_York',month:'short',day:'numeric',hour:'numeric',minute:'2-digit'});}catch(e){return value;}};
  const day=value=>{try{return new Date(value).toLocaleDateString(ui.lang==='es'?'es-US':'en-US',{timeZone:'UTC',month:'short',day:'numeric'});}catch(e){return value;}};
  const statusName={not_ordered:['Not ordered','Sin pedir'],ordered:['Ordered','Pedido'],closed:['Closed','Cerrada'],cancelled:['Cancelled','Cancelada']};
  const key=()=>{try{if(window.crypto&&window.crypto.randomUUID)return window.crypto.randomUUID();}catch(e){}return 'pr-'+Date.now().toString(36)+'-'+Math.random().toString(36).slice(2,12);};
  function line(parent,en,es){const p=ui.el('p',ui.t(en,es),parent);p.className='notice-meta';return p;}
  function orderRef(o){return o.reference_number?'PO '+o.reference_number:'#'+o.id;}
  function orderText(o){return orderRef(o)+(o.supplier_name?' · '+o.supplier_name:'')+' · '+(o.closed?ui.t('closed','cerrado'):qty(o.remaining!==undefined?o.remaining:o.expected_qty)+ui.t(' still expected',' pendientes'))+(o.expected_date?' · '+ui.t('due ','llega ')+day(o.expected_date):'');}
  async function send(path,body,done){if(busy)return;busy=true;const mine=revision;
    try{const r=await ui.request(path,body);if(mine!==revision)return;document.getElementById('notice').hidden=true;done&&done(r);await load();}
    catch(error){if(mine===revision){if(!(done&&done.refused&&done.refused(error)))ui.failure(error);}}finally{busy=false;}}

  // --- Arturo's form -------------------------------------------------------
  function existingBox(parent,found){
    const box=ui.el('div',undefined,parent);box.className='notice-item unread';box.dataset.existing='';
    ui.el('h2',ui.t('Already asked for or on the way','Ya pedido o en camino'),box);
    for(const r of found.open_requests||[])line(box,'Request #'+r.id+' by '+(r.requested_by||'?')+' · '+when(r.created_at)+' · '+statusName[r.status][0]+(r.qty!==null&&r.qty!==undefined?' · '+qty(r.qty,r.unit):''),'Solicitud #'+r.id+' de '+(r.requested_by||'?')+' · '+when(r.created_at)+' · '+statusName[r.status][1]+(r.qty!==null&&r.qty!==undefined?' · '+qty(r.qty,r.unit):''));
    for(const o of found.orders_on_the_way||[])line(box,'Order '+orderText(o),'Pedido '+orderText(o));
    return box;}
  function form(){
    const box=ui.el('section',undefined,content);box.className='notice-item';box.dataset.requestForm='';
    ui.el('h2',ui.t('Add a purchase request','Agregar solicitud de compra'),box);
    if(!draft)draft={product:'',qty:'',note:'',key:key(),found:null};
    const itemLabel=ui.el('label',ui.t('Item','Artículo'),box),select=ui.el('select',undefined,itemLabel);select.dataset.product='';
    const first=ui.el('option',ui.t('Choose the item','Elige el artículo'),select);first.value='';
    for(const p of data.products){const o=ui.el('option',p.name,select);o.value=String(p.id);}
    select.value=draft.product;
    const qtyLabel=ui.el('label',ui.t('How much (optional)','Cuánto (opcional)'),box),amount=ui.el('input',undefined,qtyLabel);amount.type='number';amount.min='0';amount.step='any';amount.value=draft.qty;amount.dataset.qty='';
    const noteLabel=ui.el('label',ui.t('Note (optional)','Nota (opcional)'),box),note=ui.el('input',undefined,noteLabel);note.maxLength=1000;note.value=draft.note;note.dataset.note='';
    const warn=ui.el('div',undefined,box);
    if(draft.found)existingBox(warn,draft.found);
    const save=ui.el('button',draft.found?ui.t('Add mine anyway','Agregar la mía de todos modos'):ui.t('Add purchase request','Agregar solicitud'),box);
    save.type='button';save.className='primary';save.dataset.saveRequest='';
    const keep=()=>{draft.qty=amount.value;draft.note=note.value;};
    select.onchange=()=>{keep();draft.product=select.value;draft.found=null;draft.key=key();render();};
    amount.oninput=keep;note.oninput=keep;
    save.onclick=()=>{keep();if(!draft.product)return ui.notice(ui.t('Choose the item first.','Primero elige el artículo.'));
      const n=draft.qty===''?null:Number(draft.qty);if(n!==null&&!(n>0))return ui.notice(ui.t('Enter an amount greater than 0 or leave it blank.','Escribe una cantidad mayor que 0 o deja el campo en blanco.'));
      const body={product_id:Number(draft.product),client_request_id:draft.key,acknowledged_existing:!!draft.found,client_source:'purchase-requests'};
      if(n!==null)body.qty=n;if(draft.note.trim())body.note=draft.note.trim();
      const done=r=>{draft=null;ui.notice(ui.t('Saved. Luz and Michael were told.','Guardado. Se avisó a Luz y a Michael.'),'good');};
      done.refused=error=>{const d=error&&error.result&&error.result.detail;if(error.status!==409||!d||d.error_code!=='PURCHASE_REQUEST_EXISTS')return false;
        draft.found=d.existing;render();ui.notice(ui.t(d.message,d.message_es));return true;};
      send('/purchase-requests',body,done);};}

  // --- One request -----------------------------------------------------------
  function request(r){
    const card=ui.el('article',undefined,content);card.className='notice-item '+(['closed','cancelled'].includes(r.status)?'read':'unread');card.dataset.requestId=r.id;
    if(wanted===r.id)card.dataset.wanted='';
    const s=statusName[r.status]||[r.status,r.status];
    ui.el('h2',r.item+(r.qty!==null&&r.qty!==undefined?' · '+qty(r.qty,r.unit):'')+' · '+ui.t(s[0],s[1]),card);
    line(card,'#'+r.id+' · asked by '+(r.requested_by||'?')+' '+when(r.created_at),'#'+r.id+' · pedido por '+(r.requested_by||'?')+' '+when(r.created_at));
    if(r.note){const p=ui.el('p',r.note,card);p.className='notice-body';}
    if(r.order){const o=r.order;
      line(card,(o.how==='linked'?'Linked to order ':'Order ')+orderRef(o)+(o.supplier_name?' · '+o.supplier_name:'')+' · placed '+when(o.placed_at)+(o.how==='linked'?' · linked by '+(o.linked_by||'?')+' '+when(o.linked_at):''),
           (o.how==='linked'?'Vinculado al pedido ':'Pedido ')+orderRef(o)+(o.supplier_name?' · '+o.supplier_name:'')+' · registrado '+when(o.placed_at)+(o.how==='linked'?' · vinculado por '+(o.linked_by||'?')+' '+when(o.linked_at):''));
      if(o.link_note){const p=ui.el('p',o.link_note,card);p.className='notice-body';}}
    if(r.delivery)line(card,'First delivery '+(r.delivery.receipt_number||'')+' '+when(r.delivery.delivered_at)+' · the order stays open for the rest','Primera entrega '+(r.delivery.receipt_number||'')+' '+when(r.delivery.delivered_at)+' · el pedido sigue abierto para el resto');
    if(r.cancelled){line(card,'Cancelled by '+(r.cancelled.by||'?')+' '+when(r.cancelled.at),'Cancelada por '+(r.cancelled.by||'?')+' '+when(r.cancelled.at));const p=ui.el('p',r.cancelled.reason||'',card);p.className='notice-body';}
    if(r.status==='cancelled')return;
    const hasLink=data.can_order&&r.linked_order_id!==null&&r.linked_order_id!==undefined;
    const closedByLink=r.status==='closed'&&hasLink;
    if(r.status==='closed'&&!closedByLink)return;
    const actions=ui.el('div',undefined,card);actions.className='notice-actions';
    if(data.can_order&&r.status==='not_ordered'){
      if((r.orders_on_the_way||[]).length){
        const label=ui.el('label',ui.t('Order already on the way','Pedido ya en camino'),actions),select=ui.el('select',undefined,label);select.dataset.linkOrder='';
        const first=ui.el('option',ui.t('Choose the order','Elige el pedido'),select);first.value='';
        for(const o of r.orders_on_the_way){const option=ui.el('option',orderText(o),select);option.value=String(o.id);}
        const noteLabel=ui.el('label',ui.t('Note (optional)','Nota (opcional)'),actions),note=ui.el('input',undefined,noteLabel);note.maxLength=1000;
        const go=ui.el('button',ui.t('Link to this order','Vincular a este pedido'),actions);go.type='button';go.dataset.linkRequest='';
        go.onclick=()=>{if(!select.value)return ui.notice(ui.t('Choose the order first.','Primero elige el pedido.'));
          send('/purchase-requests/'+r.id+'/link',{order_id:Number(select.value),...(note.value.trim()?{note:note.value.trim()}:{})});};
      }else line(actions,'No open order for this item yet. When you enter the order, Factory Ledger automatically marks this request as Ordered.','Aún no hay pedido abierto de este artículo. Cuando registres el pedido, Factory Ledger marcará esta solicitud como «Pedido» automáticamente.');}
    const reasonLabel=ui.el('label',ui.t('Reason','Motivo'),actions),reason=ui.el('input',undefined,reasonLabel);reason.maxLength=1000;reason.dataset.reason='';
    const ask=(path,button)=>()=>{if(reason.value.trim().length<5)return ui.notice(ui.t('Type the reason (at least 5 characters).','Escribe el motivo (al menos 5 caracteres).'));send(path,{note:reason.value.trim()});};
    if(hasLink){
      if(!r.order)line(actions,'Linked to order #'+r.linked_order_id+', which was cancelled. Undo the link so a new order counts.','Vinculada al pedido #'+r.linked_order_id+', que se canceló. Deshaz el vínculo para que cuente un pedido nuevo.');const undo=ui.el('button',ui.t('Undo link','Deshacer vínculo'),actions);undo.type='button';undo.dataset.unlinkRequest='';undo.onclick=ask('/purchase-requests/'+r.id+'/unlink');}
    const mine=data.can_enter&&r.status==='not_ordered'&&r.requested_by===data.me;
    if((data.can_order&&r.status!=='closed')||mine){const cancel=ui.el('button',ui.t('Cancel request','Cancelar solicitud'),actions);cancel.type='button';cancel.dataset.cancelRequest='';cancel.onclick=ask('/purchase-requests/'+r.id+'/cancel');}
    if(!actions.children.length)actions.remove&&actions.remove();}

  function render(){content.replaceChildren();if(!data)return;
    if(!data.available){ui.el('p',ui.t('Purchase requests are unavailable. Keep the item details and contact the office.','Las solicitudes de compra no están disponibles. Conserva los datos del artículo y avisa a la oficina.'),content);return;}
    if(data.can_enter)form();
    const bar=ui.el('div',undefined,content);bar.className='notice-actions';
    const refresh=ui.el('button',ui.t('Refresh','Actualizar'),bar);refresh.type='button';refresh.onclick=load;
    const toggle=ui.el('button',show==='open'?ui.t('Show closed and cancelled too','Mostrar también cerradas y canceladas'):ui.t('Show open only','Mostrar solo abiertas'),bar);toggle.type='button';toggle.dataset.toggleShow='';
    toggle.onclick=()=>{show=show==='open'?'all':'open';load();};
    const open=data.requests.filter(r=>['not_ordered','ordered'].includes(r.status)).length;
    ui.el('h2',ui.t('Open requests ('+open+')','Solicitudes abiertas ('+open+')'),content);
    if(!data.requests.length)ui.el('p',ui.t('No purchase requests.','No hay solicitudes de compra.'),content);
    data.requests.forEach(request);}
  async function load(){const mine=++revision;try{const r=await ui.request('/purchase-requests?show='+show);if(mine!==revision)return;data=r;document.getElementById('notice').hidden=true;render();}
    catch(error){if(mine===revision){data=null;render();ui.failure(error);}}}
  function switched(){revision++;data=null;draft=null;render();load();}
  window.addEventListener('ledger-language',render);window.addEventListener('ledger-auth',switched);window.addEventListener('ledger-signout',()=>{revision++;data=null;draft=null;render();});
  if(window.FLPersonSelect&&typeof window.FLPersonSelect.on==='function')window.FLPersonSelect.on(switched);
  ui.ready.then(on=>{if(on)load();}).catch(()=>{});
})();
