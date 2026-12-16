/* Purchase requests (migration 114). Arturo (or Michael) enters what is needed; Luz orders routine items and
   Michael major ones such as coconut. FL warns when the item already has an open request or an order on the way,
   and the request can still be added. Luz or Michael mark it ordered (an open FL order of the same item, or a
   typed note) or cancel it with a reason. It closes by itself at the first delivery for that order.
   Only Arturo, Luz and Michael see this page: FL refuses everyone else. FL checks every rule; the page only
   shows what FL returns. */
(() => {
  const ui=FLLedger;ui.bind();let data=null,revision=0,busy=false,show='current',warning=null;
  const content=document.getElementById('content');
  const num=n=>ui.formatNumber?ui.formatNumber(Number(n)):String(n);
  const when=value=>{if(!value)return '';try{return new Date(value).toLocaleString(ui.lang==='es'?'es-US':'en-US',{timeZone:'America/New_York',month:'short',day:'numeric',hour:'numeric',minute:'2-digit'});}catch(e){return value;}};
  const STATES={open:['Not ordered yet','Aún sin pedir'],ordered:['Ordered','Pedido'],closed:['Delivered (closed)','Entregado (cerrado)'],cancelled:['Cancelled','Cancelado']};
  function line(parent,en,es){const p=ui.el('p',ui.t(en,es),parent);p.className='notice-meta';return p;}
  function qtyText(r){return r.qty==null?'':' · '+num(r.qty)+' '+(r.unit||'');}
  function orderText(o){return (o.reference?'PO '+o.reference:'#'+o.id)+(o.supplier?' · '+o.supplier:'')+(o.expected_qty!=null?' · '+num(o.received_qty||0)+' / '+num(o.expected_qty)+ui.t(' received',' recibido'):'')+(o.expected_date?' · '+o.expected_date.slice(0,10):'');}
  async function send(path,body,done){if(busy)return;busy=true;const mine=revision;
    try{const result=await ui.request(path,body);if(mine!==revision)return;document.getElementById('notice').hidden=true;done&&done(result);await load();}
    catch(error){if(mine!==revision)return;
      const detail=error.result&&error.result.detail;
      if(detail&&detail.error_code==='PURCHASE_REQUEST_ALREADY_ON_THE_WAY'){warning={body,requests:detail.requests||[],orders:detail.orders||[]};render();return;}
      ui.failure(error);}
    finally{busy=false;}}

  function enterForm(){
    const box=ui.el('section',undefined,content);box.className='notice-item unread';box.dataset.enterForm='';
    ui.el('h2',ui.t('New purchase request','Nueva solicitud de compra'),box);
    const itemLabel=ui.el('label',ui.t('Item','Artículo'),box),item=ui.el('select',undefined,itemLabel);item.dataset.item='';
    const first=ui.el('option',ui.t('Choose the item','Elige el artículo'),item);first.value='';
    for(const p of data.products){const o=ui.el('option',p.name,item);o.value=String(p.id);}
    const other=ui.el('option',ui.t('Not listed (type it)','No está en la lista (escríbelo)'),item);other.value='other';
    const textLabel=ui.el('label',ui.t('What is needed','Qué se necesita'),box),text=ui.el('input',undefined,textLabel);text.maxLength=200;text.dataset.itemText='';textLabel.hidden=true;
    const qtyLabel=ui.el('label',ui.t('Quantity (optional)','Cantidad (opcional)'),box),qty=ui.el('input',undefined,qtyLabel);qty.type='number';qty.min='0';qty.step='any';qty.dataset.qty='';
    const noteLabel=ui.el('label',ui.t('Note (optional)','Nota (opcional)'),box),note=ui.el('input',undefined,noteLabel);note.maxLength=2000;note.dataset.note='';
    const whoLabel=ui.el('label',ui.t('Who orders it','Quién lo pide'),box),who=ui.el('select',undefined,whoLabel);who.dataset.orderer='';
    const auto=ui.el('option',ui.t('Usual person (Michael for coconut, Luz for the rest)','La persona de siempre (Michael para coco, Luz para lo demás)'),who);auto.value='';
    for(const n of ['Luz','Michael']){const o=ui.el('option',n,who);o.value=n;}
    item.onchange=()=>{textLabel.hidden=item.value!=='other';};
    const add=ui.el('button',ui.t('Add request','Agregar solicitud'),box);add.type='button';add.className='primary';add.dataset.addRequest='';
    add.onclick=()=>{
      const body={};
      if(item.value==='other'){if(!text.value.trim())return ui.notice(ui.t('Type what is needed.','Escribe qué se necesita.'));body.item_text=text.value.trim();}
      else if(item.value)body.product_id=Number(item.value);
      else return ui.notice(ui.t('Choose the item first.','Primero elige el artículo.'));
      if(qty.value.trim()){const q=Number(qty.value);if(!(q>0))return ui.notice(ui.t('The quantity must be more than 0.','La cantidad debe ser mayor que 0.'));body.qty=q;}
      if(note.value.trim())body.note=note.value.trim();
      if(who.value)body.orderer=who.value;
      warning=null;send('/purchase-requests',body);};
  }

  function warningBox(){
    const box=ui.el('section',undefined,content);box.className='notice-item unread';box.dataset.duplicateWarning='';box.setAttribute('role','alert');
    ui.el('h2',ui.t('This item already has an open request or an order on the way','Este artículo ya tiene una solicitud abierta o un pedido en camino'),box);
    for(const r of warning.requests)line(box,'Request #'+r.id+' · '+r.display_name+qtyText(r)+' · '+(STATES[r.state]||[r.state])[0]+' · by '+(r.requested_by||'?')+' '+when(r.created_at),'Solicitud #'+r.id+' · '+r.display_name+qtyText(r)+' · '+(STATES[r.state]||[r.state,r.state])[1]+' · de '+(r.requested_by||'?')+' '+when(r.created_at));
    for(const o of warning.orders)line(box,'Order on the way: '+orderText(o),'Pedido en camino: '+orderText(o));
    const actions=ui.el('div',undefined,box);actions.className='notice-actions';
    const yes=ui.el('button',ui.t('Add mine anyway','Agregar la mía de todos modos'),actions);yes.type='button';yes.className='primary';yes.dataset.confirmDuplicate='';
    yes.onclick=()=>{const body={...warning.body,confirm_duplicate:true};warning=null;send('/purchase-requests',body);};
    const no=ui.el('button',ui.t('Do not add it','No agregarla'),actions);no.type='button';no.onclick=()=>{warning=null;render();};
  }

  function request(r){
    const card=ui.el('article',undefined,content);card.className='notice-item '+(r.state==='open'?'unread':'read');card.id='request-'+r.id;card.dataset.requestId=r.id;
    ui.el('h2',r.display_name+qtyText(r),card);
    const s=STATES[r.state]||[r.state,r.state];
    line(card,s[0]+' · #'+r.id+' · asked by '+(r.requested_by||'?')+' '+when(r.created_at)+(r.orderer?' · '+r.orderer+' orders it':''),s[1]+' · #'+r.id+' · pedida por '+(r.requested_by||'?')+' '+when(r.created_at)+(r.orderer?' · la pide '+r.orderer:''));
    if(r.note){const p=ui.el('p',r.note,card);p.className='notice-body';}
    if(r.ordered_at)line(card,'Ordered by '+(r.ordered_by||'?')+' '+when(r.ordered_at)+(r.order?' · '+orderText(r.order):''),'Pedido por '+(r.ordered_by||'?')+' '+when(r.ordered_at)+(r.order?' · '+orderText(r.order):''));
    if(r.ordered_note){const p=ui.el('p',r.ordered_note,card);p.className='notice-body';}
    if(r.state==='closed')line(card,'First delivery '+(r.closed_by_receipt||'')+' '+when(r.closed_at)+' · the order stays open for the rest','Primera entrega '+(r.closed_by_receipt||'')+' '+when(r.closed_at)+' · el pedido sigue abierto para el resto');
    if(r.state==='cancelled'){line(card,'Cancelled by '+(r.cancelled_by||'?')+' '+when(r.cancelled_at),'Cancelada por '+(r.cancelled_by||'?')+' '+when(r.cancelled_at));const p=ui.el('p',r.cancel_reason||'',card);p.className='notice-body';}
    if(!data.can_order||!['open','ordered'].includes(r.state))return;
    const actions=ui.el('div',undefined,card);actions.className='notice-actions';
    if(r.state==='open'){
      let select=null;
      if((r.open_orders||[]).length){const label=ui.el('label',ui.t('Order in FL','Pedido en FL'),actions);select=ui.el('select',undefined,label);select.dataset.orderPick='';
        const none=ui.el('option',ui.t('Ordered outside FL (type a note)','Pedido fuera de FL (escribe una nota)'),select);none.value='';
        for(const o of r.open_orders){const option=ui.el('option',orderText(o),select);option.value=String(o.id);}}
      const noteLabel=ui.el('label',ui.t('Note (needed without an FL order)','Nota (necesaria sin pedido en FL)'),actions),note=ui.el('input',undefined,noteLabel);note.maxLength=2000;note.dataset.orderedNote='';
      const go=ui.el('button',ui.t('Mark ordered','Marcar como pedido'),actions);go.type='button';go.className='primary';go.dataset.markOrdered='';
      go.onclick=()=>{const body={};if(select&&select.value)body.expected_receipt_id=Number(select.value);
        if(note.value.trim())body.note=note.value.trim();
        if(!body.expected_receipt_id&&(body.note||'').length<5)return ui.notice(ui.t('Pick the FL order, or type how and where it was ordered (at least 5 characters).','Elige el pedido en FL, o escribe cómo y dónde se pidió (al menos 5 caracteres).'));
        send('/purchase-requests/'+r.id+'/ordered',body);};
    }
    const whyLabel=ui.el('label',ui.t('Why cancel?','¿Por qué cancelar?'),actions),why=ui.el('input',undefined,whyLabel);why.maxLength=2000;why.dataset.cancelReason='';
    const cancel=ui.el('button',ui.t('Cancel request','Cancelar solicitud'),actions);cancel.type='button';cancel.dataset.cancelRequest='';
    cancel.onclick=()=>{if(why.value.trim().length<5)return ui.notice(ui.t('Type why it is cancelled (at least 5 characters).','Escribe por qué se cancela (al menos 5 caracteres).'));send('/purchase-requests/'+r.id+'/cancel',{reason:why.value.trim()});};
  }

  function render(){content.replaceChildren();if(!data)return;
    if(!data.available){ui.el('p',ui.t('Purchase requests are not switched on yet.','Las solicitudes de compra aún no están activadas.'),content);return;}
    const bar=ui.el('div',undefined,content);bar.className='notice-actions';
    const refresh=ui.el('button',ui.t('Refresh','Actualizar'),bar);refresh.type='button';refresh.onclick=load;
    const toggle=ui.el('button',show==='all'?ui.t('Show current only','Mostrar solo las actuales'):ui.t('Show all, with closed and cancelled','Mostrar todas, con cerradas y canceladas'),bar);toggle.type='button';toggle.dataset.showAll='';
    toggle.onclick=()=>{show=show==='all'?'current':'all';load();};
    if(data.can_enter)enterForm();
    else line(content,'Arturo enters purchase requests. Tell him what is needed.','Arturo registra las solicitudes de compra. Dile lo que se necesita.');
    if(warning)warningBox();
    if(!data.can_order)line(content,'Luz or Michael mark a request ordered.','Luz o Michael marcan una solicitud como pedida.');
    const items=data.purchase_requests||[];
    ui.el('h2',show==='all'?ui.t('All requests ('+items.length+')','Todas las solicitudes ('+items.length+')'):ui.t('Open requests ('+items.length+')','Solicitudes abiertas ('+items.length+')'),content);
    if(!items.length)ui.el('p',ui.t('Nothing waiting.','Nada pendiente.'),content);
    items.forEach(request);
    if(location.hash){const target=document.getElementById(location.hash.slice(1));if(target&&target.scrollIntoView)target.scrollIntoView();}}
  const location=window.location||{hash:''};
  async function load(){const mine=++revision;try{const r=await ui.request('/purchase-requests'+(show==='all'?'?show=all':''));if(mine!==revision)return;data=r;document.getElementById('notice').hidden=true;render();}
    catch(error){if(mine===revision){data=null;render();ui.failure(error);}}}
  function switched(){revision++;data=null;warning=null;render();load();}
  window.addEventListener('ledger-language',render);window.addEventListener('ledger-auth',switched);window.addEventListener('ledger-signout',()=>{revision++;data=null;warning=null;render();});
  if(window.FLPersonSelect&&typeof window.FLPersonSelect.on==='function')window.FLPersonSelect.on(switched);
  ui.ready.then(on=>{if(on)load();}).catch(()=>{});
})();
