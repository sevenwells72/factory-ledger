(() => {
  'use strict';
  const ui = FLLedger, root = document.getElementById('content'), path = '/purchase-orders';
  const t = (a,b) => ui.t(a,b), el = ui.el;
  ui.bind();
  let epoch = 0, active;
  const clear = () => { document.getElementById('notice').hidden=true; epoch++; active = null; root.replaceChildren(); };
  const units = () => ({lb:'lb', oz:'oz', cases:t('Cases','Cajones'), boxes:t('Boxes','Cajas'),
    bags:t('Bags','Sacos'), each:t('Each','Unidades')});
  const marks = {regular:'Regular', yoshon:'Yoshon'};
  const weightLabels = new WeakMap();
  function button(parent, text, action) {
    const b = el('button',text,parent);
    b.type = 'button'; b.onclick = action;
    return b;
  }
  function field(parent,obj,key,label,options) {
    const wrap = el('label',label,parent);
    const input = el(options ? 'select' : 'input',undefined,wrap);
    if (options) {
      el('option','—',input).value = '';
      for (const [value,name] of Object.entries(options)) el('option',name,input).value = value;
    } else if (key === 'expected') input.type = 'date';
    input.value = obj[key] || '';
    input.oninput = () => { obj[key] = input.value; };
    return input;
  }
  function picker(parent,obj,kind,label,changed=()=>{}) {
    const input = field(parent,obj,'name',label);
    input.autocomplete = 'off';
    const choices = el('div',undefined,parent);
    choices.className='matches';
    choices.setAttribute('aria-live','polite');
    let version=0, timer;
    function reset() { clearTimeout(timer); version++; choices.replaceChildren(); }
    input.oninput = () => {
      reset();
      obj.name=input.value; obj[kind]=null; changed();
      if(input.value.trim()) timer=setTimeout(search,180);
    };
    async function search() {
      const current=version;
      try {
        const res=await ui.request('/resolve',{kind,query:input.value,context:{action:'receive',group:'office'}},{background:true});
        if(current!==version || !input.isConnected)return;
        const list=res.candidates?.length?res.candidates:res.match?[res.match]:[];
        if(!list.length)el('p',t('No matches. Try another spelling.','Sin resultados. Prueba otro nombre.'),choices);
        for(const option of list)button(choices,option.label||option.name,()=>{
          input.value=obj.name=option.label||option.name; obj[kind]=option.id;
          reset(); changed(); input.focus();
        });
      } catch(e) { if(current===version && input.isConnected)ui.failure(e); }
    }
    function navigate(e){
      if(e.key==='Escape'){reset();input.focus();return;}
      if(e.key==='Enter' && e.target===input){e.preventDefault();choices.querySelector('button')?.focus();return;}
      if(!['ArrowUp','ArrowDown'].includes(e.key))return;
      e.preventDefault();
      const nodes=[input,...choices.querySelectorAll('button')];
      nodes[(nodes.indexOf(e.target)+(e.key==='ArrowDown'?1:-1)+nodes.length)%nodes.length].focus();
    }
    input.onkeydown=choices.onkeydown=navigate;
  }

  const fmt=n=>Number(n).toLocaleString(ui.lang==='es'?'es-US':'en-US',{maximumFractionDigits:6});
  const state=s=>({open:t('Open','Abierto'),partial:t('Partly delivered','Entrega parcial'),
    closed:t('Closed','Cerrado'),cancelled:t('Cancelled','Cancelado')})[s];
  const baseUnit=i=>i.unit==='each'?t('each','unidades'):'lb';
  function productLine(box,item) {
    let details, generation=0;
    picker(box,item,'product',t('Product','Producto'),()=>{
      item.unit=''; item.oats=''; oats.value=''; resetWeight(); refresh();
    });
    const quantity=field(box,item,'quantity',t('Quantity','Cantidad'));
    quantity.inputMode='decimal';
    const unit=field(box,item,'unit',t('Unit','Unidad'),{});
    const weightBox=el('div',undefined,box);
    const oats=field(box,item,'oats',t('Controlled oats only','Solo avena controlada'),marks);
    function resetWeight(){item.weight='';item.confirmation=null;}
    unit.onchange=()=>{item.unit=unit.value;resetWeight();drawWeight();};
    async function refresh(){
      const current=++generation, id=item.product;
      unit.disabled=true; unit.replaceChildren(); weightBox.replaceChildren();
      if(!id)return;
      try{
        const data=await ui.request(path+'?product='+id);
        if(current!==generation || !box.isConnected)return;
        if(!data.units)throw ui.problem(t('Refresh the purchase orders page.','Actualiza los pedidos de compra.'));
        details=data;
        el('option','—',unit).value='';
        for(const value of data.units)el('option',units()[value],unit).value=value;
        if(!data.units.includes(item.unit)){item.unit=data.units.length===1?data.units[0]:'';resetWeight();}
        unit.value=item.unit; unit.disabled=false;
        drawWeight();
      }catch(e){if(current===generation && box.isConnected)ui.failure(e);}
    }
    function drawWeight(){
      weightBox.replaceChildren();
      // The draft stays mounted across language changes. Translate again on each update.
      const packs={cases:()=>t('lb per case','lb por cajón'),boxes:()=>t('lb per box','lb por caja'),bags:()=>t('lb per bag','lb por saco')};
      const u=item.unit;
      const weightLabel=packs[u];
      if(!weightLabel)return;
      const suggestion=details.suggestions[u];
      if(item.confirmation && item.confirmation.source!=='typed' &&
          (item.confirmation.source!==suggestion?.source || item.weight!==suggestion?.weight))resetWeight();
      if(!item.weight && suggestion)item.weight=suggestion.weight;
      const input=field(weightBox,item,'weight',weightLabel());
      input.inputMode='decimal';
      const info=el('small','',weightBox);
      const total=el('strong','',weightBox);
      total.setAttribute('aria-live','polite');
      const confirmLabel=el('label',t('Confirm this weight','Confirmar este peso'),weightBox);
      confirmLabel.className='check';
      const check=el('input',undefined,confirmLabel); check.type='checkbox';
      const proof=source=>({product:item.product,unit:u,weight:item.weight,source});
      function update(){
        const suggested=suggestion && Number(suggestion.weight)===Number(item.weight);
        let source=t('Enter the weight for this purchase order.','Escribe el peso para este pedido de compra.');
        if(suggested){
          const day=suggestion.source.split(':')[1];
          const when=day?new Date(day+'T12:00:00Z').toLocaleDateString(ui.lang==='es'?'es-US':'en-US',{month:'long',day:'numeric',timeZone:'UTC'}):'';
          source=fmt(item.weight)+' '+weightLabel()+', '+(day?t('from the '+when+' delivery','de la entrega del '+when):t('saved on the product','guardado en el producto'));
        }
        info.textContent=source;
        const valid=Number(item.weight)>0 && Number.isFinite(Number(item.weight));
        total.textContent=valid && Number(item.quantity)>0?
          fmt(item.quantity)+' '+units()[u].toLowerCase()+' × '+fmt(item.weight)+' lb = '+fmt(Number(item.quantity)*Number(item.weight))+' lb':'';
        confirmLabel.hidden=!suggested;
        check.checked=!!item.confirmation && item.confirmation.source===suggestion?.source;
      }
      check.onchange=()=>{
        if(check.checked){input.value=item.weight=suggestion.weight;item.confirmation=proof(suggestion.source);}
        else item.confirmation=null;
        update();
      };
      input.oninput=()=>{
        item.weight=input.value;
        item.confirmation=Number(item.weight)>0 && Number(item.weight)!==Number(suggestion?.weight)?proof('typed'):null;
        update();
      };
      quantity.oninput=()=>{item.quantity=quantity.value;update();};
      weightBox.className='pack-weight';
      if(globalThis.FLLayout)weightLabels.set(info,update);
      update();
    }
    refresh();
    return async () => {
      resetWeight();
      await refresh();
      return weightBox.querySelector('input');
    };
  }
  function changes(record,cancel,stale=false){
    clear(); active=record;
    const f=record.form, form=el('fieldset',undefined,root);
    form.className='noprint';
    // Changing language replaces this editor with the finished order.
    if(globalThis.FLLayout)form.dataset.guardLanguage='';
    el('legend',t('Purchase order','Pedido de compra')+' · '+f.number+' · '+f.name,form);
    if(stale)el('p',t('The purchase order changed. Check these updated amounts before confirming again.',
      'Cambió el pedido de compra. Revisa las cantidades actualizadas antes de confirmar otra vez.'),form).className='notice';
    const request={id:record.id,version:record.version,operation:cancel?'cancel':'edit',quantities:{}};
    if(cancel){
      const closing=f.items.some(i=>i.status==='open' && Number(i.received)>0);
      el('p',t('This order will be cancelled when you click the button below.',
        'Este pedido se cancelará cuando pulses el botón de abajo.'),form);
      if(closing)el('p',t('Products with deliveries will be closed instead. Delivered stock stays in inventory.',
        'Los productos con entregas se cerrarán. Lo recibido seguirá en el inventario.'),form);
    }else{
      request.number=f.number;request.expected=f.expected;
      field(form,request,'number',t('PO number · all products','Número de PO · todos los productos')).maxLength=100;
      field(form,request,'expected',t('Expected date · open products','Fecha prevista · productos pendientes'));
    }
    for(const i of f.items){
      const line=el('section',undefined,form), u=baseUnit(i), delivered=Number(i.received);
      el('strong',[i.name,marks[i.oats]].filter(Boolean).join(' · '),line);
      const left=fmt(Math.max(0,Number(i.total)-delivered))+' '+u;
      el('p',t(fmt(delivered)+' of '+fmt(i.total)+' '+u+' delivered · '+left+' remaining.',
        fmt(delivered)+' de '+fmt(i.total)+' '+u+' recibidas · Faltan '+left+'.'),line);
      for(const c of i.containers)el('p',t('Waiting container: ','Contenedor pendiente: ')+c,line);
      if(i.status!=='open')el('p',state(i.status)+t(' · No change to status or quantity.',' · Sin cambios de estado ni cantidad.'),line);
      else if(cancel)el('p',delivered?t('Will be closed. The delivered '+fmt(delivered)+' '+u+' stays in stock.',
        'Se cerrará. Se conservan las '+fmt(delivered)+' '+u+' recibidas.'):t('Nothing delivered. Will be cancelled.','Nada recibido. Se cancelará.'),line);
      else{
        request.quantities[i.id]=i.quantity;
        const input=field(line,request.quantities,i.id,t('Quantity','Cantidad')+' · '+units()[i.unit]);
        input.inputMode='decimal';
        const result=el('p','',line);result.setAttribute('aria-live','polite');
        input.oninput=()=>{
          request.quantities[i.id]=input.value;
          const total=Number(input.value)*Number(i.factor);
          result.textContent=Number.isFinite(total)?fmt(total)+' '+u+(total<delivered-1e-8?
            t(' · Already delivered: ',' · Ya se entregaron ')+fmt(delivered)+' '+u:
            delivered && Math.abs(total-delivered)<1e-8?t(' · This product will close.',' · Este producto se cerrará.'):''):'';
        };
        input.oninput();
      }
    }
    field(form,request,'note',t('Optional note','Nota opcional')).maxLength=2000;
    button(form,cancel?t('Go back, keep the order','Volver y conservar el pedido'):t('Go back','Volver'),()=>{if(globalThis.FLLayout?.work?.mayLeave(form)!==false)show(record);});
    button(form,cancel?t('Cancel this order','Cancelar este pedido'):t('Save changes','Guardar cambios'),async()=>{
      if(form.disabled)return;
      form.disabled=true;
      try{
        await ui.request(path,request);
        if(active===record)await openOrder(record.id);
      }catch(e){
        if(active!==record)return;
        form.disabled=false;
        if(e.result?.detail?.error_code==='PURCHASE_CHANGED')await openOrder(record.id,cancel?'cancel':'edit');
        else ui.failure(e);
      }
    }).className='primary';
  }
  async function openOrder(id,stale){
    clear();const current=epoch;
    try{
      const data=await ui.request(path+'?batch=1&order='+encodeURIComponent(id));
      if(current!==epoch)return;
      const record=data.orders.find(o=>o.id===id);
      if(!record||!data.batch)throw ui.problem(t('Refresh the purchase orders page.','Actualiza los pedidos de compra.'));
      record.edit=data.edit;
      if(stale==='cancel' && data.edit && record.states.includes('open'))return changes(record,true,true);
      show(record);
      if(stale)ui.notice(t('The purchase order changed. Review the latest amounts.','El pedido de compra cambió. Revisa las cantidades actuales.'));
    }catch(e){if(current===epoch)ui.failure(e);}
  }
  function show(record) {
    clear(); active = record;
    const f = record.form;
    button(root,t('Back to list','Volver a la lista'),()=>{if(globalThis.FLLayout?.work?.mayLeave(root)!==false)load();});
    if (record.finished_at) {
      const paper = el('article',undefined,root); paper.className = 'paper';
      el('h2',t('Purchase order','Pedido de compra')+' · '+(f.number || '—'),paper);
      el('h3',f.name+' · '+state(record.status),paper);
      el('p',t('Expected date','Fecha prevista')+' · '+(f.expected || '—'),paper);
      el('p',t('Ordered by','Pidió')+' · '+[f.buyer,f.channel].filter(Boolean).join(' · '),paper);
      const table = el('table',undefined,paper), row = el('tr',undefined,el('thead',undefined,table));
      for (const name of [t('Product','Producto'),t('Quantity','Cantidad'),t('Unit','Unidad'),t('Total','Total'),t('Oats','Avena'),t('Status','Estado')])
        el('th',name,row);
      const body = el('tbody',undefined,table);
      f.items.forEach((item,i) => {
        const tr = el('tr',undefined,body);
        for (const text of [[item.name,item.number!==f.number?'PO '+(item.number||'—'):'',item.expected!==f.expected?t('Expected date: ','Fecha prevista: ')+(item.expected||'—'):''].filter(Boolean).join(' · '),fmt(item.quantity),units()[item.unit],fmt(item.total)+' '+baseUnit(item),marks[item.oats] || '—']) el('td',text,tr);
        el('td',({open:t('Open','Pendiente'),closed:t('Closed','Cerrado'),cancelled:t('Cancelled','Cancelado')})[record.states[i]],tr);
        Array.from(tr.cells).forEach((cell,index)=>{cell.dataset.label=row.cells[index].textContent;});
      });
      if (f.note) el('p',f.note,paper).className = 'noprint';
      if(record.edit && record.states.includes('open')){
        button(root,t('Edit order','Editar pedido'),()=>changes(record,false));
        button(root,t('Cancel order','Cancelar pedido'),()=>changes(record,true));
      }
      button(root,t('Print purchase order','Imprimir pedido de compra'),()=>window.print());
      if(record.edit && f.history?.length){
        const log=el('section',undefined,root);log.className='panel noprint';
        el('h3',t('Order history','Historial del pedido'),log);
        const names={number:'PO',expected:t('Expected date','Fecha prevista'),quantity:t('Quantity','Cantidad'),total:t('Total','Total'),status:t('Status','Estado')};
        for(const event of [...f.history].reverse()){
          el('strong',event.actor+' · '+ui.plantTime(event.at,ui.lang),log);
          for(const change of event.changes){
            const lines=[];
            for(const [key,value] of Object.entries(change.new)){
              if(value===change.old[key])continue;
              const display=v=>key==='status'?state(v):v||'—';
              const unit=key==='quantity'?units()[change.unit]:key==='total'?baseUnit(change):'';
              lines.push(names[key]+' '+display(change.old[key])+' → '+display(value)+' '+unit);
            }
            el('p',[change.product,marks[change.oats],...lines].filter(Boolean).join(' · '),log);
          }
          if(event.note)el('p',event.note,log);
        }
      }
      return;
    }
    const form = el('fieldset',undefined,root);
    picker(form,f,'supplier',t('Supplier','Proveedor'));
    field(form,f,'number',t('PO number','Número de pedido'));
    field(form,f,'expected',t('Expected date','Fecha prevista'));
    field(form,f,'buyer',t('Who ordered','Quién pidió'));
    field(form,f,'channel',t('How · phone, text, email','Medio · teléfono, mensaje, correo'));
    field(form,f,'note',t('Internal note','Nota interna'));
    const items = el('div',undefined,form);
    const refreshWeights=[];
    // Keep controls on surviving lines, including their original values
    // for the unsaved-work check if an extra line is added then removed.
    const rows = new WeakMap();
    function draw() {
      refreshWeights.length=0;
      items.replaceChildren();
      f.items.forEach((item,index) => {
        if (!globalThis.FLLayout || !rows.has(item)) {
          const box = el('fieldset',undefined,items);
          const legend = el('legend',undefined,box);
          const refresh = productLine(box,item);
          button(box,t('Remove line','Quitar línea'),()=>{ f.items.splice(f.items.indexOf(item),1); draw(); });
          rows.set(item,{box,legend,refresh});
        }
        const {box,legend,refresh} = rows.get(item);
        if (!box.parentNode) items.append(box);
        if(globalThis.FLLayout)ui.setText(legend,t('Line '+(index+1),'Línea '+(index+1)));
        else legend.textContent=t('Line ','Línea ')+(index+1);
        refreshWeights.push(refresh);
      });
    }
    draw();
    globalThis.FLLayout?.work?.lines(form,()=>f.items);
    button(form,t('Add product','Agregar producto'),()=>{f.items.push({}); draw();});
    async function save(finish,discard_reason) {
      if (form.disabled || (finish && !confirm(t('Finish purchase order?','¿Finalizar el pedido de compra?')))) return;
      form.disabled = true;
      try {
        await ui.request(path,{purchase:{id:record.id,revision:record.revision,form:discard_reason?{}:f,finish,discard_reason}});
        if (active === record) await (finish?openOrder(record.id):load());
      } catch(e) {
        if(active!==record || !form.isConnected)return;
        ui.failure(e);
        const detail=e.result?.detail;
        const weight=finish && detail?.error_code==='PURCHASE_WEIGHT_CHANGED'
          ? await refreshWeights[detail.line-1]?.() : null;
        form.disabled=false;
        weight?.focus();
      }
    }
    if(record.revision)button(form,t('Discard draft','Descartar borrador'),()=>{
      const why=prompt(t('Why discard this draft?','¿Por qué descartas este borrador?'));
      if(why===null)return;
      if(!why.trim())return ui.notice(t('Enter a reason.','Escribe un motivo.'));
      save(false,why);
    });
    button(form,t('Save draft','Guardar borrador'),()=>save(false));
    button(form,t('Finish purchase order','Finalizar pedido de compra'),()=>save(true)).className = 'primary';
  }
  async function load(offset=0) {
    if(!Number.isInteger(offset))offset=0;
    clear(); const current = epoch;
    if (!ui.session.token || !FLDashboard.writesEnabled) return;
    try {
      const data = await ui.request(path+'?batch=1&offset='+offset);
      if(!data.batch)throw ui.problem(t('Purchase orders are updating. Refresh in a minute.','Se están actualizando los pedidos de compra. Vuelve a cargar en un minuto.'));
      if (current !== epoch) return;
      if (data.edit) window.coconutContainers?.(ui,root);
      if (data.edit) button(root,t('New purchase order','Nuevo pedido de compra'),()=>show({id:crypto.randomUUID(),revision:0,form:{items:[{}]}})).className = 'primary';
      for (const done of data.edit ? [false,true] : [true]) {
        el('h2',done ? t('Finished purchase orders','Pedidos de compra finalizados') : t('Drafts to finish','Borradores por terminar'),root);
        const list = data.orders.filter(o=>!!o.finished_at === done);
        if (!list.length) el('p',t('None yet','Todavía no hay'),root);
        for (const o of list) button(root,[done?state(o.status):'',o.form.number,o.form.name || t('No supplier','Sin proveedor'),
          o.form.expected || ui.plantTime(o.saved_at,ui.lang)].filter(Boolean).join(' · '),()=>done?openOrder(o.id):show(o));
      }
      if(offset)button(root,t('Newer purchase orders','Pedidos de compra más recientes'),()=>load(offset-100));
      if(data.orders.length===100)button(root,t('Older purchase orders','Pedidos de compra anteriores'),()=>load(offset+100));
    } catch(e) { if (current === epoch) ui.failure(e); }
  }
  function start(){
    const id=new URLSearchParams(location.search).get('order');
    if(id && ui.session.token && FLDashboard.writesEnabled)return openOrder(id);
    load();
  }
  window.addEventListener('ledger-auth',start);
  window.addEventListener('ledger-signout',clear);
  window.addEventListener('ledger-language',()=>{
    if(globalThis.FLLayout && active && !active.finished_at){
      // Ledger already relabeled the controls in place. Keep them and their
      // original values, and reformat only the calculated weight messages.
      for(const info of root.querySelectorAll('.pack-weight small'))weightLabels.get(info)?.();
      return;
    }
    if(active)show(active);
    else load();
  });
  ui.ready.then(ok=>{if(ok && ui.session.token)start();}).catch(ui.failure);
})();
