(() => {
  'use strict';
  const ui = FLLedger, root = document.getElementById('content'), path = '/purchase-orders';
  const t = (a,b) => ui.t(a,b), el = ui.el;
  ui.bind();
  let epoch = 0, active;
  const clear = () => { epoch++; active = null; root.replaceChildren(); };
  const units = () => ({lb:'lb', oz:'oz', cases:t('Cases','Cajones'), boxes:t('Boxes','Cajas'),
    bags:t('Bags','Sacos'), each:t('Each','Unidades')});
  const marks = {regular:'Regular', yoshon:'Yoshon'};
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
  function picker(parent,obj,kind,label) {
    const input = field(parent,obj,'name',label);
    const choices = el('div',undefined,parent);
    let version = 0;
    input.oninput = () => {
      obj.name = input.value; obj[kind] = null; version++; choices.replaceChildren();
    };
    const search = async () => {
      if (!input.value.trim()) return;
      const current = ++version;
      try {
        const res = await ui.request('/resolve',{kind,query:input.value,context:{action:'receive',group:'office'}});
        if (current !== version) return;
        choices.replaceChildren();
        const list = res.candidates?.length ? res.candidates : res.match ? [res.match] : [];
        if (!list.length) el('p',t('No matches. Try another spelling.','Sin resultados. Prueba otro nombre.'),choices);
        for (const option of list) button(choices,option.label || option.name,() => {
          input.value = obj.name = option.label || option.name; obj[kind] = option.id;
          choices.replaceChildren(); version++;
        });
      } catch(e) { if (current === version) ui.failure(e); }
    };
    button(parent,t('Find and choose','Buscar y elegir'),search);
    input.onkeydown = e => { if (e.key === 'Enter') { e.preventDefault(); search(); } };
  }
  function show(record) {
    clear(); active = record;
    const f = record.form;
    button(root,t('Back to list','Volver a la lista'),load);
    if (record.finished_at) {
      const paper = el('article',undefined,root); paper.className = 'paper';
      el('h2',t('Purchase order','Pedido de compra')+' · '+(f.number || '—'),paper);
      el('h3',f.name,paper);
      el('p',t('Expected','Fecha prevista')+' · '+(f.expected || '—'),paper);
      el('p',t('Ordered by','Pidió')+' · '+[f.buyer,f.channel].filter(Boolean).join(' · '),paper);
      const table = el('table',undefined,paper), row = el('tr',undefined,el('thead',undefined,table));
      for (const name of [t('Product','Producto'),t('Quantity','Cantidad'),t('Unit','Unidad'),t('Oats','Avena'),t('Status','Estado')])
        el('th',name,row);
      const body = el('tbody',undefined,table);
      f.items.forEach((item,i) => {
        const tr = el('tr',undefined,body);
        for (const text of [item.name,item.quantity,units()[item.unit],marks[item.oats] || '—']) el('td',text,tr);
        el('td',({open:t('Open','Pendiente'),closed:t('Closed','Cerrado'),cancelled:t('Cancelled','Cancelado')})[record.states[i]],tr);
        Array.from(tr.cells).forEach((cell,index)=>{cell.dataset.label=row.cells[index].textContent;});
      });
      if (f.note) el('p',f.note,paper).className = 'noprint';
      button(root,t('Print purchase order','Imprimir pedido'),()=>window.print());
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
    function draw() {
      items.replaceChildren();
      f.items.forEach((item,index) => {
        const box = el('fieldset',undefined,items);
        el('legend',t('Line ','Línea ')+(index+1),box);
        picker(box,item,'product',t('Product','Producto'));
        field(box,item,'quantity',t('Quantity','Cantidad')).inputMode = 'decimal';
        field(box,item,'unit',t('Unit','Unidad'),units());
        field(box,item,'oats',t('Controlled oats only','Solo avena controlada'),marks);
        button(box,t('Remove line','Quitar línea'),()=>{ f.items.splice(index,1); draw(); });
      });
    }
    draw();
    button(form,t('Add product','Agregar producto'),()=>{f.items.push({}); draw();});
    async function save(finish,discard_reason) {
      if (form.disabled || (finish && !confirm(t('Finish and create expected deliveries?','¿Finalizar y crear entregas previstas?')))) return;
      form.disabled = true;
      try {
        await ui.request(path,{id:record.id,revision:record.revision,form:discard_reason?{}:f,finish,discard_reason});
        if (active === record) await load();
      } catch(e) { if (active === record) {form.disabled = false; ui.failure(e);} }
    }
    if(record.revision)button(form,t('Discard draft','Descartar borrador'),()=>{
      const why=prompt(t('Why discard this draft?','¿Por qué descartas este borrador?'));
      if(why===null)return;
      if(!why.trim())return ui.notice(t('Enter a reason.','Escribe un motivo.'));
      save(false,why);
    });
    button(form,t('Save draft','Guardar borrador'),()=>save(false));
    button(form,t('Finish purchase','Finalizar compra'),()=>save(true)).className = 'primary';
  }
  async function load(offset=0) {
    if(!Number.isInteger(offset))offset=0;
    clear(); const current = epoch;
    if (!ui.session.token || !FLDashboard.writesEnabled) return;
    try {
      const data = await ui.request(offset?path+'?offset='+offset:path);
      if (current !== epoch) return;
      if (data.edit) window.coconutContainers?.(ui,root);
      if (data.edit) button(root,t('New purchase','Nueva compra'),()=>show({id:crypto.randomUUID(),revision:0,form:{items:[{}]}})).className = 'primary';
      for (const done of data.edit ? [false,true] : [true]) {
        el('h2',done ? t('Finished purchases','Compras terminadas') : t('Drafts to finish','Borradores por terminar'),root);
        const list = data.orders.filter(o=>!!o.finished_at === done);
        if (!list.length) el('p',t('None yet','Todavía no hay'),root);
        for (const o of list) button(root,[o.form.number,o.form.name || t('No supplier','Sin proveedor'),
          o.form.expected || ui.plantTime(o.saved_at,ui.lang)].filter(Boolean).join(' · '),()=>show(o));
      }
      if(offset)button(root,t('Newer purchases','Compras más recientes'),()=>load(offset-100));
      if(data.orders.length===100)button(root,t('Older purchases','Compras anteriores'),()=>load(offset+100));
    } catch(e) { if (current === epoch) ui.failure(e); }
  }
  window.addEventListener('ledger-auth',load);
  window.addEventListener('ledger-signout',clear);
  window.addEventListener('ledger-language',()=>active ? show(active) : load());
  ui.ready.then(ok=>{if(ok && ui.session.token)load();}).catch(ui.failure);
})();
