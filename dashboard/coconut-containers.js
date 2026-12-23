// Open on demand. Ordinary purchases and Receive remain available without the migration.
window.coconutContainers = (ui, parent, arrive) => {
  const {el,t} = ui;
  const panel = el('details',undefined,parent);
  panel.className = 'panel';
  panel.hidden = true;
  // Keep the ordinary entry screen usable even if the availability check fails.
  ui.request('/coconut-containers?availability_only=1', undefined, {read:true})
    .then(data => { panel.hidden = !data.available; })
    .catch(() => { panel.hidden = true; });
  el('summary',t('Coconut containers','Contenedores de coco'),panel);
  const area = el('div',undefined,panel);
  const status = el('p','',panel);
  status.setAttribute('role','status');
  function field(parent, en, es, tag='input') {
    return el(tag,undefined,el('label',t(en,es),parent));
  }
  function editor(orders) {
    const form = el('form',undefined,area);
    const order = field(form,'Open coconut purchase order','Pedido de compra de coco abierto','select');
    el('option', t('Choose a purchase order','Elige un pedido de compra'),order).value='';
    for(const o of orders) {
      el('option',[o.reference_number||'#'+o.id,o.supplier,o.product,o.expected_date,o.expected_qty+' lb']
        .filter(Boolean).join(' · '),order).value=o.id;
    }
    const ref = field(form,'Container or BOL reference','Referencia del contenedor o BOL');
    const pounds = field(form,'Container total (lb)','Total del contenedor (lb)');
    order.required=ref.required=pounds.required=true;
    Object.assign(pounds,{type:'number',min:'0.0001',step:'0.0001'});
    const rows = el('div',undefined,form);
    function add() {
      const row = el('fieldset',undefined,rows);
      const code = field(row,'Supplier lot number','Lote del proveedor');
      code.name='code'; code.required=true;
      const bags = field(row,'Bags if listed','Sacos si se indican');
      Object.assign(bags,{type:'number',name:'bags',min:'1',step:'1'});
      const remove = el('button',t('Remove','Quitar'),row);
      remove.type='button';
      remove.onclick=()=>{row.remove(); if(!rows.children.length)add(); renew();};
    }
    add();
    const more = el('button',t('Add supplier lot','Agregar lote del proveedor'),form);
    more.type='button'; more.onclick=add;
    const save = el('button',t('Save paperwork','Guardar documentos'),form);
    save.className='primary';
    let key = crypto.randomUUID();
    function renew(){key=crypto.randomUUID();}
    form.oninput=renew;
    form.onsubmit=async event=>{
      event.preventDefault();
      if(save.disabled)return;
      const labels=Array.from(rows.children,row=>({
        code:row.querySelector('[name=code]').value.trim(),
        bags:Number(row.querySelector('[name=bags]').value)||null
      }));
      const body={request_id:key,expected_id:Number(order.value),reference:ref.value,pounds:pounds.value,labels};
      for(const f of form.elements)f.disabled=true;
      try {
        await ui.request('/coconut-containers',body);
        status.textContent=t('Saved. Stock changes at arrival.','Guardado. El inventario cambia al recibir.');
        await load();
      }catch(e){status.textContent=e.message;for(const f of form.elements)f.disabled=false;}
    };
  }
  async function load(){
    try{
      const data=await ui.request('/coconut-containers',undefined,{read:true});
      if(!panel.isConnected)return;
      area.replaceChildren();
      if(!data.available){el('p',t('Not enabled yet.','Aún no está activo.'),area);return;}
      if(data.edit && !arrive)editor(data.orders);
      el('h3',t('Waiting for arrival','Pendientes de llegada'),area);
      if(!data.pending.length)el('p',t('None pending','Ninguno pendiente'),area);
      for(const row of data.pending){
        const block=el('section',undefined,area);
        el('strong',[row.reference,row.supplier,row.product,row.reference_number,row.pounds+' lb'].filter(Boolean).join(' · '),block);
        for(const label of row.labels)el('p',label.code+(label.bags?' · '+label.bags+t(' bags',' sacos'):''),block);
        if(arrive && !data.edit){
          const button=el('button',t('Review arrival','Revisar llegada'),block);
          button.type='button';
          button.onclick=()=>arrive('/coconut-containers/'+row.id+'/prepare',panel);
        }
      }
    }catch(e){status.textContent=e.message;}
  }
  panel.ontoggle=()=>{if(panel.open&&!area.childElementCount)load();};
};
