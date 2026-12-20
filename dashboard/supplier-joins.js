// The server rechecks the owner and every link at confirmation.
(() => {
  const ui=FLLedger, root=document.getElementById('content'), t=(a,b)=>ui.t(a,b);
  ui.bind();
  let revision=0;
  const clear=()=>{revision++;root.replaceChildren();};
  const error=e=>ui.notice(e.message,'error');
  function select(parent,label,choices){
    const field=ui.el('label',label,parent), input=ui.el('select',undefined,field);
    ui.el('option','—',input).value='';
    for(const [value,name] of choices)ui.el('option',name,input).value=value;
    input.required=true;
    return input;
  }
  function button(parent,text,action){
    const b=ui.el('button',text,parent);b.type='button';b.onclick=action;return b;
  }
  async function review(pair){
    clear();
    const turn=revision;
    button(root,t('Back','Volver'),load);
    try{
      const p=await ui.request('/supplier-joins/preview',pair);
      if(turn!==revision)return;
      const undo=!!pair.undo_of;
      ui.el('h2',(undo?t('Undo join','Deshacer unión'):t('Keep','Conservar'))+' · '+p.keep.name,root);
      ui.el('p',(undo?t('Restore','Restaurar'):t('Duplicate','Duplicado'))+' · '+p.duplicate.name,root);
      const labels={transactions:['Posted deliveries','Entregas registradas'],lots:['Lots','Lotes'],
        lot_supplier_codes:['Supplier lot entries','Números de lote del proveedor'],receive_matches:['Delivery matches','Vínculos de entregas'],
        expected_receipts:['Purchase orders','Pedidos de compra'],supplier_product_aliases:['Product names','Nombres de producto'],
        search_aliases:['Search aliases','Alias de búsqueda']};
      const list=ui.el('ul',undefined,root);
      for(const [k,label] of Object.entries(labels))ui.el('li',t(...label)+' · '+p.counts[k],list);
      if(p.product_names.length)ui.el('p',p.product_names.join(' · '),root);
      ui.el('p',t('Search names','Nombres de búsqueda')+' ('+p.search_names.length+') · '+p.search_names.join(' · '),root);
      ui.el('p',t('Stock, lot codes and old receipts stay unchanged. Undo restores the original links. Later work stays where it was recorded.',
        'No cambian las existencias, los códigos de lote ni los recibos anteriores. Deshacer restaura los vínculos originales. El trabajo posterior queda donde se registró.'),root);
      const form=ui.el('form',undefined,root);
      const reason=ui.el('textarea',undefined,ui.el('label',t('Reason','Motivo'),form));
      reason.required=true;reason.maxLength=1000;
      const who=select(form,t('Who is pressing the button?','¿Quién presiona el botón?'),[['michael','Michael'],['assistant',t('Assistant on owner instruction','Asistente autorizado por el dueño')]]);
      const label=ui.el('label',t('Exact words of approval','Palabras exactas de autorización'),form);
      const words=ui.el('textarea',undefined,label);words.maxLength=2000;label.hidden=true;
      who.onchange=()=>{label.hidden=who.value!=='assistant';words.required=!label.hidden;};
      const send=ui.el('button',undo?t('Confirm undo','Confirmar que se deshace la unión'):t('Confirm join','Confirmar unión'),form);
      form.onsubmit=async e=>{
        e.preventDefault();if(send.disabled)return;
        if(!reason.value.trim())return ui.notice(t('Enter the reason.','Escribe el motivo.'),'error');
        send.disabled=true;
        try{
          const saved=await ui.request('/supplier-joins/confirm',{...pair,preview:p.preview,reason:reason.value,
            pressed_by:who.value,...(who.value==='assistant'?{go_ahead_words:words.value}:{})});
          if(turn!==revision)return;
          ui.notice(t('Recorded','Registrado')+' #'+saved.id,'success');load();
        }catch(e){if(turn===revision){error(e);send.disabled=false;}}
      };
    }catch(e){if(turn===revision)error(e);}
  }
  async function load(){
    clear();const turn=revision;
    try{
      const data=await ui.request('/supplier-joins',undefined,{read:true});
      if(turn!==revision)return;
      const choices=data.suppliers.map(s=>[s.id,s.name+' · #'+s.id]);
      const form=ui.el('form',undefined,root);
      const keep=select(form,t('Keep','Conservar'),choices), old=select(form,t('Duplicate','Duplicado'),choices);
      ui.el('button',t('Preview','Vista previa'),form);
      form.onsubmit=e=>{e.preventDefault();review({keep_id:+keep.value,duplicate_id:+old.value});};
      if(data.joins.length)ui.el('h2',t('Current joins','Uniones activas'),root);
      for(const j of data.joins){
        const row=ui.el('article',undefined,root);row.className='week-row';
        ui.el('p','#'+j.id+' · '+j.duplicate+' → '+j.kept+' · '+j.reason,row);
        button(row,t('Preview undo','Revisar antes de deshacer'),()=>review({keep_id:j.keep_id,duplicate_id:j.duplicate_id,undo_of:j.id}));
      }
    }catch(e){if(turn===revision)error(e);}
  }
  window.addEventListener('ledger-signout',clear);
  window.addEventListener('ledger-auth',load);
  window.addEventListener('ledger-language',load);
  ui.ready.then(on=>{if(on&&ui.session.token)load();}).catch(()=>{});
})();
