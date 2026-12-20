(() => {
  const ui=FLLedger, content=document.getElementById('content');
  ui.bind();
  let revision=0;
  function clear(){revision++;content.replaceChildren();}
  async function load(){
    clear();
    const mine=revision;
    try{
      const data=await ui.request('/stock-levels');
      if(mine!==revision)return;
      document.getElementById('notice').hidden=true;
      const owner=data.person==='Michael', fields=[];
      const items=data.items.filter(row=>!owner||row.proposal);
      ui.el('p',owner?ui.t('Check each amount. Change it if needed, then approve that item.',
        'Revisa cada cantidad. Cámbiala si es necesario y luego aprueba ese artículo.'):
        ui.t('Enter a low stock amount for each item you want to propose. Blank items stay as they are until you send a proposal and Michael approves it.',
        'Escribe la cantidad que propones para cada artículo. Los campos en blanco quedan igual. Michael debe aprobar cada cambio.'),content);
      if(!items.length)ui.el('p',ui.t('Nothing waiting.','Nada pendiente.'),content);
      const list=ui.el('form',undefined,content);
      list.onsubmit=e=>e.preventDefault();
      let listId=crypto.randomUUID();
      list.addEventListener('input',()=>{listId=crypto.randomUUID();});
      for(const row of items){
        const box=ui.el('article',undefined,list);box.className='notice-item';
        ui.el('h2',row.name+' · '+row.unit,box);
        // No level means no warning (issue 490, item 7): say so instead of showing an amount FL does not use.
        const none=row.current===null||row.current===undefined;
        ui.el('p',ui.t('Current amount: '+(none?'none set':row.current),'Cantidad actual: '+(none?'sin definir':row.current)),box);
        if(row.proposal)ui.el('p',ui.t('Waiting for approval: '+row.proposed,'Pendiente de aprobación: '+row.proposed),box);
        if(!owner&&row.proposal)continue;
        const label=ui.el('label',owner?ui.t('Amount to approve','Cantidad para aprobar'):ui.t('Proposed amount','Cantidad propuesta'),box);
        const input=ui.el('input',undefined,label);
        input.type='number';input.min='0';input.step='0.0001';input.inputMode='decimal';input.required=owner;
        if(owner){
          input.value=row.proposed;
          const approve=ui.el('button',ui.t('Approve amount','Aprobar cantidad'),box);
          approve.type='button';
          approve.onclick=async()=>{
            if(!input.reportValidity())return;
            approve.disabled=input.disabled=true;
            try{
              await ui.request('/stock-levels/'+row.proposal+'/approve',{amount:input.value});
              if(mine!==revision)return;
              box.replaceChildren();
              ui.el('p',ui.t('Approved: ','Aprobado: ')+row.name+' · '+input.value+' '+row.unit,box);
            }catch(e){if(mine===revision){approve.disabled=input.disabled=false;ui.failure(e);}}
          };
        }else fields.push({id:row.id,input});
      }
      if(owner||!fields.length)return;
      const send=ui.el('button',ui.t('Send list to Michael','Enviar lista a Michael'),list);
      send.className='primary';
      list.onsubmit=async event=>{
        event.preventDefault();
        const changes=fields.filter(f=>f.input.value!=='').map(f=>({product_id:f.id,amount:f.input.value}));
        if(!changes.length){ui.notice(ui.t('Enter at least one amount.','Escribe al menos una cantidad.'));return;}
        if(send.disabled)return;
        send.disabled=list.inert=true;
        try{
          await ui.request('/stock-levels',{list_id:listId,items:changes});
          if(mine===revision){await load();ui.notice(ui.t('Sent to Michael.','Se envió a Michael.'));}
        }catch(e){if(mine===revision){send.disabled=list.inert=false;ui.failure(e);}}
      };
    }catch(e){if(mine===revision)ui.failure(e);}
  }
  window.addEventListener('ledger-auth',load);
  window.addEventListener('ledger-signout',clear);
  window.FLPersonSelect?.on?.(load);
  ui.ready.then(on=>{if(on)load();}).catch(()=>{});
})();
