/* End-of-day check of the Ready orders (migration 117; card B71). Arturo answers for each order: still in
   the ready area, or Shipped. An answer is only a record; an order answered Shipped stays here, with a link
   to its Ship form, until the shipment is in FL. FL decides who may see and answer. */
(() => {
  const ui=FLLedger;ui.bind();let data=null,revision=0,person=0,saving=-1;   // saving: the person whose answer is on its way
  const keys=new Map();
  const content=document.getElementById('content');
  const day=value=>new Date(value+'T12:00:00Z').toLocaleDateString(ui.lang==='es'?'es-US':'en-US',{timeZone:'UTC',month:'short',day:'numeric'});
  const time=value=>new Date(value).toLocaleTimeString(ui.lang==='es'?'es-US':'en-US',{timeZone:'America/New_York',hour:'numeric',minute:'2-digit'});
  const plantDay=value=>new Date(value).toLocaleDateString(ui.lang==='es'?'es-US':'en-US',{timeZone:'America/New_York',month:'short',day:'numeric'});
  const words={in_ready_area:['Still in the ready area','Sigue en el área de listos'],shipped:['Shipped','Enviado']};
  const said=a=>ui.t(words[a.answer][0]+' · '+a.checked_by+' · '+time(a.checked_at),words[a.answer][1]+' · '+a.checked_by+' · '+time(a.checked_at));
  function line(parent,en,es){const p=ui.el('p',ui.t(en,es),parent);p.className='notice-meta';return p;}
  // The same tap sent again after a lost answer keeps its number, so it is one answer.
  function key(id,answer){const k=id+':'+answer;if(!keys.has(k))keys.set(k,window.crypto?.randomUUID?.()||'rc-'+Date.now().toString(36)+'-'+Math.random().toString(36).slice(2,12));return keys.get(k);}

  const plantToday=()=>new Date().toLocaleDateString('en-CA',{timeZone:'America/New_York'});

  function order(o){
    const card=ui.el('article',undefined,content);card.className='notice-item '+(o.today?'read':'unread');card.dataset.orderId=o.id;
    ui.el('h2',o.customer+(o.ship_date?' · '+day(o.ship_date):''),card);
    if(o.late){const p=ui.el('p',ui.t('The ship date has passed','La fecha de envío ya pasó'),card);p.className='notice';}
    line(card,o.order_number+(o.customer_po?' · PO '+o.customer_po:'')+(o.ready_at?' · Ready since '+plantDay(o.ready_at):''),o.order_number+(o.customer_po?' · PO '+o.customer_po:'')+(o.ready_at?' · Listo desde '+plantDay(o.ready_at):''));
    if(o.today)ui.el('p',ui.t('Today: ','Hoy: ')+said(o.today),card).dataset.today=o.today.answer;
    if(o.said_shipped_on){const p=ui.el('p',ui.t('Answered Shipped on '+day(o.said_shipped_on)+'. The shipment is not in FL yet. Record it: ','Se respondió Enviado el '+day(o.said_shipped_on)+'. El envío aún no está en FL. Regístralo: '),card);p.className='notice';const a=ui.el('a',ui.t('Open the Ship form','Abrir el formulario de envío'),p);a.href='entry.html?action=ship&order='+o.id;}
    const actions=ui.el('div',undefined,card);actions.className='notice-actions';
    // Pallet entry (card B28): what is on the pallets against the order. Only when FL says pallet entry is on
    // (`pallet_entry`, migration 125): without it the Pallets page has nothing to show.
    if(data.pallet_entry===true){const pallets=ui.el('a',ui.t('Pallets','Tarimas'),actions);pallets.href='pallets.html?order='+o.id;pallets.dataset.pallets='';}
    for(const answer of ['in_ready_area','shipped']){if(o.today?.answer===answer)continue;
      const b=ui.el('button',ui.t(words[answer][0],words[answer][1]),actions);b.type='button';b.dataset.answer=answer;if(!o.today)b.className='primary';
      b.onclick=async()=>{if(saving===person)return;const mine=saving=person;b.disabled=true;revision++;   // a list asked for before this tap is old
        try{const r=await ui.request('/ready-check/'+o.id,{answer,client_request_id:key(o.id,answer)});if(mine!==person)return;keys.clear();data=r;document.getElementById('notice').hidden=true;render();}
        catch(error){if(mine===person&&error?.status>=400&&error.status<500)keys.delete(o.id+':'+answer);b.disabled=false;if(mine===person)ui.failure(error);}finally{if(saving===mine)saving=-1;}};}}

  function history(){
    const days=new Map();for(const h of data.history){if(!days.has(h.day))days.set(h.day,[]);days.get(h.day).push(h);}
    if(!days.size)return;
    const box=ui.el('details',undefined,content);box.className='panel';box.dataset.history='';ui.el('summary',ui.t('Checks on record, last 14 days','Revisiones guardadas, últimos 14 días'),box);
    for(const [d,list] of days){ui.el('h3',day(d),box);const ul=ui.el('ul',undefined,box);for(const h of list)ui.el('li',h.customer+' · '+h.order_number+' · '+said(h),ul);}}

  function render(){content.replaceChildren();if(!data)return;
    if(!data.available){ui.el('p',ui.t(data.message,data.message_es),content);return;}
    const bar=ui.el('div',undefined,content);bar.className='notice-actions';const refresh=ui.el('button',ui.t('Refresh','Actualizar'),bar);refresh.type='button';refresh.onclick=load;
    const left=ui.el('h2',!data.orders.length?ui.t('No order is waiting as Ready.','Ningún pedido está en espera como Listo.'):data.to_check?ui.t('Still to check today: '+data.to_check+' of '+data.orders.length,'Faltan por revisar hoy: '+data.to_check+' de '+data.orders.length):ui.t('Every Ready order is checked today.','Todos los pedidos listos están revisados hoy.'),content);left.dataset.left=String(data.to_check);
    [...data.orders].sort((a,b)=>Number(!!a.today)-Number(!!b.today)).forEach(order);history();}
  async function load(){if(saving===person)return;const mine=++revision;try{const r=await ui.request('/ready-check');if(mine!==revision)return;data=r;keys.clear();   // the list shows what is on record: lost taps are over
      document.getElementById('notice').hidden=true;render();}
    catch(error){if(mine===revision){data=null;render();ui.failure(error);}}}
  function switched(){revision++;person++;data=null;keys.clear();render();load();}
  // After midnight, or back on this tab the next day, yesterday's answers are not today's.
  function dayPassed(){if(data?.available&&data.day!==plantToday())load();}
  document.addEventListener('visibilitychange',()=>{if(!document.hidden)dayPassed();});setInterval(dayPassed,60000);
  window.addEventListener('ledger-language',render);window.addEventListener('ledger-auth',switched);window.addEventListener('ledger-signout',()=>{revision++;person++;data=null;keys.clear();render();});
  if(window.FLPersonSelect&&typeof window.FLPersonSelect.on==='function')window.FLPersonSelect.on(switched);
  ui.ready.then(on=>{if(on)load();}).catch(()=>{});
})();
