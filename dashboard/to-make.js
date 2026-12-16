/* To make (card B52). Read only: what all open orders together are short, per product, the earliest date
   wanted, whether the ingredients are enough, and the next expected delivery of what is missing. Factory
   Ledger works it out from the ledger each time; this page only shows it and reloads it by itself. */
(() => {
  const ui=FLLedger;ui.bind();let data=null,revision=0,timer=null;
  const content=document.getElementById('content');
  const lb=n=>ui.formatNumber(Math.abs(Number(n))<10?Math.round(Number(n)*10)/10:Math.round(Number(n)))+' lb';
  const locale=()=>ui.lang==='es'?'es-US':'en-US';
  const day=value=>{try{return new Date(value+'T12:00:00Z').toLocaleDateString(locale(),{timeZone:'UTC',month:'short',day:'numeric'});}catch(e){return value;}};
  const time=value=>{try{return new Date(value).toLocaleTimeString(locale(),{timeZone:'America/New_York',hour:'numeric',minute:'2-digit'});}catch(e){return '';}};
  function line(parent,en,es,cls){const p=ui.el('p',ui.t(en,es),parent);p.className=cls||'notice-meta';return p;}
  function delivery(d){
    if(!d)return ['no delivery expected yet','aún no se espera entrega'];
    const from=d.supplier?' · '+d.supplier:'',po=(d.reference_number?' · PO '+d.reference_number:'')+(d.oats_kind==='yoshon'?' · Yoshon':d.oats_kind==='regular'?' · Regular':'');
    if(!d.expected_date)return [lb(d.expected_lb)+' ordered, no date given'+from+po,lb(d.expected_lb)+' pedidas, sin fecha'+from+po];
    return ['next delivery '+day(d.expected_date)+', '+lb(d.expected_lb)+from+po,'próxima entrega '+day(d.expected_date)+', '+lb(d.expected_lb)+from+po];}

  function ingredients(card,item){
    if(item.how==='buy'){const d=delivery(item.next_delivery);
      line(card,'Bought, not made here: '+d[0],'Se compra, no se hace aquí: '+d[1],'notice-body').dataset.ingredients='buy';return;}
    if(item.ingredients==='unknown'){line(card,'Factory Ledger has no complete recipe for this, so it cannot check every ingredient.','Factory Ledger no tiene la receta completa, así que no puede revisar todos los ingredientes.','notice-body').dataset.ingredients='unknown';}
    else if(item.ingredients==='enough'){line(card,item.leftover_lb>0&&item.batches===0?'Ingredients: enough. No batch of its own.':item.batches===0?'Enough already made to pack it.':item.how==='repack'?'Enough to pack it.':'Ingredients: enough.',
      item.leftover_lb>0&&item.batches===0?'Ingredientes: suficientes. No necesita lote propio.':item.batches===0?'Ya hay suficiente hecho para empacarlo.':item.how==='repack'?'Suficiente para empacarlo.':'Ingredientes: suficientes.','notice-body').dataset.ingredients='enough';}
    if(!item.missing.length)return;
    const head=line(card,item.how==='repack'?'Not enough to pack it:':'Ingredients: short.',item.how==='repack'?'No alcanza para empacarlo:':'Ingredientes: faltan.','notice-body');head.dataset.ingredients='short';head.className='notice-body to-make-short';
    const list=ui.el('ul',undefined,card);
    for(const m of item.missing){const d=delivery(m.next_delivery);const li=ui.el('li',ui.t(m.product+(m.yoshon_only?' (Yoshon)':'')+': short '+lb(m.short_lb)+' of '+lb(m.needed_lb)+' · '+d[0],m.product+(m.yoshon_only?' (Yoshon)':'')+': faltan '+lb(m.short_lb)+' de '+lb(m.needed_lb)+' · '+d[1]),list);li.dataset.missing=m.product_id;}}

  function product(item){
    const card=ui.el('article',undefined,content);card.className='notice-item unread';card.dataset.productId=item.product_id;
    const cases=item.short_cases?[' ('+ui.formatNumber(item.short_cases)+(item.short_cases===1?' case)':' cases)'),' ('+ui.formatNumber(item.short_cases)+(item.short_cases===1?' caja)':' cajas)')]:['',''];
    ui.el('h2',item.product+' · '+ui.t('short '+lb(item.short_lb)+cases[0],'faltan '+lb(item.short_lb)+cases[1]),card);
    const first=item.first_date?['Wanted first on '+day(item.first_date),'Se pide primero para el '+day(item.first_date)]:['No date wanted','Sin fecha pedida'];
    const held=item.held_lb>0?[' · '+lb(item.held_lb)+' more on hold, not counted',' · '+lb(item.held_lb)+' más retenidas, no cuentan']:['',''];
    line(card,first[0]+' · '+lb(item.owed_lb)+' still to ship · '+lb(item.on_hand_lb)+' in stock'+held[0],first[1]+' · '+lb(item.owed_lb)+' por enviar · '+lb(item.on_hand_lb)+' en inventario'+held[1]);
    if(item.planned_lb>0)line(card,lb(item.planned_lb)+' of this is on a planned run',lb(item.planned_lb)+' de esto está en una producción planeada');
    if(item.leftover_lb>0)line(card,'Uses '+lb(item.leftover_lb)+' left over from the batches above','Usa '+lb(item.leftover_lb)+' que sobran de los lotes de arriba');
    if(item.batches>0)line(card,ui.formatNumber(item.batches)+(item.batches===1?' batch':' batches')+' to make'+(item.source&&item.source.free_lb>0?', after using '+lb(item.source.free_lb)+' already made':''),
      ui.formatNumber(item.batches)+(item.batches===1?' lote':' lotes')+' por hacer'+(item.source&&item.source.free_lb>0?', después de usar '+lb(item.source.free_lb)+' ya hechas':''));
    ingredients(card,item);
    const box=ui.el('details',undefined,card);ui.el('summary',ui.t(item.orders.length===1?'1 order is short':item.orders.length+' orders are short',item.orders.length===1?'Falta para 1 pedido':'Falta para '+item.orders.length+' pedidos'),box);
    const list=ui.el('ul',undefined,box);
    for(const o of item.orders)ui.el('li',o.customer+' · '+(o.requested_ship_date?day(o.requested_ship_date):ui.t('no date wanted','sin fecha pedida'))+' · '+o.order_number+' · '+ui.t('short '+lb(o.short_lb)+' of '+lb(o.remaining_lb),'faltan '+lb(o.short_lb)+' de '+lb(o.remaining_lb)),list);}

  function render(){content.replaceChildren();if(!data)return;
    const bar=ui.el('div',undefined,content);bar.className='notice-actions';
    const refresh=ui.el('button',ui.t('Refresh','Actualizar'),bar);refresh.type='button';refresh.dataset.refresh='';refresh.onclick=()=>load();
    line(bar,'Counted at '+time(data.as_of),'Contado a las '+time(data.as_of));
    if(!data.items.length)line(content,'Nothing to make: there is enough stock for every open order.','Nada por hacer: hay inventario suficiente para todos los pedidos abiertos.','notice-body');
    data.items.forEach(product);}
  // Quiet reload: never while a list of orders is open, and a failed one keeps what is on the screen.
  async function load(quiet){const mine=++revision;
    try{const r=await ui.request('/production/to-make',undefined,{background:!!quiet});if(mine!==revision)return;
      if(quiet&&content.querySelector&&content.querySelector('details[open]'))return;
      data=r;document.getElementById('notice').hidden=true;render();}
    catch(error){if(mine===revision&&!quiet){data=null;render();ui.failure(error);}}}
  function again(){if(data&&!document.hidden)load(true);}
  function switched(){revision++;data=null;render();load();}
  window.addEventListener('ledger-language',render);window.addEventListener('ledger-auth',switched);window.addEventListener('ledger-signout',()=>{revision++;data=null;render();});
  if(window.FLPersonSelect&&typeof window.FLPersonSelect.on==='function')window.FLPersonSelect.on(switched);
  document.addEventListener('visibilitychange',again);
  ui.ready.then(on=>{if(on)load();timer=timer||window.setInterval(again,120000);}).catch(()=>{});
})();
