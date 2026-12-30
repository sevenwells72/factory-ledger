/* Stock reads the same response for all four views, Home and the floor queue.
   No shortage or allocation is calculated by the browser. */
(function(root){
  'use strict';
  function buying(catalog,today) {
    return catalog.filter(p=>p.kind==='ingredient'&&!p.archived).map(p=>{
      const days=p.used_lb>0?30*Math.max(0,p.on_hand_lb)/p.used_lb:Infinity;
      const incoming=p.deliveries.filter(d=>d.expected_date&&d.expected_date>=today);
      const checkOrder=!incoming.length&&p.deliveries.length>0;
      const status=incoming.length?'ordered':days<=14?'now':days<=30?'soon':'';
      const needsAction=status==='now'||(status==='soon'&&checkOrder);
      return {...p,days,status,checkOrder,needsAction,deliveries:incoming.length?incoming:p.deliveries};
    }).sort((a,b)=>a.days-b.days||a.name.localeCompare(b.name));
  }
  function groups(data) {
    const catalog=new Map(data.catalog.map(p=>[p.product_id,p]));
    const short=data.items.filter(i=>catalog.has(i.product_id));
    const ids=new Set(short.map(item=>item.product_id));
    const enough=data.catalog.filter(p=>p.owed_lb>0&&!ids.has(p.product_id));
    const extra=data.catalog.filter(p=>!p.archived&&p.kind==='finished'&&!p.owed_lb&&(p.on_hand_lb||p.held_lb||p.lots.length));
    return {catalog,short,enough,extra,buy:buying(data.catalog,data.today)};
  }
  const balance=p=>p.on_hand_lb+p.held_lb;
  const exceptional=p=>p.held_lb!==0||p.on_hand_lb<0||p.lots.some(l=>l.held||l.lb<0);
  const hasStock=p=>p.on_hand_lb!==0||exceptional(p);
  function inventoryRows(catalog,filters,archived=false){
    const query=(filters.search||'').toLowerCase().trim();
    return catalog.filter(p=>(!p.archived||archived||exceptional(p))&&
      (filters.zero||hasStock(p))&&(!filters.kind||filters.kind===p.kind)&&(!filters.family||filters.family===p.family)&&
      [p.name,p.sku,...p.lots.map(l=>l.code)].some(v=>v&&v.toLowerCase().includes(query)))
      .sort((a,b)=>balance(b)-balance(a)||a.name.localeCompare(b.name));
  }
  function recipeGroups(catalog,showEmpty){
    const active=catalog.filter(p=>!p.archived);
    const sections={granola:[],coconut:[],other:[]};
    const byParent=new Map();
    for(const p of active){
      if(p.kind!=='finished'||!p.parent)continue;
      if(!byParent.has(p.parent))byParent.set(p.parent,[]);
      byParent.get(p.parent).push(p);
    }
    let waiting=0;
    for(const p of active){
      if(p.kind!=='batch'&&!p.recipe.length&&!byParent.has(p.product_id))continue;
      const children=byParent.get(p.product_id)||[];
      // A finished item with a direct formula is already packed, never add it
      // again to the pounds of batch waiting to be packed.
      const direct=p.kind==='finished'&&p.recipe.length>0;
      const goods=(direct?[p,...children]:children).filter(c=>showEmpty||hasStock(c));
      const section=['granola','coconut'].includes(p.family)?p.family:'other';
      const pounds=direct?0:p.on_hand_lb;
      if(section==='granola'&&p.kind==='batch')waiting+=pounds;
      if(showEmpty||hasStock(p)||goods.length)sections[section].push({p,goods,pounds,direct});
    }
    for(const rows of Object.values(sections))rows.sort((a,b)=>b.pounds-a.pounds||a.p.name.localeCompare(b.p.name));
    return {sections,waiting};
  }
  if(typeof module!=='undefined'){module.exports={groups,buying,inventoryRows,recipeGroups};return;}
  const layout=root.FLLayout;
  if(!layout)return;
  const {t,locale}=layout;
  const $=s=>document.querySelector(s);
  const n=x=>Number(x).toLocaleString(locale(),{maximumFractionDigits:4});
  const lb=x=>n(x)+' lb';
  const day=d=>d?layout.home.date(d):t('No date given','Sin fecha');
  const hold=x=>x?t(' · On hold ',' · Retenido ')+lb(x):'';
  const names={fill:t('Can I fill my orders?','¿Puedo surtir mis pedidos?'),buy:t('What do I need to buy?','¿Qué necesito comprar?'),
    follow:t('Follow each product','Seguir cada producto'),all:t('Everything in one list','Todo en una lista')};
  const kind={finished:t('Finished goods','Productos terminados'),batch:t('Batches','Lotes'),ingredient:t('Ingredients','Ingredientes')};
  const families={granola:'Granola',graham:'Graham',coconut:t('Coconut','Coco'),chips:t('Chips','Chispas'),sprinkles:t('Sprinkles','Grageas'),other:t('Other','Otros')};
  const params=new URLSearchParams(location.search);
  let view=Object.hasOwn(names,params.get('view'))?params.get('view'):null;
  let data,model,body,api,unavailable=false;
  const current=()=>view||(layout.person()==='Arturo'?'follow':'fill');
  function add(parent,tag,text,cls){
    const el=document.createElement(tag);
    if(text!=null)el.textContent=text;
    if(cls)el.className=cls;
    parent.append(el);return el;
  }
  function details(parent,label){
    const box=add(parent,'details');add(box,'summary',label);return box;
  }
  function table(parent,columns,rows,draw){
    if(!rows.length){add(parent,'p',t('No items','Sin artículos'),'stock-empty');return;}
    const grid=add(parent,'table',null,'stock-grid'),head=add(add(grid,'thead'),'tr');
    columns.forEach(c=>add(head,'th',c).scope='col');
    const tbody=add(grid,'tbody');
    for(const item of rows){
      const row=add(tbody,'tr');
      const cells=columns.map((label,i)=>{
        const cell=add(row,i?'td':'th');cell.dataset.label=label;if(!i)cell.scope='row';return cell;
      });
      draw(item,...cells);
    }
  }
  function amount(p,x){
    if(!(p.case_size_lb>0)||p.kind!=='finished'||x<0)return lb(x);
    const cases=Math.floor(x/p.case_size_lb+1e-9);
    return lb(x)+' · '+n(cases)+' '+(cases===1?t('case','caja'):t('cases','cajas'));
  }
  function delivery(d){
    if(!d)return t('No delivery expected yet','Aún no se espera entrega');
    return [lb(d.expected_lb),day(d.expected_date),d.reference_number&&'PO '+d.reference_number,d.supplier,d.oats_kind].filter(Boolean).join(' · ');
  }
  function sourceFor(p){
    const source=model.catalog.get(p.parent);
    if(source)return source.name+' · '+lb(source.on_hand_lb)+hold(source.held_lb);
    return p.recipe.length?p.recipe.map(i=>model.catalog.get(i)?.name).filter(Boolean).join(', '):t('Purchased','Se compra');
  }
  function explain(cell,item){
    if(item.source)add(cell,'div',item.source.product+' · '+lb(item.source.free_lb)+t(' available',' disponibles'));
    if(!item.source&&item.how==='make')add(cell,'div',sourceFor(model.catalog.get(item.product_id)));
    if(item.how==='buy')add(cell,'div',t('Next delivery · ','Próxima entrega · ')+delivery(item.next_delivery));
    else if(item.ingredients==='unknown')add(cell,'div',t('Incomplete recipe. Cannot check every ingredient.','Receta incompleta. No se pueden revisar todos los ingredientes.'));
    else if(item.ingredients==='enough')add(cell,'div',item.batches===0&&!item.leftover_lb||item.how==='repack'?
      t('Enough to pack','Alcanza para empacar'):t('Enough ingredients','Ingredientes suficientes'));
    if(item.batches>0)add(cell,'div',n(item.batches)+(item.batches===1?t(' batch to make',' lote por producir'):t(' batches to make',' lotes por producir')));
    if(item.leftover_lb)add(cell,'div',lb(item.leftover_lb)+t(' from planned batches above',' de los lotes planeados arriba'));
    if(item.planned_lb)add(cell,'div',lb(item.planned_lb)+t(' on a planned run',' en producción planeada'));
    for(const m of item.missing){
      add(cell,'div',m.product+(m.yoshon_only?' (Yoshon)':'')+t(' · short ',' · faltan ')+lb(m.short_lb)+t(' of ',' de ')+lb(m.needed_lb));
      add(cell,'div',t('Next delivery · ','Próxima entrega · ')+delivery(m.next_delivery));
    }
    const orders=details(cell,t('Orders short','Pedidos incompletos')+' ('+item.orders.length+')');
    for(const o of item.orders)add(orders,'p',[o.order_number,o.customer,day(o.requested_ship_date),
      t('Short ','Faltan ')+lb(o.short_lb)+t(' of ',' de ')+lb(o.remaining_lb)].join(' · '));
  }
  function fill(){
    add(body,'p',t('Ready orders count first, then the earliest ship date. Held stock is excluded.','Primero cuentan los pedidos listos y luego la fecha de envío más próxima. Se excluye el inventario retenido.'));
    for(const [title,rows,short] of [[t('Short','Faltan'),model.short,true],[t('Enough','Suficiente'),model.enough,false],
      [t('In stock with no open order','En inventario sin pedido abierto'),model.extra,false]]){
      add(body,'h3',title+' · '+rows.length);
      table(body,[t('Product','Producto'),t('On hand','Disponible'),t('Ordered','Pedido'),short?t('Short','Falta'):t('Left over','Sobra'),
        t('What we have to make it from','Con qué podemos producirlo')],rows,(item,name,on,ordered,balance,from)=>{
        const p=model.catalog.get(item.product_id);
        name.textContent=p.name;
        if(short)add(name,'small',day(item.first_date));
        on.textContent=amount(p,item.on_hand_lb)+hold(item.held_lb);
        ordered.textContent=amount(p,item.owed_lb);
        if(short){
          balance.textContent=lb(item.short_lb)+(item.short_cases?' · '+n(item.short_cases)+t(' cases',' cajas'):'');
          balance.className='stock-urgent';explain(from,item);
        }else{
          balance.textContent=amount(p,item.on_hand_lb-item.owed_lb);
          from.textContent=sourceFor(p);
        }
      });
    }
  }
  function buy(){
    const link=add(body,'a',t('Set low stock amounts','Definir mínimos de inventario'),'stock-levels');
    link.href=layout.url('stock-levels.html');link.hidden=$('#stock-levels-link').hidden;
    const labels={now:t('Order now','Pedir ahora'),soon:t('Order soon','Pedir pronto'),ordered:t('On order','Ya pedido')};
    for(const slow of [false,true]){
      add(body,'h3',slow?t('Little or no recent use','Poco o ningún uso reciente'):t('Ingredients','Ingredientes'));
      table(body,[t('Ingredient','Ingrediente'),t('On hand','Disponible'),t('Used in 30 days','Uso en 30 días'),t('Days left','Días restantes'),t('Purchasing','Compras')],
        model.buy.filter(p=>(p.used_lb<1)===slow),(p,name,on,use,days,action)=>{
          name.textContent=p.name;on.textContent=lb(p.on_hand_lb)+hold(p.held_lb);use.textContent=lb(p.used_lb);
          days.textContent=Number.isFinite(p.days)?'≈ '+n(Math.round(p.days*10)/10):t('No use','Sin uso');
          if(p.status)add(action,'strong',labels[p.status],p.status==='now'?'stock-urgent':'');
          if(p.checkOrder)add(action,'div',t('Check the open order','Revisar la orden abierta'),'stock-check-order');
          for(const d of p.deliveries)add(action,'div',delivery(d));
        });
    }
  }
  function switchButton(parent,label,pressed,change){
    const button=add(parent,'button',label,'stock-choice');
    button.type='button';button.ariaPressed=String(pressed);
    button.onclick=()=>{button.ariaPressed=String(button.ariaPressed!=='true');change(button.ariaPressed==='true');};
    return button;
  }
  let showEmptyRecipes=false;
  function follow(){
    const summary=add(body,'div',null,'stock-recipe-summary');
    const total=add(summary,'strong');
    switchButton(summary,t('Show empty recipes and products','Mostrar recetas y productos sin inventario'),showEmptyRecipes,
      value=>{showEmptyRecipes=value;draw();});
    const grid=add(body,'div');
    function draw(){
      const {sections,waiting}=recipeGroups(data.catalog,showEmptyRecipes);
      total.textContent=t('Granola batch waiting to pack ','Granola por empacar ');
      add(total,'span',lb(waiting));
      grid.replaceChildren();
      for(const [family,rows] of Object.entries(sections)){
        add(grid,'h3',families[family],'production-category-label category-'+family);
        table(grid,[t('Recipe','Receta'),t('Waiting to pack','Por empacar'),t('Packed','Empacado')],rows,({p,goods,pounds,direct},name,batch,packed)=>{
          name.textContent=p.name;
          if(p.family==='coconut'){
            for(const id of p.recipe){
              const raw=model.catalog.get(id);
              if(raw?.family==='coconut')add(name,'small',raw.name+' · '+lb(raw.on_hand_lb)+hold(raw.held_lb));
            }
          }
          if(direct||p.family==='coconut')add(batch,'div',t('Packed right after making','Se empaca al terminar de producir'));
          if(!direct&&(p.family!=='coconut'||pounds||p.held_lb)){
            add(batch,'div',lb(pounds)+hold(p.held_lb));
            if(p.batch_lb>0)add(batch,'div','≈ '+n(Math.round(10*pounds/p.batch_lb)/10)+t(' batches',' lotes'));
          }
          for(const c of goods)add(packed,'div',c.name+' · '+amount(c,c.on_hand_lb)+hold(c.held_lb));
          if(!goods.length)packed.textContent=t('None packed','Sin empacar');
        });
      }
    }
    draw();
  }
  const filters={search:'',kind:'',family:'',zero:false};
  function all(){
    const tools=add(body,'div',null,'stock-tools');
    const input=add(tools,'input');input.type='search';input.value=filters.search;
    input.placeholder=input.ariaLabel=t('Search product, SKU or lot','Buscar producto, SKU o lote');
    input.oninput=()=>{filters.search=input.value;draw();};
    switchButton(tools,t('Show items with no stock','Mostrar artículos sin inventario'),filters.zero,value=>{filters.zero=value;draw();});
    const sets=add(body,'div',null,'stock-filters');
    for(const [key,label,options] of [['kind',t('All kinds','Todos los tipos'),kind],['family',t('All families','Todas las familias'),families]]){
      const select=add(sets,'select');select.ariaLabel=label;
      const group=add(sets,'div');group.role='group';group.ariaLabel=label;
      function choose(value){
        select.value=filters[key]=value;
        for(const button of group.children)button.ariaPressed=String(button.value===value);
        draw();
      }
      for(const [value,text] of [['',label],...Object.entries(options)]){
        select.add(new Option(text,value));
        const button=add(group,'button',text,'stock-choice');button.type='button';button.value=value;
        button.ariaPressed=String(value===filters[key]);button.onclick=()=>choose(value);
      }
      select.value=filters[key];select.onchange=()=>choose(select.value);
    }
    const manage=details(tools,t('Manage','Administrar'));
    manage.insertAdjacentHTML('beforeend',FLArchive.toolbar('stock'));
    let archived=FLArchive.showArchived('stock');
    const grid=add(body,'div');
    function draw(){
      grid.replaceChildren();
      const rows=inventoryRows(data.catalog,filters,FLArchive.showArchived('stock'));
      table(grid,[t('Product','Producto')+' · '+rows.length,t('Kind','Tipo'),t('Pounds','Libras'),t('Cases','Cajas'),t('Pallets','Tarimas'),t('Lots','Lotes')],
        rows,(p,name,type,pounds,cases,pallets,lots)=>{
          const owner=FLArchive.canArchive(),total=balance(p);
          name.textContent=p.name;
          if(p.sku)add(name,'small',p.sku);
          const controls=add(name,'span',null,'stock-admin');
          controls.innerHTML=FLArchive.rowCheckbox('stock',p,owner)+FLArchive.rowControls('stock',p,owner);
          type.textContent=kind[p.kind]+' · '+families[p.family];
          pounds.textContent=n(total)+hold(p.held_lb);
          if(p.on_hand_lb<0)pounds.className='stock-urgent';
          if(p.on_hand_lb<0&&p.held_lb)add(pounds,'small',t('Available ','Disponible ')+lb(p.on_hand_lb));
          if(p.case_size_lb>0&&p.kind==='finished'){
            const qty=Math.floor(total/p.case_size_lb+1e-9);
            cases.textContent=n(qty);
            pallets.textContent=api.fmtPallets(qty,p.panel,p.case_size_lb);
          }
          if(p.lots.length){
            const box=details(lots,t('Details','Detalles')+' ('+p.lots.length+')');
            for(const lot of p.lots){
              const link=add(box,'button',lot.code+' · '+lb(lot.lb)+(lot.held?t(' · ON HOLD',' · RETENIDO'):'')+
                (lot.received_at?' · '+new Date(lot.received_at).toLocaleDateString(locale(),{timeZone:'America/New_York'}):''),'lot-link');
              if(lot.tier)link.append(' · '+lot.tier);
              if(lot.hold_why)link.append(' · '+t(lot.hold_why,lot.hold_why_es||lot.hold_why));
              link.dataset.lot=lot.code;link.dataset.productId=p.product_id;
            }
          }
          add(lots,'a',t('Lot history','Historial de lotes')).href=layout.url('lot-history.html?product_id='+encodeURIComponent(p.product_id));
        });
      api.bindLotLinks(grid);
      FLArchive.bind(body,'stock',()=>{if(FLArchive.showArchived('stock')!==archived){archived=!archived;draw();}else load();},message=>add(tools,'p',message));
    }
    draw();
  }
  function render(){
    if(!body)return;
    body.replaceChildren();
    $('#tab-stock').querySelectorAll('[data-view]').forEach(b=>b.ariaPressed=String(current()===b.dataset.view));
    if(unavailable){add(body,'p',t('Stock failed to load. Refresh to retry.','No se pudo cargar el inventario. Actualiza para reintentar.'));return;}
    if(!data){body.textContent=t('Loading…','Cargando…');return;}
    add(body,'small',t('Updated ','Actualizado ')+new Date(data.as_of).toLocaleTimeString(locale(),{timeZone:'America/New_York'}));
    ({fill,buy,follow,all})[current()]();
  }
  function init(helpers){
    api=helpers;
    const tab=add($('.tab-bar'),'button','Stock','tab');tab.dataset.tab='stock';
    const page=add(document.body,'main',null,'tab-content');page.id='tab-stock';
    const panel=add(page,'section',null,'section');add(panel,'h2',t('Stock','Inventario'));
    const bar=add(panel,'div',null,'stock-views');
    for(const [key,label] of Object.entries(names)){
      const b=add(bar,'button',label);b.dataset.view=key;
      b.onclick=()=>{view=key;const url=new URL(location.href);url.searchParams.set('view',view);history.replaceState({},'',url);render();};
    }
    body=add(panel,'div',null,'stock-body');render();
    root.FLPersonSelect?.on(()=>{view=null;render();});
    // Preserve live To make updates without closing an order, lot or Manage menu.
    function refreshVisible(){
      if(!document.hidden&&page.classList.contains('active')&&!api.busy()&&
         !body.contains(document.activeElement)&&!body.querySelector('details[open]'))load();
    }
    document.addEventListener('visibilitychange',refreshVisible);
    setInterval(refreshVisible,120000);
    const levels=$('#stock-levels-link');
    new MutationObserver(()=>{if($('.stock-levels'))$('.stock-levels').hidden=levels.hidden;}).observe(levels,{attributes:true});
  }
  async function load(){
    const latest=api.beginLoad('stock-overview');
    try{
      const result=await api.fetchSalesAPI('/production/to-make?stock=true',{headers:{'X-FL-Background':'1'},bodyTimeoutMs:15000});
      if(!latest())return false;
      if(!Array.isArray(result.catalog)||!Array.isArray(result.items))throw Error('Stock unavailable');
      if(!result.today)result.today=new Date(result.as_of).toLocaleDateString('en-CA',{timeZone:'America/New_York'});
      model=groups(result);data=result;unavailable=false;
      $('#count-fill').textContent=model.short.length;
      $('#count-buy').textContent=model.buy.filter(p=>p.needsAction).length;
      layout.count('stock',model.short.length);
      layout.floorStock?.(data,model);
      render();api.markRefreshed('stock-overview');return true;
    }catch(error){
      if(!latest())return false;
      unavailable=true;$('#count-fill').textContent=$('#count-buy').textContent=t('Failed to load','Error de carga');
      layout.count('stock',null);layout.floorStock?.(null);render();api.setRefreshFailed('stock-overview',true);return false;
    }
  }
  function select(key){
    if(Object.hasOwn(names,key))$('#tab-stock [data-view="'+key+'"]').click();
  }
  layout.stock={init,load,select};
})(globalThis);
