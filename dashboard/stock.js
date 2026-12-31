/* Stock reads the same response for all four views, Home and the floor queue.
   No shortage or allocation is calculated by the browser. */
(function(root){
  'use strict';
  function buying(catalog,today,current){
    return catalog.filter(p=>p.kind==='ingredient'&&(!p.archived||current?.has(p.product_id))).map(p=>{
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
      [p.name,p.sku,...p.lots.map(l=>l.code)].some(v=>v!=null&&String(v).toLowerCase().includes(query)))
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
    const totals={granola:0,coconut:0,other:0};
    for(const p of active){
      if(p.kind!=='batch'&&!p.recipe.length&&!byParent.has(p.product_id))continue;
      const children=byParent.get(p.product_id)||[];
      // A finished item with a direct formula is already packed, never add it
      // again to the pounds of batch waiting to be packed.
      const direct=p.kind==='finished'&&p.recipe.length>0;
      const goods=(direct?[p,...children]:children).filter(c=>showEmpty||hasStock(c));
      const section=['granola','coconut'].includes(p.family)?p.family:'other';
      const pounds=direct?0:p.on_hand_lb;
      if(p.kind==='batch')totals[section]+=pounds;
      if(showEmpty||hasStock(p)||goods.length)sections[section].push({p,goods,pounds,direct});
    }
    for(const rows of Object.values(sections))rows.sort((a,b)=>b.pounds-a.pounds||a.p.name.localeCompare(b.p.name));
    return {sections,totals,waiting:totals.granola};
  }
  const zone='America/New_York';
  // Compare civil dates, not instants. Consecutive plant days may span 23 or 25 hours.
  function calendarDay(value){
    if(!/^\d{4}-\d\d-\d\d$/.test(value))return null;
    const ms=Date.parse(value+'T00:00:00Z');
    return Number.isFinite(ms)&&new Date(ms).toISOString().slice(0,10)===value?ms/86400000:null;
  }
  function daysFrom(date,today){
    const a=calendarDay(date),b=calendarDay(today);
    return a==null||b==null?null:a-b;
  }
  const wholeCases=(p,x)=>p.kind==='finished'&&p.case_size_lb>0&&Number.isFinite(x)&&x>=0?
    Math.floor(x/p.case_size_lb+1e-9):null;
  const orderCount=orders=>new Set(orders.map(o=>o.order_id??o.order_number)).size;
  if(typeof module!=='undefined'){module.exports={groups,buying,inventoryRows,recipeGroups,daysFrom,wholeCases,orderCount};return;}
  const layout=root.FLLayout;
  if(!layout)return;
  const {t,locale}=layout;
  const $=s=>document.querySelector(s);
  const unknown=t('Unknown','Desconocido');
  const numbers=new Intl.NumberFormat(locale(),{maximumFractionDigits:4});
  const n=x=>Number.isFinite(x)?numbers.format(x):unknown;
  const lb=x=>Number.isFinite(x)?n(x)+' lb':unknown;
  function day(date,weekday=true){
    if(calendarDay(date)==null)return t('Date unknown','Fecha desconocida');
    const options={timeZone:'UTC',month:'short',day:'numeric'};
    if(weekday)options.weekday='short';
    if(date.slice(0,4)!==data.today.slice(0,4))options.year='numeric';
    return new Date(date+'T00:00:00Z').toLocaleDateString(locale(),options);
  }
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
  function detailText(parent,text){
    // Keep each number and unit together, even within a longer explanation.
    for(const [i,part] of text.split(/([\d,.]+ (?:lb|cases?|cajas?|batches|batch|lotes?)\b|(?:PO|OC) \S+)/g).entries()){
      if(i%2)add(parent,'span',part,'stock-phrase');
      else parent.append(part);
    }
  }
  function productName(parent,name){
    // Keep stored spelling and punctuation. Wrap between phrases, not inside a pack size.
    const parts=(name||unknown).split(/(EXTRA-KOSHER\s*\(SS\)|(?:\d+\s*[×x]\s*)?\d+(?:\.\d+)?\s*(?:lb|oz|kg|cases?)\b|#\d+)/gi);
    for(const [i,part] of parts.entries()){
      if(!part)continue;
      if(i%2)add(parent,'span',part,/^EXTRA-KOSHER/i.test(part)?'stock-designation':'stock-unit');
      else parent.append(part);
    }
  }
  function dash(cell,label=t('Not applicable','No aplica')){
    const mark=add(cell,'span','—','stock-muted');
    mark.setAttribute('aria-hidden','true');
    add(cell,'span',label,'stock-sr');
  }
  function held(cell,p){
    if(p.held_lb)add(cell,'small',t('On hold ','Retenido ')+lb(p.held_lb),'stock-attention');
  }
  function gridFor(parent,style,label){
    const wrap=add(parent,'div',null,'stock-scroll');
    wrap.tabIndex=0;wrap.role='region';wrap.ariaLabel=label;
    const grid=add(wrap,'table',null,'stock-grid '+style);
    grid.ariaLabel=label;
    grid.dataset.stockKey=style==='stock-short'?style:style+'-'+label;
    return grid;
  }
  function table(parent,columns,rows,draw,style='',label=columns[0]){
    if(!rows.length){add(parent,'p',t('No items','Sin artículos'),'stock-empty');return;}
    const grid=gridFor(parent,style,label),head=add(add(grid,'thead'),'tr');
    columns.forEach(c=>add(head,'th',c).scope='col');
    const tbody=add(grid,'tbody');
    for(const item of rows){
      const row=add(tbody,'tr');
      const cells=columns.map((_,i)=>{
        const cell=add(row,i?'td':'th');if(!i)cell.scope='row';return cell;
      });
      draw(item,...cells);
    }
  }
  function status(cell,text,tone=''){
    const line=add(cell,'strong',null,'stock-status '+tone);
    if(tone)add(line,'span',tone==='stock-ready'?'✓':'!','stock-symbol').ariaHidden='true';
    line.append(text);
    return line;
  }
  function due(cell,item){
    const delta=daysFrom(item.first_date,data.today);
    if(delta==null){cell.textContent=t('Date unknown','Fecha desconocida');return;}
    const earliest=orderCount(item.orders)>1;
    const label=delta<0?n(-delta)+(delta===-1?t(' day late',' día de retraso'):t(' days late',' días de retraso')):
      delta===0?t('Due today','Para hoy'):delta===1?t('Due tomorrow','Para mañana'):
      t('Due ','Para el ')+day(item.first_date,false);
    add(cell,'strong',label,delta<0?'stock-blocked':'');
    if(delta<=1)add(cell,'small',(earliest?t('Earliest · ','Primera · '):'')+day(item.first_date));
    else if(earliest)add(cell,'small',t('Earliest date','Primera fecha'));
  }
  function quantity(cell,p,x,cases=wholeCases(p,x)){
    if(cases!=null)add(cell,'strong',n(cases)+' '+(cases===1?t('case','caja'):t('cases','cajas')),'stock-unit');
    add(cell,cases!=null?'small':'strong',lb(x),'stock-unit');
  }
  function deliveryStatus(d){
    const delta=daysFrom(d.expected_date,data.today);
    if(delta==null)return [t('Ordered · Delivery date missing','Pedido · Falta la fecha de entrega'),'stock-attention'];
    if(delta<0)return [t('Delivery overdue','Entrega atrasada')+' · '+day(d.expected_date),'stock-blocked'];
    return [t('Delivery expected','Entrega prevista')+' · '+day(d.expected_date)];
  }
  function showDelivery(cell,d,neededBy){
    status(cell,...deliveryStatus(d));
    if(daysFrom(d.expected_date,neededBy)>0){
      add(cell,'small',t('After needed-by date','Después de la fecha necesaria')+' · '+day(neededBy),'stock-blocked');
    }
    const ref=d.reference_number?t('PO ','OC ')+d.reference_number:t('PO number missing','Falta el número de OC');
    const supplier=d.supplier||t('Supplier unknown','Proveedor desconocido');
    const missing=calendarDay(d.expected_date)==null;
    detailText(add(cell,'div',null,'stock-po'),
      [lb(d.outstanding_lb??d.expected_lb),ref,!missing&&supplier,d.oats_kind].filter(Boolean).join(' · '));
    if(missing)add(cell,'small',d.supplier?t('Ask '+supplier+' for a delivery date','Pedir a '+supplier+' la fecha de entrega'):
      supplier+' · '+t('Check the open order','Revisar la orden abierta'),'stock-check-order');
  }
  function eligible(d,need){
    return !need.yoshon_only||!d.oats_kind||d.oats_kind==='yoshon';
  }
  function compareOrders(cell,orders,need){
    // Receipts store four decimals. Compare exact units for the whole open list,
    // never a lone next_delivery or a sum of possibly overlapping shortages.
    if(!orders.length||!Number.isFinite(need.short_lb))return;
    let total=0;
    for(const d of orders){
      const pounds=d.outstanding_lb??d.expected_lb;
      if(!Number.isFinite(pounds)||pounds<=0)return;
      total+=Math.round(pounds*10000);
    }
    if(total>=Math.round(need.short_lb*10000))return;
    const ordered=lb(total/10000),short=lb(need.short_lb);
    detailText(add(cell,'small',null,'stock-po-gap stock-attention'),
      t(ordered+' on order · less than the '+short+' short',ordered+' en pedido · menos de las '+short+' que faltan'));
  }
  function supply(cell,need,neededBy){
    const orders=model.catalog.get(need.product_id)?.deliveries??need.deliveries;
    // A Regular PO cannot cover a Yoshon-only shortage. The server prioritizes
    // explicitly marked orders over the older ones with no mark.
    const matches=need.yoshon_only?orders?.filter(d=>eligible(d,need))
      .sort((a,b)=>Number(!!b.oats_kind)-Number(!!a.oats_kind)):orders;
    if(!matches?.length){
      if(need.next_delivery){
        showDelivery(cell,need.next_delivery,neededBy);
        return;
      }
      if(!matches&&need.next_delivery===undefined){
        add(cell,'small',t('Delivery information unavailable','Información de entrega no disponible'));return;
      }
      const message=need.yoshon_only?t('No matching open PO','Sin OC abierta compatible'):
        t('No open purchase order','Sin orden de compra abierta');
      if(need.how==='buy')status(cell,message,'stock-attention');
      else add(cell,'small',message);
      return;
    }
    compareOrders(cell,matches,need);
    for(const d of matches)showDelivery(cell,d,neededBy);
  }
  function blockers(cell,item){
    for(const m of item.missing){
      const row=add(cell,'div',null,'stock-missing');
      productName(add(row,'b'),m.product);
      detailText(row,(m.yoshon_only?' (Yoshon)':'')+' · '+t(lb(m.short_lb)+' short of '+lb(m.needed_lb)+' required',
        'Faltan '+lb(m.short_lb)+' de '+lb(m.needed_lb)+' requeridas'));
      supply(cell,m,item.first_date);
    }
  }
  function explain(cell,item){
    const p=model.catalog.get(item.product_id);
    const batches=item.batches>0?n(item.batches)+(item.batches===1?t(' batch',' lote'):t(' batches',' lotes')):'';
    if(item.how==='buy')supply(cell,item,item.first_date);
    else if(item.ingredients==='unknown'){
      status(cell,t('Incomplete recipe','Receta incompleta'),'stock-attention');
      add(cell,'small',t('Cannot check every ingredient.','No se pueden revisar todos los ingredientes.'));
    }else if(item.ingredients==='short'){
      status(cell,batches?batches+(item.batches===1?t(' blocked',' bloqueado'):t(' blocked',' bloqueados')):
        t('Packing blocked','Empaque bloqueado'),'stock-blocked');
    }else if(item.ingredients==='enough'){
      if(item.how==='repack'||(item.batches===0&&!item.leftover_lb))status(cell,t('Enough to pack','Alcanza para empacar'),'stock-ready');
      else {
        const ready=status(cell,t('Ingredients available','Ingredientes disponibles'),'stock-ready');
        if(batches)add(ready,'span',batches+t(' to make',' por producir'),'stock-work');
      }
    }else status(cell,t('Availability unknown','Disponibilidad desconocida'));
    blockers(cell,item);
    if(item.leftover_lb)add(cell,'small',lb(item.leftover_lb)+t(' from planned batches above',' de los lotes planeados arriba'));
    if(item.planned_lb)add(cell,'small',lb(item.planned_lb)+t(' on a planned run',' en producción planeada'));
    if(item.source){
      const line=add(cell,'small');
      productName(add(line,'b'),item.source.product);
      const free=item.source.free_lb,packable=p.packable_lb;
      if(Number.isFinite(packable)&&packable!==free){
        detailText(line,' · '+lb(free)+t(' in stock',' en inventario'));
        const coverage=packable===0?t('0 lb toward this shortage','0 lb para este faltante'):
          lb(packable)+(packable<item.short_lb?t(' covers part of this shortage',' cubren parte de este faltante'):
            t(' covers this shortage',' cubren este faltante'));
        detailText(add(cell,'small'),coverage);
      }else detailText(line,' · '+lb(free)+t(' available',' disponibles'));
    }else if(item.how==='make'){
      for(const id of p.recipe)productName(add(cell,'b',null,'stock-component'),model.catalog.get(id)?.name);
    }
    affectedOrders(cell,item,p);
  }
  function affectedOrders(cell,item,p){
    const count=orderCount(item.orders);
    const show=t('View '+n(count)+(count===1?' affected order':' affected orders'),
      'Ver '+n(count)+(count===1?' pedido afectado':' pedidos afectados'));
    const box=details(cell,show),summary=box.querySelector('summary');
    const id='stock-orders-'+p.product_id;
    summary.ariaLabel=show+' · '+p.name;
    // A sibling row uses the full table width, even when the decision column
    // is narrow. The native disclosure retains keyboard focus and open state.
    box.ontoggle=()=>{
      summary.textContent=box.open?t('Hide affected orders','Ocultar pedidos afectados'):show;
      summary.ariaLabel=summary.textContent+' · '+p.name;
      if(!box.open){
        document.getElementById(id)?.closest('tr').remove();
        summary.removeAttribute('aria-controls');
        return;
      }
      const extra=document.createElement('tr');
      extra.className='stock-order-row';
      cell.parentElement.after(extra);
      const space=add(extra,'td');space.colSpan=6;
      const panel=add(space,'div',null,'stock-orders');
      panel.id=id;panel.role='table';panel.ariaLabel=show+' · '+p.name;
      summary.setAttribute('aria-controls',id);
      const header=add(panel,'div');header.role='row';
      for(const label of [t('Order','Pedido'),t('Customer','Cliente'),t('Due','Fecha'),t('Short','Falta')])
        add(header,'div',label).role='columnheader';
      for(const order of item.orders){
        const row=add(panel,'div');row.role='row';
        const cells=[order.order_number||unknown,order.customer||unknown,day(order.requested_ship_date),null]
          .map(text=>{const el=add(row,'div',text);el.role='cell';return el;});
        if(order.remaining_lb!==order.short_lb&&Number.isFinite(order.remaining_lb))
          detailText(add(cells[0],'small'),t('Open ','Resta ')+lb(order.remaining_lb));
        // A partial case is not a verified case count. Never apportion the
        // product-level rounded short_cases across separate orders.
        const count=wholeCases(p,order.short_lb);
        const exact=count!=null&&Math.abs(count*p.case_size_lb-order.short_lb)<1e-8;
        quantity(cells[3],p,order.short_lb,exact?count:null);
      }
    };
  }
  function fill(){
    const title=t('Shortages','Faltantes')+' ('+n(model.short.length)+')';
    add(body,'h3',title);
    for(const item of data.items){
      if(model.catalog.has(item.product_id))continue;
      const note=add(body,'div',null,'stock-outside');
      const label=add(note,'div',null,'stock-attention');
      productName(add(label,'b'),item.product);
      detailText(label,' · '+lb(item.short_lb)+t(' short · Outside the Stock catalog',' faltantes · Fuera del catálogo de inventario'));
      if(item.how==='buy'||item.next_delivery)supply(note,item,item.first_date);
      blockers(note,item);
    }
    table(body,[t('Product','Producto'),t('Needed by','Fecha necesaria'),t('On hand','Disponible'),t('Ordered','Pedido'),
      t('Short','Falta'),t('How to fill the shortage','Cómo cubrir el faltante')],model.short,(item,name,date,on,ordered,short,from)=>{
      const p=model.catalog.get(item.product_id);
      productName(name,p.name);due(date,item);
      quantity(on,p,item.on_hand_lb);held(on,item);
      quantity(ordered,p,item.owed_lb);
      quantity(short,p,item.short_lb,item.short_cases??null);
      explain(from,item);
    },'stock-short',title);
    add(body,'p',t('Ready orders count first, then the earliest ship date. Held stock is excluded.',
      'Primero cuentan los pedidos listos y luego la fecha de envío más próxima. Se excluye el inventario retenido.'),'stock-muted');
    remaining();
  }
  function remaining(){
    const title=t('Remaining stock','Inventario restante');
    add(body,'h3',title);
    // Preserve both original sets and their order, including every zero-order pair.
    const rows=[...model.enough,...model.extra];
    if(!rows.length){add(body,'p',t('No items','Sin artículos'),'stock-empty');return;}
    const grid=gridFor(body,'stock-remaining',title);
    for(const span of [1,2,2,2,1,1])add(grid,'colgroup').span=span;
    const head=add(grid,'thead'),top=add(head,'tr'),units=add(head,'tr');
    function single(label){
      const th=add(top,'th',label);
      th.rowSpan=2;th.scope='col';
    }
    single(t('Product','Producto'));
    for(const label of [t('On hand','Disponible'),t('Ordered','Pedido'),t('Remaining','Restante')]){
      const th=add(top,'th',label);
      th.colSpan=2;th.scope='colgroup';
      add(units,'th',t('Cases','Cajas')).scope='col';
      add(units,'th','lb').scope='col';
    }
    single(t('Available batch','Lote disponible'));
    single(t('Pounds','Libras'));
    const tbody=add(grid,'tbody');
    for(const p of rows){
      const row=add(tbody,'tr'),name=add(row,'th');
      name.scope='row';productName(name,p.name);
      held(name,p);
      for(const x of [p.on_hand_lb,p.owed_lb,p.on_hand_lb-p.owed_lb]){
        const cases=add(row,'td'),count=wholeCases(p,x);
        if(count==null)dash(cases);else cases.textContent=n(count);
        add(row,'td',n(x));
      }
      const source=add(row,'td'),weight=add(row,'td'),parent=model.catalog.get(p.parent);
      if(parent){
        productName(source,parent.name);
        weight.textContent=n(parent.on_hand_lb);
        held(source,parent);
      }else if(p.parent!=null){
        source.textContent=weight.textContent=unknown;
      }else{
        // Direct recipes have ingredients, not a separate batch balance.
        if(p.recipe.length){
          for(const id of p.recipe)productName(add(source,'div'),model.catalog.get(id)?.name);
        }else source.textContent=t('Purchased','Se compra');
        dash(weight);
      }
    }
  }
  function coverage(p){
    if(!Number.isFinite(p.used_lb)||p.used_lb<0)return unknown;
    if(p.used_lb===0)return t('No use','Sin uso');
    if(!Number.isFinite(p.days))return unknown;
    if(p.days===0)return '0';
    if(p.days<1)return t('Less than 1 day','Menos de 1 día');
    if(p.days<7)return p.days.toLocaleString(locale(),{minimumFractionDigits:1,maximumFractionDigits:1});
    return n(Math.round(p.days));
  }
  function purchasing(cell,p,needs=[]){
    // Home's badge only uses buying(). Stock also shows every overdue or
    // undated order, including when another delivery has a current date.
    const orders=model.catalog.get(p.product_id).deliveries;
    for(const {item,need} of needs){
      const label=add(status(cell,'','stock-blocked'),'span');
      detailText(label,t('Short now ','Faltan ahora ')+lb(need.short_lb)+(need.yoshon_only?' (Yoshon)':'')+' · ');
      productName(add(label,'b'),need===item?t('Orders','Pedidos'):item.product);
      if(needs.length>1&&calendarDay(item.first_date)!=null)label.append(' · '+day(item.first_date));
      const matches=orders.filter(d=>eligible(d,need));
      if(orders.length&&!matches.length)add(cell,'small',t('No matching open PO','Sin OC abierta compatible'),'stock-attention');
      compareOrders(cell,matches,need);
    }
    if(orders.length){
      for(const d of orders){
        const dates=needs.filter(({need})=>eligible(d,need)).map(({item})=>item.first_date);
        showDelivery(cell,d,dates.filter(date=>calendarDay(date)!=null).sort()[0]);
      }
    }else if(needs.length)status(cell,t('Order required','Se requiere pedido'));
    else if(!Number.isFinite(p.used_lb)||p.used_lb<0)cell.textContent=unknown;
    else if(p.status==='now')status(cell,t('Order required','Se requiere pedido'),'stock-attention');
    else if(p.status==='soon')status(cell,t('Order soon','Pedir pronto'));
    else dash(cell,t('No purchasing instruction shown','Sin indicación de compra'));
  }
  function buy(){
    // Keep each server-reported shortage with the product it affects. Two
    // products may depend on the same planned batch, so never add the gaps.
    const current=new Map();
    for(const item of data.items){
      for(const need of [...item.missing,item]){
        if(model.catalog.get(need.product_id)?.kind!=='ingredient')continue;
        if(!current.has(need.product_id))current.set(need.product_id,[]);
        current.get(need.product_id).push({item,need});
      }
    }
    // A stable partition preserves the usual order in each section. Include
    // archived ingredients only if an actual order still needs them.
    const blocked=[],direct=[],regular=[],low=[];
    for(const p of buying(data.catalog,data.today,current)){
      const needs=current.get(p.product_id);
      if(needs?.some(({item,need})=>item!==need))blocked.push(p);
      else if(needs)direct.push(p);
      else if(Number.isFinite(p.used_lb)&&p.used_lb<1)low.push(p);
      else regular.push(p);
    }
    const legend=t('— No purchasing instruction shown','— Sin indicación de compra');
    for(const slow of [false,true]){
      const heading=add(body,'div',null,'stock-heading');
      const title=slow?t('Little or no recent use','Poco o ningún uso reciente'):t('Ingredients','Ingredientes');
      add(heading,'h3',title);
      if(!slow)add(heading,'span',legend,'stock-muted');
      table(body,[t('Ingredient','Ingrediente'),t('On hand (lb)','Disponible (lb)'),t('30-day usage (lb)','Uso en 30 días (lb)'),
        t('Est. days left','Días restantes est.'),t('Purchasing','Compras')],
        slow?low:[...blocked,...direct,...regular],(p,name,on,use,days,action)=>{
          productName(name,p.name);
          if(p.archived)add(name,'small',t('Archived','Archivado'));
          on.textContent=n(p.on_hand_lb);held(on,p);
          use.textContent=n(p.used_lb);
          days.textContent=coverage(p);
          purchasing(action,p,current.get(p.product_id));
        },'stock-ingredients',title);
    }
    const link=add(body,'a',t('Set low stock amounts','Definir mínimos de inventario'),'stock-levels');
    link.href=layout.url('stock-levels.html');link.hidden=$('#stock-levels-link').hidden;
  }
  function switchButton(parent,label,pressed,change){
    const button=add(parent,'button',label,'stock-choice');
    button.type='button';button.ariaPressed=String(pressed);
    button.onclick=()=>{button.ariaPressed=String(button.ariaPressed!=='true');change(button.ariaPressed==='true');};
    return button;
  }
  let showEmptyRecipes=false;
  function recipeRows(table,{p,goods,pounds,direct}){
    const section=add(table,'tbody'),first=add(section,'tr');
    const name=add(first,'th'),batch=add(first,'td',null,'stock-wait');
    name.scope='rowgroup';
    name.rowSpan=batch.rowSpan=goods.length||1;
    productName(name,p.name);
    if(p.family==='coconut'){
      for(const id of p.recipe){
        const raw=model.catalog.get(id);
        if(raw?.family!=='coconut')continue;
        const detail=add(name,'small');
        productName(add(detail,'b'),raw.name);
        detail.append(' · '+lb(raw.on_hand_lb));held(detail,raw);
      }
    }
    if(!direct){
      add(batch,'strong',lb(pounds),'stock-unit');held(batch,p);
      if(p.kind!=='batch')add(batch,'small',t('Available to repack','Disponible para reempacar'));
      else if(p.batch_lb>0&&pounds>=0){
        const estimate=Math.round(10*pounds/p.batch_lb)/10;
        const label=estimate===0&&pounds>0?t('Less than 0.1 batch','Menos de 0.1 lote'):
          t('About ','Aprox. ')+n(estimate)+(estimate===1?t(' batch',' lote'):t(' batches',' lotes'));
        add(batch,'small',label);
      }
    }
    if(direct||p.family==='coconut')add(batch,'small',t('Packed right after making','Se empaca al terminar de producir'));
    if(!goods.length){
      add(first,'td',t('None packed','Nada empacado'),'stock-packed stock-muted');
      for(let i=0;i<2;i++)add(first,'td').ariaLabel=t('Not applicable','No aplica');
    }
    goods.forEach((c,i)=>{
      const row=i?add(section,'tr'):first;
      const product=add(row,'td',null,'stock-packed');
      productName(add(product,'b'),c.name);held(product,c);
      add(row,'td',n(c.on_hand_lb),'stock-unit');
      const count=wholeCases(c,c.on_hand_lb),cases=add(row,'td');
      if(count==null)dash(cases);else cases.textContent=n(count);
    });
  }
  function follow(){
    const toggle=switchButton(body,t('Show empty recipes and products','Mostrar recetas y productos sin inventario'),showEmptyRecipes,
      value=>{showEmptyRecipes=value;draw();toggle.focus({preventScroll:true});});
    function draw(){
      const {sections,totals}=recipeGroups(data.catalog,showEmptyRecipes);
      body.replaceChildren();
      for(const [family,rows] of Object.entries(sections)){
        const summary=add(body,'div',null,'stock-recipe-summary');
        add(summary,'h3',families[family],'category-'+family);
        const total=add(summary,'div',null,'stock-total');
        add(total,'small',t('Total waiting to pack','Total por empacar'));
        add(total,'strong',lb(totals[family]));
        if(family==='granola')summary.append(toggle);
        if(!rows.length){add(body,'p',t('No items','Sin artículos'),'stock-empty');continue;}
        const table=gridFor(body,'stock-recipes',families[family]),head=add(add(table,'thead'),'tr');
        for(const label of [t('Recipe','Receta'),t('Waiting to pack','Por empacar'),t('Packed product','Producto empacado'),
          t('Pounds','Libras'),t('Cases','Cajas')])add(head,'th',label).scope='col';
        for(const row of rows)recipeRows(table,row);
      }
    }
    draw();
  }
  // Keep the search out of URLs and restore this history entry only when
  // returning from a product's lot history.
  const saved=view==='all'?history.state?.stockFilters:null;
  const filters={search:typeof saved?.search==='string'?saved.search:'',
    kind:Object.hasOwn(kind,saved?.kind)?saved.kind:'',family:Object.hasOwn(families,saved?.family)?saved.family:'',
    zero:saved?.zero===true};
  function lotActions(cell,p){
    const actions=add(cell,'div',null,'stock-lots');
    if(p.lots.length){
      // The overview groups by lot ID, even when the same code appears twice.
      const count=n(p.lots.length);
      const box=details(actions,t('View '+count+(p.lots.length===1?' lot':' lots'),'Ver '+count+(p.lots.length===1?' lote':' lotes')));
      const summary=box.querySelector('summary');
      summary.ariaLabel=summary.textContent+' · '+p.name;
      for(const lot of p.lots){
        const date=lot.received_at&&new Date(lot.received_at);
        const link=add(box,'button',null,'lot-link');
        add(link,'span',lot.code||unknown,'stock-phrase');
        detailText(link,' · '+lb(lot.lb)+(lot.held?t(' · ON HOLD',' · RETENIDO'):'')+
          (date&&Number.isFinite(date.getTime())?' · '+date.toLocaleDateString(locale(),{timeZone:zone}):''));
        if(lot.tier)link.append(' · '+lot.tier);
        if(lot.hold_why)link.append(' · '+t(lot.hold_why,lot.hold_why_es||lot.hold_why));
        link.dataset.lot=lot.code;link.dataset.productId=p.product_id;
      }
    }else add(actions,'span',t('0 lots','0 lotes'),'stock-muted');
    const link=add(actions,'a',t('Lot history','Historial de lotes'));
    link.ariaLabel=link.textContent+' · '+p.name;
    link.href=layout.url('lot-history.html?product_id='+encodeURIComponent(p.product_id));
    link.onclick=()=>{
      const url=new URL(location.href);
      url.searchParams.set('view','all');
      history.replaceState({...history.state,stockFilters:filters},'',url);
    };
  }
  function inventoryProduct(p,name,sku,type,pounds,cases,pallets,lots){
    const owner=FLArchive.canArchive(),total=balance(p);
    productName(name,p.name);
    const controls=add(name,'span',null,'stock-admin');
    controls.innerHTML=FLArchive.rowCheckbox('stock',p,owner)+FLArchive.rowControls('stock',p,owner);
    const tag=controls.querySelector('.archived-tag');
    if(tag){tag.textContent=t('Archived','Archivado');name.append(tag);}
    sku.textContent=p.sku==null||p.sku===''?t('Missing','Falta'):p.sku;
    type.textContent=kind[p.kind]||p.kind||unknown;
    add(type,'small',families[p.family]||p.family||unknown);
    add(pounds,'strong',n(total));held(pounds,p);
    if(p.on_hand_lb<0){
      pounds.className='stock-attention';
      if(p.held_lb)add(pounds,'small',t('Available ','Disponible ')+lb(p.on_hand_lb));
    }
    if(p.case_size_lb>0&&p.kind==='finished'){
      const qty=Math.floor(total/p.case_size_lb+1e-9);
      cases.textContent=n(qty);
      const equivalent=api.fmtPallets(qty,p.panel,p.case_size_lb);
      if(equivalent==='—')dash(pallets,t('No pallet conversion','Sin conversión a tarimas'));
      else pallets.textContent=equivalent;
    }else{dash(cases);dash(pallets);}
    lotActions(lots,p);
  }
  function all(){
    const tools=add(body,'div',null,'stock-tools');
    const input=add(add(tools,'div',null,'stock-search'),'input');input.type='search';input.value=filters.search;
    input.placeholder=input.ariaLabel=t('Search product, SKU or lot','Buscar producto, SKU o lote');
    input.oninput=()=>{filters.search=input.value;draw();};
    const zero=add(tools,'label',null,'stock-zero'),checkbox=add(zero,'input');
    checkbox.type='checkbox';checkbox.checked=filters.zero;
    zero.append(t('Include zero stock','Incluir inventario en cero'));
    checkbox.onchange=()=>{filters.zero=checkbox.checked;draw();};
    const manage=details(tools,t('Manage stock','Administrar inventario'));
    manage.insertAdjacentHTML('beforeend',FLArchive.toolbar('stock'));
    let archived=FLArchive.showArchived('stock');
    const sets=add(body,'div',null,'stock-filters');
    for(const [key,title,label,options] of [
      ['kind',t('Type','Tipo'),t('All types','Todos los tipos'),kind],
      ['family',t('Product family','Familia de productos'),t('All families','Todas las familias'),families]]){
      const group=add(sets,'div');group.role='group';group.ariaLabel=title;
      add(group,'strong',title);
      for(const [value,text] of [['',label],...Object.entries(options)]){
        const button=add(group,'button',text,'stock-choice');button.type='button';button.value=value;
        button.ariaPressed=String(value===filters[key]);
        button.onclick=()=>{
          filters[key]=value;
          for(const b of group.querySelectorAll('button'))b.ariaPressed=String(b.value===value);
          draw();
        };
      }
    }
    const count=add(body,'div',null,'stock-results'),grid=add(body,'div');
    count.role='status';
    function draw(){
      const rows=inventoryRows(data.catalog,filters,archived);
      const total=filters.kind||filters.family||filters.search?
        inventoryRows(data.catalog,{zero:filters.zero},archived).length:rows.length;
      count.textContent=n(rows.length)+(rows.length===total?'':t(' of ',' de ')+n(total))+
        (total===1?t(' product',' producto'):t(' products',' productos'));
      grid.replaceChildren();
      table(grid,[t('Product','Producto'),'SKU',t('Type / family','Tipo / familia'),t('Pounds','Libras'),
        t('Cases','Cajas'),t('Pallets','Tarimas'),t('Lots','Lotes')],rows,inventoryProduct,'stock-all',names.all);
      api.bindLotLinks(grid);
      FLArchive.bind(body,'stock',()=>{
        const next=FLArchive.showArchived('stock');
        if(next!==archived){archived=next;draw();}else load();
      },message=>add(tools,'p',message));
    }
    draw();
  }
  function render(){
    if(!body)return;
    body.replaceChildren();$('#stock-time').textContent='';
    $('#tab-stock').querySelectorAll('[data-view]').forEach(b=>b.ariaPressed=String(current()===b.dataset.view));
    if(unavailable){add(body,'p',t('Stock failed to load. Refresh to retry.','No se pudo cargar el inventario. Actualiza para reintentar.'));return;}
    if(!data){body.textContent=t('Loading…','Cargando…');return;}
    const time=new Date(data.as_of);
    if(data.as_of&&Number.isFinite(time.getTime()))$('#stock-time').textContent=t('Updated ','Actualizado ')+
      time.toLocaleTimeString(locale(),{timeZone:zone,hour:'numeric',minute:'2-digit'});
    ({fill,buy,follow,all})[current()]();
  }
  // A scrollable ancestor changes the containing block for sticky positioning.
  // Use native sticky headers on tables that fit. For a sideways scroller move
  // the same header inside its table, constrained by its bottom edge.
  function placeHeaders(){
    const scrollers=body.querySelectorAll('.stock-sideways');
    if(!scrollers.length)return;
    const top=$('.fl-topbar')?.getBoundingClientRect().bottom||0;
    for(const wrap of scrollers){
      const table=wrap.firstElementChild,head=table.tHead;
      const bounds=table.getBoundingClientRect();
      const offset=Math.max(0,Math.min(top-bounds.top,bounds.height-head.offsetHeight));
      head.style.transform='translateY('+offset+'px)';
    }
  }
  function measureTables(){
    for(const wrap of body.querySelectorAll('.stock-scroll')){
      const table=wrap.firstElementChild;
      const sideways=table.offsetWidth>wrap.clientWidth;
      wrap.classList.toggle('stock-sideways',sideways);
      if(!sideways)table.tHead.style.transform='';
    }
    placeHeaders();
  }
  function interacting(){
    const active=document.activeElement;
    return active?.matches('input,textarea,select')||active?.isContentEditable||FLArchive.isSaving?.()||
      document.documentElement.dataset.flDrawer==='open'||
      !!document.querySelector('#tab-stock details[open],.fl-topbar details[open],#fl-user-menu:not([hidden]),'+
        '.archive-confirm-overlay,.panel-overlay:not(.hidden),dialog[open]');
  }
  function redrawStock(){
    if(!$('#tab-stock').classList.contains('active')){render();return;}
    // Capture positions when the response arrives, so scrolling during a
    // slow read is preserved too. Only restore the current view's tables.
    const y=root.scrollY;
    const positions=new Map();
    for(const wrap of body.querySelectorAll('.stock-scroll')){
      const grid=wrap.firstElementChild;
      positions.set(grid.dataset.stockKey,{left:wrap.scrollLeft,focused:document.activeElement===wrap});
    }
    render();
    measureTables();
    for(const wrap of body.querySelectorAll('.stock-scroll')){
      const position=positions.get(wrap.firstElementChild.dataset.stockKey);
      if(!position)continue;
      wrap.scrollLeft=position.left;
      if(position.focused)wrap.focus({preventScroll:true});
    }
    root.scrollTo({top:y,behavior:'instant'});
    placeHeaders();
  }
  function init(helpers){
    api=helpers;
    const tab=add($('.tab-bar'),'button',t('Stock','Inventario'),'tab');tab.dataset.tab='stock';
    const page=add(document.body,'main',null,'tab-content');page.id='tab-stock';
    const panel=add(page,'section',null,'section'),title=add(panel,'div',null,'stock-title');
    add(title,'h2',t('Stock','Inventario'));add(title,'small').id='stock-time';
    const bar=add(panel,'div',null,'stock-views');
    for(const [key,label] of Object.entries(names)){
      const b=add(bar,'button',label);b.dataset.view=key;
      b.onclick=()=>{view=key;const url=new URL(location.href);url.searchParams.set('view',view);history.replaceState({},'',url);render();};
    }
    body=add(panel,'div',null,'stock-body');render();
    root.FLPersonSelect?.on(()=>{
      view=null;render();
      // The first read may have started before a person was selected.
      if(layout.person()&&page.classList.contains('active'))load();
    });
    new ResizeObserver(measureTables).observe(body);
    new MutationObserver(measureTables).observe(body,{childList:true,subtree:true});
    root.addEventListener('scroll',placeHeaders,{passive:true});
    function refreshVisible(){
      if(!document.hidden&&page.classList.contains('active')&&!api.busy()&&!interacting())load(true);
    }
    document.addEventListener('visibilitychange',refreshVisible);
    setInterval(refreshVisible,120000);
    const levels=$('#stock-levels-link');
    new MutationObserver(()=>{if($('.stock-levels'))$('.stock-levels').hidden=levels.hidden;}).observe(levels,{attributes:true});
  }
  async function load(background=false){
    const latest=api.beginLoad('stock-overview');
    try{
      const result=await api.fetchSalesAPI('/production/to-make?stock=true',{headers:{'X-FL-Background':'1'},bodyTimeoutMs:15000});
      if(!latest())return false;
      if(!Array.isArray(result.catalog)||!Array.isArray(result.items))throw Error('Stock unavailable');
      if(!result.today&&result.as_of)result.today=new Date(result.as_of).toLocaleDateString('en-CA',{timeZone:zone});
      if(calendarDay(result.today)==null||result.catalog.some(p=>!p.name||!Array.isArray(p.lots)||!Array.isArray(p.recipe)||
          ![p.on_hand_lb,p.held_lb,p.owed_lb].every(Number.isFinite))||
          result.items.some(i=>!Array.isArray(i.orders)||!i.orders.length||!Array.isArray(i.missing)))
        throw Error('Incomplete stock response');
      model=groups(result);
      data=result;unavailable=false;
      $('#count-fill').textContent=model.short.length;
      $('#count-buy').textContent=model.buy.some(p=>!Number.isFinite(p.used_lb)||p.used_lb<0)?
        unknown:model.buy.filter(p=>p.needsAction).length;
      layout.count('stock',model.short.length);
      layout.floorStock?.(data,model);
      // A person may have opened details or started typing during the read.
      if(!background||!interacting())redrawStock();
      api.markRefreshed('stock-overview');return true;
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
