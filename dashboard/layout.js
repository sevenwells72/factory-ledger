/* The site default and an explicit preview URL affect presentation only. */
(function (root) {
  'use strict';
  const sections = {
    home: ['Home','Inicio','home','?section=operations'],
    alerts: ['Alerts','Alertas','warning'],
    sales: ['Sales orders','Pedidos de venta','truck'],
    ship: ['Orders to ship','Pedidos por enviar','truck'],
    purchasing: ['Purchasing','Compras','office'],
    stock: ['Stock','Inventario','box','?section=stock'],
    production: ['Production','Producción','factory'],
    trace: ['Trace and history','Rastreo e historial','history'],
    more: ['More','Más','more']
  };
  function menu(person) {
    const floor = person === 'Arturo';
    const orders = ['All orders','Todos los pedidos','?section=orders'];
    const ready = ['Ready orders check','Revisar pedidos listos','ready-check.html'];
    const purchase = ['Purchase orders','Órdenes de compra','purchase-orders.html'];
    const requests = ['Purchase requests','Solicitudes de compra','purchase-requests.html'];
    const supplies = ['Supplies','Suministros','?section=supplies'];
    const trace = ['Traceability','Trazabilidad','traceability.html'];
    const recent = ['Recent Entries','Entradas recientes','?section=recent'];
    const shift = ['Shift summary','Resumen del turno','shift-summary.html'];
    const notes = ['Notes','Notas','?section=notes'];
    const production = [['Runs','Corridas','runs.html'],['Production Lines','Líneas de producción','process-flow.html']];
    const alerts = [['My notices','Mis avisos','notices.html'],['Exceptions','Excepciones','exceptions.html'],
      ['Unmatched deliveries','Entregas sin pedido','unmatched-deliveries.html'],['Count differences','Diferencias del conteo','counts.html']];
    if (floor) return {home:[], alerts, stock:[], production, ship:[orders,ready], more:[
      ['Purchase orders (view only)','Órdenes de compra (solo lectura)',purchase[2]], requests,supplies,trace,recent,shift,notes]};
    return {home:[], alerts:[...alerts,['Health score','Estado del sistema','?section=operations&show=health']],
      sales:[orders,['New order','Nuevo pedido','?section=orders&show=new'],ready],
      purchasing:[purchase,['Purchase orders by product','Órdenes de compra por producto','?section=expected'],requests,supplies],
      stock:[], production, trace:[trace,['Ledger History','Historial del libro','history.html'],recent,
        ['Activity','Actividad','?section=activity'],shift,['Material Flow','Flujo de materiales','sankey.html']],
      more:[['Office','Oficina','office.html'],notes,...(person === 'Michael' ?
        [['Week','Semana','weekly.html'],['Join suppliers','Unir proveedores','supplier-joins.html']] : []),
        ['FL Assistant','Asistente FL','fl-assistant.html']]};
  }
  function useNewLayout(enabled,choice) {
    return choice==='new'||(enabled===true&&choice!=='classic');
  }
  if (typeof module !== 'undefined') { module.exports={menu,sections,useNewLayout}; return; }
  const doc=root.document, html=doc.documentElement, params=new URLSearchParams(location.search);
  function read(key) { try { return localStorage.getItem(key); } catch (_) { return null; } }
  function save(key,value) { try { localStorage.setItem(key,value); } catch (_) {} }
  const choice=params.get('layout');
  // Never restore a previous browser's opt-in after a site-wide rollback.
  try {localStorage.removeItem('fl-layout');} catch (_) {}
  const preview=useNewLayout(root.FL_NEW_LAYOUT,choice);
  const personal=choice==='new'&&root.FL_NEW_LAYOUT!==true;
  if(choice==='new'&&!personal) {
    params.delete('layout');
    const clean=new URL(location.href);clean.search=params;history.replaceState(history.state,'',clean);
  }
  function url(path){
    if(!personal)return path;
    const target=new URL(path,location.href);
    target.searchParams.set('layout','new');
    return target.href;
  }
  if(!preview)return;
  html.dataset.layout='new';
  html.lang=read('fl-language')==='es'?'es':'en';
  html.dataset.theme=read('dashboard-theme')||'dark';
  const file=location.pathname.split('/').pop().replace(/\.html$/,'');
  const main=!file||file==='index';
  if(main&&/^#section-(finished-goods|batches|ingredients)$/.test(location.hash)){
    params.set('section','stock');params.set('view','all');
    const url=new URL(location.href);url.search=params;history.replaceState({},'',url);
  }
  if(file==='to-make'){
    params.set('section','stock');params.set('view','fill');
    location.replace('./?'+params+location.hash);return;
  }
  const $=s=>doc.querySelector(s);
  const t=(en,es)=>html.lang==='es'?es:en;
  const locale=()=>html.lang==='es'?'es-US':'en-US';
  function person(){
    if(root.FLPersonSelect)return root.FLPersonSelect.person?.id;
    try{return JSON.parse(read('fl-person'))?.id;}catch(_){return null;}
  }
  const drawer=matchMedia('(max-width: 1024px), (pointer: coarse) and (max-width: 1440px)');
  function icon(name) {return '<svg class="fl-svg" aria-hidden="true"><use href="#i-'+name+'"></use></svg>';}
  const counts={};
  function count(key,n){
    counts[key]=n;
    doc.querySelectorAll('[data-count="'+key+'"]').forEach(b=>{
      b.hidden=!(n>0); b.textContent=n>0?String(n):'';
    });
  }
  function badge(key){return '<span class="fl-nav-badge" hidden data-count="'+key+'"></span>';}
  function renderMenu(section){
    const id=person(), groups=menu(id), floor=id==='Arturo';
    html.toggleAttribute('data-floor',floor);
    const mobile=floor&&drawer.matches;
    // A collapsed desktop preference must never shrink a tablet drawer on rotation.
    if(drawer.matches)delete html.dataset.flSidebar;
    else if(read('fl-sidebar')==='collapsed')html.dataset.flSidebar='collapsed';
    if(mobile){
      groups.more.push(...groups.production);
      delete groups.production;
    }
    const path=main?'?section='+(section||params.get('section')||'operations'):file+'.html';
    const nav=$('.fl-sidebar-scroll');
    const health=$('#health-badge');
    let active='';
    const levels=$('#stock-levels-link');
    if(levels&&main&&nav.contains(levels)) $('.tab-bar').append(levels);
    nav.replaceChildren();
    const links=doc.createElement('nav'); links.className='fl-nav'; links.ariaLabel=t('Pages','Páginas');nav.append(links);
    function expand(key){
      links.querySelectorAll('button[data-group]').forEach(b=>{
        const open=key===b.dataset.group;
        b.setAttribute('aria-expanded',String(open)); b.nextElementSibling.hidden=!open;
      });
    }
    for(const [key,items] of Object.entries(groups)){
      const [en,es,symbol,href]=sections[key], title=t(en,es);
      const b=doc.createElement(href?'a':'button');
      b.className='fl-nav-link';b.dataset.group=key;b.title=title;b.ariaLabel=title;
      b.innerHTML=icon(symbol)+'<span class="fl-label">'+title+'</span>'+badge(key)+(href?'':icon('chevron-down'));
      links.append(b);
      if(href)b.href=url('./'+href);
      if(path===href){b.setAttribute('aria-current','page');active=key;}
      if(!items.length)continue;
      const list=doc.createElement('div');list.className='layout-list';list.id='list-'+key;
      b.setAttribute('aria-controls',list.id);links.append(list);
      for(const [english,spanish,url] of items){
        const a=doc.createElement('a');
        a.href=root.FLLayout.url('./'+url);a.textContent=t(english,spanish);
        if(url===path){active=key;b.classList.add('active');a.setAttribute('aria-current','page');}
        if(url==='notices.html'){
          const badge=doc.createElement('span');badge.className='fl-nav-badge';badge.dataset.flNoticesCount='';
          badge.hidden=!counts.alerts;badge.textContent=counts.alerts||'';a.append(badge);
        }
        if(url.endsWith('health')&&health){
          a.removeAttribute('href');
          a.append(health);health.hidden=false;health.ariaLabel=t(english,spanish);
          a.addEventListener('click',e=>{e.preventDefault();if(e.target!==health&&!health.contains(e.target))health.click();$('#fl-drawer-close').click();});
        }
        list.append(a);
      }
      b.onclick=()=>{
        const rail=!drawer.matches&&html.dataset.flSidebar==='collapsed';
        if(rail)$('#fl-sidebar-collapse').click();
        expand(rail||b.ariaExpanded!=='true'?key:active);
      };
    }
    if(health&&!links.contains(health)){health.hidden=true;nav.append(health);}
    expand(active);
    const bottom=$('#fl-tabbar');
    bottom.replaceChildren();
    if(mobile){
      for(const [key,label] of [['home',t('Home','Inicio')],['stock',t('Stock','Inventario')],['ship',t('Orders','Pedidos')],['alerts',t('Alerts','Alertas')],['more',t('More','Más')]]){
        const href=sections[key][3]||(key==='ship'?'?section=orders&show=overdue':null);
        const item=doc.createElement(href?'a':'button');
        item.innerHTML=icon(sections[key][2])+label+badge(key);
        if(active===key)item.setAttribute('aria-current','page');
        if(href)item.href=url('./'+href);
        else item.onclick=()=>{expand(key);$('#fl-menu-btn').click();};
        bottom.append(item);
      }
    }
    Object.entries(counts).forEach(([k,n])=>count(k,n));
    root.FLLayout.active=active;
    root.FLLayout.expand=expand;

  }
  // Translate only static interface labels. Product names, free text, receipts,
  // customer data and option values must survive a language change verbatim.
  function pageLabels(){
    const translations={
      'Ledger History':'Historial del libro','Recent Entries':'Entradas recientes','Business date':'Fecha de operación',
      'Type':'Tipo','All types':'Todos los tipos','Production':'Producción','Packing':'Empaque','Receiving':'Recepción',
      'Shipping':'Envíos','Adjustment':'Ajuste','Load history':'Cargar historial',
      'Browse transactions by business date, including their corrections. This history is separate from the Recent Entries feed, which is ordered by when events were entered.':'Consulta las operaciones y sus correcciones por fecha de operación. Entradas recientes las ordena por fecha de registro.',
      'Latest ledger transactions and corrections, newest entered first.':'Operaciones y correcciones en orden de registro, las más recientes primero.',
      'Browse ledger history by date →':'Ver historial por fecha →','Daily Entries':'Entradas del día','Day:':'Día:',
      'By event date':'Por fecha de operación','By entry date':'Por fecha de registro','All':'Todos','To-Dos':'Tareas',
      'Reminders':'Recordatorios','New Note…':'Nueva nota…','Notes':'Notas','Open':'Abiertos','Ready to ship':'Listos para enviar',
      'Overdue':'Atrasados','Shipped':'Enviados','Closed':'Cerrados','Cancelled':'Cancelados','Product':'Producto',
      'Wanted from':'Desde','Wanted to':'Hasta','Clear filters':'Borrar filtros','New Sales Order':'Nuevo pedido de venta',
      'Export CSV':'Exportar CSV','Export Matrix (xlsx)':'Exportar matriz (xlsx)','← Back to Orders':'← Volver a pedidos',
      'New purchase order…':'Nueva orden de compra…','Purchase orders by product':'Órdenes de compra por producto',
      'Ingredients, packaging, and consumables with FIFO lot detail and low-stock alerts.':'Ingredientes, envases y consumibles con lotes en orden de entrada y avisos de inventario bajo.',
      'Request Supply':'Solicitar suministro','Ingredients':'Ingredientes','Packaging':'Envases','Supply Requests':'Solicitudes de suministros',
      'Supplies':'Suministros','Item name':'Artículo','Unit':'Unidad','Quantity':'Cantidad','Note':'Nota','Requested by':'Solicitante',
      'Other':'Otro','Name':'Nombre','Submit Request':'Enviar solicitud','Cancel':'Cancelar','Ledger health checks':'Estado del sistema',
      'Retry health checks':'Volver a comprobar','New purchase order':'Nueva orden de compra','Supplier':'Proveedor',
      'Expected qty (lb)':'Cantidad prevista (lb)','Expected date':'Fecha prevista','Reference #':'Referencia',
      'Create purchase order':'Crear orden de compra','New Note':'Nueva nota','Category':'Categoría','Title':'Título','Details':'Detalles',
      'Priority':'Prioridad','Low':'Baja','High':'Alta','Due Date':'Vencimiento','Pin to':'Fijar a','None':'Ninguno','Lot':'Lote',
      'Customer':'Cliente','Create Note':'Crear nota','Lot Detail':'Detalles del lote','Production Runs':'Corridas de producción',
      'New run':'Nueva corrida','This week':'Esta semana','Retry loading runs':'Volver a cargar las corridas','Go back':'Volver','Save':'Guardar',
      'Production Lines':'Líneas de producción','Refresh Production Lines':'Actualizar líneas de producción','Material Flow':'Flujo de materiales',
      'Period':'Período','Last 7 days':'Últimos 7 días','Last 30 days':'Últimos 30 días','Last 90 days':'Últimos 90 días',
      'Year to date':'Este año','Custom range':'Otro período','Top products':'Productos principales','Top customers':'Clientes principales',
      'Top ingredients':'Ingredientes principales','Traceability':'Trazabilidad','Forward →':'Hacia adelante →','← Backward':'← Hacia atrás',
      'Trace':'Rastrear','Fit':'Ajustar','Show full chain':'Ver toda la cadena','Print / Save PDF':'Imprimir o guardar PDF',
      'Download Text Report':'Descargar informe de texto','Back to inventory':'Volver al inventario','Lot history':'Historial de lotes',
      'Every recorded lot, including depleted stock. Newest first. Select a lot to open its trace report.':'Todos los lotes, incluso los agotados, del más reciente al más antiguo. Selecciona uno para ver su rastreo.',
      'Retry':'Reintentar','Trace a lot':'Rastrear un lote','Ingredient Lot':'Lote de ingrediente','Batch':'Lote','Finished Goods':'Productos terminados',
      'Data Gap':'Datos faltantes','Confirmed':'Confirmado','Legacy':'Anterior','All orders':'Todos los pedidos',
      'Search all orders':'Buscar en todos los pedidos','Search supplies':'Buscar suministros','Filter purchase orders':'Filtrar órdenes de compra'
    };
    if(html.lang==='es'&&!$('#language')){
      for(const element of doc.querySelectorAll('h1,h2,h3,h4,button,label,summary,option[value],p,.legend-item,.record-link,.lot-history-action')){
        if(element.closest('[data-en],.fl-sidebar,.fl-topbar,#floor-home,#tab-stock,.fl-person-overlay'))continue;
        for(const node of element.childNodes){
          if(node.nodeType!==Node.TEXT_NODE)continue;
          const key=node.data.trim();
          if(Object.hasOwn(translations,key))node.data=node.data.replace(key,translations[key]);
        }
      }
      if($('#lotSearch'))$('#lotSearch').placeholder='Buscar por lote, lote del proveedor o producto…';
    }
    for(const element of doc.querySelectorAll('[title="Dashboard / Panel"]'))element.title=t('Home','Inicio');
    if($('#backDashboard'))$('#backDashboard').textContent=t('Home','Inicio');
  }
  function top(){
    const lang=$('#language')||doc.createElement('button');
    for(const [selector,en,es] of [['#fl-menu-btn','Menu','Menú'],['#fl-search-open','Search','Buscar'],['#fl-search-close','Close search','Cerrar búsqueda'],['#fl-drawer-close','Close menu','Cerrar menú']]){
      $(selector+' .shell-sr').textContent=t(en,es);
    }
    $('#fl-tabbar').ariaLabel=t('Quick navigation','Navegación rápida');
    if(!lang.id){
      lang.type='button';lang.id='layout-language';
      lang.onclick=()=>{save('fl-language',t('es','en'));location.reload();};
    }
    lang.textContent=t('ES','EN');lang.title=t('Español','English');
    $('#fl-topbar').insertBefore(lang,$('.fl-user'));
    const user=$('#fl-user-menu'),theme=$('#theme-toggle');
    if(user){
      user.append(theme);
      const reset=doc.createElement('button');reset.textContent=t('Use classic layout','Usar diseño anterior');
      reset.onclick=()=>{
        const target=new URL(location.href);
        target.searchParams.set('layout','classic');
        if(target.searchParams.get('section')==='stock'){
          target.searchParams.delete('section');target.searchParams.delete('view');
        }
        if(root.FLLayout.work?.mayLeave()!==false)location.assign(target);
      };user.append(reset);
    }
    function themeLabel(){
      theme.textContent=html.dataset.theme==='dark'?t('Light mode','Modo claro'):t('Dark mode','Modo oscuro');
      theme.ariaLabel=theme.title=theme.textContent;
    }
    if(!main){
      theme.onclick=()=>{html.dataset.theme=html.dataset.theme==='dark'?'light':'dark';save('dashboard-theme',html.dataset.theme);};
      $('#refresh-btn').onclick=()=>location.reload();
      $('#last-refreshed').textContent=t('Page opened ','Página abierta ')+new Date().toLocaleTimeString(locale(),{hour:'numeric',minute:'2-digit',timeZone:'America/New_York'});
    }
    theme.addEventListener('click',themeLabel);themeLabel();
    $('#refresh-btn').textContent=t('Refresh','Actualizar');
    $('.fl-record-long').textContent=t('Record entry','Registrar');
    $('.fl-record-short').textContent=t('Record entry','Registrar');
    $('#global-search').placeholder=t('Search SKU, lot, order, customer, receipt…','Buscar SKU, lote, pedido, cliente, recibo…');
    $('.rc-label').textContent=new Date().toLocaleDateString(locale(),{weekday:'short',month:'short',day:'numeric',timeZone:'America/New_York'});
    $('.reference-calendar-panel p').textContent=t('Dots mark dates when orders are due to ship.','Los puntos marcan las fechas de envío de pedidos.');
    const banner=$('#fl-environment-banner');
    if(banner)banner.textContent=banner.textContent.split(' / ')[html.lang==='es'?1:0]||banner.textContent;
  }
  // Keep links usable in new tabs. In this tab, reuse the dashboard's
  // existing tab handler so switching sections never tears down a form.
  function navigate(event){
    if(event.defaultPrevented||event.button!==0||event.ctrlKey||event.metaKey||event.shiftKey||event.altKey)return;
    const link=event.target.closest('a[href]');
    if(!link||link.hasAttribute('download')||(link.target&&link.target!=='_self'))return;
    const target=new URL(link.href);
    if(!/^https?:$/.test(target.protocol))return;
    if(target.origin===location.origin){
      if(target.pathname===location.pathname&&target.search===location.search&&target.hash)return;
      if(main&&['/','/index','/index.html'].includes(target.pathname)){
        const section=target.searchParams.get('section')||(link.matches('.fl-brand,.fl-topbar-brand')?'operations':null);
        const tab=section&&$('.tab[data-tab="'+CSS.escape(section)+'"]');
        if(tab){
          event.preventDefault();
          $('#fl-drawer-close').click();
          tab.click();
          if(section==='stock'&&target.searchParams.has('view'))root.FLLayout.stock.select(target.searchParams.get('view'));
          if(section==='activity'&&target.searchParams.has('day'))root.FLLayout.showDay(target.searchParams);
          const show=target.searchParams.get('show');
          if(show==='overdue')root.FLLayout.showOverdue();
          if(show==='new'&&$('#so-modal-overlay').classList.contains('hidden'))$('#so-new-btn').click();
          root.scrollTo(0,0);
          return;
        }
      }
    }
    if(root.FLLayout.work?.mayLeave()===false)event.preventDefault();
  }
  function start(){
    doc.addEventListener('click',navigate);
    pageLabels();top();renderMenu();
    for(const link of doc.querySelectorAll('#fl-topbar .fl-record-btn,#fl-sidebar .fl-brand,.fl-topbar-brand')){
      link.href=url(link.href);
    }
    if(!main){
      // The same board count also belongs on the bottom menu of a tool page.
      (async()=>{
        const api=root.FLDashboard;
        const response=await root.FL.fetchWithTimeout(api.base+'/sales/orders/counts',{
          headers:{'X-API-Key':await api.key(),'X-FL-Background':'1'}
        });
        if(response.ok)count('ship',(await response.json()).overdue);
      })().catch(()=>count('ship',null));
    }
    drawer.addEventListener('change',()=>renderMenu(new URLSearchParams(location.search).get('section')));
    root.addEventListener('fl-tab-change',e=>renderMenu(e.detail));
    root.FLPersonSelect?.on(()=>renderMenu(new URLSearchParams(location.search).get('section')));
    new MutationObserver(()=>{
      // The page sets html.lang before relabeling its button, even if storage is blocked.
      renderMenu();$('.fl-record-long').textContent=$('.fl-record-short').textContent=t('Record entry','Registrar');
      $('#global-search').placeholder=t('Search SKU, lot, order, customer, receipt…','Buscar SKU, lote, pedido, cliente, recibo…');
      $('#refresh-btn').textContent=t('Refresh','Actualizar');
      $('.rc-label').textContent=new Date().toLocaleDateString(locale(),{weekday:'short',month:'short',day:'numeric',timeZone:'America/New_York'});
      $('.reference-calendar-panel p').textContent=t('Dots mark dates when orders are due to ship.','Los puntos marcan las fechas de envío de pedidos.');
      $('.fl-person-change').textContent=root.FLPersonSelect?t('Change user','Cambiar usuario'):t('Home','Inicio');
      if($('#fl-user-menu button:last-child'))$('#fl-user-menu button:last-child').textContent=t('Use classic layout','Usar diseño anterior');
      $('#theme-toggle').textContent=html.dataset.theme==='dark'?t('Light mode','Modo claro'):t('Dark mode','Modo oscuro');
      $('[data-mini-calendar]')?._miniCalendarRender?.();
    }).observe($('#language')||$('#layout-language'),{childList:true});
    const notices=main?$('.tab-bar [data-fl-notices-count]'):doc.createElement('span');
    if(!main){notices.dataset.flNoticesCount='';notices.hidden=true;const box=doc.createElement('div');box.hidden=true;box.append(notices);doc.body.append(box);}
    if(notices){
      const update=()=>{
        count('alerts',notices.hidden?0:parseInt(notices.textContent,10));
        const link=$('.layout-list [data-fl-notices-count]');
        if(link){link.textContent=notices.textContent;link.hidden=notices.hidden;}
      };
      new MutationObserver(update).observe(notices,{attributes:true,childList:true});update();
    }
    if(main&&params.get('show')){
      const open={new:'so-new-btn',health:'health-badge',overdue:'so-tab-overdue'}[params.get('show')];
      if(open)$('#'+open)?.click();
      const url=new URL(location.href);url.searchParams.delete('show');history.replaceState({},'',url);
    }
  }
  root.FLLayout={url,t,locale,count,person,drawer,main,start,icon,badge};
  // Reuse the actual shell controls, including the receipt lookup and calendar.
  // Import only static markup. The dashboard itself never executes on a tool page.
  async function toolPage(){
    const response=await fetch('index.html',{signal:AbortSignal.timeout(15000)});
    if(!response.ok)throw Error('Menu unavailable');
    const source=new DOMParser().parseFromString(await response.text(),'text/html');
    for(const asset of ['wallpaper.css','mini-calendar.css','app-shell.css','layout.css']){
      if(!$('link[href^="'+asset+'"]'))doc.head.append(source.querySelector('link[href^="'+asset+'"]'));
    }
    const load=async name=>{
      if($('script[src^="'+name+'.js"]'))return;
      const script=doc.createElement('script');script.src=source.querySelector('script[src^="'+name+'.js"]').src;
      await new Promise((resolve,reject)=>{script.onload=resolve;script.onerror=reject;doc.head.append(script);});
    };
    // The dashboard request helper needs both stores. If the browser denies
    // access, keep the menu and language button usable without those requests.
    let storageAvailable=false;
    try{storageAvailable=!!(root.sessionStorage&&root.localStorage);}catch(_){}
    if(storageAvailable)await load('fetch-timeout');
    await load('receipt-shell');
    const bar=source.querySelector('#fl-topbar'), sidebar=source.querySelector('#fl-sidebar');
    bar.querySelector('#health-badge').remove();
    const calendar=$('[data-mini-calendar]');
    if(calendar)bar.querySelector('[data-mini-calendar]').replaceWith(calendar);
    const chip=$('#fl-person-chip'),host=bar.querySelector('.fl-user');
    if(chip)host.append(chip);
    else{
      const fallback=doc.createElement('div');fallback.id='fl-person-chip';fallback.className='fl-person-chip';
      fallback.innerHTML='<span class="fl-person-name"></span><a class="fl-person-change" href="./">'+t('Home','Inicio')+'</a>';
      fallback.firstChild.textContent=person()||t('User','Usuario');host.append(fallback);
    }
    const oldTheme=$('#theme-toggle');
    if(oldTheme){oldTheme.hidden=true;oldTheme.id='tool-theme-toggle';}
    html.dataset.flShell='';doc.body.classList.add('fl-app','layout-tool');
    if(read('fl-sidebar')==='collapsed')html.dataset.flSidebar='collapsed';
    doc.body.prepend(source.querySelector('.fl-icon-sprite'),sidebar,source.querySelector('#fl-scrim'),bar,source.querySelector('#fl-tabbar'));
    await load('mini-calendar');
    if(root.FLLayout.initShell)root.FLLayout.initShell();else await load('shell');
    await load('notices-badge');
  }
  if(!main)doc.addEventListener('DOMContentLoaded',()=>toolPage().catch(error=>console.warn('Navigation unavailable',error)));
})(globalThis);
