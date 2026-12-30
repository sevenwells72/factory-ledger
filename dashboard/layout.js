/* The preview is local to this browser. Nothing about the selected person,
   the API destination or permission checks depends on this preference. */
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
  if (typeof module !== 'undefined') { module.exports={menu,sections}; return; }
  const doc=root.document, html=doc.documentElement, params=new URLSearchParams(location.search);
  let preview=false;
  function read(key) { try { return localStorage.getItem(key); } catch (_) { return null; } }
  function save(key,value) { try { localStorage.setItem(key,value); } catch (_) {} }
  const choice=params.get('layout');
  if(choice==='new'||choice==='classic') {
    save('fl-layout',choice);
    params.delete('layout');
    const clean=new URL(location.href); clean.search=params; history.replaceState(history.state,'',clean);
  }
  preview=choice==='new'||(choice!=='classic'&&read('fl-layout')==='new');
  if(!preview)return;
  html.dataset.layout='new';
  html.lang=read('fl-language')==='es'?'es':'en';
  html.dataset.theme=read('dashboard-theme')||'dark';
  const file=location.pathname.split('/').pop().replace(/\.html$/,'');
  const main=!file||file==='index';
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
    if(mobile){
      groups.more.push(...groups.production);
      delete groups.production;
    }
    const path=main?'?section='+(section||params.get('section')||'operations'):file+'.html';
    const nav=$('.fl-sidebar-scroll');
    const health=$('#health-badge');
    let active='';
    const levels=$('#stock-levels-link');
    if(levels) $('#tab-supplies').append(levels);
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
      if(href)b.href='./'+href;
      if(path===href){b.setAttribute('aria-current','page');active=key;}
      if(!items.length)continue;
      const list=doc.createElement('div');list.className='layout-list';list.id='list-'+key;
      b.setAttribute('aria-controls',list.id);links.append(list);
      for(const [english,spanish,url] of items){
        const a=doc.createElement('a');
        a.href='./'+url;a.textContent=t(english,spanish);
        if(url===path){active=key;b.classList.add('active');a.setAttribute('aria-current','page');}
        if(url==='notices.html')a.insertAdjacentHTML('beforeend','<span class="fl-nav-badge" data-fl-notices-count hidden></span>');
        if(url.endsWith('health')&&health){
          a.append(health);health.hidden=false;
          a.addEventListener('click',e=>{e.preventDefault();if(e.target!==health&&!health.contains(e.target))health.click();$('#fl-drawer-close').click();});
        }
        if(url.endsWith('new')&&main)a.onclick=e=>{e.preventDefault();$('#fl-drawer-close').click();$('#so-new-btn').click();};
        list.append(a);
      }
      b.onclick=()=>{
        const rail=!drawer.matches&&html.dataset.flSidebar==='collapsed';
        if(rail)$('#fl-sidebar-collapse').click();
        expand(rail||b.ariaExpanded!=='true'?key:active);
      };
    }
    if(health&&!health.isConnected){health.hidden=true;nav.append(health);}
    expand(active);
    const bottom=$('#fl-tabbar');
    bottom.replaceChildren();
    if(mobile){
      for(const [key,label] of [['home',t('Home','Inicio')],['stock',t('Stock','Inventario')],['ship',t('Orders','Pedidos')],['alerts',t('Alerts','Alertas')],['more',t('More','Más')]]){
        const href=sections[key][3]||(key==='ship'?'?section=orders':null);
        const item=doc.createElement(href?'a':'button');
        item.innerHTML=icon(sections[key][2])+label+badge(key);
        if(active===key)item.setAttribute('aria-current','page');
        if(href)item.href='./'+href;
        else item.onclick=()=>{expand(key);$('#fl-menu-btn').click();};
        bottom.append(item);
      }
    }
    Object.entries(counts).forEach(([k,n])=>count(k,n));
    root.FLLayout.active=active;
    root.FLLayout.expand=expand;

  }
  function top(){
    const lang=$('#language')||doc.createElement('button');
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
      reset.onclick=()=>{save('fl-layout','classic');location.reload();};user.append(reset);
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
    $('#global-search').placeholder=t('Search','Buscar');
    $('.rc-label').textContent=new Date().toLocaleDateString(locale(),{weekday:'short',month:'short',day:'numeric',timeZone:'America/New_York'});
    $('.reference-calendar-panel p').textContent=t('Dots mark dates when orders are due to ship.','Los puntos marcan las fechas de envío de pedidos.');
    const banner=$('#fl-environment-banner');
    if(banner)banner.textContent=banner.textContent.split(' / ')[html.lang==='es'?1:0]||banner.textContent;
  }
  function start(){
    top(); renderMenu();
    drawer.addEventListener('change',()=>renderMenu(new URLSearchParams(location.search).get('section')));
    root.addEventListener('fl-tab-change',e=>renderMenu(e.detail));
    root.FLPersonSelect?.on(()=>renderMenu(new URLSearchParams(location.search).get('section')));
    root.addEventListener('ledger-language',()=>{
      renderMenu();$('.fl-record-long').textContent=$('.fl-record-short').textContent=t('Record entry','Registrar');
      $('#global-search').placeholder=t('Search','Buscar');
      $('#refresh-btn').textContent=t('Refresh','Actualizar');
    });
    const notices=$('.tab-bar [data-fl-notices-count]')||$('[data-fl-notices-count]');
    if(notices){
      const update=()=>count('alerts',notices.hidden?0:parseInt(notices.textContent,10));
      new MutationObserver(update).observe(notices,{attributes:true,childList:true});update();
    }
    if(main&&params.get('show')){
      const open={new:'so-new-btn',health:'health-badge',overdue:'so-tab-overdue'}[params.get('show')];
      if(open)$('#'+open)?.click();
      const url=new URL(location.href);url.searchParams.delete('show');history.replaceState({},'',url);
    }
  }
  root.FLLayout={t,locale,count,person,drawer,main,start,icon,badge};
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
    await load('fetch-timeout');await load('receipt-shell');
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
    if($('#theme-toggle'))$('#theme-toggle').hidden=true;
    html.dataset.flShell='';doc.body.classList.add('fl-app','layout-tool');
    if(read('fl-sidebar')==='collapsed')html.dataset.flSidebar='collapsed';
    doc.body.prepend(source.querySelector('.fl-icon-sprite'),sidebar,source.querySelector('#fl-scrim'),bar,source.querySelector('#fl-tabbar'));
    await load('mini-calendar');
    if(root.FLLayout.initShell)root.FLLayout.initShell();else await load('shell');
    await load('notices-badge');
  }
  if(!main)doc.addEventListener('DOMContentLoaded',()=>toolPage().catch(error=>console.warn('Navigation unavailable',error)));
})(globalThis);
