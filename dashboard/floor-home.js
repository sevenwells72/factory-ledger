/* Shortcut links only. The original entry page owns each form and all write checks. */
(function(root){
  const layout=root.FLLayout;
  if(!layout)return;
  const {t,locale,icon}=layout;
  const $=s=>document.querySelector(s);
  const actions=[
    ['pack','Pack','Empacar','box'],['make','Make','Producir','factory'],
    ['ship','Ship','Enviar','truck'],['receive','Receive','Recibir','clipboard'],
    ['count','Count','Contar'],['adjust','Adjust','Ajustar'],['found','Found inventory','Inventario encontrado']
  ];
  const labels=Object.fromEntries(actions.map(([key,en,es])=>[key,t(en,es)]));
  layout.floorInit=()=>{
    const home=document.createElement('div');home.id='floor-home';
    home.innerHTML='<section class="section"><h2>'+t('What are you doing?','¿Qué vas a hacer?')+'</h2>'+
      '<div class="floor-primary"></div><div class="floor-secondary"></div></section>'+
      '<div class="floor-panels"><section class="section"><h2>'+t('Orders to ship','Pedidos por enviar')+'</h2><div id="floor-due">…</div></section>'+
      '<section class="section"><h2>'+t('What to pack next','Qué empacar ahora')+'</h2><div id="floor-pack">…</div></section>'+
      '<section class="section"><h2>'+t('Recorded today','Registrado hoy')+'</h2><div id="floor-today">…</div></section></div>';
    $('#tab-operations').prepend(home);
    for(const [key,en,es,symbol] of actions){
      const button=document.createElement('a');
      button.href='entry.html?action='+key;
      button.innerHTML=(symbol?icon(symbol):'')+t(en,es);
      $(symbol?'.floor-primary':'.floor-secondary').append(button);
    }
  };
  function row(target,url,text,value){
    const a=document.createElement('a'),strong=document.createElement('strong');
    a.href=url;strong.textContent=value;a.append(text,strong);target.append(a);
  }
  const failed=t('Failed to load. Refresh to retry.','Error de carga. Actualiza para reintentar.');
  layout.floorStock=(data,model)=>{
    const due=$('#floor-due'),pack=$('#floor-pack');
    due.replaceChildren();pack.replaceChildren();
    if(!data){due.textContent=pack.textContent=failed;return;}
    row(due,'./?section=orders&show=overdue',t('Overdue','Atrasados'),data.overdue);
    row(due,'./?section=orders',t('Next due','Próxima fecha'),data.next_due?layout.home.date(data.next_due):t('No upcoming date','Sin fecha próxima'));
    for(const item of model.short){
      const p=model.catalog.get(item.product_id);
      if(!item.source||p.kind!=='finished'||!(p.packable_lb>0))continue;
      const qty=p.case_size_lb>0?Math.floor(p.packable_lb/p.case_size_lb+1e-9):p.packable_lb;
      if(!qty)continue;
      const unit=p.case_size_lb>0?t(' cases',' cajas'):' lb';
      row(pack,'./?section=stock&view=fill',p.name+' · '+item.source.product,
        qty.toLocaleString(locale())+unit+t(' available to pack',' para empacar'));
    }
    if(!pack.children.length)pack.textContent=t('No short products ready to pack.','No hay faltantes listos para empacar.');
  };
  layout.entered=async(fetchAPI,today,latest)=>{
    const host=$('#floor-today');
    try{
      const data=await fetchAPI('/activity/daily-entries?date='+today+'&date_mode=entered',{headers:{'X-FL-Background':'1'}});
      if(!latest())return;
      host.replaceChildren();
      const url='./?section=activity&mode=entered&day='+today;
      for(const entry of data.entries.slice(-5).reverse()){
        const line=entry.lines.find(l=>l.quantity_lb>0)||entry.lines[0];
        row(host,url,[labels[entry.type]||entry.type,line?.product_name,entry.created_time].filter(Boolean).join(' · '),
          line?Number(line.quantity_lb).toLocaleString(locale())+' lb':'');
      }
      if(!data.entries.length)host.textContent=t('Nothing recorded yet.','Aún no hay registros.');
      if(data.entries.length>5)row(host,url,t('View all entries','Ver todas las entradas'),data.entries.length);
      return true;
    }catch(_){if(latest())host.textContent=failed;return false;}
  };
})(globalThis);
