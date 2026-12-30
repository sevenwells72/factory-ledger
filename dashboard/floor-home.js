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
      '<div class="floor-panels"><section class="section"><h2>'+t('Orders to ship','Pedidos por enviar')+'</h2><div id="floor-due"></div></section>'+
      '<section class="section"><h2>'+t('What to pack next','Qué empacar ahora')+'</h2><div id="floor-pack">…</div></section>'+
      '<section class="section"><h2>'+t('Recorded today','Registrado hoy')+'</h2><div id="floor-today">…</div></section></div>';
    $('#tab-operations').prepend(home);
    const due=$('#floor-due');
    const overdue=row(due,'./?section=orders&show=overdue',t('Overdue','Atrasados'),'…');
    layout.floorOverdue=value=>{overdue.textContent=value;};
    row(due,'./?section=orders',t('Next due','Próxima fecha'),'…').id='floor-next';
    for(const [key,en,es,symbol] of actions){
      const button=document.createElement('a');
      button.href=layout.url('entry.html?action='+key);
      button.innerHTML=(symbol?icon(symbol):'')+t(en,es);
      $(symbol?'.floor-primary':'.floor-secondary').append(button);
    }
  };
  function row(target,url,text,value){
    const a=document.createElement('a'),strong=document.createElement('strong');
    a.href=layout.url(url);strong.textContent=value;a.append(text,strong);target.append(a);return strong;
  }
  const failed=t('Failed to load. Refresh to retry.','Error de carga. Actualiza para reintentar.');
  layout.floorStock=(data,model)=>{
    const next=$('#floor-next'),pack=$('#floor-pack');
    pack.replaceChildren();
    if(!data){next.textContent=pack.textContent=failed;return;}
    next.textContent=data.next_due?layout.home.date(data.next_due):t('No upcoming date','Sin fecha próxima');
    for(const item of model.short){
      const p=model.catalog.get(item.product_id);
      if(!item.source||p.kind!=='finished'||!(p.packable_lb>0))continue;
      const qty=p.case_size_lb>0?Math.floor(p.packable_lb/p.case_size_lb+1e-9):p.packable_lb;
      if(!qty)continue;
      const link=document.createElement('a');
      link.href=layout.url('./?section=stock&view=fill');
      const product=document.createElement('span'),batch=document.createElement('small');
      product.textContent=p.name;batch.textContent=item.source.product;product.append(batch);
      const numbers=document.createElement('span'),short=document.createElement('strong'),now=document.createElement('small');
      const cases=item.short_cases>0&&p.case_size_lb>0;
      const shortage=cases?item.short_cases:item.short_lb;
      short.textContent=shortage.toLocaleString(locale())+(cases?
        (shortage===1?t(' case short',' caja faltante'):t(' cases short',' cajas faltantes')):t(' lb short',' lb faltantes'));
      const canPack=cases?qty:p.packable_lb;
      now.textContent=canPack.toLocaleString(locale())+(cases?
        (canPack===1?t(' case can be packed now',' caja para empacar ahora'):t(' cases can be packed now',' cajas para empacar ahora')):
        t(' lb can be packed now',' lb para empacar ahora'));
      numbers.append(short,now);link.append(product,numbers);pack.append(link);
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
