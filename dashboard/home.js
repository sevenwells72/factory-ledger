(function(root){
  'use strict';
  // An earlier zero cannot clear a failed or incomplete check.
  function checkState(value,failed,stale){
    if(failed)return 'failed';
    if(stale||!Number.isFinite(value))return 'unknown';
    return value===0?'clear':'attention';
  }
  function recentDays(days,today,offset){
    const older=days.filter(day=>day.date<today&&(day.batches.length||day.finished_goods.length))
      .sort((a,b)=>b.date.localeCompare(a.date));
    if(offset<0)return older.slice(2+(-offset-1)*3,2-offset*3);
    return [days.find(day=>day.date===today)||{date:today,batches:[],finished_goods:[]},...older.slice(0,2)];
  }
  if(typeof module!=='undefined'){module.exports={checkState,recentDays};return;}
  const layout=root.FLLayout;
  if(!layout)return;
  const {t,locale}=layout;
  const $=s=>document.querySelector(s);
  const spanish={erOverdue:'Entregas atrasadas',ordersOverdue:'Pedidos atrasados',dispatchBlocked:'Pedidos por revisar antes del envío',
    supplyRequests:'Solicitudes de suministros',todosDue:'Tareas pendientes',refreshFailures:'Errores de actualización'};
  const date=(iso,long=false)=>new Date(iso+'T12:00:00Z').toLocaleDateString(locale(),{timeZone:'UTC',weekday:long?'long':'short',month:'short',day:'numeric'});
  function init(){
    $('#attention-strip-title').textContent=t('Needs attention','Requiere atención');
    $('#section-production h2').textContent=t('Production','Producción');
    $('#attention-strip').insertAdjacentHTML('beforeend','<li id="clear-line" hidden><details><summary></summary><ul></ul></details></li>');
    $('#section-production').insertAdjacentHTML('afterend','<section class="section" id="home-stock"><h2>'+t('Stock','Inventario')+'</h2></section>');
    for(const [view,label] of [['fill',t('Products short for open orders','Productos que faltan para pedidos abiertos')],
      ['buy',t('Ingredients to order now','Ingredientes para pedir ahora')]]){
      const link=document.createElement('a');link.href='./?section=stock&view='+view;
      link.innerHTML='<strong id="count-'+view+'">…</strong><span>'+label+'</span><span aria-hidden="true">›</span>';
      $('#home-stock').append(link);
    }
    $('#so-tab-dispatch_review').firstChild.textContent=t('Orders to check before shipping ','Pedidos por revisar antes del envío ');
    $('#orders-dispatch-note p').textContent=t('Showing only orders to check before shipping.','Solo se muestran los pedidos por revisar antes del envío.');
    $('#orders-dispatch-clear').textContent=t('Show all open orders','Ver todos los pedidos abiertos');
    $('#cal-prev').title=t('Previous','Anterior');$('#cal-next').title=t('Next','Siguiente');
    layout.floorInit?.();
  }
  function attention(metrics,state){
    const clear=$('#clear-line'),strip=$('#attention-strip');
    if(!clear)return;
    let total=0;
    for(const {key,refresh,compute} of metrics){
      if(key==='lowStock')continue;
      const chip=strip.querySelector('[data-attention="'+key+'"]');
      const value=compute(), status=checkState(value,state.failures.has(refresh),state.stale.has(refresh));
      const label=chip.querySelector('.att-label');
      label.textContent=t(label.textContent,spanish[key]);
      const old=chip.querySelector('[data-att-stale]:not([hidden])');
      const count=chip.querySelector('[data-att-count]');
      if(status==='clear')total++;
      const parent=status==='clear'?clear.querySelector('ul'):strip;
      if(chip.parentNode.parentNode!==parent)parent.insertBefore(chip.parentNode,parent===strip?clear:null);
      chip.dataset.check=status;
      if(status==='unknown'||status==='failed'){
        count.textContent=status==='failed'?t('Failed to load','No se pudo cargar'):t('Not loaded','Sin cargar');
        if(old)count.textContent+=' · '+state.last[key];
      }
      chip.ariaLabel=chip.title=label.textContent+' · '+count.textContent+(old?' · '+old.querySelector('[data-'+document.documentElement.lang+']').textContent:'');
      const group={ordersOverdue:'sales',erOverdue:'purchasing',todosDue:'more'}[key];
      if(group)layout.count(group,status==='attention'?value:null);
      if(key==='ordersOverdue')layout.count('ship',status==='attention'?value:null);
    }
    clear.hidden=!total;
    clear.querySelector('summary').textContent=total+' '+(total===1?t('other check is clear','revisión sin pendientes'):t('other checks are clear','revisiones sin pendientes'));
  }
  function production(days,today,state,container,traceRow,select){
    const month=state.calendarMode==='month', shown=month?days:recentDays(days,today,state.calendarOffset);
    $('#cal-toggle').textContent=month?t('Recent days','Días recientes'):t('Month view','Ver mes');
    if(!month)$('#cal-range-label').textContent='';
    $('#cal-next').disabled=!state.calendarOffset;
    const models=state.productionCalendarDays=[];
    container.replaceChildren();
    container.classList.toggle('month-view',month);
    for(const day of shown){
      const rows=[];
      for(const [items,kind] of [[day.batches,'make'],[day.finished_goods,'pack']]){
        for(const item of items){
          const make=kind==='make',count=make?item.batch_count:item.unit_count;
          const unit=make?(/coconut/i.test(item.product_name)?
            (count===1?t('pan','bandeja'):t('pans','bandejas')):(count===1?t('batch','lote'):t('batches','lotes'))):
            (count===1?t('case','caja'):t('cases','cajas'));
          const amount=count>0?count.toLocaleString(locale())+' '+unit:Number(item.total_lbs).toLocaleString(locale())+' lb';
          rows.push({kind,item,amount,label:make?t('made','producido'):t('packed','empacado')});
        }
      }
      const model={day,summary:{hasProduction:!!rows.length},rows};
      models.push(model);
      const card=document.createElement(rows.length?'button':'div');
      card.className='day-card'+(day.date===today?' today':'');
      const title=document.createElement('strong');
      title.textContent=(day.date===today?t('Today, ','Hoy, '):'')+date(day.date,true);
      card.append(title);
      for(const row of rows){
        const line=document.createElement('span'),qty=document.createElement('b');
        line.className='home-output';qty.textContent=row.amount;
        line.append(row.item.product_name+' · '+row.label,qty);card.append(line);
      }
      if(rows.length){
        card.classList.add('day-card-trigger');card.dataset.productionDate=day.date;
        card.setAttribute('aria-controls','production-calendar-detail');
        card.insertAdjacentHTML('beforeend','<span class="day-card-detail-hint">'+t('View details','Ver detalles')+'</span>');
        card.onclick=()=>{state.selectedProductionDate=state.selectedProductionDate===day.date?null:day.date;select(container,true);};
        model.trace=()=>rows.map(({item,kind,amount,label})=>traceRow({productId:item.product_id,name:item.product_name,sku:item.sku},kind,label+' · '+amount)).join('');
      }else card.append(t('No production yet','Sin producción aún'));
      container.append(card);
    }
    if(!shown.length)container.textContent=t('No production','Sin producción');
    const skipped=[];
    if(!month)for(let i=1;i<shown.length;i++){
      const gap=(Date.parse(shown[i-1].date)-Date.parse(shown[i].date))/86400000-1;
      const after=n=>date(new Date(Date.parse(shown[i].date)+n*86400000).toISOString().slice(0,10));
      if(gap>0)skipped.push(after(1)+(gap>1?' – '+after(gap):''));
    }
    if(skipped.length){
      const note=document.createElement('p');note.className='home-gap';note.textContent=t('No production · ','Sin producción · ')+skipped.join(', ');container.append(note);
    }
    if(!models.some(m=>m.day.date===state.selectedProductionDate&&m.rows.length))state.selectedProductionDate=null;
    select(container,false);
  }
  layout.home={init,attention,production,recentDays,date};
})(globalThis);
