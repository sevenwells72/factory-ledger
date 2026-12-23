/* Count differences (migration 116; cards B30 and B58). Every correction made by counting, "not reviewed"
   until Arturo or Michael marks it; the batches that used the item since the count before; a flag when the
   same item was off three counts in a row. FL decides who may see and review; the page shows what FL returns. */
(() => {
  const ui=FLLedger;ui.bind();let data=null,revision=0,busy=false,show='open';const opened=new Map(),notes=new Map();
  const content=document.getElementById('content');
  const lb=(n,signed)=>(signed&&Number(n)>0?'+':'')+ui.formatNumber(Number(n))+' lb';
  const when=value=>new Date(value).toLocaleString(ui.lang==='es'?'es-US':'en-US',{timeZone:'America/New_York',month:'short',day:'numeric',hour:'numeric',minute:'2-digit'});
  function line(parent,en,es){const p=ui.el('p',ui.t(en,es),parent);p.className='notice-meta';return p;}
  const statusName={matched:['Matched','Coincidió'],voided:['Voided','Anulado'],reviewed:['Reviewed','Revisado'],not_reviewed:['Not reviewed','Sin revisar']};

  function batches(host,found){
    host.replaceChildren();
    const since=found.since?[' since the count before ('+when(found.since)+')',' desde el conteo anterior ('+when(found.since)+')']:[' (no earlier count in FL)',' (sin conteo anterior en FL)'];
    ui.el('h3',ui.t('Batches that used it'+since[0],'Producciones que lo usaron'+since[1]),host);
    if(!found.batches.length)line(host,'None.','Ninguna.');
    const list=ui.el('ul',undefined,host);
    for(const b of found.batches){const li=ui.el('li',undefined,list);
      if(b.receipt_number){const a=ui.el('a',b.receipt_number,li);a.href=FLReceipts.link(b.receipt_number);}
      ui.el('span',(b.receipt_number?' · ':'')+when(b.when)+' · '+(b.product||'—')+(b.lot_code?' · '+b.lot_code:'')+' · '+lb(b.used_lb),li);
      if(b.entered_after_count)ui.el('strong',ui.t(' · entered in FL after the count',' · registrado en FL después del conteo'),li);}
    if(found.batches.some(b=>b.entered_after_count))line(host,'A batch entered after the count took its ingredients out of the corrected amount. Count this item again.','Una producción registrada después del conteo descontó sus ingredientes de la cantidad ya corregida. Cuenta este artículo otra vez.').dataset.late='';
    if(found.more)line(host,'Only the newest 200 are shown.','Solo se muestran las 200 más recientes.');}

  function stagingReview(r){
    const card=ui.el('article',undefined,content);
    card.className='notice-item '+(r.resolved_by_count?'read':'unread');
    ui.el('h2',r.item+' · '+r.lot_code,card);
    line(card,'Staging count #'+r.count_id+' · '+when(r.recorded_at)+' · '+r.counted_by,
      'Conteo de preparación #'+r.count_id+' · '+when(r.recorded_at)+' · '+r.counted_by);
    line(card,'Staged '+lb(r.staged_lb)+' · found '+lb(r.observed_lb)+' · '+r.reason,
      'En preparación '+lb(r.staged_lb)+' · se encontró '+lb(r.observed_lb)+' · '+r.reason);
    line(card,'Whole lot in FL at the time '+lb(r.book_lb)+' · change not posted '+lb(r.delta_lb,true),
      'Lote completo en FL en ese momento '+lb(r.book_lb)+' · cambio sin aplicar '+lb(r.delta_lb,true));
    if(r.resolved_by_count){
      line(card,'Resolved by whole-lot count #'+r.resolved_by_count,'Resuelto por conteo del lote completo #'+r.resolved_by_count);
      return;
    }
    line(card,'Pending. First check Weekly count and correct the staging amount if needed. It cannot exceed the whole lot. Then count storage and staging together. Save the total even if it matches FL.',
      'Pendiente. Primero revisa el conteo semanal y corrige la cantidad en preparación si hace falta. No puede superar el lote completo. Luego cuenta el almacén y la preparación juntos. Guarda el total aunque coincida con FL.');
    ui.el('a',ui.t('Record a whole-lot count','Registrar un conteo del lote completo'),card).href='entry.html?action=count';
  }

  function count(c){
    const card=ui.el('article',undefined,content);card.className='notice-item '+(c.status==='not_reviewed'?'unread':'read');card.dataset.countId=c.id;
    ui.el('h2',c.item+' · '+lb(c.difference_lb,true),card);
    if(c.flagged){const p=ui.el('p',ui.t('Off '+c.in_a_row+' counts in a row','No coincide en '+c.in_a_row+' conteos seguidos'),card);p.className='notice';p.dataset.flagged='';}
    line(card,'FL expected '+lb(c.expected_lb)+' · counted '+lb(c.counted_lb)+' · lot '+c.lot_code,'FL esperaba '+lb(c.expected_lb)+' · contado '+lb(c.counted_lb)+' · lote '+c.lot_code);
    line(card,when(c.counted_at)+' · counted by '+(c.counted_by||'no name'),when(c.counted_at)+' · contó '+(c.counted_by||'sin nombre'));
    if(c.reason)line(card,'Reason: '+c.reason,'Motivo: '+c.reason);
    const s=statusName[c.status];line(card,s[0]+(c.reviewed_by?' by '+c.reviewed_by+' · '+when(c.reviewed_at):''),s[1]+(c.reviewed_by?' por '+c.reviewed_by+' · '+when(c.reviewed_at):''));
    if(c.review_note)line(card,'Note: '+c.review_note,'Nota: '+c.review_note);
    const actions=ui.el('div',undefined,card);actions.className='notice-actions';
    if(c.receipt_number){const a=ui.el('a',c.receipt_number,actions);a.href=FLReceipts.link(c.receipt_number);}
    if(c.transaction_id===null||c.status==='voided')return;
    const look=ui.el('button',ui.t('Show the batches','Ver las producciones'),actions);look.type='button';look.dataset.batches='';
    const host=ui.el('div',undefined,card);if(opened.has(c.id))batches(host,opened.get(c.id));
    look.onclick=async()=>{const mine=revision;if(opened.has(c.id)){opened.delete(c.id);host.replaceChildren();return;}look.disabled=true;
      try{const found=await ui.request('/stock-counts/'+c.id+'/batches');if(mine!==revision)return;opened.set(c.id,found);batches(host,found);}catch(error){if(mine===revision)ui.failure(error);}finally{look.disabled=false;}};
    if(c.status!=='not_reviewed')return;
    const label=ui.el('label',ui.t('Note (optional)','Nota (opcional)'),card),note=ui.el('input',undefined,label);note.maxLength=1000;note.dataset.reviewNote='';note.value=notes.get(c.id)||'';note.oninput=()=>{note.value.trim()?notes.set(c.id,note.value):notes.delete(c.id);};
    const done=ui.el('button',ui.t('Mark as reviewed','Marcar como revisado'),card);done.type='button';done.className='primary';done.dataset.review='';
    done.onclick=async()=>{if(busy)return;busy=true;done.disabled=true;const mine=revision;
      try{await ui.request('/stock-counts/'+c.id+'/review',note.value.trim()?{note:note.value.trim()}:{});notes.delete(c.id);opened.delete(c.id);if(mine===revision)await load();}
      catch(error){done.disabled=false;if(mine===revision)ui.failure(error);}finally{busy=false;}};}

  function render(){content.replaceChildren();if(!data)return;
    if(!data.available){ui.el('p',ui.t(data.message,data.message_es),content);return;}
    const bar=ui.el('div',undefined,content);bar.className='notice-actions';
    const refresh=ui.el('button',ui.t('Refresh','Actualizar'),bar);refresh.type='button';refresh.onclick=()=>{opened.clear();load();};
    const toggle=ui.el('button',show==='open'?ui.t('Show every count','Mostrar todos los conteos'):ui.t('Show only what is not reviewed','Mostrar solo lo que falta revisar'),bar);toggle.type='button';toggle.dataset.toggleShow='';
    toggle.onclick=()=>{show=show==='open'?'all':'open';opened.clear();load();};
    const reviews=data.staging_reviews||[];
    reviews.forEach(stagingReview);
    if(!data.counts.length&&!reviews.length)ui.el('p',show==='open'?ui.t('Nothing to review.','Nada que revisar.'):ui.t('No counts yet.','Aún no hay conteos.'),content);
    [...data.counts].sort((a,b)=>show==='open'?Number(b.flagged)-Number(a.flagged):0).forEach(count);}
  async function load(){const mine=++revision;try{const r=await ui.request('/stock-counts?show='+show);if(mine!==revision)return;data=r;document.getElementById('notice').hidden=true;render();}
    catch(error){if(mine===revision){data=null;render();ui.failure(error);}}}
  function switched(){revision++;data=null;opened.clear();notes.clear();render();load();}
  window.addEventListener('ledger-language',render);window.addEventListener('ledger-auth',switched);window.addEventListener('ledger-signout',()=>{revision++;data=null;opened.clear();notes.clear();render();});
  if(window.FLPersonSelect&&typeof window.FLPersonSelect.on==='function')window.FLPersonSelect.on(switched);
  ui.ready.then(on=>{if(on)load();}).catch(()=>{});
})();
