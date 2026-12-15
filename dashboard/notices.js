/* My notices (migration 109): the signed-in person's own list; mark read, open the link. */
(() => {
  const ui=FLLedger;ui.bind();let items=[],unread=0,show='all',available=true,revision=0;
  const content=document.getElementById('content');
  const stamp=value=>{try{return new Date(value).toLocaleString(ui.lang==='es'?'es-US':'en-US',{timeZone:'America/New_York',month:'short',day:'numeric',hour:'numeric',minute:'2-digit'});}catch(e){return value;}};
  // Only a link inside the dashboard is followed (the server stores relative links).
  const safeLink=link=>typeof link==='string'&&/^[a-z0-9-]+\.html(\?[^\s"'<>]*)?$/i.test(link)?link:null;
  const words=(en,es)=>es?ui.t(en,es):ui.t(en,en);
  function render(){content.replaceChildren();const bar=ui.el('div',undefined,content);bar.className='notices-toolbar';
    const refresh=ui.el('button',ui.t('Refresh','Actualizar'),bar);refresh.type='button';refresh.onclick=load;
    const toggle=ui.el('button',show==='all'?ui.t('Show unread only','Mostrar solo no leídos'):ui.t('Show all','Mostrar todos'),bar);toggle.type='button';toggle.onclick=()=>{show=show==='all'?'unread':'all';load();};
    if(unread){const all=ui.el('button',ui.t('Mark all as read','Marcar todos como leídos'),bar);all.type='button';all.onclick=readAll;}
    ui.el('span',ui.t(unread+' unread',unread+' sin leer'),bar).className='notice-meta';
    if(!available){ui.el('p',ui.t('Notices are not switched on yet.','Los avisos aún no están activados.'),content);return;}
    if(!items.length){ui.el('p',show==='unread'?ui.t('No unread notices.','No hay avisos sin leer.'):ui.t('No notices yet.','Todavía no hay avisos.'),content);return;}
    for(const item of items){const card=ui.el('article',undefined,content);card.className='notice-item '+(item.read?'read':'unread');card.dataset.noticeId=item.id;
      ui.el('h2',words(item.subject,item.subject_es),card);
      const meta=ui.el('p',ui.t(stamp(item.created_at)+(item.emailed?' · emailed':'')+(item.read?'':' · new'),stamp(item.created_at)+(item.emailed?' · enviado por correo':'')+(item.read?'':' · nuevo')),card);meta.className='notice-meta';
      const body=ui.el('p',words(item.body,item.body_es),card);body.className='notice-body';
      const actions=ui.el('div',undefined,card);actions.className='notice-actions';const link=safeLink(item.link);
      if(link){const a=ui.el('a',ui.t('Open','Abrir'),actions);a.href=link;a.onclick=()=>{if(!item.read)markRead(item,true);};}
      if(!item.read){const b=ui.el('button',ui.t('Mark as read','Marcar como leído'),actions);b.type='button';b.onclick=()=>markRead(item);}}
  }
  // Each load carries the revision it started under. Choosing another name (or signing out) starts a new
  // revision at once, so a slower answer for the previous person is dropped, never shown to the next one.
  async function load(){const mine=++revision;try{const r=await ui.request('/notices?show='+show+'&limit=200');if(mine!==revision)return;available=r.available!==false;items=r.notices||[];unread=r.unread||0;document.getElementById('notice').hidden=true;render();}
    catch(error){if(mine!==revision)return;ui.notice(ui.t('Could not load your notices: '+(error.message||error),'No se pudieron cargar tus avisos: '+(error.message||error)));}}
  function switched(){revision++;items=[];unread=0;render();load();}
  // Like load: a read that finishes after another name was chosen changes nothing on screen,
  // and a second tap while the first is on its way is ignored.
  async function markRead(item,quiet){if(item.read||item.marking)return;const mine=revision;item.marking=true;
    try{await ui.request('/notices/'+item.id+'/read',{});if(mine!==revision)return;item.read=true;unread=Math.max(0,unread-1);if(!quiet)render();}
    catch(error){if(mine!==revision)return;if(!quiet)ui.notice(ui.t('Could not mark it read: '+(error.message||error),'No se pudo marcar como leído: '+(error.message||error)));}
    finally{item.marking=false;}}
  async function readAll(){const mine=revision;try{await ui.request('/notices/read-all',{});if(mine===revision)await load();}catch(error){if(mine===revision)ui.notice(ui.t('Could not mark them read: '+(error.message||error),'No se pudieron marcar como leídos: '+(error.message||error)));}}
  window.addEventListener('ledger-language',render);window.addEventListener('ledger-auth',switched);window.addEventListener('ledger-signout',()=>{revision++;items=[];unread=0;render();});
  if(window.FLPersonSelect&&typeof window.FLPersonSelect.on==='function')window.FLPersonSelect.on(switched);
  ui.ready.then(on=>{if(on)load();}).catch(()=>{});
})();
