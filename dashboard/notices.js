/* My notices (migration 109): the signed-in person's own list; mark read, open the link. */
(() => {
  const ui=FLLedger;ui.bind();let items=[],unread=0,show='all',available=true,canEdit=false,revision=0;
  const content=document.getElementById('content');
  const stamp=value=>{try{return new Date(value).toLocaleString(ui.lang==='es'?'es-US':'en-US',{timeZone:'America/New_York',month:'short',day:'numeric',hour:'numeric',minute:'2-digit'});}catch(e){return value;}};
  // Only a link inside the dashboard is followed (the server stores relative links).
  const safeLink=link=>typeof link==='string'&&/^[a-z0-9-]+\.html(\?[^\s"'<>]*)?$/i.test(link)?link:null;
  const words=(en,es)=>es?ui.t(en,es):ui.t(en,en);
  function officeContact(){
    if(!canEdit||ui.session?.actor?.id!=='Michael')return;
    const who=person,path='/notices/office-contact';
    const panel=ui.el('section',undefined,content);
    const open=ui.el('button',ui.t('Edit Luz’s email','Editar el correo de Luz'),panel);
    open.type='button';
    const current=()=>who===person&&ui.session?.actor?.id==='Michael'&&content.contains(panel);
    open.onclick=async()=>{
      open.disabled=true;
      try{
        const contact=await ui.request(path);
        if(!current())return;
        panel.replaceChildren();
        const form=ui.el('form',undefined,panel);
        const label=ui.el('label',ui.t('Luz’s email for notices and order replies','Correo de Luz para avisos y respuestas a pedidos'),form);
        const email=ui.el('input',undefined,label);
        email.type='email';email.required=true;email.maxLength=254;email.autocomplete='off';email.value=contact.email||'';
        const save=ui.el('button',ui.t('Save email','Guardar correo'),form);save.type='submit';
        const cancel=ui.el('button',ui.t('Cancel','Cancelar'),form);cancel.type='button';cancel.onclick=render;
        form.onsubmit=async event=>{
          event.preventDefault();
          if(!current()||save.disabled)return;
          save.disabled=cancel.disabled=email.disabled=true;
          try{
            await ui.request(path,{previous:contact.email,email:email.value.trim()});
            if(current()){render();ui.notice(ui.t('Email saved.','Correo guardado.'));}
          }catch(error){if(current()){save.disabled=cancel.disabled=email.disabled=false;ui.notice(error.message);}}
        };
      }catch(error){if(current()){open.disabled=false;ui.notice(error.message);}}
    };
  }
  function render(){content.replaceChildren();const bar=ui.el('div',undefined,content);bar.className='notices-toolbar';
    const refresh=ui.el('button',ui.t('Refresh','Actualizar'),bar);refresh.type='button';refresh.onclick=load;
    const toggle=ui.el('button',show==='all'?ui.t('Show unread only','Mostrar solo no leídos'):ui.t('Show all','Mostrar todos'),bar);toggle.type='button';toggle.onclick=()=>{show=show==='all'?'unread':'all';load();};
    if(unread){const all=ui.el('button',ui.t('Mark all as read','Marcar todos como leídos'),bar);all.type='button';all.onclick=readAll;}
    ui.el('span',ui.t(unread+' unread',unread+' sin leer'),bar).className='notice-meta';
    if(!available){ui.el('p',ui.t('Notices are unavailable. Contact the office directly for urgent updates.','Los avisos no están disponibles. Para asuntos urgentes comunícate con la oficina.'),content);return;}
    officeContact();
    if(!items.length){ui.el('p',show==='unread'?ui.t('No unread notices.','No hay avisos sin leer.'):ui.t('No notices yet.','Todavía no hay avisos.'),content);return;}
    for(const item of items){const card=ui.el('article',undefined,content);card.className='notice-item '+(item.read?'read':'unread');card.dataset.noticeId=item.id;
      ui.el('h2',words(item.subject,item.subject_es),card);
      const meta=ui.el('p',ui.t(stamp(item.created_at)+(item.emailed?' · emailed':'')+(item.read?'':' · new'),stamp(item.created_at)+(item.emailed?' · enviado por correo':'')+(item.read?'':' · nuevo')),card);meta.className='notice-meta';
      const body=ui.el('p',words(item.body,item.body_es),card);body.className='notice-body';
      const actions=ui.el('div',undefined,card);actions.className='notice-actions';const link=safeLink(item.link);
      if(link){const a=ui.el('a',ui.t('Open','Abrir'),actions);a.href=link;a.onclick=()=>{if(!item.read)markRead(item,true);};}
      if(!item.read){const b=ui.el('button',ui.t('Mark as read','Marcar como leído'),actions);b.type='button';b.onclick=()=>markRead(item);}}
  }
  // `person` changes when another name is chosen (or on sign-out): anything that started for the previous
  // person is dropped. `revision` orders list loads: only the newest answer is shown. Reads done while a
  // list is on its way are applied to that list by notice id (`readNow`), so a refresh never brings back
  // an unread card or counts a read twice.
  let person=0,readNow=new Set(),pendingReads=new Set();
  function applyRead(id){const current=items.find(n=>n.id===id);if(current&&!current.read){current.read=true;unread=Math.max(0,unread-1);}}
  async function load(){const mine=++revision,who=person;try{const r=await ui.request('/notices?show='+show+'&limit=200');if(mine!==revision||who!==person)return;
      available=r.available!==false;canEdit=r.edit_contact===true;items=r.notices||[];unread=r.unread||0;readNow.forEach(applyRead);document.getElementById('notice').hidden=true;render();}
    catch(error){if(mine!==revision||who!==person)return;ui.notice(ui.t('Could not load your notices: '+(error.message||error),'No se pudieron cargar tus avisos: '+(error.message||error)));}}
  function switched(){person++;revision++;canEdit=false;readNow=new Set();pendingReads=new Set();items=[];unread=0;render();load();}
  // A second tap while the first read is on its way is ignored.
  async function markRead(item,quiet){const id=item.id;if(item.read||pendingReads.has(id))return;const who=person;pendingReads.add(id);
    try{await ui.request('/notices/'+id+'/read',{});if(who!==person)return;readNow.add(id);applyRead(id);if(!quiet)render();}
    catch(error){if(who!==person)return;if(!quiet)ui.notice(ui.t('Could not mark it read: '+(error.message||error),'No se pudo marcar como leído: '+(error.message||error)));}
    finally{if(who===person)pendingReads.delete(id);}}
  async function readAll(){const who=person;try{await ui.request('/notices/read-all',{});if(who===person)await load();}catch(error){if(who===person)ui.notice(ui.t('Could not mark them read: '+(error.message||error),'No se pudieron marcar como leídos: '+(error.message||error)));}}
  window.addEventListener('ledger-language',render);window.addEventListener('ledger-auth',switched);window.addEventListener('ledger-signout',()=>{person++;revision++;canEdit=false;readNow=new Set();pendingReads=new Set();items=[];unread=0;render();});
  if(window.FLPersonSelect&&typeof window.FLPersonSelect.on==='function')window.FLPersonSelect.on(switched);
  ui.ready.then(on=>{if(on)load();}).catch(()=>{});
})();
