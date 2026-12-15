/* "Update available" notice (English and Spanish).
   The screens are static files; every screen change raises a ?v= number on the page. This tab
   re-reads its own page as now published (never from the cache) and compares those numbers with
   the ones it is running. When they differ it shows a notice with a Reload button.
   It never reloads by itself, and Reload refuses while this page holds work not yet recorded
   (a field changed since it was last saved, a draft under review, a photo waiting to be sent):
   nothing typed is lost. */
(function(root){
  'use strict';
  const CHECK_MS=5*60*1000, MIN_GAP_MS=60*1000, FETCH_LIMIT_MS=20*1000;
  const TEXT={
    ready:['A new version of Factory Ledger is ready. Reload this page to use it.','Hay una versión nueva de Factory Ledger. Recarga esta página para usarla.'],
    reload:['Reload','Recargar'],
    unsaved:['Not reloaded: something you typed on this page is not recorded yet. Record it or cancel it first, then press Reload.','No se recargó: algo que escribiste en esta página aún no está registrado. Regístralo o cancélalo primero y luego toca Recargar.']
  };
  const both=([en,es])=>en+' / '+es;

  // Versioned assets in this page's own folder (script src, stylesheet href) as {path: raw}.
  // Other folders, other sites and protocol-relative paths never count.
  function versions(raws){
    const map={};
    for(const raw of raws){
      if(typeof raw!=='string'||!raw||/^[a-z][a-z0-9+.-]*:|^\/|^\.\.?\//i.test(raw))continue;
      const at=raw.indexOf('?');if(at<0)continue;
      const name=raw.slice(0,at);if(name.includes('/'))continue;
      if(!/(^|&)v=/.test(raw.slice(at+1)))continue;
      map[name]=raw;
    }
    return map;
  }
  function htmlAssets(html){
    const raws=[];
    for(const tag of String(html).match(/<(?:script|link)\b[^>]*>/gi)||[]){
      if(/^<link/i.test(tag)&&!/\brel\s*=\s*["']?[^"'>]*stylesheet/i.test(tag))continue;
      const m=tag.match(/\b(?:src|href)\s*=\s*"([^"]*)"|\b(?:src|href)\s*=\s*'([^']*)'/i);
      if(m)raws.push(m[1]??m[2]);
    }
    return versions(raws);
  }
  // True when the published page names an asset version the running page does not.
  // Assets the running page added by itself are ignored; only the published list counts.
  function changed(running,published){
    const names=Object.keys(published);
    return names.length>0&&names.some(name=>running[name]!==published[name]);
  }

  // A field's value as one comparable string, and the value it was drawn with on the page.
  const norm=value=>String(value??'').replace(/\r\n?/g,'\n').trim();
  function valueOf(f){
    if(f.isContentEditable)return norm(f.textContent);
    if(f.type==='checkbox'||f.type==='radio')return f.checked?'on':'off';
    if(f.type==='file')return f.files&&f.files.length?'files:'+f.files.length:'';
    if(f.tagName==='SELECT')return [...(f.selectedOptions||[])].map(o=>o.value).join('\n');
    return norm(f.value);
  }
  function drawnOf(f){
    if(f.isContentEditable)return '';
    if(f.type==='checkbox'||f.type==='radio')return f.defaultChecked?'on':'off';
    if(f.type==='file')return '';
    if(f.tagName==='SELECT'){
      const options=[...(f.options||[])],chosen=options.filter(o=>o.defaultSelected);
      return (chosen.length||f.multiple?chosen:options.slice(0,1)).map(o=>o.value).join('\n');
    }
    return norm(f.defaultValue);
  }
  // Unsaved work: a field the person entered or that changed on the page, still on the page and
  // not disabled (a recorded entry disables its form), whose value differs from its saved value.
  // The saved value is what the field held when the person first entered it, or after the last
  // successful save; otherwise the value it was drawn with. An erased note is unsaved work too.
  // A hidden field still counts: a hidden form usually means its draft is under review.
  function unsaved(fields,saved){
    for(const f of fields){
      if(!f||f.isConnected===false||f.disabled)continue;
      const before=saved&&saved.has(f)?saved.get(f):drawnOf(f);
      if(valueOf(f)!==before)return true;
    }
    return false;
  }

  // Search, filter and receipt look-up boxes are not entries: text left in them never blocks Reload.
  function lookup(el){
    if(el.closest('[role=search],form.receipt-lookup,.receipt-lookup'))return true;
    const words=[el.id,el.name,el.className,el.getAttribute('aria-label'),el.getAttribute('placeholder')].join(' ');
    return /search|filter|buscar|filtrar|look ?up/i.test(words);
  }
  // A completed write: any successful POST, PUT, PATCH or DELETE that is not a prepare (draft),
  // a look-up, a photo upload, a dictation or a sign-in step.
  function recordedWrite(method,url,ok){
    if(!ok||!/^(POST|PUT|PATCH|DELETE)$/i.test(method||'GET'))return false;
    let path;try{path=new URL(url,'http://x/').pathname;}catch(_){return false;}
    return !/\/prepare$|\/resolve(\/|$)|\/transcribe$|\/attachments(\/|$)|\/auth\//.test(path);
  }
  // Buttons that put a form away without recording it.
  const DISCARD=/\b(cancel|discard|close|cancelar|descartar|cerrar)\b|^\s*[×✕]\s*$/i;

  const api={versions,htmlAssets,changed,unsaved,valueOf,drawnOf,lookup,recordedWrite,TEXT};
  if(typeof module!=='undefined')module.exports=api;
  if(typeof document==='undefined'||!root.fetch)return;

  const FIELDS='input,textarea,select,[contenteditable=""],[contenteditable=true]';
  const tracked=new Set(),saved=new WeakMap(),checks=new Set();
  function entry(el){
    if(!el||!el.matches||!el.matches(FIELDS))return false;
    if(el.matches('input[type=search],input[type=password],input[type=hidden],input[type=button],input[type=submit],input[type=reset]'))return false;
    return !el.closest('[data-update-notice]')&&!lookup(el);
  }
  // Entering a field keeps the value it held then; any change, typed or filled in by the page
  // (dictation, a picker), makes it a tracked field.
  document.addEventListener('focusin',event=>{const el=event.target;if(entry(el)&&!saved.has(el)){saved.set(el,valueOf(el));tracked.add(el);}},true);
  const mark=event=>{const el=event.target;if(entry(el)){if(!saved.has(el))saved.set(el,drawnOf(el));tracked.add(el);}};
  document.addEventListener('input',mark,true);document.addEventListener('change',mark,true);
  const settle=fields=>{for(const f of fields){if(f.isConnected)saved.set(f,valueOf(f));else tracked.delete(f);}};
  // A successful save: what is on the page now is recorded.
  const nativeFetch=root.fetch.bind(root);
  root.fetch=async function(input,init){
    const response=await nativeFetch(input,init);
    try{
      const method=(init&&init.method)||(input&&typeof input==='object'&&input.method)||'GET';
      const url=typeof input==='string'?input:(input&&input.url)||String(input);
      if(recordedWrite(method,url,response.ok))settle(tracked);
    }catch(_){}
    return response;
  };
  // Cancel, Discard or Close that puts a form away (or a click on the backdrop that closes it):
  // fields that were showing before the click and are hidden after it are dropped.
  const showing=f=>f.isConnected&&f.getClientRects().length>0;
  document.addEventListener('click',event=>{
    const target=event.target,button=target&&target.closest?target.closest('button,[role=button],a'):null;
    const words=button?[button.textContent,button.getAttribute('aria-label'),button.title].join(' '):'';
    const before=[...tracked].filter(showing);
    if(!before.length)return;
    setTimeout(()=>{
      const hidden=before.filter(f=>!showing(f));
      if(button&&DISCARD.test(words))settle(hidden);
      // A backdrop: the clicked element itself is not a control, held the fields, and is now hidden.
      else if(!button&&target&&target.nodeType===1&&!target.matches(FIELDS)&&!showing(target))settle(hidden.filter(f=>target.contains(f)));
    },0);
  },true);

  let running=null,firstHtml=null,lastCheck=0,timer=null,shown=null,checking=false;
  const pageUrl=()=>{const url=new URL(location.href);url.hash='';return url.href;};
  function runningAssets(){
    const raws=[];
    for(const el of document.querySelectorAll('script[src],link[rel~="stylesheet"][href]'))raws.push(el.getAttribute(el.tagName==='SCRIPT'?'src':'href'));
    return versions(raws);
  }
  async function check(force){
    const now=Date.now();
    if(shown||checking||(!force&&now-lastCheck<MIN_GAP_MS))return false;
    lastCheck=now;checking=true;
    const abort=typeof AbortController==='function'?new AbortController():null;
    const limit=setTimeout(()=>abort&&abort.abort(),FETCH_LIMIT_MS);
    try{
      const response=await nativeFetch(pageUrl(),{cache:'no-store',credentials:'same-origin',headers:{Accept:'text/html'},signal:abort?abort.signal:undefined});
      // Only this very page counts: not a redirect, an error page or another site's answer.
      const here=new URL(pageUrl()),there=new URL(response.url||pageUrl());
      if(!response.ok||there.origin!==here.origin||there.pathname!==here.pathname)return false;
      if(!/text\/html/i.test(response.headers.get('content-type')||'text/html'))return false;
      const html=await response.text();
      if(!/<html[\s>]/i.test(html)||!/update-notice\.js\?v=/.test(html))return false;
      if(firstHtml===null)firstHtml=html;
      // A raised asset version is an update. A changed page with the same versions counts only
      // when it still names versioned assets of its own (an FL page, not a fallback page).
      const published=htmlAssets(html);
      if(changed(running,published)||(html!==firstHtml&&Object.keys(published).length>1)){show();return true;}
      return false;
    }catch(_){return false;}   // offline, too slow or a failed request: say nothing, try again later
    finally{clearTimeout(limit);checking=false;}
  }
  // True while this page holds work not yet recorded. A page check that fails counts as work.
  const pending=()=>unsaved(tracked,saved)||[...checks].some(fn=>{try{return fn()===true;}catch(_){return true;}});
  function place(){
    if(!shown)return;
    let bottom=12;
    for(const bar of document.querySelectorAll('.fl-tabbar,.mobile-nav')){
      const box=bar.getBoundingClientRect();
      if(box.height&&getComputedStyle(bar).display!=='none'&&box.bottom>=innerHeight-1)bottom=Math.max(bottom,box.height+12);
    }
    shown.style.bottom=bottom+'px';
  }
  function show(){
    if(shown)return;
    clearInterval(timer);
    const box=document.createElement('div');
    box.setAttribute('data-update-notice','');box.setAttribute('role','status');box.setAttribute('aria-live','polite');
    box.style.cssText='position:fixed;left:12px;right:12px;z-index:2147483647;margin:0 auto;max-width:560px;box-sizing:border-box;'+
      'display:flex;flex-wrap:wrap;gap:10px;align-items:center;padding:12px 14px;border-radius:10px;'+
      'background:#12372a;color:#fff;box-shadow:0 6px 24px rgb(0 0 0 / 30%);font:15px/1.35 system-ui,-apple-system,sans-serif';
    const message=document.createElement('p');message.style.cssText='margin:0;flex:1 1 240px';message.textContent=both(TEXT.ready);
    message.setAttribute('data-update-message','');
    const button=document.createElement('button');button.type='button';button.textContent=both(TEXT.reload);
    button.setAttribute('data-update-reload','');
    button.style.cssText='min-height:44px;padding:8px 16px;border:0;border-radius:8px;background:#fff;color:#12372a;font:600 15px system-ui,-apple-system,sans-serif;cursor:pointer';
    button.onclick=()=>{
      if(pending()){message.textContent=both(TEXT.unsaved);box.setAttribute('data-update-blocked','');return;}
      location.reload();
    };
    // Attached to <html>, not <body>: some pages keep the body hidden until a name is chosen.
    box.append(message,button);document.documentElement.append(box);shown=box;place();
    addEventListener('resize',place);
  }
  function start(){
    running=runningAssets();
    check(true);
    timer=setInterval(()=>{if(document.visibilityState!=='hidden')check(false);},Number(root.FL_UPDATE_CHECK_MS)||CHECK_MS);
    document.addEventListener('visibilitychange',()=>{if(document.visibilityState==='visible')check(false);});
    addEventListener('focus',()=>check(false));
  }
  // A page that holds unrecorded work outside its fields (photos waiting to be sent) registers a
  // function that returns true while it does.
  root.FLUpdateNotice={...api,check:()=>check(true),pending,holdsWork:fn=>{if(typeof fn==='function')checks.add(fn);}};
  if(document.readyState==='loading')document.addEventListener('DOMContentLoaded',start,{once:true});else start();
})(typeof window==='undefined'?globalThis:window);
