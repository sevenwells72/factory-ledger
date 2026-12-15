/* "Update available" notice (English and Spanish).
   The screens are static files; every screen change raises a ?v= number on the page. This tab
   re-reads its own page as now published (never from the cache) and compares those numbers with
   the ones it is running. When they differ it shows a notice with a Reload button.
   It never reloads by itself, and Reload refuses while something the person typed on this page
   is still on it (a form being filled in or a draft not yet recorded): nothing typed is lost. */
(function(root){
  'use strict';
  const CHECK_MS=5*60*1000, MIN_GAP_MS=60*1000;
  const TEXT={
    ready:['A new version of Factory Ledger is ready. Reload this page to use it.','Hay una versión nueva de Factory Ledger. Recarga esta página para usarla.'],
    reload:['Reload','Recargar'],
    unsaved:['Not reloaded: something you typed on this page is not recorded yet. Record it or cancel it first, then press Reload.','No se recargó: algo que escribiste en esta página aún no está registrado. Regístralo o cancélalo primero y luego toca Recargar.']
  };
  const both=([en,es])=>en+' / '+es;

  // Versioned same-folder assets (script src, stylesheet href) as {path: raw}.
  function versions(raws){
    const map={};
    for(const raw of raws){
      if(typeof raw!=='string'||!raw||/^[a-z][a-z0-9+.-]*:|^\/\//i.test(raw))continue;
      const at=raw.indexOf('?');if(at<0)continue;
      if(!/(^|&)v=/.test(raw.slice(at+1)))continue;
      map[raw.slice(0,at)]=raw;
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
  // A field the person typed into counts while it is still on the page and not empty
  // (a hidden form usually means its draft is under review).
  function unsaved(fields){
    for(const f of fields){
      if(!f||f.isConnected===false)continue;
      if(f.type==='checkbox'||f.type==='radio')return true;
      const value=f.isContentEditable?f.textContent:f.value;
      if(String(value??'').trim())return true;
    }
    return false;
  }

  // Search, filter and receipt look-up boxes are not entries: text left in them never blocks Reload.
  function lookup(el){
    if(el.closest('[role=search],form.receipt-lookup,.receipt-lookup'))return true;
    const words=[el.id,el.name,el.className,el.getAttribute('aria-label'),el.getAttribute('placeholder')].join(' ');
    return /search|filter|buscar|filtrar|look ?up/i.test(words);
  }

  const api={versions,htmlAssets,changed,unsaved,lookup,TEXT};
  if(typeof module!=='undefined')module.exports=api;
  if(typeof document==='undefined'||!root.fetch)return;

  const touched=new Set();
  function mark(event){
    const el=event.target;
    if(!event.isTrusted||!el||!el.matches||!el.matches('input,textarea,select,[contenteditable=""],[contenteditable=true]'))return;
    if(el.matches('input[type=search],input[type=password],input[type=hidden]')||el.closest('[data-update-notice]')||lookup(el))return;
    touched.add(el);
  }
  document.addEventListener('input',mark,true);document.addEventListener('change',mark,true);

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
    try{
      const response=await fetch(pageUrl(),{cache:'no-store',credentials:'same-origin',headers:{Accept:'text/html'}});
      if(!response.ok)return false;
      const html=await response.text();
      if(!/<html[\s>]/i.test(html))return false;
      if(firstHtml===null)firstHtml=html;
      if(changed(running,htmlAssets(html))||html!==firstHtml){show();return true;}
      return false;
    }catch(_){return false;}   // offline or a failed request: say nothing, try again later
    finally{checking=false;}
  }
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
      if(unsaved(touched)){message.textContent=both(TEXT.unsaved);box.setAttribute('data-update-blocked','');return;}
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
  root.FLUpdateNotice={...api,check:()=>check(true)};
  if(document.readyState==='loading')document.addEventListener('DOMContentLoaded',start,{once:true});else start();
})(typeof window==='undefined'?globalThis:window);
