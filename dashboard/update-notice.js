/* "Update available" notice (English and Spanish).
   The screens are static files; every screen change raises a ?v= number on the page. This tab
   re-reads its own page as now published (never from the cache) and compares those numbers with
   the ones it is running. When they differ it shows a notice with a Reload button.
   It never reloads by itself, and it never reloads over work: Reload works only while nothing has
   been typed, clicked, picked, pasted or dropped on this page since it loaded (moving between pages
   and choosing a name aside) and no save is on its way.
   Otherwise the notice leaves this tab exactly as it is and offers the new version in a new tab. */
(function(root){
  'use strict';
  const CHECK_MS=5*60*1000, MIN_GAP_MS=60*1000, FETCH_LIMIT_MS=20*1000;
  const TEXT={
    ready:['A new version of Factory Ledger is ready. Reload this page to use it.','Hay una versión nueva de Factory Ledger. Recarga esta página para usarla.'],
    reload:['Reload','Recargar'],
    kept:['Not reloaded: this page has been used since it opened. Nothing was lost. Finish here, or open the new version in a new tab.','No se recargó: esta página se ha usado desde que se abrió. No se perdió nada. Termina aquí o abre la versión nueva en otra pestaña.'],
    newTab:['Open the new version in a new tab','Abrir la versión nueva en otra pestaña'],
    blocked:['The browser did not open a new tab. Open this address in a new tab yourself:','El navegador no abrió otra pestaña. Abre esta dirección en otra pestaña:']
  };
  const both=([en,es])=>root.FLLayout?root.FLLayout.t(en,es):en+' / '+es;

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
  // The page's <title>: the same address must still answer with the same page.
  function titleOf(html){const m=String(html).match(/<title[^>]*>([\s\S]*?)<\/title>/i);return m?m[1].trim():'';}
  // Entering work, counted from the first moment, typed or not: any input, change, paste or drop
  // anywhere on the page, any key pressed (a recording started with Space, a typed search), and any
  // click or tap except on page navigation and the name screen (a picked product, an Assistant
  // choice, Record). Only the notice itself never counts. A click on a link or tab that only moves
  // around the dashboard is not work.
  const NAVIGATION='[data-update-notice],nav,a[href],.fl-tabbar,.mobile-nav,.fl-person-overlay,.fl-person-chip';
  const MOVE_KEYS=new Set(['Tab','Shift','Control','Alt','Meta','Escape','CapsLock']);
  function counts(target,type){
    const el=target&&target.nodeType===1?target:target&&target.parentElement;
    if(!el||!el.closest)return true;
    if(el.closest('[data-update-notice]'))return false;
    if(type==='pointerdown')return !el.closest(NAVIGATION);
    return true;
  }
  const countsKey=event=>!MOVE_KEYS.has(event.key);

  const api={versions,htmlAssets,changed,titleOf,counts,countsKey,TEXT};
  if(typeof module!=='undefined')module.exports=api;
  if(typeof document==='undefined'||!root.fetch)return;

  let entered=false;
  const mark=event=>{if(counts(event.target,event.type)&&(event.type!=='keydown'||countsKey(event)))entered=true;};
  for(const type of ['input','change','paste','drop','keydown','pointerdown'])document.addEventListener(type,mark,true);
  // A save on its way (any request that is not a plain read): Reload waits for its answer.
  let writing=0;
  const nativeFetch=root.fetch.bind(root);
  root.fetch=function(input,init){
    const method=String((init&&init.method)||(input&&typeof input==='object'&&input.method)||'GET').toUpperCase();
    if(method==='GET'||method==='HEAD')return nativeFetch(input,init);
    writing+=1;
    let promise;
    try{promise=nativeFetch(input,init);}catch(error){writing-=1;throw error;}
    return promise.finally(()=>{writing-=1;});
  };
  const xhrSend=root.XMLHttpRequest&&root.XMLHttpRequest.prototype.send;
  if(xhrSend)root.XMLHttpRequest.prototype.send=function(...args){
    writing+=1;let done=false;const end=()=>{if(!done){done=true;writing-=1;}};
    this.addEventListener('loadend',end);
    try{return xhrSend.apply(this,args);}catch(error){end();throw error;}
  };
  const pending=()=>entered||writing>0;

  // The title this page was served with (before any script could change document.title).
  const servedTitle=((document.querySelector('title')||{}).textContent||'').trim();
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
      // Only this very page counts: not a redirect, an error page, another site's answer or
      // another page served at this address.
      const here=new URL(pageUrl()),there=new URL(response.url||pageUrl());
      if(!response.ok||response.redirected||there.origin!==here.origin||there.pathname!==here.pathname)return false;
      if(!/text\/html/i.test(response.headers.get('content-type')||'text/html'))return false;
      const html=await response.text();
      if(!/<html[\s>]/i.test(html)||!/update-notice\.js\?v=/.test(html))return false;
      if(titleOf(html)!==servedTitle)return false;
      if(firstHtml===null)firstHtml=html;
      // A raised asset version is an update. A changed page with the same versions counts only
      // when it still names versioned assets of its own.
      const published=htmlAssets(html);
      if(changed(running,published)||(html!==firstHtml&&Object.keys(published).length>1)){show();return true;}
      return false;
    }catch(_){return false;}   // offline, too slow or a failed request: say nothing, try again later
    finally{clearTimeout(limit);checking=false;}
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
  const BUTTON='min-height:44px;padding:8px 16px;border:0;border-radius:8px;background:#fff;color:#12372a;font:600 15px system-ui,-apple-system,sans-serif;cursor:pointer';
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
    button.setAttribute('data-update-reload','');button.style.cssText=BUTTON;
    button.onclick=()=>{
      if(pending()){
        message.textContent=both(TEXT.kept);box.setAttribute('data-update-blocked','');
        if(!box.querySelector('[data-update-new-tab]')){
          const open=document.createElement('button');open.type='button';open.textContent=both(TEXT.newTab);
          open.setAttribute('data-update-new-tab','');open.style.cssText=BUTTON;
          open.onclick=()=>{
            const tab=root.open(pageUrl(),'_blank');
            if(tab){try{tab.opener=null;}catch(_){}return;}
            message.textContent=both(TEXT.blocked)+' '+pageUrl();
          };
          box.append(open);place();
        }
        return;
      }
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
  root.FLUpdateNotice={...api,check:()=>check(true),pending};
  if(document.readyState==='loading')document.addEventListener('DOMContentLoaded',start,{once:true});else start();
})(typeof window==='undefined'?globalThis:window);
