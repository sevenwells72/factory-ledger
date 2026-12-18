/* Screens share one live region. Keep the form, the cursor and the retry button in place. */
(function(root){
  'use strict';
  const doc=root.document;
  if(!doc?.addEventListener || !doc.createElement || !root.addEventListener)return;
  const spanish=()=>root.FLLedger?.lang==='es'||doc.documentElement?.lang==='es';
  const decimal=()=>spanish()
    ? 'No se guardó. Usa punto para decimales (12.5) y no uses comas para miles (1000).'
    : 'Not saved. Use a point for decimals (12.5) and no comma for thousands (1000).';
  let popup,body,space;
  function close(){if(popup){popup.hidden=true;space.hidden=true;body.textContent='';}}
  function place(){
    if(!popup||popup.hidden)return;
    const v=root.visualViewport;
    const pinned=root.scrollY>0 && root.scrollY+root.innerHeight>=doc.documentElement.scrollHeight-2;
    popup.style.bottom=Math.max(12,root.innerHeight-(v?v.height+v.offsetTop:root.innerHeight)+12)+'px';
    popup.style.maxHeight=Math.max(100,(v?.height||root.innerHeight)*.42)+'px';
    space.hidden=false;
    space.style.height=Math.ceil(popup.getBoundingClientRect().height+24)+'px';
    if(pinned)root.scrollTo(0,doc.documentElement.scrollHeight);
  }
  function show(message){
    if(!message || !doc.body)return;
    if(!popup){
      space=doc.createElement('div');space.hidden=true;
      space.setAttribute('aria-hidden','true');space.style.flexShrink='0';doc.body.append(space);
      popup=doc.createElement('aside');
      popup.id='fl-save-alert';
      popup.style.cssText='position:fixed;z-index:2147483646;inset-inline:10px;margin:auto;max-width:36rem;box-sizing:border-box;overflow:auto;overflow-wrap:anywhere;border:2px solid #b34825;border-radius:12px;background:#fff5eb;color:#671f10;font:600 16px/1.4 system-ui;padding:14px 58px 14px 16px;box-shadow:0 4px 24px #0004;white-space:pre-line';
      body=doc.createElement('span');body.role='alert';body.setAttribute('role','alert');body.setAttribute('aria-atomic','true');
      const dismiss=doc.createElement('button');dismiss.type='button';dismiss.textContent='×';
      dismiss.setAttribute('aria-label','Dismiss / Cerrar');
      dismiss.style.cssText='position:absolute;top:5px;right:5px;min-height:44px;width:44px;background:transparent;border:0;color:inherit;padding:0;font-size:26px';
      dismiss.onclick=close;popup.append(body,dismiss);doc.body.append(popup);
      root.visualViewport?.addEventListener('resize',place);root.visualViewport?.addEventListener('scroll',place);
    }
    body.replaceChildren(doc.createTextNode(message));
    popup.hidden=false;place();popup.scrollTop=0;
  }
  root.FLFeedback={show,close};
  // Chrome discards commas before the input/change events on type=number.
  // Keep the literal text visible and invalid until the user corrects it.
  const numeric=e=>e?.tagName==='INPUT' && (e.type==='number'||e.dataset.flNumber||
    (['decimal','numeric'].includes(e.inputMode)&& e.type!=='password' && !/pin|code|lot|phone/i.test(e.name)));
  function check(el){
    if(!numeric(el))return;
    if(el.value.includes(',')){
      el.setCustomValidity(decimal());el.dataset.flComma='1';el.setAttribute('aria-invalid','true');
      show(decimal());
    }else if(el.dataset.flComma){
      if(el.dataset.flNumber){
        const probe=doc.createElement('input');probe.type='number';probe.value=el.value;
        if(probe.value!==el.value){el.setCustomValidity(decimal());show(decimal());return;}
        el.type='number';delete el.dataset.flNumber;
      }
      el.setCustomValidity('');delete el.dataset.flComma;el.removeAttribute('aria-invalid');close();
    }
  }
  function intercept(ev,text){
    const el=ev.target;
    if(!numeric(el)||!text?.includes(',')||el.disabled||el.readOnly)return;
    ev.preventDefault();
    const number=el.type==='number';
    const start=el.selectionStart??el.value.length,end=el.selectionEnd??start;
    if(number){el.dataset.flNumber='1';el.type='text';el.inputMode='decimal';}
    el.setRangeText(text,start,end,'end');
    el.dispatchEvent(new Event('input',{bubbles:true}));
  }
  doc.addEventListener('keydown',e=>{if(e.key==='Escape')close();if(e.key===',')intercept(e,',');},true);
  doc.addEventListener('paste',e=>intercept(e,e.clipboardData?.getData('text/plain')),true);
  doc.addEventListener('drop',e=>intercept(e,e.dataTransfer?.getData('text/plain')),true);
  doc.addEventListener('beforeinput',e=>intercept(e,e.data),true);
  doc.addEventListener('input',e=>check(e.target),true);
  doc.addEventListener('invalid',e=>{if(e.target.dataset?.flComma)show(decimal());},true);
  function refuse(e){
    const form=e.type==='submit'?e.target:e.target.closest('button,input')?.form;
    for(const el of doc.querySelectorAll('input')){
      if(!numeric(el)||(form&&el.form!==form))continue;
      if(el.matches(':disabled')||!el.getClientRects().length||root.getComputedStyle(el).visibility==='hidden'){
        if(el.dataset.flComma){el.setCustomValidity('');delete el.dataset.flComma;el.removeAttribute('aria-invalid');}
        continue;
      }
      check(el);
      if(el.dataset.flComma){
        e.preventDefault();e.stopImmediatePropagation();
        el.focus();el.scrollIntoView({block:'center'});show(decimal());return;
      }
    }
  }
  doc.addEventListener('submit',refuse,true);
  doc.addEventListener('click',e=>{
    const b=e.target.closest?.('button,input[type=submit]');
    if(!b||popup?.contains(b))return;
    close();
    if((b.form&&b.type==='submit')||b.hasAttribute('data-save')||
       /^(save|record|prepare|confirm|finish|review|guardar|registrar|preparar|confirmar|finalizar|grabar|revisar|show ingredients|ver ingredientes)\b/i.test(b.textContent.trim()))refuse(e);
  },true);
  function bind(){
    // An inline ticket can also be refused after the operator has scrolled down.
    if(root.MutationObserver)new MutationObserver(changes=>{
      const errors='[data-blocker],.entry-status.bad,[data-duplicate-result] .bad,.order-edit-message.error,.allocation-feedback.error';
      const messages=new Set();
      for(const change of changes){
        for(const node of [change.target,...change.addedNodes]){
          if(node.nodeType!==1||!node.isConnected||!node.matches(errors))continue;
          const text=node.textContent.trim();
          if(text)messages.add(text);
        }
      }
      if(messages.size)show([...messages].join('\n'));
    }).observe(doc.body,{childList:true,subtree:true});
    const notice=doc.getElementById('notice');
    if(!notice||!root.MutationObserver)return;
    new MutationObserver(()=>{
      if(!notice.hidden&&notice.textContent.trim()&&!notice.matches('.good,.success,.neutral')){
        show(notice.textContent);
      }
    }).observe(notice,{childList:true,characterData:true,subtree:true,attributes:true,attributeFilter:['hidden','class']});
  }
  if(doc.readyState==='loading')doc.addEventListener('DOMContentLoaded',bind);else bind();
})(typeof window==='undefined'?globalThis:window);
