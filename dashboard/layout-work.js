/* The preview keeps dashboard sections mounted. Guard work only when a
   destination would unload the page or replace the editor itself. */
(function(root){
  'use strict';
  const layout=root.FLLayout;
  if(!layout)return;
  const doc=root.document;
  const editors='#order-detail-container,#so-modal-overlay,#er-modal-overlay,#note-modal-overlay,'+
    '.order-ready-note-row,#supply-request-modal-overlay,#duplicate-cancel,#content form,#content fieldset,#resolution';
  const fields='input,textarea,select';
  const original=new WeakMap(), changed=new Set(), watches=new Map();
  const value=field=>field.type==='checkbox'||field.type==='radio'?field.checked:field.value;
  function remember(field){
    if(!changed.has(field))original.set(field,value(field));
  }
  function track(event){
    const field=event.target;
    if(!field.matches?.(fields)||!field.closest(editors))return;
    if(event.type==='input'||event.type==='change'){
      changed.add(field);
    }else remember(field);
  }
  // Capture before the control changes, including the first key, paste,
  // touch or checkbox click. Search and list filters are outside editors.
  for(const type of ['pointerdown','focusin','beforeinput','input','change'])doc.addEventListener(type,track,true);

  // Some edits (for example removing an entire PO line) leave no input behind.
  function watch(editor,read){
    const initial=read();
    watches.set(editor,()=>read()!==initial);
  }
  // Watch the actual lines, not just their count. Removing a saved line
  // and adding a different one still changes the order.
  function lines(editor,read){
    const initial=read().slice();
    watch(editor,()=>read().map(row=>initial.indexOf(row)).join(','));
  }
  // Fields populated by a handoff (Receive again, for example) have no
  // keyboard event, but their contents still belong to an unsaved form.
  function mark(editor){
    watches.set(editor,()=>true);
  }
  function saved(editor){
    if(!editor)return;
    for(const field of changed){
      if(!field.isConnected||editor.contains(field))changed.delete(field);
    }
    for(const node of watches.keys()){
      if(!node.isConnected||editor.contains(node))watches.delete(node);
    }
    editor.querySelectorAll(fields).forEach(remember);
  }
  function dirty(editor=doc){
    for(const field of changed){
      if(!field.isConnected)changed.delete(field);
      else if(editor.contains(field)&&value(field)!==original.get(field))return true;
    }
    for(const [node,edited] of watches){
      if(!node.isConnected)watches.delete(node);
      else if(editor.contains(node)&&edited())return true;
    }
    return false;
  }
  function mayLeave(editor){
    return !dirty(editor)||root.confirm(layout.t('You have unsaved changes. Leave without saving?',
      'Tienes cambios sin guardar. ¿Salir sin guardar?'));
  }
  function pick(field){
    remember(field);
    changed.add(field);
  }
  layout.work={watch,lines,saved,dirty,mayLeave,pick,mark};

  // These buttons change the document without following an anchor.
  doc.addEventListener('click',event=>{
    const dialog=event.target.closest('.panel-overlay');
    // A tap outside a modal lands on its backdrop, not the menu behind it.
    const closing=dialog&&(event.target===dialog||event.target.closest('.btn-close,[id$="-cancel-btn"]'));
    // The finished purchase order editor would be rebuilt on a language change.
    // Stop the click before Ledger changes the language on this device.
    const translating=event.target.closest('#language')&&doc.querySelector('[data-guard-language]');
    const leaving=event.target.closest('.fl-person-change,#layout-language,[data-office-start]')||
      (!layout.main&&event.target.closest('#refresh-btn'));
    if((closing||leaving||translating)&&!mayLeave(closing?dialog:translating||doc)){
      event.preventDefault();
      event.stopImmediatePropagation();
    }
  },true);
})(globalThis);
