/* D2: collect exact user choices, show FL's draft, then commit that ticket. */
(() => {
  const ui=FLLedger;ui.bind();
  const content=document.getElementById('content'),draft=document.getElementById('resolution');
  const actions=[['receive','Receive','Recibir'],['count','Count','Contar'],['adjust','Adjust','Ajustar'],['found','Found inventory','Inventario encontrado'],['make','Make','Producir'],['pack','Pack','Empacar'],['ship','Ship','Enviar']];
  const reasonLabels=ui.correctionReasons;
  // Counts and found stock are Arturo's or Michael's (Michael, 2026-12-09). FL decides; this page only
  // stops offering what FL would refuse. Unknown (signed out, no answer) keeps every entry type.
  let grants=null,grantsVersion=0;
  const refused=kind=>['adjust','found','count'].includes(kind)&&grants?.[kind==='count'?'adjust':kind]===false;
  async function loadGrants(){const version=++grantsVersion;grants=null;if(!ui.session?.token)return;
    try{const who=await ui.request('/auth/whoami',undefined,{read:true,background:true});if(version===grantsVersion)grants=who?.permissions||null;}catch(_){/* unknown: FL still refuses */}}
  async function personChanged(){syncOwnerControl();await loadGrants();
    if(refused(action)){render();return;}
    const select=document.getElementById('entry-action');for(const option of [...(select?.options||[])])if(refused(option.value))option.remove();}
  let packingDayAvailable=false,stockRules=false,bothSides=false,countsOn=null,stockRulesRequest=null;   // countsOn null: not asked yet on this screen
  async function loadStockRules(){
    if(!['receive','count','adjust','found','pack'].includes(action))return;
    if(!stockRulesRequest)stockRulesRequest=ui.request('/entry/lots?rules_only=true',undefined,{read:true,background:true}).then(data=>{packingDayAvailable=data.packing_day_available===true;stockRules=!!data.no_stock_by_hand;bothSides=!!data.wrong_lot_both_sides;countsOn=!!data.stock_counts;}).catch(()=>{});
    await stockRulesRequest;
  }
  // Pack "Recent batches": batches with stock first (newest first, as FL sends them), then the empty ones.
  // A coconut batch at 0 lb was finished; it stays listed so found cases can still name it (110).
  const batchLb=lot=>Number(lot.available_lb??lot.on_hand_lb);
  const finished=lot=>Math.abs(batchLb(lot))<0.005;
  const packBatches=lots=>{const open=[],rest=[];(lots||[]).forEach(lot=>(batchLb(lot)>=0.005?open:rest).push(lot));return [...open,...rest].slice(0,8);};
  let controller=null,revision=0,syncOwnerControl=()=>{},makeCarry=null,makeKey=null,attemptId=null;
  // Make: lots, pounds and taps entered on a draft survive "Edit entry", Cancel and a
  // failed prepare; they are reused when the product and pans are unchanged.
  function invalidate(){revision++;if(controller){const kept=controller.entries?.();if(kept&&makeKey)makeCarry={...makeKey,...kept};controller.invalidate();controller=null;}draft.replaceChildren();document.getElementById('notice').hidden=true;}
  // One id per Make form: every re-prepare or retry of this Make carries it, so FL never
  // records it twice. "Record another entry" starts a new form and a new id.
  const newAttempt=()=>root_uuid();function root_uuid(){try{if(crypto.randomUUID)return crypto.randomUUID();}catch(_){}return 'mk-'+Date.now().toString(36)+'-'+Math.random().toString(36).slice(2,12);}
  const initial=new URLSearchParams(location.search);let action=actions.some(a=>a[0]===initial.get('action'))?initial.get('action'):'receive';
  // Searches are reads: they use the session when signed in, else the dashboard key, so a
  // signed-out worker still sees choices. A search never stays on "Searching…": errors and the
  // 25 s limit end in the field's own status with Try again (D2 fix, PR #173 staging test).
  const SEARCH_LIMIT_MS=25000;
  function shipOrderLabel(c){
    return [c.order_number||c.label,c.customer_name||c.customer,
      (ui.lang==='es'?'Fecha solicitada ':'Wanted ')+(c.requested_ship_date||'—'),
      'PO '+(c.customer_po||'—')].filter(Boolean).join(' · ');
  }
  function picker(host,name,en,es,kind,context=()=>({}),changed=()=>{}){
    const make=kind==='make_product',minimum=make?1:2;
    const field=ui.el('fieldset',undefined,host);field.dataset.picker=name;ui.el('legend',ui.t(en,es),field);
    const label=ui.el('label',make?ui.t('Type product name or code','Escribe nombre o código del producto'):ui.t(kind==='lot'?'Search product name or lot code':'Search name or code',kind==='lot'?'Buscar nombre del producto o código de lote':'Buscar nombre o código'),field),input=ui.el('input',undefined,label);input.autocomplete='off';input.setAttribute('aria-label',ui.t(en,es));
    const search=ui.el('button',ui.t('Search','Buscar'),field);search.type='button';const options=ui.el('div',undefined,field);options.className='picker-options';const status=ui.el('p','',field);status.setAttribute('role','status');let value=null,generation=0,timer=null;
    if(make){options.id='picker-options-'+name;options.setAttribute('role','listbox');input.setAttribute('role','combobox');input.setAttribute('aria-autocomplete','list');input.setAttribute('aria-controls',options.id);input.setAttribute('aria-expanded','false');}
    const show=list=>{options.replaceChildren(...list);if(make)input.setAttribute('aria-expanded',String(list.length>0));};
    const reset=()=>{generation++;clearTimeout(timer);value=null;search.disabled=false;status.textContent='';status.className='';show([]);changed(null);invalidate();};
    input.oninput=()=>{reset();if(input.value.trim().length>=minimum||make)timer=setTimeout(()=>{if(input.isConnected)find(0,true);},make?250:300);};
    if(make)input.onfocus=()=>{if(!value&&!input.value.trim()&&!options.children.length)find(0,true);};
    function limited(promise){let stop;const expired=new Promise((_,reject)=>{stop=setTimeout(()=>reject(ui.problem(ui.t('The search took too long. Check the connection and try again.','La búsqueda tardó demasiado. Revisa la conexión y vuelve a intentar.'))),SEARCH_LIMIT_MS);});return Promise.race([promise,expired]).finally(()=>clearTimeout(stop));}
    function failed(error){status.className='notice';const [en2,es2]=error?.transport?['Could not reach FL. Check the connection, then tap Try again.','No se pudo conectar con FL. Revisa la conexión y toca Intentar de nuevo.']:error?.status>=500?['FL had a problem answering. Tap Try again; if it keeps failing, tell the office.','FL tuvo un problema al responder. Toca Intentar de nuevo; si sigue fallando, avisa a la oficina.']:error?.labels||[error?.message||String(error),error?.message||String(error)];ui.setText(status,ui.t('Search failed: '+en2,'La búsqueda falló: '+es2));const retry=ui.el('button',ui.t('Try again','Intentar de nuevo'));retry.type='button';retry.onclick=()=>find();show([retry]);}
    async function find(offset=0,background=false){clearTimeout(timer);const token=++generation,query=input.value.trim();search.disabled=true;status.className='';ui.setText(status,ui.t('Searching…','Buscando…'));
      try{const ctx={action:action==='found'?undefined:action,group:'floor',...context()};let data,candidates;
        if(kind==='lot'){const params=new URLSearchParams({query,include_empty:String(['adjust','found','count'].includes(action))});if(ctx.product_id)params.set('product_id',String(ctx.product_id));if(action==='pack')params.set('pack_source','true');data=await limited(ui.request('/entry/lots?'+params,undefined,{background,read:true}));candidates=(data.lots||[]).slice(offset,offset+8).map(lot=>({...lot,id:lot.id||lot.lot_id,label:lot.lot_code+' · '+lot.product_name+' · '+ui.formatNumber(lot.available_lb??lot.on_hand_lb)+' lb'+(lot.on_hold?ui.t(' · ON HOLD',' · RETENIDO'):'')}));}
        else if(make){data=await limited(ui.request('/entry/make-products?'+new URLSearchParams({query}),undefined,{background,read:true}));candidates=(data.products||[]).slice(offset,offset+8);}
        else{const ask=c=>limited(ui.request('/resolve',{kind,query,context:c,limit:8,offset},{background,read:true}));
          // An API older than this page rejects 'pack_source' (422). Ask it the old way (batches only) so Pack keeps working while the two deploy.
          try{data=await ask(ctx);}catch(error){if(ctx.product_type!=='pack_source'||error?.status!==422)throw error;data=await ask({...ctx,product_type:'batch'});}
          candidates=data.outcome==='match'?[data.match]:data.candidates||[];}
        if(token!==generation||!input.isConnected)return;const list=[];ui.setText(status,data.ask||data.note?ui.t(data.ask||data.note,data.ask_es||data.note_es||data.ask||data.note):make?ui.t('Tap the product you are making.','Toca el producto que estás haciendo.'):ui.t('Choose the exact record.','Elige el registro exacto.'));
        if(kind==='order' && action==='ship')candidates=candidates.map(c=>({...c,label:shipOrderLabel(c)}));
        candidates=candidates.filter(Boolean);const extra=candidate=>candidate.kosher_tier==='extra_kosher'||/EXTRA.KOSHER/i.test(candidate.label||'');const trial=candidate=>/\bTRIAL\b/i.test(candidate.name||candidate.label||'');if(kind==='product')candidates.sort((a,b)=>Number(extra(a))-Number(extra(b)));
        candidates.forEach(candidate=>{const product=kind==='product'||make,named=product&&candidate.id?(candidate.label||candidate.name)+' · ID '+candidate.id:candidate.label||candidate.name||candidate.lot_code;const pan=make&&Number(candidate.default_batch_lb)>0?ui.t(' · '+ui.formatNumber(Number(candidate.default_batch_lb))+' lb per pan',' · '+ui.formatNumber(Number(candidate.default_batch_lb))+' lb por bandeja'):'';const b=ui.el('button',pan?ui.t(named+pan.en,named+pan.es):named);b.type='button';if(make)b.setAttribute('role','option');if(product&&extra(candidate)){b.className='extra-kosher-choice';const tag=ui.el('span','EXTRA-KOSHER',b);tag.className='tier-tag';}if(product&&trial(candidate)){b.className=(b.className?b.className+' ':'')+'trial-choice';const tag=ui.el('span',ui.t('TRIAL','PRUEBA'),b);tag.className='trial-tag';}b.onclick=()=>{globalThis.FLLayout?.work?.pick(input);value=candidate;input.value=named;ui.setText(status,ui.t('Selected: '+input.value,'Seleccionado: '+input.value));show([]);invalidate();changed(candidate);};list.push(b);});
        if(candidates.length===8){const next=ui.el('button',ui.t('More matches','Más resultados'));next.type='button';next.onclick=()=>find(offset+8);list.push(next);}
        show(list);if(!candidates.length)ui.setText(status,data.ask||data.note?ui.t(data.ask||data.note,data.ask_es||data.note_es||data.ask||data.note):make?ui.t('No product with a recipe matches. Try part of the name or the code, e.g. classic or 900.','Ningún producto con receta coincide. Prueba parte del nombre o el código, p. ej. classic o 900.'):ui.t('No matches. Change the search.','Sin resultados. Cambia la búsqueda.'));
      }catch(error){if(token===generation&&input.isConnected)failed(error);}finally{if(token===generation)search.disabled=false;}}
    search.onclick=()=>find();
    input.onkeydown=event=>{if(event.key==='Enter'){event.preventDefault();find();}else if(event.key==='ArrowDown'&&options.children.length){event.preventDefault();options.children[0].focus?.();}else if(event.key==='Escape'){show([]);}};
    options.onkeydown=event=>{const items=[...options.children],at=items.indexOf(event.target);if(at<0)return;if(event.key==='ArrowDown'||event.key==='ArrowUp'){event.preventDefault();const next=items[at+(event.key==='ArrowDown'?1:-1)];if(next)next.focus?.();else if(event.key==='ArrowUp')input.focus?.();}else if(event.key==='Escape'){show([]);input.focus?.();}};
    return {set(candidate,settings={}){if(settings.fromOrder)globalThis.FLLayout?.work?.pick(input);clearTimeout(timer);generation++;value=candidate;input.value=candidate.label;ui.setText(status,ui.t('Selected: '+candidate.label,'Seleccionado: '+candidate.label));show([]);changed(candidate,settings);},get value(){return value;},id(){if(!value)throw ui.problem(ui.t('Choose '+en,'Elige '+es));return value.id;},clear(){input.value='';reset();},input};
  }
  function render(){if(!FLDashboard.writesEnabled)return;invalidate();makeCarry=null;makeKey=null;attemptId=newAttempt();content.replaceChildren();const toolbar=ui.el('div',undefined,content);toolbar.className='toolbar';
    const l=ui.el('label',ui.t('Entry type','Tipo de entrada'),toolbar),select=ui.el('select',undefined,l);select.id='entry-action';actions.filter(([v])=>v===action||(!refused(v)&&(v!=='count'||countsOn!==false))).forEach(([v,en,es])=>{const o=ui.el('option',ui.t(en,es),select);o.value=v;});select.value=action;select.onchange=async()=>{if(globalThis.FLLayout?.work?.mayLeave()===false){select.value=action;return;}action=select.value;invalidate();content.replaceChildren();const url=new URL(location.href);url.searchParams.set('action',action);history.replaceState({},'',url);await loadStockRules();render();};
    if(refused(action)){const p=ui.el('p',ui.t('Arturo or Michael records counts and found stock. Choose another entry type, or tell one of them what you found.','Arturo o Michael registran los conteos y el inventario encontrado. Elige otro tipo de entrada, o dile a uno de ellos lo que encontraste.'),content);p.className='panel neutral';p.id='inventory-people';return;}
    if(action==='receive')ui.deliveries?.(content);
    if(action==='receive')window.coconutContainers?.(ui,content,(path,panel)=>{
      invalidate();form.hidden=true;panel.hidden=true;
      controller=ui.ticketCard(draft,path,{},{allowPhoto:true,photoKind:'bol',onCancel:render,onEdit:render,
        onBusy:busy=>{select.disabled=busy;},onRecorded:()=>{
          globalThis.FLLayout?.work?.saved(content);
          const again=ui.el('button',ui.t('Record another entry','Registrar otra entrada'),draft);
          again.type='button';again.onclick=render;
        }});
      draft.scrollIntoView({block:'start'});
    });
    if(action==='make')window.ingredientStaging?.(ui,content,()=>{invalidate();makeCarry=null;form.hidden=false;});
    const form=ui.el('form',undefined,content);form.id='entry-form';form.className='panel';const fields=ui.el('div',undefined,form);fields.className='fields';const values={},choices={};
    function field(name,en,es,type='text',required=false,parent=fields){const label=ui.el('label',ui.t(en,es),parent),input=ui.el(type==='textarea'?'textarea':'input',undefined,label);input.name=name;if(type!=='textarea')input.type=type;input.required=required;if(type==='number')input.step='any';values[name]=input;return input;}
    function choose(name,en,es,kind='product',context,changed,parent=fields){return choices[name]=picker(parent,name,en,es,kind,context,changed);}
    // Found keeps its four reasons. Adjust follows the direction of the change (migration 096):
    // removing stock offers the destinations plus wrong lot / data-entry error, adding stock the reasons that can add, and the
    // list is refilled whenever the pounds change. `fill` also takes FL's own list after a refusal.
    function reason(){const label=ui.el('label',ui.t('Reason','Motivo'),fields),s=ui.el('select',undefined,label);s.name='reason_code';s.required=true;
      const fill=list=>{const keep=s.value;s.replaceChildren();ui.el('option',list.length||action==='found'?ui.t('Choose reason','Elige motivo'):ui.t('Enter the change in lb first','Primero escribe el cambio en lb'),s).value='';list.forEach(([v,en,es])=>{const o=ui.el('option',ui.t(en,es),s);o.value=v;});s.value=list.some(([v])=>v===keep)?keep:'';};
      fill(action==='found'?reasonLabels.filter(([v])=>['physical_count','missing_receipt','missing_production','unknown'].includes(v)):ui.adjustReasons(values.delta_lb?.value,stockRules));values.reason_code=s;return fill;}
    let adjustRefused=()=>{};
    let bakingDate=null,bakingAsked=0,bakingWaiting=false,bakingForget=()=>{},batchesLoaded=true,fifoChosen=false;let changes=[],overrides=[],allocations=[],orderLines=[],standaloneLots=null,wrongLot=null,shipmentLotSelectors=[],recentSourceLot=null,finishBatch=null,formAttachment=null,formPhotoFile=null,formPhotoStatus=null,formPhotoType=null,driverPhoto=null,driverFile=null,photoPending=false,syncReceiveLotControl=()=>{},orderHost=null,receiveMatching=null,supplierLots=null,delivery=null;
    if(['receive','found','make'].includes(action))choose('product','Product','Producto',action==='make'?'make_product':'product',undefined,()=>{if(action==='found'){choices.known_lot?.clear();if(values.lot_code)values.lot_code.value='';}if(action==='receive'){syncReceiveLotControl();receiveMatching?.reload();}});
    if(action==='receive'){choose('supplier','Supplier','Proveedor','supplier',undefined,(_candidate,settings)=>{
        if(!settings?.fromOrder)receiveMatching?.reload('supplier');
      });
      orderHost=ui.el('div',undefined,fields);orderHost.className='wide purchase-match';orderHost.hidden=true;
      field('cases','Cases / containers received','Cajones / envases recibidos','number',true).step='1';field('case_size_lb','lb per case / container','lb por cajón / envase','number',true);field('bol_reference','BOL / delivery reference','BOL / referencia de entrega','text',true);const supplierLot=field('supplier_lot_code','Supplier lot','Lote del proveedor'),noLot=field('no_supplier_lot','No supplier lot number found','No se encontró número de lote del proveedor','checkbox');noLot.parentElement.className='check';supplierLots=ui.supplierLotRows?.({fields,first:supplierLot,invalidate});const lotHelp=ui.el('p',ui.t('For ingredients, enter the supplier lot. If you looked and there is none, select No supplier lot number found. That is enough: no task is opened.','Para ingredientes, escribe el lote del proveedor. Si buscaste y no hay, selecciona No se encontró número de lote del proveedor. Con eso basta: no se abre ninguna tarea.'),fields);lotHelp.className='wide muted';syncReceiveLotControl=()=>{const required=choices.product.value?.supplier_lot_required,ingredient=required!==false&&(choices.product.value?.type||'ingredient')==='ingredient';supplierLot.required=required===true&&!noLot.checked;noLot.parentElement.hidden=!ingredient;noLot.disabled=!ingredient;lotHelp.hidden=!ingredient;if(!ingredient)noLot.checked=false;supplierLots?.show(ingredient&&!noLot.checked);};noLot.onchange=()=>{syncReceiveLotControl();invalidate();};syncReceiveLotControl();field('lot_code','FL lot code (optional)','Código de lote FL (opcional)');field('note','Note (optional)','Nota (opcional)','textarea').maxLength=2000;}
    // Count (116): the person types the amount counted; FL works out the change and corrects the stock.
    if(action==='count'){choose('lot','Lot you counted','Lote que contaste','lot');const amount=field('counted_lb','Counted amount (lb)','Cantidad contada (lb)','number',true);amount.min='0';amount.inputMode='decimal';
      const why=field('note','If it does not match FL: why, in your own words','Si no coincide con FL: por qué, con tus propias palabras','textarea');why.maxLength=2000;
      const help=ui.el('p',ui.t('Count what is there now. First record every Make, Pack, Receive and Ship that already happened; otherwise FL compares with the wrong amount. One lot at a time.','Cuenta lo que hay ahora. Primero registra cada Producir, Empacar, Recibir y Enviar que ya pasó; si no, FL compara con una cantidad equivocada. Un lote a la vez.'),fields);help.className='wide muted';
      const list=ui.el('a',ui.t('Count differences','Diferencias de conteo'),ui.el('p',undefined,fields));list.href='counts.html';}
    if(action==='adjust'){let syncPair=()=>{};choose('lot','Lot to adjust','Lote a ajustar','lot',undefined,()=>{choices.paired_lot?.clear();wrongLot?.lotChanged();syncPair();});const delta=field('delta_lb','Change in lb (negative removes stock)','Cambio en lb (negativo resta inventario)','number',true),fillReasons=reason();
      const hint=ui.el('p','',fields);hint.className='wide muted';hint.setAttribute('role','status');hint.dataset.adjustHint='';
      // "Shipped but not recorded" names the sales order: an explanation only, the order itself is not changed.
      const orderBox=ui.el('div',undefined,fields);orderBox.className='wide fields';orderBox.hidden=true;orderBox.dataset.destinationOrder='';
      choose('destination_order','Sales order it shipped on','Pedido de venta con el que se envió','order',undefined,undefined,orderBox);
      const pairBox=ui.el('div',undefined,fields);pairBox.className='wide';pairBox.hidden=true;
      choose('paired_lot','Lot that was really used','Lote que se usó realmente','lot',()=>({product_id:choices.lot.value?.product_id}),undefined,pairBox);
      syncPair=()=>{wrongLot?.sync();pairBox.hidden=bothSides||!(choices.lot.value?.purchased_ingredient&&Number(delta.value)>0&&values.reason_code.value==='wrong_lot');};
      if(bothSides)wrongLot=ui.wrongLotForm({fields,choose,invalidate,lot:()=>choices.lot.value,delta:()=>Number(delta.value),reason:()=>values.reason_code.value});
      const note=field('note','Why is it off? In your own words','¿Por qué no cuadra? Con tus propias palabras','textarea');note.minLength=5;
      const syncAdjust=()=>{const n=Number(delta.value),code=values.reason_code.value;orderBox.hidden=!(n<0&&code===ui.orderDestination);note.required=ui.adjustNoteRequired(code,delta.value,stockRules);
        ui.setText(hint,n<0?ui.t('Removing stock: choose where it went. If it was never really on this lot, choose Wrong lot used or Data-entry error and write a note.','Para quitar inventario: elige a dónde se fue. Si en realidad nunca estuvo en este lote, elige Lote equivocado o Error de captura y escribe una nota.'):n>0?ui.t('Adding stock: choose why.','Para agregar inventario: elige el motivo.'):'');};
      delta.oninput=()=>{fillReasons(ui.adjustReasons(delta.value,stockRules));syncAdjust();syncPair();};values.reason_code.onchange=()=>{if(stockRules&&Number(delta.value)>0&&values.reason_code.value==='missing_receipt'){const lot=choices.lot.value;sessionStorage.setItem('fl-receive-carry',JSON.stringify({product_id:lot?.product_id,product_name:lot?.product_name,pounds:Number(delta.value)}));location.href=FLReceipts.page('entry.html',{action:'receive'});return;}syncAdjust();syncPair();};
      // FL refused the reason and sent its own list (for example an API still on the old rules): offer exactly that list.
      adjustRefused=error=>{const list=error?.result?.detail?.valid_reasons;if(!Array.isArray(list)||!list.length)return;fillReasons(list.map(r=>[r.code,r.label_en,r.label_es]));syncAdjust();form.hidden=false;};}
    if(action==='found'){choose('known_lot','Known FL lot (optional)','Lote FL conocido (opcional)','lot',()=>({product_id:choices.product.id()}),selected=>{if(values.lot_code)values.lot_code.value=selected?.lot_code||'';});field('quantity','Found lb','lb encontradas','number',true);reason();field('notes','Note — English','Nota — inglés','textarea');field('notes_es','Note — Spanish','Nota — español','textarea');field('found_location','Found location','Lugar del hallazgo');field('supplier_lot_code','Supplier lot, if known','Lote de proveedor, si se conoce');field('lot_code','FL lot code (optional)','Código de lote FL (opcional)');}
    if(action==='make'){
      const pans=field('batches','Number of pans','Número de bandejas (pans)','number',true);pans.step='1';pans.min='1';pans.inputMode='numeric';pans.parentElement.className='pans-field';const pansHelp=ui.el('p',ui.t('1 pan = one batch of this product. FL multiplies the recipe by the pans and shows every ingredient with one suggested lot.','1 bandeja = un lote de este producto. FL multiplica la receta por las bandejas y muestra cada ingrediente con un lote sugerido.'),fields);pansHelp.className='wide muted';
      // Weighed batch output: what the scale reads for all pans. Blank books pans × pan lb as before.
      const weighed=field('weighed_output_lb','Weighed output, all pans (lb)','Peso de salida, todas las bandejas (lb)','number');weighed.min='0.01';weighed.inputMode='decimal';weighed.parentElement.className='weighed-field';const weighedHelp=ui.el('p',ui.t('Optional. Enter what the scale shows for the whole run; FL books that on the batch lot. Ingredients still follow the recipe × pans. Leave blank to book pans × pan lb.','Opcional. Escribe lo que marca la báscula para toda la producción; FL registra eso en el lote. Los ingredientes siguen la receta × bandejas. Déjalo vacío para registrar bandejas × lb por bandeja.'),fields);weighedHelp.className='wide muted';
      const sku=field('confirmed_sku','I confirm the selected output product/SKU','Confirmo el producto/SKU de salida','checkbox');
      // Rarely used: output lot code, note and substitutions stay folded away.
      const more=ui.el('details',undefined,fields);more.className='wide make-more';ui.el('summary',ui.t('More options: lot code, note, substitution','Más opciones: código de lote, nota, sustitución'),more);const moreFields=ui.el('div',undefined,more);moreFields.className='fields';
      field('lot_code','Output lot code (optional)','Código de lote de salida (opcional)','text',false,moreFields);field('note','Note (optional)','Nota (opcional)','textarea',false,moreFields).maxLength=2000;
      const area=ui.el('section',undefined,more);area.className='wide';ui.el('h2',ui.t('Substitutions','Sustituciones'),area);ui.el('p',ui.t('For example: rolled oats for oat bran, or 1,000 CT chips for 4,000 CT. Choose both products and the actual substitute lot.','Por ejemplo: avena en hojuelas por salvado de avena, o chips 1.000 CT por 4.000 CT. Elige ambos productos y el lote usado.'),area);
      const add=ui.el('button',ui.t('Add substitution','Agregar sustitución'),area);add.type='button';const rows=ui.el('div',undefined,area);
      add.onclick=()=>{invalidate();const row=ui.el('fieldset',undefined,rows);ui.el('legend',ui.t('Substitution','Sustitución'),row);const original=picker(row,'original','Recipe ingredient','Ingrediente de receta','product');let lot;const replacement=picker(row,'substitute','Substitute product','Producto sustituto','product',()=>({}),()=>lot?.clear());lot=picker(row,'substitute-lot','Substitute lot','Lote sustituto','lot',()=>({product_id:replacement.id()}));
        const reason=ui.makeReasonSelect(row,'substitution_reason','substituted');reason.required=true;const noteLabel=ui.el('label',ui.t('Note (required for Other)','Nota (obligatoria para Otro)'),row),note=ui.el('input',undefined,noteLabel);note.name='substitution_note';note.maxLength=2000;const item={original,replacement,lot,reason,note};changes.push(item);const remove=ui.el('button',ui.t('Remove substitution','Quitar sustitución'),row);remove.type='button';remove.onclick=()=>{changes=changes.filter(c=>c!==item);row.remove();invalidate();};};
      // Lots (and a second lot) are chosen per ingredient on the draft (make-formula.js).
    }
    let bagsMode=false;
    const pouch=product=>(packingDayAvailable&&product?.pack_format==='bagged')||/\d\s*[x×]\s*\d/i.test(product?.name||product?.label||'');
    // Cases keep the lot of the day they were baked (cards 04.1/04.2): the date stamped on the case finds the batch.
    function askBakingDate(source,parent,chosen,useLot,clear){
      ui.setText(chosen,ui.t('No batch chosen yet. For cases, enter the baking date or choose the batch. For pouches, FL uses the oldest batch first unless you choose.','Aún no hay lote elegido. Para cajones, escribe la fecha de horneado o elige el lote. Para bolsas, FL usa primero el lote más antiguo si no eliges.'));
      const label=ui.el('label',ui.t('Baking date on the cases','Fecha de horneado en los cajones'),parent),input=ui.el('input',undefined,label);input.type='date';input.dataset.bakingDate='';bakingDate=input;
      const status=ui.el('p','',parent),found=ui.el('div',undefined,parent);status.setAttribute('role','status');
      bakingForget=()=>{if(!bakingWaiting)return;bakingWaiting=false;bakingAsked++;input.value='';ui.setText(status,'');};   // a pouch, a batch or a source lot was chosen meanwhile: the late answer no longer counts
      input.onchange=async()=>{const day=input.value,turn=++bakingAsked;fifoChosen=false;bakingWaiting=!!day;found.replaceChildren();clear();
        ui.setText(chosen,ui.t('No batch chosen yet.','Aún no hay lote elegido.'));if(!day){ui.setText(status,'');return;}
        ui.setText(status,ui.t('Looking for that day…','Buscando ese día…'));
        try{const data=await ui.request('/entry/lots?'+new URLSearchParams({product_id:String(source.id),pack_source:'true',baked_on:day}),undefined,{background:true,read:true});
          if(turn===bakingAsked)bakingWaiting=false;if(turn!==bakingAsked||!form.isConnected||choices.source.value?.id!==source.id)return;
          const lots=data.baked_on===day?data.lots||[]:[];
          if(!lots.length){ui.setText(status,ui.t('No batch of this product was baked that day in FL. Check the date, or choose the batch below.','En FL no hay lote de este producto horneado ese día. Revisa la fecha o elige el lote abajo.'));return;}
          if(lots.length===1){useLot(lots[0]);ui.setText(status,lots[0].on_hold?ui.t('This batch is ON HOLD'+(lots[0].hold_why?': '+lots[0].hold_why:'')+'.','Este lote está RETENIDO'+(lots[0].hold_why_es?': '+lots[0].hold_why_es:'')+'.'):'');return;}
          ui.setText(status,ui.t('That day has more than one batch. Choose yours.','Ese día tiene más de un lote. Elige el tuyo.'));
          lots.forEach(lot=>{const b=ui.el('button',lot.lot_code+' · '+ui.formatNumber(lot.available_lb??lot.on_hand_lb)+' lb'+(lot.on_hold?ui.t(' · ON HOLD',' · RETENIDO'):''),found);b.type='button';b.dataset.bakedLot=String(lot.id);b.onclick=()=>useLot(lot);});
        }catch(error){if(turn===bakingAsked)bakingWaiting=false;if(turn===bakingAsked&&form.isConnected)ui.setText(status,ui.t('That day could not be looked up. Choose the batch below.','No se pudo buscar ese día. Elige el lote abajo.'));}
      };
    }
    if(action==='pack'){
      let syncPack=()=>{};
      choose('source','Source batch or bulk item','Lote de producción o producto a granel de origen','product',()=>({product_type:'pack_source'}),async selected=>{choices.target?.clear();recentSourceLot=null;fifoChosen=false;bakingDate=null;bakingForget=()=>{};bakingWaiting=false;bakingAsked++;batchesLoaded=!selected||selected.type!=='batch';allocations=[];manualRows.replaceChildren();recent.replaceChildren();finishBatch.box.hidden=true;finishBatch.input.checked=true;if(!selected)return;ui.el('h3',ui.t('Choose the batch on the tag','Elige el lote de la etiqueta'),recent);const fifo=ui.el('button',ui.t('Use suggested FIFO (oldest first)','Usar FIFO sugerido (más antiguo primero)'),recent);fifo.type='button';fifo.onclick=()=>{bakingForget();bakingAsked++;fifoChosen=true;recentSourceLot=null;allocations=[];manualRows.replaceChildren();ui.setText(selectedLot,ui.t('Suggested FIFO selected. Confirm every physical tag on the draft.','FIFO sugerido seleccionado. Confirma cada etiqueta física en el borrador.'));invalidate();};const selectedLot=ui.el('p',ui.t('Suggested FIFO selected. Confirm every physical tag on the draft.','FIFO sugerido seleccionado. Confirma cada etiqueta física en el borrador.'),recent);selectedLot.setAttribute('role','status');
        const useLot=lot=>{bakingForget();bakingAsked++;recentSourceLot=lot;allocations=[];manualRows.replaceChildren();ui.setText(selectedLot,ui.t('Selected batch: '+lot.lot_code,'Lote seleccionado: '+lot.lot_code));invalidate();};
        try{const data=await ui.request('/entry/lots?'+new URLSearchParams({product_id:String(selected.id),pack_source:'true'}),undefined,{background:true});if(choices.source.value?.id!==selected.id)return;batchesLoaded=true;finishBatch.box.hidden=!data.finishes_batch_applies;if(data.baking_date_applies)askBakingDate(selected,recent,selectedLot,useLot,()=>{recentSourceLot=null;allocations=[];manualRows.replaceChildren();invalidate();});const rows=packBatches(data.lots);if(rows.length)ui.el('p',rows.some(finished)?ui.t('Recent batches — open ones first, newest first. Finished ones have 0 lb left. Choose yours, then confirm its physical tag on the draft.','Lotes recientes — primero los abiertos, los más nuevos antes. Los terminados tienen 0 lb. Elige el tuyo y luego confirma su etiqueta física en el borrador.'):ui.t('Recent batches — newest first. Choose yours, then confirm its physical tag on the draft.','Lotes recientes — más nuevos primero. Elige el tuyo y luego confirma su etiqueta física en el borrador.'),recent);rows.forEach(lot=>{const b=ui.el('button',lot.lot_code+' · '+ui.formatNumber(lot.available_lb??lot.on_hand_lb)+' lb',recent);const marks=[];if(finished(lot)){b.dataset.finishedBatch='';marks.push([' · Finished',' · Terminado']);}if(lot.on_hold){b.dataset.onHold='';marks.push([' · ON HOLD',' · RETENIDO']);}if(marks.length){const name=b.textContent;ui.setText(b,ui.t(name+marks.map(m=>m[0]).join(''),name+marks.map(m=>m[1]).join('')));}b.type='button';b.dataset.recentLot=String(lot.lot_id||lot.id);b.onclick=()=>useLot(lot);});}catch(error){if(choices.source.value?.id===selected.id)ui.el('p',ui.t('Recent batches could not be loaded. Use FIFO or choose a source lot below.','No se pudieron cargar los lotes recientes. Usa FIFO o elige un lote abajo.'),recent);}
      });const recent=ui.el('section',undefined,fields);recent.className='wide recent-batches';choose('target','Packed product','Producto empacado','product',()=>({product_id:choices.source.id()}),selected=>{if(pouch(selected))bakingForget();syncPack(selected);});field('cases','Cases to pack','Cajones para empacar','number',true).step='1';field('case_weight_lb','lb per case (optional override)','lb por cajón (opcional)','number');field('target_lot_code','Output lot (optional)','Lote de salida (opcional)');field('note','Note (optional)','Nota (opcional)','textarea').maxLength=2000;
      if(packingDayAvailable){
      const printed=field('best_by','Best by on pouch (if printed)','Consumir antes de (si está impreso en la bolsa)','date');
      const missing=field('undated','Some pouches have no date','Algunas bolsas no tienen fecha','checkbox');
      const byBags=ui.el('label',ui.t('Count emptied 50 lb bags by delivery','Contar bolsas vaciadas de 50 lb por entrega'),fields);
      const check=ui.el('input',undefined,byBags);check.type='checkbox';
      const bagHint=ui.el('p',ui.t('Enter 0 for a partly used bag. This links the delivery without taking pounds. Count the bag when empty. Untick for the usual pounds entry.','Escribe 0 si usaste parte de una bolsa. Así se vincula la entrega sin descontar libras. Cuenta la bolsa cuando se vacíe. Quita la marca para ingresar libras como antes.'),fields);
      bagHint.className='wide';
      const hint=ui.el('p',ui.t('The lot is the packing date. List all baking dates or deliveries below.','El lote es la fecha de empaque. Agrega todas las fechas de horneado o entregas abajo.'),fields);
      hint.className='wide';
      syncPack=(product,changed=true)=>{
        const crumb=/graham.*crumb/i.test(product?.name||product?.label||'')&&Number(product?.case_size_lb)===10;
        if(changed){check.checked=crumb;printed.value='';missing.checked=false;}
        byBags.hidden=bagHint.hidden=!crumb;
        if(bagsMode!==Boolean(crumb&&check.checked)){allocations=[];manualRows.replaceChildren();recentSourceLot=null;}
        bagsMode=Boolean(crumb&&check.checked);
        for(const input of [printed,missing])input.parentElement.hidden=input.disabled=!pouch(product);
        values.target_lot_code.parentElement.hidden=values.target_lot_code.disabled=!product?false:!!pouch(product)&&!bagsMode;
        values.case_weight_lb.parentElement.hidden=values.case_weight_lb.disabled=bagsMode;
        recent.hidden=splitHint.hidden=bagsMode;
        hint.hidden=!pouch(product)||bagsMode;
      }
      check.onchange=()=>{syncPack(choices.target.value,false);invalidate();};
      }
      // Coconut batch yield rule (110): ticked by default; untick only when more of this batch will be packed later.
      {const box=ui.el('section',undefined,fields);box.className='wide';box.hidden=true;box.dataset.finishBatch='';const label=ui.el('label',undefined,box),input=ui.el('input',undefined,label);label.className='check';input.type='checkbox';input.name='finishes_batch';input.checked=true;ui.el('span',ui.t('This finishes the batch','Esto termina el lote'),label);ui.el('p',ui.t('Untick only if more of this batch will be packed later. Ticked, whatever is left on the batch is saved as its yield difference and the batch ends at zero.','Desmarca solo si se empacará más de este lote después. Marcado, lo que quede del lote se guarda como diferencia de rendimiento y el lote queda en cero.'),box);input.onchange=()=>invalidate();finishBatch={box,input};}
      const area=ui.el('section',undefined,fields);area.className='wide';const add=ui.el('button',ui.t('Add a source lot (baking date or delivery)','Agregar un lote de origen (fecha de horneado o entrega)'),area);const splitHint=ui.el('p',ui.t('List every lot used today. Leave the pounds blank and FL splits the total from the cases.','Lista cada lote usado hoy. Deja las libras en blanco y FL reparte el total según los cajones.'),area);splitHint.className='muted';add.type='button';const manualRows=ui.el('div',undefined,area);add.onclick=()=>{invalidate();bakingForget();bakingAsked++;recentSourceLot=null;const row=ui.el('fieldset',undefined,manualRows),lot=picker(row,'allocation-lot','Source lot','Lote de origen','lot',()=>({product_id:choices.source.id()}));const label=ui.el('label',ui.t('lb from this lot (optional)','lb de este lote (opcional)'),row),qty=ui.el('input',undefined,label);qty.type='number';qty.step=bagsMode?'1':'any';qty.required=bagsMode;
        if(bagsMode){qty.min='0';ui.setText(label,ui.t('50 lb bags emptied from this delivery','Bolsas de 50 lb vaciadas de esta entrega'));label.append(qty);}
        const item={lot,qty};allocations.push(item);const remove=ui.el('button',ui.t('Remove allocation','Quitar asignación'),row);remove.type='button';remove.onclick=()=>{allocations=allocations.filter(c=>c!==item);row.remove();invalidate();};};
      syncPack(null);
      if(packingDayAvailable){
      const search=ui.el('details',undefined,content);search.className='panel';
      ui.el('summary',ui.t('Find packs by date','Buscar empaques por fecha'),search);
      const day=ui.el('input',undefined,ui.el('label',ui.t('Printed or packing date','Fecha impresa o de empaque'),search));day.type='date';
      const find=ui.el('button',ui.t('Find packs','Buscar empaques'),search);
      const none=ui.el('button',ui.t('Show packs with undated pouches','Ver empaques con bolsas sin fecha'),search);
      const results=ui.el('div',undefined,search);results.setAttribute('role','status');
      let generation=0;
      async function lookup(query){
        const current=++generation;
        results.replaceChildren();
        try{
          const data=await ui.request('/entry/packed?'+query,undefined,{read:true});
          if(current!==generation)return;
          let loss=0,crumbs=false,partial=false;
          for(const r of data.packs){
            const d=r.details,parts=[r.name,d.day,r.cases+ui.t(' cases',' cajones'),r.sources.join(', '),...r.baked];
            if(d.best_by)parts.push(ui.t('Best by ','Consumir antes de ')+d.best_by);
            if(d.undated)parts.push(ui.t('Some undated','Algunas sin fecha'));
            if(d.emptied_bags){crumbs=true;loss+=d.loss_lb;partial||=!!d.partial_lots;parts.push(d.partial_lots?ui.t('Open bag · trace only','Bolsa abierta · solo rastreo'):ui.t('Loss ','Merma ')+d.loss_lb+' lb');}
            const link=ui.el('a',r.receipt_number,ui.el('p',parts.join(' · ')+' ',results));link.href=FLReceipts.link(r.receipt_number);
            ui.el('a',ui.t(' Lot history',' Historial de lotes'),link.parentElement).href='lot-history.html?product_id='+r.product_id;
          }
          if(crumbs)ui.el('p',(partial?ui.t('Difference including open bags ','Diferencia con bolsas abiertas '):ui.t('Total loss ','Merma total '))+loss+' lb',results);
          if(!data.packs.length)ui.el('p',ui.t('No packs found.','No se encontraron empaques.'),results);
        }catch(error){if(current===generation)ui.el('p',error.message,results);}
      }
      find.onclick=()=>day.value&&lookup('day='+day.value);none.onclick=()=>lookup('undated=true');
      }
    }
    if(action==='ship'){
      const label=ui.el('label',ui.t('Shipment type','Tipo de envío'),fields),mode=ui.el('select',undefined,label);mode.name='ship_mode';[['order','Sales order / Pedido'],['standalone','Standalone / Sin pedido']].forEach(([v,t])=>{const o=ui.el('option',t,mode);o.value=v;});values.ship_mode=mode;
      const order=ui.el('div',undefined,fields);order.className='wide fields';const standalone=ui.el('div',undefined,fields);standalone.className='wide fields';standalone.hidden=true;
      // B54: the supplier lot beside the CNS lot code, exactly as FL stores it. Display and search only:
      // a lot without one shows nothing extra, and pooled stock lists every number, never one as its own.
      const shipSupplier=lot=>{const s=lot?.supplier_lot;if(!s)return null;if(s.kind==='supplier'&&s.code)return ['supplier lot '+s.code,'lote del proveedor '+s.code];if(s.kind==='pooled'&&s.codes?.length===1&&s.several_suppliers)return ['supplier lot '+s.codes[0]+' from more than one supplier (pooled)','lote del proveedor '+s.codes[0]+' de más de un proveedor (mezclado)'];if(s.kind==='pooled'&&s.codes?.length===1&&s.supplier_not_recorded)return ['supplier lot '+s.codes[0]+', supplier not recorded for part of it (pooled)','lote del proveedor '+s.codes[0]+', proveedor no registrado en una parte (mezclado)'];if(s.kind==='pooled'&&s.codes?.length)return ['supplier lots '+s.codes.join(', ')+(s.others_not_recorded?' and others not recorded':'')+' (pooled)','lotes del proveedor '+s.codes.join(', ')+(s.others_not_recorded?' y otros no registrados':'')+' (mezclado)'];if(s.kind==='no_lot')return ['No lot on label','Sin lote en la etiqueta'];return null;};
      const shipLotText=lot=>{const sup=shipSupplier(lot),lb=ui.formatNumber(lot.available_lb);return ui.t(lot.lot_code+(sup?' · '+sup[0]:'')+' · '+lb+' lb available',lot.lot_code+(sup?' · '+sup[1]:'')+' · '+lb+' lb disponibles');};
      const shipLotKey=text=>String(text??'').toLowerCase().replace(/[^a-z0-9]+/g,'');
      const shipLotMatches=(lot,typed)=>{const key=shipLotKey(typed);if(!key)return true;const s=lot?.supplier_lot;return [lot.lot_code,...(s?.kind==='supplier'?[s.code]:s?.kind==='pooled'?s.codes||[]:[])].some(code=>shipLotKey(code).includes(key));};
      function shippedLots(host,productId,lineId,{background=false}={}){
        const box=ui.el('fieldset',undefined,host);box.className='wide';box.dataset.shipLots=String(productId);if(lineId)box.dataset.shipLineId=String(lineId);
        ui.el('legend',ui.t('Lots being shipped','Lotes que se envían'),box);
        const label=ui.el('label',ui.t('Lot choice','Selección de lotes'),box),method=ui.el('select',undefined,label);method.name='shipment_lot_mode';
        [['fifo','Suggested lots','Lotes sugeridos'],['manual','Choose actual lot(s)','Elegir los lotes reales']].forEach(([value,en,es])=>{const option=ui.el('option',ui.t(en,es),method);option.value=value;});method.value='fifo';
        ui.el('p',ui.t('FL suggests the lots: those made on the pallet label dates first when every pallet has a date, otherwise the oldest first. Choose the actual lots if different; the draft shows the quantities from each lot.','FL sugiere los lotes: primero los hechos en las fechas de las etiquetas de las tarimas cuando cada tarima tiene fecha; si no, los más antiguos primero. Elige los lotes reales si son distintos; el borrador muestra la cantidad de cada lote.'),box);
        const status=ui.el('p',undefined,box);status.setAttribute('role','status');
        const heldNote=ui.el('p',undefined,box);heldNote.className='notice bad';heldNote.dataset.heldShipLots='';heldNote.hidden=true;
        const manual=ui.el('div',undefined,box);manual.hidden=true;const searchLabel=ui.el('label',ui.t('Find a lot: type the lot number or the supplier lot number on the bag','Buscar un lote: escribe el número de lote o el lote del proveedor que está en la bolsa'),manual),search=ui.el('input',undefined,searchLabel);search.type='search';search.name='shipment_lot_search';search.autocomplete='off';search.onkeydown=event=>{if(event.key==='Enter')event.preventDefault();};const searchStatus=ui.el('p',undefined,manual);searchStatus.setAttribute('role','status');searchStatus.dataset.shipLotSearch='';const rows=ui.el('div',undefined,manual),add=ui.el('button',ui.t('Add another shipped lot','Agregar otro lote enviado'),manual);add.type='button';
        let lots=[],heldLots=[],items=[],loaded=false;
        function addLot(lotId,amount=''){
          const row=ui.el('fieldset',undefined,rows);row.className='fields';
          const lotLabel=ui.el('label',ui.t('Shipped lot · available lb','Lote enviado · lb disponibles'),row),select=ui.el('select',undefined,lotLabel);select.name='shipment_lot_id';
          // The list keeps FL's order (oldest first). Typing in the search box only narrows what is listed:
          // the lot already chosen in this row always stays, so the search never changes a choice.
          const fill=chosen=>{const found=lots.filter(lot=>shipLotMatches(lot,search.value)),shown=found.length?lots.filter(lot=>found.includes(lot)||String(lot.lot_id)===String(chosen)):lots;select.replaceChildren();shown.forEach(lot=>{const option=ui.el('option',shipLotText(lot),select);option.value=String(lot.lot_id);});heldLots.forEach(lot=>{const option=ui.el('option',ui.t(lot.lot_code+' · ON HOLD — cannot ship',lot.lot_code+' · RETENIDO — no se puede enviar'),select);option.value='held-'+lot.lot_id;option.disabled=true;option.dataset.onHold='';});select.value=String(chosen??'');};
          fill(lotId??lots[0]?.lot_id??'');
          const selectedInfo=ui.el('span',undefined,lotLabel);selectedInfo.dataset.selectedShipLot='';
          const qtyLabel=ui.el('label',ui.t('lb from this lot','lb de este lote'),row),input=ui.el('input',undefined,qtyLabel);input.type='number';input.name='shipment_lot_quantity';input.step='any';input.min='0';input.value=String(amount);
          const sync=()=>{const selected=lots.find(lot=>String(lot.lot_id)===select.value);input.dataset.lotId=select.value;input.max=selected?String(selected.available_lb):'';selectedInfo.replaceChildren();if(selected)ui.el('span',shipLotText(selected),selectedInfo);};sync();select.onchange=()=>{sync();invalidate();};
          const item={select,input,row,fill};items.push(item);const remove=ui.el('button',ui.t('Remove shipped lot','Quitar lote enviado'),row);remove.type='button';remove.onclick=()=>{items=items.filter(value=>value!==item);row.remove();invalidate();};syncEnabled();
        }
        function syncEnabled(){const active=values.ship_mode.value===(lineId?'order':'standalone');method.disabled=!active;manual.querySelectorAll('input,select,button').forEach(control=>control.disabled=!active||method.value!=='manual');add.disabled=!active||method.value!=='manual'||!loaded||!lots.length;}
        function startManual(){if(!items.length&&loaded&&lots.length)addLot();}
        search.oninput=()=>{const typed=search.value.trim(),found=typed?lots.filter(lot=>shipLotMatches(lot,typed)):[];items.forEach(item=>item.fill(item.select.value));searchStatus.replaceChildren();
          if(typed)ui.el('span',found.length===1?ui.t('1 lot has that number. Choose it in the list below.','1 lote tiene ese número. Elígelo en la lista de abajo.'):found.length?ui.t(found.length+' lots have that number. Check the bag and choose the right one in the list below.',found.length+' lotes tienen ese número. Revisa la bolsa y elige el correcto en la lista de abajo.'):ui.t('No available lot of this product has that number. All lots are listed.','Ningún lote disponible de este producto tiene ese número. Se muestran todos los lotes.'),searchStatus);};
        method.onchange=()=>{manual.hidden=method.value!=='manual';if(!manual.hidden)startManual();syncEnabled();invalidate();};
        add.onclick=()=>{const used=new Set(items.map(item=>item.select.value)),next=lots.find(lot=>!used.has(String(lot.lot_id)));addLot(next?.lot_id);invalidate();};
        async function load(){
          status.replaceChildren();ui.el('span',ui.t('Loading available lots…','Cargando lotes disponibles…'),status);add.disabled=true;
          try{const query=new URLSearchParams({product_id:String(productId)});if(lineId)query.set('line_id',String(lineId));const data=await ui.request('/ship/lots?'+query,undefined,{background});if(box.isConnected===false)return;
            lots=(data.lots||[]).filter(lot=>Number(lot.available_lb)>0);heldLots=data.held_lots||[];heldNote.replaceChildren();heldNote.hidden=!heldLots.length;if(heldLots.length){const list=heldLots.map(lot=>lot.lot_code+' ('+ui.formatNumber(lot.on_hand_lb)+' lb)').join(', '),whys=es=>heldLots.filter(lot=>lot.hold_why).map(lot=>' '+lot.lot_code+': '+(es?lot.hold_why_es:lot.hold_why)+'.').join('');ui.el('span',ui.t('ON HOLD, cannot ship: lot '+list+'. Michael must release it before it can ship.'+whys(false),'RETENIDO, no se puede enviar: lote '+list+'. Michael debe liberarlo antes de enviarlo.'+whys(true)),heldNote);}loaded=true;add.disabled=!lots.length;status.replaceChildren();ui.el('span',lots.length?ui.t('Available stock: '+ui.formatNumber(lots.reduce((sum,lot)=>sum+Number(lot.available_lb),0))+' lb.','Inventario disponible: '+ui.formatNumber(lots.reduce((sum,lot)=>sum+Number(lot.available_lb),0))+' lb.'):ui.t('No lots are available to ship.','No hay lotes disponibles para enviar.'),status);if(method.value==='manual')startManual();syncEnabled();
          }catch(error){if(box.isConnected===false)return;status.replaceChildren();ui.el('span',ui.t('Available lots could not be loaded.','No se pudieron cargar los lotes disponibles.'),status);const retry=ui.el('button',ui.t('Retry available lots','Reintentar lotes disponibles'),status);retry.type='button';retry.onclick=load;}
        }
        syncEnabled();load();
        const selector={syncEnabled,get manual(){return method.value==='manual';},read(total){
          if(method.value!=='manual')return undefined;
          if(!loaded)throw ui.problem(ui.t('Load the available lots before choosing shipped lots.','Carga los lotes disponibles antes de elegir los lotes enviados.'));
          // A row whose lb box is left blank is an unused row, not an error. The lb are never guessed:
          // at least one lot needs a typed amount (reserved stock makes the lot choice matter).
          const filled=items.filter(({input})=>input.value.trim()!=='');
          if(items.length&&!filled.length)throw ui.problem(ui.t('Type the lb shipped from each chosen lot'+(Number.isFinite(total)&&total>0?' (total '+ui.formatNumber(total)+' lb)':'')+', or switch back to Suggested lots.','Escribe las lb enviadas de cada lote elegido'+(Number.isFinite(total)&&total>0?' (total '+ui.formatNumber(total)+' lb)':'')+', o vuelve a Lotes sugeridos.'));
          const result=filled.map(({select,input})=>({lot_id:Number(select.value),quantity_lb:Number(input.value)}));
          if(!result.length||result.some(row=>!row.lot_id||!Number.isFinite(row.quantity_lb)||row.quantity_lb<=0))throw ui.problem(ui.t('Enter positive lb for each shipped lot.','Escribe lb positivas para cada lote enviado.'));
          if(new Set(result.map(row=>row.lot_id)).size!==result.length)throw ui.problem(ui.t('Choose each shipped lot once.','Elige cada lote enviado una sola vez.'));
          if(result.some(row=>row.quantity_lb>Number(lots.find(lot=>Number(lot.lot_id)===row.lot_id)?.available_lb??0)+0.000001))throw ui.problem(ui.t('One lot has fewer pounds available than you entered. Check the lot label and the pounds shipped from it.','Un lote tiene menos libras disponibles de las que indicaste. Revisa la etiqueta y las libras enviadas de ese lote.'));
          const sum=result.reduce((acc,row)=>acc+row.quantity_lb,0);if(!Number.isFinite(total)||Math.abs(sum-total)>0.000001)throw ui.problem(ui.t('The shipped lot quantities must add up to the lb being shipped: lots add up to '+ui.formatNumber(sum)+' lb, shipping '+(Number.isFinite(total)?ui.formatNumber(total):'—')+' lb.','Las cantidades de los lotes deben sumar las lb del envío: los lotes suman '+ui.formatNumber(sum)+' lb, se envían '+(Number.isFinite(total)?ui.formatNumber(total):'—')+' lb.'));
          return result;
        }};shipmentLotSelectors.push(selector);return selector;
      }
      const lines=ui.el('section');lines.className='wide';let fromPallets=false,fillNote=null;
      choose('order','Sales order','Pedido de venta','order',()=>({}),async(selected,{background=false}={})=>{orderLines=[];fromPallets=false;if(fillNote)fillNote.hidden=true;lines.replaceChildren();if(!selected)return;try{const detail=await ui.request('/sales/orders/'+selected.id,undefined,{background});if(choices.order.value?.id!==selected.id)return;
        // Ship follows the pallets: with pallets on the floor FL says how much of each line is on them (on_pallets_lb).
        fromPallets=detail.ship_from_pallets===true;ui.el('h3',ui.t('Quantities to ship (lb)','Cantidades a enviar (lb)'),lines);(detail.lines||[]).filter(line=>!['cancelled','fulfilled'].includes(line.line_status)).forEach(line=>{
        const section=ui.el('section',undefined,lines);section.className='wide';section.dataset.shipmentLineId=String(line.line_id);
        const onPallets=fromPallets&&line.on_pallets_lb!==undefined&&line.on_pallets_lb!==null?Number(line.on_pallets_lb):null;
        const label=ui.el('label',ui.t((line.product_name||line.product||'')+' · remaining lb: '+(line.remaining_lb??'—')+(onPallets===null?'':' · on the pallets: '+ui.formatNumber(onPallets)+' lb'),(line.product_name||line.product||'')+' · lb pendientes: '+(line.remaining_lb??'—')+(onPallets===null?'':' · en las tarimas: '+ui.formatNumber(onPallets)+' lb')),section),input=ui.el('input',undefined,label);input.type='number';input.step='any';input.min='0';input.dataset.lineId=line.line_id;
        const item={id:line.line_id,input,remaining:Number(line.remaining_lb||0),service:!!(line.is_service||line.is_non_weight),onPallets};orderLines.push(item);
        const caseLb=Number(line.case_size_lb);if(!item.service&&caseLb>0){const cases=ui.el('p',undefined,section);cases.className='muted';cases.dataset.shipCases=String(line.line_id);const sync=()=>{const lb=input.value.trim()===''?null:Number(input.value),remainingCases=item.remaining/caseLb,parts=[ui.formatNumber(remainingCases)+' cases remaining',ui.formatNumber(remainingCases)+' cajas pendientes'];if(lb!==null&&Number.isFinite(lb)){parts[0]+=' · shipping '+ui.formatNumber(lb/caseLb)+' cases';parts[1]+=' · se envían '+ui.formatNumber(lb/caseLb)+' cajas';}ui.setText(cases,ui.t(parts[0]+' ('+ui.formatNumber(caseLb)+' lb each)',parts[1]+' ('+ui.formatNumber(caseLb)+' lb c/u)'));};input.oninput=sync;item.syncCases=sync;sync();}
        if(!item.service&&line.product_id)item.lots=shippedLots(section,line.product_id,line.line_id,{background});
      });}catch(error){ui.failure(error);}},order);
      // Fills every line with what is left; each box stays editable (e.g. 9 of 10 cases on hand).
      const fillAll=ui.el('button',ui.t('Fill all remaining quantities','Llenar todas las cantidades pendientes'),order);fillAll.type='button';fillAll.className='secondary wide';fillAll.dataset.fillRemaining='';fillAll.onclick=()=>{let filled=0,left=0;orderLines.forEach(line=>{
        // With pallets on the floor the pallets are the load: each line gets what FL says is on them, never the whole remainder.
        if(fromPallets&&line.onPallets!==null){const lb=Math.min(line.onPallets,line.remaining);line.input.value=lb>0?String(lb):'';filled+=Math.max(lb,0);left+=line.remaining;line.syncCases?.();}
        else if(line.service||line.remaining>0){line.input.value=String(line.remaining);line.syncCases?.();}});
        fillNote.hidden=!fromPallets;
        if(fromPallets){const lb=ui.formatNumber(filled)+' lb',short=left-filled>0.000001;ui.setText(fillNote,ui.t('Filled from the pallets: '+lb+'.'+(short?' The order has '+ui.formatNumber(left)+' lb left; what is not on the pallets is not on this shipment.':''),'Llenado según las tarimas: '+lb+'.'+(short?' Al pedido le quedan '+ui.formatNumber(left)+' lb; lo que no está en las tarimas no va en este envío.':'')));}
        invalidate();};
      fillNote=ui.el('p',undefined,order);fillNote.className='notice wide';fillNote.dataset.filledFromPallets='';fillNote.hidden=true;order.append(lines);
      choose('customer','Customer','Cliente','customer',undefined,undefined,standalone);
      const standaloneLotArea=ui.el('section');standaloneLotArea.className='wide';
      choose('ship_product','Product to ship','Producto a enviar','product',undefined,selected=>{standaloneLots=null;standaloneLotArea.replaceChildren();if(selected)standaloneLots=shippedLots(standaloneLotArea,selected.id,null);},standalone);field('quantity_lb','lb to ship','lb a enviar','number',false,standalone);standalone.append(standaloneLotArea);field('order_reference','Shipment reference','Referencia de envío','text',false,standalone);
      mode.onchange=()=>{order.hidden=mode.value!=='order';standalone.hidden=mode.value!=='standalone';shipmentLotSelectors.forEach(selector=>selector.syncEnabled());invalidate();};
      const kind=ui.el('select',undefined,ui.el('label',ui.t('Shipping paper','Documento de envío'),fields));
      kind.name='paper_type';kind.required=true;values.paper_type=kind;
      for(const [value,en,es] of [['','Choose the paper','Elige el documento'],['bol','Bill of lading','Conocimiento de embarque (BOL)'],
        ['pickup_receipt','Pickup receipt','Recibo de recogida'],['packing_slip','Packing slip','Lista de empaque']]){
        ui.el('option',ui.t(en,es),kind).value=value;
      }
      kind.value='';kind.onchange=invalidate;
      const number=field('bol_reference','Number on the paper','Número del documento','text',true);
      const none=field('no_paper_number','No number on the paper','El documento no tiene número','checkbox');
      const hint=ui.el('p',ui.t('Factory Ledger will use our order number. Without an order, it will use our receipt number when you record.',
        'Factory Ledger usará nuestro número de pedido. Sin pedido, usará nuestro número de recibo al registrar.'),fields);
      hint.className='wide';hint.hidden=true;
      none.onchange=()=>{number.disabled=none.checked;number.required=!none.checked;hint.hidden=!none.checked;invalidate();};
      ui.el('p',ui.t('Attach the signed paper photo or choose No signed copy and explain why.',
        'Adjunta la foto del documento firmado o elige Sin copia firmada y explica por qué.'),fields).className='wide';
    }
    if(action==='receive'){
      let carry;try{carry=JSON.parse(sessionStorage.getItem('fl-receive-carry')||'null');sessionStorage.removeItem('fl-receive-carry');}catch(_){}
      if(carry){
        if(carry.product_id)choices.product.set({id:carry.product_id,label:carry.product_name||String(carry.product_id)});
        if(carry.supplier_id)choices.supplier.set({id:carry.supplier_id,label:carry.supplier_name||String(carry.supplier_id)});
        for(const key of ['lot_code','supplier_lot_code','bol_reference'])if(carry[key]!=null)values[key].value=carry[key];
        if(Array.isArray(carry.more_supplier_lots))supplierLots?.set(carry.more_supplier_lots);
        supplierLots?.carried(carry.lot_code);
        if(carry.no_supplier_lot)values.no_supplier_lot.checked=true;
        // A total weight cannot establish the receipt's real pack size.
        values.cases.value='';values.case_size_lb.value='';
        syncReceiveLotControl();
        // Fields carried over from "Receive again" are unsaved work: tell the page (and the update notice).
        document.dispatchEvent(new Event('change'));
        globalThis.FLLayout?.work?.mark(form);
      }
    }
    if(action==='ship'&&initial.get('order')){const id=initial.get('order');initial.delete('order');ui.request('/sales/orders/'+encodeURIComponent(id),undefined,{background:true}).then(order=>choices.order.set({id:order.order_id,label:shipOrderLabel(order)},{background:true})).catch(ui.failure);}
    field('occurred_at','When it happened — New York time (blank = now)','Cuándo ocurrió — hora de Nueva York (vacío = ahora)','datetime-local');const backfill=field('backfill','Owner backfill','Registro histórico por propietario','checkbox');syncOwnerControl=()=>{const owner=ui.session?.actor?.role==='owner';backfill.parentElement.hidden=!owner;backfill.disabled=!owner;if(!owner)backfill.checked=false;};syncOwnerControl();
    let noCopy=null,noCopyNote=null;
    if(['receive','ship'].includes(action)){
      if(action==='receive'){const typeLabel=ui.el('label',ui.t('Photo shows','La foto muestra'),fields);formPhotoType=ui.el('select',undefined,typeLabel);formPhotoType.name='entry_photo_kind';[['lot_tag','Label / lot tag','Etiqueta / etiqueta de lote'],['bol','BOL / delivery paperwork','BOL / documento de entrega']].forEach(([value,en,es])=>{const option=ui.el('option',ui.t(en,es),formPhotoType);option.value=value;});formPhotoType.value='bol';}
      const label=ui.el('label',ui.t(action==='ship'?'Photo of the signed BOL, pickup receipt or packing slip':'Attach BOL / label / lot-tag photo',action==='ship'?'Foto del BOL, recibo de recogida o nota de empaque firmados':'Adjuntar foto del BOL / etiqueta / lote'),fields);label.className='wide';const photo=ui.el('input',undefined,label);photo.type='file';photo.name='entry_photo';photo.accept='image/jpeg,image/png,image/webp';photo.setAttribute('capture','environment');const status=ui.el('p','',label);formPhotoStatus=status;status.setAttribute('role','status');
      async function uploadPhoto(file,kind,{retype=false}={}){if(photoPending||!file)return;invalidate();const previous=formAttachment;photoPending=true;prepare.disabled=true;photo.disabled=true;if(driverFile)driverFile.disabled=true;if(formPhotoType)formPhotoType.disabled=true;ui.setText(status,ui.t('Uploading photo…','Subiendo foto…'));try{const uploaded=await ui.upload(file,kind);if(!form.isConnected)return;formPhotoFile=file;formAttachment={...uploaded,kind:uploaded.kind||kind};ui.setText(status,ui.t('Photo attached — included with the draft and receipt.','Foto adjunta — incluida con el borrador y el recibo.'));}catch(error){if(form.isConnected){if(retype&&previous){formAttachment=previous;formPhotoType.value=previous.kind;ui.setText(status,ui.t('Photo type was not changed. The attached photo keeps its previous type.','No se cambió el tipo de foto. La foto adjunta conserva su tipo anterior.'));}else{formAttachment=null;formPhotoFile=null;ui.setText(status,ui.t('Photo was not attached. Try again.','La foto no se adjuntó. Intenta de nuevo.'));}ui.failure(error);}}finally{photoPending=false;prepare.disabled=false;photo.disabled=false;if(driverFile)driverFile.disabled=false;if(formPhotoType)formPhotoType.disabled=false;}}
      if(action==='ship'){
        field('driver_bol_reference','Driver’s own BOL number (optional)','Número del BOL del conductor (opcional)');
        const extra=ui.el('label',ui.t('Driver’s own BOL photo (optional, separate from the signed copy)',
          'Foto del BOL del conductor (opcional, aparte de la copia firmada)'),fields);
        driverFile=ui.el('input',undefined,extra);
        driverFile.type='file';driverFile.name='driver_bol_photo';driverFile.accept=photo.accept;
        driverFile.setAttribute('capture','environment');
        const feedback=ui.el('p','',extra);feedback.setAttribute('role','status');
        driverFile.onchange=async()=>{
          if(photoPending)return;
          invalidate();driverPhoto=null;feedback.textContent='';
          const file=driverFile.files?.[0];if(!file)return;
          photoPending=prepare.disabled=photo.disabled=driverFile.disabled=true;
          ui.setText(feedback,ui.t('Uploading photo…','Subiendo foto…'));
          try{
            const uploaded=await ui.upload(file,'truck_photo');
            if(!form.isConnected)return;
            driverPhoto=uploaded.attachment_id;
            ui.setText(feedback,ui.t('Driver’s BOL attached','BOL del conductor adjunto'));
          }catch(error){
            driverFile.value='';ui.setText(feedback,ui.t('Photo was not attached. Try again.','La foto no se adjuntó. Intenta de nuevo.'));
            if(form.isConnected)ui.failure(error);
          }finally{photoPending=prepare.disabled=photo.disabled=driverFile.disabled=false;}
        };
      }
      if(formPhotoType)formPhotoType.onchange=()=>{if(photoPending)return;if(formAttachment&&formPhotoFile)return uploadPhoto(formPhotoFile,formPhotoType.value,{retype:true});invalidate();};
      photo.onchange=()=>{if(photoPending)return;const file=photo.files?.[0];if(!file){invalidate();formAttachment=null;formPhotoFile=null;status.textContent='';return;}return uploadPhoto(file,action==='ship'?'bol':formPhotoType.value);};
      // Card 06.2 (migration 107): with no signed paper at all, choose "No signed copy" and type what happened; Luz is told.
      if(action==='ship'){const noCopyLabel=ui.el('label',ui.t('No signed copy','Sin copia firmada'),fields);noCopyLabel.className='wide';noCopy=ui.el('input',undefined,noCopyLabel);noCopy.type='checkbox';noCopy.name='no_signed_copy';const noteLabel=ui.el('label',ui.t('What happened? (Luz is told)','¿Qué pasó? (se avisa a Luz)'),fields);noteLabel.className='wide';noteLabel.hidden=true;noCopyNote=ui.el('textarea',undefined,noteLabel);noCopyNote.name='no_signed_copy_note';noCopyNote.maxLength=2000;noCopy.onchange=()=>{noteLabel.hidden=!noCopy.checked;if(!noCopy.checked)noCopyNote.value='';};}
      // Migration 111 (owner 2026-12-10/11): the PO number from the BOL or an open order of this supplier
      // ("None of these" saves it unmatched and Luz links it); a BOL photo on every delivery, or
      // "No paperwork came" with a pallet/label photo and a note. Hidden until FL says it is switched on.
      if(action==='receive'&&ui.receiveMatching)receiveMatching=ui.receiveMatching({fields,orderHost,field,invalidate,deliveryAvailable:on=>delivery?.available(on),supplierPicker:choices.supplier,supplier:()=>choices.supplier?.value,product:()=>choices.product?.value})
      // A carried product/supplier ("Receive again") was set before this block existed: load its orders now.
      receiveMatching?.reload();
    }

    delivery=action==='receive' && ui.deliveryLines?.({fields,picker,invalidate});
    const prepare=ui.el('button',action==='make'?ui.t('Show ingredients and lots','Ver ingredientes y lotes'):ui.t('Prepare draft','Preparar borrador'),form);prepare.type='submit';prepare.className='primary';
    form.addEventListener('input',invalidate);
    form.onsubmit=event=>{event.preventDefault();if(photoPending)return;invalidate();try{
      const body={client_source:'dashboard'};for(const [name,input] of Object.entries(values)){if(input.disabled||['ship_mode','quantity_lb','order_reference'].includes(name))continue;if(input.type==='checkbox'){body[name]=input.checked;}else if(input.value!==''){body[name]=input.type==='number'?Number(input.value):input.value;}}
      if(action==='ship'){
        if(driverPhoto)body.driver_bol_attachment_id=driverPhoto;
        if(!body.paper_type)throw ui.problem(ui.t('Choose the shipping paper.','Elige el documento de envío.'));
        const number=String(body.bol_reference||'').trim();
        if(!body.no_paper_number&&number&&(!/[\p{L}\d]/u.test(number)||/^(?:no\s*b\.?o\.?l\b|n\s*\/?\s*a$|none$|unknown$|sin n[uú]mero$|no number$)/i.test(number)))
          throw ui.problem(ui.t('Type the printed number or tick No number on the paper.','Escribe el número impreso o marca El documento no tiene número.'));
      }
      let path='/'+action+'/prepare';
      if(['receive','found','make'].includes(action))body.product_id=choices.product.id();if(action==='receive'){body.supplier_id=choices.supplier.id();supplierLots?.apply(body);if(values.supplier_lot_code.required&&!String(body.supplier_lot_code||'').trim()&&!body.supplier_lot_entries)throw ui.problem(ui.t('Enter the supplier lot, or select No supplier lot number found.','Escribe el lote del proveedor o selecciona No se encontró número de lote del proveedor.'));receiveMatching?.apply(body,formAttachment);}
      if(action==='adjust'){body.lot_id=choices.lot.id();wrongLot?.apply(body);if(!bothSides&&Number(body.delta_lb)>0&&body.reason_code==='wrong_lot'&&choices.lot.value?.purchased_ingredient)body.paired_lot_id=choices.paired_lot.id();if(Number(body.delta_lb)<0&&body.reason_code===ui.orderDestination)body.sales_order_id=choices.destination_order.id();}if(action==='count'){path='/adjust/prepare';body.lot_id=choices.lot.id();}if(action==='found')path='/inventory/found/prepare';
      let carried=[];if(action==='make'){body.formula_entry=true;body.entry_attempt_id=attemptId;makeKey={product_id:body.product_id,batches:body.batches};body.ingredient_lines=[];
        if(makeCarry&&makeCarry.product_id===body.product_id&&makeCarry.batches===body.batches){body.ingredient_lines=makeCarry.lines;carried=makeCarry.confirmations||[];}
        // The coconut the worker saw or switched to stays when only the pans change (card A03).
        if(makeCarry?.coconut&&makeCarry.product_id===body.product_id)body.coconut_product_id=makeCarry.coconut;body.substitutions=changes.map(c=>{if(!c.reason.value)throw ui.problem(ui.t('Choose a reason for every substitution.','Elige un motivo para cada sustitución.'));if(c.reason.value==='other'&&!c.note.value.trim())throw ui.problem(ui.t('Write a note for a substitution with reason Other.','Escribe una nota para una sustitución con motivo Otro.'));return {ingredient_product_id:c.original.id(),substitute_product_id:c.replacement.id(),lot_id:c.lot.id(),reason_code:c.reason.value,...(c.note.value.trim()?{note:c.note.value.trim()}:{})};});
        if(body.ingredient_lines.length && makeCarry?.stagedSwaps)body.substitutions.push(...makeCarry.stagedSwaps);}
      if(action==='pack'){body.source_product_id=choices.source.id();body.target_product_id=choices.target.id();if(bagsMode){
        if(!allocations.length)throw ui.problem(ui.t('Add the deliveries used.','Agrega las entregas usadas.'));
        if(allocations.some(c=>!c.qty.value.trim()))throw ui.problem(ui.t('Enter a bag count for each delivery.','Escribe la cantidad de bolsas de cada entrega.'));
        body.emptied_bags=allocations.map(c=>({lot_id:c.lot.id(),bags:Number(c.qty.value)}));
      }else if(recentSourceLot){const weight=Number(values.case_weight_lb.value||choices.target.value?.case_size_lb);if(!(weight>0))throw ui.problem(ui.t('Enter lb per case to use the selected batch.','Escribe lb por cajón para usar el lote seleccionado.'));body.lot_allocations=[{lot_id:recentSourceLot.lot_id||recentSourceLot.id,quantity_lb:Number(values.cases.value)*weight}];}else if(allocations.length){const typed=allocations.filter(c=>c.qty.value.trim()!=='');if(!typed.length)body.source_lot_ids=allocations.map(c=>c.lot.id());else if(typed.length===allocations.length)body.lot_allocations=allocations.map(c=>({lot_id:c.lot.id(),quantity_lb:Number(c.qty.value)}));else throw ui.problem(ui.t('Type pounds for every listed lot, or leave them all blank so FL splits the total.','Escribe las libras de cada lote listado, o déjalas todas en blanco para que FL reparta el total.'));}else if(bakingDate&&bakingWaiting&&!fifoChosen)throw ui.problem(ui.t('Still looking for that baking date. Wait a moment and try again, or clear the date.','Todavía se busca esa fecha de horneado. Espera un momento e intenta otra vez, o borra la fecha.'));else if((bakingDate||!batchesLoaded)&&!fifoChosen&&!pouch(choices.target.value))throw ui.problem(ui.t('Enter the baking date on the cases, choose the batch, or tap Use suggested FIFO.','Escribe la fecha de horneado de los cajones, elige el lote o toca Usar FIFO sugerido.'));if(finishBatch&&!finishBatch.box.hidden)body.finishes_batch=finishBatch.input.checked;}
      if(action==='ship'&&noCopy?.checked){const note=noCopyNote.value.trim();if(note.length<5)throw ui.problem(ui.t('Type what happened (at least 5 characters), or attach the signed paper photo.','Escribe qué pasó (al menos 5 caracteres) o adjunta la foto del papel firmado.'));if(formAttachment)throw ui.problem(ui.t('Attach the photo OR choose No signed copy, not both.','Adjunta la foto O elige Sin copia firmada, no ambos.'));body.no_signed_copy_note=note;}
      if(action==='ship'){if(values.ship_mode.value==='order'){
        path='/sales/orders/'+choices.order.id()+'/ship/prepare';
        // Every open line typed or filled to exactly what remains = FL's ship-all path; anything else ships the typed lines.
        const open=orderLines.filter(line=>line.service||line.remaining>0),all=open.length>0&&open.every(line=>line.input.value.trim()!==''&&Math.abs(Number(line.input.value)-line.remaining)<0.000001);body.ship_all=all&&!orderLines.some(line=>line.lots?.manual);
        if(!body.ship_all)body.lines=orderLines.filter(line=>line.input.value.trim()!=='').map(line=>{const row={line_id:line.id,quantity_lb:Number(line.input.value)},selected=line.lots?.read(row.quantity_lb);if(selected)row.lot_allocations=selected;return row;});
      }else{body.customer_id=choices.customer.id();body.product_id=choices.ship_product.id();body.quantity_lb=Number(values.quantity_lb.value);body.order_reference=values.order_reference.value;const selected=standaloneLots?.read(body.quantity_lb);if(selected)body.lot_allocations=selected;}}
      if(delivery?.multiple){
        if(body.order_id && !body.po_number && receiveMatching?.pickedReference)body.po_number=receiveMatching.pickedReference;
        controller=delivery.review({first:body,form,draft,photo:formAttachment,clearFirst:()=>{values.lot_code.value='';},selector:select,again:render});
        return;
      }
      const draftRevision=revision;form.hidden=true;controller=ui.ticketCard(draft,path,body,{onFailure:error=>adjustRefused(error),allowPhoto:!['make','pack'].includes(action),initialConfirmations:carried,onCancel:['make','pack'].includes(action)?()=>{invalidate();form.hidden=false;form.scrollIntoView({block:'start'});}:render,initialAttachment:formAttachment,initialPhoto:formPhotoFile,onAttachment:(attachment,file)=>{if(revision!==draftRevision||!form.isConnected)return;formAttachment=attachment;formPhotoFile=file;if(formPhotoType&&['bol','lot_tag'].includes(attachment.kind))formPhotoType.value=attachment.kind;if(formPhotoStatus)ui.setText(formPhotoStatus,ui.t('Photo attached','Foto adjunta'));},onEdit:()=>{invalidate();form.hidden=false;form.scrollIntoView({block:'start'});},onNewLot:()=>{if(values.lot_code)values.lot_code.value='';},photoKind:formAttachment?.kind||(action==='ship'?'bol':action==='receive'?formPhotoType.value:'correction_photo'),onBusy:busy=>{form.querySelectorAll('input,select,textarea,button').forEach(c=>c.disabled=busy);select.disabled=busy;document.getElementById('language').disabled=busy;document.getElementById('sign-out').disabled=busy;if(!busy){shipmentLotSelectors.forEach(selector=>selector.syncEnabled());syncOwnerControl();syncReceiveLotControl();}},onRecorded:()=>{globalThis.FLLayout?.work?.saved(form);form.querySelectorAll('input,select,textarea,button').forEach(c=>c.disabled=true);select.disabled=false;const another=ui.el('button',ui.t('Record another entry','Registrar otra entrada'),draft);another.type='button';another.onclick=render;}});draft.scrollIntoView({block:'start'});
    }catch(error){ui.failure(error);}};
  }
  function syncTodayLink(){const link=document.getElementById('today-entries-link');if(link)link.href='receipt.html?view=today&lang='+ui.lang;}syncTodayLink();
  // Relabel in place: a language switch never clears the half-filled form or an open draft.
  window.addEventListener('ledger-auth',personChanged);window.addEventListener('ledger-language',()=>{ui.relabel();syncTodayLink();});window.addEventListener('ledger-signout',()=>{grantsVersion++;grants=null;render();});ui.ready.then(async on=>{if(on){await loadStockRules();render();await personChanged();}}).catch(()=>{});
})();
