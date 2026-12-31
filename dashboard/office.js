/* Office choices -> A7 prepare -> shared reviewed ticket -> Record. */
(() => {
  'use strict';
  const ui=FLLedger,logic=FLOffice;ui.bind();
  const content=document.getElementById('content'),draft=document.getElementById('resolution');
  const initial=new URLSearchParams(location.search);
  const work=globalThis.FLLayout?.work;
  function todayLink(){const link=document.getElementById('today-entries-link');if(link)link.href='receipt.html?view=today&lang='+encodeURIComponent(ui.lang||'en');}
  todayLink();
  let action=initial.get('action')||'create_order',grants={},controller,revision=0,authRevision=0,readyIntent=null,selectedCustomer=null;
  if(action==='mark_order_ready'){
    try{const saved=JSON.parse(sessionStorage.getItem('fl-order-ready-draft')||'null');if(saved&&String(saved.order_id)===initial.get('order')&&typeof saved.ready==='boolean')readyIntent=saved;}catch(_){}
    sessionStorage.removeItem('fl-order-ready-draft');
    // A note handed over from the dashboard is unsaved work: tell the page (and the update notice).
    if(readyIntent)document.dispatchEvent(new Event('change'));
  }
  const reasonText={
    shipped_recorded:['Shipped, recorded','Enviado, registrado'],shipped_not_recorded:['Shipped, not recorded (legacy)','Enviado, no registrado (histórico)'],short_closed:['Short closed','Cierre parcial'],
    customer_cancelled:['Customer cancelled','Cancelado por cliente'],cns_declined:['CNS declined','CNS rechazó'],duplicate:['Duplicate','Duplicado'],superseded:['Replaced by another order','Reemplazado por otro pedido'],other:['Other','Otro'],
    new:['New','Nuevo'],confirmed:['Confirmed','Confirmado'],in_production:['In production','En producción'],ready:['Ready to ship','Listo para enviar'],cancelled:['Cancelled','Cancelado'],invoiced:['Invoiced','Facturado'],closed:['Closed','Cerrado']
  };
  function invalidate(){revision++;controller?.invalidate();controller=null;draft.replaceChildren();document.getElementById('notice').hidden=true;}
  function picker(host,name,en,es,kind,changed=()=>{},missing=null){
    const box=ui.el('fieldset',undefined,host);box.dataset.picker=name;ui.el('legend',ui.t(en,es),box);
    const label=ui.el('label',ui.t('Search name or code','Buscar nombre o código'),box),input=ui.el('input',undefined,label);input.autocomplete='off';
    const button=ui.el('button',ui.t('Search','Buscar'),box);button.type='button';
    const list=ui.el('div',undefined,box);list.className='picker-options';const status=ui.el('p','',box);status.setAttribute('role','status');
    let value=null,generation=0,timer=null;
    // A missing choice is marked on the picker itself, not only in the top banner.
    function flag(message){box.classList?.add('picker-missing');input.setAttribute?.('aria-invalid','true');status.className='bad';ui.setText(status,message);box.scrollIntoView?.({block:'center'});input.focus?.();}
    function unflag(){box.classList?.remove('picker-missing');input.removeAttribute?.('aria-invalid');status.className='';}
    const clear=()=>{clearTimeout(timer);generation++;value=null;button.disabled=false;list.replaceChildren();unflag();status.textContent='';invalidate();changed(null);};
    // Typeahead from the first character (DCC-006). Earlier suggestions stay visible but disabled until the
    // new ones arrive (no flicker, no stale click, including 'Add as new'); out-of-date replies are ignored.
    input.oninput=()=>{clearTimeout(timer);generation++;value=null;button.disabled=false;unflag();status.textContent='';invalidate();changed(null);
      if(!input.value.trim()){list.replaceChildren();return;}for(const option of list.children)option.disabled=true;list.setAttribute('aria-busy','true');timer=setTimeout(()=>find(),150);};
    function select(candidate,requestOptions={}){clearTimeout(timer);generation++;button.disabled=false;value=candidate;input.value=candidate.label||candidate.name;list.replaceChildren();unflag();ui.setText(status,ui.t('Selected: '+input.value,'Seleccionado: '+input.value));invalidate();changed(candidate,requestOptions);}
    async function find(offset=0){clearTimeout(timer);if(!input.value.trim()||!box.isConnected||input.disabled)return;const version=++generation;button.disabled=true;try{
      const result=await ui.request('/resolve',{kind,query:input.value.trim(),context:{action:'order',group:'office'},limit:8,offset});
      if(version!==generation||!box.isConnected)return;list.replaceChildren();list.setAttribute('aria-busy','false');
      // Show every suggestion; a single confident match is still a choice the person taps.
      const candidates=result.candidates?.length?result.candidates:result.match?[result.match]:[],rows=kind==='product'?logic.productChoices(candidates):candidates.filter(Boolean);
      // The exact order code typed (Search, Enter or typeahead) is the choice; a PO or part of a code never is.
      const exact=kind==='order'&&offset===0?logic.exactOrder(rows,input.value):null;if(exact){select(exact);return;}
      ui.setText(status,rows.length?ui.t('Choose the exact record.','Elige el registro exacto.'):ui.t('No matches. Try the full name or code.','Sin resultados. Prueba el nombre completo o código.'));
      for(const item of rows){
        const extra=kind==='product'&&item.kosher_tier==='extra_kosher',text=item.label||item.name;
        const b=ui.el('button',extra?text.replace(/\s*[—-]\s*EXTRA-KOSHER\s*(?:\(SS\))?/gi,'').trim():text,list);b.type='button';
        if(extra){b.className='extra-kosher-choice';const tag=ui.el('span',' EXTRA-KOSHER',b);tag.className='product-tier';}
        b.onclick=()=>{globalThis.FLLayout?.work?.pick(input);select(item);};
      }
      if(rows.length===8){const more=ui.el('button',ui.t('More matches','Más resultados'),list);more.type='button';more.onclick=()=>find(offset+8);}
      if(offset===0&&missing)missing({query:input.value.trim(),host:list});
    }catch(error){if(version===generation)ui.failure(error);}finally{if(version===generation)button.disabled=false;}}
    button.onclick=()=>find();
    const options=()=>[...list.children].filter(option=>option.type==='button'&&!option.disabled);
    input.onkeydown=e=>{if(e.key==='Enter'){e.preventDefault();find();}else if(e.key==='ArrowDown'&&options().length){e.preventDefault();options()[0].focus();}};
    list.onkeydown=e=>{const items=options(),at=items.indexOf(document.activeElement);
      if(e.key==='ArrowDown'&&at>=0&&at<items.length-1){e.preventDefault();items[at+1].focus();}
      else if(e.key==='ArrowUp'&&at>=0){e.preventDefault();(at>0?items[at-1]:input).focus();}
      else if(e.key==='Escape'){e.preventDefault();input.focus();}};
    return {input,select,clear,flag,setDisabled(flag){input.disabled=flag;button.disabled=flag;for(const option of list.querySelectorAll?.('button')||list.children)option.disabled=flag;},get value(){return value;},id(){if(!value)throw ui.problem(ui.t('Choose '+en,'Elige '+es));return value.id;}};
  }
  const missingText={order:['Choose the sales order: tap a search result, or type its full code (for example SO-261116-004).','Elige el pedido: toca un resultado o escribe su código completo (por ejemplo SO-261116-004).'],
    original:['Choose the original order: tap a search result, or type its full code.','Elige el pedido original: toca un resultado o escribe su código completo.'],
    related:['Choose the related order: tap a search result, or type its full code.','Elige el pedido relacionado: toca un resultado o escribe su código completo.'],
    customer:['Choose the customer: tap a search result.','Elige el cliente: toca un resultado.'],supplier:['Choose the supplier: tap a search result.','Elige el proveedor: toca un resultado.'],product:['Choose the product: tap a search result.','Elige el producto: toca un resultado.']};
  function missingChoice(choice,name){const message=ui.t(...missingText[name]);choice.flag(message);throw ui.problem(message);}
  const markScreens=[['mark_product','Products · Needs Yoshon','Productos · Requiere Yoshon'],
    ['mark_customer','Customers · Needs Yoshon','Clientes · Requiere Yoshon']];
  function markScreen(kind){
    const pane=ui.el('section',undefined,content);
    const product=kind==='product';
    ui.el('h2',ui.t(product?'Product':'Customer',product?'Producto':'Cliente'),pane);
    const choice=picker(pane,kind,product?'Product':'Customer',product?'Producto':'Cliente',kind,load);
    const details=ui.el('div',undefined,pane);details.setAttribute('aria-live','polite');
    let sequence=0;
    async function load(item){
      const version=++sequence;
      details.replaceChildren();
      if(!item)return;
      const path='/kosher/yoshon-marks/'+kind+'/'+item.id;
      function show(data,saved){
        if(version!==sequence||!pane.isConnected)return;
        // Finding an item is not a mark change. Only a confirmed save or
        // loading the next item establishes a clean checkbox.
        work?.saved(pane);
        details.replaceChildren();
        ui.el('h3',data.name,details);
        const label=ui.el('label',ui.t('Needs Yoshon in season','Requiere Yoshon en temporada'),details);
        const box=ui.el('input',undefined,label);box.type='checkbox';box.checked=data.needs_yoshon;
        work?.watch(box,()=>box.checked);
        if(data.protected_by_rule)ui.el('p',ui.t('The brand or kosher tier requires Yoshon even if you clear this mark.',
          'La marca comercial o el nivel kosher requiere Yoshon aunque quites esta selección.'),details);
        const save=ui.el('button',ui.t('Save mark','Guardar marca'),details);
        save.type='button';save.disabled=true;
        const status=ui.el('p',saved?ui.t('Mark saved','Marca guardada'):'',details);
        box.onchange=()=>{save.disabled=box.checked===data.needs_yoshon;status.textContent='';};
        save.onclick=async()=>{
          if(save.disabled||version!==sequence||!pane.isConnected)return;
          choice.setDisabled(true);save.disabled=box.disabled=true;
          try{
            const result=await ui.request(path,{previous:data.needs_yoshon,needs_yoshon:box.checked});
            if(work && (String(result?.id)!==String(item.id)||result?.needs_yoshon!==box.checked))
              throw ui.problem(ui.t('Mark not confirmed. Select the record again.','Marca sin confirmar. Selecciona el registro de nuevo.'));
            show(result,true);
          }catch(error){
            if(version===sequence&&pane.isConnected){
              // The error screen replaces the checkbox, so keep its warning on the pane.
              work?.mark(pane);
              details.replaceChildren();ui.failure(error);
            }
          }
          finally{choice.setDisabled(false);}
        };
      }
      try{show(await ui.request(path),false);}
      catch(error){if(version===sequence&&pane.isConnected)ui.failure(error);}
    }
  }
  function render({background=false,selected=null}={}){
    invalidate();content.replaceChildren();
    if(!FLDashboard.writesEnabled)return;
    const available=logic.permitted(grants,true);
    if(grants.editMarks)available.push(...markScreens);
    if(!available.length){ui.el('p',ui.t('Sign in with permission for this action.','Inicia sesión con permiso para esta acción.'),content);return;}
    if(!available.some(([key])=>key===action))action=available[0][0];
    const starts=ui.el('nav',undefined,content);starts.className='office-start toolbar';starts.setAttribute('aria-label',ui.t('Start here','Empieza aquí'));
    for(const [key,en,es] of [['create_order','New order','Pedido nuevo'],['create_customer','New customer','Cliente nuevo'],['create_expected_receipt','Purchase order','Pedido de compra'],...markScreens]){
      if(!available.some(([value])=>value===key))continue;
      const start=ui.el('button',ui.t(en,es),starts);start.type='button';start.dataset.officeStart=key;if(action===key){start.className='primary';start.setAttribute('aria-current','true');}start.onclick=()=>{action=key;render();};
    }
    const label=ui.el('label',ui.t('Office action','Acción de oficina'),content),selector=ui.el('select',undefined,label);selector.id='office-action';
    for(const [key,en,es] of available){ui.el('option',ui.t(en,es),selector).value=key;}
    selector.value=action;selector.onchange=()=>{if(globalThis.FLLayout?.work?.mayLeave()===false){selector.value=action;return;}action=selector.value;render();};
    if(action==='approve_so' && initial.has('review')){
      // The dashboard has already reviewed the lines. Prepare the normal
      // Office ticket once, after permissions load, without reloading the PO.
      const review=initial.get('review'),documentId=initial.get('document');
      initial.delete('review');initial.delete('document');
      let saved;
      try{
        saved=JSON.parse(sessionStorage.getItem('fl-reviewed-po')||'null');
        if(saved?.review===review)sessionStorage.removeItem('fl-reviewed-po');
      }catch(_){}
      if(!saved || saved.review!==review || String(saved.payload?.document_id)!==documentId){
        ui.notice(ui.t('This review is no longer available. Reopen the PO from Sales Orders.','Esta revisión ya no está disponible. Vuelve a abrir la orden en Pedidos de venta.'));
        return;
      }
      document.dispatchEvent(new Event('change'));
      // The one-time handoff is now the only copy of the person's corrections.
      // This selector belongs to this review only. Cancel or changing actions
      // removes it, even though the shared ticket host stays on the page.
      // ES/EN relabels this review in place. Only leaving it discards corrections.
      work?.mark(selector);
      const request=logic.build(action,saved.payload);
      const edit=()=>{
        try{
          sessionStorage.setItem('fl-edit-po',JSON.stringify({review,intake:saved.intake}));
          const target=FLReceipts.page('index.html',{section:'orders',editPO:review});
          location.assign(globalThis.FLLayout?.url(target) || target);
        }catch(_){ui.notice(ui.t('Allow storage in this tab to edit the PO.','Permite el almacenamiento en esta pestaña para editar la orden.'));}
      };
      controller=ui.ticketCard(draft,request.path,request.body,{
        receiptPrefix:request.prefix,allowPhoto:false,onEdit:edit,onCancel:()=>render(),
        onRecorded:()=>work?.saved(selector),
        onBusy:flag=>{for(const start of starts.children)start.disabled=flag;selector.disabled=flag;document.getElementById('language').disabled=flag;document.getElementById('sign-out').disabled=flag;}
      });
      return;
    }
    if(action==='mark_product'||action==='mark_customer'){markScreen(action.slice(5));return;}
    if(action==='cancel_duplicate'){duplicatePanel(content,{background},flag=>{for(const start of starts.children)start.disabled=flag;selector.disabled=flag;document.getElementById('language').disabled=flag;document.getElementById('sign-out').disabled=flag;});return;}
    const form=ui.el('form',undefined,content);form.id='office-form';form.className='panel';
    const fields=ui.el('div',undefined,form);fields.className='fields';let controls={},choices={},rows=[],orderGeneration=0,documentLoaded=null,expectedLoaded=null,readyLoaded=null,headerLoaded=null,paperwork=null,customerHost,customerController=null,customerGeneration=0,customerOpen=false,customerClose=null;
    const initialRead={background};
    function field(name,en,es,type='text',required=false,parent=fields,registry=controls){
      const label=ui.el('label',ui.t(en,es),parent),el=ui.el(type==='textarea'?'textarea':'input',undefined,label);el.name=name;if(type!=='textarea')el.type=type;el.required=required;if(type==='number')el.step='any';if(type==='checkbox')label.className='check';registry[name]=el;return el;
    }
    function select(name,en,es,items,parent=fields){
      const label=ui.el('label',ui.t(en,es),parent),el=ui.el('select',undefined,label);el.name=name;controls[name]=el;
      ui.el('option',ui.t('Choose','Elige'),el).value='';
      for(const [value,en,es] of items)ui.el('option',ui.t(en,es),el).value=value;
      return el;
    }
    function values(registry=controls){return Object.fromEntries(Object.entries(registry).map(([k,c])=>[k,c.type==='checkbox'?c.checked:c.type==='number'&&c.value!==''?Number(c.value):c.value]));}
    function noPO(){const check=field('no_po','No PO','Sin PO','checkbox');check.onchange=()=>{controls.customer_po.disabled=check.checked;if(check.checked)controls.customer_po.value='';invalidate();};}
    function notes(){field('notes','Notes — English','Notas — inglés','textarea');field('notes_es','Notes — Spanish','Notas — español','textarea');}
    function customerFields(parent=fields,registry=controls,name=''){
      field('name','Customer name','Nombre del cliente','text',true,parent,registry).value=name;
      field('contact_name','Contact name (optional)','Contacto (opcional)','text',false,parent,registry);
      field('email','Email (optional)','Correo (opcional)','email',false,parent,registry);
      field('phone','Phone (optional)','Teléfono (opcional)','tel',false,parent,registry);
      field('address','Address (optional)','Dirección (opcional)','textarea',false,parent,registry);
      field('notes','Customer notes — English (optional)','Notas del cliente — inglés (opcional)','textarea',false,parent,registry);
      field('notes_es','Customer notes — Spanish (optional)','Notas del cliente — español (opcional)','textarea',false,parent,registry);
    }
    function expectedQuantity(){
      const unit=select('expected_unit','Enter expected quantity in','Ingresa la cantidad esperada en',[['lb','Pounds (lb)','Libras (lb)'],['cases','Cases','Cajones']]);unit.value='lb';
      const poundsHost=ui.el('div',undefined,fields),pounds=field('expected_qty','Expected lb','lb esperadas','number',true,poundsHost);pounds.min='0.000001';
      const casesHost=ui.el('div',undefined,fields);casesHost.hidden=true;
      const cases=field('expected_cases','Cases','Cajones','number',false,casesHost),size=field('expected_case_size','Case size (lb each)','Tamaño de cajón (lb cada uno)','number',false,casesHost);cases.min=size.min='0.000001';
      const total=ui.el('p','',casesHost);total.setAttribute('role','status');total.className='neutral';
      function calculate(){total.replaceChildren();try{pounds.value=logic.expectedPounds(Number(cases.value),Number(size.value));ui.el('span',ui.t('Expected total: '+pounds.value+' lb','Total esperado: '+pounds.value+' lb'),total);}catch(_){pounds.value='';ui.el('span',ui.t('Enter cases and lb per case to calculate the total.','Ingresa cajones y lb por cajón para calcular el total.'),total);}}
      cases.oninput=size.oninput=calculate;
      unit.onchange=()=>{const byCases=unit.value==='cases';casesHost.hidden=!byCases;poundsHost.hidden=byCases;pounds.disabled=byCases;pounds.required=!byCases;cases.required=size.required=byCases;if(byCases)calculate();invalidate();};
    }
    function addLine(seed={}){
      invalidate();const row=ui.el('fieldset',undefined,lineHost);ui.el('legend',ui.t('Order / document line','Línea de pedido / documento'),row);const inputs={};
      const product=picker(row,'product','Product (including Pallet Charge)','Producto (incluye cargo por palé)','product');
      const doc=action.startsWith('approve_');
      if(doc){
        field('description','Description from document','Descripción del documento','text',true,row,inputs).value=seed.customer_description||seed.vendor_description||seed.description||'';
        field('quantity_lb',action==='approve_er'?'Expected lb':'Reviewed order lb',action==='approve_er'?'lb esperadas':'lb revisadas','number',true,row,inputs).value=seed.quantity_lb||seed.expected_qty_lb||'';
        field('save_alias','Remember this product match','Recordar este producto','checkbox',false,row,inputs).checked=true;
        ui.el('p',ui.t('Check the extracted quantity against the source document; enter the reviewed pounds.','Verifica la cantidad extraída contra el documento; ingresa las libras revisadas.'),row);
        if(seed.quantity!==undefined)ui.el('p',ui.t('Extracted: '+seed.quantity+' '+ui.codeText(seed.unit||'','en'),'Extraído: '+seed.quantity+' '+ui.codeText(seed.unit||'','es')),row);
      }else{
        field('quantity','Quantity','Cantidad','number',true,row,inputs).min='0.000001';
        const unitLabel=ui.el('label',ui.t('Unit','Unidad'),row),unit=ui.el('select',undefined,unitLabel);unit.name='unit';inputs.unit=unit;
        for(const [value,en,es] of [['cases','Cases','Cajones'],['lb','lb','lb'],['bags','Bags','Bolsas'],['boxes','Boxes','Cajas'],['each','Each (services / pallets)','Unidad (servicios / palés)'],['pouches','Pouches → cases','Bolsitas → cajones']])ui.el('option',ui.t(en,es),unit).value=value;
        ui.el('p',ui.t('Choose Pallet Charge from the catalog with unit Each. FL keeps service lines out of stock pounds.','Elige el cargo por palé del catálogo con unidad Unidad. FL excluye los servicios del peso de inventario.'),row);
      }
      if(action!=='approve_er')field('unit_price','Price per unit (optional)','Precio por unidad (opcional)','number',false,row,inputs);
      const conversion=ui.el('p','',row);conversion.className='neutral';conversion.hidden=true;
      const item={row,inputs,product,conversion};rows.push(item);
      const remove=ui.el('button',ui.t('Remove line','Quitar línea'),row);remove.type='button';remove.onclick=()=>{rows=rows.filter(r=>r!==item);row.remove();invalidate();};
    }
    let lineHost,orderLines=[],askWhyDropped=null,readyState=null;
    const orderAction=['add_order_lines','update_order_line','cancel_order_line','correct_shipped_quantity','update_order_header','update_order_status','mark_order_ready','close_order','cancel_order','reopen_order'].includes(action);
    if(orderAction){
      choices.order=picker(fields,'order','Sales order','Pedido de venta','order',async (selected,requestOptions={})=>{
        const generation=++orderGeneration;readyLoaded=null;headerLoaded=null;
        // A new customer chosen for one order never carries over to the next order picked.
        if(action==='update_order_header'&&choices.customer){choices.customer.input.value='';choices.customer.clear();}
        if(!selected)return;
        try{const [order,options]=await Promise.all([ui.request('/sales/orders/'+selected.id,undefined,requestOptions),ui.request('/sales/orders/'+selected.id+'/office-options',undefined,requestOptions)]);
          if(generation!==orderGeneration||!form.isConnected)return;
          if(action==='mark_order_ready'){
            // Card B11: the box's visibility and its value come from one answer, the latest one. The order answer
            // carries the mark, its note and where it came from; only an older server needs the list for the note,
            // and then that list row is the one answer.
            let mark=String(readyIntent?.order_id)===String(selected.id)?readyIntent:null,latest=order;
            if(!mark&&Object.prototype.hasOwnProperty.call(order,'ready_note'))mark={ready:Boolean(order.ready),note:order.ready_note};
            if(!mark){
              const params=new URLSearchParams({state:order.state,limit:'200'});if(order.customer)params.set('customer',order.customer);
              const result=await ui.request('/sales/orders?'+params,undefined,requestOptions);if(generation!==orderGeneration||!form.isConnected)return;
              mark=(result.orders||[]).find(row=>String(row.order_id)===String(selected.id));
              if(!mark||!Object.prototype.hasOwnProperty.call(mark,'note'))throw ui.problem(ui.t('The ready-to-ship note could not be loaded. Choose the order again.','No se pudo cargar la nota de listo para enviar. Elige el pedido otra vez.'));
              latest={...mark,ready_from_pallets:Boolean(result.ready_from_pallets)};
            }
            controls.note.value=mark.note||'';readyLoaded=selected.id;readyIntent=null;
            // Card B11: Ready comes from the pallets. No box to tick; the state in words and a Pallets link.
            // The box stays only for an old tick made by hand, to take it off. The note saves either way.
            const view=logic.readyView(latest);readyState.replaceChildren();readyState.hidden=!view.words;
            if(view.words)ui.el('span',ui.t(view.words[0],view.words[1]),readyState);
            if(view.link){const link=ui.el('a',ui.t('Pallets','Tarimas'),readyState);link.href=view.link;link.className='nav-button';link.dataset.readyPallets='';}
            if(controls.ready.parentElement)controls.ready.parentElement.hidden=!view.showBox;
            controls.ready.checked=view.showBox?Boolean(mark.ready):view.ready;   // a hidden box is sent as Ready is: only the note changes
          }
          if(controls.line_id){orderLines=order.lines||[];controls.line_id.replaceChildren();ui.el('option',ui.t('Choose line','Elige línea'),controls.line_id).value='';if(action==='correct_shipped_quantity')shippedLineChoices(order.lines);else for(const line of order.lines||[])ui.el('option','#'+line.line_id+' · '+line.product+' · '+line.quantity_lb+' lb · '+line.line_status,controls.line_id).value=line.line_id;askWhyDropped?.();}
          if(controls.status&&action==='update_order_status'){controls.status.replaceChildren();for(const status of options.statuses||[])ui.el('option',ui.t(...(reasonText[status]||[status,status])),controls.status).value=status;}
          if(action==='close_order'){controls.reason.replaceChildren();for(const reason of options.close_reasons||[])ui.el('option',ui.t(...reasonText[reason]),controls.reason).value=reason;if(!options.close_reasons?.length)ui.notice(ui.t('No closing reason is available. Reload the order and check its status and your permissions.','No hay un motivo de cierre disponible. Vuelve a cargar el pedido y revisa su estado y tus permisos.'),'neutral');}
          if(action==='update_order_header'){for(const name of ['customer_po','requested_ship_date','notes','notes_es'])controls[name].value=order[name]||'';controls.no_po.checked=!order.customer_po;controls.customer_po.disabled=!order.customer_po;
            // What the form was loaded with: only fields that differ from it are sent.
            // Read back from the controls themselves, so the comparison sees what the browser shows (line endings, date format).
            headerLoaded={order_id:selected.id,no_po:controls.no_po.checked};for(const name of ['customer_po','requested_ship_date','notes','notes_es'])headerLoaded[name]=controls[name].value;}
        }catch(error){ui.failure(error);}
      });
    }
    if(action==='create_customer')customerFields();
    if(['create_order','approve_so','update_order_header'].includes(action)){
      choices.customer=picker(fields,'customer',action==='update_order_header'?'New customer (optional)':'Customer',action==='update_order_header'?'Cliente nuevo (opcional)':'Cliente','customer',()=>{if(customerOpen)customerClose?.();},action==='create_order'&&grants.create_customer===true?offerCustomer:null);
      if(selectedCustomer){choices.customer.select(selectedCustomer);selectedCustomer=null;}
      if(action==='create_order'&&grants.create_customer===true){customerHost=ui.el('section',undefined,fields);customerHost.className='wide';}
      field('customer_po','Customer PO','PO del cliente','text',action==='approve_so');if(action!=='approve_so')noPO();
      field('requested_ship_date','Ship by','Enviar antes de','date');if(action!=='update_order_header')field('order_date','Order date','Fecha del pedido','date');notes();
    }
    if(['update_order_line','cancel_order_line'].includes(action)){
      select('line_id','Order line','Línea del pedido',[]).required=true;
      if(action==='update_order_line'){field('quantity_lb','New total ordered lb (optional)','Nuevas lb totales (opcional)','number');field('unit_price','New price per unit (optional)','Nuevo precio por unidad (opcional)','number');
        const why=field('reason','This is what already shipped, so the rest is dropped. Why? (required)','Esto es lo que ya se envió, así que el resto se elimina. ¿Por qué? (requerido)','textarea');why.maxLength=500;
        askWhyDropped=refused=>{const line=orderLines.find(l=>String(l.line_id)===controls.line_id.value),needed=refused===true||logic.dropsRest(line,controls.quantity_lb.value);why.parentElement.hidden=!needed;why.required=needed;why.disabled=!needed;};
        askWhyDropped();controls.line_id.addEventListener('change',()=>askWhyDropped());controls.quantity_lb.addEventListener('input',()=>askWhyDropped());}
      if(action==='cancel_order_line')field('reason','Why is this line cancelled? (required)','¿Por qué se cancela esta línea? (requerido)','textarea',true);
    }
    // Correct a quantity after shipping (Michael, 2026-12-09): the ordered pounds only, with the paperwork photo and a reason.
    function shippedLineChoices(lines){const open=logic.shippedLines(lines),lb=value=>Number(value||0).toLocaleString('en-US',{maximumFractionDigits:2});
      for(const line of open)ui.el('option',ui.t('#'+line.line_id+' · '+line.product+' · ordered '+lb(line.quantity_lb)+' lb · shipped '+lb(logic.shippedPounds(line))+' lb','#'+line.line_id+' · '+line.product+' · pedidas '+lb(line.quantity_lb)+' lb · enviadas '+lb(logic.shippedPounds(line))+' lb'),controls.line_id).value=line.line_id;
      if(!open.length)ui.notice(ui.t('Nothing on this order has shipped, so there is nothing to correct here. Use "Update order line" instead.','Nada de este pedido se ha enviado, así que aquí no hay nada que corregir. Usa "Modificar línea".'),'neutral');}
    if(action==='correct_shipped_quantity'){
      const about=ui.el('p',ui.t('Changes only how much was ordered. The shipment, the stock and the price stay as they are. Michael gets an email.','Cambia solo cuánto se pidió. El envío, el inventario y el precio quedan igual. Michael recibe un correo.'),fields);about.className='wide neutral';
      select('line_id','Shipped line','Línea enviada',[]).required=true;
      const pounds=field('quantity_lb','Right total ordered (lb)','Total correcto pedido (lb)','number',true);pounds.min='0.0001';
      const why=field('reason','Why does it change? (required)','¿Por qué cambia? (requerido)','textarea',true);why.minLength=5;why.maxLength=500;
      const photo=field('paperwork_photo','Photo of the paperwork (required)','Foto del papel (requerida)','file',true);photo.accept='image/jpeg,image/png,image/webp';
    }
    if(action==='mark_order_ready'){readyState=ui.el('p',undefined,fields);readyState.className='notice-meta';readyState.dataset.readyState='';readyState.hidden=true;field('ready','Ready to ship','Listo para enviar','checkbox');field('note','Ready to ship note','Nota de listo para enviar','textarea');}
    if(action==='update_order_status')select('status','New status — FL choices','Estado nuevo — opciones FL',[]).required=true;
    if(['close_order','cancel_order'].includes(action)){
      const reasons=action==='close_order'?[]:['customer_cancelled','cns_declined','duplicate','superseded','other'];
      select('reason','Reason','Motivo',reasons.map(x=>[x,...reasonText[x]])).required=true;
      // Close and cancel: only the reason is required. The reason note (every close reason, Michael 2026-11-16;
      // every cancel reason, Michael 2026-11-17) and the related order (duplicate / replaced) are optional.
      field('note','Reason note (optional)','Nota del motivo (opcional)','textarea');
      if(action==='cancel_order')choices.related=picker(fields,'related','Related order (optional; duplicate / replaced only)','Pedido relacionado (opcional; duplicado / reemplazado)','order');
    }
    if(action==='reopen_order')field('note','Reason note','Nota del motivo','textarea',true);
    if(['create_expected_receipt','approve_er'].includes(action)){
      choices.supplier=picker(fields,'supplier','Supplier','Proveedor','supplier');
      field('reference_number','PO / delivery reference','PO / referencia de entrega');field('expected_date','Expected date','Fecha esperada','date');
      // Migration 111: an oats order is marked Regular or Yoshon; a different choice at the dock tells Luz and Michael.
      select('oats_kind','Oats order: Regular or Yoshon (leave as Choose if not oats)','Pedido de avena: Regular o Yoshon (deja Elige si no es avena)',[['regular','Regular oats','Avena regular'],['yoshon','Yoshon oats','Avena Yoshon']]);
    }
    if(action==='create_expected_receipt'){choices.product=picker(fields,'product','Product','Producto','product');expectedQuantity();field('notes','Notes','Notas','textarea');}
    if(['update_expected_receipt','cancel_expected_receipt'].includes(action)){
      const input=field('expected_receipt_id','Purchase order #','Pedido de compra #','number',true);input.step='1';
      const button=ui.el('button',ui.t('Load purchase order','Cargar pedido de compra'),fields);button.type='button';const view=ui.el('div',undefined,fields);view.className='wide';
      input.oninput=()=>{expectedLoaded=null;view.replaceChildren();};
      button.onclick=async({background=false}={})=>{expectedLoaded=null;const id=input.value;try{const result=await ui.request('/expected-receipts/'+encodeURIComponent(id),undefined,{background});if(input.value!==id||!form.isConnected)return;const record=result.expected_receipt||result;
        if(!record.purchase_count)throw ui.problem(ui.t('Purchase orders are updating. Refresh in a minute.','Se están actualizando los pedidos de compra. Vuelve a cargar en un minuto.'));
        if(action==='update_expected_receipt' && record.purchase_id){
          for(const key of ['expected_qty','expected_date','reference_number','notes','oats_kind'])controls[key].disabled=true;
          controls.status.value='closed';
        }else if(action==='update_expected_receipt'){
          for(const key of ['expected_qty','expected_date','reference_number','notes','oats_kind'])controls[key].disabled=false;
          controls.status.value='';
        }
        expectedLoaded=Number(id);view.innerHTML=ui.draftHtml(record);for(const key of ['expected_qty','expected_date','reference_number','notes','oats_kind'])if(controls[key])controls[key].value=record[key]??'';}catch(error){ui.failure(error);}};
      if(action==='update_expected_receipt'){field('expected_qty','Expected lb','lb esperadas','number',true);field('expected_date','Expected date (blank clears)','Fecha esperada (vacío borra)','date');field('reference_number','Reference (blank clears)','Referencia (vacío borra)');field('notes','Notes (blank clears)','Notas (vacío borra)','textarea');select('status','Purchase order status','Estado del pedido de compra',[['','Keep open','Mantener abierto'],['closed','Close','Cerrar']]);select('oats_kind','Oats order: Regular or Yoshon (Choose keeps it)','Pedido de avena: Regular o Yoshon (Elige lo mantiene)',[['regular','Regular oats','Avena regular'],['yoshon','Yoshon oats','Avena Yoshon']]);}
      if(initial.get('expected')){input.value=initial.get('expected');initial.delete('expected');button.onclick(initialRead);}
    }
    if(['create_order','add_order_lines','approve_so','approve_er'].includes(action)){
      lineHost=ui.el('section',undefined,fields);lineHost.className='wide';lineHost.dataset.lines='';
      if(action.startsWith('approve_')){
        const input=field('document_id','Extracted document #','Documento extraído #','number',true);input.step='1';
        const load=ui.el('button',ui.t('Load extracted document','Cargar documento extraído'),fields);load.type='button';const status=ui.el('p','',fields);
        input.oninput=()=>{documentLoaded=null;status.textContent='';};
        load.onclick=async({background=false}={})=>{documentLoaded=null;const id=input.value;try{const data=await ui.request('/purchase-documents/'+encodeURIComponent(id),undefined,{background});if(input.value!==id||!form.isConnected)return;
          if(data.status!=='extracted'||data.document_kind!==(action==='approve_so'?'sales':'purchase'))throw ui.problem(ui.t('Choose an extracted document of this type.','Elige un documento extraído de este tipo.'));
          const ex=data.extraction||{};documentLoaded=Number(id);status.textContent=data.original_filename||'#'+id;
          if(controls.customer_po)controls.customer_po.value=ex.po_number||'';if(controls.reference_number)controls.reference_number.value=ex.reference_number||ex.po_number||'';
          if(choices.customer)choices.customer.input.value=ex.customer_name||'';if(choices.supplier)choices.supplier.input.value=ex.supplier_name||'';
          rows=[];lineHost.replaceChildren();for(const row of ex.lines||[])addLine(row);if(!rows.length)addLine();
        }catch(error){ui.failure(error);}};
        if(initial.get('document')){input.value=initial.get('document');initial.delete('document');load.onclick(initialRead);}
      }else addLine();
      const add=ui.el('button',ui.t('Add line','Agregar línea'),fields);add.type='button';add.onclick=()=>addLine();
    }
    function offerCustomer({query,host}){
      if(!query)return;
      const separator=ui.el('hr',undefined,host);separator.className='new-customer-divider';
      ui.el('p',ui.t('Customer not listed? Create a separate customer record.','¿El cliente no está en la lista? Crea un registro de cliente aparte.'),host).className='muted';
      const create=ui.el('button',ui.t("Add '"+query+"' as a new customer","Agregar '"+query+"' como cliente nuevo"),host);create.type='button';create.className='new-customer-option secondary';create.dataset.newCustomer='';
      create.onclick=()=>openCustomer(query);
    }
    function openCustomer(name){
      invalidate();customerController?.invalidate();customerGeneration++;customerHost.replaceChildren();customerOpen=true;prepare.disabled=true;
      const editor=ui.el('div',undefined,customerHost);editor.dataset.customerEditor='';
      ui.el('h2',ui.t('New customer','Cliente nuevo'),editor);
      ui.el('p',ui.t('Review the customer first. After you press Record, we will select this customer and keep your order details.','Revisa el cliente primero. Después de presionar Registrar, seleccionaremos este cliente y conservaremos los detalles del pedido.'),editor);
      const customerInputs={};
      customerFields(editor,customerInputs,name);
      const review=ui.el('button',ui.t('Prepare customer','Preparar cliente'),editor);review.type='button';
      const cancel=ui.el('button',ui.t('Cancel new customer','Cancelar cliente nuevo'),editor);cancel.type='button';
      const customerDraft=ui.el('div',undefined,customerHost),suggestion=ui.el('div',undefined,customerHost);customerDraft.dataset.customerDraft='';
      function close(){customerGeneration++;customerController?.invalidate();customerController=null;customerOpen=false;customerClose=null;choices.customer.setDisabled(false);customerHost.replaceChildren();prepare.disabled=false;}
      customerClose=close;cancel.onclick=close;
      editor.scrollIntoView({block:'nearest'});customerInputs.name.focus?.();
      function showExisting(result){
        suggestion.replaceChildren();const existing=logic.existingCustomer(result);if(!existing)return;
        if(existing.active===false){ui.el('p',ui.t('This customer is inactive. Ask an owner to review it before placing an order.','Este cliente está inactivo. Pide al propietario que lo revise antes de hacer un pedido.'),suggestion);return;}
        const use=ui.el('button',ui.t('Use existing customer: '+existing.name,'Usar cliente existente: '+existing.name),suggestion);use.type='button';use.onclick=()=>{close();choices.customer.select(existing);};
      }
      function edit(){customerGeneration++;customerController?.invalidate();customerController=null;customerDraft.replaceChildren();suggestion.replaceChildren();editor.hidden=false;choices.customer.setDisabled(false);}
      review.onclick=()=>{
        if(!Object.values(customerInputs).every(input=>input.reportValidity()))return;
        const request=logic.build('create_customer',values(customerInputs)),version=++customerGeneration;
        customerController?.invalidate();customerDraft.replaceChildren();suggestion.replaceChildren();editor.hidden=true;choices.customer.setDisabled(true);
        customerController=ui.ticketCard(customerDraft,request.path,request.body,{receiptPrefix:request.prefix,allowPhoto:false,
          onEdit:edit,onCancel:close,onBusy:flag=>{busy(flag);prepare.disabled=flag||customerOpen;},
          onPrepared:result=>{if(version===customerGeneration&&form.isConnected)showExisting(result);},
          onFailure:error=>{if(version===customerGeneration&&form.isConnected)showExisting(error.result);},
          onRecorded:result=>{
            if(version!==customerGeneration||!form.isConnected)return;
            const customer=logic.customerChoice(result);if(!customer){ui.notice(ui.t('Customer recorded. Open the receipt to check the customer, then search for it above.','Cliente registrado. Abre el recibo para verificar el cliente y búscalo arriba.'));choices.customer.setDisabled(false);customerOpen=false;prepare.disabled=false;return;}
            customerController=null;customerOpen=false;choices.customer.setDisabled(false);choices.customer.select(customer);prepare.disabled=false;suggestion.replaceChildren();editor.remove();
            ui.el('p',ui.t('Customer selected. Continue preparing your order below.','Cliente seleccionado. Continúa preparando el pedido abajo.'),customerHost);
          }
        });
      };
    }
    const prepare=ui.el('button',action==='cancel_expected_receipt'?ui.t('Review cancellation','Revisar cancelación'):action==='create_customer'?ui.t('Prepare customer','Preparar cliente'):ui.t('Prepare draft','Preparar borrador'),form);prepare.type='submit';prepare.className='primary';
    form.addEventListener('input',invalidate);
    const busy=flag=>{for(const start of starts.children)start.disabled=flag;selector.disabled=flag;document.getElementById('language').disabled=flag;document.getElementById('sign-out').disabled=flag;prepare.disabled=flag||customerOpen;};
    let bindDraft;
    if(action==='create_order' && grants.update_order_header===true && window.FLOrderDrafts){
      bindDraft=window.FLOrderDrafts.mount({starts,form,fields,controls,customer:choices.customer,rows:()=>rows,
        resetLines(count){rows=[];lineHost.replaceChildren();for(let i=0;i<count;i++)addLine();},
        show:record=>render({selected:record}),fresh:()=>render(),busy,editingCustomer:()=>customerOpen,
        selected,openList:initial.get('drafts')==='1'});
      initial.delete('drafts');
    }
    if(readyIntent && action==='mark_order_ready')globalThis.FLLayout?.work?.mark(form);
    form.onsubmit=async e=>{
      e.preventDefault();if(customerOpen){ui.notice(ui.t('Finish or cancel the new customer first.','Termina o cancela el cliente nuevo primero.'));return;}invalidate();const version=revision;busy(true);
      try{
        const v=values(),conversions=[];
        if(action==='create_expected_receipt'&&v.expected_unit==='cases')v.expected_qty=logic.expectedPounds(v.expected_cases,v.expected_case_size);
        const required={order:orderAction,customer:['create_order','approve_so'].includes(action),supplier:['create_expected_receipt','approve_er'].includes(action),product:action==='create_expected_receipt',
          // Related order is optional (Michael, 2026-11-17), but typed text that was never matched to an order must be
          // resolved or cleared — never silently dropped from the cancel.
          related:action==='cancel_order'&&!!choices.related?.input.value.trim()};
        for(const [name,needed] of Object.entries(required))if(needed&&choices[name]&&!choices[name].value)missingChoice(choices[name],name);
        for(const name of ['customer','supplier','product','order'])if(choices[name]?.value)v[name+'_id']=choices[name].id();
        if(choices.related?.value)v.related_so_id=choices.related.id();
        if(action==='update_order_header'){if(!headerLoaded||headerLoaded.order_id!==v.order_id)throw ui.problem(ui.t('Choose and load the sales order first.','Elige y carga el pedido primero.'));v.loaded=headerLoaded;}
        if(action==='mark_order_ready'&&readyLoaded!==v.order_id)throw ui.problem(ui.t('Choose and load the sales order first.','Elige y carga el pedido primero.'));
        if(controls.document_id&&documentLoaded!==Number(v.document_id))throw ui.problem(ui.t('Load and review the extracted document first.','Carga y revisa el documento primero.'));
        if(controls.expected_receipt_id&&expectedLoaded!==Number(v.expected_receipt_id))throw ui.problem(ui.t('Load the purchase order first.','Carga el pedido de compra primero.'));
        if(lineHost){
          if(!rows.length)throw ui.problem(ui.t('The order has no lines to save. Add a product and its quantity.','No hay líneas para guardar. Agrega un producto y su cantidad.'));
          v.lines=[];
          for(const item of rows){
            if(!item.product.value)missingChoice(item.product,'product');
            const value=values(item.inputs),pid=item.product.id();
            if(action==='approve_so')v.lines.push({product_id:pid,quantity_lb:value.quantity_lb,customer_description:value.description,save_alias:value.save_alias,...(value.unit_price!==''?{unit_price:value.unit_price}:{})});
            else if(action==='approve_er')v.lines.push({product_id:pid,expected_qty_lb:value.quantity_lb,vendor_description:value.description,save_alias:value.save_alias});
            else{
              const result=await ui.request('/resolve',{kind:'unit',query:value.unit,quantity:value.quantity,context:{product_id:pid,action:'order',group:'office'}});
              if(version!==revision)return;
              const line=logic.resolvedLine(result,pid,value.quantity,value.unit,value.unit_price!==''?{unit_price:value.unit_price}:{});
              if(result.conversion){const conversion=ui.t(result.conversion.from_quantity+' pouches → '+line.quantity+' cases',result.conversion.from_quantity+' bolsitas → '+line.quantity+' cajones');conversions.push(conversion);item.conversion.hidden=false;item.conversion.replaceChildren();ui.el('span',conversion,item.conversion);}
              v.lines.push(line);
            }
          }
        }
        if(version!==revision)return;
        if(action==='correct_shipped_quantity'){
          const file=controls.paperwork_photo.files?.[0];if(!file)throw ui.problem(ui.t('The correction needs proof. Attach a photo showing the correct quantity.','La corrección requiere un comprobante. Adjunta una foto que muestre la cantidad correcta.'));
          // The same photo is sent once, also when the draft is prepared again after an edit.
          if(paperwork?.file!==file)paperwork={file,id:(await ui.upload(file,'correction_photo')).attachment_id};
          if(version!==revision)return;v.attachment_id=paperwork.id;
        }
        const request=logic.build(action,v);
        if(bindDraft){
          await bindDraft(request.body);
          if(version!==revision||!form.isConnected)return;
        }
        form.hidden=true;for(const conversion of conversions)ui.el('p',conversion,draft).className='neutral';
        controller=ui.ticketCard(draft,request.path,request.body,{receiptPrefix:request.prefix,allowPhoto:false,onBusy:busy,
          onEdit:()=>{invalidate();form.hidden=false;},onCancel:()=>render(),
          onPrepared:result=>{if(action==='create_customer')offerExistingCustomer(result);},
          onFailure:error=>{if(action==='create_customer')offerExistingCustomer(error.result);
            // More shipped since the order was loaded: FL asks for the reason, so show the box for it.
            if(error.result?.detail?.error_code==='DROP_REASON_REQUIRED'&&askWhyDropped){askWhyDropped(true);form.hidden=false;}},
          onRecorded:()=>{globalThis.FLLayout?.work?.saved(form);const another=ui.el('button',ui.t('Another office action','Otra acción de oficina'),draft);another.type='button';another.onclick=render;}
        });draft.scrollIntoView({block:'start'});
      }catch(error){ui.failure(error);}finally{busy(false);}
    };
    function offerExistingCustomer(result){
      if(!form.isConnected)return;
      const existing=logic.existingCustomer(result);if(!existing||existing.active===false||grants.create_order!==true)return;
      const use=ui.el('button',ui.t('Use existing customer: '+existing.name,'Usar cliente existente: '+existing.name),draft);use.type='button';
      use.onclick=()=>{selectedCustomer=existing;action='create_order';render();};
    }
    if(orderAction&&initial.get('order')){const id=initial.get('order');initial.delete('order');ui.request('/sales/orders/'+encodeURIComponent(id),undefined,initialRead).then(o=>{if(form.isConnected)choices.order.select({id:o.order_id,label:o.order_number},initialRead);}).catch(ui.failure);}
  }
  // Cancel as duplicate: one panel, both orders side by side, one Confirm that runs the ordinary
  // cancel_order ticket (prepare, then commit). FL's cancel rules decide; this screen only reads.
  function duplicatePanel(host,initialRead,lock){
    const panel=ui.el('section',undefined,host);panel.id='duplicate-cancel';panel.className='panel duplicate-cancel';
    ui.el('h2',ui.t('Cancel as duplicate','Cancelar como duplicado'),panel);
    ui.el('p',ui.t('Cancels the duplicate order with reason Duplicate. The original stays as it is. The same cancel rules as Cancel order apply.','Cancela el pedido duplicado con motivo Duplicado. El original queda igual. Se aplican las mismas reglas que en Cancelar pedido.'),panel).className='muted';
    // pending: a prepared ticket whose commit answer was lost; Confirm re-sends it (FL replays, never cancels twice).
    let check=null,original=null,noteEdited=false,busy=false,done=false,orderGeneration=0,originalGeneration=0,pending=null;
    const duplicate=picker(panel,'order','Duplicate order (to cancel)','Pedido duplicado (a cancelar)','order',selected=>load(selected));
    const facts=ui.el('div',undefined,panel);facts.dataset.duplicateFacts='';
    const sides=ui.el('div',undefined,panel);sides.className='duplicate-sides';
    const left=ui.el('section',undefined,sides),right=ui.el('section',undefined,sides);left.dataset.side='duplicate';right.dataset.side='original';
    const change=picker(panel,'original','Change the original (if the suggestion is wrong or missing)','Cambiar el original (si la sugerencia es incorrecta o falta)','order',selected=>chooseOriginal(selected));
    const reason=ui.el('p',ui.t('Reason: Duplicate','Motivo: Duplicado'),panel);reason.dataset.reason='duplicate';
    const noteLabel=ui.el('label',ui.t('Note','Nota'),panel),note=ui.el('textarea',undefined,noteLabel);note.name='note';note.oninput=()=>{noteEdited=true;};
    // Clearing all three fields discards a refused cancellation.
    // A refusal alone must never release the note or an outstanding ticket.
    if(work)panel.oninput=()=>{
      if(!busy&&!pending&&!duplicate.input.value&&!change.input.value&&!note.value)work.saved(panel);
    };
    const problems=ui.el('div',undefined,panel);problems.dataset.duplicateProblems='';
    const confirm=ui.el('button',ui.t('Confirm','Confirmar'),panel);confirm.type='button';confirm.className='primary';confirm.dataset.duplicateConfirm='';
    const outcome=ui.el('div',undefined,panel);outcome.dataset.duplicateResult='';outcome.setAttribute('role','status');
    const lb=value=>Number(value||0).toLocaleString('en-US',{maximumFractionDigits:2})+' lb';
    function side(box,en,es,order){
      box.replaceChildren();ui.el('h3',ui.t(en,es),box);
      if(!order){ui.el('p','—',box);return;}
      const list=ui.el('dl',undefined,box);
      const row=(ten,tes,value)=>{ui.el('dt',ui.t(ten,tes),list);ui.el('dd',value,list);};
      row('Code','Código',order.order_number);row('Customer','Cliente',order.customer);
      row('Customer PO','PO del cliente',order.customer_po||ui.t('No PO','Sin PO'));
      const when=[order.created_date,order.created_time].filter(Boolean).join(' ');
      row('Created','Creado',ui.t(when+' · by '+(order.created_by||'(not recorded)'),when+' · por '+(order.created_by||'(no registrado)')));
      const status=logic.statusWords(order),why=order.state==='cancelled'?reasonText[order.state_reason]:null;row('Status','Estado',ui.t(status[0]+(why?' ('+why[0]+')':''),status[1]+(why?' ('+why[1]+')':'')));   // card B27: the one status, in FL's words
      const lines=ui.el('ul',undefined,box);lines.className='duplicate-lines';
      for(const line of order.lines||[]){const qty=line.quantity!=null?line.quantity+' '+(line.unit||'')+' · ':'';ui.el('li',line.product+' — '+qty+lb(line.quantity_lb)+(line.line_status==='cancelled'?' (cancelled line)':''),lines);}
      if(!(order.lines||[]).length)ui.el('li',ui.t('No lines','Sin líneas'),lines);
    }
    function draw(){
      side(left,'Cancel this order (duplicate)','Cancelar este pedido (duplicado)',check?.order);
      side(right,'Keep this order (original)','Conservar este pedido (original)',original);
      if(check&&original?.matches?.length){const why=ui.el('p',ui.t('Suggested: same customer and '+original.matches.map(m=>m==='customer_po'?'same customer PO':'same items and quantities').join(' and ')+', created within '+check.window_days+' days.','Sugerido: mismo cliente y '+original.matches.map(m=>m==='customer_po'?'mismo PO':'mismos productos y cantidades').join(' y ')+', creado dentro de '+check.window_days+' días.'),right);why.className='muted';why.dataset.suggested='';}
      if(check&&!original)ui.el('p',ui.t('No likely original found: no open or closed order for this customer with the same PO or the same items within '+check.window_days+' days. Choose the original below.','No se encontró un original probable: ningún pedido abierto o cerrado de este cliente con el mismo PO o los mismos productos dentro de '+check.window_days+' días. Elige el original abajo.'),right).className='neutral';
      facts.replaceChildren();
      if(check?.reservations?.count){const held=ui.el('p',ui.t(check.order.order_number+' holds '+check.reservations.count+' stock reservation(s), '+lb(check.reservations.quantity_lb)+'. Cancelling releases them, as every cancel does. No inventory is moved or deleted.',check.order.order_number+' tiene '+check.reservations.count+' reserva(s), '+lb(check.reservations.quantity_lb)+'. Cancelar las libera, como cualquier cancelación. No se mueve ni borra inventario.'),facts);held.className='neutral';held.dataset.reservations='';}
      problems.replaceChildren();
      const blocking=check?logic.duplicateBlockers(check,original):[];
      for(const item of blocking){const p=ui.el('p',item.message,problems);p.className='bad';p.dataset.problem=item.code;}
      for(const item of original?.problems||[])if(!item.blocks){const p=ui.el('p',item.message,problems);p.className='neutral';p.dataset.problem=item.code;}
      confirm.hidden=done;confirm.disabled=busy||(!pending&&(!check||blocking.length>0));
      if(pending){ui.setText(confirm,ui.t('Check again','Verificar otra vez'));return;}
      ui.setText(confirm,check&&original?ui.t('Confirm: cancel '+check.order.order_number+' as a duplicate of '+original.order_number,'Confirmar: cancelar '+check.order.order_number+' como duplicado de '+original.order_number):ui.t('Confirm','Confirmar'));
    }
    function presetNote(){if(!noteEdited)note.value=original?logic.duplicateNote(original.order_number):'';}
    function setBusy(flag){busy=flag;lock(flag||!!pending);const frozen=flag||done||!!pending;note.disabled=frozen;duplicate.setDisabled(frozen);change.setDisabled(frozen);draw();}
    // The duplicate's facts and the chosen original load independently: typing a new original
    // never discards the duplicate's load, and a new duplicate discards any original in flight.
    async function load(selected,requestOptions={}){
      const version=++orderGeneration;originalGeneration++;check=null;original=null;done=false;outcome.replaceChildren();presetNote();draw();if(!selected)return;
      try{const data=await ui.request('/sales/orders/'+encodeURIComponent(selected.id)+'/duplicate-check',undefined,requestOptions);if(version!==orderGeneration||!panel.isConnected)return;
        check=data;if(!change.value)original=data.suggestion||null;else chooseOriginal(change.value);presetNote();draw();}
      catch(error){if(version===orderGeneration)ui.failure(error);}
    }
    async function chooseOriginal(selected){
      const version=++originalGeneration,orderVersion=orderGeneration;original=null;presetNote();draw();if(!selected||!check)return;
      try{const data=await ui.request('/sales/orders/'+encodeURIComponent(check.order.order_id)+'/duplicate-check?original='+encodeURIComponent(selected.id));if(version!==originalGeneration||orderVersion!==orderGeneration||!panel.isConnected)return;
        check=data;original=data.original;presetNote();draw();}
      catch(error){if(version===originalGeneration)ui.failure(error);}
    }
    const lbTotal=rows=>(rows||[]).reduce((sum,row)=>sum+Number(row.quantity_lb||0),0);
    function succeeded(saved,duplicateCode,originalCode){
      work?.saved(panel);
      pending=null;done=true;outcome.replaceChildren();const good=ui.el('div',undefined,outcome);good.className='good';
      const released=(saved.reservations_released||[]).length;
      ui.el('strong',ui.t('Cancelled '+duplicateCode+' as a duplicate of '+originalCode+'.','Cancelado '+duplicateCode+' como duplicado de '+originalCode+'.'),good);
      ui.el('p',ui.t(originalCode+' stays as it was.'+(released?' '+released+' reservation(s) on '+duplicateCode+' were released.':''),originalCode+' queda igual.'+(released?' Se liberaron '+released+' reserva(s) de '+duplicateCode+'.':'')),good);
      const receipt=ui.el('p',ui.t('Receipt ','Recibo '),good),link=ui.el('a',saved.receipt_number,receipt);link.href=FLReceipts.link(saved.receipt_number);
      const another=ui.el('button',ui.t('Another office action','Otra acción de oficina'),outcome);another.type='button';another.onclick=()=>render();
    }
    async function commitPending(){
      const {ticket,payload_hash,duplicateCode,originalCode}=pending;
      let saved;
      try{saved=await ui.request('/tickets/'+encodeURIComponent(ticket)+'/commit',{payload_hash,acknowledged_warnings:[]});}
      catch(error){
        if(error?.status===undefined&&!error?.labels){
          // No answer from FL: it may have been recorded. Keep the same ticket; never prepare a new one.
          outcome.replaceChildren();ui.el('p',ui.t('NOT CONFIRMED — the connection dropped, so '+duplicateCode+' may or may not be cancelled. Press "Check again"; it re-sends the same request and cannot cancel twice.','NO CONFIRMADO — se cortó la conexión; '+duplicateCode+' puede o no estar cancelado. Presiona "Verificar otra vez"; reenvía la misma solicitud y no puede cancelar dos veces.'),outcome).className='bad';return;}
        pending=null;throw error;}
      if(!ui.recorded(saved)||!/^ORD-\d{6}-\d{3,}$/.test(saved.receipt_number)){pending=null;throw ui.problem(ui.t(ui.errorText(saved,'en'),ui.errorText(saved,'es')));}
      succeeded(saved,duplicateCode,originalCode);
    }
    confirm.onclick=async()=>{
      if(busy||done)return;
      if(pending){setBusy(true);try{await commitPending();}catch(error){ui.failure(error);showFailure(error);}finally{setBusy(false);}return;}
      if(!check||logic.duplicateBlockers(check,original).length)return;
      // Even a prefilled cancellation needs protection until the receipt arrives.
      work?.mark(panel);
      const duplicateCode=check.order.order_number,originalCode=original.order_number,shown=check.reservations||{count:0,quantity_lb:0};
      setBusy(true);outcome.replaceChildren();ui.el('p',ui.t('Cancelling '+duplicateCode+'…','Cancelando '+duplicateCode+'…'),outcome).className='neutral';
      try{
        const request=logic.build('cancel_duplicate',{order_id:check.order.order_id,related_so_id:original.order_id,note:note.value.trim()});
        const prepared=await ui.request(request.path,request.body);
        if(!prepared?.ticket||!prepared.payload_hash)throw ui.problem(ui.t('No draft came back. Reload the order and prepare the change again.','No llegó el borrador. Vuelve a cargar el pedido y prepara el cambio otra vez.'));
        // FL's own refusals (shipped, not open, original cancelled…) stop here, before any commit.
        const stops=[...(prepared.blockers||[]),...(prepared.warnings||[]).filter(w=>w.requires_ack)];
        if(stops.length||prepared.can_commit===false){
          outcome.replaceChildren();ui.el('p',ui.t('NOT cancelled — '+ui.errorText({blockers:stops},'en'),'NO cancelado — '+ui.errorText({blockers:stops},'es')),outcome).className='bad';return;}
        // What the cancel would release must be what the screen showed; otherwise show the new facts and ask again.
        const release=prepared.draft?.reservations_released;
        if(!Array.isArray(release))throw ui.problem(ui.t('The preview is missing the stock reservations to release. Nothing was cancelled. Reload the order and preview again.','Faltan las reservas de inventario que se liberarían. No se canceló nada. Vuelve a cargar el pedido y revisa otra vez la vista previa.'));
        if(release.length!==Number(shown.count||0)||Math.abs(lbTotal(release)-Number(shown.quantity_lb||0))>0.0001){
          check={...check,reservations:{count:release.length,quantity_lb:lbTotal(release)}};outcome.replaceChildren();
          ui.el('p',ui.t('NOT cancelled yet — stock reservations on '+duplicateCode+' changed since this screen loaded: cancelling now releases '+release.length+' reservation(s), '+lb(lbTotal(release))+'. Review, then press Confirm again.','AÚN NO cancelado — las reservas de '+duplicateCode+' cambiaron desde que se cargó esta pantalla: cancelar ahora libera '+release.length+' reserva(s), '+lb(lbTotal(release))+'. Revisa y presiona Confirmar otra vez.'),outcome).className='bad';return;}
        pending={ticket:prepared.ticket,payload_hash:prepared.payload_hash,duplicateCode,originalCode};
        await commitPending();
      }catch(error){ui.failure(error);showFailure(error);}
      finally{setBusy(false);}
    };
    function showFailure(error){outcome.replaceChildren();const said=lang=>error?.labels?.[lang==='es'?1:0]||(error?.result?ui.errorText(error.result,lang):error?.message||String(error));
      ui.el('p',ui.t('NOT cancelled — '+said('en'),'NO cancelado — '+said('es')),outcome).className='bad';}
    draw();
    const id=initial.get('order');
    if(id){initial.delete('order');ui.request('/sales/orders/'+encodeURIComponent(id),undefined,initialRead).then(o=>{if(panel.isConnected)duplicate.select({id:o.order_id,label:o.order_number},initialRead);}).catch(ui.failure);}
  }
  async function refresh({background=false}={}){const version=++authRevision;grants={};render({background});if(!FLDashboard.writesEnabled||!ui.session.token)return;
    try{const who=await ui.request('/auth/whoami',undefined,{background});if(version!==authRevision)return;let editMarks=false;
      if(who.actor?.role==='owner'){
        try{editMarks=(await ui.request('/kosher/yoshon-marks',undefined,{background:true})).available===true;}
        catch(error){if(version===authRevision)ui.failure(error);}
      }
      if(version!==authRevision)return;
      grants={...who.permissions,editMarks};render({background});}catch(error){ui.failure(error);}
  }
  window.addEventListener('ledger-language',()=>{ui.relabel();todayLink();});
  window.addEventListener('ledger-auth',refresh);window.addEventListener('ledger-signout',refresh);
  ui.ready.then(on=>{if(on)refresh({background:true});}).catch(()=>{});
})();
