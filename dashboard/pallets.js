/* Pallets of an order (migration 125; card B28). Arturo enters each pallet from its label: product, the date
   on the label (or "No date on label") and the count. FL compares the pallets with what the order still has
   to ship. A wrong line is removed with a reason; an order going out short is confirmed. Only a record:
   nothing ships and no stock moves. With migration 130 (card B11) the order is Ready when its pallets match
   or going out short is confirmed; FL decides that and the page says so. With migration 131 (card B65) an order
   that is Ready and going out short waits for the office: Luz or Michael choose "Ship as it is" here, and
   nothing can be printed until then. With migration 133 (card B29) any named person prints the bill of lading
   from here: the carrier's name is typed on the page and FL keeps a record of the print. Card B69: FL says
   for each paper whether it was printed and whether the order changed since; the page shows one line per
   paper, asks to print when the order is Ready, and has both print buttons. FL decides who may
   enter, choose and print, and checks every rule; the page only shows what FL returns. */
(() => {
  const ui=FLLedger;ui.bind();let data=null,revision=0,person=0,saving=-1;   // saving: the person whose entry is on its way
  let draft=null,removing=null,short={note:'',key:null},asIs={note:'',key:null};
  const noBill=()=>({open:false,carrier:'',key:null,busy:false});let bill=noBill(),slipBusy=false;
  const content=document.getElementById('content');
  // The controls are replaced on every redraw. Compare the in-memory draft
  // with its original defaults, and track notes, removal reasons and the carrier independently.
  // Only a successful redraw can tell us the short note no longer applies.
  // A failed Refresh also empties the page, but leaves the draft unresolved.
  let initialDraft,showingShortNote=false;
  window.FLLayout?.work?.watch(content,()=>{
    if(showingShortNote&&short.note)return true;
    if(asIs.note||removing?.reason||bill.carrier)return true;
    return !!draft&&['pallet','product','date','noDate','quantity'].some(key=>draft[key]!==initialDraft[key]);
  });
  const orderId=(()=>{try{return Number(new URLSearchParams(window.location.search).get('order'))||null;}catch(e){return null;}})();
  const path='/sales/orders/'+orderId+'/pallets';
  const newKey=()=>window.crypto?.randomUUID?.()||'pl-'+Date.now().toString(36)+'-'+Math.random().toString(36).slice(2,12);
  const num=value=>ui.formatNumber?ui.formatNumber(Number(value)):String(Number(value));
  const day=value=>new Date(value+'T12:00:00Z').toLocaleDateString(ui.lang==='es'?'es-US':'en-US',{timeZone:'UTC',month:'short',day:'numeric',year:'numeric'});
  const when=value=>new Date(value).toLocaleString(ui.lang==='es'?'es-US':'en-US',{timeZone:'America/New_York',month:'short',day:'numeric',hour:'numeric',minute:'2-digit'});
  const plantToday=()=>new Date().toLocaleDateString('en-CA',{timeZone:'America/New_York'});
  const units={cases:['cases','cajas'],lb:['lb','lb']},single={cases:['case','caja'],lb:['lb','lb']};
  const amount=(value,unit,es)=>num(value)+' '+(Number(value)===1?single:units)[unit][es?1:0];
  function line(parent,en,es){const p=ui.el('p',ui.t(en,es),parent);p.className='notice-meta';return p;}
  function field(parent,en,es,tag){const label=ui.el('label',ui.t(en,es),parent);return ui.el(tag||'input',undefined,label);}
  function button(parent,en,es,primary){const b=ui.el('button',ui.t(en,es),parent);b.type='button';if(primary)b.className='primary';return b;}
  function blank(){const waiting=(data?.products||[]).filter(p=>p.ordered>0);
    return {pallet:String(data?.next_pallet_number||1),product:waiting.length===1?String(waiting[0].product_id):'',date:'',noDate:false,quantity:'',key:null};}

  // One entry at a time. The same Save sent again after a lost answer keeps its number, so it is one entry;
  // a refusal, or any change to what was typed, gets a new number.
  async function send(to,body,holder,done){
    if(saving===person)return;const mine=saving=person;revision++;   // a page asked for before this Save is old
    if(!holder.key)holder.key=newKey();
    // Nothing can be typed while the answer is on its way: the answer redraws the page and would wipe it.
    lock();
    try{const r=await ui.request(to,{...body,client_request_id:holder.key});if(mine!==person)return;holder.key=null;data=r;done(r);saving=-1;render();}
    catch(error){if(mine!==person)return;if(error?.status>=400&&error.status<500)holder.key=null;saving=-1;render();ui.failure(error);}
    finally{if(saving===mine)saving=-1;}}
  function lock(){for(const control of content.querySelectorAll('input,select,textarea,button'))control.disabled=true;}
  const hide=()=>{document.getElementById('notice').hidden=true;};

  function difference(p,es){
    if(Math.abs(p.difference)<0.00005)return es?'coincide':'matches';
    return p.difference<0?(es?'faltan '+amount(-p.difference,p.unit,true):'short by '+amount(-p.difference,p.unit)):(es?'sobran '+amount(p.difference,p.unit,true):'over by '+amount(p.difference,p.unit));}
  function comparison(){
    const words={none:['No pallet is entered yet.','Aún no hay tarimas registradas.'],matches:['The pallets match the order.','Las tarimas coinciden con el pedido.'],
      short:['Short: the pallets hold less than the order.','Incompleto: las tarimas tienen menos que el pedido.'],
      over:['Over: the pallets hold more than the order. Fix the entry.','De más: las tarimas tienen más que el pedido. Corrige el registro.']}[data.status];
    const box=ui.el('section',undefined,content);box.className='notice-item';
    const head=ui.el('h2',ui.t(words[0],words[1]),box);head.dataset.status=data.status;
    // Card B27: the order's one status, in FL's words (`order_status: {code, en, es}`); this page keeps none of its own.
    // Card B11: `data-ready` says that FL made this order Ready from these pallets, and how.
    const status=data.order_status;
    if(status&&status.en){const p=ui.el('p',ui.t('Order status: '+status.en+'.','Estado del pedido: '+(status.es||status.en)+'.'),box);p.dataset.orderStatus=status.code;if(data.ready_source)p.dataset.ready=data.ready_source;}
    // The pallets below are on record; only the Ready mark could not be read this time.
    if(data.ready_unavailable){const p=ui.el('p',ui.t('FL could not read whether this order is Ready. The pallets below are saved. Refresh the page in a moment.','FL no pudo leer si este pedido está listo. Las tarimas de abajo están guardadas. Actualiza la página en un momento.'),box);p.dataset.readyUnavailable='';}
    const table=ui.el('table',undefined,box);table.dataset.comparison='';const top=ui.el('tr',undefined,ui.el('thead',undefined,table));
    for(const [en,es] of [['Product','Producto'],['Ordered','Pedido'],['On pallets','En tarimas'],['Difference','Diferencia']])ui.el('th',ui.t(en,es),top);
    const body=ui.el('tbody',undefined,table);
    for(const p of data.products){const row=ui.el('tr',undefined,body);row.dataset.productId=p.product_id;
      ui.el('td',p.name,row);ui.el('td',ui.t(amount(p.ordered,p.unit),amount(p.ordered,p.unit,true)),row);ui.el('td',ui.t(amount(p.on_pallets,p.unit),amount(p.on_pallets,p.unit,true)),row);
      const cell=ui.el('td',ui.t(difference(p),difference(p,true)),row);cell.dataset.difference=p.difference<0?'short':p.difference>0?'over':'matches';}
    if(!data.products.length)line(box,'Nothing is left to ship on this order.','No queda nada por enviar en este pedido.');}

  function goingShort(){
    showingShortNote=false;
    if(data.status!=='short')return;
    const box=ui.el('section',undefined,content);box.className='notice-item '+(data.short_confirmed?'read':'unread');box.dataset.short='';
    const c=data.short_confirmed;
    if(c){const p=ui.el('p',ui.t('Going out short: confirmed by '+c.by+' · '+when(c.at),'Sale incompleto: confirmado por '+c.by+' · '+when(c.at)),box);p.dataset.confirmed='';if(c.note)line(box,c.note,c.note);return;}
    ui.el('h2',ui.t('Is this order going out short?','¿Este pedido sale incompleto?'),box);
    line(box,'If a pallet is missing or a count is wrong, fix the entry below. If the order really leaves like this, confirm it.','Si falta una tarima o una cantidad está mal, corrige el registro abajo. Si el pedido de verdad sale así, confírmalo.');
    if(!data.can_write)return;
    showingShortNote=true;
    const note=field(box,'Note (optional)','Nota (opcional)');note.maxLength=500;note.value=short.note;note.dataset.shortNote='';note.oninput=()=>{short.note=note.value;short.key=null;};
    const actions=ui.el('div',undefined,box);actions.className='notice-actions';
    const b=button(actions,'Confirm: going out short','Confirmar: sale incompleto',true);b.dataset.confirmShort='';
    b.onclick=()=>send(path+'/confirm-short',{note:short.note.trim()||null,version:data.version},short,()=>{short={note:'',key:null};hide();});}

  // Card B65: an order that is Ready and going out short waits for the office. Luz or Michael see what is
  // missing and one button; everyone else sees that nothing can be printed yet, and then that it can.
  function office(){
    if(!data.ready_short_approval||data.ready_source!=='pallets_short')return;
    const a=data.short_approval;
    // Owner, 2026-12-18: corrected at the door after the papers were printed (FL says so). No choice is offered to anyone.
    if(!a&&data.short_at_door){const box=ui.el('section',undefined,content);box.className='notice-item read';box.dataset.office='door';
      const p=ui.el('p',ui.t('Going out short, corrected at the door. No office step is needed.','Sale incompleto, corregido en la puerta. No hace falta ningún paso de la oficina.'),box);p.dataset.atDoor='';return;}
    if(!a&&!data.short_waiting)return;
    const box=ui.el('section',undefined,content);box.className='notice-item '+(a?'read':'unread');box.dataset.office=a?'approved':'waiting';
    if(a){const p=ui.el('p',ui.t('Ship as it is: chosen by '+a.by+', '+when(a.at),'Enviar como está: elegido por '+a.by+', '+when(a.at)),box);p.dataset.approved='';
      if(a.note)line(box,a.note,a.note);
      if(data.short_approver&&!data.short_arturo_told){const tell=ui.el('p',ui.t('FL could not send Arturo a notice. Tell him to print the papers.','FL no pudo enviar un aviso a Arturo. Dile que imprima los papeles.'),box);tell.dataset.notTold='';}
      if(!data.short_approver){const go=ui.el('p',ui.t('The office chose ship as it is. Print the papers.','La oficina eligió enviar como está. Imprime los papeles.'),box);go.dataset.print='';}
      return;}
    if(!data.can_approve_short){const p=ui.el('p',ui.t('Waiting for the office. Nothing can be printed yet.','En espera de la oficina. Todavía no se puede imprimir nada.'),box);p.dataset.waiting='';return;}
    ui.el('h2',ui.t('This order is going out short. Ship it as it is?','Este pedido sale incompleto. ¿Enviarlo como está?'),box);
    line(box,'Missing on the pallets:','Falta en las tarimas:');
    const ul=ui.el('ul',undefined,box);ul.dataset.missing='';
    for(const p of data.products)if(p.difference<-0.00005)ui.el('li',ui.t(p.name+': '+amount(-p.difference,p.unit),p.name+': '+amount(-p.difference,p.unit,true)),ul);
    line(box,'Nothing can be printed until you choose. When you choose "Ship as it is", Arturo is told to print the papers.','No se puede imprimir nada hasta que elijas. Cuando elijas "Enviar como está", se avisa a Arturo que imprima los papeles.');
    const note=field(box,'Note (optional)','Nota (opcional)');note.maxLength=500;note.value=asIs.note;note.dataset.asIsNote='';note.oninput=()=>{asIs.note=note.value;asIs.key=null;};
    const actions=ui.el('div',undefined,box);actions.className='notice-actions';
    const b=button(actions,'Ship as it is','Enviar como está',true);b.dataset.shipAsIs='';
    // The choice names the comparison and the very confirmation this page shows; FL refuses it if either is old.
    b.onclick=()=>send(path+'/ship-as-is',{note:asIs.note.trim()||null,version:data.version,confirmation_id:data.short_confirmation_id},asIs,r=>{asIs={note:'',key:null};
      // Print words only when the answer carries the choice as the current one. A click sent again after a lost
      // answer can come back when the order has moved on: then the earlier choice no longer applies.
      if(!r.short_approval)ui.notice(ui.t('Your earlier "Ship as it is" no longer applies: the pallets or the order changed since. Nothing can be printed. Look at what is missing now and choose again.','Tu "Enviar como está" anterior ya no aplica: las tarimas o el pedido cambiaron después. No se puede imprimir nada. Revisa lo que falta ahora y elige otra vez.'));
      // "Arturo is told" only when FL says his notice is on record.
      else if(r.short_arturo_told)ui.notice(ui.t('Saved: ship as it is. Arturo is told to print the papers.','Guardado: enviar como está. Se avisa a Arturo que imprima los papeles.'),'good');
      else ui.notice(ui.t('Saved: ship as it is. FL could not send Arturo a notice. Tell him to print the papers.','Guardado: enviar como está. FL no pudo enviar un aviso a Arturo. Dile que imprima los papeles.'));});}

  // Card B29: the bill of lading, printed from the pallets on this page. The carrier's name is typed here. FL
  // records the print and answers with the PDF (two copies). The same click sent again after a lost answer keeps
  // its number, so it is one print on record; a refusal, or another carrier, gets a new number. The number is
  // dropped only after the PDF has arrived whole and is open (ui.request reads the body before it answers).
  async function printBill(){
    const carrier=bill.carrier.trim().replace(/\s+/g,' ');
    if(!carrier){ui.notice(ui.t('Type the carrier\u2019s name. Nothing was printed.','Escribe el nombre del transportista. No se imprimió nada.'));return;}
    if(bill.busy)return;const mine=person,holder=bill;holder.busy=true;if(!holder.key)holder.key=newKey();
    const sheet=window.open('','_blank');render();
    try{const file=await ui.request('/sales/orders/'+orderId+'/bill-of-lading',{carrier,client_request_id:holder.key},{binary:true});
      if(mine!==person){sheet?.close();return;}
      const url=URL.createObjectURL(file);if(sheet)sheet.location.href=url;else window.location.assign(url);setTimeout(()=>URL.revokeObjectURL(url),60000);
      bill=noBill();render();
      // No address on file: the bill printed with a line to write it on. Said again here, as a warning, not as a success.
      if(data?.ship_to_missing)ui.notice(ui.t('Bill of lading opened: two copies. '+noAddress[0],'Conocimiento de embarque abierto: dos copias. '+noAddress[1]));
      else ui.notice(ui.t('Bill of lading opened: two copies, one for CNS and one for the driver.','Conocimiento de embarque abierto: dos copias, una para CNS y una para el chofer.'),'good');
      reread();}   // card B69: the line of this paper now says it is printed
    catch(error){sheet?.close();if(mine!==person)return;if(error?.status>=400&&error.status<500)holder.key=null;holder.busy=false;render();ui.failure(error);}}
  // Card B69: one line for each paper (never printed, printed when and by whom, or changed since printing),
  // the words "Ready. Print the packing slip and the bill of lading." when FL says so, and both print buttons.
  // FL works out every state; a pallet save answers with it, so a correction at the door shows "print again" at once.
  const paperNames={packing_slip:['Packing slip','Lista de empaque'],bill_of_lading:['Bill of lading','Conocimiento de embarque']};
  function paperWords(name,paper){const [en,es]=paperNames[name];
    if(paper.state==='none')return [en+': nothing to print, no pallet is on the floor.',es+': nada que imprimir, no hay tarimas en el piso.'];
    if(paper.state==='never')return [en+': not printed yet.',es+': aún no se imprime.'];
    if(paper.state==='changed')return [en+': the order changed after printing. Print it again.',es+': el pedido cambió después de imprimir. Imprime de nuevo.'];
    return [en+': printed '+when(paper.printed_at)+' by '+paper.printed_by+', version '+paper.version+'.',es+': se imprimió '+when(paper.printed_at)+' por '+paper.printed_by+', versión '+paper.version+'.'];}
  // The page is read again after a print, quietly: the paper is open whatever this read does.
  async function reread(){const mine=++revision;try{const r=await ui.request(path);if(mine!==revision)return;data=r;render();return r;}catch(error){/* the next Refresh shows it */}}
  async function printSlip(){
    if(slipBusy)return;const mine=person;slipBusy=true;const sheet=window.open('','_blank');render();
    try{const file=await ui.request('/sales/orders/'+orderId+'/packing-slip',undefined,{binary:true});
      if(mine!==person){sheet?.close();return;}
      const url=URL.createObjectURL(file);if(sheet)sheet.location.href=url;else window.location.assign(url);setTimeout(()=>URL.revokeObjectURL(url),60000);
      slipBusy=false;render();
      // FL's own answer says whether this print is on record (`X-FL-Paper-Recorded`, carried on the file by
      // ui.request). "no": the slip opened without its record. Said plainly, not as a success, whatever the
      // fresh read of the page below does.
      if(file?.paperRecorded==='no')ui.notice(ui.t('The packing slip opened, but FL could not record this print. Print it again in a moment.','La lista de empaque se abrió, pero FL no pudo registrar esta impresión. Imprímela de nuevo en un momento.'));
      else ui.notice(ui.t('Packing slip opened.','Lista de empaque abierta.'),'good');
      reread();}
    catch(error){sheet?.close();if(mine!==person)return;slipBusy=false;render();ui.failure(error);}}
  function papers(){
    const state=data.papers;if(!state||!data.bill_of_lading_available)return;
    const box=ui.el('section',undefined,content);box.className='notice-item '+(data.papers_prompt?'unread':'read');box.dataset.papers='';
    // With no pallet on the floor there is no bill of lading to print: the words ask for the slip only.
    if(data.papers_prompt){const h=ui.el('h2',state.bill_of_lading?.state==='none'?ui.t('Ready. Print the packing slip.','Listo. Imprime la lista de empaque.')
      :ui.t('Ready. Print the packing slip and the bill of lading.','Listo. Imprime la lista de empaque y el conocimiento de embarque.'),box);h.dataset.papersPrompt='';}
    else ui.el('h2',ui.t('Shipping papers','Papeles de envío'),box);
    for(const name of ['packing_slip','bill_of_lading']){const paper=state[name];if(!paper)continue;
      const words=paperWords(name,paper);const p=ui.el('p',ui.t(words[0],words[1]),box);p.dataset.paper=name;p.dataset.state=paper.state;}
    if(data.papers_enforced&&Object.values(state).some(paper=>paper?.state==='changed')){
      const p=ui.el('p',ui.t('FL will not record the shipment until the changed papers are printed again.','FL no registrará el envío hasta que se impriman de nuevo los papeles que cambiaron.'),box);p.dataset.papersEnforced='';}
    // While a "Ready, short" order waits for the office nothing prints (FL refuses it anyway): no buttons here.
    if(data.short_waiting){const p=ui.el('p',ui.t('Waiting for the office. Nothing can be printed yet.','En espera de la oficina. Todavía no se puede imprimir nada.'),box);p.dataset.papersLocked='';return;}
    const actions=ui.el('div',undefined,box);actions.className='notice-actions';
    const slip=button(actions,'Print packing slip','Imprimir lista de empaque',data.papers_prompt&&state.packing_slip?.state!=='current');slip.dataset.slipPrint='';slip.disabled=slipBusy;slip.onclick=printSlip;
    // The bill of lading asks for the carrier's name first: this button opens that form, just below.
    if(data.can_print_papers&&data.pallets.length){const b=button(actions,'Print bill of lading','Imprimir conocimiento de embarque',data.papers_prompt&&state.bill_of_lading?.state!=='current');
      b.dataset.papersBill='';b.disabled=bill.busy;b.onclick=()=>{bill.open=true;render();content.querySelector('[data-bill-carrier]')?.focus();};}}
  // The customer has no address on file (FL says so): the bill still prints, with a line to write the address on.
  const noAddress=['This customer has no address on file. Write the delivery address on both copies by hand, and tell the office to add the address to the customer\u2019s record. Then print again.','Este cliente no tiene dirección registrada. Escribe a mano la dirección de entrega en las dos copias y avisa a la oficina para que la agregue al registro del cliente. Luego imprime de nuevo.'];
  function billOfLading(){
    // Who may print is FL's answer (any named person, the rule of the bill's own route), not the right to enter pallets.
    if(!data.bill_of_lading_available||!data.can_print_papers||!data.pallets.length)return;
    const box=ui.el('section',undefined,content);box.className='notice-item';box.dataset.bill='';
    ui.el('h2',ui.t('Bill of lading','Conocimiento de embarque'),box);
    // While a "Ready, short" order waits for the office nothing prints: the button is off, with the reason (FL refuses it anyway).
    if(data.short_waiting){const b=button(box,'Bill of lading','Conocimiento de embarque');b.disabled=true;b.dataset.billOpen='';
      const p=ui.el('p',ui.t('This order goes out short and the office has not chosen "Ship as it is" yet. Nothing can be printed until then.','Este pedido sale incompleto y la oficina aún no ha elegido "Enviar como está". No se puede imprimir nada hasta entonces.'),box);p.dataset.billLocked='';return;}
    if(data.ship_to_missing){const p=ui.el('p',ui.t(noAddress[0],noAddress[1]),box);p.className='notice';p.dataset.shipToMissing='';}
    line(box,'Lists these pallets: product, count and the date on the label. No lot numbers. Two copies print: one for CNS, one for the driver.','Lista estas tarimas: producto, cantidad y la fecha de la etiqueta. Sin números de lote. Se imprimen dos copias: una para CNS y una para el chofer.');
    if(!bill.open){const b=button(box,'Bill of lading','Conocimiento de embarque');b.dataset.billOpen='';b.onclick=()=>{bill.open=true;render();};return;}
    const carrier=field(box,'Carrier\u2019s name','Nombre del transportista');carrier.maxLength=80;carrier.value=bill.carrier;carrier.disabled=bill.busy;carrier.dataset.billCarrier='';
    carrier.oninput=()=>{bill.carrier=carrier.value;bill.key=null;};
    const actions=ui.el('div',undefined,box);actions.className='notice-actions';
    const print=button(actions,'Print bill of lading','Imprimir conocimiento de embarque',true);print.dataset.billPrint='';print.disabled=bill.busy;print.onclick=printBill;
    const no=button(actions,'Not now','Ahora no');no.dataset.billCancel='';no.disabled=bill.busy;no.onclick=()=>{bill=noBill();render();};}

  function entryText(e,es){return e.product+' · '+amount(e.quantity,e.unit,es)+(e.on_floor>0&&e.on_floor<e.quantity-0.00005?' ('+amount(e.on_floor,e.unit,es)+(es?' aquí todavía, el resto salió':' still here, the rest left')+')':'')+' · '+(e.no_label_date?(es?'Sin fecha en la etiqueta':'No date on label'):(es?'etiqueta ':'label ')+day(e.label_date))+' · '+e.entered_by+' · '+when(e.entered_at);}
  function pallets(){
    ui.el('h2',ui.t('Pallets','Tarimas'),content);
    if(!data.pallets.length)line(content,'None yet.','Ninguna todavía.');
    for(const pallet of data.pallets){const card=ui.el('article',undefined,content);card.className='notice-item';card.dataset.palletCard=pallet.pallet_number;
      ui.el('h2',ui.t('Pallet '+pallet.pallet_number,'Tarima '+pallet.pallet_number),card);
      for(const e of pallet.lines){const row=ui.el('div',undefined,card);row.dataset.entryId=e.id;ui.el('p',ui.t(entryText(e),entryText(e,true)),row);
        if(!data.can_write)continue;
        const bar=()=>{const actions=ui.el('div',undefined,row);actions.className='notice-actions';return actions;};
        if(removing?.id!==e.id){const b=button(bar(),'Remove','Quitar');b.dataset.remove='';b.onclick=()=>{removing={id:e.id,reason:'',key:null};render();};continue;}
        const reason=field(row,'Why is this line removed?','¿Por qué se quita esta línea?');reason.maxLength=500;reason.value=removing.reason;reason.dataset.removeReason='';
        reason.oninput=()=>{removing.reason=reason.value;removing.key=null;};
        const actions=bar();const sure=button(actions,'Remove this line','Quitar esta línea',true);sure.dataset.removeConfirm='';
        sure.onclick=()=>{const why=removing.reason.trim();
          if(why.length<3){ui.notice(ui.t('Write in a few words why this line is removed. Nothing was changed.','Escribe en pocas palabras por qué se quita esta línea. No se cambió nada.'));return;}
          const holder=removing;return send(path+'/'+e.id+'/remove',{reason:why},holder,()=>{removing=null;hide();});};
        const keep=button(actions,'Keep it','Dejarla');keep.dataset.removeCancel='';keep.onclick=()=>{removing=null;render();};}}}

  function form(){
    if(!data.can_write)return;
    const waiting=data.products.filter(p=>p.ordered>0);if(!waiting.length)return;
    if(!draft){
      draft=blank();
      if(window.FLLayout)initialDraft={...draft};
    }
    const box=ui.el('section',undefined,content);box.className='panel';box.dataset.addForm='';
    ui.el('h2',ui.t('Add to a pallet','Agregar a una tarima'),box);
    const touch=()=>{draft.key=null;};
    const pallet=field(box,'Pallet number','Número de tarima');pallet.type='number';pallet.inputMode='numeric';pallet.min='1';pallet.max='99';pallet.step='1';pallet.value=draft.pallet;pallet.dataset.pallet='';
    pallet.oninput=()=>{draft.pallet=pallet.value;touch();};
    const select=field(box,'Product','Producto','select');select.dataset.product='';
    const first=ui.el('option',ui.t('Choose the product','Elige el producto'),select);first.value='';
    for(const p of waiting){const o=ui.el('option',p.name,select);o.value=String(p.product_id);}
    select.value=draft.product;
    const date=field(box,'Date on the pallet label','Fecha en la etiqueta de la tarima');date.type='date';date.max=plantToday();date.value=draft.date;date.disabled=draft.noDate;date.dataset.labelDate='';
    date.oninput=()=>{draft.date=date.value;touch();};
    const none=ui.el('label',undefined,box);none.className='check';const tick=ui.el('input',undefined,none);tick.type='checkbox';tick.checked=draft.noDate;tick.dataset.noDate='';
    ui.el('span',ui.t('No date on label','Sin fecha en la etiqueta'),none);
    tick.onchange=()=>{draft.noDate=tick.checked;if(draft.noDate)draft.date='';touch();render();};
    const chosen=()=>waiting.find(p=>String(p.product_id)===draft.product);
    const unit=chosen()?.unit;
    const count=field(box,unit==='lb'?'Pounds on the pallet':unit==='cases'?'Cases on the pallet':'How many on the pallet',unit==='lb'?'Libras en la tarima':unit==='cases'?'Cajas en la tarima':'Cuántos hay en la tarima');
    count.type='number';count.inputMode=unit==='lb'?'decimal':'numeric';count.min='0';count.step=unit==='lb'?'any':'1';count.dataset.quantity='';
    // A typed comma stays visible (the shared comma check turns the box to text); a redraw must not drop it.
    if(String(draft.quantity).includes(',')){count.type='text';count.dataset.flNumber='1';}
    count.value=draft.quantity;
    count.oninput=()=>{draft.quantity=count.value;touch();};
    select.onchange=()=>{draft.product=select.value;touch();render();};   // the count's label follows the product
    const actions=ui.el('div',undefined,box);actions.className='notice-actions';const save=button(actions,'Save','Guardar',true);save.dataset.save='';
    save.onclick=()=>{
      const p=chosen(),number=Number(draft.pallet),quantity=Number(draft.quantity);
      const stop=(en,es)=>ui.notice(ui.t(en+' Nothing was recorded.',es+' No se registró nada.'));
      if(!Number.isInteger(number)||number<1||number>99)return stop('Enter the pallet number, from 1 to 99.','Escribe el número de tarima, de 1 a 99.');
      if(!p)return stop('Choose the product.','Elige el producto.');
      if(!draft.noDate&&!draft.date)return stop('Enter the date written on the pallet label, or choose "No date on label".','Escribe la fecha de la etiqueta de la tarima, o elige "Sin fecha en la etiqueta".');
      if(String(draft.quantity).includes(','))return stop('Not saved. Use a point for decimals (12.5) and no comma for thousands (1000).','No se guardó. Usa punto para decimales (12.5) y no uses comas para miles (1000).');
      if(!(quantity>0))return stop('Enter how many are on the pallet.','Escribe cuántos hay en la tarima.');
      if(p.unit==='cases'&&!Number.isInteger(quantity))return stop('Enter whole cases, with no decimals.','Escribe cajas completas, sin decimales.');
      const holder=draft;
      return send(path,{pallet_number:number,product_id:p.product_id,label_date:draft.noDate?null:draft.date,no_label_date:draft.noDate,quantity,unit:p.unit,case_size_lb:p.case_size_lb??null},holder,()=>{
        draft=null;ui.notice(ui.t('Saved: pallet '+number+' · '+p.name+' · '+amount(quantity,p.unit),'Guardado: tarima '+number+' · '+p.name+' · '+amount(quantity,p.unit,true)),'good');});};}

  function shipped(){
    if(!(data.shipped||[]).length)return;
    const box=ui.el('details',undefined,content);box.className='panel';box.dataset.shipped='';ui.el('summary',ui.t('Left with a shipment: '+data.shipped.length,'Salieron con un envío: '+data.shipped.length),box);
    ui.el('p',ui.t('These pallet lines were entered before the last shipment of this order. They no longer count.','Estas líneas de tarima se registraron antes del último envío de este pedido. Ya no cuentan.'),box);
    const ul=ui.el('ul',undefined,box);
    for(const e of data.shipped)ui.el('li',ui.t('Pallet '+e.pallet_number+' · '+entryText(e),'Tarima '+e.pallet_number+' · '+entryText(e,true)),ul);}
  function removed(){
    if(!data.removed.length)return;
    const box=ui.el('details',undefined,content);box.className='panel';box.dataset.removed='';ui.el('summary',ui.t('Removed lines: '+data.removed.length,'Líneas quitadas: '+data.removed.length),box);
    const ul=ui.el('ul',undefined,box);
    for(const e of data.removed)ui.el('li',ui.t('Pallet '+e.pallet_number+' · '+entryText(e)+' — removed by '+e.removed_by+' · '+when(e.removed_at)+': '+e.reason,
      'Tarima '+e.pallet_number+' · '+entryText(e,true)+' — quitada por '+e.removed_by+' · '+when(e.removed_at)+': '+e.reason),ul);}

  function render(){content.replaceChildren();
    if(!orderId){ui.el('p',ui.t('Open this page from an order: the order page and the Ready orders check have a "Pallets" link.','Abre esta página desde un pedido: la página del pedido y la revisión de pedidos listos tienen un enlace "Tarimas".'),content);return;}
    if(!data)return;
    if(!data.available){ui.el('p',ui.t(data.message,data.message_es),content);return;}
    const o=data.order;
    const title=ui.el('h2',o.customer+(o.ship_date?' · '+day(o.ship_date):''),content);title.dataset.order=o.id;
    line(content,o.order_number+(o.customer_po?' · PO '+o.customer_po:''),o.order_number+(o.customer_po?' · PO '+o.customer_po:''));
    const bar=ui.el('div',undefined,content);bar.className='notice-actions';const refresh=button(bar,'Refresh','Actualizar');refresh.onclick=load;
    const home=ui.el('a',ui.t('Back to the dashboard','Volver al panel'),bar);home.href='index.html';home.className='nav-button';home.dataset.flDashboard='';
    if(o.state!=='open'){const p=ui.el('p',ui.t('This order is closed or cancelled. Pallets can only be looked at.','Este pedido está cerrado o cancelado. Las tarimas solo se pueden ver.'),content);p.className='notice';p.dataset.readOnly='';}
    else if(!data.can_write){const p=ui.el('p',ui.t('Arturo or Michael enter the pallets. You can look.','Arturo o Michael registran las tarimas. Tú puedes ver.'),content);p.className='notice';p.dataset.readOnly='';}
    comparison();goingShort();office();papers();billOfLading();pallets();form();shipped();removed();
    if(saving===person)lock();}   // any redraw while an entry is on its way (a language switch) stays locked
  async function load(){if(!orderId||saving===person)return;const mine=++revision;
    try{const r=await ui.request(path);if(mine!==revision)return;data=r;hide();render();}
    catch(error){if(mine===revision){data=null;render();ui.failure(error);}}}
  function forget(){draft=null;removing=null;short={note:'',key:null};asIs={note:'',key:null};bill=noBill();slipBusy=false;}
  function switched(){revision++;person++;data=null;forget();render();load();}
  window.addEventListener('ledger-language',render);window.addEventListener('ledger-auth',switched);
  window.addEventListener('ledger-signout',()=>{revision++;person++;data=null;forget();render();});
  if(window.FLPersonSelect&&typeof window.FLPersonSelect.on==='function')window.FLPersonSelect.on(switched);
  render();ui.ready.then(on=>{if(on)load();}).catch(()=>{});
})();
