/* Routes and request shapes only. FL validates quantities, conversions and permissions. */
(function(root){
  'use strict';
  const actions=[
    ['create_order','Create order','Crear pedido'],
    ['create_customer','New customer','Cliente nuevo'],
    ['add_order_lines','Add order lines','Agregar líneas'],
    ['update_order_line','Update order line','Modificar línea'],
    ['cancel_order_line','Cancel order line','Cancelar línea'],
    ['correct_shipped_quantity','Correct a quantity after shipping','Corregir cantidad después del envío'],
    ['update_order_header','Update order header','Modificar encabezado'],
    ['update_order_status','Update order status','Cambiar estado'],
    ['mark_order_ready','Ready to ship and note','Listo para enviar y nota'],
    ['close_order','Close order','Cerrar pedido'],
    ['cancel_order','Cancel order','Cancelar pedido'],
    ['cancel_duplicate','Cancel as duplicate','Cancelar como duplicado'],
    ['reopen_order','Reopen order','Reabrir pedido'],
    ['create_expected_receipt','Create expected delivery','Crear entrega esperada'],
    ['update_expected_receipt','Update expected delivery','Modificar entrega esperada'],
    ['cancel_expected_receipt','Cancel expected delivery','Cancelar entrega esperada'],
    ['approve_so','Approve extracted customer PO','Aprobar PO de cliente extraída'],
    ['approve_er','Approve extracted supplier document','Aprobar documento de proveedor extraído']
  ];
  const permission=action=>({approve_so:'create_order',approve_er:'create_expected_receipt',cancel_duplicate:'cancel_order'}[action]||action);
  const permitted=(grants,on)=>on===true?actions.filter(([a])=>grants?.[permission(a)]===true):[];
  const id=value=>{if(!Number.isSafeInteger(Number(value))||Number(value)<=0)throw Error('No record is selected. Choose a record from the list. / No hay un registro seleccionado. Busca y elige un resultado de la lista.');return Number(value);};
  function build(action,v){
    const body={client_source:'dashboard'},copy=names=>names.forEach(k=>{if(v[k]!==undefined&&v[k]!=='')body[k]=v[k];});
    let path,prefix='ORD',order;
    if(['add_order_lines','update_order_line','cancel_order_line','correct_shipped_quantity','update_order_header','update_order_status','mark_order_ready','close_order','cancel_order','cancel_duplicate','reopen_order'].includes(action))order='/sales/orders/'+id(v.order_id);
    if(action==='create_customer'){path='/customers/prepare';prefix='CUS';body.name=v.name;copy(['contact_name','email','phone','address','notes','notes_es']);}
    if(action==='create_order'){path='/sales/orders/prepare';body.customer_id=id(v.customer_id);body.customer_po=v.no_po?null:(v.customer_po||null);copy(['requested_ship_date','order_date','notes','notes_es']);body.lines=v.lines;}
    if(action==='add_order_lines'){path=order+'/lines/prepare';body.lines=v.lines;}
    if(action==='update_order_line'){path=order+'/lines/'+id(v.line_id)+'/update/prepare';copy(['quantity_lb','unit_price','reason']);if(typeof body.reason==='string'){body.reason=body.reason.trim();if(!body.reason)delete body.reason;}}
    if(action==='cancel_order_line'){path=order+'/lines/'+id(v.line_id)+'/cancel/prepare';body.reason=typeof v.reason==='string'?v.reason.trim():v.reason;}
    // A line that already shipped: Luz or Michael, with the paperwork photo and a typed reason (FL checks all three).
    if(action==='correct_shipped_quantity'){path=order+'/lines/'+id(v.line_id)+'/correct-shipped/prepare';copy(['quantity_lb','attachment_id']);body.reason=typeof v.reason==='string'?v.reason.trim():v.reason;}
    if(action==='update_order_header'){
      // Only fields the person changed are sent: an untouched field is left alone, a cleared one goes as null
      // (FL saves it as empty). Without the loaded values (API callers) every given field is sent, as before.
      path=order+'/header/prepare';const loaded=v.loaded,text=value=>typeof value==='string'?value.replace(/\r\n?/g,'\n').trim():value;
      const next={customer_po:v.no_po?null:(text(v.customer_po)||null)};for(const k of ['requested_ship_date','notes','notes_es'])if(v[k]!==undefined)next[k]=text(v[k])||null;
      const before=loaded&&{...loaded,customer_po:loaded.no_po?null:loaded.customer_po};
      for(const [k,value] of Object.entries(next))if(!before||value!==(text(before[k])||null))body[k]=value;
      if(v.customer_id)body.customer_id=id(v.customer_id);
      if(loaded&&Object.keys(body).length===1)throw Error('Nothing was changed. Edit a field before saving or leave the form. / El pedido sigue igual. Cambia un campo para guardar o sal del formulario.');
    }
    if(action==='update_order_status'){path=order+'/status/prepare';body.status=v.status;}
    if(action==='mark_order_ready'){path=order+'/ready/prepare';body.ready=Boolean(v.ready);body.note=v.note||null;}
    // Cancel as duplicate is the ordinary cancel_order ticket with the reason fixed and the original required.
    if(action==='cancel_duplicate'){path=order+'/cancel/prepare';body.reason='duplicate';body.related_so_id=id(v.related_so_id);if(v.note)body.note=v.note;}
    if(['close_order','cancel_order','reopen_order'].includes(action)){path=order+'/'+({close_order:'close',cancel_order:'cancel',reopen_order:'reopen'}[action])+'/prepare';copy(['reason','note']);if(v.related_so_id)body.related_so_id=id(v.related_so_id);}
    if(action.includes('expected_receipt')){
      prefix='ER';
      if(action==='create_expected_receipt'){path='/expected-receipts/prepare';body.product_id=id(v.product_id);body.supplier_id=id(v.supplier_id);copy(['expected_qty','expected_date','reference_number','notes','oats_kind']);}
      else {path='/expected-receipts/'+id(v.expected_receipt_id)+(action==='cancel_expected_receipt'?'/cancel/prepare':'/update/prepare');if(action==='update_expected_receipt'){copy(['expected_qty','status','oats_kind']);for(const k of ['expected_date','reference_number','notes'])if(v[k]!==undefined)body[k]=v[k]||null;}}
    }
    if(action==='approve_so'){path='/sales/orders/extract/approve/prepare';body.document_id=id(v.document_id);body.customer_id=id(v.customer_id);body.customer_po=v.customer_po;body.lines=v.lines;copy(['order_date','requested_ship_date','notes']);}
    if(action==='approve_er'){prefix='ER';path='/expected-receipts/extract/approve/prepare';body.document_id=id(v.document_id);body.supplier_id=id(v.supplier_id);body.lines=v.lines;copy(['reference_number','expected_date','oats_kind']);}
    if(!path)throw Error('This action is unavailable. Refresh Office and choose the action again. / Esta acción no está disponible. Actualiza Oficina y vuelve a elegir la acción.');
    return {path,body,prefix};
  }
  function resolvedLine(result,product,quantity,unit,extras={}){
    const d=result?.draft;
    if(result?.outcome!=='match'||!d||d.product_id!==product||!Number.isFinite(d.quantity)||!['lb','cases','bags','boxes','each'].includes(d.unit))throw Error(result?.ask||result?.note||'The unit is unclear. Select the unit printed on the order. / La unidad no está clara. Elige la unidad que aparece en el pedido.');
    if(unit!=='pouches'&&(d.quantity!==quantity||d.unit!==unit))throw Error('The quantity or unit differs from your entry. Check both against the order and enter them again. / La cantidad o la unidad no coincide con lo escrito. Revisa ambas en el pedido y vuelve a ingresarlas.');
    return {...d,...extras};
  }
  function customerChoice(value){
    const customer=value?.customer||value;
    const customerId=customer?.id??customer?.customer_id;
    if(!Number.isSafeInteger(customerId)||customerId<=0||typeof customer?.name!=='string'||!customer.name.trim())return null;
    return {id:customerId,name:customer.name,label:customer.name,...(typeof customer.active==='boolean'?{active:customer.active}:{})};
  }
  function existingCustomer(result){
    const detail=result?.detail||result;
    return customerChoice(detail?.existing_customer||(detail?.blockers||[]).find(b=>b.code==='CUSTOMER_ALREADY_EXISTS')?.existing_customer);
  }
  function productChoices(rows){
    return rows.filter(Boolean).map((item,index)=>({item,index})).sort((a,b)=>Number(a.item.kosher_tier==='extra_kosher')-Number(b.item.kosher_tier==='extra_kosher')||a.index-b.index).map(({item})=>item);
  }
  function expectedPounds(cases,caseSize){
    if(!Number.isFinite(cases)||cases<=0||!Number.isFinite(caseSize)||caseSize<=0)throw Error('Enter cases and lb per case / Ingresa cajones y lb por cajón');
    const pounds=cases*caseSize;
    if(!Number.isFinite(pounds)||pounds<=0)throw Error('Enter a valid expected weight / Ingresa un peso esperado válido');
    return Number(pounds.toFixed(6));
  }
  // Exact order code typed (any case, outer spaces ignored) and exactly one result carries it.
  // Customer PO and partial codes never auto-select (row 262: a partial name never auto-selects).
  function exactOrder(rows,query){
    const typed=String(query??'').trim().toUpperCase();if(!typed)return null;
    const hits=(rows||[]).filter(row=>row&&String(row.order_number??'').trim().toUpperCase()===typed);
    return hits.length===1?hits[0]:null;
  }
  // Lines whose ordered quantity can be corrected after shipping: products with shipped pounds, not cancelled.
  const shippedPounds=line=>Number(line?.readiness?.shipped_effective_lb??line?.shipped_lb??line?.quantity_shipped_lb??0)||0;
  // Lowering a line to exactly what shipped drops the rest, so FL asks why (compared to 4 decimals, as FL keeps pounds).
  const dropsRest=(line,pounds)=>{const four=n=>Math.round(Number(n)*10000),sent=four(shippedPounds(line));return !!line&&pounds!==''&&pounds!=null&&line.unit!=='each'&&!line.is_service&&sent>0&&four(pounds)===sent&&sent<four(line.quantity_lb);};
  const shippedLines=lines=>(lines||[]).filter(line=>line&&line.line_status!=='cancelled'&&!line.is_service&&line.unit!=='each'&&shippedPounds(line)>0);
  const duplicateNote=code=>'Duplicate of '+code;
  // What blocks the one Confirm button, from FL's read-only duplicate-check facts.
  function duplicateBlockers(check,original){
    const out=[];
    if(!check)return [{code:'LOADING',message:'Loading the order.'}];
    for(const b of check.blockers||[])out.push(b);
    if(!original)out.push({code:'ORIGINAL_REQUIRED',message:'Choose the original order that stays.'});
    else for(const p of original.problems||[])if(p.blocks)out.push(p);
    return out;
  }
  // Card B11: when FL says Ready comes from the pallets (migration 130), the Ready form shows the state as
  // words with a Pallets link. The box stays only for a tick made by hand before the rule, to take it off.
  // `order` is the answer of GET /sales/orders/{id}.
  // Card B27: the order's one status comes from FL with its words (`order_status: {code, en, es}`). This page
  // prints them and keeps no status words of its own.
  function statusWords(order){
    const s=order&&order.order_status;
    return s&&s.en?[s.en,s.es||s.en]:['Status not loaded','Estado no cargado'];
  }
  function readyView(order){
    const on=Boolean(order&&order.ready_from_pallets),ready=Boolean(order&&(order.ready??order.floor_ready)),source=order&&order.ready_source||null;
    const code=order&&order.order_status?order.order_status.code:null,status=statusWords(order);
    // An open order with every line shipped in full reads Shipped: there is nothing to mark Ready, so no box.
    if(order&&order.state==='open'&&code==='shipped')return {byPallets:on,showBox:false,ready,link:null,
      words:[status[0]+'. Nothing is left to ship on this order, so it cannot be marked Ready.',status[1]+'. No queda nada por enviar en este pedido, así que no se puede marcar como listo.']};
    if(!on)return {byPallets:false,showBox:true,ready,words:null,link:null};
    if(ready&&!source)return {byPallets:true,showBox:true,ready,link:null,
      words:['This Ready was ticked by hand before Ready came from the pallets. Untick it to take it off. It cannot be ticked again by hand.','Este Listo se marcó a mano antes de que Listo viniera de las tarimas. Quita la marca para retirarlo. No se puede volver a marcar a mano.']};
    // Card B65: "Ready short" waits for the office; nothing can be printed until "Ship as it is" is chosen on the Pallets page.
    const chosen=order&&order.short_approval;
    const words=source==='pallets_short'&&order.short_waiting?[status[0]+'. Nothing can be printed until Luz or Michael chooses "Ship as it is" on the Pallets page.',status[1]+'. No se puede imprimir nada hasta que Luz o Michael elijan "Enviar como está" en la página de Tarimas.']
      :source==='pallets_short'&&chosen?[status[0]+' (chosen by '+(chosen.by||'the office')+'). The papers can be printed.',status[1]+' (elegido por '+(chosen.by||'la oficina')+'). Los papeles se pueden imprimir.']
      :source==='pallets_short'&&order.short_at_door?['Ready to ship. Going out short, corrected at the door. No office step is needed.','Listo para enviar. Sale incompleto, corregido en la puerta. No hace falta ningún paso de la oficina.']
      :source==='pallets_short'?[status[0]+' (confirmed on the Pallets page).',status[1]+' (confirmado en la página de Tarimas).']
      :ready?[status[0]+': the pallets match the order.',status[1]+': las tarimas coinciden con el pedido.']
      :['Not ready. Ready is set from the pallets: open Pallets for this order and enter what is on each pallet.','No está listo. Listo se marca desde las tarimas: abre Tarimas en este pedido y registra lo que hay en cada tarima.'];
    return {byPallets:true,showBox:false,ready,words,link:order.state==='open'?'pallets.html?order='+encodeURIComponent(order.order_id):null};
  }
  const api={statusWords,readyView,actions,shippedLines,shippedPounds,dropsRest,permission,permitted,build,exactOrder,duplicateNote,duplicateBlockers,resolvedLine,customerChoice,existingCustomer,productChoices,expectedPounds};
  if(typeof module!=='undefined')module.exports=api;root.FLOffice=api;
})(typeof window==='undefined'?globalThis:window);
