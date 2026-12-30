/* Presentation and transport only. FL owns permissions, validation and posting. */
(function(root){
  'use strict';
  const label = (en,es) => root.FLLayout ? root.FLLayout.t(en,es) : en+' / '+es;
  const esc = value => String(value ?? '').replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
  const text = (value,lang) => typeof value==='string'?value:(lang==='es'&&value?.message_es)||value?.message||value?.error_code||value?.code||'';
  function errorText(result,lang){const d=result?.detail||result;if(Array.isArray(d))return d.map(e=>text(e,lang)||e.msg).join('\n');return [text(d,lang),...(d?.blockers||[]).map(b=>text(b,lang))].filter(Boolean).join('\n')||label('FL gave no reason. If you were recording something, look for a receipt before trying again.','FL no dio el motivo. Si estabas registrando algo, busca un recibo antes de volver a intentarlo.');}
  function recorded(result){return typeof result?.receipt_number==='string' && result.receipt_number.trim().length>0 && result.success!==false && result.posted!==false && !result.held && !['awaiting_approval','rejected','prepared'].includes(result.status||result.ticket_status);}
  function receiveLotCodes(receipt={}){
    if(receipt.action!=='receive'&&!/^RCV-/.test(receipt.receipt_number||''))return [];
    const values=[receipt,receipt.response||{},...(receipt.lots||[]),...(receipt.transactions||[]).flatMap(txn=>txn.lines||[])];
    const codes=values.map(value=>value.lot_code).filter(value=>typeof value==='string'&&value.trim()).map(value=>value.trim());
    return [...new Set(codes)];
  }
  function receiveLotHtml(receipt){
    const codes=receiveLotCodes(receipt);if(!codes.length)return '';
    return '<section class="receive-lot-tag"><p class="receive-lot-label" data-en="CNS lot code" data-es="Código de lote CNS">'+(api.lang==='es'?'Código de lote CNS':'CNS lot code')+'</p>'+codes.map(code=>'<p class="receive-lot-code">'+esc(code)+'</p>').join('')+'<p data-en="Write this on the pallet tag" data-es="Escribe esto en la etiqueta del pallet">'+(api.lang==='es'?'Escribe esto en la etiqueta del pallet':'Write this on the pallet tag')+'</p></section>';
  }
  // XR identifies the decision. A resolve response's receipt_number is its SOURCE posting.
  // Rejection can record an XR while posted=false / ticket_status=rejected for the held stock.
  function decisionOutcome(action,result){
    const receipt=result?.resolution_receipt_number;
    if(typeof receipt!=='string'||!/^XR-\d{6}-\d{3,}$/.test(receipt)||result.success===false||result.held)return {tone:'bad'};
    let status;
    if(action==='approve'){if(!recorded(result))return {tone:'bad'};status='approved';}
    else if(action==='reject'){if(!result.rejected)return {tone:'bad'};status='declined';}
    else if(action==='resolve')status=['resolved','waived'].includes(result.status)?result.status:['open','escalated'].includes(result.status)?'still_open':null;
    if(!status)return {tone:'bad'};
    const postingReceipt=action==='approve'?result.receipt_number:result.resolution_posting_receipt_number;
    return {tone:'good',receipt,status,...(typeof postingReceipt==='string'&&postingReceipt.trim()?{postingReceipt}:{})};
  }
  // FL's actor-specific allowed_actions is authoritative; absent/empty means no controls.
  function resolutionChoices(item){
    return Array.isArray(item?.allowed_actions)?item.allowed_actions.map(action=>({approve:'approved',reject:'declined'}[action]||action)):[];
  }
  // Owner approve: note optional (blank is omitted). Reject, write-off and the rest need one.
  function decisionRequest(kind,note,extra={}){
    const text=String(note??'').trim();
    // 113: the owner's approval carries who is pressing, when the form asked for it.
    const press={...(extra.pressed_by?{pressed_by:extra.pressed_by}:{}),...(extra.go_ahead_words?{go_ahead_words:extra.go_ahead_words}:{})};
    if(kind==='approved')return {action:'approve',body:{...(text?{note:text}:{}),...press}};
    if(kind==='declined')return {action:'reject',body:{resolution_kind:'declined',note:text}};
    return {action:'resolve',body:{resolution_kind:kind,note:text,...extra}};
  }
  const noteRequired=kind=>!['approved','identified'].includes(kind);
  // Card 03.3 (B10): a counted shortage is a count correction, so its note is the person's own words (5 characters or more).
  const ownWordsMin=kind=>kind==='counted'?5:0;
  function voidChoices(receipt,enabled){
    return enabled===true?(receipt?.transactions||[]).filter(t=>Number.isInteger(t.id)&&t.allowed_actions?.includes('void')):[];
  }
  // Void warning (issues 463, 465): one link per entry that still uses the stock. The words are FL's.
  function voidLaterItems(warning){
    return (warning?.entries||[]).filter(e=>e&&typeof e.receipt_number==='string'&&e.receipt_number).map(e=>({text:e.receipt_number,href:'receipt.html?number='+encodeURIComponent(e.receipt_number)}));
  }
  function voidLaterLinks(parent,warning){
    const items=voidLaterItems(warning);
    if(!items.length)return null;
    const line=api.el('p',api.t('Open: ','Abrir: '),parent);line.className='notice';line.dataset.voidLaterLinks='';
    items.forEach((item,i)=>{if(i)line.append(' · ');const a=api.el('a',item.text,line);a.href=item.href;a.target='_blank';a.rel='noopener';});
    return line;
  }
  function voidRequest(transactionId,note=''){
    if(!Number.isInteger(transactionId)||transactionId<=0)throw Error(label('The entry number is invalid. Check it on the receipt.','El número de entrada no es válido. Revísalo en el recibo.'));
    return {path:'/void/'+transactionId+'/prepare',body:{reason:'data_entry_error',client_source:'dashboard',...(note.trim()?{note:note.trim()}:{})}};
  }
  function receiptState(receipt){
    if(receipt?.status!=='committed')return {tone:'bad',state:'not_recorded'};
    const txns=receipt.transactions||[],voided=txns.filter(t=>t.effective_status==='voided').length;
    const voidReceipt=receipt.void_receipt_number||txns.map(t=>t.void_receipt_number).find(Boolean)||null;
    if(receipt.effective_status==='voided'||(txns.length&&voided===txns.length))return {tone:'voided',state:'voided',voidReceipt};
    if(receipt.effective_status==='partially_voided'||voided)return {tone:'voided',state:'partly_voided',voidReceipt};
    return {tone:'good',state:'recorded'};
  }
  const TIMEOUT=['No answer from FL within 20 seconds — this is NOT confirmed. Press Record again to check: it reuses the same ticket and cannot record twice.','FL no respondió en 20 segundos — esto NO está confirmado. Presiona Registrar otra vez para verificar: usa el mismo ticket y no puede registrarse dos veces.'];
  const OFFLINE=['Could not reach FL — this is NOT confirmed. Check the connection, then press Record again (same ticket).','No se pudo contactar a FL — esto NO está confirmado. Revisa la conexión y presiona Registrar otra vez (mismo ticket).'];
  function transportText(error,lang){const pick=pair=>pair[lang==='es'?1:0];if(error?.name==='AbortError')return pick(TIMEOUT);if(error instanceof TypeError)return pick(OFFLINE);return null;}
  function groups(rows){const map=new Map();[...rows].sort((a,b)=>Number(!!b.overdue)-Number(!!a.overdue)||String(a.due_at||'z').localeCompare(String(b.due_at||'z'))||a.id-b.id).forEach(r=>{if(!map.has(r.kind))map.set(r.kind,[]);map.get(r.kind).push(r);});return [...map];}
  const formatNumber=value=>Number.isFinite(Number(value))?new Intl.NumberFormat('en-US',{maximumFractionDigits:2}).format(Number(value)):String(value??'');
  const exceptionNames={UNIDENTIFIED_LOT:['Unidentified lot','Lote sin identificar'],PRE_MAKE_ADJUST:['Adjustment before a make','Ajuste antes de una producción'],KOSHER_OVERRIDE:['Kosher override','Excepción kosher'],KOSHER_OATS_HOLD:['On hold: wrong oats','Retenido: avena equivocada'],LOT_REHOLD:['Back on hold (owner)','Retenido de nuevo (dueño)'],WRONG_LOT_HOLD:['On hold: wrong-lot correction','Retenido: corrección de lote'],RECEIVE_PHOTO_MISSING:['Delivery photo missing','Falta la foto de la entrega'],SHORTAGE:['Stock shortage','Faltante de inventario'],NEGATIVE_BALANCE:['Negative stock balance','Saldo de inventario negativo'],LARGE_CORRECTION:['Large correction — owner review','Corrección grande — revisión del dueño'],KOSHER_ATTESTATION:['Kosher approval','Aprobación kosher'],LATE_ENTRY:['Late entry','Registro tardío'],SHIPMENT_PROOF_MISSING:['Shipment photo missing','Falta foto del envío'],BOL_PHOTO_MISSING:['BOL photo missing','Falta foto BOL'],ASSISTANT_OFFLINE:['Assistant offline','Asistente sin conexión'],NO_SIGNED_COPY:['Shipped with no signed copy','Enviado sin copia firmada'],WRONG_LOT_REVIEW:['Wrong-lot correction to review','Corrección de lote por revisar']};
  function exceptionLabel(kind,lang='en'){return exceptionNames[kind]?.[lang==='es'?1:0]||codeText(kind,lang);}
  function exceptionQueue(rows){
    const unresolved=item=>['open','escalated'].includes(item.status),overdue=item=>unresolved(item)&&!!item.overdue;
    const time=value=>Date.parse(value)||0;
    return [...rows].sort((a,b)=>Number(unresolved(b))-Number(unresolved(a))
      ||Number(overdue(b))-Number(overdue(a))
      ||(overdue(a)&&overdue(b)?time(a.due_at)-time(b.due_at):0)
      ||Number(openingStock(a))-Number(openingStock(b))
      ||time(b.opened_at||b.created_at)-time(a.opened_at||a.created_at)||b.id-a.id);
  }
  function openingStock(item){return item.is_opening_stock===true;}
  function dataHtml(value){
    if(value===null||value===undefined)return '—';
    if(Array.isArray(value))return value.length?'<ul>'+value.map(v=>'<li>'+dataHtml(v)+'</li>').join('')+'</ul>':'—';
    if(typeof value==='object')return '<dl>'+Object.entries(value).filter(([k])=>!['ticket','payload_hash','key_hash','session_token'].includes(k)).map(([k,v])=>'<dt>'+esc(k.replaceAll('_',' '))+'</dt><dd>'+dataHtml(v)+'</dd>').join('')+'</dl>';
    return esc(typeof value==='number'?formatNumber(value):value);
  }
  const labels={
    driver_bol_reference:['Driver’s BOL number','Número del BOL del conductor'],
    driver_bol_photo:['Driver’s BOL photo','Foto del BOL del conductor'],
    paper_type:['Shipping paper','Documento de envío'],shipping_reference:['Document reference','Referencia del documento'],
    draft:['Reviewed draft','Borrador revisado'],response:['FL result','Resultado FL'],type:['Entry type','Tipo de entrada'],effective_status:['Effective status','Estado efectivo'],confirmed_by:['Confirmed by','Confirmado con'],lot_confirmations:['Lot confirmations','Confirmaciones de lote'],method:['Confirmation method','Método de confirmación'],value:['Entered code','Código ingresado'],previous_supplier_lot_code:['Previous supplier lot','Lote de proveedor anterior'],exception_id:['Exception #','Excepción #'],product_name:['Product','Producto'],product:['Product','Producto'],source_product:['Bulk batch','Lote a granel'],target_product:['Packed product','Producto empacado'],supplier:['Supplier','Proveedor'],supplier_name:['Supplier','Proveedor'],shipper_name:['Supplier','Proveedor'],supplier_lot_code:['Supplier lot','Lote del proveedor'],supplier_lots:['Supplier lots (stock is pooled)','Lotes del proveedor (inventario mezclado)'],no_supplier_lot:['No supplier lot number found','No se encontró número de lote del proveedor'],lot_code:['Lot','Lote'],output_lot_code:['Output lot','Lote de salida'],bol_reference:['BOL','BOL'],cases:['Cases','Cajones'],cases_received:['Cases','Cajones'],case_size_lb:['lb per case','lb por cajón'],case_weight_lb:['lb per case','lb por cajón'],quantity:['Quantity','Cantidad'],quantity_lb:['lb','lb'],total_lb:['Total lb','Total lb'],total_output_lb:['Output lb','Producción lb'],weighed_output_lb:['Weighed output lb','Peso de salida lb'],standard_output_lb:['Standard lb (pans × pan lb)','Peso estándar en lb (bandejas × lb por bandeja)'],weighed_difference_pct:['Weighed vs standard %','Pesado vs estándar %'],batches:['Batches','Lotes de producción'],delta_lb:['Change (lb)','Cambio (lb)'],current_balance_lb:['FL balance (lb)','Saldo FL (lb)'],new_balance_lb:['Resulting balance (lb)','Saldo resultante (lb)'],reason:['Reason','Motivo'],reason_code:['Reason','Motivo'],note:['Note','Nota'],notes:['Notes','Notas'],happened_at:['Happened','Ocurrió'],entered_at:['Recorded','Registrado'],actor:['Entered by','Ingresado por'],prepared_by:['Prepared by','Preparado por'],name:['Name','Nombre'],role:['Role','Rol'],ingredients:['Ingredients','Ingredientes'],ingredient_name:['Ingredient','Ingrediente'],substitute_name:['Substitute','Sustituto'],substitutions:['Substitutions','Sustituciones'],input_plan:['Lots to consume','Lotes a consumir'],lines:['Lines','Líneas'],needed_lb:['Needed lb','lb necesarios'],available_lb:['Available lb','lb disponibles'],short_lb:['Short lb','lb faltantes'],shortages:['Shortages','Faltantes'],customer:['Customer','Cliente'],order:['Order','Pedido'],photo:['Photo','Foto'],identity_status:['Lot identity','Identidad del lote'],identify_by:['Identify by','Identificar antes de'],message:['FL message','Mensaje FL'],message_es:['Mensaje FL','Mensaje FL'],kosher_tier:['Kosher tier','Nivel kosher'],kosher_label:['Kosher label','Etiqueta kosher'],production_warning:['Production warning','Advertencia de producción'],balance_warning:['Balance warning','Advertencia de saldo'],correction_review:['Correction review','Revisión de corrección'],photo_required:['Photo required','Foto requerida'],action:['Action','Acción'],counted_lb:['Counted lb','lb contadas'],resolution_kind:['Resolution','Resolución'],receipt_number:['Receipt #','Recibo #'],resolution_receipt_number:['Decision receipt #','Recibo de decisión #'],resolution_posting_receipt_number:['Correction receipt #','Recibo de corrección #'],source_receipt_number:['Source receipt #','Recibo de origen #'],void_receipt_number:['Void receipt #','Recibo de anulación #'],status:['Status','Estado'],transactions:['Ledger entries','Entradas'],lots:['Lots','Lotes'],shipment:['Shipment','Envío'],proof_status:['Shipment proof','Prueba de envío'],no_signed_copy_note:['No signed copy: what happened','Sin copia firmada: qué pasó'],proof_due_at:['Photo due','Fecha límite de foto']
  };
  Object.assign(labels,{move:['Wrong-lot move','Movimiento entre lotes'],restored_lot_id:['Lot FL charged','Lote que FL descontó'],restored_lot_code:['Lot FL charged','Lote que FL descontó'],used_lot_id:['Lot really used','Lote usado realmente'],used_lot_code:['Lot really used','Lote usado realmente'],restored_before_lb:['Restored lot before (lb)','Lote restaurado antes (lb)'],restored_after_lb:['Restored lot after (lb)','Lote restaurado después (lb)'],used_before_lb:['Used lot before (lb)','Lote usado antes (lb)'],used_after_lb:['Used lot after (lb)','Lote usado después (lb)'],contact_name:['Contact name','Contacto'],email:['Email','Correo'],phone:['Phone','Teléfono'],address:['Address','Dirección'],transaction_id:["Entry #","Entrada #"],voided_transaction_id:["Voided entry #","Entrada anulada #"],"summary": ["Summary", "Resumen"], "summary_es": ["Resumen", "Resumen"], "customer_po": ["Customer PO", "PO del cliente"], "customer_po_status": ["PO status", "Estado PO"], "order_number": ["Order number", "Número de pedido"], "order_number_provisional": ["Provisional order number", "Número provisional del pedido"], "requested_ship_date": ["Ship by", "Enviar antes de"], "order_date": ["Order date", "Fecha del pedido"], "unit": ["Unit", "Unidad"], "unit_price": ["Price per unit", "Precio por unidad"], "amount": ["Line total", "Total de línea"], "total": ["Order total", "Total del pedido"], "lines_added": ["Lines added", "Líneas agregadas"], "expected_receipt": ["Purchase order", "Pedido de compra"], "expected_receipts": ["Purchase orders", "Pedidos de compra"], "created": ["Purchase orders", "Pedidos de compra"], "expected_qty": ["Expected lb", "lb esperadas"], "expected_qty_lb": ["Expected lb", "lb esperadas"], "expected_date": ["Expected date", "Fecha esperada"], "reference_number": ["Reference", "Referencia"], "customer_description": ["Customer description", "Descripción del cliente"], "vendor_description": ["Vendor description", "Descripción del proveedor"], "is_service": ["Service line", "Línea de servicio"], "state": ["Order state", "Estado del pedido"], "warnings": ["FL warnings", "Advertencias FL"]});
  // 113: how an owner-only button was pressed, as FL stored it. Plain text; callers never insert it as HTML.
  // `heldAgain` names the button for a batch put back on hold, which can carry two presses.
  function pressText(press,lang='en',heldAgain=false){const es=lang==='es',label=(heldAgain?(es?'Vuelta a retener: ':'Put back on hold: '):'')+(es?press.label_es:press.label);
    if(!press.recorded)return (es?'Cómo se presionó el botón: ':'How the button was pressed: ')+label;
    const words=press.go_ahead_words;return label+(es?' el ':' on ')+plantTime(press.pressed_at,lang)+'.'+(!words?'':press.words_are_summary?' '+words:(es?' Palabras de Michael: “':' Michael’s words: “')+words+'”');}
  function plantTime(value,lang='en'){return value?new Date(value).toLocaleString(lang==='es'?'es-US':'en-US',{timeZone:'America/New_York',year:'numeric',month:'short',day:'numeric',hour:'numeric',minute:'2-digit',timeZoneName:'short'}):'—';}
  function autoSubstitutionsHtml(items){
    return (items||[]).filter(item=>item.message_en&&item.message_es).map(item=>'<p class="auto-substitution" role="status" data-en="'+esc(item.message_en)+'" data-es="'+esc(item.message_es)+'">'+esc(api.lang==='es'?item.message_es:item.message_en)+'</p>').join('');
  }
  const codeFields=new Set(['paper_type','reason','reason_code','identity_status','status','effective_status','proof_status','role','method','action','resolution_kind','type','photo','state','customer_po_status','unit']);
  const correctionReasons=[['physical_count','Physical count','Conteo físico'],['missing_receipt','Missing receipt','Recepción no registrada'],['missing_production','Missing production','Producción no registrada'],['wrong_lot','Wrong lot used','Lote equivocado'],['damage_disposal','Damage/disposal','Daño o desecho'],['unrecorded_usage','Unrecorded usage','Uso no registrado'],['data_entry_error','Data-entry error','Error de captura'],['unknown','Unknown','Desconocido'],
    // Migration 096 (owner, 2026-11-18): where the stock went when an adjustment REMOVES it. One pick.
    ['shipped_unrecorded','Shipped but not recorded','Enviado pero no registrado'],['sent_to_sunshine_bulk','Sent to Sunshine as bulk','Enviado a Sunshine a granel'],['used_in_production','Used in production but not recorded','Usado en producción pero no registrado'],['damaged_thrown_out','Damaged or thrown out','Dañado o desechado'],['count_unknown','Count correction — cause unknown','Corrección de conteo — causa desconocida']];
  // The Adjust form offers reasons by direction: removing stock → the five destinations, then
  // "Wrong lot used" and "Data-entry error" (the stock was never on this lot; note required);
  // adding stock → the reasons that can add. `damage_disposal` and `unrecorded_usage` are retired
  // for new entries (a destination replaces each) but keep their labels for old receipts.
  // If FL answers with its own list (an API still on the old rules), the form uses FL's list.
  const removalDestinations=['shipped_unrecorded','sent_to_sunshine_bulk','used_in_production','damaged_thrown_out','count_unknown'];
  const additionReasons=['physical_count','missing_receipt','missing_production','wrong_lot','data_entry_error'];
  const removalNoteReasons=['wrong_lot','data_entry_error'],removalReasons=[...removalDestinations,...removalNoteReasons];
  const orderDestination='shipped_unrecorded',noteRequiredReasons=['unknown','count_unknown'];
  const additionLabels={physical_count:['Counted - same lot, FL was low','Contado - mismo lote, FL tenía menos'],missing_production:['Made or packed but not recorded','Producido o empacado pero no registrado'],wrong_lot:['Belongs on this lot - wrong lot was used','Pertenece a este lote - se usó otro lote'],data_entry_error:['Typing mistake in an earlier entry','Error de captura en una entrada anterior'],missing_receipt:['Delivery never received','Entrega nunca recibida']};
  function adjustReasons(delta,stockRules=false){const n=Number(delta),codes=n<0?removalReasons:n>0?(stockRules?additionReasons:[...additionReasons,'unknown']):[];return codes.map(code=>n>0&&stockRules&&additionLabels[code]?[code,...additionLabels[code]]:correctionReasons.find(([c])=>c===code));}
  // Card 03.3 (B10): every count correction needs the reason in the person's own words.
  function adjustNoteRequired(){return true;}
  const codeLabels={bol:['Bill of lading','Conocimiento de embarque'],pickup_receipt:['Pickup receipt','Recibo de recogida'],packing_slip:['Packing slip','Lista de empaque'],...Object.fromEntries(correctionReasons.map(([code,...names])=>[code,names])),wrong_lot_used:['Wrong lot used','Lote equivocado'],unidentified:['Lot identity needs to be checked','Hay que verificar la identidad del lote'],unidentified_lot:['Lot identity needs to be checked','Hay que verificar la identidad del lote'],unknown:['Unknown','Desconocido'],photo_pending:['Photo pending','Foto pendiente'],no_signed_copy:['No signed copy','Sin copia firmada'],awaiting_approval:['Waiting for owner approval','En espera de aprobación del dueño'],ship_order:['Ship order','Enviar pedido'],ship_standalone:['Ship','Enviar'],ship_bulk:['Ship multiple products','Enviar varios productos'],floor:['Floor','Piso'],office:['Office','Oficina'],owner:['Owner','Propietario']};
  Object.assign(codeLabels,{cases:['Cases','Cajones'],boxes:['Boxes','Cajas'],pouches:['Pouches','Bolsas'],pallets:['Pallets','Palés'],each:['Each','Cada uno'],committed:['Recorded','Registrado'],prepared:['Draft','Borrador'],posted:['Counts in stock','Cuenta en el inventario'],voided:['Voided','Anulado'],partially_voided:['Partly voided','Anulado en parte'],active:['Active','Activo'],on_hold:['ON HOLD — cannot ship until Michael releases it','RETENIDO — no se puede enviar hasta que Michael lo libere'],identified:['Lot identity checked','Identidad del lote verificada'],receive:['Receive','Recibir'],make:['Make','Producir'],pack:['Pack','Empacar'],adjust:['Adjust','Ajustar'],found:['Found inventory','Inventario encontrado']});
  function codeText(value,lang='en'){
    const raw=String(value??''),pair=codeLabels[raw.toLowerCase()];if(pair)return pair[lang==='es'?1:0];
    if(/^[a-z][a-z0-9]*(?:_[a-z0-9]+)+$/i.test(raw)){const words=raw.replaceAll('_',' ').toLowerCase();return words.charAt(0).toUpperCase()+words.slice(1);}
    return raw;
  }
  Object.assign(labels,{after_shipping:['Correction after shipping','Corrección después del envío'],old_quantity_lb:['Ordered before (lb)','Pedido antes (lb)'],new_quantity_lb:['Ordered now (lb)','Pedido ahora (lb)']});
  // Why a shipment stays without a signed copy (same list as exceptions_enforcement.NO_SIGNED_COPY_REASONS).
  const noSignedCopyReasons=[['customer_confirmed','The customer confirmed the delivery','El cliente confirmó la entrega'],['carrier_has_copy','The carrier or driver kept the signed paper','El transportista o chofer se quedó con el papel firmado'],['paper_lost','The signed paper was lost','El papel firmado se perdió'],['nobody_signed','Nobody signed','Nadie firmó'],['other','Other: explained in the note','Otro: explicado en la nota']];
  Object.assign(codeLabels,Object.fromEntries(noSignedCopyReasons.filter(([code])=>code!=='other').map(([code,...names])=>[code,names])));
  Object.assign(labels,{destination:['Where it went','A dónde se fue'],owner_email:['Owner gets an email','El dueño recibe un correo']});
  Object.assign(codeLabels,{hold_lifted:['Recorded without the photo (rule changed)','Registrado sin la foto (cambió la regla)']});
  Object.assign(labels,{notes_es:['Note — Spanish','Nota — español'],found_location:['Found location','Lugar del hallazgo'],target_product_name:['Packed product','Producto empacado'],suggested_lots:['Suggested lots','Lotes sugeridos'],more_lots:['Other available lots','Otros lotes disponibles'],lots_used:['Shipped lots','Lotes enviados'],lines_shipped:['Shipped lines','Líneas enviadas'],shipped_lb:['Shipped lb','lb enviadas'],consumed_lb:['Used lb','lb usadas']});
  // A receipt combines an immutable draft with live shipment proof. Display the
  // live state throughout, without rewriting the stored draft or its evidence.
  function receiptData(receipt){
    const complete=receipt.shipment?.proof_status==='complete';
    const metadata=['create_customer','create_order','add_order_lines','update_order_line','cancel_order_line','update_order_header','update_order_status','mark_order_ready','cancel_order','close_order','reopen_order'].includes(receipt.action);
    function current(value){
      if(Array.isArray(value))return value.map(current);
      if(!value||typeof value!=='object')return value;
      return Object.fromEntries(Object.entries(value).filter(([key])=>!(complete&&key==='proof_due_at')).map(([key,item])=>[key,metadata&&key==='happened_at'&&receipt.happened_at?receipt.happened_at:complete&&key==='photo'?'attached':complete&&key==='proof_status'?'complete':current(item)]));
    }
    return current(receipt);
  }
  function makeDraftHtml(draft,compact=true){
    // Formula-driven Make: the ingredient cards (make-formula.js) show ingredients, bags and pans.
    if(draft.formula_entry){const {ingredients,input_plan,shortages,batches,lot_confirmation_group,...rest}=draft;return draftHtml(rest,undefined,{compactLots:compact});}
    const ingredients=(draft.ingredients||[]).map(ingredient=>{
      const plan=(draft.input_plan||[]).filter(item=>item.product_id===ingredient.ingredient_id);
      const available=ingredient.lots||[];
      const suggested=plan.map(item=>({...available.find(lot=>lot.lot_code===item.lot_code),lot_code:item.lot_code,quantity_lb:item.quantity_lb}));
      const codes=new Set(plan.map(item=>item.lot_code));
      const {lots,...rest}=ingredient;
      return {...rest,suggested_lots:suggested,more_lots:available.filter(lot=>!codes.has(lot.lot_code))};
    });
    return draftHtml({...draft,ingredients},undefined,{compactLots:compact});
  }
  function draftHtml(value,field,options={}){
    if(value?.driver_bol_attachment_id)value={...value,driver_bol_photo:{photo:'attached'}};
    if(value?.paper_type&&value.bol_reference){
      const {bol_reference,...rest}=value;
      value={...rest,shipping_reference:bol_reference};
    }
    if(field==='shipping_reference'){
      const es=String(value).replace(/^Bill of lading · /,'Conocimiento de embarque · ').replace(/^Pickup receipt · /,'Recibo de recogida · ').replace(/^Packing slip · /,'Lista de empaque · ')
        .replace(' · Factory Ledger order #',' · Pedido de Factory Ledger #').replace(' · Factory Ledger receipt #',' · Recibo de Factory Ledger #')
        .replace(' · Factory Ledger receipt number at recording',' · Número de recibo de Factory Ledger al registrar');
      return '<span data-en="'+esc(value)+'" data-es="'+esc(es)+'">'+esc(api.lang==='es'?es:value)+'</span>';
    }
    if(field==='photo'&&value==='attached'||field==='proof_status'&&value==='complete')return '<span data-en="Photo attached ✓" data-es="Foto adjunta ✓">'+(api.lang==='es'?'Foto adjunta ✓':'Photo attached ✓')+'</span>';
    if(field==='more_lots'&&Array.isArray(value))return '<details class="more-lots"'+(options.compactLots?'':' open')+'><summary data-en="Show more lots" data-es="Mostrar más lotes">'+(api.lang==='es'?'Mostrar más lotes':'Show more lots')+'</summary>'+draftHtml(value,undefined,options)+'</details>';
    if((field==='reason'||field==='reason_code')&&value&&typeof value==='object'&&!Array.isArray(value)){
      if(correctionReasons.some(([code])=>code===value.code)||value.code==='wrong_lot_used')return draftHtml(value.code,'reason_code')+(value.note?'<p>'+esc(value.note)+'</p>':'');
      const label=value[api.lang==='es'?'label_es':'label_en']||value.label_en||value.label||codeText(value.code,api.lang);
      return esc(label)+(value.note?'<p>'+esc(value.note)+'</p>':'');
    }
    if(field==='destination'&&value&&typeof value==='object'&&!Array.isArray(value)){
      // Where removed stock went: the picked destination, plus the sales order when it shipped.
      const order=value.sales_order,named=order?' — '+order.order_number+(order.customer_name?' ('+order.customer_name+')':''):'';
      return draftHtml(value.code,'reason_code')+esc(named);
    }
    if(Array.isArray(value))return '<ul'+(field==='suggested_lots'?' class="suggested-lots"':'')+'>'+value.map(v=>'<li>'+draftHtml(v,undefined,options)+'</li>').join('')+'</ul>';
    if(value&&typeof value==='object')return autoSubstitutionsHtml(value.auto_substitutions)+'<dl>'+Object.entries(value).filter(([k,v])=>labels[k]&&k!=='summary_es'&&!(k==='move'&&value.wrong_lot&&api.wrongLotSides)&&v!==null&&v!==undefined&&!(Array.isArray(v)&&!v.length)).map(([k,v])=>'<dt data-en="'+esc(labels[k][0])+'" data-es="'+esc(labels[k][1])+'">'+esc(labels[k][api.lang==='es'?1:0])+'</dt><dd>'+((k==='summary'||k==='confirmed_by')&&value[k+'_es']?'<span data-en="'+esc(v)+'" data-es="'+esc(value[k+'_es'])+'">'+esc(api.lang==='es'?value[k+'_es']:v)+'</span>':['happened_at','entered_at','proof_due_at'].includes(k)?'<span data-en="'+esc(plantTime(v,'en'))+'" data-es="'+esc(plantTime(v,'es'))+'">'+esc(plantTime(v,api.lang))+'</span>':draftHtml(v,k,options))+'</dd>').join('')+'</dl>';
    if(codeFields.has(field)&&codeLabels[String(value).toLowerCase()])return '<span data-en="'+esc(codeText(value,'en'))+'" data-es="'+esc(codeText(value,'es'))+'">'+esc(codeText(value,api.lang))+'</span>';
    return esc(codeFields.has(field)?codeText(value,api.lang):(typeof value==='number'||/^(?:quantity|quantity_lb|cases|cases_received|batches|counted_lb|.*_lb|unit_price|amount|total)$/.test(field||'')&&value!==null&&value!==''&&Number.isFinite(Number(value)))?formatNumber(value):value);
  }
  const api={voidLaterItems,voidLaterLinks,pressText,noSignedCopyReasons,receiveLotCodes,receiveLotHtml,correctionReasons,adjustReasons,adjustNoteRequired,removalDestinations,removalReasons,removalNoteReasons,additionReasons,orderDestination,noteRequiredReasons,formatNumber,exceptionLabel,exceptionQueue,openingStock,esc,text,errorText,recorded,decisionOutcome,resolutionChoices,decisionRequest,noteRequired,ownWordsMin,voidChoices,voidRequest,receiptState,transportText,groups,dataHtml,draftHtml,makeDraftHtml,receiptData,autoSubstitutionsHtml,plantTime,codeText};
  if(typeof module!=='undefined')module.exports=api;
  root.FLLedger=api;
  if(!root.document)return;
  // Issue 490 item 6: one language for this phone or computer, kept until someone presses the
  // language button. 'fl-language' in localStorage is shared by every page (Assistant and shift
  // summary too); the tab's own key still serves when the device storage is refused. Storage that
  // is missing or blocked (private mode) never stops the page: it starts in English as before.
  api.savedLanguage=()=>{for(const read of [()=>localStorage.getItem('fl-language'),()=>sessionStorage.getItem('fl-ledger-language')]){try{const value=read();if(value==='en'||value==='es')return value;}catch(_){}}return 'en';};
  api.rememberLanguage=lang=>{for(const write of [()=>localStorage.setItem('fl-language',lang),()=>sessionStorage.setItem('fl-ledger-language',lang)]){try{write();}catch(_){}}};
  api.lang=api.savedLanguage();
  // t() returns a String that remembers both languages; el() keeps that text node so a
  // language switch can relabel in place (relabel) without rebuilding forms or drafts.
  const labelled=new Set();
  api.t=(en,es)=>Object.assign(new String(api.lang==='es'?es:en),{en,es});
  api.problem=message=>{const error=Error(String(message));if(message?.en!==undefined)error.labels=[message.en,message.es];return error;};
  function appendText(element,value){const node=document.createTextNode(String(value));if(value?.en!==undefined){node.labels=[value.en,value.es];labelled.add(node);}element.append(node);}
  api.setText=(element,value)=>{element.replaceChildren();appendText(element,value);return element;};
  api.el=(tag,value,parent)=>{const e=document.createElement(tag);if(value!==undefined)appendText(e,value);if(parent)parent.append(e);return e;};
  api.relabel=()=>{for(const node of labelled){if(!node.isConnected){labelled.delete(node);continue;}node.nodeValue=node.labels[api.lang==='es'?1:0];}};
  api.translate=()=>{api.relabel();document.documentElement.lang=api.lang;document.querySelectorAll('[data-en]').forEach(e=>e.textContent=e.dataset[api.lang]||e.dataset.en);const b=document.getElementById('language');if(b)b.textContent=api.lang==='en'?'ES':'EN';};
  api.notice=(message,kind='bad')=>{const box=document.getElementById('notice');box.hidden=false;box.className=kind;api.setText(box,message);};
  api.failure=error=>api.notice(api.t(...['en','es'].map(lang=>error?.accessUnavailable?root.FLDashboard.accessMessage(lang):error?.transport?(transportText(error.cause,lang)||error.message):(lang==='es'?'NO registrado — ':'NOT recorded — ')+(error?.result?errorText(error.result,lang):error?.labels?.[lang==='es'?1:0]||error.message||String(error)))));
  api.base=root.FLDashboard.base;
  let actor=null,paintPin=()=>{};
  const legacy=FLKeySessions.create({base:api.base,fetch:root.fetch.bind(root),storage:root.sessionStorage,config:root.FLDashboard.config,changed:()=>paintIdentity()});
  // Every page, including owner/admin screens, uses the tapped name.
  api.selecting=()=>root.FLDashboard.personSelect===true;
  const people=()=>root.FLDashboard.person();
  // R9: pages read ui.session.token/actor to decide what to offer. In selector
  // mode that is the CHOSEN NAME: `token` is only a truthy marker (never sent;
  // api.request builds the real headers), `actor` is the chosen person. No PIN,
  // no personal key, no sign-out of someone else's session. FL decides grants.
  const selected={
    get enabled(){return true;},
    get token(){const c=people();return c.person&&c.state.status==='approved'&&!c.broken?'person-selected':'';},
    get actor(){const c=people(),p=c.person;return p&&c.state.status==='approved'&&!c.broken?{id:p.id,name:p.display_name,role:p.role,role_label:p.role_label,selected:true}:null;},
    pinEnabled:false,device:null,phoneSession:false,
    async init(){return true;},clear(){},
    async signIn(){throw api.problem(api.t('Tap your name instead.','Toca tu nombre.'));},
    async signOut(){people().changeUser();},
    async headers(){throw api.problem(api.t('Use the chosen name.','Usa el nombre elegido.'));},
  };
  Object.defineProperty(api,'session',{enumerable:true,get(){return api.selecting()?selected:legacy;}});
  function paintIdentity(){actor=api.session.actor||actor;const identity=document.getElementById('identity');if(!identity)return;const current=api.session.actor;
    if(api.selecting()){identity.hidden=true;document.getElementById('sign-in-form').hidden=true;document.getElementById('sign-out').hidden=true;return;}
    identity.hidden=!root.FLDashboard.writesEnabled;if(identity.hidden){identity.textContent='';document.getElementById('sign-in-form').hidden=true;document.getElementById('sign-out').hidden=true;return;}
    api.setText(identity,current?api.t('Signed in as '+current.name,'Sesión de '+current.name):api.t('Sign in before recording','Inicia sesión antes de registrar'));
    document.getElementById('sign-in-form').hidden=!!current;document.getElementById('sign-out').hidden=!current;paintPin();
  }
  api.ready=root.FLDashboard.ready.then(async on=>{if(root.FLDashboard.configUnknown)return false;if(!on){legacy.clear();return false;}if(api.selecting()){await people().ready;return true;}await legacy.init();return true;}).catch(error=>{api.failure(error);throw error;});api.ready.catch(()=>{});
  api.request=async(path,body,{read=false,form=false,background=false,binary=false}={})=>{
    await api.ready;
    if(!read&&!root.FLDashboard.writesEnabled)throw Error(root.FLDashboard.configUnknown?label('Factory Ledger settings could not be loaded. Refresh the page. Nothing was recorded.','No se pudo cargar la configuración. Actualiza la página. No se registró nada.'):label('Recording is unavailable. Keep your notes and ask the office for help.','No se puede registrar ahora. Guarda tus notas y pide ayuda a la oficina.'));
    let headers,revision=null;
    if(api.selecting()){
      // Never falls back to a personal key, PIN or the shared key for a write.
      const client=people();await client.ready;
      let chosen;
      try{chosen=client.headers({write:!read});}
      catch(error){if(!read)client.open();throw api.problem(api.t(...error.labels));}
      revision=client.revision;
      headers={...(chosen||{'X-API-Key':await root.FLDashboard.key(api.base,api.lang)}),...(background?{'X-FL-Background':'1'}:{})};
    }else{
      const key=api.session.token;
      if(!key&&!read)throw api.problem(api.t('Sign in before recording.','Inicia sesión antes de registrar.'));
      headers={'X-API-Key':key||await root.FLDashboard.key(api.base,api.lang),...(background?{'X-FL-Background':'1'}:{})};
    }
    if(body!==undefined&&!form)headers['Content-Type']='application/json';
    const controller=new AbortController(),timer=setTimeout(()=>controller.abort(),20000);let response,result;
    try{response=await fetch(api.base+path,{method:body===undefined?'GET':'POST',headers,body:body===undefined?undefined:form?body:JSON.stringify(body),signal:controller.signal,cache:'no-store'});result=await Promise.resolve().then(()=>binary&&response.ok?response.blob().then(file=>{try{file.paperRecorded=response.headers.get('X-FL-Paper-Recorded');}catch(error){/* the file is still the file */}return file;}):response.json()).catch(error=>{if([401,403].includes(response.status))return {};throw error;});}
    catch(error){const plain=transportText(error,api.lang);if(!plain)throw error;const wrapped=Error(plain);wrapped.transport=true;wrapped.cause=error;throw wrapped;}finally{clearTimeout(timer);}
    if(response.status===401&&result.detail?.error_code==='SESSION_EXPIRED'){api.session.clear();actor=null;paintIdentity();}
    if(revision!==null){
      const client=people();client.observe(response.status,result);
      // A draft prepared for the previous name is never shown after Change user
      // (FL would refuse to commit it anyway: tickets are bound to the person).
      if(client.revision!==revision&&!read&&/\/prepare$/.test(path.split('?')[0]))
        throw api.problem(api.t(...client.fail('PERSON_CHANGED').labels));
    }
    root.FLDashboard.checkReadAccess(response,{method:body===undefined?'GET':'POST',headers},api.lang,api.base);
    if(!response.ok){const error=Error(errorText(result,api.lang));error.result=result;error.status=response.status;throw error;}return result;
  };
  api.upload=async(file,kind)=>{const body=new FormData();body.append('file',file);body.append('kind',kind);return api.request('/attachments',body,{form:true});};
  api.bind=()=>{
    paintPin=FLKeySessions.pinField(legacy,document.getElementById('actor-key'),{after:document.getElementById('identity')});
    const quietPin=paintPin;paintPin=()=>{if(api.selecting()){document.querySelectorAll('.fl-pin-toggle,.fl-pin-offer').forEach(n=>{n.hidden=true;});return;}quietPin();};
    api.translate();document.getElementById('language').onclick=()=>{api.lang=api.lang==='en'?'es':'en';api.rememberLanguage(api.lang);api.translate();paintIdentity();root.dispatchEvent(new Event('ledger-language'));};
    let settled=false;api.ready.catch(()=>{}).then(()=>{settled=true;});
    document.getElementById('sign-in-form').onsubmit=async e=>{e.preventDefault();const input=document.getElementById('actor-key'),value=input.value;input.value='';
      // R13: never queue a legacy sign-in before the settings are known, in selector mode or with unknown settings.
      if(!settled||api.selecting()||root.FLDashboard.configUnknown||document.getElementById('sign-in-form').hidden)return;
      const submit=e.submitter;if(submit)submit.disabled=true;
      try{await api.ready;if(!root.FLDashboard.writesEnabled)throw Error(label('Recording is unavailable. Keep your notes and ask the office for help.','No se puede registrar ahora. Guarda tus notas y pide ayuda a la oficina.'));await api.session.signIn(value);paintIdentity();root.dispatchEvent(new Event('ledger-auth'));}catch(error){actor=null;paintIdentity();api.failure(error);}finally{if(submit)submit.disabled=false;}};
    document.getElementById('sign-out').onclick=async()=>{try{await api.session.signOut();actor=null;paintIdentity();root.dispatchEvent(new Event('ledger-signout'));}catch(error){api.failure(error);}};
    api.ready.then(paintIdentity).catch(()=>{});
    // Change user (here or in another tab): drop drafts, then reload for the new name.
    root.addEventListener('fl-person-change',event=>{if(!api.selecting())return;root.dispatchEvent(new Event('ledger-signout'));if(event.detail?.person)root.dispatchEvent(new Event('ledger-auth'));});
  };
})(typeof window==='undefined'?globalThis:window);
