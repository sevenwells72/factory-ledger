/* Exceptions page guidance: plain-language help, per-item explanations and the
   one-line confirmation. Text only — FL owns every rule. Each effect sentence
   below describes what the server really does (exceptions_enforcement.py,
   supplier_lot_tickets.py); change them together. */
(function(root){
  'use strict';
  const num=value=>Number.isFinite(Number(value))?new Intl.NumberFormat('en-US',{maximumFractionDigits:2}).format(Number(value)):null;
  const pick=(pair,lang)=>pair[lang==='es'?1:0];

  // What each resolution choice is for and what it really does.
  const OPTIONS={
    counted:{
      use:['You can weigh or count what is left of this lot right now.','Puedes pesar o contar ahora lo que queda de este lote.'],
      example:['A received ingredient lot is short by less than one bag: count it at zero, within its cumulative allowance (less than one receipt pack and at most 100 lb). A larger shortage needs a paired wrong-lot move from the lot really used; Receive it first if needed, then close as missing_movement with the move receipt. Or void and re-enter the wrong entry (voided), or close unverified with a note, keeping its book balance.','Un ingrediente recibido tiene faltante menor de una bolsa: cuéntalo en cero dentro de su límite acumulado (menos de un envase recibido y máximo 100 lb). Un faltante mayor necesita un movimiento pareado desde el lote que se usó; Recíbelo primero si hace falta, luego cierra como missing_movement con su recibo. O anula y vuelve a registrar la entrada equivocada (voided), o cierra unverified con nota, conservando su saldo.'],
      effect:['Sets this lot to the pounds you enter (a physical-count correction with its own receipt) and closes the exception. A change over 500 lb is recorded right away and the owner gets an email; a photo is optional.','Pone este lote en las libras que escribas (una corrección por conteo físico con su propio recibo) y cierra la excepción. Un cambio de más de 500 lb se registra de inmediato y el dueño recibe un correo; la foto es opcional.']},
    missing_movement:{
      use:['Stock for this same lot was entered late, after the shortage.','Se registró tarde, después del faltante, inventario de este mismo lote.'],
      example:['A previously unreceived delivery can be received into its empty placeholder lot. If another lot was really used, record a paired wrong-lot move and name that receipt. Never receive another delivery into a lot that already had one.','Una entrega no recibida puede entrar en su lote provisional vacío. Si se usó otro lote, registra el movimiento pareado e indica ese recibo. Nunca recibas otra entrega en un lote que ya tuvo una.'],
      effect:['Changes no stock. Uses that receipt\'s pounds on this lot to explain the shortage. If it covers only part, the exception stays open for the rest.','No cambia el inventario. Usa las libras de ese recibo en este lote para explicar el faltante. Si cubre solo una parte, la excepción sigue abierta por el resto.']},
    voided:{
      use:['The entry that caused the shortage was wrong and is already voided.','La entrada que causó el faltante estaba mal y ya está anulada.'],
      example:['The make was entered twice. The duplicate was voided on its receipt page.','La producción se registró dos veces. El duplicado se anuló en su página de recibo.'],
      effect:['Changes no stock. Closes the exception. FL refuses if that entry is not voided yet.','No cambia el inventario. Cierra la excepción. FL lo rechaza si esa entrada aún no está anulada.']},
    unverified:{
      use:['You cannot count it now and no other fix fits. If the source is unknown, say so in the note.','No puedes contarlo ahora y ninguna otra solución aplica. Si desconoces el origen, indícalo en la nota.'],
      example:['The lot was used up and the empty bag thrown out before anyone counted. Arturo saw it was empty.','El lote se terminó y la bolsa vacía se tiró antes de contarlo. Arturo vio que estaba vacía.'],
      effect:['Changes no stock: the lot keeps its book balance. Closes the exception and marks it Unverified for the owner to review.','No cambia el inventario: el lote conserva su saldo en el sistema. Cierra la excepción y la marca Sin verificar para que el dueño la revise.']},
    identified:{
      use:['You can read the supplier\'s lot code on the bag, box, label or BOL.','Puedes leer el código de lote del proveedor en la bolsa, caja, etiqueta o BOL.'],
      example:['The oat bag label says LOT 2409-117. Enter 2409-117.','La etiqueta de la bolsa de avena dice LOT 2409-117. Escribe 2409-117.'],
      effect:['Saves that supplier lot code on this lot, marks the lot identified and closes the exception. Stock does not change.','Guarda ese código de lote del proveedor en este lote, marca el lote como identificado y cierra la excepción. El inventario no cambia.']},
    written_off:{
      use:['The supplier lot code can never be found.','El código de lote del proveedor no se podrá encontrar nunca.'],
      example:['The bags are gone and the BOL shows no lot code.','Las bolsas ya no están y el BOL no tiene código de lote.'],
      effect:['Changes no stock. Closes the exception as waived. The lot stays without a supplier lot code.','No cambia el inventario. Cierra la excepción como eximida. El lote se queda sin código de lote del proveedor.']},
    approved:{
      use:['You checked the held entry and it is right.','Revisaste la entrada retenida y está bien.'],
      example:['A 600 lb correction after a full recount. The count sheet matches.','Una corrección de 600 lb después de un reconteo completo. La hoja de conteo coincide.'],
      effect:['Posts the held entry exactly as it was prepared (stock changes as it shows) and closes the exception.','Registra la entrada retenida tal como se preparó (el inventario cambia como se muestra) y cierra la excepción.']},
    declined:{
      use:['The held entry is wrong.','La entrada retenida está mal.'],
      example:['The correction was typed as 6,000 lb instead of 60 lb.','La corrección se escribió como 6,000 lb en vez de 60 lb.'],
      effect:['Posts nothing. Rejects the held entry and closes the exception.','No registra nada. Rechaza la entrada retenida y cierra la excepción.']},
    photo_attached:{
      use:['You have a photo of the signed BOL.','Tienes una foto del BOL firmado.'],
      example:['The driver\'s signed BOL is in the shipping folder. Take a clear photo of it.','El BOL firmado por el chofer está en la carpeta de envíos. Tómale una foto clara.'],
      effect:['Attaches the photo to the shipment and closes the exception. Stock does not change.','Adjunta la foto al envío y cierra la excepción. El inventario no cambia.']},
    waived:{
      use:['The photo or proof will never exist and you accept that.','La foto o prueba nunca existirá y lo aceptas.'],
      example:['The customer picked up and no BOL was signed.','El cliente recogió y no se firmó ningún BOL.'],
      effect:['Changes no stock. Closes the exception as waived.','No cambia el inventario. Cierra la excepción como eximida.']},
    released:{
      use:['You checked the batch and it may ship.','Revisaste la tanda y se puede enviar.'],
      example:['Setton confirmed in writing that this run may use the regular oats.','Setton confirmó por escrito que esta tanda puede usar la avena regular.'],
      effect:['Changes no stock. Takes the hold off this lot and every lot packed from it, so it can ship. Closes the exception.','No cambia el inventario. Quita la retención de este lote y de todo lo empacado de él, así se puede enviar. Cierra la excepción.']},
    acknowledged:{
      use:['You have read it and no fix is needed.','Lo leíste y no hace falta corregir nada.'],
      example:['A late entry was for a real delivery that came on Friday.','Un registro tardío era de una entrega real que llegó el viernes.'],
      effect:['Changes no stock. Closes the exception as reviewed.','No cambia el inventario. Cierra la excepción como revisada.']},
  };
  // The same choice means something else on some items.
  const FOR_KIND={NO_SIGNED_COPY:{
    photo_attached:{
      use:['You have the signed paper now (BOL, pickup receipt or packing slip).','Ya tienes el papel firmado (BOL, recibo de recogida o nota de empaque).'],
      example:['The driver emailed a picture of the signed BOL the next day.','El chofer envió por correo una foto del BOL firmado al día siguiente.'],
      effect:['Adds the photo to the shipment and closes this item. The note written at shipping stays. Stock does not change.','Agrega la foto al envío y cierra este elemento. La nota escrita al enviar se queda. El inventario no cambia.']},
    acknowledged:{
      use:['The signed paper will not come, and you found out why.','El papel firmado no va a llegar, y averiguaste por qué.'],
      example:['You called the customer and they confirmed they got everything.','Llamaste al cliente y confirmó que recibió todo.'],
      effect:['Closes this item with the reason you choose and your note. The shipment stays marked No signed copy. Stock does not change.','Cierra este elemento con el motivo que elijas y tu nota. El envío sigue marcado Sin copia firmada. El inventario no cambia.']}}};
  function option(kind,lang,itemKind){const o=FOR_KIND[itemKind]?.[kind]||OPTIONS[kind];return o?{use:pick(o.use,lang),example:pick(o.example,lang),effect:pick(o.effect,lang)}:null;}

  // Short helper lines under fields (always visible, so they work on phones).
  const FIELDS={
    resolution:['Pick the fix that matches what really happened.','Elige la solución que coincide con lo que de verdad pasó.'],
    counted_lb:['Weight of THIS lot left right now. Enter 0 if it is empty.','Peso de ESTE lote que queda ahora. Escribe 0 si está vacío.'],
    note:['What happened and how you know.','Qué pasó y cómo lo sabes.'],
    note_unverified:['Required. Say who checked, what they found and what is still unknown.','Obligatoria. Indica quién revisó, qué encontró y qué sigue sin saberse.'],
    photo:['Add one when it helps: the scale, the empty pallet. It is optional, also for a change over 500 lb.','Agrega una cuando ayude: la báscula, la tarima vacía. Es opcional, también si el cambio es de más de 500 lb.'],
    photo_signed:['A clear photo of the signed BOL, pickup receipt or packing slip.','Una foto clara del BOL, recibo de recogida o nota de empaque firmados.'],
    note_no_copy:['What you found out and who told you (at least 5 characters).','Qué averiguaste y quién te lo dijo (al menos 5 caracteres).'],
    no_copy_reason:['Pick the one that fits best.','Elige el que mejor corresponda.'],
    photo_bol:['A clear photo of the signed BOL.','Una foto clara del BOL firmado.'],
    receipt_number:['The receipt # of the late receive or make, e.g. RCV-261105-002. Find it in Today\'s entries.','El # de recibo de la recepción o producción tardía, p. ej. RCV-261105-002. Búscalo en Entradas de hoy.'],
    supplier_lot_code:['Printed on the supplier\'s bag, box, label or BOL. Often after "LOT" or "L".','Impreso en la bolsa, caja, etiqueta o BOL del proveedor. Suele ir después de "LOT" o "L".'],
    reason:['Data-entry error: typed wrong or left out. Wrong lot used: the entry named the wrong lot. Both save the code the same way.','Error de captura: se escribió mal o faltó. Lote equivocado: la entrada nombró otro lote. Ambos guardan el código igual.'],
  };
  const field=(name,lang)=>FIELDS[name]?pick(FIELDS[name],lang):'';

  const TIPS={
    release_all:['See every batch this one correction put on hold, then release all of them with one note. Holds from another correction or for another reason stay.','Ver todas las tandas que esta corrección retuvo y liberarlas todas con una sola nota. Las retenciones de otra corrección o por otro motivo siguen.'],
    refresh:['Load the latest open exceptions from FL.','Carga las excepciones abiertas más recientes de FL.'],
    help:['What exceptions are and how to fix them.','Qué son las excepciones y cómo resolverlas.'],
    explain:['Show what happened with this item, in plain words.','Muestra qué pasó con este elemento, en palabras simples.'],
    resolve:['Open the fix form for this item. Nothing is saved yet.','Abre el formulario para este elemento. Aún no se guarda nada.'],
    review:['Check what will be saved. Nothing is saved yet.','Revisa lo que se guardará. Aún no se guarda nada.'],
    confirm:['Save this fix now. It gets a receipt.','Guarda esta solución ahora. Recibe un recibo.'],
  };
  const tip=(name,lang)=>TIPS[name]?pick(TIPS[name],lang):'';

  // "How this works" panel.
  const HELP=[
    {title:['What is an exception?','¿Qué es una excepción?'],lines:[['Something in the records does not add up, or is missing.','Algo en los registros no cuadra, o falta.'],['Example: a make used more of a lot than the system had.','Ejemplo: una producción usó más de un lote de lo que el sistema tenía.']]},
    {title:['What to do','Qué hacer'],lines:[['1. Open the item. Tap Explain to see what happened.','1. Abre el elemento. Toca Explicar para ver qué pasó.'],['2. Find out what really happened: check the lot, the paperwork, ask the team.','2. Averigua qué pasó de verdad: revisa el lote, los papeles, pregunta al equipo.'],['3. Tap Resolve and pick the fix that matches.','3. Toca Resolver y elige la solución que coincide.'],['4. Review, then confirm.','4. Revisa y luego confirma.']]},
    {title:['If you are not sure','Si no estás seguro'],lines:[['Leave it open. Tell the owner. Do not guess.','Déjala abierta. Avisa al dueño. No adivines.']]},
    {title:['What Resolve changes','Qué cambia Resolver'],lines:[['Each fix shows "This will:" before you save.','Cada solución muestra "Esto hará:" antes de guardar.'],['Only two fixes change stock: Counted adjustment sets the lot to your count, and the owner\'s Approve posts a held entry. All others change no stock.','Solo dos soluciones cambian el inventario: Ajuste contado pone el lote en tu conteo, y Aprobar del dueño registra una entrada retenida. Las demás no cambian el inventario.'],['Every fix is saved with your name and a receipt. Nothing is deleted.','Cada solución se guarda con tu nombre y un recibo. No se borra nada.']]},
  ];
  const help=lang=>HELP.map(s=>({title:pick(s.title,lang),lines:s.lines.map(l=>pick(l,lang))}));

  const ACTIONS={make:['The make','La producción'],pack:['The pack','El empaque'],ship:['The shipment','El envío'],adjust:['The correction','La corrección']};
  function names(item){return {product:item?.product?.name||'',lot:item?.lot?.lot_code||'',id:item?.id};}

  // Plain-language, item-specific explanation built only from the item's data.
  function explain(item,lang='en'){
    const d=item?.detail||{},{product,lot}=names(item),es=lang==='es';
    const what=[product,lot&&(es?'lote ':'lot ')+lot].filter(Boolean).join(es?' del ':' from ')||(es?'este lote':'this lot');
    if(item?.kind==='SHORTAGE'||item?.kind==='NEGATIVE_BALANCE'){
      const used=num(d.needed_lb),had=num(d.on_hand_before_lb),after=num(d.balance_after_lb),short=num(d.short_lb??item?.shortage_flag?.short_lb);
      const act=pick(ACTIONS[d.action]||['The entry','La entrada'],lang);
      const parts=[];
      if(used!==null&&had!==null){
        const ingredient=es?`${product?product+' ':''}${lot?'del lote '+lot:''}`.trim():`${product?product+' ':''}${lot?'from lot '+lot:''}`.trim();
        parts.push(Number(d.on_hand_before_lb)>0
          ?(es?`${act} usó ${used} lb de ${ingredient}, pero el sistema solo tenía ${had} lb.`:`${act} used ${used} lb of ${ingredient}, but the system only had ${had} lb.`)
          :(es?`${act} usó ${used} lb de ${ingredient}, pero el sistema ya estaba en ${had} lb (nada disponible).`:`${act} used ${used} lb of ${ingredient}, but the system already showed ${had} lb (none available).`));
        if(after!==null)parts.push(es?`Después de esa entrada el lote quedó en ${after} lb en el sistema.`:`After that entry the lot was at ${after} lb on the books.`);
      }else if(short!==null)parts.push(es?`Se usaron ${short} lb más de ${what} de lo que el sistema tenía.`:`${short} lb more of ${what} was used than the system had.`);
      else parts.push(es?`Se usó más de ${what} de lo que el sistema tenía.`:`More of ${what} was used than the system had.`);
      const ev=item?.evidence;
      if(ev&&Number(ev.claimed_lb)>0&&num(ev.remaining_lb)!==null)parts.push(es?`Recibos ya explican ${num(ev.claimed_lb)} lb; faltan ${num(ev.remaining_lb)} lb.`:`Receipts already explain ${num(ev.claimed_lb)} lb; ${num(ev.remaining_lb)} lb is still unexplained.`);
      parts.push(es?'Causas probables: una entrega que nunca se registró, se tomó el lote equivocado, o una entrada anterior registró de más.':'Likely causes: a delivery never entered, the wrong lot picked, or an earlier entry overstated.');
      return parts.join(' ');
    }
    if(item?.kind==='UNIDENTIFIED_LOT'){
      const base=es?`${what} se registró sin el código de lote del proveedor. Sin él no se puede rastrear.`:`${what} was entered without the supplier's lot code. Without it the lot cannot be traced.`;
      const open=item.is_opening_stock?(es?' Este lote viene del inventario inicial.':' This lot came from the opening stock count.'):'';
      return base+open+(es?' Búscalo en la bolsa, caja, etiqueta o BOL.':' Look for it on the bag, box, label or BOL.');
    }
    const generic={
      LARGE_CORRECTION:['A correction over 500 lb was entered without a photo before the rule changed. It waits for the owner and stock has not changed yet. New corrections are no longer held.','Se registró una corrección de más de 500 lb sin foto antes de que cambiara la regla. Espera al dueño y el inventario aún no cambia. Las correcciones nuevas ya no se retienen.'],
      KOSHER_ATTESTATION:['An extra-kosher entry waits for the owner\'s approval. Stock has not changed yet.','Una entrada extra-kosher espera la aprobación del dueño. El inventario aún no cambia.'],
      LATE_ENTRY:['This entry was recorded well after it happened. The owner reviews it.','Esta entrada se registró mucho después de que pasó. El dueño la revisa.'],
      BOL_PHOTO_MISSING:['A shipment has no photo of its signed BOL yet.','Un envío aún no tiene foto de su BOL firmado.'],
      RECEIVE_PHOTO_MISSING:['A delivery was saved without its BOL photo (or, with no paperwork, a photo of the pallet or label). Attach the photo to close it. Michael, Luz or Arturo may waive it instead, with a typed reason.','Una entrega se guardó sin su foto del BOL (o, sin papeles, una foto de la tarima o la etiqueta). Adjunta la foto para cerrarlo. Michael, Luz o Arturo pueden dispensarlo, escribiendo el motivo.'],
      SHIPMENT_PROOF_MISSING:['A shipment has no proof photo yet.','Un envío aún no tiene foto de prueba.'],
      PRE_MAKE_ADJUST:['Stock was added to a lot shortly before a make used it. The owner checks it was real.','Se agregó inventario a un lote poco antes de que una producción lo usara. El dueño revisa que fuera real.'],
      KOSHER_OVERRIDE:['A batch was made or packed with a kosher override (oats or pack source). It counted in stock; the owner reviews the typed reason.','Una tanda se produjo o empacó con una excepción kosher (avena o tanda de origen). Ya cuenta en inventario; el dueño revisa el motivo escrito.'],
      KOSHER_OATS_HOLD:['A Sunshine or Setton batch was made with oats that are not Yoshon. It was saved and counts in stock, but it is on hold and cannot ship until the owner releases it.','Una tanda Sunshine o Setton se hizo con avena que no es Yoshon. Se guardó y cuenta en inventario, pero está retenida y no se puede enviar hasta que el dueño la libere.'],
      LOT_REHOLD:['The owner put a released batch back on hold, with a note. The batch and every lot made or packed from it cannot ship until the owner releases it again. What already shipped is listed for follow-up with the customer.','El dueño volvió a retener una tanda que se había liberado, con una nota. La tanda y todos los lotes hechos o empacados con ella no se pueden enviar hasta que el dueño la libere otra vez. Lo ya enviado aparece en la lista para hablar con el cliente.'],
      WRONG_LOT_HOLD:['A wrong-lot correction says this batch used, or may have used, oats that are not marked Yoshon (or came from a lot on hold). The batch and everything packed from it cannot ship until the owner releases it. CERTAIN means the batch and the oats are known. ONLY POSSIBLE means something is not known, so every batch it could be is held; release the ones that are fine. Voiding the correction does not release it.','Una corrección de lote dice que esta tanda usó, o pudo usar, avena que no está marcada Yoshon (o vino de un lote retenido). La tanda y todo lo empacado con ella no se pueden enviar hasta que el dueño la libere. SEGURO significa que se saben la tanda y la avena. SOLO POSIBLE significa que falta saber algo, así que se retienen todas las tandas que podrían ser; libera las que estén bien. Anular la corrección no la libera.'],
      ASSISTANT_OFFLINE:['The Assistant was offline. The owner reviews what happened meanwhile.','El Asistente estuvo sin conexión. El dueño revisa lo que pasó mientras tanto.'],
      WRONG_LOT_REVIEW:['A wrong-lot correction was recorded and counts in stock, but something about it needs a look. Find out what is missing, then close it with a note. If the other lot is not known, it stays here until the correction is voided and entered again with both lots. A correction never releases a hold.','Una corrección de lote equivocado se registró y cuenta en inventario, pero algo necesita revisión. Averigua lo que falta y ciérrala con una nota. Si no se sabe cuál es el otro lote, queda aquí hasta anular la corrección y registrarla otra vez con los dos lotes. Una corrección nunca libera una retención.'],
      NO_SIGNED_COPY:['An order was marked Shipped with no signed paper. Read what happened, follow up, then add the photo of the signed paper, or close it with a reason and a note.','Un pedido se marcó Enviado sin papel firmado. Lee qué pasó, haz seguimiento y luego agrega la foto del papel firmado, o ciérralo con un motivo y una nota.'],
    }[item?.kind];
    const message=es?d.message_es||d.message:d.message;
    return [generic?pick(generic,lang):(es?'Algo en los registros necesita revisión.':'Something in the records needs a check.'),message].filter(Boolean).join(' ');
  }

  // One line shown right before the final save, built from the values to be sent.
  function confirmLine(item,kind,values={},lang='en'){
    const {product,lot,id}=names(item),es=lang==='es';
    const lotName=es?(lot?`el lote ${lot}${product?' de '+product:''}`:'el lote'):([product,lot&&'lot '+lot].filter(Boolean).join(' ')||'the lot');
    const head=es?'Estás a punto de: ':'You are about to: ';
    const lines={
      counted:()=>es?`poner ${lotName} en ${num(values.counted_lb)??'?'} lb y cerrar la excepción #${id}.`:`set ${lotName} to ${num(values.counted_lb)??'?'} lb and close exception #${id}.`,
      missing_movement:()=>es?`usar el recibo ${values.receipt_number||'?'} para explicar el faltante de ${lotName} y cerrar la excepción #${id} (sigue abierta si el recibo cubre menos). El inventario no cambia.`:`use receipt ${values.receipt_number||'?'} to explain the shortage on ${lotName} and close exception #${id} (it stays open if the receipt covers less). Stock does not change.`,
      voided:()=>es?`cerrar la excepción #${id} porque su entrada fue anulada. El inventario no cambia.`:`close exception #${id} because its entry was voided. Stock does not change.`,
      unverified:()=>es?`cerrar la excepción #${id} sin conteo. ${lotName} conserva su saldo en el sistema. Quedará marcada Sin verificar.`:`close exception #${id} without a count. ${lotName} keeps its book balance. It will be marked Unverified.`,
      identified:()=>es?`guardar el lote del proveedor ${values.supplier_lot_code||'?'} en ${lotName} y cerrar la excepción #${id}.`:`save supplier lot ${values.supplier_lot_code||'?'} on ${lotName} and close exception #${id}.`,
      written_off:()=>es?`cerrar la excepción #${id} como eximida. ${lotName} se queda sin código del proveedor.`:`close exception #${id} as waived. ${lotName} stays without a supplier lot code.`,
      approved:()=>es?`registrar la entrada retenida tal como se preparó y cerrar la excepción #${id}.`:`post the held entry as prepared and close exception #${id}.`,
      declined:()=>es?`rechazar la entrada retenida (no se registra nada) y cerrar la excepción #${id}.`:`reject the held entry (nothing posts) and close exception #${id}.`,
      photo_attached:()=>item?.kind==='NO_SIGNED_COPY'?(es?`adjuntar la foto del papel firmado al envío y cerrar la excepción #${id}.`:`attach the photo of the signed paper to the shipment and close exception #${id}.`):item?.kind==='RECEIVE_PHOTO_MISSING'?(es?`adjuntar la foto a la entrega y cerrar la excepción #${id}.`:`attach the photo to the delivery and close exception #${id}.`):es?`adjuntar la foto del BOL al envío y cerrar la excepción #${id}.`:`attach the BOL photo to the shipment and close exception #${id}.`,
      waived:()=>es?`cerrar la excepción #${id} como eximida, sin foto.`:`close exception #${id} as waived, without the photo.`,
      released:()=>es?`liberar ${lotName} (y todo lo empacado de él) para que se pueda enviar, y cerrar la excepción #${id}. El inventario no cambia.`:`release ${lotName} (and everything packed from it) so it can ship, and close exception #${id}. Stock does not change.`,
      acknowledged:()=>item?.kind==='NO_SIGNED_COPY'?(es?`cerrar la excepción #${id} sin foto: ${values.reason||'?'}. El envío sigue marcado Sin copia firmada.`:`close exception #${id} without a photo: ${values.reason||'?'}. The shipment stays marked No signed copy.`):es?`cerrar la excepción #${id} como revisada. El inventario no cambia.`:`close exception #${id} as reviewed. Stock does not change.`,
    };
    return head+(lines[kind]?lines[kind]():(es?`cerrar la excepción #${id}.`:`close exception #${id}.`));
  }

  const api={OPTIONS,option,field,tip,help,explain,confirmLine};
  if(typeof module==='object'&&module.exports)module.exports=api;
  if(root)root.FLExceptionsGuide=api;
})(typeof window==='undefined'?null:window);
