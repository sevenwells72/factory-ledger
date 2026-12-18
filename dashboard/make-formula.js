/* Formula-driven Make (docs/production/formula-driven-entry.md; make-entry simplification PR-1).
   FL's draft lists each recipe ingredient with ONE suggested lot. The worker taps the lot
   they really used (no typed code), opens "Change lot or pounds" only when something
   differed, and may add a second lot with its pounds. A suggestion is never confirmed
   until it is tapped. The browser only collects choices; FL re-checks and posts on Record. */
(function(root){
  const ui=root.FLLedger;
  // Spec D3 — must match formula_entry.REASONS (tests/test_formula_entry.py checks it).
  const reasons=[['out_of_stock','Out of stock','Sin existencias',false],['not_used','Not used','No se usó',false],['substituted','Substituted','Sustituido',false],['quality_problem','Quality problem','Problema de calidad',false],['owner_instruction','Owner instruction','Instrucción del dueño',false],['other','Other','Otro',true]];
  ui.makeReasons=reasons;
  ui.makeReasonSelect=function(host,name,value=''){const label=ui.el('label',ui.t('Reason','Motivo'),host),select=ui.el('select',undefined,label);select.name=name;ui.el('option',ui.t('Choose reason','Elige motivo'),select).value='';reasons.forEach(([code,en,es])=>{const o=ui.el('option',ui.t(en,es),select);o.value=code;});select.value=value||'';return select;};
  const round=n=>Math.round(n*100)/100;
  // A typed amount is kept exactly as typed. Negative or unreadable pounds are invalid
  // (never treated as 0 / Not used); only the "Not used (0 lb)" button marks an ingredient unused.
  function pounds(input){const raw=String(input.value??'').trim();if(raw==='')return {value:0,invalid:input.validity?.badInput===true};const n=Number(raw);return Number.isFinite(n)&&n>=0?{value:n,invalid:false}:{value:0,invalid:true};}
  const plural=(n,one,many)=>n===1?one:many;
  // Supplier lot as FL stores it: pooled stock never names one supplier lot.
  function supplierText(c){const s=c?.supplier_lot;if(!s)return null;if(s.kind==='pooled')return s.codes?.length?ui.t('supplier lots '+s.codes.join(', ')+' (pooled)','lotes proveedor '+s.codes.join(', ')+' (mezclado)'):ui.t('pooled — no single supplier lot','mezclado — sin un solo lote de proveedor');if(s.kind==='no_lot')return ui.t('no lot on label','sin lote en la etiqueta');if(s.kind==='not_recorded')return ui.t('supplier lot not recorded','lote de proveedor no registrado');return ui.t('supplier lot '+s.code,'lote proveedor '+s.code);}
  function lotText(c,code){const parts=[...(c?.coconut_type?[c.coconut_type]:[]),c?.lot_code||code];const s=supplierText(c);if(s)parts.push(s);if(c?.received_on)parts.push(ui.t('received '+c.received_on,'recibido '+c.received_on));const book=c?.book_lb;if(book!=null)parts.push(book>0?ui.t('on books '+ui.formatNumber(book)+' lb','en sistema '+ui.formatNumber(book)+' lb'):ui.t('on books '+ui.formatNumber(book)+' lb (none available)','en sistema '+ui.formatNumber(book)+' lb (nada disponible)'));else if(c?.available_lb!=null)parts.push(ui.formatNumber(c.available_lb)+' lb');if(c?.kosher_tier==='extra_kosher')parts.push('YOSHON');if(c?.kosher_hold)parts.push(ui.t('not Yoshon — the batch will be put ON HOLD','no es Yoshon — la tanda quedará RETENIDA'));else if(c?.kosher_allowed===false)parts.push(ui.t('not for this batch — needs Override','no es para esta tanda — requiere Excepción'));return parts.map(String).join(' · ');}
  ui.formulaEntry=function(card,block,{confirmations=[],dirty=()=>{},update=()=>{},changed=()=>{},switchCoconut=(to,from,total,restore)=>restore(),checkHost=card}={}){
    const pansEn=block.pans+plural(block.pans,' pan',' pans'),pansEs=block.pans+plural(block.pans,' bandeja',' bandejas');
    const weighedEn=block.weighed_output_lb!=null?' Weighed output: '+ui.formatNumber(block.weighed_output_lb)+' lb (booked on the batch lot).':'',weighedEs=block.weighed_output_lb!=null?' Peso de salida: '+ui.formatNumber(block.weighed_output_lb)+' lb (se registra en el lote).':'';
    const intro=ui.el('p',ui.t(pansEn+' × '+ui.formatNumber(block.pan_lb)+' lb = '+ui.formatNumber(block.output_lb)+' lb.'+weighedEn+' Tap the lot you used for each ingredient. Open "Change lot or pounds" only if something was different.',pansEs+' × '+ui.formatNumber(block.pan_lb)+' lb = '+ui.formatNumber(block.output_lb)+' lb.'+weighedEs+' Toca el lote que usaste para cada ingrediente. Abre "Cambiar lote o libras" solo si algo fue diferente.'),card);intro.className='muted';intro.dataset.formulaSummary='';
    const previous=new Map(confirmations.map(c=>[c.lot_id,c])),cards=[];let lastEdited=null;
    const byRole=role=>cards.find(c=>c.ing.swap_role===role);
    function swapLb(){const from=byRole('from'),to=byRole('to');if(!block.swap||!from||!to)return 0;return Math.max(0,round(Math.min(from.ing.standard_lb-from.sum(),to.sum()-to.ing.standard_lb)));}
    let check=null;
    function refreshAll(){cards.forEach(c=>c.refresh());if(check)check.disabled=invalidCount()>0;changed();}
    for(const ing of block.ingredients){
      const box=ui.el('fieldset',undefined,card);box.className='formula-ingredient';box.dataset.productId=String(ing.product_id);
      const touch=()=>{lastEdited=box;dirty();};
      const legend=ui.el('legend',ing.product_name||'—',box);
      // B75: say why the regular lot is suggested. A Sunshine or Setton batch draws Yoshon first whenever any is in stock.
      if(ing.candidates.some(c=>c.kosher_hold)&&!ing.candidates.some(c=>c.kosher_tier==='extra_kosher')){const p=ui.el('p',ui.t('No Yoshon '+(ing.product_name||'oats')+' in stock. The regular lot is suggested instead; with it, the batch is saved ON HOLD.','No hay '+(ing.product_name||'avena')+' Yoshon en inventario. Se sugiere el lote regular; con ese lote, la tanda se guarda y queda RETENIDA.'),box);p.className='notice';p.dataset.noYoshon='';}
      if(ing.substituted_for){const p=ui.el('p',ui.t('Swapped in for a recipe ingredient.','Sustituye a un ingrediente de la receta.'),box);p.className='muted';}
      if(ing.swap_role==='to'){const p=ui.el('p',ui.t('Rolled oats can replace missing oat bran pound for pound; the swapped pounds count toward the oat bran recipe.','La avena en hojuelas puede reemplazar el salvado de avena que falta libra por libra; esas libras cuentan para la receta del salvado.'),box);p.className='muted';}
      // Card A03: Macaroon or Medium Desiccated. The card starts on the last granola Make's coconut; one tap switches.
      let coconutButtons=[],coconutNote=null;
      if(ing.coconut){const choose=ui.el('div',undefined,box);choose.className='coconut-choice';choose.setAttribute('role','radiogroup');choose.setAttribute('aria-label',String(ui.t('Which coconut?','¿Cuál coco?')));
        coconutButtons=ing.coconut.options.map(o=>{const b=ui.el('button',o.type,choose);b.type='button';b.setAttribute('role','radio');b.dataset.coconut=String(o.product_id);
          b.onclick=()=>{if(b.disabled||b.dataset.on==='true')return;coconutButtons.forEach(x=>{x.disabled=true;});switchCoconut(o.product_id,ing.product_id,sum(),()=>coconutButtons.forEach(x=>{x.disabled=false;}));};return b;});
        coconutNote=ui.el('p','',box);coconutNote.className='muted';coconutNote.dataset.coconutNote='';}
      const std=ui.el('p',ui.t('Recipe: '+ui.formatNumber(ing.standard_lb)+' lb'+(ing.coconut?' '+ing.coconut.recipe_type:''),'Receta: '+ui.formatNumber(ing.standard_lb)+' lb'+(ing.coconut?' '+ing.coconut.recipe_type:'')),box);std.dataset.standard=String(ing.standard_lb);std.className='muted';
      const total=ui.el('p','',box);total.dataset.total='';total.setAttribute('role','status');
      const picks=ui.el('div',undefined,box);picks.className='formula-picks';
      // Everything that changes the plan lives behind one toggle (collapsed by default).
      const edit=ui.el('details',undefined,box);edit.className='formula-edit';ui.el('summary',ui.t('Change lot or pounds','Cambiar lote o libras'),edit);
      const rows=ui.el('div',undefined,edit);rows.className='formula-bags';const bags=[];
      const reasonArea=ui.el('div',undefined,box);reasonArea.className='formula-reason';
      const reason=ui.makeReasonSelect(reasonArea,'ingredient_reason',ing.reason_code),noteLabel=ui.el('label',ui.t('Note (required for Other)','Nota (obligatoria para Otro)'),reasonArea),note=ui.el('input',undefined,noteLabel);note.name='ingredient_note';note.value=ing.note||'';note.maxLength=2000;
      function sum(){return round(bags.reduce((n,b)=>n+pounds(b.lb).value,0));}
      const invalid=()=>bags.filter(b=>pounds(b.lb).invalid).length;
      // Oat bran + the oats that replace it are checked against the recipe bran;
      // the oats card is checked without those pounds (formula_entry.review).
      function refresh(){paintCoconut();const used=sum(),swap=swapLb(),role=ing.swap_role,checked=role==='from'?round(used+swap):role==='to'?round(used-swap):used,swapped=role==='from'&&swap>0;
        const pct=ing.standard_lb>0?Math.round((checked-ing.standard_lb)/ing.standard_lb*1000)/10:0,over=ing.standard_lb>0?Math.abs(checked-ing.standard_lb)>ing.standard_lb*block.tolerance_pct/100+1e-9:checked>0.005;
        const diff=pct?' ('+(pct>0?'+':'')+pct+'%)':'';
        ui.setText(legend,swapped?ui.t((block.swap.from_name||'oat bran')+' → '+(block.swap.to_name||'rolled oats')+' (swap)',(block.swap.from_name||'salvado de avena')+' → '+(block.swap.to_name||'avena')+' (sustitución)'):(ing.product_name||'—'));
        const amount=swapped?ui.t(ui.formatNumber(used)+' lb + '+ui.formatNumber(swap)+' lb '+(block.swap.to_name||'rolled oats')+' = '+ui.formatNumber(checked)+' lb',ui.formatNumber(used)+' lb + '+ui.formatNumber(swap)+' lb '+(block.swap.to_name||'avena')+' = '+ui.formatNumber(checked)+' lb')
          :role==='to'&&swap>0?ui.t(ui.formatNumber(used)+' lb ('+ui.formatNumber(swap)+' lb replace oat bran)',ui.formatNumber(used)+' lb ('+ui.formatNumber(swap)+' lb reemplazan salvado)'):ui.formatNumber(used)+' lb';
        // "Not used" only when no lot rows are left (the Not used button, or FL's draft of it).
        const bad=invalid(),zero=!bags.length&&!swapped&&ing.standard_lb>0,noPounds=!bad&&bags.length>0&&used<=0&&!swapped&&ing.standard_lb>0;
        if(bad){ui.setText(total,ui.t('Pounds cannot be negative — fix the amount below. Nothing is recorded until it is fixed.','Las libras no pueden ser negativas — corrige la cantidad abajo. No se registra nada hasta corregirla.'));total.className='bad';total.dataset.over='false';total.dataset.invalid='true';reasonArea.hidden=true;edit.open=true;bags.forEach(b=>b.paint());return;}
        total.dataset.invalid='false';
        if(noPounds){ui.setText(total,ui.t('0 lb entered. Enter the pounds you used, or tap "Not used (0 lb)" if this ingredient was not used.','0 lb escritas. Escribe las libras que usaste, o toca "No se usó (0 lb)" si no usaste este ingrediente.'));total.className='notice';total.dataset.over='false';reasonArea.hidden=true;bags.forEach(b=>b.paint());return;}
        ui.setText(total,zero?ui.t('Not used — 0 lb. Choose a reason.','No se usó — 0 lb. Elige un motivo.'):over?ui.t('Using '+amount+diff+' — more than 10% off the recipe; the owner will review it.','Usando '+amount+diff+' — más de 10% diferente de la receta; el dueño lo revisará.'):ui.t('Using '+amount+diff,'Usando '+amount+diff));
        total.className=!zero&&!over?'muted':'notice';total.dataset.over=String(over&&!zero);
        reasonArea.hidden=!zero;if(zero)edit.open=true;bags.forEach(b=>b.paint());}
      // The lots decide: the lit button follows the lots on the card, so picking a lot of the other coconut moves it.
      function coconutPounds(){const lots=[...ing.candidates,...(ing.unstocked_lots||[])],by={};for(const b of bags){const c=lots.find(l=>String(l.lot_id)===b.lot.value);if(c?.product_id)by[c.product_id]=(by[c.product_id]||0)+pounds(b.lb).value;}return by;}
      // Same rule as the server (coconut_choice._from_line): the other coconut only when more of it was used.
      function coconutUsed(){const by=coconutPounds(),other=ing.coconut.options.find(o=>o.product_id!==ing.product_id)?.product_id;return (by[other]||0)>(by[ing.product_id]||0)?other:ing.product_id;}
      function paintCoconut(){if(!ing.coconut)return;const by=coconutPounds();
        const inUse=ing.coconut.options.filter(o=>by[o.product_id]>0),both=inUse.length>1,on=both?null:(inUse[0]?.product_id??ing.coconut.chosen_product_id);
        coconutButtons.forEach(b=>{const lit=on===null||b.dataset.coconut===String(on),only=on!==null&&lit;b.dataset.on=String(only);b.setAttribute('aria-checked',String(only));b.className=lit?'coconut-type selected':'coconut-type';});
        ui.setText(coconutNote,both?ui.t('Both coconuts are used in this batch.','Esta tanda usa los dos cocos.'):ing.coconut.from_last_make&&on===ing.coconut.chosen_product_id?ui.t('Same as the last granola Make. Tap the other one if you opened a different coconut.','Igual que en la última producción de granola. Toca el otro si abriste un coco diferente.'):ui.t('Tap the coconut you used. Either one is fine.','Toca el coco que usaste. Cualquiera de los dos está bien.'));}
      const item={ing,bags,reason,note,box,edit,sum,refresh,invalid,coconutUsed};cards.push(item);
      function addBag(bag){
        const row=ui.el('fieldset',undefined,rows);row.className='formula-bag';
        const lb=ui.el('input');lb.name='bag_lb';lb.type='number';lb.step='any';lb.min='0';lb.inputMode='decimal';lb.value=bag?.quantity_lb!=null?String(bag.quantity_lb):'';
        // The compact view: one big button per lot. A tap is the worker's confirmation.
        const pick=ui.el('div',undefined,picks);pick.className='formula-pick';
        const confirm=ui.el('button','',pick);confirm.type='button';confirm.className='lot-confirm';confirm.dataset.lotConfirm='';
        const state=ui.el('p','',pick);state.dataset.bagState='';
        const short=ui.el('p','',pick);short.className='notice';short.dataset.bagShort='';short.hidden=true;
        const error=ui.el('p','',pick);error.className='bad';error.dataset.bagError='';error.setAttribute('role','alert');error.hidden=true;
        // Lot list (radio buttons): tapping another lot is the intentional switch.
        ui.el('p',ui.t('Lot used','Lote usado'),row).className='formula-list-label';
        const list=ui.el('div',undefined,row);list.className='lot-list';list.setAttribute('role','radiogroup');
        const lbLabel=ui.el('label',ui.t('lb from this lot','lb de este lote'),row);lbLabel.append(lb);
        const remove=ui.el('button',ui.t('Remove this lot','Quitar este lote'),row);remove.type='button';remove.className='secondary';
        const prev=bag?.lot_id&&previous.get(bag.lot_id);
        const entry={row,pick,lb,lot:{value:bag?.lot_id?String(bag.lot_id):''},code:bag?.lot_code||'',
          // Evidence FL already accepted (any method), or a tap on this screen.
          evidence:bag?.confirmed?(prev||{lot_id:bag.lot_id,method:bag.confirmation_method||'selected',value:bag.lot_code}):null,paint,candidate};
        // A lot already chosen keeps its full identity even at 0 or negative book stock (FL sends it).
        const options=[...ing.candidates];if(bag?.lot_id&&!options.some(c=>c.lot_id===bag.lot_id)){const known=(ing.unstocked_lots||[]).find(l=>l.lot_id===bag.lot_id);options.unshift({...(known||{lot_id:bag.lot_id,lot_code:bag.lot_code,available_lb:null}),zero:true});}
        const choices=options.map((c,index)=>{const b=ui.el('button',lotText(c),list);b.type='button';b.setAttribute('role','radio');b.dataset.lotId=String(c.lot_id);
          if(c.staged_lb)ui.el('span',c.staged_lb+ui.t(' lb staged',' lb preparadas'),b);
          if((ing.coconut?options.find(x=>x.product_id===c.product_id&&!x.zero)===c:index===0)&&!c.zero&&c.kosher_allowed!==false)ui.el('span',ui.t(' · oldest',' · más antiguo'),b).className='muted';if(c.kosher_allowed===false)b.dataset.kosherBlocked='';
          b.onclick=()=>choose(c);return b;});
        function candidate(){return options.find(c=>String(c.lot_id)===entry.lot.value);}
        function choose(c){
          if(item.startSplit?.(entry,c))return;
          const same=String(c.lot_id)===entry.lot.value;
          if(!same){
            entry.needsRegularLb=c.kosher_hold&&!!entry.lot.value;
            if(entry.needsRegularLb){lb.value='';lb.focus?.();}
          }
          entry.lot.value=String(c.lot_id);entry.code=c.lot_code;entry.evidence={lot_id:c.lot_id,method:'selected',value:c.lot_code};
          // Spec D7: a different lot changes the plan (FL re-checks); the same lot is only a confirmation.
          refreshAll();if(!same)touch();}
        function paint(){const c=candidate(),ok=!!entry.evidence&&entry.lot.value!=='',amount=pounds(lb);
          error.hidden=!amount.invalid;lb.setAttribute('aria-invalid',String(amount.invalid));
          if(amount.invalid)ui.setText(error,ui.t('"'+lb.value+'" lb is not allowed: pounds cannot be negative. Enter 0 or more for this lot.','"'+lb.value+'" lb no es válido: las libras no pueden ser negativas. Escribe 0 o más para este lote.'));
          ui.setText(confirm,entry.lot.value?(ok?ui.t('✓ ','✓ '):ui.t('Tap to confirm: ','Toca para confirmar: '))+lotText(c,entry.code):ui.t('Choose a lot in "Change lot or pounds"','Elige un lote en "Cambiar lote o libras"'));
          confirm.className=ok?'lot-confirm confirmed':'lot-confirm';confirm.setAttribute('aria-pressed',String(ok));confirm.disabled=!entry.lot.value;
          // An invalid amount never reads as "Confirmed — 0 lb": the lot stays confirmed, the pounds do not.
          if(amount.invalid){ui.setText(state,ok?ui.t('Lot confirmed — pounds "'+lb.value+'" must be fixed','Lote confirmado — corrige las libras "'+lb.value+'"'):ui.t('Not confirmed — fix the pounds and tap the lot you used','Sin confirmar — corrige las libras y toca el lote que usaste'));state.className='bad';}
          else{ui.setText(state,ok?ui.t('Confirmed — '+ui.formatNumber(amount.value)+' lb from this lot','Confirmado — '+ui.formatNumber(amount.value)+' lb de este lote'):ui.t('Not confirmed — tap the lot you used','Sin confirmar — toca el lote que usaste'));state.className=ok?'good':'muted';}
          choices.forEach(b=>{const on=b.dataset.lotId===entry.lot.value;b.setAttribute('aria-checked',String(on));b.className=on?'lot-choice selected':'lot-choice';});
          const want=amount.value,book=c?.book_lb??c?.available_lb??(c?.zero?0:null),have=book==null?null:Math.max(book,0);
          short.hidden=!(have!=null&&want>have+0.005);
          // Same numbers as FL's shortage warning: book before, pounds used, NEW shortage, book after.
          const extra=round(want-(have||0)),after=book==null?null:round(book-want),f=ui.formatNumber;
          if(!short.hidden&&book<=0)ui.setText(short,ui.t('This lot is already at '+f(book)+' lb on the books — none available. Using '+f(want)+' lb adds '+f(extra)+' lb of shortage; book balance after: '+f(after)+' lb. If you also used another lot, open "Change lot or pounds" and add it with its pounds.','Este lote ya está en '+f(book)+' lb en el sistema — nada disponible. Usar '+f(want)+' lb agrega '+f(extra)+' lb de faltante; saldo en el sistema después: '+f(after)+' lb. Si también usaste otro lote, abre "Cambiar lote o libras" y agrégalo con sus libras.'));
          else if(!short.hidden)ui.setText(short,ui.t('This lot shows only '+f(have)+' lb on the books. Using '+f(want)+' lb is '+f(extra)+' lb more than it has (recorded as a shortage on this lot); book balance after: '+f(after)+' lb. If you also used another lot, open "Change lot or pounds" and add it with its pounds.','Este lote solo tiene '+f(have)+' lb en el sistema. Usar '+f(want)+' lb son '+f(extra)+' lb más de lo que tiene (se registra como faltante en este lote); saldo en el sistema después: '+f(after)+' lb. Si también usaste otro lote, abre "Cambiar lote o libras" y agrégalo con sus libras.'));}
        confirm.onclick=()=>{if(!entry.lot.value)return;entry.evidence=entry.evidence?null:{lot_id:Number(entry.lot.value),method:'selected',value:entry.code};refreshAll();};
        lb.oninput=lb.onchange=()=>{refreshAll();touch();};
        remove.onclick=()=>{
          const index=bags.indexOf(entry),moved=pounds(lb).value;
          bags.splice(index,1);row.remove();pick.remove();
          const target=bags[index-1]||bags[index];
          // A blank row can later become regular oats. Only move weight to a known safe lot.
          if(target&&moved&&!pounds(target.lb).invalid&&(!regular.length||target.candidate()?.kosher_tier==='extra_kosher'))
            target.lb.value=String(round(pounds(target.lb).value+moved));
          refreshAll();touch();
        };
        bags.push(entry);return entry;
      }
      ing.bags.forEach(bag=>{
        if(!bag.choose_actual){addBag(bag);return;}
        edit.open=true;
        ui.el('p',ui.t('No Yoshon oats staged. Choose the lot actually used.','No hay avena Yoshon preparada. Elige el lote usado.'),edit);
        addBag({quantity_lb:bag.quantity_lb});
      });
      // B74: a short book balance is not evidence that regular oats were used.
      // Only an explicit lot and amount can move pounds off the Yoshon line.
      const original=bags[0],yoshon=ing.candidates.find(c=>c.kosher_tier==='extra_kosher'&&String(c.lot_id)===original?.lot.value);
      const regular=[...ing.candidates,...(ing.unstocked_lots||[])].filter(c=>c.kosher_hold&&c.kosher_tier==='regular');
      const planned=original&&pounds(original.lb).value;
      if(bags.length===1&&regular.length&&yoshon&&planned>(yoshon.book_lb??yoshon.available_lb)+0.005){
        const panel=ui.el('div',undefined,box);panel.dataset.yoshonShort='';
        ui.el('p',ui.t('The shortage stays on the Yoshon lot. If you also used regular oats, enter the actual lot and pounds. The batch will go on hold and Michael will be notified.',
          'El faltante queda en el lote Yoshon. Si también usaste avena regular, indica el lote y las libras reales. La tanda quedará retenida y se avisará a Michael.'),panel);
        const select=ui.el('select',undefined,ui.el('label',ui.t('Regular oats used','Avena regular usada'),panel));
        select.name='regular_oats_lot';
        ui.el('option',ui.t('No regular oats','Sin avena regular'),select).value='';
        for(const c of regular)ui.el('option',lotText(c),select).value=String(c.lot_id);
        const label=ui.el('label',ui.t('Actual regular oats (lb)','Avena regular usada (lb)'),panel);
        const amount=ui.el('input',undefined,label);amount.name='regular_oats_lb';amount.type='number';amount.step='0.01';amount.min='0.01';amount.max=String(planned);amount.inputMode='decimal';
        const apply=ui.el('button',ui.t('Confirm regular oats','Confirmar avena regular'),panel);apply.type='button';apply.className='secondary';
        const hint=ui.el('p','',panel);hint.setAttribute('role','status');
        const pending=()=>!panel.hidden&&!!select.value;
        item.pendingSplit=pending;
        const sync=()=>{
          label.hidden=apply.hidden=hint.hidden=!pending();
          if(!pending()){amount.value='';return;}
          const {value,invalid}=pounds(amount);
          apply.disabled=invalid||value<=0||value>planned||round(value)!==value;
          ui.setText(hint,apply.disabled?ui.t('Enter more than 0 and at most '+planned+' lb, up to two decimal places.',
            'Escribe más de 0 y hasta '+planned+' lb, con un máximo de dos decimales.'):
            ui.t(round(planned-value)+' lb Yoshon + '+value+' lb regular',round(planned-value)+' lb Yoshon + '+value+' lb regular'));
        };
        select.onchange=amount.oninput=()=>{sync();touch();};
        // The ordinary lot switch must not carry the whole suggested weight onto regular oats.
        item.startSplit=(entry,c)=>{
          if(panel.hidden||entry!==original||!regular.includes(c))return false;
          select.value=String(c.lot_id);select.onchange();amount.focus?.();return true;
        };
        item.refresh=()=>{
          refresh();
          panel.hidden=bags.length!==1||bags[0]!==original||original.lot.value!==String(yoshon.lot_id)||pounds(original.lb).value!==planned;
          if(panel.hidden){select.value='';sync();}
        };
        apply.onclick=()=>{
          sync();const c=regular.find(r=>String(r.lot_id)===select.value);
          if(!c||!pending()||apply.disabled)return;
          const lb=pounds(amount).value;
          if(lb===planned){bags.pop();original.row.remove();original.pick.remove();}
          else original.lb.value=String(round(planned-lb));
          const added=addBag({lot_id:c.lot_id,lot_code:c.lot_code,quantity_lb:lb});
          added.evidence={lot_id:c.lot_id,method:'selected',value:c.lot_code};
          refreshAll();touch();
        };
        sync();
      }
      if(!ing.bags.length&&ing.standard_lb>0)edit.open=true;
      const tools=ui.el('div',undefined,edit);tools.className='formula-tools';
      const add=ui.el('button',ui.t('Add another lot','Agregar otro lote'),tools);add.type='button';add.className='secondary';
      // A second lot starts with no lot chosen and no pounds: the worker picks both.
      add.onclick=()=>{addBag(null);edit.open=true;refreshAll();touch();};
      const none=ui.el('button',ui.t('Not used (0 lb)','No se usó (0 lb)'),tools);none.type='button';none.className='secondary';
      none.onclick=()=>{bags.splice(0).forEach(b=>{b.row.remove();b.pick.remove();});refreshAll();touch();};
      reason.onchange=note.oninput=touch;
    }
    refreshAll();
    const problem=ui.el('p','',checkHost);problem.className='bad';problem.hidden=true;problem.setAttribute('role','alert');
    const kept=bags=>bags.filter(b=>b.lot.value&&!pounds(b.lb).invalid&&pounds(b.lb).value>0);
    function selections(){return cards.flatMap(c=>kept(c.bags)).filter(b=>b.evidence).map(b=>({lot_id:Number(b.lot.value),method:b.evidence.method,value:b.evidence.value}));}
    function pending(){return cards.flatMap(c=>kept(c.bags)).filter(b=>!b.evidence).length;}
    function invalidCount(){return cards.reduce((n,c)=>n+c.invalid(),0);}
    function read(){const lines=[];let issue=null;
      for(const {ing,bags,reason,note,invalid,pendingSplit} of cards){const used=kept(bags);
        if(bags.some(b=>b.needsRegularLb&&!pounds(b.lb).value))issue=issue||ui.t('Enter the regular oats you used in pounds or remove that lot.','Escribe las libras de avena regular que usaste o quita ese lote.');
        if(pendingSplit?.())issue=issue||ui.t('Confirm the regular oats or choose No regular oats.','Confirma la avena regular o elige Sin avena regular.');
        if(invalid())issue=issue||ui.t('Pounds cannot be negative ('+ing.product_name+'). Fix the amount; nothing was changed.','Las libras no pueden ser negativas ('+ing.product_name+'). Corrige la cantidad; no se cambió nada.');
        if(bags.length&&!used.length&&!invalid()&&ing.standard_lb>0&&!(ing.swap_role==='from'&&swapLb()>0))issue=issue||ui.t('Enter the pounds used for '+ing.product_name+', or tap "Not used (0 lb)".','Escribe las libras usadas de '+ing.product_name+', o toca "No se usó (0 lb)".');
        if(bags.some(b=>!b.lot.value&&pounds(b.lb).value>0))issue=issue||ui.t('Choose a lot for every pound entered ('+ing.product_name+').','Elige un lote para cada libra escrita ('+ing.product_name+').');
        const zero=!used.length&&ing.standard_lb>0&&!(ing.swap_role==='from'&&swapLb()>0);lines.push({ingredient_product_id:ing.product_id,bags:used.map(b=>({lot_id:Number(b.lot.value),quantity_lb:Number(b.lb.value)})),reason_code:zero&&reason.value?reason.value:null,note:zero&&note.value.trim()?note.value.trim():null});}
      return {lines,confirmations:selections(),issue};}
    check=ui.el('button',ui.t('Check lots and pounds → new draft','Verificar lotes y libras → nuevo borrador'),checkHost);check.type='button';check.dataset.formulaUpdate='';check.disabled=invalidCount()>0;
    check.onclick=()=>{if(check.disabled)return;const {lines,confirmations:next,issue}=read();if(issue){problem.hidden=false;ui.setText(problem,issue);return;}problem.hidden=true;update(lines,next);};
    return {read,coconut:()=>cards.find(c=>c.ing.coconut)?.coconutUsed(),check,selections,pending,invalid:invalidCount,anchor:()=>lastEdited};
  };
})(window);
