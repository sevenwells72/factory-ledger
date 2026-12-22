// Separate form so a staging movement never submits a Make.
window.ingredientStaging = (ui, parent, invalidate) => {
  const {el, t} = ui;
  const panel = el('details', undefined, parent);
  panel.className = 'panel';
  panel.hidden = true;
  // Keep the ordinary entry screen usable even if the availability check fails.
  ui.request('/ingredient-staging?availability_only=1', undefined, {read:true})
    .then(data => { panel.hidden = !(data.available && data.can_stage === true); })
    .catch(() => { panel.hidden = true; });
  el('summary', t('Ingredient staging','Preparación de ingredientes'), panel);
  const status = el('p', '', panel);
  status.setAttribute('role', 'status');
  const area = el('div', undefined, panel);
  async function load() {
    area.replaceChildren();
    try {
      const data = await ui.request('/ingredient-staging', undefined, {read:true});
      if (!data.available || data.can_stage !== true) {
        panel.hidden = true;
        status.textContent = t('Staging is not enabled yet.', 'La preparación aún no está activa.');
        return;
      }
      for (const fault of data.faults || []) {
        el('p', t('Staging record not saved for Make #', 'Preparación no guardada para Producción #') +
          fault.transaction_id + t(': enter it by hand', ': regístrala a mano'), area);
      }
      const review = data.differences || [];
      if (review.length) {
        el('h3', t('Differences to review','Diferencias para revisar'),area);
        for (const r of review) {
          const source = r.transaction_id ? t('Make #','Producción #')+r.transaction_id :
            t('Movement #','Movimiento #')+r.movement_id;
          const reason = r.transaction_id ? t(' lb used beyond staging',' lb usadas de más') :
            r.kind==='return' ? t(' lb returned above staging',' lb devueltas de más') :
            t(' lb staged above book stock',' lb preparadas por encima del saldo');
          el('p',source+' · '+r.name+' · '+r.lot_code+' · '+r.difference_lb+reason,area);
        }
      }
      const form = el('form', undefined, area);
      const field = (en, es, tag) => el(tag, undefined, el('label', t(en, es), form));
      const filter = field('Find ingredient or lot','Buscar ingrediente o lote','input');
      filter.type = 'search';
      el('p', t('The list shows lots with pounds in FL or in staging. Search to find any other lot.','La lista muestra los lotes con libras en FL o en preparación. Busca para encontrar cualquier otro lote.'), form);
      const choices = [];
      const lot = field('Ingredient and lot','Ingrediente y lote','select');
      el('option', t('Choose a lot','Elige un lote'), lot).value = '';
      const sections = new Map();
      for (const row of data.lots) {
        const section = row.oats_section;
        const label = section === 'Yoshon' ? t('Yoshon oats','Avena Yoshon') :
          section === 'Regular' ? t('Regular oats','Avena regular') : t('Other ingredients','Otros ingredientes');
        const text = (section ? label + ' · ' : '') + row.name + ' · ' + row.lot_code + ' · ' +
          t('Supplier lots ','Lotes del proveedor ') + (row.supplier_lots?.join(', ') || t('unknown','desconocidos')) +
          t(' · Delivered ',' · Entregado ') + (row.delivery_date || t('unknown','sin fecha')) + ' · ' + row.staged_lb +
          t(' lb staged',' lb preparadas') + ' / ' + row.book_lb + t(' lb total',' lb en total');
        choices.push({text, id:row.id, held:Number(row.book_lb)>0||Number(row.staged_lb)>0});
        if (row.staged_lb > 0) {
          if (!sections.has(section)) {
            const group = el('section', undefined, area);
            el('h3', label, group);
            sections.set(section, group);
          }
          el('p', text, sections.get(section));
          for(const [label,lb] of Object.entries(row.labels||{}))
            el('p',label+' · '+lb+' lb',sections.get(section));
        }
      }
      function findLots() {
        lot.length = 1;
        const query = filter.value.trim().toLowerCase();
        // Issue 490, item 5: without a search, only lots with pounds in the book or in staging.
        // A search still finds every lot, so a bag FL reads as empty can always be staged.
        for(const item of choices) {
          if(query ? item.text.toLowerCase().includes(query) : item.held) el('option',item.text,lot).value=item.id;
        }
        lot.onchange?.();
      }
      filter.oninput = findLots;
      findLots();
      lot.required = true;
      const kind = field('Movement','Movimiento','select');
      el('option', t('Stage','Preparar'), kind).value = 'stage';
      el('option', t('Return to storage','Devolver al almacén'), kind).value = 'return';
      const pounds = field('Pounds','Libras','input');
      Object.assign(pounds, {type:'number', min:'0.0001', step:'0.0001', required:true});
      if (data.counting) {
        const weekly = el('details',undefined,area);
        el('summary', t('Weekly count','Conteo semanal'),weekly);
        el('p', data.last_count ? t('Last count ','Último conteo ')+data.last_count :
          t('No previous count','Sin conteo anterior'),weekly);
        el('p',t('Enter actual pounds only where different. Leave matches blank. Differences correct stock unless FL asks for a whole-lot count.',
          'Escribe las libras reales solo si hay diferencias. Deja en blanco si coincide. Las diferencias corrigen el inventario salvo que FL pida contar el lote completo.'),weekly);
        const countForm = el('form',undefined,weekly);
        const fields = [];
        function add(row) {
          const box = el('fieldset',undefined,countForm);
          el('legend',row.name+' · '+row.lot_code+' · '+(row.bag_label||'')+' · '+row.staged_lb+' lb',box);
          const lb = el('input',undefined,el('label',t('Actual lb','Libras reales'),box));
          Object.assign(lb,{type:'number',min:'0',step:'0.0001'});
          const reason = el('input',undefined,el('label',t('Reason for difference','Motivo de diferencia'),box));
          lb.oninput = () => {reason.required=lb.value!=='' && Number(lb.value)!==row.staged_lb;};
          fields.push({row,lb,reason});
        }
        for(const r of data.lots.filter(r=>r.staged_lb>0)){
          if(data.labels && r.coconut){
            for(const [bag_label,staged_lb] of Object.entries(r.labels))add({...r,bag_label,staged_lb});
          }else add(r);
        }
        const other=el('button',t('Add the lot selected above','Agregar el lote seleccionado arriba'),countForm);
        other.type='button';
        other.onclick=()=>{
          const row=data.lots.find(r=>r.id===Number(lot.value));
          if(!row)return;
          const code=data.labels&&row.coconut?(missing.checked?'No lot on label':bag.value):undefined;
          if(data.labels&&row.coconut&&!code){bag.reportValidity();return;}
          if(!fields.some(f=>f.row.id===row.id&&f.row.bag_label===code))add({...row,bag_label:code,staged_lb:0});
        };
        const submit=el('button',t('Save weekly count','Guardar conteo semanal'),countForm);
        let request=crypto.randomUUID();
        countForm.oninput=()=>{request=crypto.randomUUID();};
        countForm.onsubmit=async e=>{
          e.preventDefault();
          if(submit.disabled)return;
          submit.disabled=true;
          const differences=fields.filter(f=>f.lb.value!=='' && Number(f.lb.value)!==f.row.staged_lb)
            .map(f=>({lot_id:f.row.id,bag_label:f.row.bag_label,counted_lb:f.lb.value,reason:f.reason.value}));
          try {
            const done=await ui.request('/ingredient-staging/count',{request_id:request,snapshot:data.snapshot,differences});
            if(!panel.isConnected)return;
            invalidate();
            status.textContent=t('Saved count #','Conteo guardado #')+done.id;
            if(done.pending_lot_ids?.length){
              const lots=data.lots.filter(r=>done.pending_lot_ids.includes(r.id)).map(r=>r.name+' · '+r.lot_code);
              status.textContent+=t('. Staging saved. Stock unchanged for these lots. Count each whole lot. ',
                '. Preparación guardada. Inventario sin cambios para estos lotes. Cuenta cada lote completo. ')+lots.join(', ')+' ';
              el('a',t('Open Counts','Abrir Conteos'),status).href='counts.html';
            }
            await load();
          } catch(error){status.textContent=error.message;submit.disabled=false;}
        };
      }
      const when = data.counting && field('Staged at (New York, blank for now)','Preparado a las (Nueva York, vacío para ahora)','input');
      if (when) {
        when.type='datetime-local';
        kind.onchange=()=>{when.disabled=kind.value!=='stage';};
      }
      const bag=field('Coconut supplier lot on bag','Lote del proveedor en la bolsa de coco','input');
      const bags=field('Bags moved (if known)','Sacos movidos (si se sabe)','input');
      Object.assign(bags,{type:'number',min:'1',step:'1'});
      const missing=field('No lot on label','Sin lote en la etiqueta','input');
      missing.type='checkbox';
      function labels(){
        const coconut=data.labels && data.lots.some(r=>r.id===Number(lot.value)&&r.coconut);
        bag.parentElement.hidden=missing.parentElement.hidden=!coconut;
        bags.parentElement.hidden=bags.disabled=!coconut||!data.bag_checks;
        bag.required=coconut&&!missing.checked;
        bag.disabled=!bag.required;
      }
      lot.onchange=()=>{bags.value=bag.value='';missing.checked=false;labels();};
      missing.onchange=labels;
      labels();
      const save = el('button', t('Record movement','Registrar movimiento'), form);
      let key = crypto.randomUUID();
      form.oninput = () => { key = crypto.randomUUID(); };
      form.onsubmit = async event => {
        event.preventDefault();
        if (save.disabled) return;
        save.disabled = true;
        try {
          const result = await ui.request('/ingredient-staging', {
            ...(when && !when.disabled && when.value ? {happened_at:when.value}:{}),
            ...(!bags.disabled && bags.value?{bags:Number(bags.value)}:{}),
            ...(!bag.parentElement.hidden?{bag_label:missing.checked?'No lot on label':bag.value}:{}),
            request_id:key, lot_id:Number(lot.value), kind:kind.value, pounds:pounds.value
          });
          if (!panel.isConnected) return;
          invalidate();
          status.textContent = t('Saved movement #','Movimiento guardado #') + result.id;
          if(result.bag_warning==='unlisted') status.textContent+=t(
            ' · Bag lot missing from the container list. Saved for Arturo to check.',
            ' · El lote no figura en la lista. Guardado para que Arturo lo revise.');
          if(result.bag_warning==='excess') status.textContent+=t(
            ' · More bags than arrived. Saved for Arturo to check.',
            ' · Hay más sacos de los recibidos. Guardado para que Arturo lo revise.');
          if (result.excess_return_lb) status.textContent += ' · ' + result.excess_return_lb +
            t(' lb returned above staging. Flagged for review.',' lb devueltas de más. Marcado para revisar.');
          if (result.over_book_lb) status.textContent += ' · ' + result.over_book_lb +
            t(' lb over book stock. Flagged for review.',' lb por encima del saldo. Marcado para revisar.');
          await load();
        } catch (error) { status.textContent = error.message; save.disabled = false; }
      };
    } catch (error) { status.textContent = error.message; }
  }
  panel.ontoggle = () => { if (panel.open && !area.childElementCount) load(); };
};
