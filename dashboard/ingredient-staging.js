// Separate form so a staging movement never submits a Make.
window.ingredientStaging = (ui, parent, invalidate) => {
  const {el, t} = ui;
  const panel = el('details', undefined, parent);
  panel.className = 'panel';
  panel.hidden = true;
  // Keep the ordinary entry screen usable even if the availability check fails.
  ui.request('/ingredient-staging?availability_only=1', undefined, {read:true})
    .then(data => { panel.hidden = !data.available; })
    .catch(() => { panel.hidden = true; });
  el('summary', t('Ingredient staging','Preparación de ingredientes'), panel);
  const status = el('p', '', panel);
  status.setAttribute('role', 'status');
  const area = el('div', undefined, panel);
  async function load() {
    area.replaceChildren();
    try {
      const data = await ui.request('/ingredient-staging', undefined, {read:true});
      if (!data.available) {
        status.textContent = t('Staging is not enabled yet.', 'La preparación aún no está activa.');
        return;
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
        choices.push({text, id:row.id});
        if (row.staged_lb > 0) {
          if (!sections.has(section)) {
            const group = el('section', undefined, area);
            el('h3', label, group);
            sections.set(section, group);
          }
          el('p', text, sections.get(section));
        }
      }
      function findLots() {
        lot.length = 1;
        const query = filter.value.trim().toLowerCase();
        for(const item of choices) {
          if(item.text.toLowerCase().includes(query)) el('option',item.text,lot).value=item.id;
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
      const save = el('button', t('Record movement','Registrar movimiento'), form);
      let key = crypto.randomUUID();
      form.oninput = () => { key = crypto.randomUUID(); };
      form.onsubmit = async event => {
        event.preventDefault();
        if (save.disabled) return;
        save.disabled = true;
        try {
          const result = await ui.request('/ingredient-staging', {
            request_id:key, lot_id:Number(lot.value), kind:kind.value, pounds:pounds.value
          });
          if (!panel.isConnected) return;
          invalidate();
          status.textContent = t('Saved movement #','Movimiento guardado #') + result.id;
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
