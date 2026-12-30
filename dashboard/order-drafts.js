/* A saved Office form is separate from the expiring ticket used for Review. */
(() => {
  'use strict';
  const ui = FLLedger;
  const words = {
    customer: ['customer', 'cliente'], date: ['date wanted', 'fecha deseada'],
    products: ['products', 'productos'], quantities: ['quantities and units', 'cantidades y unidades']
  };
  function gaps(keys) {
    if (!keys.length) return ui.t('Ready for review', 'Listo para revisar');
    const list = i => keys.map(key => words[key][i]).join(', ');
    return ui.t('Missing: ' + list(0), 'Falta: ' + list(1));
  }

  function button(parent, en, es, click) {
    const b = ui.el('button', ui.t(en, es), parent);
    b.type = 'button';
    b.onclick = async () => {
      if (b.disabled) return;
      b.disabled = true;
      try { await click(); } catch (error) { if (b.isConnected) ui.failure(error); }
      finally { b.disabled = false; }
    };
    return b;
  }

  function original(parent, doc) {
    if (!doc?.original_name) return;
    button(parent, 'Download original · ' + doc.original_name, 'Descargar original · ' + doc.original_name, async () => {
      const file = await ui.request('/order-drafts/' + doc.id + '/original', undefined, {binary:true});
      if (!parent.isConnected) return;
      const link = document.createElement('a');
      link.download = 'original.' + (doc.original_type === 'application/pdf' ? 'pdf' : doc.original_type.split('/')[1]);
      link.href = URL.createObjectURL(file);
      link.click();
      setTimeout(() => URL.revokeObjectURL(link.href), 30000);
    });
  }

  function attachment(file) {
    if (file.size > 15 * 1024 * 1024) throw ui.problem(ui.t('Choose a file up to 15 MB.', 'Elige un archivo de hasta 15 MB.'));
    return new Promise((resolve, reject) => {
      const reader = new FileReader();
      reader.onload = () => resolve({name:file.name, mime:file.type, data:reader.result.split(',')[1]});
      reader.onerror = () => reject(ui.problem(ui.t('Choose the file again.', 'Elige el archivo otra vez.')));
      reader.readAsDataURL(file);
    });
  }

  const choice = picker => ({id:picker.value?.id || null, label:picker.input.value});
  function restore(picker, item) {
    if (item.id) picker.select(item);
    else picker.input.value = item.label;
  }

  function mount({starts, form, fields, controls, customer, rows, resetLines, show, fresh, busy, editingCustomer, selected, openList}) {
    let saved = selected, saving = false;
    const list = document.createElement('section');
    list.hidden = true;
    list.className = 'panel';
    form.before(list);
    const listButton = button(starts, 'Needs details', 'Faltan datos', async () => {
      if (!list.hidden) { list.hidden = true; return; }
      const result = await ui.request('/order-drafts');
      if (!form.isConnected) return;
      list.replaceChildren();
      list.hidden = false;
      ui.el('h2', ui.t('Needs details', 'Faltan datos'), list);
      if (!result.drafts.length) ui.el('p', ui.t('No unfinished orders.', 'No hay borradores de pedidos por terminar.'), list);
      for (const row of result.drafts) {
        const card = ui.el('article', undefined, list);
        card.className = 'panel';
        ui.el('strong', row.customer || ui.t('No customer yet', 'Aún sin cliente'), card);
        ui.el('p', gaps(row.missing), card);
        ui.el('p', ui.t('Saved by ' + row.saved_name + ' · ' + ui.plantTime(row.saved_at, 'en'),
                         'Guardado por ' + row.saved_name + ' · ' + ui.plantTime(row.saved_at, 'es')), card);
        button(card, 'Open draft', 'Abrir borrador', async () => {
          const next = await ui.request('/order-drafts/' + row.id);
          if (form.isConnected && globalThis.FLLayout?.work?.mayLeave(form)!==false) show(next);
        });
      }
      list.scrollIntoView({block:'start'});
    });
    if (openList) listButton.click();

    const info = ui.el('p', undefined, fields);
    info.className = 'wide neutral';
    const note = ui.el('textarea', undefined, ui.el('label', ui.t('Source note (optional, internal)', 'Nota de origen (opcional, interna)'), fields));
    note.maxLength = 500;
    note.name = 'source_note';
    const file = ui.el('input', undefined, ui.el('label', ui.t('Original message · PDF or photo (optional)', 'Mensaje original · PDF o foto (opcional)'), fields));
    file.type = 'file';
    file.accept = 'application/pdf,image/jpeg,image/png,image/webp';
    const actions = ui.el('div', undefined, form);
    actions.className = 'toolbar';
    const evidence = ui.el('div', undefined, form);
    const discard = ui.el('details', undefined, form);
    ui.el('summary', ui.t('Discard draft', 'Descartar borrador'), discard);
    const reason = ui.el('input', undefined, ui.el('label', ui.t('Why discard it?', '¿Por qué lo descartas?'), discard));
    reason.maxLength = 1000;
    button(discard, 'Confirm discard', 'Confirmar descarte', async () => {
      if (!reason.value.trim()) throw ui.problem(ui.t('Type the reason first.', 'Escribe el motivo primero.'));
      await ui.request('/order-drafts/' + saved.id + '/discard', {version:saved.version, reason:reason.value});
      if (form.isConnected) { fresh(); ui.notice(ui.t('Draft discarded.', 'Borrador descartado.')); }
    });

    function status() {
      discard.hidden = !saved;
      evidence.replaceChildren();
      original(evidence, saved);
      ui.setText(info, saved ? ui.t('Saved draft · ' + gaps(saved.missing).en, 'Borrador guardado · ' + gaps(saved.missing).es)
        : ui.t('Save even if details are missing. A draft holds no stock.', 'Guarda aunque falten datos. Un borrador no reserva existencias.'));
    }
    if (selected) {
      const data = selected.form;
      restore(customer, data.customer);
      for (const key of ['customer_po','requested_ship_date','order_date','notes','notes_es']) controls[key].value = data[key];
      controls.no_po.checked = data.no_po;
      controls.customer_po.disabled = data.no_po;
      note.value = data.source_note;
      resetLines(data.lines.length);
      data.lines.forEach((line, i) => {
        const item = rows()[i];
        restore(item.product, line.product);
        for (const key of ['quantity','unit','unit_price']) item.inputs[key].value = line[key];
      });
    }
    function rememberLines(){
      globalThis.FLLayout?.work?.lines(form,rows);
    }
    status();
    rememberLines();
    const id = saved?.id || crypto.randomUUID();
    // Keep the exact request in this form only. A retry must resolve its
    // version before any newer text can be submitted against that draft.
    let pending=null;
    async function send(body) {
      try {
        const result=await ui.request('/order-drafts',body);
        pending=null;
        return result;
      } catch(error) {
        pending=(error.transport || error.status>=500 || error instanceof SyntaxError) ? body : null;
        throw error;
      }
    }
    async function persist() {
      if (saving || editingCustomer()) throw ui.problem(ui.t('Finish the current save or customer first.', 'Termina de guardar o de crear el cliente primero.'));
      saving = true;
      form.inert = true;
      try {
        const data = {customer:choice(customer), no_po:controls.no_po.checked, source_note:note.value,
          lines:rows().map(({product,inputs}) => ({product:choice(product), quantity:inputs.quantity.value,
            unit:inputs.unit.value, unit_price:inputs.unit_price.value}))};
        for (const key of ['customer_po','requested_ship_date','order_date','notes','notes_es']) data[key] = controls[key].value;
        const body = {id, version:saved?.version || 0, form:data};
        if (file.files[0]) body.original = await attachment(file.files[0]);
        if (!form.isConnected) return;
        if (pending) {
          const prior=pending;
          saved=await send(prior);
          if (!form.isConnected) return;
          body.version=saved.version;
          const sameFile=prior.original?.data===body.original?.data &&
            prior.original?.mime===body.original?.mime && prior.original?.name===body.original?.name;
          if (!sameFile || JSON.stringify(prior.form)!==JSON.stringify(data)) saved=await send(body);
        } else {
          saved=await send(body);
        }
        if (!form.isConnected) return;
        file.value = '';
        list.hidden = true;
        status();
        globalThis.FLLayout?.work?.saved(form);
        rememberLines();
        return {id, version:saved.version};
      } finally { saving = false; form.inert = false; }
    }
    button(actions, 'Save as draft', 'Guardar como borrador', async () => {
      busy(true);
      try { if (await persist()) info.scrollIntoView({block:'center'}); }
      finally { if (form.isConnected) busy(false); }
    });
    return async body => {
      if (!saved && !pending && !note.value && !file.files[0]) return;
      if (!body.requested_ship_date) throw ui.problem(ui.t('Enter the date wanted before review.', 'Escribe la fecha deseada antes de revisar.'));
      body.saved_draft = await persist();
    };
  }
  window.FLOrderDrafts = {mount, original, gaps};
})();
