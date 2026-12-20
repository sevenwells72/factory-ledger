/* Sales Orders list administrative exits. The server owns state and release totals. */
(function (root) {
  'use strict';

  const REASONS = {
    close: [
      ['shipped_recorded', 'Shipped, recorded', 'Enviado, registrado'],
      ['shipped_not_recorded', 'Shipped, not recorded', 'Enviado, no registrado'],
      ['short_closed', 'Short-closed', 'Cerrado con faltante'],
    ],
    cancel: [
      ['customer_cancelled', 'Customer cancelled', 'Cancelado por el cliente'],
      ['cns_declined', 'CNS declined', 'Rechazado por CNS'],
      ['duplicate', 'Duplicate', 'Duplicado'],
      ['superseded', 'Superseded', 'Reemplazado'],
      ['other', 'Other', 'Otro'],
    ],
  };
  const TITLES = { close: ['Close', 'Cerrar'], cancel: ['Cancel', 'Cancelar'], reopen: ['Reopen', 'Reabrir'] };
  const PAST = { close: ['closed', 'cerrado'], cancel: ['cancelled', 'cancelado'], reopen: ['reopened', 'reabierto'] };
  const pick = (en, es, lang) => lang === 'es' ? es : en;

  // Cancel: the reason is the only required input. The note and the related SO
  // are optional for every cancel reason (Michael, 2026-11-17).
  function noteRequired(order, action, reason) {
    return (action === 'close' && reason === 'shipped_not_recorded')
      || (action === 'reopen' && order.state === 'closed' && order.state_reason === 'shipped_not_recorded');
  }

  function noteMessage(action, reason, lang) {
    if (action === 'reopen') return pick(
      'Add a note explaining why this order closed as “Shipped, not recorded” is being reopened.',
      'Agrega una nota que explique por qué se reabre este pedido cerrado como “Enviado, no registrado”.', lang);
    if (reason === 'shipped_not_recorded') return pick(
      'Add a note explaining why this order is being closed as “Shipped, not recorded”.',
      'Agrega una nota que explique por qué se cierra este pedido como “Enviado, no registrado”.', lang);
    return pick('Add a note explaining why this order is being cancelled.',
      'Agrega una nota que explique por qué se cancela este pedido.', lang);
  }
  let currentDialog = null;

  function element(tag, className, text) {
    const node = document.createElement(tag);
    if (className) node.className = className;
    if (text !== undefined) node.textContent = text;
    return node;
  }

  function detailOf(error) {
    const detail = error && (error.detail || (error.payload && error.payload.detail) || error.payload);
    return detail && typeof detail === 'object' && !Array.isArray(detail) ? detail : {};
  }

  function errorMessage(error, context, lang = 'en', action = 'close', reason = 'shipped_not_recorded') {
    const detail = detailOf(error);
    const t = (en, es) => pick(en, es, lang);
    // Who may end or reopen a whole order (card A53, the same people permissions.py allows).
    const whoCan = action === 'reopen'
      ? t('You cannot reopen this order. Only Michael can. Nothing was changed.', 'No puedes reabrir este pedido. Solo Michael puede hacerlo. No se cambió nada.')
      : t(`You cannot ${action} this order. Luz, Miriam or Michael can. Nothing was changed.`, `No puedes ${action === 'close' ? 'cerrar' : 'cancelar'} este pedido. Luz, Miriam o Michael pueden hacerlo. No se cambió nada.`);
    const notAllowed = action !== 'cancel' && reason === 'shipped_not_recorded' || detail.action?.endsWith('_shipped_not_recorded')
      ? action === 'reopen'
        ? t('Only the owner can reopen an order closed as “Shipped, not recorded”. Ask the owner to review this order.', 'Solo el dueño puede reabrir un pedido cerrado como “Enviado, no registrado”. Pídele que revise este pedido.')
        : t('Only the owner can close an order as “Shipped, not recorded”. Ask the owner to check the shipping papers.', 'Solo el dueño puede cerrar un pedido como “Enviado, no registrado”. Pídele que revise los documentos de envío.')
      : whoCan;
    const specific = {
      ORDER_NOT_OPEN: t('This order is already closed or cancelled. Refresh the list to see its current state.', 'Este pedido ya está cerrado o cancelado. Actualiza la lista para ver su estado actual.'),
      ORDER_NOT_CLOSED: t('This order is already open. Refresh the list to see its current state.', 'Este pedido ya está abierto. Actualiza la lista para ver su estado actual.'),
      ORDER_ALREADY_SHIPPED: t('This order cannot be cancelled because some pounds already shipped. If no more will ship, close it short.', 'Este pedido no se puede cancelar porque ya se enviaron algunas libras. Si no se enviará más, ciérralo incompleto.'),
      SHIPMENT_REQUIRED: action === 'reopen'
        ? t('No shipment is recorded for the saved shipped or invoiced status. Ask the owner to check the shipment history before reopening.', 'No hay un envío registrado para el estado guardado de enviado o facturado. Pide al dueño que revise el historial antes de reabrir.')
        : t('This order has no recorded shipment, so it cannot be closed as shipped. Record the shipment first.', 'Este pedido no tiene un envío registrado, así que no puede cerrarse como enviado. Registra el envío primero.'),
      LEGACY_CLOSE_CUTOFF: action === 'reopen'
        ? t('This order is too recent to reopen from “Shipped, not recorded”. Ask the owner to review the shipment records.', 'Este pedido es demasiado reciente para reabrirlo desde “Enviado, no registrado”. Pide al dueño que revise los envíos.')
        : t('This order is too recent for “Shipped, not recorded”. Check the shipment history and record any missing shipment before closing.', 'Este pedido es demasiado reciente para “Enviado, no registrado”. Revisa el historial y registra el envío que falte antes de cerrar.'),
      PERSON_NOT_ALLOWED: notAllowed,
      ROLE_NOT_ALLOWED: notAllowed,
      NOTE_REQUIRED: noteMessage(action, reason, lang),
      STATE_NOTE_REQUIRED: noteMessage('cancel', 'other', lang),
      RELATED_SO_REQUIRED: t('Enter the related sales order number.', 'Ingresa el número del pedido relacionado.'),
      RELATED_SO_INVALID: t('Choose a different sales order as the related SO.', 'Elige otro pedido como el SO relacionado.'),
      RELATED_SO_NOT_FOUND: t('The related sales order was not found. Check its SO number and try again.', 'No se encontró el pedido relacionado. Revisa su número de SO e inténtalo otra vez.'),
      RELATED_SO_CANCELLED: t('That order is already cancelled, so it cannot be the original. Enter the SO number of the order that stays.', 'Ese pedido ya está cancelado, así que no puede ser el original. Ingresa el número de SO del pedido que se queda.'),
      RELATED_SO_NOT_APPLICABLE: t('The related SO applies only to Duplicate or Superseded. Choose the reason again.', 'El SO relacionado solo corresponde a Duplicado o Reemplazado. Elige el motivo otra vez.'),
    };
    if (specific[detail.error_code]) return specific[detail.error_code];
    if (error && error.status === 404) return context === 'related'
      ? specific.RELATED_SO_NOT_FOUND
      : t('This sales order could not be found. Refresh the list and try again.', 'No se encontró este pedido. Actualiza la lista e inténtalo otra vez.');
    if (error && (error.status === 401 || error.status === 403)) return t('Your sign-in does not allow this change. Check the name on screen and ask the owner for help.', 'Tu sesión no permite este cambio. Revisa el nombre en pantalla y pide ayuda al dueño.');
    if (error && error.status === 503) return t('Sales orders are temporarily unavailable. Wait a moment, then try again.', 'Los pedidos no están disponibles temporalmente. Espera un momento e inténtalo otra vez.');
    if (error && error.status === 409) return t('This order changed while you were working. Refresh the list and try again.', 'Este pedido cambió mientras trabajabas. Actualiza la lista e inténtalo otra vez.');
    if (error && (error.status === 400 || error.status === 422)) return t('Some details could not be accepted. Check the reason, note, and related SO, then preview again.', 'No se aceptaron algunos datos. Revisa el motivo, la nota y el SO relacionado, y vuelve a previsualizar.');
    if (error && error.status >= 500) return t('The result is unknown. Refresh the list and check the order status before trying again.', 'Se desconoce el resultado. Actualiza la lista y revisa el estado del pedido antes de volver a intentarlo.');
    return context === 'related'
      ? t('The related sales order could not be checked. Check your connection and try again.', 'No se pudo verificar el pedido relacionado. Revisa tu conexión e inténtalo otra vez.')
      : t('The request could not be confirmed. Check your connection and refresh the list before trying again.', 'No se pudo confirmar la solicitud. Revisa tu conexión y actualiza la lista antes de intentarlo otra vez.');
  }

  function open(order, options) {
    if(window.FLDashboard&&!document.documentElement.dataset.flWriteUi){FLDashboard.ready.then(()=>open(order,options));return null;}
    // Cancel as duplicate: the Office panel with tickets; without tickets, the cancel dialog preset to Duplicate.
    const duplicate=options&&options.action==='cancel_duplicate';
    if(window.FLDashboard?.writesEnabled&&order&&options){
      const action=duplicate?'cancel_duplicate':(options.action||(order.state==='closed'||order.state==='cancelled'?'reopen':'close'))+'_order';
      location.assign(FLReceipts.page('office.html',{action,order:order.order_id||order.id||order.order_number}));return null;
    }
    if (!order || !options || typeof options.request !== 'function' || typeof options.format !== 'function') return null;
    if (currentDialog) {
      if (currentDialog.open && currentDialog.getAttribute('aria-busy') === 'true') return currentDialog;
      if (currentDialog.open) currentDialog.close();
      currentDialog.remove();
      currentDialog = null;
    }
    let lang = options.lang || root.FLLedger?.lang;
    // Issue 490 item 6: the language this phone or computer remembers, then the tab's own. Only
    // en or es counts: any other stored value is passed over, so the next place is still asked.
    for (const [store, key] of [['localStorage', 'fl-language'], ['sessionStorage', 'fl-ledger-language']]) {
      if (lang) break;
      try { const value = root[store].getItem(key); if (value === 'en' || value === 'es') lang = value; } catch (_) {}
    }
    lang ||= document.documentElement.lang || 'en';
    const t = (en, es) => pick(en, es, lang);
    const titleFor = action => t(...TITLES[action]);
    const pastFor = action => t(...PAST[action]);
    const trigger = options.trigger || document.activeElement;
    let action = duplicate ? 'cancel' : options.action || (order.state === 'closed' || order.state === 'cancelled' ? 'reopen' : 'close');
    if (!TITLES[action]) return null;
    let busy = false;
    let committed = false;
    let previewPayload = null;
    let suggestedReason = null;
    const orderKey = order.order_id || order.id || order.order_number;
    const orderLabel = String(order.order_number || t('sales order', 'pedido'));

    const dialog = element('dialog', 'so-exit-dialog');
    currentDialog = dialog;
    dialog.setAttribute('aria-labelledby', 'so-exit-title');
    dialog.setAttribute('aria-describedby', 'so-exit-description');
    const form = element('form', 'so-exit-form');
    // Validate explicitly so missing required notes receive the same clear alert
    // as a server refusal, including a blank field blocked by native validation.
    form.noValidate = true;
    const header = element('header', 'so-exit-header');
    const title = element('h2');
    title.id = 'so-exit-title';
    const description = element('p', 'so-exit-description');
    description.id = 'so-exit-description';
    header.append(title, description);
    const fields = element('div', 'so-exit-fields');
    const reasonGroup = element('div', 'so-exit-field');
    const reasonLabel = element('label', '', t('Reason', 'Motivo'));
    reasonLabel.htmlFor = 'so-exit-reason';
    const reason = element('select');
    reason.id = 'so-exit-reason';
    reason.name = 'reason';
    reasonGroup.append(reasonLabel, reason);

    const relatedGroup = element('div', 'so-exit-field');
    const relatedLabel = element('label', '', t('Related SO (optional)', 'SO relacionado (opcional)'));
    relatedLabel.htmlFor = 'so-exit-related';
    const related = element('input');
    related.id = 'so-exit-related';
    related.name = 'related_so';
    related.type = 'text';
    related.autocomplete = 'off';
    related.spellcheck = false;
    related.setAttribute('aria-describedby', 'so-exit-related-hint');
    const relatedHint = element('p', 'so-exit-hint', t('Enter the SO number this order duplicates or was replaced by.', 'Ingresa el número de SO que este pedido duplica o que lo reemplazó.'));
    relatedHint.id = 'so-exit-related-hint';
    relatedGroup.append(relatedLabel, related, relatedHint);

    const noteGroup = element('div', 'so-exit-field');
    const noteLabel = element('label');
    noteLabel.htmlFor = 'so-exit-note';
    const note = element('textarea');
    note.id = 'so-exit-note';
    note.name = 'note';
    note.rows = 3;
    noteGroup.append(noteLabel, note);
    fields.append(reasonGroup, relatedGroup, noteGroup);

    const errorBox = element('div', 'so-exit-error');
    errorBox.setAttribute('role', 'alert');
    errorBox.hidden = true;
    const errorText = element('p');
    const offer = element('button', 'so-exit-button so-exit-secondary');
    offer.type = 'button';
    offer.hidden = true;
    errorBox.append(errorText, offer);
    const preview = element('div', 'so-exit-preview');
    preview.setAttribute('role', 'status');
    preview.setAttribute('aria-live', 'polite');
    preview.tabIndex = -1;
    preview.hidden = true;
    const previewSummary = element('p', 'so-exit-release-summary');
    const previewDetail = element('p', 'so-exit-hint');
    preview.append(previewSummary, previewDetail);

    const footer = element('footer', 'so-exit-footer');
    const dismiss = element('button', 'so-exit-button so-exit-secondary', t('Back', 'Volver'));
    dismiss.type = 'button';
    const previewButton = element('button', 'so-exit-button so-exit-primary');
    previewButton.type = 'submit';
    const commitButton = element('button', 'so-exit-button');
    commitButton.type = 'button';
    commitButton.hidden = true;
    footer.append(dismiss, previewButton, commitButton);
    form.append(header, fields, errorBox, preview, footer);
    dialog.append(form);
    document.body.append(dialog);

    function updateLabels() {
      dialog.dataset.action = action;
      title.textContent = `${titleFor(action)} ${orderLabel}`;
      description.textContent = action === 'reopen'
        ? t('Return this order to Open. Previously released reservations are not restored; reserve stock again after reopening.', 'Devuelve este pedido a Abierto. Las reservas liberadas no se restauran; vuelve a reservar inventario después de reabrirlo.')
        : action === 'close'
          ? t('Remove this order from Open and release its stock reservations. Closing does not record a shipment.', 'Quita este pedido de Abierto y libera sus reservas de inventario. Cerrar no registra un envío.')
          : t('Cancel this unshipped order and release its stock reservations.', 'Cancela este pedido no enviado y libera sus reservas de inventario.');
      reason.replaceChildren();
      (REASONS[action] || []).forEach(([value, en, es]) => {
        const option = element('option', '', t(en, es));
        option.value = value;
        reason.append(option);
      });
      reasonGroup.hidden = action === 'reopen';
      reason.required = action !== 'reopen';
      reason.disabled = action === 'reopen';
      commitButton.className = `so-exit-button ${action === 'cancel' ? 'so-exit-destructive' : 'so-exit-primary'}`;
      updateConditionalFields();
      updateButtons();
    }

    function updateConditionalFields() {
      const showRelated = action === 'cancel' && ['duplicate', 'superseded'].includes(reason.value);
      relatedGroup.hidden = !showRelated;
      related.required = false;
      related.disabled = !showRelated || busy;
      note.required = noteRequired(order, action, reason.value);
      noteLabel.textContent = note.required ? t('Note (required)', 'Nota (obligatoria)') : t('Note (optional)', 'Nota (opcional)');
    }

    function updateButtons() {
      previewButton.textContent = busy && !previewPayload ? t('Checking…', 'Verificando…') : t(`Preview ${action}`, `Previsualizar ${titleFor(action).toLowerCase()}`);
      commitButton.textContent = busy && previewPayload ? t(`${titleFor(action)} in progress…`, `${titleFor(action)} en curso…`) : t(`${titleFor(action)} order`, `${titleFor(action)} pedido`);
      previewButton.hidden = !!previewPayload || committed;
      commitButton.hidden = !previewPayload || committed;
      [previewButton, commitButton, dismiss, offer, note].forEach(control => { control.disabled = busy; });
      reason.disabled = busy || action === 'reopen';
      updateConditionalFields();
      dialog.setAttribute('aria-busy', String(busy));
    }

    function invalidatePreview() {
      if (busy || committed) return;
      previewPayload = null;
      preview.hidden = true;
      errorBox.hidden = true;
      offer.hidden = true;
      suggestedReason = null;
      related.setCustomValidity('');
      note.setCustomValidity('');
      updateButtons();
    }

    function showError(error, context) {
      errorText.textContent = errorMessage(error, context, lang, action, action === 'reopen' ? order.state_reason : reason.value);
      const detail = detailOf(error);
      suggestedReason = action === 'cancel' && error.status === 409 && detail.suggested_action === 'close'
        && REASONS.close.some(([value]) => value === detail.suggested_reason) ? detail.suggested_reason : null;
      offer.hidden = !suggestedReason;
      if (suggestedReason) {
        const labels = REASONS.close.find(([value]) => value === suggestedReason);
        offer.textContent = t('Preview close instead', 'Previsualizar cierre en su lugar') + ' · ' + t(labels[1], labels[2]);
      }
      errorBox.hidden = false;
    }

    async function performPreview() {
      if (busy || committed) return;
      related.setCustomValidity('');
      const missingNote = note.required && !note.value.trim();
      note.setCustomValidity(missingNote ? noteMessage(action, reason.value, lang) : '');
      if (missingNote) showError({ detail: { error_code: 'NOTE_REQUIRED' } }, 'preview');
      if (!form.reportValidity()) return;
      previewPayload = null;
      preview.hidden = true;
      errorBox.hidden = true;
      offer.hidden = true;
      busy = true;
      updateButtons();
      let context = 'preview';
      try {
        const payload = { note: note.value.trim() || null };
        if (action !== 'reopen') payload.reason = reason.value;
        if (!relatedGroup.hidden && related.value.trim()) {
          context = 'related';
          const target = await options.request(`/sales/orders/${encodeURIComponent(related.value.trim())}`);
          const targetId = Number(target.order_id || target.id);
          if (!Number.isInteger(targetId) || targetId <= 0) throw new Error('Related SO lookup unavailable');
          if (String(targetId) === String(orderKey) || String(target.order_number) === String(order.order_number)) {
            related.setCustomValidity(t('Choose a different sales order as the related SO.', 'Elige otro pedido como el SO relacionado.'));
            throw { status: 400, detail: { error_code: 'RELATED_SO_INVALID' } };
          }
          payload.related_so_id = targetId;
        }
        context = 'preview';
        const result = await options.request(`/sales/orders/${encodeURIComponent(orderKey)}/${action}`, {
          method: 'POST', headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ ...payload, mode: 'preview' }),
        });
        // A preview must explicitly provide the reservation list; never imply
        // zero releases after a malformed or incomplete server response.
        if (result.mode !== 'preview' || !Array.isArray(result.reservations_to_release)) throw new Error('Preview unavailable');
        const reservations = result.reservations_to_release;
        const pounds = reservations.reduce((sum, row) => sum + Number(row.quantity_lb), 0);
        if (!Number.isFinite(pounds) || pounds < 0) throw new Error('Preview totals unavailable');
        previewPayload = payload;
        previewSummary.textContent = t(`Will release ${options.format(reservations.length)} reservations (${options.format(pounds, 'pounds')} lb)`, `Se liberarán ${options.format(reservations.length)} reservas (${options.format(pounds, 'pounds')} lb)`);
        previewDetail.textContent = action === 'reopen'
          ? t('This order will return to Open. Previously released reservations will not be restored.', 'Este pedido volverá a Abierto. Las reservas liberadas no se restaurarán.')
          : t(`This order will be ${pastFor(action)}. Released stock becomes available for other orders.`, `Este pedido será ${pastFor(action)}. El inventario liberado queda disponible para otros pedidos.`);
        preview.hidden = false;
      } catch (error) {
        showError(error, context);
      } finally {
        busy = false;
        updateButtons();
        if (previewPayload) (action === 'cancel' ? preview : commitButton).focus();
        else if (!offer.hidden) offer.focus();
      }
    }

    async function commit() {
      if (busy || committed || !previewPayload) return;
      busy = true;
      errorBox.hidden = true;
      updateButtons();
      try {
        await options.request(`/sales/orders/${encodeURIComponent(orderKey)}/${action}`, {
          method: 'POST', headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ ...previewPayload, mode: 'commit' }),
        });
        committed = true;
        try {
          if (options.onCommitted) await options.onCommitted();
          dialog.close();
        } catch (_) {
          preview.hidden = true;
          errorText.textContent = t(`Order ${pastFor(action)}. The list could not refresh; use Refresh to see the updated order.`, `Pedido ${pastFor(action)}. No se pudo actualizar la lista; usa Actualizar para ver el pedido actualizado.`);
          errorBox.hidden = false;
          offer.hidden = true;
          fields.hidden = true;
          dismiss.textContent = t('Dismiss', 'Cerrar');
        }
      } catch (error) {
        // Any failure requires a new preview. Do not blindly resend a commit
        // after a connection failure that may have followed a successful save.
        previewPayload = null;
        preview.hidden = true;
        showError(error, 'commit');
      } finally {
        busy = false;
        updateButtons();
        if (dialog.open && !offer.hidden) offer.focus();
        else if (dialog.open && committed) dismiss.focus();
      }
    }

    fields.addEventListener('input', invalidatePreview);
    fields.addEventListener('change', invalidatePreview);
    form.addEventListener('submit', event => {
      event.preventDefault();
      // Enter on a form field previews only; a commit always needs its button.
      if (!previewPayload) performPreview();
    });
    offer.addEventListener('click', () => {
      if (busy || !suggestedReason) return;
      const nextReason = suggestedReason;
      action = 'close';
      invalidatePreview();
      updateLabels();
      reason.value = nextReason;
      updateConditionalFields();
      performPreview();
    });
    commitButton.addEventListener('click', commit);
    dismiss.addEventListener('click', () => { if (!busy) dialog.close(); });
    dialog.addEventListener('cancel', event => { if (busy) event.preventDefault(); });
    dialog.addEventListener('close', () => {
      dialog.remove();
      if (currentDialog !== dialog) return;
      currentDialog = null;
      const focusTarget = options.getFocusTarget?.() || (trigger && trigger.isConnected ? trigger
        : document.querySelector('[data-orders-tab][aria-selected="true"]') || document.getElementById('refresh-btn'));
      if (focusTarget && !focusTarget.disabled) focusTarget.focus({ preventScroll: true });
    }, { once: true });
    updateLabels();
    if (duplicate) { reason.value = 'duplicate'; updateConditionalFields(); }
    dialog.showModal();
    (action === 'reopen' ? note : duplicate ? related : reason).focus();
    return dialog;
  }

  const api = Object.freeze({ open, errorMessage, noteRequired });
  if (typeof module !== 'undefined') module.exports = api;
  root.SOListActions = api;
})(typeof window !== 'undefined' ? window : globalThis);
