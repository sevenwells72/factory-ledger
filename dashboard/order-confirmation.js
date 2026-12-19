/* Named office access only. No send on page load, navigation, refresh or retry. */
(() => {
  'use strict';
  const ui = FLLedger;
  ui.bind();
  const host = document.getElementById('content');
  const query = new URLSearchParams(location.search);
  const id = Number(query.get('order'));
  // One screen for both customer emails. Anything but kind=pickup is the order confirmation.
  const pickup = query.get('kind') === 'pickup';
  const path = (pickup ? '/order-pickup-emails/' : '/order-confirmations/') + id;
  const words = pickup
    ? {title:['Ready for pickup email', 'Correo de listo para recoger'], send:['Send ready for pickup email', 'Enviar correo de listo para recoger'],
       blocked:['This email can be sent when the order is open and marked Ready to ship.', 'Este correo se puede enviar cuando el pedido está abierto y marcado como listo para enviar.']}
    : {title:['Confirmation email', 'Correo de confirmación'], send:['Send confirmation', 'Enviar confirmación'],
       blocked:['Check that the order is not cancelled and has products and a date wanted.', 'Verifica que el pedido no esté cancelado y tenga productos y fecha deseada.']};
  const heading = document.querySelector('h1');
  if (heading) {
    heading.dataset.en = words.title[0];
    heading.dataset.es = words.title[1];
    heading.textContent = words.title[ui.lang === 'es' ? 1 : 0];
  }
  document.title = words.title[0] + ' · Factory Ledger';
  let version = 0;
  function clear() {
    version++;
    host.replaceChildren();
    document.getElementById('notice').hidden = true;
  }
  async function open(result) {
    clear();
    const epoch = version;
    if (!FLDashboard.writesEnabled || !ui.session.token || !Number.isSafeInteger(id) || id <= 0) return;
    try {
      const data = await ui.request(path);
      if (epoch !== version) return;
      const panel = ui.el('section', undefined, host);
      panel.className = 'panel';
      ui.el('h2', data.order, panel);
      const back = ui.el('a', ui.t('Back to order', 'Volver al pedido'), panel);
      back.href = 'index.html?searchRecord=' + encodeURIComponent(JSON.stringify({type:'order',id}));
      if (data.source?.source_note || data.source?.original_name) {
        const details = ui.el('details', undefined, panel);
        ui.el('summary', ui.t('Original request · internal only', 'Solicitud original · solo uso interno'), details);
        if (data.source.source_note) ui.el('p', data.source.source_note, details);
        FLOrderDrafts.original(details, data.source);
      }
      const states = {
        sent:['Sent', 'Enviado'], failed:['Not sent. Check the address and settings.', 'No se envió. Revisa la dirección y la configuración.'],
        unknown:['Delivery uncertain. Check with the owner.', 'Envío incierto. Consulta al dueño.'],
        sending:['Sending or awaiting verification', 'Enviando o esperando verificación']
      };
      if (states[result]) ui.el('h3', ui.t(...states[result]), panel).setAttribute('role','status');
      if (data.history.length) {
        const history = ui.el('details', undefined, panel);
        history.open = true;
        ui.el('summary', ui.t('Send history', 'Historial de envíos'), history);
        for (const row of data.history) {
          const p = ui.el('p', ui.t(...states[row.status]), history);
          if(row.delivery_check){
            const check=row.delivery_check;
            p.textContent=check.arrived?ui.t('It arrived','Llegó'):ui.t('Checked, it did not arrive','Verificado, no llegó');
            p.append(' · '+check.name+' · '+ui.plantTime(check.at,ui.lang));
          }else if(data.can_check && ['unknown','sending'].includes(row.status)){
            for(const arrived of [false,true]){
              const label=arrived?ui.t('It arrived','Llegó'):ui.t('Checked, it did not arrive','Verificado, no llegó');
              const button=ui.el('button',label,history);button.type='button';
              button.onclick=async()=>{
                if(version!==epoch||!confirm(label+' · '+row.address+'?'))return;
                button.disabled=true;
                try{
                  await ui.request(path+'/check',{attempt:row.id,arrived});
                  if(version===epoch)await open();
                }catch(e){if(version===epoch){button.disabled=false;ui.failure(e);}}
              };
            }
          }
          p.append(' · ' + row.actor_name + ' · ' + row.address + ' · ' + ui.plantTime(row.sent_at || row.requested_at, ui.lang));
        }
      }
      if (!data.ready) {
        // The pickup email says exactly which condition is missing; the server refuses for the same reason.
        ui.el('p', data.blocked_message ? ui.t(data.blocked_message, data.blocked_message_es || data.blocked_message)
          : ui.t(...words.blocked), panel);
        return;
      }
      const address = ui.el('input', undefined, ui.el('label', ui.t('To · check this address', 'Para · verifica la dirección'), panel));
      address.type = 'email';
      address.required = true;
      address.value = data.address;
      address.readOnly = !!data.address;
      if (!data.address) ui.el('p', ui.t('Enter one address for this email only.', 'Escribe una dirección solo para este correo.'), panel);
      else ui.el('p', ui.t('Wrong address? Correct the customer record first.', '¿Dirección incorrecta? Corrige primero el registro del cliente.'), panel);
      ui.el('p', ui.t('Replies go to the office · ', 'Las respuestas llegan a la oficina · '), panel).append(data.reply_to || '—');
      ui.el('strong', data.subject, panel);
      const text = ui.el('p', data.text, panel);
      text.style.whiteSpace = 'pre-wrap';
      text.style.overflowWrap = 'anywhere';
      let repeat;
      if (data.already_sent) {
        const label = ui.el('label', ui.t('Already sent. Send another copy?', 'Ya enviado. ¿Enviar otra copia?'), panel);
        label.className = 'check';
        repeat = ui.el('input', undefined, label);
        repeat.type = 'checkbox';
      }
      if (!data.enabled) ui.el('p', ui.t('Sending is off. Ask the owner to check the settings.',
        'El envío está desactivado. Pide al dueño que revise la configuración.'), panel);
      if (data.uncertain) ui.el('p', ui.t('Do not resend. Ask the owner to verify the previous attempt.',
        'No vuelvas a enviar. Pide al dueño que verifique el intento anterior.'), panel);
      const send = ui.el('button', ui.t(...words.send), panel);
      send.type = 'button';
      send.className = 'primary';
      const check = () => { send.disabled = !data.enabled || data.uncertain || (repeat && !repeat.checked) || !address.value.trim(); };
      address.oninput = check;
      if (repeat) repeat.onchange = check;
      check();
      send.onclick = async () => {
        if (send.disabled || !address.reportValidity()) return;
        send.disabled = address.disabled = true;
        if (repeat) repeat.disabled = true;
        try {
          const answer = await ui.request(path + '/send', {address:address.value.trim(), preview:data.preview, confirm_resend:!!repeat?.checked});
          if (version === epoch) await open(answer.delivery);
        } catch (error) {
          if (version !== epoch) return;
          ui.failure(error);
          const reload = ui.el('button', ui.t('Check send history before trying again', 'Revisa el historial antes de intentar otra vez'), panel);
          reload.onclick = () => open();
        }
      };
    } catch (error) { if (version === epoch) ui.failure(error); }
  }
  window.addEventListener('ledger-language', () => ui.relabel());
  window.addEventListener('ledger-auth', () => open());
  window.addEventListener('ledger-signout', clear);
  ui.ready.then(ok => { if (ok) open(); }).catch(ui.failure);
})();
