const { test } = require('node:test');
const assert = require('node:assert/strict');
const ui = require('../dashboard/so-list-actions.js');

const messages = [
  ['SHIPMENT_REQUIRED', 'close',
    'This order has no recorded shipment, so it cannot be closed as shipped. Record the shipment first.',
    'Este pedido no tiene un envío registrado, así que no puede cerrarse como enviado. Registra el envío primero.'],
  ['SHIPMENT_REQUIRED', 'reopen',
    'No shipment is recorded for the saved shipped or invoiced status. Ask the owner to check the shipment history before reopening.',
    'No hay un envío registrado para el estado guardado de enviado o facturado. Pide al dueño que revise el historial antes de reabrir.'],
  ['LEGACY_CLOSE_CUTOFF', 'close',
    'This order is too recent for “Shipped, not recorded”. Check the shipment history and record any missing shipment before closing.',
    'Este pedido es demasiado reciente para “Enviado, no registrado”. Revisa el historial y registra el envío que falte antes de cerrar.'],
  ['LEGACY_CLOSE_CUTOFF', 'reopen',
    'This order is too recent to reopen from “Shipped, not recorded”. Ask the owner to review the shipment records.',
    'Este pedido es demasiado reciente para reabrirlo desde “Enviado, no registrado”. Pide al dueño que revise los envíos.'],
  ['ROLE_NOT_ALLOWED', 'close',
    'Only the owner can close an order as “Shipped, not recorded”. Ask the owner to check the shipping papers.',
    'Solo el dueño puede cerrar un pedido como “Enviado, no registrado”. Pídele que revise los documentos de envío.'],
  ['ROLE_NOT_ALLOWED', 'reopen',
    'Only the owner can reopen an order closed as “Shipped, not recorded”. Ask the owner to review this order.',
    'Solo el dueño puede reabrir un pedido cerrado como “Enviado, no registrado”. Pídele que revise este pedido.'],
  ['NOTE_REQUIRED', 'close',
    'Add a note explaining why this order is being closed as “Shipped, not recorded”.',
    'Agrega una nota que explique por qué se cierra este pedido como “Enviado, no registrado”.'],
  ['NOTE_REQUIRED', 'reopen',
    'Add a note explaining why this order closed as “Shipped, not recorded” is being reopened.',
    'Agrega una nota que explique por qué se reabre este pedido cerrado como “Enviado, no registrado”.'],
];
for (const [code, action, en, es] of messages) {
  for (const [lang, expected] of [['en', en], ['es', es]]) {
    test(`${action} ${code} is specific and safe in ${lang} across current and legacy error envelopes`, () => {
      const detail = { error_code: code, message: 'INTERNAL_RESPONSE_MUST_NOT_RENDER' };
      for (const envelope of [{ detail }, { payload: { detail } }, { payload: detail }]) {
        for (const context of ['preview', 'commit']) {
          assert.equal(ui.errorMessage({ status: code === 'LEGACY_CLOSE_CUTOFF' ? 403 : 409, ...envelope }, context, lang, action, 'shipped_not_recorded'), expected);
        }
      }
    });
  }
}

test('unrecorded shipped close and exceptional reopen require notes; ordinary exits preserve their note policy', () => {
  const legacy = { state: 'closed', state_reason: 'shipped_not_recorded' };
  assert.equal(ui.noteRequired({ state: 'open' }, 'close', 'shipped_not_recorded'), true);
  assert.equal(ui.noteRequired(legacy, 'reopen', ''), true);
  for (const reason of ['customer_cancelled', 'cns_declined', 'duplicate', 'superseded', 'other']) assert.equal(ui.noteRequired({ state: 'open' }, 'cancel', reason), false);
  for (const reason of ['shipped_recorded', 'short_closed']) assert.equal(ui.noteRequired({ state: 'open' }, 'close', reason), false);
  for (const reason of ['shipped_recorded', 'short_closed', 'customer_cancelled', undefined]) {
    assert.equal(ui.noteRequired({ state: 'closed', state_reason: reason }, 'reopen', ''), false);
  }
  assert.equal(ui.noteRequired({ state: 'cancelled', state_reason: 'shipped_not_recorded' }, 'reopen', ''), false);
});

test('unknown backend detail stays private while status fallback remains actionable in both languages', () => {
  for (const lang of ['en', 'es']) {
    for (const status of [400, 401, 403, 404, 409, 422, 500, 503]) {
      const text = ui.errorMessage({ status, detail: { message: 'INTERNAL_RESPONSE_MUST_NOT_RENDER' } }, 'preview', lang);
      assert.ok(text.length > 25);
      assert.doesNotMatch(text, /INTERNAL_RESPONSE_MUST_NOT_RENDER/);
    }
  }
});

for (const lang of ['en', 'es']) {
  test(`ordinary role refusals identify the selected action in ${lang}`, () => {
    for (const action of ['close', 'cancel', 'reopen']) {
      const message = ui.errorMessage({ status: 403, detail: { error_code: 'ROLE_NOT_ALLOWED' } }, 'preview', lang, action, 'shipped_recorded');
      assert.doesNotMatch(message, /Shipped, not recorded|Enviado, no registrado/);
      const who = action === 'reopen' ? (lang === 'es' ? /Solo Michael puede/ : /Only Michael can/)
        : (lang === 'es' ? /Luz, Miriam o Michael pueden/ : /Luz, Miriam or Michael can/);
      assert.match(message, who);
      // The four-name screen refuses by person; the words are the same.
      assert.equal(ui.errorMessage({ status: 403, detail: { error_code: 'PERSON_NOT_ALLOWED' } }, 'preview', lang, action, 'shipped_recorded'), message);
      if (action !== 'cancel') for (const error_code of ['PERSON_NOT_ALLOWED', 'ROLE_NOT_ALLOWED'])
        assert.match(ui.errorMessage({ status: 403, detail: { error_code } }, 'preview', lang, action, 'shipped_not_recorded'), /Only the owner can|Solo el dueño puede/);
      const verb = lang === 'en' ? action : { close: 'cerrar', cancel: 'cancelar', reopen: 'reabrir' }[action];
      assert.ok(message.includes(verb));
    }
  });
}

test('Cancel as duplicate opens the Office duplicate panel when tickets are on', () => {
  const visited = [];
  globalThis.window = { FLDashboard: { writesEnabled: true } };
  globalThis.document = { documentElement: { dataset: { flWriteUi: 'on' } } };
  globalThis.FLReceipts = { page: (page, params) => ({ page, params }) };
  globalThis.location = { assign: value => visited.push(value) };
  try {
    assert.equal(ui.open({ order_id: 44, state: 'open' }, { action: 'cancel_duplicate' }), null);
    assert.equal(ui.open({ order_id: 45, state: 'open' }, { action: 'cancel' }), null);
    assert.deepEqual(visited.map(v => [v.page, v.params.action, v.params.order]),
      [['office.html', 'cancel_duplicate', 44], ['office.html', 'cancel_order', 45]]);
  } finally { delete globalThis.window; delete globalThis.document; delete globalThis.FLReceipts; delete globalThis.location; }
});
test('a cancelled original has its own plain message', () => {
  assert.match(ui.errorMessage({ status: 409, detail: { error_code: 'RELATED_SO_CANCELLED' } }, 'preview', 'en', 'cancel', 'duplicate'), /already cancelled, so it cannot be the original/);
  assert.match(ui.errorMessage({ status: 409, detail: { error_code: 'RELATED_SO_CANCELLED' } }, 'preview', 'es', 'cancel', 'duplicate'), /ya está cancelado/);
});
