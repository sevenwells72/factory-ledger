"""Roles for machine credentials and the owner's four-name dashboard policy.

Name-only Michael has full owner authority. The other three fixed names have
all routine dashboard actions, regardless of legacy actor role/active flags,
except the few actions `person_allowed` limits by name (order changes, counts and
found stock, the quantity of a shipped line).
Legacy credential and approved-browser clients keep the A2 matrix below.

A2: roles enforced in FL — the per-action permission matrix and the back-dating rule.

One module, no database state: the matrix is code (design rev 3.7 §4.3), the
role comes from the authenticated identity (`actors.role` for actor keys, the
key kind for the two shared keys), and every denial is the same structured 403.
Later chunks reuse `require()` / `allowed()` unchanged: A3b `/exceptions/*`
(`list_exceptions`, `resolve_exception`, `approve_exception`), A4 part 2
`/aliases` writes (`manage_aliases`), A6/A7 ship and order tickets, A11 PIN
sessions (a session resolves to an actor, so it lands in the same role column)
and F1 (greys out by `GET /auth/whoami` `permissions`, FL still enforces).

Actions are keyed exactly like `write_tickets.action` where a ticket exists
(`receive`, `make`, `pack`, `adjust`, `found`), so the ticket layer enforces on
the stored action, never on the route.
"""
from datetime import timedelta, timezone
from zoneinfo import ZoneInfo

from fastapi import HTTPException

PLANT_TIMEZONE = ZoneInfo('America/New_York')   # = main.PLANT_TIMEZONE

OWNER, FLOOR, OFFICE = 'owner', 'floor', 'office'
# The two shared keys have no person behind them. They keep exactly what they
# reach today and get nothing new (owner decision, A2 brief); A10 retires them.
LEGACY_LEDGER, LEGACY_DASHBOARD = 'legacy_ledger', 'legacy_dashboard'
ROLES = (OWNER, FLOOR, OFFICE, LEGACY_LEDGER, LEGACY_DASHBOARD)
NAMED = frozenset({OWNER, FLOOR, OFFICE})
_ALL = frozenset(ROLES)
_NAMED_AND_MASTER = NAMED | {LEGACY_LEDGER}

# action -> roles allowed. Design §4.3 rows, in the same order; "✗" = absent.
ROLE_PERMISSIONS = {
    # Ledger tickets (write_tickets.action). The dashboard key keeps only the
    # A1 part-1 receive grant; the master key keeps every route it reaches today.
    'receive': _ALL,
    'make': _NAMED_AND_MASTER - {OFFICE},
    'pack': _NAMED_AND_MASTER - {OFFICE},
    'adjust': _NAMED_AND_MASTER - {OFFICE},           # > 500 lb / > 10 % hold is A3b
    'found': _NAMED_AND_MASTER - {OFFICE},
    'void': _NAMED_AND_MASTER - {OFFICE},             # floor: own posts, same plant day (A3b)
    'rename_lot': _NAMED_AND_MASTER,
    'update_supplier_lot': _NAMED_AND_MASTER,
    'move_lot': NAMED,                                # A5 pallet-move ticket: new, so no shared key
    # Shipping (A6 tickets)
    'ship_order': _NAMED_AND_MASTER,
    'ship_standalone': _NAMED_AND_MASTER - {FLOOR},
    'ship_bulk': _NAMED_AND_MASTER,
    # Orders (A7 tickets; today's direct routes are unchanged)
    'create_customer': frozenset({OWNER, OFFICE}),
    'create_order': _NAMED_AND_MASTER - {FLOOR},
    'add_order_lines': _NAMED_AND_MASTER - {FLOOR},
    'update_order_line': _NAMED_AND_MASTER - {FLOOR},
    'cancel_order_line': _NAMED_AND_MASTER - {FLOOR},
    'update_order_header': _NAMED_AND_MASTER - {FLOOR},
    'update_order_status': _NAMED_AND_MASTER - {FLOOR},
    'mark_order_ready': _NAMED_AND_MASTER,            # floor's only status change
    'cancel_order': _NAMED_AND_MASTER - {FLOOR},
    'close_order': _NAMED_AND_MASTER - {FLOOR},            # A7 ticket action; reason shipped_not_recorded ALSO needs the row below
    'close_order_shipped_not_recorded': frozenset({OWNER}),
    # The ordered quantity of a line that already shipped (Michael, 2026-12-09): Luz or Michael,
    # with a paperwork photo, a reason and an email to Michael. Carried by an update_order_line ticket.
    'correct_shipped_quantity': frozenset({OWNER, OFFICE}),
    'reopen_order': frozenset({OWNER, LEGACY_LEDGER}),
    'reopen_order_shipped_not_recorded': frozenset({OWNER}),
    'create_expected_receipt': _NAMED_AND_MASTER - {FLOOR},
    'update_expected_receipt': _NAMED_AND_MASTER - {FLOOR},
    'cancel_expected_receipt': _NAMED_AND_MASTER - {FLOOR},
    'manage_customers': _NAMED_AND_MASTER - {FLOOR},
    # New in Phase 1 — no shared key reaches any of these.
    'manage_aliases': frozenset({OWNER, OFFICE}),
    'list_exceptions': NAMED,
    'resolve_exception': frozenset({OWNER, FLOOR}),   # shortage, unidentified lot
    'approve_exception': frozenset({OWNER}),          # held corrections, late-entry ack, proof waiver
    'kosher_attestation': frozenset({OWNER}),
    # Put a released batch back on hold (migration 112; Michael, 2026-12-15): the owner, with
    # his four-name button too (Michael, 2026-12-15). Not in SELECTED_OWNER_ACTIONS, like approve_exception.
    'rehold_lot': frozenset({OWNER}),
    # Back-dating > 14 days (§6.3). The master key keeps today's backfill path.
    'backdate_over_14d': frozenset({OWNER, LEGACY_LEDGER}),
}
# Simple user selection (migration 091): on an owner-approved browser a person
# is IDENTIFIED by tapping their name. That is never proof. A selected owner
# therefore gets the owner's routine work but none of the decisions that need
# Michael's own credential (personal key, key session or phone PIN). Every
# owner-only check elsewhere compares against OWNER, so this distinct role
# fails those checks closed.
SELECTED_OWNER = 'owner_selected'   # not in ROLES: the §4.3 design matrix stays as designed
SELECTED_STAFF = 'staff_selected'
PEOPLE = NAMED | {SELECTED_OWNER, SELECTED_STAFF}
# EXPLICIT allowlist, reviewed one by one (Codex R1): an action added to the
# matrix later is denied to a selected owner until someone adds it here on
# purpose. Each entry is one the floor or office already has, i.e. routine.
SELECTED_OWNER_ACTIONS = frozenset({
    'receive', 'make', 'pack', 'adjust', 'found',
    'void',                      # narrowed to own posts, same plant day (resolution_receipts.require_void)
    'rename_lot', 'update_supplier_lot', 'move_lot',
    'ship_order', 'ship_standalone', 'ship_bulk',
    'create_customer', 'create_order', 'add_order_lines', 'update_order_line', 'cancel_order_line',
    'update_order_header', 'update_order_status', 'mark_order_ready', 'cancel_order', 'close_order',
    'correct_shipped_quantity',  # narrowed to Luz and Michael by name (person_allowed, order_tickets)
    'create_expected_receipt', 'update_expected_receipt', 'cancel_expected_receipt', 'manage_customers',
    'manage_aliases', 'list_exceptions',
    'resolve_exception',         # owner kinds and waivers still need approve_exception (owner proof)
})
for _action in SELECTED_OWNER_ACTIONS:
    if _action not in ROLE_PERMISSIONS or OWNER not in ROLE_PERMISSIONS[_action]:
        raise RuntimeError(f'selected-owner allowlist names a non-owner action: {_action}')
    ROLE_PERMISSIONS[_action] = ROLE_PERMISSIONS[_action] | {SELECTED_OWNER, SELECTED_STAFF}
del _action
# Everything the owner may do that a selected owner may not: needs owner proof.
OWNER_PROOF_ACTIONS = frozenset(a for a, r in ROLE_PERMISSIONS.items()
                                if OWNER in r and a not in SELECTED_OWNER_ACTIONS)
ACTIONS = tuple(ROLE_PERMISSIONS)

_LABELS = {
    'receive': ('record a receive', 'registrar una recepción'),
    'make': ('record a make', 'registrar una producción'),
    'pack': ('record a pack', 'registrar un empaque'),
    'adjust': ('adjust inventory', 'ajustar inventario'),
    'found': ('record found inventory', 'registrar inventario encontrado'),
    'list_exceptions': ('view the exceptions queue', 'ver la cola de excepciones'),
    'resolve_exception': ('resolve an exception', 'resolver una excepción'),
    'approve_exception': ('make an owner-only exception decision', 'tomar una decisión de excepción reservada al dueño'),
    'rehold_lot': ('put a batch back on hold', 'volver a retener una tanda'),
    'void': ('void a posting', 'anular un registro'),
    'move_lot': ('move a lot', 'mover un lote'),
    # A7 order tickets
    'create_customer': ('create a customer', 'crear un cliente'),
    'create_order': ('create a sales order', 'crear un pedido de venta'),
    'add_order_lines': ('add order lines', 'agregar líneas al pedido'),
    'update_order_line': ('update an order line', 'modificar una línea del pedido'),
    'cancel_order_line': ('cancel an order line', 'cancelar una línea del pedido'),
    'update_order_header': ('update an order header', 'modificar el encabezado del pedido'),
    'update_order_status': ('change an order status', 'cambiar el estado del pedido'),
    'mark_order_ready': ('mark an order ready', 'marcar un pedido como listo'),
    'cancel_order': ('cancel an order', 'cancelar un pedido'),
    'close_order': ('close an order', 'cerrar un pedido'),
    'correct_shipped_quantity': ('correct an ordered quantity after shipping',
                                 'corregir la cantidad pedida después del envío'),
    'close_order_shipped_not_recorded': ('close an order as shipped without a recorded shipment',
                                         'cerrar un pedido como enviado sin envío registrado'),
    'reopen_order': ('reopen an order', 'reabrir un pedido'),
    'reopen_order_shipped_not_recorded': ('reopen an order closed as shipped without a recorded shipment',
                                          'reabrir un pedido cerrado como enviado sin envío registrado'),
    'backdate_over_14d': ('record an entry more than 14 days old', 'registrar una entrada de más de 14 días'),
}
_ROLE_NAMES = {OWNER: 'owner', FLOOR: 'floor', OFFICE: 'office',
               LEGACY_LEDGER: 'the shared ledger key', LEGACY_DASHBOARD: 'the shared dashboard key',
               SELECTED_OWNER: 'owner, selected by name', SELECTED_STAFF: 'staff'}


def fail(http_status, code, message, **extra):
    raise HTTPException(http_status, {'error_code': code, 'message': message, **extra})


def selected(identity):
    """True when the person was only tapped on an approved browser (migration 091)."""
    return bool(identity) and identity.get('via') == 'selection'


def name_only(identity):
    """The four-button flow has no browser credential or human proof gate."""
    return selected(identity) and identity.get('trusted_browser_id') is None and identity.get('name') in {
        'Michael', 'Luz', 'Arturo', 'Miriam'}


def role_of(identity):
    """`write_tickets.identity()` shape: {id, name, role, key_kind[, via]}. Unknown → None (denied).

    A selection keeps its marker through role reloads (callers copy the dict and
    replace only 'role'), so a selected owner stays SELECTED_OWNER everywhere."""
    if identity.get('key_kind') == 'actor':
        if name_only(identity):
            return OWNER if identity['name'] == 'Michael' else SELECTED_STAFF
        role = identity.get('role') if identity.get('role') in NAMED else None
        if role == OWNER and selected(identity):
            return SELECTED_OWNER
        return role
    return identity.get('key_kind') if identity.get('key_kind') in (LEGACY_LEDGER, LEGACY_DASHBOARD) else None


def allowed(action, role):
    return role in ROLE_PERMISSIONS.get(action, frozenset())


# Changing an order's lines or header (Michael, 2026-12-15): Luz, Miriam and Michael may;
# Arturo views only. With a key, PIN or approved browser the actor's own role already
# decides (Arturo's is floor, which the matrix denies). On the four-name screen everyone
# but Michael shares the staff role, so the person is checked by name there.
ORDER_EDIT_ACTIONS = frozenset({'add_order_lines', 'update_order_line', 'cancel_order_line',
                                'update_order_header'})
ORDER_EDITORS = frozenset({'Michael', 'Luz', 'Miriam'})
# Ending a whole order (Michael, 2026-12-16, card A53): the same three people. Arturo still
# creates orders, marks them Ready and ships them; Ship completes an order by itself and asks
# none of these. Reopening stays Michael's alone, as the matrix already says.
ORDER_EXIT_ACTIONS = frozenset({'cancel_order', 'close_order'})


SHIPPED_QUANTITY_EDITORS = frozenset({'Michael', 'Luz'})

# Michael's decision of 2026-12-09, confirmed 2026-12-15: shortages, unidentified lots, count
# corrections and found stock stay with Arturo or Michael, never Luz (nor Miriam). The matrix
# already denies the office role 'adjust', 'found' and 'resolve_exception'; on the four-name
# screen every staff member shares one role, so the person is checked by name there.
INVENTORY_PEOPLE = frozenset({'Michael', 'Arturo'})
INVENTORY_ACTIONS = frozenset({'adjust', 'found'})


def inventory_person(identity):
    """May this person correct inventory: counts, found stock, shortages, unidentified lots?"""
    if name_only(identity):
        return identity.get('name') in INVENTORY_PEOPLE
    return role_of(identity) != OFFICE


def require_inventory_person(identity, en, es):
    """403 PERSON_NOT_ALLOWED unless Arturo or Michael (shared keys keep their own route lists)."""
    if inventory_person(identity):
        return
    who = identity.get('name') or _ROLE_NAMES.get(role_of(identity), 'this key')
    fail(403, 'PERSON_NOT_ALLOWED',
         f'{who} cannot {en}. Arturo or Michael can. Nothing was recorded.',
         message_es=f'{who} no puede {es}. Arturo o Michael pueden hacerlo. No se registró nada.',
         role=role_of(identity), actor=identity.get('name'), key_kind=identity.get('key_kind'))


def person_allowed(action, identity):
    if not name_only(identity):
        return True
    if action in ORDER_EDIT_ACTIONS or action in ORDER_EXIT_ACTIONS:
        return identity.get('name') in ORDER_EDITORS
    if action in INVENTORY_ACTIONS:
        return inventory_person(identity)
    if action == 'correct_shipped_quantity':
        return identity.get('name') in SHIPPED_QUANTITY_EDITORS
    return True


def permissions_for(identity):
    role = role_of(identity)
    return {action: allowed(action, role) and person_allowed(action, identity) for action in ACTIONS}


def order_exit_refusal(action, who):
    """(English, Spanish): who may end or reopen a whole order, for a person who may not."""
    en, es = label(action)
    if action == 'reopen_order':
        return (f'{who} cannot {en}. Only Michael can. Nothing was changed.',
                f'{who} no puede {es}. Solo Michael puede hacerlo. No se cambió nada.')
    return (f'{who} cannot {en}. Luz, Miriam or Michael can. Nothing was changed.',
            f'{who} no puede {es}. Luz, Miriam o Michael pueden hacerlo. No se cambió nada.')


def label(action):
    return _LABELS.get(action, (action.replace('_', ' '), action.replace('_', ' ')))


def require(action, identity):
    """403 ROLE_NOT_ALLOWED naming the action, the role and the person."""
    role = role_of(identity)
    who = identity.get('name') or _ROLE_NAMES.get(role, 'this key')
    en, es = label(action)
    if allowed(action, role) and not person_allowed(action, identity):
        if action in INVENTORY_ACTIONS:
            require_inventory_person(identity, en, es)
        if action == 'correct_shipped_quantity':
            fail(403, 'PERSON_NOT_ALLOWED', f'{who} cannot {en}. Luz or Michael can. Nothing was recorded.',
                 message_es=f'{who} no puede {es}. Luz o Michael pueden hacerlo. No se registró nada.',
                 action=action, role=role, actor=identity.get('name'), key_kind=identity.get('key_kind'))
        if action in ORDER_EXIT_ACTIONS:
            message, message_es = order_exit_refusal(action, who)
            fail(403, 'PERSON_NOT_ALLOWED', message, message_es=message_es,
                 action=action, role=role, actor=identity.get('name'), key_kind=identity.get('key_kind'))
        fail(403, 'PERSON_NOT_ALLOWED',
             f'{who} can view orders but not change them. Luz, Miriam or Michael can {en}.',
             message_es=f'{who} puede ver los pedidos pero no cambiarlos. Luz, Miriam o Michael pueden {es}.',
             action=action, role=role, actor=identity.get('name'), key_kind=identity.get('key_kind'))
    if allowed(action, role):
        return role
    if role == SELECTED_OWNER and allowed(action, OWNER):
        fail(403, 'OWNER_PROOF_REQUIRED',
             f'Choosing a name does not prove who you are. The owner must sign in with his own key or PIN to {en}.',
             message_es=f'Elegir un nombre no prueba quién eres. El dueño debe iniciar sesión con su propia clave o PIN para {es}.',
             action=action, role=role, actor=identity.get('name'), key_kind=identity.get('key_kind'))
    # A status change is one way to end an order, so its refusal says who can as well.
    if (action in ORDER_EXIT_ACTIONS or action in ('reopen_order', 'update_order_status')) and role in (FLOOR, OFFICE, SELECTED_STAFF):
        message, message_es = order_exit_refusal(action, who)   # his own key or PIN: the same plain answer
        fail(403, 'ROLE_NOT_ALLOWED', message, message_es=message_es,
             action=action, role=role, actor=identity.get('name'), key_kind=identity.get('key_kind'))
    fail(403, 'ROLE_NOT_ALLOWED',
         f'{who} ({_ROLE_NAMES.get(role, "unknown role")}) is not allowed to {en}.',
         message_es=f'{who} no tiene permiso para {es}.',
         action=action, role=role, actor=identity.get('name'), key_kind=identity.get('key_kind'))


# ---------------------------------------------------------------------------
# Direct (legacy) routes. Until A10 closes them, a named actor key reaches the
# same writes through `POST /make` as through `/make/prepare`, so the matrix
# is applied to the route in `_authorize_api_key` (design §4.3 header) before
# the handler runs. The shared keys are NOT gated here: they keep today's
# route-level allowlists unchanged (nothing new, nothing taken) until A10.
# ---------------------------------------------------------------------------
ROUTE_ACTIONS = {
    ('POST', '/receive'): 'receive',
    ('POST', '/receive/preview'): 'receive',
    ('POST', '/receive/commit'): 'receive',
    ('POST', '/make'): 'make',
    ('POST', '/make/preview'): 'make',
    ('POST', '/make/commit'): 'make',
    ('POST', '/pack'): 'pack',
    ('POST', '/pack/preview'): 'pack',
    ('POST', '/pack/commit'): 'pack',
    ('POST', '/adjust'): 'adjust',
    ('POST', '/adjust/preview'): 'adjust',
    ('POST', '/adjust/commit'): 'adjust',
    ('POST', '/inventory/found'): 'found',
    ('POST', '/inventory/found-with-new-product'): 'found',
    ('POST', '/void/{transaction_id}'): 'void',
    ('POST', '/void/{transaction_id}/prepare'): 'void',
    ('PATCH', '/lots/{lot_id}/rename'): 'rename_lot',
    ('PATCH', '/lots/{lot_code}/supplier-lot'): 'update_supplier_lot',
    ('POST', '/ship'): 'ship_standalone',
    ('POST', '/ship/preview'): 'ship_standalone',
    ('POST', '/ship/commit'): 'ship_standalone',
    ('POST', '/sales/orders/{order_id}/ship'): 'ship_order',
    ('POST', '/sales/orders/{order_id}/ship/preview'): 'ship_order',
    ('POST', '/sales/orders/{order_id}/ship/commit'): 'ship_order',
    ('POST', '/sales/orders'): 'create_order',
    ('POST', '/sales/orders/extract/approve'): 'create_order',
    ('POST', '/sales/orders/{order_id}/lines'): 'add_order_lines',
    ('PATCH', '/sales/orders/{order_id}/lines/{line_id}/update'): 'update_order_line',
    ('PATCH', '/sales/orders/{order_id}/lines/{line_id}/cancel'): 'cancel_order_line',
    ('PATCH', '/sales/orders/{order_id}'): 'update_order_header',
    ('PATCH', '/sales/orders/{order_id}/status'): 'update_order_status',
    ('POST', '/sales-orders/{so_number}/ready'): 'mark_order_ready',
    ('POST', '/sales/orders/{order_id}/cancel'): 'cancel_order',
    ('POST', '/sales/orders/{order_id}/close'): 'close_order',    # legacy exception policy also enforced in the shared core
    ('POST', '/sales/orders/{order_id}/reopen'): 'reopen_order',
    ('POST', '/purchase-orders'): 'create_expected_receipt',
    ('POST', '/expected-receipts'): 'create_expected_receipt',
    ('PATCH', '/expected-receipts/{expected_receipt_id}'): 'create_expected_receipt',
    ('POST', '/expected-receipts/extract/approve'): 'create_expected_receipt',
    ('POST', '/customers'): 'manage_customers',
    ('PATCH', '/customers/{customer_id}'): 'manage_customers',
    # A3b /exceptions writes (named actors only; kind-specific owner checks in the handler)
    ('POST', '/exceptions/{exception_id}/resolve'): 'resolve_exception',
    ('POST', '/exceptions/{exception_id}/resolve/prepare'): 'resolve_exception',
    ('POST', '/order-confirmations/{order_id}/check'): 'approve_exception',  # Also verify the named owner in the handler.
    ('POST', '/order-pickup-emails/{order_id}/check'): 'approve_exception',  # Same rule as the line above.
    ('POST', '/supplier-joins/preview'): 'approve_exception',
    ('POST', '/supplier-joins/confirm'): 'approve_exception',
    ('POST', '/exceptions/{exception_id}/approve'): 'approve_exception',
    ('POST', '/exceptions/{exception_id}/reject'): 'approve_exception',
    ('POST', '/exceptions/{exception_id}/hold-again'): 'rehold_lot',
    ('POST', '/exceptions/{exception_id}/release-all'): 'approve_exception',
}
# Actor-reachable writes with no §4.3 row. Listed so the completeness test
# names every exemption; each stays open to every named role as today.
UNGATED_ROUTES = frozenset({
    ('POST', '/attachments'),                    # A6 named actor + per-file ownership in attachments.py
    ('POST', '/shipments/{shipment_id}/attachments'), # A6 uploader + shipment-role/context checks
    # F1 transport authenticates every request; relayed FL actions retain A2 checks.
    ('POST', '/assistant/session'),
    ('POST', '/assistant/resume'),
    ('POST', '/assistant/turn'),
    ('POST', '/assistant/record'),
    ('POST', '/assistant/cancel'),
    ('POST', '/assistant/confirm-sku'),
    ('POST', '/assistant/receive-new-lot'),
    ('POST', '/assistant/attachment'),
    ('POST', '/assistant/attachment/read'),
    ('POST', '/assistant/transcribe'),
    ('POST', '/products/resolve'),                 # lookup, no business write
    ('POST', '/reports/shift-summary/confirm'),    # A9: any named actor confirms their OWN shift; shared keys → 403 ACTOR_REQUIRED in the handler
    ('POST', '/resolve'),                          # A4 resolution, read-only
    ('POST', '/sales/orders/{order_id}/allocations'),                           # planning board
    ('POST', '/sales/orders/{order_id}/allocations/{allocation_id}/release'),
    ('PATCH', '/lots/{lot_id}/received-at'),       # date fix; more than 14 days back is Michael's, checked in the handler
    ('POST', '/suppliers'),                        # vendor list, FOLLOWUPS P1.11
    ('POST', '/expected-receipts/extract'),        # intake: stores the document only
    ('POST', '/expected-receipts/match'),
    ('POST', '/sales/orders/extract'),
    ('POST', '/sales/orders/match'),
    ('POST', '/purchase-documents/{document_id}/extract'),
    ('POST', '/production/runs'),                  # scheduling S1, not a ledger write
    ('PATCH', '/production/runs/{run_id}'),
    ('POST', '/production/runs/{run_id}/cancel'),
    ('POST', '/production/runs/{run_id}/complete'),
    ('PUT', '/production/runs/{run_id}/coverage'),
    ('POST', '/dashboard/api/notes'),              # notes CRUD
    ('PUT', '/dashboard/api/notes/{note_id}'),
    ('PUT', '/dashboard/api/notes/{note_id}/toggle'),
    ('DELETE', '/dashboard/api/notes/{note_id}'),
    ('POST', '/supply-requests'),                  # supplies queue
    ('PATCH', '/supply-requests/{supply_request_id}'),
    ('POST', '/notices/{notice_id}/read'),         # 109: a named person marks their OWN notice read (handler checks)
    ('POST', '/notices/read-all'),
    ('POST', '/notices/office-contact'),           # 109: Michael only, checked in the handler
    ('POST', '/notices/test'),                     # 109: owner only, checked in the handler
    ('POST', '/receive/{transaction_id}/link'),     # 111: Luz or Michael only, checked in the handler
    ('POST', '/receive/links/{link_id}/undo'),       # 111: same
    ('POST', '/stock-levels'),  # Arturo proposes, checked by name in the handler
    ('POST', '/stock-levels/{proposal_id}/approve'),  # Michael only
    ('POST', '/coconut-containers'), ('POST', '/coconut-containers/{container_id}/prepare'),
    ('POST', '/ingredient-staging'),  # named Make permission in handler
    ('POST', '/ingredient-staging/count'),  # named count permission in handler
    ('POST', '/stock-counts'),                       # 116: a count that matches the books; who may adjust, checked in the handler
    ('POST', '/stock-counts/{count_id}/review'),     # 116: Arturo or Michael only, checked in the handler
    ('POST', '/purchase-requests'),                  # 114: Arturo only, checked in the handler
    ('POST', '/purchase-requests/{request_id}/link'),    # 114: Luz or Michael only, checked in the handler
    ('POST', '/purchase-requests/{request_id}/unlink'),  # 114: same
    ('POST', '/purchase-requests/{request_id}/cancel'),  # 114: Luz or Michael; Arturo his own while not ordered
    ('POST', '/order-drafts'),  # Named office people checked by order_drafts.authorize
    ('POST', '/order-drafts/{draft_id}/discard'),
    ('POST', '/order-confirmations/{order_id}/send'),
    ('POST', '/order-pickup-emails/{order_id}/send'),    # Same people as the confirmation email
    ('POST', '/ready-check/{order_id}'),             # 117: Arturo or Michael only, checked in the handler; a record, no stock
    ('POST', '/sales/orders/{order_id}/pallets'),                    # 125: Arturo or Michael only, checked in the handler; a record, no stock
    ('POST', '/sales/orders/{order_id}/pallets/{entry_id}/remove'),  # 125: same
    ('POST', '/sales/orders/{order_id}/pallets/confirm-short'),      # 125: same
    ('POST', '/sales/orders/{order_id}/pallets/ship-as-is'),         # 131: Luz or Michael only, checked in the handler; a record, no stock
    ('POST', '/sales/orders/{order_id}/bill-of-lading'),             # 133: any named person; prints the bill of lading and records the print, no stock
})


def require_route(route_key, identity):
    """Apply the matrix to a direct route for a NAMED actor; shared keys pass through."""
    if identity.get('key_kind') != 'actor':
        return None
    action = ROUTE_ACTIONS.get(route_key)
    if action == 'resolve_exception' and role_of(identity) == OFFICE:
        return OFFICE   # the handler allows only the office person's own NO_SIGNED_COPY item (exceptions_enforcement.self_ack)
    return require(action, identity) if action else None


# ---------------------------------------------------------------------------
# Back-dating (design §6.3, decision D6). Every comparison is made on UTC
# instants: two aware datetimes that share a ZoneInfo compare and subtract by
# wall clock in Python, which is off by an hour across a DST change. Plant
# time is for display and business-day math only.
# ---------------------------------------------------------------------------
FUTURE_GRACE = timedelta(minutes=5)   # = main.INVENTORY_OCCURRED_AT_FUTURE_GRACE (clock skew)
LATE_ENTRY_AFTER = timedelta(hours=48)
BACKFILL_AFTER = timedelta(days=14)   # = main.INVENTORY_OCCURRED_AT_STANDARD_WINDOW


def as_utc(value):
    """UTC instant for comparison; a naive value is plant time (as `validate_inventory_occurred_at`)."""
    if value.tzinfo is None:
        value = value.replace(tzinfo=PLANT_TIMEZONE)
    return value.astimezone(timezone.utc)


def elapsed(happened_at, now):
    """`now - happened_at` as real elapsed time, whatever zones the two carry."""
    return as_utc(now) - as_utc(happened_at)


def timing(happened_at, now):
    """Classify `now - happened_at`: future | normal (≤ 48 h) | late (48 h–14 d) | backfill (> 14 d).

    'future' is informational here; `validate_inventory_occurred_at` is what
    rejects it (400 OCCURRED_AT_IN_FUTURE, a draft blocker).
    """
    delta = elapsed(happened_at, now)
    hours = round(delta.total_seconds() / 3600, 2)
    if delta < -FUTURE_GRACE:
        status = 'future'
    elif delta <= LATE_ENTRY_AFTER:
        status = 'normal'
    elif delta <= BACKFILL_AFTER:
        status = 'late'
    else:
        status = 'backfill'
    return {'status': status, 'hours_late': max(hours, 0.0), 'days_late': max(int(hours // 24), 0),
            'happened_at': happened_at.isoformat()}


def require_backdating(identity, happened_at, now):
    """> 14 days is owner-only, at prepare and again at commit. Returns the timing dict."""
    info = timing(happened_at, now)
    if info['status'] == 'backfill' and not allowed('backdate_over_14d', role_of(identity)):
        who = identity.get('name') or _ROLE_NAMES.get(role_of(identity), 'this key')
        fail(403, 'BACKFILL_OWNER_ONLY',
             f'{who} cannot record an entry {info["days_late"]} days after it happened; '
             'entries older than 14 days are owner-only.',
             message_es=f'{who} no puede registrar una entrada {info["days_late"]} días después; '
                        'las entradas de más de 14 días son solo del dueño.',
             action='backdate_over_14d', role=role_of(identity), actor=identity.get('name'),
             days_late=info['days_late'], owner_proof_required=role_of(identity) == SELECTED_OWNER)
    return info


def opens_late_entry(identity, info):
    """Floor, office and the shared keys get a LATE_ENTRY exception; the owner does not (§6.3)."""
    return info['status'] == 'late' and role_of(identity) != OWNER


def late_entry_warning(identity, info):
    if not opens_late_entry(identity, info):
        return None
    days = info['days_late']
    return {'code': 'LATE_ENTRY', 'requires_ack': False,
            'message': f'This will be recorded as a late entry ({days} days) for the owner to acknowledge.',
            'message_es': f'Se registrará como entrada tardía ({days} días) para que el dueño la revise.',
            'refs': {'days_late': days, 'hours_late': info['hours_late']}}


def owner_actor_id(cur):
    cur.execute("SELECT id FROM actors WHERE role='owner' AND active ORDER BY id LIMIT 1")
    row = cur.fetchone()
    return row['id'] if row else None


def open_late_entry(cur, *, identity, info, action, transaction_id, receipt_number, ticket_id,
                    entered_at, product_id=None, lot_id=None, client_source=None):
    """Append the 061 `exceptions(LATE_ENTRY)` row in the caller's transaction; returns its id."""
    from psycopg2.extras import Json
    detail = {'days_late': info['days_late'], 'hours_late': info['hours_late'],
              'happened_at': info['happened_at'], 'entered_at': entered_at.isoformat(),
              'action': action, 'actor_id': identity.get('id'), 'actor': identity.get('name'),
              'role': role_of(identity), 'client_source': client_source}
    cur.execute('''INSERT INTO exceptions(kind,status,severity,product_id,lot_id,transaction_id,
                       receipt_number,ticket_id,detail,owner_actor_id)
                   VALUES ('LATE_ENTRY','open','warn',%s,%s,%s,%s,%s,%s,%s) RETURNING id''',
                (product_id, lot_id, transaction_id, receipt_number, ticket_id, Json(detail),
                 owner_actor_id(cur)))
    return cur.fetchone()['id']


def matrix_markdown():
    """The §4.3 table as rendered in the PR description (kept in sync with the code by a test)."""
    head = '| Action | ' + ' | '.join(ROLES) + ' |'
    rows = [head, '|' + '---|' * (len(ROLES) + 1)]
    for action in ACTIONS:
        rows.append(f'| `{action}` | ' + ' | '.join('✓' if allowed(action, r) else '✗' for r in ROLES) + ' |')
    return '\n'.join(rows)
