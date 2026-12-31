"""The one thing this connector may save: an unfinished office order draft, in two steps.

A draft is an office note on FL's existing "Needs details" screen. It is not a sales
order: it holds no stock and nothing ships from it. A person must open it there, review
it and create the order.

  prepareOrderDraft  checks the names against FL and returns the exact draft and a ticket.
                     Nothing is saved.
  saveOrderDraft     saves exactly that draft, by its ticket.

One ticket is one intended save. Its draft ID is chosen once, so repeating a save, at any time
and in any order, can never make a second draft: FL keeps the row for that ID even after a
person finishes or discards it. The only business write is POST /order-drafts as a NEW draft
(version 0), so nothing a person typed can be overwritten or discarded from here.
"""

import copy
import secrets
import time
import uuid
from dataclasses import dataclass, field
from datetime import datetime
from decimal import Decimal
from zoneinfo import ZoneInfo

from jsonschema import Draft202012Validator, FormatChecker, ValidationError

from . import identity
from .adapter import ToolFailure, refuse_email

PREPARE = "prepareOrderDraft"
SAVE = "saveOrderDraft"
NAMES = frozenset({PREPARE, SAVE})
PATH = "/order-drafts"
PLANT_TIME = ZoneInfo("America/New_York")
MAX_DECIMALS = 4
TICKET_TTL = 24 * 3600
MAX_TICKETS = 500
# After any of these, FL may or may not have saved what was sent.
UNCLEAR = {
    "timeout", "unavailable", "upstream_failure", "invalid_response", "response_too_large",
}  # fmt: skip
SOURCE_TAG = "Entered through the Claude connector."

PREPARE_DESCRIPTION = (
    "Step 1 of 2. Check a customer order draft and get a ticket for it. Saves nothing. First find "
    "the customer with searchCustomers and each product with searchProducts, and copy the exact id "
    "and name from those results. Never guess a customer, product, quantity, unit, price, date or "
    "PO number: leave out what the person did not say. Then show the person the returned draft, "
    "what is missing, and any open drafts for the same customer, and ask whether to save it."
)
SAVE_DESCRIPTION = (
    "Step 2 of 2. Save the UNFINISHED draft that prepareOrderDraft returned, after the person "
    "clearly said yes to it. This does not create a sales order, hold stock or ship anything. If "
    "the answer is unclear or lost, call again with the SAME ticket: it can never make a second "
    "draft. Prepare a new ticket only for a different order or a change. Afterwards say it is a "
    "draft, what is still missing, and that a person must review it in Office, New order, Needs "
    "details."
)
PREPARE_SCHEMA = {
    "type": "object",
    "additionalProperties": False,
    "required": ["lines"],
    "properties": {
        "customer": {
            "type": "object",
            "additionalProperties": False,
            "required": ["id", "name"],
            "description": "Exact id and name from searchCustomers. Leave out if not certain.",
            "properties": {
                "id": {"type": "integer", "minimum": 1},
                "name": {"type": "string", "minLength": 1, "maxLength": 300},
            },
        },
        "lines": {
            "type": "array",
            "minItems": 1,
            "maxItems": 50,
            "items": {
                "type": "object",
                "additionalProperties": False,
                "required": ["product_id", "product_name", "quantity", "unit"],
                "properties": {
                    "product_id": {
                        "type": "integer",
                        "minimum": 1,
                        "description": "Exact id from searchProducts.",
                    },
                    "product_name": {
                        "type": "string",
                        "minLength": 1,
                        "maxLength": 300,
                        "description": "Exact name from the same searchProducts result.",
                    },
                    "quantity": {"type": "number", "exclusiveMinimum": 0, "maximum": 10000000},
                    "unit": {"enum": ["lb", "cases", "bags", "boxes", "pouches", "each"]},
                    "unit_price": {
                        "type": "number",
                        "minimum": 0,
                        "maximum": 1000000,
                        "description": "Price per the unit above, only if the person gave it. Not "
                        "with pouches: Factory Ledger orders those by the case, so ask for the "
                        "number of cases and the price per case.",
                    },
                },
            },
        },
        "customer_po": {"type": "string", "minLength": 1, "maxLength": 100},
        "no_po": {
            "type": "boolean",
            "description": "True only if the person said there is no PO number.",
        },
        "requested_ship_date": {"type": "string", "format": "date"},
        "notes": {"type": "string", "maxLength": 1000},
        "source_note": {
            "type": "string",
            "maxLength": 400,
            "description": "Where the order came from, such as a phone call or an email.",
        },
    },
}


SAVE_SCHEMA = {
    "type": "object",
    "additionalProperties": False,
    "required": ["ticket"],
    "properties": {
        "ticket": {
            "type": "string",
            "pattern": "^[A-Za-z0-9_-]{16}$",
            "description": "The ticket from prepareOrderDraft for the draft the person approved.",
        }
    },
}


@dataclass
class Ticket:
    email: str
    draft_id: str
    form: dict
    arguments: dict
    expires_at: float
    receipt: dict | None = field(default=None)
    unclear: bool = False  # a save was sent and FL's answer never came


def validate(schema, arguments):
    try:
        Draft202012Validator(schema, format_checker=FormatChecker()).validate(arguments)
    except ValidationError as exc:
        path = ".".join(str(part) for part in exc.absolute_path) or "arguments"
        raise ToolFailure("invalid_arguments", f"Invalid {path}: {exc.validator} constraint")


def plain(number, what):
    """12.0 -> '12', 0.5 -> '0.5': the text a person would type. Refused, never rounded."""
    exact = Decimal(str(number)).normalize()
    if exact.as_tuple().exponent < -MAX_DECIMALS:
        raise ToolFailure(
            "invalid_arguments",
            f"Nothing was saved. {what} has more than {MAX_DECIMALS} decimal places. Ask the "
            "person for the number they want.",
        )
    return format(exact, "f")


def _match(rows, record_id, name, what):
    row = next((r for r in rows or [] if isinstance(r, dict) and r.get("id") == record_id), None)
    if row is None or row.get("name") != name:
        raise ToolFailure(
            "name_mismatch",
            f"Nothing was saved. Factory Ledger does not have {what} {record_id} under that exact "
            "name. Search again and ask the person which one they mean.",
        )
    return row


class OrderDrafts:
    """Tickets live in this one process. After a restart people sign in and prepare again."""

    def __init__(self, reader):
        self.reader = reader
        self.tickets: dict[str, Ticket] = {}

    async def call(self, name, arguments):
        return await (self.prepare if name == PREPARE else self.save)(arguments)

    async def _fl(self, method, path, **kwargs):
        headers = self.reader.caller_headers()
        return await self.reader._request(method, path, headers=headers, **kwargs)

    async def _named(self, arguments):
        """FL's own record for every name, or a refusal. Returns (customer, products)."""
        customer = {"id": None, "label": ""}
        if arguments.get("customer"):
            wanted = arguments["customer"]
            found = await self._fl("GET", "/customers/search", params={"q": wanted["name"]})
            row = _match(found.get("results"), wanted["id"], wanted["name"], "customer")
            customer = {"id": row["id"], "label": row["name"]}
        products = {}
        for line in arguments["lines"]:
            key = (line["product_id"], line["product_name"])
            if key in products:
                continue
            found = await self._fl("GET", "/products/search", params={"q": key[1], "limit": 100})
            row = _match(found.get("products"), key[0], key[1], "product")
            if row.get("active") is False:
                raise ToolFailure(
                    "inactive_product", "Nothing was saved. That product is archived in FL."
                )
            products[key] = {"id": row["id"], "label": row["name"]}
        return customer, products

    async def _open_for(self, customer):
        """Unfinished drafts already waiting for this customer, so a person can spot a repeat."""
        if not customer["id"]:
            return []
        rows = (await self._fl("GET", PATH))["drafts"]
        return [
            {
                "reference": "#" + row["id"][:8],
                "saved_by": row["saved_name"],
                "saved_at": row["saved_at"],
            }
            for row in rows
            if row["customer"] == customer["label"]
        ]

    async def prepare(self, arguments):
        validate(PREPARE_SCHEMA, arguments)
        if arguments.get("no_po") and arguments.get("customer_po"):
            raise ToolFailure(
                "invalid_arguments", "Give a PO number or say there is none, not both"
            )
        refuse_email((arguments.get("customer") or {}).get("name"))
        for line in arguments["lines"]:
            refuse_email(line["product_name"])
            if line["unit"] == "pouches" and "unit_price" in line:
                # FL's order screen turns pouches into cases but keeps the price number, so $2 a
                # pouch would become $2 a case. Only the person can say the price per case.
                raise ToolFailure(
                    "price_per_pouch",
                    "Nothing was saved. Factory Ledger sells pouches by the case, and a price per "
                    "pouch would be read as a price per case. Ask the person for the number of "
                    "cases and the price per case. Do not work the price out yourself.",
                )
        numbers = [
            (
                plain(line["quantity"], "A quantity"),
                plain(line["unit_price"], "A price") if "unit_price" in line else "",
            )
            for line in arguments["lines"]
        ]
        customer, products = await self._named(arguments)
        note = arguments.get("source_note", "").strip()
        form = {
            "customer": customer,
            "customer_po": arguments.get("customer_po", "").strip(),
            "no_po": arguments.get("no_po", False),
            "requested_ship_date": arguments.get("requested_ship_date", ""),
            "order_date": datetime.now(PLANT_TIME).date().isoformat(),
            "notes": arguments.get("notes", ""),
            "source_note": f"{note} {SOURCE_TAG}".strip(),
            "lines": [
                {
                    "product": products[(line["product_id"], line["product_name"])],
                    "quantity": quantity,
                    "unit": line["unit"],
                    "unit_price": price,
                }
                for line, (quantity, price) in zip(arguments["lines"], numbers, strict=True)
            ],
        }
        waiting = await self._open_for(customer)
        now = time.time()
        self.tickets = {k: t for k, t in self.tickets.items() if t.expires_at > now}
        while len(self.tickets) >= MAX_TICKETS:
            del self.tickets[next(iter(self.tickets))]
        ticket = secrets.token_urlsafe(12)
        self.tickets[ticket] = Ticket(
            email=identity.current_identity().email,
            draft_id=str(uuid.uuid4()),
            form=form,
            arguments=copy.deepcopy(arguments),
            expires_at=now + TICKET_TTL,
        )
        return {
            "saved": False,
            "ticket": ticket,
            "draft": form,
            "not_given": [
                what
                for what, given in [
                    ("customer", customer["id"]),
                    ("ship date", form["requested_ship_date"]),
                    ("PO number", form["customer_po"] or form["no_po"]),
                    ("price", all(price for _, price in numbers)),
                ]
                if not given
            ],
            "open_drafts_for_this_customer": waiting,
            "next_step": "Show this to the person. Save only after a clear yes.",
        }

    async def save(self, arguments):
        validate(SAVE_SCHEMA, arguments)
        ticket = self.tickets.get(arguments["ticket"])
        if (
            ticket is None
            or ticket.expires_at <= time.time()
            or ticket.email != identity.current_identity().email
        ):
            raise ToolFailure(
                "unknown_ticket",
                "This ticket is not known or is over a day old. If an earlier save was unclear, "
                "check Needs details first. Otherwise prepare the draft again and ask again.",
            )
        if ticket.receipt is None:
            # The yes can come hours later: a renamed or archived record stops the save.
            try:
                await self._named(ticket.arguments)
            except ToolFailure as exc:
                if ticket.unclear:
                    exc.payload["message"] = (
                        "An earlier try may already have saved this draft, and it could not be "
                        "checked now. Look in Needs details before preparing it again."
                    )
                raise
        body = {"id": ticket.draft_id, "version": 0, "form": ticket.form}
        try:
            saved = await self._fl("POST", PATH, json=body)
        except ToolFailure as exc:
            details = exc.payload.get("details")
            reason = details.get("detail") if isinstance(details, dict) else None
            code = reason.get("error_code") if isinstance(reason, dict) else None
            if exc.payload["error"] in UNCLEAR:
                ticket.unclear = True
                exc.payload["message"] = (
                    "Factory Ledger did not confirm the draft. It may or may not be saved. Call "
                    "again with the same ticket: that can never make a second draft."
                )
            elif exc.payload.get("status") == 409 and code == "DRAFT_CHANGED":
                # The ID was made for this ticket alone, so FL already holds its draft.
                raise ToolFailure(
                    "already_handled",
                    "This draft was saved earlier, and a person has changed, finished or "
                    "discarded it since. Nothing new was saved.",
                    409,
                ) from None
            raise
        repeat = ticket.receipt is not None
        ticket.receipt = {
            "saved_as": "draft",
            "sales_order_created": False,
            "draft_id": saved["id"],
            "reference": "#" + saved["id"][:8],
            "saved_by": saved["saved_name"],
            "still_missing": saved["missing"],
            "saved_details": saved["form"],
            "next_step": "A person reviews it in Factory Ledger: Office, New order, Needs details.",
        }
        return ticket.receipt | {"already_confirmed_before": repeat}
