"""The one thing this connector may save: an unfinished office order draft.

A draft is an office note on FL's existing "Needs details" screen. It is not a sales
order: it holds no stock and nothing ships from it. A person must open it there, review
it and create the order. This module calls only POST /order-drafts, always as a NEW draft
(version 0), so it can never overwrite or discard something a person typed.

Names are checked against FL before saving. The caller supplies both the ID and the name
it showed the person; if FL's record for that ID has another name, nothing is saved.
"""

import json
import uuid
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from zoneinfo import ZoneInfo

from jsonschema import Draft202012Validator, FormatChecker, ValidationError

from . import identity
from .adapter import ToolFailure, refuse_email

NAME = "saveOrderDraft"
PATH = "/order-drafts"
PLANT_TIME = ZoneInfo("America/New_York")
MAX_DECIMALS = 4
SOURCE_TAG = "Entered through the Claude connector."
# Fixed namespace: the same details from the same person on the same day are one draft.
NAMESPACE = uuid.UUID("6f0f3a52-0f0c-4c53-9f5b-6d6a4b8f7f11")

DESCRIPTION = (
    "Save an UNFINISHED customer order draft for the office to review. This does not create "
    "a sales order, hold stock or ship anything. First find the customer with searchCustomers "
    "and each product with searchProducts, and copy the exact id and name from those results. "
    "Never guess a customer, product, quantity, unit, price, date or PO number: leave out what "
    "the person did not say. Before calling, show the person the full draft and get a clear yes. "
    "Afterwards say it is a draft (or, if already_saved is true, that the same draft was "
    "already there and no second one was made), list what is still missing, and say it must be "
    "reviewed in Office, New order, Needs details."
)
INPUT_SCHEMA = {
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
                        "description": "Price per the unit above, only if the person gave it.",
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


def plant_now():
    return datetime.now(PLANT_TIME)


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


async def save(reader, arguments):
    try:
        Draft202012Validator(INPUT_SCHEMA, format_checker=FormatChecker()).validate(arguments)
    except ValidationError as exc:
        path = ".".join(str(part) for part in exc.absolute_path) or "arguments"
        raise ToolFailure("invalid_arguments", f"Invalid {path}: {exc.validator} constraint")
    if arguments.get("no_po") and arguments.get("customer_po"):
        raise ToolFailure("invalid_arguments", "Give a PO number or say there is none, not both")

    refuse_email((arguments.get("customer") or {}).get("name"))
    for line in arguments["lines"]:
        refuse_email(line["product_name"])

    async def fl(method, path, **kwargs):
        return await reader._request(method, path, headers=reader.caller_headers(), **kwargs)

    customer = {"id": None, "label": ""}
    if arguments.get("customer"):
        wanted = arguments["customer"]
        found = await fl("GET", "/customers/search", params={"q": wanted["name"]})
        row = _match(found.get("results"), wanted["id"], wanted["name"], "customer")
        customer = {"id": row["id"], "label": row["name"]}

    products = {}
    lines = []
    for line in arguments["lines"]:
        key = (line["product_id"], line["product_name"])
        if key not in products:
            found = await fl("GET", "/products/search", params={"q": key[1], "limit": 100})
            products[key] = _match(found.get("products"), key[0], key[1], "product")
            if products[key].get("active") is False:
                raise ToolFailure(
                    "inactive_product", "Nothing was saved. That product is archived in FL."
                )
        lines.append(
            {
                "product": {"id": products[key]["id"], "label": products[key]["name"]},
                "quantity": plain(line["quantity"], "A quantity"),
                "unit": line["unit"],
                "unit_price": plain(line["unit_price"], "A price") if "unit_price" in line else "",
            }
        )

    now = plant_now()
    note = arguments.get("source_note", "").strip()
    form = {
        "customer": customer,
        "customer_po": arguments.get("customer_po", "").strip(),
        "no_po": arguments.get("no_po", False),
        "requested_ship_date": arguments.get("requested_ship_date", ""),
        "order_date": now.date().isoformat(),
        "notes": arguments.get("notes", ""),
        "source_note": f"{note} {SOURCE_TAG}".strip(),
        "lines": lines,
    }
    # A repeat after a lost answer gets the same ID, and FL replays the first save.
    who = identity.current_identity().email

    def draft_id_for(details):
        return str(uuid.uuid5(NAMESPACE, json.dumps([who, details], sort_keys=True)))

    # The ID covers one day, so the same order tomorrow is a new order. In the first hour of a
    # day, a repeat of a save made just before midnight must still find that save.
    if now.hour == 0:
        before = form | {"order_date": (now.date() - timedelta(days=1)).isoformat()}
        try:
            earlier = await fl("GET", f"{PATH}/{draft_id_for(before)}")
        except ToolFailure as exc:
            if exc.payload.get("status") != 409:  # 409: FL has no such unfinished draft
                raise
        else:
            # The ID comes from the details themselves, and FL raises the version on any change.
            if earlier["version"] != 1:
                raise ToolFailure(
                    "already_changed",
                    "Nothing new was saved. This draft was saved just before midnight and a "
                    "person has changed it since. Open it in Needs details.",
                )
            return receipt(earlier, already_saved=True)

    draft_id = draft_id_for(form)
    try:
        saved = await fl("POST", PATH, json={"id": draft_id, "version": 0, "form": form})
    except ToolFailure as exc:
        if exc.payload["error"] in {"timeout", "unavailable", "upstream_failure"}:
            exc.payload["message"] = (
                "Factory Ledger did not confirm the draft. It may or may not be saved. Calling "
                "again with exactly the same details is safe and will not make a second draft."
            )
        raise
    age = datetime.now(UTC) - datetime.fromisoformat(saved["saved_at"])
    return receipt(saved, already_saved=age > timedelta(seconds=30))


def receipt(saved, *, already_saved):
    return {
        "saved_as": "draft",
        # True: this exact draft was already there, so nothing new was made. If the person
        # really wants a second identical order, it is entered in Factory Ledger.
        "already_saved": already_saved,
        "sales_order_created": False,
        "draft_id": saved["id"],
        "reference": "#" + saved["id"][:8],
        "saved_by": saved["saved_name"],
        "still_missing": saved["missing"],
        "saved_details": saved["form"],
        "next_step": "A person reviews it in Factory Ledger: Office, New order, Needs details.",
    }
