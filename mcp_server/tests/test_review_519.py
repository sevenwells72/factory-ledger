"""Each problem Codex found in pull request 519, as it was described there."""

import asyncio
import json
import shutil
import subprocess

import httpx
import pytest

from factory_ledger_mcp import drafts
from factory_ledger_mcp.adapter import ToolFailure
from factory_ledger_mcp.auth import CLAUDE_CALLBACK, Authenticator
from factory_ledger_mcp.identity import Identity, identity_scope
from factory_ledger_mcp.server import create_app

from .ledger_harness import ACTOR_KEY, ROOT
from .test_auth import (
    ADMIN,
    PUBLIC_URL,
    REDIRECT_URI,
    bearer,
    exchange,
    google_settings,
    start_sign_in,
)
from .test_drafts import (  # noqa: F401
    CUSTOMER,
    LINE,
    ORDER,
    google_app,
    office,
    prepare,
    save,
    signed_in,
    tool,
    tools,
)
from .test_m0 import whoami_handler


def fl_with_drafts(request):
    """A stand-in FL that knows the synthetic names and has no drafts waiting."""
    answers = {
        "/customers/search": {"results": [CUSTOMER]},
        "/products/search": {"products": [{"id": 2, "name": "MCP Test Batch"}]},
        "/order-drafts": {"drafts": []},
    }
    if request.url.path in answers and request.method == "GET":
        return httpx.Response(200, json=answers[request.url.path])
    return whoami_handler([])(request)


async def limited_client(client, scope):
    body = {
        "redirect_uris": [CLAUDE_CALLBACK],
        "token_endpoint_auth_method": "none",
        "scope": scope,
    }
    return (await client.post("/register", json=body)).json()["client_id"]


@pytest.mark.parametrize("requested", [None, "all.read", "all.read drafts.save"])
async def test_1_a_client_registered_to_read_never_gets_drafts(requested):
    async with google_app([]) as (client, _):
        client_id = await limited_client(client, "all.read")
        extra = {"scope": requested} if requested else {}
        query, verifier = await start_sign_in(
            client, client_id, ADMIN, redirect_uri=CLAUDE_CALLBACK, **extra
        )
        tokens = await exchange(
            client, client_id, query["code"][0], verifier, redirect_uri=CLAUDE_CALLBACK
        )
        assert tokens.json()["scope"] == "all.read"
        client.headers.update(bearer(tokens.json()["access_token"]))
        assert len(await tools(client)) == 17
        assert (await save(client, ORDER))["structuredContent"]["error"] == "write_blocked"


async def ticket_for(client, order=ORDER):
    return {"ticket": (await prepare(client, order))["structuredContent"]["data"]["ticket"]}


async def test_2_two_saves_at_once_make_one_draft(office):  # noqa: F811
    async with office() as (client, db):
        ticket = await ticket_for(client)
        results = await asyncio.gather(*(tool(client, drafts.SAVE, ticket) for _ in range(4)))
        ids = {r["structuredContent"]["data"]["draft_id"] for r in results}
        assert len(ids) == 1
        assert db.sql("SELECT count(*) FROM customer_order_drafts") == "1"


async def test_2_a_new_order_with_the_same_details_is_not_swallowed(office):  # noqa: F811
    async with office() as (client, db):
        for _ in range(2):
            assert not (await save(client, ORDER))["isError"]
        assert db.sql("SELECT count(*) FROM customer_order_drafts") == "2"


async def test_a_ticket_is_only_for_its_own_person_and_only_for_a_day(monkeypatch):
    async with google_app([], fl_with_drafts) as (client, _):
        await signed_in(client, ADMIN)
        monkeypatch.setattr(drafts, "TICKET_TTL", -1)  # over a day ago, as far as it knows
        ticket = await ticket_for(client)
        expired = await tool(client, drafts.SAVE, ticket)
        assert expired["structuredContent"]["error"] == "unknown_ticket"
    store = drafts.OrderDrafts(None)
    store.tickets["A" * 16] = drafts.Ticket("other@example.invalid", "", {}, {}, 9e12)
    me = Identity(ADMIN, "admin_office_floor", "synthetic")
    with identity_scope(me), pytest.raises(ToolFailure) as refused:
        await store.save({"ticket": "A" * 16})
    assert refused.value.payload["error"] == "unknown_ticket"


async def test_a_name_changed_before_the_yes_stops_the_save(office):  # noqa: F811
    async with office() as (client, db):
        ticket = await ticket_for(client)
        db.sql("UPDATE products SET name='Something else' WHERE id=2")
        result = await tool(client, drafts.SAVE, ticket)
        assert result["structuredContent"]["error"] == "name_mismatch"
        assert db.sql("SELECT count(*) FROM customer_order_drafts") == "0"


async def test_step_two_accepts_nothing_but_the_ticket(office):  # noqa: F811
    async with office() as (client, db):
        ticket = await ticket_for(client)
        for change in ({"version": 2}, {"form": {}}, {"draft_id": "x"}):
            result = await tool(client, drafts.SAVE, ticket | change)
            assert result["structuredContent"]["error"] == "invalid_arguments"
        assert db.sql("SELECT count(*) FROM customer_order_drafts") == "0"


@pytest.mark.parametrize("name", ["mcp test customer", "MCP  Test Customer", " MCP Test Customer"])
async def test_4_names_must_be_exactly_the_same(office, name):  # noqa: F811
    async with office() as (client, db):
        result = await save(client, ORDER | {"customer": {"id": 1, "name": name}})
        assert result["structuredContent"]["error"] == "name_mismatch"
        assert db.sql("SELECT count(*) FROM customer_order_drafts") == "0"


@pytest.mark.parametrize("field", ["quantity", "unit_price"])
@pytest.mark.parametrize("number", [0.0000004, 1.2345678, 1e-7])
async def test_5_numbers_are_refused_rather_than_rounded(office, field, number):  # noqa: F811
    async with office() as (client, db):
        result = await save(client, {"lines": [LINE | {field: number}]})
        assert result["structuredContent"]["error"] == "invalid_arguments"
        assert db.sql("SELECT count(*) FROM customer_order_drafts") == "0"


@pytest.mark.parametrize(
    "number,text",
    [(0.1, "0.1"), (41.5, "41.5"), (1.2345, "1.2345"), (1234567.89, "1234567.89"), (3.0, "3")],
)
def test_5_ordinary_numbers_are_kept_exactly(number, text):
    assert drafts.plain(number, "quantity") == text


@pytest.mark.parametrize("pinned,accepted", [("", False), (REDIRECT_URI, True)])
async def test_6_chatgpt_only_with_its_one_exact_address(pinned, accepted):
    from mcp.server.auth.provider import RegistrationError
    from mcp.shared.auth import OAuthClientInformationFull

    async def registers(uri):
        auth = Authenticator(google_settings(chatgpt_callback=pinned))
        async with auth:
            info = OAuthClientInformationFull(
                redirect_uris=[uri], token_endpoint_auth_method="none"
            )
            try:
                await auth.provider.register_client(info)
                return True
            except RegistrationError:
                return False

    assert await registers(REDIRECT_URI) is accepted
    assert not await registers("https://chatgpt.com/connector/oauth/made-up")
    assert await registers(CLAUDE_CALLBACK)


@pytest.mark.parametrize(
    "url",
    [
        "https://Mcp.example.invalid",
        "https://mcp.example.invalid:443",
        "HTTPS://mcp.invalid",
        "https://mücp.invalid",
    ],
)
def test_7_the_public_address_must_be_in_its_one_normal_form(url):
    with pytest.raises(ValueError, match="MCP_PUBLIC_URL"):
        google_settings(public_url=url)


async def test_8_an_email_never_goes_into_a_lookup_address():
    calls = []
    async with google_app(calls) as (client, _):
        await signed_in(client, ADMIN)
        before = len(calls)
        from .conftest import rpc

        for name in ("searchCustomers", "searchProducts"):
            result = await rpc(
                client, "all", "tools/call",
                {"name": name, "arguments": {"q": "person@example.invalid"}},
            )  # fmt: skip
            assert result["result"]["structuredContent"]["error"] == "invalid_arguments"
        change = {"customer": {"id": 1, "name": "person@example.invalid"}}
        assert (await save(client, ORDER | change))["structuredContent"][
            "error"
        ] == "invalid_arguments"
        assert len(calls) == before


async def test_6_switching_chatgpt_off_ends_its_old_registrations():
    from mcp.shared.auth import OAuthClientInformationFull

    async with Authenticator(google_settings()) as on:
        info = OAuthClientInformationFull(
            redirect_uris=[REDIRECT_URI], token_endpoint_auth_method="none"
        )
        await on.provider.register_client(info)
        assert await on.provider.get_client(info.client_id)
    async with Authenticator(google_settings(chatgpt_callback="")) as off:
        assert await off.provider.get_client(info.client_id) is None


async def test_a_locked_service_starts_and_refuses_even_when_fl_is_down():
    app = create_app(
        google_settings(auth_mode="locked"),
        backend_transport=httpx.MockTransport(lambda request: httpx.Response(503)),
    )
    async with app.router.lifespan_context(app):
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url=PUBLIC_URL) as client:
            assert (await client.get("/health")).json()["auth"] == "locked"
            assert (await client.post("/mcp", json={})).status_code == 401


async def test_refusals_and_success_use_the_same_address():
    async with google_app([]) as (client, _):
        client_id = await limited_client(client, "all.read")
        answer, _ = await start_sign_in(client, client_id, ADMIN, redirect_uri=CLAUDE_CALLBACK)
        assert answer["iss"] == [PUBLIC_URL]


# ----- Third review -----

POUCHES = {"product_id": 3, "product_name": "MCP Test Pouch 12x10 OZ"}


def office_line(url, unit, quantity, price):
    """What FL's real order screen makes of a saved line: its real lookup, its real code."""
    asked = {
        "kind": "unit",
        "query": unit,
        "quantity": quantity,
        "context": {"product_id": 3, "action": "order", "group": "office"},
    }
    with httpx.Client(trust_env=False) as fl:  # to this computer only
        found = fl.post(url + "/resolve", json=asked, headers={"X-API-Key": ACTOR_KEY})
    assert found.status_code == 200, found.text
    code = """const o=require(process.argv[1]),[r,q,u,p]=JSON.parse(process.argv[2]);
        console.log(JSON.stringify(o.resolvedLine(r,3,q,u,{unit_price:p})))"""
    given = json.dumps([found.json(), quantity, unit, price])
    screen = str(ROOT / "dashboard/office-logic.js")
    done = subprocess.run(
        ["node", "-e", code, screen, given], capture_output=True, text=True, check=True
    )
    return json.loads(done.stdout)


@pytest.mark.skipif(not shutil.which("node"), reason="needs node to run FL's order screen code")
async def test_r3_1_no_price_can_change_its_unit_on_the_order_screen(office, ledger):  # noqa: F811
    async with office() as (client, db):
        db.sql("""INSERT INTO products (id,name,type,active,case_size_lb,pack_format,bags_per_case)
                  VALUES (3,'MCP Test Pouch 12x10 OZ','finished',true,7.5,'bagged',12)""")
        # The danger is real: 24 pouches at $2 (= $48) becomes 2 cases at $2 (= $4).
        moved = office_line(ledger[1], "pouches", 24, 2)
        assert (moved["quantity"], moved["unit"], moved["unit_price"]) == (2, "cases", 2)
        for price in (2, 0):
            line = POUCHES | {"quantity": 24, "unit": "pouches", "unit_price": price}
            result = await prepare(client, ORDER | {"lines": [line]})
            assert result["structuredContent"]["error"] == "price_per_pouch"
            assert "price per case" in result["structuredContent"]["message"]
        assert db.sql("SELECT count(*) FROM customer_order_drafts") == "0"
        # One priced pouch line stops the whole order, wherever it stands.
        result = await prepare(client, ORDER | {"lines": [LINE, line]})
        assert result["structuredContent"]["error"] == "price_per_pouch"
        # Pouches without a price are fine, and every other unit keeps quantity, unit and price.
        line = POUCHES | {"quantity": 24, "unit": "pouches"}
        saved = await save(client, ORDER | {"lines": [line]})
        assert saved["structuredContent"]["data"]["saved_details"]["lines"][0]["unit_price"] == ""
        for unit in ("lb", "cases", "boxes", "bags", "each"):
            line = POUCHES | {"quantity": 24, "unit": unit, "unit_price": 2}
            saved = await save(client, ORDER | {"lines": [line]})
            kept = saved["structuredContent"]["data"]["saved_details"]["lines"][0]
            assert (kept["quantity"], kept["unit"], kept["unit_price"]) == ("24", unit, "2")
            moved = office_line(ledger[1], unit, 24, 2)
            assert (moved["quantity"], moved["unit"], moved["unit_price"]) == (24, unit, 2)


async def test_r3_after_a_lost_answer_nothing_claims_it_was_not_saved():
    renamed = False

    def handler(request):
        if request.url.path == "/order-drafts" and request.method == "POST":
            raise httpx.ReadTimeout("synthetic")
        if renamed and request.url.path == "/products/search":
            return httpx.Response(200, json={"products": [{"id": 2, "name": "New name"}]})
        return fl_with_drafts(request)

    async with google_app([], handler) as (client, _):
        await signed_in(client, ADMIN)
        ticket = await ticket_for(client)
        await tool(client, drafts.SAVE, ticket)
        renamed = True
        message = (await tool(client, drafts.SAVE, ticket))["structuredContent"]["message"]
        assert "may already have saved" in message and "Nothing was saved" not in message


@pytest.mark.parametrize(
    "code,error", [("DRAFT_CHANGED", "already_handled"), ("DRAFTS_OFF", "ledger_error")]
)
async def test_r3_only_a_changed_draft_counts_as_already_handled(code, error):
    def handler(request):
        if request.url.path == "/order-drafts" and request.method == "POST":
            return httpx.Response(409, json={"detail": {"error_code": code}})
        return fl_with_drafts(request)

    async with google_app([], handler) as (client, _):
        await signed_in(client, ADMIN)
        result = await tool(client, drafts.SAVE, await ticket_for(client))
        assert result["structuredContent"]["error"] == error
