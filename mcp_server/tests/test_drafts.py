"""Claude sign-in and the order-draft action: real FL handlers, real database, made-up data."""

import copy
from contextlib import asynccontextmanager
from urllib.parse import parse_qs, urlsplit

import httpx
import pytest

from factory_ledger_mcp import drafts
from factory_ledger_mcp.auth import CLAUDE_CALLBACK, GOOGLE_AUTH_URL
from factory_ledger_mcp.config import Settings
from factory_ledger_mcp.identity import AllowedUser
from factory_ledger_mcp.server import create_app, instructions

from .conftest import HEADERS, STUB_ADMIN, TOKEN, rpc
from .ledger_harness import ACTOR_KEY, ROOT
from .test_auth import (
    ADMIN,
    FLOOR,
    MCP_HEADERS,
    OUTSIDER,
    PUBLIC_URL,
    FakeGoogle,
    bearer,
    google_settings,
    pkce,
    register,
    sign_in,
    start_sign_in,
)
from .test_m0 import whoami_handler

CUSTOMER = {"id": 1, "name": "MCP Test Customer"}
LINE = {"product_id": 2, "product_name": "MCP Test Batch", "quantity": 12, "unit": "cases"}
ORDER = {
    "customer": CUSTOMER,
    "lines": [LINE | {"unit_price": 41.5}],
    "customer_po": "PO-77",
    "requested_ship_date": "2027-02-01",
    "source_note": "Phone call",
}


async def tools(client, group="all"):
    return (await rpc(client, group, "tools/list"))["result"]["tools"]


async def tool(client, name, arguments, group="all"):
    params = {"name": name, "arguments": arguments}
    return (await rpc(client, group, "tools/call", params))["result"]


async def prepare(client, arguments):
    return await tool(client, drafts.PREPARE, arguments)


async def save(client, arguments):
    """Both steps, as Claude does them after a yes. A refusal in step 1 is returned as it is."""
    prepared = await prepare(client, arguments)
    if prepared["isError"]:
        return prepared
    ticket = prepared["structuredContent"]["data"]["ticket"]
    return await tool(client, drafts.SAVE, {"ticket": ticket})


@pytest.fixture
def office(ledger):
    """Real FL with order drafts installed (database change 121) and the actor as Michael."""
    db, url = ledger
    db.sql((ROOT / "migrations/121_order_drafts.sql").read_text())

    @asynccontextmanager
    async def open_stack(drafts_enabled=True, actor_role="owner", person="Michael"):
        db.sql(f"""
            UPDATE actors SET role='{actor_role}' WHERE id=1;
            DELETE FROM person_choices;
            INSERT INTO person_choices (actor_id, display_name, role_label, sort_order)
                VALUES (1, '{person}', 'Synthetic', 1);
        """)
        role = "floor" if actor_role == "floor" else "admin_office_floor"
        user = AllowedUser(STUB_ADMIN, role, ACTOR_KEY, 1, "Synthetic MCP actor", actor_role)
        app = create_app(
            Settings(
                environment="test",
                auth_mode="local_stub",
                dev_token=TOKEN,
                ledger_url=url,
                dev_email=STUB_ADMIN,
                allowed_users={STUB_ADMIN: user},
                drafts_enabled=drafts_enabled,
            )
        )
        async with app.router.lifespan_context(app):
            async with httpx.AsyncClient(
                transport=httpx.ASGITransport(app=app),
                base_url="http://127.0.0.1:8000",
                headers=HEADERS,
            ) as client:
                yield client, db

    return open_stack


def without_last_used(snapshot):
    snapshot = copy.deepcopy(snapshot)
    snapshot["actors"][0]["last_used_at"] = None
    return snapshot


async def test_preparing_saves_nothing_and_saving_adds_only_the_draft(office):
    async with office() as (client, db):
        before = without_last_used(db.snapshot())
        assert before["customer_order_drafts"] == []
        prepared = (await prepare(client, ORDER))["structuredContent"]["data"]
        assert prepared["saved"] is False and prepared["not_given"] == []
        assert without_last_used(db.snapshot()) == before
        ticket = {"ticket": prepared["ticket"]}
        first = await tool(client, drafts.SAVE, ticket)
        assert not first["isError"], first
        data = first["structuredContent"]["data"]
        assert data["saved_as"] == "draft" and data["sales_order_created"] is False
        assert data["saved_by"] == "Michael" and data["still_missing"] == []
        assert data["already_confirmed_before"] is False
        assert {k: data["saved_details"][k] for k in prepared["draft"]} == prepared["draft"]
        again = (await tool(client, drafts.SAVE, ticket))["structuredContent"]["data"]
        assert again["draft_id"] == data["draft_id"] and again["already_confirmed_before"] is True
        after = without_last_used(db.snapshot())
        rows = after.pop("customer_order_drafts")
        before.pop("customer_order_drafts")
        # Every other table and sequence is identical: no order, stock hold or shipment.
        assert after == before
        assert len(rows) == 1 and rows[0]["version"] == 1 and rows[0]["finished_at"] is None
        form = rows[0]["form"]
        assert form["customer"] == {"id": 1, "label": "MCP Test Customer"}
        assert form["lines"] == [
            {
                "product": {"id": 2, "label": "MCP Test Batch"},
                "quantity": "12",
                "unit": "cases",
                "unit_price": "41.5",
            }
        ]
        assert form["source_note"] == "Phone call " + drafts.SOURCE_TAG
        # The same order again, prepared again, is a new order. The first one is pointed out.
        second = (await prepare(client, ORDER))["structuredContent"]["data"]
        assert [d["reference"] for d in second["open_drafts_for_this_customer"]] == [
            data["reference"]
        ]


async def test_unsaid_details_stay_blank_and_are_reported(office):
    async with office() as (client, _):
        result = (await save(client, {"lines": [LINE]}))["structuredContent"]["data"]
        assert result["still_missing"] == ["customer", "date"]
        saved = result["saved_details"]
        assert saved["customer"] == {"id": None, "label": ""}
        assert saved["customer_po"] == "" and saved["no_po"] is False
        assert saved["lines"][0]["unit_price"] == ""


@pytest.mark.parametrize(
    "change",
    [
        {"customer": {"id": 1, "name": "Some Other Customer"}},
        {"customer": {"id": 99, "name": "MCP Test Customer"}},
        {"customer": {"id": 1, "name": "MCP Test"}},
        {"lines": [LINE | {"product_id": 1}]},
        {"lines": [LINE | {"product_name": "MCP Test Almonds"}]},
        {"lines": [LINE, LINE | {"product_id": 404}]},
    ],
)
async def test_wrong_or_guessed_names_save_nothing(office, change):
    async with office() as (client, db):
        result = await save(client, ORDER | change)
        assert result["isError"]
        assert result["structuredContent"]["error"] == "name_mismatch"
        assert db.sql("SELECT count(*) FROM customer_order_drafts") == "0"


@pytest.mark.parametrize(
    "change",
    [
        {"lines": []},
        {"lines": [LINE | {"quantity": 0}]},
        {"lines": [LINE | {"quantity": -4}]},
        {"lines": [LINE | {"quantity": "12"}]},
        {"lines": [LINE | {"unit": "pallets"}]},
        {"requested_ship_date": "next Tuesday"},
        {"no_po": True},
        {"draft_id": "x"},
        {"version": 3},
        {"commit": True},
    ],
)
async def test_bad_details_are_refused_before_reaching_fl(change):
    calls = []
    async with google_app(calls) as (client, _):
        await signed_in(client, ADMIN)
        before = len(calls)
        result = await save(client, ORDER | change)
        assert result["structuredContent"]["error"] == "invalid_arguments"
        assert len(calls) == before


async def test_archived_product_is_refused(office):
    async with office() as (client, db):
        db.sql("UPDATE products SET active=false WHERE id=2")
        result = await save(client, ORDER)
        assert result["isError"]
        assert db.sql("SELECT count(*) FROM customer_order_drafts") == "0"


async def test_switch_off_hides_and_refuses_drafts(office):
    async with office(drafts_enabled=False) as (client, db):
        assert len(await tools(client)) == 17
        result = await save(client, ORDER)
        assert result["structuredContent"]["error"] == "write_blocked"
        assert db.sql("SELECT count(*) FROM customer_order_drafts") == "0"


async def test_floor_person_cannot_save_drafts(office):
    async with office(actor_role="floor", person="Arturo") as (client, db):
        assert not drafts.NAMES & {t["name"] for t in await tools(client)}
        assert (await save(client, ORDER))["structuredContent"]["error"] == "write_blocked"
        assert db.sql("SELECT count(*) FROM customer_order_drafts") == "0"


@pytest.mark.parametrize("what", ["changed", "discarded"])
async def test_a_repeat_never_touches_or_copies_what_a_person_did(office, what):
    async with office() as (client, db):
        prepared = (await prepare(client, ORDER))["structuredContent"]["data"]
        ticket = {"ticket": prepared["ticket"]}
        await tool(client, drafts.SAVE, ticket)
        db.sql(
            """UPDATE customer_order_drafts SET version=2,
               form=jsonb_set(form,'{notes}','"Luz called them"')"""
            if what == "changed"
            else """UPDATE customer_order_drafts SET discard_reason='test', finished_by=1,
                    finished_at=now()"""
        )
        before = db.sql("SELECT row_to_json(d) FROM customer_order_drafts d")
        result = await tool(client, drafts.SAVE, ticket)
        assert result["structuredContent"]["error"] == "already_handled"
        assert db.sql("SELECT row_to_json(d) FROM customer_order_drafts d") == before


async def test_lost_answer_says_it_is_safe_to_repeat():
    def handler(request):
        if request.url.path == "/customers/search":
            return httpx.Response(200, json={"results": [CUSTOMER]})
        if request.url.path == "/products/search":
            return httpx.Response(200, json={"products": [{"id": 2, "name": "MCP Test Batch"}]})
        if request.url.path == "/order-drafts" and request.method == "GET":
            return httpx.Response(200, json={"drafts": []})
        if request.url.path == "/order-drafts":
            raise httpx.ReadTimeout("synthetic")
        return whoami_handler([])(request)

    async with google_app([], handler) as (client, _):
        await signed_in(client, ADMIN)
        result = await save(client, ORDER)
        assert result["structuredContent"]["error"] == "timeout"
        assert "same ticket" in result["structuredContent"]["message"]


# ----- Claude sign-in -----


@asynccontextmanager
async def google_app(calls, handler=None, **settings):
    google = FakeGoogle()
    app = create_app(
        google_settings(**({"drafts_enabled": True} | settings)),
        backend_transport=httpx.MockTransport(handler or whoami_handler(calls)),
        outbound_transport=httpx.ASGITransport(app=google.app()),
    )
    async with app.router.lifespan_context(app):
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url=PUBLIC_URL, headers=MCP_HEADERS
        ) as client:
            yield client, app


async def signed_in(client, email, scope="all.read drafts.save"):
    client.headers.pop("Authorization", None)
    registered = await register(client, redirect_uri=CLAUDE_CALLBACK)
    tokens = await sign_in(
        client,
        registered["client_id"],
        email,
        resource=PUBLIC_URL + "/mcp",
        scope=scope,
        redirect_uri=CLAUDE_CALLBACK,
    )
    client.headers.update(bearer(tokens["access_token"]))
    return tokens


async def test_claude_discovers_signs_in_and_sees_the_right_tools():
    async with google_app([]) as (client, _):
        denied = await client.post("/mcp", json={})
        assert denied.status_code == 401
        pointer = denied.headers["www-authenticate"].split('resource_metadata="')[1].split('"')[0]
        resource = (await client.get(pointer)).json()
        assert resource["resource"] == PUBLIC_URL + "/mcp"
        assert resource["scopes_supported"] == ["all.read", "drafts.save"]
        server = (await client.get("/.well-known/oauth-authorization-server")).json()
        assert server["code_challenge_methods_supported"] == ["S256"]
        assert (
            server["registration_endpoint"]
            and "none" in server["token_endpoint_auth_methods_supported"]
        )
        await signed_in(client, ADMIN)
        listed = {t["name"]: t for t in await tools(client)}
        assert len(listed) == 19
        assert listed[drafts.SAVE]["annotations"]["readOnlyHint"] is False
        assert all(
            t["annotations"]["readOnlyHint"] for name, t in listed.items() if name != drafts.SAVE
        )
        # A sign-in that asked only to read, and the floor role, never get the draft action.
        for email, scope in [(ADMIN, "all.read"), (FLOOR, "all.read drafts.save")]:
            await signed_in(client, email, scope)
            assert len(await tools(client)) == 17
            assert (await save(client, ORDER))["structuredContent"]["error"] == "write_blocked"


async def test_sign_in_service_gives_one_identical_address_everywhere():
    """Claude compares these exactly; a single extra slash stops the connection."""
    async with google_app([]) as (client, _):
        for path in ("/mcp", "/office/mcp", "/floor/mcp", ""):
            url = "/.well-known/oauth-protected-resource" + path
            assert (await client.get(url)).json()["authorization_servers"] == [PUBLIC_URL]
        for name in ("oauth-authorization-server", "openid-configuration"):
            assert (await client.get("/.well-known/" + name)).json()["issuer"] == PUBLIC_URL
        client_id = (await register(client, redirect_uri=CLAUDE_CALLBACK))["client_id"]
        for email in (ADMIN, OUTSIDER):  # accepted and refused answers both carry it
            answer, _ = await start_sign_in(client, client_id, email, redirect_uri=CLAUDE_CALLBACK)
            assert answer["iss"] == [PUBLIC_URL]


async def authorize(client, **extra):
    client_id = (await register(client, redirect_uri=CLAUDE_CALLBACK))["client_id"]
    params = {
        "client_id": client_id,
        "redirect_uri": CLAUDE_CALLBACK,
        "response_type": "code",
        "code_challenge": pkce()[1],
        "code_challenge_method": "S256",
        "state": "s1",
    }
    return await client.get("/authorize", params=params | extra)


@pytest.mark.parametrize(
    "extra,error",
    [
        ({"resource": "https://other.example/mcp"}, "invalid_request"),
        ({"scope": "office.write"}, "invalid_scope"),
        ({"response_type": "token"}, "unsupported_response_type"),
        ({"code_challenge_method": "plain"}, "invalid_request"),
    ],
)
async def test_refusals_also_name_the_sign_in_service(extra, error, caplog):
    async with google_app([]) as (client, _):
        response = await authorize(client, **extra)
        location = response.headers["location"]
        assert location.startswith(CLAUDE_CALLBACK + "?")
        answer = parse_qs(urlsplit(location).query)
        assert answer["iss"] == [PUBLIC_URL]
        assert answer["error"] == [error] and answer["state"] == ["s1"]
        assert "sign-in refused before Google" in caplog.text


@pytest.mark.parametrize(
    "scope", ["all.read drafts.save offline_access", "openid all.read", "all.read"]
)
async def test_unfamiliar_scopes_do_not_end_the_sign_in(scope):
    async with google_app([]) as (client, _):
        location = (await authorize(client, scope=scope)).headers["location"]
        assert location.startswith(GOOGLE_AUTH_URL + "?")
        assert "iss" not in parse_qs(urlsplit(location).query)


async def test_sign_in_log_holds_no_email_code_or_token(caplog):
    caplog.set_level("INFO", logger="factory_ledger_mcp")
    async with google_app([]) as (client, _):
        tokens = await signed_in(client, ADMIN)
        assert "sign-in accepted" in caplog.text and "claude.ai" in caplog.text
        for secret in (ADMIN, tokens["access_token"], tokens["refresh_token"], "code="):
            assert secret not in "\n".join(
                r.getMessage() for r in caplog.records if r.name.startswith("factory_ledger_mcp")
            )


async def test_refreshed_sign_in_keeps_the_draft_permission():
    async with google_app([]) as (client, _):
        client_id = (await register(client, redirect_uri=CLAUDE_CALLBACK))["client_id"]
        tokens = await sign_in(
            client,
            client_id,
            ADMIN,
            resource=PUBLIC_URL + "/mcp",
            scope="all.read drafts.save",
            redirect_uri=CLAUDE_CALLBACK,
        )
        refreshed = await client.post(
            "/token",
            data={
                "grant_type": "refresh_token",
                "refresh_token": tokens["refresh_token"],
                "client_id": client_id,
            },
        )
        assert refreshed.status_code == 200, refreshed.text
        client.headers.update(bearer(refreshed.json()["access_token"]))
        assert len(await tools(client)) == 19


@pytest.mark.parametrize("value", ["1", "yes", "", "on"])
def test_draft_switch_accepts_only_true_or_false(monkeypatch, value):
    monkeypatch.setenv("MCP_DRAFTS_ENABLED", value)
    with pytest.raises(ValueError, match="MCP_DRAFTS_ENABLED"):
        Settings.from_env()


def test_claude_is_told_which_system_it_is_reading():
    from factory_ledger_mcp.config import PRODUCTION_LEDGER_ORIGIN

    live = google_settings(
        environment="production",
        ledger_url=PRODUCTION_LEDGER_ORIGIN,
        public_url="https://mcp.example.invalid",
    )
    assert "LIVE" in instructions(live) and "STAGING" not in instructions(live)
    assert "Nothing can be saved" in instructions(live)
    assert "STAGING" in instructions(google_settings(drafts_enabled=True))
    assert drafts.SAVE in instructions(google_settings(drafts_enabled=True))
