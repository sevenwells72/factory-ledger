"""Each problem Codex found in pull request 519, as it was described there."""

from datetime import datetime

import pytest

from factory_ledger_mcp import drafts
from factory_ledger_mcp.auth import CLAUDE_CALLBACK, Authenticator

from .test_auth import (
    ADMIN,
    PUBLIC_URL,
    REDIRECT_URI,
    bearer,
    exchange,
    google_settings,
    start_sign_in,
)
from .test_drafts import LINE, ORDER, google_app, office, save, signed_in, tools  # noqa: F401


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


def at(monkeypatch, text):
    moment = datetime.fromisoformat(text).replace(tzinfo=drafts.PLANT_TIME)
    monkeypatch.setattr(drafts, "plant_now", lambda: moment)


async def test_2_a_repeat_across_midnight_is_still_one_draft(office, monkeypatch):  # noqa: F811
    async with office() as (client, db):
        at(monkeypatch, "2026-12-30T23:59:59")
        first = (await save(client, ORDER))["structuredContent"]["data"]
        assert first["already_saved"] is False
        at(monkeypatch, "2026-12-31T00:00:01")
        again = (await save(client, ORDER))["structuredContent"]["data"]
        assert again["draft_id"] == first["draft_id"] and again["already_saved"] is True
        assert db.sql("SELECT count(*) FROM customer_order_drafts") == "1"
        # The next day's identical order is a new order, not a repeat.
        at(monkeypatch, "2026-12-31T09:00:00")
        later = (await save(client, ORDER))["structuredContent"]["data"]
        assert later["draft_id"] != first["draft_id"]


async def test_2_after_midnight_a_changed_draft_is_not_copied(office, monkeypatch):  # noqa: F811
    async with office() as (client, db):
        at(monkeypatch, "2026-12-30T23:59:59")
        await save(client, ORDER)
        db.sql("UPDATE customer_order_drafts SET version=2")
        at(monkeypatch, "2026-12-31T00:00:01")
        assert (await save(client, ORDER))["structuredContent"]["error"] == "already_changed"
        assert db.sql("SELECT count(*) FROM customer_order_drafts") == "1"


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
    "url", ["https://Mcp.example.invalid", "https://mcp.example.invalid:443", "HTTPS://mcp.invalid"]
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


async def test_refusals_and_success_use_the_same_address():
    async with google_app([]) as (client, _):
        client_id = await limited_client(client, "all.read")
        answer, _ = await start_sign_in(client, client_id, ADMIN, redirect_uri=CLAUDE_CALLBACK)
        assert answer["iss"] == [PUBLIC_URL]
