"""Employee-facing copy must leave the refusal codes and status intact."""
from unittest.mock import Mock

import pytest
from fastapi import HTTPException

import main
import order_tickets


def test_closed_order_points_to_owner_without_exposing_an_api_route():
    with pytest.raises(HTTPException) as raised:
        main._require_open_state("closed", "SO-DEMO", 410, "edit")
    assert raised.value.status_code == 409
    detail = raised.value.detail
    assert detail["error_code"] == "ORDER_NOT_OPEN"
    assert detail["suggested_action"] == "reopen"
    assert detail["order_id"] == 410
    assert "owner" in detail["message"] and "dueño" in detail["message_es"]
    for key in ("message", "message_es"):
        assert "SO-DEMO" in detail[key] and "/sales/" not in detail[key]


def test_duplicate_order_must_be_different():
    with pytest.raises(HTTPException) as raised:
        main._validate_state_reason("duplicate", None, 72, None, 72)
    assert raised.value.status_code == 400
    detail = raised.value.detail
    assert detail["error_code"] == "RELATED_SO_INVALID"
    assert "Choose a different order" in detail["message"]
    assert "Elige otro pedido" in detail["message_es"]


def test_order_lookup_suggests_checking_the_number():
    cursor = Mock()
    cursor.fetchone.return_value = None
    with pytest.raises(HTTPException) as raised:
        order_tickets.load_order(cursor, 81)
    assert raised.value.status_code == 404
    detail = raised.value.detail
    assert detail["error_code"] == "ORDER_NOT_FOUND"
    assert "#81" in detail["message"] and "Refresh" in detail["message"]
    assert "#81" in detail["message_es"] and "Actualiza" in detail["message_es"]
