"""Employee messages still refuse the same actions and give a remedy in both languages."""
import pytest
from fastapi import HTTPException

import attachments
import lot_confirmation
import main
import write_tickets


@pytest.mark.parametrize("operation,status,code,en,es", [
    (lambda: attachments.validate_file(b"", "image/png", "bol"),
     413, "ATTACHMENT_SIZE_LIMIT", "Choose a file", "Elige un archivo"),
    (lambda: attachments.validate_file(b"%PDF-1.7", "application/pdf", "lot_tag"),
     422, "ATTACHMENT_TYPE_INVALID", "Attach a JPEG", "Adjunta una imagen"),
    (lambda: write_tickets.IdInput(attachment_id=8, attachment_ref="test-file"),
     422, "AMBIGUOUS_ATTACHMENT", "Choose the file once", "Elige el archivo una sola vez"),
    (lambda: write_tickets.IdInput(product_name="Example rye"),
     422, "IDS_REQUIRED", "Choose the matching", "Elige el artículo"),
    (lambda: write_tickets.AdjustPrepareRequest(reason="sample", reason_code="sample"),
     422, "AMBIGUOUS_REASON", "Choose one reason", "Elige uno de la lista"),
    (lambda: main._approve_extracted_receipts_core(None, type("Empty", (), {"lines": []})(), None),
     422, "NO_LINES", "add a product line", "agrega una línea"),
])
def test_refusal_keeps_status_code_and_explains_next_action(operation, status, code, en, es):
    with pytest.raises(HTTPException) as error:
        operation()
    assert error.value.status_code == status
    detail = error.value.detail
    assert detail["error_code"] == code
    assert en in detail["message"] and es in detail["message_es"]
    assert write_tickets.blocker(error.value)["message_es"] == detail["message_es"]


def test_wrong_label_keeps_product_and_lot_in_both_languages():
    lot = {"lot_code": "XR-501", "product_name": "Example rye"}
    with pytest.raises(HTTPException) as error:
        lot_confirmation.verify(None, None, lot, {"method": "scan", "value": "XR-502"})
    assert error.value.status_code == 422
    assert error.value.detail["error_code"] == "LOT_CONFIRMATION_MISMATCH"
    for field, instruction in [("message", "scan"), ("message_es", "escanear")]:
        text = error.value.detail[field]
        assert "XR-501" in text and "Example rye" in text and instruction in text
