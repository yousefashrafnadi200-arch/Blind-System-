"""Contract dict rules: status, clamping, error payload."""

import time

import pytest

from common.contract import error, is_error, is_ok, is_uncertain, make_result, ok, uncertain


def test_ok_has_all_four_fields_and_recent_timestamp():
    before = time.time()
    result = ok({"intent": "read_text"}, 0.87)
    assert set(result) == {"result", "confidence", "timestamp", "status"}
    assert result["result"] == {"intent": "read_text"}
    assert result["status"] == "ok"
    assert result["confidence"] == pytest.approx(0.87)
    assert before <= result["timestamp"] <= time.time()


def test_confidence_is_clamped_to_unit_range():
    assert make_result("x", 5.0)["confidence"] == 1.0
    assert make_result("x", -3.0)["confidence"] == 0.0
    assert make_result("x", float("nan"))["confidence"] == 0.0


def test_uncertain_is_never_ok():
    result = uncertain({"candidates": ["read_text"]}, 0.31)
    assert result["status"] == "uncertain"
    assert is_uncertain(result) and not is_ok(result) and not is_error(result)


def test_error_carries_message_payload():
    result = error("no microphone")
    assert result["status"] == "error"
    assert result["result"] == {"error": "no microphone"}
    assert result["confidence"] == 0.0


def test_invalid_status_is_rejected():
    with pytest.raises(ValueError):
        make_result("x", 0.5, "maybe")  # type: ignore[arg-type]
