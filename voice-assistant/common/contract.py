"""Shared result contract used by every feature in the blind-AI pipeline.

Every module (wake word, STT, TTS, intents, pipeline) returns the same plain
dictionary so the parts can be composed and swapped independently:

    {
        "result": <payload>,
        "confidence": 0.0 .. 1.0,
        "timestamp": <unix seconds>,
        "status": "ok" | "uncertain" | "error",
    }

Rules:
    * ``confidence`` is always clamped to [0, 1].
    * ``status == "uncertain"`` means "do not present this as a fact": the
      assistant must ask the user to repeat instead of guessing.
    * ``status == "error"`` carries ``{"error": "<message>"}`` as the payload.
"""

from __future__ import annotations

import time
from typing import Any, Literal, TypedDict

Status = Literal["ok", "uncertain", "error"]
STATUSES: tuple[Status, ...] = ("ok", "uncertain", "error")


class FeatureResult(TypedDict):
    """The dictionary returned by every feature."""

    result: Any
    confidence: float
    timestamp: float
    status: Status


def now() -> float:
    """Current wall-clock time in unix seconds (one source of timestamps)."""
    return time.time()


def clamp_confidence(value: float) -> float:
    """Force a confidence value into the documented [0, 1] range."""
    try:
        confidence = float(value)
    except (TypeError, ValueError):
        return 0.0
    if confidence != confidence:  # NaN
        return 0.0
    return max(0.0, min(1.0, confidence))


def make_result(
    result: Any,
    confidence: float = 1.0,
    status: Status = "ok",
    timestamp: float | None = None,
) -> FeatureResult:
    """Build a contract dict, validating the status and clamping confidence."""
    if status not in STATUSES:
        raise ValueError(f"invalid status {status!r}, expected one of {STATUSES}")
    return {
        "result": result,
        "confidence": clamp_confidence(confidence),
        "timestamp": now() if timestamp is None else float(timestamp),
        "status": status,
    }


def ok(result: Any, confidence: float = 1.0) -> FeatureResult:
    """Successful result."""
    return make_result(result, confidence, "ok")


def uncertain(result: Any, confidence: float = 0.0) -> FeatureResult:
    """Low-confidence result: the assistant must say it is not sure."""
    return make_result(result, confidence, "uncertain")


def error(message: str, confidence: float = 0.0) -> FeatureResult:
    """Failure result carrying a human-readable message."""
    return make_result({"error": str(message)}, confidence, "error")


def is_ok(result: FeatureResult) -> bool:
    return result["status"] == "ok"


def is_uncertain(result: FeatureResult) -> bool:
    return result["status"] == "uncertain"


def is_error(result: FeatureResult) -> bool:
    return result["status"] == "error"


def payload(result: FeatureResult) -> Any:
    """Shortcut for ``result["result"]``."""
    return result["result"]
