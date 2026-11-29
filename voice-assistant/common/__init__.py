"""Shared code for the blind-AI system (currently only the result contract)."""

from .contract import (
    FeatureResult,
    Status,
    error,
    is_error,
    is_ok,
    is_uncertain,
    make_result,
    now,
    ok,
    payload,
    uncertain,
)

__all__ = [
    "FeatureResult",
    "Status",
    "error",
    "is_error",
    "is_ok",
    "is_uncertain",
    "make_result",
    "now",
    "ok",
    "payload",
    "uncertain",
]
