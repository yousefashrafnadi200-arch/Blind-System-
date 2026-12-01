"""Week-4 orchestrator: priority queue, model manager and timeout fallback."""

from __future__ import annotations

import time

import pytest

from common.contract import STATUSES, ok
from voice.orchestration import (
    Command,
    CommandQueue,
    ModelManager,
    Orchestrator,
    call_with_timeout,
)
from voice.pipeline import BlindAidPipeline

# --------------------------------------------------------------------------- #
# Priority queue
# --------------------------------------------------------------------------- #
def test_priority_queue_serves_urgent_commands_first():
    queue = CommandQueue()
    queue.push(Command("read the page", priority=0))
    queue.push(Command("SOS", priority=10))
    queue.push(Command("who is this", priority=5))

    assert queue.peek().text == "SOS"
    assert [queue.pop().text for _ in range(3)] == ["SOS", "who is this", "read the page"]
    assert queue.pop() is None


def test_priority_queue_keeps_fifo_order_inside_one_priority():
    queue = CommandQueue()
    for text in ("first", "second", "third"):
        queue.push(Command(text))
    assert [queue.pop().text for _ in range(3)] == ["first", "second", "third"]


def test_priority_queue_can_be_cleared():
    queue = CommandQueue()
    queue.push(Command("cancel"))
    queue.clear()
    assert len(queue) == 0


# --------------------------------------------------------------------------- #
# Model manager
# --------------------------------------------------------------------------- #
class FakeModel:
    def __init__(self) -> None:
        self.closed = False
        self.loads = 0

    def close(self) -> None:
        self.closed = True

    def load(self):
        self.loads += 1
        return self


def test_model_manager_loads_once_and_unloads():
    manager = ModelManager()
    model = FakeModel()
    calls = []

    def factory():
        calls.append(1)
        return model

    manager.register("stt", factory)

    assert manager.get("stt") is model
    assert manager.get("stt") is model
    assert len(calls) == 1
    assert manager.is_loaded("stt")
    assert manager.loaded == ("stt",)

    manager.unload("stt")
    assert model.closed is True
    assert not manager.is_loaded("stt")


def test_model_manager_keeps_the_factory_after_unload():
    manager = ModelManager()
    created = []

    def factory():
        item = FakeModel()
        created.append(item)
        return item

    manager.register("face", factory)
    manager.get("face")
    manager.unload("face")
    manager.get("face")
    assert len(created) == 2


def test_model_manager_reports_errors_without_caching_a_broken_model():
    manager = ModelManager()
    manager.register("wake", lambda: FakeModel())
    manager.report("wake", "model download failed")
    assert manager.errors["wake"] == "model download failed"
    assert not manager.is_loaded("wake")

    manager.unload_all()
    assert manager.loaded == ()


def test_unregistered_model_is_a_clear_key_error():
    with pytest.raises(KeyError, match="not registered"):
        ModelManager().get("nope")


# --------------------------------------------------------------------------- #
# Timeout gate
# --------------------------------------------------------------------------- #
def test_call_with_timeout_returns_a_contract_result():
    result = call_with_timeout(lambda: ok({"feature": "face"}), 1.0)
    assert result["status"] == "ok"
    assert result["result"]["feature"] == "face"


def test_call_with_timeout_turns_a_slow_feature_into_not_sure():
    def slow():
        time.sleep(0.3)
        return ok({"feature": "face", "name": "Moaz"})

    started = time.perf_counter()
    result = call_with_timeout(slow, 0.05)
    elapsed = time.perf_counter() - started

    assert result["status"] == "uncertain"
    assert result["confidence"] == 0.0
    assert "timed out" in result["result"]["error"]
    assert elapsed < 0.25


def test_call_with_timeout_catches_feature_exceptions():
    def broken():
        raise RuntimeError("camera offline")

    result = call_with_timeout(broken, 1.0)
    assert result["status"] == "error"
    assert "camera offline" in result["result"]["error"]


def test_call_with_timeout_rejects_a_nonpositive_timeout():
    result = call_with_timeout(lambda: ok({}), 0.0)
    assert result["status"] == "error"


def test_orchestrator_run_uses_the_configured_timeout():
    orchestrator = Orchestrator(timeout_s=0.05)
    result = orchestrator.run(lambda: time.sleep(0.3) or ok({}))
    assert result["status"] == "uncertain"
    orchestrator.close()
    assert len(orchestrator.queue) == 0


# --------------------------------------------------------------------------- #
# Pipeline integration (fakes injected in tests/test_pipeline.py)
# --------------------------------------------------------------------------- #
def test_pipeline_submit_runs_the_highest_priority_command_first():
    calls = []

    class FakeIntents:
        def match(self, text):
            calls.append(text)
            return ok({"intent": "read_text", "feature": "ocr", "reply": {"en": "Okay"}})

    pipeline = BlindAidPipeline(
        intents=FakeIntents(),
        tts=type("T", (), {"speak": lambda *a, **k: None, "close": lambda: None})(),
    )
    pipeline.submit("read the page", priority=0)
    pipeline.submit("SOS", priority=10)

    result = pipeline.run_next()

    assert result["status"] in STATUSES
    assert calls == ["SOS"]
    assert len(pipeline._queue) == 1
    pipeline.close()


def test_pipeline_with_orchestrator_preloads_through_the_manager():
    loaded = []

    class FakeSTT:
        def load(self):
            loaded.append("stt")
            return self

        def close(self):
            pass

    class FakeWake:
        def load(self):
            loaded.append("wake")
            return self

        def close(self):
            pass

    orchestrator = Orchestrator(timeout_s=0.5)
    pipeline = BlindAidPipeline(wake=FakeWake(), stt=FakeSTT(), orchestrator=orchestrator)
    pipeline.preload()

    assert set(loaded) == {"wake", "stt"}
    assert orchestrator.models.loaded == ("stt", "wake")
    pipeline.close()
