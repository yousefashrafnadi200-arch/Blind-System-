"""Orchestrator building blocks for Moaz's Week-4 plan.

* :class:`CommandQueue` — priority queue; obstacle/SOS warnings outrank commands.
* :class:`ModelManager` — lazy load / unload of heavy models on demand.
* :func:`call_with_timeout` — any feature that stalls becomes "not sure".

The modules stay swappable: the pipeline accepts an orchestrator object and
keeps working without one (the existing direct path).
"""

from __future__ import annotations

import heapq
import threading
import time
from concurrent.futures import ThreadPoolExecutor, TimeoutError as FutureTimeout
from dataclasses import dataclass, field
from typing import Any, Callable

from common.contract import FeatureResult, error, uncertain

NOT_SURE = {"ar": "مش متأكد، ممكن تعيد؟", "en": "I'm not sure, could you repeat?"}


@dataclass(frozen=True)
class Command:
    """One queued command with a priority (higher number = more urgent)."""

    text: str
    priority: int = 0
    language: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def __lt__(self, other: "Command") -> bool:
        """Only used by heapq; priority is handled by the (negative, seq) key."""
        return self.text < other.text


class CommandQueue:
    """Thread-safe max-priority queue with stable FIFO order inside a priority."""

    def __init__(self) -> None:
        self._heap: list[tuple[int, int, Command]] = []
        self._sequence = 0
        self._lock = threading.Lock()

    def push(self, command: Command) -> None:
        with self._lock:
            heapq.heappush(
                self._heap, (-int(command.priority), self._sequence, command)
            )
            self._sequence += 1

    def pop(self) -> Command | None:
        with self._lock:
            if not self._heap:
                return None
            return heapq.heappop(self._heap)[2]

    def peek(self) -> Command | None:
        with self._lock:
            return self._heap[0][2] if self._heap else None

    def clear(self) -> None:
        with self._lock:
            self._heap.clear()

    def __len__(self) -> int:
        with self._lock:
            return len(self._heap)


class ModelManager:
    """Load heavy models only when asked; unload them to free RAM.

    A factory is registered by name and called at most once until ``unload``.
    Failed loads are not cached, so a transient error can be retried.
    """

    def __init__(self) -> None:
        self._factories: dict[str, Callable[[], Any]] = {}
        self._models: dict[str, Any] = {}
        self._errors: dict[str, str] = {}
        self._lock = threading.RLock()

    def register(self, name: str, factory: Callable[[], Any]) -> None:
        """Register (or replace) a lazy factory for ``name``."""
        with self._lock:
            self._models.pop(name, None)
            self._errors.pop(name, None)
            self._factories[name] = factory

    def get(self, name: str) -> Any:
        """Return the loaded model, creating it on first use."""
        with self._lock:
            if name in self._models:
                return self._models[name]
            factory = self._factories.get(name)
            if factory is None:
                raise KeyError(f"model {name!r} is not registered")
            model = factory()
            self._models[name] = model
            self._errors.pop(name, None)
            return model

    def is_loaded(self, name: str) -> bool:
        with self._lock:
            return name in self._models

    def unload(self, name: str) -> None:
        """Release one model; its factory stays registered for the next call."""
        with self._lock:
            model = self._models.pop(name, None)
        if model is not None:
            close = getattr(model, "close", None)
            if callable(close):
                try:
                    close()
                except Exception:  # noqa: BLE001 - cleanup must not fail
                    pass

    def unload_all(self) -> None:
        for name in list(self._models):
            self.unload(name)

    def report(self, name: str, message: str) -> None:
        """Remember the last error for ``name`` without caching a broken model."""
        with self._lock:
            self._errors[name] = message

    @property
    def errors(self) -> dict[str, str]:
        with self._lock:
            return dict(self._errors)

    @property
    def loaded(self) -> tuple[str, ...]:
        with self._lock:
            return tuple(sorted(self._models))


def call_with_timeout(
    function: Callable[..., FeatureResult | dict[str, Any]],
    timeout_s: float,
    *args: Any,
    **kwargs: Any,
) -> FeatureResult:
    """Run a feature call in a worker; a timeout becomes "not sure".

    Windows has no ``signal.alarm``, so a short-lived thread pool is used. The
    worker cannot be forcibly killed, but the pipeline never waits for it and
    never presents its result.
    """
    if timeout_s <= 0:
        return error("feature timeout must be positive")
    executor = ThreadPoolExecutor(max_workers=1)
    future = executor.submit(function, *args, **kwargs)
    try:
        result = future.result(timeout=timeout_s)
    except FutureTimeout:
        return uncertain({"error": f"feature timed out after {timeout_s}s", "reply": NOT_SURE}, 0.0)
    except Exception as exc:  # noqa: BLE001 - feature boundary
        return error(f"feature failed: {exc}")
    finally:
        executor.shutdown(wait=False, cancel_futures=True)

    if isinstance(result, dict) and {"result", "confidence", "timestamp", "status"} <= set(result):
        return result  # type: ignore[return-value]
    return result if isinstance(result, dict) else error("feature returned an invalid result")


class Orchestrator:
    """Combine the queue, the model manager and the safety timeout gate."""

    def __init__(self, timeout_s: float = 5.0) -> None:
        self.queue = CommandQueue()
        self.models = ModelManager()
        self.timeout_s = float(timeout_s)

    def run(self, function: Callable[..., FeatureResult | dict[str, Any]], *args: Any, **kwargs: Any) -> FeatureResult:
        """Call a feature with the configured timeout."""
        return call_with_timeout(function, self.timeout_s, *args, **kwargs)

    def close(self) -> None:
        self.queue.clear()
        self.models.unload_all()
