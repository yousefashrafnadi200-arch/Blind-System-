"""Voice activity detection with Silero VAD v5 on ONNX Runtime.

Why not energy thresholding: this room's noise floor sends 200-300 ms bursts
that sit above any fixed RMS threshold, so "800 ms below threshold" almost
never happens and recordings run to the hard cap. Silero decides from the audio
content instead, which is what the endpointing in :mod:`voice.audio` needs.

The model is tiny (~2.2 MB), CPU-only and runs on the Raspberry Pi 5 through
the same ``onnxruntime`` wheel. Silero v5 is stateful and expects, per call, a
rolling 64-sample context followed by 512 new samples at 16 kHz; feeding
512 samples without the context silently returns ~0.03 for all audio.
"""

from __future__ import annotations

from pathlib import Path
from typing import Protocol

import numpy as np

from .config import CONFIG, AudioConfig


class VADError(RuntimeError):
    """Silero model missing, unreadable, or an unexpected ONNX signature."""


class VoiceActivityDetector(Protocol):
    """Minimal interface the endpointer relies on (easy to fake in tests)."""

    def reset(self) -> None:
        """Clear all streaming state before a new utterance."""

    def probability(self, frame: np.ndarray) -> float | None:
        """Speech probability for the newest audio, or None if not enough yet."""


class SileroVAD:
    """Streaming Silero VAD; feed it arbitrary frame sizes, get a probability.

    Callers use the last non-``None`` probability. A 512-sample window is
    32 ms at 16 kHz, so a 30 ms source frame yields a new score roughly every
    other call.
    """

    window_samples = 512
    context_samples = 64

    def __init__(
        self,
        model_path: str | Path | None = None,
        sample_rate: int = 16_000,
        threshold: float = 0.5,
        threads: int = 1,
    ) -> None:
        if sample_rate != 16_000:
            raise VADError(f"Silero VAD here supports 16 kHz only, got {sample_rate}")
        cfg = CONFIG.audio
        self.model_path = Path(model_path or cfg.vad_model)
        self.sample_rate = int(sample_rate)
        self.threshold = float(threshold)
        self.threads = max(1, int(threads))
        self._session = None
        self._buffer = np.zeros(0, dtype=np.float32)
        self.reset()

    # -- lifecycle --------------------------------------------------------- #
    def reset(self) -> None:
        """Zero the recurrent state, context and sample buffer."""
        self._state = np.zeros((2, 1, 128), dtype=np.float32)
        self._context = np.zeros((1, self.context_samples), dtype=np.float32)
        self._buffer = np.zeros(0, dtype=np.float32)
        self._sample_rate_tensor = np.array(self.sample_rate, dtype=np.int64)

    def close(self) -> None:
        """Drop the ONNX session (frees its memory)."""
        self._session = None

    def load(self) -> "SileroVAD":
        """Load the model now; raises :class:`VADError` instead of mid-stream."""
        self._ensure_session()
        return self

    # -- inference --------------------------------------------------------- #
    def probability(self, frame: np.ndarray) -> float | None:
        """Append ``frame`` and return the newest speech probability, if any."""
        if frame is None or frame.size == 0:
            return None
        session = self._ensure_session()
        self._buffer = np.concatenate(
            [self._buffer, np.asarray(frame, dtype=np.float32).reshape(-1)]
        )

        latest: float | None = None
        while self._buffer.size >= self.window_samples:
            window = self._buffer[: self.window_samples]
            self._buffer = self._buffer[self.window_samples :]
            # v5 signature: [64 context samples | 512 new samples]
            window = window[None, :]
            inputs = np.concatenate([self._context, window], axis=1)
            output, self._state = session.run(
                None,
                {
                    "input": inputs,
                    "state": self._state,
                    "sr": self._sample_rate_tensor,
                },
            )
            self._context = inputs[:, -self.context_samples :]
            latest = float(np.asarray(output).reshape(-1)[0])
        return latest

    def is_speech(self, frame: np.ndarray) -> bool | None:
        """``probability`` compared to the threshold, keeping None as unknown."""
        probability = self.probability(frame)
        if probability is None:
            return None
        return probability >= self.threshold

    def _ensure_session(self):
        if self._session is not None:
            return self._session
        if not self.model_path.exists():
            raise VADError(
                f"Silero VAD model not found: {self.model_path}. Download silero_vad.onnx "
                "from github.com/snakers4/silero-vad into voice/models/vad/."
            )
        try:
            import onnxruntime as ort
        except (ImportError, OSError) as exc:
            raise VADError(f"onnxruntime is required for Silero VAD: {exc}") from exc

        options = ort.SessionOptions()
        options.intra_op_num_threads = self.threads
        options.inter_op_num_threads = 1
        options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        options.log_severity_level = 3
        try:
            session = ort.InferenceSession(
                str(self.model_path),
                sess_options=options,
                providers=["CPUExecutionProvider"],
            )
        except Exception as exc:  # noqa: BLE001 - corrupt/mismatched model file
            raise VADError(f"cannot load Silero VAD {self.model_path.name}: {exc}") from exc

        names = {node.name for node in session.get_inputs()}
        if not {"input", "state", "sr"} <= names:
            raise VADError(
                f"unexpected Silero model signature (inputs: {sorted(names)}); "
                "expected the v5 model with input/state/sr"
            )
        self._session = session
        return session


def create_vad(cfg: AudioConfig | None = None, load: bool = False) -> SileroVAD:
    """Build the configured Silero VAD (model loads on first use unless ``load``)."""
    config = cfg or CONFIG.audio
    detector = SileroVAD(
        model_path=config.vad_model,
        sample_rate=config.sample_rate,
        threshold=config.vad_threshold,
        threads=config.vad_threads,
    )
    return detector.load() if load else detector
