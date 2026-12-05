"""Wake word detection ("يا مساعد") with openWakeWord, Porcupine as fallback.

openWakeWord is the primary backend: it is ONNX, CPU-only, ~1.3 MB for the
keyword model plus ~2.4 MB for the shared mel/embedding front-end, and it runs
on the Raspberry Pi through the same ``onnxruntime`` wheel as Silero.

There is no pretrained Arabic "يا مساعد" model yet, so the default model is the
English **hey jarvis** stand-in.  The interface is model-agnostic: point
``WakeWordConfig.model_path`` at a custom ``.onnx`` (openWakeWord training
pipeline) or use the Porcupine backend with a ``.ppn`` keyword file.

Measured on this laptop: see ``benchmarks/wake.json`` and the README.  The
benchmark positives are TTS clips (synthetic), so the FRR is optimistic; the
real FRR needs recordings from the target speaker.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
from collections import deque
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Iterable

import numpy as np

from common.contract import FeatureResult, error, ok

from .audio import MicSource, record_seconds, save_wav
from .config import BENCHMARK_DIR, CONFIG, WakeWordConfig
from .stt import load_audio

SAMPLE_RATE = 16_000
FRAME_SAMPLES = 1280  # 80 ms, what openWakeWord consumes per prediction


class WakeWordError(RuntimeError):
    """The model, its front-end files, or the backend is unavailable."""


# --------------------------------------------------------------------------- #
# openWakeWord
# --------------------------------------------------------------------------- #
class WakeWordDetector:
    """Streaming openWakeWord detector: continuous feed, adaptive pre-gate.

    Audio contract (what openWakeWord expects): 16 kHz mono, int16 PCM,
    1280-sample (80 ms) chunks. ``detect`` accepts frames of any length (the
    mic loop sends 480 samples) and buffers them into 80 ms hops.

    Decision rule, evaluated once per 80 ms hop:
      1. EVERY hop is fed to the model. Nothing is skipped, so the model's
         mel/embedding history is always contiguous real audio.
      2. A hop "fires" when the score is >= threshold for ``sustain``
         consecutive hops (real 80 ms hops, not mic callbacks).
      3. Pre-gate: some hop in the last ~1 s must have been louder than
         max(abs floor, noise_floor * gate_ratio). The noise floor is tracked
         adaptively (fast down, slow up, frozen while speech-like), so it
         follows the room and the mic gain instead of a fixed number.
         The gate only vetoes a trigger. It never starves the model.
      4. Optional STT verifier runs in a worker thread so the audio loop keeps
         reading the mic. A rejected trigger only holds off ``reject_holdoff_s``,
         not the full cooldown, so a real phrase right after is not lost.
      5. ``cooldown_s`` applies only after a confirmed wake.
    """

    GATE_WINDOW_HOPS = 12  # ~1 s of hop-level RMS kept for the pre-gate

    def __init__(
        self,
        cfg: WakeWordConfig | None = None,
        model_path: str | Path | None = None,
        threshold: float | None = None,
        verifier: Callable[[np.ndarray], bool] | None = None,
    ) -> None:
        self.cfg = cfg or CONFIG.wake
        self.model_path = Path(model_path) if model_path else self.cfg.model_path
        if self.model_path is None:
            raise WakeWordError("no wake-word model_path configured")
        self.model_key = self.model_path.stem
        self.threshold = float(self.cfg.threshold if threshold is None else threshold)
        self.sustain = max(1, int(getattr(self.cfg, "wake_sustain_frames", 2)))
        # Absolute floor only protects against digital silence / dead mics.
        # Old config value 0.015 is far too high for a laptop mic, so cap it.
        self.min_rms = min(float(getattr(self.cfg, "wake_min_rms", 0.003)), 0.003)
        self.gate_ratio = float(getattr(self.cfg, "wake_gate_ratio", 2.0))  # ~6 dB over noise
        self.reject_holdoff_s = float(getattr(self.cfg, "wake_reject_holdoff_s", 0.3))
        self._model: Any = None
        self._buffer = np.zeros(0, dtype=np.float32)
        self._last_detection = -1e9
        self._holdoff_until = -1e9
        self._last_score = 0.0
        self._last_rms = 0.0
        self._noise_floor: float | None = None
        self._recent: deque[float] = deque(maxlen=self.sustain)
        self._hop_rms: deque[float] = deque(maxlen=self.GATE_WINDOW_HOPS)
        self.verifier = verifier
        self._raw: deque[np.ndarray] = deque()
        self._raw_samples = 0
        self._raw_limit = SAMPLE_RATE * 2
        self._executor: Any = None
        self._pending: Any = None

    # -- lifecycle --------------------------------------------------------- #
    def load(self) -> "WakeWordDetector":
        """Load the ONNX models now (also done lazily on the first score)."""
        if self._model is not None:
            return self
        if not self.model_path.exists():
            raise WakeWordError(
                f"wake-word model not found: {self.model_path}. "
                "Download it with openwakeword.utils.download_models(...) or "
                "train a custom 'Hey Vision' model."
            )
        for label, path in (
            ("melspectrogram", self.cfg.melspec_model),
            ("embedding", self.cfg.embedding_model),
        ):
            if not Path(path).exists():
                raise WakeWordError(f"openWakeWord {label} model not found: {path}")
        try:
            from openwakeword.model import Model
        except ImportError as exc:  # pragma: no cover - depends on the venv
            raise WakeWordError(
                "openwakeword is not installed; run 'pip install -r requirements.txt'"
            ) from exc
        try:
            self._model = Model(
                wakeword_models=[str(self.model_path)],
                inference_framework="onnx",
                melspec_model_path=str(self.cfg.melspec_model),
                embedding_model_path=str(self.cfg.embedding_model),
            )
        except Exception as exc:  # noqa: BLE001 - ONNX/model errors
            raise WakeWordError(f"cannot load wake-word model {self.model_path.name}: {exc}") from exc
        return self

    def reset(self) -> None:
        """Clear audio buffers and the model state. The noise floor is kept."""
        self._buffer = np.zeros(0, dtype=np.float32)
        self._last_detection = -1e9
        self._holdoff_until = -1e9
        self._last_score = 0.0
        self._recent.clear()
        self._hop_rms.clear()
        self._raw.clear()
        self._raw_samples = 0
        self._pending = None
        if self._model is not None:
            try:
                self._model.reset()
            except Exception:  # noqa: BLE001 - a fake model in tests
                pass

    def close(self) -> None:
        """Drop the model (the next score reloads it)."""
        self._model = None
        if self._executor is not None:
            self._executor.shutdown(wait=False)
            self._executor = None
        self.reset()

    def __enter__(self) -> "WakeWordDetector":
        return self.load()

    def __exit__(self, *exc_info: Any) -> bool:
        self.close()
        return False

    # -- inference --------------------------------------------------------- #
    @staticmethod
    def _to_pcm(frame: np.ndarray) -> np.ndarray:
        """Convert float32 [-1, 1] or int16 audio to int16 PCM (what openWakeWord wants)."""
        raw = np.asarray(frame)
        if raw.dtype == np.int16:
            return raw.reshape(-1)
        samples = np.nan_to_num(raw.astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
        return (np.clip(samples, -1.0, 1.0) * 32767.0).astype(np.int16).reshape(-1)

    def _feed(self, frame: np.ndarray) -> list[tuple[float, float]]:
        """Buffer audio, run the model on every full 80 ms hop.

        Returns one ``(score, rms)`` pair per hop processed. Never skips audio.
        """
        model = self.load()._model
        raw = np.asarray(frame)
        if raw.dtype == np.int16:
            samples = raw.astype(np.float32) / 32768.0
        else:
            samples = raw.astype(np.float32)
        samples = samples.reshape(-1)
        self._buffer = np.concatenate([self._buffer, samples])
        self._raw.append(samples)
        self._raw_samples += samples.size
        while self._raw_samples > self._raw_limit and len(self._raw) > 1:
            self._raw_samples -= self._raw.popleft().size
        hops: list[tuple[float, float]] = []
        while self._buffer.size >= FRAME_SAMPLES:
            window = self._buffer[:FRAME_SAMPLES]
            self._buffer = self._buffer[FRAME_SAMPLES:]
            prediction = model.predict(self._to_pcm(window))
            score = float(prediction.get(self.model_key, 0.0))
            rms = float(np.sqrt(np.mean(np.square(window.astype(np.float64)))))
            self._last_score, self._last_rms = score, rms
            hops.append((score, rms))
        return hops

    def score(self, frame: np.ndarray) -> float:
        """Append audio and return the newest raw model score in [0, 1]."""
        self._feed(frame)
        return self._last_score

    def _update_floor(self, rms: float) -> None:
        """Adaptive noise floor: fast down, slow up, frozen on speech-like hops."""
        floor = self._noise_floor
        if floor is None:
            self._noise_floor = max(rms, 1e-5)
            return
        if rms < floor:
            floor = 0.8 * floor + 0.2 * rms  # drop quickly to the quiet level
        elif rms < floor * self.gate_ratio:
            floor = 0.995 * floor + 0.005 * rms  # follow slow noise changes
        else:
            floor *= 1.0005  # speech-like: only a tiny creep so we can recover
        self._noise_floor = max(floor, 1e-5)

    @property
    def noise_floor(self) -> float:
        return float(self._noise_floor or 0.0)

    @property
    def gate_level(self) -> float:
        return max(self.min_rms, self.noise_floor * self.gate_ratio)

    def _recent_audio(self) -> np.ndarray:
        """The last ~2 s of microphone audio for the optional STT verifier."""
        if not self._raw:
            return np.zeros(0, dtype=np.float32)
        return np.concatenate(list(self._raw))[-self._raw_limit :]

    def _poll_verifier(self, now: float) -> bool | None:
        """True/False once the background verification finishes, else None."""
        if self._pending is None:
            return None
        if not self._pending.done():
            return None
        future, self._pending = self._pending, None
        try:
            confirmed = bool(future.result())
        except Exception:  # noqa: BLE001 - never crash the audio loop
            confirmed = False
        if confirmed:
            self._last_detection = now
        else:
            self._holdoff_until = now + self.reject_holdoff_s
            self._recent.clear()
        return confirmed

    def detect(self, frame: np.ndarray, now: float | None = None) -> bool:
        """True when a wake word is confirmed. Call with every mic frame."""
        now = time.monotonic() if now is None else now
        verdict = self._poll_verifier(now)
        if verdict:
            return True
        for score, rms in self._feed(frame):
            self._update_floor(rms)
            self._hop_rms.append(rms)
            self._recent.append(score)
            if len(self._recent) < self.sustain or self._pending is not None:
                continue
            if not all(value >= self.threshold for value in self._recent):
                continue
            if now - self._last_detection < self.cfg.cooldown_s or now < self._holdoff_until:
                continue
            if max(self._hop_rms) < self.gate_level:
                continue  # score fired but nothing in the last second beat the noise floor
            if self.verifier is None:
                self._last_detection = now
                return True
            if self._executor is None:
                from concurrent.futures import ThreadPoolExecutor

                self._executor = ThreadPoolExecutor(max_workers=1)
            self._pending = self._executor.submit(self.verifier, self._recent_audio().copy())
            self._recent.clear()
        return False

    def process_file(self, path: str | Path, threshold: float | None = None) -> FeatureResult:
        """Score one WAV/FLAC file and return the shared contract."""
        limit = float(self.threshold if threshold is None else threshold)
        started = time.perf_counter()
        try:
            audio = load_audio(path, SAMPLE_RATE)
        except Exception as exc:  # noqa: BLE001 - STTError or file error
            return error(f"cannot read {path}: {exc}")
        if audio.size == 0:
            return error(f"audio file is empty: {path}")

        self.reset()
        scores: list[float] = []
        detected_at: float | None = None
        for start in range(0, audio.size, FRAME_SAMPLES):
            frame = audio[start : start + FRAME_SAMPLES]
            if frame.size < FRAME_SAMPLES:
                frame = np.pad(frame, (0, FRAME_SAMPLES - frame.size))
            score = self.score(frame)
            scores.append(score)
            if detected_at is None and score >= limit:
                detected_at = (start + frame.size) / float(SAMPLE_RATE)

        sustained_at: float | None = None
        for index in range(self.sustain - 1, len(scores)):
            window = scores[index - self.sustain + 1 : index + 1]
            if all(value >= limit for value in window):
                sustained_at = (index + 1) * FRAME_SAMPLES / float(SAMPLE_RATE)
                break

        elapsed = time.perf_counter() - started
        audio_s = audio.size / float(SAMPLE_RATE)
        payload = {
            "detected": detected_at is not None,
            "sustained_detected": sustained_at is not None,
            "sustained_at_s": round(sustained_at, 3) if sustained_at is not None else None,
            "sustain_frames": self.sustain,
            "score": round(max(scores) if scores else 0.0, 4),
            "threshold": round(limit, 3),
            "model": self.model_key,
            "audio_s": round(audio_s, 3),
            "detected_at_s": round(detected_at, 3) if detected_at is not None else None,
            "latency_s": round(elapsed, 3),
            "rtf": round(elapsed / audio_s, 4) if audio_s > 0 else 0.0,
            "frames": len(scores),
        }
        return ok(payload, payload["score"])


# --------------------------------------------------------------------------- #
# Porcupine fallback
# --------------------------------------------------------------------------- #
class PorcupineDetector:
    """Picovoice Porcupine with a custom ``.ppn`` keyword (needs an access key).

    The key is read from ``cfg.access_key_env`` (default ``PICOVOICE_ACCESS_KEY``)
    so it never lives in the repository.  Use this backend for "Hey Vision":
    generate a ``.ppn`` keyword in the Picovoice console for **Windows** and
    another one for **Raspberry Pi** (they are platform-specific), then set
    ``WakeWordConfig.keyword_paths``.  Built-in keywords (e.g. ``jarvis``) need
    no ``.ppn`` and are useful for testing the plumbing first.

    Porcupine returns a keyword index, not a probability, so ``score`` in the
    payload is 1.0/0.0 and ``threshold`` is a *sensitivity* in [0, 1].
    """

    def __init__(self, cfg: WakeWordConfig | None = None, threshold: float | None = None) -> None:
        self.cfg = cfg or CONFIG.wake
        self.threshold = float(self.cfg.threshold if threshold is None else threshold)
        self.model_key = "porcupine"
        self._porcupine: Any = None
        self._buffer = np.zeros(0, dtype=np.float32)

    def load(self) -> "PorcupineDetector":
        if self._porcupine is not None:
            return self
        try:
            import pvporcupine
        except ImportError as exc:
            raise WakeWordError(
                "Porcupine fallback needs 'pvporcupine' (pip install pvporcupine) "
                "and a .ppn keyword file from the Picovoice console"
            ) from exc
        access_key = os.environ.get(self.cfg.access_key_env)
        if not access_key:
            raise WakeWordError(
                f"set {self.cfg.access_key_env} to a Picovoice access key to use Porcupine"
            )
        kwargs: dict[str, Any] = {"access_key": access_key, "sensitivities": [self.threshold]}
        paths = [str(path) for path in self.cfg.keyword_paths]
        words = list(self.cfg.keywords)
        if paths:
            kwargs["keyword_paths"] = paths
            self.model_key = Path(paths[0]).stem
        elif words:
            kwargs["keywords"] = words
            self.model_key = "-".join(words)
        else:
            raise WakeWordError(
                "no Porcupine keyword configured: set WakeWordConfig.keyword_paths "
                "(.ppn file) or keywords (built-in, e.g. ('jarvis',))"
            )
        try:
            self._porcupine = pvporcupine.create(**kwargs)
        except Exception as exc:  # noqa: BLE001 - Picovoice errors
            raise WakeWordError(f"cannot create Porcupine detector: {exc}") from exc
        return self

    def reset(self) -> None:
        """Clear the 512-sample buffering window."""
        self._buffer = np.zeros(0, dtype=np.float32)

    def close(self) -> None:
        porcupine, self._porcupine = self._porcupine, None
        self.reset()
        if porcupine is not None:
            try:
                porcupine.delete()
            except Exception:  # noqa: BLE001
                pass

    def detect(self, frame: np.ndarray, now: float | None = None) -> bool:
        """Feed any frame length; Porcupine itself consumes 512 samples at a time."""
        detector = self.load()._porcupine
        raw = np.asarray(frame)
        samples = (
            raw.astype(np.float32) / 32768.0
            if raw.dtype == np.int16
            else raw.astype(np.float32)
        )
        self._buffer = np.concatenate([self._buffer, samples.reshape(-1)])
        detected = False
        while self._buffer.size >= detector.frame_length:
            chunk = self._buffer[: detector.frame_length]
            self._buffer = self._buffer[detector.frame_length :]
            if detector.process(WakeWordDetector._to_pcm(chunk)) >= 0:
                detected = True
        return detected

    def process_file(self, path: str | Path, threshold: float | None = None) -> FeatureResult:
        """Same contract as :meth:`WakeWordDetector.process_file`."""
        started = time.perf_counter()
        try:
            audio = load_audio(path, SAMPLE_RATE)
        except Exception as exc:  # noqa: BLE001
            return error(f"cannot read {path}: {exc}")
        detector = self.load()._porcupine
        detected_at = None
        frame_length = detector.frame_length
        for start in range(0, audio.size, frame_length):
            frame = audio[start : start + frame_length]
            if frame.size < frame_length:
                frame = np.pad(frame, (0, frame_length - frame.size))
            if detector.process(WakeWordDetector._to_pcm(frame)) >= 0 and detected_at is None:
                detected_at = (start + frame.size) / float(SAMPLE_RATE)
        elapsed = time.perf_counter() - started
        audio_s = audio.size / float(SAMPLE_RATE)
        payload = {
            "detected": detected_at is not None,
            "score": 1.0 if detected_at is not None else 0.0,
            "threshold": round(self.threshold, 3),
            "model": self.model_key,
            "audio_s": round(audio_s, 3),
            "detected_at_s": round(detected_at, 3) if detected_at is not None else None,
            "latency_s": round(elapsed, 3),
            "rtf": round(elapsed / audio_s, 4) if audio_s > 0 else 0.0,
        }
        return ok(payload, payload["score"])


def create_detector(
    backend: str | None = None,
    cfg: WakeWordConfig | None = None,
    threshold: float | None = None,
    verifier: Callable[[np.ndarray], bool] | None = None,
) -> WakeWordDetector | PorcupineDetector:
    """Build the configured backend (openWakeWord by default)."""
    cfg = cfg or CONFIG.wake
    name = (backend or cfg.backend).strip().lower()
    if name == "openwakeword":
        return WakeWordDetector(cfg, threshold=threshold, verifier=verifier)
    if name == "porcupine":
        return PorcupineDetector(cfg, threshold=threshold)
    raise WakeWordError(f"unknown wake-word backend {backend!r} (use openwakeword | porcupine)")


# --------------------------------------------------------------------------- #
# Benchmark
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class WakeCase:
    """One benchmark clip: the key, the path and whether it contains the word."""

    key: str
    path: Path
    positive: bool
    group: str  # "tts-positive", "recorded-negative", "tts-negative", "noise"


def _noise_clips(directory: Path) -> list[WakeCase]:
    """Create silence / white / room-noise negatives (3 s each)."""
    import soundfile as sf

    directory.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(0)
    specs = {
        "silence": np.zeros(SAMPLE_RATE * 3, dtype=np.float32),
        "white_noise": rng.normal(0, 0.02, SAMPLE_RATE * 3).astype(np.float32),
        "room_noise": rng.normal(0, 0.005, SAMPLE_RATE * 3).astype(np.float32),
    }
    cases = []
    for name, audio in specs.items():
        path = directory / f"{name}.wav"
        sf.write(str(path), audio, SAMPLE_RATE, subtype="PCM_16")
        cases.append(WakeCase(name, path, False, "noise"))
    return cases


def make_positive_clips(directory: Path, phrase: str = "Hey Jarvis") -> list[WakeCase]:
    """Synthesize the wake phrase with every available TTS engine.

    Synthetic positives make the FRR optimistic; they are a smoke test, not a
    substitute for recordings from the target speaker.
    """
    from .tts import create_tts

    directory.mkdir(parents=True, exist_ok=True)
    cases: list[WakeCase] = []
    for backend in ("onecore", "edge", "piper"):
        try:
            engine = create_tts(backend)
        except Exception:  # noqa: BLE001 - backend unavailable
            continue
        try:
            result = engine.synthesize(phrase, language="en")
        except Exception:  # noqa: BLE001 - TTS failure is not fatal here
            continue
        finally:
            engine.close()
        if result["status"] != "ok":
            continue
        payload = result["result"]
        path = Path(payload.get("wav_path") or "")
        if not path.exists():
            continue
        target = directory / f"tts_{backend}_{phrase.replace(' ', '_').lower()}.wav"
        # openWakeWord needs >=16 embedding frames (~1.3 s). Short TTS clips
        # must be padded or they can never trigger a detection.
        target.parent.mkdir(parents=True, exist_ok=True)
        audio = load_audio(path, SAMPLE_RATE)
        if audio.size < int(SAMPLE_RATE * 2.0):
            audio = np.pad(audio, (0, int(SAMPLE_RATE * 2.0) - audio.size))
        import soundfile as sf

        sf.write(str(target), audio, SAMPLE_RATE, subtype="PCM_16")
        cases.append(WakeCase(target.stem, target, True, "tts-positive"))
    return cases


def recorded_positives(directory: Path) -> list[WakeCase]:
    """Real microphone recordings of the wake phrase (the honest positives)."""
    if not directory.exists():
        return []
    return [
        WakeCase(path.stem, path, True, "recorded-positive")
        for path in sorted(directory.glob("*.wav"))
    ]


def sweep(
    detector: WakeWordDetector | PorcupineDetector,
    positives: Iterable[Path],
    negatives: Iterable[Path],
    thresholds: Iterable[float] = (0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9),
) -> list[dict[str, Any]]:
    """Score every clip once, then report FRR/FAR for each threshold.

    ``process_file`` returns the clip's maximum score, so a single pass is
    enough; the threshold only changes the decision, not the score.
    """
    scored: list[tuple[str, bool, float]] = []
    positives = [Path(p) for p in positives]
    negatives = [Path(n) for n in negatives]
    for path, positive in [(p, True) for p in positives] + [(n, False) for n in negatives]:
        result = detector.process_file(path, threshold=0.0)
        payload = result["result"] if isinstance(result["result"], dict) else {}
        score = float(payload.get("score") or 0.0)
        if result["status"] == "error":
            score = 0.0
        scored.append((path.stem, positive, score))

    rows: list[dict[str, Any]] = []
    for threshold in thresholds:
        missed = sum(1 for _, pos, score in scored if pos and score < threshold)
        false_accepts = sum(1 for _, pos, score in scored if not pos and score >= threshold)
        rows.append(
            {
                "threshold": round(float(threshold), 3),
                "frr": round(missed / len(positives), 4) if positives else None,
                "far": round(false_accepts / len(negatives), 4) if negatives else None,
                "missed": missed,
                "false_accepts": false_accepts,
            }
        )
    return rows


def benchmark(
    detector: WakeWordDetector | PorcupineDetector,
    positives: Iterable[Path],
    negatives: Iterable[Path],
    threshold: float | None = None,
) -> dict[str, Any]:
    """Run every clip and report FRR/FAR, scores and per-clip latency."""
    positives = [Path(p) for p in positives]
    negatives = [Path(p) for p in negatives]
    clips: list[dict[str, Any]] = []
    missed = false_accepts = 0
    latencies: list[float] = []

    for path, positive in [(p, True) for p in positives] + [(n, False) for n in negatives]:
        result = detector.process_file(path, threshold=threshold)
        payload = result["result"] if isinstance(result["result"], dict) else {}
        detected = bool(payload.get("detected"))
        if result["status"] == "error":
            detected = False
        if positive and not detected:
            missed += 1
        if not positive and detected:
            false_accepts += 1
        latencies.append(float(payload.get("latency_s", 0.0)))
        clips.append(
            {
                "key": path.stem,
                "positive": positive,
                "status": result["status"],
                "detected": detected,
                "score": payload.get("score"),
                "detected_at_s": payload.get("detected_at_s"),
                "audio_s": payload.get("audio_s"),
                "latency_s": payload.get("latency_s"),
                "rtf": payload.get("rtf"),
            }
        )

    total_audio = sum(float(clip.get("audio_s") or 0.0) for clip in clips)
    total_latency = sum(latencies)
    return {
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "model": getattr(detector, "model_key", "?"),
        "threshold": round(float(detector.threshold if threshold is None else threshold), 3),
        "positives": len(positives),
        "negatives": len(negatives),
        "frr": round(missed / len(positives), 4) if positives else None,
        "far": round(false_accepts / len(negatives), 4) if negatives else None,
        "missed": missed,
        "false_accepts": false_accepts,
        "audio_s": round(total_audio, 2),
        "latency_s": round(total_latency, 2),
        "rtf": round(total_latency / total_audio, 4) if total_audio else 0.0,
        "clips": clips,
    }


def _print_report(report: dict[str, Any]) -> None:
    print(
        f"{report['model']} | threshold {report['threshold']} | "
        f"{report['positives']} positives, {report['negatives']} negatives | "
        f"{report['generated_at']}"
    )
    print(
        f"FRR {report['frr']} ({report['missed']} missed) | "
        f"FAR {report['far']} ({report['false_accepts']} false) | "
        f"RTF {report['rtf']:.2f}"
    )
    for clip in report["clips"]:
        mark = "DETECT" if clip["detected"] else "  -  "
        print(
            f"  {mark} {clip['key']:28s} score={clip['score']} "
            f"at={clip['detected_at_s']}s  {clip['audio_s']}s audio"
        )


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def _list_models() -> int:
    directory = Path(CONFIG.wake.download_root)
    if not directory.exists():
        print(f"no wake-word models in {directory}")
        return 1
    print(f"models in {directory}:")
    for path in sorted(directory.glob("*.onnx")):
        print(f"  {path.name:32s} {path.stat().st_size / 1e6:.2f} MB")
    return 0


def _run_mic(detector: WakeWordDetector | PorcupineDetector, seconds: float | None) -> int:
    cfg = CONFIG.audio
    source = MicSource(cfg)
    started = time.monotonic()
    print("listening (Ctrl+C to stop) ...")
    try:
        for frame in source.frames():
            if detector.detect(frame):
                print(f"WAKE at {time.monotonic() - started:.2f}s")
            if seconds is not None and time.monotonic() - started >= seconds:
                break
    except KeyboardInterrupt:
        print("\nstopped")
    finally:
        source.close()
        detector.close()
    return 0


NEGATIVE_PROMPTS = (
    "What time is it?",
    "Please read this page for me.",
    "Tell me what objects are around me.",
    "The weather is nice today.",
    "I left my keys on the table.",
    "Who is standing in front of me?",
    "Could you call my mother?",
    "The bus arrives at six.",
    "I am your assistant, what do you need?",
    "Thank you, that is all.",
)


def _record_clips(
    detector: WakeWordDetector | PorcupineDetector,
    count: int,
    seconds: float,
    phrase: str | None = None,
    negative: bool = False,
) -> int:
    """Record real wake-phrase (or negative speech) clips with the microphone."""
    phrase = phrase or CONFIG.wake.phrase
    slug = re.sub(r"[^a-z0-9]+", "_", phrase.lower()).strip("_") or "wake"
    directory = Path(CONFIG.wake.negative_dir if negative else CONFIG.wake.recordings_dir)
    directory.mkdir(parents=True, exist_ok=True)
    source = MicSource(CONFIG.audio)
    frames = source.frames()
    mode = "negative speech" if negative else f"phrase {phrase!r}"
    print(f"recording {count} clip(s) of {seconds:.1f}s into {directory} ({mode})")
    try:
        for index in range(1, count + 1):
            prompt = NEGATIVE_PROMPTS[(index - 1) % len(NEGATIVE_PROMPTS)] if negative else phrase
            input(f"  [{index}/{count}] press Enter, then say: {prompt!r} ")
            time.sleep(0.4)
            utterance = record_seconds(source, seconds, frames=frames)
            name = f"negative_{index:02d}.wav" if negative else f"{slug}_{index:02d}.wav"
            path = save_wav(directory / name, utterance.audio, utterance.sample_rate)
            result = detector.process_file(path)
            payload = result["result"] if isinstance(result["result"], dict) else {}
            print(
                f"    {path.name}: {utterance.duration_s:.2f}s, "
                f"score={payload.get('score')}, detected={payload.get('detected')}"
            )
    except KeyboardInterrupt:
        print("\nstopped")
    finally:
        source.close()
    return 0


def _run_benchmark(
    detector: WakeWordDetector | PorcupineDetector,
    json_out: str,
    phrase: str | None = None,
) -> int:
    """Score TTS + real positives against noise and speech negatives."""
    cfg = CONFIG.wake
    phrase = phrase or cfg.phrase
    positives = make_positive_clips(Path(cfg.cache_dir) / "tts", phrase=phrase)
    recorded = recorded_positives(Path(cfg.recordings_dir))
    positives.extend(recorded)
    negatives = [case.path for case in _noise_clips(Path(cfg.cache_dir) / "noise")]
    try:
        from .stt import load_cases

        negatives.extend(case.path for case in load_cases())
    except Exception:  # noqa: BLE001 - benchmark still runs without STT clips
        pass
    negative_dir = Path(cfg.negative_dir)
    if negative_dir.exists():
        negatives.extend(sorted(negative_dir.glob("*.wav")))
    if not positives:
        print("error: could not synthesize any positive wake-word clips")
        return 2
    if not recorded:
        print(
            "note: no real recordings yet, so FRR is measured on TTS clips only "
            f"(optimistic). Run --record 10 to add {cfg.recordings_dir}.\n"
        )
    report = benchmark(detector, [c.path for c in positives], negatives)
    report["positive_groups"] = {
        group: sum(1 for case in positives if case.group == group)
        for group in sorted({case.group for case in positives})
    }
    _print_report(report)
    out = Path(json_out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nJSON: {out}")

    rows = sweep(detector, [c.path for c in positives], negatives)
    print("\nthreshold   FRR     FAR   missed  false")
    for row in rows:
        frr = "-" if row["frr"] is None else f"{row['frr']:.2f}"
        far = "-" if row["far"] is None else f"{row['far']:.2f}"
        print(
            f"  {row['threshold']:.2f}    {frr:>5s}   {far:>5s}  "
            f"{row['missed']:5d}  {row['false_accepts']:5d}"
        )
    report["sweep"] = rows
    out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    detector.close()
    return 0


def main(argv: list[str] | None = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    parser = argparse.ArgumentParser(description="Wake word detection (openWakeWord / Porcupine).")
    parser.add_argument("--backend", default=None, help="openwakeword | porcupine (default from config)")
    parser.add_argument("--keywords", action="append", default=[],
                        help="built-in Porcupine keyword, repeatable (e.g. --keywords jarvis)")
    parser.add_argument("--keyword-path", action="append", default=[],
                        help="path to a .ppn keyword, repeatable")
    parser.add_argument("--model", default=None, help="path to a .onnx wake-word model")
    parser.add_argument("--threshold", type=float, default=None, help="score threshold (default 0.5)")
    parser.add_argument("--phrase", default=None,
                        help="phrase to record/synthesize (default WakeWordConfig.phrase)")
    parser.add_argument("--list", action="store_true", help="list the downloaded models")
    parser.add_argument("--file", help="score one WAV/FLAC file")
    parser.add_argument("--mic", action="store_true", help="listen on the microphone")
    parser.add_argument("--seconds", type=float, default=None, help="stop the microphone after N s")
    parser.add_argument("--benchmark", action="store_true", help="run the FRR/FAR benchmark")
    parser.add_argument("--record", type=int, default=None, metavar="N",
                        help="record N real wake-phrase clips with the microphone")
    parser.add_argument("--negative", action="store_true",
                        help="with --record: record negative speech (same speaker, other phrases)")
    parser.add_argument("--record-seconds", type=float, default=2.0,
                        help="clip length for --record (default 2.0 s)")
    parser.add_argument("--json-out", default=str(BENCHMARK_DIR / "wake.json"))
    args = parser.parse_args(argv)

    if args.list:
        return _list_models()

    try:
        wake_cfg = CONFIG.wake
        if args.keywords or args.keyword_path:
            from dataclasses import replace

            wake_cfg = replace(
                wake_cfg,
                keywords=tuple(args.keywords),
                keyword_paths=tuple(Path(p) for p in args.keyword_path),
            )
        detector = create_detector(args.backend, wake_cfg, threshold=args.threshold)
        if args.model and isinstance(detector, WakeWordDetector):
            detector = WakeWordDetector(wake_cfg, model_path=args.model, threshold=args.threshold)
        detector.load()
    except WakeWordError as exc:
        print(f"error: {exc}")
        return 2

    if args.file:
        result = detector.process_file(args.file)
        payload = result["result"] if isinstance(result["result"], dict) else {}
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return 0 if result["status"] != "error" else 1

    if args.mic:
        return _run_mic(detector, args.seconds)

    if args.record:
        return _record_clips(detector, args.record, args.record_seconds, args.phrase, args.negative)

    if args.benchmark:
        return _run_benchmark(detector, args.json_out, args.phrase)

    detector.close()
    parser.print_help()
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
