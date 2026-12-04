"""Silero VAD wrapper and VAD-driven endpointing (no microphone required)."""

from __future__ import annotations

import numpy as np
import pytest

from voice.audio import record_utterance
from voice.config import SAMPLES_DIR, AudioConfig
from voice.vad import VADError, SileroVAD, create_vad

SR = 16_000
FRAME_MS = 30
FRAME = int(SR * FRAME_MS / 1000)  # 480 samples
CFG = AudioConfig()  # Silero by default
MODEL = CFG.vad_model


def _noise(seconds: float, rms: float = 0.012, seed: int = 11) -> np.ndarray:
    rng = np.random.default_rng(seed)
    amp = rms * np.sqrt(3.0)
    return rng.uniform(-amp, amp, int(SR * seconds)).astype(np.float32)


def _frames(signal: np.ndarray):
    for start in range(0, signal.size, FRAME):
        chunk = signal[start : start + FRAME]
        if chunk.size < FRAME:
            chunk = np.pad(chunk, (0, FRAME - chunk.size))
        yield chunk


class _ArraySource:
    """Minimal stand-in for AudioSource.frames()."""

    sample_rate = SR
    frame_ms = FRAME_MS

    def __init__(self, signal: np.ndarray) -> None:
        self._signal = signal

    def frames(self):
        yield from _frames(self._signal)


class FakeVAD:
    """Probability decided by frame index, so endpointing is deterministic."""

    def __init__(self, probability_of, reset_at: int | None = None) -> None:
        self._probability_of = probability_of
        self._reset_at = reset_at
        self.calls = 0

    def reset(self) -> None:
        self.calls = 0

    def probability(self, frame: np.ndarray) -> float | None:
        index = self.calls
        self.calls += 1
        if self._reset_at is not None and index >= self._reset_at:
            return 0.0
        return float(self._probability_of(index))


def test_vad_ignores_loud_bursty_noise_that_defeats_energy():
    """The regression this step exists for: loud noise must not be speech."""
    loud_noise = _noise(6.0, rms=0.08)
    fake = FakeVAD(lambda _index: 0.03)
    result = record_utterance(  # type: ignore[arg-type]
        _ArraySource(loud_noise), AudioConfig(no_speech_timeout_s=2.0), vad=fake
    )
    assert result.is_empty
    assert result.speech_detected is False

    # The old energy gate would call this same signal speech (proof of contrast).
    energy = record_utterance(  # type: ignore[arg-type]
        _ArraySource(loud_noise),
        AudioConfig(vad_backend="energy", no_speech_timeout_s=2.0),
    )
    assert energy.speech_detected is True


def test_vad_stops_on_non_speech_even_when_the_room_stays_loud():
    signal = _noise(4.5, rms=0.08)  # loud all the way through
    # 0.8 s non-speech, then 1.0 s speech, then non-speech.
    fake = FakeVAD(lambda index: 0.9 if 27 <= index < 60 else 0.05)
    result = record_utterance(_ArraySource(signal), CFG, vad=fake)  # type: ignore[arg-type]
    assert result.speech_detected is True
    # 300 ms pre-roll + 1 s speech + 1 s hangover (+ model slack).
    assert 2.0 <= result.duration_s <= 2.8


def test_vad_short_pause_does_not_end_the_utterance():
    signal = _noise(5.0)
    # 0.6 s speech, 0.2 s pause, 0.6 s speech, then silence.
    def probability(index: int) -> float:
        if 10 <= index < 28:
            return 0.9
        if 34 <= index < 54:
            return 0.9
        return 0.05

    fake = FakeVAD(probability)
    result = record_utterance(_ArraySource(signal), CFG, vad=fake)  # type: ignore[arg-type]
    assert result.speech_detected is True
    assert result.duration_s >= 1.6, "a 200 ms pause must not split the command"
    assert result.duration_s <= 2.8


def test_vad_no_speech_times_out():
    fake = FakeVAD(lambda _index: 0.02)
    result = record_utterance(  # type: ignore[arg-type]
        _ArraySource(_noise(6.0)), AudioConfig(no_speech_timeout_s=1.0), vad=fake
    )
    assert result.is_empty


def test_vad_max_utterance_is_a_hard_cap():
    fake = FakeVAD(lambda _index: 0.99)
    cfg = AudioConfig(max_utterance_s=2.0)
    result = record_utterance(_ArraySource(_noise(6.0)), cfg, vad=fake)  # type: ignore[arg-type]
    assert result.duration_s == pytest.approx(2.0, abs=0.1)


def test_vad_reset_is_called_for_each_utterance():
    fake = FakeVAD(lambda _index: 0.0)
    record_utterance(_ArraySource(_noise(1.0)), CFG, vad=fake)  # type: ignore[arg-type]
    first_calls = fake.calls
    assert first_calls > 0
    record_utterance(_ArraySource(_noise(1.0)), CFG, vad=fake)  # type: ignore[arg-type]
    assert fake.calls < first_calls * 2, "reset() should restart the frame counter"


def test_missing_model_falls_back_to_energy(tmp_path):
    cfg = AudioConfig(vad_model=tmp_path / "missing.onnx", no_speech_timeout_s=1.0)
    signal = np.concatenate([_noise(0.5), _tone_like(1.0), _noise(1.0)])
    with pytest.warns(RuntimeWarning, match="energy endpointing"):
        result = record_utterance(_ArraySource(signal), cfg)  # type: ignore[arg-type]
    assert result.speech_detected is True


def test_missing_model_raises_when_fallback_is_disabled(tmp_path):
    cfg = AudioConfig(
        vad_model=tmp_path / "missing.onnx",
        vad_fallback_to_energy=False,
    )
    with pytest.raises(VADError, match="not found"):
        record_utterance(_ArraySource(_noise(1.0)), cfg)  # type: ignore[arg-type]


def test_create_vad_loads_lazily_and_reports_bad_sample_rate(tmp_path):
    detector = create_vad(AudioConfig(vad_model=tmp_path / "missing.onnx"))
    assert isinstance(detector, SileroVAD)
    assert detector._session is None  # lazy: no model touched yet
    with pytest.raises(VADError, match="16 kHz"):
        SileroVAD(sample_rate=8_000)


def _tone_like(seconds: float, rms: float = 0.08) -> np.ndarray:
    t = np.arange(int(SR * seconds), dtype=np.float32) / SR
    return (rms * np.sqrt(2.0) * np.sin(2 * np.pi * 220 * t)).astype(np.float32)


# --------------------------------------------------------------------------- #
# Real model (skipped if the .onnx file has not been downloaded)
# --------------------------------------------------------------------------- #
needs_model = pytest.mark.skipif(not MODEL.exists(), reason=f"missing {MODEL}")


@needs_model
def test_silero_returns_none_until_a_full_window_arrives():
    detector = create_vad(CFG, load=True)
    assert detector.probability(np.zeros(FRAME, dtype=np.float32)) is None
    probability = detector.probability(np.zeros(FRAME, dtype=np.float32))
    assert probability is not None
    assert 0.0 <= probability <= 1.0


@needs_model
def test_silero_detects_real_speech_and_rejects_noise():
    recording = SAMPLES_DIR / "ar_read_01.wav"
    if not recording.exists():
        pytest.skip("no recorded sample available")

    import soundfile as sf

    audio, rate = sf.read(str(recording), dtype="float32", always_2d=True)
    assert rate == SR
    mono = audio.mean(axis=1)

    detector = create_vad(CFG, load=True)
    speech_probs = [
        detector.probability(mono[i : i + FRAME]) for i in range(0, mono.size - FRAME, FRAME)
    ]
    speech_probs = [p for p in speech_probs if p is not None]
    assert max(speech_probs) > 0.9

    detector.reset()
    noise = _noise(2.0, rms=0.03)
    noise_probs = [
        detector.probability(noise[i : i + FRAME]) for i in range(0, noise.size - FRAME, FRAME)
    ]
    noise_probs = [p for p in noise_probs if p is not None]
    assert max(noise_probs) < 0.5


@needs_model
def test_real_vad_record_utterance_finds_speech_in_sample():
    recording = SAMPLES_DIR / "ar_read_01.wav"
    if not recording.exists():
        pytest.skip("no recorded sample available")

    from voice.audio import FileSource

    result = record_utterance(FileSource(recording, CFG), CFG)  # type: ignore[arg-type]
    assert result.speech_detected is True
    assert 1.0 <= result.duration_s <= 8.0
