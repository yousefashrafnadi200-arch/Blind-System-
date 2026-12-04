"""Audio endpointing and file I/O, tested without a real microphone."""

import numpy as np
import pytest

from voice.audio import (
    FileSource,
    Utterance,
    frame_rms,
    record_seconds,
    record_utterance,
    resample,
    save_wav,
)
from voice.config import AudioConfig

SR = 16_000
CFG = AudioConfig()
ENERGY_CFG = AudioConfig(vad_backend="energy", vad_fallback_to_energy=True)
FRAME = int(SR * CFG.frame_ms / 1000)  # 480 samples


def _noise(seconds: float, rms: float = 0.012, seed: int = 7) -> np.ndarray:
    """Uniform noise with a known RMS (uniform: rms = amp / sqrt(3))."""
    rng = np.random.default_rng(seed)
    amp = rms * np.sqrt(3.0)
    return rng.uniform(-amp, amp, int(SR * seconds)).astype(np.float32)


def _tone(seconds: float, rms: float = 0.08, sample_rate: int = SR) -> np.ndarray:
    t = np.arange(int(sample_rate * seconds), dtype=np.float32) / sample_rate
    return (rms * np.sqrt(2.0) * np.sin(2 * np.pi * 220 * t)).astype(np.float32)


def _frames(signal: np.ndarray):
    for start in range(0, signal.size, FRAME):
        chunk = signal[start : start + FRAME]
        if chunk.size < FRAME:
            chunk = np.pad(chunk, (0, FRAME - chunk.size))
        yield chunk


class _ArraySource:
    """Minimal stand-in for AudioSource.frames()."""

    sample_rate = SR
    frame_ms = CFG.frame_ms

    def __init__(self, signal: np.ndarray) -> None:
        self._signal = signal

    def frames(self):
        yield from _frames(self._signal)


def test_frame_rms_matches_known_values():
    assert frame_rms(np.zeros(FRAME, dtype=np.float32)) == 0.0
    assert frame_rms(_tone(0.03, rms=0.1)) == pytest.approx(0.1, abs=0.01)


def test_detects_speech_between_noise_and_stops_after_silence():
    signal = np.concatenate([_noise(1.0), _tone(1.0), _noise(1.5)])
    result = record_utterance(_ArraySource(signal), ENERGY_CFG)  # type: ignore[arg-type]
    assert isinstance(result, Utterance)
    assert result.speech_detected is True
    # 300 ms pre-roll + 1 s speech + 800 ms trailing silence, with tolerance.
    assert 1.1 <= result.duration_s <= 2.6


def test_pure_noise_is_not_speech():
    result = record_utterance(_ArraySource(_noise(3.0)), ENERGY_CFG)  # type: ignore[arg-type]
    assert result.speech_detected is False
    assert result.is_empty


def test_single_frame_click_is_rejected():
    signal = _noise(3.0).copy()
    start = SR  # one 30 ms burst at t=1 s
    signal[start : start + FRAME] = 0.25
    result = record_utterance(_ArraySource(signal), ENERGY_CFG)  # type: ignore[arg-type]
    assert result.speech_detected is False


def test_no_speech_timeout_returns_empty():
    cfg = AudioConfig(vad_backend="energy", no_speech_timeout_s=1.0)
    result = record_utterance(_ArraySource(_noise(8.0)), cfg)  # type: ignore[arg-type]
    assert result.is_empty
    assert result.duration_s == 0.0


def test_record_seconds_handles_short_iterator():
    result = record_seconds(_ArraySource(_noise(0.5)), 2.0)  # type: ignore[arg-type]
    assert result.duration_s == pytest.approx(0.5, abs=0.05)


def test_file_source_resamples_and_keeps_duration(tmp_path):
    path = tmp_path / "tone44k.wav"
    save_wav(path, _tone(1.0, sample_rate=44_100), sample_rate=44_100)
    source = FileSource(path, CFG)
    assert source.duration_s == pytest.approx(1.0, abs=0.02)
    frames = list(source.frames())
    assert len(frames) == pytest.approx(1.0 * SR / FRAME, abs=2)
    assert all(f.size == FRAME and f.dtype == np.float32 for f in frames)


def test_missing_file_raises_clear_error(tmp_path):
    from voice.audio import AudioError

    with pytest.raises(AudioError, match="not found"):
        FileSource(tmp_path / "nope.wav", CFG)


def test_resample_preserves_signal_length_in_time():
    original = _tone(0.5)
    out = resample(original, SR, 24_000)
    assert out.size == pytest.approx(12_000, abs=1)
