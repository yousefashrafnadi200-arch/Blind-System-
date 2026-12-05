"""Wake-word detector contract, buffering, threshold/cooldown and FRR/FAR math.

The openWakeWord ONNX model is replaced by a fake that returns canned scores, so
these tests run without the model files. One optional test checks the real
model only when it is already downloaded.
"""

from __future__ import annotations

import importlib.util
import json
import math
import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import soundfile as sf

from common.contract import STATUSES
from voice.config import CONFIG, WakeWordConfig
from voice.wake import (
    FRAME_SAMPLES,
    PorcupineDetector,
    WakeWordDetector,
    WakeWordError,
    _noise_clips,
    benchmark,
    create_detector,
    recorded_positives,
    sweep,
)

SR = 16_000
MODEL = CONFIG.wake.model_path


class FakeWakeModel:
    """Returns canned scores in order; records the PCM it was given."""

    def __init__(self, scores) -> None:
        self.scores = iter(scores)
        self.calls: list[np.ndarray] = []
        self.reset_calls = 0

    def predict(self, pcm: np.ndarray) -> dict[str, float]:
        self.calls.append(np.asarray(pcm))
        return {"fake": float(next(self.scores, 0.0))}

    def reset(self) -> None:
        self.reset_calls += 1


class FakeDetector:
    """Minimal process_file() for the benchmark math."""

    model_key = "fake"
    threshold = 0.5

    def __init__(self, scores: dict[str, float]) -> None:
        self.scores = scores

    def process_file(self, path, threshold=None):
        score = self.scores[Path(path).stem]
        return {
            "result": {"detected": score >= 0.5, "score": score, "latency_s": 0.1,
                       "audio_s": 1.0, "detected_at_s": 0.2, "rtf": 0.1},
            "confidence": score,
            "timestamp": 0.0,
            "status": "ok",
        }


def _cfg(**overrides) -> WakeWordConfig:
    # Single-frame decision for the older threshold/cooldown tests; the
    # temporal filter is covered separately below.
    values = {
        "model_path": Path("fake.onnx"),
        "threshold": 0.5,
        "cooldown_s": 1.0,
        "wake_sustain_frames": 1,
        "wake_min_rms": 0.0,
    }
    values.update(overrides)
    return WakeWordConfig(**values)


def _detector(scores, **overrides) -> WakeWordDetector:
    verifier = overrides.pop("verifier", None)
    detector = WakeWordDetector(_cfg(**overrides))
    detector._model = FakeWakeModel(scores)
    if verifier is not None:
        detector.verifier = verifier
    return detector


def _tone(seconds: float = 1.0, peak: float = 0.1) -> np.ndarray:
    t = np.arange(int(SR * seconds), dtype=np.float32) / SR
    return (peak * np.sin(2 * np.pi * 220 * t)).astype(np.float32)


def _rms(frame: np.ndarray) -> float:
    return float(np.sqrt(np.mean(np.square(frame, dtype=np.float64))))


def _one_hop(peak: float = 0.1) -> np.ndarray:
    """One 80 ms hop (1280 samples) of tone; RMS ~0.07, loud enough to clear a
    low noise floor's gate."""
    t = np.arange(FRAME_SAMPLES, dtype=np.float32) / SR
    return (peak * np.sin(2 * np.pi * 220 * t)).astype(np.float32)


def _rms(frame: np.ndarray) -> float:
    return float(np.sqrt(np.mean(np.square(frame, dtype=np.float64))))


def _wav(tmp_path: Path, audio: np.ndarray, name: str = "clip.wav") -> Path:
    path = tmp_path / name
    sf.write(str(path), audio, SR, subtype="PCM_16")
    return path


# --------------------------------------------------------------------------- #
# Buffering and scoring
# --------------------------------------------------------------------------- #
def test_score_buffers_to_exactly_one_80ms_window():
    detector = _detector([0.25])
    detector.score(np.zeros(640, dtype=np.float32))
    assert detector._model.calls == []
    score = detector.score(np.zeros(640, dtype=np.float32))
    assert score == pytest.approx(0.25)
    assert len(detector._model.calls) == 1
    assert detector._model.calls[0].size == FRAME_SAMPLES


def test_score_returns_latest_value_when_audio_is_short():
    detector = _detector([0.7])
    assert detector.score(np.zeros(100, dtype=np.float32)) == 0.0
    detector.score(np.zeros(FRAME_SAMPLES, dtype=np.float32))
    assert detector.score(np.zeros(10, dtype=np.float32)) == pytest.approx(0.7)


def test_score_accepts_float_and_int16_without_clipping():
    float_detector = _detector([0.5])
    float_detector.score(np.full(FRAME_SAMPLES, 0.5, dtype=np.float32))
    int_detector = _detector([0.5])
    int_detector.score(np.full(FRAME_SAMPLES, 16_384, dtype=np.int16))
    for detector in (float_detector, int_detector):
        pcm = detector._model.calls[0]
        assert pcm.dtype == np.int16
        assert pcm.max() <= 32_767


def test_reset_clears_buffer_and_model_state():
    detector = _detector([0.9])
    detector.score(np.zeros(FRAME_SAMPLES, dtype=np.float32))
    detector.reset()
    assert detector._buffer.size == 0
    assert detector._last_score == 0.0
    assert detector._model.reset_calls == 1


# --------------------------------------------------------------------------- #
# Threshold, cooldown, gate and verifier
#
# Each detect() call below feeds exactly one 80 ms hop (_one_hop), so one
# model score is consumed per call. The noise floor is set directly (a real
# room has a quiet floor established by silence, then loud speech clears the
# gate). A constant tone alone can never pass the gate because the floor
# adapts up to the tone's level; setting a low floor directly reproduces the
# speech-over-quiet-room case.
# --------------------------------------------------------------------------- #
def _low_floor_detector(scores, **overrides) -> WakeWordDetector:
    detector = _detector(scores, **overrides)
    detector._noise_floor = 1e-5  # quiet room floor established by silence
    return detector


def _await_done(detector: WakeWordDetector, timeout: float = 5.0) -> bool:
    """Wait until the background verifier future has actually completed."""
    deadline = time.time() + timeout
    while time.time() < deadline:
        pending = detector._pending
        if pending is not None and pending.done():
            return True
        time.sleep(0.02)
    return False


def test_detect_crosses_threshold_once_per_cooldown():
    detector = _low_floor_detector([0.4, 0.8, 0.9, 0.9], threshold=0.7, cooldown_s=1.0)
    frame = _one_hop()
    assert detector.detect(frame, now=0.0) is False
    assert detector.detect(frame, now=0.5) is True
    assert detector.detect(frame, now=1.0) is False  # still inside cooldown
    assert detector.detect(frame, now=2.0) is True


def test_detect_uses_monotonic_time_by_default():
    detector = _low_floor_detector([0.9, 0.9], threshold=0.5, cooldown_s=0.0)
    frame = _one_hop()
    assert detector.detect(frame) is True
    assert detector.detect(frame) is True


def test_detect_ignores_a_single_false_wake_spike():
    detector = _low_floor_detector(
        [0.999, 0.1, 0.2, 0.9, 0.95, 0.97],
        threshold=0.9,
        cooldown_s=0.0,
        wake_sustain_frames=3,
    )
    frame = _one_hop()
    assert [detector.detect(frame) for _ in range(3)] == [False, False, False]
    assert [detector.detect(frame) for _ in range(3)] == [False, False, True]


def test_verifier_rejects_a_false_wake_and_clears_recent():
    result = [False]
    release = threading.Event()
    called = threading.Event()
    calls: list[np.ndarray] = []

    def verifier(audio: np.ndarray) -> bool:
        calls.append(audio)
        called.set()
        release.wait()
        return result[0]

    detector = _low_floor_detector([0.9, 0.9, 0.9, 0.9], threshold=0.5,
                                   cooldown_s=0.0, wake_sustain_frames=3, verifier=verifier)
    frame = _one_hop()
    # Sustain reached on the 3rd call -> verifier submitted, detect returns
    # False immediately (the mic loop is not blocked).
    assert [detector.detect(frame, now=float(i)) for i in range(3)] == [False, False, False]
    assert called.wait(5), "verifier was never invoked"          # invoked exactly once (async)
    assert len(calls) == 1
    release.set()           # let it finish -> reject
    assert _await_done(detector), "verifier never returned"
    # Next detect polls the rejection: holdoff set, recent cleared, then this
    # frame's score is re-appended.
    assert detector.detect(frame, now=3.0) is False
    assert len(detector._recent) == 1
    detector.close()


def test_verifier_accepts_the_real_phrase():
    release = threading.Event()
    called = threading.Event()

    def verifier(audio: np.ndarray) -> bool:
        called.set()
        release.wait()
        return True

    detector = _low_floor_detector([0.9, 0.9, 0.9, 0.9], threshold=0.5,
                                   cooldown_s=0.0, wake_sustain_frames=3, verifier=verifier)
    frame = _one_hop()
    assert [detector.detect(frame, now=float(i)) for i in range(3)] == [False, False, False]
    assert called.wait(5), "verifier was never invoked"          # verifier invoked, then blocks
    release.set()           # let it confirm
    assert _await_done(detector), "verifier never returned"      # the verifier has returned True
    # The call after confirmation returns True (confirmation polled at the
    # start of detect(), before the next hop is scored).
    assert detector.detect(frame, now=3.0) is True
    detector.close()


def test_slow_rejecting_verifier_does_not_block_and_trigger_not_lost():
    """A slow verifier never blocks the mic; after a rejection only the
    reject_holdoff_s (0.3 s) applies, and a real trigger right after is
    re-verified rather than swallowed by the 1 s cooldown."""
    result = [False]
    release = threading.Event()
    called = threading.Event()
    calls: list[np.ndarray] = []

    def verifier(audio: np.ndarray) -> bool:
        calls.append(audio)
        called.set()
        release.wait()
        return result[0]

    detector = _low_floor_detector([1.0, 1.0, 1.0, 1.0], threshold=0.5, wake_sustain_frames=2,
                                   cooldown_s=0.0, verifier=verifier)
    frame = _one_hop()
    assert detector.detect(frame, now=0.0) is False      # sustain not met yet
    assert detector.detect(frame, now=1.0) is False      # sustain met -> verifier submitted, non-blocking
    assert called.wait(5), "first verifier invocation never started"
    assert len(calls) == 1
    release.set()                                        # first invocation rejects
    assert _await_done(detector), "first verifier never returned"
    release.clear()                                      # Event stays set; clear for the next invocation
    assert detector.detect(frame, now=2.0) is False      # polled rejection -> holdoff 0.3 s, recent cleared
    called.clear()                                       # wait for a NEW invocation
    assert detector.detect(frame, now=3.0) is False      # holdoff (2.3 s) expired -> sustain met -> re-submit
    assert called.wait(5), "second verifier invocation never started"
    assert len(calls) == 2                               # re-verified, not lost to a long cooldown
    result[0] = True
    release.set()
    assert _await_done(detector), "second verifier never returned"
    assert detector.detect(frame, now=4.0) is True       # confirmed -> fires
    detector.close()


# --------------------------------------------------------------------------- #
# Gate / sustain / model-feeding behaviour with a stub model
# --------------------------------------------------------------------------- #
def test_quiet_speech_reaches_model_on_every_hop_and_can_fire():
    """Quiet speech (RMS 0.008) over a low floor (0.001) reaches the model on
    every hop and can fire; the gate (max(min_rms, floor*2)) lets it through."""
    detector = _detector([1.0, 1.0], threshold=0.5, wake_sustain_frames=2,
                         wake_min_rms=0.001)
    detector._noise_floor = 0.001  # established by earlier silence
    t = np.arange(FRAME_SAMPLES, dtype=np.float32) / SR
    frame = (0.008 * math.sqrt(2) * np.sin(2 * np.pi * 220 * t)).astype(np.float32)
    assert _rms(frame) == pytest.approx(0.008, rel=0.02)
    assert detector.gate_level == pytest.approx(max(0.001, 0.001 * 2.0))
    assert _rms(frame) >= detector.gate_level  # speech clears the gate

    results = [detector.detect(frame, now=float(i)) for i in range(2)]
    assert results == [False, True]  # sustain=2: fires on the 2nd hop

    # Every hop reached the model as int16 (1280,).
    assert len(detector._model.calls) == 2
    for pcm in detector._model.calls:
        assert pcm.dtype == np.int16
        assert pcm.shape == (FRAME_SAMPLES,)


def test_stationary_noise_never_fires_even_when_saturated():
    """Stationary noise (RMS 0.03) with a saturated 0.9995 score never fires:
    the gate (floor*2 = 0.06) vetoes it. The model is still fed every hop."""
    detector = _detector([0.9995] * 40, threshold=0.5, wake_sustain_frames=2,
                         wake_min_rms=0.001)
    detector._noise_floor = 0.03
    assert detector.gate_level == pytest.approx(max(0.001, 0.03 * 2.0))
    noise = np.full(FRAME_SAMPLES, 0.03, dtype=np.float32)  # RMS exactly 0.03
    assert _rms(noise) < detector.gate_level

    results = [detector.detect(noise, now=float(i)) for i in range(40)]
    assert all(r is False for r in results)
    # The gate never starves the model.
    assert len(detector._model.calls) == 40


def test_loud_burst_over_noise_fires():
    """A loud burst over a noise floor clears the gate and fires. Noise hops
    carry low scores (no fire), then the loud burst clears the gate (RMS 0.2
    > floor*2 = 0.06) and fires after sustain."""
    detector = _detector([0.1] * 3 + [1.0, 1.0], threshold=0.5,
                         wake_sustain_frames=2, wake_min_rms=0.001)
    detector._noise_floor = 0.03
    assert detector.gate_level == pytest.approx(max(0.001, 0.03 * 2.0))
    noise = np.full(FRAME_SAMPLES, 0.03, dtype=np.float32)   # RMS 0.03, below gate
    burst = np.full(FRAME_SAMPLES, 0.2, dtype=np.float32)    # RMS 0.2, above gate

    assert [detector.detect(noise, now=float(i)) for i in range(3)] == [False, False, False]
    assert detector.detect(burst, now=3.0) is False          # first burst hop: sustain not met
    assert detector.detect(burst, now=4.0) is True           # second burst hop: sustain met, gate clears


def test_digital_silence_never_fires():
    """Digital silence never fires, even with a saturated score. The model is
    still fed every hop; the gate vetoes the trigger."""
    detector = _detector([1.0] * 40, threshold=0.5, wake_sustain_frames=2,
                         wake_min_rms=0.001)
    silence = np.zeros(FRAME_SAMPLES, dtype=np.float32)
    results = [detector.detect(silence, now=float(i)) for i in range(40)]
    assert all(r is False for r in results)
    assert len(detector._model.calls) == 40


def test_model_input_is_int16_1280_and_total_matches_supplied():
    """Every hop is fed to the model as int16 (1280,). The total samples fed
    equal the samples supplied rounded down to whole hops; the remainder stays
    buffered."""
    detector = _detector([0.5], threshold=0.5, wake_min_rms=0.0)
    detector._noise_floor = 1e-5
    total = 5000  # not a multiple of FRAME_SAMPLES: 3 hops (3840) + 1160 remainder
    frame = np.full(total, 0.02, dtype=np.float32)
    detector.detect(frame, now=0.0)

    expected_hops = total // FRAME_SAMPLES
    assert len(detector._model.calls) == expected_hops
    for pcm in detector._model.calls:
        assert pcm.dtype == np.int16
        assert pcm.shape == (FRAME_SAMPLES,)
    assert detector._buffer.size == total % FRAME_SAMPLES


def test_process_file_reports_sustained_detection(tmp_path):
    detector = _detector([0.999, 0.1, 0.2, 0.9, 0.95, 0.97], threshold=0.9,
                         wake_sustain_frames=3)
    result = detector.process_file(_wav(tmp_path, _tone(0.6)))
    payload = result["result"]
    assert payload["detected"] is True  # legacy single-frame benchmark metric
    assert payload["sustained_detected"] is True
    assert payload["sustain_frames"] == 3


# --------------------------------------------------------------------------- #
# File processing
# --------------------------------------------------------------------------- #
def test_process_file_returns_the_shared_contract(tmp_path):
    detector = _detector([0.0, 0.0, 0.9, 0.95], threshold=0.5)
    result = detector.process_file(_wav(tmp_path, _tone(0.5)))

    assert result["status"] in STATUSES
    payload = result["result"]
    assert payload["detected"] is True
    assert payload["score"] == pytest.approx(0.95)
    assert payload["threshold"] == pytest.approx(0.5)
    assert payload["detected_at_s"] == pytest.approx(3 * FRAME_SAMPLES / SR, abs=1e-3)
    assert payload["audio_s"] == pytest.approx(0.5, abs=1e-3)
    assert payload["rtf"] > 0
    assert result["confidence"] == pytest.approx(0.95)


def test_process_file_reports_a_miss(tmp_path):
    detector = _detector([0.0, 0.1, 0.2], threshold=0.5)
    result = detector.process_file(_wav(tmp_path, _tone(0.3)))
    assert result["status"] == "ok"
    assert result["result"]["detected"] is False
    assert result["result"]["detected_at_s"] is None


def test_process_file_handles_a_missing_file(tmp_path):
    result = _detector([0.9]).process_file(tmp_path / "nope.wav")
    assert result["status"] == "error"
    assert "nope.wav" in result["result"]["error"]


def test_missing_model_file_raises_a_clear_error():
    detector = WakeWordDetector(_cfg(model_path=Path("does_not_exist.onnx")))
    with pytest.raises(WakeWordError, match="wake-word model not found"):
        detector.load()


def test_unknown_backend_is_rejected():
    with pytest.raises(WakeWordError, match="unknown wake-word backend"):
        create_detector("nope")


# --------------------------------------------------------------------------- #
# Porcupine fallback
# --------------------------------------------------------------------------- #
@pytest.mark.skipif(
    importlib.util.find_spec("pvporcupine") is not None,
    reason="pvporcupine installed; the missing-package path does not apply",
)
def test_porcupine_without_the_package_explains_the_install():
    with pytest.raises(WakeWordError, match="pvporcupine"):
        PorcupineDetector(_cfg()).load()


# --------------------------------------------------------------------------- #
# Porcupine plumbing (fake pvporcupine module)
# --------------------------------------------------------------------------- #
class FakePorcupine:
    """The subset of pvporcupine.Porcupine the detector uses."""

    frame_length = 512

    def __init__(self, trigger_at: int = 0) -> None:
        self.calls: list[np.ndarray] = []
        self.trigger_at = trigger_at
        self.deleted = False

    def process(self, pcm: np.ndarray) -> int:
        index = len(self.calls)
        self.calls.append(np.asarray(pcm))
        return 0 if index >= self.trigger_at else -1

    def delete(self) -> None:
        self.deleted = True


def _fake_pvporcupine(monkeypatch, instance: FakePorcupine) -> dict:
    created: dict[str, object] = {}

    def create(**kwargs) -> FakePorcupine:
        created.update(kwargs)
        return instance

    monkeypatch.setitem(sys.modules, "pvporcupine", SimpleNamespace(create=create))
    monkeypatch.setenv("TEST_PICO_KEY", "test-access-key")
    return created


def test_porcupine_uses_builtin_keywords_without_a_ppn(monkeypatch):
    instance = FakePorcupine()
    created = _fake_pvporcupine(monkeypatch, instance)
    detector = PorcupineDetector(
        _cfg(keywords=("jarvis",), access_key_env="TEST_PICO_KEY")
    ).load()

    assert created["keywords"] == ["jarvis"]
    assert "keyword_paths" not in created
    assert created["sensitivities"] == [pytest.approx(0.5)]
    assert detector.model_key == "jarvis"
    detector.close()
    assert instance.deleted


def test_porcupine_uses_custom_ppn_paths(monkeypatch):
    instance = FakePorcupine()
    created = _fake_pvporcupine(monkeypatch, instance)
    ppn = Path("hey_vision_windows.ppn")
    detector = PorcupineDetector(
        _cfg(keyword_paths=(ppn,), access_key_env="TEST_PICO_KEY")
    ).load()

    assert created["keyword_paths"] == [str(ppn)]
    assert "keywords" not in created
    assert detector.model_key == "hey_vision_windows"


def test_porcupine_requires_a_keyword(monkeypatch):
    _fake_pvporcupine(monkeypatch, FakePorcupine())
    with pytest.raises(WakeWordError, match="no Porcupine keyword configured"):
        PorcupineDetector(_cfg(access_key_env="TEST_PICO_KEY")).load()


def test_porcupine_requires_an_access_key(monkeypatch):
    _fake_pvporcupine(monkeypatch, FakePorcupine())
    monkeypatch.delenv("TEST_PICO_KEY")
    with pytest.raises(WakeWordError, match="TEST_PICO_KEY"):
        PorcupineDetector(_cfg(keywords=("jarvis",), access_key_env="TEST_PICO_KEY")).load()


def test_porcupine_buffers_mic_frames_to_512_samples(monkeypatch):
    instance = FakePorcupine(trigger_at=1)
    _fake_pvporcupine(monkeypatch, instance)
    detector = PorcupineDetector(_cfg(keywords=("jarvis",), access_key_env="TEST_PICO_KEY"))
    frame = np.zeros(480, dtype=np.float32)  # 30 ms, like MicSource

    assert detector.detect(frame) is False
    assert len(instance.calls) == 0  # 480 < 512: still buffering
    assert detector.detect(frame) is False
    assert len(instance.calls) == 1
    assert instance.calls[0].size == 512
    assert detector.detect(frame) is True  # second 512-sample window triggers
    assert len(instance.calls) == 2
    assert detector._buffer.size < 512


def test_porcupine_process_file_returns_the_contract(monkeypatch, tmp_path):
    instance = FakePorcupine(trigger_at=2)
    _fake_pvporcupine(monkeypatch, instance)
    detector = PorcupineDetector(_cfg(keywords=("jarvis",), access_key_env="TEST_PICO_KEY"))
    result = detector.process_file(_wav(tmp_path, _tone(0.2)))

    assert result["status"] in STATUSES
    payload = result["result"]
    assert payload["detected"] is True
    assert payload["score"] == 1.0
    assert payload["detected_at_s"] == pytest.approx(3 * 512 / SR, abs=1e-3)
    assert payload["model"] == "jarvis"
    assert result["confidence"] == 1.0


# --------------------------------------------------------------------------- #
# Benchmark and sweep
# --------------------------------------------------------------------------- #
def test_benchmark_computes_frr_and_far(tmp_path):
    positives = [_wav(tmp_path, _tone(0.1), f"p{i}.wav") for i in range(2)]
    negatives = [_wav(tmp_path, _tone(0.1), f"n{i}.wav") for i in range(2)]
    detector = FakeDetector({"p0": 0.9, "p1": 0.2, "n0": 0.1, "n1": 0.6})

    report = benchmark(detector, positives, negatives)

    assert report["positives"] == 2 and report["negatives"] == 2
    assert report["missed"] == 1 and report["frr"] == pytest.approx(0.5)
    assert report["false_accepts"] == 1 and report["far"] == pytest.approx(0.5)
    assert report["audio_s"] == pytest.approx(4.0)
    assert len(report["clips"]) == 4
    json.dumps(report)  # the report must stay JSON-serializable


def test_sweep_reuses_scores_across_thresholds(tmp_path):
    positives = [_wav(tmp_path, _tone(0.1), "p0.wav")]
    negatives = [_wav(tmp_path, _tone(0.1), "n0.wav")]
    detector = FakeDetector({"p0": 0.75, "n0": 0.45})

    rows = sweep(detector, positives, negatives, thresholds=(0.3, 0.5, 0.8))

    by_threshold = {row["threshold"]: row for row in rows}
    assert by_threshold[0.3]["frr"] == 0.0 and by_threshold[0.3]["far"] == 1.0
    assert by_threshold[0.5]["frr"] == 0.0 and by_threshold[0.5]["far"] == 0.0
    assert by_threshold[0.8]["frr"] == 1.0 and by_threshold[0.8]["far"] == 0.0


def test_recorded_positives_only_returns_wavs(tmp_path):
    assert recorded_positives(tmp_path / "missing") == []
    _wav(tmp_path, _tone(0.1), "hey_jarvis_01.wav")
    (tmp_path / "notes.txt").write_text("x", encoding="utf-8")
    cases = recorded_positives(tmp_path)
    assert [case.key for case in cases] == ["hey_jarvis_01"]
    assert cases[0].group == "recorded-positive"


def test_noise_clips_are_three_second_negatives(tmp_path):
    cases = _noise_clips(tmp_path / "noise")
    assert {case.key for case in cases} == {"silence", "white_noise", "room_noise"}
    assert all(not case.positive for case in cases)
    for case in cases:
        audio, rate = sf.read(str(case.path))
        assert rate == SR
        assert audio.size == 3 * SR


# --------------------------------------------------------------------------- #
# Real model (optional)
# --------------------------------------------------------------------------- #
@pytest.mark.skipif(MODEL is None or not MODEL.exists(), reason="wake model not downloaded")
def test_real_model_ignores_silence(tmp_path):
    detector = WakeWordDetector()
    result = detector.process_file(_wav(tmp_path, np.zeros(SR * 2, dtype=np.float32)))
    assert result["status"] == "ok"
    assert result["result"]["score"] < 0.5


# --------------------------------------------------------------------------- #
# wake_eval.py end-to-end on a synthetic eval tree
# --------------------------------------------------------------------------- #
def test_wake_eval_writes_table_and_csv(tmp_path, monkeypatch):
    import wake_eval

    eval_dir = tmp_path / "eval"
    env = eval_dir / "quiet"
    (env / "positive").mkdir(parents=True)
    (env / "negative").mkdir(parents=True)
    t = np.arange(int(SR * 2.0), dtype=np.float32) / SR
    tone = (0.1 * np.sin(2 * np.pi * 220 * t)).astype(np.float32)
    sf.write(str(env / "positive" / "hey.wav"), tone, SR)
    sf.write(str(env / "negative" / "room.wav"), tone, SR)

    class StubModel:
        def __init__(self) -> None:
            self.calls: list[np.ndarray] = []

        def predict(self, pcm: np.ndarray) -> dict[str, float]:
            self.calls.append(np.asarray(pcm))
            return {"hey_vision": 0.9}

        def reset(self) -> None:
            pass

    def stub_load(self) -> "WakeWordDetector":
        self._model = StubModel()
        self.model_key = "hey_vision"
        return self

    monkeypatch.setattr(WakeWordDetector, "load", stub_load)

    csv_out = tmp_path / "wake_eval.csv"
    monkeypatch.setattr(
        sys,
        "argv",
        ["wake_eval.py", "--eval-dir", str(eval_dir), "--model", "fake.onnx",
         "--thresholds", "0.5,0.99", "--csv", str(csv_out)],
    )
    code = wake_eval.main()
    assert code == 0
    assert csv_out.exists()
    lines = csv_out.read_text(encoding="utf-8").strip().splitlines()
    assert lines[0] == "env,threshold,n_pos,missed,FRR,neg_hours,false_wakes,FAR_per_hour"
    assert any("quiet" in line and "0.5" in line for line in lines)
    assert any("quiet" in line and "0.99" in line for line in lines)
    # Every env/threshold combination produced exactly one row.
    data_rows = [line for line in lines[1:] if line.strip()]
    assert len(data_rows) == 2  # 1 env x 2 thresholds
