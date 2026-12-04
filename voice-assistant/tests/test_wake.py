"""Wake-word detector contract, buffering, threshold/cooldown and FRR/FAR math.

The openWakeWord ONNX model is replaced by a fake that returns canned scores, so
these tests run without the model files. One optional test checks the real
model only when it is already downloaded.
"""

from __future__ import annotations

import importlib.util
import json
import sys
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
    detector = WakeWordDetector(_cfg(**overrides))
    detector._model = FakeWakeModel(scores)
    return detector


def _tone(seconds: float = 1.0, peak: float = 0.1) -> np.ndarray:
    t = np.arange(int(SR * seconds), dtype=np.float32) / SR
    return (peak * np.sin(2 * np.pi * 220 * t)).astype(np.float32)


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
# Threshold and cooldown
# --------------------------------------------------------------------------- #
def test_detect_crosses_threshold_once_per_cooldown():
    detector = _detector([0.4, 0.8, 0.9, 0.9], threshold=0.7, cooldown_s=1.0)
    frame = np.zeros(FRAME_SAMPLES, dtype=np.float32)
    assert detector.detect(frame, now=0.0) is False
    assert detector.detect(frame, now=0.5) is True
    assert detector.detect(frame, now=1.0) is False  # still inside cooldown
    assert detector.detect(frame, now=2.0) is True


def test_detect_uses_monotonic_time_by_default():
    detector = _detector([0.9, 0.9], threshold=0.5, cooldown_s=0.0)
    frame = np.zeros(FRAME_SAMPLES, dtype=np.float32)
    assert detector.detect(frame) is True
    assert detector.detect(frame) is True


def test_detect_ignores_a_single_false_wake_spike():
    detector = _detector(
        [0.999, 0.1, 0.2, 0.9, 0.95, 0.97],
        threshold=0.9,
        cooldown_s=0.0,
        wake_sustain_frames=3,
    )
    frame = np.zeros(FRAME_SAMPLES, dtype=np.float32)
    assert [detector.detect(frame) for _ in range(3)] == [False, False, False]
    assert [detector.detect(frame) for _ in range(3)] == [False, False, True]


def test_verifier_rejects_a_false_wake_and_clears_recent():
    detector = _detector([0.9, 0.9, 0.9, 0.9, 0.9, 0.9], threshold=0.5,
                         cooldown_s=0.0, wake_sustain_frames=3)
    calls: list[np.ndarray] = []
    detector.verifier = lambda audio: (calls.append(audio), False)[1]
    frame = np.zeros(FRAME_SAMPLES, dtype=np.float32)
    assert [detector.detect(frame, now=float(i)) for i in range(3)] == [False, False, False]
    assert len(calls) == 1  # checked once, then the high-score window was cleared
    assert len(detector._recent) == 0


def test_verifier_accepts_the_real_phrase():
    detector = _detector([0.9, 0.9, 0.9], threshold=0.5,
                         cooldown_s=0.0, wake_sustain_frames=3)
    detector.verifier = lambda audio: True
    frame = np.zeros(FRAME_SAMPLES, dtype=np.float32)
    assert [detector.detect(frame, now=float(i)) for i in range(3)] == [False, False, True]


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
