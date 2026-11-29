"""Tests for the local 'Hey Vision' training helpers (no full training run)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import onnxruntime as ort
import pytest
import soundfile as sf

from voice.config import CONFIG
from voice.train_wake import (
    EMBED_DIMS,
    FRAME_SAMPLES,
    WINDOW_FRAMES,
    _export_onnx,
    _group,
    _stable_name,
    _windows_from_clip,
)

SR = 16_000
FRONTEND_READY = (
    CONFIG.wake.melspec_model.exists() and CONFIG.wake.embedding_model.exists()
)


def test_stable_name_is_deterministic_and_discriminative():
    first = _stable_name("Hey Vision", "David", 1.0, "onecore")
    assert first == _stable_name("Hey Vision", "David", 1.0, "onecore")
    assert first != _stable_name("Hey Vision", "Zira", 1.0, "onecore")
    assert first != _stable_name("Hello Vision", "David", 1.0, "onecore")


def test_group_keeps_augmentations_with_the_original_clip():
    base = Path("p__abc123.wav")
    quiet = Path("p__abc123__quiet.wav")
    noisy = Path("p__abc123__noisy.wav")
    assert _group(base) == _group(quiet) == _group(noisy) == "p__abc123"
    assert _group(Path("n__cmd001.wav")) == "n__cmd001"


def test_exported_onnx_matches_the_openwakeword_input_contract(tmp_path):
    target = tmp_path / "hey_vision.onnx"
    coef = np.zeros((1, WINDOW_FRAMES * EMBED_DIMS), dtype=np.float32)
    coef[0, 0] = 2.0
    _export_onnx(coef, np.array([-1.0], dtype=np.float32), target)

    session = ort.InferenceSession(str(target), providers=["CPUExecutionProvider"])
    input_shape = session.get_inputs()[0].shape
    output_shape = session.get_outputs()[0].shape
    assert input_shape == [1, WINDOW_FRAMES, EMBED_DIMS]
    assert output_shape == [1, 1]

    zeros = np.zeros(input_shape, dtype=np.float32)
    assert session.run(None, {"input": zeros})[0][0][0] == pytest.approx(1 / (1 + np.e))


@pytest.mark.skipif(not FRONTEND_READY, reason="openWakeWord front-end models not downloaded")
def test_streaming_windows_match_the_detector_shape(tmp_path):
    t = np.arange(SR * 2, dtype=np.float32) / SR
    audio = (0.1 * np.sin(2 * np.pi * 220 * t)).astype(np.float32)
    path = tmp_path / "clip.wav"
    sf.write(str(path), audio, SR, subtype="PCM_16")

    windows, labels = _windows_from_clip(path, 1)

    assert len(windows) == len(labels)
    assert 0 < len(windows) <= 4
    assert all(window.shape == (WINDOW_FRAMES * EMBED_DIMS,) for window in windows)
    assert labels == [1] * len(windows)


def test_streaming_rejects_a_broken_clip(tmp_path):
    path = tmp_path / "broken.wav"
    path.write_bytes(b"not a wav")
    assert _windows_from_clip(path, 0) == ([], [])


def test_config_points_at_the_trained_model():
    assert CONFIG.wake.model_path is not None
    assert CONFIG.wake.model_path.name == "hey_vision.onnx"
    assert CONFIG.wake.model_path.is_absolute()
    assert CONFIG.wake.phrase == "Hey Vision"
    assert CONFIG.wake.threshold == pytest.approx(0.99)
    assert CONFIG.wake.melspec_model.name == "melspectrogram.onnx"
    assert CONFIG.wake.embedding_model.name == "embedding_model.onnx"
    assert FRAME_SAMPLES == 1280
