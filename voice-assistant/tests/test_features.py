"""Feature adapters: Youssef's modules are injected as fakes here, so no camera
or InsightFace download is needed for the tests.
"""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from common.contract import STATUSES
from voice.config import FeatureConfig, VoiceConfig
from voice.features import (
    FeatureError,
    FaceFeature,
    EmotionFeature,
    build_handler,
    camera_frame,
)


class FakeFace:
    def __init__(self, embedding=None) -> None:
        self.bbox = [0, 0, 10, 10]
        self.embedding = embedding


class FakeDetector:
    def __init__(self, faces) -> None:
        self.faces = faces
        self.calls = 0

    def detect(self, frame):
        self.calls += 1
        return self.faces


class FakeDatabase:
    def __init__(self, answer=("Moaz", 0.93)) -> None:
        self.answer = answer
        self.loaded = False

    def load(self) -> None:
        self.loaded = True

    def recognize(self, face):
        return self.answer


class FakeEmotionDetector:
    def __init__(self, label="فرحان") -> None:
        self.label = label

    def detect(self, frame, arabic=False):
        return self.label


def _cfg(**overrides) -> FeatureConfig:
    values = {
        "face_module": Path("face-recognition"),
        "emotion_module": Path("emotion"),
        "emotion_model": Path("model.onnx"),
    }
    values.update(overrides)
    return FeatureConfig(**values)


def _face_feature(detector, database, frame=None) -> FaceFeature:
    return FaceFeature(
        _cfg(),
        frame_provider=lambda: frame if frame is not None else np.zeros((4, 4, 3), dtype=np.uint8),
        detector=detector,
        database=database,
    )


# --------------------------------------------------------------------------- #
# Face
# --------------------------------------------------------------------------- #
def test_face_recognises_a_person_and_returns_the_contract():
    detector = FakeDetector([FakeFace()])
    database = FakeDatabase(("Moaz", 0.93))
    feature = _face_feature(detector, database)

    result = feature("face", {})

    assert set(result) == {"result", "confidence", "timestamp", "status"}
    assert result["status"] == "ok"
    assert result["result"]["name"] == "Moaz"
    assert result["confidence"] == pytest.approx(0.93)
    assert result["result"]["reply"]["en"] == "This is Moaz."
    assert detector.calls == 1
    assert result["result"]["faces"] == 1


def test_unknown_face_is_uncertain_and_never_named():
    feature = _face_feature(FakeDetector([FakeFace()]), FakeDatabase(("Unknown", 0.12)))

    result = feature("face", {})

    assert result["status"] == "uncertain"
    assert "not sure" in result["result"]["reply"]["en"]
    assert result["confidence"] == pytest.approx(0.12)


def test_no_face_in_the_frame_is_uncertain():
    feature = _face_feature(FakeDetector([]), FakeDatabase())

    result = feature("face", {})

    assert result["status"] == "uncertain"
    assert result["result"]["faces"] == 0
    assert result["confidence"] == 0.0


def test_missing_face_module_gives_a_clear_error():
    feature = FaceFeature(
        _cfg(face_module=Path("missing-face-module")),
        frame_provider=lambda: np.zeros((4, 4, 3), dtype=np.uint8),
    )
    with pytest.raises(FeatureError, match="face-recognition module not found"):
        feature.load()


def test_detector_exception_is_caught_at_the_module_boundary():
    class Broken:
        def detect(self, frame):
            raise RuntimeError("insightface crashed")

    feature = _face_feature(Broken(), FakeDatabase())
    result = feature("face", {})
    assert result["status"] == "error"
    assert "face recognition failed" in result["result"]["error"]
    assert result["status"] in STATUSES


# --------------------------------------------------------------------------- #
# Emotion
# --------------------------------------------------------------------------- #
def test_emotion_returns_the_label_and_reply():
    feature = EmotionFeature(
        _cfg(emotion_model=Path("model.onnx")),
        frame_provider=lambda: np.zeros((4, 4, 3), dtype=np.uint8),
        detector=FakeEmotionDetector("فرحان"),
    )
    result = feature("emotion", {})
    assert result["status"] == "ok"
    assert result["result"]["emotion"] == "فرحان"
    assert result["result"]["confidence_source"] == "label"
    assert result["confidence"] == 1.0


@pytest.mark.parametrize("label", ["no face", "unknown", "مش معروف"])
def test_emotion_without_a_face_is_uncertain(label):
    feature = EmotionFeature(
        _cfg(),
        frame_provider=lambda: np.zeros((4, 4, 3), dtype=np.uint8),
        detector=FakeEmotionDetector(label),
    )
    result = feature("emotion", {})
    assert result["status"] == "uncertain"
    assert result["confidence"] == 0.0


def test_missing_emotion_model_is_reported(monkeypatch):
    module = Path("emotion_module_probe")
    module.mkdir(exist_ok=True)
    feature = EmotionFeature(
        _cfg(emotion_module=module, emotion_model=Path("missing_model.onnx")),
        frame_provider=lambda: np.zeros((4, 4, 3), dtype=np.uint8),
    )
    with pytest.raises(FeatureError, match="emotion model not found"):
        feature.load()
    module.rmdir()


# --------------------------------------------------------------------------- #
# Registry and camera
# --------------------------------------------------------------------------- #
def test_build_handler_dispatches_to_the_right_adapter():
    def face_adapter(feature, payload):
        return {"feature": feature, "status": "ok", "confidence": 0.9}

    def emotion_adapter(feature, payload):
        return {"feature": feature, "status": "ok", "confidence": 0.8}

    handler = build_handler(
        adapters={"face": face_adapter, "emotion": emotion_adapter},
        cfg=VoiceConfig(),
    )
    assert handler("face", {})["confidence"] == 0.9
    assert handler("emotion", {})["confidence"] == 0.8
    assert handler("objects", {})["status"] == "pending"


def test_camera_frame_uses_a_single_frame_and_releases_the_device(monkeypatch):
    class FakeCapture:
        released = False

        def __init__(self, index, backend):
            self.index = index

        def isOpened(self):
            return True

        def read(self):
            return True, np.zeros((2, 2, 3), dtype=np.uint8)

        def release(self):
            FakeCapture.released = True

    import cv2

    monkeypatch.setattr(cv2, "VideoCapture", FakeCapture)
    frame = camera_frame(_cfg(camera_index=3))
    assert frame.shape == (2, 2, 3)
    assert FakeCapture.released is True


def test_camera_frame_reports_an_unavailable_device(monkeypatch):
    class FakeCapture:
        def __init__(self, index, backend):
            pass

        def isOpened(self):
            return False

        def release(self):
            pass

    import cv2

    monkeypatch.setattr(cv2, "VideoCapture", FakeCapture)
    with pytest.raises(FeatureError, match="camera 0 is not available"):
        camera_frame(_cfg(camera_index=0))
