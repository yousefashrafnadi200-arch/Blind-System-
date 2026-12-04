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
    ASK_NAME,
    EMOTION_WORDS,
    NO_FACE,
    FeatureError,
    FaceEnrollmentFeature,
    FaceFeature,
    EmotionFeature,
    build_handler,
    camera_frame,
    camera_frames,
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
    assert result["result"]["emotion"] == "Happiness"
    assert result["result"]["emotion_ar"] == "فرحان"
    assert result["result"]["reply"]["ar"] == "وشك بيقول إنك فرحان."
    assert result["result"]["reply"]["en"] == "You look happy."
    assert "Translated" not in result["result"]["reply"]["ar"]
    assert result["result"]["confidence_source"] == "label"
    assert result["confidence"] == 1.0


def test_emotion_reply_is_fully_arabic_for_every_label():
    for label, (arabic, english) in EMOTION_WORDS.items():
        feature = EmotionFeature(
            _cfg(),
            frame_provider=lambda: np.zeros((4, 4, 3), dtype=np.uint8),
            detector=FakeEmotionDetector(label),
        )
        result = feature("emotion", {})
        assert result["status"] == "ok"
        assert result["result"]["reply"]["ar"] == f"وشك بيقول إنك {arabic}."
        assert result["result"]["reply"]["en"] == f"You look {english}."
        assert all(not ch.isascii() or not ch.isalpha() for ch in result["result"]["reply"]["ar"])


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


def test_camera_frames_reads_several_frames_and_skips_warmup(monkeypatch):
    class FakeCapture:
        reads = 0
        released = False

        def __init__(self, index, backend):
            pass

        def isOpened(self):
            return True

        def read(self):
            FakeCapture.reads += 1
            return True, np.full((2, 2, 3), FakeCapture.reads, dtype=np.uint8)

        def release(self):
            FakeCapture.released = True

    import cv2

    monkeypatch.setattr(cv2, "VideoCapture", FakeCapture)
    frames = camera_frames(_cfg(enroll_warmup_frames=2), 3)
    assert len(frames) == 3
    assert [int(frame[0, 0, 0]) for frame in frames] == [3, 4, 5]  # 1-2 discarded
    assert FakeCapture.released is True


# --------------------------------------------------------------------------- #
# Teaching and correcting a person
# --------------------------------------------------------------------------- #
class MemoryDatabase:
    """Tiny stand-in for FaceDatabase with the attributes enrollment uses."""

    def __init__(self) -> None:
        self.embeddings: list[np.ndarray] = []
        self.names: list[str] = []
        self.matrix = np.empty((0, 0), dtype=np.float32)
        self.loads = 0
        self.cache = None

    def add(self, name: str, vector) -> None:
        self.embeddings.append(np.asarray(vector, dtype=np.float32))
        self.names.append(name)
        self._build_matrix()

    def load(self) -> None:
        self.loads += 1

    def _build_matrix(self) -> None:
        if not self.embeddings:
            self.matrix = np.empty((0, 0), dtype=np.float32)
            return
        matrix = np.vstack(self.embeddings).astype(np.float32)
        norms = np.linalg.norm(matrix, axis=1, keepdims=True)
        self.matrix = matrix / np.clip(norms, 1e-12, None)

    def recognize(self, face):
        query = np.asarray(getattr(face, "embedding", face), dtype=np.float32).ravel()
        query = query / max(float(np.linalg.norm(query)), 1e-12)
        if self.matrix.size == 0:
            return "Unknown", 0.0
        similarities = self.matrix @ query
        best: dict[str, float] = {}
        for name, score in zip(self.names, similarities):
            best[name] = max(best.get(name, -1.0), float(score))
        order = sorted(best.items(), key=lambda item: item[1], reverse=True)
        name, score = order[0]
        second = order[1][1] if len(order) > 1 else -1.0
        if score < 0.5 or score - second < 0.05:
            return "Unknown", score
        return name, score

    def _save_cache(self, signature) -> None:
        self.cache = list(signature)

    def _signature(self) -> list[str]:
        return [f"{name}/{index}" for index, name in enumerate(self.names)]


class ConstantDetector:
    """Returns the same embedding for every frame (a still person)."""

    def __init__(self, embedding, faces: bool = True) -> None:
        self.faces = [FakeFace(np.asarray(embedding, dtype=np.float32))] if faces else []
        self.calls = 0

    def detect(self, frame):
        self.calls += 1
        return self.faces


def _enroller(tmp_path, detector, database, frames=3):
    cfg = _cfg(faces_dir=tmp_path / "Faces")
    face = FaceFeature(
        cfg,
        frame_provider=lambda: np.zeros((4, 4, 3), dtype=np.uint8),
        detector=detector,
        database=database,
    )
    return FaceEnrollmentFeature(
        face,
        cfg,
        frames_provider=lambda count: [np.zeros((4, 4, 3), dtype=np.uint8)] * min(count, frames),
    )


def test_teaching_a_person_saves_images_and_embeddings(tmp_path):
    database = MemoryDatabase()
    detector = ConstantDetector([1.0, 0.0, 0.0])
    feature = _enroller(tmp_path, detector, database)

    result = feature("face_teach", {"text": "احفظ الشخص ده اسمه كريم"})

    assert result["status"] == "ok"
    assert result["result"]["name"] == "كريم"
    assert result["result"]["samples"] == 3
    assert result["result"]["images"] == 3
    assert result["result"]["verified"] is True
    assert result["result"]["reply"]["ar"].startswith("تمام، حفظت كريم")
    assert database.names == ["كريم", "كريم", "كريم"]
    assert database.cache is not None
    folder = tmp_path / "Faces" / "كريم"
    assert folder.is_dir()
    assert len(list(folder.glob("*.jpg"))) == 3
    assert result["confidence"] == pytest.approx(0.6)  # 3 of 5 frames


def test_teaching_without_a_name_changes_nothing(tmp_path):
    database = MemoryDatabase()
    detector = ConstantDetector([1.0, 0.0, 0.0])
    feature = _enroller(tmp_path, detector, database)

    result = feature("face_teach", {"text": "احفظ الشخص ده"})

    assert result["status"] == "uncertain"
    assert result["result"]["reply"] == ASK_NAME
    assert result["confidence"] == 0.0
    assert database.names == []
    assert detector.calls == 0
    assert not (tmp_path / "Faces").exists()


def test_teaching_someone_already_known_under_another_name_is_refused(tmp_path):
    database = MemoryDatabase()
    database.add("Moaz", [1.0, 0.0, 0.0])
    feature = _enroller(tmp_path, ConstantDetector([1.0, 0.0, 0.0]), database)

    result = feature("face_teach", {"text": "احفظ الشخص ده اسمه كريم"})

    assert result["status"] == "uncertain"
    assert result["result"]["previous"] == "Moaz"
    assert "Moaz" in result["result"]["reply"]["ar"]
    assert "لأ، ده كريم" in result["result"]["reply"]["ar"]
    assert database.names == ["Moaz"]


def test_teaching_without_a_face_asks_the_user_to_move_closer(tmp_path):
    database = MemoryDatabase()
    feature = _enroller(tmp_path, ConstantDetector([1.0, 0.0, 0.0], faces=False), database)

    result = feature("face_teach", {"text": "احفظ الشخص ده اسمه كريم"})

    assert result["status"] == "uncertain"
    assert result["result"]["reply"] == NO_FACE
    assert result["result"]["samples"] == 0
    assert database.names == []


def test_correcting_a_wrong_name_adds_the_right_one(tmp_path):
    database = MemoryDatabase()
    database.add("Moaz", [1.0, 0.0, 0.0])
    # This face is closer to Moaz than to anyone else, so it is "recognised"
    # as Moaz until the correction adds the right samples.
    feature = _enroller(tmp_path, ConstantDetector([0.7, 0.714, 0.0]), database)

    result = feature("face_correct", {"text": "لأ ده كريم"})

    assert result["status"] == "ok"
    assert result["result"]["name"] == "كريم"
    assert result["result"]["previous"] == "Moaz"
    assert result["result"]["verified"] is True
    assert "صححت" in result["result"]["reply"]["ar"]
    assert database.names[-3:] == ["كريم", "كريم", "كريم"]
    assert (tmp_path / "Faces" / "كريم").is_dir()


def test_correction_without_a_name_asks_for_it(tmp_path):
    feature = _enroller(tmp_path, ConstantDetector([1.0, 0.0, 0.0]), MemoryDatabase())
    result = feature("face_correct", {"text": "لأ ده مش هو"})
    assert result["status"] == "uncertain"
    assert result["result"]["reply"] == ASK_NAME


def test_correction_relabels_a_folder_stored_under_the_wrong_name(tmp_path):
    database = MemoryDatabase()
    database.add("Moaz", [1.0, 0.0, 0.0])
    old = tmp_path / "Faces" / "Moaz"
    old.mkdir(parents=True)
    (old / "old.jpg").write_bytes(b"jpg")
    feature = _enroller(tmp_path, ConstantDetector([1.0, 0.0, 0.0]), database)

    result = feature("face_correct", {"text": "لأ ده كريم"})

    assert result["status"] == "ok"
    assert result["result"]["previous"] == "Moaz"
    assert result["result"]["relabeled"] is True
    assert result["result"]["verified"] is True
    assert not old.exists()
    archived = list((tmp_path / "Faces" / "_archive").iterdir())
    assert len(archived) == 1
    assert archived[0].name.startswith("Moaz_")
    assert (archived[0] / "old.jpg").is_file()
    assert "Moaz" not in database.names
    assert database.names.count("كريم") == 3


def test_correction_does_not_relabel_a_different_person(tmp_path):
    database = MemoryDatabase()
    database.add("Moaz", [1.0, 0.0, 0.0])
    feature = _enroller(tmp_path, ConstantDetector([0.0, 1.0, 0.0]), database)

    result = feature("face_correct", {"text": "لأ ده كريم"})

    assert result["result"]["relabeled"] is False
    assert result["result"]["previous"] == "Unknown"
    assert database.names.count("Moaz") == 1
    assert database.names.count("كريم") == 3


def test_correction_refuses_relabel_when_the_folder_is_mixed(tmp_path):
    database = MemoryDatabase()
    database.add("Moaz", [1.0, 0.0, 0.0])
    database.add("Moaz", [0.0, 1.0, 0.0])  # second photo is a different face
    old = tmp_path / "Faces" / "Moaz"
    old.mkdir(parents=True)
    (old / "a.jpg").write_bytes(b"jpg")
    (old / "b.jpg").write_bytes(b"jpg")
    feature = _enroller(tmp_path, ConstantDetector([1.0, 0.0, 0.0]), database)

    result = feature("face_correct", {"text": "لأ ده كريم"})

    assert result["result"]["relabeled"] is False
    assert old.is_dir()  # a mixed folder is never moved
    assert not (tmp_path / "Faces" / "_archive").exists()
    assert database.names.count("Moaz") == 2


def test_build_handler_registers_teach_and_correct_with_face():
    from dataclasses import replace

    base = VoiceConfig()
    cfg = base.with_overrides(
        features=replace(base.features, face_module=Path("missing-face-module"))
    )
    handler = build_handler(("face",), cfg=cfg)
    result = handler("face_teach", {"text": "اسمه كريم"})
    # The module is missing here, but the call reaches the enrollment adapter
    # (an error), not the generic "pending" stub.
    assert result["status"] == "error"
    assert result["status"] != "pending"
    assert handler("objects", {})["status"] == "pending"

