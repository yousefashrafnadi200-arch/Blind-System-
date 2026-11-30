"""Adapters that connect the voice pipeline to the other Blind-System modules.

Youssef's ``face-recognition`` and ``emotion`` modules stay untouched: each
adapter imports them from their own folder, builds the object once, and returns
the shared ``FeatureResult`` contract. Low confidence becomes ``uncertain`` —
the pipeline then says "not sure" instead of naming the wrong person.

The camera is opened only when a feature is actually called. Tests inject a
``frame_provider`` so no camera is needed.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, Callable

import numpy as np

from common.contract import FeatureResult, error, ok, uncertain

from .config import CONFIG, FeatureConfig, VoiceConfig

FrameProvider = Callable[[], np.ndarray]
ActionHandler = Callable[[str, dict[str, Any]], dict[str, Any]]

NOT_SURE = {"ar": "مش متأكد، ممكن تعيد؟", "en": "I'm not sure, could you repeat?"}


class FeatureError(RuntimeError):
    """The adapter cannot load its module, model or camera."""


def _add_to_path(directory: Path) -> None:
    """Make an independent repo module importable without copying its code.

    Both the module folder and its parent are added: ``face-recognition`` holds
    a differently named package, while ``emotion/`` *is* the ``emotion`` package.
    """
    for candidate in (Path(directory).resolve(), Path(directory).resolve().parent):
        path = str(candidate)
        if path not in sys.path:
            sys.path.insert(0, path)


def camera_frame(cfg: FeatureConfig) -> np.ndarray:
    """Grab one BGR frame from the default camera; raise :class:`FeatureError`."""
    try:
        import cv2
    except ImportError as exc:  # pragma: no cover - depends on the venv
        raise FeatureError("opencv-python is required for camera features") from exc

    backend = getattr(cv2, "CAP_DSHOW", 0)
    capture = cv2.VideoCapture(cfg.camera_index, backend)
    if not capture.isOpened():
        capture.release()
        raise FeatureError(f"camera {cfg.camera_index} is not available")
    try:
        success, frame = capture.read()
    finally:
        capture.release()
    if not success or frame is None:
        raise FeatureError("camera returned an empty frame")
    return np.asarray(frame)


class FaceFeature:
    """Identify the largest face in one frame via Youssef's FaceDatabase."""

    def __init__(
        self,
        cfg: FeatureConfig | None = None,
        frame_provider: FrameProvider | None = None,
        detector: Any = None,
        database: Any = None,
    ) -> None:
        self.cfg = cfg or CONFIG.features
        self._frame = frame_provider or (lambda: camera_frame(self.cfg))
        self._detector = detector
        self._database = database

    def load(self) -> "FaceFeature":
        """Import and build the modules once; later calls reuse the embeddings."""
        if self._database is not None:
            return self
        module = Path(self.cfg.face_module)
        if not module.exists():
            raise FeatureError(f"face-recognition module not found: {module}")
        _add_to_path(module)
        try:
            from face_recognition.database import FaceDatabase
            from face_recognition.detector import FaceDetector
        except ImportError as exc:
            raise FeatureError(f"cannot import face-recognition: {exc}") from exc
        self._detector = self._detector or FaceDetector(det_size=self.cfg.det_size)
        self._database = self._database or FaceDatabase(
            self.cfg.faces_dir,
            self._detector,
            threshold=self.cfg.face_threshold,
            margin=self.cfg.face_margin,
            cache_file=str(self.cfg.face_cache),
        )
        self.cfg.face_cache.parent.mkdir(parents=True, exist_ok=True)
        self._database.load()
        return self

    def close(self) -> None:
        """Nothing persistent to release; embeddings stay cached on disk."""

    def __call__(self, feature: str, payload: dict[str, Any]) -> FeatureResult:
        """Return name + cosine similarity, or 'not sure' for an unknown face."""
        try:
            self.load()
            frame = self._frame()
            faces = self._detector.detect(frame)
        except FeatureError as exc:
            return error(str(exc))
        except Exception as exc:  # noqa: BLE001 - third-party module boundary
            return error(f"face recognition failed: {exc}")

        if not faces:
            return uncertain(
                {"feature": "face", "faces": 0, "reply": NOT_SURE},
                0.0,
            )
        face = max(
            faces,
            key=lambda f: (f.bbox[2] - f.bbox[0]) * (f.bbox[3] - f.bbox[1]),
        )
        name, similarity = self._database.recognize(face)
        positive = name != "Unknown" and similarity >= self.cfg.face_threshold
        reply = (
            {"ar": f"ده {name}", "en": f"This is {name}."}
            if positive
            else NOT_SURE
        )
        result = {
            "feature": "face",
            "name": name,
            "similarity": round(float(similarity), 4),
            "faces": len(faces),
            "reply": reply,
        }
        return ok(result, float(similarity)) if positive else uncertain(result, float(similarity))


class EmotionFeature:
    """Classify the dominant emotion via Youssef's HSEmotion ONNX backend."""

    def __init__(
        self,
        cfg: FeatureConfig | None = None,
        frame_provider: FrameProvider | None = None,
        detector: Any = None,
    ) -> None:
        self.cfg = cfg or CONFIG.features
        self._frame = frame_provider or (lambda: camera_frame(self.cfg))
        self._detector = detector

    def load(self) -> "EmotionFeature":
        if self._detector is not None:
            return self
        module = Path(self.cfg.emotion_module)
        if not module.exists():
            raise FeatureError(f"emotion module not found: {module}")
        if not self.cfg.emotion_model.exists():
            raise FeatureError(
                f"emotion model not found: {self.cfg.emotion_model}. "
                "Download enet_b0_8_best_vgaf.onnx (see emotion/README.md)."
            )
        _add_to_path(module)
        try:
            from emotion.detector import EmotionDetector, OnnxEmotionBackend
        except ImportError as exc:
            raise FeatureError(f"cannot import emotion module: {exc}") from exc
        self._detector = EmotionDetector(
            backend=OnnxEmotionBackend(
                str(self.cfg.emotion_model), det_size=self.cfg.det_size
            )
        )
        return self

    def close(self) -> None:
        """The ONNX session is released when the object is garbage-collected."""

    def __call__(self, feature: str, payload: dict[str, Any]) -> FeatureResult:
        try:
            self.load()
            label = self._detector.detect(self._frame(), arabic=True)
        except FeatureError as exc:
            return error(str(exc))
        except Exception as exc:  # noqa: BLE001 - third-party module boundary
            return error(f"emotion detection failed: {exc}")

        valid = label not in ("no face", "unknown", "unavailable", "مش معروف", "مفيش وش", "غير متاح")
        result = {
            "feature": "emotion",
            "emotion": label,
            "reply": {"ar": f"Translated: {label}", "en": f"Emotion: {label}"}
            if valid
            else NOT_SURE,
            # The module's API returns only a label, not a probability.
            "confidence_source": "label",
        }
        return ok(result, 1.0) if valid else uncertain(result, 0.0)


def build_handler(
    features: tuple[str, ...] = ("face", "emotion"),
    cfg: VoiceConfig | None = None,
    frame_provider: FrameProvider | None = None,
    adapters: dict[str, Callable[[str, dict[str, Any]], FeatureResult]] | None = None,
) -> ActionHandler:
    """Build a pipeline handler that dispatches a feature id to its adapter.

    Unknown features stay 'pending' instead of raising, so adding a new module
    never breaks an existing command.
    """
    cfg = cfg or CONFIG
    registry: dict[str, Callable[[str, dict[str, Any]], FeatureResult]] = dict(adapters or {})
    if "face" in features and "face" not in registry:
        registry["face"] = FaceFeature(cfg.features, frame_provider)
    if "emotion" in features and "emotion" not in registry:
        registry["emotion"] = EmotionFeature(cfg.features, frame_provider)

    def handler(feature: str, payload: dict[str, Any]) -> dict[str, Any]:
        adapter = registry.get(feature)
        if adapter is None:
            return {
                "feature": feature,
                "status": "pending",
                "detail": "feature module not wired yet",
            }
        return adapter(feature, payload)

    return handler
