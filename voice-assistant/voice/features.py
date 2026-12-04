"""Adapters that connect the voice pipeline to the other Blind-System modules.

Youssef's ``face-recognition`` and ``emotion`` modules stay untouched: each
adapter imports them from their own folder, builds the object once, and returns
the shared ``FeatureResult`` contract. Low confidence becomes ``uncertain`` —
the pipeline then says "not sure" instead of naming the wrong person.

Two extra face features implement user feedback:

* ``face_teach`` — "remember this person, his name is Karim": capture a few
  frames, average their embeddings, write JPEGs under ``Faces/<name>/`` and
  update the database cache.
* ``face_correct`` — "no, this is Karim": add new samples for the right name
  and report the guess that was corrected.

The camera is opened only when a feature is actually called. Tests inject a
``frame_provider`` so no camera is needed.
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
import time
from pathlib import Path
from typing import Any, Callable

import numpy as np

from common.contract import FeatureResult, error, ok, uncertain

from .config import CONFIG, FeatureConfig, VoiceConfig
from .enrollment import extract_name, folder_name

FrameProvider = Callable[[], np.ndarray]
FramesProvider = Callable[[int], list[np.ndarray]]
ActionHandler = Callable[[str, dict[str, Any]], dict[str, Any]]

NOT_SURE = {"ar": "مش متأكد، ممكن تعيد؟", "en": "I'm not sure, could you repeat?"}
ASK_NAME = {
    "ar": "مين الشخص ده؟ قول الاسم في نفس الجملة. مثلا: احفظ الشخص ده اسمه كريم.",
    "en": "Who is it? Say the name in the same sentence. "
    "For example: remember this person, his name is Karim.",
}
NO_FACE = {
    "ar": "مش شايف وش واضح. قرّب الشخص من الكاميرا واستنى ثانية.",
    "en": "I cannot see a clear face. Move the person closer to the camera.",
}

# The emotion module speaks English labels internally. Both languages are
# produced here, so the Arabic reply never contains an English word.
EMOTION_WORDS: dict[str, tuple[str, str]] = {
    "Anger": ("غضبان", "angry"),
    "Contempt": ("مستخف", "contemptuous"),
    "Disgust": ("مقرف", "disgusted"),
    "Fear": ("خايف", "afraid"),
    "Happiness": ("فرحان", "happy"),
    "Neutral": ("طبيعي", "neutral"),
    "Sadness": ("زعلان", "sad"),
    "Surprise": ("مندهش", "surprised"),
}
# Reverse map, so a backend that already returns Arabic ("فرحان") still works.
_AR_TO_LABEL = {arabic: label for label, (arabic, _) in EMOTION_WORDS.items()}
EMPTY_EMOTIONS = frozenset(
    {"no face", "unknown", "unavailable", "مش معروف", "مفيش وش", "غير متاح"}
)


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
    return camera_frames(cfg, 1, warmup=0)[0]


def camera_frames(cfg: FeatureConfig, count: int = 5, warmup: int | None = None) -> list[np.ndarray]:
    """Grab several BGR frames in one camera session (used for enrollment).

    Opening the camera costs ~0.5 s, so reading five frames in one session is
    much faster than calling :func:`camera_frame` five times. The first frames
    of many webcams are dark; ``warmup`` of them are read and discarded.
    """
    try:
        import cv2
    except ImportError as exc:  # pragma: no cover - depends on the venv
        raise FeatureError("opencv-python is required for camera features") from exc

    wanted = max(1, int(count))
    skip = cfg.enroll_warmup_frames if warmup is None else max(0, int(warmup))
    backend = getattr(cv2, "CAP_DSHOW", 0)
    capture = cv2.VideoCapture(cfg.camera_index, backend)
    if not capture.isOpened():
        capture.release()
        raise FeatureError(f"camera {cfg.camera_index} is not available")
    frames: list[np.ndarray] = []
    try:
        for _ in range(skip):
            capture.read()
        for _ in range(wanted):
            success, frame = capture.read()
            if success and frame is not None:
                frames.append(np.asarray(frame))
    finally:
        capture.release()
    if not frames:
        raise FeatureError("camera returned an empty frame")
    return frames


def _largest_face(faces: list[Any]) -> Any | None:
    if not faces:
        return None
    return max(
        faces,
        key=lambda f: (f.bbox[2] - f.bbox[0]) * (f.bbox[3] - f.bbox[1]),
    )


def _unit(vector: Any) -> np.ndarray:
    """Normalize an embedding so cosine similarity is a dot product."""
    array = np.asarray(vector, dtype=np.float32).ravel()
    return array / max(float(np.linalg.norm(array)), 1e-12)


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

    # -- lifecycle --------------------------------------------------------- #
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

    # -- helpers shared with enrollment ------------------------------------ #
    @property
    def detector(self) -> Any:
        return self._detector

    @property
    def database(self) -> Any:
        if self._database is None:
            self.load()
        return self._database

    def embedding(self, frame: np.ndarray) -> tuple[Any, np.ndarray] | None:
        """Return ``(face, embedding)`` for the largest face, or ``None``."""
        face = _largest_face(self.detector.detect(frame))
        if face is None:
            return None
        vector = getattr(face, "embedding", None)
        if vector is None:
            return None
        return face, np.asarray(vector, dtype=np.float32)

    # -- feature call ------------------------------------------------------ #
    def __call__(self, feature: str, payload: dict[str, Any]) -> FeatureResult:
        """Return name + cosine similarity, or 'not sure' for an unknown face."""
        try:
            self.load()
            frame = self._frame()
            faces = self.detector.detect(frame)
        except FeatureError as exc:
            return error(str(exc))
        except Exception as exc:  # noqa: BLE001 - third-party module boundary
            return error(f"face recognition failed: {exc}")

        if not faces:
            return uncertain(
                {"feature": "face", "faces": 0, "reply": NOT_SURE},
                0.0,
            )
        face = _largest_face(faces)
        name, similarity = self.database.recognize(face)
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


class FaceEnrollmentFeature:
    """Add a person from the camera, or correct a wrong name.

    The conversation is one utterance, so the name must be spoken in the same
    sentence ("احفظ الشخص ده اسمه كريم" / "no, this is Karim"). Without a name
    the adapter asks for it and changes nothing.
    """

    def __init__(
        self,
        face: FaceFeature,
        cfg: FeatureConfig | None = None,
        frames_provider: FramesProvider | None = None,
    ) -> None:
        self.face = face
        self.cfg = cfg or face.cfg
        self._frames = frames_provider or (
            lambda count: camera_frames(self.cfg, count)
        )

    def load(self) -> "FaceEnrollmentFeature":
        self.face.load()
        return self

    def close(self) -> None:
        """Images and cache are already on disk; nothing to release."""

    # -- feature call ------------------------------------------------------ #
    def __call__(self, feature: str, payload: dict[str, Any]) -> FeatureResult:
        correct = feature == "face_correct"
        spoken = str((payload or {}).get("text") or "")
        name = extract_name(spoken)
        if name is None:
            return uncertain(
                {"feature": feature, "reason": "no name", "reply": ASK_NAME},
                0.0,
            )
        try:
            display_name = folder_name(name)
        except ValueError:
            return uncertain(
                {"feature": feature, "reason": "invalid name", "reply": ASK_NAME},
                0.0,
            )

        try:
            self.face.load()
            frames = list(self._frames(self.cfg.enroll_frames))
        except FeatureError as exc:
            return error(str(exc))
        except Exception as exc:  # noqa: BLE001 - camera/third-party boundary
            return error(f"camera frame failed: {exc}")

        samples: list[np.ndarray] = []
        used: list[np.ndarray] = []
        for frame in frames:
            found = self.face.embedding(frame)
            if found is None:
                continue
            samples.append(found[1])
            used.append(frame)
        if len(samples) < self.cfg.enroll_min_samples:
            return uncertain(
                {
                    "feature": feature,
                    "name": display_name,
                    "samples": len(samples),
                    "reply": NO_FACE,
                },
                0.0,
            )

        mean = _unit(np.mean(np.vstack([_unit(s) for s in samples]), axis=0))
        previous, similarity = self.face.database.recognize(mean)
        similarity = float(similarity)
        known = previous != "Unknown" and similarity >= self.cfg.face_threshold

        if not correct and known and previous != display_name:
            return uncertain(
                {
                    "feature": feature,
                    "name": display_name,
                    "previous": previous,
                    "similarity": round(similarity, 4),
                    "reply": {
                        "ar": f"الشخص ده باين إنه {previous}. لو مش هو، قول: "
                        f"لأ، ده {display_name}.",
                        "en": f"This looks like {previous}. If that is wrong, say: "
                        f"no, this is {display_name}.",
                    },
                },
                similarity,
            )

        relabel = correct and known and previous != display_name and self._same_face(
            previous, mean
        )

        try:
            saved = self._save(display_name, used)
        except Exception as exc:  # noqa: BLE001 - disk boundary
            return error(f"cannot save face images: {exc}")
        if saved == 0:
            return error("cannot write face images to Faces/")

        relabeled = False
        if relabel:
            relabeled = self._relabel(previous, display_name)
            if relabeled:
                self._drop_embeddings(previous)
        self._remember(display_name, samples)
        verified_name, verified_score = self.face.database.recognize(mean)
        verified = verified_name == display_name

        if correct and known and previous != display_name:
            reply = {
                "ar": f"تمام، صححت. ده {display_name} مش {previous}.",
                "en": f"Okay, corrected. This is {display_name}, not {previous}.",
            }
        elif known and previous == display_name:
            reply = {
                "ar": f"تمام، ضفت صورة كمان لـ{display_name}.",
                "en": f"Okay, I added another picture of {display_name}.",
            }
        else:
            reply = {
                "ar": f"تمام، حفظت {display_name}.",
                "en": f"Okay, I saved {display_name}.",
            }
        if not verified:
            reply = {
                "ar": f"حفظت صورة {display_name}، بس لسه مش متأكد إنه هو. "
                "جرب تقولي مين قدامي تاني.",
                "en": f"I saved {display_name}, but I am not sure yet. "
                "Ask me again who is in front of you.",
            }

        result = {
            "feature": feature,
            "name": display_name,
            "samples": len(samples),
            "images": saved,
            "previous": previous,
            "verified": verified,
            "relabeled": relabeled,
            "similarity": round(float(verified_score), 4),
            "confidence_source": "frames",
            "reply": reply,
        }
        confidence = min(1.0, len(samples) / max(1, self.cfg.enroll_frames))
        return ok(result, confidence) if verified else uncertain(result, confidence)

    # -- persistence ------------------------------------------------------- #
    def _same_face(self, previous: str, mean: np.ndarray) -> bool:
        """True when most stored embeddings of ``previous`` are this same face.

        A folder is relabelled only in that case, so a real different person's
        photos are never touched by a single "no, this is X".
        """
        database = self.face.database
        if not all(hasattr(database, attr) for attr in ("embeddings", "names")):
            return False
        vectors = [
            np.asarray(vector, dtype=np.float32)
            for name, vector in zip(database.names, database.embeddings)
            if name == previous
        ]
        if not vectors:
            return False
        similarities = [float(_unit(vector) @ mean) for vector in vectors]
        matching = sum(score >= self.cfg.relabel_min_similarity for score in similarities)
        return matching / len(similarities) >= self.cfg.relabel_min_fraction

    def _relabel(self, previous: str, name: str) -> bool:
        """Move the wrongly named folder to ``Faces/_archive`` (never delete)."""
        faces_dir = Path(self.cfg.faces_dir)
        old = faces_dir / previous
        target = faces_dir / "_archive" / f"{previous}_{int(time.time() * 1000)}"
        if not old.is_dir() or old.resolve() == (faces_dir / name).resolve():
            return False
        try:
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(str(old), str(target))
        except OSError:
            return False
        return True

    def _drop_embeddings(self, previous: str) -> None:
        """Forget the archived folder's rows in the in-memory database."""
        database = self.face.database
        if not all(hasattr(database, attr) for attr in ("embeddings", "names", "_build_matrix")):
            return
        keep = [index for index, name in enumerate(database.names) if name != previous]
        database.embeddings = [database.embeddings[index] for index in keep]
        database.names = [database.names[index] for index in keep]
        database._build_matrix()

    def _save(self, name: str, frames: list[np.ndarray]) -> int:
        """Write the captured frames as JPEGs under ``Faces/<name>/``."""
        import cv2

        folder = Path(self.cfg.faces_dir) / name
        folder.mkdir(parents=True, exist_ok=True)
        stamp = int(time.time() * 1000)
        written = 0
        for index, frame in enumerate(frames):
            success, buffer = cv2.imencode(".jpg", frame)
            if not success:
                continue
            path = folder / f"{stamp}_{index}.jpg"
            path.write_bytes(buffer.tobytes())
            written += 1
        return written

    def _remember(self, name: str, samples: list[np.ndarray]) -> None:
        """Append the new embeddings and refresh the on-disk cache.

        ``FaceDatabase`` keeps ``embeddings``/``names`` and rebuilds a cosine
        matrix from them. Using those attributes avoids re-embedding every
        existing photo (seconds on CPU); a database that does not expose them
        falls back to a full ``load()``.
        """
        database = self.face.database
        required = ("embeddings", "names", "_build_matrix", "_save_cache", "_signature")
        if not all(hasattr(database, attr) for attr in required):
            database.load()
            return
        try:
            database.embeddings.extend(np.asarray(sample, dtype=np.float32) for sample in samples)
            database.names.extend([name] * len(samples))
            database._build_matrix()
            database._save_cache(database._signature())
        except Exception:  # noqa: BLE001 - cache is an optimisation, not data
            database.load()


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
            label = str(self._detector.detect(self._frame(), arabic=False))
        except FeatureError as exc:
            return error(str(exc))
        except Exception as exc:  # noqa: BLE001 - third-party module boundary
            return error(f"emotion detection failed: {exc}")

        canonical = _AR_TO_LABEL.get(label, label)
        valid = canonical.strip().casefold() not in EMPTY_EMOTIONS and label.strip() not in EMPTY_EMOTIONS
        arabic_word, english_word = EMOTION_WORDS.get(
            canonical, (label, label)
        )
        result = {
            "feature": "emotion",
            "emotion": canonical,
            "emotion_ar": arabic_word,
            "reply": {
                "ar": f"وشك بيقول إنك {arabic_word}.",
                "en": f"You look {english_word}.",
            }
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
    frames_provider: FramesProvider | None = None,
    adapters: dict[str, Callable[[str, dict[str, Any]], FeatureResult]] | None = None,
) -> ActionHandler:
    """Build a pipeline handler that dispatches a feature id to its adapter.

    Face identification, teaching and correction share one ``FaceFeature``, so
    InsightFace and the embeddings matrix are loaded once. Unknown features stay
    'pending' instead of raising, so adding a new module never breaks an
    existing command.
    """
    cfg = cfg or CONFIG
    registry: dict[str, Callable[[str, dict[str, Any]], FeatureResult]] = dict(adapters or {})
    wanted = set(features)
    if wanted & {"face", "face_teach", "face_correct"} and "face" not in registry:
        face = FaceFeature(cfg.features, frame_provider)
        registry.setdefault("face", face)
        enroll = FaceEnrollmentFeature(face, cfg.features, frames_provider)
        registry.setdefault("face_teach", enroll)
        registry.setdefault("face_correct", enroll)
    if "emotion" in wanted and "emotion" not in registry:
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


# --------------------------------------------------------------------------- #
# CLI: test the adapters on saved images when no camera is available
# --------------------------------------------------------------------------- #
def _read_image(path: str) -> np.ndarray:
    """Read an image from a Unicode path (cv2.imread fails on Arabic names)."""
    import cv2

    data = np.fromfile(path, dtype=np.uint8)
    image = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if image is None:
        raise FeatureError(f"cannot read image: {path}")
    return image


def main(argv: list[str] | None = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    parser = argparse.ArgumentParser(description="Run the face/emotion adapters on image files.")
    parser.add_argument("command", choices=("identify", "emotion", "enroll", "correct"))
    parser.add_argument("--image", action="append", default=[], help="image path (repeatable)")
    parser.add_argument("--name", default="", help="person name for enroll/correct")
    parser.add_argument("--text", default=None, help="spoken sentence (tests the name parser)")
    parser.add_argument("--faces-dir", default=None, help="override Faces/ (never edit real data)")
    parser.add_argument("--cache", default=None, help="override embedding cache path")
    parser.add_argument("--face-module", default=None, help="override face-recognition module path")
    parser.add_argument("--emotion-module", default=None, help="override emotion module path")
    args = parser.parse_args(argv)

    if not args.image:
        parser.error("at least one --image is required")

    try:
        images = [_read_image(path) for path in args.image]
    except FeatureError as exc:
        print(f"error: {exc}")
        return 2

    from dataclasses import replace

    cfg = CONFIG
    overrides: dict[str, Any] = {}
    if args.faces_dir:
        overrides["faces_dir"] = Path(args.faces_dir)
    if args.cache:
        overrides["face_cache"] = Path(args.cache)
    if args.face_module:
        overrides["face_module"] = Path(args.face_module)
    if args.emotion_module:
        overrides["emotion_module"] = Path(args.emotion_module)
    if overrides:
        cfg = cfg.with_overrides(features=replace(cfg.features, **overrides))

    frame = images[0]
    face = FaceFeature(cfg.features, frame_provider=lambda: frame)

    if args.command == "identify":
        result = face("face", {})
    elif args.command == "emotion":
        feature = EmotionFeature(cfg.features, frame_provider=lambda: frame)
        result = feature("emotion", {})
    else:
        if args.command == "enroll" and not args.name:
            parser.error("--name is required for enroll")
        text = args.text or f"اسمه {args.name}"
        frames = images if len(images) > 1 else images * cfg.features.enroll_frames
        adapter = FaceEnrollmentFeature(
            face, cfg.features, frames_provider=lambda count: frames[:count]
        )
        result = adapter(
            "face_correct" if args.command == "correct" else "face_teach",
            {"text": text, "intent": args.command},
        )

    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0 if result["status"] != "error" else 1


if __name__ == "__main__":
    raise SystemExit(main())
