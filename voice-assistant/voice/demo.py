"""One-command demo and wake-word calibration for the voice assistant.

Three modes:

* ``--wake-check``   listen on the mic and print the live wake score every
  second, so a missed "Hey Vision" can be diagnosed instead of guessed.
* ``--calibrate N``  record N real wake phrases, score them and the same-speaker
  negatives, then suggest a safe threshold with a worked command to use.
* ``--all``          run every feature in one go (identify, emotion, teach,
  correct, pending stubs, cancel, negatives) on saved images with a throw-away
  ``Faces/`` folder. Nothing is written into Youssef's data and no camera is
  needed, so the whole pipeline can be shown on a laptop or in a report.

Nothing here changes ``face-recognition/`` or ``emotion/``: the adapters are
imported exactly as the real pipeline imports them.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import time
from dataclasses import replace
from pathlib import Path
from typing import Any, Sequence

from common.contract import FeatureResult
from .config import CONFIG, VoiceConfig
from .intents import IntentMatcher
from .pipeline import BlindAidPipeline

# A margin that keeps the suggested threshold away from both distributions.
_MARGIN = 0.02


def _say(*parts: Any) -> None:
    print(*parts, flush=True)


def suggest_threshold(positives: Sequence[float], negatives: Sequence[float]) -> float | None:
    """Return a threshold between the worst positive and the best negative.

    ``None`` means the two score distributions overlap, in which case lowering
    the threshold would also accept ordinary speech: more data/retraining is
    needed instead.
    """
    if not positives:
        return None
    worst_positive = min(float(score) for score in positives)
    best_negative = max((float(score) for score in negatives), default=0.0)
    if worst_positive - best_negative < 2 * _MARGIN:
        return None
    middle = (worst_positive + best_negative) / 2.0
    return round(min(max(middle, best_negative + _MARGIN), worst_positive - _MARGIN), 3)


# --------------------------------------------------------------------------- #
# Wake diagnosis
# --------------------------------------------------------------------------- #
def _phrase_verifier() -> Any:
    """Build the same STT confirmation the live pipeline uses."""
    from .intents import normalize
    from .stt import WhisperSTT

    stt = WhisperSTT()

    def verify(audio: Any) -> bool:
        result = stt.transcribe(audio, CONFIG.audio.sample_rate, "en")
        payload = result["result"] if isinstance(result["result"], dict) else {}
        return "heyvision" in normalize(str(payload.get("text") or "")).replace(" ", "")

    return verify


def wake_check(threshold: float, seconds: float | None) -> int:
    """Print rolling wake scores while the user says the phrase."""
    from .audio import MicSource
    from .wake import WakeWordDetector

    detector = WakeWordDetector(threshold=threshold, verifier=_phrase_verifier()).load()
    source = MicSource(CONFIG.audio)
    frames = source.frames()
    started = time.monotonic()
    last_report = started
    window_max = 0.0
    global_max = 0.0
    triggers = 0
    _say(f"Listening for {CONFIG.wake.phrase!r}. Say it now. Ctrl+C to stop.")
    try:
        while True:
            frame = next(frames)
            fired = detector.detect(frame)
            score = detector._last_score
            window_max = max(window_max, score)
            global_max = max(global_max, score)
            now = time.monotonic()
            if fired:
                triggers += 1
                _say(f"  *** WAKE at {now - started:.2f}s (score={score:.4f})")
            if seconds is not None and now - started >= seconds:
                break
            if now - last_report >= 1.0:
                sustain = detector.sustain
                _say(
                    f"  {now - started:5.1f}s  max={window_max:.4f}  "
                    f"raw@0.99={'YES' if window_max >= 0.99 else 'no':3s}  "
                    f"confirmed({sustain}x)={'YES' if window_max >= threshold else 'no':3s}"
                )
                window_max = 0.0
                last_report = now
    except (KeyboardInterrupt, StopIteration):
        pass
    finally:
        source.close()
        detector.close()
    _say(
        f"\nglobal max={global_max:.4f}, confirmed wake events={triggers}, "
        f"single-frame threshold=0.99, sustained frames={detector.sustain}"
    )
    if global_max < 0.99:
        _say(
            "If the phrase was spoken but the score never reached 0.99, the fix is "
            "either a lower threshold (only after --calibrate) or more recordings "
            "of your voice with voice.wake --record."
        )
    return 0


def _score_file(detector: Any, path: Path) -> dict[str, Any]:
    result: FeatureResult = detector.process_file(path, threshold=0.0)
    payload = result["result"] if isinstance(result["result"], dict) else {}
    return payload


def calibrate(count: int, seconds: float) -> int:
    """Record real positives, score negatives, and suggest a safe threshold."""
    from .audio import MicSource, record_seconds, save_wav
    from .wake import WakeWordDetector

    detector = WakeWordDetector(threshold=0.0).load()
    source = MicSource(CONFIG.audio)
    frames = source.frames()
    directory = Path(CONFIG.wake.cache_dir) / "calibration"
    directory.mkdir(parents=True, exist_ok=True)
    positives: list[float] = []
    try:
        for index in range(1, count + 1):
            input(f"  [{index}/{count}] press Enter, then say {CONFIG.wake.phrase!r}: ")
            time.sleep(0.4)
            utterance = record_seconds(source, seconds, frames=frames)
            path = save_wav(directory / f"positive_{index:02d}.wav", utterance.audio, utterance.sample_rate)
            payload = _score_file(detector, path)
            score = float(payload.get("score") or 0.0)
            positives.append(score)
            _say(
                f"    score={score:.4f}  sustained={payload.get('sustained_detected')}  "
                f"({utterance.duration_s:.2f}s, peak rms={utterance.peak_rms:.4f})"
            )
    except KeyboardInterrupt:
        _say("\nstopped")
    finally:
        source.close()

    negatives: list[float] = []
    negative_dir = Path(CONFIG.wake.negative_dir)
    for path in sorted(negative_dir.glob("*.wav")):
        negatives.append(float(_score_file(detector, path).get("score") or 0.0))
    detector.close()

    _say(
        f"\npositives ({len(positives)}): "
        + ", ".join(f"{score:.4f}" for score in positives)
    )
    _say(
        f"same-speaker negatives ({len(negatives)}): "
        + ", ".join(f"{score:.4f}" for score in negatives)
    )
    suggestion = suggest_threshold(positives, negatives)
    if suggestion is None:
        _say(
            "\nThe worst positive does not beat the best negative. Do NOT lower the "
            "threshold: record more phrases and same-speaker negatives first."
        )
    else:
        _say(
            f"\nSuggested threshold: {suggestion:.3f}  "
            f"(worst positive={min(positives):.4f}, best negative={max(negatives, default=0.0):.4f})"
        )
        _say(
            "Try it with:\n"
            f"  python -m voice.pipeline --mic --features face,emotion "
            f"--wake-threshold {suggestion:.3f} --seconds 15 --no-speak"
        )
    return 0


# --------------------------------------------------------------------------- #
# Full feature demo on saved images
# --------------------------------------------------------------------------- #
def _read_image(path: Path) -> Any:
    import cv2
    import numpy as np

    raw = Path(path).read_bytes()
    array = np.frombuffer(raw, dtype=np.uint8)
    image = cv2.imdecode(array, cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"cannot decode image: {path}")
    return image


def _first_image(directory: Path) -> Path:
    for pattern in ("*.jpeg", "*.jpg", "*.png"):
        found = sorted(directory.glob(pattern))
        if found:
            return found[0]
    raise FileNotFoundError(f"no image in {directory}")


def _summarise(result: FeatureResult) -> dict[str, Any]:
    payload = result["result"] if isinstance(result["result"], dict) else {}
    action = payload.get("action")
    detail: dict[str, Any] = {}
    if isinstance(action, dict):
        inner = action.get("result")
        if isinstance(inner, dict):
            detail = inner
        elif action.get("status") == "pending":
            detail = {"status": "pending", "detail": action.get("detail")}
    interesting = (
        "intent", "feature", "name", "previous", "samples", "images", "verified",
        "relabeled", "emotion", "emotion_ar", "similarity", "status", "detail",
    )
    summary = {
        "status": result["status"],
        "confidence": round(float(result["confidence"]), 4),
        "reply": payload.get("reply"),
    }
    for key in interesting:
        value = payload.get(key)
        if value is None:
            value = detail.get(key)
        if value is not None:
            summary[key] = value
    return summary


def _prepare_scratch(faces_source: Path | None, face_module: Path | None,
                     emotion_module: Path | None, people: Sequence[str]) -> tuple[VoiceConfig, Path, Path]:
    """Copy a few identity folders to a temp dir so nothing writes to real data."""
    src = Path(faces_source or CONFIG.features.faces_dir)
    tmp = Path(os.environ.get("TEMP") or os.environ.get("TMP") or ".") / "voice_demo"
    if tmp.exists():
        shutil.rmtree(tmp)
    (tmp / "Faces").mkdir(parents=True)
    for person in people:
        folder = src / person
        if folder.is_dir():
            shutil.copytree(folder, tmp / "Faces" / person)
    _say(f"scratch folder: {tmp}  (Youssef's Faces/ is never modified)")

    overrides: dict[str, Any] = {"faces_dir": tmp / "Faces", "face_cache": tmp / "cache.npz"}
    if face_module is not None:
        overrides["face_module"] = face_module
    if emotion_module is not None:
        overrides["emotion_module"] = emotion_module
    return CONFIG.with_overrides(features=replace(CONFIG.features, **overrides)), tmp, src


def run_all(language: str | None, face_module: Path | None, emotion_module: Path | None,
            faces_source: Path | None) -> int:
    """Run every feature once, in one process, on throw-away copies of the data."""
    from .features import EmotionFeature, FaceEnrollmentFeature, FaceFeature

    cfg, tmp, src = _prepare_scratch(faces_source, face_module, emotion_module, ("Moaz",))
    cfg = cfg.with_overrides(pipeline=replace(cfg.pipeline, speak_replies=False))

    moaz_image = _read_image(_first_image(src / "Moaz"))
    yousef_image = _read_image(_first_image(src / "Yousef"))
    face = FaceFeature(cfg.features, frame_provider=lambda: yousef_image)
    enroll = FaceEnrollmentFeature(
        face, cfg.features, frames_provider=lambda count: [yousef_image] * min(count, 5)
    )
    emotion = EmotionFeature(cfg.features, frame_provider=lambda: moaz_image)
    adapters = {
        "face": face,
        "face_teach": enroll,
        "face_correct": enroll,
        "emotion": emotion,
    }

    def handler(feature: str, payload: dict[str, Any]) -> dict[str, Any]:
        adapter = adapters.get(feature)
        if adapter is None:
            return {"feature": feature, "status": "pending", "detail": "feature module not wired yet"}
        return adapter(feature, payload)

    pipeline = BlindAidPipeline(
        cfg=cfg,
        wake=object(),  # this demo uses --text, so no mic and no wake model
        stt=object(),
        tts=object(),
        intents=IntentMatcher(),
        handler=handler,
    )

    scenarios: list[tuple[str, str]] = [
        ("face: unknown face (never guessed)", "who is this"),
        ("face: known Moaz", "who is in front of me"),
        ("emotion: Moaz image", "how do I look"),
        ("teach: new person named Karim", "احفظ الشخص ده اسمه كريم"),
        ("face: the person just taught", "who is this"),
        ("correct: fix the name to Yousef", "لأ، ده يوسف"),
        ("face: after correction", "who is this"),
        ("teach: no name in the sentence", "احفظ الشخص ده"),
        ("cancel: control intent", "الغاء"),
        ("negative: out of vocabulary", "open the door"),
        ("stub: object detection not wired", "what objects are around me"),
    ]
    for index, (label, text) in enumerate(scenarios, start=1):
        face._frame = (lambda: moaz_image) if index == 2 else (lambda: yousef_image)
        _say(f"\n[{index:02d}/{len(scenarios)}] {label}")
        _say(f"    you say: {text!r}")
        result = pipeline.process_text(text, language=language, speak=False)
        _say(json.dumps(_summarise(result), ensure_ascii=False))

    _say("\n[intent-only examples - no feature is called, no data is written]")
    matcher = IntentMatcher()
    for text in (
        "احفظ الشخص ده اسمه محمد علي",
        "احفض الشخص ده اسمه كريم",  # one ASR typo in the cue
        "no, this is Karim",
        "ده مش الشخص ده كريم",
        "what do you need",  # assistant's own reply -> rejected
    ):
        match = matcher.match(text)
        payload = match["result"] if isinstance(match["result"], dict) else {}
        _say(
            f"    {text!r:44s} -> {match['status']:9s} "
            f"{str(payload.get('intent')):16s} {payload.get('match')}"
        )

    _say(f"\nscratch images and cache: {tmp}")
    return 0


# --------------------------------------------------------------------------- #
# Live demo: real mic + wake word + STT + camera
# --------------------------------------------------------------------------- #
def _live_summary(result: FeatureResult) -> dict[str, Any]:
    payload = result["result"] if isinstance(result["result"], dict) else {}
    summary = _summarise(result)
    for key in ("stage", "text", "statuses", "attempts", "recording", "confidence_parts", "candidates"):
        if key in payload:
            summary[key] = payload[key]
    stt = payload.get("stt")
    if isinstance(stt, dict):
        summary["heard"] = stt.get("text")
        summary["stt_s"] = stt.get("latency_s")
    return summary


def run_live(wake_threshold: float, wake_timeout: float, feature_timeout: float,
             commands: int, speak: bool, language: str | None,
             face_module: Path | None, emotion_module: Path | None,
             faces_source: Path | None) -> int:
    """Wake → record → STT → intent → real camera feature → TTS, printed per stage."""
    from .features import build_handler
    from .orchestration import Orchestrator

    # Yousef is the only seeded identity, so Moaz is a *new* person in this
    # scratch DB: the teach -> identify -> correct -> identify sequence works
    # on the user's own face without touching Youssef's real Faces/.
    cfg, tmp, _ = _prepare_scratch(faces_source, face_module, emotion_module, ("Yousef",))
    cfg = cfg.with_overrides(
        wake=replace(cfg.wake, threshold=wake_threshold),
        pipeline=replace(cfg.pipeline, speak_replies=speak, language=language),
    )
    handler = build_handler(("face", "face_teach", "face_correct", "emotion"), cfg)
    pipeline = BlindAidPipeline(
        cfg=cfg,
        handler=handler,
        orchestrator=Orchestrator(timeout_s=feature_timeout),
    )
    pipeline.preload()
    _say("LIVE demo ready. Suggested commands, one per wake word:")
    for text in (
        "who is in front of me",      # Moaz is new in the scratch DB -> not sure
        "how do I look",              # real camera -> emotion label
        "احفظ الشخص ده اسمه كريم",    # teach your face as a new person
        "who is this",                # -> كريم
        "لأ،ده معاذ",                 # correct the name
        "who is this",                # -> معاذ
        "الغاء",                      # control intent
    ):
        _say(f"    {text}")
    _say(f"threshold={wake_threshold}, sustain={cfg.wake.wake_sustain_frames} frames, "
         f"feature timeout={feature_timeout}s, replies spoken={speak}")
    _say("Ctrl+C to stop.\n")

    done = 0
    try:
        while commands <= 0 or done < commands:
            done += 1
            _say(f"--- command {done} ---")
            result = pipeline.run_once(timeout_s=wake_timeout)
            payload = result["result"] if isinstance(result["result"], dict) else {}
            _say(json.dumps(_live_summary(result), ensure_ascii=False, indent=2))
            if payload.get("stage") == "wake" and result["status"] == "error":
                _say("Wake timed out. Check --wake-check / --calibrate, or raise --wake-timeout.")
    except KeyboardInterrupt:
        _say("\nstopped")
    finally:
        pipeline.close()
    _say(f"\nscratch data: {tmp}")
    return 0


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def main(argv: list[str] | None = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    parser = argparse.ArgumentParser(description="Wake-word calibration and full-feature demo.")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--wake-check", action="store_true", help="print live wake scores for 12 s")
    mode.add_argument("--calibrate", type=int, metavar="N", help="record N real wake phrases")
    mode.add_argument("--all", action="store_true", help="run every feature once on saved images")
    mode.add_argument("--live", action="store_true",
                      help="real mic + wake word + STT + camera, one command per wake")
    parser.add_argument("--seconds", type=float, default=2.0, help="seconds per calibration clip")
    parser.add_argument("--wake-threshold", type=float, default=0.99,
                        help="threshold used by --wake-check and --live (default 0.99)")
    parser.add_argument("--wake-timeout", type=float, default=20.0,
                        help="seconds to wait for the wake word in --live")
    parser.add_argument("--feature-timeout", type=float, default=20.0,
                        help="max seconds a camera feature may take in --live")
    parser.add_argument("--commands", type=int, default=6,
                        help="number of live commands (0 = until Ctrl+C)")
    parser.add_argument("--no-speak", action="store_true", help="do not play replies in --live")
    parser.add_argument("--language", default=None, help="ar | en for --all / --live (default: auto)")
    parser.add_argument("--face-module", type=Path, default=None)
    parser.add_argument("--emotion-module", type=Path, default=None)
    parser.add_argument("--faces-source", type=Path, default=None,
                        help="read-only source of Face images (default: config Faces/)")
    args = parser.parse_args(argv)

    if args.wake_check:
        return wake_check(args.wake_threshold, 12.0)
    if args.calibrate:
        return calibrate(max(1, args.calibrate), args.seconds)
    if args.live:
        return run_live(
            wake_threshold=args.wake_threshold,
            wake_timeout=args.wake_timeout,
            feature_timeout=args.feature_timeout,
            commands=args.commands,
            speak=not args.no_speak,
            language=args.language,
            face_module=args.face_module,
            emotion_module=args.emotion_module,
            faces_source=args.faces_source,
        )
    return run_all(args.language, args.face_module, args.emotion_module, args.faces_source)


if __name__ == "__main__":
    raise SystemExit(main())
