"""End-to-end voice pipeline: wake word -> record -> STT -> intent -> TTS.

Every stage returns the shared :class:`~common.contract.FeatureResult`, so the
modules are swappable: pass your own ``wake``, ``stt``, ``intents``, ``tts`` and
``handler`` objects to :class:`BlindAidPipeline` (used by the tests).

Two safety rules are enforced here:

* **Never guess.** If STT or the intent matcher is uncertain, the pipeline says
  "not sure ... repeat" and does **not** call a feature handler.
* **Do not listen to itself.** The microphone is not read while a reply is
  being spoken, and the wake detector is reset after playback.

YOLO/OCR/face modules are deliberately *not* imported: ``handler`` is a stub
that reports the requested feature, to be wired when those modules are ready.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any, Callable

import numpy as np

from common.contract import FeatureResult, error, ok, uncertain

from .audio import AudioError, MicSource, Utterance, record_utterance
from .config import CONFIG, PipelineConfig, VoiceConfig
from .intents import IntentMatcher, normalize
from .orchestration import Command, CommandQueue, Orchestrator, call_with_timeout
from .stt import WhisperSTT
from .tts import create_tts, detect_language
from .wake import PorcupineDetector, WakeWordDetector, create_detector

ActionHandler = Callable[[str, dict[str, Any]], dict[str, Any]]

# Spoken when any stage is uncertain; never a guessed command.
NOT_SURE = {"ar": "مش متأكد، ممكن تعيد؟", "en": "I'm not sure, could you repeat?"}


def stub_handler(feature: str, payload: dict[str, Any]) -> dict[str, Any]:
    """Report the requested feature without touching YOLO/OCR code."""
    return {"feature": feature, "status": "pending", "detail": "feature module not wired yet"}


class BlindAidPipeline:
    """Compose the voice modules into one contract-returning pipeline."""

    def __init__(
        self,
        cfg: VoiceConfig | None = None,
        wake: WakeWordDetector | PorcupineDetector | Any = None,
        stt: Any = None,
        intents: Any = None,
        tts: Any = None,
        handler: ActionHandler | None = None,
        orchestrator: Orchestrator | None = None,
        wake_debug: bool = False,
    ) -> None:
        self.cfg = cfg or CONFIG
        self.pcfg: PipelineConfig = self.cfg.pipeline
        self.stt = stt if stt is not None else WhisperSTT(cfg=self.cfg.stt)
        self.wake = (
            wake if wake is not None
            else create_detector(cfg=self.cfg.wake, verifier=self._wake_verifier)
        )
        self.intents = intents if intents is not None else IntentMatcher(cfg=self.cfg.intents)
        self.tts: Any = tts if tts is not None else create_tts(self.cfg.tts.backend, self.cfg.tts)
        self.handler = handler or stub_handler
        self.orchestrator = orchestrator
        self._queue = orchestrator.queue if orchestrator is not None else CommandQueue()
        self._tts_playing = False
        self._wake_debug = wake_debug
        if orchestrator is not None:
            orchestrator.models.register("stt", lambda: self._ready(self.stt))
            orchestrator.models.register("wake", lambda: self._ready(self.wake))
            orchestrator.models.register("tts", lambda: self.tts)

    def _wake_verifier(self, audio: np.ndarray) -> bool:
        """Second-stage check: the last 2 s must actually say the wake phrase.

        Room noise can saturate the keyword model above 0.999, so the score
        alone is not a safe decision. This runs only when the score already
        crossed the threshold and the cooldown has elapsed.
        """
        result = self.stt.transcribe(audio, self.cfg.audio.sample_rate, "en")
        payload = result["result"] if isinstance(result["result"], dict) else {}
        text = normalize(str(payload.get("text") or "")).replace(" ", "")
        return "heyvision" in text

    @staticmethod
    def _ready(component: Any) -> Any:
        """Load a component lazily and return it, whatever load() returns."""
        load = getattr(component, "load", None)
        if callable(load):
            loaded = load()
            if loaded is not None:
                return loaded
        return component

    # -- lifecycle --------------------------------------------------------- #
    def preload(self) -> None:
        """Load wake + STT models up front so the first command is not slow."""
        if self.orchestrator is not None:
            self.orchestrator.models.get("wake")
            self.orchestrator.models.get("stt")
            return
        self.wake.load()
        self.stt.load()

    def submit(self, text: str, priority: int = 0, language: str | None = None) -> None:
        """Queue a command; SOS/obstacle callers can pass a higher priority."""
        self._queue.push(Command(text=text, priority=priority, language=language))

    def run_next(self) -> FeatureResult | None:
        """Process the highest-priority queued command, if any."""
        command = self._queue.pop()
        if command is None:
            return None
        return self.process_text(command.text, language=command.language)

    def close(self) -> None:
        """Release model/audio resources; safe to call twice."""
        if self.orchestrator is not None:
            self.orchestrator.close()
        for component in (self.wake, self.stt, self.tts):
            close = getattr(component, "close", None)
            if callable(close):
                try:
                    close()
                except Exception:  # noqa: BLE001 - never fail during cleanup
                    pass

    def __enter__(self) -> "BlindAidPipeline":
        self.preload()
        return self

    def __exit__(self, *exc_info: Any) -> bool:
        self.close()
        return False

    # -- helpers ----------------------------------------------------------- #
    @staticmethod
    def _pick_reply(replies: Any, language: str | None) -> str:
        """Choose the reply for one language, falling back to AR then EN."""
        if isinstance(replies, str):
            return replies
        if not isinstance(replies, dict):
            return NOT_SURE["en"]
        lang = (language or "").strip().lower()[:2]
        for key in (lang, "ar", "en"):
            text = replies.get(key) if key else None
            if isinstance(text, str) and text.strip():
                return text
        return NOT_SURE["en"]

    def _speak(self, text: str, language: str | None) -> FeatureResult | None:
        """Speak with a playback gate; return None when speaking is disabled."""
        if not self.pcfg.speak_replies:
            return None
        self._tts_playing = True
        try:
            speak = getattr(self.tts, "speak", None)
            if callable(speak):
                return speak(text, language)
            return self.tts.synthesize(text, language)
        except Exception as exc:  # noqa: BLE001 - TTS must not crash the loop
            return error(f"reply playback failed: {exc}")
        finally:
            self._tts_playing = False
            reset = getattr(self.wake, "reset", None)
            if callable(reset):
                reset()

    @staticmethod
    def _wrap(
        payload: dict[str, Any],
        confidence: float,
        status: str,
    ) -> FeatureResult:
        """Build the pipeline-level shared contract."""
        if status == "uncertain":
            return uncertain(payload, confidence)
        if status == "error":
            return error(str(payload.get("error") or "pipeline error"))
        return ok(payload, confidence)

    # -- stages ------------------------------------------------------------ #
    def process_text(
        self,
        text: str,
        language: str | None = None,
        stt_confidence: float | None = None,
        speak: bool | None = None,
    ) -> FeatureResult:
        """Match an utterance to a command, run its handler and speak the reply."""
        intent_result = self.intents.match(text)
        intent = intent_result["result"] if isinstance(intent_result["result"], dict) else {}
        intent_confidence = float(intent_result["confidence"])
        language = language or self.pcfg.language or detect_language(text)
        reply = self._pick_reply(intent.get("reply"), language)

        payload: dict[str, Any] = {
            "stage": "intent",
            "text": text,
            "intent": intent.get("intent"),
            "feature": intent.get("feature"),
            "confidence_parts": {
                "stt": stt_confidence,
                "intent": round(intent_confidence, 4),
            },
            "reply": reply,
            "statuses": {"intent": intent_result["status"]},
        }
        status = intent_result["status"]
        feature_confidence: float | None = None

        if status == "ok":
            if intent.get("intent") == "cancel":
                payload["action"] = {"status": "cancelled"}
            else:
                try:
                    if self.orchestrator is not None:
                        action = self.orchestrator.run(
                            self.handler, str(intent.get("feature") or ""), dict(intent)
                        )
                    else:
                        action = self.handler(
                            str(intent.get("feature") or ""), dict(intent)
                        )
                    payload["action"] = action
                    detail = action.get("result") if isinstance(action.get("result"), dict) else {}
                    action_status = str(detail.get("status") or action.get("status") or "ok")
                    payload["statuses"]["feature"] = action_status
                    if "confidence" in action:
                        feature_confidence = float(action["confidence"])
                    payload["confidence_parts"]["feature"] = feature_confidence
                    if action_status == "uncertain":
                        # A feature that cannot confirm (unknown face, no face,
                        # missing name) is never presented as a fact. It may
                        # still carry a specific instruction ("who is it?").
                        status = "uncertain"
                        payload["reply"] = self._pick_reply(
                            detail.get("reply") or action.get("reply") or NOT_SURE,
                            language,
                        )
                    elif action_status == "error":
                        status = "error"
                        payload["error"] = detail.get("error") or action.get("error") or "feature failed"
                    elif detail.get("reply") or action.get("reply"):
                        payload["reply"] = self._pick_reply(
                            detail.get("reply") or action["reply"], language
                        )
                except Exception as exc:  # noqa: BLE001 - handler boundary
                    payload["error"] = f"feature handler failed: {exc}"
                    status = "error"
        else:
            # Low confidence: no handler call, no guessed action.
            payload["action"] = None
            payload["reply"] = self._pick_reply(NOT_SURE, language)
            payload["candidates"] = intent.get("candidates", [])

        if speak is not None and not speak:
            spoken = None
        else:
            spoken = self._speak(payload["reply"], language)
        if spoken is not None:
            payload["statuses"]["tts"] = spoken["status"]
            if spoken["status"] == "error":
                payload["error"] = spoken["result"].get("error")
                status = "error"
            else:
                payload["tts"] = spoken["result"]

        parts = [float(c) for c in (stt_confidence, intent_confidence) if c is not None]
        feature_confidence = payload.get("confidence_parts", {}).get("feature")
        if feature_confidence is not None:
            parts.append(float(feature_confidence))
        confidence = min(parts) if parts else 0.0
        return self._wrap(payload, confidence, status)

    def process_audio(
        self,
        audio: np.ndarray | str | Path,
        sample_rate: int | None = None,
        language: str | None = None,
        speak: bool | None = None,
    ) -> FeatureResult:
        """Transcribe audio, then run :meth:`process_text`."""
        sample_rate = sample_rate or self.cfg.audio.sample_rate
        requested = language or self.pcfg.language
        stt_result = self.stt.transcribe(audio, sample_rate, requested)
        fallback_used = False
        if (
            requested is None
            and self.pcfg.language_fallback
            and stt_result["status"] != "ok"
        ):
            # Auto-detection picked the wrong language (common with Egyptian
            # Arabic). Retry the two supported languages and keep the best
            # high-confidence result. A low-confidence trial cannot win: the
            # original "not sure" stays unless a trial is both ok and better.
            for candidate in ("ar", "en"):
                trial = self.stt.transcribe(audio, sample_rate, candidate)
                if (
                    trial["status"] == "ok"
                    and trial["confidence"] > stt_result["confidence"]
                ):
                    stt_result, fallback_used = trial, True
        payload = stt_result["result"] if isinstance(stt_result["result"], dict) else {}
        text = str(payload.get("text") or "").strip()
        confidence = float(stt_result["confidence"])
        detected_language = requested or (
            detect_language(text) if text else payload.get("language")
        )

        if stt_result["status"] == "error":
            return self._wrap(
                {
                    "stage": "stt",
                    "error": payload.get("error") or "transcription failed",
                    "statuses": {"stt": "error"},
                    "reply": self._pick_reply(NOT_SURE, detected_language),
                },
                0.0,
                "error",
            )

        if stt_result["status"] != "ok" or not text:
            reply = self._pick_reply(NOT_SURE, detected_language)
            out = {
                "stage": "stt",
                "text": text,
                "confidence_parts": {"stt": round(confidence, 4)},
                "statuses": {"stt": stt_result["status"]},
                "reply": reply,
                "action": None,
                "language_fallback": fallback_used,
            }
            if speak is not None and not speak:
                spoken = None
            else:
                spoken = self._speak(reply, detected_language)
            if spoken is not None:
                out["statuses"]["tts"] = spoken["status"]
            return self._wrap(out, confidence, "uncertain")

        result = self.process_text(
            text,
            language=detected_language,
            stt_confidence=confidence,
            speak=speak,
        )
        result_payload = result["result"] if isinstance(result["result"], dict) else {}
        result_payload["stage"] = "stt+intent"
        result_payload["stt"] = payload
        result_payload["language_fallback"] = fallback_used
        result_payload["statuses"] = {"stt": stt_result["status"], **result_payload.get("statuses", {})}
        return self._wrap(result_payload, result["confidence"], result["status"])

    def wait_for_wake(self, source: MicSource, frames: Any, timeout_s: float | None = None, debug: bool = False) -> bool:
        """Block until the wake word fires (or a timeout); ignores playback."""
        started = time.monotonic()
        print(f"listening for {self.cfg.wake.phrase!r} ...")
        last_report = started
        while True:
            if timeout_s is not None and time.monotonic() - started >= timeout_s:
                return False
            if self._tts_playing:
                time.sleep(0.02)
                continue
            try:
                frame = next(frames)
            except StopIteration:
                return False
            if self.wake.detect(frame):
                return True
            if debug and time.monotonic() - last_report >= 1.0:
                rms = float(np.sqrt(np.mean(np.square(frame.astype(np.float64)))))
                print(
                    f"  {time.monotonic() - started:5.1f}s  "
                    f"score={self.wake._last_score:.4f}  "
                    f"rms={rms:.4f}  "
                    f"threshold={self.cfg.wake.threshold}  "
                    f"floor={getattr(self.wake, 'noise_floor', 0.0):.4f}  "
                    f"gate={getattr(self.wake, 'gate_level', 0.0):.4f}"
                )
                last_report = time.monotonic()

    def run_once(
        self,
        timeout_s: float | None = None,
        speak: bool | None = None,
    ) -> FeatureResult:
        """Wait for the wake word, record one command and answer it."""
        timeout = self.pcfg.wake_timeout_s if timeout_s is None else timeout_s
        source = MicSource(self.cfg.audio)
        frames = source.frames()
        try:
            if not self.wait_for_wake(source, frames, timeout, debug=self._wake_debug):
                return self._wrap(
                    {"stage": "wake", "error": "wake word not detected (timeout)",
                     "reply": None},
                    0.0,
                    "error",
                )
            self.wake.reset()
            # Immediate spoken confirmation so the blind user knows the assistant
            # heard the wake word ("yes I'm here" / "على السمع"). Played before
            # recording so the user can start speaking right away.
            if speak is not False:
                lang = self.pcfg.language or "en"
                response = (
                    self.cfg.wake.wake_response_ar
                    if lang.startswith("ar")
                    else self.cfg.wake.wake_response_en
                )
                self._speak(response, lang)

            result: FeatureResult | None = None
            for attempt in range(self.pcfg.max_retries + 1):
                utterance: Utterance = record_utterance(
                    source, self.cfg.audio, frames=frames
                )
                if utterance.audio.size == 0:
                    result = self._wrap(
                        {"stage": "record", "error": "no speech captured",
                         "reply": self._pick_reply(NOT_SURE, self.pcfg.language)},
                        0.0,
                        "uncertain",
                    )
                else:
                    result = self.process_audio(
                        utterance.audio,
                        utterance.sample_rate,
                        speak=speak,
                    )
                    payload = result["result"] if isinstance(result["result"], dict) else {}
                    payload["attempts"] = attempt + 1
                    payload["recording"] = {
                        "duration_s": round(utterance.duration_s, 3),
                        "peak_rms": round(utterance.peak_rms, 4),
                    }
                if result["status"] != "uncertain" or attempt >= self.pcfg.max_retries:
                    break
            return result or self._wrap({"stage": "record", "error": "no result"}, 0.0, "error")
        except AudioError as exc:
            return self._wrap({"stage": "mic", "error": str(exc)}, 0.0, "error")
        finally:
            source.close()

    def run_loop(self) -> int:
        """Preload once, then serve commands until Ctrl+C."""
        self.preload()
        print("Voice pipeline ready. Ctrl+C to stop.")
        try:
            while True:
                result = self.run_once()
                payload = result["result"] if isinstance(result["result"], dict) else {}
                print(
                    f"[{result['status']}] {payload.get('stage')} "
                    f"intent={payload.get('intent')} reply={payload.get('reply')!r}"
                )
        except KeyboardInterrupt:
            print("\nstopped")
            return 0
        finally:
            self.close()


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def main(argv: list[str] | None = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    parser = argparse.ArgumentParser(description="Run the end-to-end voice pipeline.")
    parser.add_argument("--text", help="match one utterance without using the mic")
    parser.add_argument("--file", help="run STT + intent on one WAV/FLAC file")
    parser.add_argument("--mic", action="store_true", help="wait for the wake word, then one command")
    parser.add_argument("--loop", action="store_true", help="run continuously")
    parser.add_argument("--language", default=None, help="ar | en (default: auto-detect)")
    parser.add_argument("--wake-backend", default=None, help="openwakeword | porcupine")
    parser.add_argument("--wake-threshold", type=float, default=None,
                        help="override wake score threshold (default 0.99; see voice.demo --calibrate)")
    parser.add_argument("--wake-min-rms", type=float, default=None,
                        help="wake energy floor (default 0.015; raise if noise wakes you, lower if nothing wakes)")
    parser.add_argument("--wake-debug", action="store_true",
                        help="print live wake scores while waiting (diagnose missed wakes)")
    parser.add_argument("--wake-keywords", action="append", default=[],
                        help="built-in Porcupine keyword, repeatable")
    parser.add_argument("--wake-keyword-path", action="append", default=[],
                        help="path to a .ppn keyword, repeatable")
    parser.add_argument("--tts-backend", default=None, help="onecore | edge | piper | phone")
    parser.add_argument("--features", default="", help="comma-separated: face,emotion (default: stub)")
    parser.add_argument("--no-speak", action="store_true", help="do not play the reply")
    parser.add_argument("--seconds", type=float, default=None, help="wake-word timeout for --mic")
    parser.add_argument("--feature-timeout", type=float, default=5.0,
                        help="max seconds a feature may take (default 5.0)")
    args = parser.parse_args(argv)

    cfg = CONFIG
    if (args.wake_backend or args.wake_threshold is not None or args.wake_min_rms is not None
            or args.wake_keywords or args.wake_keyword_path):
        from dataclasses import replace

        changes: dict[str, Any] = {}
        if args.wake_threshold is not None:
            changes["threshold"] = args.wake_threshold
        if args.wake_min_rms is not None:
            changes["wake_min_rms"] = args.wake_min_rms
        if args.wake_backend:
            changes["backend"] = args.wake_backend
        if args.wake_keywords:
            changes["keywords"] = tuple(args.wake_keywords)
        if args.wake_keyword_path:
            changes["keyword_paths"] = tuple(Path(p) for p in args.wake_keyword_path)
        cfg = cfg.with_overrides(wake=replace(cfg.wake, **changes))
    if args.tts_backend:
        from dataclasses import replace

        cfg = cfg.with_overrides(tts=replace(cfg.tts, backend=args.tts_backend))
    if args.language or args.no_speak:
        from dataclasses import replace

        changes: dict[str, Any] = {}
        if args.language:
            changes["language"] = args.language
        if args.no_speak:
            changes["speak_replies"] = False
        cfg = cfg.with_overrides(pipeline=replace(cfg.pipeline, **changes))

    try:
        from .orchestration import Orchestrator

        orchestrator = Orchestrator(timeout_s=args.feature_timeout)
        handler = None
        if args.features.strip():
            from .features import build_handler

            handler = build_handler(
                tuple(f.strip() for f in args.features.split(",") if f.strip()), cfg
            )
        pipeline = BlindAidPipeline(
            cfg=cfg, handler=handler, orchestrator=orchestrator,
            wake_debug=args.wake_debug,
        )
    except Exception as exc:  # noqa: BLE001 - CLI boundary
        print(f"error: cannot create pipeline: {exc}")
        return 2

    speak = False if args.no_speak else None
    if args.text:
        result = pipeline.process_text(args.text, language=args.language, speak=speak)
    elif args.file:
        result = pipeline.process_audio(args.file, language=args.language, speak=speak)
    elif args.loop:
        return pipeline.run_loop()
    elif args.mic:
        result = pipeline.run_once(timeout_s=args.seconds, speak=speak)
    else:
        parser.print_help()
        pipeline.close()
        return 2

    print(json.dumps(result, ensure_ascii=False, indent=2))
    pipeline.close()
    return 0 if result["status"] != "error" else 1


if __name__ == "__main__":
    raise SystemExit(main())
