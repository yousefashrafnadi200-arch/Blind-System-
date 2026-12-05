"""End-to-end pipeline: stage composition, safety gate and the shared contract.

All modules are fakes here, so no microphone, Whisper model or TTS engine is
needed. The pipeline class accepts them as constructor arguments.
"""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

from common.contract import STATUSES, error, ok, uncertain
from voice.audio import Utterance
from voice.config import CONFIG, PipelineConfig, VoiceConfig
from voice.pipeline import NOT_SURE, BlindAidPipeline, stub_handler

SR = 16_000


class FakeWake:
    def __init__(self, detections=(True,)) -> None:
        self.detections = iter(detections)
        self.calls = 0
        self.resets = 0
        self.model_key = "fake"

    def load(self):
        return self

    def reset(self) -> None:
        self.resets += 1

    def close(self) -> None:
        pass

    def detect(self, frame, now=None) -> bool:
        self.calls += 1
        return next(self.detections, False)


class FakeSTT:
    def __init__(self, results) -> None:
        self.results = iter(results)
        self.calls: list[tuple] = []

    def load(self):
        return self

    def close(self) -> None:
        pass

    def transcribe(self, audio, sample_rate=None, language=None):
        self.calls.append((audio, sample_rate, language))
        return next(self.results, ok({"text": "read the page", "language": "en"}))


class FakeIntents:
    def __init__(self, results) -> None:
        self.results = iter(results)
        self.calls: list[str] = []

    def match(self, text: str):
        self.calls.append(text)
        return next(self.results, ok({"intent": "read_text", "feature": "ocr"}))


class FakeTTS:
    def __init__(self, status: str = "ok") -> None:
        self.status = status
        self.calls: list[tuple[str, str | None]] = []
        self.playing_flags: list[bool] = []
        self.pipeline: BlindAidPipeline | None = None

    def synthesize(self, text, language=None):
        return self._reply("synthesize", text, language)

    def speak(self, text, language=None):
        return self._reply("speak", text, language)

    def _reply(self, kind, text, language):
        self.calls.append((text, language))
        if self.pipeline is not None:
            self.playing_flags.append(self.pipeline._tts_playing)
        if self.status == "error":
            return error("no audio device")
        return ok({"kind": kind, "text": text, "language": language, "played_s": 0.4})

    def close(self) -> None:
        pass


class FakeSource:
    """Stands in for MicSource; frames are pre-baked 30 ms chunks."""

    def __init__(self, frame_count: int = 20) -> None:
        self._frames = iter(np.zeros(480, dtype=np.float32) for _ in range(frame_count))
        self.closed = False

    def frames(self):
        return self._frames

    def close(self) -> None:
        self.closed = True


def _result(payload, confidence, status):
    if status == "ok":
        return ok(payload, confidence)
    if status == "uncertain":
        return uncertain(payload, confidence)
    return error(payload.get("error", "failed"))


def _pipeline(
    wake=None,
    stt=None,
    intents=None,
    tts=None,
    handler=None,
    **pipeline_overrides,
) -> BlindAidPipeline:
    cfg = VoiceConfig(pipeline=PipelineConfig(**pipeline_overrides))
    pipeline = BlindAidPipeline(
        cfg=cfg,
        wake=wake or FakeWake(),
        stt=stt or FakeSTT([]),
        intents=intents or FakeIntents([]),
        tts=tts or FakeTTS(),
        handler=handler,
    )
    if isinstance(pipeline.tts, FakeTTS):
        pipeline.tts.pipeline = pipeline
    return pipeline


def _intent_result(intent="read_text", feature="ocr", status="ok", confidence=0.9, **extra):
    payload = {
        "intent": intent,
        "feature": feature,
        "reply": {"ar": "تمام", "en": "Okay"},
        "text": "read the page",
        **extra,
    }
    if status != "ok":
        payload["reply"] = NOT_SURE
        payload["candidates"] = []
    return _result(payload, confidence, status)


def _stt_result(text="read the page", confidence=0.8, status="ok", language="en"):
    return _result({"text": text, "language": language}, confidence, status)


# --------------------------------------------------------------------------- #
# process_text
# --------------------------------------------------------------------------- #
def test_exact_intent_runs_handler_and_speaks_reply():
    calls = []
    pipeline = _pipeline(
        intents=FakeIntents([_intent_result("detect_objects", "objects", confidence=1.0)]),
        handler=lambda feature, payload: calls.append(feature) or {"feature": feature},
    )

    result = pipeline.process_text("what is around me", language="en")

    assert result["status"] == "ok"
    payload = result["result"]
    assert payload["intent"] == "detect_objects"
    assert payload["feature"] == "objects"
    assert payload["action"] == {"feature": "objects"}
    assert payload["reply"] == "Okay"
    assert calls == ["objects"]
    assert pipeline.tts.calls == [("Okay", "en")]
    assert all(flag is True for flag in pipeline.tts.playing_flags)
    assert pipeline._tts_playing is False
    assert set(result) == {"result", "confidence", "timestamp", "status"}


def test_uncertain_intent_never_calls_a_handler():
    def forbidden(*args, **kwargs):
        raise AssertionError("the handler must not run for an uncertain intent")

    pipeline = _pipeline(
        intents=FakeIntents([_intent_result(None, None, status="uncertain", confidence=0.6)]),
        handler=forbidden,
    )

    result = pipeline.process_text("I am your assistant", language="en")

    assert result["status"] == "uncertain"
    assert result["result"]["action"] is None
    assert result["result"]["reply"] == NOT_SURE["en"]
    assert "not sure" in result["result"]["reply"]
    assert pipeline.tts.calls == [(NOT_SURE["en"], "en")]


def test_cancel_does_not_call_a_feature():
    def forbidden(*args, **kwargs):
        raise AssertionError("cancel must not call a feature")

    pipeline = _pipeline(
        intents=FakeIntents([_intent_result("cancel", "control")]),
        handler=forbidden,
    )
    result = pipeline.process_text("cancel", language="en")
    assert result["result"]["action"] == {"status": "cancelled"}


def test_handler_exception_becomes_an_error():
    def broken(*args, **kwargs):
        raise RuntimeError("camera offline")

    pipeline = _pipeline(intents=FakeIntents([_intent_result()]), handler=broken)
    result = pipeline.process_text("read the page", language="en")
    assert result["status"] == "error"
    assert "camera offline" in result["result"]["error"]


def test_tts_error_becomes_an_error():
    pipeline = _pipeline(
        intents=FakeIntents([_intent_result()]),
        tts=FakeTTS(status="error"),
    )
    result = pipeline.process_text("read the page", language="en")
    assert result["status"] == "error"
    assert result["result"]["error"] == "no audio device"


def test_no_speak_skips_tts():
    pipeline = _pipeline(intents=FakeIntents([_intent_result()]))
    result = pipeline.process_text("read the page", language="ar", speak=False)
    assert result["status"] == "ok"
    assert pipeline.tts.calls == []
    assert result["result"]["reply"] == "تمام"


def test_stub_handler_is_a_pending_placeholder():
    assert stub_handler("objects", {})["status"] == "pending"


# --------------------------------------------------------------------------- #
# process_audio
# --------------------------------------------------------------------------- #
def test_process_audio_feeds_the_transcript_to_the_matcher():
    stt = FakeSTT([_stt_result("اقرا الورقة", confidence=0.72, language="ar")])
    intents = FakeIntents([_intent_result(confidence=0.95)])
    pipeline = _pipeline(stt=stt, intents=intents)

    result = pipeline.process_audio(np.zeros(SR, dtype=np.float32))

    assert result["status"] == "ok"
    assert intents.calls == ["اقرا الورقة"]
    assert result["result"]["stage"] == "stt+intent"
    assert result["result"]["stt"]["text"] == "اقرا الورقة"
    assert result["result"]["statuses"]["stt"] == "ok"
    assert result["confidence"] == pytest.approx(0.72)
    assert stt.calls[0][1] == SR


def test_low_stt_confidence_gives_not_sure_without_a_handler():
    def forbidden(*args, **kwargs):
        raise AssertionError("the handler must not run on low-confidence STT")

    pipeline = _pipeline(
        stt=FakeSTT([_stt_result("anything", confidence=0.2, status="uncertain")]),
        handler=forbidden,
        max_retries=0,
        language_fallback=False,
    )
    result = pipeline.process_audio(np.zeros(SR, dtype=np.float32))
    assert result["status"] == "uncertain"
    assert pipeline.tts.calls == [(NOT_SURE["en"], "en")]


def test_empty_transcript_is_uncertain():
    pipeline = _pipeline(stt=FakeSTT([_stt_result("", confidence=0.9)]))
    result = pipeline.process_audio(np.zeros(SR, dtype=np.float32))
    assert result["status"] == "uncertain"
    assert result["result"]["stage"] == "stt"


def test_stt_error_does_not_speak_or_match():
    intents = FakeIntents([])
    pipeline = _pipeline(
        stt=FakeSTT([_stt_result(status="error")]), intents=intents, language_fallback=False
    )
    result = pipeline.process_audio(np.zeros(SR, dtype=np.float32))
    assert result["status"] == "error"
    assert intents.calls == []
    assert pipeline.tts.calls == []


def test_reply_language_follows_the_text_not_unreliable_stt_detection():
    stt = FakeSTT([_stt_result("tell me what is around me", confidence=0.8, language="ar")])
    pipeline = _pipeline(stt=stt, intents=FakeIntents([_intent_result(confidence=0.9)]))

    result = pipeline.process_audio(np.zeros(SR, dtype=np.float32))

    assert result["status"] == "ok"
    assert result["result"]["reply"] == "Okay"
    assert pipeline.tts.calls == [("Okay", "en")]


def test_language_fallback_rescues_an_uncertain_auto_detection():
    stt = FakeSTT([
        _stt_result("what is the reality", confidence=0.3, status="uncertain"),
        _stt_result("قولي إيه الحاجات اللي حواليا", confidence=0.8, language="ar"),
        _stt_result("tell me what is around", confidence=0.6, language="en"),
    ])
    intents = FakeIntents([_intent_result("detect_objects", "objects", confidence=0.9)])
    pipeline = _pipeline(stt=stt, intents=intents)

    result = pipeline.process_audio(np.zeros(SR, dtype=np.float32))

    assert result["status"] == "ok"
    assert result["result"]["language_fallback"] is True
    assert intents.calls == ["قولي إيه الحاجات اللي حواليا"]
    assert [call[2] for call in stt.calls] == [None, "ar", "en"]


def test_language_fallback_never_accepts_a_low_confidence_trial():
    stt = FakeSTT([
        _stt_result("??", confidence=0.2, status="uncertain"),
        _stt_result("???", confidence=0.3, status="uncertain", language="ar"),
        _stt_result("??", confidence=0.4, status="uncertain", language="en"),
    ])
    intents = FakeIntents([])
    pipeline = _pipeline(stt=stt, intents=intents)

    result = pipeline.process_audio(np.zeros(SR, dtype=np.float32))

    assert result["status"] == "uncertain"
    assert result["result"]["language_fallback"] is False
    assert intents.calls == []


def test_explicit_language_skips_the_fallback():
    stt = FakeSTT([_stt_result(status="uncertain", language="en")])
    pipeline = _pipeline(stt=stt)
    result = pipeline.process_audio(np.zeros(SR, dtype=np.float32), language="en")
    assert result["status"] == "uncertain"
    assert len(stt.calls) == 1
    assert stt.calls[0][2] == "en"


# --------------------------------------------------------------------------- #
# run_once and the playback gate
# --------------------------------------------------------------------------- #
def _utterance() -> Utterance:
    return Utterance(
        audio=np.zeros(SR, dtype=np.float32),
        sample_rate=SR,
        speech_detected=True,
        duration_s=1.0,
        peak_rms=0.05,
    )


def test_run_once_waits_records_and_answers(monkeypatch):
    source = FakeSource()
    monkeypatch.setattr("voice.pipeline.MicSource", lambda cfg: source)
    monkeypatch.setattr("voice.pipeline.record_utterance", lambda *a, **k: _utterance())
    wake = FakeWake([False, False, True])
    pipeline = _pipeline(
        wake=wake,
        stt=FakeSTT([_stt_result()]),
        intents=FakeIntents([_intent_result()]),
    )

    result = pipeline.run_once()

    assert result["status"] in STATUSES
    assert result["status"] == "ok"
    assert wake.calls == 3
    assert wake.resets >= 1  # once after wake, once after reply playback
    assert source.closed is True
    assert result["result"]["recording"]["duration_s"] == 1.0
    assert result["result"]["attempts"] == 1


def test_run_once_timeout_reports_an_error(monkeypatch):
    source = FakeSource()
    monkeypatch.setattr("voice.pipeline.MicSource", lambda cfg: source)
    pipeline = _pipeline(wake=FakeWake([False]))

    result = pipeline.run_once(timeout_s=0.0)

    assert result["status"] == "error"
    assert "timeout" in result["result"]["error"]
    assert source.closed is True


def test_run_once_retries_once_when_uncertain(monkeypatch):
    source = FakeSource()
    monkeypatch.setattr("voice.pipeline.MicSource", lambda cfg: source)
    monkeypatch.setattr("voice.pipeline.record_utterance", lambda *a, **k: _utterance())
    stt = FakeSTT([_stt_result("mm", confidence=0.3, status="uncertain"), _stt_result()])
    intents = FakeIntents([_intent_result()])
    pipeline = _pipeline(wake=FakeWake([True]), stt=stt, intents=intents, language_fallback=False)

    result = pipeline.run_once()

    assert result["status"] == "ok"
    assert result["result"]["attempts"] == 2
    assert len(stt.calls) == 2
    assert len(pipeline.tts.calls) >= 1


def test_wait_for_wake_ignores_audio_during_playback():
    wake = FakeWake([True])
    pipeline = _pipeline(wake=wake)
    pipeline._tts_playing = True
    source = FakeSource(frame_count=3)

    assert pipeline.wait_for_wake(source, source.frames(), timeout_s=0.05) is False
    assert wake.calls == 0

    pipeline._tts_playing = False
    assert pipeline.wait_for_wake(source, source.frames(), timeout_s=1.0) is True
    assert wake.calls == 1


def test_close_is_safe_twice():
    pipeline = _pipeline()
    pipeline.close()
    pipeline.close()


# --------------------------------------------------------------------------- #
# Real feature adapters plugged into the pipeline
# --------------------------------------------------------------------------- #
def test_wake_verifier_confirms_the_spoken_phrase_with_stt():
    stt = FakeSTT([
        ok({"text": "hey vision", "language": "en"}),
        ok({"text": "the weather is nice", "language": "en"}),
    ])
    pipeline = _pipeline(stt=stt)
    assert pipeline._wake_verifier(np.zeros(100, dtype=np.float32)) is True
    assert pipeline._wake_verifier(np.zeros(100, dtype=np.float32)) is False
    assert stt.calls[0][1:] == (16_000, "en")


def test_uncertain_feature_result_downgrades_the_pipeline():
    def handler(feature, payload):
        return uncertain(
            {"feature": feature, "name": "Unknown", "reply": NOT_SURE}, 0.1
        )

    pipeline = _pipeline(
        intents=FakeIntents([_intent_result("identify_person", "face")]),
        handler=handler,
    )

    result = pipeline.process_text("who is in front of me", language="en")

    assert result["status"] == "uncertain"
    assert result["confidence"] == pytest.approx(0.1)
    assert result["result"]["reply"] == NOT_SURE["en"]
    assert result["result"]["statuses"]["feature"] == "uncertain"


def test_uncertain_feature_can_carry_its_own_instruction():
    """Enrollment says "who is it?" instead of a generic "repeat?"."""

    def handler(feature, payload):
        return uncertain(
            {"feature": feature, "reply": {"ar": "قول الاسم", "en": "Say the name"}},
            0.0,
        )

    pipeline = _pipeline(
        intents=FakeIntents([_intent_result("teach_person", "face_teach")]),
        handler=handler,
    )

    result = pipeline.process_text("remember this person", language="en")

    assert result["status"] == "uncertain"
    assert result["result"]["reply"] == "Say the name"
    assert pipeline.tts.calls == [("Say the name", "en")]


def test_feature_reply_overrides_the_generic_command_reply():
    def handler(feature, payload):
        return ok(
            {
                "feature": feature,
                "name": "Moaz",
                "confidence": 0.92,
                "reply": {"ar": "ده معاذ", "en": "This is Moaz."},
            },
            0.92,
        )

    pipeline = _pipeline(
        intents=FakeIntents([_intent_result("identify_person", "face")]),
        handler=handler,
    )

    result = pipeline.process_text("who is this", language="en")

    assert result["status"] == "ok"
    assert result["result"]["reply"] == "This is Moaz."
    assert result["confidence"] == pytest.approx(0.9)  # min(intent 0.90, feature 0.92)
    assert pipeline.tts.calls == [("This is Moaz.", "en")]


def test_error_feature_result_becomes_a_pipeline_error():
    def handler(feature, payload):
        return error("camera is not available")

    pipeline = _pipeline(
        intents=FakeIntents([_intent_result("identify_person", "face")]),
        handler=handler,
    )
    result = pipeline.process_text("who is this", language="en")
    assert result["status"] == "error"
    assert "camera" in result["result"]["error"]


# --------------------------------------------------------------------------- #
# CLI wake overrides
# --------------------------------------------------------------------------- #
def _apply_wake_overrides(wake_min_rms=None, wake_threshold=None):
    """Mirror voice.pipeline.main()'s wake-override block."""
    changes = {}
    if wake_threshold is not None:
        changes["threshold"] = wake_threshold
    if wake_min_rms is not None:
        changes["wake_min_rms"] = wake_min_rms
    return CONFIG.with_overrides(wake=replace(CONFIG.wake, **changes))


def test_wake_min_rms_override_applies_to_wake_min_rms_field_alone():
    # --wake-min-rms alone must change the wake_min_rms field (the old bug set
    # a nonexistent "min_rms" and raised TypeError when combined with other flags).
    cfg = _apply_wake_overrides(wake_min_rms=0.005)
    assert cfg.wake.wake_min_rms == 0.005
    assert not hasattr(cfg.wake, "min_rms")


def test_wake_min_rms_override_combined_with_wake_threshold():
    cfg = _apply_wake_overrides(wake_min_rms=0.005, wake_threshold=0.95)
    assert cfg.wake.wake_min_rms == 0.005
    assert cfg.wake.threshold == 0.95
