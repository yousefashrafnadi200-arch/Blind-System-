"""STT contract, audio preparation, and confidence mapping.

The faster-whisper model is replaced by a small fake here, so these tests run
without CTranslate2. One real-model test runs only when the tiny model is
already downloaded.
"""

from __future__ import annotations

import json
import re
from types import SimpleNamespace

import numpy as np
import pytest
import soundfile as sf

from voice.config import CONFIG, MODELS_DIR, SAMPLES_DIR, STTConfig
from voice.stt import (
    STTError,
    WhisperSTT,
    _wer,
    build_domain_prompt,
    load_audio,
    load_cases,
    peak_normalize,
    segment_confidence,
    to_mono_float32,
)

SR = 16_000
TINY_MODEL = MODELS_DIR / "stt" / "models--Systran--faster-whisper-tiny" / "snapshots"


# --------------------------------------------------------------------------- #
# Fakes
# --------------------------------------------------------------------------- #
class FakeSegment:
    """The subset of faster_whisper.Segment this module reads."""

    def __init__(
        self,
        text: str,
        start: float = 0.0,
        end: float = 2.0,
        avg_logprob: float = -0.3,
        no_speech_prob: float = 0.01,
    ) -> None:
        self.text = text
        self.start = start
        self.end = end
        self.avg_logprob = avg_logprob
        self.no_speech_prob = no_speech_prob


class FakeModel:
    """Returns canned segments; records how it was called."""

    def __init__(self, segments, language: str = "en", error: Exception | None = None) -> None:
        self.segments = segments
        self.info = SimpleNamespace(language=language, language_probability=0.97)
        self.error = error
        self.calls: list[dict] = []

    def transcribe(self, audio, **kwargs):
        self.calls.append({"audio": audio, **kwargs})
        if self.error is not None:
            raise self.error
        return iter(self.segments), self.info


def _engine(model: FakeModel, **overrides) -> WhisperSTT:
    engine = WhisperSTT(cfg=STTConfig(**overrides))
    engine._model = model
    return engine


def _tone(seconds: float = 1.0, peak: float = 0.05) -> np.ndarray:
    t = np.arange(int(SR * seconds), dtype=np.float32) / SR
    return (peak * np.sin(2 * np.pi * 220 * t)).astype(np.float32)


# --------------------------------------------------------------------------- #
# Audio preparation
# --------------------------------------------------------------------------- #
def test_int16_is_scaled_and_stereo_is_mixed_down():
    stereo = np.stack(
        [np.array([16384, -16384, 0], dtype=np.int16), np.array([16384, 16384, 0], dtype=np.int16)],
        axis=1,
    )
    mono = to_mono_float32(stereo)
    assert mono.dtype == np.float32
    assert mono.shape == (3,)
    assert mono[0] == pytest.approx(16384 / 32768)
    assert mono[1] == pytest.approx(0.0)


def test_nan_and_inf_do_not_reach_the_model():
    mono = to_mono_float32(np.array([np.nan, np.inf, 0.5], dtype=np.float32))
    assert np.all(np.isfinite(mono))


def test_peak_normalize_hits_the_target_and_reports_the_gain():
    audio = _tone(peak=0.04)
    normalized, gain = peak_normalize(audio, 0.9)
    assert np.max(np.abs(normalized)) == pytest.approx(0.9, abs=1e-6)
    assert gain == pytest.approx(0.9 / 0.04, rel=1e-3)
    assert normalized.dtype == np.float32


def test_silence_is_not_amplified():
    silence = np.zeros(1000, dtype=np.float32)
    normalized, gain = peak_normalize(silence, 0.9)
    assert gain == 1.0
    assert np.all(normalized == 0.0)


def test_load_audio_resamples_to_16k(tmp_path):
    path = tmp_path / "eight_k.wav"
    one_second_8k = _tone(1.0)[::2]  # 8000 samples = 1 s at 8 kHz
    sf.write(str(path), one_second_8k, 8_000, subtype="PCM_16")
    audio = load_audio(path)
    assert audio.dtype == np.float32
    assert audio.size == pytest.approx(SR, abs=16)


def test_missing_file_is_an_stt_error(tmp_path):
    with pytest.raises(STTError, match="not found"):
        load_audio(tmp_path / "missing.wav")


# --------------------------------------------------------------------------- #
# Contract
# --------------------------------------------------------------------------- #
def test_ok_transcript_returns_the_full_contract():
    engine = _engine(FakeModel([FakeSegment("hello world")]))
    result = engine.transcribe(_tone(), sample_rate=SR, language="en")

    assert set(result) == {"result", "confidence", "timestamp", "status"}
    assert result["status"] == "ok"
    assert 0.0 <= result["confidence"] <= 1.0
    payload = result["result"]
    assert payload["text"] == "hello world"
    assert payload["language"] == "en"
    assert payload["language_forced"] is True
    assert payload["model_size"] == engine.model_size
    assert payload["audio_s"] == pytest.approx(1.0, abs=0.01)
    assert payload["load_s"] >= 0.0
    assert payload["latency_s"] >= 0.0
    assert payload["rtf"] > 0
    assert payload["peak"] == pytest.approx(0.9, abs=1e-4)
    assert payload["gain"] > 1.0
    assert payload["prompt_chars"] > 0


def test_low_logprob_is_uncertain_not_ok():
    engine = _engine(FakeModel([FakeSegment("maybe words", avg_logprob=-1.6)]))
    result = engine.transcribe(_tone())
    assert result["status"] == "uncertain"
    assert result["confidence"] < engine.cfg.min_confidence
    assert "below" in result["result"]["reason"]


def test_empty_transcript_is_uncertain():
    engine = _engine(FakeModel([]))
    result = engine.transcribe(_tone())
    assert result["status"] == "uncertain"
    assert result["confidence"] == 0.0
    assert result["result"]["text"] == ""


def test_model_failure_never_raises():
    engine = _engine(FakeModel([], error=RuntimeError("boom")))
    result = engine.transcribe(_tone())
    assert result["status"] == "error"
    assert "boom" in result["result"]["error"]


def test_empty_audio_is_an_error_result():
    engine = _engine(FakeModel([]))
    result = engine.transcribe(np.zeros(0, dtype=np.float32))
    assert result["status"] == "error"
    assert "no audio" in result["result"]["error"]


def test_language_and_prompt_are_passed_to_the_model():
    model = FakeModel([FakeSegment("x")])
    engine = _engine(model)
    engine.transcribe(_tone(), language="ar", initial_prompt="اقرا")
    call = model.calls[-1]
    assert call["language"] == "ar"
    assert call["initial_prompt"] == "اقرا"
    assert call["vad_filter"] is False
    assert call["condition_on_previous_text"] is False


def test_auto_prompt_is_built_from_commands_json():
    model = FakeModel([FakeSegment("x")])
    engine = _engine(model)
    engine.transcribe(_tone(), language="en")
    prompt = model.calls[-1]["initial_prompt"]
    assert prompt and "read" in prompt.lower()
    assert "User commands" in prompt


def test_auto_prompt_can_be_disabled():
    model = FakeModel([FakeSegment("x")])
    engine = _engine(model, auto_prompt=False)
    engine.transcribe(_tone(), language="en")
    assert model.calls[-1]["initial_prompt"] is None


def test_domain_prompt_respects_language_and_size():
    both = build_domain_prompt(None)
    assert "User commands" in both and "أوامر المستخدم" in both

    arabic = build_domain_prompt("ar", max_per_command=2)
    assert "أوامر المستخدم" in arabic
    assert "User commands" not in arabic

    english = build_domain_prompt("en", max_per_command=2)
    assert "User commands" in english
    assert "أوامر المستخدم" not in english
    assert len(build_domain_prompt("en", 2)) < len(build_domain_prompt("en", 6))


def test_prompt_exclude_skips_only_the_named_command():
    included = build_domain_prompt("en", max_per_command=6)
    excluded = build_domain_prompt("en", max_per_command=6, exclude=("describe_emotion",))
    assert "how do i look" not in included  # the emotion command is excluded by default
    assert "how do i look" in build_domain_prompt(
        "en", max_per_command=6, exclude=()
    )
    # The enrollment vocabulary is excluded by default too, so the measured
    # WER stays valid; an explicit single-command exclusion is longer.
    assert "remember this person" not in included
    assert len(excluded) > len(included)
    assert CONFIG.stt.prompt_exclude == (
        "describe_emotion",
        "teach_person",
        "correct_person",
    )


def test_close_frees_the_model():
    engine = _engine(FakeModel([FakeSegment("x")]))
    assert engine.is_loaded
    engine.close()
    assert not engine.is_loaded


# --------------------------------------------------------------------------- #
# Confidence mapping
# --------------------------------------------------------------------------- #
def test_confidence_weights_a_long_bad_segment_over_a_short_good_one():
    segments = [
        FakeSegment("good", start=0.0, end=0.2, avg_logprob=-0.01),
        FakeSegment("bad", start=0.2, end=5.0, avg_logprob=-2.0),
    ]
    confidence, mean_logprob = segment_confidence(segments)
    assert mean_logprob < -1.5
    assert confidence < 0.25


def test_no_segments_means_zero_confidence():
    assert segment_confidence([]) == (0.0, 0.0)


# --------------------------------------------------------------------------- #
# Benchmark helpers
# --------------------------------------------------------------------------- #
def test_wer_is_zero_for_equal_text_and_one_for_no_overlap():
    assert _wer(["read the page"], ["read the page"]) == 0.0
    assert _wer(["read the page"], ["completely different words"]) == 1.0
    assert 0.0 < _wer(["read the page now"], ["read page"]) < 1.0


def test_wer_ignores_case_punctuation_and_arabic_diacritics():
    assert _wer(["إقرأ الورقة دي."], ["اقرا الورقة دي"]) == 0.0


def test_load_cases_reads_recorded_and_tts_manifests(tmp_path):
    (tmp_path / "en_read.wav").write_bytes(b"")  # existence is all load_cases checks
    (tmp_path / "manifest.json").write_text(
        json.dumps(
            {
                "en_read": {
                    "file": "en_read.wav",
                    "language": "en",
                    "text": "read this",
                }
            }
        ),
        encoding="utf-8",
    )
    tts_dir = tmp_path / "tts_compare"
    tts_dir.mkdir()
    (tts_dir / "ar_one.wav").write_bytes(b"")
    (tts_dir / "manifest.json").write_text(
        json.dumps([{"file": "ar_one.wav", "language": "ar", "text": "مرحبا"}]),
        encoding="utf-8",
    )

    cases = load_cases(tmp_path)
    assert [(case.key, case.group) for case in cases] == [
        ("en_read", "recorded"),
        ("tts_ar_one", "tts"),
    ]
    assert load_cases(tmp_path, include_tts=False)[0].key == "en_read"


# --------------------------------------------------------------------------- #
# Real model (skipped when it has not been downloaded)
# --------------------------------------------------------------------------- #
@pytest.mark.skipif(
    TINY_MODEL is None or not any(TINY_MODEL.glob("*/model.bin")),
    reason="tiny model not downloaded",
)
def test_real_tiny_model_transcribes_a_recorded_clip():
    recording = SAMPLES_DIR / "en_around_01.wav"
    if not recording.exists():
        pytest.skip("no recorded sample")
    engine = WhisperSTT(model_size="tiny", language="en")
    result = engine.transcribe(recording)
    engine.close()
    assert result["status"] in {"ok", "uncertain"}
    # The tiny model may misspell a word ("objick"), so require overlap with
    # the reference rather than one exact spelling.
    words = set(re.findall(r"[a-z]+", result["result"]["text"].lower()))
    assert len(words & {"object", "objects", "around", "right", "now", "me"}) >= 2
    assert result["result"]["language"] == "en"
