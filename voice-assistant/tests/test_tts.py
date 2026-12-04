"""TTS base behaviour (no engine, no microphone, no network needed)."""

from pathlib import Path

import numpy as np
import pytest

from voice.config import TTSConfig
from voice.tts import (
    RenderedSpeech,
    TTSError,
    TTSEngine,
    create_tts,
    detect_language,
)


class FakeEngine(TTSEngine):
    """Deterministic engine used only by tests."""

    name = "fake"

    def __init__(self, cfg: TTSConfig | None = None, fail: bool = False) -> None:
        super().__init__(cfg)
        self.fail = fail
        self.calls = 0

    def _render(self, text: str, language: str) -> RenderedSpeech:
        self.calls += 1
        if self.fail:
            raise TTSError("engine exploded")
        sample_rate = 8_000
        return RenderedSpeech(
            audio=np.full(sample_rate // 2, 0.1, dtype=np.float32),
            sample_rate=sample_rate,
            voice="fake-voice",
        )


@pytest.fixture()
def cfg(tmp_path: Path) -> TTSConfig:
    return TTSConfig(cache_dir=tmp_path)


def test_detect_language_by_script():
    assert detect_language("اقرأ") == "ar"
    assert detect_language("read the page") == "en"
    assert detect_language("اقرأ read") == "ar"  # 4 Arabic vs 4 Latin -> Arabic wins ties
    assert detect_language("87") == "en"  # digits are neutral
    assert detect_language("") == "en"


def test_synthesize_returns_contract_and_writes_wav(cfg):
    engine = FakeEngine(cfg)
    result = engine.synthesize("اقرأ")
    assert result["status"] == "ok"
    assert result["confidence"] == 1.0
    payload = result["result"]
    assert payload["language"] == "ar"
    assert payload["backend"] == "fake"
    assert payload["voice"] == "fake-voice"
    assert payload["duration_s"] == pytest.approx(0.5, abs=0.01)
    assert payload["cached"] is False
    assert Path(payload["wav_path"]).exists()


def test_engine_output_is_peak_normalized(cfg):
    result = FakeEngine(cfg).synthesize("read")  # engine emits a constant 0.1 peak
    assert result["result"]["rms"] == pytest.approx(0.9, abs=0.01)
    import soundfile as sf

    audio, _ = sf.read(result["result"]["wav_path"], dtype="float32")
    assert float(np.max(np.abs(audio))) == pytest.approx(0.9, abs=0.01)


def test_second_identical_request_is_served_from_cache(cfg):
    engine = FakeEngine(cfg)
    first = engine.synthesize("read")
    second = engine.synthesize("read")
    assert second["result"]["cached"] is True
    assert second["result"]["wav_path"] == first["result"]["wav_path"]
    assert engine.calls == 1


def test_cache_keeps_voice_metadata(cfg):
    engine = FakeEngine(cfg)
    engine.synthesize("read")
    cached = engine.synthesize("read")
    assert cached["result"]["voice"] == "fake-voice"


def test_language_override_is_respected(cfg):
    engine = FakeEngine(cfg)
    result = engine.synthesize("123", language="ar")
    assert result["result"]["language"] == "ar"


def test_empty_text_is_a_clear_error(cfg):
    result = FakeEngine(cfg).synthesize("   ")
    assert result["status"] == "error"
    assert "empty text" in result["result"]["error"]


def test_unsupported_language_is_a_clear_error(cfg):
    result = FakeEngine(cfg).synthesize("bonjour", language="fr")
    assert result["status"] == "error"
    assert "unsupported language" in result["result"]["error"]


def test_engine_failure_never_escapes(cfg):
    result = FakeEngine(cfg, fail=True).synthesize("اقرأ")
    assert result["status"] == "error"
    assert "engine exploded" in result["result"]["error"]


def test_factory_builds_lazily_and_rejects_unknown_names(cfg):
    assert create_tts("piper", cfg).name == "piper"  # no model loaded here
    assert create_tts("onecore", cfg).name == "onecore"  # no WinRT import here
    with pytest.raises(ValueError, match="unknown TTS backend"):
        create_tts("espeak", cfg)


def test_phone_backend_documents_the_swap_point(cfg):
    result = create_tts("phone", cfg).synthesize("اقرأ")
    assert result["status"] == "error"
    assert "flutter_tts" in result["result"]["error"]
