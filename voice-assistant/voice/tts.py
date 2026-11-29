"""Text-to-speech with one swappable interface.

Engines:
    * ``onecore`` - Windows OneCore voices, offline, "Microsoft Hoda" (ar-EG).
      Windows only, so it is the laptop default.
    * ``edge``    - Microsoft Edge neural voices over the internet, best Arabic
      quality ("ar-EG-SalmaNeural"), needs network.
    * ``piper``   - Piper ONNX voices, fully offline and cross-platform; this is
      the backend the Raspberry Pi 5 will use (aarch64 wheels exist).
    * ``phone``   - stub documenting the Flutter ``flutter_tts`` swap point.

Every engine returns the shared contract dict:
    {"result": {...}, "confidence": 1.0, "timestamp": ..., "status": "ok"}
Errors come back as ``status="error"`` with a readable message, never as an
exception escaping into the pipeline.
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import io
import json
import re
import sys
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from common.contract import FeatureResult, error, ok

from .audio import AudioError, frame_rms, save_wav
from .config import CONFIG, TTSConfig

ARABIC_LETTERS = re.compile(r"[\u0600-\u06FF]")
LATIN_LETTERS = re.compile(r"[A-Za-z]")

TEST_LINES: tuple[tuple[str, str], ...] = (
    ("ar", "أنا المساعد بتاعك. جاهز أساعدك."),
    ("ar", "مش متأكد، ممكن تعيد؟"),
    ("ar", "البطارية 87 بالمئة."),
    ("ar", "قبل ما أقرأ، ثبّت الورقة قدام الكاميرا."),
    ("en", "I am your assistant. Ready to help."),
    ("en", "I'm not sure, could you repeat?"),
    ("en", "Battery is 87 percent."),
    ("en", "Hold the page steady in front of the camera before reading."),
)

# Same sentence everywhere, so the only difference is the engine.
COMPARE_LINES: tuple[tuple[str, str], ...] = (
    ("ar", "أنا المساعد بتاعك. إيه اللي محتاجه؟"),
    ("en", "I am your assistant. What do you need?"),
)


class TTSError(RuntimeError):
    """Speech could not be produced (missing voice, network, empty audio)."""


@dataclass(frozen=True)
class RenderedSpeech:
    """Raw engine output before caching/playback."""

    audio: np.ndarray  # mono float32 in [-1, 1]
    sample_rate: int
    voice: str


def detect_language(text: str) -> str:
    """Return ``"ar"`` when Arabic letters dominate, otherwise ``"en"``.

    Digits and punctuation are ignored (they are language neutral); an empty
    string falls back to English.
    """
    arabic = len(ARABIC_LETTERS.findall(text))
    latin = len(LATIN_LETTERS.findall(text))
    return "ar" if arabic > 0 and arabic >= latin else "en"


def play_audio(audio: np.ndarray, sample_rate: int) -> float:
    """Play mono float32 audio and block until done; returns seconds played."""
    if audio.size == 0:
        raise AudioError("nothing to play")
    try:
        import sounddevice as sd
    except (ImportError, OSError) as exc:
        raise AudioError(f"sounddevice/PortAudio is not available: {exc}") from exc
    started = time.perf_counter()
    try:
        sd.play(np.ascontiguousarray(audio, dtype=np.float32), int(sample_rate))
        sd.wait()
    except Exception as exc:  # PortAudioError, bad device, ...
        raise AudioError(f"cannot play audio: {exc}") from exc
    finally:
        sd.stop()
    return time.perf_counter() - started


def _preload_onnxruntime() -> None:
    """Load onnxruntime before any WinRT import.

    On this Windows setup, importing the WinRT speech projection first makes a
    later ``import onnxruntime`` fail with "DLL initialization routine failed"
    (reproduced with both a bare import and a real synthesis). The pipeline
    needs both (OneCore TTS + Whisper VAD + wake word), so the safe order is
    enforced here. Missing onnxruntime is not an error: OneCore works alone.
    """
    try:
        import onnxruntime  # noqa: F401  (import for its side effect: DLL order)
    except Exception:  # noqa: BLE001 - optional for TTS-only use
        pass


def _decode_audio(data: bytes) -> tuple[np.ndarray, int]:
    """Decode WAV/MP3 bytes (thanks to libsndfile) into mono float32."""
    try:
        import soundfile as sf
    except (ImportError, OSError) as exc:
        raise TTSError(f"soundfile is required to decode speech audio: {exc}") from exc
    try:
        audio, sample_rate = sf.read(io.BytesIO(data), dtype="float32", always_2d=True)
    except Exception as exc:
        raise TTSError(f"cannot decode TTS audio: {exc}") from exc
    if audio.size == 0:
        raise TTSError("TTS engine returned empty audio")
    return audio.mean(axis=1).astype(np.float32, copy=False), int(sample_rate)


def _normalize(audio: np.ndarray, target_peak: float) -> np.ndarray:
    """Scale audio to ``target_peak`` so all engines have similar loudness.

    Accessibility matters here: OneCore Arabic peaks around 0.5 while Piper
    reaches 1.0. Gain is capped at 10x so near-silent output stays quiet
    instead of being amplified into noise.
    """
    if target_peak <= 0 or audio.size == 0:
        return audio
    peak = float(np.max(np.abs(audio)))
    if peak < 1e-4:
        return audio
    gain = min(target_peak / peak, 10.0)
    if abs(gain - 1.0) < 1e-3:
        return audio
    return (audio * gain).astype(np.float32, copy=False)


class TTSEngine(ABC):
    """Common behaviour for every backend: language, cache, playback, contract."""

    name = "base"

    def __init__(self, cfg: TTSConfig | None = None) -> None:
        self.cfg = cfg or CONFIG.tts
        self._cache_dir = Path(self.cfg.cache_dir)

    # -- the only method an engine has to implement ------------------------ #
    @abstractmethod
    def _render(self, text: str, language: str) -> RenderedSpeech:
        """Turn text into audio. Raise :class:`TTSError` on failure."""

    # -- public API -------------------------------------------------------- #
    def synthesize(self, text: str, language: str | None = None) -> FeatureResult:
        """Render text to a WAV file without playing it."""
        try:
            speech, payload = self._prepare(text, language)
        except TTSError as exc:
            return error(str(exc))
        except Exception as exc:  # noqa: BLE001 - engine boundary
            return error(f"{self.name} TTS failed: {exc}")
        return ok(payload, 1.0)

    def speak(self, text: str, language: str | None = None) -> FeatureResult:
        """Render and play text, blocking until the audio has finished."""
        try:
            speech, payload = self._prepare(text, language)
        except TTSError as exc:
            return error(str(exc))
        except Exception as exc:  # noqa: BLE001 - engine boundary
            return error(f"{self.name} TTS failed: {exc}")

        volume = max(0.0, min(1.0, float(self.cfg.volume)))
        audio = speech.audio if volume == 1.0 else speech.audio * volume
        try:
            played = play_audio(audio, speech.sample_rate)
        except AudioError as exc:
            return error(str(exc))
        return ok({**payload, "played_s": round(played, 3)}, 1.0)

    def close(self) -> None:
        """Release any loaded model. Safe to call more than once."""

    # -- internals --------------------------------------------------------- #
    def _voice_key(self, language: str) -> str:
        """Part of the cache key; engines override with their voice identity."""
        return self.name

    def _prepare(self, text: str, language: str | None) -> tuple[RenderedSpeech, dict]:
        cleaned = " ".join((text or "").split())
        if not cleaned:
            raise TTSError("empty text: nothing to say")

        lang = detect_language(cleaned) if language is None else language.strip().lower()
        if lang.startswith("ar"):
            lang = "ar"
        elif lang.startswith("en"):
            lang = "en"
        else:
            raise TTSError(f"unsupported language {language!r} (use 'ar' or 'en')")

        key = self._cache_key(cleaned, lang)
        if self.cfg.use_cache:
            cached = self._read_cache(key)
            if cached is not None:
                speech, meta = cached
                return speech, self._payload(cleaned, lang, speech, 0.0, True, meta.get("wav_path"))

        started = time.perf_counter()
        speech = self._render(cleaned, lang)
        render_s = time.perf_counter() - started
        if speech.audio.size == 0:
            raise TTSError(f"{self.name} returned empty audio")
        if speech.audio.ndim != 1:
            raise TTSError(f"{self.name} returned non-mono audio")
        speech = RenderedSpeech(
            audio=_normalize(speech.audio, self.cfg.target_peak),
            sample_rate=speech.sample_rate,
            voice=speech.voice,
        )

        wav_path = self._write_cache(key, cleaned, lang, speech) if self.cfg.use_cache else None
        return speech, self._payload(cleaned, lang, speech, render_s, False, wav_path)

    def _payload(
        self,
        text: str,
        language: str,
        speech: RenderedSpeech,
        render_s: float,
        cached: bool,
        wav_path: Path | None,
    ) -> dict:
        return {
            "text": text,
            "language": language,
            "backend": self.name,
            "voice": speech.voice,
            "sample_rate": speech.sample_rate,
            "duration_s": round(speech.audio.size / float(speech.sample_rate), 3),
            "rms": round(frame_rms(speech.audio), 4),
            "render_s": round(render_s, 3),
            "cached": cached,
            "wav_path": str(wav_path) if wav_path else None,
        }

    def _cache_key(self, text: str, language: str) -> str:
        raw = f"{self.name}|{self._voice_key(language)}|{language}|{text}|peak={self.cfg.target_peak}"
        return hashlib.sha1(raw.encode("utf-8")).hexdigest()[:16]

    def _write_cache(self, key: str, text: str, language: str, speech: RenderedSpeech) -> Path | None:
        try:
            self._cache_dir.mkdir(parents=True, exist_ok=True)
            path = self._cache_dir / f"{key}.wav"
            save_wav(path, speech.audio, speech.sample_rate)
            meta = {
                "text": text,
                "language": language,
                "backend": self.name,
                "voice": speech.voice,
                "sample_rate": speech.sample_rate,
            }
            path.with_suffix(".json").write_text(json.dumps(meta, ensure_ascii=False), encoding="utf-8")
            return path
        except (OSError, AudioError):
            return None  # caching is an optimisation, never a reason to fail

    def _read_cache(self, key: str) -> tuple[RenderedSpeech, dict] | None:
        path = self._cache_dir / f"{key}.wav"
        if not path.exists():
            return None
        try:
            import soundfile as sf

            audio, sample_rate = sf.read(str(path), dtype="float32", always_2d=True)
            if audio.size == 0:
                return None
            meta_path = path.with_suffix(".json")
            meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}
            speech = RenderedSpeech(
                audio=audio.mean(axis=1).astype(np.float32, copy=False),
                sample_rate=int(sample_rate),
                voice=str(meta.get("voice", "cached")),
            )
            return speech, {**meta, "wav_path": str(path)}
        except Exception:  # noqa: BLE001 - a broken cache entry must not break speech
            return None


# --------------------------------------------------------------------------- #
# Windows OneCore (offline, laptop default)
# --------------------------------------------------------------------------- #
class OneCoreTTS(TTSEngine):
    """Windows system voices through WinRT (offline, includes Arabic Hoda)."""

    name = "onecore"

    def _voice_key(self, language: str) -> str:
        wanted = self.cfg.voice_ar if language == "ar" else self.cfg.voice_en
        return f"{self.name}:{wanted}"

    def _render(self, text: str, language: str) -> RenderedSpeech:
        if sys.platform != "win32":
            raise TTSError(
                "the 'onecore' backend is Windows only; use backend='piper' on the Pi"
            )
        _preload_onnxruntime()
        try:
            from winrt.windows.media.speechsynthesis import SpeechSynthesizer
            from winrt.windows.storage.streams import DataReader
        except ImportError as exc:
            raise TTSError(
                "Windows OneCore TTS needs the winrt packages: "
                "pip install winrt-Windows.Media.SpeechSynthesis winrt-Windows.Storage.Streams "
                f"({exc})"
            ) from exc

        data, voice_name = asyncio.run(self._synthesize(text, language, SpeechSynthesizer, DataReader))
        audio, sample_rate = _decode_audio(data)
        return RenderedSpeech(audio, sample_rate, voice_name)

    async def _synthesize(self, text: str, language: str, synthesizer_cls, reader_cls) -> tuple[bytes, str]:
        wanted = self.cfg.voice_ar if language == "ar" else self.cfg.voice_en
        synthesizer = synthesizer_cls()
        voice = self._pick_voice(synthesizer, wanted)
        if voice is None:
            available = ", ".join(
                f"{v.display_name} ({v.language})" for v in synthesizer_cls.all_voices
            )
            raise TTSError(f"no installed voice matches {wanted!r}. Installed: {available}")
        synthesizer.voice = voice
        try:
            synthesizer.options.speaking_rate = float(self.cfg.rate)
        except Exception:  # noqa: BLE001 - optional property
            pass

        stream = await synthesizer.synthesize_text_to_stream_async(text)
        size = int(stream.size)
        if size <= 0:
            raise TTSError("OneCore returned an empty speech stream")
        reader = reader_cls(stream.get_input_stream_at(0))
        await reader.load_async(size)
        return bytes(reader.read_buffer(size)), voice.display_name

    @staticmethod
    def _pick_voice(synthesizer, wanted: str):
        wanted_lower = wanted.lower()
        candidates = list(synthesizer.__class__.all_voices)
        for voice in candidates:  # exact culture first (e.g. "ar-EG")
            if voice.language.lower() == wanted_lower:
                return voice
        for voice in candidates:  # then a culture prefix (e.g. "ar")
            if voice.language.lower().startswith(wanted_lower):
                return voice
        for voice in candidates:  # finally a display-name match
            if wanted_lower in voice.display_name.lower():
                return voice
        return None


# --------------------------------------------------------------------------- #
# edge-tts (online, best Arabic quality)
# --------------------------------------------------------------------------- #
class EdgeTTS(TTSEngine):
    """Microsoft Edge neural voices over the network (needs internet)."""

    name = "edge"

    def _voice_key(self, language: str) -> str:
        return self.cfg.edge_voice_ar if language == "ar" else self.cfg.edge_voice_en

    def _render(self, text: str, language: str) -> RenderedSpeech:
        try:
            import edge_tts
        except ImportError as exc:
            raise TTSError("edge-tts is not installed: pip install edge-tts") from exc

        voice = self._voice_key(language)
        try:
            data = asyncio.run(self._collect(edge_tts, text, voice))
        except Exception as exc:  # noqa: BLE001 - network / service failures
            raise TTSError(f"edge-tts failed (internet required): {exc}") from exc
        audio, sample_rate = _decode_audio(data)
        return RenderedSpeech(audio, sample_rate, voice)

    async def _collect(self, edge_tts, text: str, voice: str) -> bytes:
        rate = f"{round((float(self.cfg.rate) - 1.0) * 100):+d}%"
        volume = f"{round((float(self.cfg.volume) - 1.0) * 100):+d}%"
        communicate = edge_tts.Communicate(text, voice, rate=rate, volume=volume)
        buffer = bytearray()
        async for chunk in communicate.stream():
            if chunk.get("type") == "audio":
                buffer.extend(chunk["data"])
        if not buffer:
            raise TTSError("edge-tts returned no audio")
        return bytes(buffer)


# --------------------------------------------------------------------------- #
# Piper (offline, cross-platform, the Pi backend)
# --------------------------------------------------------------------------- #
class PiperTTS(TTSEngine):
    """Piper neural voices on ONNX Runtime (same code on Windows and the Pi)."""

    name = "piper"

    def __init__(self, cfg: TTSConfig | None = None) -> None:
        super().__init__(cfg)
        self._voices: dict[str, object] = {}

    def _model_path(self, language: str) -> Path:
        return Path(self.cfg.piper_voice_ar if language == "ar" else self.cfg.piper_voice_en)

    def _voice_key(self, language: str) -> str:
        return self._model_path(language).name

    def _render(self, text: str, language: str) -> RenderedSpeech:
        try:
            from piper import PiperVoice
        except ImportError as exc:
            raise TTSError(
                f"piper-tts is not importable ({exc}). Install it with: pip install piper-tts"
            ) from exc

        path = self._model_path(language)
        if not path.exists():
            raise TTSError(
                f"Piper voice file not found: {path}. Download the .onnx and .onnx.json "
                "from huggingface.co/rhasspy/piper-voices into voice/models/tts/."
            )

        voice = self._voices.get(str(path))
        if voice is None:
            try:
                voice = PiperVoice.load(str(path), use_cuda=bool(self.cfg.piper_use_gpu))
            except Exception as exc:  # noqa: BLE001 - corrupt/mismatched model
                raise TTSError(f"cannot load Piper voice {path.name}: {exc}") from exc
            self._voices[str(path)] = voice

        try:
            chunks = list(voice.synthesize(text))  # type: ignore[attr-defined]
        except Exception as exc:  # noqa: BLE001 - phonemisation / inference
            raise TTSError(f"Piper synthesis failed: {exc}") from exc
        if not chunks:
            raise TTSError("Piper produced no audio (no speakable text)")
        audio = np.concatenate([chunk.audio_float_array for chunk in chunks]).astype(np.float32, copy=False)
        return RenderedSpeech(audio, int(chunks[0].sample_rate), path.stem)

    def close(self) -> None:
        self._voices.clear()


# --------------------------------------------------------------------------- #
# Phone stub (Flutter flutter_tts)
# --------------------------------------------------------------------------- #
class PhoneTTS(TTSEngine):
    """Placeholder for the smartphone app, which speaks on the phone itself."""

    name = "phone"

    def _render(self, text: str, language: str) -> RenderedSpeech:
        raise TTSError(
            "phone backend: speech is produced by the Flutter app (flutter_tts); "
            "send it {text, language} instead of rendering on the Pi"
        )


ENGINES: dict[str, type[TTSEngine]] = {
    "onecore": OneCoreTTS,
    "edge": EdgeTTS,
    "piper": PiperTTS,
    "phone": PhoneTTS,
}


def create_tts(backend: str | None = None, cfg: TTSConfig | None = None) -> TTSEngine:
    """Build the configured engine (models are loaded lazily on first speech)."""
    config = cfg or CONFIG.tts
    name = (backend or config.backend or "").strip().lower()
    if name not in ENGINES:
        raise ValueError(f"unknown TTS backend {name!r}; choose from {sorted(ENGINES)}")
    return ENGINES[name](config)


# --------------------------------------------------------------------------- #
# CLI:  python -m voice.tts --backend onecore --test
# --------------------------------------------------------------------------- #
def _print_result(label: str, result: FeatureResult) -> None:
    data = result["result"]
    if result["status"] == "error":
        print(f"{label}  ERROR: {data['error']}")
        return
    played = f" | played {data['played_s']:5.2f}s" if "played_s" in data else ""
    print(
        f"{label}  {data['duration_s']:5.2f}s audio | render {data['render_s']:5.2f}s"
        f"{played} | voice {data['voice']} | {data['sample_rate']} Hz | "
        f"cached={data['cached']} | {data['wav_path']}"
    )


def _run_lines(engine: TTSEngine, play: bool, language: str | None) -> int:
    failures = 0
    for index, (line_language, text) in enumerate(TEST_LINES, start=1):
        if language and not line_language.startswith(language):
            continue
        label = f"[{engine.name}/{index}]"
        result = engine.speak(text) if play else engine.synthesize(text)
        _print_result(label, result)
        failures += result["status"] == "error"
    return failures


def _compare(names: list[str], play: bool) -> int:
    """Speak the same sentence in every engine, grouped by language."""
    engines: dict[str, TTSEngine] = {}
    failures = 0
    for name in names:
        try:
            engines[name] = create_tts(name)
        except ValueError as exc:
            print(f"[{name}] {exc}")
            failures += 1
    for language, text in COMPARE_LINES:
        print(f"\n=== {language} | {text} ===")
        for name, engine in engines.items():
            result = engine.speak(text) if play else engine.synthesize(text)
            _print_result(f"[{name}]", result)
            failures += result["status"] == "error"
    for engine in engines.values():
        engine.close()
    return failures


def main(argv: list[str] | None = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    parser = argparse.ArgumentParser(description="Render/play Arabic and English speech.")
    parser.add_argument("--backend", default=None, help="onecore | edge | piper | phone | all")
    parser.add_argument("--text", action="append", default=[], help="text to speak (repeatable)")
    parser.add_argument("--lang", default=None, help="force 'ar' or 'en'")
    parser.add_argument("--test", action="store_true", help="speak the built-in test lines")
    parser.add_argument("--compare", action="store_true", help="same sentence on every engine")
    parser.add_argument("--no-play", action="store_true", help="render to WAV without playing")
    args = parser.parse_args(argv)

    if not args.text and not args.test and not args.compare:
        parser.print_help()
        return 2

    backend = (args.backend or CONFIG.tts.backend).lower()
    names = [name for name in ENGINES if name != "phone"] if backend == "all" else [backend]

    if args.compare:
        return 1 if _compare(names, play=not args.no_play) else 0

    failures = 0
    for name in names:
        try:
            engine = create_tts(name)
        except ValueError as exc:
            print(f"[{name}] {exc}")
            failures += 1
            continue
        print(f"\n=== backend: {name} ===")
        if args.test:
            failures += _run_lines(engine, play=not args.no_play, language=args.lang)
        for text in args.text:
            result = engine.speak(text) if not args.no_play else engine.synthesize(text)
            _print_result(f"[{name}]", result)
            failures += result["status"] == "error"
        engine.close()
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
