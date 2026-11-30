"""Speech-to-text with faster-whisper (CTranslate2, CPU, int8).

The pipeline hands this module one trimmed utterance and gets the shared
contract back::

    {"result": {...}, "confidence": 0.0..1.0, "timestamp": ..., "status": ...}

``status="uncertain"`` means "the words are not reliable, ask the user to
repeat" - it is the STT half of the project rule that the assistant never
guesses.  ``status="error"`` carries the failure message.

Design notes measured on this laptop (see README):

* Input is peak-normalized before the model.  Whisper's log-mel front-end is
  largely gain-invariant, but normalizing keeps the numbers reproducible and
  makes ``result["gain"]`` visible when a clip is 20 dB too quiet.
* Language auto-detection is unreliable on 3-5 s command clips (it labelled
  quiet Egyptian Arabic as German in an early run), so callers should pass the
  session language.  ``language=None`` still works, for the benchmark.
* Silero VAD already ran in :mod:`voice.record`, so ``vad_filter`` stays off by
  default: no second model download and no second pass over the audio.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import sys
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

import numpy as np

from common.contract import FeatureResult, error, ok, uncertain

from .audio import AudioError, resample
from .config import BENCHMARK_DIR, CONFIG, SAMPLES_DIR, STTConfig

SAMPLE_RATE = 16_000  # what every Whisper checkpoint expects


class STTError(RuntimeError):
    """The model could not be loaded or the audio could not be decoded."""


# --------------------------------------------------------------------------- #
# Audio preparation
# --------------------------------------------------------------------------- #
def to_mono_float32(audio: np.ndarray) -> np.ndarray:
    """Return mono float32 samples in [-1, 1], flattening channels.

    Integer PCM is scaled by its dtype range *before* the channels are mixed
    (averaging int16 first promotes to float and skips the scaling, leaving
    samples in the thousands).
    """
    array = np.asarray(audio)
    if np.issubdtype(array.dtype, np.integer):
        info = np.iinfo(array.dtype)
        scale = float(max(abs(info.min), info.max))
        array = array.astype(np.float32) / scale
    else:
        array = array.astype(np.float32, copy=False)
    if array.ndim > 1:
        array = array.mean(axis=1)
    return np.nan_to_num(array, nan=0.0, posinf=0.0, neginf=0.0)


def peak_normalize(audio: np.ndarray, target_peak: float = 0.9) -> tuple[np.ndarray, float]:
    """Scale the clip so its loudest sample sits at ``target_peak``.

    Returns the signal and the gain that was applied (1.0 = untouched).
    Silence is returned unchanged rather than amplified into noise.
    """
    peak = float(np.max(np.abs(audio))) if audio.size else 0.0
    if peak < 1e-5 or target_peak <= 0:
        return audio, 1.0
    gain = float(target_peak) / peak
    return (audio * gain).astype(np.float32, copy=False), gain


def load_audio(path: str | Path, sample_rate: int = SAMPLE_RATE) -> np.ndarray:
    """Read a WAV/FLAC file as mono float32 at ``sample_rate``."""
    import soundfile as sf  # local: keeps module import cheap

    file_path = Path(path)
    if not file_path.exists():
        raise STTError(f"audio file not found: {file_path}")
    try:
        data, rate = sf.read(str(file_path), dtype="float32", always_2d=True)
    except Exception as exc:  # noqa: BLE001 - libsndfile raises many types
        raise STTError(f"cannot read {file_path.name}: {exc}") from exc
    if data.size == 0:
        raise STTError(f"audio file is empty: {file_path.name}")
    return resample(data.mean(axis=1), int(rate), sample_rate)


def _prepare(
    audio: np.ndarray | str | Path,
    sample_rate: int | None,
    cfg: STTConfig,
) -> tuple[np.ndarray, int]:
    """Turn ndarray/path input into 16 kHz mono float32."""
    if isinstance(audio, (str, Path)):
        return load_audio(audio, SAMPLE_RATE), SAMPLE_RATE
    samples = to_mono_float32(audio)
    if samples.size == 0:
        raise STTError("no audio samples")
    rate = int(sample_rate or SAMPLE_RATE)
    if rate != SAMPLE_RATE:
        if rate <= 0:
            raise STTError(f"invalid sample rate: {rate}")
        samples = resample(samples, rate, SAMPLE_RATE)
    return samples, SAMPLE_RATE


def _is_arabic(text: str) -> bool:
    """True when the text contains at least one Arabic letter."""
    return any("\u0600" <= char <= "\u06ff" for char in text)


def build_domain_prompt(
    language: str | None = None,
    max_per_command: int = 3,
    exclude: tuple[str, ...] | None = None,
) -> str:
    """Build a compact Whisper prompt from ``commands.json``.

    Whisper's decoder is primed with the fixed vocabulary, which on the 10-clip
    benchmark cut WER from 0.272 to 0.099 (base) without accepting any of the
    assistant's own replies.  ``language`` keeps the prompt to one language when
    the session language is known; ``None`` includes both.  ``exclude`` skips
    command ids (see ``STTConfig.prompt_exclude``).
    """
    from .intents import load_commands

    skipped = CONFIG.stt.prompt_exclude if exclude is None else exclude
    arabic: list[str] = []
    english: list[str] = []
    for command in load_commands():
        if command.id in skipped:
            continue
        arabic.extend([p for p in command.phrases if _is_arabic(p)][:max_per_command])
        english.extend([p for p in command.phrases if not _is_arabic(p)][:max_per_command])

    parts: list[str] = []
    if language in (None, "ar") and arabic:
        parts.append("أوامر المستخدم: " + "، ".join(arabic) + ".")
    if language in (None, "en") and english:
        parts.append("User commands: " + ", ".join(english) + ".")
    return " ".join(parts)


# --------------------------------------------------------------------------- #
# Engine
# --------------------------------------------------------------------------- #
@dataclass
class _ClipStats:
    """What was actually fed to the model (kept for the payload)."""

    audio_s: float
    peak: float
    rms: float
    gain: float


class WhisperSTT:
    """Faster-whisper on CPU with one loaded model per instance.

    The model is loaded lazily on the first :meth:`transcribe` call (or
    explicitly via :meth:`load`), because loading costs seconds and a caller
    that only needs the CLI help should not pay for it.
    """

    def __init__(
        self,
        cfg: STTConfig | None = None,
        model_size: str | None = None,
        language: str | None = None,
    ) -> None:
        self.cfg = cfg or CONFIG.stt
        self.model_size = model_size or self.cfg.model_size
        self.language = language if language is not None else self.cfg.language
        self._model: Any = None
        self._prompts: dict[str | None, str] = {}

    def _domain_prompt(self, language: str | None) -> str:
        """Cached domain prompt for one language (None = both)."""
        key = language if language in ("ar", "en") else None
        if key not in self._prompts:
            self._prompts[key] = build_domain_prompt(
                key, self.cfg.prompt_max_per_command
            )
        return self._prompts[key]

    # -- lifecycle --------------------------------------------------------- #
    @property
    def is_loaded(self) -> bool:
        """True once the CTranslate2 model is in memory."""
        return self._model is not None

    def load(self) -> "WhisperSTT":
        """Load the model now; raises :class:`STTError` on failure."""
        self._ensure_model()
        return self

    def close(self) -> None:
        """Free the model (the next transcribe call reloads it)."""
        self._model = None
        gc.collect()

    def __enter__(self) -> "WhisperSTT":
        return self.load()

    def __exit__(self, *exc_info: Any) -> bool:
        self.close()
        return False

    def _ensure_model(self) -> Any:
        if self._model is not None:
            return self._model
        try:
            from faster_whisper import WhisperModel
        except ImportError as exc:  # pragma: no cover - depends on the venv
            raise STTError(
                "faster-whisper is not installed; run "
                "'pip install -r requirements.txt'"
            ) from exc

        try:
            self.cfg.download_root.mkdir(parents=True, exist_ok=True)
            self._model = WhisperModel(
                self.model_size,
                device=self.cfg.device,
                compute_type=self.cfg.compute_type,
                cpu_threads=self.cfg.cpu_threads,
                download_root=str(self.cfg.download_root),
                local_files_only=self.cfg.local_files_only,
            )
        except Exception as exc:  # noqa: BLE001 - download/ctranslate2 errors
            raise STTError(
                f"cannot load Whisper '{self.model_size}' ({self.cfg.compute_type}): {exc}"
            ) from exc
        return self._model

    # -- inference --------------------------------------------------------- #
    def transcribe(
        self,
        audio: np.ndarray | str | Path,
        sample_rate: int | None = None,
        language: str | None = None,
        beam_size: int | None = None,
        initial_prompt: str | None = None,
    ) -> FeatureResult:
        """Transcribe one utterance and return the shared contract.

        ``language`` overrides the instance/config language for this call;
        pass ``"ar"`` or ``"en"`` to skip unreliable auto-detection.
        """
        started = time.perf_counter()
        load_s = 0.0
        try:
            samples, rate = _prepare(audio, sample_rate, self.cfg)
            samples, gain = peak_normalize(samples, self.cfg.input_peak)
            stats = _ClipStats(
                audio_s=samples.size / float(rate),
                peak=float(np.max(np.abs(samples))) if samples.size else 0.0,
                rms=float(np.sqrt(np.mean(np.square(samples, dtype=np.float64))))
                if samples.size
                else 0.0,
                gain=gain,
            )
            load_started = time.perf_counter()
            model = self._ensure_model()
            load_s = time.perf_counter() - load_started
            forced_language = language if language is not None else self.language
            prompt = initial_prompt if initial_prompt is not None else self.cfg.initial_prompt
            if prompt is None and self.cfg.auto_prompt:
                prompt = self._domain_prompt(forced_language)
            segments_iter, info = model.transcribe(
                samples,
                language=forced_language or None,
                task="transcribe",
                beam_size=beam_size or self.cfg.beam_size,
                best_of=max(1, beam_size or self.cfg.beam_size),
                vad_filter=self.cfg.vad_filter,
                vad_parameters={"min_silence_duration_ms": self.cfg.vad_min_silence_ms}
                if self.cfg.vad_filter
                else None,
                condition_on_previous_text=False,
                initial_prompt=prompt,
                without_timestamps=True,
                word_timestamps=False,
            )
            # faster-whisper streams segments lazily: the real work happens here.
            segments = list(segments_iter)
        except STTError as exc:
            return error(str(exc))
        except Exception as exc:  # noqa: BLE001 - never leak into the pipeline
            return error(f"transcription failed: {exc}")

        latency = time.perf_counter() - started - load_s
        text = " ".join(segment.text.strip() for segment in segments).strip()
        confidence, mean_logprob = segment_confidence(segments)
        detected_language = getattr(info, "language", None) or forced_language or ""
        language_probability = float(getattr(info, "language_probability", 0.0) or 0.0)

        payload = {
            "text": text,
            "language": detected_language,
            "language_probability": round(language_probability, 4),
            "language_forced": bool(forced_language),
            "segments": [
                {
                    "start": round(float(segment.start), 3),
                    "end": round(float(segment.end), 3),
                    "text": segment.text.strip(),
                    "avg_logprob": round(float(segment.avg_logprob), 4),
                    "no_speech_prob": round(float(segment.no_speech_prob), 4),
                }
                for segment in segments
            ],
            "mean_logprob": round(mean_logprob, 4),
            "model_size": self.model_size,
            "compute_type": self.cfg.compute_type,
            "beam_size": int(beam_size or self.cfg.beam_size),
            "prompt_chars": len(prompt or ""),
            "audio_s": round(stats.audio_s, 3),
            "load_s": round(load_s, 3),
            "latency_s": round(latency, 3),
            "rtf": round(latency / stats.audio_s, 4) if stats.audio_s > 0 else 0.0,
            "peak": round(stats.peak, 4),
            "rms": round(stats.rms, 5),
            "gain": round(stats.gain, 2),
        }

        if not text:
            payload["reason"] = "no speech recognized"
            return uncertain(payload, 0.0)
        if confidence < self.cfg.min_confidence:
            payload["reason"] = (
                f"confidence {confidence:.2f} below {self.cfg.min_confidence:.2f}"
            )
            return uncertain(payload, confidence)
        return ok(payload, confidence)


def segment_confidence(segments: Iterable[Any]) -> tuple[float, float]:
    """Map Whisper's per-segment ``avg_logprob`` to a 0..1 confidence.

    ``exp(avg_logprob)`` is the geometric mean token probability: ~0.8 for
    clean speech, ~0.45 when the decoder was unsure.  Segments are weighted by
    duration so a short confident fragment cannot hide a long bad one.
    """
    segments = list(segments)
    if not segments:
        return 0.0, 0.0
    weights = [max(0.05, float(segment.end) - float(segment.start)) for segment in segments]
    total = sum(weights)
    mean_logprob = sum(
        weight * float(segment.avg_logprob) for weight, segment in zip(weights, segments)
    ) / total
    if not math.isfinite(mean_logprob):
        return 0.0, mean_logprob
    return max(0.0, min(1.0, math.exp(mean_logprob))), mean_logprob


# --------------------------------------------------------------------------- #
# Benchmark
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class BenchCase:
    """One labeled clip: what was said, in which language, and where it came from."""

    key: str
    path: Path
    language: str
    reference: str
    group: str  # "recorded" (real mic) or "tts" (clean, known text)


def load_cases(
    samples_dir: Path = SAMPLES_DIR,
    include_tts: bool = True,
) -> list[BenchCase]:
    """Read the recorded manifest plus the clean TTS comparison clips."""
    cases: list[BenchCase] = []
    recorded_manifest = samples_dir / "manifest.json"
    if recorded_manifest.exists():
        data = json.loads(recorded_manifest.read_text(encoding="utf-8"))
        for key, entry in sorted(data.items()):
            path = samples_dir / str(entry.get("file", ""))
            if path.exists() and entry.get("text"):
                cases.append(
                    BenchCase(
                        key=key,
                        path=path,
                        language=str(entry.get("language", "en")),
                        reference=str(entry["text"]),
                        group="recorded",
                    )
                )

    tts_manifest = samples_dir / "tts_compare" / "manifest.json"
    if include_tts and tts_manifest.exists():
        data = json.loads(tts_manifest.read_text(encoding="utf-8"))
        for entry in data:
            path = samples_dir / "tts_compare" / str(entry.get("file", ""))
            if path.exists() and entry.get("text"):
                cases.append(
                    BenchCase(
                        key=f"tts_{path.stem}",
                        path=path,
                        language=str(entry.get("language", "en")),
                        reference=str(entry["text"]),
                        group="tts",
                    )
                )
    return cases


def _wer(references: list[str], hypotheses: list[str]) -> float:
    """Corpus word error rate on normalized text (0.0 = perfect)."""
    if not references:
        return 0.0
    import jiwer

    from .intents import normalize

    refs = [normalize(text) for text in references]
    hyps = [normalize(text) for text in hypotheses]
    return float(jiwer.wer(refs, hyps))


def _rss_mb() -> float:
    """Resident memory of this process, in MB."""
    try:
        import psutil
    except ImportError:  # pragma: no cover - psutil is in requirements
        return 0.0
    return psutil.Process().memory_info().rss / 1e6


def benchmark(
    model_sizes: Iterable[str],
    cfg: STTConfig | None = None,
    beam_size: int | None = None,
    cases: list[BenchCase] | None = None,
    initial_prompt: str | None = None,
    check_intents: bool = True,
) -> dict[str, Any]:
    """Run every clip through each model and collect accuracy/cost numbers."""
    cfg = cfg or CONFIG.stt
    bench_cases = cases if cases is not None else load_cases()
    if not bench_cases:
        raise STTError("no benchmark clips found (tests/audio_samples/manifest.json)")

    matcher = None
    if check_intents:
        from .intents import IntentMatcher

        matcher = IntentMatcher()

    results: list[dict[str, Any]] = []
    for size in model_sizes:
        rss_before = _rss_mb()
        started = time.perf_counter()
        engine = WhisperSTT(cfg=cfg, model_size=size).load()
        load_s = time.perf_counter() - started
        rss_loaded = _rss_mb()

        clips: list[dict[str, Any]] = []
        refs: list[str] = []
        hyps: list[str] = []
        per_language: dict[str, tuple[list[str], list[str]]] = {"ar": ([], []), "en": ([], [])}
        total_audio = total_latency = 0.0
        exact = intent_positive = false_accept = intent_negative = 0

        for case in bench_cases:
            result = engine.transcribe(
                case.path,
                language=case.language,
                beam_size=beam_size,
                initial_prompt=initial_prompt,
            )
            payload = result["result"]
            text = str(payload.get("text", "")) if isinstance(payload, dict) else ""
            if result["status"] == "error":
                text = ""

            refs.append(case.reference)
            hyps.append(text)
            if case.language in per_language:
                per_language[case.language][0].append(case.reference)
                per_language[case.language][1].append(text)
            total_audio += float(payload.get("audio_s", 0.0)) if isinstance(payload, dict) else 0.0
            total_latency += float(payload.get("latency_s", 0.0)) if isinstance(payload, dict) else 0.0
            if normalize_for_compare(text) == normalize_for_compare(case.reference):
                exact += 1

            intent = None
            if matcher is not None and text:
                decision = matcher.match(text)
                intent = {
                    "status": decision["status"],
                    "intent": (decision["result"] or {}).get("intent")
                    if isinstance(decision["result"], dict)
                    else None,
                    "confidence": round(decision["confidence"], 3),
                }
                # Clean TTS clips are system replies, not commands: a match is a
                # false accept.  Recorded clips are dictation-style requests, so
                # top-1 is reported but not scored as a hard pass/fail.
                if case.group == "tts":
                    intent_negative += 1
                    if decision["status"] == "ok":
                        false_accept += 1
                elif case.group == "recorded":
                    intent_positive += 1

            clips.append(
                {
                    "key": case.key,
                    "group": case.group,
                    "language": case.language,
                    "audio_s": payload.get("audio_s") if isinstance(payload, dict) else None,
                    "latency_s": payload.get("latency_s") if isinstance(payload, dict) else None,
                    "rtf": payload.get("rtf") if isinstance(payload, dict) else None,
                    "confidence": round(result["confidence"], 3),
                    "status": result["status"],
                    "reference": case.reference,
                    "text": text,
                    "intent": intent,
                }
            )

        engine.close()
        rss_after = _rss_mb()

        results.append(
            {
                "model": size,
                "compute_type": cfg.compute_type,
                "beam_size": int(beam_size or cfg.beam_size),
                "load_s": round(load_s, 2),
                "rss_loaded_mb": round(rss_loaded - rss_before, 1),
                "rss_after_mb": round(rss_after - rss_before, 1),
                "wer": round(_wer(refs, hyps), 4),
                "wer_ar": round(_wer(*per_language["ar"]), 4) if per_language["ar"][0] else None,
                "wer_en": round(_wer(*per_language["en"]), 4) if per_language["en"][0] else None,
                "exact": f"{exact}/{len(bench_cases)}",
                "audio_s": round(total_audio, 2),
                "latency_s": round(total_latency, 2),
                "rtf": round(total_latency / total_audio, 4) if total_audio else 0.0,
                "intent": {
                    "recorded_clips": intent_positive,
                    "tts_negative_clips": intent_negative,
                    "false_accepts": false_accept,
                },
                "clips": clips,
            }
        )

    return {
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "sample_rate": SAMPLE_RATE,
        "input_peak": cfg.input_peak,
        "min_confidence": cfg.min_confidence,
        "auto_prompt": cfg.auto_prompt,
        "prompt_max_per_command": cfg.prompt_max_per_command,
        "cases": len(bench_cases),
        "models": results,
    }


def normalize_for_compare(text: str) -> str:
    """The matcher's normalization, used for exact-match counts."""
    from .intents import normalize

    return normalize(text)


def _print_benchmark(report: dict[str, Any]) -> None:
    """Human-readable tables for the console."""
    print(
        f"{report['cases']} clips | input peak {report['input_peak']} | "
        f"min confidence {report['min_confidence']} | {report['generated_at']}"
    )
    header = (
        f"{'model':>6s} {'beam':>4s} {'WER':>6s} {'WER-ar':>7s} {'WER-en':>7s} "
        f"{'exact':>7s} {'RTF':>6s} {'latency':>8s} {'load':>6s} {'RSS':>8s}"
    )
    print("\n" + header)
    print("-" * len(header))
    for entry in report["models"]:
        wer_ar = "-" if entry["wer_ar"] is None else f"{entry['wer_ar']:.3f}"
        wer_en = "-" if entry["wer_en"] is None else f"{entry['wer_en']:.3f}"
        print(
            f"{entry['model']:>6s} {entry['beam_size']:>4d} {entry['wer']:>6.3f} "
            f"{wer_ar:>7s} {wer_en:>7s} {entry['exact']:>7s} {entry['rtf']:>6.2f} "
            f"{entry['latency_s']:>7.2f}s {entry['load_s']:>5.2f}s "
            f"{entry['rss_loaded_mb']:>+7.0f}M"
        )

    for entry in report["models"]:
        print(f"\n--- {entry['model']} transcripts")
        for clip in entry["clips"]:
            intent = clip.get("intent") or {}
            verdict = (
                f"{intent.get('status', '-'):9s} {str(intent.get('intent') or '-'):15s}"
                if intent
                else ""
            )
            print(f"  [{clip['status']:9s} c={clip['confidence']:.2f}] {clip['key']}")
            print(f"    ref: {clip['reference']}")
            print(f"    got: {clip['text']}")
            if verdict:
                print(f"    intent: {verdict}")


def main(argv: list[str] | None = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    parser = argparse.ArgumentParser(description="Speech-to-text (faster-whisper, CPU).")
    parser.add_argument("--file", help="transcribe one WAV file")
    parser.add_argument("--language", choices=("ar", "en"), help="force the language")
    parser.add_argument("--model", default=None, help="tiny | base | small (default from config)")
    parser.add_argument("--beam", type=int, default=None, help="beam size (default 1)")
    parser.add_argument("--prompt", default=None, help="initial prompt (domain priming)")
    parser.add_argument("--json", action="store_true", help="print the full contract JSON")
    parser.add_argument(
        "--benchmark",
        nargs="*",
        metavar="MODEL",
        help="benchmark models (default: tiny base) on tests/audio_samples",
    )
    parser.add_argument(
        "--json-out",
        default=str(BENCHMARK_DIR / "stt.json"),
        help="where the benchmark JSON is written",
    )
    parser.add_argument("--no-tts", action="store_true", help="benchmark recorded clips only")
    args = parser.parse_args(argv)

    if args.file:
        engine = WhisperSTT(model_size=args.model, language=args.language)
        result = engine.transcribe(args.file, beam_size=args.beam, initial_prompt=args.prompt)
        engine.close()
        if args.json:
            print(json.dumps(result, ensure_ascii=False, indent=2))
        else:
            payload = result["result"]
            print(f"status: {result['status']}  confidence: {result['confidence']:.3f}")
            if isinstance(payload, dict):
                print(f"text: {payload.get('text', '')}")
                print(
                    f"language: {payload.get('language')} "
                    f"({payload.get('language_probability')}) | "
                    f"{payload.get('audio_s')}s audio in {payload.get('latency_s')}s "
                    f"(RTF {payload.get('rtf')})"
                )
                if payload.get("reason"):
                    print(f"reason: {payload['reason']}")
            else:  # pragma: no cover - defensive
                print(payload)
        return 0 if result["status"] != "error" else 1

    if args.benchmark is not None:
        model_sizes = args.benchmark or ["tiny", "base"]
        try:
            report = benchmark(
                model_sizes,
                beam_size=args.beam,
                cases=load_cases(include_tts=not args.no_tts),
                initial_prompt=args.prompt,
            )
        except STTError as exc:
            print(f"error: {exc}")
            return 2
        _print_benchmark(report)
        out = Path(args.json_out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"\nJSON: {out}")
        return 0

    parser.print_help()
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
