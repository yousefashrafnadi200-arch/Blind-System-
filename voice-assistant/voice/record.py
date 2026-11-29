"""Record the STT benchmark utterances with the Silero endpointer.

Run this after the VAD change so the benchmark measures the real pipeline, not
an 8-second cap. Each clip is saved with its exact transcript in
``tests/audio_samples/manifest.json``; the STT benchmark uses that text as
ground truth for WER.

    python -m voice.record --list          # find the right microphone
    python -m voice.record                 # record all four prompts
    python -m voice.record --only ar_read_01
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass, replace
from datetime import datetime, timezone
from itertools import chain
from pathlib import Path

from .audio import AudioError, MicSource, list_input_devices, record_utterance, save_wav
from .config import CONFIG, SAMPLES_DIR, AudioConfig
from .vad import VADError, create_vad


@dataclass(frozen=True)
class Prompt:
    """One benchmark clip: file stem, language and the exact spoken text."""

    name: str
    language: str
    text: str


RECORD_SCRIPT: tuple[Prompt, ...] = (
    Prompt(
        name="ar_read_01",
        language="ar",
        text="اقرا الورقة دي من فضلك، عايز أعرف المكتوب فيها.",
    ),
    Prompt(
        name="ar_around_01",
        language="ar",
        text="قولي إيه الحاجات اللي حواليا دلوقتي.",
    ),
    Prompt(
        name="en_read_01",
        language="en",
        text="Please read this page for me, I want to know what is written on it.",
    ),
    Prompt(
        name="en_around_01",
        language="en",
        text="Tell me what objects are around me right now.",
    ),
)

MANIFEST = SAMPLES_DIR / "manifest.json"


def _drain(stream, seconds: float, frame_ms: int) -> None:
    """Consume and discard microphone frames so the next clip starts clean."""
    frames = max(1, int(seconds * 1000 / max(1, frame_ms)))
    for _ in range(frames):
        try:
            next(stream)
        except StopIteration:
            return


def _collect(stream, seconds: float, frame_ms: int) -> list:
    """Read ``seconds`` of frames and *keep* them.

    The old recorder drained the countdown, so a speaker who started early lost
    the first words (measured: ~0.5-1.0 s missing from every clip).  Holding the
    frames instead means early speech is recorded normally.
    """
    frames = max(1, int(seconds * 1000 / max(1, frame_ms)))
    held = []
    for _ in range(frames):
        try:
            held.append(next(stream))
        except StopIteration:
            break
    return held


def _load_manifest(path: Path = MANIFEST) -> dict[str, dict]:
    if not path.exists():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}
    return data if isinstance(data, dict) else {}


def _write_manifest(recordings: dict[str, dict], path: Path = MANIFEST) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(recordings, ensure_ascii=False, indent=2, sort_keys=True),
        encoding="utf-8",
    )


def _pick(prompts: tuple[Prompt, ...], only: list[str] | None) -> tuple[Prompt, ...]:
    if not only:
        return prompts
    wanted = {name.strip() for name in only}
    known = {prompt.name for prompt in prompts}
    unknown = wanted - known
    if unknown:
        raise SystemExit(f"unknown prompt(s): {', '.join(sorted(unknown))}; choose from {sorted(known)}")
    return tuple(prompt for prompt in prompts if prompt.name in wanted)


def record_all(
    prompts: tuple[Prompt, ...],
    cfg: AudioConfig,
    device: int | str | None,
    output_dir: Path,
    pause_s: float = 3.0,
) -> dict[str, dict]:
    """Record every prompt through one open microphone stream."""
    detector = None
    if (cfg.vad_backend or "energy").strip().lower() == "silero":
        try:
            detector = create_vad(cfg, load=True)
        except VADError as exc:
            raise SystemExit(
                f"Silero VAD is required for this recording: {exc}\n"
                "Download the model or run with --no-vad (energy endpointing)."
            ) from exc

    source = MicSource(cfg, device=device)
    stream = source.frames()
    manifest = _load_manifest()
    results: dict[str, dict] = {}

    try:
        _drain(stream, 1.0, source.frame_ms)  # let the device settle
        for index, prompt in enumerate(prompts, start=1):
            print(f"\n[{index}/{len(prompts)}] {prompt.name} ({prompt.language})")
            print(f"  Say: {prompt.text}")
            print("  RECORDING (speak now; starting early is fine)")

            # Keep the countdown audio instead of draining it: the speaker often
            # starts as soon as the sentence is on screen, and the old drain
            # threw those first words away.
            held = _collect(stream, pause_s, source.frame_ms)
            rec_cfg = replace(
                cfg,
                no_speech_timeout_s=max(cfg.no_speech_timeout_s, pause_s + 8.0),
            )
            utterance = record_utterance(
                source, rec_cfg, frames=chain(held, stream), vad=detector
            )
            if not utterance.speech_detected:
                print("  No speech detected. Skipping (re-run with --only to retry).")
                continue

            path = save_wav(output_dir / f"{prompt.name}.wav", utterance.audio, source.sample_rate)
            entry = {
                "file": path.name,
                "path": str(path),
                "language": prompt.language,
                "text": prompt.text,
                "sample_rate": source.sample_rate,
                "duration_s": round(utterance.duration_s, 3),
                "peak_rms": round(utterance.peak_rms, 4),
                "speech_detected": utterance.speech_detected,
                "endpointing": "energy" if detector is None else "silero",
                "vad_threshold": cfg.vad_threshold,
                "vad_min_silence_ms": cfg.vad_min_silence_ms,
                "recorded_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            }
            manifest[prompt.name] = entry
            results[prompt.name] = entry
            _write_manifest(manifest)
            print(
                f"  saved {path.name}: {utterance.duration_s:.2f}s "
                f"(peak rms {utterance.peak_rms:.3f})"
            )
    finally:
        try:
            stream.close()  # type: ignore[union-attr]
        except Exception:
            pass
        source.close()

    return results


def main(argv: list[str] | None = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    parser = argparse.ArgumentParser(description="Record STT benchmark clips with Silero VAD.")
    parser.add_argument("--list", action="store_true", help="list input devices and exit")
    parser.add_argument("--only", action="append", default=[], help="record one prompt by name")
    parser.add_argument("--device", default=None, help="input device index or name")
    parser.add_argument("--output", default=str(SAMPLES_DIR), help="output directory")
    parser.add_argument("--pause", type=float, default=3.0, help="seconds the prompt stays on screen (audio is kept, not discarded)")
    parser.add_argument("--no-vad", action="store_true", help="use energy endpointing (debug)")
    args = parser.parse_args(argv)

    if args.list:
        try:
            devices = list_input_devices()
        except AudioError as exc:
            print(f"error: {exc}")
            return 2
        print(f"{'index':>5}  {'channels':>8}  {'rate':>7}  name")
        for device in devices:
            print(
                f"{device['index']:>5}  {device['input_channels']:>8}  "
                f"{device['default_samplerate']:>7.0f}  {device['name']}"
            )
        return 0

    device: int | str | None = args.device
    if isinstance(device, str) and device.isdigit():
        device = int(device)

    cfg = CONFIG.audio
    if args.no_vad:
        cfg = replace(cfg, vad_backend="energy")

    prompts = _pick(RECORD_SCRIPT, args.only)
    print("Recording STT benchmark clips.")
    print(
        "The recorder starts as soon as the sentence appears; starting to speak "
        "early is fine. A pause longer than "
        f"{cfg.vad_min_silence_ms} ms ends a clip."
    )
    try:
        results = record_all(prompts, cfg, device, Path(args.output), pause_s=args.pause)
    except AudioError as exc:
        print(f"error: {exc}")
        return 2

    if not results:
        print("\nNothing recorded.")
        return 1

    print("\nSummary")
    for prompt in prompts:
        entry = results.get(prompt.name)
        if entry is None:
            print(f"  {prompt.name:16s} MISSING")
        else:
            print(f"  {prompt.name:16s} {entry['duration_s']:5.2f}s  {entry['text']}")
    print(f"\nManifest: {MANIFEST}")
    print("Next: the STT benchmark (tiny vs base) will run on these clips.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
