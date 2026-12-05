"""Record wake-word eval data for wake_eval.py.

Positives:  python record_eval.py --env quiet --positives 30
Negatives:  python record_eval.py --env quiet --negative-minutes 30

Output: eval/<env>/positive/01.wav ...  and  eval/<env>/negative/neg_01.wav ...
Audio: 16 kHz, mono, 16-bit PCM WAV. Only sounddevice + numpy (already in the venv).
"""
from __future__ import annotations

import argparse
import sys
import threading
import time
import wave
from pathlib import Path

import numpy as np

try:  # reuse project settings when present
    from voice import audio as _proj_audio  # type: ignore
except Exception:  # pragma: no cover
    _proj_audio = None

SAMPLE_RATE = int(getattr(_proj_audio, "SAMPLE_RATE", 16000))
CHANNELS = 1
BLOCK = 1600  # 100 ms meter update


# ---------------------------------------------------------------- audio utils
def resample(x: np.ndarray, src: int, dst: int) -> np.ndarray:
    """Use the project's resampler if it has one, else plain linear interpolation."""
    if src == dst:
        return x
    for name in ("resample", "resample_audio"):
        fn = getattr(_proj_audio, name, None)
        if callable(fn):
            try:
                out = np.asarray(fn(x, src, dst), dtype=np.float32)
                return out
            except Exception:
                pass
    n = int(round(len(x) * dst / src))
    if n == 0:
        return x[:0]
    pos = np.linspace(0, len(x) - 1, n)
    return np.interp(pos, np.arange(len(x)), x).astype(np.float32)


def write_wav(path: Path, audio: np.ndarray, rate: int = SAMPLE_RATE) -> None:
    pcm = (np.clip(audio, -1.0, 1.0) * 32767.0).astype("<i2")
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(pcm.tobytes())


def meter(peak: float, width: int = 30) -> str:
    db = 20 * np.log10(max(peak, 1e-5))
    fill = int(np.clip((db + 60) / 60, 0, 1) * width)
    return f"[{'#' * fill}{'.' * (width - fill)}] peak {peak:0.2f} ({db:5.1f} dB)"


def capture(seconds: float, device=None, show_meter: bool = True):
    """Record `seconds` from the mic. Returns (float32 mono audio at SAMPLE_RATE, interrupted).

    On Ctrl+C it stops early and returns what it has so far with interrupted=True.
    """
    import sounddevice as sd

    rate = SAMPLE_RATE
    try:
        sd.check_input_settings(device=device, samplerate=rate, channels=1)
    except Exception:
        rate = int(sd.query_devices(device, "input")["default_samplerate"])
        print(f"  (mic does not support {SAMPLE_RATE} Hz, recording at {rate} Hz and converting)")
    chunks: list[np.ndarray] = []
    lock = threading.Lock()
    state = {"peak": 0.0}

    def cb(indata, frames, t, status):
        with lock:
            chunks.append(indata[:, 0].copy())
            state["peak"] = float(np.max(np.abs(indata)))

    interrupted = False
    total = int(seconds * rate)
    try:
        with sd.InputStream(samplerate=rate, channels=1, dtype="float32",
                            blocksize=int(rate * 0.1), device=device, callback=cb):
            got = 0
            while got < total:
                time.sleep(0.1)
                with lock:
                    got = sum(len(c) for c in chunks)
                    p = state["peak"]
                if show_meter:
                    print("\r  " + meter(p), end="", flush=True)
    except KeyboardInterrupt:
        interrupted = True
    if show_meter:
        print()
    with lock:
        data = np.concatenate(chunks) if chunks else np.zeros(0, np.float32)
    data = data[:total]
    return resample(data.astype(np.float32), rate, SAMPLE_RATE), interrupted


# ---------------------------------------------------------------- helpers
def check_targets(paths, overwrite: bool) -> None:
    existing = [p for p in paths if p.exists()]
    if existing and not overwrite:
        print(f"\nSTOP: {existing[0]} already exists ({len(existing)} file(s) would be overwritten).")
        print("Nothing was changed. Options:")
        print("  --start N     continue numbering from N")
        print("  --overwrite   replace the old files")
        raise SystemExit(2)


def run_positives(env_dir: Path, count: int, seconds: float, start: int, overwrite: bool,
                  device=None, input_fn=input) -> int:
    out = env_dir / "positive"
    check_targets([out / f"{i:02d}.wav" for i in range(start, start + count)], overwrite)
    print(f"\nWriting to: {out}")
    print(f"Target: {count} clips of {seconds:g} s each. Type q then Enter to stop early.")
    print("Tip: change distance (30 cm, 1 m, 3 m) and loudness (soft, normal, loud) every clip.")
    print("نصيحة: غيّر المسافة وعلو الصوت في كل مرة.\n")
    done = 0
    for i in range(start, start + count):
        ans = input_fn(f"[{done}/{count}] Clip {i:02d}: press Enter, then say 'Hey Vision' (q = quit) > ")
        if ans.strip().lower() == "q":
            break
        print("  Recording... speak now")
        audio, interrupted = capture(seconds, device)
        if len(audio):
            write_wav(out / f"{i:02d}.wav", audio)
            done += 1
            print(f"  saved {i:02d}.wav")
        if interrupted:
            break
    print(f"\nDone: {done} clip(s) in {out}")
    if done < count:
        print("Next: run the same command with --start to add more, or go to the next environment.")
    else:
        print("Next: record negatives for this environment (--negative-minutes 30).")
    return done


def run_negatives(env_dir: Path, minutes: float, chunk_minutes: float, start: int,
                  overwrite: bool, device=None) -> int:
    out = env_dir / "negative"
    n_chunks = int(np.ceil(minutes / chunk_minutes - 1e-9))
    check_targets([out / f"neg_{i:02d}.wav" for i in range(start, start + n_chunks)], overwrite)
    print(f"\nWriting to: {out}")
    print(f"Recording {minutes:g} min in chunks of {chunk_minutes:g} min. Do NOT say 'Hey Vision'.")
    print("Talk normally, let the real noise of this environment play. Ctrl+C stops and saves.\n")
    remaining = minutes * 60.0
    saved_s = 0.0
    files = 0
    for k in range(n_chunks):
        secs = min(chunk_minutes * 60.0, remaining)
        idx = start + k
        print(f"Chunk {idx:02d} ({k + 1}/{n_chunks}), {secs / 60:.1f} min...")
        audio, interrupted = capture(secs, device)
        if len(audio):
            write_wav(out / f"neg_{idx:02d}.wav", audio)
            files += 1
            saved_s += len(audio) / SAMPLE_RATE
            print(f"  saved neg_{idx:02d}.wav ({len(audio) / SAMPLE_RATE / 60:.1f} min)")
        remaining -= secs
        if interrupted:
            print("\nStopped with Ctrl+C. Everything recorded so far was saved.")
            break
    print(f"\nDone: {files} file(s), {saved_s / 60:.1f} min total in {out}")
    print("Next: record another environment, or run wake_eval.py (see docs/wake_eval_howto.md).")
    return files


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Record wake-word eval clips.")
    ap.add_argument("--env", required=True, help="environment name, e.g. quiet, fan, tv, walking")
    ap.add_argument("--eval-dir", default="eval")
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--positives", type=int, metavar="N", help="record N 'Hey Vision' clips")
    g.add_argument("--negative-minutes", type=float, metavar="M", help="record M minutes of no-wake-word audio")
    ap.add_argument("--seconds", type=float, default=2.5, help="positive clip length (default 2.5)")
    ap.add_argument("--chunk-minutes", type=float, default=5.0, help="negative chunk length (default 5)")
    ap.add_argument("--start", type=int, default=1, help="first file number (default 1)")
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--device", default=None, help="input device index or name (optional)")
    a = ap.parse_args(argv)
    device = int(a.device) if a.device and a.device.isdigit() else a.device
    env_dir = Path(a.eval_dir) / a.env
    if a.positives is not None:
        run_positives(env_dir, a.positives, a.seconds, a.start, a.overwrite, device)
    else:
        run_negatives(env_dir, a.negative_minutes, a.chunk_minutes, a.start, a.overwrite, device)
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        print("\nStopped.")
        sys.exit(130)
