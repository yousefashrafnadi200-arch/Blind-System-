"""Measure wake-word FRR / FAR per environment through the LIVE detector path.

Folder layout (16 kHz mono wav preferred; other rates are resampled by load_audio):
    eval/<env>/positive/*.wav   one "Hey Vision" per clip, recorded in that environment
    eval/<env>/negative/*.wav   long recordings (minutes) with NO wake word:
                                room noise, TV, music, other people talking, your own
                                normal speech, keyboard, fan.
Run from the voice-assistant folder:
    python wake_eval.py --eval-dir eval --model voice/models/wake/hey_vision.onnx
Output: per-environment table + threshold sweep (CSV: wake_eval.csv).
FRR  = positive clips with no wake / positive clips.
FAR  = false wakes per hour of negative audio.
Frames are fed 480 samples at a time, with a simulated clock, exactly like MicSource.
The STT verifier is not used here, so this measures the acoustic stage on its own.
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np

from voice.config import CONFIG
from voice.stt import load_audio
from voice.wake import SAMPLE_RATE, WakeWordDetector

FS = 480


def run_clip(det: WakeWordDetector, audio: np.ndarray, threshold: float, pad_s: float = 1.0) -> int:
    """Number of wakes fired while streaming one clip (with 1 s lead-in and tail)."""
    det.threshold = threshold
    det.reset()
    pad = np.zeros(int(pad_s * SAMPLE_RATE), dtype=np.float32)
    sig = np.concatenate([pad, audio.astype(np.float32), pad])
    fires = 0
    for i in range(0, sig.size - FS + 1, FS):
        if det.detect(sig[i : i + FS], now=i / SAMPLE_RATE):
            fires += 1
    return fires


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--eval-dir", default="eval")
    ap.add_argument("--model", default=None)
    ap.add_argument("--thresholds", default="0.5,0.7,0.8,0.9,0.95,0.99,0.995")
    ap.add_argument("--csv", default="wake_eval.csv")
    args = ap.parse_args()
    ths = [float(x) for x in args.thresholds.split(",")]
    det = WakeWordDetector(CONFIG.wake, model_path=args.model, verifier=None).load()
    rows = []
    for env in sorted(p for p in Path(args.eval_dir).iterdir() if p.is_dir()):
        pos = sorted((env / "positive").glob("*.wav"))
        neg = sorted((env / "negative").glob("*.wav"))
        pos_a = [load_audio(p, SAMPLE_RATE) for p in pos]
        neg_a = [load_audio(p, SAMPLE_RATE) for p in neg]
        neg_hours = sum(a.size for a in neg_a) / SAMPLE_RATE / 3600.0
        for th in ths:
            missed = sum(1 for a in pos_a if run_clip(det, a, th) == 0)
            false = sum(run_clip(det, a, th, pad_s=0.0) for a in neg_a)
            frr = missed / len(pos_a) if pos_a else float("nan")
            far = false / neg_hours if neg_hours else float("nan")
            rows.append([env.name, th, len(pos_a), missed, round(frr, 3), round(neg_hours, 3), false, round(far, 2)])
    head = ["env", "threshold", "n_pos", "missed", "FRR", "neg_hours", "false_wakes", "FAR_per_hour"]
    print("\t".join(head))
    for r in rows:
        print("\t".join(str(x) for x in r))
    with open(args.csv, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(head)
        w.writerows(rows)
    print(f"\nwrote {args.csv}. Pick the lowest threshold with FAR <= 1/hour in EVERY env, then read FRR.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
