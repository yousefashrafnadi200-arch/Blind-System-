"""Train a custom 'Hey Vision' wake model locally — no account, no company.

The model is a small logistic classifier on top of openWakeWord's frozen
Google speech embeddings (16 frames x 96 dims). It is exported as ONNX in the
exact shape openWakeWord expects, so ``WakeWordDetector`` loads it like any
other keyword model. Training data is generated with the local TTS engines
plus the project's existing speech/noise clips.

Honest caveat: TTS-trained wake words generalise imperfectly to a real human
voice. The reported FRR on synthetic positives is optimistic; FRR on real
recordings (``tests/audio_samples/wake/``) is reported separately when present.

Usage:
    python -m voice.train_wake                  # generate + train + evaluate
    python -m voice.train_wake --skip-generate  # reuse cached clips
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from dataclasses import replace
from pathlib import Path

import numpy as np

from .config import BENCHMARK_DIR, CONFIG, MODELS_DIR, VoiceConfig
from .intents import load_commands
from .stt import load_audio, load_cases
from .tts import create_tts
from .wake import (
    WakeWordDetector,
    _noise_clips,
    recorded_positives,
)

SAMPLE_RATE = 16_000
FRAME_SAMPLES = 1280  # 80 ms, same as WakeWordDetector
WINDOW_FRAMES = 16  # 1.28 s, the window openWakeWord keyword models consume
EMBED_DIMS = 96
PAD_SECONDS = 2.5  # enough frames for several training windows per clip
THRESHOLD = 0.99  # logistic scores saturate; 0.5 falsely accepts real speech

POSITIVE_PHRASES = (
    "Hey Vision",
    "Hey, Vision",
    "Hi Vision",
    "Hey vision.",
    "Hey Vission",
    "Hay Vision",
    "Hey Vizion",
    "Hey Vi-sion",
    "Hey vision!",
    "Hey, vision",
)
DISTRACTORS = (
    "Hey Jarvis",
    "Hello Vision",
    "Vision",
    "Hey there",
    "Hey you",
    "OK Vision",
    "Hey visit",
    "Hey, what's up",
    "Hey, listen",
    "This is vision",
)
HOLDOUT_PHRASES = (
    "Could you tell me the time please",
    "The weather is quite nice today",
    "Please call my mother after lunch",
    "I left my keys on the table",
    "We should leave before sunset",
    "Do you know where my phone is",
    "This document is very important",
    "The bus arrives at half past six",
    "My favourite colour is blue",
    "Let us meet at the station",
)

EN_NEGATIVE_SENTENCES = (
    "I would like a cup of tea please",
    "The meeting starts in ten minutes",
    "Could you open the window",
    "My brother lives in another city",
    "I need to buy some milk",
    "It was raining all morning",
    "Please send me the report",
    "The train was delayed again",
    "She is reading a book on the sofa",
    "We had dinner at seven",
    "I cannot find my glasses",
    "Turn the light on please",
    "The neighbours are very quiet",
    "I enjoy walking in the park",
    "Call me when you arrive",
    "This soup needs more salt",
    "He works at the university",
    "The shop closes at eight",
    "I left the document at home",
    "Could you repeat that slowly",
    "The children are playing outside",
    "I have a doctor's appointment",
    "What time does the film start",
    "The garden looks beautiful today",
    "Please close the door behind you",
    "I will be back in an hour",
    "We need to clean the kitchen",
    "The phone battery is low",
    "I like this song very much",
    "Take the second street on the right",
    "The library is open until six",
    "My sister is a teacher",
    "It is getting cold outside",
    "Can you help me with this box",
    "The cat is sleeping under the chair",
    "I watched a good film last night",
    "We are having guests tomorrow",
    "The price is too expensive",
    "Write your name at the top",
    "I forgot my umbrella again",
)

EN_VOICES = ("David", "Zira", "Mark")
RATES = (0.9, 1.0, 1.1)


def _stable_name(text: str, voice: str, rate: float, backend: str) -> str:
    """Short deterministic filename for a generated TTS clip."""
    digest = hashlib.md5(f"{backend}|{text}|{voice}|{rate}".encode("utf-8")).hexdigest()[:10]
    return f"{digest}_{voice}_{rate:.1f}"


def _synthesize(
    text: str,
    voice: str,
    rate: float,
    target: Path,
    backend: str = "onecore",
    cfg: VoiceConfig | None = None,
    language: str = "en",
) -> Path | None:
    """Render one clip to ``target``; skip when it already exists."""
    if target.exists() and target.stat().st_size > 1000:
        return target
    base = cfg or CONFIG
    tts_cfg = replace(base.tts, voice_en=voice, voice_ar=voice, rate=rate)
    try:
        engine = create_tts(backend, tts_cfg)
    except Exception:  # noqa: BLE001 - an unavailable backend is not fatal
        return None
    try:
        result = engine.synthesize(text, language=language)
    except Exception:  # noqa: BLE001
        return None
    finally:
        engine.close()
    if result["status"] != "ok":
        return None
    source = Path(result["result"].get("wav_path") or "")
    if not source.exists():
        return None
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(source.read_bytes())
    return target


def generate_clips(directory: Path) -> dict[str, list[Path]]:
    """Create synthetic positives/negatives, plus gain/noise augmentations."""
    positive_dir = directory / "positive"
    negative_dir = directory / "negative"
    for path in (positive_dir, negative_dir):
        path.mkdir(parents=True, exist_ok=True)

    positives: list[Path] = []
    for backend in ("onecore", "edge"):
        voices = EN_VOICES if backend == "onecore" else ("Aria",)
        rates = RATES if backend == "onecore" else (1.0,)
        for voice in voices:
            for rate in rates:
                for phrase in POSITIVE_PHRASES:
                    name = _stable_name(phrase, voice, rate, backend)
                    path = _synthesize(
                        phrase, voice, rate, positive_dir / f"p__{name}.wav", backend
                    )
                    if path is not None:
                        positives.append(path)

    from .tts import detect_language

    negatives: list[Path] = []
    command_phrases = [phrase for spec in load_commands() for phrase in spec.phrases]
    for index, phrase in enumerate(command_phrases):
        name = f"cmd{index:03d}"
        language = detect_language(phrase)
        voice = "Hoda" if language == "ar" else "David"
        path = _synthesize(
            phrase, voice, 1.0, negative_dir / f"n__{name}.wav", language=language
        )
        if path is not None:
            negatives.append(path)
    for voice in EN_VOICES:
        for phrase in DISTRACTORS + EN_NEGATIVE_SENTENCES:
            name = _stable_name(phrase, voice, 1.0, "onecore")
            path = _synthesize(phrase, voice, 1.0, negative_dir / f"n__{name}.wav")
            if path is not None:
                negatives.append(path)
    negatives.extend(case.path for case in _noise_clips(directory / "noise"))

    # Gain/noise augmentation. The "group" prefix (before "__") keeps the
    # original and its variants in the same train/validation split.
    rng = np.random.default_rng(42)
    for bucket in (positives, negatives):
        augmented: list[Path] = []
        for source in list(bucket):
            if "__" not in source.stem:  # e.g. generated noise clips
                continue
            audio = load_audio(source, SAMPLE_RATE)
            for label, variant in (
                ("quiet", audio * 0.45),
                ("noisy", audio + rng.normal(0, 0.004, audio.size).astype(np.float32)),
            ):
                target = source.with_name(f"{source.stem}__{label}.wav")
                if not target.exists():
                    import soundfile as sf

                    sf.write(str(target), variant, SAMPLE_RATE, subtype="PCM_16")
                augmented.append(target)
        bucket.extend(augmented)
    return {"positive": positives, "negative": negatives}


def _group(path: Path) -> str:
    """Clip identity before augmentation (prevents train/val leakage)."""
    parts = path.stem.split("__")
    return "__".join(parts[:2])  # e.g. "p__abcd1234", shared with its augmentations


def _windows_from_clip(
    path: Path,
    label: int,
    max_windows: int = 4,
    stride: int = 2,
) -> tuple[list[np.ndarray], list[int]]:
    """Collect the *streaming* windows the live detector would see.

    Using ``AudioFeatures._get_embeddings`` (offline) produces slightly
    different features from the 80 ms streaming path, which made the exported
    model fire on everything. Feeding 1280-sample frames one at a time keeps
    training and inference perfectly aligned.
    """
    try:
        audio = load_audio(path, SAMPLE_RATE)
    except Exception:  # noqa: BLE001 - a bad clip must not kill training
        return [], []
    if audio.size == 0:
        return [], []
    padded = np.zeros(int(SAMPLE_RATE * PAD_SECONDS), dtype=np.float32)
    padded[: min(audio.size, padded.size)] = audio[: padded.size]
    preprocessor = _make_features()
    initial = int(preprocessor.feature_buffer.shape[0])
    windows: list[np.ndarray] = []
    frames = 0
    for start in range(0, padded.size, FRAME_SAMPLES):
        frame = padded[start : start + FRAME_SAMPLES]
        if frame.size < FRAME_SAMPLES:
            frame = np.pad(frame, (0, FRAME_SAMPLES - frame.size))
        pcm = np.clip(frame * 32767.0, -32768, 32767).astype(np.int16)
        try:
            preprocessor(pcm)
        except Exception:  # noqa: BLE001
            return [], []
        frames += 1
        if frames < 5 or int(preprocessor.feature_buffer.shape[0]) - initial < WINDOW_FRAMES:
            continue  # openWakeWord also zeroes the first 5 frames
        if frames % stride:
            continue  # configurable stride; negatives need whole-clip coverage
        window = preprocessor.get_features(WINDOW_FRAMES)[0].reshape(-1).copy()
        windows.append(window)
        if len(windows) >= max_windows:
            break
    return windows, [label] * len(windows)


def _make_features() -> object:
    from openwakeword.utils import AudioFeatures

    wake = CONFIG.wake
    return AudioFeatures(
        melspec_model_path=str(wake.melspec_model),
        embedding_model_path=str(wake.embedding_model),
        inference_framework="onnx",
    )


def _export_onnx(coef: np.ndarray, intercept: np.ndarray, target: Path) -> None:
    """Export a logistic model as a [1,16,96] -> [1,1] probability ONNX graph."""
    from onnx import TensorProto, helper, numpy_helper

    weight = np.asarray(coef, dtype=np.float32).reshape(-1, 1)  # (1536, 1)
    bias = np.asarray(intercept, dtype=np.float32).reshape(1)  # (1,)
    initializers = [
        numpy_helper.from_array(weight, name="W"),
        numpy_helper.from_array(bias, name="B"),
    ]
    nodes = [
        helper.make_node("Flatten", ["input"], ["flat"], axis=1),
        helper.make_node("Gemm", ["flat", "W", "B"], ["logit"], transB=0),
        helper.make_node("Sigmoid", ["logit"], ["output"]),
    ]
    graph = helper.make_graph(
        nodes,
        "hey_vision",
        [helper.make_tensor_value_info("input", TensorProto.FLOAT, [1, WINDOW_FRAMES, EMBED_DIMS])],
        [helper.make_tensor_value_info("output", TensorProto.FLOAT, [1, 1])],
        initializers,
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)])
    model.ir_version = 9
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(model.SerializeToString())


def _export_mlp_onnx(classifier, target: Path) -> None:
    """Export an sklearn MLP as [1,16,96] -> [1,1] probability ONNX."""
    from onnx import TensorProto, helper, numpy_helper

    initializers = []
    nodes = [helper.make_node("Flatten", ["input"], ["layer_0"], axis=1)]
    for index, (coef, intercept) in enumerate(
        zip(classifier.coefs_, classifier.intercepts_)
    ):
        w_name, b_name = f"W{index}", f"B{index}"
        initializers.append(
            numpy_helper.from_array(np.asarray(coef, dtype=np.float32), name=w_name)
        )
        initializers.append(
            numpy_helper.from_array(np.asarray(intercept, dtype=np.float32), name=b_name)
        )
        out = "output" if index == len(classifier.coefs_) - 1 else f"layer_{index + 1}"
        nodes.append(helper.make_node("MatMul", [f"layer_{index}", w_name], [f"mm_{index}"]))
        nodes.append(helper.make_node("Add", [f"mm_{index}", b_name], [f"act_{index}"]))
        nodes.append(
            helper.make_node(
                "Relu" if index < len(classifier.coefs_) - 1 else "Sigmoid",
                [f"act_{index}"],
                [out],
            )
        )
    graph = helper.make_graph(
        nodes,
        "hey_vision_mlp",
        [helper.make_tensor_value_info("input", TensorProto.FLOAT, [1, WINDOW_FRAMES, EMBED_DIMS])],
        [helper.make_tensor_value_info("output", TensorProto.FLOAT, [1, 1])],
        initializers,
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)])
    model.ir_version = 9
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(model.SerializeToString())


def train(
    positives: list[Path],
    negatives: list[Path],
    model_path: Path,
    strong_negative_groups: set[str] | None = None,
    strong_positive_groups: set[str] | None = None,
) -> dict:
    """Fit the classifier on 80% of clips and evaluate on the held-out 20%."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score

    rng = np.random.default_rng(7)
    strong_neg = strong_negative_groups or set()
    strong_pos = strong_positive_groups or set()
    pos_groups = sorted(g for g in {_group(path) for path in positives} if g not in strong_pos)
    neg_groups = sorted(g for g in {_group(path) for path in negatives} if g not in strong_neg)
    rng.shuffle(pos_groups)
    rng.shuffle(neg_groups)
    pos_val = set(pos_groups[: max(1, len(pos_groups) // 5)])
    neg_val = set(neg_groups[: max(1, len(neg_groups) // 5)])

    data: dict[str, tuple[list[np.ndarray], list[int]]] = {
        "train": ([], []),
        "val": ([], []),
    }
    weights: list[float] = []
    used = {"train": set(), "val": set()}
    for label, paths, val_groups in (
        (1, positives, pos_val),
        (0, negatives, neg_val),
    ):
        for path in paths:
            split = "val" if _group(path) in val_groups else "train"
            windows, labels = _windows_from_clip(
                path, label, max_windows=10 if not label else 4,
                stride=3 if not label else 2,
            )
            data[split][0].extend(windows)
            data[split][1].extend(labels)
            if split == "train":
                if label:
                    weight = 2.0 if _group(path) in strong_pos else 1.0
                else:
                    weight = 12.0 if _group(path) in strong_neg else 2.0
                weights.extend([weight] * len(labels))
            used[split].add(_group(path))

    def fit(xx, yy, ww):
        # Linear on the frozen embeddings: enough for this fixed phrase and
        # easier to keep calibrated than an MLP (which overfit every speech).
        model = LogisticRegression(
            C=0.01,
            class_weight="balanced",
            max_iter=3000,
            solver="lbfgs",
        )
        model.fit(xx, yy, sample_weight=ww)
        return model

    x_train = np.asarray(data["train"][0], dtype=np.float32)
    y_train = np.asarray(data["train"][1], dtype=np.int64)
    if x_train.size == 0 or len(np.unique(y_train)) < 2:
        raise RuntimeError("not enough training data: need positive and negative clips")

    # Hard-negative mining: retrain with extra windows from the negatives the
    # current model almost accepts. Three rounds, increasing weight. These are
    # synthetic clips; the held-out benchmark clips are never used here.
    mined: list[str] = []
    for round_index in range(4):
        current = fit(x_train, y_train, np.asarray(weights))
        added = 0
        for path in negatives:
            if _group(path) in neg_val:  # keep the validation split clean
                continue
            windows, _ = _windows_from_clip(path, 0, max_windows=24, stride=2)
            if not windows:
                continue
            scores = current.predict_proba(np.asarray(windows, dtype=np.float32))[:, 1]
            if float(scores.max()) >= 0.20:
                mined.append(_group(path))
                added += 1
                data["train"][0].extend(windows)
                data["train"][1].extend([0] * len(windows))
                weights.extend([3.0 * (round_index + 1)] * len(windows))
        if not added:
            break
        x_train = np.asarray(data["train"][0], dtype=np.float32)
        y_train = np.asarray(data["train"][1], dtype=np.int64)
    classifier = fit(x_train, y_train, np.asarray(weights))
    _export_onnx(classifier.coef_, classifier.intercept_, model_path)

    x_val = np.asarray(data["val"][0], dtype=np.float32)
    y_val = np.asarray(data["val"][1], dtype=np.int64)
    probabilities = classifier.predict_proba(x_val)[:, 1]
    return {
        "model": str(model_path),
        "model_size_kb": round(model_path.stat().st_size / 1024, 1),
        "train_windows": int(len(y_train)),
        "hard_negative_groups_mined": len(mined),
        "val_windows": int(len(y_val)),
        "val_groups": {key: len(value) for key, value in used.items()},
        "val_auc": round(float(roc_auc_score(y_val, probabilities)), 4),
        "val_accuracy": round(float(((probabilities >= THRESHOLD) == y_val).mean()), 4),
        "coef_l2": round(float(np.linalg.norm(classifier.coef_)), 4),
    }


def evaluate(
    model_path: Path,
    positives: list[Path],
    negatives: list[Path],
    real_positives: list[Path],
    heldout_real_positives: list[Path],
    heldout_negatives: list[Path],
    json_out: Path,
) -> dict:
    """Measure FRR/FAR clip-by-clip with the real detector pipeline."""
    detector = WakeWordDetector(cfg=CONFIG.wake, model_path=model_path)
    results: dict[str, dict] = {}
    for label, paths in (
        ("all_positive", positives),
        ("real_positive", real_positives),
        ("heldout_real_positive", heldout_real_positives),
        ("training_negative", negatives),
        ("heldout_negative", heldout_negatives),
    ):
        detected = sum(
            float(
                (detector.process_file(path)["result"] or {}).get("score") or 0.0
            ) >= THRESHOLD
            for path in paths
        )
        positive = "positive" in label
        results[label] = {
            "clips": len(paths),
            "detected": detected,
            "missed": len(paths) - detected if positive else None,
            "false_accepts": detected if not positive else None,
            "frr": round((len(paths) - detected) / len(paths), 4) if paths and positive else None,
            "far": round(detected / len(paths), 4) if paths and not positive else None,
        }
    detector.close()
    report = {
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S", time.gmtime()),
        "model": str(model_path),
        "threshold": THRESHOLD,
        "groups": results,
        "caveat": (
            "Synthetic positives are TTS. Real FRR is only meaningful when "
            "real_positive.clips > 0. Nothing here is a Raspberry Pi measurement."
        ),
    }
    json_out.parent.mkdir(parents=True, exist_ok=True)
    json_out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return report


def main(argv: list[str] | None = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    parser = argparse.ArgumentParser(description="Train a custom 'Hey Vision' ONNX wake model.")
    parser.add_argument("--cache", default=str(CONFIG.wake.cache_dir / "train"),
                        help="directory for generated clips")
    parser.add_argument("--model", default=str(MODELS_DIR / "wake" / "hey_vision.onnx"))
    parser.add_argument("--json-out", default=str(BENCHMARK_DIR / "wake_custom.json"))
    parser.add_argument("--skip-generate", action="store_true", help="reuse cached clips")
    args = parser.parse_args(argv)

    cache = Path(args.cache)
    if args.skip_generate:
        positive_dir, negative_dir = cache / "positive", cache / "negative"
        positives = sorted(positive_dir.glob("p__*.wav"))
        negatives = sorted(negative_dir.glob("n__*.wav"))
        negatives.extend((cache / "noise").glob("*.wav"))
    else:
        started = time.perf_counter()
        clips = generate_clips(cache)
        positives, negatives = clips["positive"], clips["negative"]
        print(f"generated {len(positives)} positives, {len(negatives)} negatives "
              f"in {time.perf_counter() - started:.1f}s")

    # Real speech from the project's benchmark is valuable negative data.
    real_cases = list(load_cases())
    real_negative_paths: list[Path] = []
    real_neg_dir = cache / "real_negative"
    real_neg_dir.mkdir(parents=True, exist_ok=True)
    # Same-speaker negatives are the strongest signal: the model must learn
    # the *phrase*, not just Moaz's voice.  --record --negative fills this dir.
    same_speaker_dir = Path(CONFIG.wake.negative_dir)
    for source in sorted(same_speaker_dir.glob("*.wav")):
        target = real_neg_dir / f"n__spk_{source.stem}.wav"
        if not target.exists():
            target.write_bytes(source.read_bytes())
        real_negative_paths.append(target)
        negatives.append(target)
    neg_rng = np.random.default_rng(13)
    for case in real_cases:
        base = real_neg_dir / f"n__{case.key}.wav"  # prefix keeps groups consistent
        if not base.exists():
            base.write_bytes(case.path.read_bytes())
        real_negative_paths.append(base)
        negatives.append(base)
        audio = load_audio(case.path, SAMPLE_RATE)
        for label, variant in (
            ("quiet", audio * 0.5),
            ("noisy", audio + neg_rng.normal(0, 0.003, audio.size).astype(np.float32)),
        ):
            target = real_neg_dir / f"n__{case.key}__{label}.wav"
            if not target.exists():
                import soundfile as sf

                sf.write(str(target), variant, SAMPLE_RATE, subtype="PCM_16")
            negatives.append(target)
            real_negative_paths.append(target)

    # Real "Hey Vision" recordings are the most valuable positives: TTS alone
    # generalised poorly to Moaz's voice (FRR 0.69 before this step).
    real_cases_wake = recorded_positives(Path(CONFIG.wake.recordings_dir))
    # Keep the last 2 recordings as an honest real-speaker test set.
    train_real = [case.path for case in real_cases_wake[:8]]
    heldout_real = [case.path for case in real_cases_wake[8:]]
    real_paths = list(train_real)
    real_dir = cache / "real_positive"
    real_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(11)
    for source in train_real:  # snapshot: never iterate the list we append to
        audio = load_audio(source, SAMPLE_RATE)
        for label, variant in (
            ("quiet", audio * 0.5),
            ("noisy", audio + rng.normal(0, 0.003, audio.size).astype(np.float32)),
        ):
            target = real_dir / f"{source.stem}__{label}.wav"
            if not target.exists():
                import soundfile as sf

                sf.write(str(target), variant, SAMPLE_RATE, subtype="PCM_16")
            real_paths.append(target)
    positives.extend(real_paths)

    model_path = Path(args.model)
    model_stats = train(
        positives,
        negatives,
        model_path,
        strong_negative_groups={_group(path) for path in real_negative_paths},
        strong_positive_groups={_group(path) for path in real_paths},
    )
    print(json.dumps(model_stats, ensure_ascii=False, indent=2))

    # Held-out negatives are generated from fresh sentences the model never
    # saw, so the reported FAR is not measured on training material.
    holdout_dir = Path(CONFIG.wake.cache_dir) / "holdout"
    holdout_dir.mkdir(parents=True, exist_ok=True)
    heldout: list[Path] = []
    for voice in ("David", "Zira"):
        for phrase in HOLDOUT_PHRASES:
            name = _stable_name(phrase, voice, 1.0, "onecore")
            path = _synthesize(phrase, voice, 1.0, holdout_dir / f"h__{name}.wav")
            if path is not None:
                heldout.append(path)
    heldout.extend(
        case.path for case in _noise_clips(Path(CONFIG.wake.cache_dir) / "noise")
    )
    report = evaluate(
        model_path,
        positives,
        negatives,
        [case.path for case in real_cases_wake],
        heldout_real,
        heldout,
        Path(args.json_out),
    )
    for label, stats in report["groups"].items():
        print(
            f"{label:18s} clips={stats['clips']:4d} detected={stats['detected']:4d} "
            f"FRR={stats['frr']} FAR={stats['far']}"
        )
    print(f"JSON: {args.json_out}")
    if not real_cases_wake:
        print("note: no real 'Hey Vision' recordings yet — synthetic FRR is optimistic")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
