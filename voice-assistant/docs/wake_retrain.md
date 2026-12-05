# Wake-word retraining: "Hey Vision"

This document describes the **official openWakeWord retraining path** for a
production "Hey Vision" wake-word model, and the measurement plan used to pick
the operating threshold. It is documentation + config guidance only; **training
is not run here** (it requires real recordings and a GPU).

## Why retrain

The currently shipped head (`voice/train_wake.py`) is a `LogisticRegression` on
1536 frozen embedding dims trained with:

* positives: TTS + 8 real clips from a single speaker,
* negatives: digital silence plus two Gaussian white-noise clips,
* a threshold of 0.99 on a score that **saturates** near 1.0.

`benchmarks/wake_custom.json` shows 82/991 false accepts on the training
negatives (8.3%) against only 23 held-out negatives, so the published
"FAR 0/23" claim has a very wide error bar. A linear head extrapolates on
unseen input and saturates to 0 or 1, and no threshold can fix a saturated,
uncalibrated model. The fix is to retrain with the official openWakeWord
trainer using real noise negatives from the target environments.

> `voice/train_wake.py` (logistic head, white-noise negatives) **must not be
> used for the final model**. Keep it only as a reference/smoke test.

## Official trainer

Use the openWakeWord trainer, `openwakeword/train.py`, driven by a YAML config
(see `examples/custom_model.yml` in https://github.com/dscripka/openWakeWord
and the README "Training New Models" section). Run it on **Google Colab** (free
GPU), not the Windows laptop — the trainer synthesises/augments tens of
thousands of clips and trains a DNN.

Before writing the YAML, confirm the exact stage flag names:

```bash
python train.py --help
```

The three stages are normally run as:

```bash
python train.py --generate_clips
python train.py --augment_clips
python train.py --train_model
```

(Flag spelling may differ between openWakeWord versions; use `--help` output.)

## Recommended YAML configuration

```yaml
# Phrase to wake on
target_phrase: ["hey vision"]

# Near-miss / confusable negatives so the model learns to reject them
custom_negative_phrases:
  - "hey vicious"
  - "hey division"
  - "hey fission"
  - "vision"
  - "hey jarvis"

# Dataset size
n_samples: 100000          # 20000+ minimum; 100000 preferred
n_samples_val: 2000

# Synthetic positives from piper
piper_sample_generator_path: ./piper-sample-generator  # adjust to your install

# Room impulse responses for reverberation augmentation
rir_paths:
  - ./mit_rirs             # MIT RIR set

# Background audio: public speech/music/noise PLUS the team's own recordings
background_paths:
  - ./audioset_clips       # AudioSet / FMA music etc.
  - ./fma_music
  - ./team_recordings      # 1-2 h of the team's own room recordings
background_paths_duplication_rate:
  - 1
  - 1
  - 3                      # >1 for the team's own folder so it is well represented

# Validation
false_positive_validation_data_path: validation_set_features.npy
  # davidscripka/openwakeword_features on Hugging Face (~11 h)
feature_data_files:
  - openwakeword_features_ACAV100M_2000_hrs_16bit.npy   # ACAV100M_sample

# Model / training
model_type: dnn
layer_size: 32
steps: 50000
augmentation_rounds: 2
target_false_positives_per_hour: 0.2
```

### Real data (positives)

Record **100+ real "Hey Vision" clips**:

* speakers: the owner plus 2-3 other speakers,
* distances: 30 cm, 1 m, 2 m,
* rooms: the target rooms (quiet room, room with fan/AC, near TV/music).

Keep **30% as a held-out test set that never goes into training**. The official
trainer is synthetic-only; add the real training-split clips as extra positive
features via `feature_data_files` (per the openWakeWord notebook) for the 70%
training split only.

### Hard negatives

Include in `background_paths` (and keep a separate held-out copy for FAR
measurement):

* the owner reading 20+ min of text and speaking Arabic,
* TV / podcast audio, music,
* keyboard, chair, cane taps, cane on pavement,
* street / traffic noise.

## Model files to ship

Export ONNX and drop it into `voice/models/wake/`. Keep the shared front-end
models from the **same openWakeWord version** as the head:

* `voice/models/wake/hey_vision.onnx` (trained head)
* `voice/models/wake/melspectrogram.onnx` (same version as training)
* `voice/models/wake/embedding_model.onnx` (same version as training)

A version mismatch between the front-end and the head produces meaningless
scores. Update `WakeWordConfig.model_path` / `melspec_model` /
`embedding_model` in `voice/config.py` to point at the new files.

## Things to test with wake_eval.py (do not assume)

Only enable these after measuring with `wake_eval.py`:

* `enable_speex_noise_suppression=True` on the openWakeWord `Model` — the
  README says it can cut both FRR and FAR, but the speex wheel is awkward on
  Windows; measure its effect with `wake_eval.py`, do not assume it helps.
* An optional openWakeWord **custom verifier model** (see the project's
  `docs/custom_verifier_models.md` equivalent) if the device only needs to
  respond to one speaker.

## Measurement plan (docs/measurement plan)

See the measurement plan recorded with this change: at least 5 environments
(quiet room, fan/AC, TV/music, street/cafe, walking with the cane), 30+
positives and 30+ minutes of negatives per environment, recorded with the real
mic at 16 kHz with audio enhancements/AGC disabled.

Targets:

* **FAR <= 1 false wake/hour in EVERY environment**,
* **FRR <= 10% at the chosen threshold**.

Always report `n` and a 95% interval (with 30 positives, zero misses still
allows up to ~10%). Choose the **lowest threshold that meets the FAR target in
every environment**, then read FRR. Keep result CSVs under `benchmarks/`.
Change one thing at a time (gate, threshold, model) and re-run on the same
held-out files.

Real-device numbers (actual sample rate, Windows enhancements/AGC, real-mic
FRR/FAR) were **not measured** here; they must be collected with `wake_eval.py`
and the real microphone before the model is shipped.
