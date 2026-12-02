# AI Blind Aid — Voice Pipeline

Voice front-end for the AI Blind Aid System:

```
wake word  ->  record (Silero VAD)  ->  STT (faster-whisper)  ->  intent  ->  spoken reply (TTS)
```

Owner: **Moaz Sameh**. Status: Weeks 1–4 of Moaz's plan are implemented on the laptop; Weeks 5–9
are pending (Pi, API, real detection/OCR). See the plan status in §2.

All numbers below were measured on the development laptop (Windows, CPU-only, Python 3.10.10)
between **28 Nov – 1 Dec 2026** unless stated otherwise. Raspberry Pi 5 numbers are **not**
measured yet.

---

## Status — Moaz plan

| Week | Plan | Status |
|---|---|---|
| 1 | One repo + fixed structure + shared contract + feature stubs | ✅ `common/contract.py`, stubs in `voice/pipeline.py`; repo branch `moaz/voice-assistant` |
| 2–3 | TTS → STT → wake word → intents | ✅ measured (§3.1–3.5) |
| 4 | Real orchestrator: router, model manager, priority queue, timeout/fallback | ✅ `voice/orchestration.py` (§3.8) |
| 5–6 | Move to Pi 5, measure latency/RAM/CPU, split processes | ⏳ no Pi hardware available |
| 7–8 | Flutter/Firebase API, SOS, delivery state (DR-05) | ⏳ other teammate's part |
| 9 | Real features + end-to-end trials | ✅ face + emotion + teach/correct wired (§3.7, §3.9); detection/OCR still stubs |

**Note on repo layout:** Youssef's repo keeps each module independent at the root
(`face-recognition/`, `emotion/`). Our work is added as one independent module,
`voice-assistant/`, containing `voice/`, `common/` and the orchestrator helpers. The shared
contract lives at `voice-assistant/common/contract.py`; the team can import that one file.

---

## 1. Layout

| Path | Role |
|---|---|
| `common/contract.py` | Shared result contract: `result / confidence / timestamp / status` |
| `voice/config.py` | Every tunable value (audio, VAD, STT, TTS, intents, wake word) |
| `voice/audio.py` | `AudioSource` abstraction, microphone/file sources, endpointing |
| `voice/vad.py` | Silero VAD v5 (ONNX Runtime), energy fallback |
| `voice/record.py` | Recording CLI for the benchmark clips (writes `manifest.json`) |
| `voice/stt.py` | faster-whisper STT + benchmark + domain prompt |
| `voice/wake.py` | Wake word: custom "Hey Vision" ONNX model + Porcupine fallback, FRR/FAR benchmark |
| `voice/train_wake.py` | Local training of the custom wake model (TTS data + ONNX export) |
| `voice/pipeline.py` | End-to-end composition: wake → record → STT → intent → TTS, playback gate |
| `voice/demo.py` | Wake calibration + `--all` demo that runs every feature in one command |
| `voice/intents.py` | Fuzzy intent matcher (9 commands, 467 phrases; name-taking commands accept a spoken argument) |
| `voice/features.py` | Adapters to Youssef's face-recognition / emotion modules + teach/correct |
| `voice/enrollment.py` | Extract a person's name from "remember this person, his name is Karim" |
| `voice/orchestration.py` | Priority queue, model manager, timeout/fallback (Week 4) |
| `voice/commands.json` | Command vocabulary, replies and feature mapping |
| `voice/tts.py` | TTS engines (`onecore`, `edge`, `piper`, phone stub), cache, CLI |
| `tests/` | 756 tests; tests needing downloaded models are skipped |

Every feature returns the same contract:

```json
{"result": {...}, "confidence": 0.0, "timestamp": "...", "status": "ok | uncertain | error"}
```

`status="uncertain"` is the safety rule: the assistant says **"not sure"** instead of guessing.

---

## 2. Quick start

```powershell
cd "C:\Users\Home\Desktop\Moaz\blind AI"
.\venv\Scripts\python.exe -m voice.tts --test                 # speak the built-in lines
.\venv\Scripts\python.exe -m voice.intents --text "اقرا الورقة"
.\venv\Scripts\python.exe -m voice.record                     # record the 4 benchmark clips
.\venv\Scripts\python.exe -m voice.stt --benchmark tiny base small
.\venv\Scripts\python.exe -m voice.wake --list                # downloaded wake models
.\venv\Scripts\python.exe -m voice.train_wake                # retrain "Hey Vision" (optional)
.\venv\Scripts\python.exe -m voice.wake --benchmark           # FRR/FAR + threshold sweep
.\venv\Scripts\python.exe -m voice.wake --record 10           # real "Hey Vision" positives
.\venv\Scripts\python.exe -m voice.wake --record 10 --negative  # same speaker, other phrases
.\venv\Scripts\python.exe -m voice.wake --mic                 # live detection (Ctrl+C)
.\venv\Scripts\python.exe -m voice.pipeline --text "اقرا الورقة" --no-speak
.\venv\Scripts\python.exe -m voice.pipeline --file tests/audio_samples/en_around_01.wav --no-speak
.\venv\Scripts\python.exe -m voice.pipeline --mic             # wake + one command
.\venv\Scripts\python.exe -m voice.pipeline --loop            # continuous demo (stub features)
.\venv\Scripts\python.exe -m voice.pipeline --text "who is in front of me" --features face,emotion --no-speak
.\venv\Scripts\python.exe -m pytest -q
.\venv\Scripts\python.exe -m pip check
```

The Windows console is `cp1252`; every entry point reconfigures stdout to UTF-8. If Arabic still
looks reversed, read it in Windows Terminal or Notepad — the audio and the files are correct.

---

## 3. Measured results

### 3.1 STT (faster-whisper, CPU, int8, beam 1)

Benchmark: **10 clips** = 4 real microphone recordings (2 Arabic, 2 English) + 6 clean TTS control
clips. WER is corpus-level `jiwer` WER after the matcher's Arabic/English normalization.
"recorded" is the realistic number; "TTS" is the control (clean audio, known text).

| model | WER | WER ar | WER en | WER recorded | WER TTS | RTF | load | RSS |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| tiny | 0.272 | 0.606 | 0.042 | 0.333 | 0.214 | 0.13 | 1.48 s | +120 MB |
| **base** (default) | **0.099** | **0.212** | **0.021** | **0.128** | **0.071** | **0.22** | **1.07 s** | **+124 MB** |
| small | 0.074 | 0.182 | 0.000 | 0.103 | 0.048 | 0.63 | 2.40 s | +321 MB |

- `RTF` is inference time / audio time and **excludes model loading**; `load` is reported separately.
  The first `transcribe()` call is slower by `load`; the pipeline should preload the model.
- `base` is the default: the accuracy is close to `small`, but it is ~3× faster and uses ~2.6× less
  RAM. `small` is an option on the laptop, not yet justified on the Pi.
- Arabic remains the weak spot: Egyptian dialect is hard for Whisper. The fixed command vocabulary,
  the domain prompt and the intent matcher recover most of it; low confidence becomes "not sure".

#### Domain prompt (built from `commands.json`)

Whisper is primed with the first *N* phrases of every command, in the session language. Base model,
same 10 clips:

| prompt | WER | WER ar | WER en |
|---|---:|---:|---:|
| none | 0.272 | 0.606 | 0.042 |
| auto, 3 phrases/command | 0.173 | 0.394 | 0.021 |
| auto, 4 | 0.148 | 0.333 | 0.021 |
| auto, 5 | 0.123 | 0.273 | 0.021 |
| **auto, 6 (default)** | **0.099** | **0.212** | **0.021** |
| auto, 8 | 0.136 | 0.303 | 0.021 |
| bilingual prompt, 3/command | 0.198 | 0.455 | 0.021 |
| English-only prompt on Arabic clips | 0.889 | 2.151 | 0.021 |

The prompt must match the session language: an English prompt on Arabic audio is worse than no
prompt. Noise/silence tests with the 6-phrase prompt returned an **empty transcript** (no command
hallucination), and the 6 assistant-reply clips were all rejected by the intent matcher.

#### Intent round-trip on the recorded clips

| model | correct intent | uncertain | wrong intent |
|---|---:|---:|---:|
| tiny | 2/4 | 2/4 | 0/4 |
| **base** | **2/4** | **2/4** | **0/4** |
| small | 3/4 | 1/4 | 0/4 |

False accepts on the 6 assistant-reply TTS clips: **0/6 for every model**. The two "uncertain"
base cases are long dictation-style sentences ("Please read this page for me, I want to know what is
written on it") that sit close to two commands; the matcher returns "not sure" rather than a wrong
action, which is the intended behaviour. Short commands ("read the page", "what is around me") match.

### 3.2 TTS

Synthesis latency with the cache disabled, short sentence, median of 3 runs after the first run.
This is synthesis only (playback is separate).

| backend | voice | first | median | online | notes |
|---|---|---:|---:|---|---|
| onecore | Microsoft Hoda (ar-EG) | 0.48 s | 0.11 s | no | offline Windows default |
| onecore | Microsoft David (en-US) | 0.09 s | 0.05 s | no | offline |
| edge | ar-EG-SalmaNeural | 2.60 s | 1.33 s | yes | clearest Arabic in round-trip |
| edge | en-US-AriaNeural | 2.25 s | 1.43 s | yes | network latency |
| piper | ar_JO-kareem-medium | 2.74 s | 0.18 s | no | MSA, not Egyptian; Pi path |
| piper | en_US-lessac-medium | 1.28 s | 0.18 s | no | offline |

All engines are peak-normalized to 0.90 in the shared base, and cached by text + voice + language +
target peak. Piper has no Egyptian Arabic voice (only `ar_JO-kareem`, MSA).

#### Arabic TTS round-trip (TTS → Whisper base → WER)

6 Arabic sentences (the 2 long benchmark prompts + 4 short commands), auto domain prompt:

| engine | WER | median synthesis | online |
|---|---:|---:|---|
| edge (Salma, ar-EG) | **0.130** | 1.33 s | yes |
| piper (kareem, ar-JO/MSA) | 0.174 | 0.18 s | no |
| onecore (Hoda, ar-EG) | 0.217 | 0.11 s | no |

Lower WER means the STT understood the TTS output better — a proxy for clarity, not a human
listening test. Recommendation: **edge when online**, **onecore as the offline fallback**, **piper
for the offline Pi path** (MSA only). The final choice should be confirmed by listening with the
target users, not only by WER.

### 3.3 Intent matcher

- 9 commands, 467 phrases in `commands.json`; editing the JSON needs no code change.
- 467/467 config phrases resolve exactly (confidence 1.0).
- Held-out set: **73/80 = 91.25%** correct; **0/80** confident wrong answers; **14/14** unrelated
  sentences rejected.
- **2.93 ms** per utterance (467 phrases, CPU).
- Fuzzy score = max(char ratio, token-sort ratio, token-set ratio weighted by length ratio);
  `threshold=0.78`, `min_margin=0.05`; near-ties scale confidence toward 0.5.
- Two commands take a spoken **name** (`teach_person`, `correct_person`). A sentence that starts
  with a listed cue is accepted with confidence 1.0 and the rest is the name; one ASR typo in the
  cue is tolerated (`احفض الشخص` → `احفظ الشخص`).
- Cancel phrases (`إلغاء` / `cancel` / `stop` / `توقف`) map to the pseudo-intent `cancel`.
- Assistant replies are in `reject_phrases`, so hearing its own greeting does not become a command.

### 3.4 VAD / endpointing (Silero v5)

- Model: 2.2 MB ONNX, CPU, 1 thread.
- Load: 0.08 s; **+28 MB RSS**; 0.12 ms per 30 ms frame (RTF ≈ 0.004).
- Hangover: **1000 ms** of non-speech ends the utterance (600/800/1000/1200/1500 ms were compared;
  600 split sentences at commas).
- Energy endpointing is kept as a fallback (`vad_fallback_to_energy=True`) and is forced with
  `vad_backend="energy"` for debugging. On this microphone it never stopped (7.89 s on every file).
- Regression test: loud bursty noise → energy says "speech", Silero returns empty.

### 3.5 Wake word — custom "Hey Vision" model (locally trained, ONNX, CPU)

openWakeWord has no pretrained "Hey Vision" (or Arabic "يا مساعد") model, and Picovoice Console
now requires a company/trial signup. So the model was **trained locally** with
`voice/train_wake.py`: a 6.2 KB logistic classifier on top of openWakeWord's frozen Google speech
embeddings (16 frames × 96 dims → one probability). No account, no cloud, no company. It runs
through the same ONNX Runtime front-end as the pretrained models and works on the Pi.

Training set: 300 TTS positives (3 English voices × 3 rates × 10 phrase variants + gain/noise
augmentation) **plus 8 real recordings of Moaz saying "Hey Vision"**, against ~991 negatives
(English command phrases in the correct language, 40 distractor sentences, 40 ordinary English
sentences, noise, 10 benchmark speech clips and **10 same-speaker negative recordings**), with
gain/noise augmentation and 4 rounds of hard-negative mining. Two real positives and two real
negatives were held out for evaluation. Scores saturate near 1.0, so the threshold is **0.99**.

| metric | value | notes |
|---|---:|---|
| FRR (synthetic) | 0.00 (0/324) | TTS positives + augmentations |
| **FRR (real speaker, trained on)** | **0.00 (0/10)** | Moaz, "Hey Vision" |
| **FRR (real speaker, held out)** | **0.00 (0/2)** | not used in training |
| FAR (training negatives) | 0.08 (82/991) | in-sample, after hard-negative mining |
| FAR (held-out TTS sentences) | 0.00 (0/23) | 20 fresh sentences + 3 noise clips |
| **FAR (`--benchmark`)** | **0.00 (0/23)** | noise + 10 speech clips + 10 same-speaker negatives |
| threshold | 0.99 | at 0.5, FAR was 0.30 on the same set |
| RTF | 0.04–0.05 | ≈ 3–4 ms per 80 ms frame on this laptop |
| detection point | 0.48–1.28 s | end of the phrase |
| model size | 6.2 KB | plus shared front-end 3.7 MB |

`benchmarks/wake_custom.json` holds the training/evaluation report;
`benchmarks/wake.json` holds the detector benchmark. The pretrained `hey_jarvis_v0.1`
model is still in `voice/models/wake/` for comparison.

**Why same-speaker negatives mattered:** a first version trained only on TTS had FRR 0.69 on
Moaz's voice. Training on his positives alone fixed the FRR but made the model fire on *all* his
English speech (speaker detection, not phrase detection — FAR 0.31). Adding 10 recordings of him
saying ordinary sentences fixed both. The remaining caveat: the model is tuned for **one speaker**
and one phrase; a second speaker would need more data. Nothing here is a Pi measurement.

**Live false wakes from single-frame spikes.** On this laptop, `--wake-check` occasionally saw
room noise score **0.998** for one 80 ms frame even though no phrase was spoken. That woke the
pipeline, produced an empty/uncertain recording, and the retry loop asked the user to repeat —
which made a real "Hey Vision" easy to miss while the reply was playing. Live detection now
requires **3 consecutive frames** (`wake_sustain_frames=3`, ~240 ms) above the threshold; the
phrase lasts ~0.5 s, so real detections are unaffected. The file-based FRR/FAR numbers above are
unchanged because they still use the single-frame metric (`sustained_detected` is reported
separately).

Sustained frames alone were still not enough here: random room noise produced **2 confirmed
wakes in 12 s** with scores 0.996–0.9999. A second stage now confirms every candidate with STT:
the detector keeps the last 2 s of audio, and the pipeline accepts the wake only if transcribing
that audio (forced `en`) contains `hey vision`. A false candidate is discarded without waking,
recording, or speaking — which removes the "it keeps asking me to repeat" loop. The verifier runs
only after the score threshold and cooldown already passed, so normal listening costs nothing.
For a different speaker/mic run `python -m voice.demo --calibrate 3` and use the suggested
`--wake-threshold` with `--mic`.

### 3.6 End-to-end pipeline (no playback, 4 recorded clips)

Command: `python -m voice.pipeline --file <clip>.wav --no-speak`. The language is **not** given
to the pipeline: it auto-detects, and retries in `ar`/`en` when the STT confidence is low.

| clip | status | confidence | language retry | intent | reply language |
|---|---|---:|---|---|---|
| ar_around_01 | ok | 0.78 | yes (ar won) | detect_objects | ar |
| ar_read_01 | uncertain | 0.46 | no | — | ar ("not sure") |
| en_around_01 | ok | 0.78 | no | detect_objects | en |
| en_read_01 | uncertain | 0.53 | no | — | en ("not sure") |

**2/4 correct intents, 2/4 safe "not sure", 0/4 wrong actions.** These are the same clips the STT
benchmark uses; the long dictation sentences remain the weak case. The reply language follows the
*text* (Arabic letters vs Latin), not Whisper's reported language, which was wrong on one English
clip.

Safety behaviour implemented in `voice/pipeline.py`:

- Handler is called **only** when both STT and intent are `ok`; otherwise the spoken reply is
  "مش متأكد، ممكن تعيد؟" / "I'm not sure, could you repeat?".
- One retry per command (`max_retries=1`) on an uncertain result.
- The wake detector is reset and the microphone is not read while a reply is playing, so the
  assistant cannot hear itself. Intent-level self-reply rejection is still kept as a second layer.
- By default feature handlers are still a **stub**; pass `--features face,emotion` to wire the
  real adapters (see §3.7). Teaching/correcting a person uses the same flag. YOLO/OCR handlers are
  not wired yet.

### 3.7 Feature adapters — Youssef's modules (face + emotion)

`voice/features.py` imports the two independent modules from the same GitHub repo
(`face-recognition/`, `emotion/`) **without changing them**, builds them once, and returns the
shared contract. `python -m voice.pipeline --features face,emotion` enables them; unknown
features stay `pending`. A handler result with `status="uncertain"` downgrades the whole pipeline
to "not sure" — an unknown face is never named.

Tested on Youssef's own `face-recognition/Faces/` images (19 embeddings, cached in 4.4 s):

| input | intent | feature result | spoken reply | status |
|---|---|---|---|---|
| Moaz image + "who is in front of me" | `identify_person` | `Moaz`, similarity 1.000 | "This is Moaz." | ok |
| Yousef image + same question | `identify_person` | `Yousef`, similarity 1.000 | "This is Yousef." | ok |
| Moaz image + `emotion` adapter | `describe_emotion` | `Contempt` (`مستخف`) | "وشك بيقول إنك مستخف." | ok |
| Yousef image + `emotion` adapter | `describe_emotion` | `Surprise` (`مندهش`) | "وشك بيقول إنك مندهش." | ok |

The emotion reply is now **fully Arabic** (it used to leak `Translated: ...`); English is produced
from the same label, and `emotion_ar` is kept in the payload for the report.

Dependencies installed locally: `insightface` (auto-downloads `buffalo_l`) and the HSEmotion
ONNX model (16 MB) into `voice/models/emotion/`. Both are **not committed**. `numpy==2.2.6` and
`torch==2.14.1` stayed unchanged; `pip check` is clean.

**Prompt side effect found and fixed:** adding the emotion phrases to `commands.json` raised base
WER 0.099 → 0.161 because the auto prompt grew. The emotion command, and now the two enrollment
commands, are in `STTConfig.prompt_exclude`: the matcher still recognises them, but Whisper is not
primed with their everyday words. The prompt is still **1057 characters** (unchanged), so WER stays
at **0.099** (base) / **0.074** (small) — the 467-phrase vocabulary costs nothing in STT accuracy.

### 3.8 Orchestrator (Week 4)

`voice/orchestration.py` adds the three missing pieces of the plan:

- **Command router / priority queue:** `pipeline.submit(text, priority=N)` then
  `pipeline.run_next()`. SOS/obstacle callers can pass a higher priority; FIFO order is kept
  inside one priority.
- **Model manager:** `Orchestrator.models.register(name, factory)` → lazy `get(name)` /
  `unload(name)` / `unload_all()`. The pipeline registers `wake`, `stt` and `tts`; `preload()`
  now goes through the manager. Heavy models stay out of RAM until needed.
- **Timeout + fallback:** every feature call goes through `Orchestrator.run(...)` with
  `--feature-timeout` (default 5 s). A slow feature becomes `uncertain` → spoken "not sure",
  never a guessed answer. Exceptions become `error`.

Verified with 14 unit tests (queue ordering, single-load/unload, timeout → "not sure",
priority `submit`/`run_next`, manager-based preload). The orchestrator is optional: omitting it
keeps the earlier direct path, so existing integrations do not break.

### 3.9 Teaching and correcting a person (voice feedback)

Two commands turn the assistant from a fixed classifier into a system that accepts feedback:

| You say | Intent | What happens |
|---|---|---|
| "احفظ الشخص ده اسمه كريم" / "remember this person, his name is Karim" | `teach_person` | Capture 5 frames, keep the ones with a face, average their embeddings, write JPEGs to `Faces/<name>/`, update the embedding cache |
| "لأ ده كريم" / "no, this is Karim" | `correct_person` | Add samples for `كريم`; relabel the old folder if it was this same face under a wrong name |

Safety rules:

- **A name is required in the same sentence.** Without one, the assistant asks
  ("مين الشخص ده؟ ...") and changes nothing. The name parser refuses fillers
  (`this is a new person`, `لا ده مش كذا`) and sanitizes the folder name.
- **A teach call never overwrites a different known person.** If the face is already recognised as
  `Moaz` with similarity ≥ 0.5, it returns `uncertain`: "الشخص ده باين إنه Moaz. لو مش هو، قول:
  لأ، ده كريم."
- **Correction archives, never deletes.** A folder is relabelled only when ≥ 75% of its stored
  embeddings match the new face at cosine ≥ 0.5; it is moved to
  `Faces/_archive/<old>_<timestamp>/`. A mixed folder is left alone.
- **Never claims success it cannot verify.** After writing, the new mean embedding is recognised
  again; if the answer is still not the requested name, the reply says so instead of "saved".

Measured on Youssef's images with the real InsightFace/emotion models (no camera):

| scenario | result |
|---|---|
| Moaz face taught as `كريم` | `uncertain`, previous `Moaz`, similarity 1.0 — refused |
| Yousef face corrected to `يوسف` (not in DB) | 5 samples, `verified=true`, next identify → `يوسف`, similarity 1.0 |
| Folder `Moaz` containing Yousef photos, corrected to `يوسف` | `relabeled=true`, old folder archived, next identify → `يوسف`, similarity 1.0 |

Threshold data behind the relabel rule (19 embeddings): same person cosine **0.41–0.69**
(median 0.56), different people **≤ 0.17**. The 0.5 / 75% gate sits well between the two.

The database update is incremental (append rows + rebuild the matrix + rewrite the cache), so
teaching does not re-embed every existing photo.

### 3.10 One-command demo (`voice/demo.py`)

```powershell
# 1. Diagnose the wake word: prints the live score every second and only counts
#    a wake after 3 consecutive high frames (Ctrl+C to stop).
python -m voice.demo --wake-check

# 2. Calibrate a different speaker/mic: record 3 real phrases, score the 10
#    same-speaker negatives, and print a safe --wake-threshold to use.
python -m voice.demo --calibrate 3
python -m voice.pipeline --mic --features face,emotion --wake-threshold <suggested> --seconds 15 --no-speak

# 3. Show every feature in one run, on saved images, with a throw-away Faces/:
#    unknown face -> known face -> emotion -> teach -> identify -> correct ->
#    identify -> missing name -> cancel -> negative -> pending stub.
python -m voice.demo --all

# 4. THE FULL LIVE DEMO: real mic + wake + STT + real camera, one command per
#    wake word. Only Yousef is seeded, so your face is "new" and the suggested
#    teach -> identify -> correct -> identify sequence works on YOU safely.
python -m voice.demo --live
python -m voice.demo --live --commands 0 --no-speak     # until Ctrl+C, silent
python -m voice.demo --live --wake-threshold 0.95       # if --calibrate suggested it
```

`--all` copies only `Faces/Moaz` into `%TEMP%\voice_demo\Faces`, so Youssef's real
`Faces/` is never modified. Observed output: unknown face `0.1585` → `uncertain`;
Moaz `1.0`; emotion `Contempt / مستخف`; teach `كريم` verified; correct to `يوسف`
`relabeled=true`; both later identifications `1.0`. No camera is needed.

`--live` is the same pipeline with the real microphone and camera: it preloads the models,
waits for a **verified** "Hey Vision", records the command, transcribes it, matches the intent,
runs the camera adapter under a 20 s timeout, speaks the reply, and prints every stage
(`heard`, `intent`, `feature`, `statuses`, `confidence_parts`, `recording`, `action`). It seeds only
`Faces/Yousef` into the scratch folder, so a live teach of your own face cannot conflict with an
existing identity and never writes to Youssef's data. Verified on this laptop with a TTS command
fed through STT + the real camera: "how do I look" → `describe_emotion` → `Surprise/مندهش`, then
live-camera teach → `كريم` and correction → `معاذ`, both `verified=true`.

---

## 4. Recorder bug fixed on 28 Nov 2026

The first benchmark recordings were missing their first 0.5–1.0 s: the recorder drained the 3 s
countdown, so a speaker who started early lost the first words. Every clip began mid-sentence
("Please read this page…" was heard as "page for me…").

`voice/record.py` now **keeps** the countdown audio (`_collect` + `chain`) instead of discarding it.
A loopback test (play a known TTS sentence through the speakers, record it with the mic) returns the
full sentence exactly. After re-recording, base English WER fell from **0.167 → 0.042** with no
prompt; adding the domain prompt brought it to **0.021**. Arabic stayed at **0.606** with no prompt
(the model, not the recording, was the limit); the prompt brought it to **0.212**.

---

## 5. Known limitations

- The benchmark is **10 clips, one speaker, one room**, plus clean TTS controls. It is not a general
  WER evaluation and it is not a substitute for testing with blind users.
- **Arabic is still 0.21 WER** (base) / 0.18 (small). Egyptian dialect is the limiting factor.
- **No Raspberry Pi 5 measurements yet.** Laptop RTF is not a Pi claim; the Pi numbers must be
  measured before the report claims real-time behaviour.
- **The "Hey Vision" wake model is tuned for one speaker.** FRR 0/12 and FAR 0/23 on Moaz's
  recordings, but a second speaker would need new recordings (`voice.demo --calibrate 3` only
  changes the threshold; it does not retrain the model). Live detections are checked with STT so
  noise spikes are discarded, but a different speaker still needs new recordings. It is an English
  phrase — there is still no Arabic "يا مساعد" model. Porcupine remains an optional fallback, but
  its Console currently requires company/trial info.

**No software can fully eliminate false wakes from loud background noise.** The detector now uses
three layered defences so noise rarely reaches the user:

1. **Energy gate (`wake_min_rms`)** — the wake model is not even run unless the mic RMS is above
   the floor (default 0.015). Silence, fan hum and quiet room noise are ignored before scoring.
2. **Sustain frames (`wake_sustain_frames`)** — N consecutive frames above threshold are required
   (~240 ms), so a single noise spike cannot wake the assistant.
3. **STT verifier** — after the score and cooldown pass, the last ~2 s of audio are transcribed
   (forced English) and the wake is accepted only if the transcript contains "hey vision". A false
   candidate is discarded without recording, speaking, or waking the pipeline.

**Immediate voice confirmation.** After a verified wake, the assistant answers instantly with
"على السمع، أمرك؟" / "Yes, I'm here. What can I do for you?" before recording the command, so the
blind user knows they were heard. This can be disabled with `--no-speak`.

Tune for a noisy room:
```powershell
# Measure your mic's noise floor first, then raise wake_min_rms above it:
python -m voice.pipeline --mic --features face,emotion --wake-min-rms 0.03 --no-speak
# Then calibrate your voice and use the suggested threshold:
python -m voice.demo --calibrate 3
python -m voice.pipeline --mic --features face,emotion --wake-threshold <suggested> --seconds 15 --no-speak
```
- **Face/emotion adapters were only tested on still images from the repo** (19 embeddings), not on
  live camera frames or on blind users. The emotion module returns a label, not a probability.
  YOLO/OCR handlers are still stubs.
- **Teaching/correcting was also tested on still images**, not a live camera: the capture code
  (5 frames, 2 warm-up frames, ≥ 2 usable faces) is implemented but unverified on webcam hardware.
  A person taught with only 2–4 frames has a lower data-quality confidence (0.4–0.8), not a model
  probability.
- **Correction only relabels when the old folder is that same face** (≥ 75% of its embeddings at
  cosine ≥ 0.5). A mixed or very small folder is left in place, and the reply says it is not sure
  yet instead of pretending the correction worked. Relabelled images are archived under
  `Faces/_archive/`, never deleted.
- **The person's name must be spoken in the same sentence.** There is no multi-turn "who is it?"
  follow-up yet; the assistant asks and waits for a new complete command.
- **Echo:** the assistant's own replies are rejected at the intent level (0/6 false accepts) and
  the pipeline does not read the mic during playback; a full two-speaker loopback test is still
  outstanding.
- Long, polite dictation sentences can be rejected as "uncertain" by the intent matcher. That is a
  safe failure; short commands are the supported path.
- Whisper on CPU is not perfectly deterministic: one borderline Arabic clip changed confidence
  between two runs (0.46 vs 0.78). The uncertainty gate catches that case as "not sure", but the
  benchmark tables are single-run measurements, not averages.
- `int8` vs `float32` and raw vs peak-normalized audio differed only marginally in earlier sweeps;
  `int8` + peak normalization is the default for speed and portability.

---

## 6. Retrain the wake model / measure real FRR

The "Hey Vision" model is already trained and is the default (`voice/models/wake/hey_vision.onnx`).
To regenerate it (e.g. with more voices or new negatives):

```powershell
.\venv\Scripts\python.exe -m voice.train_wake
.\venv\Scripts\python.exe -m voice.train_wake --skip-generate   # reuse cached clips
```

`voice/train_wake.py` generates TTS positives/negatives, extracts **streaming** embeddings
(identical to the live detector — offline features caused a 0.90 FAR and were rejected), fits a
logistic classifier with hard-negative mining, exports ONNX, and writes
`benchmarks/wake_custom.json`. It keeps a group-level train/validation split so augmented clips
cannot leak across it. It also uses the real recordings from step 6 below.

**Recordings already collected (Moaz):**

```powershell
.\venv\Scripts\python.exe -m voice.wake --record 10            # positives -> tests/audio_samples/wake/
.\venv\Scripts\python.exe -m voice.wake --record 10 --negative  # negatives -> tests/audio_samples/wake_negative/
.\venv\Scripts\python.exe -m voice.wake --benchmark            # FRR/FAR + threshold sweep
```

`--negative` matters: without same-speaker negatives the model learned Moaz's voice instead of
the phrase (FRR 0/10 but FAR 0.31). After adding them, FRR 0/13 and FAR 0/23.

**Porcupine remains an optional fallback** (`voice/wake.py` supports `.ppn` files and built-in
keywords via `--keyword-path` / `--keywords`), but Picovoice Console currently asks for company
details or a trial, so it is *not* required for this project and is not the default.

---

## 7. Reproduce

```powershell
.\venv\Scripts\python.exe -m pytest -q
.\venv\Scripts\python.exe -m pip check
.\venv\Scripts\python.exe -m voice.stt --benchmark tiny base small --json-out benchmarks/stt.json
.\venv\Scripts\python.exe -m voice.stt --file tests/audio_samples/en_read_01.wav --language en
.\venv\Scripts\python.exe -m voice.train_wake --json-out benchmarks/wake_custom.json
.\venv\Scripts\python.exe -m voice.wake --benchmark --json-out benchmarks/wake.json
.\venv\Scripts\python.exe -m voice.wake --file voice/cache/wake/tts/tts_onecore_hey_vision.wav
.\venv\Scripts\python.exe -m voice.pipeline --file tests/audio_samples/en_around_01.wav --no-speak
.\venv\Scripts\python.exe -m voice.pipeline --text "read the page" --no-speak
.\venv\Scripts\python.exe -m voice.pipeline --text "who is in front of me" --features face,emotion --no-speak
.\venv\Scripts\python.exe -m voice.demo --wake-check
.\venv\Scripts\python.exe -m voice.demo --calibrate 3
.\venv\Scripts\python.exe -m voice.demo --all
# Enrollment without a camera: use image files and a throw-away Faces/ folder
.\venv\Scripts\python.exe -m voice.features identify --image "path\to\face.jpg" --face-module "..\face-recognition" --faces-dir "$env:TEMP\demo\Faces" --cache "$env:TEMP\demo\cache.npz"
.\venv\Scripts\python.exe -m voice.features enroll --image "path\to\face.jpg" --name "كريم" --face-module "..\face-recognition" --faces-dir "$env:TEMP\demo\Faces" --cache "$env:TEMP\demo\cache.npz"
.\venv\Scripts\python.exe -m voice.features correct --image "path\to\face.jpg" --name "كريم" --face-module "..\face-recognition" --faces-dir "$env:TEMP\demo\Faces" --cache "$env:TEMP\demo\cache.npz"
```

The STT benchmark writes `benchmarks/stt.json` (per-clip transcripts, WER, RTF, RSS and intent
round-trip). The wake benchmark writes `benchmarks/wake.json` (FRR/FAR, per-clip max scores and a
threshold sweep). `tests/audio_samples/manifest.json` stores the exact transcript of every
recorded clip; generated wake clips live in `voice/cache/wake/` and are not committed.
