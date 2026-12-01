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
| 9 | Real features + end-to-end trials | 🔶 face + emotion wired (§3.7); detection/OCR still stubs |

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
| `voice/intents.py` | Fuzzy intent matcher (7 commands, 182 phrases) |
| `voice/features.py` | Adapters to Youssef's face-recognition / emotion modules |
| `voice/orchestration.py` | Priority queue, model manager, timeout/fallback (Week 4) |
| `voice/commands.json` | Command vocabulary, replies and feature mapping |
| `voice/tts.py` | TTS engines (`onecore`, `edge`, `piper`, phone stub), cache, CLI |
| `tests/` | 410 tests; tests needing downloaded models are skipped |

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

- 7 commands, 182 phrases in `commands.json`; editing the JSON needs no code change.
- 182/182 config phrases resolve exactly (confidence 1.0).
- Held-out set: 51/59 = **86.4%** correct; **0/15** negatives accepted.
- **0.84 ms** per utterance.
- Fuzzy score = max(char ratio, token-sort ratio, token-set ratio weighted by length ratio);
  `threshold=0.78`, `min_margin=0.05`; near-ties scale confidence toward 0.5.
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
  real adapters (see §3.7). YOLO/OCR handlers are not wired yet.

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
| Moaz image + `emotion` adapter | `describe_emotion` | `مستخف` (Contempt) | label in Arabic | ok |
| Yousef image + `emotion` adapter | `describe_emotion` | `مندهش` (Surprise) | label in Arabic | ok |

Dependencies installed locally: `insightface` (auto-downloads `buffalo_l`) and the HSEmotion
ONNX model (16 MB) into `voice/models/emotion/`. Both are **not committed**. `numpy==2.2.6` and
`torch==2.14.1` stayed unchanged; `pip check` is clean.

**Prompt side effect found and fixed:** adding the 16 new emotion phrases to `commands.json`
raised base WER 0.099 → 0.161 because the auto prompt grew past ~450 chars. The emotion command is
therefore in `STTConfig.prompt_exclude`: the intent matcher still recognises it, but Whisper is not
primed with its everyday words. WER is back to **0.099** for base and **0.074** for small.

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
  recordings, but a second speaker would need new recordings. It is an English phrase — there is
  still no Arabic "يا مساعد" model. Porcupine remains an optional fallback, but its Console
  currently requires company/trial info.
- **Face/emotion adapters were only tested on still images from the repo** (19 embeddings), not on
  live camera frames or on blind users. The emotion module returns a label, not a probability.
  YOLO/OCR handlers are still stubs.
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
```

The STT benchmark writes `benchmarks/stt.json` (per-clip transcripts, WER, RTF, RSS and intent
round-trip). The wake benchmark writes `benchmarks/wake.json` (FRR/FAR, per-clip max scores and a
threshold sweep). `tests/audio_samples/manifest.json` stores the exact transcript of every
recorded clip; generated wake clips live in `voice/cache/wake/` and are not committed.
