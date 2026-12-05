# Wake word evaluation: how to use it

Goal: measure how often "Hey Vision" is missed (FRR) and how often it fires by mistake (FAR), in real places.
الهدف: نقيس كام مرة الكلمة بتفوت، وكام مرة بتشتغل غلط.

Run everything from the voice-assistant folder, with the project venv on.

## 1. Record data, once per environment

Use these four environments (names are just folder names):

| Environment | `--env` | What to do |
|---|---|---|
| Quiet room | `quiet` | Nothing playing |
| Fan or AC | `fan` | Fan/AC on |
| TV or music | `tv` | TV or music playing at normal volume |
| Walking with the cane | `walking` | Walk with the cane while recording |

For each environment:

```
python record_eval.py --env quiet --positives 30
python record_eval.py --env quiet --negative-minutes 30
```

**Positives.** Press Enter, then say "Hey Vision" inside the 2.5 s window. Change distance (close, 1 m, 3 m) and loudness (soft, normal, loud) between clips. Type `q` to stop early.
غيّر المسافة وعلو الصوت في كل مرة.

**Negatives.** It records 30 minutes in 5 minute files. Do NOT say "Hey Vision". Talk, laugh, let the normal noise happen. Press Ctrl+C to stop; the current file is still saved.
ما تقولش "Hey Vision" خالص.

Watch the level bar. If it never moves, the mic is wrong. Use `--device N` to pick another mic.
The script will not overwrite old files. Use `--start N` to add more, or `--overwrite` to replace.

Files end up here:
```
eval/quiet/positive/01.wav ... 30.wav
eval/quiet/negative/neg_01.wav ... neg_06.wav
```

## 2. Run the evaluation

```
python wake_eval.py --eval-dir eval --model voice/models/wake/hey_vision.onnx
```

## 3. Read the table and pick a threshold

1. Find the lowest threshold where FAR is 1 per hour or less in EVERY environment.
2. At that threshold, read FRR (miss rate) for each environment.
3. Report FRR together with n (the number of positive clips). Example: "FRR 6.7% (2/30) in quiet". With n = 30, one miss is already 3.3%, so do not over-claim.

If no threshold gives FAR <= 1/hour everywhere, record more negatives from the worst environment, or fix the model first.
