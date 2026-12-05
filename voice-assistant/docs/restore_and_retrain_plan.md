# خطة استعادة وإعادة تدريب "Hey Vision"

> الحالة: **الكود مسترجع بالكامل** (771 passed, 1 skipped).
> الناقص: **الصوت فقط** — 122 عيّنة إيجابية + ملفات ضوضاء.
> هذه الخطة تعيد كل شيء من الصفر بشكل مرتب وقابل للقياس.

---

## نظرة سريعة على المراحل

| # | المرحلة | الوقت التقريبي | الناتج |
|---|---|---|---|
| 0 | التأكد من الكود | دقيقة | 771 tests |
| 1 | تسجيل الإيجابيات (4 بيئات) | 40–60 دقيقة | `eval/<env>/positive/*.wav` |
| 2 | تسجيل السلبيات (4 بيئات) | 2–4 ساعات | `eval/<env>/negative/neg_*.wav` |
| 3 | فحص تشبّع الموديل | 5 دقائق | أرقام `check_scores.py` |
| 4 | تنظيم بيانات Colab | دقيقة | `hey_vision_colab/...` |
| 5 | التدريب على Colab | 1–3 ساعات (GPU) | `hey_vision.onnx` جديد |
| 6 | القياس واختيار العتبة | 10 دقائق | `wake_eval.csv` |
| 7 | تسليم الموديل | 5 دقائق | موديل جديد + pytest |
| 8 | خطة الديمو الاحتياطية | — | Push-to-talk / hey_jarvis |

كل الأوامر تُشغَّل من:

```powershell
cd 'D:\Moaz\Blind-System-moaz\voice-assistant'
```

---

## المرحلة 0 — تأكيد أن الكود سليم

```powershell
.\venv\Scripts\python.exe -m pytest -q
```

المتوقع: `771 passed, 1 skipped`.

كذلك تأكد أن المايك شغال:

```powershell
.\venv\Scripts\python.exe -c "import sounddevice as sd; print(sd.query_devices())"
```

---

## المرحلة 1 — تسجيل عيّنات "Hey Vision" (Positives)

البيئات الأربعة: `quiet` (غرفة هادئة)، `fan` (مروحة/تكييف)، `tv`
(تلفزيون/موسيقى)، `walking` (ماشي بالعصاية).

لكل بيئة:

```powershell
.\venv\Scripts\python.exe record_eval.py --env quiet --positives 30
.\venv\Scripts\python.exe record_eval.py --env fan   --positives 30
.\venv\Scripts\python.exe record_eval.py --env tv    --positives 30
.\venv\Scripts\python.exe record_eval.py --env walking --positives 30
```

**قواعد التسجيل:**

- قل **"Hey Vision"** مرة واحدة داخل نافذة 2.5 ثانية.
- غيّر بين كل عيّنة: المسافة (30 سم / 1 م / 3 م) وعلو الصوت (هادي/عادي/عالي).
- لو المايك غلط، حدد الجهاز: `--device N` أو `--device "اسم الجهاز"`.
- لو وقفت في النص، كمّل بـ `--start 31` وما شابه.
- السكريبت **لا يكتب فوق الملفات القديمة** — استخدم `--start` أو `--overwrite`.

الناتج:

```
eval/quiet/positive/01.wav ... 30.wav
eval/fan/positive/01.wav   ... 30.wav
eval/tv/positive/01.wav    ... 30.wav
eval/walking/positive/01.wav ... 30.wav
```

> المطلوب 30 لكل بيئة كحد أدنى. النسخة القديمة كانت 32/30/30/30 = 122.
> لو عندك وقت، 40 لكل بيئة أفضل.

---

## المرحلة 2 — تسجيل السلبيات (Negatives)

سلبيات = صوت البيئة الطبيعية **بدون** قول "Hey Vision": كلامك العادي،
كلام ناس تانية، تلفزيون، موسيقى، مروحة، كيبورد، عصاية على الأرض، شارع.

لكل بيئة:

```powershell
.\venv\Scripts\python.exe record_eval.py --env quiet   --negative-minutes 30 --chunk-minutes 5
.\venv\Scripts\python.exe record_eval.py --env fan     --negative-minutes 30 --chunk-minutes 5
.\venv\Scripts\python.exe record_eval.py --env tv      --negative-minutes 30 --chunk-minutes 5
.\venv\Scripts\python.exe record_eval.py --env walking --negative-minutes 30 --chunk-minutes 5
```

- كل ملف = 5 دقائق، فكل بيئة تطلع 6 ملفات `neg_01.wav ... neg_06.wav`.
- **ما تقولش "Hey Vision" خالص** في السلبيات.
- Ctrl+C يوقف ويحفظ اللي اتسجل.
- 30 دقيقة لكل بيئة هي الحد اللي يسمح بقياس FAR بدقة معقولة.
  لو الوقت ضيق للديمو، 15 دقيقة لكل بيئة أفضل من صفر.

> **ليه 30 دقيقة؟** لو سجلت 10 دقائق فقط وصفر إنذارات كاذبة، فإن الحد
> الأعلى لـ FAR (بثقة 95%) يقرب من 18 إنذار/ساعة — مش كافي تقول إن
> الموديل أقل من 1/ساعة. 30 دقيقة تعطي حداً أعلى ~6/ساعة، وساعة كاملة
> تعطي ~3/ساعة.

---

## المرحلة 3 — فحص تشبّع الموديل الحالي (مرجع)

```powershell
.\venv\Scripts\python.exe check_scores.py
```

يطبع لكل ملف سلبي: `max / mean / p99 / نسبة >0.99 / نسبة >0.5`.

- لو `max` قريب من 1.0 على الضوضاء → الرأس الحالي مشبع، وهذا يفسر
  الإنذارات الكاذبة.
- هذه الأرقام **مرجع قبل التدريب**، وليست قياساً نهائياً.

---

## المرحلة 4 — تنظيم بيانات Colab

```powershell
.\venv\Scripts\python.exe organize_for_colab.py
```

ينسخ الإيجابيات إلى:

```
hey_vision_colab/hey_vision_model/hey_vision/positive_train/
```

والسلبيات إلى:

```
hey_vision_colab/hey_vision_model/hey_vision/background_train/
```

> السكريبت معدّل بحيث ينشئ المجلدات تلقائياً لو مش موجودة.
> المتوقع: `Total positives copied: 120+` و`Total backgrounds copied: 24`
> (6 ملفات × 4 بيئات).

بعدها ارفع مجلد `hey_vision_colab` إلى Google Drive/Colab.

---

## المرحلة 5 — التدريب على Colab (openWakeWord الرسمي)

المصدر الرسمي:
<https://github.com/dscripka/openWakeWord> — قسم "Training New Models".

الخطوات داخل Colab (High-RAM، GPU مفضّل):

```bash
# 1) نزّل المستودع
git clone https://github.com/dscripka/openWakeWord.git
cd openWakeWord

# 2) ثبّت المتطلبات
pip install -r requirements.txt
#    + piper-sample-generator حسب README

# 3) تأكد من أسماء الـ flags في نسختك
python train.py --help
```

جهّز البيانات بالشكل:

```
hey_vision_model/
  hey_vision/
    positive_train/     # 120+ عيّنة حقيقية
    background_train/   # 24 ملف ضوضاء (5 دقائق لكل)
    positive_test/      # 30% محجوزة للاختبار (اعملها يدوياً)
    negative_test/
```

شغّل الثلاث مراحل (الأسماء قد تختلف حسب النسخة — استخدم `--help`):

```bash
python train.py --generate_clips
python train.py --augment_clips
python train.py --train_model
```

باستخدام `hey_vision.yaml` الموجود في المشروع (انسخه فوق
`examples/custom_model.yml` أو مرّره حسب نسختك).

**نقاط لازم تتأكد منها قبل التدريب:**

1. `background_paths` في `hey_vision.yaml` لازم تشاور على المسار
   الصحيح لمجلد `background_train` على Colab
   (المكتوب `./hey_vision_model/background_train` — تأكد من مستوى
   المجلدات الفعلي).
2. `feature_data_files` و`false_positive_validation_data_path` لازم
   تكون منزّلة من Hugging Face:
   `davidscripka/openwakeword_features`.
3. احتفظ بـ 30% من الإيجابيات الحقيقية كـ **held-out test** لا تدخل
   التدريب — ده اللي هيقيس FRR بصدق.

بعد انتهاء التدريب نزّل:

```
hey_vision.onnx            (أو .tflite ثم حوّله ONNX)
melspectrogram.onnx        (من نفس نسخة openWakeWord)
embedding_model.onnx       (من نفس نسخة openWakeWord)
```

> **تحذير:** لو نسخة `melspectrogram`/`embedding` مختلفة عن نسخة
> التدريب، النتائج تصبح بلا معنى.

---

## المرحلة 6 — القياس واختيار العتبة

بعد ما تحط الموديل الجديد مؤقتاً:

```powershell
.\venv\Scripts\python.exe wake_eval.py --eval-dir eval --model <path-to-new-hey_vision.onnx>
```

- يطبع جدول FRR/FAR لكل بيئة ولكل عتبة.
- يكتب `wake_eval.csv`.

**اختيار العتبة:**

1. اختر **أقل** عتبة تحقق `FAR <= 1/ساعة` في **كل** بيئة.
2. عند هذه العتبة اقرأ FRR.
3. اذكر FRR مع `n` (عدد العيّنات): مثلاً "FRR 6.7% (2/30) في quiet".
4. لو مفيش عتبة تحقق الشرط → سجّل سلبيات أكثر من أسوأ بيئة، أو حسّن
   الموديل.

حدّث العتبة في `voice/config.py`:

```python
wake_threshold: float = <العتبة المختارة>
```

---

## المرحلة 7 — تسليم الموديل

```powershell
# خُد نسخة احتياطية من القديم
Copy-Item voice/models/wake/hey_vision.onnx voice/models/wake/hey_vision.old.onnx

# حط الجديد
Copy-Item <path-to-new-hey_vision.onnx> voice/models/wake/hey_vision.onnx

# تأكد من تطابق النسخ المشتركة
# melspectrogram.onnx + embedding_model.onnx من نفس نسخة التدريب

# الاختبارات
.\venv\Scripts\python.exe -m pytest -q
```

ثم قياس سريع على المايك الحقيقي:

```powershell
.\venv\Scripts\python.exe -m voice.pipeline --mic --features face,emotion --wake-debug --no-speak
```

راقب `rms` و`score` لكل hop. لو `rms` أقل من `min_rms` باستمرار:

```powershell
.\venv\Scripts\python.exe -m voice.pipeline --mic --features face,emotion --wake-min-rms 0.005 --wake-debug --no-speak
```

---

## المرحلة 8 — خطة الديمو (7 ديسمبر)

لو التدريب مش خلص قبل الديمو:

1. **Push-to-talk** كخطة أساسية (مضمونة، مش معتمدة على كلمة التنبيه).
2. `hey_jarvis_v0.1.onnx` كاحتياطي (موديل جاهز ومُختبر):
   ```powershell
   .\venv\Scripts\python.exe -m voice.pipeline --mic --features face,emotion --wake-model voice/models/wake/hey_jarvis_v0.1.onnx --no-speak
   ```
3. لا تعرض أرقام FRR/FAR غير مقاسة على المايك الحقيقي.

---

## ملاحظات مهمة

- **لا أرقام مخترعة:** أي FRR/FAR لازم ييجي من `wake_eval.py` على
  تسجيلات حقيقية. لو مش مقاس، قول "غير مقاس".
- **ملف واحد في كل مرة:** غيّر حاجة واحدة (العتبة/البوابة/الموديل)
  وأعد القياس على نفس الملفات.
- **احتفظ بـ `benchmarks/wake_*.csv`** لكل تجربة عشان المقارنة.
- **روابط سريعة:**
  - `docs/wake_eval_howto.md` — طريقة القياس.
  - `docs/wake_retrain.md` — تفاصيل إعدادات التدريب.
