# AI Blind Aid — Voice Pipeline (Moaz's Module)

## الغرض من المستند
ملخص لكل الشغل اللي تم إنجازه في feature `moaz/voice-assistant` لحد تاريخ **04 Dec 2026**، الحالة الحالية للمشروع، والمشكلة اللي بنواجهها دلوقت (صعوبة فهم كلمة التنبيه "Hey Vision" بسبب الضوضاء المحيطة). الغرض منه يكون مرجع جاهز لفتح ماسدج/إشاعة جديدة في المشروع.

---

## 1. نظرة عامة على المشروع

- **اسم المشروع:** AI Blind Aid System
- **زملاء الفريق:** ياسر (Youssef) — يعامل الـ `face-recognition/` و `emotion/`؛ معاذ (Moaz) — الخاصة بالـ voice pipeline اللي بنشتغل عليها دلوقت.
- **مستودع GitHub:** `https://github.com/yousefashrafnadi200-arch/Blind-System-.git`
- **الفرعurrent:** `moaz/voice-assistant`
- **آخر commit:** `047138f` — "Add wake debug mode and --wake-min-rms CLI override"
- **المسار المحلي:** `C:\Users\Home\Desktop\Moaz\Blind-System-moaz\voice-assistant`
- **نسخة العمل:** `C:\Users\Home\Desktop\Moaz\blind AI` (تحتوي على `venv` والموديلات المحملة)

---

## 2. ما تم إنجازه (القواعد والفيتشرز)

### 계약 (Contract)
- كل Feature بترجع القاموس الموحد:
  ```json
  {
    "result": { ... },
    "confidence": 0.0 .. 1.0,
    "timestamp": <unix seconds>,
    "status": "ok" | "uncertain" | "error"
  }
  ```
-rule ذهبية: **ما يخمّنش أبداً**. لو الثقة منخفضة → `status="uncertain"` والرد يكون "مش متأكد، ممكن تعيد؟" وما يتنفّش أي feature handler.

### أوامر الصوت (9 Commands / 467 عبارة)
موجودة في `voice/commands.json`، بالعربي والإنجليزي، معvoegت كثيرة لكل أمر عشان المستخدم محتاجش يحفظ جملة ثابتة.

| الأمر (ID) | الفीचر (Feature) |aken argument (اسم) | أمثلة |
|---|---|---|---|
| `read_text` | `ocr` | لا | "اقرأ اللي مكتوب" |
| `identify_person` | `face` | لا | "مين اللي قدامي؟" |
| `detect_objects` | `objects` | لا | "بمسح المكان حواليك دلوقتي" |
| `describe_scene` | `scene` | لا | "بوصفلك المكان دلوقتي" |
| `emergency` | `emergency` | لا | "ببعت نداء طوارئ دلوقتي" |
| `device_status` | `device` | لا | "البطارية 87 بالمئة" |
| `describe_emotion` | `emotion` | لا | "إزاي ببدو؟" |
| `teach_person` | `face_teach` | **نعم** | "احفظ الشخص ده اسمه كريم" |
| `correct_person` | `face_correct` | **نعم** | "لأ ده كريم" |

- الأوامر اللي بترضى بالاسم (`teach_person`, `correct_person`) بتقبل أي جملة تبدأ بcue من الـ JSON والباقي bleibt الاسم (free-text).
- الـ matcher بيسمح بخطأ אחד في الكلمة الدالة (مثلاً `احفض الشخص` → `احفظ الشخص`) مع `argument_prefix_min_score=0.88`.

###uja 매칭 (Intent Matcher)
- normalize للعربية (إزالة التشكيل، تحويل `ة`→`ه`, `ى`→`ي`, أرقام هندية→إنكليزية، إلخ).
- RapidFuzz: char ratio + token sort + token set weighted.
- threshold `0.78`، min margin `0.05`.
- نتائج مقاسة: **73/80 = 91.25%** صحيحة، **0 إجابة خاطئة بثقة**، **14/14 جملة غير متعلقة تم رفضها**.
- 2.93 ms لكل جملة.

### الميزات الفعلية (Voice Features)
موجودة في `voice/features.py`، بتستورد موديولات ياسر من غير ما تعدل فيها ( vía `sys.path`):

1. **Face Identification (`face`)** — يفتح الكاميرا، يختار أكبر وجه، يقارن مع قاعدة البيانات (`FaceDatabase.recognize`).
   - لو similarity ≥ 0.5 واسم معروف → `"ده Moaz"` / `"This is Moaz."`
   - لو غير معروف → `uncertain` + "مش متأكد، ممكن تعيد؟" (ما يقولش اسم غلط أبداً).

2. **Emotion (`emotion`)** — يستخدم موديل HSEmotion ONNX من ياسر.
   - يرجع التسمية الإنجليزية الرسمية + `emotion_ar` + رد بالعربي والإنجليزي.
   - مثال: `"وشك بيقول إنك فرحان."` / `"You look happy."`
   -vad شئلات من غير "Translated: ..." القديم.

3. **Teach Person (`face_teach`)** — يحفظ شخص جديد.
   - يكلم 5 frames، يخلص الدفئ (warmup 2 frame)، يحتفظ باللي فيه Face (≥ 2 عينات)، يكتب JPEGs في `Faces/<name>/`، يكمل الـ embedding cache.
   - الاسم لازم يكون في **نفس الجملة** ("احفظ الشخص ده اسمه كريم").
   - لو الوجه معروف باسم تاني → يرفض ويقول: "الشخص ده باين إنه Moaz. لو مش هو، قول: لأ، ده كريم."

4. **Correct Person (`face_correct`)** — يصحح اسم غلط.
   - يضيف عينات للاسم الجديد.
   - لو الـ folder القديم كان لنفس الوجه (≥ 75% من embeddings تتطابق مع cosine ≥ 0.5) → ينقله لـ `Faces/_archive/<name>_<time>/` (ما بحذفش حاجة).
   - lofolder مختلط ما ينقلش.
   - يتحقق (verify) بعد الحفظ، ولو ما تأكدش يقول "حفظت صورة يوسف، بس لسه مش متأكد إنه هو."

### Wake Word ("Hey Vision")
- موديل محلي على openWakeWord (6.2 KB logistic + front-end 3.7 MB).
- threshold `0.99`، measured FRR **0/13** (صوت معاذ)، FAR **0/23**.
- sustainability: 3 frames متتالية (~240 ms) عشان ما يصحش على spike واحد.
- تم إضافة **Energy Gate** (`wake_min_rms=0.015`) — المودل ما يشتّعلش إلا لو مستوى صوت الميكروفون فوق الحد الأدنى.
- تم إضافة **STT Verifier** — بعد ما يتعدى الـ score والـ cooldown، Akten آخر ثانيتين صوت ويعمل STTforced English، ويتأكد إن transcript يحتوي "hey vision". لو لا → يتم تجاهل false wake من غير تسجيل ولا رد.
- الرد الفوري بعد الاستيقاظ: `"على السمع، أمرك؟"` / `"Yes, I'm here. What can I do for you?"`

### النهايات (CLI)
- `python -m voice.pipeline --text "..." --features face,emotion --no-speak`
- `python -m voice.pipeline --mic --features face,emotion --no-speak` (المايك + wake + الكاميرا)
- `python -m voice.pipeline --file <wav> --no-speak`
- `python -m voice.demo --all` (ديمو شامل على صور محفوظة من غير كاميرا)
- `python -m voice.demo --wake-check` (تشخيص حي للدرجات)
- `python -m voice.demo --calibrate 3` (تسجيل 3 جمل واقتراح threshold آمن)
- `python -m voice.features identify|emotion|enroll|correct --image ... --name ... --faces-dir ... --cache ...` (تجربة على صور بدون كاميرا)

---

## 3. البنية والملفات الأساسية

| الملف | الشغل |
|---|---|
| `common/contract.py` | القاموس الموحد `ok/uncertain/error` |
| `voice/config.py` | كل القيم القابلة للتعديل (thresholds, paths, audio, wake, intents, features) |
| `voice/intents.py` | Intent matcher، normalize، fuzzy scoring |
| `voice/enrollment.py` | استخراج الاسم من الجملة (`extract_name`)، تنظيف اسم المجلد (`folder_name`) |
| `voice/features.py` | Adapters لـ face و emotion + teach/correct + CLI للصور |
| `voice/pipeline.py` | بليند demandait: wake → record → STT → intent → TTS، مع أوامر جديدة `--wake-debug`, `--wake-min-rms`, `--wake-threshold` |
| `voice/wake.py` | openWakeWord detector، energy gate، sustain frames، STT verifier |
| `voice/orchestration.py` | priority queue، model manager، timeout gate (الأسبوع 4) |
| `voice/demo.py` | ديمو `--all`، `--wake-check`، `--calibrate`، `--live` (المايك + الكاميرا الفعلي) |
| `voice/commands.json` | 467 عبارة، 9 أوامر، الردود بالعربي والإنجليزي |
| `voice/models/` | الموديلات المحملة محلياً (ما تُرفع على git) |
| `tests/` | 756 اختبار، 1 skip |

---

## 4. النتائج المقاسة (عربية laptop، غير Pi)

| القياس | القيمة |
|---|---|
| STT base WER | 0.099 (عربي 0.212 / إنجليزي 0.021) |
| STT small WER | 0.074 |
| Intent exact match | 467/467 = 100% |
| Intent held-out | 73/80 = 91.25% |
| Intent confident wrong | 0/80 |
| Negatives rejected | 14/14 |
| Wake FRR (Moaz) | 0/13 |
| Wake FAR | 0/23 |
| Face similarity (Moaz/Yousef) | 1.000 |
| Face cross-person | ≤ 0.17 |
| Tests | 756 passed, 1 skipped |
| pip check | نظيف |
| numpy==2.2.6, torch==2.14.1 | غير مغيّرين |

---

## 5. الحالة الحالية (Where we are)

كود feature مكتمل ومCommit على الفرع `moaz/voice-assistant`، وكل الاختبارات ناجحة.  
البوت شغال مع النصوص والصور المحفوظة، والمشكلة الرئيسية اللي بنواجهها دلويت في **التشغيل الحي بالمايك (live mic)**:

### المشكلة الحالية
معاذ بيقول إن لما يقول **Hey Vision** البوت ما بيسمعش الكلمة، أو لو سمعها ما يردش صح.原因명을시킨اش للضوضاء المحيطة (ambient noise) في الغرفة.

### التشخيص اللي اتعمل
- شغّلنا `voice.demo --wake-check` ولفينا إن الضوضاء بتوصل لس코ور 0.998–0.9999 من غير ما أحد يتكلم → كان يوقّع false wakes.
- أضفنا الطاقة (energy gate)، sustain frames، و STT verifier عشان نردّي false positives.
- لسه معاذ بيواجه مشكلة إن كلمة "Hey Vision" ما تتفهمش من الميكروفون بتاعه في بيئته.
- probable原因ين:
  1. **min_rms عالي جداً** (0.015) → الميكروفون what he's saying ما يوصلش للحد الأدنى → المودل ما يشتّعلش.
  2. **threshold عالي جداً** (0.99) → صوت معاذ ما يوصلش للدرجة المطلوبة.
  3. **البيئة صاخبة** → الضوضاء بت masking الكلمة أو بتسبب false positives.

### الأوامر التشخيصية (ليتم تشغيلها على جهاز معاذ)
```powershell
# المسار الصحيح للـ venv (موجود في مجلد blind AI الأصلي، حتى لو واقف في voice-assistant)
$py = 'C:\Users\Home\Desktop\Moaz\blind AI\venv\Scripts\python.exe'
cd 'C:\Users\Home\Desktop\Moaz\Blind-System-moaz\voice-assistant'

# 1) تشخيص حي - اشوف الدرجات في كل ثانية، وقل "Hey Vision"
& $py -m voice.pipeline --mic --features face,emotion --wake-debug --no-speak

# 2) لوشف إن الـ rms منخفض (صوت الميكروفون ضعيف)
& $py -m voice.pipeline --mic --features face,emotion --wake-min-rms 0.005 --wake-debug --no-speak

# 3) لوشف إن الـ score منخفض (المودل ما يعرفش صوتك)
& $py -m voice.pipeline --mic --features face,emotion --wake-threshold 0.95 --wake-debug --no-speak

# 4) كاليبر نهائي بعد ما تعرف الأرقام
& $py -m voice.demo --calibrate 3
& $py -m voice.pipeline --mic --features face,emotion --wake-threshold <الرقم> --seconds 15 --no-speak
```

### مخرجات التشخيص المتوقعة
كل ثانية سيطبع:
```
  5.0s  score=0.9974  rms=0.0230  threshold=0.99  min_rms=0.015
```
- لو `rms < min_rms` → المودل ما يشتّعلش أصلاً → الحل: خفف `min_rms`.
- لو `rms` طبيعي بس `score < threshold` → صوت معاذ ما يوصل → الحل: خفف `threshold` أو سجل جمل جديدة (`--calibrate`).

---

## 6. ما لم يتم إنجازه بعد (المحدوديات)

- **لا يوجد Raspberry Pi 5** — كل الأرقام measured على laptop، لا يوجد ادعاء بأداء Pi.
- **لا يوجد LLM / محادثة حرة** — الجمل غير موجودة في `commands.json` ترجع "مش متأكد".
- **YOLO/OCR handlers لسه stubs** — `detect_objects`, `describe_scene`, `read_text` ترجع `pending` فقط.
- **التعليم بالكاميرا الحية جربناه جزئياً** — الكود موجود (5 frames + warmup) لكن لم يتم التحقق النهائي على ويب كام حقيقي في كل السيناريوهات.
- **التعليم multi-turn غير موجود** — الاسم لازم يكون في نفس الجملة، لا يوجد "مين؟ ... كريم" follow-up.
- **قاعدة البيانات مقيدة بصوت معاذ** — موديل wake word متدرب على صوت معاذ فقط، متكلم تاني ممكن يحصل false negative.
- **نموذج wake word الحالي غير صالح للديمو الحي** — الرأس اللوجستي مشبع على بيانات التدريب (صمت رقمي + ضوضاء بيضاء Gaussian)، ويرجع درجات ~0.999 على أي صوت في البيئة. لا توجد عتبة تحقق FAR ≤ 1 تنبيه كاذب/ساعة في أي بيئة. يجب إعادة التدريب باستخدام المدرب الرسمي لـ openWakeWord على Google Colab مع ضوضاء البيئة الحقيقية كسلبيات (انظر `docs/wake_retrain.md`)، أو الاعتماد على push-to-talk / موديل جاهز مؤقتاً للعرض التوضيحي.

---

## 7. كيف يبدأ شخص جديد经验 مع الكود

```powershell
# الانتقال للمجلد المرفع على GitHub
cd 'C:\Users\Home\Desktop\Moaz\Blind-System-moaz\voice-assistant'

# المسار للبايثون (الموديلات والـ venv في المجلد الأصلي)
$py = 'C:\Users\Home\Desktop\Moaz\blind AI\venv\Scripts\python.exe'

# تشغيل الاختبارات
& $py -m pytest -q

# تشغيل الديمو الشامل على صور (من غير كاميرا)
& $py -m voice.demo --all

# تشغيل البوت الحي بالمايك والكاميرا
& $py -m voice.pipeline --mic --features face,emotion --no-speak

# تشخيص wake word
& $py -m voice.pipeline --mic --features face,emotion --wake-debug --no-speak
```

---

## 8. الروابط

- PR المقترح (غير مفتوح بعد): https://github.com/yousefashrafnadi200-arch/Blind-System-/pull/new/moaz/voice-assistant
- المستودع: https://github.com/yousefashrafnadi200-arch/Blind-System-.git

---

## 9. طلب للماسدج الجديد

عند فتح ماسدج/إشاعة جديدة، يرجى تضمين:
1. Output أمر `--wake-debug` أثناء قول "Hey Vision" (لمعرفة `score` و `rms` الفعلية).
2. Output أمر `--calibrate 3` (للحصول على `suggested threshold`).
3. إصدار ويندوز وميكروفون المستخدم (لضبط `wake_min_rms`).
4. تأكيد أن `pip check` نظيف و `pytest` يمر (756 passed).