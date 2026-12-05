# تقرير الاسترجاع — 05 Dec 2026

## الخلاصة في سطر واحد

**كل ملفات الكود والتوثيق رجعت بالكامل (771 passed, 1 skipped)، لكن التسجيلات الصوتية (122 عيّنة "Hey Vision" + 7 ملفات خلفية) اتمسحت نهائياً ومش موجودة في أي مكان، ومحتاجة تتسجل من جديد.**

---

## 1. الكود: تم استرجاعه بالكامل ✅

تمت إعادة بناء الملفات النهائية حرفياً من قاعدة جلسات OpenCode
(`C:\Users\Home\.local\share\opencode\opencode.db`) بإعادة تنفيذ كل
عمليات `write`/`edit` بالترتيب الزمني على نسخة `D:`.

| الملف | الحالة |
|---|---|
| `voice/wake.py` | ✅ مطابق بايت-ببايت لـ `D:\Downloads\wake.py.txt` (37342 بايت / 886 سطر) |
| `voice/pipeline.py` | ✅ إصلاح CLI والتشخيص |
| `voice/config.py` | ✅ `wake_sustain_frames=6` + تعليقات |
| `tests/test_wake.py` | ✅ النسخة المتقدمة |
| `tests/test_pipeline.py` | ✅ النسخة المتقدمة |
| `wake_eval.py` | ✅ أداة قياس FRR/FAR |
| `record_eval.py` | ✅ سكريبت التسجيل |
| `tests/test_record_eval.py` | ✅ 6 اختبارات |
| `check_scores.py` | ✅ فحص تشبّع الموديل |
| `organize_for_colab.py` | ✅ تنظيم بيانات التدريب |
| `hey_vision.yaml` | ✅ إعدادات openWakeWord |
| `docs/wake_eval_howto.md` | ✅ توثيق القياس |
| `docs/wake_retrain.md` | ✅ توثيق إعادة التدريب |
| `PROJECT_SUMMARY.md` | ✅ ملخص المشروع |

### إثبات أن الاستعادة صحيحة

```
.\venv\Scripts\python.exe -m pytest -q
# 771 passed, 1 skipped in 6.11s
```

نفس الرقم النهائي المسجّل في الجلسة الأصلية. التعديلات الثلاثة التي فشلت
في الجلسة الأصلية فشلت في نفس المكان أثناء إعادة البناء (أي أن إعادة
البناء أمينة، ولم تُخترع تعديلات).

---

## 2. البيانات الصوتية: مفقودة ❌

| الموقع | المحتوى | العدد |
|---|---|---|
| `eval/quiet/positive` | عيّنات "Hey Vision" | 32 |
| `eval/fan/positive` | عيّنات "Hey Vision" | 30 |
| `eval/tv/positive` | عيّنات "Hey Vision" | 30 |
| `eval/walking/positive` | عيّنات "Hey Vision" | 30 |
| `eval/*/negative` | ملفات ضوضاء (neg_01...، 5 دقائق/ملف) | 7 |
| `hey_vision_colab/.../positive_train` | نسخ من الـ 122 | 122 |
| `hey_vision_colab/.../background_train` | نسخ من الـ 7 | 7 |

### ما تم عمله للبحث عنها

- **git history:** غير موجودة — الصوتيات في `.gitignore` ولم تُرفع أبداً.
- **سلة محذوفات C: و D::** فحص كامل لكل ملفات `$I` — لا أثر.
- **Temp / Downloads / Desktop:** لا أثر لأي مجلد `eval/` أو `hey_vision_colab/`.
- **قاعدة OpenCode:** تخزّن نص المحادثات فقط، ولا تخزّن صوتاً.

**النتيجة: غير قابلة للاسترجاع. لازم تتسجل من جديد.**

---

## 3. صوتيات موجودة حالياً (يمكن الاستفادة منها)

| الملف | الاستخدام |
|---|---|
| `tests/audio_samples/wake/hey_vision_0*.wav` (10) | اختبارات فقط، مش بيانات تدريب |
| `voice/cache/wake/calibration/positive_0*.wav` (3) | معايرة |
| `tests/audio_samples/{ar,en}_{around,read}_01.wav` (4) | اختبارات STT |

هذه لا تكفي لتدريب أو قياس موثوق، لكنها كافية كـ smoke test.

---

## 4. الموديل الحالي

- `voice/models/wake/hey_vision.onnx` (6358 بايت) — رأس Logistic مشبع،
  وليس الموديل النهائي المطلوب.
- الموديلات المشتركة (`melspectrogram.onnx`, `embedding_model.onnx`) موجودة
  وسليمة.
- الموديل البديل `hey_jarvis_v0.1.onnx` موجود.

**الخلاصة:** الكود جاهز لإعادة التدريب والقياس، وينقص فقط الصوت.

---

## 5. الخطوة التالية

راجع الخطة التفصيلية في:

```
docs/restore_and_retrain_plan.md
```

وتسجيل سريع لكل البيئات:

```powershell
.\record_all.ps1
```
