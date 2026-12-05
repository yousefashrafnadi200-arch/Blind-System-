# hey_vision_colab

هذا المجلد بيتبني تلقائياً بأمر:

```powershell
.\venv\Scripts\python.exe organize_for_colab.py
```

بعد تسجيل بيانات `eval/` (شوف `docs/restore_and_retrain_plan.md`).

الشكل النهائي المتوقع:

```
hey_vision_colab/
└── hey_vision_model/
    └── hey_vision/
        ├── positive_train/     # 120+ عيّنة "Hey Vision" حقيقية
        └── background_train/   # ملفات ضوضاء (neg_*.wav)
```

هذا المجلد هو اللي ترفعه على Google Colab للتدريب باستخدام
`hey_vision.yaml` و`openWakeWord/train.py`.

> ملاحظة: قبل ما تشغّل `organize_for_colab.py` لازم يكون عندك `eval/`
> فيه الإيجابيات والسلبيات. لو `eval/` مش موجود، السكريبت هيقول
> `Missing: eval/...` ومش هينسخ حاجة.
