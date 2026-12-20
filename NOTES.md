# ملاحظات للمناقشة (Defense Notes)

هاد الملف إلك يا رشيد: كل مرحلة شو عملنا وليش، وأهم سطور الكود، وقسم "إذا الدكتور غيّر...".

---

## Phase 0 — Setup

**شو عملنا:**
- عملنا virtual environment (`.venv`) عشان المكتبات تكون خاصة بالمشروع وما تتخبط مع غيره.
- `requirements.txt` فيه versions مثبّتة (pinned) → أي حدا بنزّل نفس النسخ وبطلعله نفس النتائج (reproducibility).
- `src/config.py` هو المكان الوحيد للإعدادات: `RANDOM_STATE = 42`، نسبة الـ test (20%)، عدد الـ folds (5)، أسماء الأعمدة، وتكلفة الأخطاء (FN = 5, FP = 1).
- `.gitignore` بيمنع رفع `.venv` و`__pycache__` والموديلات المحفوظة على GitHub.
- `git init` وأول commit.

**ليش `RANDOM_STATE` بمكان واحد؟** لو الدكتور قال "غيّر الـ seed"، بتغيّره بسطر واحد بـ `src/config.py` وكل السكربتات بتاخده.

**ليش الـ cost بالـ config؟** لو الدكتور قال "خلي تكلفة الـ FN = 10"، بتغيّر `COST_FN` بـ `src/config.py` وبتعيد تشغيل سكربت الـ threshold (E4) → الـ threshold رح ينزل (الموديل بصير يحكي "churn" أكثر) لأنه تفويت churner صار أغلى.

**أوامر التشغيل (PowerShell):**
```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

**ملاحظة عن جهازك:** كلمة `python` عندك بالـ PATH بتشغّل نسخة MSYS2 (`C:\msys64\ucrt64\bin\python.exe`) مش Python الرسمي.
نزّلنا Python 3.12.10 الرسمي بـ `%LOCALAPPDATA%\Programs\Python\Python312\` وعملنا الـ `.venv` منه.
الـ `.venv` جاهزة، فكل اللي بتحتاجه:
```powershell
.venv\Scripts\Activate.ps1      # بعدها كلمة python بتشغّل نسخة الـ venv الصح
python -c "import sklearn; print(sklearn.__version__)"   # لازم يطلع 1.10.0
```
لو بدك تعيد عمل الـ venv من الصفر:
`& "$env:LOCALAPPDATA\Programs\Python\Python312\python.exe" -m venv .venv`
