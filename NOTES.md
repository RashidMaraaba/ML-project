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

---

## Phase 1 — EDA + Data Dictionary + Problem framing

**المشكلة (اتفقنا عليها):** المستخدم هو فريق الـ retention، والقرار هو: نعطي الزبون عرض ولا لأ.
- **FN** (زبون رح يترك وما عطيناه عرض) → خسرنا الزبون → تكلفة **5**
- **FP** (عطينا عرض لزبون كان رح يضل أصلاً) → دفعنا تمن العرض على الفاضي → تكلفة **1**

**ليش عملنا الـ split قبل الـ EDA؟** (`src/data.py`)
- `train_test_split(..., stratify=y, random_state=42)` → 80% train (5,634) و 20% test (1,409)، والاتنين فيهم 26.5% churn.
- الـ indices بتنحفظ بـ `data/split_indices.json`، فكل سكربت بعدين بشوف **نفس** الـ test set بالزبط.
- لو تطلّعنا على علاقات الـ features مع الـ Churn بالداتا كاملة، كنا رح "نشوف" الـ test وناخد قرارات بناءً عليه (leakage خفيف). عشان هيك كل الـ churn rates والـ correlations محسوبة على الـ train بس.

**أهم النتائج (بتنحكى بالمناقشة):**
1. `TotalCharges` نوعه text مش رقم، وفيه 11 قيمة فاضية، وهدول بالزبط الـ 11 زبون اللي `tenure = 0` (زباين جداد لسا ما انحسبلهم فاتورة). حوّلناهم لـ NaN، وبنعمل impute جوا الـ pipeline (Phase 2).
2. الداتا **imbalanced**: 26.5% churn. موديل غبي بيحكي دايماً "No" بياخد 73.5% accuracy وما بيمسك ولا churner، عشان هيك الـ accuracy مش مقياسنا.
3. ما في outliers حسب قاعدة 1.5×IQR، فما حذفنا إشي.
4. أقوى features لحالها: `Contract` (month-to-month بيتركوا 42.7%، و two-year بس 2.9%)، و `tenure` (الـ churners مدتهم قصيرة)، وما عندهم `OnlineSecurity`/`TechSupport`، و Electronic check (45.7%).
5. `gender` و `PhoneService` تقريباً ما إلهم أي تأثير (AUC ≈ 0.50).
6. `TotalCharges ≈ tenure × MonthlyCharges` (correlation 0.9996)، يعني معلومة مكررة. رح نجرّب نشيلها بـ E2.
7. **Leakage:** ما في ولا عمود بينسجّل بعد ما الزبون يترك، وأقوى feature لحاله AUC تبعه 0.74 (بعيد عن 1.0). القيد الوحيد: الداتا snapshot وحدة.

**التوقع النظري للـ threshold (رح نقارنه مع النتيجة الحقيقية بـ E4):**
القاعدة: بنعطي عرض إذا التكلفة المتوقعة لما **ما** نعطيه عرض أكبر من التكلفة لما **نعطيه**:
`p × C_FN > (1 − p) × C_FP`  →  `p > C_FP / (C_FP + C_FN)`

| C_FN (C_FP = 1) | threshold نظري |
|---|---|
| 3 | 1/4 = **0.25** |
| 5 | 1/6 ≈ **0.167** |
| 10 | 1/11 ≈ **0.091** |

→ كل ما تكلفة الـ FN تزيد، الـ threshold بينزل، فالموديل بيحكي "churn" لزباين أكثر: الـ recall بيطلع والـ precision بتنزل.
⚠️ هاد صحيح بس لو الـ scores تبع الموديل **calibrated probabilities**. موديلات زي KNN و RF و SVM مش calibrated، عشان هيك بـ E4 رح نختار الـ threshold من الـ out-of-fold predictions (نجرّب كل الـ thresholds ونختار أقل تكلفة كلية)، وبنقارنه مع هالجدول.

### إذا الدكتور غيّر... (Phase 1)
- **"غيّر نسبة الـ test لـ 30%"** → `TEST_SIZE` بـ `src/config.py`، **وامسح** `data/split_indices.json` (لأنه محفوظ)، وبعدين `python -m src.data`. بيطلع train 4,930 و test 2,113، والـ churn rate بضل ≈ 26.5% بسبب الـ stratify.
- **"شيل الـ stratify"** → الـ churn rate بالـ train والـ test بيختلف شوي عن 26.5%، والفرق بيكبر لما الداتا تكون صغيرة.
- **"احسب الـ churn rate لـ feature معيّن"** → بالـ notebook، section 6: `train.groupby("Contract")["Churn"].mean()`.
