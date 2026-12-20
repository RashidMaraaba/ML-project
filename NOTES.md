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

---

## Phase 2 — Preprocessing + Baseline

**الملفات:**
- `src/preprocessing.py`: الدالة `make_preprocessor(scale=True, drop_features=None)` (سطر 15).
- `src/evaluation.py`: الـ CV والـ metrics وتكلفة الأخطاء.
- `experiments/baseline.py`: بيشيك الـ preprocessing، وبيشغّل الـ Dummy baselines.
- التشغيل: `python -m experiments.baseline`، والنتيجة بتنحفظ بـ `reports/tables/baseline_cv.csv`.

**شو بيعمل الـ ColumnTransformer؟** (كل نوع أعمدة إله معالجة خاصة)
| الأعمدة | المعالجة | ليش |
|---|---|---|
| `tenure`, `MonthlyCharges`, `TotalCharges` | `SimpleImputer(median)` ← `StandardScaler` | الـ median بيعبّي الـ 11 قيمة الفاضية. والـ scaling بيخلي كل عمود mean=0 و std=1، عشان `TotalCharges` (لحد 8,700) ما يسيطر على المسافة بالـ KNN |
| `SeniorCitizen` | passthrough | هو أصلاً 0/1 |
| 15 عمود categorical | `OneHotEncoder` | كل category بتصير عمود 0/1، مثلاً `Contract` بيصير 3 أعمدة |

النتيجة: **19 عمود ← 45 عمود**.

**أهم نقطة بالمناقشة: ليش الـ preprocessing جوا `Pipeline`؟**
```python
model = Pipeline([("pre", make_preprocessor()), ("clf", SomeClassifier())])
```
بالـ cross-validation، لكل fold بيصير `fit` على الـ 4 folds تبع التدريب بس: الـ median والـ mean/std والـ categories بينحسبوا منهم، وبعدين بينطبّقوا (`transform`) على الـ fold الخامس.
لو عملنا scaling على كل الداتا **قبل** الـ CV، الـ mean والـ std كانوا رح ينحسبوا من الـ validation fold كمان، وهاد **leakage**.

**`handle_unknown="ignore"`:** لو إجا زبون بـ category ما شفناها بالتدريب (مثلاً بالـ app)، ما بيصير crash، بس كل أعمدة الـ one-hot تبعه بتصير 0.

**CV** (`get_cv()`, `src/evaluation.py` سطر 12): `StratifiedKFold(5, shuffle=True, random_state=42)`. كل الموديلات بتاخد **نفس** الـ 5 folds، فالمقارنة عادلة.

**تكلفة الأخطاء** (`cost_per_customer`, سطر 17):
`cost = (5 × FN + 1 × FP) / عدد الزباين`

**نتائج الـ Baselines** (5-fold OOF على الـ train، n = 5,634):
| القاعدة | Accuracy | Recall | Cost / زبون |
|---|---|---|---|
| ما نعطي حدا عرض | **0.735** | 0 | 1.327 |
| نعطي الكل عرض | 0.265 | 1.0 | **0.735** |
| عشوائي | 0.594 | 0.24 | 1.214 |

**الدرس:** القاعدة اللي الـ accuracy تبعها أعلى إشي (0.735) هي **الأغلى** (1.327)، والقاعدة اللي الـ accuracy تبعها أقل إشي (0.265) هي **الأرخص** (0.735)!
السبب إنه تفويت churner بيكلّف 5 أضعاف العرض.
- "ما نعطي حدا": 1,495 FN × 5 = 7,475، وتقسيم 5,634 بيطلع 1.327
- "نعطي الكل": 4,139 FP × 1 = 4,139، وتقسيم 5,634 بيطلع 0.735

→ **أي موديل حقيقي لازم يطلع cost أقل من 0.735 لكل زبون، وإلا أحسن نعطي الكل عرض.**

### إذا الدكتور غيّر... (Phase 2)
- **"شيل Contract"** → بـ `src/config.py` (سطر 32) بتحط `DROP_FEATURES = ["Contract"]`، فالأعمدة بتصير 42 بدل 45. التوقع: الأداء بينزل، بس مش كثير، لأنه `tenure` بيحمل جزء من نفس المعلومة (الـ two-year contracts عادةً tenure تبعهم طويل).
- **"بدّل الـ median بـ mean"** → `src/preprocessing.py` سطر 30: `strategy="mean"`. التوقع: تقريباً ما في فرق، لأنه بس 8 صفوف بالـ train فاضية.
- **"شيل الـ scaling"** → `make_preprocessor(scale=False)`. ما بيأثر على الـ Dummy ولا على الـ trees، بس بيخرّب KNN و SVM (رح نشوفه بـ E1).
- **"غيّر التكلفة لـ FN = 10"** → `COST_FN = 10` بـ config. "ما نعطي حدا" بتصير 2.654، و"نعطي الكل" بتضل 0.735 (لأنه ما فيها FN).
