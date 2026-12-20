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

---

## Phase 3 — KNN from scratch (NumPy)

**الملفات:**
- `src/knn_scratch.py`: الكلاس `KNNScratch(k, weights)`.
- `experiments/knn_verify.py`: المثال بالإيد، والمقارنة مع sklearn.
- التشغيل: `python -m experiments.knn_verify` (بياخد حوالي دقيقتين). الجداول بتنحفظ بـ `reports/tables/knn_*.csv`.
- **بالمناقشة:** `python -m experiments.knn_verify --quick` بيشغّل Part A بس (المثال بالإيد، حوالي 3 ثواني).
- **بالتجارب E1–E5** بنستعمل `sklearn_knn(k, weights)` من `src/models.py`، لأنه أسرع بكثير وأثبتنا إنه مطابق لتبعنا. الـ `weights="distance"` فيه برضو 1/d²، زي تبعنا. بـ Phase 4 (جدول المقارنة) بنستعمل `KNNScratch` تبعنا.

**الخوارزمية بالكود** (`src/knn_scratch.py`):
| خطوة | السطر | شو بيعمل |
|---|---|---|
| `fit` | 25 | ما في تدريب، بس بيحفظ `X_train` و `y_train` (**lazy learner**) |
| 1. المسافة | 39 | `d = sqrt(sum((x_train - x)²))`: Euclidean distance لكل نقاط التدريب |
| 2. أقرب K | 41 | `argsort(d)[:k]`: بيرتّب المسافات وبياخد أول K |
| 3. الأوزان | 46–58 | `uniform` معناها كل جار إله صوت 1. `distance` معناها `w = 1/d²` |
| 4. الـ score | 67 | score الكلاس = مجموع أوزان جيرانه ÷ مجموع كل الأوزان |
| التنبؤ | 76–78 | الكلاس اللي إله أعلى score. لو تعادل → **0** (`argmax` بياخد أول واحد) |

حالة خاصة: لو في نقطة تدريب مسافتها **0** (نسخة مطابقة)، `1/0²` بتطلع ∞، فبنخلّي النقاط اللي مسافتها 0 بس هي اللي بتصوّت.

**ملاحظة مهمة:** `weights="distance"` بـ sklearn بيستعمل **1/d** مش **1/d²**. عشان هيك بالمقارنة أعطينا sklearn دالة مخصّصة `inverse_square_weights` (1/d²) زي السلايدات.

### مثال محلول بالإيد (Part A)
6 نقاط تدريب (feature واحد)، والنقطة الجديدة **x = 5**:

| النقطة | x | class | المسافة \|x − 5\| | الوزن 1/d² |
|---|---|---|---|---|
| P2 | 4.0 | 1 | 1.0 | 1.0000 |
| P3 | 6.5 | 0 | 1.5 | 0.4444 |
| P1 | 2.0 | 0 | 3.0 | 0.1111 |
| P4 | 8.5 | 1 | 3.5 | 0.0816 |
| P0 | 1.0 | 0 | 4.0 | 0.0625 |
| P5 | 9.0 | 1 | 4.0 | 0.0625 |

(الجدول مرتّب حسب المسافة. لما يكون في feature واحد، المسافة Euclidean = `sqrt((x−5)²) = |x−5|`)

| K | الجيران | Majority vote | التنبؤ | Weighted (1/d²) | score class 1 | التنبؤ |
|---|---|---|---|---|---|---|
| 1 | P2 | 1:1، 0:0 | **1** | 1 : 0 | 1.000 | **1** |
| 2 | +P3 | 1:1، 0:1 → **تعادل** | **0** | 1 : 0.4444 | 1/1.4444 = 0.692 | **1** |
| 3 | +P1 | 1:1، 0:2 | **0** | 1 : 0.5556 | 1/1.5556 = 0.643 | **1** |
| 4 | +P4 | 1:2، 0:2 → **تعادل** | **0** | 1.0816 : 0.5556 | 1.0816/1.6372 = 0.661 | **1** |
| 5 | +P0 | 1:2، 0:3 | **0** | 1.0816 : 0.6181 | 1.0816/1.6997 = 0.636 | **1** |

**شو بنتعلّم منه؟**
- بالـ majority vote، التنبؤ **بيتغيّر مع K**: من K=1 لـ K=2 بيقلب من 1 لـ 0، لأنه الجيران البعاد إلهم نفس الصوت تبع الأقرب.
- بالـ weighted vote، P2 (أقرب جار، d=1، وزنه 1) بضل **يسيطر**، لأنه P3 وزنه 0.44 بس، والبعاد أوزانهم صغيرة كثير (0.06–0.11). فالتنبؤ بضل 1.
- K زوجي ممكن يعمل **تعادل** (K=2 و K=4)، وعشان هيك بنفضّل K **فردي** بالـ binary classification.
- النتائج هاي طابقت sklearn بالزبط (`same_scores = True` بكل الصفوف).

**كيف تحسب مسافة بـ 2 features (لو الدكتور سأل):**
نقطة A = (tenure=2، Monthly=70) و B = (tenure=5، Monthly=74) → `d = sqrt((2−5)² + (70−74)²) = sqrt(9 + 16) = 5`.
⚠️ بدون scaling: `TotalCharges` (بالآلاف) كان رح يسيطر على المسافة، والفرق بالـ tenure (بالعشرات) ما كان رح يبيّن. عشان هيك بنعمل StandardScaler (E1 رح يثبتها).

### التحقق مقابل sklearn (Part B و C)
- **B:** عملنا fit للـ preprocessor على 4 folds، وسألنا عن الـ fold الخامس (1,127 زبون، 45 feature)، وجرّبنا K = 1, 3, 5, 11, 25, 51، والنوعين من الـ vote.
  - المسافات: أكبر فرق **8.4e-8**، وهاد بس rounding.
  - الجيران: 88.7–99.8% من الصفوف نفس الجيران بالزبط. **كل** الصفوف اللي فيها فرق كانت **ties**، يعني نقاط تدريب على نفس المسافة بالزبط (31 نقطة تدريب إلها نسخة مطابقة).
  - **Vote check:** أعطينا الكود تبعنا نفس الجيران اللي sklearn اختارهم، وطلع الـ score نفسه بالزبط (الفرق ≤ 2.2e-16). يعني الـ voting صح 100%.
  - التنبؤات: 99.8–100% متطابقة.
- **C:** Pipeline كامل مع 5-fold CV: الـ ROC-AUC تبعنا 0.7834 وتبع sklearn 0.7833 (K=5)، والفرق بالخانة الرابعة.

**ليش في فرق صغير؟** (سؤال متوقع)
sklearn بيحسب المسافة بطريقة سريعة `‖a‖² − 2a·b + ‖b‖²`، وفيها rounding error حوالي 1e-8. نحن بنحسبها مباشرة `sqrt(Σ(a−b)²)`.
لما نقطتين بنفس المسافة بالزبط وإلهم labels مختلفة، وبس وحدة فيهم بتفوت بالـ K، كل implementation ممكن تختار وحدة غير التانية (**tie-breaking**). هاد مش bug، والدليل إنه الـ vote check طلع صفر.

### إذا الدكتور غيّر... (Phase 3)
- **"غيّر K بالمثال"** → `experiments/knn_verify.py`، Part A، الـ loop `for k in range(1, 6)`. التوقع موجود بالجدول فوق.
- **"غيّر الوزن لـ 1/d"** → `src/knn_scratch.py` سطر 58: `1.0 / dist[row]` (وكمان سطر 90 عشان sklearn يطابق). التوقع: الجيران البعاد بصير وزنهم أكبر شوي، فالنتيجة بتقرب من الـ majority vote. بالمثال: K=5 بيصير 1/1 + 1/3.5 = 1.286 مقابل 1/1.5 + 1/3 + 1/4 = 1.25، فبضل 1 بس بفرق أصغر بكثير.
- **"K كبير كثير (مثلاً K = كل الـ train)"** → **underfitting**: كل الزباين بياخدوا تقريباً نفس الـ score (نسبة الـ churn العامة 0.265 بالـ uniform)، فالموديل بيتنبأ دايماً بالـ majority class.
- **"K = 1"** → **overfitting**: الـ train accuracy بتكون ≈ 100% (كل نقطة أقرب جار إلها هي حالها)، بس الـ validation أسوأ. رح نشوفه بـ E3.

---

## Phase 4 — مقارنة الموديلات (5-fold CV)

**الملفات:**
- `src/models.py`: الدالة `get_classifiers()` (سطر 29) فيها الموديلات، و `make_pipeline()` بتحط الـ preprocessing والموديل بـ object واحد.
- `experiments/compare_models.py`: التشغيل `python -m experiments.compare_models` (حوالي دقيقة). النتائج بـ `reports/tables/model_comparison_cv.csv`، والرسمة `reports/figures/model_comparison_cv.png`.
- `src/evaluation.py` → `cross_val_with_oof()`: loop على الـ 5 folds. بكل fold بنعمل fit على 4، وبنحسب الـ scores على الـ fold الخامس (validation) **وعلى** الـ 4 تبع التدريب، عشان نشوف الـ overfitting.

**الموديلات** (hyperparameters افتراضية عن قصد، والـ tuning بيصير بـ E3):
| الموديل | الإعداد | سطر |
|---|---|---|
| KNN | **KNNScratch تبعنا**، K=5، majority vote | 34 |
| Naive Bayes | `GaussianNB()` | 35 |
| Decision Tree | default، يعني **بدون حد للعمق** | 36 |
| Random Forest | 300 شجرة | 37 |
| Logistic Regression | `max_iter=1000` | 39 |
| SVM | RBF kernel + Platt scaling (`CalibratedClassifierCV`) | 43 |

**النتائج** (training set، n = 5,634، threshold = 0.5):
| الموديل | ROC-AUC (val) | ROC-AUC (train) | Recall | Precision | Accuracy | Cost/زبون |
|---|---|---|---|---|---|---|
| Logistic Regression | **0.846** | 0.850 | 0.55 | 0.66 | 0.806 | 0.670 |
| Random Forest | 0.824 | 1.000 | 0.50 | 0.63 | 0.791 | 0.742 |
| Naive Bayes | 0.820 | 0.822 | **0.84** | 0.46 | 0.695 | **0.470** |
| SVM (RBF) | 0.800 | 0.865 | 0.46 | 0.69 | 0.802 | 0.774 |
| KNN (K=5) | 0.783 | 0.899 | 0.54 | 0.57 | 0.768 | 0.723 |
| Decision Tree | 0.664 | **1.000** | 0.52 | 0.50 | 0.733 | 0.779 |
| Baseline: نعطي الكل | 0.500 | — | 1.00 | 0.27 | 0.265 | 0.735 |

**كيف تقرأ الجدول (هاد اللي بتحكيه بالمناقشة):**
1. **ROC-AUC** بيقيس قديش الموديل **بيرتّب** الزباين صح (الـ churner قبل اللي رح يضل)، ومش متعلّق بالـ threshold. **Logistic Regression الأحسن (0.846)**، والـ train تبعه تقريباً نفس الـ val (0.850)، يعني ما في overfitting. معناها إنه العلاقة بالداتا أغلبها خطية (Contract، tenure، ...).
2. **Decision Tree بدون حد للعمق = overfitting واضح:** train AUC = 1.000 (حفظ الداتا)، و val = 0.664 (الأسوأ). الحل نحدد `max_depth`، ورح نشوفه بـ E3.
3. **Random Forest:** الـ train برضو 1.000، بس الـ val 0.824، أحسن بكثير من شجرة وحدة. السبب إنه بيعمل average لـ 300 شجرة، كل وحدة على sample مختلف، فالأخطاء بتلغي بعضها (variance بتقل).
4. **KNN K=5:** فيه فجوة (0.899 train مقابل 0.783 val). K صغير يعني الموديل حسّاس للضجيج، فـ K أكبر غالباً أحسن (E3).
5. **Naive Bayes أقل تكلفة (0.470)، بس مش لأنه أحسن موديل!** الـ ranking تبعه (0.820) أقل من LR. السبب إنه بيفترض الـ features **مستقلة**، وعنا features مكررة (`TotalCharges` و `tenure`، وأعمدة "No internet service" الستة)، فبيعدّ نفس الدليل أكثر من مرة، والـ scores تبعه بتطلع **مبالغ فيها** (قريبة من 0 أو 1). بـ threshold 0.5 هاد بيخليه يحكي "churn" لكثير زباين (recall 0.84)، وهاد بالصدفة مناسب لـ FN = 5.
   الحساب: (5 × 233 FN + 1 × 1,483 FP) / 5,634 = 2,648 / 5,634 = **0.470**
6. **بـ threshold = 0.5، RF و SVM و DT أسوأ من "نعطي الكل" (0.735)!** مع إنه الـ accuracy تبعهم ~0.80. السبب إنه 0.5 مش الـ threshold الصح لما FN أغلى بـ 5 مرات (التوقع النظري حوالي 0.167). عشان هيك **E4 (اختيار الـ threshold) هو أهم خطوة**، ومش رح نختار الموديل النهائي قبلها.
7. **مرة تانية: الـ accuracy بتضلّل.** SVM إله accuracy 0.802 بس أغلى من الـ baseline.

**ليش `CalibratedClassifierCV` مع SVM؟** SVM بيعطي **مسافة عن الـ margin**، مش احتمال. `CalibratedClassifierCV(method="sigmoid")` بيتعلّم sigmoid (Platt scaling) بيحوّل المسافة لـ score بين 0 و 1. الـ ROC-AUC ما بيتغيّر لأنه الـ sigmoid ما بيغيّر الترتيب. (`SVC(probability=True)` بيعمل نفس الإشي بس صار deprecated بـ sklearn 1.9.)

### إذا الدكتور غيّر... (Phase 4)
- **"حط `max_depth=5` للـ Decision Tree"** → سطر 36: `DecisionTreeClassifier(max_depth=5, random_state=...)`. التوقع: الـ train AUC بينزل من 1.0، والـ val بيطلع كثير (من 0.66 لحوالي 0.8)، لأنه الـ overfitting بيقل.
- **"غيّر K لـ 25"** → سطر 31: `KNNScratch(k=25, ...)`. التوقع: الـ train AUC بينزل، والـ val بيطلع شوي (smoothing أكثر). بـ E3 رح نشوف المنحنى كامل.
- **"شيل الـ scaling"** → `make_pipeline(clf, scale=False)` بـ `experiments/compare_models.py`. التوقع: KNN و SVM بيخربوا (`TotalCharges` بيسيطر على المسافة)، LR بيتأثر شوي (convergence)، والـ trees/RF/NB تقريباً ما بيتغيّروا. هاد E1.
- **"شيل Contract"** → `DROP_FEATURES = ["Contract"]` بـ config. التوقع: الـ AUC بينزل شوي لكل الموديلات، بس مش كثير، لأنه `tenure` و `PaymentMethod` بيعوّضوا جزء.

---

## Phase 5 — E1: Raw مقابل Scaled

**التشغيل:** `python -m experiments.e1_scaling` (حوالي دقيقتين، أغلبها SVM). النتائج بـ `reports/tables/e1_scaling.csv` و `e1_distance_share.csv`، والرسمة `reports/figures/e1_scaling.png`.
**الفرق الوحيد بين الحالتين:** `make_pipeline(clf, scale=False)` مقابل `scale=True`. بس الأعمدة الرقمية الثلاثة بتتغيّر، والـ one-hot بضل 0/1 بالحالتين.

**Part 1: مين بيقرّر المسافة؟** (نسبة كل feature من مربع المسافة بين زبونين عشوائيين = 2 × variance العمود)
| | tenure | MonthlyCharges | TotalCharges | الـ 42 عمود الباقيين |
|---|---|---|---|---|
| **raw** (std) | 24.6 | 30.1 | **2,277.6** | ≤ 0.5 |
| **raw** (% من المسافة) | 0.01% | 0.02% | **99.97%** | 0.0002% |
| **scaled** (% من المسافة) | 8.6% | 8.6% | 8.6% | 74.1% |

→ بدون scaling، الـ KNN **عملياً بيقيس بس الفرق بالـ `TotalCharges`**، وبيتجاهل الـ Contract والـ InternetService وكل إشي تاني. ليش؟ لأنه فرق 1,000 دولار بالـ TotalCharges بيعطي 1,000² = مليون بمربع المسافة، بينما فرق الـ Contract (one-hot) بيعطي أقصى إشي 1² + 1² = 2.

**Part 2: الأداء (ROC-AUC، 5-fold CV)**
| الموديل | raw | scaled | الفرق |
|---|---|---|---|
| KNN (K=5) | 0.743 | 0.783 | **+0.040** |
| KNN (K=25) | 0.781 | 0.831 | **+0.050** |
| SVM (RBF) | 0.791 | 0.800 | +0.009 |
| Logistic Regression (control) | 0.846 | 0.846 | 0 (بس الوقت 12.3 ثانية ← 1.0 ثانية) |
| Random Forest (control) | 0.824 | 0.824 | 0 |

**التفسير (للمناقشة):**
1. **KNN أكثر واحد استفاد:** هو حرفياً بيحسب Euclidean distance، فالـ feature اللي الـ range تبعه أكبر بيسيطر.
2. **SVM استفاد أقل.** الـ RBF kernel `exp(−γ‖a−b‖²)` بيعتمد على المسافة برضو، فالمشكلة موجودة، بس الـ `gamma="scale"` تبع sklearn بيتكيّف مع الـ variance الكلية للداتا. هاد تفسير محتمل للفرق الأصغر، بس ما عملنا تجربة لنثبته. والـ PR-AUC نزل من 0.640 لـ 0.596، يعني الضرر موجود.
3. **Logistic Regression:** نفس الـ AUC، لأنه الـ coefficient بيتكيّف مع الـ scale (لو ضربنا الـ feature بـ 1000، الـ coefficient بينقسم على 1000). بس الـ optimizer (lbfgs) احتاج **12 مرة وقت أكثر** عشان يتقارب، فالـ scaling بيساعد بالـ convergence.
4. **Random Forest نفس النتيجة بالزبط:** الشجرة بتسأل "هل tenure < 12؟"، وتغيير الـ scale بيغيّر الرقم 12 بس مش الترتيب ولا التقسيم. فالـ trees **scale-invariant**.
5. ملاحظة جانبية: KNN بـ K=25 أحسن بكثير من K=5 (0.831 مقابل 0.783)، وهاد تمهيد لـ E3.

### إذا الدكتور غيّر... (E1)
- **"استعمل MinMaxScaler بدل StandardScaler"** → `src/preprocessing.py` سطر 32: `("scale", MinMaxScaler())` (وضيفه بالـ import). التوقع: KNN بضل أحسن بكثير من raw، والنتيجة قريبة من StandardScaler (الاتنين بيحطّوا الأرقام بنفس الحجم تقريباً). MinMax بيخلي الأرقام 0–1 زي الـ one-hot بالزبط.
- **"شيل TotalCharges وشغّل KNN raw"** → `DROP_FEATURES = ["TotalCharges"]`. التوقع: الـ raw KNN بيتحسّن، لأنه السيطرة بتنتقل لـ MonthlyCharges و tenure (std ~25–30)، وهدول أقل تطرّفاً، بس لسا بيغطّوا على الـ one-hot. فالـ scaling بضل أحسن.
- **"ليش ما عملنا scaling للـ one-hot؟"** → هي أصلاً 0/1. لو عملنالها scaling كان الـ category النادرة (مثلاً variance صغير) رح تاخد وزن أكبر بالمسافة.

---

## Phase 5 — E2: كل الـ features مقابل Subset مقابل PCA

**التشغيل:** `python -m experiments.e2_feature_selection` (حوالي 1.5 دقيقة). النتائج بـ `reports/tables/e2_feature_selection.csv` و `e2_selected_features.csv`، والرسمة `reports/figures/e2_feature_selection.png`.

**الطرق:**
- **Mutual Information** (`SelectKBest(mutual_info_classif, k)`): لكل عمود بيقيس قديش معرفته بتقلّل الشك بالـ Churn، وبنخلّي أعلى k.
- **PCA**: بيعمل أعمدة جديدة (components) هي تركيبات خطية من الـ 45 عمود، مرتّبة حسب الـ variance. **ما بيشوف الـ label** (unsupervised).
- **drop TotalCharges**: لأنه مكرر (≈ tenure × MonthlyCharges).

**أهم نقطة (leakage):** الـ selection والـ PCA **خطوات جوا الـ Pipeline**:
```python
Pipeline([("pre", make_preprocessor()), ("select", SelectKBest(mi_score, k=10)), ("clf", ...)])
```
فبكل fold، الـ MI بينحسب من الـ 4 training folds بس. لو اخترنا الأعمدة من كل الـ train **قبل** الـ CV، كان الـ validation fold ساعد بالاختيار، والنتيجة بتطلع **متفائلة زيادة**.

**النتائج (ROC-AUC، 5-fold CV):**
| الطريقة | LR | KNN (K=25) |
|---|---|---|
| **كل الـ 45 عمود** | **0.846** | 0.831 |
| drop TotalCharges (44) | 0.845 | 0.829 |
| MI k=5 | 0.821 | 0.806 |
| MI k=10 | 0.840 | 0.834 |
| MI k=20 | 0.843 | **0.835** |
| PCA 2 | 0.820 | 0.826 |
| PCA 10 | 0.841 | 0.827 |
| PCA 30 | 0.846 | 0.831 |
(الـ std بين الـ folds حوالي **0.01–0.015**)

**التفسير (للمناقشة):**
1. **LR: ما في ولا subset أحسن من كل الأعمدة.** كل ما نقلّل بينزل شوي، بس 10 أعمدة بس بيعطوا 0.840 (99% من الأداء). يعني أغلب المعلومة موجودة بعدد قليل من الأعمدة.
2. **KNN: MI k=20 أعلى بـ 0.004.** بس هاد **أصغر بكثير من الـ std (حوالي 0.014)**، فما بنقدر نحكي إنه في تحسّن حقيقي. الفكرة النظرية صحيحة (الأعمدة الضعيفة زي gender بتضيف ضجيج للمسافة)، بس عنا التأثير صغير.
3. **PCA بـ 2 components بس بيعطي 0.82 لـ LR و 0.826 لـ KNN!** يعني أول اتجاهين (غالباً "مدة العلاقة/العقد" و"نوع الخدمة والسعر") فيهم أغلب الإشارة.
4. **شيل TotalCharges:** تقريباً ما في فرق (−0.001)، وهاد بيأكد إنه معلومة مكررة.
5. **ثبات الـ MI (k=10، أي أعمدة انختارت بكل fold):**
   - **5/5 folds:** tenure، MonthlyCharges، Fiber optic، OnlineSecurity_No، TechSupport_No، Contract_Month-to-month، Contract_Two year
   - 4/5: Electronic check
   - الباقي متغيّر: أعمدة "No internet service" (OnlineBackup، DeviceProtection، ...) بتتبادل بين الـ folds. السبب إنها **نفس العمود بالزبط** (كلها = InternetService_No)، فالـ MI بيختار أي وحدة فيهم.
   - وهاد متطابق مع الـ EDA: Contract و tenure و OnlineSecurity و TechSupport أقوى features.

**القرار:** بنضل على **كل الـ features**. ما في subset أحسن بشكل واضح، وهيك أبسط. وكمان بنتجنّب خطر إنه الـ selection يتغيّر بين الـ folds.

### إذا الدكتور غيّر... (E2)
- **"خلّي k = 3"** → `K_SELECT` بـ `experiments/e2_feature_selection.py`. التوقع: الأداء بينزل أكثر (أقل من 0.82)، لأنه بنخسر معلومات مهمة.
- **"ليش PCA مش أحسن؟"** → PCA ما بيشوف الـ label، فبيحتفظ بالاتجاهات اللي فيها variance كبير، ومش بالضرورة اللي بتفرّق بين churn ولا لأ. والـ LR أصلاً بيعطي وزن صغير للأعمدة اللي ما بتفيد.
- **"اختار الـ features قبل الـ CV"** → الأرقام ممكن تطلع أعلى شوي، بس هاي **leakage**. لازم يكون الاختيار جوا الـ Pipeline.

---

## Phase 5 — E3: Hyperparameter tuning + Underfitting/Overfitting

**التشغيل:** `python -m experiments.e3_tuning` (حوالي 3 دقائق، أغلبها SVM).
النتائج: `reports/tables/e3_validation_curves.csv` و `e3_grid_search.csv` و **`e3_best_params.json`** (هاد الملف بيقرأه E4 وما بعده). الرسمة: `reports/figures/e3_validation_curves.png`.

### Part 1: Validation curves (train مقابل validation)
**KNN** (سطر 34: `K_VALUES`):
| K | train AUC | val AUC | الفجوة | الحالة |
|---|---|---|---|---|
| 1 | 0.998 | 0.647 | 0.350 | **overfitting شديد** |
| 5 | 0.899 | 0.783 | 0.115 | overfitting |
| 21 | 0.861 | 0.830 | 0.031 | |
| **101** | 0.845 | **0.838** | 0.007 | **الأحسن** |
| 301 | 0.835 | 0.834 | 0.002 | بداية underfitting (خفيف) |

- **K=1:** كل نقطة تدريب أقرب جار إلها هي **حالها** (مسافة 0)، فالـ train AUC ≈ 1.0 (حفظ). على الـ validation بيصير الموديل حسّاس لأي نقطة شاذة → 0.647.
- **K كبير:** الموديل بيعمل average لجيران كثار، فالحدود بين الكلاسات بتصير ناعمة (smooth). الفجوة بتصير صغيرة، بس لو كبّرنا كثير بيبطّل يشوف التفاصيل المحلية (عند K = 5,634 بيصير كل الزباين نفس الـ score).
- **ليش K=101 كبير هيك؟** الداتا فيها ضجيج كثير (زباين بنفس الخصائص، واحد ترك وواحد ضل)، فبدنا نعمل average على عدد كبير عشان نقدّر **نسبة** الـ churn بالمنطقة. والمنحنى **مسطّح** من 51 لـ 201 (0.836–0.838)، يعني الاختيار مش حسّاس.

**Decision Tree** (سطر 35: `DEPTHS`):
| max_depth | train AUC | val AUC | الحالة |
|---|---|---|---|
| 1 | 0.729 | 0.729 | **underfitting** (سؤال واحد بس، والاتنين ضعاف) |
| 3 | 0.825 | 0.817 | |
| **4** | 0.841 | **0.828** | **الأحسن** |
| 8 | 0.910 | 0.783 | overfitting |
| 15 | 0.998 | 0.683 | overfitting شديد |
| 25 | 1.000 | 0.664 | حفظ كامل |

- **شجرة قصيرة:** ما بتقدر تمثّل العلاقة → الـ train والـ val **الاتنين** ضعاف (underfitting، يعني **bias** عالي).
- **شجرة عميقة:** كل ورقة فيها زبون أو اتنين → الـ train = 1.0، والـ val بينزل (overfitting، يعني **variance** عالي).
- **الشكل الكلاسيكي:** الـ train دايماً بيطلع، والـ val بيطلع وبعدين بينزل. أحسن نقطة هي قمة الـ val.

### Part 2: GridSearchCV (كل الموديلات، 5-fold، ROC-AUC)
| الموديل | أحسن parameters | val AUC | قبل (default) | train AUC |
|---|---|---|---|---|
| **Random Forest** | `min_samples_leaf=20` | **0.849** | 0.824 | 0.880 |
| Logistic Regression | `alpha=0.001` (C=1000) | 0.846 | 0.846 | 0.850 |
| KNN | K=101، uniform | 0.838 | 0.783 | 0.845 |
| SVM (RBF) | C=0.03، gamma=0.003 | 0.838 | 0.800 | 0.840 |
| Decision Tree | depth=8، `min_samples_leaf=100` | 0.834 | 0.664 | 0.852 |
| Naive Bayes | `var_smoothing=10` | 0.832 | 0.820 | 0.833 |

**التفسير (للمناقشة):**
1. **كل الموديلات قربت من بعض (0.83–0.85) بعد الـ tuning.** يعني الداتا هي اللي بتحدّد السقف، مش نوع الموديل.
2. **أكبر تحسّن:** Decision Tree (+0.17) و KNN (+0.055)، وهدول كانوا عاملين overfitting بالـ defaults.
3. **Decision Tree:** `max_depth=8` مع `min_samples_leaf=100` (كل ورقة لازم يكون فيها 100 زبون على الأقل) أحسن من depth=4 لحاله. الـ `min_samples_leaf` نوع تاني من الـ regularization: بيسمح للشجرة تكون أعمق بالمناطق اللي فيها داتا كثيرة.
4. **Random Forest:** `min_samples_leaf=20` بيمنع كل شجرة من الحفظ الكامل (الـ train نزل من 1.0 لـ 0.88)، والـ val طلع من 0.824 لـ 0.849.
5. **LR و SVM:** أحسن قيمة طلعت على حافة الـ grid، بس المنحنى **مسطّح** (الفرق < 0.0005)، فما كمّلنا توسيع.
   - LR مع `alpha=0.001` يعني regularization ضعيف جداً، فهو تقريباً نفس الـ default.
   - SVM مع C و gamma صغار يعني حدود ناعمة جداً، قريبة من الخطي، وهاد متطابق مع إنه LR (خطي) أحسن موديل.
6. **Naive Bayes:** `var_smoothing` كبير بيضيف variance كبيرة لكل feature، فكل الـ features بيصير إلهم تقريباً نفس الـ variance، والـ NB بيصير زي موديل خطي بسيط. فحصنا المنحنى: من 10 لـ 100,000 بيوصل لـ plateau (0.8322 → 0.8328).
7. ⚠️ **الـ best CV score متفائل شوي:** نفس الـ folds اختارت الـ parameters وقاست الأداء. التقدير الحقيقي بيجي من الـ test set بـ Phase 6.

**`alpha` مقابل `C`:** بـ sklearn 1.10 صار `C` deprecated بـ LogisticRegression. `alpha = 1/C` هي قوة الـ L2 penalty: alpha كبير يعني الـ coefficients بتصغر أكثر (regularization أقوى).

### إذا الدكتور غيّر... (E3)
- **"شو بيصير لو K=1؟"** → train AUC = 0.998، و val = 0.647. هاد overfitting، والسبب إنه كل نقطة تدريب أقرب جار إلها هي حالها.
- **"غيّر max_depth لـ 2 / 15"** → depth=2: train 0.79 و val 0.79 (underfitting). depth=15: train 0.998 و val 0.683 (overfitting). الأرقام بـ `e3_validation_curves.csv`.
  للتجربة السريعة: `python -c "from sklearn.tree import DecisionTreeClassifier as T; from src import data; from src.models import make_pipeline; from src.evaluation import cross_val_with_oof; X,_,y,_=data.load_train_test(); print(cross_val_with_oof(make_pipeline(T(max_depth=15, random_state=42)),X,y)[1].mean())"`
- **"ضيف قيمة للـ grid"** → `GRIDS` سطر 95. لو أحسن قيمة طلعت عالحافة، لازم توسّع الـ grid، بس وقّف لما المنحنى يصير مسطّح.

---

## Phase 5 — E4: Metrics + اختيار الـ Threshold حسب التكلفة

**التشغيل:** `python -m experiments.e4_threshold` (حوالي 30 ثانية).
- الجداول: `e4_thresholds.csv` و `e4_sensitivity.csv` و `e4_candidates.json` و `e4_oof_scores.csv`
- الرسومات: `e4_curves.png` و `e4_confusion.png` و `e4_sensitivity.png` و `e4_calibration.png`

**الفكرة الأساسية:** الموديل بيعطي **score**، والـ **threshold** هو اللي بيحوّله لقرار: إذا `score ≥ t` بنعطي عرض. الـ 0.5 مش مقدّس، لازم نختار الـ t اللي بيقلّل التكلفة.

**كيف اخترنا الـ threshold (بدون leakage):**
1. **OOF scores:** كل زبون بالـ train أخد score من موديل **ما شافه** (5-fold)، فهاي بتعتبر validation data.
2. جرّبنا كل threshold من 0.01 لـ 0.99 (`THRESHOLDS` بـ `src/evaluation.py`)، ولكل واحد حسبنا `cost = (5×FN + 1×FP) / n`.
3. اخترنا أقل تكلفة (`best_threshold()`).
4. **الـ test set ما انلمس.**

**النتائج (FN = 5، FP = 1، n = 5,634):**
| الموديل | ROC-AUC | PR-AUC | Cost @0.5 | **t المختار** | **Cost @t** | std بين الـ folds | Recall @t | Precision @t | عروض |
|---|---|---|---|---|---|---|---|---|---|
| Random Forest | 0.848 | 0.660 | 0.760 | **0.18** | **0.424** | 0.022 | 0.90 | 0.45 | 53% |
| Logistic Regression | 0.846 | 0.658 | 0.667 | **0.14** | **0.426** | **0.012** | 0.92 | 0.43 | 57% |
| SVM (RBF) | 0.837 | 0.650 | 0.649 | 0.16 | 0.438 | 0.028 | 0.88 | 0.46 | 51% |
| KNN (K=101) | 0.838 | 0.636 | 0.659 | 0.22 | 0.439 | 0.023 | 0.90 | 0.44 | 54% |
| Decision Tree | 0.834 | 0.632 | 0.730 | 0.19 | 0.446 | 0.020 | 0.85 | 0.48 | 47% |
| Naive Bayes | 0.832 | 0.637 | **1.327** | 0.28 | 0.476 | 0.029 | 0.86 | 0.44 | 52% |
| _Baseline: نعطي الكل_ | | | | | _0.735_ | | 1.00 | 0.27 | 100% |

**الحساب بالإيد (لو الدكتور سأل):**
- RF @0.18: FN = 148، FP = 1,651 → (5 × 148 + 1,651) / 5,634 = 2,391 / 5,634 = **0.424**
- LR @0.14: FN = 118، FP = 1,810 → (5 × 118 + 1,810) / 5,634 = 2,400 / 5,634 = **0.426**

**التفسير (للمناقشة):**
1. **تغيير الـ threshold أهم من تغيير الموديل.** RF: بـ 0.5 التكلفة 0.760 (أسوأ من "نعطي الكل")، وبـ 0.18 صارت 0.424، يعني **انخفاض 44%**. الـ FN نزلوا من 788 لـ 148.
2. **مقارنة بالـ baseline:** أحسن موديل (0.424) أرخص بـ **42%** من "نعطي الكل" (0.735)، وبيعطي عروض لـ 53% بس من الزباين وبيمسك 90% من الـ churners.
3. **الـ precision نزلت (0.67 ← 0.45) والـ recall طلع (0.47 ← 0.90).** هاد مقصود: الـ FP رخيص (عرض)، والـ FN غالي (زبون ضايع). فمنقبل نعطي عروض "زيادة" عشان ما يفوتنا churner.
4. **NB بـ 0.5 عنده recall = 0** (ما بيتنبأ بولا churner)! السبب إنه بعد الـ `var_smoothing=10` صارت كل الـ scores بين 0.21 و 0.36، فولا واحد بيوصل 0.5. بس الـ ranking تبعه منيح (AUC 0.832)، فلما اخترنا t = 0.28 صار منطقي. هاد مثال قوي إنه **ROC-AUC والـ threshold شغلتين منفصلتين**.
5. **ليش ما اخترنا RF تلقائياً؟** الفرق بينه وبين LR هو **0.0016** بس، والـ std بين الـ folds حوالي **0.012–0.022**، يعني 10 مرات أكبر من الفرق. فالفرق **ضجيج**. 5 موديلات من 6 ضمن std واحد من الأحسن. يعني بعد الـ tuning والـ threshold، **كلهم تقريباً متساويين بالتكلفة**، والاختيار لازم يعتمد على معايير تانية (الـ calibration، الثبات، البساطة، والـ robustness بـ E5).

**الـ Calibration (`e4_calibration.png`):** هل score = 0.3 معناه فعلاً 30% من هالزباين بيتركوا؟
- **LR: تقريباً على الخط القطري بالزبط.** هاد منطقي، لأنه LR بيتدرّب على log-loss اللي بيكافئ الاحتمالات الصحيحة.
- RF و SVM و DT قراب. KNN **بيبالغ** (الـ score أعلى من الواقع).
- **NB سيّء جداً:** الـ scores محصورة بين 0.21 و 0.36، بس الواقع بين 0% و 73%.
→ هاد مهم للـ app: الـ brief بيقول ما نعرض scores مش calibrated كأنها احتمالات.

**Sensitivity على تكلفة الـ FN (`e4_sensitivity.csv`):**
| C_FN | Theory 1/(1+C_FN) | الـ thresholds المختارة (6 موديلات) | Recall | تكلفة أحسن موديل | "نعطي الكل" |
|---|---|---|---|---|---|
| 3 | 0.250 | 0.20 – 0.31 | 0.78 – 0.85 | 0.349 (RF) | 0.735 |
| 5 | 0.167 | 0.14 – 0.28 | 0.85 – 0.92 | 0.424 (RF) | 0.735 |
| 10 | 0.091 | 0.07 – 0.25 | 0.94 – 0.97 | 0.518 (RF) | 0.735 |

- **التوقع النظري تحقّق:** كل ما الـ FN يغلى، الـ threshold بينزل والـ recall بيطلع، لكل الموديلات.
- الموديلات الـ calibrated (LR، RF، SVM، DT) **قريبة من النظري**. NB بعيد (0.25 بدل 0.091 عند FN=10) لأنه مش calibrated، وهاد بيأكد الـ reliability curve.
- حتى لو التكلفة الحقيقية 10 بدل 5، الموديل بضل أرخص من "نعطي الكل" (0.518 مقابل 0.735)، بس الفرق بيصغر.
- **منحنى التكلفة مسطّح** بين حوالي 0.10 و 0.25، يعني لو اخترنا threshold غلط شوي، التكلفة ما بتتغيّر كثير. هاد بيخلّي القرار robust.

**قرار مؤجّل:** الموديل النهائي. RF و LR متعادلين بالتكلفة، و LR أفضل بالـ calibration والثبات (std 0.012 مقابل 0.022) والبساطة. E5 رح يقارن الـ robustness تبعهم، وبعدين بنقرر.

### إذا الدكتور غيّر... (E4)
- **"خلّي COST_FN = 10"** → `src/config.py` سطر `COST_FN = 10`، وبعدين `python -m experiments.e4_threshold`. التوقع: الـ thresholds بتنزل لحوالي 0.07–0.13، والـ recall بيطلع لحوالي 0.95، والعروض بتصير حوالي 65–69% من الزباين، والتكلفة بتطلع لحوالي 0.52. الأرقام موجودة بـ `e4_sensitivity.csv`.
- **"خلّي الـ threshold = 0.5"** → التكلفة بتطلع: RF 0.760، LR 0.667. يعني أسوأ من أو قريب من "نعطي الكل".
- **"خلّي الـ threshold = 0.3 للـ LR"** → أعلى من الأمثل (0.14)، فرح يصير FN أكثر و FP أقل، والتكلفة بتطلع شوي (شوف منحنى الـ LR بـ `e4_curves.png`، اللوحة التالتة).
- **"ليش ما اخترنا الـ threshold على الـ test؟"** → لأنه هيك بيصير الـ test جزء من التدريب، والنتيجة النهائية بتطلع متفائلة. الـ test لازم يضل "مفاجأة".

---

## Phase 5 — E5: Robustness (missing، noise، shift)

**التشغيل:** `python -m experiments.e5_robustness` (حوالي 20 ثانية). النتائج بـ `e5_robustness.csv` و `e5_subgroups.csv`، والرسمة `e5_robustness.png`.
دوال التخريب موجودة بـ `src/perturb.py`.

**التصميم (ليش ما استعملنا الـ test؟):** الـ test لازم يضل ما ينلمس لـ Phase 6. فبكل fold من الـ 5: بندرّب على الـ 4 folds **النظيفة**، وبنقيّم على الـ validation fold نظيف، وعلى **نسخ مخرّبة** منه. والـ threshold **ثابت** من E4، لأنه بالواقع ما حدا رح يعيد اختياره لما الداتا تتغيّر بدون ما ينتبه.

**الاختبارات:**
| النوع | شو عملنا |
|---|---|
| Missing | 10/30/50% من **كل** الخانات صارت NaN، وكمان tenure كله فاضي |
| Noise | `+ N(0, (σ × std)²)` على الأعمدة الرقمية الثلاثة، σ = 0.1 … 1.0 |
| Price shift | `MonthlyCharges × 1.1 / 1.2 / 1.3` (والـ TotalCharges ما تغيّر) |
| Contract shift | resampling بحيث الـ month-to-month يصيروا 20% / 55% / 80% |

**النتائج (التكلفة لكل زبون):**
| السيناريو | LR (alpha=0.001) | RF | KNN | نعطي الكل |
|---|---|---|---|---|
| نظيف | 0.426 | 0.424 | 0.439 | 0.735 |
| 30% missing | **0.623** | 0.489 | 0.470 | 0.735 |
| 50% missing | **0.707** | 0.607 | 0.502 | 0.735 |
| tenure فاضي | **0.552** | 0.439 | 0.469 | 0.735 |
| noise σ=1.0 | **0.718** | 0.452 | 0.466 | 0.735 |
| Monthly × 1.3 | **0.733** | 0.426 | 0.454 | 0.735 |
| M-t-M 80% | 0.506 | 0.498 | 0.525 | 0.652 |

**التفسير:**
1. **LR (اللي اختاره E3) هش جداً.** مع Monthly × 1.3 صار تقريباً زي "نعطي الكل"، والـ recall نزل من 0.92 لـ 0.52 (شوف E5b للسبب).
2. **RF ثابت تقريباً مع الـ price shift والـ noise.** الشجرة بتسأل "MonthlyCharges > 70؟"، فلو الرقم طلع 30% ما بيتغيّر القرار إلا للزباين القريبين من الحد. وكمان القيم برّا الـ range تبع التدريب بتروح لآخر ورقة، فما بتعمل قفزات.
3. **KNN أحسن واحد مع الـ missing الكثير** (50%: 0.502). الـ one-hot الفاضي بيصير 0، والـ median بيعبّي الأرقام، والجيران الـ 101 بيعملوا average كبير فبيمتصّوا التخريب.
4. **Contract shift:** كل الموديلات تأثرت بنفس الشكل. الـ AUC نزل من 0.85 لـ 0.80 مع 80% month-to-month، والسبب إنه الزباين الـ M-t-M أصعب للتمييز بيناتهم (شوف الـ subgroups). التكلفة طلعت لأنه في churners أكثر، بس الموديل بضل أرخص من "نعطي الكل".
5. **اكتشاف bug حقيقي:** أول run عمل crash، لأنه `SeniorCitizen` كان `passthrough` بدون imputer، فالـ NaN وصل للموديل. صلّحناه بـ `SimpleImputer(most_frequent)`. ما بيغيّر ولا نتيجة سابقة (ما في NaN بهالعمود بالداتا)، بس كان رح يعمل crash بالـ app.

**Failure cases (subgroups، OOF نظيف، `e5_subgroups.csv`):**
| المجموعة | n | churn rate | AUC (LR alpha=0.001، E4) | Recall | عروض | ملاحظة |
|---|---|---|---|---|---|---|
| الكل | 5,634 | 27% | 0.846 | 0.92 | 57% | |
| زباين جداد (tenure ≤ 6) | 1,170 | **52%** | **0.770** | 1.00 | **95%** | الموديل بيعطي عرض لتقريباً **الكل** |
| month-to-month | 3,102 | 43% | **0.756** | 0.98 | 91% | صعب يميّز جوا المجموعة |
| two-year | 1,359 | 3% | 0.722 | **0.03** | 1% | بيفوّت كل الـ churners القلال |
| بدون internet | 1,214 | 7% | 0.825 | 0.76 | 23% | |

→ **القيد الأساسي:** الموديل منيح بالتمييز **بين** المجموعات (M-t-M مقابل two-year)، بس **جوا** المجموعات الخطرة (جداد، M-t-M) بيعطي عرض لتقريباً الكل. يعني الإضافة الحقيقية تبعه إنه بيحدد **مين ما بيحتاج عرض** (two-year، tenure طويل).
→ churners الـ two-year (3% بس) تقريباً كلهم بيفوتوا. بس هيك أرخص (0.153) من "نعطي الكل" بهالمجموعة (0.971).
→ ⚠️ هالجدول محسوب على الـ LR بـ alpha=0.001 (الـ scores تبع E4)، مش على الموديل النهائي. تحليل الأخطاء للموديل النهائي بيصير بـ Phase 6 على الـ test.

---

## Phase 5 — E5b: ليش الـ LR هش؟ والحل

**التشغيل:** `python -m experiments.e5b_lr_regularization`. النتائج بـ `e5b_lr_regularization.csv` و `e5b_lr_coefficients.csv`.

**السبب: multicollinearity بين `MonthlyCharges` وأعمدة الخدمات**
| Coefficient | alpha=0.001 | alpha=1 | alpha=10 |
|---|---|---|---|
| MonthlyCharges | **−2.59** | −0.61 | +0.14 |
| Fiber optic | **+1.59** | +0.65 | +0.39 |
| StreamingTV_Yes | +0.65 | +0.21 | +0.13 |

الفاتورة الشهرية ≈ مجموع أسعار الخدمات (Fiber، Streaming، ...). فالـ LR بـ regularization ضعيف تعلّم **وزنين كبار عكس بعض بيلغوا بعض**: "Fiber بيزيد الـ churn" و"الفاتورة العالية بتقلّله".
لما ضربنا MonthlyCharges بـ 1.3 **بدون** ما نغيّر الخدمات، الجزء السالب صار أكبر بكثير، فالـ score نزل والموديل بطّل يشوف الـ churners.

**الحل: regularization أقوى** (`alpha` أكبر = الـ coefficients بتصغر، وما بيقدر يعمل أوزان كبيرة بتلغي بعض):
| الموديل | نظيف | 30% missing | noise σ=1 | Monthly × 1.3 |
|---|---|---|---|---|
| LR alpha=0.001 (E3) | 0.426 | 0.623 | 0.718 | 0.733 |
| LR alpha=1 | 0.425 | 0.516 | 0.544 | 0.442 |
| **LR alpha=10** | **0.425** | **0.491** | **0.490** | **0.436** |
| LR بدون MonthlyCharges | 0.425 | 0.510 | 0.530 | 0.425 |
| RF (للمقارنة) | 0.424 | 0.489 | 0.452 | 0.426 |

**الدرس (مهم للمناقشة):** بـ E3 اخترنا alpha=0.001 لأنه ROC-AUC تبعه 0.8463 مقابل حوالي 0.845، يعني فرق ما إله معنى. **لما الـ CV scores متساوية، اختار الموديل الأبسط والأقوى regularization**، لأنه بيتحمّل التغييرات أحسن. الـ CV على داتا نظيفة ما بيكشف الهشاشة.

---

## القرار النهائي: Logistic Regression، alpha = 10، threshold = 0.15

**التشغيل:** `python -m experiments.select_final`، والنتيجة `reports/tables/final_model.json`.
**بالكود:** `src/models.py` → `FINAL_PARAMS = {"alpha": 10, ...}` و `make_final_pipeline()`.

**ليش (اخترناه مع بعض بعد E4 و E5):**
1. التكلفة نفس الأحسن: 0.4247 مقابل RF 0.4244، والفرق ضجيج.
2. Robust (E5b).
3. **Calibrated:** أكبر انحراف عن الخط القطري 0.029، و Brier 0.135. فبالـ app بنقدر نعرض الـ score كـ "احتمال تقديري" مع الـ reliability curve (`final_calibration.png`).
4. **بسيط وبيتفسّر:** كل عمود إله coefficient. ثابت بين الـ folds (std 0.012).

**الـ thresholds (على الـ OOF):** FN=3 → 0.27، FN=5 → **0.15**، FN=10 → 0.08. النظري 0.25 / 0.167 / 0.091، والقرب بيأكد إنه الموديل calibrated.

**أهم الـ coefficients (`final_coefficients.csv`)** (على الأعمدة بعد الـ scaling/one-hot؛ odds × = e^coef):
| العمود | coef | معناه |
|---|---|---|
| tenure | −0.98 | كل std (حوالي 25 شهر) زيادة بيضرب الـ odds بـ **0.38** |
| Contract_Month-to-month | +0.63 | odds × 1.88 |
| Contract_Two year | −0.58 | odds × 0.56 |
| Fiber optic | +0.39 | odds × 1.48 |
| Electronic check | +0.27 | odds × 1.31 |
| OnlineSecurity_No | +0.25 | odds × 1.29 |

**كيف بيحسب الـ score (لو الدكتور طلب trace):**
`z = −1.986 + Σ (coef_j × x_j)`، وبعدين `score = 1 / (1 + e^(−z))`. وإذا `score ≥ 0.15` بنعطي عرض.

### إذا الدكتور غيّر... (E5 / النهائي)
- **"خلّي alpha = 0.001"** → `FINAL_PARAMS` بـ `src/models.py`. التوقع: نفس التكلفة على الداتا النظيفة (حوالي 0.426)، بس بيصير هش مع الـ price shift (0.733). شغّل `python -m experiments.e5b_lr_regularization` لتشوف.
- **"شيل tenure"** → `DROP_FEATURES = ["tenure"]`. التوقع: الأداء بينزل شوي بس، لأنه `TotalCharges` و `Contract` بيحملوا جزء من معلومة "مدة العلاقة". (E5: لما tenure كان فاضي كله، الـ LR الضعيف صار 0.552.)
- **"زيد الـ noise"** → `SCENARIOS` بـ `experiments/e5_robustness.py`، ضيف sigma أكبر.

---

## Phase 6 — التقييم النهائي على الـ Test Set (مرة وحدة بس)

**التشغيل:** `python -m experiments.final_eval` (هاد **السكربت الوحيد** اللي بيلمس الـ test).
- الجداول: `final_test_metrics.csv` و `final_test_summary.json` و `final_test_error_profile.csv` و `final_test_errors.csv` و `final_test_subgroups.csv` و `final_test_predictions.csv`
- الرسومات: `final_test_curves.png` و `final_test_confusion.png`
- الموديل المحفوظ: `models/final_model.joblib`

**شو عمل السكربت:**
1. درّب LR (alpha=10) على **كل** الـ train (5,634).
2. حسب الـ score لكل زبون بالـ test (1,409) **مرة وحدة**.
3. طبّق الـ threshold **0.15** اللي اخترناه قبل على الـ CV، وما غيّرناه بعد ما شفنا النتيجة.

**النتائج:**
| | CV (train) | **Test** | 95% CI (bootstrap) |
|---|---|---|---|
| Cost / زبون | 0.4247 | **0.4244** | 0.381 – 0.466 |
| ROC-AUC | 0.845 | **0.841** | 0.820 – 0.863 |
| Recall | 0.912 | **0.912** | 0.884 – 0.939 |
| Precision | 0.440 | **0.441** | 0.406 – 0.475 |
| Brier | 0.135 | 0.138 | |

**Confusion matrix (test):** TN = 602، FP = 433، **FN = 33**، TP = 341.
الحساب: (5 × 33 + 433) / 1,409 = 598 / 1,409 = **0.424**

**مقارنة مع البدائل (على الـ test):**
| القاعدة | Cost | Recall | Accuracy |
|---|---|---|---|
| **الموديل، t = 0.15** | **0.424** | 0.91 | 0.669 |
| الموديل، t = 0.5 | 0.684 | 0.55 | **0.799** |
| نعطي الكل | 0.735 | 1.00 | 0.265 |
| ما نعطي حدا | 1.327 | 0 | 0.735 |

→ **أرخص بـ 42% من "نعطي الكل"**، وبيعطي عروض لـ 55% بس من الزباين، وبيمسك 91% من الـ churners.
→ مرة تانية: الـ t=0.5 إله accuracy أعلى (0.80 مقابل 0.67)، بس تكلفته **أعلى بـ 61%**.

**ليش الـ test قريب كثير من الـ CV؟** لأنه ما استعملنا الـ test بأي قرار (لا features، ولا hyperparameters، ولا threshold). فالـ CV كان تقدير صادق. هاد الدليل إنه الـ pipeline ما فيه leakage.

**Sensitivity على الـ test** (thresholds من الـ CV): FN=3 → t=0.27، cost 0.375. FN=10 → t=0.08، cost 0.505، recall 0.97. كل التكاليف أقل من "نعطي الكل" (0.735).

### تحليل الأخطاء (Error analysis)
**Profile كل مجموعة** (`final_test_error_profile.csv`):
| | n | tenure (median) | month-to-month | two-year | fiber | electronic check |
|---|---|---|---|---|---|---|
| **TP** (churner ومسكناه) | 341 | 7 | 94% | 0% | 70% | 58% |
| **FN** (churner وفاتنا) | 33 | **48** | **24%** | **27%** | 39% | 21% |
| **FP** (عرض على الفاضي) | 433 | 18 | **84%** | 1% | 57% | 46% |
| **TN** | 602 | 53 | 13% | 54% | 19% | 12% |

**1. الـ FN (33 churner فاتونا): "churners بيشبهوا الزباين المخلصين"**
- tenure طويل (median 48 شهر)، وعقود سنة أو سنتين، ودفع أوتوماتيكي.
- أمثلة: `3400-ESFUW` (score 0.007، tenure 55، two-year، DSL)، و `8580-QVLOC` (tenure 72، two-year).
- **ليش؟** كل الـ features تبعهم بتحكي "مخلص": tenure −0.90، Contract −0.78. الموديل ما عنده معلومة عن **سبب الترك** (شكاوى، مكالمات للدعم، عرض من منافس، انتقال سكن)، وهاي المعلومات **مش موجودة بالداتا**.
- → **Limitation:** هاد خطأ بالداتا مش بالموديل. ولا موديل بيقدر يمسكهم من هالـ features.

**2. الـ FP (433 عرض على الفاضي): "زباين مخلصين بيشبهوا الـ churners"**
- month-to-month، و fiber، و electronic check، و tenure قصير. **نفس profile الـ TP بالزبط تقريباً.**
- أمثلة: `2545-EBUPK` (score 0.81، tenure 2، M-t-M، fiber، e-check)، وما ترك.
- كل الـ 8 FP الأكثر "ثقة" إلهم **نفس الأسباب بالزبط**: tenure +1.0، Contract +0.44، Fiber +0.35.
- → الموديل **ما بيقدر يميّز جوا** مجموعة "الخطر العالي". بس بما إنه الـ FP رخيص (1)، هاد مقبول.

**3. Subgroups (`final_test_subgroups.csv`):**
| المجموعة | n | churn | AUC | عروض | Cost | نعطي الكل |
|---|---|---|---|---|---|---|
| الكل | 1,409 | 27% | 0.841 | 55% | 0.424 | 0.735 |
| جداد (≤ 6 شهور) | 311 | 56% | 0.750 | **93%** | 0.428 | **0.444** |
| month-to-month | 773 | 43% | 0.741 | 89% | 0.524 | 0.574 |
| two-year | 336 | 3% | 0.747 | 1% | **0.146** | 0.973 |
| tenure > 48 | 450 | 8% | 0.830 | 17% | 0.282 | 0.922 |
| بدون internet | 312 | 8% | 0.889 | 21% | 0.240 | 0.920 |

- **قيمة الموديل الحقيقية:** إنه بيحدد مين **ما بيحتاج** عرض (two-year، tenure طويل، بدون internet)، فبيوفّر كثير هناك (0.146 مقابل 0.973).
- **جوا الزباين الجداد** تقريباً بيعطي الكل عرض (93%)، والتكلفة (0.428) تقريباً نفس "نعطي الكل" (0.444). يعني بهالمجموعة الموديل **ما بيضيف شي تقريباً**.
- **two-year:** الـ recall = 0 (فاتونا الـ 9 churners كلهم). بس التكلفة أقل بكثير من البديل.

### مثال محلول: كيف الـ LR حسب الـ score لزبون (للمناقشة)
الزبون `2545-EBUPK` (test): tenure 2، month-to-month، fiber، electronic check، Monthly 84.05.
`src/explain.py`: `z = base + Σ contributions`. الـ **base** هو الزبون المتوسط، وكل contribution = `coef × (x − x̄)`.
| | log-odds |
|---|---|
| base (زبون متوسط) | −1.630 |
| tenure (2 بس) | **+1.215** |
| Contract (M-t-M) | +0.436 |
| InternetService (fiber) | +0.348 |
| PaymentMethod (e-check) | +0.242 |
| TotalCharges (قليل) | −0.217 |
| باقي الـ 14 feature | +1.085 |
| **z** | **1.479** |

`score = 1 / (1 + e^(−1.479)) = 0.814` ≥ 0.15، فبنعطيه **عرض**. (هو بالحقيقة ما ترك، فهاد FP.)
للتشغيل: شوف السطر اللي بيبلّش بـ `contributions(` بـ `experiments/final_eval.py`.

### إذا الدكتور غيّر... (Phase 6)
- **"غيّر الـ threshold وشغّل على الـ test"** → ممكن **للعرض بس**: عدّل `final_model.json` → `"threshold"`، وشغّل `python -m experiments.final_eval`. بس **لازم تحكي** إنه اختيار الـ threshold من الـ test هو leakage. الـ threshold الشرعي من الـ CV. التوقع: t=0.5 بيعطي cost 0.684 و recall 0.55 (موجود بـ `final_test_metrics.csv`).
- **"ليش accuracy تبعك 67% بس؟"** → لأنّا قصداً بنعطي عروض زيادة (FP رخيص). الـ accuracy بتعامل الـ FN والـ FP بنفس الوزن، وهاد مش صح هون.
- **"ليش الموديل فوّت `3400-ESFUW`؟"** → كل الـ features تبعه بتحكي مخلص (tenure 55، two-year). السبب الحقيقي لتركه مش بالداتا.

---

## Phase 7 — Streamlit App

**التشغيل (من فولدر المشروع):**
```powershell
.venv\Scripts\Activate.ps1
streamlit run app/app.py
```
بيفتح بالـ browser على `http://localhost:8501`. ولو بدك توقفه: `Ctrl + C` بالـ terminal.

**أجزاء الـ app (`app/app.py`):**
| الجزء | السطر | شو بيعمل |
|---|---|---|
| `load_model()` | 29 | بيحمّل `models/final_model.joblib`. **لو مش موجود** (مثلاً بعد clone من GitHub) بيدرّب نفس الموديل من الـ train، وبيطلع نفس النتيجة بالزبط (جرّبناها) |
| Sidebar | 66 | تختار تكلفة الـ FN (3 / 5 / 10)، والـ threshold بييجي من `final_model.json`، يعني من الـ CV |
| الإدخال | | الـ 19 feature. لو `Internet = No` الإضافات الستة بتصير "No internet service" لحالها، و `TotalCharges` بينحسب tenure × Monthly (أو بتدخّله بالإيد) |
| التنبؤ | 136–137 | `score = predict_proba`، وإذا `score ≥ threshold` بنعطي عرض |
| الأسباب | 138 | `contributions()` من `src/explain.py`: مساهمة كل feature مقارنة بالزبون المتوسط |
| تحذيرات | | قيم برّا الـ range، و TotalCharges غريب، وزبون جديد، و two-year |
| Expanders | | الـ reliability curve، والـ limitations |

**ليش بنعرض الـ score كـ "estimated probability"؟** الـ brief بيقول: ما نعرض scores مش calibrated كأنها احتمالات. الـ LR تبعنا **calibrated**: أكبر انحراف عن الخط القطري 0.029 على الـ CV، و Brier 0.135 (test 0.138). والـ app **بيعرض الـ reliability curve كدليل**، وبيكتب بوضوح إنه "تقدير لزباين مشابهين، مش أكيد".

**ليش الـ expected cost ممكن ما يطابق الـ threshold بالزبط؟** النظري: `offer إذا 5 × p > 1 × (1 − p)`، يعني p > 0.167. بس الـ threshold تبعنا (0.15) **انختار من الداتا**، فممكن يختلف شوي. الـ app بيعرض الحسبتين وبيوضّح هالشي.

**الفحوصات اللي عملناها (`streamlit.testing.v1.AppTest`، بدون browser):**
- الـ score بالـ app = `predict_proba` مباشرة لنفس الزبون (70% = 70%).
- Internet = No → أزرار الإضافات بتختفي.
- FN = 10 → الـ threshold بيصير 0.08.
- tenure = 90 → تحذير "outside the training range".
- بدون `final_model.joblib` → نفس النتيجة (48% للزبون الافتراضي).
- السيرفر الحقيقي بيقوم وبيرد (`/_stcore/health` → ok).

### إذا الدكتور غيّر... (Phase 7)
- **"غيّر الـ threshold بالـ app"** → بالـ sidebar اختار FN cost تاني. أو لتغيير يدوي: `threshold = THRESHOLDS[cost_fn]` بسطر 66، حطّ مثلاً `threshold = 0.3`. التوقع: زباين أقل بياخدوا عرض.
- **"جرّب زبون معيّن"** → مثلاً tenure 2، Month-to-month، Fiber، Electronic check، Monthly 84 → score حوالي 70%، و**عرض**. وإذا غيّرت لـ two-year و tenure 60 بدون internet → حوالي 3%، و**بدون عرض**.
- **"ليش tenure أكبر سبب؟"** → إله أكبر coefficient (−0.98 لكل std). زبون جديد بعيد عن المتوسط (29 شهر)، فـ `coef × (x − x̄)` كبير.
- **"شو بصير لو دخّلت tenure = 100؟"** → الموديل بيعطي score (الـ LR بيكمّل الخط)، بس الـ app بيحذّر إنه برّا الـ range تبع التدريب (0–72).

## Phase 8 — الـ Report (Word)

**شو عملنا:** الـ report بيتولّد بسكربت: `python report/build_report.py` → `report/report.docx`.
السكربت بيقرا **كل رقم** من `reports/tables/*.csv|json` وكل صورة من `reports/figures/`، يعني ولا رقم مكتوب بالإيد.
إذا رجّعت أي تجربة وتغيّرت الأرقام، بترجع بتشغّل السكربت وبيطلع report جديد بالأرقام الجديدة.

**بنية الـ report:** 1 المشكلة والـ cost، 2 الداتا (missing، outliers، imbalance، leakage)، 3 الـ methods (pipeline، KNN من الصفر + verification، threshold)،
4 مقارنة الموديلات، 5 التجارب E1–E5، 6 اختيار الموديل + "شو ما زبط"، 7 الـ test + error analysis، 8 الـ app (screenshots تبعونك)، 9 limitations، 10 reproducibility.

**أرقام لازم تحفظها للمناقشة:**
- Test: cost **0.424** (CI 0.381–0.466) مقابل offer everyone **0.735**، recall **91.2%**، precision **44.1%**، ROC-AUC **0.841**.
- CV: cost 0.4247، يعني الـ CV ما كان متفائل.
- Threshold **0.15** (FN=5)، و 0.27 لـ FN=3، و 0.08 لـ FN=10. النظرية: 1/(1+C_FN).
- Confusion على الـ test: TN 602، FP 433، FN 33، TP 341.

**إذا الدكتور سأل "ليش مش accuracy؟":** "never offer" دقته 73.5% بس الـ cost تبعه 1.327، وهاد أسوأ إشي. القرار بيتقيّم بالـ cost.

**إذا الدكتور غيّر إشي بالتجارب:** شغّل السكربت تبع التجربة، وبعدين `python report/build_report.py`، فبتتحدّث جداول الـ report لحالها.
