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
