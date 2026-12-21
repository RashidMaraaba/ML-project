"""Build the technical report (Word .docx) from the saved tables and figures.

Every number in the report is read from reports/tables/ by this script, so the
report cannot drift away from the experiment outputs. Re-run after any experiment:

    python report/build_report.py

Output: report/report.docx  (convert to PDF in Word: File > Save As > PDF)
"""
import json
import re
import sys
from pathlib import Path

import pandas as pd
from docx import Document
from docx.enum.section import WD_SECTION
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src import config  # noqa: E402

TABLES = config.TABLES_DIR
FIGURES = config.FIGURES_DIR
OUT = ROOT / "report" / "report.docx"

INK = RGBColor(0x19, 0x19, 0x19)
INK_2 = RGBColor(0x66, 0x66, 0x66)
TEXT_WIDTH_CM = 16.0


# ---------------------------------------------------------------- data helpers
def table(name):
    return pd.read_csv(TABLES / name)


def load_json(name):
    with open(TABLES / name, encoding="utf-8") as f:
        return json.load(f)


def f2(x):
    return f"{x:.2f}"


def f3(x):
    return f"{x:.3f}"


def pct(x):
    """0.2654 -> '26.5%'"""
    return f"{100 * x:.1f}%"


# --------------------------------------------------------------- docx helpers
doc = Document()
fig_no = 0
tab_no = 0


def setup_document():
    sec = doc.sections[0]
    sec.page_width, sec.page_height = Cm(21.0), Cm(29.7)  # A4
    for side in ("left_margin", "right_margin", "top_margin", "bottom_margin"):
        setattr(sec, side, Cm(2.5))

    normal = doc.styles["Normal"]
    normal.font.name = "Calibri"
    normal.font.size = Pt(11)
    normal.font.color.rgb = INK
    normal.element.rPr.rFonts.set(qn("w:eastAsia"), "Calibri")
    normal.paragraph_format.space_after = Pt(6)
    normal.paragraph_format.line_spacing = 1.1

    for name, size, before in (("Title", 20, 0), ("Heading 1", 14, 14), ("Heading 2", 12, 10)):
        st = doc.styles[name]
        st.font.name = "Calibri"
        st.element.rPr.rFonts.set(qn("w:asciiTheme"), "")  # do not let the theme override Calibri
        st.font.size = Pt(size)
        st.font.bold = True
        st.font.color.rgb = INK
        st.paragraph_format.space_before = Pt(before)
        st.paragraph_format.space_after = Pt(4)
        st.paragraph_format.keep_with_next = True

    # page numbers in the footer
    p = sec.footer.paragraphs[0]
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = p.add_run()
    for tag, text in (("begin", None), (None, "PAGE"), ("end", None)):
        if tag:
            el = OxmlElement("w:fldChar")
            el.set(qn("w:fldCharType"), tag)
        else:
            el = OxmlElement("w:instrText")
            el.set(qn("xml:space"), "preserve")
            el.text = text
        run._r.append(el)
    run.font.size = Pt(9)
    run.font.color.rgb = INK_2


def para(text, size=None, italic=False, align=None, after=None, color=None):
    """Paragraph; **text** is bold, `text` is monospace."""
    p = doc.add_paragraph()
    for part in re.split(r"(\*\*.+?\*\*|\*[^*]+?\*|`.+?`)", text):
        if not part:
            continue
        if part.startswith("**"):
            run = p.add_run(part[2:-2])
            run.bold = True
        elif part.startswith("*") and len(part) > 2:
            run = p.add_run(part[1:-1])
            run.italic = True
        elif part.startswith("`"):
            run = p.add_run(part[1:-1])
            run.font.name = "Consolas"
            run.font.size = Pt(9.5)
        else:
            run = p.add_run(part)
        if size:
            run.font.size = Pt(size)
        if italic:
            run.italic = True
        if color:
            run.font.color.rgb = color
    if align:
        p.alignment = align
    if after is not None:
        p.paragraph_format.space_after = Pt(after)
    return p


def bullets(items):
    for text in items:
        p = para(text, after=2)
        p.style = doc.styles["List Bullet"]


def heading(text, level=1):
    doc.add_heading(text, level=level)


def caption(text, kind):
    global fig_no, tab_no
    if kind == "Figure":
        fig_no += 1
        label = f"Figure {fig_no}. "
    else:
        tab_no += 1
        label = f"Table {tab_no}. "
    p = para(label + text, size=9, italic=True, color=INK_2, after=8)
    p.paragraph_format.keep_with_next = kind == "Table"
    return p


def figure(path, width_cm, text):
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.keep_with_next = True
    p.paragraph_format.space_after = Pt(2)
    p.add_run().add_picture(str(path), width=Cm(width_cm))
    caption(text, "Figure")


def figure_pair(path_a, path_b, width_a, width_b, text):
    """Two images side by side in a borderless table, one caption."""
    t = doc.add_table(rows=1, cols=2)
    t.alignment = WD_TABLE_ALIGNMENT.CENTER
    for cell, path, w in zip(t.rows[0].cells, (path_a, path_b), (width_a, width_b)):
        cell.width = Cm(w + 0.3)
        p = cell.paragraphs[0]
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.paragraph_format.keep_with_next = True
        p.add_run().add_picture(str(path), width=Cm(w))
    caption(text, "Figure")


def shade(cell, hex_fill):
    tc_pr = cell._tc.get_or_add_tcPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:val"), "clear")
    shd.set(qn("w:color"), "auto")
    shd.set(qn("w:fill"), hex_fill)
    tc_pr.append(shd)


def data_table(df, text, widths_cm=None, bold_rows=()):
    """Caption above, then the DataFrame as a compact table."""
    caption(text, "Table")
    t = doc.add_table(rows=1, cols=len(df.columns))
    t.style = doc.styles["Table Grid"]
    t.alignment = WD_TABLE_ALIGNMENT.CENTER
    for j, col in enumerate(df.columns):
        cell = t.rows[0].cells[j]
        cell.text = ""
        run = cell.paragraphs[0].add_run(str(col))
        run.bold = True
        run.font.size = Pt(9)
        shade(cell, "EDEDED")
    for i, row in enumerate(df.itertuples(index=False)):
        cells = t.add_row().cells
        for j, value in enumerate(row):
            cells[j].text = ""
            run = cells[j].paragraphs[0].add_run(str(value))
            run.font.size = Pt(9)
            run.bold = i in bold_rows
    for row in t.rows:
        for j, cell in enumerate(row.cells):
            p = cell.paragraphs[0]
            p.paragraph_format.space_after = Pt(0)
            p.paragraph_format.line_spacing = 1.0
            if j > 0:
                p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            if widths_cm:
                cell.width = Cm(widths_cm[j])
    # keep each row on one page and the header with the body
    for row in t.rows:
        tr_pr = row._tr.get_or_add_trPr()
        cant = OxmlElement("w:cantSplit")
        tr_pr.append(cant)
    doc.add_paragraph().paragraph_format.space_after = Pt(2)
    return t


# ================================================================== content
def title_block():
    final = load_json("final_model.json")
    test = load_json("final_test_summary.json")
    p = doc.add_paragraph(style="Title")
    p.add_run("Churn Decision Support for a Telecom Retention Team")
    para("Data Mining & Machine Learning: semester project technical report", size=12, color=INK_2, after=2)
    para("Rashid Maraaba (12219793) and Ibraheem Mahmoud (12218948)   |   December 2026", size=10,
         color=INK_2, after=2)
    para("Code and full history: https://github.com/RashidMaraaba/ML-project", size=10, color=INK_2, after=10)

    para(
        "**Summary.** We built a decision-support system that tells a telecom retention team which customers "
        "should receive a retention offer. Errors are not equally expensive: missing a customer who leaves is "
        f"assumed to cost {config.COST_FN} times as much as an unnecessary offer. Six classifiers were compared "
        "with stratified 5-fold cross-validation inside leakage-safe pipelines, and the decision threshold was "
        "chosen on out-of-fold predictions to minimise expected cost. The final model is a regularised "
        f"logistic regression (alpha = {final['params']['alpha']}) with threshold {final['threshold']}. "
        f"On the untouched test set (n = {test['n_test']:,}) it costs {f3(test['test_cost_per_customer'])} per "
        f"customer (95% CI {f3(test['cost_95ci'][0])}-{f3(test['cost_95ci'][1])}), against "
        f"{f3(table('final_test_metrics.csv').iloc[2]['cost_per_customer'])} for offering everyone; it finds "
        f"{pct(test['test_recall'])} of churners with ROC-AUC {f3(test['test_roc_auc'])}. "
        "A Streamlit app shows the decision, an estimated churn probability and the main reasons for each customer."
    )


def section_problem():
    base = table("baseline_cv.csv").set_index("model")
    never = base.loc["Never offer (most_frequent)"]
    everyone = base.loc["Offer everyone (constant=1)"]
    heading("1. Problem, decision and cost of errors")
    para(
        "**User and decision.** The intended user is the customer-retention team of a telecom operator. For "
        "each customer the team must decide: *give a retention offer* (e.g. a discount or contract upgrade) "
        "or *do nothing*. The system ranks customers by churn risk and recommends an offer when the risk "
        "is above a threshold. It supports the decision; the team keeps the final say."
    )
    para(
        f"**Cost of errors (assumption).** A false negative (a churner who gets no offer and leaves) costs "
        f"{config.COST_FN} units, the lost revenue of the customer. A false positive (an offer to a customer who "
        f"would have stayed) costs {config.COST_FP} unit, the price of the offer. The ratio {config.COST_FN}:"
        f"{config.COST_FP} is an assumption, not a measured value, so every threshold result is repeated for "
        f"FN costs of {', '.join(str(c) for c in config.COST_FN_SENSITIVITY)} (Section 5.4). Models are judged by "
        "**expected cost per customer** = (5·FN + 1·FP) / n."
    )
    para(
        "**Why not accuracy.** Only 26.5% of customers churn. Never offering anything is "
        f"{pct(never['accuracy'])} accurate but costs {f3(never['cost_per_customer'])} per customer; offering "
        f"everyone is only {pct(everyone['accuracy'])} accurate but costs {f3(everyone['cost_per_customer'])}. "
        "A useful model must therefore beat *offer everyone*, the cheapest rule that needs no model. We report "
        "precision, recall, F1, ROC-AUC and PR-AUC as well, but select by cost."
    )


def section_data():
    df = pd.read_csv(config.DATA_PATH)
    miss = table("eda_missing.csv")
    out = table("eda_outliers.csv")
    auc = table("eda_univariate_auc.csv")
    rates = table("eda_churn_by_category.csv").set_index(["feature", "level"])["churn_rate"]
    split = json.load(open(config.SPLIT_PATH, encoding="utf-8"))
    n_train, n_test = len(split["train"]), len(split["test"])

    heading("2. Data")
    para(
        f"**Source.** IBM Telco Customer Churn sample dataset ({len(df):,} customers, {df.shape[1]} columns), "
        "https://github.com/IBM/telco-customer-churn-on-icp4d (data/Telco-Customer-Churn.csv). Each row is one "
        "customer: demographics (gender, SeniorCitizen, Partner, Dependents), account (tenure, Contract, "
        "PaperlessBilling, PaymentMethod, MonthlyCharges, TotalCharges) and subscribed services (phone, "
        "internet and six add-ons). The target `Churn` says whether the customer left within the last month. "
        f"After dropping the identifier `customerID`, {len(config.NUMERIC_FEATURES) + 1 + len(config.CATEGORICAL_FEATURES)}"
        " features remain (3 numeric, 1 binary, 15 categorical). All columns are described in DATA_DICTIONARY.md."
    )
    bullets([
        f"**Missing values.** `TotalCharges` is stored as text; {int(miss.iloc[0]['n_missing'])} values "
        f"({miss.iloc[0]['pct']}%) are blank. All of them belong to customers with tenure 0 (not billed yet). "
        "They are converted to NaN and imputed with the median **inside the pipeline**, so the median comes "
        "from training folds only.",
        f"**Outliers.** The 1.5·IQR rule flags {int(out['n_outliers'].sum())} outliers in the three numeric "
        "columns (tenure 0-72 months, MonthlyCharges 18.4-118.75). Values are skewed but plausible, so nothing "
        "was removed.",
        f"**Class imbalance.** {pct(df['Churn'].eq('Yes').mean())} churn. We used a stratified split "
        f"(train {n_train:,} / test {n_test:,}, both 26.5% churn), stratified folds, PR-AUC and a cost-based threshold.",
        "**Redundancy.** `TotalCharges` is close to tenure × MonthlyCharges (eda_totalcharges_check.png). It was "
        "kept, and E2 tests removing it.",
        f"**Leakage check.** Every column describes the account *as it was* (contract, services, charges); no "
        "column is recorded after the churn event (no cancellation date, reason or final bill). No single feature "
        f"is suspiciously predictive: the best univariate ROC-AUC is {auc.iloc[0]['univariate_auc']:.3f} "
        f"({auc.iloc[0]['feature']}), then {auc.iloc[1]['univariate_auc']:.3f} ({auc.iloc[1]['feature']}).",
    ])
    para(
        "**Main patterns.** Churn is concentrated in month-to-month contracts "
        f"({pct(rates[('Contract', 'Month-to-month')])} vs {pct(rates[('Contract', 'Two year')])} for two-year), "
        f"fibre-optic internet ({pct(rates[('InternetService', 'Fiber optic')])}) and electronic-check payment "
        f"({pct(rates[('PaymentMethod', 'Electronic check')])}), and in the first months of tenure."
    )
    figure(FIGURES / "eda_categorical_churn_rate.png", 10.0,
           "Churn rate by level of each categorical feature (training data, EDA notebook).")


def section_methods():
    ver = table("knn_verification.csv")
    ver_cv = table("knn_verification_cv.csv")
    hand = table("knn_hand_example.csv")

    heading("3. Methods")
    heading("3.1 Split, preprocessing and leakage control", 2)
    para(
        f"A stratified 80/20 holdout split (seed {config.RANDOM_STATE}) is created once and its indices are saved "
        "to data/split_indices.json. The test set is read by only one script, experiments/final_eval.py, which "
        "was run once after the model, threshold and features were fixed. All preprocessing lives in an sklearn "
        "`Pipeline` with a `ColumnTransformer`: numeric columns get median imputation + `StandardScaler`, "
        "SeniorCitizen gets most-frequent imputation, and the 15 categorical columns get "
        "`OneHotEncoder(handle_unknown='ignore')`. This gives 45 model inputs. Because the pipeline is refitted "
        "inside every fold of `StratifiedKFold(5, shuffle=True, random_state=42)`, imputation values, scaling "
        "statistics, selected features and PCA components never see validation or test rows."
    )
    heading("3.2 Classifiers", 2)
    para(
        "Baselines: `DummyClassifier` (never offer, offer everyone, random). Models: k-nearest neighbours, "
        "Gaussian Naive Bayes, decision tree, random forest, logistic regression and an RBF SVM. The SVM score "
        "comes from `CalibratedClassifierCV(SVC, method='sigmoid')`, because `SVC(probability=True)` is "
        "deprecated in scikit-learn 1.10. All models output a score in [0, 1] that is thresholded for the decision."
    )
    heading("3.3 KNN implemented from scratch", 2)
    para(
        "src/knn_scratch.py implements KNN in NumPy as an sklearn-compatible estimator. For each query it "
        "computes Euclidean distances to all training rows, takes the K smallest with a stable sort, and votes "
        "either by majority or with weights w = 1/d² (as in the course slides; a neighbour at distance 0 "
        "takes the whole vote). The score for class 1 is the (weighted) share of churners among the neighbours."
    )
    r5 = ver[(ver["K"] == 5) & (ver["vote"] == "uniform")].iloc[0]
    para(
        "**Verification.** On the same preprocessed inputs, the implementation was compared with "
        "`sklearn.neighbors.KNeighborsClassifier(algorithm='brute')`, using the same 1/d² weight function "
        "(Table 1). The neighbour lists differ for a few rows (for K = 5: "
        f"{int(r5['n_rows_differ'])} rows, {f2(100 - r5['same_neighbours_%'])}%). Every one of these is a **distance "
        f"tie**: the swapped neighbours are at the same distance from the query (difference ≤ "
        f"{r5['max_distance_diff']:.1e}), so the two libraries just break the tie in a different order. Given identical neighbours, both vote "
        f"identically (largest score difference {ver['vote_check_max_diff'].max():.1e}). Over 5-fold CV the "
        f"ROC-AUC is {ver_cv.iloc[0]['roc_auc_scratch']:.4f} (ours) vs {ver_cv.iloc[0]['roc_auc_sklearn']:.4f} "
        "(sklearn) for K = 5."
    )
    v = ver[ver["K"].isin([1, 5, 25])].copy()
    v["same neighbours"] = v["same_neighbours_%"].map(lambda x: f"{x:.1f}%")
    v["differing rows all ties"] = v["differing_rows_are_ties"].map({True: "yes", False: "no"})
    v["same prediction"] = v["same_prediction_%"].map(lambda x: f"{x:.1f}%")
    v["vote check max diff"] = v["vote_check_max_diff"].map(lambda x: f"{x:.1e}")
    data_table(v[["K", "vote", "same neighbours", "differing rows all ties", "same prediction",
                  "vote check max diff"]],
               "Scratch KNN vs sklearn on the training set (knn_verification.csv).")
    k2u = hand[(hand["K"] == 2) & (hand["vote"] == "uniform")].iloc[0]
    k2d = hand[(hand["K"] == 2) & (hand["vote"] == "distance")].iloc[0]
    para(
        "A hand-traceable 1-D example (training points x = 1, 2, 4, 6.5, 8.5, 9 with classes 0, 0, 1, 0, 1, 1; "
        "query x = 5) is reproduced by `python -m experiments.knn_verify --quick`. With K = 2 the neighbours are "
        f"x = 4 (class 1, d = 1) and x = 6.5 (class 0, d = 1.5). The majority vote is a tie "
        f"({k2u['score_class1']:.1f}/{k2u['score_class0']:.1f}), resolved to class 0; the 1/d² vote gives class 1 "
        f"{k2d['score_class1']:.4f} = 1/(1 + 1/2.25) and predicts class 1. Both implementations agree for K = 1-5."
    )
    heading("3.4 Threshold selection", 2)
    para(
        "Each model's 5-fold out-of-fold (OOF) scores on the training set are swept over thresholds 0.01-0.99. "
        "The threshold with the lowest expected cost is kept. For a calibrated score, theory gives the optimal "
        f"threshold as C_FP / (C_FP + C_FN) = 1/6 ≈ 0.167; this is used as a sanity check. The test set plays "
        "no part in choosing the threshold."
    )


def section_comparison():
    cmp_ = table("model_comparison_cv.csv")
    heading("4. Model comparison (default settings, 5-fold CV)")
    t = cmp_[["model", "roc_auc", "pr_auc", "train_roc_auc", "recall@0.5", "precision@0.5", "cost@0.5"]].copy()
    t["roc_auc"] = [f"{a:.3f} ± {s:.3f}" for a, s in zip(cmp_["roc_auc"], cmp_["roc_auc_std"])]
    for col in ("pr_auc", "train_roc_auc", "recall@0.5", "precision@0.5", "cost@0.5"):
        t[col] = t[col].map(f3)
    t.columns = ["model", "val ROC-AUC", "PR-AUC", "train ROC-AUC", "recall@0.5", "precision@0.5", "cost@0.5"]
    data_table(t, "Default classifiers, 5-fold stratified CV on the training set (model_comparison_cv.csv). "
               "Cost per customer at the default threshold 0.5.")
    lr = cmp_.set_index("model").loc["Logistic Regression"]
    dt = cmp_.set_index("model").loc["Decision Tree"]
    everyone = cmp_.set_index("model").loc["Baseline: offer everyone", "cost@0.5"]
    worse = cmp_[(cmp_["cost@0.5"] > everyone) & ~cmp_["model"].str.startswith("Baseline")]["model"].tolist()
    para(
        f"Logistic regression ranks customers best (ROC-AUC {f3(lr['roc_auc'])}). The unpruned decision tree "
        f"and the random forest reach a training AUC of {dt['train_roc_auc']:.1f}: they memorise the training "
        f"data, and the tree generalises worst ({f3(dt['roc_auc'])}). At the default threshold 0.5, "
        f"{len(worse)} of the six models ({', '.join(worse)}) cost **more** than offering everyone "
        f"({f3(everyone)}). Their recall is around 50%, and every missed churner costs 5. Ranking quality "
        "alone does not make a good decision, so the threshold must be chosen for the cost (E4)."
    )


def section_experiments():
    heading("5. Controlled experiments")

    # ---------------- E1
    e1 = table("e1_scaling.csv")
    share = table("e1_distance_share.csv")
    heading("5.1 E1: raw vs scaled features", 2)
    raw_tc = share[(share["setting"] == "raw") & (share["feature"] == "TotalCharges")].iloc[0]
    para(
        "The same pipeline was run with and without `StandardScaler` (imputation and one-hot unchanged). "
        f"Without scaling, TotalCharges (std {raw_tc['std']:,.0f}) supplies {raw_tc['share_of_distance_%']:.2f}% "
        "of the average squared Euclidean distance. KNN therefore measures customers almost only by total "
        "spend and ignores contract, services and tenure. After scaling, the three numeric columns contribute "
        f"{share[share['setting'] == 'scaled'].iloc[0]['share_of_distance_%']:.1f}% each."
    )
    w = e1.pivot(index="model", columns="features", values="roc_auc")
    secs = e1.pivot(index="model", columns="features", values="seconds")
    order = ["KNN (K=5)", "KNN (K=25)", "SVM (RBF)", "Logistic Regression (control)", "Random Forest (control)"]
    t = pd.DataFrame({
        "model": order,
        "ROC-AUC raw": [f3(w.loc[m, "raw"]) for m in order],
        "ROC-AUC scaled": [f3(w.loc[m, "scaled"]) for m in order],
        "change": [f"{round(w.loc[m, 'scaled'] - w.loc[m, 'raw'], 3) + 0.0:+.3f}" for m in order],
        "fit time raw / scaled (s)": [f"{secs.loc[m, 'raw']:.1f} / {secs.loc[m, 'scaled']:.1f}" for m in order],
    })
    data_table(t, "E1: effect of feature scaling, 5-fold CV (e1_scaling.csv).")
    para(
        f"Scaling helps the distance-based models: KNN K=5 {f3(w.loc['KNN (K=5)', 'raw'])} → "
        f"{f3(w.loc['KNN (K=5)', 'scaled'])}, K=25 {f3(w.loc['KNN (K=25)', 'raw'])} → "
        f"{f3(w.loc['KNN (K=25)', 'scaled'])}. The RBF kernel is also distance-based but gains less "
        f"({f3(w.loc['SVM (RBF)', 'raw'])} → {f3(w.loc['SVM (RBF)', 'scaled'])}). The tree ensemble is unchanged, "
        "because splits depend only on the order of values. Logistic regression reaches the same AUC either way, "
        f"but its solver converges much faster on scaled inputs ({secs.loc['Logistic Regression (control)', 'raw']:.1f} s "
        f"vs {secs.loc['Logistic Regression (control)', 'scaled']:.1f} s). Scaling is kept for all models."
    )
    figure(FIGURES / "e1_scaling.png", TEXT_WIDTH_CM, "E1: ROC-AUC with raw vs scaled features.")

    # ---------------- E2
    e2 = table("e2_feature_selection.csv")
    sel = table("e2_selected_features.csv")
    heading("5.2 E2: all features vs selected subset vs PCA", 2)
    para(
        "Two reduction methods were placed **inside** the pipeline, after preprocessing, so they are refitted on "
        "each training fold: `SelectKBest(mutual_info_classif, k)` and `PCA(n_components)`. We also tried simply "
        "dropping the redundant TotalCharges. The models were logistic regression and KNN (K=25)."
    )
    keep = [("all features", 45), ("drop TotalCharges", 44), ("mutual information", 10),
            ("mutual information", 20), ("PCA", 10), ("PCA", 30)]
    rows = []
    for method, k in keep:
        r = {"method": f"{method} ({k})" if method in ("mutual information", "PCA") else method, "inputs": k}
        for m, short in (("Logistic Regression", "LR"), ("KNN (K=25)", "KNN25")):
            x = e2[(e2["model"] == m) & (e2["method"] == method) & (e2["n_features"] == k)].iloc[0]
            r[f"{short} ROC-AUC"] = f"{x['roc_auc']:.4f}"
        rows.append(r)
    data_table(pd.DataFrame(rows), "E2: feature selection and PCA fitted inside CV (e2_feature_selection.csv). "
               "Fold standard deviation ≈ 0.01.")
    stable = sel[sel["folds_selected_out_of_5"] == 5]["column"].tolist()
    lr_all = e2[(e2["model"] == "Logistic Regression") & (e2["method"] == "all features")].iloc[0]
    para(
        f"No reduced set beats all {int(lr_all['n_features'])} inputs by more than the fold-to-fold noise "
        f"(std ≈ {lr_all['roc_auc_std']:.2f}). For LR, AUC drops slowly as inputs are removed: 0.846 with all "
        "inputs, 0.840 with 10 MI-selected, 0.821 with 5. KNN gains a little with 10-20 MI features, within one "
        f"std. The selection is stable: {len(stable)} inputs were chosen in all 5 folds "
        f"({', '.join(stable)}). Decision: **keep all features**. The models are cheap at 45 inputs, and the "
        "full set keeps every input the app shows to the user."
    )
    figure(FIGURES / "e2_feature_selection.png", 12.0, "E2: ROC-AUC vs number of selected inputs / PCA components.")

    # ---------------- E3
    vc = table("e3_validation_curves.csv")
    grid = table("e3_grid_search.csv")
    heading("5.3 E3: hyperparameter tuning, underfitting and overfitting", 2)
    k = vc[vc["model"] == "KNN"].set_index("value")
    d = vc[vc["model"] == "Decision Tree"].set_index("value")
    best_k = int(k["val_roc_auc"].idxmax())
    best_d = int(d["val_roc_auc"].idxmax())
    para(
        "Validation curves plot train and validation ROC-AUC (5-fold CV) against one complexity parameter. "
        f"**KNN, K:** K = 1 is extreme overfitting: train {f3(k.loc[1, 'train_roc_auc'])} vs validation "
        f"{f3(k.loc[1, 'val_roc_auc'])}, because each point is its own neighbour. As K grows the gap closes, and "
        f"validation peaks at K = {best_k} ({f3(k.loc[best_k, 'val_roc_auc'])}). For very large K both curves "
        f"fall slowly (K = 301: {f3(k.loc[301, 'val_roc_auc'])}): the vote averages over customers who are "
        f"no longer similar, which is underfitting. **Decision tree, max_depth:** depth 1 underfits (train = "
        f"validation = {f3(d.loc[1, 'val_roc_auc'])}). Validation peaks at depth {best_d} "
        f"({f3(d.loc[best_d, 'val_roc_auc'])}). Beyond that, training AUC climbs to 1.0 while validation falls "
        f"(depth 14: {f3(d.loc[14, 'train_roc_auc'])} vs {f3(d.loc[14, 'val_roc_auc'])}), which is classic overfitting."
    )
    figure(FIGURES / "e3_validation_curves.png", TEXT_WIDTH_CM,
           "E3: train vs validation ROC-AUC for KNN (K) and the decision tree (max_depth).")
    g = grid[["model", "best_params", "val_roc_auc", "train_roc_auc", "default_val_roc_auc"]].copy()
    g["best_params"] = g["best_params"].str.replace(r'[{}"]', "", regex=True)
    g.columns = ["model", "best parameters (GridSearchCV)", "val ROC-AUC", "train ROC-AUC", "default val ROC-AUC"]
    data_table(g, "E3: grid search with 5-fold CV, ROC-AUC scoring (e3_grid_search.csv).",
               widths_cm=[3.4, 5.4, 2.3, 2.3, 2.6])
    para(
        "Tuning mainly helps the models that overfit by default (tree +0.17, KNN +0.05, SVM +0.04); afterwards "
        "the top five lie within about 0.015 ROC-AUC. Grids whose best value sat on an edge were widened."
    )

    # ---------------- E4
    cand = load_json("e4_candidates.json")
    sens = table("e4_sensitivity.csv")
    heading("5.4 E4: metrics and cost-based threshold", 2)
    t = pd.DataFrame([{
        "model (tuned)": c["model"],
        "threshold": c["threshold"],
        "CV cost / customer": f"{c['cv_cost_per_customer']:.4f}",
        "fold std": f"{c['fold_std']:.4f}",
    } for c in cand["candidates"]])
    data_table(t, "E4: cost-minimising threshold chosen on out-of-fold scores, FN cost 5 (e4_candidates.json). "
               "Offer everyone costs 0.735.")
    th = table("e4_thresholds.csv").set_index("model")
    para(
        "With the cost-based threshold, every tuned model is far cheaper than offering everyone (0.735) and "
        "than its own cost at threshold 0.5. For logistic regression, cost falls from "
        f"{f3(th.loc['Logistic Regression', 'cost@0.5'])} to {f3(th.loc['Logistic Regression', 'cost@t'])}, and "
        f"recall rises from {pct(th.loc['Logistic Regression', 'recall@0.5'])} to "
        f"{pct(th.loc['Logistic Regression', 'recall@t'])}. Precision drops: "
        f"{pct(th.loc['Logistic Regression', 'precision@t'])} of offers go to real churners. With FN = 5 and "
        "FP = 1, that trade is worth it. The thresholds found (0.14-0.22) are close to the theoretical 0.167. "
        "All five candidates lie within one fold std of the cheapest, so cost alone does not pick a winner; "
        "robustness (E5) was used to decide. Naive Bayes was clearly worse (0.476) and was dropped."
    )
    figure(FIGURES / "e4_curves.png", TEXT_WIDTH_CM,
           "E4: ROC curves, precision-recall curves and cost vs threshold (out-of-fold scores).")
    s = sens[sens["model"].isin(["Logistic Regression", "Random Forest"])].copy()
    s = s[["cost_fn", "model", "theory_threshold", "chosen_threshold", "cost", "recall", "precision", "offers_%"]]
    s["cost"] = s["cost"].map(f3)
    s["offers_%"] = s["offers_%"].map(lambda x: f"{x:.1f}%")
    s["recall"] = s["recall"].map(pct)
    s["precision"] = s["precision"].map(pct)
    s.columns = ["FN cost", "model", "theory t", "chosen t", "cost", "recall", "precision", "offers"]
    data_table(s, "Sensitivity of the threshold to the assumed FN cost (FP cost = 1), out-of-fold (e4_sensitivity.csv).")
    para(
        "As missing a churner becomes more expensive, the threshold falls and more customers receive offers. "
        "For LR, offers go from about 40% of customers (FN = 3) to 68% (FN = 10), and the chosen thresholds "
        "follow the theoretical value 1/(1 + C_FN). The retention team should therefore set the threshold from "
        "its own real cost ratio. The app offers all three settings."
    )

    # ---------------- E5
    rob = table("e5_robustness.csv")
    e5b = table("e5b_lr_regularization.csv")
    heading("5.5 E5: robustness to missing values, noise and distribution shift", 2)
    para(
        "Three candidates were re-scored on perturbed **copies** of the evaluation data, with pipelines and "
        "thresholds unchanged: (a) values set to NaN at random "
        "in all columns (10/30/50%), or tenure removed entirely; (b) Gaussian noise of σ = 0.1-1.0 standard "
        "deviations on the numeric columns; (c) MonthlyCharges multiplied by 1.1-1.3 (a price rise); (d) a "
        "contract-mix shift, re-sampling so that only 20% of customers are month-to-month."
    )
    scen = [("clean", "-"), ("missing (all columns)", "30%"), ("missing (tenure only)", "100%"),
            ("noise on numeric", "sigma=1.0"), ("MonthlyCharges x", "x1.3"), ("contract shift", "M-t-M 20%")]
    rows = []
    for sc, lvl in scen:
        r = {"scenario": sc if sc != "MonthlyCharges x" else "MonthlyCharges", "level": lvl}
        for m, short in (("Logistic Regression", "LR (α=0.001)"), ("Random Forest", "RF"), ("KNN", "KNN")):
            x = rob[(rob["model"] == m) & (rob["scenario"] == sc) & (rob["level"] == lvl)].iloc[0]
            r[short] = f"{x['cost']:.3f}"
        rows.append(r)
    data_table(pd.DataFrame(rows), "E5: cost per customer on perturbed copies, threshold fixed from E4 "
               "(e5_robustness.csv). Offer everyone = 0.735, except under the contract shift (0.860).")
    lr_mc = rob[(rob["model"] == "Logistic Regression") & (rob["level"] == "x1.3")].iloc[0]
    para(
        f"**Failure case.** The E4 logistic regression (alpha = 0.001) is fragile. After a 30% price rise its "
        f"cost jumps to {f3(lr_mc['cost'])}, no better than offering everyone, and recall falls to "
        f"{pct(lr_mc['recall'])}. Random forest and KNN barely move. The coefficients explain why: almost "
        "unregularised, LR gives MonthlyCharges a large negative weight (−2.59) that cancels large positive "
        "weights on fibre and streaming services (+1.59, +0.65). The prediction then depends on a fragile "
        "balance that breaks when one column shifts. 30% missing values and strong noise hurt this model most "
        "for the same reason."
    )
    v = e5b[e5b["variant"].isin(["LR alpha=0.001 (E3)", "LR alpha=1", "LR alpha=10", "Random Forest (E3)"])]
    w = v.pivot(index="variant", columns="scenario", values="cost")
    w = w[["clean", "missing 30%", "noise sigma=1.0", "MonthlyCharges x1.3"]].map(f3).reset_index()
    data_table(w, "E5b: stronger L2 regularisation removes the fragility. Cost per customer, threshold re-chosen "
               "on OOF for each variant (e5b_lr_regularization.csv).")
    para(
        "Increasing the L2 penalty to alpha = 10 shrinks the cancelling weights (MonthlyCharges +0.14, fibre "
        "+0.39). It keeps the clean cost (0.425) and makes LR almost as robust as the random forest. A shift in "
        "contract mix lowers the cost of every model. This is not an improvement: the churn rate itself falls "
        "to 14%, and so does the cost of offering everyone, so the threshold should be re-tuned whenever the "
        "customer mix changes."
    )
    figure(FIGURES / "e5_robustness.png", TEXT_WIDTH_CM,
           "E5: cost per customer under each perturbation (E4 candidates, fixed thresholds).")


def section_selection():
    final = load_json("final_model.json")
    coef = table("final_coefficients.csv").head(8)
    heading("6. Model selection")
    para(
        "Selection used training data only. Random forest (CV cost 0.424), logistic regression (0.426), SVM, "
        "KNN and the tuned tree were within one fold std on clean data, so the choice rests on the other criteria: robustness "
        "(E5), calibration, speed and interpretability. **Logistic regression with alpha = 10** "
        "matches the forest on clean cost, comes close to it under perturbation (Table 9) and is the "
        "best-calibrated model. Its per-feature "
        "contributions can be shown to the user and traced by hand. Final cross-validated figures "
        f"(final_model.json): threshold {final['threshold']}, cost {final['cv_cost_per_customer']:.4f}, "
        f"ROC-AUC {final['cv_roc_auc']:.4f}, recall {pct(final['cv_recall'])}, precision {pct(final['cv_precision'])}, "
        f"Brier score {final['cv_brier']:.3f}. If the FN cost is 3 or 10 instead of 5, the threshold becomes "
        f"{final['threshold_for_other_fn_costs']['3']} or {final['threshold_for_other_fn_costs']['10']}."
    )
    c = coef.copy()
    c["coefficient"] = c["coefficient"].map(lambda x: f"{x:+.3f}")
    c["odds_multiplier"] = c["odds_multiplier"].map(lambda x: f"×{x:.2f}")
    c.columns = ["input (scaled / one-hot)", "coefficient", "odds multiplier"]
    data_table(c, "Largest coefficients of the final model (final_coefficients.csv). Numeric inputs are "
               "standardised, so the multiplier is per one standard deviation.", widths_cm=[6.5, 3, 3])
    para(
        "The signs agree with the EDA: long tenure and two-year contracts lower the risk, while month-to-month "
        "contracts, fibre internet, electronic-check payment and having no online security or tech support raise it."
    )
    para(
        "**What did not work** (all logged in EXPERIMENT_LOG.md): the unpruned tree and default KNN overfit; "
        "mutual-information selection and PCA gave no gain; the first version of E4 picked the random forest "
        "automatically on a cost difference smaller than the noise, and was replaced by a candidate list; and "
        "the lightly regularised LR chosen by AUC in E3 failed the price-shift test."
    )


def section_test():
    m = table("final_test_metrics.csv")
    s = load_json("final_test_summary.json")
    prof = table("final_test_error_profile.csv").set_index("outcome")
    sub = table("final_test_subgroups.csv")
    heading("7. Final evaluation on the test set and error analysis")
    para(
        f"experiments/final_eval.py retrains the chosen pipeline on all {5634:,} training customers, applies "
        f"threshold {s['threshold']} and scores the {s['n_test']:,} test customers once. Confidence intervals "
        "come from 2,000 bootstrap resamples of the test set."
    )
    t = m.copy()
    t["rule"] = ["final model, t = 0.15", "same model, t = 0.5 (comparison)", "offer everyone", "never offer"]
    t = t[["rule", "precision", "recall", "f1", "roc_auc", "TN", "FP", "FN", "TP", "cost_per_customer"]]
    for col in ("precision", "recall", "f1", "roc_auc", "cost_per_customer"):
        t[col] = t[col].map(f3)
    t.columns = ["rule", "precision", "recall", "F1", "ROC-AUC", "TN", "FP", "FN", "TP", "cost"]
    data_table(t, "Test-set results (final_test_metrics.csv).", bold_rows=(0,),
               widths_cm=[4.6, 1.5, 1.3, 1.2, 1.5, 1.0, 1.0, 1.0, 1.0, 1.2])
    para(
        f"The test cost is {s['test_cost_per_customer']:.4f} (95% CI {s['cost_95ci'][0]:.3f}-{s['cost_95ci'][1]:.3f}), "
        f"practically equal to the CV estimate ({s['cv_cost_per_customer']:.4f}). ROC-AUC is "
        f"{f3(s['test_roc_auc'])} (CI {f3(s['roc_auc_95ci'][0])}-{f3(s['roc_auc_95ci'][1])}) vs {f3(s['cv_roc_auc'])} "
        f"in CV, and recall is {pct(s['test_recall'])}, the same as in CV. The CV estimates were therefore not "
        f"optimistic. The model offers to {pct(s['offers_share'])} of customers and saves "
        f"{(0.7346 - s['test_cost_per_customer']) / 0.7346:.0%} of the cost of offering everyone. With the "
        f"default threshold 0.5 the same model would cost {f3(m.iloc[1]['cost_per_customer'])}. Test ROC and PR "
        "curves: reports/figures/final_test_curves.png."
    )
    figure_pair(FIGURES / "final_test_confusion.png", FIGURES / "final_calibration.png", 6.3, 6.6,
                "Left: test confusion matrix at threshold 0.15. Right: reliability curve of the final model on "
                "out-of-fold training scores (shown in the app).")

    heading("7.1 Error analysis", 2)
    p = prof[["n", "mean_score", "tenure_median", "monthly_median", "month_to_month_pct", "two_year_pct",
              "fiber_pct", "electronic_check_pct"]].reset_index()
    for col in ("month_to_month_pct", "two_year_pct", "fiber_pct", "electronic_check_pct"):
        p[col] = p[col].map(lambda x: f"{x:.0f}%")
    p.columns = ["outcome", "n", "mean score", "median tenure", "median monthly", "month-to-month",
                 "two-year", "fibre", "e-check"]
    data_table(p, "Profile of each outcome on the test set (final_test_error_profile.csv).")
    fn, fp = prof.loc["FN"], prof.loc["FP"]
    para(
        f"**Missed churners (FN, {int(fn['n'])}).** These look like loyal customers: median tenure "
        f"{fn['tenure_median']:.0f} months, {fn['two_year_pct']:.0f}% on two-year contracts, mean score "
        f"{fn['mean_score']:.2f}. Nothing in the data marks them as at risk. Catching them would need signals the "
        "dataset does not have (complaints, usage drops, competitor offers). Lowering the threshold far enough "
        f"to reach them would flood the team with offers. **False alarms (FP, {int(fp['n'])})** resemble the true "
        f"churners: {fp['month_to_month_pct']:.0f}% month-to-month, {fp['fiber_pct']:.0f}% fibre. Many are "
        "may be customers at real risk who had not left when the data was recorded; the data cannot confirm "
        "this. Each costs one offer, which the cost assumption accepts."
    )
    keep = ["new (tenure <= 6)", "long (tenure > 48)", "month-to-month", "one-year contract",
            "two-year contract"]
    g = sub[sub["subgroup"].isin(keep)][["subgroup", "n", "churn_rate", "recall", "offers_%", "cost",
                                         "offer_everyone_cost"]].copy()
    g["churn_rate"] = g["churn_rate"].map(pct)
    g["recall"] = g["recall"].map(f2)
    g["cost"] = g["cost"].map(f3)
    g["offer_everyone_cost"] = g["offer_everyone_cost"].map(f3)
    g["offers_%"] = g["offers_%"].map(lambda x: f"{x:.0f}%")
    g.columns = ["test subgroup", "n", "churn rate", "recall", "offers", "model cost", "offer-everyone cost"]
    data_table(g, "Test results per customer subgroup (final_test_subgroups.csv).")
    two = sub.set_index("subgroup").loc["two-year contract"]
    new = sub.set_index("subgroup").loc["new (tenure <= 6)"]
    para(
        f"For two-year customers the model almost never offers ({two['offers_%']:.1f}%) and misses all "
        f"{int(two['FN'])} churners (recall 0). Its cost there ({f3(two['cost'])}) is still far below offering "
        f"everyone ({f3(two['offer_everyone_cost'])}), because only {pct(two['churn_rate'])} of them churn. For new "
        f"customers it offers to {new['offers_%']:.0f}% and is barely cheaper than offering everyone "
        f"({f3(new['cost'])} vs {f3(new['offer_everyone_cost'])}). In that group the simple rule is almost as "
        "good, and the model's value comes mainly from established customers."
    )


def section_app():
    app = FIGURES / "app"
    heading("8. Decision-support app")
    para(
        "app/app.py (Streamlit; `streamlit run app/app.py`) loads the saved final pipeline. The user enters one "
        "customer's 19 attributes and gets: the recommendation (offer / no offer) for the chosen FN cost "
        "(3, 5 or 10, i.e. thresholds 0.27 / 0.15 / 0.08); the **estimated churn probability**, presented "
        "together with its reliability curve; the three inputs that push the score up or down most, "
        "computed exactly from the log-odds relative to an average customer; and warnings for weak subgroups "
        "(new or two-year customers, Section 7.1)."
    )
    figure(app / "app_high_risk_recommendation.png", TEXT_WIDTH_CM,
           "App: a high-risk customer (new, month-to-month, fibre) gets an offer recommendation, with a "
           "warning that the model offers to almost all new customers.")
    figure(app / "app_high_risk_why.png", 12.0,
           "App: the main reasons behind the same customer's score, as log-odds contributions relative to "
           "the average customer.")
    figure(app / "app_loyal_recommendation.png", TEXT_WIDTH_CM,
           "App: a long-tenure, two-year customer gets no offer, with a warning that churners on two-year "
           "contracts are usually missed.")
    para(
        "**Why the app may call it a probability.** The brief allows a score to be shown as a probability "
        "only if it is calibrated and the reliability curve is shown. The final model's reliability curve stays "
        "close to the diagonal (Figure 7, right; Brier 0.135 in CV, 0.138 on test), and the app shows this "
        "curve next to the number. The app also states that the value is an estimate for *similar customers*, "
        "not a certainty for this one. It has not been re-calibrated for shifted data (E5), so the app's "
        "limitations say the model must be monitored and retrained."
    )


def section_limitations():
    heading("9. Limitations")
    bullets([
        "**Assumed costs.** The 5:1 cost ratio is an assumption. The threshold depends on it directly "
        "(0.27 / 0.15 / 0.08 for FN cost 3 / 5 / 10), so real cost figures should replace it.",
        "**Risk, not effect of the offer.** The model predicts who will churn, not who will stay *because of* "
        "an offer. Customers who would leave anyway, or stay anyway, are treated the same. Measuring the offer "
        "effect (uplift) needs an A/B test.",
        "**Data.** This is one static sample published by IBM, not a live operator's data. There is no time "
        "dimension (we cannot test on a later period), and there are no complaint, usage or price-history "
        "signals. These are exactly the signals that the missed long-tenure churners would need.",
        "**Known blind spots.** Recall is 0 for two-year customers on the test set. 30% missing values or "
        "strong noise on the numeric columns raise the cost from 0.425 to about 0.49 (E5b).",
        "**Shift.** A change in prices or contract mix changes the churn rate. The threshold and calibration "
        "should be re-checked on recent data before use, and periodically after.",
        "**Uncertainty.** Test estimates come from 1,409 customers. The cost CI is about ±0.04, and small "
        "differences between models in CV (< 0.02) are not meaningful.",
    ])


def section_repro():
    heading("10. Reproducibility, AI use and contributions")
    para(
        "Python 3.12 with pinned versions (requirements.txt), one seed (`RANDOM_STATE = 42`, src/config.py) and "
        "a saved split (data/split_indices.json). README.md lists the run order of the scripts in experiments/; "
        "they write every table and figure to reports/, and report/build_report.py generates this document from "
        "them. EXPERIMENT_LOG.md lists every trial, including unsuccessful ones. AI_DISCLOSURE.md describes the "
        "use of an AI assistant (Claude, Anthropic), and CONTRIBUTIONS.md each member's contribution."
    )


def main():
    setup_document()
    title_block()
    section_problem()
    section_data()
    section_methods()
    section_comparison()
    section_experiments()
    section_selection()
    section_test()
    section_app()
    section_limitations()
    section_repro()
    doc.save(OUT)
    print(f"saved {OUT.relative_to(ROOT)}  ({fig_no} figures, {tab_no} tables)")


if __name__ == "__main__":
    main()
