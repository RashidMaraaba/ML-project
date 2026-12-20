"""Streamlit app: churn decision support for the retention team.

Run from the project root:   streamlit run app/app.py

Input one (unseen) customer -> estimated churn probability, the decision (retention offer or not)
and the main reasons. The final model is Logistic Regression (alpha = 10); its threshold for each
FN cost was chosen on cross-validation (reports/tables/final_model.json), never on the test set.
"""
import json
import sys
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))   # so "from src import ..." works
from src import config, data, plotting                               # noqa: E402
from src.explain import contributions                               # noqa: E402
from src.models import make_final_pipeline                          # noqa: E402

st.set_page_config(page_title="Churn retention assistant", layout="wide")


# ---------------- load model, training data, saved results ----------------
@st.cache_resource
def load_model():
    X_train, _, y_train, _ = data.load_train_test()       # the test part is not used by the app
    path = config.MODELS_DIR / "final_model.joblib"
    if path.exists():
        model = joblib.load(path)
    else:                                                  # same model as experiments/final_eval.py
        model = make_final_pipeline().fit(X_train, y_train)
    return model, X_train


@st.cache_data
def load_json(name):
    with open(config.TABLES_DIR / name) as f:
        return json.load(f)


model, X_train = load_model()
final = load_json("final_model.json")
test_summary = load_json("final_test_summary.json")
THRESHOLDS = {int(k): v for k, v in final["threshold_for_other_fn_costs"].items()}
RANGES = {c: (float(X_train[c].min()), float(X_train[c].max())) for c in config.NUMERIC_FEATURES}


def most_common(col):
    return X_train[col].mode()[0]


def options(col):
    return sorted(X_train[col].dropna().unique().tolist())


# ---------------- sidebar: cost assumption ----------------
st.sidebar.header("Cost assumption")
cost_fn = st.sidebar.radio(
    "Cost of missing a churner (false negative), relative to one retention offer (= 1):",
    options=sorted(THRESHOLDS), index=sorted(THRESHOLDS).index(config.COST_FN),
    format_func=lambda c: f"{c} x the offer" + ("  (project default)" if c == config.COST_FN else ""))
threshold = THRESHOLDS[cost_fn]
st.sidebar.markdown(
    f"**Decision threshold: {threshold:.2f}**  \n"
    f"Chosen on 5-fold cross-validation of the training data to minimise "
    f"`{cost_fn} x missed churners + 1 x unneeded offers`. Not tuned on the test set.")
st.sidebar.divider()
st.sidebar.markdown(
    f"**Test-set results** (n = {test_summary['n_test']}, threshold {test_summary['threshold']}, FN cost 5)  \n"
    f"Churners caught (recall): {test_summary['test_recall']:.0%}  \n"
    f"Offers that went to a churner (precision): {test_summary['test_precision']:.0%}  \n"
    f"Cost per customer: {test_summary['test_cost_per_customer']:.3f} vs 0.735 if everyone gets an offer  \n"
    f"ROC-AUC: {test_summary['test_roc_auc']:.3f}")

# ---------------- main: customer input ----------------
st.title("Churn retention assistant")
st.caption("Decision support for the retention team: should this customer receive a retention offer? "
           "Model: Logistic Regression trained on the IBM Telco Customer Churn data (training split, 5,634 customers).")

st.subheader("1. Customer")
c1, c2, c3 = st.columns(3)
with c1:
    st.markdown("**Account**")
    tenure = st.slider("Tenure (months with the company)", 0, 100, int(X_train["tenure"].median()))
    contract = st.selectbox("Contract", options("Contract"), index=options("Contract").index(most_common("Contract")))
    payment = st.selectbox("Payment method", options("PaymentMethod"),
                           index=options("PaymentMethod").index(most_common("PaymentMethod")))
    paperless = st.radio("Paperless billing", ["Yes", "No"], horizontal=True)
    monthly = st.number_input("Monthly charges", min_value=0.0, max_value=300.0,
                              value=float(round(X_train["MonthlyCharges"].median(), 2)), step=1.0)
    auto_total = st.checkbox("Total charges = tenure x monthly charges", value=True)
    total = st.number_input("Total charges", min_value=0.0, value=float(round(tenure * monthly, 2)),
                            step=10.0, disabled=auto_total)
    if auto_total:
        total = round(tenure * monthly, 2)
with c2:
    st.markdown("**Person**")
    gender = st.radio("Gender", ["Female", "Male"], horizontal=True)
    senior = st.radio("Senior citizen (65+)", ["No", "Yes"], horizontal=True)
    partner = st.radio("Partner", ["No", "Yes"], horizontal=True)
    dependents = st.radio("Dependents", ["No", "Yes"], horizontal=True)
    st.markdown("**Phone**")
    phone = st.radio("Phone service", ["Yes", "No"], horizontal=True)
    if phone == "No":
        multiple = "No phone service"
        st.text("Multiple lines: No phone service")
    else:
        multiple = st.radio("Multiple lines", ["No", "Yes"], horizontal=True)
with c3:
    st.markdown("**Internet**")
    internet = st.selectbox("Internet service", options("InternetService"),
                            index=options("InternetService").index(most_common("InternetService")))
    addons = {}
    for col, label in [("OnlineSecurity", "Online security"), ("OnlineBackup", "Online backup"),
                       ("DeviceProtection", "Device protection"), ("TechSupport", "Tech support"),
                       ("StreamingTV", "Streaming TV"), ("StreamingMovies", "Streaming movies")]:
        if internet == "No":
            addons[col] = "No internet service"
        else:
            addons[col] = st.radio(label, ["No", "Yes"], horizontal=True, key=col)
    if internet == "No":
        st.text("Add-ons: No internet service")

customer = pd.DataFrame([{
    "gender": gender, "SeniorCitizen": 1 if senior == "Yes" else 0, "Partner": partner,
    "Dependents": dependents, "tenure": tenure, "PhoneService": phone, "MultipleLines": multiple,
    "InternetService": internet, **addons, "Contract": contract, "PaperlessBilling": paperless,
    "PaymentMethod": payment, "MonthlyCharges": monthly, "TotalCharges": total,
}])[X_train.columns]

# ---------------- prediction ----------------
score = float(model.predict_proba(customer)[0, 1])
offer = score >= threshold
contrib = contributions(model, customer, X_train).iloc[0]

st.subheader("2. Recommendation")
r1, r2, r3 = st.columns([1.2, 1, 1])
with r1:
    if offer:
        st.error(f"### Give a retention offer\nEstimated churn probability {score:.0%} is at or above "
                 f"the threshold {threshold:.0%}.")
    else:
        st.success(f"### No offer needed\nEstimated churn probability {score:.0%} is below "
                   f"the threshold {threshold:.0%}.")
with r2:
    st.metric("Estimated churn probability", f"{score:.0%}")
    st.progress(min(score, 1.0))
    st.caption("Calibrated on cross-validation (see the reliability curve below): among customers with "
               "a score near 30%, about 30% churned. It is an estimate for similar customers, not a "
               "certainty for this one.")
with r3:
    st.metric("Decision threshold", f"{threshold:.2f}", help="Lowest expected cost on validation data.")
    exp_no_offer = cost_fn * score
    exp_offer = 1 - score
    st.caption(f"Expected cost if no offer: {cost_fn} x {score:.2f} = {exp_no_offer:.2f}.  \n"
               f"Expected cost if offer: 1 x (1 - {score:.2f}) = {exp_offer:.2f}.  \n"
               "The threshold was chosen on data, so it can differ slightly from where these two are equal.")

# warnings about this customer
warnings = []
for col, value in [("tenure", tenure), ("MonthlyCharges", monthly), ("TotalCharges", total)]:
    lo, hi = RANGES[col]
    if value < lo or value > hi:
        warnings.append(f"**{col} = {value:g}** is outside the training range ({lo:g} – {hi:g}). "
                        "The model extrapolates; treat the result with extra care.")
if not auto_total and tenure > 0 and abs(total - tenure * monthly) > 0.5 * tenure * monthly:
    warnings.append("Total charges differ a lot from tenure x monthly charges. In the training data they "
                    "are almost equal, so an unusual combination can give an unreliable score.")
if tenure <= 6:
    warnings.append("New customer (tenure ≤ 6 months): on the test set 93% of new customers were flagged; "
                    "inside this group the model separates churners from non-churners poorly (ROC-AUC 0.75).")
if contract == "Two year":
    warnings.append("Two-year contract: churn is rare (3%) and on the test set the model caught none of these "
                    "churners. A 'no offer' here does not rule out churn.")
for w in warnings:
    st.warning(w)

# ---------------- reasons ----------------
st.subheader("3. Why? (compared with an average customer)")
reasons = contrib.drop(["base", "z"])
reasons = reasons[reasons.abs() >= 0.02].sort_values()
left, right = st.columns([1.3, 1])
with left:
    plotting.setup()
    fig, ax = plt.subplots(figsize=(6, 0.32 * max(len(reasons), 3) + 0.8))
    colors = [plotting.COLORS[1] if v > 0 else plotting.COLORS[0] for v in reasons]
    ax.barh(reasons.index, reasons.values, color=colors, height=0.6)
    ax.axvline(0, color=plotting.AXIS, lw=1)
    ax.set_xlabel("effect on churn log-odds (orange = raises risk, blue = lowers risk)")
    ax.grid(axis="y", visible=False)
    fig.tight_layout()
    st.pyplot(fig)
    plt.close(fig)
with right:
    up = reasons[reasons > 0].sort_values(ascending=False).head(3)
    down = reasons[reasons < 0].sort_values().head(3)
    st.markdown("**Raises the risk most:**  \n" + ("  \n".join(f"- {k} ({v:+.2f})" for k, v in up.items()) or "- none"))
    st.markdown("**Lowers the risk most:**  \n" + ("  \n".join(f"- {k} ({v:+.2f})" for k, v in down.items()) or "- none"))
    st.caption(f"Average customer: log-odds {contrib['base']:.2f} (probability {1 / (1 + np.exp(-contrib['base'])):.0%}). "
               f"This customer: {contrib['z']:.2f} -> probability 1 / (1 + e^-z) = {score:.0%}. "
               "These are associations learned from data, not proven causes.")

# ---------------- reliability + limitations ----------------
with st.expander("Is the probability reliable? (reliability curve)"):
    st.image(str(config.FIGURES_DIR / "final_calibration.png"), width=420)
    st.markdown(f"Out-of-fold on the training data the largest gap between predicted and observed churn rate "
                f"over 10 bins was 0.029; Brier score {final['cv_brier']:.3f} (test: {test_summary['test_brier']:.3f}).")

with st.expander("Limitations - read before using", expanded=False):
    st.markdown(f"""
- **Data:** one public snapshot of a fictional telecom company (IBM sample data). Results may not transfer to
  another company, country or time period without retraining and checking.
- **Missed churners look loyal.** On the test set the 33 missed churners had a median tenure of 48 months and
  mostly one- or two-year contracts. The data has no information on *why* people leave (complaints, support
  calls, competitor offers), so no model built on these columns can catch them.
- **Inside high-risk groups the model separates poorly** (new and month-to-month customers: ROC-AUC ≈ 0.75 inside
  the group). Its main value is identifying who does *not* need an offer.
- **Many offers go to customers who would stay:** precision ≈ {test_summary['test_precision']:.0%}. This is intended
  under the cost assumption (a missed churner costs {config.COST_FN}x an offer); if offers are expensive, choose a
  lower FN cost in the sidebar.
- **The costs are assumptions** (FN = 5, FP = 1). They were not measured; the sidebar shows the effect of 3 and 10.
- **The score is an estimated probability for similar customers**, validated by a reliability curve on held-out
  data. It is not a guarantee and not a cause: an offer is not proven to prevent churn.
- **Data drift:** robustness tests showed the cost rises with many missing values, strong noise, or a much higher
  share of month-to-month customers. The model should be monitored and retrained.
- **Snapshot caveat:** for customers who already left, tenure and total charges are their values at leaving time.
""")
