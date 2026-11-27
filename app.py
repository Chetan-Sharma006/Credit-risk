import json
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

st.set_page_config(
    page_title="Credit Risk Detection",
    page_icon="💳",
    layout="wide",
    initial_sidebar_state="expanded",
)

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "credit_risk_model.pkl"
SCALER_PATH = BASE_DIR / "credit_risk_scaler.pkl"
ENCODERS_PATH = BASE_DIR / "label_encoders.pkl"
FEATURES_PATH = BASE_DIR / "feature_columns.json"

DEFAULT_FEATURE_COLUMNS = [
    "person_age",
    "person_income",
    "person_home_ownership",
    "person_emp_length",
    "loan_intent",
    "loan_grade",
    "loan_amnt",
    "loan_int_rate",
    "loan_percent_income",
    "cb_person_default_on_file",
    "cb_person_cred_hist_length",
]

DEFAULT_ENCODINGS = {
    "person_home_ownership": {"MORTGAGE": 0, "OTHER": 1, "OWN": 2, "RENT": 3},
    "loan_intent": {
        "DEBTCONSOLIDATION": 0,
        "EDUCATION": 1,
        "HOMEIMPROVEMENT": 2,
        "MEDICAL": 3,
        "PERSONAL": 4,
        "VENTURE": 5,
    },
    "loan_grade": {"A": 0, "B": 1, "C": 2, "D": 3, "E": 4, "F": 5, "G": 6},
    "cb_person_default_on_file": {"N": 0, "Y": 1},
}

PRESETS = {
    "Custom Input": None,
    "Low-Risk Profile (Sample)": {
        "person_age": 32,
        "person_income": 95000,
        "person_home_ownership": "MORTGAGE",
        "person_emp_length": 7.0,
        "loan_intent": "EDUCATION",
        "loan_grade": "A",
        "loan_amnt": 8000,
        "loan_int_rate": 7.5,
        "cb_person_default_on_file": "N",
        "cb_person_cred_hist_length": 8,
    },
    "High-Risk Profile (Sample)": {
        "person_age": 22,
        "person_income": 24000,
        "person_home_ownership": "RENT",
        "person_emp_length": 1.0,
        "loan_intent": "MEDICAL",
        "loan_grade": "E",
        "loan_amnt": 14000,
        "loan_int_rate": 18.2,
        "cb_person_default_on_file": "Y",
        "cb_person_cred_hist_length": 2,
    },
}

st.markdown(
    """
    <style>
    .block-container {
        padding-top: 1.8rem;
        padding-bottom: 2.5rem;
        max-width: 1100px;
    }
    .hero-card {
        background: linear-gradient(135deg, #0f172a 0%, #1e3a8a 60%, #2563eb 100%);
        color: #ffffff;
        padding: 1.8rem 2rem;
        border-radius: 16px;
        margin-bottom: 1.5rem;
        box-shadow: 0 10px 25px rgba(15, 23, 42, 0.16);
    }
    .hero-title {
        font-size: 2rem;
        font-weight: 700;
        margin: 0 0 0.35rem 0;
        letter-spacing: -0.02em;
    }
    .hero-sub {
        font-size: 1rem;
        color: #dbeafe;
        margin: 0;
    }
    .section-card {
        background: #f8fafc;
        border: 1px solid #e2e8f0;
        border-radius: 14px;
        padding: 1.1rem 1.25rem 0.5rem 1.25rem;
        margin-bottom: 1rem;
    }
    .section-title {
        font-size: 1.05rem;
        font-weight: 600;
        color: #0f172a;
        margin-bottom: 0.75rem;
    }
    .result-card {
        border-radius: 16px;
        padding: 1.5rem 1.75rem;
        margin-top: 1rem;
        border: 1px solid;
    }
    .result-low {
        background: #ecfdf5;
        border-color: #6ee7b7;
        color: #065f46;
    }
    .result-high {
        background: #fef2f2;
        border-color: #fca5a5;
        color: #991b1b;
    }
    .badge {
        display: inline-block;
        padding: 0.25rem 0.7rem;
        border-radius: 999px;
        font-size: 0.8rem;
        font-weight: 700;
        letter-spacing: 0.03em;
        text-transform: uppercase;
        margin-bottom: 0.5rem;
    }
    .badge-low {
        background: #10b981;
        color: #ffffff;
    }
    .badge-high {
        background: #ef4444;
        color: #ffffff;
    }
    .ratio-pill {
        background: #eff6ff;
        border: 1px solid #bfdbfe;
        color: #1e40af;
        padding: 0.65rem 1rem;
        border-radius: 10px;
        font-weight: 600;
        margin: 0.4rem 0 1rem 0;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource
def load_artifacts():
    if not MODEL_PATH.exists():
        return None, None, None, DEFAULT_FEATURE_COLUMNS

    model = joblib.load(MODEL_PATH)
    scaler = joblib.load(SCALER_PATH) if SCALER_PATH.exists() else None
    encoders = joblib.load(ENCODERS_PATH) if ENCODERS_PATH.exists() else None

    if FEATURES_PATH.exists():
        with open(FEATURES_PATH, "r", encoding="utf-8") as f:
            feature_columns = json.load(f)
    else:
        feature_columns = DEFAULT_FEATURE_COLUMNS

    return model, scaler, encoders, feature_columns


def encode_categorical(col_name: str, value: str, encoders) -> int:
    if encoders is not None and col_name in encoders:
        return int(encoders[col_name].transform([value])[0])
    return int(DEFAULT_ENCODINGS[col_name][value])


st.markdown(
    """
    <div class="hero-card">
        <div class="hero-title">💳 Credit Risk Detection</div>
        <p class="hero-sub">
            Instant loan default risk assessment powered by your tuned XGBoost classifier.
        </p>
    </div>
    """,
    unsafe_allow_html=True,
)

model, scaler, encoders, feature_columns = load_artifacts()

with st.sidebar:
    st.header("Quick Presets")
    selected_preset = st.selectbox(
        "Load a sample applicant",
        options=list(PRESETS.keys()),
        index=0,
    )
    st.divider()
    st.subheader("Model Overview")
    st.caption("Algorithm: XGBoost Classifier")
    st.caption("Features: 11 applicant & loan attributes")
    st.caption("Validation Accuracy: 93.86% | F1: 0.84")

if model is None:
    st.error(
        "`credit_risk_model.pkl` was not found in this folder. "
        "Make sure `credit_risk_model.pkl` is placed next to `app.py`."
    )
    st.stop()

preset = PRESETS[selected_preset] or {
    "person_age": 25,
    "person_income": 60000,
    "person_home_ownership": "RENT",
    "person_emp_length": 4.0,
    "loan_intent": "PERSONAL",
    "loan_grade": "B",
    "loan_amnt": 10000,
    "loan_int_rate": 11.0,
    "cb_person_default_on_file": "N",
    "cb_person_cred_hist_length": 3,
}

home_options = ["MORTGAGE", "OTHER", "OWN", "RENT"]
intent_options = [
    "DEBTCONSOLIDATION",
    "EDUCATION",
    "HOMEIMPROVEMENT",
    "MEDICAL",
    "PERSONAL",
    "VENTURE",
]
grade_options = ["A", "B", "C", "D", "E", "F", "G"]
default_options = ["N", "Y"]

with st.form("credit_risk_form"):
    left_col, right_col = st.columns(2, gap="large")

    with left_col:
        st.markdown('<div class="section-card"><div class="section-title">👤 Applicant Profile</div>', unsafe_allow_html=True)
        person_age = st.number_input(
            "Age", min_value=18, max_value=100, value=int(preset["person_age"]), step=1
        )
        person_income = st.number_input(
            "Annual Income ($)",
            min_value=1000,
            max_value=10_000_000,
            value=int(preset["person_income"]),
            step=1000,
        )
        person_home_ownership = st.selectbox(
            "Home Ownership",
            options=home_options,
            index=home_options.index(preset["person_home_ownership"]),
        )
        person_emp_length = st.number_input(
            "Employment Length (years)",
            min_value=0.0,
            max_value=60.0,
            value=float(preset["person_emp_length"]),
            step=0.5,
        )
        cb_person_default_on_file = st.selectbox(
            "Historical Default on File",
            options=default_options,
            index=default_options.index(preset["cb_person_default_on_file"]),
        )
        cb_person_cred_hist_length = st.number_input(
            "Credit History Length (years)",
            min_value=0,
            max_value=50,
            value=int(preset["cb_person_cred_hist_length"]),
            step=1,
        )
        st.markdown("</div>", unsafe_allow_html=True)

    with right_col:
        st.markdown('<div class="section-card"><div class="section-title">🏦 Loan Details</div>', unsafe_allow_html=True)
        loan_intent = st.selectbox(
            "Loan Intent",
            options=intent_options,
            index=intent_options.index(preset["loan_intent"]),
        )
        loan_grade = st.selectbox(
            "Loan Grade",
            options=grade_options,
            index=grade_options.index(preset["loan_grade"]),
        )
        loan_amnt = st.number_input(
            "Loan Amount ($)",
            min_value=500,
            max_value=500_000,
            value=int(preset["loan_amnt"]),
            step=500,
        )
        loan_int_rate = st.number_input(
            "Interest Rate (%)",
            min_value=1.0,
            max_value=40.0,
            value=float(preset["loan_int_rate"]),
            step=0.1,
        )
        loan_percent_income = round(loan_amnt / person_income, 4)
        st.markdown(
            f'<div class="ratio-pill">Loan-to-Income Ratio: {loan_percent_income:.2%}</div>',
            unsafe_allow_html=True,
        )
        st.markdown("</div>", unsafe_allow_html=True)

    submitted = st.form_submit_button(
        "Analyze Credit Risk", type="primary", use_container_width=True
    )

if submitted:
    row = {
        "person_age": int(person_age),
        "person_income": int(person_income),
        "person_home_ownership": encode_categorical(
            "person_home_ownership", person_home_ownership, encoders
        ),
        "person_emp_length": float(person_emp_length),
        "loan_intent": encode_categorical("loan_intent", loan_intent, encoders),
        "loan_grade": encode_categorical("loan_grade", loan_grade, encoders),
        "loan_amnt": int(loan_amnt),
        "loan_int_rate": float(loan_int_rate),
        "loan_percent_income": float(loan_percent_income),
        "cb_person_default_on_file": encode_categorical(
            "cb_person_default_on_file", cb_person_default_on_file, encoders
        ),
        "cb_person_cred_hist_length": int(cb_person_cred_hist_length),
    }

    input_df = pd.DataFrame([row])[feature_columns]

    # Note: In the training notebook, best_model (XGBClassifier) was fit on unscaled X_train.
    prediction = int(model.predict(input_df)[0])
    default_prob = float(model.predict_proba(input_df)[0][1])
    repay_prob = 1.0 - default_prob

    if prediction == 1:
        st.markdown(
            f"""
            <div class="result-card result-high">
                <span class="badge badge-high">High Risk · Default Predicted</span>
                <h3 style="margin:0.2rem 0 0.4rem 0;">Estimated Default Probability: {default_prob:.1%}</h3>
                <p style="margin:0;">This application shows elevated default risk based on income, loan grade, and credit history.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )
    else:
        st.markdown(
            f"""
            <div class="result-card result-low">
                <span class="badge badge-low">Low Risk · Non-Default Predicted</span>
                <h3 style="margin:0.2rem 0 0.4rem 0;">Estimated Default Probability: {default_prob:.1%}</h3>
                <p style="margin:0;">This application falls within low default risk thresholds.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.write("")
    m1, m2, m3 = st.columns(3)
    m1.metric("Default Risk", f"{default_prob:.1%}")
    m2.metric("Repayment Likelihood", f"{repay_prob:.1%}")
    m3.metric("Loan-to-Income", f"{loan_percent_income:.1%}")
    st.progress(min(max(default_prob, 0.0), 1.0))