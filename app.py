
import streamlit as st
import pandas as pd
import joblib
import os

# ---------------- PAGE CONFIG ----------------

st.set_page_config(
    page_title="OncoScan | AI Breast Cancer Analysis",
    page_icon="🧬",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ---------------- CUSTOM CSS ----------------

st.markdown("""
<style>
    .stApp {
        background-color: #F5F8FC;
    }

    [data-testid="stSidebar"] {
        background-color: #10243A;
    }

    [data-testid="stSidebar"] * {
        color: white !important;
    }

    .main-title {
        font-size: 36px;
        font-weight: 750;
        color: #142D4E;
        margin-bottom: 5px;
    }

    .subtitle {
        color: #64748B;
        font-size: 15px;
        margin-bottom: 25px;
    }

    .info-card {
        background: white;
        padding: 22px;
        border-radius: 14px;
        border: 1px solid #E2E8F0;
        margin-bottom: 15px;
    }

    .card-label {
        color: #64748B;
        font-size: 14px;
    }

    .card-value {
        color: #142D4E;
        font-size: 27px;
        font-weight: 700;
    }

    .section-title {
        color: #142D4E;
        font-size: 22px;
        font-weight: 700;
    }

    div.stButton > button {
        background-color: #087E8B;
        color: white;
        border-radius: 9px;
        border: none;
        padding: 10px 22px;
        font-weight: 600;
        width: 100%;
    }

    div.stButton > button:hover {
        background-color: #06636D;
        color: white;
    }

    .disclaimer {
        background-color: #FFF7E6;
        padding: 15px;
        border-radius: 10px;
        border-left: 4px solid #E5A000;
        color: #654B12;
        font-size: 13px;
    }
</style>
""", unsafe_allow_html=True)

# ---------------- LOAD MODEL ----------------

@st.cache_resource
def load_model():
    model = joblib.load("models/best_model.pkl")
    features = joblib.load("models/feature_names.pkl")
    return model, features

@st.cache_data
def load_dataset():
    return pd.read_csv("dataset/breast_cancer.csv")

try:
    model, features = load_model()
    df = load_dataset()

except Exception as e:
    st.error("Unable to load the project files.")
    st.code(str(e))
    st.stop()

# ---------------- SIDEBAR ----------------

with st.sidebar:

    st.markdown("## 🧬 OncoScan AI")
    st.caption("BREAST CANCER ANALYSIS")

    st.divider()

    page = st.radio(
        "NAVIGATION",
        [
            "Dashboard",
            "AI Prediction",
            "Model Explainability",
            "About Project"
        ]
    )

    st.divider()

    st.markdown("### Project Information")
    st.caption("Machine Learning Based")
    st.caption("Educational Prototype")
    st.caption("Version 1.0")

# ---------------- DASHBOARD ----------------

if page == "Dashboard":

    st.markdown(
        '<div class="main-title">AI Healthcare Dashboard</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="subtitle">Breast Cancer Classification using Machine Learning</div>',
        unsafe_allow_html=True
    )

    st.info(
        "Welcome to OncoScan AI. Explore the project and "
        "demonstrate its machine learning predictions using sample data."
    )

    total_records = len(df)
    benign_count = (df["diagnosis"] == "B").sum()
    malignant_count = (df["diagnosis"] == "M").sum()

    c1, c2, c3 = st.columns(3)

    with c1:
        st.metric("Total Dataset Records", total_records)

    with c2:
        st.metric("Benign Records", int(benign_count))

    with c3:
        st.metric("Malignant Records", int(malignant_count))

    st.markdown("### Project Overview")

    left, right = st.columns([1.2, 1])

    with left:
        st.markdown("""
        <div class="info-card">
        <h3 style="color:#142D4E;">About OncoScan AI</h3>
        <p style="color:#64748B;">
        OncoScan AI is a machine learning educational project
        that analyses tumour measurement features and demonstrates
        classification into benign and malignant categories.
        </p>
        <p style="color:#087E8B;">
        <b>Technology:</b> Python, Scikit-learn, Pandas and Streamlit
        </p>
        </div>
        """, unsafe_allow_html=True)

    with right:
        st.markdown("""
        <div class="info-card">
        <h3 style="color:#142D4E;">How it works</h3>
        <p style="color:#64748B;">
        01. Input tumour measurements<br><br>
        02. Process features using the trained pipeline<br><br>
        03. Generate a machine learning prediction<br><br>
        04. Display the estimated class probabilities
        </p>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("### Dataset Distribution")

    distribution = pd.DataFrame({
        "Diagnosis": ["Benign", "Malignant"],
        "Records": [int(benign_count), int(malignant_count)]
    })

    st.bar_chart(
        distribution.set_index("Diagnosis")
    )

    st.markdown("""
    <div class="disclaimer">
    <b>Important:</b> This is an educational machine learning
    prototype. It is not clinically validated and must not be
    used to diagnose or make medical decisions.
    </div>
    """, unsafe_allow_html=True)

# ---------------- AI PREDICTION ----------------

elif page == "AI Prediction":

    st.markdown(
        '<div class="main-title">AI Prediction Centre</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="subtitle">Explore model predictions using dataset examples or demonstration inputs.</div>',
        unsafe_allow_html=True
    )

    st.warning(
        "This application is for educational demonstrations only. "
        "It is not a patient diagnostic tool."
    )

    tab1, tab2 = st.tabs([
        "📊 Dataset Demo",
        "✍️ Manual Demo Input"
    ])

    # -------- DATASET DEMO --------

    with tab1:

        st.markdown("### Explore a Sample Record")

        st.caption(
            "Select an existing record from the Kaggle dataset. "
            "These are dataset examples, not live patient records."
        )

        case_type = st.selectbox(
            "Select sample category",
            ["Benign", "Malignant"]
        )

        label = "B" if case_type == "Benign" else "M"

        sample_data = df[df["diagnosis"] == label]

        sample_index = st.selectbox(
            "Select sample record",
            sample_data.index.tolist()[:100],
            format_func=lambda x: f"Dataset Record #{x + 1}"
        )

        sample_row = sample_data.loc[sample_index]

        with st.form("sample_form"):

            st.markdown("#### Tumour Measurement Features")

            values = {}

            col1, col2 = st.columns(2)

            for i, feature in enumerate(features):

                with col1 if i % 2 == 0 else col2:

                    values[feature] = st.number_input(
                        feature.replace("_", " ").title(),
                        value=float(sample_row[feature]),
                        format="%.4f",
                        key=f"sample_{feature}"
                    )

            submitted = st.form_submit_button(
                "Analyse Sample Record"
            )

        if submitted:

            input_data = pd.DataFrame(
                [values],
                columns=features
            )

            prediction = model.predict(input_data)[0]
            probabilities = model.predict_proba(input_data)[0]

            st.divider()
            st.markdown("### Prediction Results")

            r1, r2 = st.columns(2)

            with r1:
                if prediction == 1:
                    st.error("Model Output: Malignant")
                else:
                    st.success("Model Output: Benign")

            with r2:
                st.metric(
                    "Malignant Probability",
                    f"{probabilities[1] * 100:.2f}%"
                )

            probability_df = pd.DataFrame({
                "Category": ["Benign", "Malignant"],
                "Estimated Probability (%)": [
                    probabilities[0] * 100,
                    probabilities[1] * 100
                ]
            })

            st.markdown("#### Probability Distribution")

            st.bar_chart(
                probability_df.set_index("Category")
            )

            st.caption(
                "These probabilities represent the model's output, "
                "not a clinically validated assessment."
            )

    # -------- MANUAL DEMO INPUT --------

    with tab2:

        st.markdown("### Enter Demonstration Measurements")

        st.caption(
            "This mode is intended for testing with known dataset "
            "measurements, not for entering real patient measurements."
        )

        values = {}

        with st.form("manual_form"):

            col1, col2 = st.columns(2)

            for i, feature in enumerate(features):

                default_value = float(df[feature].median())

                with col1 if i % 2 == 0 else col2:

                    values[feature] = st.number_input(
                        feature.replace("_", " ").title(),
                        min_value=0.0,
                        value=default_value,
                        step=0.01,
                        format="%.4f",
                        key=f"manual_{feature}"
                    )

            submitted = st.form_submit_button(
                "Generate Demonstration Prediction"
            )

        if submitted:

            input_data = pd.DataFrame(
                [values],
                columns=features
            )

            prediction = model.predict(input_data)[0]
            probabilities = model.predict_proba(input_data)[0]

            st.divider()
            st.markdown("### Prediction Results")

            if prediction == 1:
                st.error("Model Output: Malignant")
            else:
                st.success("Model Output: Benign")

            st.metric(
                "Benign Probability",
                f"{probabilities[0] * 100:.2f}%"
            )

            st.metric(
                "Malignant Probability",
                f"{probabilities[1] * 100:.2f}%"
            )

            st.bar_chart(
                pd.DataFrame({
                    "Estimated Probability (%)": [
                        probabilities[0] * 100,
                        probabilities[1] * 100
                    ]
                }, index=["Benign", "Malignant"])
            )

# ---------------- MODEL EXPLAINABILITY ----------------

elif page == "Model Explainability":

    st.markdown(
        '<div class="main-title">Model Explainability</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="subtitle">Understanding how the ML model makes predictions</div>',
        unsafe_allow_html=True
    )

    st.info(
        "SHAP explains how input features influence the model's "
        "predicted malignant-class probability."
    )

    st.markdown("### Global Feature Importance")

    if os.path.exists("graphs/shap_feature_importance.png"):
        st.image(
            "graphs/shap_feature_importance.png",
            use_container_width=True
        )
    else:
        st.warning("SHAP feature importance graph not found.")

    st.markdown("### SHAP Summary Plot")

    if os.path.exists("graphs/shap_summary.png"):
        st.image(
            "graphs/shap_summary.png",
            use_container_width=True
        )
    else:
        st.warning("SHAP summary graph not found.")

    st.caption(
        "These visualisations describe model behaviour on the "
        "selected dataset sample. They are not clinical explanations."
    )
    
# ---------------- ABOUT PROJECT ----------------

elif page == "About Project":

    st.markdown(
        '<div class="main-title">About OncoScan AI</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="subtitle">Project details and technical information</div>',
        unsafe_allow_html=True
    )

    st.markdown("### Project Description")

    st.write(
        "OncoScan AI demonstrates a supervised machine learning "
        "approach to classifying breast tumour measurement records "
        "into benign and malignant categories."
    )

    st.markdown("### Technology Stack")

    tech = pd.DataFrame({
        "Technology": [
            "Python",
            "Pandas",
            "Scikit-learn",
            "Streamlit",
            "Joblib"
        ],
        "Purpose": [
            "Programming language",
            "Data analysis",
            "Machine learning",
            "Web interface",
            "Model persistence"
        ]
    })

    st.dataframe(tech, hide_index=True, use_container_width=True)

    st.markdown("### Model Input Features")

    st.dataframe(
        pd.DataFrame({"Features": features}),
        hide_index=True,
        use_container_width=True
    )

    st.markdown("### Dataset Information")

    st.write(
        "Source: Enhanced Breast Cancer Diagnostic Dataset, Kaggle."
    )

    st.markdown("""
    <div class="disclaimer">
    This project is an academic demonstration and is not intended
    for clinical diagnosis, treatment, or medical decision-making.
    </div>
    """, unsafe_allow_html=True)

# ---------------- FOOTER ----------------

st.divider()

st.markdown(
    """
    <p style="text-align:center;color:#94A3B8;font-size:12px;">
    ONCOSCAN AI | Machine Learning Healthcare Project |
    Educational Prototype
    </p>
    """,
    unsafe_allow_html=True
)
