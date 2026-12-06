import streamlit as st
import joblib
import json
import pandas as pd
import numpy as np
import shap
import matplotlib.pyplot as plt

# ===================== Page Configuration =====================
st.set_page_config(
    page_title="Fatty Liver Risk Prediction Tool",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.title("CatBoost-based Fatty Liver Risk Prediction Model for Psoriasis Patients")
st.caption("⚠️ This tool is for research reference only and does not constitute clinical diagnostic advice.")
st.markdown("---")

# ===================== Load Model & Resources =====================
@st.cache_resource(show_spinner="Loading model resources...")
def load_all_resources():
    try:
        from sklearn.impute import SimpleImputer
        if not hasattr(SimpleImputer, '_fill_dtype'):
            SimpleImputer._fill_dtype = None
        # 1. Load core model pipeline (final_pipeline.pkl)
        pipeline = joblib.load("final_pipeline.pkl")

        # 2. Load model metadata (model_meta.json)
        with open("model_meta.json", "r", encoding="utf-8") as f:
            meta = json.load(f)
        # 修正特征顺序，与csv文件完全一致
        feature_names = meta.get("feature_names", ["age", "sex", "bmi", "tg", "pasi"])
        locked_threshold = meta.get("locked_threshold", 0.566)
        model_version = meta.get("version", "v1.0")

        # 3. Load SHAP background dataset (shap_background.csv)
        shap_bg = pd.read_csv("shap_background.csv")
        # Align column order with training features
        shap_bg = shap_bg[feature_names]

        # ========== 核心修复：封装预测函数，解决numpy数组与pipeline格式不兼容 ==========
        def predict_proba_wrapper(X):
            # SHAP传入的numpy数组，先转回带列名的DataFrame，再输入流水线
            X_df = pd.DataFrame(X, columns=feature_names)
            return pipeline.predict_proba(X_df)[:, 1]

        # Initialize SHAP explainer
        explainer = shap.KernelExplainer(predict_proba_wrapper, shap_bg)

        return pipeline, feature_names, locked_threshold, model_version, explainer

    except Exception as e:
        st.error(f"Failed to load resources. Please check if all files are provided: {str(e)}")
        st.stop()

pipeline, feature_names, locked_threshold, model_version, explainer = load_all_resources()

# ===================== Sidebar: Model Information =====================
with st.sidebar:
    st.header("Model Information")
    st.markdown("---")
    st.info(f"""
    - **Version**: {model_version}
    - **Locked threshold**: {locked_threshold:.3f}
    - **Feature count**: {len(feature_names)}
    """)
    st.markdown("---")
    st.caption("Input template: new_case_template.csv")

# ===================== Single Sample Prediction + SHAP Explanation =====================
st.subheader("📋 Patient Characteristic Input")

# Two-column layout for input form
col_left, col_right = st.columns(2)

with col_left:
    age = st.number_input("Age (years)", min_value=18, max_value=90, value=45, step=1)
    sex_text = st.selectbox("Sex", options=["Male", "Female"], index=0)
    bmi = st.number_input("BMI (kg/m²)", min_value=15.0, max_value=50.0, value=28.98, step=0.1)

with col_right:
    tg = st.number_input("Triglyceride (TG, mmol/L)", min_value=0.3, max_value=20.0, value=4.16, step=0.01)
    pasi = st.number_input("PASI Score", min_value=0.0, max_value=72.0, value=16.0, step=0.1)

# Encode sex variable
sex = 1 if sex_text == "Male" else 0

# Construct input dataframe, strictly following training feature order
input_dict = {
    "age": age,
    "sex": sex,
    "bmi": bmi,
    "tg": tg,
    "pasi": pasi
}
input_df = pd.DataFrame([input_dict])[feature_names]

# Prediction button
if st.button("🔍 Run Prediction", type="primary", use_container_width=True):
    # 1. Calculate predicted probability
    prob = pipeline.predict_proba(input_df)[0][1]
    is_high_risk = prob >= locked_threshold
    risk_label = "High Risk" if is_high_risk else "Low Risk"
    risk_color = "#ff4b4b" if is_high_risk else "#2ecc71"

    # 2. Display core results
    st.markdown("### 📊 Prediction Results")
    c1, c2, c3 = st.columns(3)
    c1.metric("Fatty Liver Probability", f"{prob:.1%}")
    c2.metric("Risk Stratification", risk_label)
    c3.metric("Decision Threshold", f"{locked_threshold:.3f}")

    st.markdown("---")

    # 3. SHAP individual waterfall plot
    st.subheader("🧬 Individual Feature Contribution (SHAP)")
    with st.spinner("Calculating feature contributions, takes 3-5 seconds..."):
        shap_vals = explainer.shap_values(input_df)

        fig, ax = plt.subplots(figsize=(10, 5))
        shap.waterfall_plot(
            shap.Explanation(
                values=shap_vals[0],
                base_values=explainer.expected_value,
                data=input_df.iloc[0],
                feature_names=feature_names
            ),
            max_display=10,
            show=False
        )
        plt.tight_layout()
        st.pyplot(fig)
        plt.close()

    st.caption("Red bars increase disease risk; blue bars reduce disease risk; bar length indicates the magnitude of contribution.")
