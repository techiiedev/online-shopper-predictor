import streamlit as st
import pandas as pd
import joblib
import json

# 1. Page Configuration
st.set_page_config(
    page_title="Online Shopper Purchase Predictor",
    page_icon="🛒",
    layout="wide"
)

# 2. Load Saved Pipeline & Metadata (Cached for speed)
@st.cache_resource
def load_assets():
    pipeline = joblib.load("shopper_intent_pipeline.joblib")
    with open("model_metadata.json", "r") as f:
        metadata = json.load(f)
    return pipeline, metadata

pipeline, metadata = load_assets()

# 3. Header
st.title("🛒 Online Shopper Purchase Intent Predictor")
st.markdown("Predict whether an e-commerce visitor will complete a purchase using a **Pruned Decision Tree Pipeline** (`ROC-AUC: 0.908`).")

# 4. Create Tabs: Live Predictor vs. EDA & Model Report
tab1, tab2 = st.tabs(["🔮 Live Purchase Predictor", "📊 EDA & Model Performance"])

with tab1:
    st.subheader("Enter Session & Visitor Details")
    
    with st.form("prediction_form"):
        col1, col2, col3 = st.columns(3)
        
        with col1:
            st.markdown("**Page Activity**")
            admin_pages = st.number_input("Administrative Pages", min_value=0, max_value=50, value=2)
            admin_dur = st.number_input("Administrative Duration (sec)", min_value=0.0, value=45.0)
            info_pages = st.number_input("Informational Pages", min_value=0, max_value=50, value=0)
            info_dur = st.number_input("Informational Duration (sec)", min_value=0.0, value=0.0)
            prod_pages = st.number_input("Product Related Pages", min_value=0, max_value=500, value=18)
            prod_dur = st.number_input("Product Related Duration (sec)", min_value=0.0, value=620.5)

        with col2:
            st.markdown("**Engagement & Value Metrics**")
            page_values = st.number_input("Page Values ($)", min_value=0.0, value=24.5, help="Average value of pages visited before transaction")
            bounce_rates = st.slider("Bounce Rate", min_value=0.0, max_value=0.20, value=0.01, step=0.005)
            exit_rates = st.slider("Exit Rate", min_value=0.0, max_value=0.20, value=0.02, step=0.005)
            special_day = st.slider("Special Day Closeness", min_value=0.0, max_value=1.0, value=0.0, step=0.1)

        with col3:
            st.markdown("**Visitor & Technical Context**")
            visitor_type = st.selectbox("Visitor Type", metadata["categorical_options"]["VisitorType"])
            month = st.selectbox("Month", metadata["categorical_options"]["Month"], index=8)  # Default Nov
            weekend = st.checkbox("Weekend Session?", value=True)
            os_type = st.selectbox("Operating System ID", metadata["categorical_options"]["OperatingSystems"])
            browser = st.selectbox("Browser ID", metadata["categorical_options"]["Browser"])
            region = st.selectbox("Region ID", metadata["categorical_options"]["Region"])
            traffic_type = st.selectbox("Traffic Type ID", metadata["categorical_options"]["TrafficType"])

        submitted = st.form_submit_button("Predict Purchase Intent", use_container_width=True)

    if submitted:
        # Build single-row DataFrame matching exact training columns
        input_data = pd.DataFrame([{
            "Administrative": admin_pages,
            "Administrative_Duration": admin_dur,
            "Informational": info_pages,
            "Informational_Duration": info_dur,
            "ProductRelated": prod_pages,
            "ProductRelated_Duration": prod_dur,
            "BounceRates": bounce_rates,
            "ExitRates": exit_rates,
            "PageValues": page_values,
            "SpecialDay": special_day,
            "Month": month,
            "OperatingSystems": os_type,
            "Browser": browser,
            "Region": region,
            "TrafficType": traffic_type,
            "VisitorType": visitor_type,
            "Weekend": int(weekend)
        }])

        # Predict using saved Pipeline
        prediction = int(pipeline.predict(input_data)[0])
        probability = float(pipeline.predict_proba(input_data)[0, 1])

        st.divider()
        res_col1, res_col2 = st.columns(2)
        with res_col1:
            if prediction == 1:
                st.success("### ✅ High Purchase Intent (Will Buy)")
            else:
                st.warning("### ❌ Low Purchase Intent (No Purchase)")
        with res_col2:
            st.metric(label="Estimated Purchase Probability", value=f"{probability * 100:.2f}%")
            st.progress(probability)

with tab2:
    st.subheader("Exploratory Data Analysis & Pruning Impact")
    st.markdown("- **Unpruned Tree:** 100% Train Accuracy vs. 86.2% Test Accuracy (`ROC-AUC: 0.733`) — Overfitted.")
    st.markdown("- **Pruned Tree (`GridSearchCV`):** Balanced generalization (`ROC-AUC: 0.908`, `CV F1: 0.648`).")
    
    # Display saved charts if placed in assets/ folder
    try:
        st.image("assets/eda_overview_charts.png", caption="Exploratory Data Analysis Overview")
        st.image("assets/before_vs_after_pruning.png", caption="Before vs. After Pruning Comparison")
    except Exception:
        st.info("Place your saved PNG charts inside an `assets/` folder to display them here.")
