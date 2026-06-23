"""
Streamlit Churn Prediction App
"""
import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import os
import sys

# Add project root to path so src imports work
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__))))

from src.predict import get_predictor

st.set_page_config(page_title="Churn Prediction", page_icon="📉", layout="wide")

# Theming to match our project aesthetic
plt.rcParams.update({
    'figure.facecolor': '#0f1117', 'axes.facecolor': '#1a1d27',
    'axes.edgecolor': '#2d3250',   'axes.labelcolor': '#e0e0e0',
    'xtick.color': '#a0a0a0',      'ytick.color': '#a0a0a0',
    'text.color': '#e0e0e0',       'grid.color': '#2d3250',
    'grid.alpha': 0.5,             'legend.facecolor': '#1a1d27',
    'legend.edgecolor': '#2d3250', 'font.size': 10,
})

st.title("Customer Churn Prediction Demo")
st.markdown("Enter customer details in the sidebar to get a live churn probability and explanation.")

@st.cache_resource
def load_predictor():
    return get_predictor()

predictor = load_predictor()

# --- Sidebar Inputs ---
st.sidebar.header("Customer Profile")

# These inputs map to the raw dataset features before preprocessing
gender = st.sidebar.selectbox("Gender", ["Male", "Female"])
senior = st.sidebar.selectbox("Senior Citizen", [0, 1])
partner = st.sidebar.selectbox("Partner", ["Yes", "No"])
dependents = st.sidebar.selectbox("Dependents", ["Yes", "No"])
tenure = st.sidebar.slider("Tenure (months)", 0, 72, 12)

phone = st.sidebar.selectbox("Phone Service", ["Yes", "No"])
multiple_lines = st.sidebar.selectbox("Multiple Lines", ["No", "Yes", "No phone service"])

internet = st.sidebar.selectbox("Internet Service", ["Fiber optic", "DSL", "No"])

online_security = st.sidebar.selectbox("Online Security", ["No", "Yes", "No internet service"])
online_backup = st.sidebar.selectbox("Online Backup", ["No", "Yes", "No internet service"])
device_protection = st.sidebar.selectbox("Device Protection", ["No", "Yes", "No internet service"])
tech_support = st.sidebar.selectbox("Tech Support", ["No", "Yes", "No internet service"])
streaming_tv = st.sidebar.selectbox("Streaming TV", ["No", "Yes", "No internet service"])
streaming_movies = st.sidebar.selectbox("Streaming Movies", ["No", "Yes", "No internet service"])

contract = st.sidebar.selectbox("Contract", ["Month-to-month", "One year", "Two year"])
paperless = st.sidebar.selectbox("Paperless Billing", ["Yes", "No"])
payment_method = st.sidebar.selectbox("Payment Method", [
    "Electronic check", "Mailed check", "Bank transfer (automatic)", "Credit card (automatic)"
])

monthly_charges = st.sidebar.number_input("Monthly Charges ($)", 18.0, 120.0, 70.0)
total_charges = st.sidebar.number_input("Total Charges ($)", 18.0, 9000.0, float(monthly_charges * max(1, tenure)))

# --- Create input dataframe ---
input_dict = {
    "customerID": "demo-user",
    "gender": gender,
    "SeniorCitizen": senior,
    "Partner": partner,
    "Dependents": dependents,
    "tenure": tenure,
    "PhoneService": phone,
    "MultipleLines": multiple_lines,
    "InternetService": internet,
    "OnlineSecurity": online_security,
    "OnlineBackup": online_backup,
    "DeviceProtection": device_protection,
    "TechSupport": tech_support,
    "StreamingTV": streaming_tv,
    "StreamingMovies": streaming_movies,
    "Contract": contract,
    "PaperlessBilling": paperless,
    "PaymentMethod": payment_method,
    "MonthlyCharges": monthly_charges,
    "TotalCharges": total_charges
}

raw_df = pd.DataFrame([input_dict])

# Run prediction
prob, is_churn, sv, base, proc_df = predictor.predict(raw_df)

col1, col2 = st.columns([1, 1])

with col1:
    st.subheader("Prediction")
    
    # Render probability as a progress bar or gauge-like element using metrics
    risk_level = "High" if prob >= 0.6 else ("Medium" if prob >= 0.3 else "Low")
    risk_color = "red" if risk_level == "High" else ("orange" if risk_level == "Medium" else "green")
    
    st.markdown(f"### Churn Probability: <span style='color:{risk_color}'>{prob*100:.1f}%</span>", unsafe_allow_html=True)
    st.progress(prob)
    
    threshold = predictor.ens_cfg['threshold']
    st.markdown(f"**Risk Level:** {risk_level} (Threshold is {threshold*100:.1f}%)")
    
    if is_churn:
        st.error("⚠️ This customer is at risk of churning! Consider offering an incentive or checking in on their satisfaction.")
    else:
        st.success("✅ This customer looks safe. Retention efforts might be better spent elsewhere.")
        
    st.markdown("### Raw Inputs")
    st.dataframe(raw_df.drop('customerID', axis=1).T, use_container_width=True)

with col2:
    st.subheader("Why? (Top Feature Impacts)")
    
    # Create an inline horizontal bar chart of the top SHAP values
    top_n = 5
    order = np.argsort(np.abs(sv))[::-1][:top_n][::-1]
    
    vals = sv[order]
    names = [predictor.feature_names[i] for i in order]
    feat_vals = proc_df.iloc[0, order].values
    
    fig, ax = plt.subplots(figsize=(6, 4))
    fig.patch.set_facecolor('#0f1117')
    
    bar_colors = ['#f87171' if v > 0 else '#34d399' for v in vals]
    ax.barh(range(top_n), vals, color=bar_colors, height=0.6)
    
    # Add labels
    y_labels = []
    for n, v in zip(names, feat_vals):
        n_short = n.replace("PaymentMethod_", "").replace("InternetService_", "")
        y_labels.append(f"{n_short}\nval={v:.2f}")
        
    ax.set_yticks(range(top_n))
    ax.set_yticklabels(y_labels, fontsize=9)
    ax.axvline(0, color='#aaa', lw=1)
    ax.set_xlabel('SHAP value (Push towards Churn ->)')
    ax.set_title('Top 5 Drivers for this Prediction', color='white')
    ax.grid(True, axis='x', alpha=0.2)
    
    st.pyplot(fig)
    
    st.markdown("""
    **How to read this chart:**
    * 🔴 **Red bars** (right) push the probability *higher* (more likely to churn).
    * 🟢 **Green bars** (left) push the probability *lower* (less likely to churn).
    * The size of the bar shows how much impact that specific feature has compared to an "average" customer.
    """)
