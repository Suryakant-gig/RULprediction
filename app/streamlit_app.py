import os
import sys

# Fix imports
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(BASE_DIR)

import streamlit as st
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from tensorflow.keras.models import load_model
from sklearn.metrics import mean_absolute_error

from src.data_loader import load_to_dataframe
from src.preprocess import add_rul, normalize_features
from src.sequence import create_sequences


# -------------------------
# CONFIG
# -------------------------
st.set_page_config(page_title="Battery RUL Dashboard", layout="wide")

st.title("🔋 Battery RUL Prediction Dashboard")

# -------------------------
# LOAD MODEL
# -------------------------
model_path = os.path.join(BASE_DIR, "data", "processed", "outputs", "models", "rul_model.h5")
model = load_model(model_path, compile=False)

# -------------------------
# SIDEBAR
# -------------------------
st.sidebar.header("⚙️ Controls")

battery_option = st.sidebar.selectbox(
    "Select Battery",
    ["B0005", "B0006", "B0007"]
)

uploaded_file = st.sidebar.file_uploader("Or Upload .mat File", type=["mat"])

num_points = st.sidebar.slider("Visualization Range", 50, 1000, 200)

# -------------------------
# DATA LOADING
# -------------------------
if uploaded_file:
    data_path = uploaded_file
else:
    data_path = os.path.join(BASE_DIR, "data", "raw", f"{battery_option}.mat")

df = load_to_dataframe(data_path)
df = add_rul(df)
df, _ = normalize_features(df)

X, y = create_sequences(df, seq_length=20)

# -------------------------
# RUN PREDICTION
# -------------------------
if st.button("🚀 Run Prediction"):

    pred = model.predict(X).flatten()

    results = pd.DataFrame({
        "Actual RUL": y,
        "Predicted RUL": pred
    })

    results["Error"] = abs(results["Actual RUL"] - results["Predicted RUL"])

    # -------------------------
    # METRICS
    # -------------------------
    mae = mean_absolute_error(y, pred)
    rmse = np.sqrt(((y - pred) ** 2).mean())

    col1, col2, col3 = st.columns(3)

    col1.metric("MAE", f"{mae:.2f}")
    col2.metric("RMSE", f"{rmse:.2f}")

    # Battery Health Indicator
    latest_rul = pred[-1]
    max_rul = max(y)
    health = (latest_rul / max_rul) * 100

    col3.metric("Battery Health (%)", f"{health:.1f}%")

    st.divider()

    # -------------------------
    # TABS
    # -------------------------
    tab1, tab2, tab3, tab4 = st.tabs([
        "📈 Trends", "📉 Errors", "📊 Distribution", "📋 Data"
    ])

    with tab1:
        fig, ax = plt.subplots(figsize=(10, 4))
        ax.plot(y[:num_points], label="Actual", linewidth=2)
        ax.plot(pred[:num_points], label="Predicted", linestyle="--")
        ax.set_title("RUL Trend")
        ax.legend()
        ax.grid(True)
        st.pyplot(fig)

        # Degradation Curve
        st.subheader("Battery Degradation Curve")
        fig2, ax2 = plt.subplots()
        ax2.plot(df.groupby("cycle")["capacity"].mean())
        ax2.set_title("Capacity vs Cycle")
        st.pyplot(fig2)

    with tab2:
        fig, ax = plt.subplots(figsize=(10, 4))
        ax.plot(results["Error"][:num_points], color="red")
        ax.set_title("Prediction Error")
        ax.grid(True)
        st.pyplot(fig)

    with tab3:
        fig, ax = plt.subplots()
        ax.hist(results["Error"], bins=50)
        ax.set_title("Error Distribution")
        st.pyplot(fig)

        # Scatter
        fig2, ax2 = plt.subplots()
        ax2.scatter(y, pred, alpha=0.3)
        ax2.set_xlabel("Actual")
        ax2.set_ylabel("Predicted")
        ax2.set_title("Actual vs Predicted")
        st.pyplot(fig2)

    with tab4:
        st.dataframe(results.head(50))

        st.subheader("Top Errors")
        st.dataframe(results.sort_values("Error", ascending=False).head(10))