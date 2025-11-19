
import streamlit as st
import pandas as pd
import numpy as np
import joblib
import os

st.set_page_config(page_title="EV Battery Health Predictor", layout="centered")

st.title("EV Battery Health Predictor ⚡🔋")
st.write("Estimate EV battery health (%) from telemetry. You can enter values manually or upload a CSV with columns: mileage_km, avg_temp_c, charge_cycles, fast_charges_pct, avg_soc_pct")

MODEL_PATH = os.path.join(os.path.dirname(__file__), "..", "model", "battery_health_model.pkl")

@st.cache_resource
def load_model(path=MODEL_PATH):
    path = os.path.normpath(path)
    if not os.path.exists(path):
        st.error(f"Model not found at {path}. Train the model first or provide the file.")
        return None
    return joblib.load(path)

model = load_model()

def predict_df(df):
    # expected columns
    expected = ['mileage_km','avg_temp_c','charge_cycles','fast_charges_pct','avg_soc_pct']
    missing = [c for c in expected if c not in df.columns]
    if missing:
        st.error(f"Uploaded data is missing columns: {missing}")
        return None
    X = df[expected].astype(float)
    if model is None:
        return None
    preds = model.predict(X)
    return preds

st.header("Manual input")
col1, col2, col3 = st.columns(3)
with col1:
    mileage = st.number_input("Mileage (km)", min_value=0.0, value=20000.0, step=100.0)
    avg_temp = st.number_input("Avg ambient temp (°C)", value=25.0, step=0.5)
with col2:
    charge_cycles = st.number_input("Charge cycles", min_value=0, value=300, step=1)
    fast_pct = st.number_input("Pct fast charges (%)", min_value=0.0, max_value=100.0, value=10.0, step=1.0)
with col3:
    avg_soc = st.number_input("Avg SOC (%)", min_value=0.0, max_value=100.0, value=80.0, step=1.0)

if st.button("Predict from manual input"):
    df_in = pd.DataFrame([{
        'mileage_km': mileage,
        'avg_temp_c': avg_temp,
        'charge_cycles': charge_cycles,
        'fast_charges_pct': fast_pct,
        'avg_soc_pct': avg_soc
    }])
    preds = predict_df(df_in)
    if preds is not None:
        bh = float(preds[0])
        st.success(f"Predicted battery health: {bh:.2f} %")
        st.caption("This is a model estimate — treat as indicative, not authoritative.")

st.markdown("---")
st.header("Batch prediction (CSV upload)")
uploaded = st.file_uploader("Upload CSV with columns: mileage_km, avg_temp_c, charge_cycles, fast_charges_pct, avg_soc_pct", type=['csv'])
if uploaded is not None:
    try:
        df = pd.read_csv(uploaded)
        st.write("Preview:")
        st.dataframe(df.head())
        preds = predict_df(df)
        if preds is not None:
            df['pred_battery_health_pct'] = np.round(preds, 2)
            st.success("Predictions added to dataframe (column: pred_battery_health_pct)")
            st.dataframe(df.head(20))
            # Provide a download link
            csv = df.to_csv(index=False).encode('utf-8')
            st.download_button("Download predictions CSV", csv, "predictions.csv", "text/csv")
    except Exception as e:
        st.error(f"Error reading uploaded file: {e}")

st.markdown("---")
st.header("Notes")
st.write("""
- The underlying model is a demo RandomForest trained on a synthetic dataset.
- If you want natural-language summaries using OpenAI, set the environment variable OPENAI_API_KEY before running this app. The app will then provide a short explanation for each prediction.
""")
