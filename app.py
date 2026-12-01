from datetime import datetime, timedelta
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent
MODEL_PATH = ROOT / "models" / "section_xgboost.pkl"
FEATURES_PATH = ROOT / "models" / "xgboost_features.pkl"

st.set_page_config(page_title="RailETA | Gati-Setu", page_icon="🚆", layout="centered")
st.title("🚆 RailETA — Gati-Setu")
st.caption("Prototype: next-section running-time prediction")

st.warning(
    "This demo uses a historical XGBoost model. It is not connected to live "
    "Indian Railways GPS, signal, weather, or control-room feeds."
)

@st.cache_resource
def load_artifacts():
    model = joblib.load(MODEL_PATH)
    features = joblib.load(FEATURES_PATH)
    return model, features

if not MODEL_PATH.exists() or not FEATURES_PATH.exists():
    st.error("Model artifacts are missing. Expected models/section_xgboost.pkl and models/xgboost_features.pkl.")
    st.stop()

try:
    model, feature_columns = load_artifacts()
except Exception as exc:
    st.error(f"Could not load model artifacts: {exc}")
    st.stop()

st.subheader("Enter current section information")
with st.form("prediction_form"):
    col1, col2 = st.columns(2)
    with col1:
        distance = st.number_input("Section distance (km)", min_value=0.1, value=25.0, step=0.5)
        scheduled = st.number_input("Scheduled section time (minutes)", min_value=1.0, value=30.0, step=1.0)
        arrival_delay = st.number_input("Current arrival delay (minutes)", value=0.0, step=1.0)
        departure_delay = st.number_input("Current departure delay (minutes)", value=0.0, step=1.0)
        previous_arrival_delay = st.number_input("Previous station arrival delay (minutes)", value=0.0, step=1.0)
    with col2:
        previous_departure_delay = st.number_input("Previous station departure delay (minutes)", value=0.0, step=1.0)
        journey_date = st.date_input("Journey date", value=datetime.now().date())
        departure_hour = st.number_input("Scheduled departure hour (0–23)", min_value=0, max_value=23, value=10)
        actual_departure = st.time_input("Actual departure time (optional)", value=datetime.now().time().replace(second=0, microsecond=0))
    submitted = st.form_submit_button("Predict next-section running time", type="primary")

if submitted:
    row = {
        "section_distance_km": distance,
        "scheduled_section_minutes": scheduled,
        "arr_delay": arrival_delay,
        "dep_delay": departure_delay,
        "previous_arr_delay": previous_arrival_delay,
        "previous_dep_delay": previous_departure_delay,
        "month": journey_date.month,
        "day_of_week": journey_date.weekday(),
        "departure_hour": int(departure_hour),
        "is_weekend": int(journey_date.weekday() >= 5),
    }
    frame = pd.DataFrame([[row[name] for name in feature_columns]], columns=feature_columns)
    try:
        prediction = float(model.predict(frame)[0])
        if not pd.notna(prediction):
            raise ValueError("Model returned a non-finite prediction.")
        prediction = max(0.0, prediction)
        st.success(f"Predicted section running time: **{prediction:.1f} minutes**")
        departure_dt = datetime.combine(journey_date, actual_departure)
        arrival_dt = departure_dt + timedelta(minutes=prediction)
        st.metric("Estimated next-station arrival", arrival_dt.strftime("%Y-%m-%d %H:%M"))
        st.caption("This is a single-section estimate from the supplied XGBoost model, not a complete route ETA or a live operational prediction.")
    except Exception as exc:
        st.error(f"Prediction failed: {exc}")
