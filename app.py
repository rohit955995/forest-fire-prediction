
import streamlit as st
import pandas as pd
import numpy as np
import joblib
from pathlib import Path

# ---------------- PAGE CONFIG ----------------
st.set_page_config(
    page_title="Forest Fire Prediction",
    page_icon="🔥",
    layout="wide"
)

# ---------------- LOAD MODEL ----------------
MODEL_PATH = Path(__file__).parent / "models" / "forest_fire_model.pkl"

@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)

try:
    model = load_model()
except Exception as e:
    st.error(f"Could not load model: {e}")
    st.stop()

# ---------------- HEADER ----------------
st.title("🔥 Forest Fire Burned-Area Prediction")
st.write(
    "Estimate the burned area using weather and environmental conditions."
)

st.info(
    "Educational ML demonstration only. This model is not suitable "
    "for emergency response or operational fire-risk decisions."
)

# ---------------- INPUT FORM ----------------
st.subheader("Enter Environmental Conditions")

col1, col2 = st.columns(2)

with st.form("fire_prediction_form"):

    with col1:
        st.markdown("### 📍 Location")
        x = st.number_input("X coordinate", min_value=1, max_value=9, value=4)
        y = st.number_input("Y coordinate", min_value=2, max_value=9, value=4)

        st.markdown("### 🌡️ Weather")
        temp = st.number_input("Temperature (°C)", min_value=-10.0, max_value=50.0, value=20.0)
        rh = st.slider("Relative Humidity (%)", 0, 100, 40)
        wind = st.slider("Wind Speed (km/h)", 0.0, 20.0, 4.0)
        rain = st.number_input("Rainfall (mm)", 0.0, 50.0, 0.0)

    with col2:
        st.markdown("### 🌲 Fire Weather Indices")
        ffmc = st.number_input("FFMC", 0.0, 100.0, 85.0)
        dmc = st.number_input("DMC", 0.0, 500.0, 100.0)
        dc = st.number_input("DC", 0.0, 1000.0, 500.0)
        isi = st.number_input("ISI", 0.0, 100.0, 5.0)

        st.markdown("### 📅 Date")
        month = st.selectbox(
            "Month",
            ["jan", "feb", "mar", "apr", "may", "jun",
             "jul", "aug", "sep", "oct", "nov", "dec"],
            index=6
        )
        day = st.selectbox(
            "Day",
            ["mon", "tue", "wed", "thu", "fri", "sat", "sun"]
        )

    submitted = st.form_submit_button(
        "🔥 Predict Burned Area",
        use_container_width=True
    )

# ---------------- PREDICTION ----------------
if submitted:

    month_number = {
        "jan": 1, "feb": 2, "mar": 3, "apr": 4,
        "may": 5, "jun": 6, "jul": 7, "aug": 8,
        "sep": 9, "oct": 10, "nov": 11, "dec": 12
    }[month]

    month_sin = np.sin(2 * np.pi * month_number / 12)
    month_cos = np.cos(2 * np.pi * month_number / 12)

    input_data = pd.DataFrame([{
        "X": x,
        "Y": y,
        "FFMC": ffmc,
        "DMC": dmc,
        "DC": dc,
        "ISI": isi,
        "temp": temp,
        "RH": rh,
        "wind": wind,
        "rain": rain,
        "month_sin": month_sin,
        "month_cos": month_cos,
        "day": day
    }])

    try:
        prediction = float(model.predict(input_data)[0])
        prediction = max(0.0, prediction)

        st.divider()
        st.subheader("Prediction Result")

        st.metric(
            label="Estimated Burned Area",
            value=f"{prediction:.2f} hectares"
        )

        st.caption(
            "This is a model estimate, not a guarantee of actual burned area."
        )

    except Exception as e:
        st.error(f"Prediction failed: {e}")
