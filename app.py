import pickle
import json
import shutil
import tempfile
from datetime import date
from pathlib import Path

import h5py
import joblib
import numpy as np
import pandas as pd
import streamlit as st
from tensorflow.keras.models import load_model


BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "deep_learning_rainfall_model.h5"
PREPROCESSOR_PATH = BASE_DIR / "preprocessor.pkl"

NUMERIC_FEATURES = [
    "MinTemp",
    "MaxTemp",
    "Rainfall",
    "Evaporation",
    "Sunshine",
    "WindGustSpeed",
    "WindSpeed9am",
    "WindSpeed3pm",
    "Humidity9am",
    "Humidity3pm",
    "Pressure9am",
    "Pressure3pm",
    "Cloud9am",
    "Cloud3pm",
    "Temp9am",
    "Temp3pm",
]

CATEGORICAL_FEATURES = [
    "Date",
    "Location",
    "WindGustDir",
    "WindDir9am",
    "WindDir3pm",
    "RainToday",
    "RainTomorrow",
]

FEATURES = CATEGORICAL_FEATURES + NUMERIC_FEATURES

LOCATIONS = [
    "Adelaide",
    "Albany",
    "Albury",
    "AliceSprings",
    "BadgerysCreek",
    "Ballarat",
    "Bendigo",
    "Brisbane",
    "Cairns",
    "Canberra",
    "Cobar",
    "CoffsHarbour",
    "Dartmoor",
    "Darwin",
    "GoldCoast",
    "Hobart",
    "Katherine",
    "Launceston",
    "Melbourne",
    "MelbourneAirport",
    "Mildura",
    "Moree",
    "MountGambier",
    "MountGinini",
    "Newcastle",
    "Nhil",
    "NorahHead",
    "NorfolkIsland",
    "Nuriootpa",
    "PearceRAAF",
    "Penrith",
    "Perth",
    "PerthAirport",
    "Portland",
    "Richmond",
    "Sale",
    "SalmonGums",
    "Sydney",
    "SydneyAirport",
    "Townsville",
    "Tuggeranong",
    "Uluru",
    "WaggaWagga",
    "Walpole",
    "Watsonia",
    "Williamtown",
    "Witchcliffe",
    "Wollongong",
    "Woomera",
]

WIND_DIRECTIONS = [
    "N",
    "NNE",
    "NE",
    "ENE",
    "E",
    "ESE",
    "SE",
    "SSE",
    "S",
    "SSW",
    "SW",
    "WSW",
    "W",
    "WNW",
    "NW",
    "NNW",
]


st.set_page_config(page_title="Rain Tomorrow Prediction", page_icon="🌧️", layout="wide")


@st.cache_resource
def load_artifacts():
    model = load_keras_model(MODEL_PATH)

    try:
        preprocessor = joblib.load(PREPROCESSOR_PATH)
    except Exception:
        with open(PREPROCESSOR_PATH, "rb") as file:
            preprocessor = pickle.load(file)

    return model, preprocessor


def remove_unsupported_keras_config(config):
    if isinstance(config, dict):
        config.pop("quantization_config", None)
        for value in config.values():
            remove_unsupported_keras_config(value)
    elif isinstance(config, list):
        for item in config:
            remove_unsupported_keras_config(item)


def load_keras_model(model_path):
    try:
        return load_model(model_path, compile=False)
    except TypeError as exc:
        if "quantization_config" not in str(exc):
            raise

    temp_file = tempfile.NamedTemporaryFile(suffix=".h5", delete=False)
    temp_file.close()
    temp_path = Path(temp_file.name)
    shutil.copyfile(model_path, temp_path)

    with h5py.File(temp_path, "r+") as h5_file:
        raw_config = h5_file.attrs["model_config"]
        if isinstance(raw_config, bytes):
            raw_config = raw_config.decode("utf-8")
        config = json.loads(raw_config)
        remove_unsupported_keras_config(config)
        h5_file.attrs.modify("model_config", json.dumps(config).encode("utf-8"))

    return load_model(temp_path, compile=False)


def prediction_to_probability(raw_prediction):
    value = float(np.ravel(raw_prediction)[0])

    if 0.0 <= value <= 1.0:
        return value

    return 1.0 / (1.0 + np.exp(-value))


def build_input_frame(values, expected_features=None):
    values = {
        "Date": date.today().strftime("%Y-%m-%d"),
        "RainTomorrow": "No",
        **values,
    }
    frame = pd.DataFrame([values])
    output_features = list(expected_features) if expected_features is not None else FEATURES

    for column in output_features:
        if column not in frame.columns:
            frame[column] = np.nan

    return frame[output_features]


st.title("Rain Tomorrow Prediction")
st.caption("Deep learning model using the saved preprocessing pipeline and weather observations.")

try:
    model, preprocessor = load_artifacts()
except Exception as exc:
    st.error("Could not load the model files.")
    st.exception(exc)
    st.stop()

with st.sidebar:
    st.header("Weather Station")
    observation_date = st.date_input("Date", value=date.today())
    location = st.selectbox("Location", LOCATIONS, index=LOCATIONS.index("Albury"))
    rain_today = st.selectbox("Rain Today", ["No", "Yes"])

    st.header("Wind")
    wind_gust_dir = st.selectbox("Wind Gust Direction", WIND_DIRECTIONS, index=WIND_DIRECTIONS.index("W"))
    wind_dir_9am = st.selectbox("Wind Direction 9am", WIND_DIRECTIONS, index=WIND_DIRECTIONS.index("W"))
    wind_dir_3pm = st.selectbox("Wind Direction 3pm", WIND_DIRECTIONS, index=WIND_DIRECTIONS.index("WNW"))

left, middle, right = st.columns(3)

with left:
    st.subheader("Temperature")
    min_temp = st.number_input("Min Temperature", value=13.4, step=0.1)
    max_temp = st.number_input("Max Temperature", value=22.9, step=0.1)
    temp_9am = st.number_input("Temperature 9am", value=16.9, step=0.1)
    temp_3pm = st.number_input("Temperature 3pm", value=21.8, step=0.1)

with middle:
    st.subheader("Rain and Sky")
    rainfall = st.number_input("Rainfall", min_value=0.0, value=0.6, step=0.1)
    evaporation = st.number_input("Evaporation", min_value=0.0, value=0.0, step=0.1)
    sunshine = st.number_input("Sunshine", min_value=0.0, value=0.0, step=0.1)
    cloud_9am = st.number_input("Cloud 9am", min_value=0.0, max_value=9.0, value=8.0, step=1.0)
    cloud_3pm = st.number_input("Cloud 3pm", min_value=0.0, max_value=9.0, value=0.0, step=1.0)

with right:
    st.subheader("Wind and Pressure")
    wind_gust_speed = st.number_input("Wind Gust Speed", min_value=0.0, value=44.0, step=1.0)
    wind_speed_9am = st.number_input("Wind Speed 9am", min_value=0.0, value=20.0, step=1.0)
    wind_speed_3pm = st.number_input("Wind Speed 3pm", min_value=0.0, value=24.0, step=1.0)
    humidity_9am = st.number_input("Humidity 9am", min_value=0.0, max_value=100.0, value=71.0, step=1.0)
    humidity_3pm = st.number_input("Humidity 3pm", min_value=0.0, max_value=100.0, value=22.0, step=1.0)
    pressure_9am = st.number_input("Pressure 9am", value=1007.7, step=0.1)
    pressure_3pm = st.number_input("Pressure 3pm", value=1007.1, step=0.1)

values = {
    "Date": observation_date.strftime("%Y-%m-%d"),
    "Location": location,
    "WindGustDir": wind_gust_dir,
    "WindDir9am": wind_dir_9am,
    "WindDir3pm": wind_dir_3pm,
    "RainToday": rain_today,
    "RainTomorrow": "No",
    "MinTemp": min_temp,
    "MaxTemp": max_temp,
    "Rainfall": rainfall,
    "Evaporation": evaporation,
    "Sunshine": sunshine,
    "WindGustSpeed": wind_gust_speed,
    "WindSpeed9am": wind_speed_9am,
    "WindSpeed3pm": wind_speed_3pm,
    "Humidity9am": humidity_9am,
    "Humidity3pm": humidity_3pm,
    "Pressure9am": pressure_9am,
    "Pressure3pm": pressure_3pm,
    "Cloud9am": cloud_9am,
    "Cloud3pm": cloud_3pm,
    "Temp9am": temp_9am,
    "Temp3pm": temp_3pm,
}

if st.button("Predict Rain Tomorrow", type="primary", use_container_width=True):
    expected_features = getattr(preprocessor, "feature_names_in_", None)
    input_frame = build_input_frame(values, expected_features)

    try:
        processed_input = preprocessor.transform(input_frame)
        prediction = model.predict(processed_input, verbose=0)
        probability = prediction_to_probability(prediction)
    except Exception as exc:
        st.error("Prediction failed. Check that the app columns match the saved preprocessor.")
        expected_features = getattr(preprocessor, "feature_names_in_", None)
        if expected_features is not None:
            st.write("Preprocessor expected columns:", list(expected_features))
        st.exception(exc)
        st.stop()

    label = "Yes" if probability >= 0.5 else "No"
    st.metric("Rain Tomorrow", label, f"{probability * 100:.1f}% probability")

    if probability >= 0.5:
        st.warning("The model predicts rain tomorrow.")
    else:
        st.success("The model predicts no rain tomorrow.")
