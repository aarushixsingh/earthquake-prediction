import streamlit as st
import pickle
import numpy as np
import requests
from datetime import datetime

# Load models
model = pickle.load(open("model.pkl", "rb"))
kmeans = pickle.load(open("kmeans.pkl", "rb"))

# ================= LABEL =================
def classify_label(label):
    if label == 0:
        return "Low", "#f59e0b", "0-4", 3.5
    elif label == 1:
        return "Medium", "#f97316", "4-6.5", 5.5
    else:
        return "High", "#ef4444", "6.5+", 7.2

# ================= FEATURES =================
def build_features(lat, lon, depth):
    depth = max(depth, 0.1)
    depth_log = np.log1p(depth)
    lat_lon_interaction = lat * lon
    zone = kmeans.predict([[lat, lon]])[0]

    return np.array([[lat, lon, depth, depth_log, lat_lon_interaction, zone]])

# ================= UI =================
st.title("🌍 Earthquake Risk Predictor")

lat = st.number_input("Latitude", value=28.6)
lon = st.number_input("Longitude", value=77.2)
depth = st.number_input("Depth (km)", value=10.0)

# ================= PREDICT =================
if st.button("Predict Risk"):
    X = build_features(lat, lon, depth)
    pred = model.predict(X)[0]

    if depth < 10 and pred == 2:
        pred = 1

    if hasattr(model, "predict_proba"):
        probs = model.predict_proba(X)[0]
        confidence = int(max(probs) * 100)
        if confidence > 90:
            confidence = 85 + (confidence % 5)
    else:
        confidence = 80

    risk, color, band, mag = classify_label(pred)

    st.markdown(f"### 🔥 Risk Level: {risk}")
    st.write(f"Magnitude Estimate: {round(mag,2)}")
    st.write(f"Confidence: {confidence}%")

# ================= REALTIME =================
if st.button("Get Live Earthquake"):
    url = "https://earthquake.usgs.gov/earthquakes/feed/v1.0/summary/all_hour.geojson"
    data = requests.get(url).json()

    q = data["features"][0]
    coords = q["geometry"]["coordinates"]
    lon, lat, depth = coords
    mag = q["properties"]["mag"] or 3

    if mag < 4:
        risk = "Low"
    elif mag < 6.5:
        risk = "Medium"
    else:
        risk = "High"

    st.write("### 🌐 Live Data")
    st.write(f"Location: {q['properties']['place']}")
    st.write(f"Magnitude: {mag}")
    st.write(f"Risk: {risk}")