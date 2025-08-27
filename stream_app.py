import streamlit as st
import requests
import cv2
import numpy as np

st.title("Japanese Coin Detector")
uploaded_file = st.file_uploader("Upload an image", type=["jpg", "png", "jpeg"])

if uploaded_file is not None:
    files = {"file": (uploaded_file.name, uploaded_file.getvalue(), uploaded_file.type)}
    response = requests.post("http://localhost:8000/predict", files=files)
    if response.status_code == 200:
        results = response.json()["detections"]
        st.image(uploaded_file, caption="Uploaded Image", use_column_width=True)
        for det in results:
            st.write(f"Class: {det['class']}, Confidence: {det['confidence']:.2f}, BBox: {det['bbox']}")
    else:
        st.error("Prediction failed")
