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
        img = cv2.imdecode(np.frombuffer(uploaded_file.getvalue(), np.uint8), cv2.IMREAD_COLOR)
        size = max(img.shape[:2]) / 1000
        for det in results:
            x1, y1, x2, y2 = map(int, det["bbox"])
            cv2.rectangle(img, (x1, y1), (x2, y2), (40, 40, 220), max(2, round(3 * size)))
            cv2.putText(img, f"{det['class']} yen", (x1, max(y1 - 8, 20)), cv2.FONT_HERSHEY_SIMPLEX, 0.8 * size, (40, 40, 220), max(2, round(2 * size)))
        st.image(img, channels="BGR", caption="Detected coins")
        for det in results:
            st.write(f"Class: {det['class']}, Confidence: {det['confidence']:.2f}, BBox: {det['bbox']}")
    else:
        st.error("Prediction failed")
