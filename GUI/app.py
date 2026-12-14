import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
NUM_DIR = ROOT / "part_a_numerical" / "models"
IMG_DIR = ROOT / "part_b_images" / "models"
TEXT_DIR = ROOT / "part_c_text" / "models"

sys.path.append(str(ROOT / "part_c_text" / "notebooks"))
import text_preprocessing as tp


@st.cache_resource
def load_models():
    tp.download_nltk_data()
    return {
        "scaler": joblib.load(NUM_DIR / "scaler.pkl"),
        "columns": joblib.load(NUM_DIR / "columns.pkl"),
        "Linear Regression": joblib.load(NUM_DIR / "linear_regression.pkl"),
        "KNN Regressor": joblib.load(NUM_DIR / "knn_regressor.pkl"),
        "Voting (LR + KNN)": joblib.load(NUM_DIR / "voting_regressor.pkl"),
        "img_config": joblib.load(IMG_DIR / "config.joblib"),
        "Logistic Regression (image)": joblib.load(IMG_DIR / "logreg_model.joblib"),
        "KNN Classifier": joblib.load(IMG_DIR / "knn_model.joblib"),
        "K-Means": joblib.load(IMG_DIR / "kmeans_model.joblib"),
        "vectorizer": joblib.load(TEXT_DIR / "tfidf_vectorizer.joblib"),
        "Logistic Regression (text)": joblib.load(TEXT_DIR / "logistic_regression.joblib"),
        "Linear SVM": joblib.load(TEXT_DIR / "linear_svm.joblib"),
        "Stacking (LR + SVM)": joblib.load(TEXT_DIR / "stacking.joblib"),
    }


def color_histogram(img, img_size):
    img = img.convert("RGB").resize((img_size, img_size))
    img = np.array(img) / 255.0
    features = []
    for channel in range(3):
        hist, _ = np.histogram(img[:, :, channel], bins=16, range=(0, 1))
        features.extend(hist / (img_size * img_size))
    return np.array([features], dtype=np.float32)


models = load_models()

st.title("Machine Learning Project")

tab1, tab2, tab3 = st.tabs(["Numerical", "Image", "Text"])

with tab1:
    st.header("Insurance Charges Prediction")
    age = st.number_input("Age", min_value=18, max_value=100, value=30)
    sex = st.selectbox("Sex", ["male", "female"])
    bmi = st.number_input("BMI", min_value=10.0, max_value=60.0, value=25.0)
    children = st.number_input("Children", min_value=0, max_value=10, value=0)
    smoker = st.selectbox("Smoker", ["no", "yes"])
    region = st.selectbox("Region", ["northeast", "northwest", "southeast", "southwest"])
    model_name = st.selectbox("Model", ["Linear Regression", "KNN Regressor", "Voting (LR + KNN)"], key="num_model")

    if st.button("Predict", key="num"):
        row = {
            "age": age,
            "bmi": bmi,
            "children": children,
            "sex_male": int(sex == "male"),
            "smoker_yes": int(smoker == "yes"),
            "region_northwest": int(region == "northwest"),
            "region_southeast": int(region == "southeast"),
            "region_southwest": int(region == "southwest"),
        }
        X = pd.DataFrame([row])[models["columns"]]
        X = pd.DataFrame(models["scaler"].transform(X), columns=models["columns"])
        pred = models[model_name].predict(X)[0]
        st.success(f"Predicted charges: {pred:,.2f}")

with tab2:
    st.header("Fruit Image Classification")
    config = models["img_config"]
    file = st.file_uploader("Upload an image", type=["jpg", "jpeg", "png"])
    model_name = st.selectbox("Model", ["Logistic Regression", "KNN Classifier", "K-Means"], key="img_model")

    if file is not None:
        img = Image.open(file)
        st.image(img, width=200)
        if st.button("Predict", key="img"):
            X = color_histogram(img, 64)
            if model_name == "Logistic Regression":
                label = models["Logistic Regression (image)"].predict(X)[0]
            elif model_name == "KNN Classifier":
                label = models["KNN Classifier"].predict(X)[0]
            else:
                cluster = models["K-Means"].predict(X)[0]
                label = config["kmeans_mapping"][cluster]
            st.success(f"Predicted class: {config['class_names'][label]}")

with tab3:
    st.header("SMS Spam Detection")
    text = st.text_area("Enter a message")
    model_name = st.selectbox("Model", ["Logistic Regression", "Linear SVM", "Stacking (LR + SVM)"], key="text_model")

    if st.button("Predict", key="text"):
        if text.strip() == "":
            st.warning("Please enter a message")
        else:
            clean = tp.full_pipeline(text)
            X = models["vectorizer"].transform([clean])
            if model_name == "Logistic Regression":
                key = "Logistic Regression (text)"
            else:
                key = model_name
            pred = models[key].predict(X)[0]
            st.success("Spam" if pred == 1 else "Not Spam (Ham)")
