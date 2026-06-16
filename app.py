import streamlit as st
import tensorflow as tf
import numpy as np
from PIL import Image

# SETTINGS

IMG_SIZE = 224
MODEL_PATH = "lung_disease_model.h5"

# PAGE CONFIG (MUST BE FIRST)

st.set_page_config(
    page_title="Lung Detection",
    layout="centered",
    initial_sidebar_state="collapsed"
)

# Remove extra padding & scroll
st.markdown("""
    <style>
        .block-container {
            padding-top: 1rem;
            padding-bottom: 1rem;
        }
        footer {visibility: hidden;}
        header {visibility: hidden;}
    </style>
""", unsafe_allow_html=True)

# LOAD MODEL

@st.cache_resource
def load_model():
    return tf.keras.models.load_model(MODEL_PATH)

model = load_model()
num_classes = model.output_shape[-1]

# Change names according to your dataset
class_names = [
    "adenocarcinoma",
    "large.cell.carcinoma",
    "normal",
    "squamous.cell.carcinoma",
    "tuberculosis"
]

if len(class_names) != num_classes:
    class_names = [f"class_{i}" for i in range(num_classes)]

# TITLE

st.markdown("<h2 style='text-align:center;'>🫁 Lung Disease Detection</h2>", unsafe_allow_html=True)

# UPLOAD

uploaded_file = st.file_uploader("", type=["jpg", "png", "jpeg"])

# PREDICTION

if uploaded_file is not None:
    col1, col2 = st.columns(2)

    image = Image.open(uploaded_file)

    with col1:
        st.image(image, width=300)

    img = image.convert("RGB")
    img = img.resize((IMG_SIZE, IMG_SIZE))
    img_array = np.array(img) / 255.0
    img_array = np.expand_dims(img_array, axis=0)

    prediction = model.predict(img_array)
    predicted_index = np.argmax(prediction)
    confidence = np.max(prediction) * 100
    predicted_class = class_names[predicted_index]

    with col2:
        st.markdown("### Result")

        if predicted_class.lower() == "normal":
            st.success(predicted_class.upper())
        else:
            st.error(predicted_class.upper())

        st.write(f"Confidence: {confidence:.2f}%")

        # Show only predicted probability
        st.progress(float(np.max(prediction)))