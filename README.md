# 🫁 Lung Disease Detection System

A Deep Learning-based web application that detects and classifies lung diseases from CT scan images using MobileNetV2 and Streamlit.

## Features
* Detects lung diseases from CT scan images
* Classifies images into:
  * Adenocarcinoma
  * Large Cell Carcinoma
  * Squamous Cell Carcinoma
  * Tuberculosis
  * Normal Lung
* Displays prediction confidence score
* User-friendly Streamlit interface

## Technologies Used
* Python
* TensorFlow / Keras
* MobileNetV2
* Streamlit
* NumPy
* Scikit-learn

## Run Locally

Install dependencies:
```bash
pip install -r requirements.txt
```

Start the application:
```bash
streamlit run app.py
```

## Model
The project uses MobileNetV2 Transfer Learning trained on lung CT scan images for multi-class disease classification.

## Disclaimer
This project is developed for educational and research purposes only and is not intended for clinical diagnosis.
