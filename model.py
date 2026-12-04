from pathlib import Path
import numpy as np
import streamlit as st
import tensorflow as tf

MODEL_PATH = Path(__file__).parent / "disease_model.keras"
CLASS_PATH = Path(__file__).parent / "class_names.txt"
IMAGE_SIZE = (180, 180)

@st.cache_resource(show_spinner="Loading model...")
def load_model():
    if not MODEL_PATH.exists() or not CLASS_PATH.exists():
        raise FileNotFoundError("Model missing. Run: python train.py")
    model = tf.keras.models.load_model(MODEL_PATH)
    names = CLASS_PATH.read_text(encoding="utf-8").splitlines()
    # Warm-up run so the first real prediction is fast
    model(np.zeros((1, 180, 180, 3), dtype=np.float32), training=False)
    return model, names

def predict_image(image):
    model, names = load_model()
    image = image.resize(IMAGE_SIZE)
    array = np.array(image, dtype=np.float32)[None, ...]
    probabilities = model(array, training=False).numpy()[0]
    index = int(np.argmax(probabilities))
    return names[index], float(probabilities[index])