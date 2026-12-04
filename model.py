from pathlib import Path
import numpy as np
import tensorflow as tf

MODEL_PATH = Path("disease_model.keras")
CLASS_PATH = Path("class_names.txt")
IMAGE_SIZE = (180, 180)

def predict_image(image):
    if not MODEL_PATH.exists() or not CLASS_PATH.exists():
        raise FileNotFoundError("Model missing. Run: python train.py")
    model = tf.keras.models.load_model(MODEL_PATH)
    names = CLASS_PATH.read_text(encoding="utf-8").splitlines()
    image = image.resize(IMAGE_SIZE)
    array = np.array(image, dtype=np.float32)[None, ...]
    probabilities = model.predict(array, verbose=0)[0]
    index = int(np.argmax(probabilities))
    return names[index], float(probabilities[index])
