from pathlib import Path
import tensorflow as tf

DATA_DIR = Path("dataset")
IMAGE_SIZE = (180, 180)
BATCH_SIZE = 32

if not DATA_DIR.exists() or not any(p.is_dir() for p in DATA_DIR.iterdir()):
    raise SystemExit("Put class folders with leaf images inside dataset/ first.")

train_ds = tf.keras.utils.image_dataset_from_directory(
    DATA_DIR, validation_split=0.2, subset="training", seed=123,
    image_size=IMAGE_SIZE, batch_size=BATCH_SIZE
)
val_ds = tf.keras.utils.image_dataset_from_directory(
    DATA_DIR, validation_split=0.2, subset="validation", seed=123,
    image_size=IMAGE_SIZE, batch_size=BATCH_SIZE
)
class_names = train_ds.class_names

model = tf.keras.Sequential([
    tf.keras.layers.Rescaling(1./255, input_shape=(180, 180, 3)),
    tf.keras.layers.Conv2D(16, 3, activation="relu"),
    tf.keras.layers.MaxPooling2D(),
    tf.keras.layers.Conv2D(32, 3, activation="relu"),
    tf.keras.layers.MaxPooling2D(),
    tf.keras.layers.Conv2D(64, 3, activation="relu"),
    tf.keras.layers.GlobalAveragePooling2D(),
    tf.keras.layers.Dense(64, activation="relu"),
    tf.keras.layers.Dense(len(class_names), activation="softmax")
])
model.compile(optimizer="adam", loss="sparse_categorical_crossentropy", metrics=["accuracy"])
model.fit(train_ds, validation_data=val_ds, epochs=5)
model.save("disease_model.keras")

# Save class order so predictions use the dataset's actual folder names.
Path("class_names.txt").write_text("\n".join(class_names), encoding="utf-8")
print("Saved disease_model.keras and class_names.txt")
