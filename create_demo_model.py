"""
create_demo_model.py
---------------------
Generates a small, randomly-initialized CNN matching the architecture in
train_model.py and saves it to model/leaf_disease_model.h5.

This lets you run app.py immediately to see the full Flask app working
end-to-end, WITHOUT needing a real dataset first. Because the model is
not actually trained, its predictions are not meaningful -- this is only
for verifying that the app, routes, and templates work correctly.

Once you have a real dataset in dataset/, run train_model.py instead to
produce a properly trained model that replaces this demo one.

Run:
    python create_demo_model.py
"""

import os
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout

APP_ROOT = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(APP_ROOT, "model")
MODEL_PATH = os.path.join(MODEL_DIR, "leaf_disease_model.h5")

IMG_SIZE = (128, 128)
NUM_CLASSES = 6  # must match len(CLASS_NAMES) in app.py

os.makedirs(MODEL_DIR, exist_ok=True)


def build_model(num_classes):
    model = Sequential([
        Conv2D(32, (3, 3), activation="relu", input_shape=(*IMG_SIZE, 3)),
        MaxPooling2D(2, 2),

        Conv2D(64, (3, 3), activation="relu"),
        MaxPooling2D(2, 2),

        Conv2D(128, (3, 3), activation="relu"),
        MaxPooling2D(2, 2),

        Flatten(),
        Dense(256, activation="relu"),
        Dropout(0.5),
        Dense(num_classes, activation="softmax"),
    ])
    model.compile(optimizer="adam", loss="categorical_crossentropy", metrics=["accuracy"])
    return model


if __name__ == "__main__":
    model = build_model(NUM_CLASSES)
    model.save(MODEL_PATH)
    print(f"Demo (untrained) model saved to: {MODEL_PATH}")
    print("Run app.py to verify the app works end-to-end.")
    print("Run train_model.py with a real dataset for meaningful predictions.")
