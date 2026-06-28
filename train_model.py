"""
train_model.py
---------------
Trains a Convolutional Neural Network (CNN) to classify leaf images into
disease categories, and saves the trained model to model/leaf_disease_model.h5

Expected dataset structure (ImageFolder style):

    dataset/
        Healthy/
            img1.jpg
            img2.jpg
            ...
        Bacterial_Spot/
            img1.jpg
            ...
        Early_Blight/
            ...
        Late_Blight/
            ...
        Leaf_Mold/
            ...
        Powdery_Mildew/
            ...

You can use the PlantVillage dataset (or any similar leaf-disease dataset)
and place / rename the class folders to match CLASS_NAMES in app.py, or
update CLASS_NAMES in app.py to match your own folder names.

Run:
    python train_model.py
"""

import os
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import (
    Conv2D, MaxPooling2D, Flatten, Dense, Dropout
)
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint

# ----------------------------------------------------------------------
# Configuration
# ----------------------------------------------------------------------
APP_ROOT = os.path.dirname(os.path.abspath(__file__))
DATASET_DIR = os.path.join(APP_ROOT, "dataset")
MODEL_DIR = os.path.join(APP_ROOT, "model")
MODEL_PATH = os.path.join(MODEL_DIR, "leaf_disease_model.h5")

IMG_SIZE = (128, 128)
BATCH_SIZE = 32
EPOCHS = 20

os.makedirs(MODEL_DIR, exist_ok=True)


def build_model(num_classes):
    """Define a simple CNN architecture suitable for leaf image classification."""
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

    model.compile(
        optimizer="adam",
        loss="categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def main():
    if not os.path.isdir(DATASET_DIR) or not os.listdir(DATASET_DIR):
        raise SystemExit(
            f"Dataset directory '{DATASET_DIR}' is empty or missing.\n"
            "Add class subfolders with images (see the docstring at the top "
            "of this file) before running training."
        )

    # Data augmentation for training, simple rescale for validation
    train_datagen = ImageDataGenerator(
        rescale=1.0 / 255,
        rotation_range=20,
        width_shift_range=0.1,
        height_shift_range=0.1,
        shear_range=0.1,
        zoom_range=0.2,
        horizontal_flip=True,
        validation_split=0.2,
    )

    train_generator = train_datagen.flow_from_directory(
        DATASET_DIR,
        target_size=IMG_SIZE,
        batch_size=BATCH_SIZE,
        class_mode="categorical",
        subset="training",
    )

    val_generator = train_datagen.flow_from_directory(
        DATASET_DIR,
        target_size=IMG_SIZE,
        batch_size=BATCH_SIZE,
        class_mode="categorical",
        subset="validation",
    )

    num_classes = train_generator.num_classes
    print(f"Detected {num_classes} classes: {train_generator.class_indices}")

    model = build_model(num_classes)
    model.summary()

    callbacks = [
        EarlyStopping(monitor="val_loss", patience=4, restore_best_weights=True),
        ModelCheckpoint(MODEL_PATH, monitor="val_accuracy", save_best_only=True),
    ]

    model.fit(
        train_generator,
        validation_data=val_generator,
        epochs=EPOCHS,
        callbacks=callbacks,
    )

    model.save(MODEL_PATH)
    print(f"\nModel trained and saved to: {MODEL_PATH}")
    print("Class index mapping (update CLASS_NAMES in app.py to match this order):")
    print(train_generator.class_indices)


if __name__ == "__main__":
    main()
