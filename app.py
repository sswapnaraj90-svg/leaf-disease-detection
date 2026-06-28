"""
Leaf Disease Detection Flask App
---------------------------------
A web application that allows users to upload an image of a plant leaf
and get a prediction of the disease (or healthy status) using a trained
Convolutional Neural Network (CNN) built with TensorFlow/Keras.

Run:
    python app.py

Then open http://127.0.0.1:5000 in your browser.
"""

import os
import numpy as np
from flask import Flask, request, render_template, redirect, url_for, flash
from werkzeug.utils import secure_filename
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image as keras_image

# ----------------------------------------------------------------------
# App configuration
# ----------------------------------------------------------------------
APP_ROOT = os.path.dirname(os.path.abspath(__file__))
UPLOAD_FOLDER = os.path.join(APP_ROOT, "static", "uploads")
MODEL_PATH = os.path.join(APP_ROOT, "model", "leaf_disease_model.h5")
ALLOWED_EXTENSIONS = {"png", "jpg", "jpeg"}
IMG_SIZE = (128, 128)  # must match the size used during training

app = Flask(__name__)
app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER
app.config["MAX_CONTENT_LENGTH"] = 8 * 1024 * 1024  # 8 MB upload limit
app.secret_key = "leaf-disease-detection-secret-key"

os.makedirs(UPLOAD_FOLDER, exist_ok=True)

# ----------------------------------------------------------------------
# Class labels
# These correspond to the folder names used during training
# (see train_model.py / dataset/ directory structure).
# Update this list if you train on a different dataset.
# ----------------------------------------------------------------------
CLASS_NAMES = [
    "Healthy",
    "Bacterial_Spot",
    "Early_Blight",
    "Late_Blight",
    "Leaf_Mold",
    "Powdery_Mildew",
]

# ----------------------------------------------------------------------
# Load the trained model once at startup
# ----------------------------------------------------------------------
model = None


def get_model():
    """Lazily load and cache the Keras model."""
    global model
    if model is None:
        if not os.path.exists(MODEL_PATH):
            raise FileNotFoundError(
                f"Model file not found at {MODEL_PATH}. "
                "Run train_model.py first to train and save the model."
            )
        model = load_model(MODEL_PATH)
    return model


def allowed_file(filename):
    return "." in filename and \
        filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS


def predict_disease(img_path):
    """Load an image, preprocess it, and run prediction through the model."""
    img = keras_image.load_img(img_path, target_size=IMG_SIZE)
    img_array = keras_image.img_to_array(img)
    img_array = np.expand_dims(img_array, axis=0) / 255.0

    clf = get_model()
    predictions = clf.predict(img_array)
    predicted_index = int(np.argmax(predictions[0]))
    confidence = float(np.max(predictions[0])) * 100

    label = CLASS_NAMES[predicted_index] if predicted_index < len(CLASS_NAMES) \
        else f"Class {predicted_index}"

    return label, confidence


# ----------------------------------------------------------------------
# Routes
# ----------------------------------------------------------------------
@app.route("/", methods=["GET"])
def index():
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict():
    if "leaf_image" not in request.files:
        flash("No file part in the request.")
        return redirect(url_for("index"))

    file = request.files["leaf_image"]

    if file.filename == "":
        flash("No file selected. Please choose a leaf image.")
        return redirect(url_for("index"))

    if not allowed_file(file.filename):
        flash("Unsupported file type. Please upload a PNG or JPG image.")
        return redirect(url_for("index"))

    filename = secure_filename(file.filename)
    filepath = os.path.join(app.config["UPLOAD_FOLDER"], filename)
    file.save(filepath)

    try:
        label, confidence = predict_disease(filepath)
    except FileNotFoundError as e:
        flash(str(e))
        return redirect(url_for("index"))
    except Exception as e:
        flash(f"Error while processing the image: {e}")
        return redirect(url_for("index"))

    image_url = url_for("static", filename=f"uploads/{filename}")

    return render_template(
        "result.html",
        label=label.replace("_", " "),
        confidence=round(confidence, 2),
        image_url=image_url,
    )


@app.route("/about")
def about():
    return render_template("about.html")


if __name__ == "__main__":
    app.run(debug=True)
