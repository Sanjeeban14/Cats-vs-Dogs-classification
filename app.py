from flask import Flask, render_template, request
import cv2
import numpy as np
import joblib
import base64
import json

app = Flask(__name__)

# Load models
models = {
    "svm": joblib.load("models/svm.pkl"),
    "rf": joblib.load("models/rf.pkl"),
    "lr": joblib.load("models/lr.pkl"),
    "kmeans": joblib.load("models/kmeans.pkl")
}

# Load accuracies
with open("models/accuracies.json", "r") as f:
    model_accuracies = json.load(f)

@app.route("/", methods=["GET", "POST"])
def index():
    results = {}          # IMPORTANT: always defined
    image_data = None

    if request.method == "POST":
        file = request.files["image"]
        image_bytes = file.read()

        # Decode image
        img = cv2.imdecode(
            np.frombuffer(image_bytes, np.uint8),
            cv2.IMREAD_COLOR
        )

        img = cv2.resize(img, (64, 64))
        img_flat = img.flatten().reshape(1, -1)

        # Predict using all modelsr
        for name, model in models.items():
            pred = model.predict(img_flat)[0]
            results[name] = "Dog" if pred == 1 else "Cat"

        # Convert image to base64 for HTML display
        image_data = base64.b64encode(image_bytes).decode("utf-8")

    return render_template(
        "index.html",
        results=results,
        image_data=image_data,
        accuracies=model_accuracies
    )

if __name__ == "__main__":
    app.run(debug=True)
