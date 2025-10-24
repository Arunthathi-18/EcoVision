from flask import Flask, request, jsonify, render_template, send_from_directory
import os
import cv2
import numpy as np

app = Flask(__name__, static_folder="", template_folder="")

MODEL_PATH = os.path.join("model", "waste_model.h5")
IMG_SIZE = (224, 224)

REUSE_SUGGESTIONS = {
    "organic_waste": "Compost it or use it for biogas production 🌱",
    "plant_waste": "Use as compost or mulch for gardens 🌾",
    "paper": "Recycle or use shredded paper for packaging 📄",
    "plastic": "Recycle through local collection centers ♻️",
    "glass": "Reuse containers or send to glass recycling 🔁",
    "metal": "Recycle at a metal collection facility 🏭",
    "ewaste": "Dispose at authorized e-waste recycling centers ⚡",
    "hazardous_waste": "Handle carefully and drop off at hazardous waste facilities ☣️"
}

# Load model
print("🔄 Loading model...")
model = load_model(MODEL_PATH)
CLASS_NAMES = sorted(os.listdir(os.path.join("dataset", "train")))
print(f"✅ Model loaded successfully with {len(CLASS_NAMES)} classes: {CLASS_NAMES}")

@app.route("/")
def home():
    return send_from_directory(".", "ecovision.html")

@app.route("/predict", methods=["POST"])
def predict():
    file = request.files.get("image")
    if not file:
        return jsonify({"error": "No image uploaded"}), 400

    # Read image
    img = cv2.imdecode(np.frombuffer(file.read(), np.uint8), cv2.IMREAD_COLOR)
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img_resized = cv2.resize(img_rgb, IMG_SIZE)
    img_array = np.expand_dims(img_resized, axis=0) / 255.0

    # Predict
    prediction = model.predict(img_array)
    predicted_index = np.argmax(prediction)
    predicted_class = CLASS_NAMES[predicted_index]
    confidence = float(np.max(prediction) * 100)
    suggestion = REUSE_SUGGESTIONS.get(predicted_class.lower(), "No suggestion available.")

    return jsonify({
        "class": predicted_class,
        "confidence": confidence,
        "suggestion": suggestion
    })

if __name__ == "__main__":
    app.run(debug=True)
