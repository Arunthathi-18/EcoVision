import os
import cv2
import numpy as np
import tensorflow as tf
from tensorflow.keras.models import load_model
from tkinter import Tk, filedialog
import matplotlib.pyplot as plt
import json

# -------------------------
# CONFIGURATION
# -------------------------
MODEL_PATH = os.path.join("model", "waste_model.h5")
IMG_SIZE = (224, 224)

# Reuse suggestions (you can edit these)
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

# -------------------------
# LOAD MODEL
# -------------------------
print("Loading model...")

if not os.path.exists(MODEL_PATH):
    raise FileNotFoundError(f"❌ Model file not found at: {MODEL_PATH}")

try:
    model = load_model(MODEL_PATH)
    print("✅ Model loaded successfully!")
except Exception as e:
    print(f"❌ Error loading model: {e}")
    exit()

# -------------------------
# AUTO-DETECT CLASS LABELS FROM DATASET
# -------------------------
train_dir = os.path.join("dataset", "train")
CLASS_NAMES = sorted(os.listdir(train_dir))
print(f"✅ Detected Classes: {CLASS_NAMES}")

# -------------------------
# FILE SELECTION
# -------------------------
Tk().withdraw()
file_path = filedialog.askopenfilename(
    title="Select an Image for Prediction",
    filetypes=[("Image files", "*.jpg *.jpeg *.png *.bmp *.tiff")]
)

if not file_path:
    print("❌ No file selected.")
    exit()

print(f"✅ Selected: {file_path}")

# -------------------------
# PREDICTION
# -------------------------
try:
    img = cv2.imread(file_path)
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img_resized = cv2.resize(img_rgb, IMG_SIZE)
    img_array = np.expand_dims(img_resized, axis=0) / 255.0

    prediction = model.predict(img_array)
    predicted_index = np.argmax(prediction)
    predicted_class = CLASS_NAMES[predicted_index]
    confidence = np.max(prediction) * 100

    # -------------------------
    # REUSE SUGGESTION
    # -------------------------
    suggestion = REUSE_SUGGESTIONS.get(predicted_class.lower(), "No suggestion available.")

    # -------------------------
    # DISPLAY RESULTS
    # -------------------------
    plt.figure(figsize=(7, 7))
    plt.imshow(img_rgb)
    plt.axis("off")
    plt.text(
        10, 30,
        f"Prediction: {predicted_class.replace('_', ' ').title()} ({confidence:.2f}%)",
        color='green', fontsize=14, weight='bold', backgroundcolor='white'
    )
    plt.text(
        10, 60,
        f"Suggestion: {suggestion}",
        color='blue', fontsize=12, weight='bold', backgroundcolor='white'
    )
    plt.show()

    print(f"✅ Prediction: {predicted_class.replace('_', ' ').title()} ({confidence:.2f}%)")
    print(f"💡 Suggestion: {suggestion}")

except Exception as e:
    print(f"❌ Error during prediction: {e}")
