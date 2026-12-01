
import os
import numpy as np

from flask import Flask, request, jsonify, render_template
from flask_cors import CORS
from tensorflow.keras.models import load_model
from PIL import Image

app = Flask(__name__, template_folder=".")
CORS(app)

# LOAD TRAINED AI MODEL
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(
    BASE_DIR, "models", "cropdoctor_best_model.keras"
)

model = load_model(MODEL_PATH)


CLASS_NAMES = [
    "Bacterial Spot",
    "Early Blight",
    "Late Blight",
    "Leaf Mold",
    "Septoria Leaf Spot",
    "Spider Mites",
    "Target Spot",
    "Tomato Yellow Leaf Curl Virus",
    "Tomato Mosaic Virus",
    "Healthy"
]
# HOME PAGE
@app.route("/")
def home():
    return render_template("index.html")


# AI CROP DISEASE DETECTION
@app.route("/detect", methods=["POST"])
def detect_disease():

    image_file = request.files.get("image")

    if image_file is None:
        return jsonify({"error": "No image uploaded"}), 400

    try:
        image = Image.open(image_file.stream)
        image = image.convert("RGB")
        image = image.resize((160, 160))
        image.save("debug_uploaded_image.png")
        print("Uploaded image saved for comparison")

        image_array = np.asarray(
            image, dtype=np.float32
        ) / 255.0

        image_array = np.expand_dims(image_array, axis=0)

        predictions = model.predict(image_array, verbose=0)[0]

        predicted_index = int(np.argmax(predictions))
        confidence = float(predictions[predicted_index]) * 100

        disease = CLASS_NAMES[predicted_index]

        return jsonify({
            "disease": disease,
            "confidence": round(confidence, 2),
            "message": "Prototype prediction. Please confirm with an agricultural expert."
        })

    except Exception as error:
        return jsonify({"error": str(error)}), 400


# VILLAGE OUTBREAK DETECTION
@app.route("/outbreak", methods=["POST"])
def outbreak_detection():

    data = request.get_json()
    reports = data.get("reports", 0)

    if reports >= 10:
        risk = "HIGH"
    elif reports >= 5:
        risk = "MEDIUM"
    else:
        risk = "LOW"

    return jsonify({
        "total_reports": reports,
        "outbreak_risk": risk
    })


# WEATHER-BASED DISEASE FORECAST
@app.route("/weather", methods=["POST"])
def weather_prediction():

    data = request.get_json()

    temperature = data.get("temperature", 0)
    humidity = data.get("humidity", 0)
    rainfall = data.get("rainfall", 0)

    if humidity > 80 and rainfall > 10:
        risk = "HIGH"
    elif humidity > 60:
        risk = "MEDIUM"
    else:
        risk = "LOW"

    return jsonify({
        "temperature": temperature,
        "humidity": humidity,
        "rainfall": rainfall,
        "disease_risk": risk
    })


# SPRAY COST CALCULATOR
@app.route("/spray-cost", methods=["POST"])
def spray_cost():

    data = request.get_json()

    area = data.get("area", 0)
    cost_per_acre = data.get("cost_per_acre", 0)

    total_cost = area * cost_per_acre

    return jsonify({
        "area": area,
        "cost_per_acre": cost_per_acre,
        "total_cost": total_cost
    })


# RUN SERVER
if __name__ == "__main__":
    app.run(debug=True)
