from flask import Flask, request, jsonify,render_template
from flask_cors import CORS
import cv2
import numpy as np

app = Flask(__name__)
CORS(app)


# HOME PAGE
@app.route("/")
def home():
    return render_template("index.html")


# CROP DISEASE DETECTION
@app.route("/detect", methods=["POST"])
def detect_disease():

    image_file = request.files.get("image")

    if image_file is None:
        return jsonify({
            "error": "No image uploaded"
        }), 400

    # Read image
    image_bytes = image_file.read()

    image_array = np.frombuffer(
        image_bytes,
        np.uint8
    )

    image = cv2.imdecode(
        image_array,
        cv2.IMREAD_COLOR
    )

    if image is None:
        return jsonify({
            "error": "Invalid image"
        }), 400

    # Image processing
    image = cv2.resize(image, (224, 224))

    image = cv2.cvtColor(
        image,
        cv2.COLOR_BGR2RGB
    )

    # Demo disease prediction
    disease = "Possible Leaf Disease"
    confidence = 85.5

    return jsonify({
        "disease": disease,
        "confidence": confidence,
        "message": "Please consult an agricultural expert"
    })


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