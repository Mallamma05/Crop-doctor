
import os
import numpy as np
import tensorflow as tf

from flask import Flask, request, jsonify, render_template
from flask_cors import CORS
from PIL import Image

# --------------------------------------------------
# APP CONFIGURATION
# --------------------------------------------------

app = Flask(__name__, template_folder=".")
CORS(app)

app.config["MAX_CONTENT_LENGTH"] = 10 * 1024 * 1024

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

MODEL_PATH = os.path.join(
    BASE_DIR,
    "models",
    "cropdoctor_best_model.keras"
)

# --------------------------------------------------
# LOAD TRAINED AI MODEL
# --------------------------------------------------

model = tf.keras.models.load_model(MODEL_PATH)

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

# --------------------------------------------------
# MULTILINGUAL ADVICE
# --------------------------------------------------

ADVICE = {
    "en": "This is a prototype result. Please consult an agricultural expert for confirmation.",
    "kn": "ಇದು ಮಾದರಿ ಫಲಿತಾಂಶವಾಗಿದೆ. ದೃಢೀಕರಣಕ್ಕಾಗಿ ಕೃಷಿ ತಜ್ಞರನ್ನು ಸಂಪರ್ಕಿಸಿ.",
    "hi": "यह एक प्रारंभिक परिणाम है। पुष्टि के लिए कृषि विशेषज्ञ से सलाह लें।",
    "te": "ఇది నమూనా ఫలితం. నిర్ధారణ కోసం వ్యవసాయ నిపుణుడిని సంప్రదించండి.",
    "ta": "இது ஒரு மாதிரி முடிவு. உறுதிப்படுத்த வேளாண் நிபுணரை அணுகவும்.",
    "mr": "हा प्राथमिक नमुना निकाल आहे. खात्रीसाठी कृषी तज्ज्ञांचा सल्ला घ्या."
}

# --------------------------------------------------
# CROP INFORMATION
# --------------------------------------------------

CROP_INFO = {
    "tomato": {
        "growth": "Monitor leaf colour, flowering, fruit development and soil moisture.",
        "problems": "Possible problems include early blight, leaf spot and fruit borer."
    },
    "potato": {
        "growth": "Monitor plant growth, soil moisture and tuber development.",
        "problems": "Possible problems include late blight and early blight."
    },
    "paddy": {
        "growth": "Monitor water level, tillering and leaf colour.",
        "problems": "Possible problems include blast and bacterial leaf blight."
    },
    "cotton": {
        "growth": "Monitor plant height, flowering and boll development.",
        "problems": "Possible problems include bollworm and sucking pests."
    },
    "maize": {
        "growth": "Monitor leaf development, stem growth and soil moisture.",
        "problems": "Possible problems include fall armyworm and leaf blight."
    }
}

# --------------------------------------------------
# HOME PAGE
# --------------------------------------------------

@app.route("/", methods=["GET"])
def home():
    return render_template("index.html")


# --------------------------------------------------
# HEALTH CHECK
# --------------------------------------------------

@app.route("/health", methods=["GET"])
def health():
    return jsonify({
        "status": "Online",
        "message": "CropDoctor backend is running"
    })


# --------------------------------------------------
# AI CROP DISEASE DETECTION
# --------------------------------------------------

@app.route("/detect", methods=["POST"])
def detect_disease():

    if "image" not in request.files:
        return jsonify({
            "error": "Please upload a leaf image"
        }), 400

    file = request.files["image"]

    if file.filename == "":
        return jsonify({
            "error": "No image selected"
        }), 400

    try:
        # Read and process image
        image = Image.open(file.stream)
        image = image.convert("RGB")
        image = image.resize((160, 160))

        image_array = np.asarray(
            image,
            dtype=np.float32
        ) / 255.0

        image_array = np.expand_dims(
            image_array,
            axis=0
        )

        # AI prediction
        predictions = model.predict(
            image_array,
            verbose=0
        )[0]

        predicted_index = int(np.argmax(predictions))

        confidence = float(
            predictions[predicted_index]
        ) * 100

        disease = CLASS_NAMES[predicted_index]

        language = request.form.get("language", "en")

        if language not in ADVICE:
            language = "en"

        return jsonify({
            "success": True,
            "disease": disease,
            "confidence": round(confidence, 2),
            "message": ADVICE[language],
            "warning": "Prototype prediction. Please confirm with an agricultural expert."
        })

    except Exception as error:
        app.logger.exception("Disease detection failed")

        return jsonify({
            "error": "Unable to process this image. Please try another image."
        }), 400


# --------------------------------------------------
# VILLAGE OUTBREAK DETECTION
# --------------------------------------------------

@app.route("/outbreak", methods=["POST"])
def outbreak_detection():

    data = request.get_json(silent=True) or {}

    try:
        reports = int(data.get("reports", 0))
    except (TypeError, ValueError):
        return jsonify({
            "error": "Enter a valid report count"
        }), 400

    if reports < 0:
        return jsonify({
            "error": "Report count cannot be negative"
        }), 400

    if reports >= 10:
        risk = "HIGH"
    elif reports >= 5:
        risk = "MEDIUM"
    else:
        risk = "LOW"

    return jsonify({
        "total_reports": reports,
        "outbreak_risk": risk,
        "message": "Prototype risk estimate based on submitted reports."
    })


# --------------------------------------------------
# WEATHER-BASED DISEASE FORECAST
# --------------------------------------------------

@app.route("/weather", methods=["POST"])
def weather_prediction():

    data = request.get_json(silent=True) or {}

    try:
        temperature = float(data.get("temperature", 0))
        humidity = float(data.get("humidity", 0))
        rainfall = float(data.get("rainfall", 0))
    except (TypeError, ValueError):
        return jsonify({
            "error": "Enter valid weather values"
        }), 400

    if not 0 <= humidity <= 100 or rainfall < 0:
        return jsonify({
            "error": "Invalid humidity or rainfall value"
        }), 400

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
        "disease_risk": risk,
        "message": "Prototype weather-risk estimate, not a verified forecast."
    })


# --------------------------------------------------
# MULTILINGUAL ADVICE
# --------------------------------------------------

@app.route("/advice", methods=["GET"])
def get_advice():

    language = request.args.get("language", "en")

    if language not in ADVICE:
        language = "en"

    return jsonify({
        "language": language,
        "advice": ADVICE[language]
    })


# --------------------------------------------------
# CROP INFORMATION
# --------------------------------------------------

@app.route("/crop-info", methods=["GET"])
def crop_info():

    crop = request.args.get(
        "crop",
        ""
    ).lower()

    if crop not in CROP_INFO:
        return jsonify({
            "error": "Crop information not available"
        }), 404

    return jsonify({
        "crop": crop,
        "growth": CROP_INFO[crop]["growth"],
        "possible_problems": CROP_INFO[crop]["problems"]
    })


# --------------------------------------------------
# SPRAY COST ESTIMATOR
# Uses user-entered estimated cost only
# --------------------------------------------------

@app.route("/spray-cost", methods=["POST"])
def spray_cost():

    data = request.get_json(silent=True) or {}

    try:
        area = float(data.get("area"))
        cost_per_acre = float(data.get("cost_per_acre"))
    except (TypeError, ValueError):
        return jsonify({
            "error": "Enter valid area and cost values"
        }), 400

    if area <= 0 or cost_per_acre < 0:
        return jsonify({
            "error": "Enter a positive area and non-negative cost"
        }), 400

    return jsonify({
        "area_acres": area,
        "estimated_cost_per_acre": cost_per_acre,
        "estimated_total_cost": round(
            area * cost_per_acre,
            2
        )
    })


# --------------------------------------------------
# ERROR HANDLERS
# --------------------------------------------------

@app.errorhandler(413)
def file_too_large(error):
    return jsonify({
        "error": "Image size must be less than 10 MB"
    }), 413


@app.errorhandler(404)
def not_found(error):
    return jsonify({
        "error": "API route not found"
    }), 404


@app.errorhandler(500)
def server_error(error):
    return jsonify({
        "error": "Internal server error"
    }), 500


# --------------------------------------------------
# RUN APPLICATION
# --------------------------------------------------

if __name__ == "__main__":

    print("===================================")
    print("       CROPDOCTOR AI")
    print(" Backend Started Successfully")
    print("===================================")

    app.run(
        host="127.0.0.1",
        port=5000,
        debug=True
    )
