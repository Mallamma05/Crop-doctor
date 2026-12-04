
import os
import sqlite3
from datetime import datetime

import numpy as np
import tensorflow as tf

from flask import Flask, request, jsonify, render_template
from flask_cors import CORS
from PIL import Image, UnidentifiedImageError

# ==================================================
# APPLICATION CONFIGURATION
# ==================================================

app = Flask(__name__, template_folder=".")
CORS(app)
app.config["MAX_CONTENT_LENGTH"] = 10 * 1024 * 1024

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

MODEL_PATH = os.path.join(
    BASE_DIR, "models", "cropdoctor_best_model.keras"
)

DATABASE_PATH = os.path.join(
    BASE_DIR, "cropdoctor.db"
)

# ==================================================
# DATABASE
# ==================================================

def get_db_connection():
    connection = sqlite3.connect(DATABASE_PATH)
    connection.row_factory = sqlite3.Row
    return connection


def initialize_database():
    connection = get_db_connection()

    connection.execute("""
        CREATE TABLE IF NOT EXISTS pesticide_listings (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            owner_name TEXT NOT NULL,
            shop_name TEXT NOT NULL,
            phone TEXT NOT NULL,
            city TEXT NOT NULL,
            address TEXT NOT NULL,
            pesticide_name TEXT NOT NULL,
            brand TEXT NOT NULL,
            formulation TEXT NOT NULL,
            pack_size TEXT NOT NULL,
            price REAL NOT NULL,
            created_at TEXT NOT NULL,
            updated_at TEXT NOT NULL
        )
    """)

    connection.execute("""
        CREATE TABLE IF NOT EXISTS dose_prices (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            owner_name TEXT NOT NULL,
            dose_name TEXT NOT NULL,
            amount REAL NOT NULL CHECK(amount > 0),
            created_at TEXT NOT NULL
        )
    """)

    connection.execute("""
        CREATE INDEX IF NOT EXISTS idx_dose_name
        ON dose_prices(dose_name)
    """)

    connection.commit()
    connection.close()


initialize_database()

# ==================================================
# CROP CONFIGURATION
# ==================================================

CROPS = {
    "tomato": {
        "name": "Tomato",
        "detection_available": True,
        "growth": "Monitor leaf colour, flowering, fruit development and soil moisture.",
        "problems": "Possible problems include early blight, leaf spot and fruit borer."
    },
    "potato": {
        "name": "Potato",
        "detection_available": False,
        "growth": "Monitor plant growth, soil moisture and tuber development.",
        "problems": "Possible problems include late blight and early blight."
    },
    "paddy": {
        "name": "Paddy",
        "detection_available": False,
        "growth": "Monitor water level, tillering and leaf colour.",
        "problems": "Possible problems include blast and bacterial leaf blight."
    },
    "cotton": {
        "name": "Cotton",
        "detection_available": False,
        "growth": "Monitor plant height, flowering and boll development.",
        "problems": "Possible problems include bollworm and sucking pests."
    },
    "maize": {
        "name": "Maize",
        "detection_available": False,
        "growth": "Monitor leaf development, stem growth and soil moisture.",
        "problems": "Possible problems include fall armyworm and leaf blight."
    }
}

# ==================================================
# TOMATO MODEL CLASSES
# ==================================================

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

# ==================================================
# MULTILINGUAL MESSAGES
# ==================================================

MESSAGES = {
    "en": {
        "prototype": "This is a prototype result. Please consult an agricultural expert for confirmation.",
        "unsupported": "AI disease detection for this crop is coming soon. Currently, detection is available only for Tomato."
    },
    "kn": {
        "prototype": "ಇದು ಮಾದರಿ ಫಲಿತಾಂಶವಾಗಿದೆ. ದೃಢೀಕರಣಕ್ಕಾಗಿ ಕೃಷಿ ತಜ್ಞರನ್ನು ಸಂಪರ್ಕಿಸಿ.",
        "unsupported": "ಈ ಬೆಳೆಗೆ ರೋಗ ಪತ್ತೆ ಸೌಲಭ್ಯ ಶೀಘ್ರದಲ್ಲೇ ಲಭ್ಯವಾಗಲಿದೆ. ಪ್ರಸ್ತುತ ಟೊಮೇಟೊಗೆ ಮಾತ್ರ ಲಭ್ಯವಿದೆ."
    },
    "hi": {
        "prototype": "यह एक प्रारंभिक परिणाम है। पुष्टि के लिए कृषि विशेषज्ञ से सलाह लें।",
        "unsupported": "इस फसल के लिए रोग पहचान सुविधा जल्द उपलब्ध होगी। फिलहाल यह केवल टमाटर के लिए उपलब्ध है।"
    },
    "te": {
        "prototype": "ఇది నమూనా ఫలితం. నిర్ధారణ కోసం వ్యవసాయ నిపుణుడిని సంప్రదించండి.",
        "unsupported": "ఈ పంటకు వ్యాధి గుర్తింపు త్వరలో అందుబాటులో ఉంటుంది. ప్రస్తుతం టమోటాకు మాత్రమే అందుబాటులో ఉంది."
    },
    "ta": {
        "prototype": "இது ஒரு மாதிரி முடிவு. உறுதிப்படுத்த வேளாண் நிபுணரை அணுகவும்.",
        "unsupported": "இந்தப் பயிருக்கான நோய் கண்டறிதல் விரைவில் கிடைக்கும். தற்போது தக்காளிக்கு மட்டுமே கிடைக்கிறது."
    },
    "mr": {
        "prototype": "हा प्राथमिक नमुना निकाल आहे. खात्रीसाठी कृषी तज्ज्ञांचा सल्ला घ्या.",
        "unsupported": "या पिकासाठी रोग ओळखण्याची सुविधा लवकरच उपलब्ध होईल. सध्या ती फक्त टोमॅटोसाठी उपलब्ध आहे."
    }
}

# ==================================================
# LOAD AI MODEL
# ==================================================

if not os.path.exists(MODEL_PATH):
    raise FileNotFoundError(
        f"Model not found: {MODEL_PATH}"
    )

model = tf.keras.models.load_model(MODEL_PATH)

# ==================================================
# EXPERIMENTAL VISUAL SEVERITY
# ==================================================

def estimate_visual_severity(image):
    """
    Experimental colour-based estimate only.
    This is NOT a validated disease severity measurement.
    """

    hsv = np.asarray(
        image.convert("HSV").resize((160, 160)),
        dtype=np.uint8
    )

    hue = hsv[:, :, 0]
    saturation = hsv[:, :, 1]
    brightness = hsv[:, :, 2]

    candidate_mask = (
        (saturation > 35) &
        (brightness > 35)
    )

    green_mask = (
        (hue >= 45) &
        (hue <= 125) &
        (saturation > 35) &
        (brightness > 35)
    )

    candidate_count = int(np.sum(candidate_mask))

    if candidate_count < 100:
        return None

    green_count = int(np.sum(green_mask))

    estimate = (
        (candidate_count - green_count) /
        candidate_count
    ) * 100

    return round(max(0.0, min(100.0, estimate)), 1)


def severity_category(value):
    if value is None:
        return "Not estimated"
    if value <= 20:
        return "Low"
    if value <= 50:
        return "Moderate"
    return "High"

# ==================================================
# HOME
# ==================================================

@app.route("/", methods=["GET"])
def home():
    return render_template("index.html")

# ==================================================
# HEALTH CHECK
# ==================================================

@app.route("/health", methods=["GET"])
def health():
    return jsonify({
        "success": True,
        "status": "Online",
        "message": "CropDoctor backend is running",
        "available_crops": list(CROPS.keys()),
        "supported_detection_crops": [
            crop for crop, info in CROPS.items()
            if info["detection_available"]
        ]
    })

# ==================================================
# DISEASE DETECTION
# ==================================================

@app.route("/detect", methods=["POST"])
def detect_disease():

    crop = request.form.get("crop", "tomato").strip().lower()
    language = request.form.get("language", "en").strip().lower()

    if language not in MESSAGES:
        language = "en"

    if crop not in CROPS:
        return jsonify({
            "success": False,
            "error": "Invalid crop selection."
        }), 400

    if not CROPS[crop]["detection_available"]:
        return jsonify({
            "success": False,
            "error": MESSAGES[language]["unsupported"],
            "selected_crop": crop,
            "detection_available": False
        }), 501

    if "image" not in request.files:
        return jsonify({
            "success": False,
            "error": "Please upload a leaf image."
        }), 400

    file = request.files["image"]

    if not file.filename:
        return jsonify({
            "success": False,
            "error": "No image selected."
        }), 400

    try:
        image = Image.open(file.stream).convert("RGB")
        original_image = image.copy()

        model_image = image.resize((160, 160))

        image_array = np.asarray(
            model_image,
            dtype=np.float32
        ) / 255.0

        image_array = np.expand_dims(image_array, axis=0)

        predictions = model.predict(
            image_array,
            verbose=0
        )[0]

        predicted_index = int(np.argmax(predictions))

        confidence = float(
            predictions[predicted_index]
        ) * 100

        disease = CLASS_NAMES[predicted_index]

        severity = (
            None if disease == "Healthy"
            else estimate_visual_severity(original_image)
        )

        return jsonify({
            "success": True,
            "selected_crop": crop,
            "disease": disease,
            "confidence": round(confidence, 2),
            "severity": severity,
            "severity_category": severity_category(severity),
            "severity_type": "Experimental visual colour estimate",
            "severity_warning": (
                "Experimental estimate only. "
                "Not a validated disease measurement."
            ),
            "message": MESSAGES[language]["prototype"],
            "warning": (
                "Prototype prediction. Confirm with "
                "an agricultural expert."
            )
        })

    except (UnidentifiedImageError, OSError):
        return jsonify({
            "success": False,
            "error": "Invalid image. Please upload a valid JPG or PNG image."
        }), 400

    except Exception:
        app.logger.exception("Disease detection failed")
        return jsonify({
            "success": False,
            "error": "Unable to process this image. Please try another image."
        }), 500

# ==================================================
# CROP INFORMATION
# ==================================================

@app.route("/crop-info", methods=["GET"])
def crop_info():

    crop = request.args.get("crop", "").strip().lower()

    if crop not in CROPS:
        return jsonify({
            "success": False,
            "error": "Crop information not available."
        }), 404

    info = CROPS[crop]

    return jsonify({
        "success": True,
        "crop": crop,
        "name": info["name"],
        "growth": info["growth"],
        "possible_problems": info["problems"],
        "ai_detection_available": info["detection_available"]
    })

# ==================================================
# WEATHER RISK
# ==================================================

@app.route("/weather", methods=["POST"])
def weather_prediction():

    data = request.get_json(silent=True) or {}

    try:
        temperature = float(data.get("temperature"))
        humidity = float(data.get("humidity"))
        rainfall = float(data.get("rainfall"))
    except (TypeError, ValueError):
        return jsonify({
            "success": False,
            "error": "Enter valid weather values."
        }), 400

    if not -10 <= temperature <= 60:
        return jsonify({
            "success": False,
            "error": "Enter a valid temperature."
        }), 400

    if not 0 <= humidity <= 100 or rainfall < 0:
        return jsonify({
            "success": False,
            "error": "Invalid humidity or rainfall value."
        }), 400

    if humidity > 80 and rainfall > 10:
        risk = "HIGH"
    elif humidity > 60:
        risk = "MEDIUM"
    else:
        risk = "LOW"

    return jsonify({
        "success": True,
        "temperature": temperature,
        "humidity": humidity,
        "rainfall": rainfall,
        "disease_risk": risk,
        "message": "Prototype weather-risk estimate, not a verified forecast."
    })

# ==================================================
# VILLAGE OUTBREAK
# ==================================================

@app.route("/outbreak", methods=["POST"])
def outbreak_detection():

    data = request.get_json(silent=True) or {}

    try:
        reports = int(data.get("reports", 0))
    except (TypeError, ValueError):
        return jsonify({
            "success": False,
            "error": "Enter a valid report count."
        }), 400

    if reports < 0:
        return jsonify({
            "success": False,
            "error": "Report count cannot be negative."
        }), 400

    if reports >= 10:
        risk = "HIGH"
    elif reports >= 5:
        risk = "MEDIUM"
    else:
        risk = "LOW"

    return jsonify({
        "success": True,
        "total_reports": reports,
        "outbreak_risk": risk,
        "message": "Prototype risk estimate based on submitted reports."
    })

# ==================================================
# MULTILINGUAL ADVICE
# ==================================================

@app.route("/advice", methods=["GET"])
def get_advice():

    language = request.args.get("language", "en").strip().lower()

    if language not in MESSAGES:
        language = "en"

    return jsonify({
        "success": True,
        "language": language,
        "advice": MESSAGES[language]["prototype"]
    })

# ==================================================
# SUBMIT DOSE PRICE
# Only Owner Name, Dose Name and Amount are collected.
# ==================================================

@app.route("/dose-prices", methods=["POST"])
def submit_dose_price():

    data = request.get_json(silent=True) or {}

    owner_name = str(data.get("owner_name", "")).strip()
    dose_name = str(data.get("dose_name", "")).strip()

    try:
        amount = float(data.get("amount"))
    except (TypeError, ValueError):
        return jsonify({
            "success": False,
            "error": "Enter a valid amount."
        }), 400

    if not owner_name or not dose_name:
        return jsonify({
            "success": False,
            "error": "Owner name and dose name are required."
        }), 400

    if len(owner_name) > 80 or len(dose_name) > 100:
        return jsonify({
            "success": False,
            "error": "Owner name or dose name is too long."
        }), 400

    if not np.isfinite(amount) or amount <= 0 or amount > 10000000:
        return jsonify({
            "success": False,
            "error": "Amount must be greater than zero and within the allowed limit."
        }), 400

    created_at = datetime.now().astimezone().isoformat(timespec="seconds")

    connection = get_db_connection()
    try:
        cursor = connection.execute("""
            INSERT INTO dose_prices (
                owner_name,
                dose_name,
                amount,
                created_at
            )
            VALUES (?, ?, ?, ?)
        """, (
            owner_name,
            dose_name,
            amount,
            created_at
        ))
        connection.commit()
        listing_id = cursor.lastrowid
    finally:
        connection.close()

    return jsonify({
        "success": True,
        "message": "Dose price submitted successfully.",
        "listing_id": listing_id
    }), 201

# ==================================================
# SEARCH AND COMPARE DOSE PRICES
# Same dose name is matched case-insensitively.
# ==================================================

@app.route("/dose-prices", methods=["GET"])
def search_dose_prices():

    dose_name = request.args.get("dose", "").strip()

    if not dose_name:
        return jsonify({
            "success": False,
            "error": "Please enter a dose name."
        }), 400

    if len(dose_name) > 100:
        return jsonify({
            "success": False,
            "error": "Dose name is too long."
        }), 400

    connection = get_db_connection()
    try:
        rows = connection.execute("""
            SELECT owner_name, dose_name, amount, created_at
            FROM dose_prices
            WHERE LOWER(TRIM(dose_name)) = LOWER(TRIM(?))
            ORDER BY amount ASC, id ASC
        """, (dose_name,)).fetchall()
    finally:
        connection.close()

    prices = [
        {
            "owner_name": row["owner_name"],
            "dose_name": row["dose_name"],
            "amount": row["amount"],
            "created_at": row["created_at"]
        }
        for row in rows
    ]

    return jsonify({
        "success": True,
        "dose": dose_name,
        "total_listings": len(prices),
        "prices": prices
    })

# ==================================================
# ERROR HANDLERS
# ==================================================

@app.errorhandler(413)
def file_too_large(error):
    return jsonify({
        "success": False,
        "error": "Image size must be less than 10 MB."
    }), 413


@app.errorhandler(404)
def not_found(error):
    return jsonify({
        "success": False,
        "error": "API route not found."
    }), 404


@app.errorhandler(500)
def server_error(error):
    return jsonify({
        "success": False,
        "error": "Internal server error."
    }), 500

# ==================================================
# RUN APPLICATION
# ==================================================

if __name__ == "__main__":

    print("===================================")
    print("          CROPDOCTOR AI")
    print("   Backend Started Successfully")
    print("   Dose Price Database: SQLite")
    print("===================================")

    app.run(
        host="127.0.0.1",
        port=5000,
        debug=True
    )
