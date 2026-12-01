from flask import Flask, request, jsonify, render_template
from flask_cors import CORS
from werkzeug.utils import secure_filename
from datetime import datetime
import requests
import cv2
import numpy as np
import os

app = Flask(__name__)
CORS(app)

UPLOAD_FOLDER = "uploads"
ALLOWED_EXTENSIONS = {"jpg", "jpeg", "png", "webp"}
MAX_FILE_SIZE = 10 * 1024 * 1024

app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER
app.config["MAX_CONTENT_LENGTH"] = MAX_FILE_SIZE
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

ADVICE = {
    "en": "Consult an agricultural expert before applying pesticides. Check the product label and follow approved instructions.",
    "kn": "ಕೀಟನಾಶಕ ಬಳಸುವ ಮೊದಲು ಕೃಷಿ ತಜ್ಞರ ಸಲಹೆ ಪಡೆಯಿರಿ. ಉತ್ಪನ್ನದ ಲೇಬಲ್ ಸೂಚನೆಗಳನ್ನು ಪಾಲಿಸಿ.",
    "hi": "कीटनाशक का उपयोग करने से पहले कृषि विशेषज्ञ की सलाह लें। उत्पाद के लेबल पर दिए निर्देशों का पालन करें।",
    "te": "పురుగుమందులు వాడే ముందు వ్యవసాయ నిపుణుల సలహా తీసుకోండి. ఉత్పత్తి లేబుల్ సూచనలను పాటించండి.",
    "ta": "பூச்சிக்கொல்லிகளைப் பயன்படுத்துவதற்கு முன்பு வேளாண் நிபுணரின் ஆலோசனையைப் பெறுங்கள். தயாரிப்பு லேபிளைப் பின்பற்றுங்கள்.",
    "mr": "कीटकनाशक वापरण्यापूर्वी कृषी तज्ञांचा सल्ला घ्या. उत्पादनाच्या लेबलवरील सूचना पाळा."
}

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


@app.route("/", methods=["GET"])
def home():
    return render_template("index.html")


@app.route("/health", methods=["GET"])
def health():
    return jsonify({"status": "Online", "time": datetime.now().isoformat()})


def allowed_file(filename):
    return "." in filename and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS


@app.route("/detect", methods=["POST"])
def detect_disease():
    if "image" not in request.files:
        return jsonify({"error": "Please upload a leaf image"}), 400

    file = request.files["image"]
    if file.filename == "":
        return jsonify({"error": "No image selected"}), 400
    if not allowed_file(file.filename):
        return jsonify({"error": "Upload JPG, JPEG, PNG or WEBP image"}), 400

    language = request.form.get("language", "en")
    if language not in ADVICE:
        language = "en"

    image_bytes = np.frombuffer(file.read(), np.uint8)
    image = cv2.imdecode(image_bytes, cv2.IMREAD_COLOR)
    if image is None:
        return jsonify({"error": "Invalid image"}), 400

    height, width = image.shape[:2]
    if height < 50 or width < 50:
        return jsonify({"error": "Please upload a clearer image"}), 400

    filename = secure_filename(file.filename)
    save_path = os.path.join(app.config["UPLOAD_FOLDER"], filename)
    cv2.imwrite(save_path, image)

    # DEMO ONLY: replace this section with a trained crop-disease model.
    return jsonify({
        "success": True,
        "mode": "DEMO",
        "filename": filename,
        "disease": "Possible Leaf Spot",
        "severity": 35,
        "image_width": width,
        "image_height": height,
        "advice": ADVICE[language],
        "warning": "Demo result only. Not an actual AI diagnosis."
    })


@app.route("/advice", methods=["GET"])
def get_advice():
    language = request.args.get("language", "en")
    if language not in ADVICE:
        language = "en"
    return jsonify({"language": language, "advice": ADVICE[language]})


@app.route("/crop-info", methods=["GET"])
def crop_info():
    crop = request.args.get("crop", "").lower()
    if crop not in CROP_INFO:
        return jsonify({"error": "Crop information not available"}), 404
    return jsonify({
        "crop": crop,
        "growth": CROP_INFO[crop]["growth"],
        "possible_problems": CROP_INFO[crop]["problems"]
    })


@app.route("/calculate-spray", methods=["POST"])
def calculate_spray():
    data = request.get_json(silent=True) or {}
    try:
        area = float(data.get("area"))
        dose = float(data.get("label_dose"))
    except (TypeError, ValueError):
        return jsonify({"error": "Enter valid area and label dose"}), 400

    if area <= 0 or dose <= 0:
        return jsonify({"error": "Values must be greater than zero"}), 400

    return jsonify({
        "area_acres": area,
        "label_dose_per_acre": dose,
        "total_quantity": round(area * dose, 2),
        "unit": data.get("unit", "as specified on product label"),
        "message": "Use this calculation only if the product label specifies this dose per acre. Follow all label instructions."
    })


@app.route("/nearby-shops", methods=["GET"])
def nearby_shops():
    """Find mapped agricultural/farm/garden and named agro-input shops near GPS coordinates."""
    try:
        lat = float(request.args.get("lat", ""))
        lon = float(request.args.get("lon", ""))
    except (TypeError, ValueError):
        return jsonify({"success": False, "error": "Valid latitude and longitude are required"}), 400

    if not (-90 <= lat <= 90 and -180 <= lon <= 180):
        return jsonify({"success": False, "error": "Invalid GPS coordinates"}), 400

    radius = 15000  # 15 km
    query = f"""
    [out:json][timeout:35];
    (
      node(around:{radius},{lat},{lon})["shop"~"agricultural|agrarian|farm|garden"];
      way(around:{radius},{lat},{lon})["shop"~"agricultural|agrarian|farm|garden"];
      relation(around:{radius},{lat},{lon})["shop"~"agricultural|agrarian|farm|garden"];
      node(around:{radius},{lat},{lon})["name"~"agro|agricultural|pesticide|fertilizer|fertiliser|seed",i];
      way(around:{radius},{lat},{lon})["name"~"agro|agricultural|pesticide|fertilizer|fertiliser|seed",i];
      relation(around:{radius},{lat},{lon})["name"~"agro|agricultural|pesticide|fertilizer|fertiliser|seed",i];
    );
    out center tags;
    """

    overpass_urls = [
        "https://overpass-api.de/api/interpreter",
        "https://overpass.kumi.systems/api/interpreter"
    ]
    data = None
    last_error = None

    for url in overpass_urls:
        try:
            response = requests.post(
                url,
                data={"data": query},
                headers={"User-Agent": "VillageOutbreakRadar/1.0 (agricultural shop finder)"},
                timeout=45
            )
            response.raise_for_status()
            data = response.json()
            break
        except (requests.RequestException, ValueError) as exc:
            last_error = exc

    if data is None:
        app.logger.warning("Overpass lookup failed: %s", last_error)
        return jsonify({
            "success": False,
            "error": "The map shop service is temporarily unavailable. Please try again."
        }), 503

    shops = []
    seen = set()

    for item in data.get("elements", []):
        tags = item.get("tags", {})
        location = item.get("center", item)
        shop_lat = location.get("lat")
        shop_lon = location.get("lon")

        if shop_lat is None or shop_lon is None:
            continue

        shop_lat = float(shop_lat)
        shop_lon = float(shop_lon)
        key = (round(shop_lat, 6), round(shop_lon, 6))
        if key in seen:
            continue
        seen.add(key)

        address_parts = [
            tags.get("addr:housenumber"),
            tags.get("addr:street"),
            tags.get("addr:suburb"),
            tags.get("addr:city")
        ]
        address = ", ".join(part for part in address_parts if part) or tags.get("addr:full", "Address not available")

        shops.append({
            "name": tags.get("name", "Agricultural / Agro-input Shop"),
            "latitude": shop_lat,
            "longitude": shop_lon,
            "address": address,
            "phone": tags.get("phone") or tags.get("contact:phone") or "Not available",
            "map_link": f"https://www.google.com/maps/dir/?api=1&destination={shop_lat},{shop_lon}"
        })

    return jsonify({"success": True, "count": len(shops), "shops": shops})


@app.errorhandler(413)
def file_too_large(error):
    return jsonify({"error": "Image size must be less than 10 MB"}), 413


@app.errorhandler(404)
def not_found(error):
    return jsonify({"error": "API route not found"}), 404


@app.errorhandler(500)
def server_error(error):
    return jsonify({"error": "Internal server error"}), 500


if __name__ == "__main__":
    print("===================================")
    print(" VILLAGE OUTBREAK RADAR")
    print(" Backend Started Successfully")
    print("===================================")
    app.run(host="0.0.0.0", port=5000, debug=True)