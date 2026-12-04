
# =========================================================
# 10. DISEASE DETECTION
# =========================================================

@app.route("/detect", methods=["POST"])
def detect_disease():

    if model is None:
        return jsonify({
            "error": "Disease detection model is not available."
        }), 503

    if "image" not in request.files:
        return jsonify({
            "error": "Please upload a leaf image."
        }), 400

    crop = request.form.get("crop", "Tomato")

    if crop.lower() != "tomato":
        return jsonify({
            "error": "The trained disease detection model currently supports tomato only.",
            "supported_crop": "Tomato"
        }), 400

    uploaded_file = request.files["image"]

    if uploaded_file.filename == "":
        return jsonify({
            "error": "No image selected."
        }), 400

    try:
        # Read uploaded image
        image = Image.open(uploaded_file).convert("RGB")

        # Resize to 160 x 160
        image = image.resize((160, 160))

        # Convert image to float32 array
        image_array = np.array(
            image,
            dtype=np.float32
        )

        # IMPORTANT: Match training preprocessing
        image_array = image_array / 255.0

        # Add batch dimension
        image_array = np.expand_dims(image_array, axis=0)

        # Run model prediction
        predictions = model.predict(
            image_array,
            verbose=0
        )

        probabilities = predictions[0]

        # Check output classes
        if len(probabilities) != len(CLASS_NAMES):
            return jsonify({
                "error": "Model output does not match the configured class list.",
                "model_output_count": len(probabilities),
                "configured_class_count": len(CLASS_NAMES)
            }), 500

        # Find predicted disease
        predicted_index = int(np.argmax(probabilities))

        disease = CLASS_NAMES[predicted_index]

        confidence = float(probabilities[predicted_index]) * 100

        return jsonify({
            "success": True,
            "crop": "Tomato",
            "disease": disease,
            "prediction": disease,
            "confidence": round(confidence, 2),
            "message": "This is a prototype result. Please consult an agricultural expert for confirmation.",
            "severity": None,
            "severity_message": "Severity is not estimated by this model."
        })

    except Exception as error:
        print("Detection error:", error)

        return jsonify({
            "error": "Unable to process this image. Please upload a clear leaf image."
        }), 500
