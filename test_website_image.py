
import tensorflow as tf
import numpy as np
from PIL import Image
import json

model = tf.keras.models.load_model("cropdoctor_best_model.keras")

with open("class_names.json", "r") as f:
    class_names = json.load(f)

image = Image.open("website_test.jpg").convert("RGB")
image = image.resize((160, 160))

image_array = np.asarray(image, dtype=np.float32) / 255.0
image_array = np.expand_dims(image_array, axis=0)

predictions = model.predict(image_array, verbose=0)[0]

index = int(np.argmax(predictions))

print("Direct model prediction:", class_names[index])
print("Confidence:", round(float(predictions[index]) * 100, 2), "%")
