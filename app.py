import base64, io
import numpy as np
import tensorflow as tf
from flask import Flask, request, jsonify, render_template
from PIL import Image

app = Flask(__name__)
model = tf.keras.models.load_model("digit_model.keras")

@app.route("/")
def home():
    return render_template("index.html")

@app.route("/predict", methods=["POST"])
def predict():
    data = request.json["image"].split(",")[1]
    img = Image.open(io.BytesIO(base64.b64decode(data)))
    img = img.convert("L").resize((28, 28))
    x = np.array(img).reshape(1, 28, 28, 1) / 255.0
    probs = model.predict(x, verbose=0)[0]
    return jsonify({
        "digit": int(np.argmax(probs)),
        "confidence": float(np.max(probs))
    })

if __name__ == "__main__":
    app.run()