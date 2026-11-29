import base64, io
from flask import Flask, request, jsonify, render_template
from PIL import Image
from transformers import TrOCRProcessor, VisionEncoderDecoderModel

app = Flask(__name__)
name = "microsoft/trocr-base-handwritten"
processor = TrOCRProcessor.from_pretrained(name)
model = VisionEncoderDecoderModel.from_pretrained(name)

@app.route("/")
def home():
    return render_template("sentence.html")

@app.route("/predict", methods=["POST"])
def predict():
    data = request.json["image"].split(",")[1]
    img = Image.open(io.BytesIO(base64.b64decode(data))).convert("RGB")
    pixels = processor(images=img, return_tensors="pt").pixel_values
    ids = model.generate(pixels, max_new_tokens=64)
    text = processor.batch_decode(ids, skip_special_tokens=True)[0]
    return jsonify({"text": text})

if __name__ == "__main__":
    app.run(port=5001)