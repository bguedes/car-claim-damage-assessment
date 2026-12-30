"""The API called by the web application."""
import base64
import binascii

from flask import Flask, jsonify, request
from PIL import Image

from model import assess, build_model

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 20 * 1024 * 1024
model = build_model()


@app.get("/health")
def health():
    return jsonify(status="ok")


@app.post("/receive/claim/image")
def receive_claim():
    claim = request.get_json(silent=True)
    image = claim.get("carImageBased64encoding") if isinstance(claim, dict) else None
    if not isinstance(image, str):
        return jsonify(error="carImageBased64encoding is missing"), 400
    try:
        data = base64.b64decode(image, validate=True)
        return jsonify(claimId=claim.get("claimId"), **assess(model, data))
    except (binascii.Error, OSError, Image.DecompressionBombError):
        return jsonify(error="This file is not a readable image"), 400
