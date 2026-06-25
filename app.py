"""
app.py – Flask web application for live handwriting recognition.
Draw in the browser, get instant predictions.

Run:  python app.py
Then open  http://localhost:5000
"""

import base64
import io
import os

import torch
import numpy as np
from flask import Flask, render_template, request, jsonify
from PIL import Image

from models.cnn_model import CharCNN
from utils.helpers import preprocess_image, load_checkpoint, load_label_map, get_device
import torch.nn.functional as F

app = Flask(__name__)

# ── Global model state ────────────────────────────────────────────────────────
device    = get_device()
model     = None
label_map = []

CHECKPOINTS = {
    "mnist":  "checkpoints/mnist_best.pth",
    "emnist": "checkpoints/emnist_best.pth",
}
ACTIVE_DATASET = "mnist"


def load_model(dataset: str):
    global model, label_map, ACTIVE_DATASET
    ckpt_path = CHECKPOINTS.get(dataset)
    if not ckpt_path or not os.path.exists(ckpt_path):
        return False

    label_map = load_label_map(ckpt_path)
    model     = CharCNN(num_classes=len(label_map)).to(device)
    load_checkpoint(ckpt_path, model)
    model.eval()
    ACTIVE_DATASET = dataset
    return True


# ── Routes ────────────────────────────────────────────────────────────────────
@app.route("/")
def index():
    available = {k: os.path.exists(v) for k, v in CHECKPOINTS.items()}
    return render_template("index.html", available=available, active=ACTIVE_DATASET)


@app.route("/load_model", methods=["POST"])
def switch_model():
    dataset = request.json.get("dataset", "mnist")
    success = load_model(dataset)
    return jsonify({"success": success, "dataset": dataset, "classes": len(label_map)})


@app.route("/predict", methods=["POST"])
def predict():
    if model is None:
        return jsonify({"error": "No model loaded. Train first or check checkpoints/."}), 400

    data = request.json
    if not data or "image" not in data:
        return jsonify({"error": "Missing image data"}), 400

    # ── Decode base64 canvas image ────────────────────────────────────────────
    try:
        header, encoded = data["image"].split(",", 1)
        img_bytes = base64.b64decode(encoded)
        img       = Image.open(io.BytesIO(img_bytes)).convert("RGBA")

        # White background composite (canvas default is transparent)
        bg = Image.new("RGBA", img.size, (255, 255, 255, 255))
        bg.paste(img, mask=img.split()[3])
        img = bg.convert("L")

        tensor = preprocess_image(img, invert=True).to(device)
    except Exception as e:
        return jsonify({"error": f"Image processing failed: {e}"}), 400

    # ── Inference ─────────────────────────────────────────────────────────────
    with torch.no_grad():
        logits = model(tensor)
        probs  = F.softmax(logits, dim=1)[0]

    top_probs, top_idx = probs.topk(min(5, len(label_map)))
    top_k = [
        {"label": label_map[i.item()], "confidence": round(p.item() * 100, 2)}
        for p, i in zip(top_probs, top_idx)
    ]

    return jsonify({
        "predicted":  top_k[0]["label"],
        "confidence": top_k[0]["confidence"],
        "top_k":      top_k,
        "dataset":    ACTIVE_DATASET,
    })


@app.route("/health")
def health():
    return jsonify({
        "model_loaded": model is not None,
        "dataset":      ACTIVE_DATASET,
        "classes":      len(label_map),
        "device":       str(device),
    })


# ── Startup ───────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    # Try to auto-load a checkpoint
    for ds in ["mnist", "emnist"]:
        if load_model(ds):
            print(f"Auto-loaded {ds.upper()} checkpoint ({len(label_map)} classes)")
            break
    else:
        print("No checkpoint found – train first with:  python train.py --dataset mnist")

    app.run(debug=True, host="0.0.0.0", port=5000)
