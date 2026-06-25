"""
predict.py – Run inference on one or more images using a trained CharCNN.
Usage:
    python predict.py --checkpoint checkpoints/mnist_best.pth --image path/to/img.png
    python predict.py --checkpoint checkpoints/emnist_best.pth --folder path/to/folder/
"""

import argparse
import os
from pathlib import Path

import torch
import torch.nn.functional as F
from PIL import Image

from models.cnn_model import CharCNN
from utils.helpers import preprocess_image, load_checkpoint, load_label_map, get_device


IMG_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".tiff", ".webp"}


# ── Single image inference ────────────────────────────────────────────────────
def predict_single(
    model:     CharCNN,
    image:     Image.Image,
    label_map: list,
    device:    torch.device,
    top_k:     int = 5,
) -> dict:
    tensor = preprocess_image(image).to(device)
    with torch.no_grad():
        logits = model(tensor)
        probs  = F.softmax(logits, dim=1)[0]

    top_probs, top_idx = probs.topk(min(top_k, len(label_map)))
    predictions = [
        {"label": label_map[i.item()], "confidence": round(p.item() * 100, 2)}
        for p, i in zip(top_probs, top_idx)
    ]
    return {
        "predicted":   predictions[0]["label"],
        "confidence":  predictions[0]["confidence"],
        "top_k":       predictions,
    }


# ── Batch folder inference ────────────────────────────────────────────────────
def predict_folder(model, folder: str, label_map: list, device: torch.device):
    results = []
    for path in sorted(Path(folder).iterdir()):
        if path.suffix.lower() not in IMG_EXTENSIONS:
            continue
        try:
            img    = Image.open(path)
            result = predict_single(model, img, label_map, device)
            result["file"] = path.name
            results.append(result)
            print(f"  {path.name:30s}  → {result['predicted']}  ({result['confidence']:.1f}%)")
        except Exception as e:
            print(f"  {path.name}: ERROR – {e}")
    return results


# ── CLI ───────────────────────────────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser(description="CharCNN Inference")
    parser.add_argument("--checkpoint", required=True,
                        help="Path to .pth checkpoint file")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--image",  help="Single image path")
    group.add_argument("--folder", help="Folder of images")
    parser.add_argument("--top_k", type=int, default=5, help="Show top-K predictions")
    args = parser.parse_args()

    device    = get_device()
    label_map = load_label_map(args.checkpoint)
    model     = CharCNN(num_classes=len(label_map)).to(device)
    load_checkpoint(args.checkpoint, model)
    model.eval()

    print(f"Model loaded  |  classes: {len(label_map)}  |  device: {device}\n")

    if args.image:
        img    = Image.open(args.image)
        result = predict_single(model, img, label_map, device, top_k=args.top_k)
        print(f"Predicted: {result['predicted']}  ({result['confidence']:.1f}% confidence)")
        print("Top-K predictions:")
        for r in result["top_k"]:
            bar = "█" * int(r["confidence"] / 5)
            print(f"  {r['label']}  {r['confidence']:6.2f}%  {bar}")
    else:
        print(f"Processing folder: {args.folder}")
        results = predict_folder(model, args.folder, label_map, device)
        print(f"\nProcessed {len(results)} images.")


if __name__ == "__main__":
    main()
