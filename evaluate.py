"""
evaluate.py – Full evaluation on the test set.
Outputs accuracy, per-class metrics, confusion matrix, and a prediction grid.

Usage:
    python evaluate.py --checkpoint checkpoints/mnist_best.pth --dataset mnist
    python evaluate.py --checkpoint checkpoints/emnist_best.pth --dataset emnist --split balanced
"""

import argparse
import os

import torch
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from sklearn.metrics import classification_report

from models.cnn_model import CharCNN
from utils.helpers import (
    get_device, load_checkpoint, load_label_map,
    compute_confusion_matrix, plot_confusion_matrix, show_predictions,
)


def main():
    parser = argparse.ArgumentParser(description="Evaluate CharCNN checkpoint")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--dataset",    default="mnist",    choices=["mnist", "emnist"])
    parser.add_argument("--split",      default="balanced")
    parser.add_argument("--batch_size", type=int, default=256)
    parser.add_argument("--data_dir",   default="data/")
    parser.add_argument("--out_dir",    default="eval_outputs/")
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    device    = get_device()
    label_map = load_label_map(args.checkpoint)
    model     = CharCNN(num_classes=len(label_map)).to(device)
    load_checkpoint(args.checkpoint, model)
    model.eval()

    tf = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.1307,), (0.3081,)),
    ])

    if args.dataset == "mnist":
        test_ds = datasets.MNIST(args.data_dir, train=False, download=True, transform=tf)
    else:
        test_ds = datasets.EMNIST(args.data_dir, split=args.split, train=False, download=True, transform=tf)

    loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False, num_workers=2)

    # ── Collect predictions ───────────────────────────────────────────────────
    all_preds, all_labels = [], []
    sample_imgs = sample_preds = sample_labels = None

    with torch.no_grad():
        for i, (images, labels) in enumerate(loader):
            preds = model(images.to(device)).argmax(dim=1).cpu()
            all_preds.append(preds)
            all_labels.append(labels)
            if i == 0:
                sample_imgs   = images[:16]
                sample_preds  = preds[:16]
                sample_labels = labels[:16]

    all_preds  = torch.cat(all_preds)
    all_labels = torch.cat(all_labels)

    # ── Overall accuracy ──────────────────────────────────────────────────────
    acc = (all_preds == all_labels).float().mean().item() * 100
    print(f"\nTest Accuracy: {acc:.2f}%")

    # ── Classification report ─────────────────────────────────────────────────
    print("\nClassification Report:")
    print(classification_report(
        all_labels.numpy(), all_preds.numpy(),
        target_names=label_map, zero_division=0
    ))

    # ── Confusion matrix ──────────────────────────────────────────────────────
    cm = compute_confusion_matrix(model, loader, len(label_map), device)
    plot_confusion_matrix(
        cm, label_map,
        save_path=os.path.join(args.out_dir, "confusion_matrix.png")
    )

    # ── Sample prediction grid ────────────────────────────────────────────────
    show_predictions(
        sample_imgs, sample_preds, sample_labels, label_map,
        save_path=os.path.join(args.out_dir, "predictions.png")
    )

    print(f"\nOutputs saved to '{args.out_dir}'")


if __name__ == "__main__":
    main()
