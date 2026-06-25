"""
utils/helpers.py – Shared utility functions
"""

import os
import json
from typing import Dict, List, Tuple, Optional

import torch
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image, ImageOps


# ── Device ────────────────────────────────────────────────────────────────────
def get_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


# ── Checkpoints ───────────────────────────────────────────────────────────────
def save_checkpoint(
    path: str,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    epoch: int,
    best_acc: float,
    label_map: List[str],
) -> None:
    torch.save(
        {
            "epoch":      epoch,
            "state_dict": model.state_dict(),
            "optimizer":  optimizer.state_dict(),
            "best_acc":   best_acc,
            "label_map":  label_map,
            "num_classes": len(label_map),
        },
        path,
    )


def load_checkpoint(
    path: str,
    model: torch.nn.Module,
    optimizer: Optional[torch.optim.Optimizer] = None,
) -> Tuple[int, float]:
    ckpt = torch.load(path, map_location="cpu")
    model.load_state_dict(ckpt["state_dict"])
    if optimizer and "optimizer" in ckpt:
        optimizer.load_state_dict(ckpt["optimizer"])
    return ckpt.get("epoch", 0), ckpt.get("best_acc", 0.0)


def load_label_map(path: str) -> List[str]:
    ckpt = torch.load(path, map_location="cpu")
    return ckpt.get("label_map", [str(i) for i in range(ckpt.get("num_classes", 10))])


# ── Image preprocessing ───────────────────────────────────────────────────────
def preprocess_image(
    image: Image.Image,
    target_size: Tuple[int, int] = (28, 28),
    invert: bool = True,
) -> torch.Tensor:
    """
    Convert a PIL image to a normalised (1, 1, H, W) tensor ready for inference.
    Steps:
        1. Grayscale
        2. Optional invert (white digit on black → black digit on white for MNIST)
        3. Resize
        4. Normalise with MNIST statistics
    """
    img = image.convert("L")
    if invert:
        img = ImageOps.invert(img)
    img = img.resize(target_size, Image.LANCZOS)
    arr = np.array(img, dtype=np.float32) / 255.0
    arr = (arr - 0.1307) / 0.3081
    tensor = torch.tensor(arr).unsqueeze(0).unsqueeze(0)  # (1, 1, H, W)
    return tensor


def preprocess_canvas(
    pixel_data: List[List[int]],
    target_size: Tuple[int, int] = (28, 28),
) -> torch.Tensor:
    """Convert raw RGBA pixel list (from HTML canvas) to model-ready tensor."""
    arr = np.array(pixel_data, dtype=np.uint8)
    # RGBA → alpha channel as grayscale
    if arr.ndim == 2 and arr.shape[1] == 4:
        alpha = arr[:, 3].reshape(int(arr.shape[0] ** 0.5), -1)
    else:
        alpha = arr.reshape(target_size)
    img = Image.fromarray(alpha, mode="L")
    return preprocess_image(img, target_size=target_size, invert=False)


# ── Plotting ──────────────────────────────────────────────────────────────────
def plot_metrics(
    history: Dict[str, List[float]],
    save_path: str = "training_curves.png",
) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))

    ax1.plot(history["train_loss"], label="Train")
    ax1.plot(history["val_loss"],   label="Val")
    ax1.set_title("Loss")
    ax1.set_xlabel("Epoch")
    ax1.legend()

    ax2.plot(history["train_acc"], label="Train")
    ax2.plot(history["val_acc"],   label="Val")
    ax2.set_title("Accuracy (%)")
    ax2.set_xlabel("Epoch")
    ax2.legend()

    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()
    print(f"Training curves saved → {save_path}")


def show_predictions(
    images:     torch.Tensor,
    preds:      torch.Tensor,
    labels:     torch.Tensor,
    label_map:  List[str],
    n:          int = 16,
    save_path:  str = "predictions.png",
) -> None:
    cols = min(n, 8)
    rows = (n + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 1.5, rows * 1.5))
    axes = axes.flatten()

    for i in range(n):
        img = images[i].squeeze().cpu().numpy()
        pred_lbl  = label_map[preds[i].item()]  if label_map else str(preds[i].item())
        true_lbl  = label_map[labels[i].item()] if label_map else str(labels[i].item())
        color = "green" if pred_lbl == true_lbl else "red"
        axes[i].imshow(img, cmap="gray")
        axes[i].set_title(f"P:{pred_lbl} T:{true_lbl}", color=color, fontsize=7)
        axes[i].axis("off")

    for j in range(n, len(axes)):
        axes[j].axis("off")

    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()
    print(f"Predictions grid saved → {save_path}")


# ── Confusion matrix ──────────────────────────────────────────────────────────
def compute_confusion_matrix(
    model:      torch.nn.Module,
    loader,
    num_classes: int,
    device:     torch.device,
) -> np.ndarray:
    cm = np.zeros((num_classes, num_classes), dtype=np.int64)
    model.eval()
    with torch.no_grad():
        for images, labels in loader:
            images = images.to(device)
            preds  = model(images).argmax(dim=1).cpu().numpy()
            labels = labels.numpy()
            for t, p in zip(labels, preds):
                cm[t][p] += 1
    return cm


def plot_confusion_matrix(
    cm:        np.ndarray,
    label_map: List[str],
    save_path: str = "confusion_matrix.png",
) -> None:
    fig, ax = plt.subplots(figsize=(10, 8))
    im = ax.imshow(cm, interpolation="nearest", cmap="Blues")
    plt.colorbar(im, ax=ax)
    ticks = np.arange(len(label_map))
    ax.set_xticks(ticks); ax.set_xticklabels(label_map, rotation=45, ha="right")
    ax.set_yticks(ticks); ax.set_yticklabels(label_map)
    ax.set_xlabel("Predicted"); ax.set_ylabel("True")
    ax.set_title("Confusion Matrix")
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()
    print(f"Confusion matrix saved → {save_path}")
