"""
train.py – Train CharCNN on MNIST or EMNIST
Usage:
    python train.py --dataset mnist --epochs 15
    python train.py --dataset emnist --split balanced --epochs 20
"""

import argparse
import os
import time

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

from models.cnn_model import CharCNN
from utils.helpers import (
    save_checkpoint, load_checkpoint, plot_metrics, get_device
)


# ── Label maps ────────────────────────────────────────────────────────────────
EMNIST_LABELS = {
    "balanced": list("0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabdefghnqrt"),
    "letters":  list("ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz"),
    "digits":   list("0123456789"),
    "byclass":  list("0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz"),
}
EMNIST_CLASSES = {k: len(v) for k, v in EMNIST_LABELS.items()}


# ── Data loaders ──────────────────────────────────────────────────────────────
def get_loaders(dataset: str, split: str, batch_size: int, data_dir: str):
    mean, std = (0.1307,), (0.3081,)

    train_tf = transforms.Compose([
        transforms.RandomRotation(10),
        transforms.RandomAffine(0, translate=(0.1, 0.1)),
        transforms.ToTensor(),
        transforms.Normalize(mean, std),
    ])
    test_tf = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean, std),
    ])

    if dataset == "mnist":
        train_ds = datasets.MNIST(data_dir, train=True,  download=True, transform=train_tf)
        test_ds  = datasets.MNIST(data_dir, train=False, download=True, transform=test_tf)
    else:  # emnist
        train_ds = datasets.EMNIST(data_dir, split=split, train=True,  download=True, transform=train_tf)
        test_ds  = datasets.EMNIST(data_dir, split=split, train=False, download=True, transform=test_tf)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True,  num_workers=2, pin_memory=True)
    test_loader  = DataLoader(test_ds,  batch_size=batch_size, shuffle=False, num_workers=2, pin_memory=True)
    return train_loader, test_loader


# ── Training loop ─────────────────────────────────────────────────────────────
def train_epoch(model, loader, criterion, optimizer, device, scaler):
    model.train()
    total_loss = correct = total = 0

    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)
        optimizer.zero_grad()

        with torch.cuda.amp.autocast(enabled=(device.type == "cuda")):
            outputs = model(images)
            loss    = criterion(outputs, labels)

        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()

        total_loss += loss.item() * images.size(0)
        preds       = outputs.argmax(dim=1)
        correct    += (preds == labels).sum().item()
        total      += images.size(0)

    return total_loss / total, 100.0 * correct / total


@torch.no_grad()
def evaluate(model, loader, criterion, device):
    model.eval()
    total_loss = correct = total = 0

    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)
        outputs     = model(images)
        loss        = criterion(outputs, labels)
        total_loss += loss.item() * images.size(0)
        preds       = outputs.argmax(dim=1)
        correct    += (preds == labels).sum().item()
        total      += images.size(0)

    return total_loss / total, 100.0 * correct / total


# ── Entry point ───────────────────────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser(description="Train CharCNN")
    parser.add_argument("--dataset",    default="mnist",    choices=["mnist", "emnist"])
    parser.add_argument("--split",      default="balanced", choices=list(EMNIST_CLASSES))
    parser.add_argument("--epochs",     type=int, default=15)
    parser.add_argument("--batch_size", type=int, default=128)
    parser.add_argument("--lr",         type=float, default=1e-3)
    parser.add_argument("--data_dir",   default="data/")
    parser.add_argument("--save_dir",   default="checkpoints/")
    parser.add_argument("--resume",     action="store_true")
    args = parser.parse_args()

    device = get_device()
    print(f"Training on: {device}")

    # ── Determine number of classes ───────────────────────────────────────────
    if args.dataset == "mnist":
        num_classes = 10
        label_map   = list("0123456789")
    else:
        num_classes = EMNIST_CLASSES[args.split]
        label_map   = EMNIST_LABELS[args.split]

    print(f"Dataset: {args.dataset.upper()}  |  Classes: {num_classes}")

    # ── Setup ─────────────────────────────────────────────────────────────────
    os.makedirs(args.save_dir, exist_ok=True)
    train_loader, test_loader = get_loaders(
        args.dataset, args.split, args.batch_size, args.data_dir
    )

    model     = CharCNN(num_classes=num_classes).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    scaler    = torch.cuda.amp.GradScaler(enabled=(device.type == "cuda"))

    start_epoch = 0
    best_acc    = 0.0
    history     = {"train_loss": [], "train_acc": [], "val_loss": [], "val_acc": []}

    ckpt_path = os.path.join(args.save_dir, f"{args.dataset}_best.pth")
    if args.resume and os.path.exists(ckpt_path):
        start_epoch, best_acc = load_checkpoint(ckpt_path, model, optimizer)
        print(f"Resumed from epoch {start_epoch} (best acc {best_acc:.2f}%)")

    # ── Main loop ─────────────────────────────────────────────────────────────
    for epoch in range(start_epoch, args.epochs):
        t0 = time.time()

        tr_loss, tr_acc = train_epoch(model, train_loader, criterion, optimizer, device, scaler)
        va_loss, va_acc = evaluate(model, test_loader, criterion, device)
        scheduler.step()

        history["train_loss"].append(tr_loss)
        history["train_acc"].append(tr_acc)
        history["val_loss"].append(va_loss)
        history["val_acc"].append(va_acc)

        elapsed = time.time() - t0
        print(
            f"Epoch [{epoch+1:03d}/{args.epochs}]  "
            f"train loss={tr_loss:.4f} acc={tr_acc:.2f}%  |  "
            f"val loss={va_loss:.4f} acc={va_acc:.2f}%  |  "
            f"{elapsed:.1f}s"
        )

        if va_acc > best_acc:
            best_acc = va_acc
            save_checkpoint(ckpt_path, model, optimizer, epoch + 1, best_acc, label_map)
            print(f"  ✔ Saved best model  (val acc {best_acc:.2f}%)")

    print(f"\nTraining complete. Best val accuracy: {best_acc:.2f}%")
    plot_metrics(history, save_path=os.path.join(args.save_dir, "training_curves.png"))


if __name__ == "__main__":
    main()
