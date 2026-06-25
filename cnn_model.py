"""
CNN Model for Handwritten Character Recognition
Supports MNIST (digits 0-9) and EMNIST (letters A-Z, a-z)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class CharCNN(nn.Module):
    """
    Convolutional Neural Network for single character recognition.
    Architecture:
        - 3 Convolutional blocks with BatchNorm + MaxPool
        - Adaptive Average Pooling
        - 2 Fully Connected layers with Dropout
    Supports both MNIST (10 classes) and EMNIST (47 or 62 classes).
    """

    def __init__(self, num_classes: int = 10, dropout: float = 0.4):
        super(CharCNN, self).__init__()
        self.num_classes = num_classes

        # ── Block 1: 1 → 32 channels ──────────────────────────────────────────
        self.conv1 = nn.Conv2d(1, 32, kernel_size=3, padding=1)
        self.bn1   = nn.BatchNorm2d(32)

        # ── Block 2: 32 → 64 channels ─────────────────────────────────────────
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, padding=1)
        self.bn2   = nn.BatchNorm2d(64)

        # ── Block 3: 64 → 128 channels ────────────────────────────────────────
        self.conv3 = nn.Conv2d(64, 128, kernel_size=3, padding=1)
        self.bn3   = nn.BatchNorm2d(128)

        # ── Pooling & regularisation ───────────────────────────────────────────
        self.pool    = nn.MaxPool2d(2, 2)
        self.gap     = nn.AdaptiveAvgPool2d((3, 3))   # global-ish average pool
        self.dropout = nn.Dropout(dropout)

        # ── Classifier head ───────────────────────────────────────────────────
        self.fc1 = nn.Linear(128 * 3 * 3, 256)
        self.fc2 = nn.Linear(256, num_classes)

    # ──────────────────────────────────────────────────────────────────────────
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Block 1
        x = self.pool(F.relu(self.bn1(self.conv1(x))))
        # Block 2
        x = self.pool(F.relu(self.bn2(self.conv2(x))))
        # Block 3
        x = F.relu(self.bn3(self.conv3(x)))
        # Adaptive pooling → flat
        x = self.gap(x)
        x = x.view(x.size(0), -1)
        # FC layers
        x = self.dropout(F.relu(self.fc1(x)))
        x = self.fc2(x)
        return x

    # ──────────────────────────────────────────────────────────────────────────
    def predict(self, x: torch.Tensor):
        """Return (class_idx, confidence) for a single pre-processed image."""
        self.eval()
        with torch.no_grad():
            logits = self.forward(x)
            probs  = F.softmax(logits, dim=1)
            conf, idx = probs.max(dim=1)
        return idx.item(), conf.item()


# ──────────────────────────────────────────────────────────────────────────────
# CRNN – for sequence / word recognition
# ──────────────────────────────────────────────────────────────────────────────

class CRNN(nn.Module):
    """
    Convolutional Recurrent Neural Network for word/sequence recognition.
    Pipeline:
        CNN feature extractor  →  column-wise feature sequence
        → Bidirectional LSTM   →  CTC decoding
    """

    def __init__(self, num_classes: int = 37, rnn_hidden: int = 256):
        """
        Args:
            num_classes: alphabet size + 1 blank token for CTC.
                         Default 37 = 26 letters + 10 digits + 1 blank.
            rnn_hidden:  hidden units per LSTM direction.
        """
        super(CRNN, self).__init__()

        # ── CNN backbone ──────────────────────────────────────────────────────
        self.cnn = nn.Sequential(
            nn.Conv2d(1, 64,  3, 1, 1), nn.ReLU(), nn.MaxPool2d(2, 2),   # /2
            nn.Conv2d(64, 128, 3, 1, 1), nn.ReLU(), nn.MaxPool2d(2, 2),  # /4
            nn.Conv2d(128, 256, 3, 1, 1), nn.BatchNorm2d(256), nn.ReLU(),
            nn.Conv2d(256, 256, 3, 1, 1), nn.ReLU(), nn.MaxPool2d((2, 1)),# H/8
            nn.Conv2d(256, 512, 3, 1, 1), nn.BatchNorm2d(512), nn.ReLU(),
            nn.Conv2d(512, 512, 3, 1, 1), nn.ReLU(), nn.MaxPool2d((2, 1)),# H/16
            nn.Conv2d(512, 512, 2, 1, 0), nn.ReLU(),                      # H→1
        )

        # ── Bidirectional LSTM ────────────────────────────────────────────────
        self.rnn = nn.Sequential(
            BidirectionalLSTM(512, rnn_hidden, rnn_hidden),
            BidirectionalLSTM(rnn_hidden, rnn_hidden, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, 1, H, W)  – typical H=32
        features = self.cnn(x)                    # (B, 512, 1, W')
        features = features.squeeze(2)            # (B, 512, W')
        features = features.permute(2, 0, 1)      # (W', B, 512)  – seq first
        output   = self.rnn(features)             # (W', B, num_classes)
        return output


class BidirectionalLSTM(nn.Module):
    def __init__(self, input_size: int, hidden_size: int, output_size: int):
        super().__init__()
        self.lstm = nn.LSTM(input_size, hidden_size,
                            bidirectional=True, batch_first=False)
        self.fc   = nn.Linear(hidden_size * 2, output_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out, _ = self.lstm(x)      # (T, B, 2*H)
        T, B, H = out.size()
        out = out.view(T * B, H)
        out = self.fc(out)
        out = out.view(T, B, -1)
        return out


# ── Quick sanity check ────────────────────────────────────────────────────────
if __name__ == "__main__":
    # CharCNN – MNIST
    model = CharCNN(num_classes=10)
    dummy = torch.randn(4, 1, 28, 28)
    print(f"CharCNN output: {model(dummy).shape}")     # (4, 10)

    # CRNN – word recognition
    crnn  = CRNN(num_classes=37)
    dummy = torch.randn(2, 1, 32, 128)
    print(f"CRNN output:    {crnn(dummy).shape}")      # (T, 2, 37)
