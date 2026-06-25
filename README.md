# Handwritten Character Recognition

CNN-based recognition of handwritten digits (MNIST) and characters (EMNIST),
with an optional CRNN extension for full word/sentence recognition.

---

## Project Structure

```
handwritten-char-recognition/
├── models/
│   └── cnn_model.py       # CharCNN  +  CRNN architectures
├── utils/
│   └── helpers.py         # Preprocessing, checkpoints, plotting
├── templates/
│   └── index.html         # Flask web-app UI
├── .vscode/
│   └── launch.json        # VS Code run configurations
├── train.py               # Training entry-point
├── predict.py             # CLI inference
├── evaluate.py            # Test-set evaluation + confusion matrix
├── app.py                 # Flask web app (draw & predict in browser)
└── requirements.txt
```

---

## Quick Start

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

For GPU (CUDA 12.x):

```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
```

---

### 2. Train

**MNIST – digits (0-9)**

```bash
python train.py --dataset mnist --epochs 15
```

**EMNIST – balanced (47 classes)**

```bash
python train.py --dataset emnist --split balanced --epochs 20
```

Checkpoints are saved to `checkpoints/`.  
Datasets are auto-downloaded to `data/`.

Available EMNIST splits: `balanced` · `letters` · `digits` · `byclass`

---

### 3. Predict

Single image:

```bash
python predict.py --checkpoint checkpoints/mnist_best.pth --image my_digit.png
```

Folder of images:

```bash
python predict.py --checkpoint checkpoints/emnist_best.pth --folder ./test_images/
```

---

### 4. Evaluate

```bash
python evaluate.py --checkpoint checkpoints/mnist_best.pth --dataset mnist
```

Outputs saved to `eval_outputs/`:
- `confusion_matrix.png`
- `predictions.png` (16-image grid)
- Per-class precision / recall / F1 printed to console

---

### 5. Web App (draw in the browser)

```bash
python app.py
# Open http://localhost:5000
```

Draw a character in the canvas → click **Recognise** → see top-5 predictions.

---

## Model Architectures

### CharCNN (single character)

| Layer | Output |
|-------|--------|
| Conv2d 3×3 → BN → ReLU → MaxPool | 32 × 14 × 14 |
| Conv2d 3×3 → BN → ReLU → MaxPool | 64 × 7 × 7 |
| Conv2d 3×3 → BN → ReLU          | 128 × 7 × 7 |
| AdaptiveAvgPool 3×3              | 128 × 3 × 3 |
| FC 1152 → 256 → Dropout          | 256 |
| FC 256 → num_classes             | num_classes |

Expected accuracy: **~99% on MNIST**, **~87% on EMNIST-balanced**.

### CRNN (word / sequence)

```
Input (B, 1, 32, W)
  └─ CNN backbone  →  feature columns  (B, 512, 1, W')
  └─ Permute       →  sequence         (W', B, 512)
  └─ BiLSTM × 2   →  logits           (W', B, num_classes)
  └─ CTC Loss / Decoding
```

---

## VS Code Integration

Five launch configurations are pre-configured in `.vscode/launch.json`:

| Config | Description |
|--------|-------------|
| Train – MNIST | 15 epochs on MNIST |
| Train – EMNIST | 20 epochs, balanced split |
| Predict – single image | Prompts for image path |
| Evaluate – MNIST | Full test-set eval |
| Flask Web App | Launches browser UI |

Press **F5** in VS Code and select from the dropdown.

---

## Extending to Word Recognition

1. Prepare a word-image dataset (e.g. IAM Handwriting DB).
2. Instantiate `CRNN` from `models/cnn_model.py`.
3. Use `torch.nn.CTCLoss` during training.
4. Decode outputs with greedy or beam-search CTC decoding.

```python
from models.cnn_model import CRNN
model = CRNN(num_classes=37)   # 26 letters + 10 digits + 1 CTC blank
```

---

## Hyperparameters

| Parameter | Default | Description |
|-----------|---------|-------------|
| `--epochs` | 15 | Training epochs |
| `--batch_size` | 128 | Mini-batch size |
| `--lr` | 1e-3 | Initial learning rate (AdamW) |
| `--dataset` | mnist | `mnist` or `emnist` |
| `--split` | balanced | EMNIST split |

Scheduler: **CosineAnnealingLR** over all epochs.  
Augmentation: random rotation ±10°, random affine translate 10%.
