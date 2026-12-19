"""
Evaluate the exported ONNX waste classification model on the untouched test set.
Reports overall accuracy, per-class precision/recall/F1, and saves a confusion matrix.
"""

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import onnxruntime as ort
from PIL import Image, ImageOps
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    classification_report,
    confusion_matrix,
)

SPLITS_PATH = Path("artifacts/splits.json")
ONNX_MODEL_PATH = Path("artifacts/waste_classifier.onnx")
META_PATH = Path("artifacts/model_meta.json")
CONFUSION_MATRIX_PATH = Path("artifacts/confusion_matrix.png")
METRICS_PATH = Path("artifacts/test_metrics.json")

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def preprocess_image(path: str) -> np.ndarray:
    """Apply validation preprocessing (EXIF-aware, Resize 256, CenterCrop 224, normalize)."""
    with Image.open(path) as img:
        img = ImageOps.exif_transpose(img).convert("RGB")

    # Resize shorter side to 256
    w, h = img.size
    if w < h:
        new_w, new_h = 256, int(round(h * 256 / w))
    else:
        new_w, new_h = int(round(w * 256 / h)), 256
    img = img.resize((new_w, new_h), Image.Resampling.BILINEAR)

    # Center crop 224x224
    left = (new_w - 224) // 2
    top = (new_h - 224) // 2
    img = img.crop((left, top, left + 224, top + 224))

    arr = np.asarray(img, dtype=np.float32) / 255.0
    arr = (arr - IMAGENET_MEAN) / IMAGENET_STD
    arr = np.transpose(arr, (2, 0, 1))  # HWC -> CHW
    return arr[np.newaxis, ...]  # NCHW


def main() -> None:
    if not ONNX_MODEL_PATH.exists():
        raise FileNotFoundError(f"ONNX model not found: {ONNX_MODEL_PATH}")

    splits = json.loads(SPLITS_PATH.read_text(encoding="utf-8"))
    meta = json.loads(META_PATH.read_text(encoding="utf-8"))
    classes = meta["classes"]
    test_samples = splits["test"]

    session = ort.InferenceSession(str(ONNX_MODEL_PATH), providers=["CPUExecutionProvider"])

    y_true = []
    y_pred = []

    for item in test_samples:
        x = preprocess_image(item["path"])
        logits = session.run(["logits"], {"input": x})[0][0]
        pred = int(np.argmax(logits))
        y_true.append(item["label"])
        y_pred.append(pred)

    acc = float(accuracy_score(y_true, y_pred))
    report_str = classification_report(y_true, y_pred, target_names=classes, digits=4)
    report_dict = classification_report(
        y_true, y_pred, target_names=classes, output_dict=True
    )

    print(f"Test Set Size: {len(test_samples)}")
    print(f"Test Accuracy: {acc:.4f} ({acc * 100:.2f}%)\n")
    print("Per-Class Classification Report:")
    print(report_str)

    cm = confusion_matrix(y_true, y_pred)
    fig, ax = plt.subplots(figsize=(8, 6))
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=classes)
    disp.plot(ax=ax, cmap="Blues", xticks_rotation=45)
    ax.set_title(f"Waste Classification Test Confusion Matrix (Acc: {acc * 100:.2f}%)")
    plt.tight_layout()
    fig.savefig(CONFUSION_MATRIX_PATH, dpi=150)
    plt.close(fig)
    print(f"Saved confusion matrix to {CONFUSION_MATRIX_PATH}")

    METRICS_PATH.write_text(
        json.dumps({"accuracy": acc, "report": report_dict}, indent=2),
        encoding="utf-8",
    )
    print(f"Saved test metrics to {METRICS_PATH}")


if __name__ == "__main__":
    main()
