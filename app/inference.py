"""
ONNX Runtime inference module for waste classification.
Uses only Pillow, NumPy, and onnxruntime (no PyTorch dependency).
"""

import io
import json
from pathlib import Path

import numpy as np
import onnxruntime as ort
from PIL import Image, ImageOps

ONNX_MODEL_PATH = Path("artifacts/waste_classifier.onnx")
META_PATH = Path("artifacts/model_meta.json")

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - np.max(logits)
    exps = np.exp(shifted)
    return exps / np.sum(exps)


class WasteClassifier:
    """Wrapper around ONNX Runtime session for waste image classification."""

    def __init__(
        self,
        model_path: Path = ONNX_MODEL_PATH,
        meta_path: Path = META_PATH,
    ) -> None:
        if not model_path.exists():
            raise FileNotFoundError(f"ONNX model not found at {model_path}")
        if not meta_path.exists():
            raise FileNotFoundError(f"Model metadata not found at {meta_path}")

        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        self.classes: list[str] = meta["classes"]
        self.session = ort.InferenceSession(
            str(model_path), providers=["CPUExecutionProvider"]
        )

    def preprocess(self, image_bytes: bytes) -> np.ndarray:
        """Decode image bytes, respect EXIF orientation, and apply validation transforms."""
        with Image.open(io.BytesIO(image_bytes)) as img:
            img = ImageOps.exif_transpose(img).convert("RGB")

        w, h = img.size
        if w < h:
            new_w, new_h = 256, int(round(h * 256 / w))
        else:
            new_w, new_h = int(round(w * 256 / h)), 256
        img = img.resize((new_w, new_h), Image.Resampling.BILINEAR)

        left = (new_w - 224) // 2
        top = (new_h - 224) // 2
        img = img.crop((left, top, left + 224, top + 224))

        arr = np.asarray(img, dtype=np.float32) / 255.0
        arr = (arr - IMAGENET_MEAN) / IMAGENET_STD
        arr = np.transpose(arr, (2, 0, 1))
        return arr[np.newaxis, ...]

    def predict(self, image_bytes: bytes) -> dict:
        """Run inference and return predicted class, confidence, and all probabilities."""
        x = self.preprocess(image_bytes)
        logits = self.session.run(["logits"], {"input": x})[0][0]
        probs = softmax(logits)

        best_idx = int(np.argmax(probs))
        confidence = float(probs[best_idx])

        return {
            "predicted_class": self.classes[best_idx],
            "confidence": confidence,
            "low_confidence": confidence < 0.60,
            "probabilities": {
                cls: float(probs[i]) for i, cls in enumerate(self.classes)
            },
        }
