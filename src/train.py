"""
Train EfficientNet-B0 on the waste classification dataset with two-stage
transfer learning (head warmup -> fine-tuning last blocks), class-weighted
cross-entropy, early stopping on validation macro-F1, and ONNX export.
"""

import json
import random
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch
import torch.nn as nn
from PIL import Image, ImageOps
from sklearn.metrics import f1_score
from torch.utils.data import DataLoader, Dataset
from torchvision import models, transforms

SPLITS_PATH = Path("artifacts/splits.json")
ARTIFACTS_DIR = Path("artifacts")
BEST_MODEL_PATH = ARTIFACTS_DIR / "best_model.pt"
ONNX_MODEL_PATH = ARTIFACTS_DIR / "waste_classifier.onnx"

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


class WasteDataset(Dataset):
    """Dataset loading images from splits.json with EXIF orientation support."""

    def __init__(self, samples: list[dict], transform=None) -> None:
        self.samples = samples
        self.transform = transform

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, int]:
        item = self.samples[idx]
        with Image.open(item["path"]) as img:
            img = ImageOps.exif_transpose(img).convert("RGB")
        if self.transform:
            img = self.transform(img)
        return img, item["label"]


def get_transforms() -> tuple[transforms.Compose, transforms.Compose]:
    train_tf = transforms.Compose([
        transforms.RandomResizedCrop(224, scale=(0.8, 1.0)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomVerticalFlip(p=0.2),
        transforms.RandomRotation(15),
        transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.05),
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])
    val_tf = transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])
    return train_tf, val_tf


def compute_class_weights(train_samples: list[dict], num_classes: int) -> torch.Tensor:
    counts = np.zeros(num_classes, dtype=np.float32)
    for s in train_samples:
        counts[s["label"]] += 1
    weights = counts.sum() / (num_classes * counts)
    return torch.tensor(weights, dtype=torch.float32)


def run_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    optimizer: torch.optim.Optimizer | None = None,
) -> tuple[float, float, float]:
    is_train = optimizer is not None
    model.train() if is_train else model.eval()

    total_loss = 0.0
    all_preds = []
    all_labels = []

    with torch.set_grad_enabled(is_train):
        for images, labels in loader:
            images = images.to(device)
            labels = labels.to(device)

            if is_train:
                optimizer.zero_grad()

            logits = model(images)
            loss = criterion(logits, labels)

            if is_train:
                loss.backward()
                optimizer.step()

            total_loss += loss.item() * images.size(0)
            preds = logits.argmax(dim=1).cpu().numpy()
            all_preds.extend(preds)
            all_labels.extend(labels.cpu().numpy())

    avg_loss = total_loss / len(loader.dataset)
    acc = float(np.mean(np.array(all_preds) == np.array(all_labels)))
    macro_f1 = float(f1_score(all_labels, all_preds, average="macro"))
    return avg_loss, acc, macro_f1


def export_to_onnx(model: nn.Module, classes: list[str], device: torch.device) -> None:
    model.eval()
    dummy_input = torch.randn(1, 3, 224, 224, device=device)

    torch.onnx.export(
        model,
        dummy_input,
        str(ONNX_MODEL_PATH),
        export_params=True,
        opset_version=17,
        do_constant_folding=True,
        input_names=["input"],
        output_names=["logits"],
        dynamic_axes={"input": {0: "batch_size"}, "logits": {0: "batch_size"}},
    )

    # Verify ONNX output matches PyTorch
    with torch.no_grad():
        pt_out = model(dummy_input).cpu().numpy()

    session = ort.InferenceSession(str(ONNX_MODEL_PATH), providers=["CPUExecutionProvider"])
    ort_out = session.run(["logits"], {"input": dummy_input.cpu().numpy()})[0]
    max_diff = float(np.max(np.abs(pt_out - ort_out)))
    print(f"Exported ONNX model to {ONNX_MODEL_PATH} (max diff vs PyTorch: {max_diff:.6f})")

    # Save class metadata alongside ONNX model
    meta_path = ARTIFACTS_DIR / "model_meta.json"
    meta_path.write_text(json.dumps({"classes": classes}, indent=2), encoding="utf-8")


def main() -> None:
    if not SPLITS_PATH.exists():
        raise FileNotFoundError(f"Run src/data_check.py first: {SPLITS_PATH} not found.")

    splits = json.loads(SPLITS_PATH.read_text(encoding="utf-8"))
    seed = splits["seed"]
    classes = splits["classes"]
    num_classes = len(classes)
    set_seed(seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    train_tf, val_tf = get_transforms()
    train_ds = WasteDataset(splits["train"], transform=train_tf)
    val_ds = WasteDataset(splits["val"], transform=val_tf)

    batch_size = 32
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=0)

    class_weights = compute_class_weights(splits["train"], num_classes).to(device)
    criterion = nn.CrossEntropyLoss(weight=class_weights)

    model = models.efficientnet_b0(weights=models.EfficientNet_B0_Weights.IMAGENET1K_V1)
    in_features = model.classifier[1].in_features
    model.classifier[1] = nn.Linear(in_features, num_classes)
    model = model.to(device)

    best_val_f1 = -1.0
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)

    # Stage 1: Train classifier head
    print("\n--- Stage 1: Training classifier head (5 epochs) ---")
    for param in model.features.parameters():
        param.requires_grad = False

    optimizer = torch.optim.AdamW(model.classifier.parameters(), lr=1e-3, weight_decay=1e-4)
    for epoch in range(1, 6):
        t0 = time.time()
        tr_loss, tr_acc, tr_f1 = run_epoch(model, train_loader, criterion, device, optimizer)
        val_loss, val_acc, val_f1 = run_epoch(model, val_loader, criterion, device)
        dt = time.time() - t0
        print(
            f"Epoch {epoch:02d}/05 ({dt:.1f}s) | "
            f"Train loss={tr_loss:.4f} acc={tr_acc:.4f} f1={tr_f1:.4f} | "
            f"Val loss={val_loss:.4f} acc={val_acc:.4f} f1={val_f1:.4f}"
        )
        if val_f1 > best_val_f1:
            best_val_f1 = val_f1
            torch.save(model.state_dict(), BEST_MODEL_PATH)

    # Stage 2: Unfreeze last 3 blocks and fine-tune
    print("\n--- Stage 2: Fine-tuning last blocks (up to 15 epochs, early stopping patience=4) ---")
    for param in model.features[-3:].parameters():
        param.requires_grad = True

    optimizer = torch.optim.AdamW(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=1e-4,
        weight_decay=1e-4,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=15)

    patience = 4
    epochs_no_improve = 0

    for epoch in range(1, 16):
        t0 = time.time()
        tr_loss, tr_acc, tr_f1 = run_epoch(model, train_loader, criterion, device, optimizer)
        val_loss, val_acc, val_f1 = run_epoch(model, val_loader, criterion, device)
        scheduler.step()
        dt = time.time() - t0

        marker = ""
        if val_f1 > best_val_f1:
            best_val_f1 = val_f1
            torch.save(model.state_dict(), BEST_MODEL_PATH)
            epochs_no_improve = 0
            marker = " *"
        else:
            epochs_no_improve += 1

        print(
            f"Epoch {epoch:02d}/15 ({dt:.1f}s) | "
            f"Train loss={tr_loss:.4f} acc={tr_acc:.4f} f1={tr_f1:.4f} | "
            f"Val loss={val_loss:.4f} acc={val_acc:.4f} f1={val_f1:.4f}{marker}"
        )

        if epochs_no_improve >= patience:
            print(f"Early stopping triggered after {epoch} epochs in Stage 2.")
            break

    print(f"\nBest validation macro-F1: {best_val_f1:.4f}")
    model.load_state_dict(torch.load(BEST_MODEL_PATH, map_location=device, weights_only=True))
    export_to_onnx(model.cpu(), classes, torch.device("cpu"))


if __name__ == "__main__":
    main()
