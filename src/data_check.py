"""
Data validation, cross-class duplicate detection, and stratified 70/15/15 splitting.
"""

import hashlib
import json
from collections import defaultdict
from pathlib import Path
from sklearn.model_selection import train_test_split

DATASET_DIR = Path("dataset-resized")
ARTIFACTS_DIR = Path("artifacts")
SEED = 42
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def sha256_file(path: Path) -> str:
    """Compute SHA-256 hex digest of a file."""
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    if not DATASET_DIR.exists():
        raise FileNotFoundError(f"Dataset directory not found: {DATASET_DIR.resolve()}")

    classes = sorted([d.name for d in DATASET_DIR.iterdir() if d.is_dir()])
    class_to_idx = {c: i for i, c in enumerate(classes)}

    hash_to_entries: dict[str, list[tuple[Path, str]]] = defaultdict(list)
    total_files = 0

    for cls in classes:
        cls_dir = DATASET_DIR / cls
        for img_path in sorted(cls_dir.iterdir()):
            if img_path.is_file() and img_path.suffix.lower() in IMAGE_EXTENSIONS:
                total_files += 1
                digest = sha256_file(img_path)
                hash_to_entries[digest].append((img_path, cls))

    print(f"Found {total_files} images across {len(classes)} classes: {classes}")

    excluded_conflicts = []
    conflicting_hashes = set()

    for digest, entries in hash_to_entries.items():
        distinct_classes = {cls for _, cls in entries}
        if len(distinct_classes) > 1:
            conflicting_hashes.add(digest)
            pair_info = [
                {"path": str(p.as_posix()), "class": cls} for p, cls in entries
            ]
            excluded_conflicts.append({"sha256": digest, "files": pair_info})

    print(f"\nConflicting cross-class duplicate groups found: {len(excluded_conflicts)}")
    for i, conflict in enumerate(excluded_conflicts, 1):
        files_str = ", ".join(f"{f['path']} ({f['class']})" for f in conflict["files"])
        print(f"  {i}. {files_str} [excluded all copies]")

    clean_samples = []
    class_counts = defaultdict(int)

    for digest, entries in hash_to_entries.items():
        if digest in conflicting_hashes:
            continue
        for img_path, cls in entries:
            clean_samples.append({
                "path": str(img_path.as_posix()),
                "label": class_to_idx[cls],
                "class_name": cls,
            })
            class_counts[cls] += 1

    print(f"\nClean dataset size after excluding conflicts: {len(clean_samples)}")
    for cls in classes:
        print(f"  {cls:10s}: {class_counts[cls]}")

    # Stratified 70 / 15 / 15 split
    labels = [s["label"] for s in clean_samples]
    train_samples, temp_samples, _, temp_labels = train_test_split(
        clean_samples,
        labels,
        test_size=0.30,
        stratify=labels,
        random_state=SEED,
    )
    val_samples, test_samples = train_test_split(
        temp_samples,
        test_size=0.50,
        stratify=temp_labels,
        random_state=SEED,
    )

    print(
        f"\nStratified split (seed={SEED}): "
        f"train={len(train_samples)}, val={len(val_samples)}, test={len(test_samples)}"
    )

    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    splits_path = ARTIFACTS_DIR / "splits.json"
    payload = {
        "seed": SEED,
        "classes": classes,
        "class_to_idx": class_to_idx,
        "excluded_conflicts": excluded_conflicts,
        "clean_counts": dict(class_counts),
        "train": train_samples,
        "val": val_samples,
        "test": test_samples,
    }
    splits_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"Saved splits to {splits_path}")


if __name__ == "__main__":
    main()
