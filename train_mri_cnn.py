#!/usr/bin/env python3
"""
NeuroScan AI — Binary Brain MRI CNN Training Pipeline

Trains a genuine binary Brain MRI CNN (MobileNetV2 or ResNet18) targeting:
  - 0: NO_TUMOUR (from source folder: notumor)
  - 1: TUMOUR    (from source folders: glioma, meningioma, pituitary)

Original subtype metadata is preserved in manifests for class-balance
auditing only and is never exposed as a model prediction class.

Canonical Preprocessing Contract (mirrored identically in evaluate_mri_holdout.py
and server/aiPipeline.ts preprocessMriIntensityToRgbTensor):
  1. Convert input image directly to RGB (`img.convert("RGB")`).
  2. Direct bilinear resize to `(image_size, image_size)` (`transforms.Resize((image_size, image_size))`) —
     NO letterboxing or black border padding.
  3. Convert to tensor (`/ 255.0`) and normalize per channel with ImageNet mean
     `[0.485, 0.456, 0.406]` and std `[0.229, 0.224, 0.225]`.

Will NOT execute without audited MRI manifests and installed PyTorch packages,
and NEVER fabricates weights, accuracy, or confusion matrices.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any

TARGET_CLASSES = ("NO_TUMOUR", "TUMOUR")
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]
REQUIRED_PACKAGES = ("torch", "torchvision", "onnx", "numpy", "PIL", "sklearn")


def check_dependencies() -> list[str]:
    return [pkg for pkg in REQUIRED_PACKAGES if importlib.util.find_spec(pkg) is None]


def build_preprocessing_config(image_size: int) -> dict[str, Any]:
    return {
        "image_size": image_size,
        "input_channels": 3,
        "color_mode": "pil_rgb_direct",
        "resize_method": "direct_resize_224x224_bilinear",
        "letterboxing": False,
        "pixel_scale": "divide_255",
        "normalize_mean": IMAGENET_MEAN,
        "normalize_std": IMAGENET_STD,
        "tensor_layout": "NCHW",
        "class_index_mapping": {"0": "NO_TUMOUR", "1": "TUMOUR"},
    }


def validate_mri_manifest(path: Path) -> dict[str, Any]:
    data = json.loads(path.read_text(encoding="utf-8"))
    if data.get("modality_domain") != "MRI":
        raise ValueError(f"Manifest {path} has modality_domain={data.get('modality_domain')!r}, expected 'MRI'.")
    if data.get("classes") != list(TARGET_CLASSES):
        raise ValueError(f"Manifest {path} classes={data.get('classes')!r}, expected {list(TARGET_CLASSES)!r}.")
    if not data.get("records"):
        raise ValueError(f"Manifest {path} contains 0 MRI records.")
    return data


def run_training(
    train_manifest: Path,
    val_manifest: Path,
    output_dir: Path,
    backbone: str = "mobilenet_v2",
    image_size: int = 224,
    epochs: int = 12,
    batch_size: int = 16,
    lr: float = 3e-4,
    seed: int = 42,
    use_class_weights: bool = True,
) -> dict[str, Any]:
    missing = check_dependencies()
    if missing:
        raise RuntimeError(
            f"Missing required Python packages for MRI CNN training: {', '.join(missing)}. "
            "Check disk/RAM feasibility before installing PyTorch."
        )

    import numpy as np  # type: ignore
    import torch  # type: ignore
    import torch.nn as nn  # type: ignore
    from PIL import Image  # type: ignore
    from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score  # type: ignore
    from torch.utils.data import DataLoader, Dataset  # type: ignore
    from torchvision import models, transforms  # type: ignore

    torch.manual_seed(seed)
    np.random.seed(seed)

    train_data = validate_mri_manifest(train_manifest)
    val_data = validate_mri_manifest(val_manifest)

    preproc_cfg = build_preprocessing_config(image_size)

    class MriBinaryManifestDataset(Dataset):
        def __init__(self, records: list[dict[str, Any]], augment: bool) -> None:
            self.records = records
            if augment:
                self.tf = transforms.Compose([
                    transforms.Resize((image_size, image_size)),
                    transforms.RandomHorizontalFlip(p=0.5),
                    transforms.RandomRotation(degrees=10),
                    transforms.ToTensor(),
                    transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
                ])
            else:
                self.tf = transforms.Compose([
                    transforms.Resize((image_size, image_size)),
                    transforms.ToTensor(),
                    transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
                ])

        def __len__(self) -> int:
            return len(self.records)

        def __getitem__(self, idx: int) -> tuple[torch.Tensor, int]:
            rec = self.records[idx]
            with Image.open(rec["image_path"]) as img:
                rgb = img.convert("RGB")
                tensor = self.tf(rgb)
            return tensor, int(rec["label_index"])

    train_records = train_data["records"]
    val_records = val_data["records"]
    train_ds = MriBinaryManifestDataset(train_records, augment=True)
    val_ds = MriBinaryManifestDataset(val_records, augment=False)
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=0)

    if backbone == "mobilenet_v2":
        model = models.mobilenet_v2(weights=None)
        model.classifier[1] = nn.Linear(model.last_channel, len(TARGET_CLASSES))
    else:
        model = models.resnet18(weights=None)
        model.fc = nn.Linear(model.fc.in_features, len(TARGET_CLASSES))

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)

    train_binary_counts = Counter(int(r["label_index"]) for r in train_records)
    val_binary_counts = Counter(int(r["label_index"]) for r in val_records)
    total_train = len(train_records)

    if use_class_weights:
        weights_list = [
            round(total_train / (2.0 * max(train_binary_counts.get(idx, 1), 1)), 4)
            for idx in range(len(TARGET_CLASSES))
        ]
        weight_tensor = torch.tensor(weights_list, dtype=torch.float32, device=device)
        criterion = nn.CrossEntropyLoss(weight=weight_tensor)
    else:
        weights_list = [1.0, 1.0]
        criterion = nn.CrossEntropyLoss()

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)

    history: list[dict[str, float]] = []
    best_val_f1 = -1.0
    best_val_y_true: list[int] = []
    best_val_y_pred: list[int] = []
    output_dir.mkdir(parents=True, exist_ok=True)
    best_ckpt = output_dir / f"mri_binary_{backbone}_best.pt"

    for epoch in range(1, epochs + 1):
        model.train()
        tr_loss = 0.0
        tr_correct = 0
        tr_total = 0
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()
            logits = model(x)
            loss = criterion(logits, y)
            loss.backward()
            optimizer.step()
            tr_loss += float(loss.item()) * len(y)
            tr_correct += int((logits.argmax(dim=1) == y).sum().item())
            tr_total += len(y)

        model.eval()
        va_loss = 0.0
        y_true: list[int] = []
        y_pred: list[int] = []
        with torch.no_grad():
            for x, y in val_loader:
                x, y = x.to(device), y.to(device)
                logits = model(x)
                loss = criterion(logits, y)
                va_loss += float(loss.item()) * len(y)
                preds = logits.argmax(dim=1)
                y_true.extend(y.cpu().tolist())
                y_pred.extend(preds.cpu().tolist())

        tr_acc = tr_correct / max(tr_total, 1)
        va_acc = float(accuracy_score(y_true, y_pred))
        va_f1 = float(f1_score(y_true, y_pred, pos_label=1, zero_division=0))
        history.append({
            "epoch": epoch,
            "train_loss": round(tr_loss / max(tr_total, 1), 4),
            "val_loss": round(va_loss / max(len(y_true), 1), 4),
            "train_acc": round(tr_acc, 4),
            "val_acc": round(va_acc, 4),
            "val_f1": round(va_f1, 4),
        })
        if va_f1 >= best_val_f1:
            best_val_f1 = va_f1
            best_val_y_true = list(y_true)
            best_val_y_pred = list(y_pred)
            torch.save(model.state_dict(), best_ckpt)

    model.load_state_dict(torch.load(best_ckpt, map_location=device))
    model.eval()
    dummy = torch.randn(1, 3, image_size, image_size, device=device)
    onnx_path = output_dir / f"mri_binary_{backbone}.onnx"
    torch.onnx.export(
        model,
        dummy,
        str(onnx_path),
        input_names=["mri_rgb_tensor"],
        output_names=["binary_logits"],
        dynamic_axes={"mri_rgb_tensor": {0: "batch"}, "binary_logits": {0: "batch"}},
        opset_version=14,
    )

    cm = confusion_matrix(best_val_y_true, best_val_y_pred, labels=[0, 1]).tolist()
    summary = {
        "modality_domain": "MRI",
        "classification_task": "BINARY_MRI_TUMOUR_CLASSIFICATION",
        "backbone": backbone,
        "classes": list(TARGET_CLASSES),
        "preprocessing": preproc_cfg,
        "class_balance": {
            "train_counts": {TARGET_CLASSES[k]: train_binary_counts.get(k, 0) for k in (0, 1)},
            "val_counts": {TARGET_CLASSES[k]: val_binary_counts.get(k, 0) for k in (0, 1)},
            "train_source_subtype_counts": dict(Counter(r.get("source_subtype", "unknown") for r in train_records)),
            "loss_class_weights": {TARGET_CLASSES[i]: weights_list[i] for i in (0, 1)},
        },
        "patient_independence_verified": bool(train_data.get("patient_independence_verified", False)),
        "onnx_path": str(onnx_path),
        "val_metrics": {
            "accuracy": round(float(accuracy_score(best_val_y_true, best_val_y_pred)), 4),
            "precision": round(float(precision_score(best_val_y_true, best_val_y_pred, pos_label=1, zero_division=0)), 4),
            "recall": round(float(recall_score(best_val_y_true, best_val_y_pred, pos_label=1, zero_division=0)), 4),
            "f1_score": round(float(f1_score(best_val_y_true, best_val_y_pred, pos_label=1, zero_division=0)), 4),
            "confusion_matrix": {"labels": list(TARGET_CLASSES), "matrix": cm},
        },
        "history": history,
    }
    (output_dir / "mri_model_metadata.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Train binary Brain MRI CNN (NO_TUMOUR vs TUMOUR, gated on audited manifest & PyTorch).")
    parser.add_argument("--train-manifest", required=True, type=Path)
    parser.add_argument("--val-manifest", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--backbone", default="mobilenet_v2", choices=("mobilenet_v2", "resnet18"))
    parser.add_argument("--image-size", type=int, default=224)
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--no-class-weights", action="store_true")
    args = parser.parse_args(argv)

    missing = check_dependencies()
    if missing:
        print(
            json.dumps(
                {
                    "status": "TRAINING_GATED_MISSING_DEPENDENCIES",
                    "missing_packages": missing,
                    "message": "Install Python dependencies only after verifying RAM/CPU/disk feasibility.",
                },
                indent=2,
            ),
            file=sys.stderr,
        )
        return 2

    summary = run_training(
        args.train_manifest,
        args.val_manifest,
        args.output_dir,
        backbone=args.backbone,
        image_size=args.image_size,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        seed=args.seed,
        use_class_weights=not args.no_class_weights,
    )
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
