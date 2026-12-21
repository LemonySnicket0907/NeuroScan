#!/usr/bin/env python3
"""
NeuroScan AI — Phase 1A Training Skeleton (NOT IMPLEMENTED YET)

Planned Phase 1B PyTorch CNN trainer for domain-separated Brain CT manifests:
  - DICOM_HU   : Stacks 3 calibrated HU windows [Brain (40/80), Subdural (75/215),
                 Bone (600/2800)] scaled to [0, 1], shape [N, 3, 224, 224].
  - RASTER_8BIT: Normalizes 8-bit grayscale display pixels directly to [0, 1]
                 (NEVER treated as Hounsfield Units), shape [N, 3, 224, 224].

Intentionally a Phase 1A skeleton only: does not train, fabricate weights,
or report invented accuracy metrics.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from pathlib import Path
from typing import Any

DICOM_WINDOWS = (
    ("brain", 40.0, 80.0),
    ("subdural", 75.0, 215.0),
    ("bone", 600.0, 2800.0),
)
REQUIRED_PACKAGES = ("torch", "torchvision", "onnx", "numpy", "pydicom", "PIL", "sklearn")


def check_training_dependencies() -> dict[str, bool]:
    return {pkg: importlib.util.find_spec(pkg) is not None for pkg in REQUIRED_PACKAGES}


def validate_manifest_domain(manifest_path: Path, expected_domain: str) -> dict[str, Any]:
    data = json.loads(manifest_path.read_text(encoding="utf-8"))
    if data.get("domain") != expected_domain:
        raise ValueError(
            f"Manifest {manifest_path} has domain={data.get('domain')!r}, expected {expected_domain!r}. "
            "DICOM_HU and RASTER_8BIT datasets must remain strictly separated."
        )
    if data.get("split") == "teacher_test" or data.get("quarantined_from_training"):
        raise ValueError("Refusing to load quarantined teacher_test manifest for training.")
    return data


def preprocess_dicom_slice_contract(*_args: Any, **_kwargs: Any) -> None:
    raise NotImplementedError("Phase 1A skeleton: DICOM 3-window HU tensor preprocessing will be implemented in Phase 1B.")


def preprocess_raster_image_contract(*_args: Any, **_kwargs: Any) -> None:
    raise NotImplementedError("Phase 1A skeleton: 8-bit raster grayscale preprocessing will be implemented in Phase 1B.")


def train_and_export_onnx(*_args: Any, **_kwargs: Any) -> None:
    raise NotImplementedError(
        "Phase 1A skeleton only: PyTorch CNN training and ONNX export are deferred to Phase 1B. "
        "No fake model weights or metrics will be generated."
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Phase 1A skeleton for offline PyTorch Brain CT CNN training (DICOM_HU or RASTER_8BIT)."
    )
    parser.add_argument("--domain", required=True, choices=("DICOM_HU", "RASTER_8BIT"))
    parser.add_argument("--train-manifest", required=True, type=Path)
    parser.add_argument("--val-manifest", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--backbone", default="resnet18", choices=("resnet18", "efficientnet_b0", "densenet121"))
    parser.add_argument("--image-size", type=int, default=224)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)

    deps = check_training_dependencies()
    missing = [k for k, ok in deps.items() if not ok]
    train_data = validate_manifest_domain(args.train_manifest, args.domain)
    val_data = validate_manifest_domain(args.val_manifest, args.domain)

    print(
        json.dumps(
            {
                "status": "PHASE_1A_SKELETON_ONLY",
                "domain": args.domain,
                "backbone": args.backbone,
                "image_size": args.image_size,
                "dicom_windows": DICOM_WINDOWS if args.domain == "DICOM_HU" else None,
                "train_images": len(train_data.get("records", [])),
                "val_images": len(val_data.get("records", [])),
                "missing_python_dependencies": missing,
                "message": "Training loop intentionally unimplemented in Phase 1A. Install requirements.txt before Phase 1B.",
            },
            indent=2,
        )
    )
    return 2 if missing else 0


if __name__ == "__main__":
    raise SystemExit(main())
