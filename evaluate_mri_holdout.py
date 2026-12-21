#!/usr/bin/env python3
"""
NeuroScan AI — Binary Brain MRI Holdout Evaluation Script

Evaluates an exported binary Brain MRI ONNX CNN model against a held-out
MRI manifest (internal_test_manifest.json), reporting ONLY genuinely measured
metrics:
  - Accuracy
  - Precision (positive class = TUMOUR)
  - Recall / Sensitivity (positive class = TUMOUR)
  - Specificity (negative class = NO_TUMOUR)
  - F1 Score
  - 2x2 Confusion Matrix over ["NO_TUMOUR", "TUMOUR"]
  - Exact preprocessing configuration & patient-independence status flag

Uses the exact same PIL Image.convert("RGB") + direct bilinear Resize((size, size))
+ ImageNet normalization contract (no letterboxing) defined in train_mri_cnn.py and server/aiPipeline.ts.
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
REQUIRED_EVAL_PACKAGES = ("onnxruntime", "numpy", "sklearn", "PIL")


def check_eval_dependencies() -> list[str]:
    return [pkg for pkg in REQUIRED_EVAL_PACKAGES if importlib.util.find_spec(pkg) is None]


def evaluate_mri_onnx(
    onnx_model: Path,
    test_manifest: Path,
    output_report: Path,
    image_size: int | None = None,
    model_metadata: Path | None = None,
) -> dict[str, Any]:
    missing = check_eval_dependencies()
    if missing:
        raise RuntimeError(f"Missing evaluation packages: {', '.join(missing)}")

    import numpy as np  # type: ignore
    import onnxruntime as ort  # type: ignore
    from PIL import Image  # type: ignore
    from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score  # type: ignore

    meta_preproc: dict[str, Any] = {}
    if model_metadata is not None and model_metadata.is_file():
        meta_json = json.loads(model_metadata.read_text(encoding="utf-8"))
        meta_preproc = meta_json.get("preprocessing", {})

    resolved_size = int(image_size or meta_preproc.get("image_size") or 224)
    mean_vals = meta_preproc.get("normalize_mean", IMAGENET_MEAN)
    std_vals = meta_preproc.get("normalize_std", IMAGENET_STD)

    manifest = json.loads(test_manifest.read_text(encoding="utf-8"))
    if manifest.get("modality_domain") != "MRI":
        raise ValueError(f"Expected MRI manifest, got modality_domain={manifest.get('modality_domain')!r}")
    if manifest.get("classes") != list(TARGET_CLASSES):
        raise ValueError(f"Expected binary classes {list(TARGET_CLASSES)!r}, got {manifest.get('classes')!r}")

    records = manifest.get("records", [])
    if not records:
        raise ValueError("Test manifest contains zero records.")

    sess = ort.InferenceSession(str(onnx_model), providers=["CPUExecutionProvider"])
    input_name = sess.get_inputs()[0].name

    mean = np.array(mean_vals, dtype=np.float32).reshape(1, 3, 1, 1)
    std = np.array(std_vals, dtype=np.float32).reshape(1, 3, 1, 1)

    y_true: list[int] = []
    y_pred: list[int] = []

    for rec in records:
        with Image.open(rec["image_path"]) as img:
            rgb = img.convert("RGB").resize((resolved_size, resolved_size), resample=Image.Resampling.BILINEAR)
            arr = np.asarray(rgb, dtype=np.float32) / 255.0
        chw = np.transpose(arr, (2, 0, 1))[None, ...]
        tensor = (chw - mean) / std
        logits = sess.run(None, {input_name: tensor})[0][0]
        pred_idx = int(np.argmax(logits))
        y_true.append(int(rec["label_index"]))
        y_pred.append(pred_idx)

    cm = confusion_matrix(y_true, y_pred, labels=[0, 1]).tolist()
    tn, fp = cm[0][0], cm[0][1]
    fn, tp = cm[1][0], cm[1][1]
    specificity = tn / max(tn + fp, 1)

    report = {
        "modality_domain": "MRI",
        "classification_task": "BINARY_MRI_TUMOUR_CLASSIFICATION",
        "classes": list(TARGET_CLASSES),
        "test_split": manifest.get("split"),
        "num_images": len(records),
        "binary_counts": {TARGET_CLASSES[k]: Counter(y_true).get(k, 0) for k in (0, 1)},
        "preprocessing": {
            "image_size": resolved_size,
            "color_mode": "pil_rgb_direct",
            "resize_method": "direct_resize_224x224_bilinear",
            "letterboxing": False,
            "normalize_mean": mean_vals,
            "normalize_std": std_vals,
        },
        "patient_independence_verified": bool(manifest.get("patient_independence_verified", False)),
        "limitation_note": (
            "Patient IDs are unavailable; duplicate removal alone cannot guarantee patient-independent validation."
            if not manifest.get("patient_independence_verified", False)
            else "Patient IDs present across evaluated records."
        ),
        "metrics": {
            "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
            "precision": round(float(precision_score(y_true, y_pred, pos_label=1, zero_division=0)), 4),
            "recall": round(float(recall_score(y_true, y_pred, pos_label=1, zero_division=0)), 4),
            "specificity": round(float(specificity), 4),
            "f1_score": round(float(f1_score(y_true, y_pred, pos_label=1, zero_division=0)), 4),
            "confusion_matrix": {"labels": list(TARGET_CLASSES), "matrix": cm},
            "counts": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
        },
    }
    output_report.parent.mkdir(parents=True, exist_ok=True)
    output_report.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Evaluate binary Brain MRI ONNX CNN on held-out test manifest.")
    parser.add_argument("--onnx-model", required=True, type=Path)
    parser.add_argument("--test-manifest", required=True, type=Path)
    parser.add_argument("--output-report", required=True, type=Path)
    parser.add_argument("--model-metadata", type=Path, default=None)
    parser.add_argument("--image-size", type=int, default=None)
    args = parser.parse_args(argv)

    missing = check_eval_dependencies()
    if missing:
        print(json.dumps({"status": "MISSING_EVAL_DEPENDENCIES", "missing": missing}, indent=2), file=sys.stderr)
        return 2

    report = evaluate_mri_onnx(
        args.onnx_model,
        args.test_manifest,
        args.output_report,
        image_size=args.image_size,
        model_metadata=args.model_metadata,
    )
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
