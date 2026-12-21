#!/usr/bin/env python3
"""
NeuroScan AI — Phase 1A Holdout Evaluation Skeleton (NOT IMPLEMENTED YET)

Planned Phase 1B/2 evaluation harness for completely unseen patient manifests
(internal_test_manifest.json or quarantined teacher_test_manifest.json) using
domain-matched ONNX weights.

Intended outputs:
  - Slice-level and patient/study-level predictions:
      tumour_detected | no_tumour_detected | indeterminate_unable_to_analyse
  - Confusion matrix (TP, TN, FP, FN) + abstention rate
  - Sensitivity, specificity, precision, recall, F1, NPV, ROC-AUC, PR-AUC

Intentionally a Phase 1A skeleton only: does not evaluate or fabricate metrics.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
from pathlib import Path
from typing import Any

REQUIRED_EVAL_PACKAGES = ("onnxruntime", "numpy", "sklearn", "pydicom", "PIL")


def check_eval_dependencies() -> dict[str, bool]:
    return {pkg: importlib.util.find_spec(pkg) is not None for pkg in REQUIRED_EVAL_PACKAGES}


def classify_with_abstention(
    prob_tumour: float,
    lower_threshold: float,
    upper_threshold: float,
) -> str:
    if prob_tumour >= upper_threshold:
        return "tumour_detected"
    if prob_tumour <= lower_threshold:
        return "no_tumour_detected"
    return "indeterminate_unable_to_analyse"


def evaluate_onnx_holdout(*_args: Any, **_kwargs: Any) -> dict[str, Any]:
    raise NotImplementedError(
        "Phase 1A skeleton only: ONNX holdout evaluation is deferred to Phase 1B after a real model is trained. "
        "No synthetic metrics or confusion matrices will be fabricated."
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Phase 1A skeleton for evaluating domain-matched ONNX CNN on unseen CT patients."
    )
    parser.add_argument("--domain", required=True, choices=("DICOM_HU", "RASTER_8BIT"))
    parser.add_argument("--onnx-model", required=True, type=Path)
    parser.add_argument("--model-meta", required=True, type=Path)
    parser.add_argument("--test-manifest", required=True, type=Path)
    parser.add_argument("--output-report", required=True, type=Path)
    parser.add_argument("--aggregation", default="topk_mean", choices=("topk_mean", "max"))
    args = parser.parse_args(argv)

    deps = check_eval_dependencies()
    missing = [k for k, ok in deps.items() if not ok]
    manifest = json.loads(args.test_manifest.read_text(encoding="utf-8"))
    if manifest.get("domain") != args.domain:
        raise ValueError(
            f"Domain mismatch: test manifest is {manifest.get('domain')!r}, expected {args.domain!r}."
        )

    print(
        json.dumps(
            {
                "status": "PHASE_1A_SKELETON_ONLY",
                "domain": args.domain,
                "test_split": manifest.get("split"),
                "test_images": len(manifest.get("records", [])),
                "aggregation": args.aggregation,
                "missing_python_dependencies": missing,
                "message": "Holdout evaluation intentionally unimplemented in Phase 1A until Phase 1B model training.",
            },
            indent=2,
        )
    )
    return 2 if missing else 0


if __name__ == "__main__":
    raise SystemExit(main())
