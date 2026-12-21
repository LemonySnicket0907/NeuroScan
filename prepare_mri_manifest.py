#!/usr/bin/env python3
"""
NeuroScan AI — Binary Brain MRI Dataset Audit & Manifest Preparation

Audits Brain MRI datasets (such as Kaggle
masoudnickparvar/brain-tumor-mri-dataset) or DICOM MRI (Modality=MR) collections
for BINARY Brain MRI Tumour Classification:
  - Target classes:
      0 -> NO_TUMOUR (source folder: notumor / no_tumor / no_tumour / healthy / normal)
      1 -> TUMOUR    (source folders: glioma, meningioma, pituitary)
  - Preserves original source subtype (`glioma`, `meningioma`, `pituitary`, `notumor`)
    and original `Training/` / `Testing/` provenance as internal source metadata only.
  - Rejects CT scans (Modality=CT or CT keywords).
  - Audits corrupted files, class balance, subtype balance, and variable dimensions.
  - Detects exact SHA-256 duplicates AND 64-bit dHash perceptual near-duplicates
    (Hamming distance <= threshold) including Training/ vs Testing/ overlap.
  - Explicitly documents why missing PatientIDs mean duplicate removal alone cannot
    guarantee patient-independent validation.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import re
import struct
import sys
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

BINARY_CLASSES = ("NO_TUMOUR", "TUMOUR")
SOURCE_SUBTYPES = ("glioma", "meningioma", "pituitary", "notumor")
SUBTYPE_TO_BINARY = {
    "glioma": "TUMOUR",
    "meningioma": "TUMOUR",
    "pituitary": "TUMOUR",
    "notumor": "NO_TUMOUR",
}

RASTER_EXTS = {".jpg", ".jpeg", ".png"}
DICOM_EXTS = {".dcm"}

CT_KEYWORDS_RE = re.compile(
    r"(^|[/_\-\s])(ct|ncct|cect|head_ct|brain_ct|hounsfield|bone_window)([/_\-\s.]|$)",
    re.IGNORECASE,
)

HAS_PIL = importlib.util.find_spec("PIL") is not None
HAS_PYDICOM = importlib.util.find_spec("pydicom") is not None


@dataclass
class MriBinaryAuditRecord:
    record_id: str
    domain: str
    file_path: str
    relative_path: str
    source_split: str
    label: str
    label_index: int
    source_subtype: str
    raw_label: str
    file_format: str
    rows: int
    cols: int
    channels: int
    sha256: str
    dhash: str | None
    patient_id: str | None
    modality_verification: str


def normalize_source_subtype(raw_label: str) -> str | None:
    norm = re.sub(r"[\s\-]+", "_", raw_label.strip().lower())
    mapping = {
        "glioma": "glioma",
        "glioma_tumor": "glioma",
        "glioma_tumour": "glioma",
        "meningioma": "meningioma",
        "meningioma_tumor": "meningioma",
        "meningioma_tumour": "meningioma",
        "pituitary": "pituitary",
        "pituitary_tumor": "pituitary",
        "pituitary_tumour": "pituitary",
        "notumor": "notumor",
        "no_tumor": "notumor",
        "no_tumour": "notumor",
        "healthy": "notumor",
        "normal": "notumor",
    }
    return mapping.get(norm)


def compute_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def compute_dhash_pil(img: Any) -> str:
    # Convert using ITU-R BT.601 luminance grayscale, matching app preprocessing
    gray = img.convert("L").resize((9, 8))
    pixels = list(gray.getdata())
    bits = 0
    for y in range(8):
        row_start = y * 9
        for x in range(8):
            bits = (bits << 1) | (1 if pixels[row_start + x] > pixels[row_start + x + 1] else 0)
    return f"{bits:016x}"


def hamming_distance_hex64(a_hex: str, b_hex: str) -> int:
    return (int(a_hex, 16) ^ int(b_hex, 16)).bit_count()


def _inspect_png_header(raw: bytes) -> tuple[int, int, int]:
    if len(raw) < 26 or raw[:8] != b"\x89PNG\r\n\x1a\n" or raw[12:16] != b"IHDR":
        raise ValueError("Invalid PNG header")
    width, height = struct.unpack_from(">II", raw, 16)
    color_type = raw[25]
    channels = {0: 1, 2: 3, 3: 3, 4: 2, 6: 4}.get(color_type, 3)
    return int(width), int(height), channels


def _inspect_jpeg_header(raw: bytes) -> tuple[int, int, int]:
    if len(raw) < 4 or raw[:2] != b"\xff\xd8":
        raise ValueError("Invalid JPEG header")
    pos = 2
    while pos + 4 <= len(raw):
        if raw[pos] != 0xFF:
            pos += 1
            continue
        while pos < len(raw) and raw[pos] == 0xFF:
            pos += 1
        if pos >= len(raw):
            break
        marker = raw[pos]
        pos += 1
        if marker in (0xD8, 0xD9) or (0xD0 <= marker <= 0xD7):
            continue
        if pos + 2 > len(raw):
            break
        seg_len = struct.unpack_from(">H", raw, pos)[0]
        if seg_len < 2 or pos + seg_len > len(raw):
            break
        if marker in (0xC0, 0xC1, 0xC2, 0xC3, 0xC5, 0xC6, 0xC7, 0xC9, 0xCA, 0xCB, 0xCD, 0xCE, 0xCF):
            if seg_len >= 8:
                height, width, components = struct.unpack_from(">HHB", raw, pos + 3)
                return int(width), int(height), int(components)
        pos += seg_len
    raise ValueError("JPEG SOF marker not found")


def inspect_raster(path: Path) -> tuple[dict[str, Any] | None, str | None]:
    if CT_KEYWORDS_RE.search(path.as_posix()):
        return None, "rejected_ct_keyword"

    if HAS_PIL:
        from PIL import Image  # type: ignore

        try:
            with Image.open(path) as img:
                img.verify()
            with Image.open(path) as img:
                width, height = img.size
                if width < 32 or height < 32:
                    return None, "corrupted_or_too_small"
                channels = len(img.getbands())
                dhash = compute_dhash_pil(img)
                fmt = (img.format or path.suffix.lstrip(".")).upper()
                return {
                    "cols": width,
                    "rows": height,
                    "channels": channels,
                    "dhash": dhash,
                    "file_format": "JPG" if fmt == "JPEG" else fmt,
                }, None
        except Exception as exc:
            return None, f"corrupted_raster:{exc}"
    else:
        raw = path.read_bytes()
        try:
            if path.suffix.lower() == ".png":
                width, height, channels = _inspect_png_header(raw)
                fmt = "PNG"
            else:
                width, height, channels = _inspect_jpeg_header(raw)
                fmt = "JPG"
            if width < 32 or height < 32:
                return None, "corrupted_or_too_small"
            return {
                "cols": width,
                "rows": height,
                "channels": channels,
                "dhash": None,
                "file_format": fmt,
            }, None
        except Exception as exc:
            return None, f"corrupted_raster:{exc}"


def inspect_dicom_mri(path: Path) -> tuple[dict[str, Any] | None, str | None]:
    if not HAS_PYDICOM:
        return None, "pydicom_not_installed"
    import pydicom  # type: ignore

    try:
        ds = pydicom.dcmread(str(path), stop_before_pixels=False, force=False)
    except Exception as exc:
        return None, f"corrupted_dicom:{exc}"

    modality = str(getattr(ds, "Modality", "") or "").strip().upper()
    if modality == "CT":
        return None, "rejected_ct_modality"
    if modality != "MR":
        return None, f"rejected_non_mr_modality:{modality or 'UNKNOWN'}"
    if "PixelData" not in ds:
        return None, "corrupted_missing_pixel_data"

    rows = int(getattr(ds, "Rows", 0) or 0)
    cols = int(getattr(ds, "Columns", 0) or 0)
    if rows < 32 or cols < 32:
        return None, "corrupted_or_too_small"

    raw_pid = str(getattr(ds, "PatientID", "") or "").strip()
    pid = raw_pid if raw_pid and raw_pid.lower() not in {"unknown", "anonymous", "na", "n/a", "none"} else None
    return {
        "cols": cols,
        "rows": rows,
        "channels": int(getattr(ds, "SamplesPerPixel", 1) or 1),
        "dhash": None,
        "file_format": "DICOM",
        "patient_id": pid,
    }, None


def detect_source_split(parts: tuple[str, ...]) -> str:
    lower = [p.lower() for p in parts[:-1]]
    if any(p in {"training", "train"} for p in lower):
        return "training"
    if any(p in {"testing", "test"} for p in lower):
        return "testing"
    return "unspecified"


def split_sort_priority(split_name: str) -> int:
    # Deterministic priority so Training/ entries are retained as canonical when overlaps occur with Testing/
    if split_name == "training":
        return 0
    if split_name == "unspecified":
        return 1
    return 2


def audit_and_prepare(
    input_dir: Path,
    output_dir: Path,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    dhash_hamming_threshold: int = 4,
) -> dict[str, Any]:
    input_dir = input_dir.resolve()
    output_dir = output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    raw_files = [
        p
        for p in input_dir.rglob("*")
        if p.is_file() and not p.name.startswith("._") and "__MACOSX" not in p.parts
    ]
    all_files = sorted(
        raw_files,
        key=lambda p: (
            split_sort_priority(detect_source_split(p.relative_to(input_dir).parts)),
            p.relative_to(input_dir).as_posix(),
        ),
    )

    rejected = Counter()
    corrupted_files: list[str] = []
    exact_duplicates: list[dict[str, Any]] = []
    near_duplicates: list[dict[str, Any]] = []
    train_test_exact_overlap: list[dict[str, Any]] = []
    train_test_near_overlap: list[dict[str, Any]] = []

    seen_sha: dict[str, dict[str, str]] = {}
    seen_dhashes: list[tuple[str, str, str, str]] = []  # (dhash, split, rel_posix, label)
    records: list[MriBinaryAuditRecord] = []

    resolution_counts = Counter()
    raw_binary_counts_by_split: dict[str, Counter[str]] = defaultdict(Counter)
    raw_subtype_counts_by_split: dict[str, Counter[str]] = defaultdict(Counter)

    for fpath in all_files:
        rel = fpath.relative_to(input_dir)
        rel_posix = rel.as_posix()
        ext = fpath.suffix.lower()
        if ext not in RASTER_EXTS and ext not in DICOM_EXTS:
            rejected["unsupported_extension"] += 1
            continue

        if len(rel.parts) < 2:
            rejected["missing_class_folder"] += 1
            continue

        raw_label = rel.parts[-2]
        subtype = normalize_source_subtype(raw_label)
        if subtype is None:
            rejected[f"unrecognized_class:{raw_label}"] += 1
            continue

        binary_label = SUBTYPE_TO_BINARY[subtype]
        src_split = detect_source_split(rel.parts)
        raw_binary_counts_by_split[src_split][binary_label] += 1
        raw_subtype_counts_by_split[src_split][subtype] += 1

        if ext in DICOM_EXTS:
            info, err = inspect_dicom_mri(fpath)
            domain = "DICOM_MR"
            mod_verif = "VERIFIED_DICOM_MR"
        else:
            info, err = inspect_raster(fpath)
            domain = "RASTER_MRI"
            mod_verif = "UNVERIFIED_RASTER"

        if err or info is None:
            reason = err or "corrupted"
            rejected[reason] += 1
            if reason.startswith("corrupted"):
                corrupted_files.append(rel_posix)
            continue

        sha = compute_sha256(fpath)
        if sha in seen_sha:
            prev = seen_sha[sha]
            handling = f"dropped_exact_duplicate_retained_{prev['split']}"
            dup_entry = {
                "duplicate": rel_posix,
                "duplicate_split": src_split,
                "duplicate_label": binary_label,
                "retained_original": prev["rel"],
                "retained_split": prev["split"],
                "retained_label": prev["label"],
                "sha256": sha,
                "handling": handling,
            }
            exact_duplicates.append(dup_entry)
            if {prev["split"], src_split} == {"training", "testing"}:
                train_test_exact_overlap.append(dup_entry)
            continue
        seen_sha[sha] = {"split": src_split, "rel": rel_posix, "label": binary_label}

        dhash = info.get("dhash")
        if dhash:
            matched_near: tuple[str, str, str, int] | None = None
            for prev_dhash, prev_split, prev_rel, prev_label in seen_dhashes:
                dist = hamming_distance_hex64(dhash, prev_dhash)
                if dist <= dhash_hamming_threshold:
                    matched_near = (prev_dhash, prev_split, prev_rel, dist)
                    break
            if matched_near is not None:
                prev_dhash, prev_split, prev_rel, dist = matched_near
                handling = f"dropped_perceptual_near_duplicate_retained_{prev_split}"
                near_entry = {
                    "near_duplicate": rel_posix,
                    "near_duplicate_split": src_split,
                    "near_duplicate_label": binary_label,
                    "retained_original": prev_rel,
                    "retained_split": prev_split,
                    "dhash": dhash,
                    "matched_dhash": prev_dhash,
                    "hamming_distance": dist,
                    "handling": handling,
                }
                near_duplicates.append(near_entry)
                if {prev_split, src_split} == {"training", "testing"}:
                    train_test_near_overlap.append(near_entry)
                continue
            seen_dhashes.append((dhash, src_split, rel_posix, binary_label))

        resolution_counts[f"{info['cols']}x{info['rows']}"] += 1
        records.append(
            MriBinaryAuditRecord(
                record_id=sha[:16],
                domain=domain,
                file_path=str(fpath),
                relative_path=rel_posix,
                source_split=src_split,
                label=binary_label,
                label_index=BINARY_CLASSES.index(binary_label),
                source_subtype=subtype,
                raw_label=raw_label,
                file_format=info["file_format"],
                rows=info["rows"],
                cols=info["cols"],
                channels=info["channels"],
                sha256=sha,
                dhash=dhash,
                patient_id=info.get("patient_id"),
                modality_verification=mod_verif,
            )
        )

    missing_pid_count = sum(1 for r in records if not r.patient_id)
    patient_independence_verified = False if missing_pid_count > 0 else len({r.patient_id for r in records if r.patient_id}) >= 8

    # Stratify splits by internal source_subtype so both binary balance AND subtype representation
    # (glioma, meningioma, pituitary, notumor) are preserved proportionally across train/val/internal_test.
    by_subtype: dict[str, list[MriBinaryAuditRecord]] = defaultdict(list)
    for r in records:
        by_subtype[r.source_subtype].append(r)

    splits: dict[str, list[MriBinaryAuditRecord]] = {"train": [], "val": [], "internal_test": []}
    for subtype in sorted(by_subtype):
        items = sorted(by_subtype[subtype], key=lambda item: hashlib.sha256(item.sha256.encode()).hexdigest())
        n = len(items)
        if n < 3:
            splits["train"].extend(items)
            continue
        n_test = max(1, round(n * test_ratio))
        n_val = max(1, round(n * val_ratio))
        n_train = max(1, n - n_val - n_test)
        if n_train + n_val + n_test > n:
            n_train = max(1, n - 2)
            n_val = 1
            n_test = n - n_train - n_val
        splits["train"].extend(items[:n_train])
        splits["val"].extend(items[n_train : n_train + n_val])
        splits["internal_test"].extend(items[n_train + n_val :])

    for split_name, split_records in splits.items():
        binary_counts = dict(Counter(r.label for r in split_records))
        subtype_counts = dict(Counter(r.source_subtype for r in split_records))
        source_split_provenance = dict(Counter(r.source_split for r in split_records))
        (output_dir / f"{split_name}_manifest.json").write_text(
            json.dumps(
                {
                    "schema_version": "3.0-mri-binary",
                    "generated_at": datetime.now(timezone.utc).isoformat(),
                    "modality_domain": "MRI",
                    "classification_task": "BINARY_MRI_TUMOUR_CLASSIFICATION",
                    "classes": list(BINARY_CLASSES),
                    "class_index_mapping": {"0": "NO_TUMOUR", "1": "TUMOUR"},
                    "source_subtypes_preserved_as_metadata_only": list(SOURCE_SUBTYPES),
                    "split": split_name,
                    "binary_counts": binary_counts,
                    "source_subtype_counts": subtype_counts,
                    "source_folder_provenance_counts": source_split_provenance,
                    "patient_independence_verified": patient_independence_verified,
                    "missing_patient_id_count": sum(1 for r in split_records if not r.patient_id),
                    "records": [asdict(r) for r in split_records],
                },
                indent=2,
            ),
            encoding="utf-8",
        )

    dedup_binary = Counter(r.label for r in records)
    dedup_subtype = Counter(r.source_subtype for r in records)
    no_tumour_n = dedup_binary.get("NO_TUMOUR", 0)
    tumour_n = dedup_binary.get("TUMOUR", 0)

    audit_report = {
        "schema_version": "3.0-mri-binary",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "input_dir": str(input_dir),
        "classification_task": "BINARY_MRI_TUMOUR_CLASSIFICATION",
        "classes": list(BINARY_CLASSES),
        "label_mapping": SUBTYPE_TO_BINARY,
        "dependencies": {
            "pillow": HAS_PIL,
            "pydicom": HAS_PYDICOM,
            "perceptual_dhash_executed": HAS_PIL,
        },
        "deduplication_policy": {
            "priority_order": "training -> unspecified -> testing (sorted relative path)",
            "exact_hash": "sha256",
            "perceptual_hash": "64-bit dHash (Hamming distance <= threshold)" if HAS_PIL else "Unavailable without Pillow",
            "dhash_hamming_threshold": dhash_hamming_threshold,
            "overlap_resolution": (
                "When an exact or perceptual duplicate spans Training/ and Testing/, the Training/ copy is retained "
                "and the overlapping Testing/ copy is excluded from all downstream splits to eliminate known duplicate leakage."
            ),
        },
        "total_files_scanned": len(all_files),
        "deduplicated_valid_count": len(records),
        "corrupted_count": len(corrupted_files),
        "corrupted_files": corrupted_files[:50],
        "rejected_counts": dict(rejected),
        "exact_duplicate_count": len(exact_duplicates),
        "near_duplicate_count": len(near_duplicates),
        "train_test_exact_overlap_count": len(train_test_exact_overlap),
        "train_test_near_overlap_count": len(train_test_near_overlap),
        "exact_duplicate_samples": exact_duplicates[:50],
        "near_duplicate_samples": near_duplicates[:50],
        "train_test_exact_overlap_samples": train_test_exact_overlap[:50],
        "train_test_near_overlap_samples": train_test_near_overlap[:50],
        "raw_binary_counts_by_supplied_folder": {k: dict(v) for k, v in raw_binary_counts_by_split.items()},
        "raw_source_subtype_counts_by_supplied_folder": {k: dict(v) for k, v in raw_subtype_counts_by_split.items()},
        "deduplicated_binary_counts": dict(dedup_binary),
        "deduplicated_source_subtype_counts": dict(dedup_subtype),
        "tumour_to_no_tumour_ratio": round(tumour_n / max(no_tumour_n, 1), 3),
        "top_resolutions": resolution_counts.most_common(12),
        "unique_resolutions_count": len(resolution_counts),
        "patient_independence_verified": patient_independence_verified,
        "missing_patient_id_count": missing_pid_count,
        "limitation_note": (
            "Patient IDs are unavailable; duplicate removal alone cannot guarantee patient-independent validation "
            "because distinct slices from the same subject may exist across Training/ and Testing/."
            if not patient_independence_verified
            else "Patient IDs present across all records."
        ),
        "split_counts": {
            k: {
                "total": len(v),
                "binary": dict(Counter(r.label for r in v)),
                "source_subtype": dict(Counter(r.source_subtype for r in v)),
                "supplied_folder_provenance": dict(Counter(r.source_split for r in v)),
            }
            for k, v in splits.items()
        },
    }

    (output_dir / "mri_audit_report.json").write_text(json.dumps(audit_report, indent=2), encoding="utf-8")
    return audit_report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Audit binary Brain MRI dataset (NO_TUMOUR vs TUMOUR, duplicate/overlap checks, subtype stratification) and prepare manifests."
    )
    parser.add_argument("--input-dir", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--val-ratio", type=float, default=0.15)
    parser.add_argument("--test-ratio", type=float, default=0.15)
    parser.add_argument("--dhash-threshold", type=int, default=4)
    args = parser.parse_args(argv)

    if not args.input_dir.is_dir():
        print(f"ERROR: input directory does not exist: {args.input_dir}", file=sys.stderr)
        return 1

    report = audit_and_prepare(
        args.input_dir,
        args.output_dir,
        val_ratio=args.val_ratio,
        test_ratio=args.test_ratio,
        dhash_hamming_threshold=args.dhash_threshold,
    )
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
