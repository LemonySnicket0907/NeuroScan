#!/usr/bin/env python3
"""
NeuroScan AI — Phase 1A Dataset Inspection & Manifest Preparation

Inspects and validates Brain CT datasets strictly separated by input domain:
  - DICOM_HU   : Calibrated Brain CT DICOM (.dcm) files with Modality=CT,
                 RescaleSlope/RescaleIntercept, and explicit PatientID.
  - RASTER_8BIT: Individual 8-bit JPG/PNG Brain CT images (pixels are NEVER
                 treated as calibrated Hounsfield Units; modality verification
                 is marked UNVERIFIED_RASTER unless explicit source metadata
                 proves CT provenance).

Outputs per-domain manifests (train / val / internal_test / quarantined
teacher_test) with strict patient-level separation, SHA256 deduplication,
synthetic phantom rejection, MRI rejection, and a full inspection report.
"""

from __future__ import annotations

import argparse
import csv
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

BINARY_CLASSES = ("no_tumour_detected", "tumour_detected")
ALLOWED_DOMAINS = ("DICOM_HU", "RASTER_8BIT")

DICOM_EXTS = {".dcm"}
RASTER_EXTS = {".jpg", ".jpeg", ".png"}

MRI_KEYWORDS_RE = re.compile(
    r"(^|[/_\-\s])(mri|mr|t1|t1w|t1ce|t2|t2w|flair|dwi|adc|brats|diffusion)([/_\-\s.]|$)",
    re.IGNORECASE,
)
PHANTOM_KEYWORDS_RE = re.compile(
    r"(phantom|test\^phantom|phantom_pat_|synthetic_ct|dummy_ct)",
    re.IGNORECASE,
)
NON_BRAIN_BODY_PARTS = {
    "CHEST",
    "ABDOMEN",
    "PELVIS",
    "LUNG",
    "EXTREMITY",
    "KNEE",
    "SHOULDER",
    "SPINE",
}
INVALID_PATIENT_IDS = {"", "unknown", "anonymous", "anon", "na", "n/a", "none", "null", "0000"}

HAS_PYDICOM = importlib.util.find_spec("pydicom") is not None
HAS_PIL = importlib.util.find_spec("PIL") is not None


@dataclass
class ValidatedRecord:
    record_id: str
    domain: str
    file_path: str
    relative_path: str
    sha256: str
    patient_id: str
    label: str
    label_index: int
    file_format: str
    rows: int
    cols: int
    hu_calibrated: bool
    modality_verification: str
    series_uid: str | None = None
    instance_number: int | None = None
    slice_location: float | None = None
    rescale_slope: float | None = None
    rescale_intercept: float | None = None
    pixel_note: str = ""


def compute_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def normalize_binary_label(raw_label: str | None) -> str | None:
    if raw_label is None:
        return None
    norm = raw_label.strip().lower().replace("-", "_").replace(" ", "_")
    if norm in BINARY_CLASSES:
        return norm
    return None


def clean_patient_id(raw_pid: str | None) -> str | None:
    if raw_pid is None:
        return None
    pid = raw_pid.strip()
    if pid.lower() in INVALID_PATIENT_IDS:
        return None
    return pid


# ---------- Minimal pure-Python DICOM Part 10 fallback parser ----------

_LONG_VRS = {"OB", "OW", "OF", "OD", "OL", "OV", "SQ", "SV", "UC", "UR", "UT", "UN"}
_TEXT_VRS = {"AE", "AS", "CS", "DA", "DS", "DT", "IS", "LO", "LT", "PN", "SH", "ST", "TM", "UC", "UI", "UR", "UT"}


def _parse_dicom_minimal(raw: bytes) -> dict[tuple[int, int], Any]:
    if len(raw) < 132 or raw[128:132] != b"DICM":
        raise ValueError("Missing DICOM Part 10 'DICM' preamble")

    pos = 132
    tags: dict[tuple[int, int], Any] = {}
    transfer_syntax = "1.2.840.10008.1.2.1"

    while pos + 8 <= len(raw):
        group, elem = struct.unpack_from("<HH", raw, pos)
        # Skip item/sequence delimiters gracefully if encountered
        if group == 0xFFFE:
            pos += 8
            continue

        is_meta = group == 0x0002
        is_implicit = (not is_meta) and (transfer_syntax == "1.2.840.10008.1.2")

        if is_implicit:
            length = struct.unpack_from("<I", raw, pos + 4)[0]
            vr = ""
            val_start = pos + 8
        else:
            vr_bytes = raw[pos + 4 : pos + 6]
            if not vr_bytes.isalpha():
                # Fallback to implicit VR encoding if explicit VR bytes are non-ASCII
                length = struct.unpack_from("<I", raw, pos + 4)[0]
                vr = ""
                val_start = pos + 8
            else:
                vr = vr_bytes.decode("ascii", errors="ignore")
                if vr in _LONG_VRS:
                    if pos + 12 > len(raw):
                        break
                    length = struct.unpack_from("<I", raw, pos + 8)[0]
                    val_start = pos + 12
                else:
                    length = struct.unpack_from("<H", raw, pos + 6)[0]
                    val_start = pos + 8

        if length == 0xFFFFFFFF:
            # Undefined length sequence/encapsulated PixelData: record presence for PixelData and stop
            if (group, elem) == (0x7FE0, 0x0010):
                tags[(group, elem)] = True
            break

        val_end = val_start + length
        if val_end > len(raw):
            raise ValueError(f"Truncated DICOM element ({group:04x},{elem:04x})")

        val = raw[val_start:val_end]
        if (group, elem) == (0x7FE0, 0x0010):
            tags[(group, elem)] = len(val)
            break

        if vr == "US" and len(val) >= 2:
            tags[(group, elem)] = struct.unpack_from("<H", val, 0)[0]
        elif vr == "SS" and len(val) >= 2:
            tags[(group, elem)] = struct.unpack_from("<h", val, 0)[0]
        elif vr in _TEXT_VRS or not vr:
            text = val.rstrip(b"\x00 ").decode("latin-1", errors="ignore").strip()
            tags[(group, elem)] = text
            if (group, elem) == (0x0002, 0x0010) and text:
                transfer_syntax = text
        pos = val_end

    return tags


def inspect_dicom_file(path: Path) -> tuple[dict[str, Any] | None, str | None]:
    if HAS_PYDICOM:
        import pydicom  # type: ignore

        try:
            ds = pydicom.dcmread(str(path), stop_before_pixels=False, force=False)
        except Exception as exc:
            return None, f"corrupted_dicom:{exc}"

        if "PixelData" not in ds:
            return None, "corrupted_missing_pixel_data"

        rows = int(getattr(ds, "Rows", 0) or 0)
        cols = int(getattr(ds, "Columns", 0) or 0)
        if rows < 32 or cols < 32:
            return None, "corrupted_or_too_small"

        modality = str(getattr(ds, "Modality", "") or "").strip().upper()
        body_part = str(getattr(ds, "BodyPartExamined", "") or "").strip().upper()
        series_desc = str(getattr(ds, "SeriesDescription", "") or "").strip()
        patient_name = str(getattr(ds, "PatientName", "") or "").strip()
        raw_pid = str(getattr(ds, "PatientID", "") or "").strip()
        series_uid = str(getattr(ds, "SeriesInstanceUID", "") or "").strip() or None
        inst_raw = getattr(ds, "InstanceNumber", None)
        loc_raw = getattr(ds, "SliceLocation", None)
        slope_raw = getattr(ds, "RescaleSlope", None)
        intercept_raw = getattr(ds, "RescaleIntercept", None)
    else:
        raw = path.read_bytes()
        try:
            tags = _parse_dicom_minimal(raw)
        except Exception as exc:
            return None, f"corrupted_dicom:{exc}"

        if (0x7FE0, 0x0010) not in tags:
            return None, "corrupted_missing_pixel_data"

        rows = int(tags.get((0x0028, 0x0010), 0) or 0)
        cols = int(tags.get((0x0028, 0x0011), 0) or 0)
        if rows < 32 or cols < 32:
            return None, "corrupted_or_too_small"

        modality = str(tags.get((0x0008, 0x0060), "") or "").strip().upper()
        body_part = str(tags.get((0x0018, 0x0015), "") or "").strip().upper()
        series_desc = str(tags.get((0x0008, 0x103E), "") or "").strip()
        patient_name = str(tags.get((0x0010, 0x0010), "") or "").strip()
        raw_pid = str(tags.get((0x0010, 0x0020), "") or "").strip()
        series_uid = str(tags.get((0x0020, 0x000E), "") or "").strip() or None
        inst_raw = tags.get((0x0020, 0x0013))
        loc_raw = tags.get((0x0020, 0x1041))
        slope_raw = tags.get((0x0028, 0x1053))
        intercept_raw = tags.get((0x0028, 0x1052))

    if modality == "MR":
        return None, "rejected_mri"
    if modality != "CT":
        return None, f"rejected_non_ct_modality:{modality or 'MISSING'}"
    if body_part in NON_BRAIN_BODY_PARTS:
        return None, f"rejected_non_brain_body_part:{body_part}"
    if MRI_KEYWORDS_RE.search(series_desc) or MRI_KEYWORDS_RE.search(path.as_posix()):
        return None, "rejected_mri_keyword"

    phantom_haystack = f"{raw_pid} {patient_name} {series_desc} {path.as_posix()}"
    if PHANTOM_KEYWORDS_RE.search(phantom_haystack):
        return None, "rejected_synthetic_phantom"

    try:
        slope = float(slope_raw) if slope_raw not in (None, "") else None
        intercept = float(intercept_raw) if intercept_raw not in (None, "") else None
    except (TypeError, ValueError):
        return None, "rejected_uncalibrated_dicom"

    if slope is None or intercept is None:
        return None, "rejected_missing_hu_rescale"

    instance_num: int | None = None
    if inst_raw not in (None, ""):
        try:
            instance_num = int(float(str(inst_raw)))
        except (TypeError, ValueError):
            instance_num = None

    slice_loc: float | None = None
    if loc_raw not in (None, ""):
        try:
            slice_loc = float(str(loc_raw))
        except (TypeError, ValueError):
            slice_loc = None

    return {
        "rows": rows,
        "cols": cols,
        "patient_id": clean_patient_id(raw_pid),
        "series_uid": series_uid,
        "instance_number": instance_num,
        "slice_location": slice_loc,
        "rescale_slope": slope,
        "rescale_intercept": intercept,
    }, None


# ---------- Raster PNG / JPEG header & chroma inspection ----------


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


def inspect_raster_file(path: Path) -> tuple[dict[str, Any] | None, str | None]:
    rel_str = path.as_posix()
    if MRI_KEYWORDS_RE.search(rel_str):
        return None, "rejected_mri_keyword"
    if PHANTOM_KEYWORDS_RE.search(rel_str):
        return None, "rejected_synthetic_phantom"

    if HAS_PIL:
        from PIL import Image  # type: ignore

        try:
            with Image.open(path) as img:
                img.verify()
            with Image.open(path) as img:
                width, height = img.size
                if width < 64 or height < 64:
                    return None, "corrupted_or_too_small"
                rgb = img.convert("RGB")
                pixels = list(rgb.getdata())
                high_chroma = sum(1 for r, g, b in pixels if max(r, g, b) - min(r, g, b) > 28)
                if pixels and (high_chroma / len(pixels)) > 0.12:
                    return None, "rejected_color_non_ct"
                fmt = (img.format or path.suffix.lstrip(".")).upper()
        except Exception as exc:
            return None, f"corrupted_raster:{exc}"
    else:
        raw = path.read_bytes()
        ext = path.suffix.lower()
        try:
            if ext == ".png":
                width, height, _ = _inspect_png_header(raw)
                fmt = "PNG"
            else:
                width, height, _ = _inspect_jpeg_header(raw)
                fmt = "JPG"
        except Exception as exc:
            return None, f"corrupted_raster:{exc}"

        if width < 64 or height < 64:
            return None, "corrupted_or_too_small"

    return {
        "rows": height,
        "cols": width,
        "file_format": "JPG" if fmt == "JPEG" else fmt,
    }, None


# ---------- Metadata CSV & directory scanning ----------


def load_metadata_csv(csv_path: Path | None) -> dict[str, dict[str, str]]:
    if csv_path is None:
        return {}
    if not csv_path.exists():
        raise FileNotFoundError(f"Metadata CSV not found: {csv_path}")

    mapping: dict[str, dict[str, str]] = {}
    with csv_path.open("r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            rel_raw = (row.get("relative_path") or row.get("file") or row.get("path") or "").strip()
            if not rel_raw:
                continue
            norm_rel = Path(rel_raw).as_posix().lstrip("./")
            mapping[norm_rel] = {k.strip(): (v or "").strip() for k, v in row.items() if k}
    return mapping


def walk_dataset_files(root_dir: Path, exclude_dir: Path | None = None) -> list[Path]:
    out: list[Path] = []
    exclude_resolved = exclude_dir.resolve() if exclude_dir else None
    for p in sorted(root_dir.rglob("*")):
        if not p.is_file():
            continue
        if p.name.startswith("._") or "__MACOSX" in p.parts:
            continue
        if exclude_resolved is not None:
            try:
                p.resolve().relative_to(exclude_resolved)
                continue
            except ValueError:
                pass
        out.append(p)
    return out


def resolve_explicit_label(rel_path: Path, csv_row: dict[str, str] | None) -> str | None:
    if csv_row and "label" in csv_row and csv_row["label"]:
        return normalize_binary_label(csv_row["label"])
    # Check explicit binary class folder name in path parts (must be exact, never inferred)
    for part in rel_path.parts[:-1]:
        norm = normalize_binary_label(part)
        if norm is not None:
            return norm
    return None


def inspect_partition(
    source_dir: Path,
    domain: str,
    csv_map: dict[str, dict[str, str]],
    exclude_dir: Path | None = None,
    seen_hashes: set[str] | None = None,
) -> dict[str, Any]:
    if seen_hashes is None:
        seen_hashes = set()

    files = walk_dataset_files(source_dir, exclude_dir=exclude_dir)
    records: list[ValidatedRecord] = []
    rejected: Counter[str] = Counter()
    rejected_details: list[dict[str, str]] = []
    duplicates: list[dict[str, str]] = []
    missing_labels: list[str] = []
    missing_patient_ids: list[str] = []

    for fpath in files:
        rel_path = fpath.relative_to(source_dir)
        rel_posix = rel_path.as_posix()
        ext = fpath.suffix.lower()

        if ext not in DICOM_EXTS and ext not in RASTER_EXTS:
            rejected["unsupported_extension"] += 1
            rejected_details.append({"relative_path": rel_posix, "reason": "unsupported_extension"})
            continue

        if domain == "DICOM_HU" and ext not in DICOM_EXTS:
            rejected["domain_mismatch_raster_in_dicom"] += 1
            rejected_details.append({"relative_path": rel_posix, "reason": "domain_mismatch_raster_in_dicom"})
            continue

        if domain == "RASTER_8BIT" and ext not in RASTER_EXTS:
            rejected["domain_mismatch_dicom_in_raster"] += 1
            rejected_details.append({"relative_path": rel_posix, "reason": "domain_mismatch_dicom_in_raster"})
            continue

        digest = compute_sha256(fpath)
        if digest in seen_hashes:
            duplicates.append({"relative_path": rel_posix, "sha256": digest})
            continue
        seen_hashes.add(digest)

        csv_row = csv_map.get(rel_posix)
        label = resolve_explicit_label(rel_path, csv_row)
        if label is None:
            missing_labels.append(rel_posix)
            continue

        if domain == "DICOM_HU":
            info, err = inspect_dicom_file(fpath)
            if err or info is None:
                reason = err or "rejected_dicom_invalid"
                rejected[reason] += 1
                rejected_details.append({"relative_path": rel_posix, "reason": reason})
                continue

            pid = info["patient_id"]
            if pid is None:
                missing_patient_ids.append(rel_posix)
                continue

            records.append(
                ValidatedRecord(
                    record_id=digest[:16],
                    domain="DICOM_HU",
                    file_path=str(fpath.resolve()),
                    relative_path=rel_posix,
                    sha256=digest,
                    patient_id=pid,
                    label=label,
                    label_index=BINARY_CLASSES.index(label),
                    file_format="DICOM",
                    rows=info["rows"],
                    cols=info["cols"],
                    hu_calibrated=True,
                    modality_verification="VERIFIED_DICOM_MODALITY_CT",
                    series_uid=info["series_uid"],
                    instance_number=info["instance_number"],
                    slice_location=info["slice_location"],
                    rescale_slope=info["rescale_slope"],
                    rescale_intercept=info["rescale_intercept"],
                    pixel_note="Calibrated DICOM Hounsfield Units (raw * RescaleSlope + RescaleIntercept)",
                )
            )
        else:
            csv_source_mod = (csv_row or {}).get("source_modality", "").strip().upper()
            if csv_source_mod == "MR" or csv_source_mod == "MRI":
                rejected["rejected_mri_metadata"] += 1
                rejected_details.append({"relative_path": rel_posix, "reason": "rejected_mri_metadata"})
                continue

            info, err = inspect_raster_file(fpath)
            if err or info is None:
                reason = err or "rejected_raster_invalid"
                rejected[reason] += 1
                rejected_details.append({"relative_path": rel_posix, "reason": reason})
                continue

            pid = clean_patient_id((csv_row or {}).get("patient_id"))
            if pid is None:
                missing_patient_ids.append(rel_posix)
                continue

            verified_source = (csv_row or {}).get("verified_source", "").strip()
            if csv_source_mod == "CT" and verified_source:
                mod_status = f"SOURCE_METADATA_CT:{verified_source}"
            else:
                mod_status = "UNVERIFIED_RASTER"

            records.append(
                ValidatedRecord(
                    record_id=digest[:16],
                    domain="RASTER_8BIT",
                    file_path=str(fpath.resolve()),
                    relative_path=rel_posix,
                    sha256=digest,
                    patient_id=pid,
                    label=label,
                    label_index=BINARY_CLASSES.index(label),
                    file_format=info["file_format"],
                    rows=info["rows"],
                    cols=info["cols"],
                    hu_calibrated=False,
                    modality_verification=mod_status,
                    pixel_note="8-bit raster display pixels (NOT calibrated Hounsfield Units)",
                )
            )

    return {
        "total_scanned_files": len(files),
        "records": records,
        "rejected_counts": dict(rejected),
        "rejected_details": rejected_details,
        "duplicates": duplicates,
        "missing_labels": missing_labels,
        "missing_patient_ids": missing_patient_ids,
    }


def split_by_patient(
    records: list[ValidatedRecord],
    train_ratio: float,
    val_ratio: float,
    test_ratio: float,
) -> dict[str, list[ValidatedRecord]]:
    if not records:
        return {"train": [], "val": [], "internal_test": []}

    by_patient: dict[str, list[ValidatedRecord]] = defaultdict(list)
    for r in records:
        by_patient[r.patient_id].append(r)

    # Check mixed patient labels: group by primary class (1 if any tumour slice exists for that patient)
    by_class: dict[int, list[tuple[str, list[ValidatedRecord]]]] = defaultdict(list)
    for pid, items in sorted(by_patient.items()):
        patient_label = 1 if any(it.label_index == 1 for it in items) else 0
        by_class[patient_label].append((pid, items))

    splits: dict[str, list[ValidatedRecord]] = {"train": [], "val": [], "internal_test": []}
    total_ratio = train_ratio + val_ratio + test_ratio
    t_frac = train_ratio / total_ratio
    v_frac = val_ratio / total_ratio

    for cls_idx in sorted(by_class):
        groups = by_class[cls_idx]
        # Deterministic pseudo-shuffle by sha256 of patient_id so split order does not depend on ID prefixes
        groups.sort(key=lambda pair: hashlib.sha256(pair[0].encode("utf-8")).hexdigest())
        n = len(groups)
        if n < 3:
            raise ValueError(
                f"Class '{BINARY_CLASSES[cls_idx]}' has only {n} unique patient(s); "
                "at least 3 unique patients per class are required for patient-grouped train/val/internal_test splitting."
            )
        n_test = max(1, round(n * (1.0 - t_frac - v_frac)))
        n_val = max(1, round(n * v_frac))
        n_train = n - n_val - n_test
        if n_train < 1:
            n_train = 1
            if n_val > 1:
                n_val -= 1
            elif n_test > 1:
                n_test -= 1

        for idx, (_, items) in enumerate(groups):
            if idx < n_train:
                splits["train"].extend(items)
            elif idx < n_train + n_val:
                splits["val"].extend(items)
            else:
                splits["internal_test"].extend(items)

    return splits


def summarize_records(records: list[ValidatedRecord]) -> dict[str, Any]:
    patients_pos = {r.patient_id for r in records if r.label == "tumour_detected"}
    patients_neg = {r.patient_id for r in records if r.label == "no_tumour_detected"}
    all_patients = {r.patient_id for r in records}
    unverified_raster = sum(1 for r in records if r.modality_verification == "UNVERIFIED_RASTER")
    return {
        "image_count": len(records),
        "patient_count": len(all_patients),
        "positive_image_count": sum(1 for r in records if r.label == "tumour_detected"),
        "negative_image_count": sum(1 for r in records if r.label == "no_tumour_detected"),
        "positive_patient_count": len(patients_pos),
        "negative_patient_count": len(patients_neg),
        "unverified_raster_count": unverified_raster,
    }


def write_manifest(path: Path, domain: str, split_name: str, records: list[ValidatedRecord], extra: dict[str, Any] | None = None) -> None:
    payload = {
        "schema_version": "1.0",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "domain": domain,
        "split": split_name,
        "classes": list(BINARY_CLASSES),
        "hu_calibrated": domain == "DICOM_HU",
        "summary": summarize_records(records),
        "records": [asdict(r) for r in records],
    }
    if extra:
        payload.update(extra)
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def render_markdown_report(report: dict[str, Any]) -> str:
    s = report["overall_summary"]
    lines = [
        f"# NeuroScan AI — Dataset Inspection Report ({report['domain']})",
        "",
        f"- **Generated:** {report['generated_at']}",
        f"- **Input Domain:** `{report['domain']}` (`hu_calibrated={report['hu_calibrated']}`)",
        f"- **Unique Patients (Train/Val/Internal Test):** {s['patient_count']}",
        f"- **Total Validated Images (Train/Val/Internal Test):** {s['image_count']}",
        f"- **Positive Cases (`tumour_detected`):** {s['positive_image_count']} images ({s['positive_patient_count']} patients)",
        f"- **Negative Cases (`no_tumour_detected`):** {s['negative_image_count']} images ({s['negative_patient_count']} patients)",
        f"- **Duplicate Files Excluded (SHA256):** {report['duplicate_count']}",
        f"- **Missing Labels Excluded:** {report['missing_label_count']}",
        f"- **Missing Patient IDs Excluded:** {report['missing_patient_id_count']}",
        f"- **Unverified Raster Modality Images:** {s['unverified_raster_count']}",
        "",
        "## Rejected / Unsupported Files",
    ]
    if report["rejected_counts"]:
        for k, v in sorted(report["rejected_counts"].items()):
            lines.append(f"- `{k}`: {v}")
    else:
        lines.append("- None")

    lines.extend(["", "## Split Distribution (Patient-Grouped)"])
    for split_name, split_stats in report["split_distribution"].items():
        lines.append(
            f"- **{split_name}**: {split_stats['image_count']} images across "
            f"{split_stats['patient_count']} patients "
            f"(pos={split_stats['positive_image_count']}, neg={split_stats['negative_image_count']})"
        )

    lines.extend([
        "",
        "## Quarantine & Leakage Verification",
        f"- Cross-split patient overlap: {report['leakage_checks']['train_val_test_patient_overlap']}",
        f"- `teacher_test` patient overlap with train/val/test: {report['leakage_checks']['teacher_test_patient_overlap']}",
        f"- `teacher_test` SHA256 overlap with train/val/test: {report['leakage_checks']['teacher_test_sha256_overlap']}",
    ])
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Inspect and prepare patient-grouped manifests for Brain CT classification (DICOM_HU or RASTER_8BIT)."
    )
    parser.add_argument("--domain", required=True, choices=ALLOWED_DOMAINS, help="Strict input domain (never mix DICOM and raster).")
    parser.add_argument("--input-dir", required=True, type=Path, help="Root directory containing labelled training/val/test CT files.")
    parser.add_argument("--output-dir", required=True, type=Path, help="Directory to write manifests and dataset_inspection_report.*")
    parser.add_argument("--teacher-test-dir", type=Path, default=None, help="Completely separate unseen teacher test folder.")
    parser.add_argument("--metadata-csv", type=Path, default=None, help="CSV with relative_path,label,patient_id[,source_modality,verified_source].")
    parser.add_argument("--teacher-metadata-csv", type=Path, default=None, help="Optional CSV for teacher_test_dir.")
    parser.add_argument("--train-ratio", type=float, default=0.70)
    parser.add_argument("--val-ratio", type=float, default=0.15)
    parser.add_argument("--test-ratio", type=float, default=0.15)
    args = parser.parse_args(argv)

    input_dir = args.input_dir.resolve()
    if not input_dir.is_dir():
        print(f"ERROR: input-dir does not exist: {input_dir}", file=sys.stderr)
        return 1

    teacher_dir = args.teacher_test_dir.resolve() if args.teacher_test_dir else None
    if teacher_dir is None and (input_dir / "teacher_test").is_dir():
        teacher_dir = (input_dir / "teacher_test").resolve()

    domain_out_dir = args.output_dir.resolve() / args.domain
    domain_out_dir.mkdir(parents=True, exist_ok=True)

    main_csv = load_metadata_csv(args.metadata_csv)
    teacher_csv = load_metadata_csv(args.teacher_metadata_csv) if args.teacher_metadata_csv else main_csv

    # 1. Inspect quarantined teacher_test first so we know all teacher hashes & patient IDs
    teacher_res: dict[str, Any] | None = None
    teacher_hashes: set[str] = set()
    teacher_patients: set[str] = set()
    if teacher_dir is not None:
        if not teacher_dir.is_dir():
            print(f"ERROR: teacher-test-dir does not exist: {teacher_dir}", file=sys.stderr)
            return 1
        teacher_res = inspect_partition(teacher_dir, args.domain, teacher_csv)
        teacher_hashes = {r.sha256 for r in teacher_res["records"]}
        teacher_patients = {r.patient_id for r in teacher_res["records"]}

    # 2. Inspect development dataset (excluding teacher_dir if nested under input_dir)
    dev_res = inspect_partition(
        input_dir,
        args.domain,
        main_csv,
        exclude_dir=teacher_dir,
        seen_hashes=set(teacher_hashes),  # Any file matching teacher_test SHA256 is excluded as duplicate/quarantine conflict
    )

    # Enforce patient-level separation against teacher_test
    quarantine_conflicts: list[dict[str, str]] = []
    clean_dev_records: list[ValidatedRecord] = []
    for rec in dev_res["records"]:
        if rec.patient_id in teacher_patients:
            quarantine_conflicts.append({"relative_path": rec.relative_path, "patient_id": rec.patient_id, "reason": "patient_present_in_teacher_test"})
        else:
            clean_dev_records.append(rec)

    if quarantine_conflicts:
        raise RuntimeError(
            f"Patient-level leakage detected between development pool and teacher_test: {len(quarantine_conflicts)} file(s) share patient_id with teacher_test."
        )

    splits = split_by_patient(clean_dev_records, args.train_ratio, args.val_ratio, args.test_ratio)

    # Verify zero overlap across splits and teacher_test
    p_train = {r.patient_id for r in splits["train"]}
    p_val = {r.patient_id for r in splits["val"]}
    p_test = {r.patient_id for r in splits["internal_test"]}
    dev_overlap = len((p_train & p_val) | (p_train & p_test) | (p_val & p_test))
    teacher_pid_overlap = len((p_train | p_val | p_test) & teacher_patients)
    teacher_sha_overlap = len({r.sha256 for r in clean_dev_records} & teacher_hashes)

    write_manifest(domain_out_dir / "train_manifest.json", args.domain, "train", splits["train"])
    write_manifest(domain_out_dir / "val_manifest.json", args.domain, "val", splits["val"])
    write_manifest(domain_out_dir / "internal_test_manifest.json", args.domain, "internal_test", splits["internal_test"])
    if teacher_res is not None:
        write_manifest(
            domain_out_dir / "teacher_test_manifest.json",
            args.domain,
            "teacher_test",
            teacher_res["records"],
            extra={"quarantined_from_training": True},
        )

    split_dist = {
        "train": summarize_records(splits["train"]),
        "val": summarize_records(splits["val"]),
        "internal_test": summarize_records(splits["internal_test"]),
    }
    if teacher_res is not None:
        split_dist["teacher_test"] = summarize_records(teacher_res["records"])

    combined_rejected = Counter(dev_res["rejected_counts"])
    if teacher_res is not None:
        combined_rejected.update(teacher_res["rejected_counts"])

    report = {
        "schema_version": "1.0",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "domain": args.domain,
        "hu_calibrated": args.domain == "DICOM_HU",
        "dependencies_detected": {"pydicom": HAS_PYDICOM, "pillow": HAS_PIL},
        "overall_summary": summarize_records(clean_dev_records),
        "teacher_test_summary": summarize_records(teacher_res["records"]) if teacher_res is not None else None,
        "rejected_counts": dict(combined_rejected),
        "rejected_details": dev_res["rejected_details"] + (teacher_res["rejected_details"] if teacher_res else []),
        "duplicate_count": len(dev_res["duplicates"]) + (len(teacher_res["duplicates"]) if teacher_res else 0),
        "duplicates": dev_res["duplicates"] + (teacher_res["duplicates"] if teacher_res else []),
        "missing_label_count": len(dev_res["missing_labels"]) + (len(teacher_res["missing_labels"]) if teacher_res else 0),
        "missing_labels": dev_res["missing_labels"] + (teacher_res["missing_labels"] if teacher_res else []),
        "missing_patient_id_count": len(dev_res["missing_patient_ids"]) + (len(teacher_res["missing_patient_ids"]) if teacher_res else 0),
        "missing_patient_ids": dev_res["missing_patient_ids"] + (teacher_res["missing_patient_ids"] if teacher_res else []),
        "split_distribution": split_dist,
        "leakage_checks": {
            "train_val_test_patient_overlap": dev_overlap,
            "teacher_test_patient_overlap": teacher_pid_overlap,
            "teacher_test_sha256_overlap": teacher_sha_overlap,
        },
    }

    (domain_out_dir / "dataset_inspection_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    (domain_out_dir / "dataset_inspection_report.md").write_text(render_markdown_report(report), encoding="utf-8")

    print(json.dumps({
        "status": "MANIFEST_PREPARED",
        "domain": args.domain,
        "output_dir": str(domain_out_dir),
        "overall_summary": report["overall_summary"],
        "split_distribution": report["split_distribution"],
        "rejected_counts": report["rejected_counts"],
        "duplicate_count": report["duplicate_count"],
        "missing_label_count": report["missing_label_count"],
        "missing_patient_id_count": report["missing_patient_id_count"],
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
