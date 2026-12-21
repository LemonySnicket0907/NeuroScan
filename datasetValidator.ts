import crypto from "node:crypto";
import fs from "node:fs";
import path from "node:path";
import AdmZip from "adm-zip";
import dicomParser from "dicom-parser";
import jpeg from "jpeg-js";
import { PNG } from "pngjs";
import { buildSyntheticTestDicomBytes } from "./dicomCt.ts";
import { buildSyntheticMriDicomBytes } from "./dicomMri.ts";

const IMAGE_EXTS = new Set([".png", ".jpg", ".jpeg", ".dcm"]);
const CT_PATTERN = /(^|[/_\-\s])(ct|ncct|cect|head_ct|brain_ct|hounsfield|bone_window)([/_\-\s.]|$)/i;
const PATIENT_PATTERN = /(pat(?:ient)?[_\-]?\d+|sub[_\-]?\d+|case[_\-]?\d+)/i;

export const MRI_BINARY_CLASSES = ["NO_TUMOUR", "TUMOUR"] as const;
export const MRI_SOURCE_SUBTYPES = ["glioma", "meningioma", "pituitary", "notumor"] as const;

export function normalizeSourceSubtype(raw: string): "glioma" | "meningioma" | "pituitary" | "notumor" | null {
  const cleaned = raw.trim().toLowerCase().replace(/[\s-]+/g, "_");
  if (cleaned === "glioma" || cleaned === "glioma_tumor" || cleaned === "glioma_tumour") {
    return "glioma";
  }
  if (cleaned === "meningioma" || cleaned === "meningioma_tumor" || cleaned === "meningioma_tumour") {
    return "meningioma";
  }
  if (cleaned === "pituitary" || cleaned === "pituitary_tumor" || cleaned === "pituitary_tumour") {
    return "pituitary";
  }
  if (
    cleaned === "notumor" ||
    cleaned === "no_tumor" ||
    cleaned === "no_tumour" ||
    cleaned === "normal" ||
    cleaned === "healthy"
  ) {
    return "notumor";
  }
  return null;
}

export class DatasetValidationError extends Error {
  constructor(message: string) {
    super(message);
    this.name = "DatasetValidationError";
  }
}

export interface ManifestRecord {
  image_path: string;
  relative_path: string;
  label: "NO_TUMOUR" | "TUMOUR";
  label_index: 0 | 1;
  source_subtype: "glioma" | "meningioma" | "pituitary" | "notumor";
  raw_label: string;
  source_split: "training" | "testing" | "unspecified";
  modality_verification: "VERIFIED_DICOM_MR" | "UNVERIFIED_RASTER";
  annotation_path: string | null;
  patient_id: string | null;
  rows: number;
  cols: number;
  sha256: string;
  dhash: string;
}

function walkFiles(dir: string): string[] {
  const out: string[] = [];
  for (const entry of fs.readdirSync(dir, { withFileTypes: true })) {
    if (entry.name.startsWith("._") || entry.name === "__MACOSX") continue;
    const full = path.join(dir, entry.name);
    if (entry.isDirectory()) {
      out.push(...walkFiles(full));
    } else if (entry.isFile()) {
      out.push(full);
    }
  }
  return out;
}

/**
 * Computes a 64-bit difference hash (dHash) over a 9x8 downsampled BT.601 grayscale grid
 * for catching near-duplicate resized or recompressed MRI images.
 */
function computeDhashFromRgba(rgba: Uint8Array, width: number, height: number): string {
  const gw = 9;
  const gh = 8;
  const grid = new Float32Array(gw * gh);
  for (let y = 0; y < gh; y++) {
    const sy = Math.min(height - 1, Math.floor(((y + 0.5) * height) / gh));
    for (let x = 0; x < gw; x++) {
      const sx = Math.min(width - 1, Math.floor(((x + 0.5) * width) / gw));
      const p = (sy * width + sx) * 4;
      grid[y * gw + x] = 0.299 * rgba[p] + 0.587 * rgba[p + 1] + 0.114 * rgba[p + 2];
    }
  }
  let bits = 0n;
  for (let y = 0; y < gh; y++) {
    for (let x = 0; x < 8; x++) {
      bits <<= 1n;
      if (grid[y * gw + x] > grid[y * gw + x + 1]) {
        bits |= 1n;
      }
    }
  }
  return bits.toString(16).padStart(16, "0");
}

function computeDhashFromGray(gray: Float32Array, width: number, height: number): string {
  const gw = 9;
  const gh = 8;
  const grid = new Float32Array(gw * gh);
  for (let y = 0; y < gh; y++) {
    const sy = Math.min(height - 1, Math.floor(((y + 0.5) * height) / gh));
    for (let x = 0; x < gw; x++) {
      const sx = Math.min(width - 1, Math.floor(((x + 0.5) * width) / gw));
      grid[y * gw + x] = gray[sy * width + sx];
    }
  }
  let bits = 0n;
  for (let y = 0; y < gh; y++) {
    for (let x = 0; x < 8; x++) {
      bits <<= 1n;
      if (grid[y * gw + x] > grid[y * gw + x + 1]) {
        bits |= 1n;
      }
    }
  }
  return bits.toString(16).padStart(16, "0");
}

function hammingDistance64(hexA: string, hexB: string): number {
  let xor = BigInt(`0x${hexA}`) ^ BigInt(`0x${hexB}`);
  let dist = 0;
  while (xor > 0n) {
    dist += Number(xor & 1n);
    xor >>= 1n;
  }
  return dist;
}

function inspectMriDatasetFile(
  filePath: string,
  relStr: string
): {
  modality: "MR" | "MR_RASTER" | "CT" | "UNKNOWN";
  corrupted: boolean;
  patientId: string | null;
  rows: number;
  cols: number;
  dhash: string;
} {
  const ext = path.extname(filePath).toLowerCase();
  const buf = fs.readFileSync(filePath);

  if (ext === ".dcm") {
    try {
      const ds = dicomParser.parseDicom(new Uint8Array(buf));
      const rows = ds.uint16("x00280010") || 0;
      const cols = ds.uint16("x00280011") || 0;
      const bitsAllocated = ds.uint16("x00280100") || 16;
      const pixelEl = ds.elements.x7fe00010;
      if (!pixelEl || rows < 16 || cols < 16) {
        return { modality: "UNKNOWN", corrupted: true, patientId: null, rows: 0, cols: 0, dhash: "" };
      }

      const mod = (ds.string("x00080060") || "UNKNOWN").trim().toUpperCase();
      const rawPid = (ds.string("x00100020") || "").trim();
      const pid = rawPid && !/^(unknown|anonymous|na|n\/a|none)$/i.test(rawPid) ? rawPid : null;

      const totalPixels = rows * cols;
      const gray = new Float32Array(totalPixels);
      const offset = pixelEl.dataOffset;
      if (bitsAllocated === 16 && offset + totalPixels * 2 <= buf.length) {
        const view = new DataView(buf.buffer, buf.byteOffset + offset, totalPixels * 2);
        for (let i = 0; i < totalPixels; i++) gray[i] = view.getUint16(i * 2, true);
      } else if (bitsAllocated === 8 && offset + totalPixels <= buf.length) {
        for (let i = 0; i < totalPixels; i++) gray[i] = buf[offset + i];
      }
      const dhash = computeDhashFromGray(gray, cols, rows);

      if (mod === "CT") return { modality: "CT", corrupted: false, patientId: pid, rows, cols, dhash };
      if (mod === "MR") return { modality: "MR", corrupted: false, patientId: pid, rows, cols, dhash };
      return { modality: "UNKNOWN", corrupted: false, patientId: pid, rows, cols, dhash };
    } catch {
      return { modality: "UNKNOWN", corrupted: true, patientId: null, rows: 0, cols: 0, dhash: "" };
    }
  }

  let width = 0;
  let height = 0;
  let rgba: Uint8Array;
  try {
    if (ext === ".png") {
      const p = PNG.sync.read(buf);
      width = p.width;
      height = p.height;
      rgba = p.data;
    } else {
      const j = jpeg.decode(buf, { useTArray: true });
      width = j.width;
      height = j.height;
      rgba = j.data;
    }
    if (width < 32 || height < 32) {
      return { modality: "UNKNOWN", corrupted: true, patientId: null, rows: height, cols: width, dhash: "" };
    }
  } catch {
    return { modality: "UNKNOWN", corrupted: true, patientId: null, rows: 0, cols: 0, dhash: "" };
  }

  const m = relStr.match(PATIENT_PATTERN);
  const patientId = m ? m[1].toLowerCase() : null;
  const dhash = computeDhashFromRgba(rgba, width, height);

  if (CT_PATTERN.test(relStr)) {
    return { modality: "CT", corrupted: false, patientId, rows: height, cols: width, dhash };
  }

  return { modality: "MR_RASTER", corrupted: false, patientId, rows: height, cols: width, dhash };
}

function detectSourceSplit(relParts: string[]): "training" | "testing" | "unspecified" {
  const lower = relParts.slice(0, -1).map((p) => p.toLowerCase());
  if (lower.some((p) => p === "training" || p === "train")) return "training";
  if (lower.some((p) => p === "testing" || p === "test")) return "testing";
  return "unspecified";
}

function splitPriority(split: "training" | "testing" | "unspecified"): number {
  if (split === "training") return 0;
  if (split === "unspecified") return 1;
  return 2;
}

export function inspectAndValidateDatasetZip(zipPath: string, extractDir: string) {
  fs.mkdirSync(extractDir, { recursive: true });
  const destResolved = path.resolve(extractDir);
  const zip = new AdmZip(zipPath);

  for (const entry of zip.getEntries()) {
    const target = path.resolve(destResolved, entry.entryName);
    if (!target.startsWith(destResolved + path.sep) && target !== destResolved) {
      throw new DatasetValidationError(`Unsafe ZIP path traversal detected: ${entry.entryName}`);
    }
  }
  zip.extractAllTo(destResolved, true);

  const allFiles = walkFiles(destResolved);
  const rawImageFiles = allFiles.filter((p) => IMAGE_EXTS.has(path.extname(p).toLowerCase()));
  if (rawImageFiles.length === 0) {
    throw new DatasetValidationError(
      "Uploaded ZIP contains no supported MRI image files (.dcm, .png, .jpg, .jpeg)."
    );
  }

  // Deterministic order: Training/ -> unspecified -> Testing/ so Training copies remain canonical on overlap
  const imageFiles = [...rawImageFiles].sort((a, b) => {
    const relA = path.relative(destResolved, a);
    const relB = path.relative(destResolved, b);
    const pa = splitPriority(detectSourceSplit(relA.split(path.sep)));
    const pb = splitPriority(detectSourceSplit(relB.split(path.sep)));
    if (pa !== pb) return pa - pb;
    return relA.localeCompare(relB);
  });

  const hasYaml = allFiles.some((p) => ["data.yaml", "dataset.yaml"].includes(path.basename(p).toLowerCase()));
  const maskFiles = new Map<string, string>();
  for (const p of allFiles) {
    const relParts = path.relative(destResolved, p).split(path.sep);
    const stem = path.basename(p, path.extname(p));
    if (relParts.some((part) => part.toLowerCase() === "masks")) {
      maskFiles.set(stem, p);
    }
  }

  const detectedFormat = hasYaml
    ? "YOLO_DETECTION"
    : maskFiles.size > 0
      ? "SEGMENTATION_MASKS"
      : "CLASSIFICATION_FOLDERS";

  const seenSha = new Map<string, { split: string; rel: string }>();
  const seenDhashes: Array<{ dhash: string; split: string; rel: string }> = [];
  const confirmedRecords: ManifestRecord[] = [];
  const nearOverlapSamples: Array<{ file: string; matches: string; hamming_distance: number }> = [];
  const exactOverlapSamples: Array<{ file: string; matches: string; sha256: string }> = [];

  let rejectedCt = 0;
  let rejectedUnknown = 0;
  let corrupted = 0;
  let exactDuplicates = 0;
  let nearDuplicates = 0;
  let trainTestExactOverlap = 0;
  let trainTestNearOverlap = 0;
  let missingLabels = 0;
  let missingPatientIdCount = 0;
  let confirmedDicomMr = 0;
  let unverifiedRasterMr = 0;

  let minW = Infinity;
  let maxW = 0;
  let minH = Infinity;
  let maxH = 0;
  const resolutionCounts = new Map<string, number>();

  const binaryDistribution: Record<"NO_TUMOUR" | "TUMOUR", number> = { NO_TUMOUR: 0, TUMOUR: 0 };
  const subtypeDistribution: Record<string, number> = {};
  const splitBinaryDistribution: Record<string, Record<string, number>> = {
    training: {},
    testing: {},
    unspecified: {},
  };
  const patientIds = new Set<string>();

  for (const imgPath of imageFiles) {
    const rel = path.relative(destResolved, imgPath);
    const relParts = rel.split(path.sep);
    if (relParts.some((p) => p.toLowerCase() === "masks")) continue;

    const info = inspectMriDatasetFile(imgPath, rel);
    if (info.corrupted) {
      corrupted++;
      continue;
    }

    if (info.modality === "CT") {
      rejectedCt++;
      continue;
    }
    if (info.modality !== "MR" && info.modality !== "MR_RASTER") {
      rejectedUnknown++;
      continue;
    }

    if (relParts.length < 2) {
      missingLabels++;
      continue;
    }

    const rawLabel = relParts[relParts.length - 2];
    const subtype = normalizeSourceSubtype(rawLabel);
    if (!subtype) {
      missingLabels++;
      continue;
    }

    const digest = crypto.createHash("sha256").update(fs.readFileSync(imgPath)).digest("hex");
    const srcSplit = detectSourceSplit(relParts);

    const prevSha = seenSha.get(digest);
    if (prevSha) {
      exactDuplicates++;
      if ((prevSha.split === "training" && srcSplit === "testing") || (prevSha.split === "testing" && srcSplit === "training")) {
        trainTestExactOverlap++;
        if (exactOverlapSamples.length < 25) {
          exactOverlapSamples.push({ file: rel, matches: prevSha.rel, sha256: digest });
        }
      }
      continue;
    }
    seenSha.set(digest, { split: srcSplit, rel });

    const matchedDhash = seenDhashes.find((entry) => hammingDistance64(info.dhash, entry.dhash) <= 4);
    if (matchedDhash) {
      const dist = hammingDistance64(info.dhash, matchedDhash.dhash);
      nearDuplicates++;
      if ((matchedDhash.split === "training" && srcSplit === "testing") || (matchedDhash.split === "testing" && srcSplit === "training")) {
        trainTestNearOverlap++;
        if (nearOverlapSamples.length < 25) {
          nearOverlapSamples.push({ file: rel, matches: matchedDhash.rel, hamming_distance: dist });
        }
      }
      continue;
    }
    seenDhashes.push({ dhash: info.dhash, split: srcSplit, rel });

    const binaryLabel: "NO_TUMOUR" | "TUMOUR" = subtype === "notumor" ? "NO_TUMOUR" : "TUMOUR";
    const binaryIndex: 0 | 1 = binaryLabel === "NO_TUMOUR" ? 0 : 1;

    if (info.modality === "MR") confirmedDicomMr++;
    else unverifiedRasterMr++;

    minW = Math.min(minW, info.cols);
    maxW = Math.max(maxW, info.cols);
    minH = Math.min(minH, info.rows);
    maxH = Math.max(maxH, info.rows);
    const resKey = `${info.cols}x${info.rows}`;
    resolutionCounts.set(resKey, (resolutionCounts.get(resKey) || 0) + 1);

    binaryDistribution[binaryLabel]++;
    subtypeDistribution[subtype] = (subtypeDistribution[subtype] || 0) + 1;
    splitBinaryDistribution[srcSplit][binaryLabel] = (splitBinaryDistribution[srcSplit][binaryLabel] || 0) + 1;

    if (info.patientId) patientIds.add(info.patientId);
    else missingPatientIdCount++;

    confirmedRecords.push({
      image_path: imgPath,
      relative_path: rel,
      label: binaryLabel,
      label_index: binaryIndex,
      source_subtype: subtype,
      raw_label: rawLabel,
      source_split: srcSplit,
      modality_verification: info.modality === "MR" ? "VERIFIED_DICOM_MR" : "UNVERIFIED_RASTER",
      annotation_path: null,
      patient_id: info.patientId,
      rows: info.rows,
      cols: info.cols,
      sha256: digest,
      dhash: info.dhash,
    });
  }

  const classes = MRI_BINARY_CLASSES.filter((c) => binaryDistribution[c] > 0);
  const allHavePid = confirmedRecords.length > 0 && missingPatientIdCount === 0;
  const patientSplitAvailable = allHavePid && patientIds.size >= 3;

  const splitStrategy = patientSplitAvailable
    ? "PATIENT_GROUPED"
    : "DEDUPLICATED_SLICE_SPLIT_NO_PATIENT_IDS";
  const splitWarning = patientSplitAvailable
    ? null
    : `Patient IDs are unavailable on ${missingPatientIdCount} of ${confirmedRecords.length} MRI image(s). Duplicate removal (${exactDuplicates} exact SHA-256, ${nearDuplicates} dHash near-duplicates; ${trainTestExactOverlap} exact + ${trainTestNearOverlap} near Training/Testing overlaps excluded) cannot alone guarantee patient-independent validation because distinct slices from the same patient may remain.`;

  const topResolutions = Array.from(resolutionCounts.entries())
    .sort((a, b) => b[1] - a[1])
    .slice(0, 6)
    .map(([res, count]) => ({ resolution: res, count }));

  const dimensionSummary = {
    min_width: Number.isFinite(minW) ? minW : 0,
    max_width: maxW,
    min_height: Number.isFinite(minH) ? minH : 0,
    max_height: maxH,
    unique_resolution_count: resolutionCounts.size,
    top_resolutions: topResolutions,
  };

  const totalOverlap = trainTestExactOverlap + trainTestNearOverlap;
  const manifestPath = path.join(destResolved, "mri_verified_manifest.json");
  fs.writeFileSync(
    manifestPath,
    JSON.stringify(
      {
        schema_version: "3.0-mri-binary",
        modality_domain: "MRI",
        classification_task: "BINARY_MRI_TUMOUR_CLASSIFICATION",
        detected_format: detectedFormat,
        classes: [...MRI_BINARY_CLASSES],
        class_distribution: binaryDistribution,
        source_subtype_distribution: subtypeDistribution,
        split_class_distribution: splitBinaryDistribution,
        dimension_summary: dimensionSummary,
        patient_level_split_available: patientSplitAvailable,
        missing_patient_id_count: missingPatientIdCount,
        unique_patients_detected: patientIds.size,
        split_strategy: splitStrategy,
        split_warning: splitWarning,
        exact_duplicates_removed: exactDuplicates,
        near_duplicates_removed: nearDuplicates,
        train_test_exact_overlap_removed: trainTestExactOverlap,
        train_test_near_overlap_removed: trainTestNearOverlap,
        exact_overlap_samples: exactOverlapSamples,
        near_overlap_samples: nearOverlapSamples,
        records: confirmedRecords,
      },
      null,
      2
    ),
    "utf-8"
  );

  const isEligible = confirmedRecords.length >= 12 && classes.length === 2;

  return {
    detected_format: detectedFormat,
    modality_domain: "MRI" as const,
    legacy_ct_record: false,
    is_eligible_for_mri_training: isEligible,
    total_files: rawImageFiles.length,
    confirmed_mri_count: confirmedRecords.length,
    confirmed_dicom_mr_count: confirmedDicomMr,
    unverified_raster_mri_count: unverifiedRasterMr,
    rejected_ct_count: rejectedCt,
    rejected_unknown_count: rejectedUnknown,
    corrupted_count: corrupted,
    duplicate_count: exactDuplicates,
    near_duplicate_count: nearDuplicates,
    train_test_overlap_count: totalOverlap,
    train_test_exact_overlap_count: trainTestExactOverlap,
    train_test_near_overlap_count: trainTestNearOverlap,
    missing_label_count: missingLabels,
    patient_level_split_available: patientSplitAvailable,
    missing_patient_id_count: missingPatientIdCount,
    split_strategy: splitStrategy,
    split_warning: splitWarning,
    class_distribution: binaryDistribution,
    source_subtype_distribution: subtypeDistribution,
    dimension_summary: dimensionSummary,
    manifest_path: manifestPath,
    validation_report: {
      classification_task: "BINARY_MRI_TUMOUR_CLASSIFICATION",
      mri_only_policy_enforced: true,
      rejected_ct_count: rejectedCt,
      confirmed_dicom_mr_count: confirmedDicomMr,
      unverified_raster_mri_count: unverifiedRasterMr,
      exact_duplicates_removed: exactDuplicates,
      near_duplicates_removed: nearDuplicates,
      train_test_exact_overlap_removed: trainTestExactOverlap,
      train_test_near_overlap_removed: trainTestNearOverlap,
      deduplication_policy: "Retains Training/ over Testing/ on cross-split exact SHA-256 and <=4-bit Hamming dHash overlaps.",
      split_class_distribution: splitBinaryDistribution,
      source_subtype_distribution: subtypeDistribution,
      dimension_summary: dimensionSummary,
      split_strategy: splitStrategy,
      split_warning: splitWarning,
      eligibility_reason: !isEligible
        ? "Ineligible: Need >= 12 deduplicated MRI images spanning both NO_TUMOUR and TUMOUR classes."
        : patientSplitAvailable
          ? "Eligible: Binary MRI dataset audited with PatientID coverage."
          : "Audited for binary MRI CNN pipeline (no PatientIDs present — duplicate removal completed; patient independence unverified).",
    },
  };
}

/**
 * Builds a synthetic binary MRI (from glioma/meningioma/pituitary/notumor source folders)
 * + overlap + CT-rejection test ZIP archive so administrators can verify binary mapping,
 * duplicate removal, and CT-exclusion guardrails.
 */
export function buildTestValidationDatasetZip(): Buffer {
  const zip = new AdmZip();
  const classes: Array<{ folder: string; variant: "normal" | "lesion" }> = [
    { folder: "Training/glioma", variant: "lesion" },
    { folder: "Training/meningioma", variant: "lesion" },
    { folder: "Training/pituitary", variant: "lesion" },
    { folder: "Training/notumor", variant: "normal" },
  ];

  let firstGliomaDcm: Buffer | null = null;
  classes.forEach((cls, clsIdx) => {
    for (let i = 0; i < 4; i++) {
      const mriDcm = buildSyntheticMriDicomBytes({
        variant: cls.variant,
        sliceIndex: i % 3,
        patientId: `PAT_MRI_${clsIdx}_${100 + i}`,
        sequenceLabel: `AXIAL_T2_${cls.folder.split("/")[1].toUpperCase()}`,
      });
      if (clsIdx === 0 && i === 0) firstGliomaDcm = mriDcm;
      zip.addFile(`${cls.folder}/pat_mri_${clsIdx}_${100 + i}.dcm`, mriDcm);
    }
  });

  // Deliberate Testing/ duplicate overlap to verify cross-split deduplication reporting
  if (firstGliomaDcm) {
    zip.addFile("Testing/glioma/pat_mri_overlap_from_train.dcm", firstGliomaDcm);
  }

  // Deliberately include 2 CT DICOMs to verify strict CT rejection inside MRI datasets
  for (let c = 0; c < 2; c++) {
    const ctDcm = buildSyntheticTestDicomBytes({
      modality: "CT",
      variant: "lesion",
      sliceIndex: c,
      patientId: `PAT_CT_${900 + c}`,
    });
    zip.addFile(`Training/ct_contamination/pat_ct_${900 + c}.dcm`, ctDcm);
  }

  return zip.toBuffer();
}
