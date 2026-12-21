import fs from "node:fs";
import path from "node:path";
import AdmZip from "adm-zip";
import * as ort from "onnxruntime-node";
import type { ModelBackendType, ModelVersionRecord } from "./db.ts";
import { settings } from "./config.ts";
import { renderMriPreviewGrayscale } from "./dicomMri.ts";

export const MRI_TARGET_CLASSES = ["NO_TUMOUR", "TUMOUR"] as const;
export type MriBinaryClass = (typeof MRI_TARGET_CLASSES)[number];

export const BUNDLED_MRI_ONNX_REL_PATH = "models/neuroscan_mri_binary_cnn.onnx";
export const VERIFIED_BUNDLED_ONNX_SHA256 =
  "4cd93db3d780c0f9178140377dbe7295c93593d6ca6a5bb6423f529e584042c3";
export const VERIFIED_BUNDLED_VERSION_TAG = "BrainMRICNN-ONNX-2026-11-18";

export function resolveModelWeightsPath(weightsPath: string | null | undefined): string | null {
  if (!weightsPath || typeof weightsPath !== "string") return null;
  const trimmed = weightsPath.trim();
  if (!trimmed) return null;

  const candidates: string[] = [];
  if (path.isAbsolute(trimmed)) {
    candidates.push(trimmed);
  } else {
    candidates.push(path.resolve(process.cwd(), trimmed));
    candidates.push(path.resolve(import.meta.dirname, "..", trimmed));
  }

  // Rewrite legacy absolute container prefixes (e.g. /app/applet/...) to portable project-relative paths
  const norm = trimmed.replace(/\\/g, "/");
  for (const marker of ["/data/storage/models/", "/models/"]) {
    const idx = norm.indexOf(marker);
    if (idx !== -1) {
      const relFromMarker = norm.slice(idx + 1);
      candidates.push(path.resolve(process.cwd(), relFromMarker));
      candidates.push(path.resolve(import.meta.dirname, "..", relFromMarker));
    }
  }

  const base = path.basename(norm);
  if (base) {
    candidates.push(path.join(settings.storageRoot, "models", base));
    candidates.push(path.resolve(process.cwd(), "models", base));
  }

  for (const candidate of candidates) {
    try {
      if (fs.existsSync(candidate) && fs.statSync(candidate).isFile()) {
        return candidate;
      }
    } catch {
      // continue checking fallback candidates
    }
  }
  return null;
}

export const MRI_SOURCE_TO_BINARY_MAP: Record<string, MriBinaryClass> = {
  notumor: "NO_TUMOUR",
  no_tumor: "NO_TUMOUR",
  no_tumour: "NO_TUMOUR",
  healthy: "NO_TUMOUR",
  normal: "NO_TUMOUR",
  glioma: "TUMOUR",
  glioma_tumor: "TUMOUR",
  glioma_tumour: "TUMOUR",
  meningioma: "TUMOUR",
  meningioma_tumor: "TUMOUR",
  meningioma_tumour: "TUMOUR",
  pituitary: "TUMOUR",
  pituitary_tumor: "TUMOUR",
  pituitary_tumour: "TUMOUR",
};

export interface MriPreprocessingConfig {
  image_size: number;
  input_channels: 3;
  color_mode: "pil_rgb_direct";
  resize_method: "direct_resize_224x224_bilinear";
  letterboxing: false;
  pixel_scale: "divide_255";
  normalize_mean: [number, number, number];
  normalize_std: [number, number, number];
  tensor_layout: "NCHW";
  class_index_mapping: { "0": "NO_TUMOUR"; "1": "TUMOUR" };
}

export const DEFAULT_MRI_PREPROCESSING: MriPreprocessingConfig = {
  image_size: 224,
  input_channels: 3,
  color_mode: "pil_rgb_direct",
  resize_method: "direct_resize_224x224_bilinear",
  letterboxing: false,
  pixel_scale: "divide_255",
  normalize_mean: [0.485, 0.456, 0.406],
  normalize_std: [0.229, 0.224, 0.225],
  tensor_layout: "NCHW",
  class_index_mapping: { "0": "NO_TUMOUR", "1": "TUMOUR" },
};

/**
 * Exact MRI inference tensor preprocessor matching PyTorch / torchvision:
 *   image = Image.open(image_path).convert("RGB")
 *   transforms.Compose([
 *     transforms.Resize((224, 224)),
 *     transforms.ToTensor(),
 *     transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
 *   ])
 *
 * Uses direct bilinear resize to (imageSize x imageSize) with ZERO letterboxing or padding.
 * When `rgbBytes` (rows * cols * 3) is available from PNG/JPG/RGB-DICOM ingestion, preserves
 * exact 3-channel RGB values; for single-channel DICOM MR intensity arrays, converts intensity
 * to 8-bit [0..255] and replicates across 3 RGB channels (identical to PIL Image.convert("RGB")).
 */
export function preprocessMriIntensityToRgbTensor(
  intensity: Float32Array,
  rows: number,
  cols: number,
  config: Partial<MriPreprocessingConfig> = {},
  rgbBytes?: Uint8Array
): { tensor: Float32Array; imageSize: number; shape: [1, 3, number, number] } {
  const imageSize = config.image_size ?? DEFAULT_MRI_PREPROCESSING.image_size;
  const mean = config.normalize_mean ?? DEFAULT_MRI_PREPROCESSING.normalize_mean;
  const std = config.normalize_std ?? DEFAULT_MRI_PREPROCESSING.normalize_std;

  let srcRgb: Uint8Array;
  const expectedRgbLen = rows * cols * 3;
  if (rgbBytes && rgbBytes.length === expectedRgbLen) {
    srcRgb = rgbBytes;
  } else {
    let minVal = Infinity;
    let maxVal = -Infinity;
    for (let i = 0; i < intensity.length; i++) {
      if (intensity[i] < minVal) minVal = intensity[i];
      if (intensity[i] > maxVal) maxVal = intensity[i];
    }

    let gray8: Uint8Array;
    if (minVal >= 0 && maxVal <= 255) {
      gray8 = new Uint8Array(intensity.length);
      for (let i = 0; i < intensity.length; i++) {
        const v = Math.round(intensity[i]);
        gray8[i] = v < 0 ? 0 : v > 255 ? 255 : v;
      }
    } else {
      gray8 = renderMriPreviewGrayscale(intensity);
    }

    srcRgb = new Uint8Array(expectedRgbLen);
    for (let i = 0; i < rows * cols; i++) {
      const g = gray8[i] ?? 0;
      srcRgb[i * 3] = g;
      srcRgb[i * 3 + 1] = g;
      srcRgb[i * 3 + 2] = g;
    }
  }

  // Direct bilinear resize to (imageSize x imageSize) — NO letterboxing or black borders
  const hw = imageSize * imageSize;
  const tensor = new Float32Array(3 * hw);

  for (let y = 0; y < imageSize; y++) {
    const srcY = ((y + 0.5) / imageSize) * rows - 0.5;
    const y0 = Math.max(0, Math.min(rows - 1, Math.floor(srcY)));
    const y1 = Math.max(0, Math.min(rows - 1, y0 + 1));
    const fy = Math.max(0, Math.min(1, srcY - y0));

    for (let x = 0; x < imageSize; x++) {
      const srcX = ((x + 0.5) / imageSize) * cols - 0.5;
      const x0 = Math.max(0, Math.min(cols - 1, Math.floor(srcX)));
      const x1 = Math.max(0, Math.min(cols - 1, x0 + 1));
      const fx = Math.max(0, Math.min(1, srcX - x0));

      const i00 = (y0 * cols + x0) * 3;
      const i01 = (y0 * cols + x1) * 3;
      const i10 = (y1 * cols + x0) * 3;
      const i11 = (y1 * cols + x1) * 3;
      const dstIdx = y * imageSize + x;

      for (let c = 0; c < 3; c++) {
        const v00 = srcRgb[i00 + c];
        const v01 = srcRgb[i01 + c];
        const v10 = srcRgb[i10 + c];
        const v11 = srcRgb[i11 + c];
        const top = v00 + (v01 - v00) * fx;
        const bot = v10 + (v11 - v10) * fx;
        const val = top + (bot - top) * fy;
        tensor[c * hw + dstIdx] = (val / 255.0 - mean[c]) / std[c];
      }
    }
  }

  return { tensor, imageSize, shape: [1, 3, imageSize, imageSize] };
}

export interface StudyInferenceResult {
  model_configured: boolean;
  mode: "DEMONSTRATION_MODE" | "INFERENCE";
  banner: string | null;
  message: string | null;
  predicted_category: MriBinaryClass | null;
  binary_classification: MriBinaryClass | null;
  class_probabilities: { NO_TUMOUR: number; TUMOUR: number } | null;
  confidence: number | null;
  uncertainty: number | null;
  suspicious_slice_index: number | null;
  abnormality_location: string | null;
  bounding_boxes: Array<{ label: string; confidence: number; xyxy: number[] }> | null;
  heatmap_png_bytes: Buffer | null;
  segmentation_png_bytes: Buffer | null;
  slice_scores: number[];
  gradcam_available: boolean;
}

export interface MriModelInputSpec {
  target_classes: string[];
  classification_task: "BINARY_MRI_TUMOUR_CLASSIFICATION";
  preprocessing: MriPreprocessingConfig;
  normalization: string;
  ct_hu_used: false;
}

export interface MriInferenceAdapter {
  readonly backendType: ModelBackendType;
  readonly displayName: string;
  readonly isEducationalBaseline: boolean;
  isReady: (model: ModelVersionRecord | null) => boolean;
  predictStudy: (
    slices: Array<{ intensity: Float32Array; rgbBytes?: Uint8Array; rows: number; cols: number }>,
    model: ModelVersionRecord
  ) => Promise<StudyInferenceResult>;
}

export const MODEL_ADAPTER_SPEC: {
  modality_domain: "MRI";
  supported_backends: Array<{
    backend_type: ModelBackendType;
    display_name: string;
    status: "READY_WHEN_TRAINED" | "PLANNED_ADAPTER_INTERFACE" | "LEGACY_CT_QUARANTINED";
    notes: string;
  }>;
  cnn_input_contract: MriModelInputSpec;
} = {
  modality_domain: "MRI",
  supported_backends: [
    {
      backend_type: "mri_cnn_onnx",
      display_name: "Binary Brain MRI CNN (PyTorch → ONNX Runtime)",
      status: "READY_WHEN_TRAINED",
      notes:
        "Binary MRI CNN classifier (0 = NO_TUMOUR, 1 = TUMOUR) executed natively via onnxruntime-node when a verified self-contained .onnx checkpoint is uploaded and activated. Remains in Demonstration Mode until active ONNX weights exist on disk.",
    },
    {
      backend_type: "mri_cnn_http_adapter",
      display_name: "Local Python Binary MRI CNN Service Adapter (CNN_INFERENCE_URL)",
      status: "PLANNED_ADAPTER_INTERFACE",
      notes:
        "Optional external PyTorch/ONNX microservice bridge when CNN_INFERENCE_URL is configured.",
    },
    {
      backend_type: "linear_baseline_json",
      display_name: "Legacy MultiWindow_CT_Net (Quarantined CT Only)",
      status: "LEGACY_CT_QUARANTINED",
      notes:
        "Historical CT Hounsfield Unit linear model preserved strictly for legacy audit traceability; blocked from running on MRI studies.",
    },
  ],
  cnn_input_contract: {
    target_classes: [...MRI_TARGET_CLASSES],
    classification_task: "BINARY_MRI_TUMOUR_CLASSIFICATION",
    preprocessing: DEFAULT_MRI_PREPROCESSING,
    normalization:
      "PIL Image.convert('RGB') -> direct bilinear Resize((224, 224)) (NO letterboxing) -> /255.0 -> ImageNet mean [0.485, 0.456, 0.406] and std [0.229, 0.224, 0.225] (zero CT Hounsfield Unit rescaling).",
    ct_hu_used: false,
  },
};

function buildMriDemonstrationModeResult(customMessage?: string): StudyInferenceResult {
  return {
    model_configured: false,
    mode: "DEMONSTRATION_MODE",
    banner: "AI MODEL NOT CONFIGURED – DEMONSTRATION MODE",
    message:
      customMessage ||
      "No trained and active binary Brain MRI ONNX CNN weights (NO_TUMOUR vs TUMOUR) are currently loaded. Predictions, confidence scores, confusion metrics, and Grad-CAM overlays are withheld so no diagnostic output is fabricated.",
    predicted_category: null,
    binary_classification: null,
    class_probabilities: null,
    confidence: null,
    uncertainty: null,
    suspicious_slice_index: null,
    abnormality_location: null,
    bounding_boxes: null,
    heatmap_png_bytes: null,
    segmentation_png_bytes: null,
    slice_scores: [],
    gradcam_available: false,
  };
}

interface CachedOnnxSession {
  weightsPath: string;
  mtimeMs: number;
  session: ort.InferenceSession;
  inputName: string;
  outputName: string;
}

let cachedOnnx: CachedOnnxSession | null = null;

async function getOrCreateOnnxSession(weightsPath: string): Promise<CachedOnnxSession> {
  const stat = fs.statSync(weightsPath);
  if (cachedOnnx && cachedOnnx.weightsPath === weightsPath && cachedOnnx.mtimeMs === stat.mtimeMs) {
    return cachedOnnx;
  }
  const session = await ort.InferenceSession.create(weightsPath, {
    executionProviders: ["cpu"],
  });
  const inputName = session.inputNames[0];
  const outputName = session.outputNames[0];
  if (!inputName || !outputName) {
    throw new Error("ONNX model must define at least one input tensor and one output tensor.");
  }
  cachedOnnx = { weightsPath, mtimeMs: stat.mtimeMs, session, inputName, outputName };
  return cachedOnnx;
}

const MAX_ONNX_UNCOMPRESSED_BYTES = 150 * 1024 * 1024;
const DATASET_MEDIA_EXTS = new Set([".png", ".jpg", ".jpeg", ".dcm", ".bmp", ".tif", ".tiff"]);

function isIgnoredZipMetadataEntry(entryName: string): boolean {
  const norm = entryName.replace(/\\/g, "/");
  const base = path.posix.basename(norm);
  return norm.includes("__MACOSX/") || norm.startsWith("__MACOSX") || base.startsWith("._") || base === ".DS_Store";
}

function hasUnsafeZipPath(entryName: string): boolean {
  const norm = entryName.replace(/\\/g, "/");
  return (
    norm.includes("..") ||
    norm.startsWith("/") ||
    /^[a-zA-Z]:/.test(norm) ||
    norm.split("/").some((seg) => seg === "..")
  );
}

/**
 * Distinguishes an ONNX model ZIP (contains .onnx and zero image/DICOM files)
 * from a dataset ZIP so existing dataset ZIP audit behavior stays untouched.
 */
export function isOnnxModelZipBuffer(zipBuffer: Buffer): boolean {
  try {
    const zip = new AdmZip(zipBuffer);
    let hasOnnx = false;
    let hasDatasetMedia = false;
    for (const entry of zip.getEntries()) {
      if (entry.isDirectory || isIgnoredZipMetadataEntry(entry.entryName)) continue;
      const ext = path.posix.extname(entry.entryName.replace(/\\/g, "/")).toLowerCase();
      if (ext === ".onnx") hasOnnx = true;
      if (DATASET_MEDIA_EXTS.has(ext)) hasDatasetMedia = true;
    }
    return hasOnnx && !hasDatasetMedia;
  } catch {
    return false;
  }
}

/**
 * Securely extracts a single self-contained `.onnx` file from a ZIP buffer.
 * Rejects path traversal, multiple `.onnx` files, external `.onnx.data` splits,
 * or unexpected auxiliary files.
 */
export function extractSingleOnnxFromZipBuffer(zipBuffer: Buffer): {
  onnxFilename: string;
  onnxBuffer: Buffer;
} {
  let zip: AdmZip;
  try {
    zip = new AdmZip(zipBuffer);
  } catch (err) {
    throw new Error(`Invalid or corrupted ZIP archive: ${(err as Error).message}`);
  }

  const validFiles: AdmZip.IZipEntry[] = [];
  for (const entry of zip.getEntries()) {
    if (entry.isDirectory || isIgnoredZipMetadataEntry(entry.entryName)) continue;
    if (hasUnsafeZipPath(entry.entryName)) {
      throw new Error(`Unsafe ZIP entry path rejected: '${entry.entryName}'.`);
    }
    validFiles.push(entry);
  }

  const onnxEntries = validFiles.filter((e) => e.entryName.toLowerCase().endsWith(".onnx"));
  const externalDataEntries = validFiles.filter((e) => e.entryName.toLowerCase().endsWith(".onnx.data"));
  const otherEntries = validFiles.filter((e) => !e.entryName.toLowerCase().endsWith(".onnx"));

  if (externalDataEntries.length > 0) {
    throw new Error(
      "ZIP contains external '.onnx.data' weights alongside '.onnx'. Export a single self-contained '.onnx' file (e.g., torch.onnx.export(..., dynamo=False))."
    );
  }
  if (onnxEntries.length === 0) {
    throw new Error("ZIP archive does not contain an '.onnx' model file.");
  }
  if (onnxEntries.length > 1) {
    throw new Error(
      `ZIP archive contains ${onnxEntries.length} '.onnx' files; expected strictly 1 '.onnx' model file.`
    );
  }
  if (otherEntries.length > 0) {
    const names = otherEntries.slice(0, 5).map((e) => e.entryName).join(", ");
    throw new Error(
      `Model ZIP must contain strictly 1 '.onnx' file without unexpected files (${names}). Upload dataset archives using the Dataset ZIP workflow.`
    );
  }

  const target = onnxEntries[0];
  if (target.header.size <= 0 || target.header.size > MAX_ONNX_UNCOMPRESSED_BYTES) {
    throw new Error(
      `ONNX entry '${target.entryName}' has invalid uncompressed size (${target.header.size} bytes).`
    );
  }

  const onnxBuffer = target.getData();
  if (!onnxBuffer || onnxBuffer.length === 0 || onnxBuffer.length > MAX_ONNX_UNCOMPRESSED_BYTES) {
    throw new Error(`Extracted ONNX file '${target.entryName}' is empty or exceeds size limits.`);
  }

  return {
    onnxFilename: path.posix.basename(target.entryName.replace(/\\/g, "/")),
    onnxBuffer,
  };
}

export async function inspectAndValidateOnnxModel(
  onnxPath: string,
  expectedImageSize = 224
): Promise<{
  inputName: string;
  outputName: string;
  inputShape: [number, number, number, number];
  outputShape: number[];
  smokeTest: {
    passed: true;
    inputShape: [number, number, number, number];
    outputShape: [number, number];
    sampleLogits: [number, number];
    sampleProbabilities: { NO_TUMOUR: number; TUMOUR: number };
    durationMs: number;
  };
}> {
  const session = await ort.InferenceSession.create(onnxPath, {
    executionProviders: ["cpu"],
  });
  const inputName = session.inputNames[0];
  const outputName = session.outputNames[0];
  if (!inputName || !outputName) {
    throw new Error("Invalid ONNX graph: missing input or output tensor names.");
  }

  type TensorMeta = { name?: string; type?: string; shape?: Array<number | string> };
  const inputMeta = (session as unknown as { inputMetadata?: TensorMeta[] }).inputMetadata?.[0];
  const outputMeta = (session as unknown as { outputMetadata?: TensorMeta[] }).outputMetadata?.[0];

  if (inputMeta?.type && inputMeta.type !== "float32") {
    throw new Error(`Expected ONNX input type 'float32', got '${inputMeta.type}'.`);
  }
  if (Array.isArray(inputMeta?.shape)) {
    const s = inputMeta.shape;
    if (s.length !== 4) {
      throw new Error(`Expected 4D ONNX input [1, 3, ${expectedImageSize}, ${expectedImageSize}], got [${s.join(", ")}].`);
    }
    const batchDim = s[0];
    const cDim = Number(s[1]);
    const hDim = Number(s[2]);
    const wDim = Number(s[3]);
    const validBatch = typeof batchDim === "string" || Number(batchDim) === 1 || Number(batchDim) < 0;
    if (!validBatch || cDim !== 3 || hDim !== expectedImageSize || wDim !== expectedImageSize) {
      throw new Error(
        `ONNX input shape mismatch: expected [1, 3, ${expectedImageSize}, ${expectedImageSize}], got [${s.join(", ")}].`
      );
    }
  }
  if (Array.isArray(outputMeta?.shape)) {
    const os = outputMeta.shape;
    if (os.length !== 2 || Number(os[1]) !== 2) {
      throw new Error(`ONNX output shape mismatch: expected [1, 2], got [${os.join(", ")}].`);
    }
  }

  // Execute real CPU inference smoke test with deterministic ImageNet-normalized pattern
  const dummyLen = 1 * 3 * expectedImageSize * expectedImageSize;
  const smokeData = new Float32Array(dummyLen);
  const hw = expectedImageSize * expectedImageSize;
  for (let i = 0; i < hw; i++) {
    const normVal = ((i % expectedImageSize) / expectedImageSize - 0.45) / 0.225;
    smokeData[i] = normVal;
    smokeData[hw + i] = normVal;
    smokeData[2 * hw + i] = normVal;
  }

  const t0 = Date.now();
  const dummyTensor = new ort.Tensor("float32", smokeData, [1, 3, expectedImageSize, expectedImageSize]);
  const outputs = await session.run({ [inputName]: dummyTensor });
  const durationMs = Math.max(1, Date.now() - t0);

  const outTensor = outputs[outputName];
  if (!outTensor || !outTensor.data) {
    throw new Error(`ONNX CPU smoke test failed: output tensor '${outputName}' returned no data.`);
  }
  const outDims = outTensor.dims.map((d) => Number(d));
  if (outDims.length !== 2 || outDims[0] !== 1 || outDims[1] !== 2 || outTensor.data.length !== 2) {
    throw new Error(
      `Expected a 2-class binary classifier output [1, 2] for [NO_TUMOUR, TUMOUR], but output tensor '${outputName}' produced shape [${outDims.join(", ")}].`
    );
  }
  const logit0 = Number(outTensor.data[0]);
  const logit1 = Number(outTensor.data[1]);
  if (!Number.isFinite(logit0) || !Number.isFinite(logit1)) {
    throw new Error("ONNX CPU smoke test failed: model produced non-finite output logits.");
  }

  const probs = softmaxBinary(logit0, logit1);

  return {
    inputName,
    outputName,
    inputShape: [1, 3, expectedImageSize, expectedImageSize],
    outputShape: outDims,
    smokeTest: {
      passed: true,
      inputShape: [1, 3, expectedImageSize, expectedImageSize],
      outputShape: [1, 2],
      sampleLogits: [Number(logit0.toFixed(6)), Number(logit1.toFixed(6))],
      sampleProbabilities: {
        NO_TUMOUR: Number(probs.NO_TUMOUR.toFixed(4)),
        TUMOUR: Number(probs.TUMOUR.toFixed(4)),
      },
      durationMs,
    },
  };
}

function softmaxBinary(logitNoTumour: number, logitTumour: number): { NO_TUMOUR: number; TUMOUR: number } {
  const maxL = Math.max(logitNoTumour, logitTumour);
  const e0 = Math.exp(logitNoTumour - maxL);
  const e1 = Math.exp(logitTumour - maxL);
  const denom = e0 + e1;
  return {
    NO_TUMOUR: e0 / denom,
    TUMOUR: e1 / denom,
  };
}

function shannonEntropyBits(p0: number, p1: number): number {
  let h = 0;
  if (p0 > 1e-12) h -= p0 * Math.log2(p0);
  if (p1 > 1e-12) h -= p1 * Math.log2(p1);
  return Math.max(0, Math.min(1, Number(h.toFixed(4))));
}

const mriOnnxAdapter: MriInferenceAdapter = {
  backendType: "mri_cnn_onnx",
  displayName: "Binary Brain MRI CNN (ONNX Runtime)",
  isEducationalBaseline: false,
  isReady: (model) =>
    Boolean(
      model &&
        model.backend_type === "mri_cnn_onnx" &&
        model.modality_domain === "MRI" &&
        !model.legacy_ct_record &&
        model.validation_passed &&
        resolveModelWeightsPath(model.weights_path)
    ),
  predictStudy: async (slices, model) => {
    const resolvedWeightsPath = resolveModelWeightsPath(model.weights_path);
    if (!resolvedWeightsPath) {
      return buildMriDemonstrationModeResult(
        "Registered ONNX weights file was not found on disk. Remaining in Demonstration Mode."
      );
    }

    const { session, inputName, outputName } = await getOrCreateOnnxSession(resolvedWeightsPath);
    const preprocCfg = (model.preprocessing || {}) as Partial<MriPreprocessingConfig>;

    const sliceProbs: Array<{ NO_TUMOUR: number; TUMOUR: number }> = [];
    for (const slice of slices) {
      const { tensor, shape } = preprocessMriIntensityToRgbTensor(
        slice.intensity,
        slice.rows,
        slice.cols,
        {
          image_size: model.input_size ?? preprocCfg.image_size ?? 224,
          normalize_mean: preprocCfg.normalize_mean ?? DEFAULT_MRI_PREPROCESSING.normalize_mean,
          normalize_std: preprocCfg.normalize_std ?? DEFAULT_MRI_PREPROCESSING.normalize_std,
        },
        slice.rgbBytes
      );

      const inputTensor = new ort.Tensor("float32", tensor, shape);
      const outputs = await session.run({ [inputName]: inputTensor });
      const out = outputs[outputName];
      if (!out || out.data.length !== 2) {
        throw new Error(
          `Unexpected ONNX output size (${out?.data?.length ?? 0}); expected 2 logits [NO_TUMOUR, TUMOUR].`
        );
      }
      const probs = softmaxBinary(Number(out.data[0]), Number(out.data[1]));
      sliceProbs.push(probs);
    }

    // For multi-slice studies, select the slice with peak TUMOUR probability as representative;
    // for single-image uploads (slices.length === 1), this is the exact single slice probability.
    let repIdx = 0;
    for (let i = 1; i < sliceProbs.length; i++) {
      if (sliceProbs[i].TUMOUR > sliceProbs[repIdx].TUMOUR) {
        repIdx = i;
      }
    }

    const repProbs = sliceProbs[repIdx];
    const pNoTumour = Number(repProbs.NO_TUMOUR.toFixed(4));
    const pTumour = Number(repProbs.TUMOUR.toFixed(4));
    const predicted: MriBinaryClass = repProbs.TUMOUR >= repProbs.NO_TUMOUR ? "TUMOUR" : "NO_TUMOUR";
    const confidence = Number(Math.max(repProbs.NO_TUMOUR, repProbs.TUMOUR).toFixed(4));
    const uncertainty = shannonEntropyBits(repProbs.NO_TUMOUR, repProbs.TUMOUR);

    return {
      model_configured: true,
      mode: "INFERENCE",
      banner: null,
      message:
        "Educational Brain MRI ONNX CNN inference completed (0 = NO_TUMOUR, 1 = TUMOUR). Not a clinical diagnosis; exploratory checkpoint evaluation metrics are not clinically validated.",
      predicted_category: predicted,
      binary_classification: predicted,
      class_probabilities: {
        NO_TUMOUR: pNoTumour,
        TUMOUR: pTumour,
      },
      confidence,
      uncertainty,
      suspicious_slice_index: repIdx,
      abnormality_location: null,
      bounding_boxes: null,
      heatmap_png_bytes: null,
      segmentation_png_bytes: null,
      slice_scores: sliceProbs.map((p) => Number(p.TUMOUR.toFixed(4))),
      gradcam_available: false,
    };
  },
};

const mriHttpAdapterStub: MriInferenceAdapter = {
  backendType: "mri_cnn_http_adapter",
  displayName: "Local Python Binary MRI CNN Service",
  isEducationalBaseline: false,
  isReady: () => Boolean(settings.cnnInferenceUrl),
  predictStudy: async () =>
    buildMriDemonstrationModeResult(
      "External CNN_INFERENCE_URL microservice adapter is configured as a stub; use ONNX Runtime weights upload or implement the external HTTP call."
    ),
};

export async function runMriStudyInference(
  slices: Array<{ intensity: Float32Array; rgbBytes?: Uint8Array; rows: number; cols: number }>,
  activeModel: ModelVersionRecord | null
): Promise<StudyInferenceResult> {
  if (slices.length === 0) {
    return buildMriDemonstrationModeResult("Study contains no MRI slices.");
  }

  // Strictly refuse legacy CT models on MRI studies
  if (!activeModel || activeModel.modality_domain === "CT_LEGACY" || activeModel.legacy_ct_record) {
    return buildMriDemonstrationModeResult(
      activeModel
        ? "Legacy CT model weights cannot be applied to Brain MRI scans. Remaining in Demonstration Mode until a trained binary MRI CNN is activated."
        : undefined
    );
  }

  if (mriOnnxAdapter.isReady(activeModel)) {
    return await mriOnnxAdapter.predictStudy(slices, activeModel);
  }

  if (activeModel.backend_type === "mri_cnn_http_adapter" && mriHttpAdapterStub.isReady(activeModel)) {
    return await mriHttpAdapterStub.predictStudy(slices, activeModel);
  }

  return buildMriDemonstrationModeResult();
}
