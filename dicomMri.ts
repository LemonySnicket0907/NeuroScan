import crypto from "node:crypto";
import dicomParser from "dicom-parser";
import jpeg from "jpeg-js";
import { PNG } from "pngjs";
import {
  anonymizeDicomBuffer,
  encodeGrayscalePng,
  isDicomBuffer,
  ModalityValidationError,
} from "./dicomCt.ts";

export { ModalityValidationError };

const CT_ONLY_KEYWORDS = /\b(ct|ncct|cect|head_ct|brain_ct|hounsfield|bone_window)\b/i;
const NON_BRAIN_BODY_PARTS = new Set([
  "CHEST",
  "ABDOMEN",
  "PELVIS",
  "LUNG",
  "EXTREMITY",
  "KNEE",
  "SHOULDER",
  "SPINE",
]);

export interface ProcessedMriSlice {
  cleanRawBytes: Buffer;
  previewPngBytes: Buffer;
  intensityArray: Float32Array;
  rgbArray?: Uint8Array;
  dicomMetadataPresent: boolean;
  modality: "MR" | "MR_UNVERIFIED_RASTER";
  fileFormat: "DICOM" | "PNG" | "JPG";
  sliceNumber: number;
  sliceLocation: number | null;
  rows: number;
  cols: number;
  intensityMin: number;
  intensityMax: number;
  mriSequence: string | null;
  pixelScaleNote: string;
  anonymizedMetadata: Record<string, unknown>;
}

/**
 * Percentile-based display windowing for arbitrary MRI signal intensities.
 * Preserves original raw intensity values in `intensityArray` while creating
 * a readable 8-bit preview PNG without any CT Hounsfield Unit assumptions.
 */
export function renderMriPreviewGrayscale(values: Float32Array): Uint8Array {
  const n = values.length;
  const out = new Uint8Array(n);
  if (n === 0) return out;

  const stride = Math.max(1, Math.floor(n / 8192));
  const sampled: number[] = [];
  for (let i = 0; i < n; i += stride) {
    const v = values[i];
    if (Number.isFinite(v)) sampled.push(v);
  }
  sampled.sort((a, b) => a - b);

  const pLow = sampled[Math.floor(sampled.length * 0.01)] ?? 0;
  const pHigh = sampled[Math.min(sampled.length - 1, Math.floor(sampled.length * 0.995))] ?? 1;
  const range = Math.max(pHigh - pLow, 1e-6);

  for (let i = 0; i < n; i++) {
    const scaled = ((values[i] - pLow) / range) * 255;
    out[i] = scaled <= 0 ? 0 : scaled >= 255 ? 255 : Math.round(scaled);
  }
  return out;
}

export function processUploadedMriSlice(
  rawBytes: Buffer,
  filename: string,
  fallbackIndex = 0
): ProcessedMriSlice {
  if (isDicomBuffer(rawBytes, filename)) {
    let dataSet: dicomParser.DataSet;
    try {
      dataSet = dicomParser.parseDicom(new Uint8Array(rawBytes));
    } catch (err) {
      throw new ModalityValidationError(
        `Corrupted or unreadable DICOM file '${filename}': ${(err as Error).message}`
      );
    }

    const modality = (dataSet.string("x00080060") || "").trim().toUpperCase();
    if (modality === "CT") {
      throw new ModalityValidationError(
        `CT scan rejected ('${filename}'): DICOM Modality is CT. NeuroScan AI analyzes Brain MRI scans only; CT images are strictly rejected to prevent cross-modality errors.`
      );
    }
    if (modality !== "MR") {
      throw new ModalityValidationError(
        `Unsupported DICOM modality '${modality || "UNKNOWN"}' in '${filename}'. Only Brain MRI (Modality=MR) DICOM files are accepted.`
      );
    }

    const bodyPart = (dataSet.string("x00180015") || "").trim().toUpperCase();
    if (bodyPart && NON_BRAIN_BODY_PARTS.has(bodyPart)) {
      throw new ModalityValidationError(
        `Non-brain MRI rejected ('${filename}'): BodyPartExamined is '${bodyPart}'.`
      );
    }

    const seriesDesc = (dataSet.string("x0008103e") || "").trim();
    if (CT_ONLY_KEYWORDS.test(seriesDesc)) {
      throw new ModalityValidationError(
        `CT-labeled series rejected in '${filename}' ('${seriesDesc}').`
      );
    }

    const rows = dataSet.uint16("x00280010") || 0;
    const cols = dataSet.uint16("x00280011") || 0;
    const samplesPerPixel = dataSet.uint16("x00280002") || 1;
    const bitsAllocated = dataSet.uint16("x00280100") || 16;
    const pixelRep = dataSet.uint16("x00280103") || 0;

    const pixelElement = dataSet.elements.x7fe00010;
    if (!pixelElement || rows < 32 || cols < 32) {
      throw new ModalityValidationError(`Missing or invalid pixel matrix in DICOM '${filename}'.`);
    }

    const totalPixels = rows * cols;
    const intensity = new Float32Array(totalPixels);
    const offset = pixelElement.dataOffset;

    let rgbArray: Uint8Array | undefined;
    if (samplesPerPixel === 3 && bitsAllocated === 8) {
      if (offset + totalPixels * 3 > rawBytes.length) {
        throw new ModalityValidationError(`Truncated RGB pixel buffer in DICOM '${filename}'.`);
      }
      rgbArray = new Uint8Array(totalPixels * 3);
      for (let i = 0; i < totalPixels; i++) {
        const p = offset + i * 3;
        const r = rawBytes[p];
        const g = rawBytes[p + 1];
        const b = rawBytes[p + 2];
        rgbArray[i * 3] = r;
        rgbArray[i * 3 + 1] = g;
        rgbArray[i * 3 + 2] = b;
        intensity[i] = Math.round(0.299 * r + 0.587 * g + 0.114 * b);
      }
    } else if (bitsAllocated === 16) {
      if (offset + totalPixels * 2 > rawBytes.length) {
        throw new ModalityValidationError(`Truncated 16-bit pixel buffer in DICOM '${filename}'.`);
      }
      const view = new DataView(rawBytes.buffer, rawBytes.byteOffset + offset, totalPixels * 2);
      for (let i = 0; i < totalPixels; i++) {
        intensity[i] = pixelRep === 1 ? view.getInt16(i * 2, true) : view.getUint16(i * 2, true);
      }
    } else if (bitsAllocated === 8) {
      if (offset + totalPixels > rawBytes.length) {
        throw new ModalityValidationError(`Truncated 8-bit pixel buffer in DICOM '${filename}'.`);
      }
      for (let i = 0; i < totalPixels; i++) {
        intensity[i] = rawBytes[offset + i];
      }
    } else {
      throw new ModalityValidationError(
        `Unsupported BitsAllocated=${bitsAllocated} (SamplesPerPixel=${samplesPerPixel}) in DICOM '${filename}'.`
      );
    }

    let intensityMin = Infinity;
    let intensityMax = -Infinity;
    for (let i = 0; i < intensity.length; i++) {
      if (intensity[i] < intensityMin) intensityMin = intensity[i];
      if (intensity[i] > intensityMax) intensityMax = intensity[i];
    }

    const rawPid = dataSet.string("x00100020") || "UNKNOWN";
    const pidHash = crypto.createHash("sha256").update(rawPid).digest("hex").slice(0, 12);
    const anonPid = `ANON-${pidHash}`;

    const cleanDcm = anonymizeDicomBuffer(rawBytes, dataSet, anonPid);
    const previewGray = renderMriPreviewGrayscale(intensity);
    const previewPngBytes = encodeGrayscalePng(previewGray, cols, rows);

    const instStr = dataSet.string("x00200013");
    const sliceLocStr = dataSet.string("x00201041");
    const sliceNumber = instStr ? Number(instStr) || fallbackIndex : fallbackIndex;
    const sliceLocation = sliceLocStr !== undefined && sliceLocStr !== "" ? Number(sliceLocStr) : null;

    const seqName = (dataSet.string("x00180024") || "").trim();
    const scanSeq = (dataSet.string("x00180020") || "").trim();
    const tr = (dataSet.string("x00180080") || "").trim();
    const te = (dataSet.string("x00180081") || "").trim();
    const fieldStrength = (dataSet.string("x00180087") || "").trim();
    const mriSequence = seqName || scanSeq || seriesDesc || "Brain MRI";

    return {
      cleanRawBytes: cleanDcm,
      previewPngBytes,
      intensityArray: intensity,
      rgbArray,
      dicomMetadataPresent: true,
      modality: "MR",
      fileFormat: "DICOM",
      sliceNumber,
      sliceLocation: sliceLocation !== null && Number.isFinite(sliceLocation) ? sliceLocation : null,
      rows,
      cols,
      intensityMin,
      intensityMax,
      mriSequence,
      pixelScaleNote: `Raw DICOM MR signal [${intensityMin.toFixed(0)}..${intensityMax.toFixed(0)}] (no CT HU conversion)`,
      anonymizedMetadata: {
        Modality: modality,
        BodyPartExamined: bodyPart || "BRAIN/HEAD",
        SequenceName: mriSequence,
        ScanningSequence: scanSeq || "N/A",
        RepetitionTimeMs: tr || "N/A",
        EchoTimeMs: te || "N/A",
        MagneticFieldStrengthT: fieldStrength || "N/A",
        SliceThickness: dataSet.string("x00180050") || "N/A",
        PixelSpacing: dataSet.string("x00280030") || "N/A",
        SeriesDescription: seriesDesc || "Brain MRI",
        AnonymizedPatientRef: anonPid,
      },
    };
  }

  // Standard raster MRI path: PNG / JPG / JPEG (supports variable image dimensions)
  const ext = filename.toLowerCase().split(".").pop() || "";
  if (!["png", "jpg", "jpeg"].includes(ext)) {
    throw new ModalityValidationError(
      `Unsupported file format '${filename}'. Allowed: DICOM (.dcm), PNG, JPG, JPEG, or ZIP archive.`
    );
  }

  if (CT_ONLY_KEYWORDS.test(filename)) {
    throw new ModalityValidationError(
      `CT-labeled file rejected ('${filename}'): Filename indicates CT modality. Only Brain MRI images are accepted.`
    );
  }

  let width = 0;
  let height = 0;
  let rgba: Uint8Array;

  try {
    if (ext === "png") {
      const parsed = PNG.sync.read(rawBytes);
      width = parsed.width;
      height = parsed.height;
      rgba = parsed.data;
    } else {
      const decoded = jpeg.decode(rawBytes, { useTArray: true });
      width = decoded.width;
      height = decoded.height;
      rgba = decoded.data;
    }
  } catch (err) {
    throw new ModalityValidationError(`Corrupted image '${filename}': ${(err as Error).message}`);
  }

  if (width < 32 || height < 32) {
    throw new ModalityValidationError(`Image '${filename}' is too small (${width}x${height}). Minimum 32x32.`);
  }

  const totalPixels = width * height;
  let highChromaCount = 0;
  const gray = new Uint8Array(totalPixels);
  const intensity = new Float32Array(totalPixels);
  const rgbArray = new Uint8Array(totalPixels * 3);

  let intensityMin = Infinity;
  let intensityMax = -Infinity;

  for (let i = 0; i < totalPixels; i++) {
    const p = i * 4;
    const r = rgba[p];
    const g = rgba[p + 1];
    const b = rgba[p + 2];
    rgbArray[i * 3] = r;
    rgbArray[i * 3 + 1] = g;
    rgbArray[i * 3 + 2] = b;
    const maxC = Math.max(r, g, b);
    const minC = Math.min(r, g, b);
    if (maxC - minC > 45) highChromaCount++;
    const lum = Math.round(0.299 * r + 0.587 * g + 0.114 * b);
    gray[i] = lum;
    intensity[i] = lum;
    if (lum < intensityMin) intensityMin = lum;
    if (lum > intensityMax) intensityMax = lum;
  }

  const colorfulRatio = highChromaCount / totalPixels;
  if (colorfulRatio > 0.25) {
    throw new ModalityValidationError(
      `Non-radiological high-color image rejected ('${filename}'): ${(colorfulRatio * 100).toFixed(0)}% high-chroma pixels.`
    );
  }

  const cleanPng = encodeGrayscalePng(gray, width, height);

  return {
    cleanRawBytes: cleanPng,
    previewPngBytes: cleanPng,
    intensityArray: intensity,
    rgbArray,
    dicomMetadataPresent: false,
    modality: "MR_UNVERIFIED_RASTER",
    fileFormat: ext === "png" ? "PNG" : "JPG",
    sliceNumber: fallbackIndex,
    sliceLocation: null,
    rows: height,
    cols: width,
    intensityMin,
    intensityMax,
    mriSequence: null,
    pixelScaleNote: "8-bit RGB raster preserved for inference + BT.601 luminance for viewer (no DICOM MRI metadata)",
    anonymizedMetadata: {
      Modality: "MR_UNVERIFIED_RASTER",
      DICOMMetadataPresent: false,
      Dimensions: `${width}x${height}`,
      ColorConversion: "PIL RGB direct (3ch) for CNN inference; BT.601 grayscale for viewer",
      Note: "Raster MRI upload (PNG/JPG/JPEG) without DICOM metadata or physical scanner calibration.",
    },
  };
}

/**
 * Generates a synthetic DICOM Part 10 Brain MRI test phantom (Modality=MR)
 * without CT Hounsfield Unit calibration, for testing MRI DICOM ingestion and PHI scrubbing.
 */
export function buildSyntheticMriDicomBytes(options: {
  variant?: "normal" | "lesion";
  sliceIndex?: number;
  patientId?: string;
  sequenceLabel?: string;
}): Buffer {
  const {
    variant = "normal",
    sliceIndex = 0,
    patientId = "MRI_PHANTOM_001",
    sequenceLabel = "AXIAL_T2_FLAIR_MRI",
  } = options;
  const rows = 128;
  const cols = 128;

  const chunks: Buffer[] = [];
  const pushTag = (group: number, elem: number, vr: string, valBuf: Buffer) => {
    const hdr = Buffer.alloc(8);
    hdr.writeUInt16LE(group, 0);
    hdr.writeUInt16LE(elem, 2);
    hdr.write(vr, 4, 2, "ascii");
    if (["OB", "OW", "OF", "SQ", "UT", "UN"].includes(vr)) {
      const extHdr = Buffer.alloc(12);
      hdr.copy(extHdr, 0, 0, 6);
      extHdr.writeUInt16LE(0, 6);
      extHdr.writeUInt32LE(valBuf.length, 8);
      chunks.push(extHdr, valBuf);
    } else {
      const padded =
        valBuf.length % 2 === 1
          ? Buffer.concat([valBuf, Buffer.from([vr === "UI" ? 0x00 : 0x20])])
          : valBuf;
      hdr.writeUInt16LE(padded.length, 6);
      chunks.push(hdr, padded);
    }
  };
  const pushStr = (g: number, e: number, vr: string, s: string) =>
    pushTag(g, e, vr, Buffer.from(s, "ascii"));
  const pushU16 = (g: number, e: number, v: number) => {
    const b = Buffer.alloc(2);
    b.writeUInt16LE(v, 0);
    pushTag(g, e, "US", b);
  };

  const preamble = Buffer.alloc(128, 0);
  const dicm = Buffer.from("DICM", "ascii");
  const transferSyntax = Buffer.from("1.2.840.10008.1.2.1", "ascii");
  const tsPadded =
    transferSyntax.length % 2 === 1
      ? Buffer.concat([transferSyntax, Buffer.from([0x00])])
      : transferSyntax;
  const tsTag = Buffer.alloc(8 + tsPadded.length);
  tsTag.writeUInt16LE(0x0002, 0);
  tsTag.writeUInt16LE(0x0010, 2);
  tsTag.write("UI", 4, 2, "ascii");
  tsTag.writeUInt16LE(tsPadded.length, 6);
  tsPadded.copy(tsTag, 8);

  chunks.push(preamble, dicm, tsTag);

  // Ascending DICOM tags for MR modality (no CT RescaleSlope/Intercept)
  pushStr(0x0008, 0x0060, "CS", "MR");
  pushStr(0x0008, 0x103e, "LO", sequenceLabel);
  pushStr(0x0010, 0x0010, "PN", "MRI_TEST^PHANTOM");
  pushStr(0x0010, 0x0020, "LO", patientId);
  pushStr(0x0018, 0x0015, "CS", "BRAIN");
  pushStr(0x0018, 0x0020, "CS", "SE");
  pushStr(0x0018, 0x0024, "SH", "T2_FLAIR");
  pushStr(0x0018, 0x0050, "DS", "4.0");
  pushStr(0x0018, 0x0080, "DS", "9000");
  pushStr(0x0018, 0x0081, "DS", "110");
  pushStr(0x0018, 0x0087, "DS", "1.5");
  pushStr(0x0020, 0x0013, "IS", String(sliceIndex + 1));
  pushStr(0x0020, 0x1041, "DS", String(sliceIndex * 4.0));
  pushU16(0x0028, 0x0002, 1);
  pushStr(0x0028, 0x0004, "CS", "MONOCHROME2");
  pushU16(0x0028, 0x0010, rows);
  pushU16(0x0028, 0x0011, cols);
  pushStr(0x0028, 0x0030, "DS", "0.9375\\0.9375");
  pushU16(0x0028, 0x0100, 16);
  pushU16(0x0028, 0x0101, 12);
  pushU16(0x0028, 0x0102, 11);
  pushU16(0x0028, 0x0103, 0);

  // Build synthetic MRI arbitrary signal buffer [0..2200] (no cortical bone brightness, CSF dark on FLAIR, hyperintense scalp/lesion)
  const pixelBuf = Buffer.alloc(rows * cols * 2);
  const cx = cols / 2;
  const cy = rows / 2;
  const zScale = 1 - Math.abs(sliceIndex - 1) * 0.07;
  const rx = 44 * zScale;
  const ry = 52 * zScale;

  for (let y = 0; y < rows; y++) {
    for (let x = 0; x < cols; x++) {
      const dx = (x - cx) / rx;
      const dy = (y - cy) / ry;
      const rNorm = Math.sqrt(dx * dx + dy * dy);
      let signal = 12;

      if (rNorm <= 1.0 && rNorm > 0.93) {
        signal = 1150; // Scalp lipid signal
      } else if (rNorm <= 0.93 && rNorm > 0.87) {
        signal = 90; // Low-signal cortical bone / CSF rim
      } else if (rNorm <= 0.87) {
        // Gray/white matter MRI contrast
        const gyri = Math.sin(x * 0.35) * 85 + Math.cos(y * 0.35) * 85;
        signal = 680 + gyri;
        const vLeft = Math.hypot((x - (cx - 8)) / 6, (y - (cy - 4)) / 12);
        const vRight = Math.hypot((x - (cx + 8)) / 6, (y - (cy - 4)) / 12);
        if (vLeft < 1.0 || vRight < 1.0) {
          signal = 140; // Suppressed CSF on FLAIR
        }
        if (variant === "lesion") {
          const distLesion = Math.hypot(x - (cx + 16), y - (cy - 8));
          if (distLesion < 9) {
            signal = 1950 - distLesion * 65; // Hyperintense focal phantom lesion
          } else if (distLesion < 14) {
            signal = 1220;
          }
        }
      }

      const clamped = Math.max(0, Math.min(4095, Math.round(signal)));
      pixelBuf.writeUInt16LE(clamped, (y * cols + x) * 2);
    }
  }

  pushTag(0x7fe0, 0x0010, "OW", pixelBuf);
  return Buffer.concat(chunks);
}
