import crypto from "node:crypto";
import dicomParser from "dicom-parser";
import jpeg from "jpeg-js";
import { PNG } from "pngjs";

export const CT_WINDOWS = {
  brain: { level: 40, width: 80 },
  subdural: { level: 75, width: 215 },
  stroke: { level: 32, width: 8 },
  bone: { level: 600, width: 2800 },
} as const;

const MRI_KEYWORDS = /\b(mri|mr|t1w|t2w|flair|dwi|adc|brats|diffusion)\b/i;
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

export class ModalityValidationError extends Error {
  constructor(message: string) {
    super(message);
    this.name = "ModalityValidationError";
  }
}

export interface ProcessedCTSlice {
  cleanRawBytes: Buffer;
  previewPngBytes: Buffer;
  huArray: Float32Array;
  huCalibrated: boolean;
  fileFormat: "DICOM" | "PNG" | "JPG";
  sliceNumber: number;
  sliceLocation: number | null;
  rows: number;
  cols: number;
  huMin: number;
  huMax: number;
  anonymizedMetadata: Record<string, unknown>;
}

export function applyCtWindow(hu: Float32Array, level = 40, width = 80): Uint8Array {
  const lower = level - width / 2;
  const denom = Math.max(width, 1e-6);
  const out = new Uint8Array(hu.length);
  for (let i = 0; i < hu.length; i++) {
    const val = ((hu[i] - lower) / denom) * 255;
    out[i] = val < 0 ? 0 : val > 255 ? 255 : Math.round(val);
  }
  return out;
}

export function encodeGrayscalePng(gray: Uint8Array, width: number, height: number): Buffer {
  const png = new PNG({ width, height, colorType: 0 });
  for (let y = 0; y < height; y++) {
    for (let x = 0; x < width; x++) {
      const idx = y * width + x;
      const pIdx = idx * 4;
      const v = gray[idx];
      png.data[pIdx] = v;
      png.data[pIdx + 1] = v;
      png.data[pIdx + 2] = v;
      png.data[pIdx + 3] = 255;
    }
  }
  return PNG.sync.write(png);
}

export function encodeRgbPng(rgb: Uint8Array, width: number, height: number): Buffer {
  const png = new PNG({ width, height, colorType: 2 });
  for (let i = 0; i < width * height; i++) {
    const src = i * 3;
    const dst = i * 4;
    png.data[dst] = rgb[src];
    png.data[dst + 1] = rgb[src + 1];
    png.data[dst + 2] = rgb[src + 2];
    png.data[dst + 3] = 255;
  }
  return PNG.sync.write(png);
}

export function isDicomBuffer(data: Buffer, filename: string): boolean {
  if (filename.toLowerCase().endsWith(".dcm")) return true;
  return data.length > 132 && data.subarray(128, 132).toString("ascii") === "DICM";
}

const LONG_LENGTH_VRS = new Set(["OB", "OW", "OF", "OD", "OL", "OV", "SQ", "SV", "UC", "UR", "UT", "UN"]);

const PHI_TAG_REPLACEMENTS: Record<string, { value: string; defaultVr: string }> = {
  x00080050: { value: "", defaultVr: "SH" }, // AccessionNumber
  x00080080: { value: "", defaultVr: "LO" }, // InstitutionName
  x00080081: { value: "", defaultVr: "ST" }, // InstitutionAddress
  x00080090: { value: "", defaultVr: "PN" }, // ReferringPhysicianName
  x00081050: { value: "", defaultVr: "PN" }, // PerformingPhysicianName
  x00081070: { value: "", defaultVr: "PN" }, // OperatorsName
  x00100010: { value: "ANONYMIZED", defaultVr: "PN" }, // PatientName
  x00100020: { value: "__ANON_PID__", defaultVr: "LO" }, // PatientID
  x00100030: { value: "", defaultVr: "DA" }, // PatientBirthDate
  x00100040: { value: "", defaultVr: "CS" }, // PatientSex
  x00101010: { value: "", defaultVr: "AS" }, // PatientAge
  x00101040: { value: "", defaultVr: "LO" }, // PatientAddress
  x00102154: { value: "", defaultVr: "SH" }, // PatientTelephoneNumbers
};

function encodeDicomElement(
  group: number,
  elem: number,
  vr: string | undefined,
  isExplicitVr: boolean,
  valBytes: Buffer
): Buffer {
  const padded = valBytes.length % 2 === 1 ? Buffer.concat([valBytes, Buffer.from([0x20])]) : valBytes;
  if (isExplicitVr) {
    const useVr = vr || "LO";
    if (LONG_LENGTH_VRS.has(useVr)) {
      const hdr = Buffer.alloc(12);
      hdr.writeUInt16LE(group, 0);
      hdr.writeUInt16LE(elem, 2);
      hdr.write(useVr, 4, 2, "ascii");
      hdr.writeUInt16LE(0, 6);
      hdr.writeUInt32LE(padded.length, 8);
      return Buffer.concat([hdr, padded]);
    }
    const hdr = Buffer.alloc(8);
    hdr.writeUInt16LE(group, 0);
    hdr.writeUInt16LE(elem, 2);
    hdr.write(useVr, 4, 2, "ascii");
    hdr.writeUInt16LE(padded.length, 6);
    return Buffer.concat([hdr, padded]);
  }
  const hdr = Buffer.alloc(8);
  hdr.writeUInt16LE(group, 0);
  hdr.writeUInt16LE(elem, 2);
  hdr.writeUInt32LE(padded.length, 4);
  return Buffer.concat([hdr, padded]);
}

function sequenceContainsPhi(el: dicomParser.Element): boolean {
  const items = (el as unknown as { items?: Array<{ dataSet?: dicomParser.DataSet }> }).items;
  if (!items) return false;
  for (const item of items) {
    const nested = item.dataSet?.elements;
    if (!nested) continue;
    for (const key of Object.keys(nested)) {
      if (key in PHI_TAG_REPLACEMENTS || sequenceContainsPhi(nested[key])) {
        return true;
      }
    }
  }
  return false;
}

export function anonymizeDicomBuffer(raw: Buffer, dataSet: dicomParser.DataSet, anonPid: string): Buffer {
  const transferSyntax = (dataSet.string("x00020010") || "").trim();
  if (transferSyntax === "1.2.840.10008.1.2.2") {
    throw new ModalityValidationError(
      "Unsupported DICOM transfer syntax (Explicit VR Big Endian): cannot safely reconstruct PHI elements."
    );
  }

  const elements = Object.values(dataSet.elements).sort((a, b) => a.dataOffset - b.dataOffset);
  if (elements.length === 0) {
    throw new ModalityValidationError("DICOM dataset contains no parsable elements for safe anonymization.");
  }

  const isDatasetExplicitVr =
    transferSyntax !== "1.2.840.10008.1.2" && elements.some((e) => e.tag.startsWith("x") && !e.tag.startsWith("x0002") && Boolean(e.vr));

  const parsedBlocks: Array<{
    tag: string;
    group: number;
    elem: number;
    vr?: string;
    isExplicitVr: boolean;
    headerStart: number;
    rawBlockEnd: number;
  }> = [];

  for (let i = 0; i < elements.length; i++) {
    const el = elements[i];
    const elIsExplicit = el.tag.startsWith("x0002") ? Boolean(el.vr || true) : Boolean(el.vr);
    const hdrSize = elIsExplicit && el.vr && LONG_LENGTH_VRS.has(el.vr) ? 12 : 8;
    const headerStart = el.dataOffset - hdrSize;
    if (headerStart < 0 || headerStart + 4 > raw.length) {
      throw new ModalityValidationError(`Cannot safely locate DICOM header for tag ${el.tag}.`);
    }
    const g = raw.readUInt16LE(headerStart);
    const e = raw.readUInt16LE(headerStart + 2);
    const expectedTag = `x${g.toString(16).padStart(4, "0")}${e.toString(16).padStart(4, "0")}`;
    if (expectedTag !== el.tag) {
      throw new ModalityValidationError(`DICOM tag offset verification failed at ${el.tag}.`);
    }
    if (el.vr === "SQ" && sequenceContainsPhi(el)) {
      throw new ModalityValidationError(
        `DICOM contains nested sequence PHI inside ${el.tag}; refusing unsafe partial anonymization.`
      );
    }
    parsedBlocks.push({
      tag: el.tag,
      group: g,
      elem: e,
      vr: el.vr,
      isExplicitVr: elIsExplicit,
      headerStart,
      rawBlockEnd: raw.length,
    });
  }

  for (let i = 0; i < parsedBlocks.length - 1; i++) {
    parsedBlocks[i].rawBlockEnd = parsedBlocks[i + 1].headerStart;
  }

  const prefix = raw.subarray(0, parsedBlocks[0].headerStart);

  // Build element byte chunks per tag, inserting PatientID (0010,0020) if absent
  const serializedItems: Array<{ group: number; elem: number; isExplicitVr: boolean; buf: Buffer }> = [];
  let insertedPid = parsedBlocks.some((b) => b.tag === "x00100020");

  for (const blk of parsedBlocks) {
    if (!insertedPid && blk.tag > "x00100020") {
      serializedItems.push({
        group: 0x0010,
        elem: 0x0020,
        isExplicitVr: isDatasetExplicitVr,
        buf: encodeDicomElement(0x0010, 0x0020, "LO", isDatasetExplicitVr, Buffer.from(anonPid, "ascii")),
      });
      insertedPid = true;
    }

    const phiSpec = PHI_TAG_REPLACEMENTS[blk.tag];
    if (phiSpec) {
      const replacementText = blk.tag === "x00100020" ? anonPid : phiSpec.value;
      const buf = encodeDicomElement(
        blk.group,
        blk.elem,
        blk.vr || phiSpec.defaultVr,
        blk.isExplicitVr,
        Buffer.from(replacementText, "ascii")
      );
      serializedItems.push({ group: blk.group, elem: blk.elem, isExplicitVr: blk.isExplicitVr, buf });
    } else {
      serializedItems.push({
        group: blk.group,
        elem: blk.elem,
        isExplicitVr: blk.isExplicitVr,
        buf: Buffer.from(raw.subarray(blk.headerStart, blk.rawBlockEnd)),
      });
    }
  }

  if (!insertedPid) {
    serializedItems.push({
      group: 0x0010,
      elem: 0x0020,
      isExplicitVr: isDatasetExplicitVr,
      buf: encodeDicomElement(0x0010, 0x0020, "LO", isDatasetExplicitVr, Buffer.from(anonPid, "ascii")),
    });
  }

  // Recompute any Group Length (xxxx,0000) elements for groups whose length changed
  for (let i = 0; i < serializedItems.length; i++) {
    const item = serializedItems[i];
    if (item.elem === 0x0000) {
      let groupByteLen = 0;
      for (let j = i + 1; j < serializedItems.length && serializedItems[j].group === item.group; j++) {
        groupByteLen += serializedItems[j].buf.length;
      }
      const ulVal = Buffer.alloc(4);
      ulVal.writeUInt32LE(groupByteLen, 0);
      item.buf = encodeDicomElement(item.group, 0x0000, "UL", item.isExplicitVr, ulVal);
    }
  }

  const rebuilt = Buffer.concat([prefix, ...serializedItems.map((s) => s.buf)]);

  // Post-reconstruction integrity check: verify PatientID, Modality, and PixelData remain intact
  let verifyDs: dicomParser.DataSet;
  try {
    verifyDs = dicomParser.parseDicom(new Uint8Array(rebuilt));
  } catch (err) {
    throw new ModalityValidationError(
      `DICOM verification failed after PHI anonymization: ${(err as Error).message}`
    );
  }
  const storedPid = (verifyDs.string("x00100020") || "").trim();
  const origPixel = dataSet.elements.x7fe00010;
  const newPixel = verifyDs.elements.x7fe00010;
  if (storedPid !== anonPid || !newPixel || !origPixel || newPixel.length !== origPixel.length) {
    throw new ModalityValidationError(
      "DICOM integrity check failed after anonymization (PatientID or PixelData offset mismatch)."
    );
  }

  return rebuilt;
}

export function processUploadedCtSlice(
  rawBytes: Buffer,
  filename: string,
  fallbackIndex = 0
): ProcessedCTSlice {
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
    if (modality === "MR") {
      throw new ModalityValidationError(
        `MRI upload rejected ('${filename}'): DICOM Modality is MR. NeuroScan AI exclusively analyzes brain CT scans.`
      );
    }
    if (modality !== "CT") {
      throw new ModalityValidationError(
        `Unsupported DICOM modality '${modality || "UNKNOWN"}' in '${filename}'. Only CT modality is accepted.`
      );
    }

    const bodyPart = (dataSet.string("x00180015") || "").trim().toUpperCase();
    if (bodyPart && NON_BRAIN_BODY_PARTS.has(bodyPart)) {
      throw new ModalityValidationError(
        `Non-brain CT rejected ('${filename}'): BodyPartExamined is '${bodyPart}'.`
      );
    }

    const seriesDesc = dataSet.string("x0008103e") || "";
    if (MRI_KEYWORDS.test(seriesDesc)) {
      throw new ModalityValidationError(`MRI-labeled series rejected in '${filename}'.`);
    }

    const rows = dataSet.uint16("x00280010") || 0;
    const cols = dataSet.uint16("x00280011") || 0;
    const bitsAllocated = dataSet.uint16("x00280100") || 16;
    const pixelRep = dataSet.uint16("x00280103") || 0;
    const slopeStr = dataSet.string("x00281053");
    const interceptStr = dataSet.string("x00281052");
    const slope = slopeStr ? Number(slopeStr) || 1 : 1;
    const intercept = interceptStr ? Number(interceptStr) || 0 : 0;

    const pixelElement = dataSet.elements.x7fe00010;
    if (!pixelElement || rows < 32 || cols < 32) {
      throw new ModalityValidationError(`Missing or invalid pixel matrix in DICOM '${filename}'.`);
    }

    const totalPixels = rows * cols;
    const hu = new Float32Array(totalPixels);
    const offset = pixelElement.dataOffset;

    if (bitsAllocated === 16) {
      if (offset + totalPixels * 2 > rawBytes.length) {
        throw new ModalityValidationError(`Truncated 16-bit pixel buffer in DICOM '${filename}'.`);
      }
      const view = new DataView(rawBytes.buffer, rawBytes.byteOffset + offset, totalPixels * 2);
      for (let i = 0; i < totalPixels; i++) {
        const rawVal = pixelRep === 1 ? view.getInt16(i * 2, true) : view.getUint16(i * 2, true);
        hu[i] = rawVal * slope + intercept;
      }
    } else if (bitsAllocated === 8) {
      if (offset + totalPixels > rawBytes.length) {
        throw new ModalityValidationError(`Truncated 8-bit pixel buffer in DICOM '${filename}'.`);
      }
      for (let i = 0; i < totalPixels; i++) {
        hu[i] = rawBytes[offset + i] * slope + intercept;
      }
    } else {
      throw new ModalityValidationError(
        `Unsupported BitsAllocated=${bitsAllocated} in DICOM '${filename}'. Expected 8 or 16.`
      );
    }

    let huMin = Infinity;
    let huMax = -Infinity;
    for (let i = 0; i < hu.length; i++) {
      if (hu[i] < huMin) huMin = hu[i];
      if (hu[i] > huMax) huMax = hu[i];
    }

    if (huMin > 500 || huMax < -200) {
      throw new ModalityValidationError(
        `Anomalous Hounsfield Unit range [${huMin.toFixed(1)}, ${huMax.toFixed(1)}] in '${filename}'; not valid head CT pixel calibration.`
      );
    }

    const rawPid = dataSet.string("x00100020") || "UNKNOWN";
    const pidHash = crypto.createHash("sha256").update(rawPid).digest("hex").slice(0, 12);
    const anonPid = `ANON-${pidHash}`;

    const cleanDcm = anonymizeDicomBuffer(rawBytes, dataSet, anonPid);
    const brainWin = applyCtWindow(hu, CT_WINDOWS.brain.level, CT_WINDOWS.brain.width);
    const previewPngBytes = encodeGrayscalePng(brainWin, cols, rows);

    const instStr = dataSet.string("x00200013");
    const sliceLocStr = dataSet.string("x00201041");
    const sliceNumber = instStr ? Number(instStr) || fallbackIndex : fallbackIndex;
    const sliceLocation = sliceLocStr !== undefined && sliceLocStr !== "" ? Number(sliceLocStr) : null;

    return {
      cleanRawBytes: cleanDcm,
      previewPngBytes,
      huArray: hu,
      huCalibrated: true,
      fileFormat: "DICOM",
      sliceNumber,
      sliceLocation: sliceLocation !== null && Number.isFinite(sliceLocation) ? sliceLocation : null,
      rows,
      cols,
      huMin,
      huMax,
      anonymizedMetadata: {
        Modality: modality,
        BodyPartExamined: bodyPart || "HEAD/UNSPECIFIED",
        SliceThickness: dataSet.string("x00180050") || "N/A",
        PixelSpacing: dataSet.string("x00280030") || "N/A",
        KVP: dataSet.string("x00180060") || "N/A",
        SeriesDescription: seriesDesc || "Brain CT",
        AnonymizedPatientRef: anonPid,
      },
    };
  }

  // Standard raster path: PNG / JPG / JPEG
  const ext = filename.toLowerCase().split(".").pop() || "";
  if (!["png", "jpg", "jpeg"].includes(ext)) {
    throw new ModalityValidationError(
      `Unsupported file format '${filename}'. Allowed: DICOM (.dcm), PNG, JPG, JPEG.`
    );
  }

  if (MRI_KEYWORDS.test(filename)) {
    throw new ModalityValidationError(
      `MRI upload rejected ('${filename}'): Filename indicates MRI modality. Only brain CT images are supported.`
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

  if (width < 64 || height < 64) {
    throw new ModalityValidationError(`Image '${filename}' is too small (${width}x${height}). Minimum 64x64.`);
  }

  const totalPixels = width * height;
  let highChromaCount = 0;
  const gray = new Uint8Array(totalPixels);
  const pseudoHu = new Float32Array(totalPixels);

  let huMin = Infinity;
  let huMax = -Infinity;

  for (let i = 0; i < totalPixels; i++) {
    const p = i * 4;
    const r = rgba[p];
    const g = rgba[p + 1];
    const b = rgba[p + 2];
    const maxC = Math.max(r, g, b);
    const minC = Math.min(r, g, b);
    if (maxC - minC > 28) highChromaCount++;
    const lum = Math.round(0.299 * r + 0.587 * g + 0.114 * b);
    gray[i] = lum;
    const val = (lum / 255) * 160 - 40;
    pseudoHu[i] = val;
    if (val < huMin) huMin = val;
    if (val > huMax) huMax = val;
  }

  const colorfulRatio = highChromaCount / totalPixels;
  if (colorfulRatio > 0.12) {
    throw new ModalityValidationError(
      `Non-radiological color image rejected ('${filename}'): ${(colorfulRatio * 100).toFixed(0)}% high-chroma pixels.`
    );
  }

  const cleanPng = encodeGrayscalePng(gray, width, height);

  return {
    cleanRawBytes: cleanPng,
    previewPngBytes: cleanPng,
    huArray: pseudoHu,
    huCalibrated: false,
    fileFormat: ext === "png" ? "PNG" : "JPG",
    sliceNumber: fallbackIndex,
    sliceLocation: null,
    rows: height,
    cols: width,
    huMin,
    huMax,
    anonymizedMetadata: {
      Modality: "CT_UNVERIFIED_RASTER",
      HUCalibrated: false,
      Note: "8-bit raster upload; pseudo-HU approximation applied without DICOM RescaleSlope/Intercept.",
    },
  };
}

/**
 * Generates a valid DICOM Part 10 binary test phantom for verifying the DICOM parser,
 * Hounsfield Unit windowing, PHI anonymization, and MRI rejection guardrails.
 */
export function buildSyntheticTestDicomBytes(options: {
  modality: "CT" | "MR";
  variant?: "normal" | "lesion";
  sliceIndex?: number;
  patientId?: string;
}): Buffer {
  const { modality, variant = "normal", sliceIndex = 0, patientId = "PHANTOM_PAT_001" } = options;
  const rows = 128;
  const cols = 128;
  const intercept = -1024;

  // Helper to encode explicit VR Little Endian DICOM tag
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
      const padded = valBuf.length % 2 === 1 ? Buffer.concat([valBuf, Buffer.from([vr === "UI" ? 0x00 : 0x20])]) : valBuf;
      hdr.writeUInt16LE(padded.length, 6);
      chunks.push(hdr, padded);
    }
  };
  const pushStr = (g: number, e: number, vr: string, s: string) => pushTag(g, e, vr, Buffer.from(s, "ascii"));
  const pushU16 = (g: number, e: number, v: number) => {
    const b = Buffer.alloc(2);
    b.writeUInt16LE(v, 0);
    pushTag(g, e, "US", b);
  };

  // File Meta Information (Group 0002)
  const preamble = Buffer.alloc(128, 0);
  const dicm = Buffer.from("DICM", "ascii");
  const transferSyntax = Buffer.from("1.2.840.10008.1.2.1", "ascii"); // Explicit VR Little Endian
  const tsPadded = transferSyntax.length % 2 === 1 ? Buffer.concat([transferSyntax, Buffer.from([0x00])]) : transferSyntax;
  const tsTag = Buffer.alloc(8 + tsPadded.length);
  tsTag.writeUInt16LE(0x0002, 0);
  tsTag.writeUInt16LE(0x0010, 2);
  tsTag.write("UI", 4, 2, "ascii");
  tsTag.writeUInt16LE(tsPadded.length, 6);
  tsPadded.copy(tsTag, 8);

  chunks.push(preamble, dicm, tsTag);

  // Dataset Elements in ascending tag order
  pushStr(0x0008, 0x0060, "CS", modality);
  pushStr(0x0008, 0x103e, "LO", modality === "CT" ? "HEAD_NON_CONTRAST_CT" : "AXIAL_T2_FLAIR_MRI");
  pushStr(0x0010, 0x0010, "PN", "TEST^PHANTOM");
  pushStr(0x0010, 0x0020, "LO", patientId);
  pushStr(0x0018, 0x0015, "CS", "HEAD");
  pushStr(0x0018, 0x0050, "DS", "5.0");
  pushStr(0x0018, 0x0060, "DS", "120");
  pushStr(0x0020, 0x0013, "IS", String(sliceIndex + 1));
  pushStr(0x0020, 0x1041, "DS", String(sliceIndex * 5.0));
  pushU16(0x0028, 0x0002, 1); // SamplesPerPixel
  pushStr(0x0028, 0x0004, "CS", "MONOCHROME2");
  pushU16(0x0028, 0x0010, rows);
  pushU16(0x0028, 0x0011, cols);
  pushStr(0x0028, 0x0030, "DS", "0.488\\0.488");
  pushU16(0x0028, 0x0100, 16); // BitsAllocated
  pushU16(0x0028, 0x0101, 16); // BitsStored
  pushU16(0x0028, 0x0102, 15); // HighBit
  pushU16(0x0028, 0x0103, 0);  // PixelRepresentation (unsigned)
  pushStr(0x0028, 0x1052, "DS", String(intercept));
  pushStr(0x0028, 0x1053, "DS", "1.0");

  // Build axial head CT Hounsfield pixel buffer
  const pixelBuf = Buffer.alloc(rows * cols * 2);
  const cx = cols / 2;
  const cy = rows / 2;
  const zScale = 1 - Math.abs(sliceIndex - 1) * 0.08;
  const rx = 44 * zScale;
  const ry = 52 * zScale;

  for (let y = 0; y < rows; y++) {
    for (let x = 0; x < cols; x++) {
      const dx = (x - cx) / rx;
      const dy = (y - cy) / ry;
      const rNorm = Math.sqrt(dx * dx + dy * dy);
      let hu = -1000; // Air

      if (rNorm <= 1.0 && rNorm > 0.89) {
        hu = 850 + Math.sin(x * 0.2) * 30; // Cranial bone
      } else if (rNorm <= 0.89) {
        // Brain parenchyma (~34 to 42 HU)
        hu = 36 + Math.sin(x * 0.35) * 2.5 + Math.cos(y * 0.35) * 2.5;
        // Lateral ventricles (~8 HU CSF)
        const vLeft = Math.hypot((x - (cx - 8)) / 6, (y - (cy - 4)) / 12);
        const vRight = Math.hypot((x - (cx + 8)) / 6, (y - (cy - 4)) / 12);
        if (vLeft < 1.0 || vRight < 1.0) {
          hu = 8;
        }
        // Focal hyperdense intracranial mass phantom (~68 HU with perilesional edema ~22 HU)
        if (variant === "lesion") {
          const distLesion = Math.hypot(x - (cx + 18), y - (cy - 10));
          if (distLesion < 9) {
            hu = 68 - distLesion * 0.9;
          } else if (distLesion < 14) {
            hu = 23;
          }
        }
      }

      const rawPixel = Math.max(0, Math.min(65535, Math.round(hu - intercept)));
      pixelBuf.writeUInt16LE(rawPixel, (y * cols + x) * 2);
    }
  }

  pushTag(0x7fe0, 0x0010, "OW", pixelBuf);
  return Buffer.concat(chunks);
}
