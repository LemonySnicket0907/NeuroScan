import crypto from "node:crypto";
import { execFileSync } from "node:child_process";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import AdmZip from "adm-zip";
import express from "express";
import multer from "multer";
import { createServer as createViteServer } from "vite";
import {
  BUNDLED_MRI_ONNX_REL_PATH,
  DEFAULT_MRI_PREPROCESSING,
  extractSingleOnnxFromZipBuffer,
  inspectAndValidateOnnxModel,
  isOnnxModelZipBuffer,
  MODEL_ADAPTER_SPEC,
  resolveModelWeightsPath,
  runMriStudyInference,
  VERIFIED_BUNDLED_ONNX_SHA256,
  VERIFIED_BUNDLED_VERSION_TAG,
} from "./server/aiPipeline.ts";
import { settings } from "./server/config.ts";
import {
  buildTestValidationDatasetZip,
  DatasetValidationError,
  inspectAndValidateDatasetZip,
} from "./server/datasetValidator.ts";
import {
  loadDb,
  newUuid,
  saveDb,
  type ModelMetrics,
  type ModelVersionRecord,
  type ScanSliceRecord,
  type ScanStudyRecord,
} from "./server/db.ts";
import { buildSyntheticTestDicomBytes } from "./server/dicomCt.ts";
import {
  buildSyntheticMriDicomBytes,
  ModalityValidationError,
  processUploadedMriSlice,
} from "./server/dicomMri.ts";
import { generateScanPdfReport } from "./server/pdfReport.ts";
import {
  type AuthenticatedRequest,
  createAccessToken,
  decryptBuffer,
  encryptBuffer,
  hashPassword,
  requireAdmin,
  requireAuth,
  seedDefaultAccounts,
  verifyPassword,
  writeAuditLog,
} from "./server/security.ts";

const uploadMemory = multer({
  storage: multer.memoryStorage(),
  limits: { fileSize: 150 * 1024 * 1024, files: 150 },
});

const SUPPORTED_SCAN_EXTS = new Set([".dcm", ".png", ".jpg", ".jpeg"]);

function expandUploadedFilesWithZip(
  files: Express.Multer.File[]
): Array<{ buffer: Buffer; originalname: string }> {
  const expanded: Array<{ buffer: Buffer; originalname: string }> = [];
  for (const f of files) {
    const name = f.originalname || "upload";
    if (name.toLowerCase().endsWith(".zip")) {
      const zip = new AdmZip(f.buffer);
      const entries = zip.getEntries();
      if (entries.length > 300) {
        throw new ModalityValidationError(
          `ZIP archive '${name}' contains too many entries (${entries.length}; max 300 per study upload).`
        );
      }
      for (const entry of entries) {
        if (entry.isDirectory) continue;
        const base = path.basename(entry.entryName);
        if (
          base.startsWith("._") ||
          entry.entryName.includes("__MACOSX") ||
          entry.entryName.includes("..")
        ) {
          continue;
        }
        const ext = path.extname(base).toLowerCase();
        if (!SUPPORTED_SCAN_EXTS.has(ext)) continue;
        expanded.push({ buffer: entry.getData(), originalname: entry.entryName });
      }
    } else {
      expanded.push({ buffer: f.buffer, originalname: name });
    }
  }
  return expanded;
}

function serializeStudy(study: ScanStudyRecord, slices: ScanSliceRecord[]) {
  const db = loadDb();
  const modelObj = study.model_version_id
    ? db.model_versions.find((m) => m.id === study.model_version_id) || null
    : null;
  const isLegacyCt = Boolean(study.legacy_ct || study.modality === "CT" || study.modality === "CT_LEGACY");

  return {
    id: study.id,
    study_label: study.study_label,
    modality: study.modality,
    source_format: study.source_format,
    num_slices: study.num_slices,
    processing_status: study.processing_status,
    legacy_ct: isLegacyCt,
    hu_calibrated: isLegacyCt ? Boolean(study.hu_calibrated) : false,
    dicom_metadata_present:
      study.dicom_metadata_present ?? (study.source_format === "DICOM"),
    mri_sequence: study.mri_sequence ?? null,
    anonymized_metadata: study.anonymized_metadata,
    created_at: study.created_at,
    expires_at: study.expires_at,
    model_configured: study.model_configured,
    model_version: modelObj?.version_tag || null,
    model_metrics: modelObj?.metrics || null,
    predicted_category: study.predicted_category,
    binary_classification: study.binary_classification ?? null,
    class_probabilities: study.class_probabilities ?? null,
    confidence: study.confidence,
    uncertainty: study.uncertainty,
    suspicious_slice_index: study.suspicious_slice_index,
    abnormality_location: study.abnormality_location,
    bounding_boxes: study.bounding_boxes,
    has_heatmap: Boolean(study.heatmap_rel_path),
    has_segmentation: Boolean(study.segmentation_rel_path),
    analysis_summary: study.analysis_summary,
    analyzed_at: study.analyzed_at,
    slices: slices.map((s) => ({
      id: s.id,
      slice_index: s.slice_index,
      file_format: s.file_format,
      rows: s.rows,
      cols: s.cols,
      intensity_min: s.intensity_min ?? s.hu_min ?? 0,
      intensity_max: s.intensity_max ?? s.hu_max ?? 255,
      pixel_scale_note: s.pixel_scale_note,
      hu_min: s.hu_min,
      hu_max: s.hu_max,
      slice_score: s.slice_score,
    })),
  };
}

function inspectTrainingEnvironmentReadiness() {
  const cpuCount = os.cpus().length;
  const totalMemMb = Math.round(os.totalmem() / (1024 * 1024));
  const freeMemMb = Math.round(os.freemem() / (1024 * 1024));
  let pythonVersion: string | null = null;
  let installedPackages: Record<string, boolean> = {};
  let pipAvailable = false;

  try {
    pythonVersion = execFileSync("python3", ["--version"], { encoding: "utf-8", timeout: 2000 }).trim();
    const pkgScript =
      "import importlib.util, json; pkgs=['numpy','pydicom','PIL','sklearn','torch','torchvision','onnx','onnxruntime']; print(json.dumps({p: importlib.util.find_spec(p) is not None for p in pkgs}))";
    const out = execFileSync("python3", ["-c", pkgScript], { encoding: "utf-8", timeout: 3000 }).trim();
    installedPackages = JSON.parse(out) as Record<string, boolean>;
  } catch {
    pythonVersion = null;
  }

  try {
    execFileSync("which", ["pip3"], { encoding: "utf-8", timeout: 1500 });
    pipAvailable = true;
  } catch {
    pipAvailable = false;
  }

  return {
    cpu_count: cpuCount,
    total_memory_mb: totalMemMb,
    free_memory_mb: freeMemMb,
    gpu_available: false,
    python_version: pythonVersion,
    pip_available: pipAvailable,
    python_packages: installedPackages,
  };
}

async function ensureVerifiedBundledMriModelActive(): Promise<void> {
  const bundledPath = resolveModelWeightsPath(BUNDLED_MRI_ONNX_REL_PATH);
  if (!bundledPath) {
    console.warn(`Bundled ONNX weights not found at '${BUNDLED_MRI_ONNX_REL_PATH}'. Remaining in DEMONSTRATION_MODE.`);
    return;
  }

  const fileBytes = fs.readFileSync(bundledPath);
  const actualSha256 = crypto.createHash("sha256").update(fileBytes).digest("hex");
  if (actualSha256 !== VERIFIED_BUNDLED_ONNX_SHA256) {
    console.error(
      `Bundled ONNX SHA-256 mismatch (expected ${VERIFIED_BUNDLED_ONNX_SHA256}, got ${actualSha256}). Refusing activation.`
    );
    return;
  }

  let inspection: Awaited<ReturnType<typeof inspectAndValidateOnnxModel>>;
  try {
    inspection = await inspectAndValidateOnnxModel(bundledPath, 224);
  } catch (err) {
    console.error("Bundled ONNX validation/CPU smoke test failed:", (err as Error).message);
    return;
  }

  if (!inspection.smokeTest.passed) {
    console.error("Bundled ONNX CPU smoke test did not pass. Refusing activation.");
    return;
  }

  const db = loadDb();
  const existing = db.model_versions.find(
    (m) =>
      m.version_tag === VERIFIED_BUNDLED_VERSION_TAG &&
      m.modality_domain === "MRI" &&
      !m.legacy_ct_record &&
      m.backend_type === "mri_cnn_onnx"
  );

  const otherActiveValidMri = db.model_versions.some(
    (m) =>
      m.id !== existing?.id &&
      m.is_active &&
      m.validation_passed &&
      m.modality_domain === "MRI" &&
      !m.legacy_ct_record &&
      (m.backend_type === "mri_cnn_http_adapter" || Boolean(resolveModelWeightsPath(m.weights_path)))
  );

  const explicitlyDeactivated = Boolean(
    existing &&
      db.audit_logs.some(
        (l) => l.action === "ADMIN_MODEL_DEACTIVATED" && l.created_at >= existing.created_at
      )
  );

  const preprocessingPayload = {
    ...DEFAULT_MRI_PREPROCESSING,
    weights_sha256: actualSha256,
    onnx_input_name: inspection.inputName,
    onnx_output_name: inspection.outputName,
    onnx_input_shape: inspection.inputShape,
    onnx_output_shape: inspection.outputShape,
    cpu_smoke_test: inspection.smokeTest,
  };

  if (existing) {
    let changed = false;
    if (existing.weights_path !== BUNDLED_MRI_ONNX_REL_PATH) {
      existing.weights_path = BUNDLED_MRI_ONNX_REL_PATH;
      changed = true;
    }
    if (!existing.validation_passed) {
      existing.validation_passed = true;
      changed = true;
    }
    existing.preprocessing = preprocessingPayload;
    if (!otherActiveValidMri && !explicitlyDeactivated && !existing.is_active) {
      for (const m of db.model_versions) m.is_active = false;
      existing.is_active = true;
      changed = true;
    }
    if (changed) {
      saveDb(db);
    }
    console.log(
      `Verified bundled MRI ONNX model '${existing.version_tag}' (SHA-256 ${actualSha256.slice(0, 12)}..., smoke_test=PASS in ${inspection.smokeTest.durationMs}ms, active=${existing.is_active}).`
    );
    return;
  }

  const activateNow = !otherActiveValidMri;
  if (activateNow) {
    for (const m of db.model_versions) m.is_active = false;
  }

  const record: ModelVersionRecord = {
    id: newUuid(),
    version_tag: VERIFIED_BUNDLED_VERSION_TAG,
    architecture: "BrainMRICNN (PyTorch -> ONNX)",
    modality_domain: "MRI",
    legacy_ct_record: false,
    backend_type: "mri_cnn_onnx",
    is_educational_baseline: false,
    dataset_id: null,
    weights_path: BUNDLED_MRI_ONNX_REL_PATH,
    class_names: ["NO_TUMOUR", "TUMOUR"],
    input_size: 224,
    preprocessing: preprocessingPayload,
    metrics: {
      sensitivity: 0,
      specificity: 0,
      precision: 0,
      recall: 0,
      f1_score: 0,
      confusion_matrix: null,
    },
    validation_passed: true,
    is_active: activateNow,
    split_strategy: "EXPLORATORY_TEST_SELECTED_NO_PATIENT_IDS",
    split_warning:
      "Exploratory evaluation only: checkpoint was selected using the testing set and patient-level independence has not been established. Not clinically validated.",
    created_at: new Date().toISOString(),
  };

  db.model_versions.unshift(record);
  saveDb(db);
  writeAuditLog(
    "SYSTEM_BUNDLED_ONNX_VALIDATED",
    null,
    "model_version",
    record.id,
    `${record.version_tag} (${fileBytes.length} bytes, sha256=${actualSha256.slice(0, 12)}..., smoke_test=PASS, active=${activateNow})`
  );
  console.log(
    `Registered & validated bundled MRI ONNX model '${record.version_tag}' (active=${activateNow}, smoke_test=${inspection.smokeTest.durationMs}ms).`
  );
}

async function startServer() {
  seedDefaultAccounts();
  loadDb();
  await ensureVerifiedBundledMriModelActive();
  const app = express();
  app.use(express.json({ limit: "25mb" }));

  // ---------- HEALTH ----------
  app.get("/api/health", (_req, res) => {
    res.json({ status: "ok", service: settings.appName, modality_domain: "MRI" });
  });

  // ---------- AUTH ----------
  app.post("/api/auth/register", (req, res) => {
    const { email, full_name, password } = req.body || {};
    if (!email || !full_name || !password || String(password).length < 6) {
      res.status(400).json({ detail: "Valid email, full_name, and password (>=6 chars) required" });
      return;
    }
    const db = loadDb();
    const normEmail = String(email).trim().toLowerCase();
    if (db.users.some((u) => u.email.toLowerCase() === normEmail)) {
      res.status(400).json({ detail: "Email already registered" });
      return;
    }
    const user = {
      id: newUuid(),
      email: normEmail,
      full_name: String(full_name).trim(),
      password_hash: hashPassword(String(password)),
      role: "user" as const,
      is_active: true,
      created_at: new Date().toISOString(),
    };
    db.users.push(user);
    saveDb(db);
    writeAuditLog("USER_REGISTER", user.id, "user", user.id, normEmail, req);
    res.json({
      access_token: createAccessToken(user),
      user: { id: user.id, email: user.email, full_name: user.full_name, role: user.role },
    });
  });

  app.post("/api/auth/login", (req, res) => {
    const { email, password } = req.body || {};
    const db = loadDb();
    const normEmail = String(email || "").trim().toLowerCase();
    const user = db.users.find((u) => u.email.toLowerCase() === normEmail && u.is_active);
    if (!user || !verifyPassword(String(password || ""), user.password_hash)) {
      res.status(401).json({ detail: "Invalid email or password" });
      return;
    }
    writeAuditLog("USER_LOGIN", user.id, "user", user.id, normEmail, req);
    res.json({
      access_token: createAccessToken(user),
      user: { id: user.id, email: user.email, full_name: user.full_name, role: user.role },
    });
  });

  app.get("/api/auth/demo-status", (_req, res) => {
    res.json({
      local_demo_access_enabled: settings.enableLocalDemoAccess,
    });
  });

  app.post("/api/auth/demo-login", (req, res) => {
    if (!settings.enableLocalDemoAccess) {
      res.status(403).json({ detail: "Local classroom demo access is disabled in this environment" });
      return;
    }
    const requestedRole = req.body?.role === "admin" ? "admin" : "user";
    const targetEmail =
      requestedRole === "admin" ? settings.defaultAdminEmail : settings.defaultUserEmail;
    const db = loadDb();
    const user = db.users.find(
      (u) => u.email.toLowerCase() === targetEmail.toLowerCase() && u.is_active
    );
    if (!user) {
      res.status(404).json({ detail: "Seeded local demo account unavailable" });
      return;
    }
    writeAuditLog(
      "LOCAL_DEMO_LOGIN",
      user.id,
      "user",
      user.id,
      `Local classroom demo sign-in (${user.role})`,
      req
    );
    res.json({
      access_token: createAccessToken(user),
      user: { id: user.id, email: user.email, full_name: user.full_name, role: user.role },
    });
  });

  app.get("/api/auth/me", requireAuth, (req: AuthenticatedRequest, res) => {
    const u = req.user!;
    res.json({ id: u.id, email: u.email, full_name: u.full_name, role: u.role });
  });

  // ---------- TEST PHANTOMS (verifying MRI DICOM ingestion & CT rejection guardrail) ----------
  app.get("/api/test-phantoms/dicom", requireAuth, (req, res) => {
    const modality = req.query.modality === "CT" ? "CT" : "MR";
    const variant = req.query.variant === "lesion" ? "lesion" : "normal";
    const sliceIdx = Number(req.query.slice || 0);
    const bytes =
      modality === "CT"
        ? buildSyntheticTestDicomBytes({ modality: "CT", variant, sliceIndex: sliceIdx })
        : buildSyntheticMriDicomBytes({ variant, sliceIndex: sliceIdx });
    const filename =
      modality === "CT"
        ? `test_brain_ct_reject_guardrail_${variant}.dcm`
        : `test_brain_mri_${variant}_slice${sliceIdx + 1}.dcm`;
    res.setHeader("Content-Type", "application/dicom");
    res.setHeader("Content-Disposition", `attachment; filename="${filename}"`);
    res.send(bytes);
  });

  // ---------- SCANS (Brain MRI upload: DICOM, PNG, JPG, JPEG, ZIP) ----------
  app.post(
    "/api/scans/upload",
    requireAuth,
    uploadMemory.array("files", 150),
    (req: AuthenticatedRequest, res) => {
      const uploadedFiles = (req.files as Express.Multer.File[]) || [];
      if (uploadedFiles.length === 0) {
        res.status(400).json({ detail: "No Brain MRI files provided" });
        return;
      }

      const anyZip = uploadedFiles.some((f) => (f.originalname || "").toLowerCase().endsWith(".zip"));
      let filesToProcess: Array<{ buffer: Buffer; originalname: string }>;
      try {
        filesToProcess = expandUploadedFilesWithZip(uploadedFiles);
      } catch (err) {
        const msg = (err as Error).message;
        writeAuditLog("SCAN_UPLOAD_REJECTED", req.user!.id, "scan", null, msg, req);
        res.status(422).json({ detail: msg });
        return;
      }

      if (filesToProcess.length === 0) {
        res.status(400).json({
          detail: "No supported MRI files (.dcm, .png, .jpg, .jpeg) found in upload or ZIP archive.",
        });
        return;
      }

      const studyLabel = String(req.body?.study_label || "Brain MRI Study").trim();
      const consentConfirmed = String(req.body?.consent_confirmed || "true") === "true";

      const processedSlices: Array<{ filename: string; proc: ReturnType<typeof processUploadedMriSlice> }> = [];
      for (let idx = 0; idx < filesToProcess.length; idx++) {
        const f = filesToProcess[idx];
        try {
          const proc = processUploadedMriSlice(f.buffer, f.originalname || `slice_${idx}.dcm`, idx);
          processedSlices.push({ filename: f.originalname || `slice_${idx}`, proc });
        } catch (err) {
          const msg = err instanceof ModalityValidationError ? err.message : (err as Error).message;
          writeAuditLog("SCAN_UPLOAD_REJECTED", req.user!.id, "scan", null, msg, req);
          res.status(422).json({ detail: msg });
          return;
        }
      }

      processedSlices.sort((a, b) => {
        const locA = a.proc.sliceLocation ?? Number.POSITIVE_INFINITY;
        const locB = b.proc.sliceLocation ?? Number.POSITIVE_INFINITY;
        if (locA !== locB) return locA - locB;
        return a.proc.sliceNumber - b.proc.sliceNumber;
      });

      const studyId = newUuid();
      const studyDir = path.join(settings.storageRoot, "scans", studyId);
      fs.mkdirSync(studyDir, { recursive: true });

      const anyDcm = processedSlices.some((s) => s.proc.fileFormat === "DICOM");
      const allDcmMeta = processedSlices.every((s) => s.proc.dicomMetadataPresent);
      const primaryModality = allDcmMeta ? "MR" : "MR_UNVERIFIED_RASTER";
      const sourceFormat: ScanStudyRecord["source_format"] = anyZip
        ? "ZIP_ARCHIVE"
        : anyDcm
          ? "DICOM"
          : "IMAGE_SERIES";
      const mriSeq =
        processedSlices.find((s) => s.proc.mriSequence)?.proc.mriSequence || null;

      const now = new Date();
      const expiresAt = new Date(now.getTime() + settings.dataRetentionDays * 86400 * 1000);

      const study: ScanStudyRecord = {
        id: studyId,
        user_id: req.user!.id,
        study_label: studyLabel,
        modality: primaryModality,
        source_format: sourceFormat,
        num_slices: processedSlices.length,
        processing_status: "READY_FOR_ANALYSIS",
        dicom_metadata_present: allDcmMeta,
        mri_sequence: mriSeq,
        legacy_ct: false,
        anonymized_metadata: processedSlices[0].proc.anonymizedMetadata,
        consent_confirmed: consentConfirmed,
        expires_at: expiresAt.toISOString(),
        created_at: now.toISOString(),
        model_configured: false,
        model_version_id: null,
        predicted_category: null,
        binary_classification: null,
        class_probabilities: null,
        confidence: null,
        uncertainty: null,
        suspicious_slice_index: null,
        abnormality_location: null,
        bounding_boxes: null,
        heatmap_rel_path: null,
        segmentation_rel_path: null,
        analysis_summary: null,
        analyzed_at: null,
      };

      const db = loadDb();
      db.scan_studies.unshift(study);

      processedSlices.forEach(({ filename, proc }, orderIdx) => {
        const prefix = `slice_${String(orderIdx).padStart(4, "0")}`;
        const rawEncPath = path.join(studyDir, `${prefix}.raw.enc`);
        const intEncPath = path.join(studyDir, `${prefix}.intensity.enc`);
        const prevEncPath = path.join(studyDir, `${prefix}.png.enc`);
        let rgbEncPath: string | undefined;

        fs.writeFileSync(rawEncPath, encryptBuffer(proc.cleanRawBytes));
        fs.writeFileSync(
          intEncPath,
          encryptBuffer(
            Buffer.from(
              proc.intensityArray.buffer,
              proc.intensityArray.byteOffset,
              proc.intensityArray.byteLength
            )
          )
        );
        if (proc.rgbArray) {
          rgbEncPath = path.join(studyDir, `${prefix}.rgb.enc`);
          fs.writeFileSync(
            rgbEncPath,
            encryptBuffer(
              Buffer.from(proc.rgbArray.buffer, proc.rgbArray.byteOffset, proc.rgbArray.byteLength)
            )
          );
        }
        fs.writeFileSync(prevEncPath, encryptBuffer(proc.previewPngBytes));

        db.scan_slices.push({
          id: newUuid(),
          study_id: studyId,
          slice_index: orderIdx,
          original_filename: filename,
          file_format: proc.fileFormat,
          encrypted_raw_path: rawEncPath,
          encrypted_intensity_path: intEncPath,
          encrypted_rgb_path: rgbEncPath,
          encrypted_preview_path: prevEncPath,
          slice_location: proc.sliceLocation,
          rows: proc.rows,
          cols: proc.cols,
          intensity_min: proc.intensityMin,
          intensity_max: proc.intensityMax,
          pixel_scale_note: proc.pixelScaleNote,
          slice_score: null,
        });
      });

      saveDb(db);
      writeAuditLog(
        "MRI_SCAN_UPLOADED",
        req.user!.id,
        "scan_study",
        study.id,
        `${processedSlices.length} MRI slices (${study.modality}/${study.source_format})`,
        req
      );

      res.json({
        study_id: study.id,
        num_slices: study.num_slices,
        modality: study.modality,
        dicom_metadata_present: study.dicom_metadata_present,
        status: study.processing_status,
      });
    }
  );

  app.post("/api/scans/:studyId/analyze", requireAuth, async (req: AuthenticatedRequest, res) => {
    const db = loadDb();
    const study = db.scan_studies.find((s) => s.id === req.params.studyId && s.user_id === req.user!.id);
    if (!study) {
      res.status(404).json({ detail: "Scan study not found" });
      return;
    }

    const slices = db.scan_slices
      .filter((sl) => sl.study_id === study.id)
      .sort((a, b) => a.slice_index - b.slice_index);
    if (slices.length === 0) {
      res.status(400).json({ detail: "Study has no slices" });
      return;
    }

    const isLegacyCt = Boolean(study.legacy_ct || study.modality === "CT" || study.modality === "CT_LEGACY");
    if (isLegacyCt) {
      study.model_configured = false;
      study.model_version_id = null;
      study.processing_status = "DEMONSTRATION_MODE";
      study.analyzed_at = new Date().toISOString();
      study.analysis_summary = {
        mode: "DEMONSTRATION_MODE",
        banner: "LEGACY CT RECORD — PRESERVED ARCHIVE",
        message:
          "This is a preserved legacy CT study. NeuroScan AI now performs Brain MRI classification and does not apply MRI models to CT records.",
        gradcam_available: false,
      };
      saveDb(db);
      res.json(serializeStudy(study, slices));
      return;
    }

    const slicePayloads = slices.map((sl) => {
      const intPath = sl.encrypted_intensity_path || sl.encrypted_hu_path;
      let intensity: Float32Array;
      if (!intPath || !fs.existsSync(intPath)) {
        intensity = new Float32Array(sl.rows * sl.cols);
      } else {
        const rawBuf = decryptBuffer(fs.readFileSync(intPath));
        intensity = new Float32Array(
          rawBuf.buffer,
          rawBuf.byteOffset,
          Math.floor(rawBuf.byteLength / Float32Array.BYTES_PER_ELEMENT)
        );
      }

      let rgbBytes: Uint8Array | undefined;
      if (sl.encrypted_rgb_path && fs.existsSync(sl.encrypted_rgb_path)) {
        const decRgb = decryptBuffer(fs.readFileSync(sl.encrypted_rgb_path));
        if (decRgb.length === sl.rows * sl.cols * 3) {
          rgbBytes = new Uint8Array(decRgb.buffer, decRgb.byteOffset, decRgb.byteLength);
        }
      }

      return { intensity, rgbBytes, rows: sl.rows, cols: sl.cols };
    });

    const activeMriModel =
      db.model_versions.find(
        (m) =>
          m.is_active &&
          m.validation_passed &&
          m.modality_domain === "MRI" &&
          (m.backend_type === "mri_cnn_http_adapter" || Boolean(resolveModelWeightsPath(m.weights_path)))
      ) || null;
    const result = await runMriStudyInference(slicePayloads, activeMriModel);

    study.model_configured = result.model_configured;
    study.model_version_id = activeMriModel && result.model_configured ? activeMriModel.id : null;
    study.predicted_category = result.predicted_category;
    study.binary_classification = result.binary_classification;
    study.class_probabilities = result.class_probabilities;
    study.confidence = result.confidence;
    study.uncertainty = result.uncertainty;
    study.suspicious_slice_index = result.suspicious_slice_index;
    study.abnormality_location = result.abnormality_location;
    study.bounding_boxes = result.bounding_boxes;
    study.analyzed_at = new Date().toISOString();
    study.processing_status = result.model_configured ? "ANALYZED" : "DEMONSTRATION_MODE";

    const studyDir = path.join(settings.storageRoot, "scans", study.id);
    if (result.heatmap_png_bytes) {
      const hmPath = path.join(studyDir, "heatmap.png.enc");
      fs.writeFileSync(hmPath, encryptBuffer(result.heatmap_png_bytes));
      study.heatmap_rel_path = hmPath;
    } else {
      study.heatmap_rel_path = null;
    }

    result.slice_scores.forEach((sc, idx) => {
      if (idx < slices.length) slices[idx].slice_score = sc;
    });

    study.analysis_summary = {
      mode: result.mode,
      banner: result.banner,
      message: result.message,
      slice_scores: result.slice_scores,
      binary_classification: result.binary_classification,
      class_probabilities: result.class_probabilities,
      gradcam_available: result.gradcam_available,
    };

    saveDb(db);
    writeAuditLog("MRI_SCAN_ANALYZED", req.user!.id, "scan_study", study.id, study.processing_status, req);
    res.json(serializeStudy(study, slices));
  });

  app.get("/api/scans", requireAuth, (req: AuthenticatedRequest, res) => {
    const db = loadDb();
    const studies = db.scan_studies.filter((s) => s.user_id === req.user!.id);
    const out = studies.map((st) => {
      const slices = db.scan_slices
        .filter((sl) => sl.study_id === st.id)
        .sort((a, b) => a.slice_index - b.slice_index);
      return serializeStudy(st, slices);
    });
    res.json(out);
  });

  app.get("/api/scans/:studyId", requireAuth, (req: AuthenticatedRequest, res) => {
    const db = loadDb();
    const st = db.scan_studies.find((s) => s.id === req.params.studyId && s.user_id === req.user!.id);
    if (!st) {
      res.status(404).json({ detail: "Scan study not found" });
      return;
    }
    const slices = db.scan_slices
      .filter((sl) => sl.study_id === st.id)
      .sort((a, b) => a.slice_index - b.slice_index);
    res.json(serializeStudy(st, slices));
  });

  app.get("/api/scans/:studyId/slices/:sliceIndex/intensity", requireAuth, (req: AuthenticatedRequest, res) => {
    const db = loadDb();
    const st = db.scan_studies.find((s) => s.id === req.params.studyId && s.user_id === req.user!.id);
    if (!st) {
      res.status(404).json({ detail: "Scan study not found" });
      return;
    }
    const sl = db.scan_slices.find(
      (s) => s.study_id === st.id && s.slice_index === Number(req.params.sliceIndex)
    );
    if (!sl) {
      res.status(404).json({ detail: "Slice not found" });
      return;
    }
    const targetPath = sl.encrypted_intensity_path || sl.encrypted_hu_path;
    if (!targetPath || !fs.existsSync(targetPath)) {
      res.status(404).json({ detail: "Slice intensity buffer not found" });
      return;
    }
    const buf = decryptBuffer(fs.readFileSync(targetPath));
    res.setHeader("Content-Type", "application/octet-stream");
    res.setHeader("X-Slice-Rows", String(sl.rows));
    res.setHeader("X-Slice-Cols", String(sl.cols));
    res.setHeader("X-Intensity-Min", String(sl.intensity_min ?? sl.hu_min ?? 0));
    res.setHeader("X-Intensity-Max", String(sl.intensity_max ?? sl.hu_max ?? 255));
    res.send(buf);
  });

  // Legacy CT HU endpoint strictly quarantined to legacy CT records only
  app.get("/api/scans/:studyId/slices/:sliceIndex/hu", requireAuth, (req: AuthenticatedRequest, res) => {
    const db = loadDb();
    const st = db.scan_studies.find((s) => s.id === req.params.studyId && s.user_id === req.user!.id);
    if (!st) {
      res.status(404).json({ detail: "Scan study not found" });
      return;
    }
    if (!st.legacy_ct && st.modality !== "CT" && st.modality !== "CT_LEGACY") {
      res.status(422).json({
        detail: "Hounsfield Unit (HU) buffers do not exist for MRI studies. Use /intensity instead.",
      });
      return;
    }
    const sl = db.scan_slices.find(
      (s) => s.study_id === st.id && s.slice_index === Number(req.params.sliceIndex)
    );
    if (!sl || !sl.encrypted_hu_path || !fs.existsSync(sl.encrypted_hu_path)) {
      res.status(404).json({ detail: "Legacy CT HU slice not found" });
      return;
    }
    const huBuf = decryptBuffer(fs.readFileSync(sl.encrypted_hu_path));
    res.setHeader("Content-Type", "application/octet-stream");
    res.setHeader("X-Slice-Rows", String(sl.rows));
    res.setHeader("X-Slice-Cols", String(sl.cols));
    res.send(huBuf);
  });

  app.get("/api/scans/:studyId/slices/:sliceIndex/image", requireAuth, (req: AuthenticatedRequest, res) => {
    const db = loadDb();
    const st = db.scan_studies.find((s) => s.id === req.params.studyId && s.user_id === req.user!.id);
    if (!st) {
      res.status(404).json({ detail: "Scan study not found" });
      return;
    }
    const sl = db.scan_slices.find(
      (s) => s.study_id === st.id && s.slice_index === Number(req.params.sliceIndex)
    );
    if (!sl) {
      res.status(404).json({ detail: "Slice not found" });
      return;
    }
    if (req.query.kind === "raw") {
      const data = decryptBuffer(fs.readFileSync(sl.encrypted_raw_path));
      res.setHeader("Content-Type", sl.file_format === "DICOM" ? "application/dicom" : "image/png");
      res.send(data);
      return;
    }
    const data = decryptBuffer(fs.readFileSync(sl.encrypted_preview_path));
    res.setHeader("Content-Type", "image/png");
    res.send(data);
  });

  app.get("/api/scans/:studyId/overlay/:kind", requireAuth, (req: AuthenticatedRequest, res) => {
    const db = loadDb();
    const st = db.scan_studies.find((s) => s.id === req.params.studyId && s.user_id === req.user!.id);
    if (!st) {
      res.status(404).json({ detail: "Scan study not found" });
      return;
    }
    const targetPath = req.params.kind === "heatmap" ? st.heatmap_rel_path : st.segmentation_rel_path;
    if (!targetPath || !fs.existsSync(targetPath)) {
      res.status(404).json({ detail: "Overlay not available" });
      return;
    }
    res.setHeader("Content-Type", "image/png");
    res.send(decryptBuffer(fs.readFileSync(targetPath)));
  });

  app.get("/api/scans/:studyId/report.pdf", requireAuth, async (req: AuthenticatedRequest, res) => {
    const db = loadDb();
    const st = db.scan_studies.find((s) => s.id === req.params.studyId && s.user_id === req.user!.id);
    if (!st) {
      res.status(404).json({ detail: "Scan study not found" });
      return;
    }
    const slices = db.scan_slices
      .filter((sl) => sl.study_id === st.id)
      .sort((a, b) => a.slice_index - b.slice_index);
    const repIdx = st.suspicious_slice_index ?? 0;
    const repSlice = slices[Math.min(repIdx, slices.length - 1)];
    const origPng = decryptBuffer(fs.readFileSync(repSlice.encrypted_preview_path));
    const hmPng =
      st.heatmap_rel_path && fs.existsSync(st.heatmap_rel_path)
        ? decryptBuffer(fs.readFileSync(st.heatmap_rel_path))
        : null;
    const modelObj = st.model_version_id
      ? db.model_versions.find((m) => m.id === st.model_version_id) || null
      : null;

    const pdf = await generateScanPdfReport({
      study: st,
      originalPngBytes: origPng,
      heatmapPngBytes: hmPng,
      modelVersionTag: modelObj?.version_tag || null,
      modelSplitStrategy: modelObj?.split_strategy || null,
      modelSplitWarning: modelObj?.split_warning || null,
    });
    writeAuditLog("PDF_REPORT_DOWNLOADED", req.user!.id, "scan_study", st.id, null, req);
    res.setHeader("Content-Type", "application/pdf");
    res.setHeader("Content-Disposition", `attachment; filename="NeuroScan_MRI_Report_${st.id.slice(0, 8)}.pdf"`);
    res.send(pdf);
  });

  app.delete("/api/scans/:studyId", requireAuth, (req: AuthenticatedRequest, res) => {
    const db = loadDb();
    const idx = db.scan_studies.findIndex((s) => s.id === req.params.studyId && s.user_id === req.user!.id);
    if (idx === -1) {
      res.status(404).json({ detail: "Scan study not found" });
      return;
    }
    const studyId = db.scan_studies[idx].id;
    const studyDir = path.join(settings.storageRoot, "scans", studyId);
    if (fs.existsSync(studyDir)) {
      for (const file of fs.readdirSync(studyDir)) {
        const p = path.join(studyDir, file);
        const stat = fs.statSync(p);
        if (stat.isFile()) {
          fs.writeFileSync(p, Buffer.alloc(stat.size, 0));
          fs.unlinkSync(p);
        }
      }
      fs.rmdirSync(studyDir);
    }
    db.scan_studies.splice(idx, 1);
    db.scan_slices = db.scan_slices.filter((sl) => sl.study_id !== studyId);
    saveDb(db);
    writeAuditLog("SCAN_SECURE_DELETED", req.user!.id, "scan_study", studyId, null, req);
    res.json({ deleted: true, study_id: studyId });
  });

  // ---------- PUBLIC MODEL REGISTRY ----------
  app.get("/api/models/public", (_req, res) => {
    const db = loadDb();
    const hasWeightsOnDisk = (m: ModelVersionRecord) =>
      m.backend_type === "mri_cnn_http_adapter" || Boolean(resolveModelWeightsPath(m.weights_path));
    const activeMri =
      db.model_versions.find(
        (m) => m.is_active && m.validation_passed && m.modality_domain === "MRI" && hasWeightsOnDisk(m)
      ) || null;
    res.json({
      modality_domain: "MRI",
      model_configured: activeMri !== null,
      banner: activeMri ? null : "AI MODEL NOT CONFIGURED – DEMONSTRATION MODE",
      active_model_version: activeMri?.version_tag || null,
      adapter_spec: MODEL_ADAPTER_SPEC,
      versions: db.model_versions.map((m) => {
        const fileValid = m.modality_domain !== "MRI" || hasWeightsOnDisk(m);
        return {
          id: m.id,
          version_tag: m.version_tag,
          architecture: m.architecture,
          modality_domain: m.modality_domain || (m.legacy_ct_record ? "CT_LEGACY" : "MRI"),
          legacy_ct_record: Boolean(m.legacy_ct_record || m.modality_domain === "CT_LEGACY"),
          backend_type: m.backend_type || "linear_baseline_json",
          is_educational_baseline: m.is_educational_baseline ?? true,
          class_names: m.class_names,
          split_strategy: m.split_strategy || "LEGACY_RECORD",
          split_warning: m.split_warning ?? null,
          metrics: m.metrics,
          validation_passed: Boolean(m.validation_passed && fileValid),
          is_active: Boolean(m.is_active && m.modality_domain === "MRI" && m.validation_passed && fileValid),
          created_at: m.created_at,
        };
      }),
    });
  });

  // ---------- ADMIN SYSTEM READINESS & MRI DATASET WORKFLOW ----------
  app.get("/api/admin/system-readiness", requireAdmin, (_req, res) => {
    const db = loadDb();
    const env = inspectTrainingEnvironmentReadiness();
    const mriDatasets = db.dataset_archives.filter((d) => d.modality_domain === "MRI");
    const legacyCtDatasets = db.dataset_archives.filter((d) => d.modality_domain !== "MRI");
    const mriModels = db.model_versions.filter((m) => m.modality_domain === "MRI");

    res.json({
      environment: env,
      target_dataset: "https://www.kaggle.com/datasets/masoudnickparvar/brain-tumor-mri-dataset",
      target_classes: ["NO_TUMOUR", "TUMOUR"],
      mri_datasets_audited: mriDatasets.length,
      legacy_ct_datasets_preserved: legacyCtDatasets.length,
      trained_mri_models_count: mriModels.length,
      ready_for_training:
        mriDatasets.some((d) => d.is_eligible_for_mri_training) &&
        Boolean(env.python_packages.torch && env.python_packages.torchvision),
    });
  });

  app.get("/api/admin/datasets/test-zip", requireAdmin, (_req, res) => {
    const zipBuf = buildTestValidationDatasetZip();
    res.setHeader("Content-Type", "application/zip");
    res.setHeader("Content-Disposition", 'attachment; filename="neuroscan_mri_ct_mixed_test.zip"');
    res.send(zipBuf);
  });

  async function registerValidatedOnnxModelFromBuffer(options: {
    onnxFilename: string;
    onnxBuffer: Buffer;
    body: Record<string, unknown>;
    req: AuthenticatedRequest;
    forceInactive?: boolean;
  }) {
    const { onnxFilename, onnxBuffer, body, req, forceInactive = false } = options;
    const modelsDir = path.join(settings.storageRoot, "models");
    fs.mkdirSync(modelsDir, { recursive: true });
    const baseSlug = path
      .basename(onnxFilename, ".onnx")
      .replace(/[^a-zA-Z0-9._-]+/g, "_")
      .slice(0, 64);
    const modelId = newUuid();
    const targetPath = path.join(modelsDir, `${baseSlug || "mri_binary_cnn"}_${modelId.slice(0, 8)}.onnx`);
    fs.writeFileSync(targetPath, onnxBuffer);

    try {
      const inspection = await inspectAndValidateOnnxModel(targetPath, 224);

      const parseOptionalMetric = (key: string): number | undefined => {
        const raw = body?.[key];
        if (raw === undefined || raw === null || String(raw).trim() === "") return undefined;
        const n = Number(raw);
        if (!Number.isFinite(n)) return undefined;
        return n > 1 ? Number((n / 100).toFixed(4)) : Number(n.toFixed(4));
      };

      const accuracy = parseOptionalMetric("accuracy");
      const balancedAcc = parseOptionalMetric("balanced_accuracy");
      const sensitivity = parseOptionalMetric("sensitivity");
      const specificity = parseOptionalMetric("specificity");
      const precision = parseOptionalMetric("precision");
      const f1Score = parseOptionalMetric("f1_score");
      const rocAuc = parseOptionalMetric("roc_auc");

      const metrics: ModelMetrics = {
        ...(accuracy !== undefined ? { accuracy } : {}),
        ...(balancedAcc !== undefined ? { balanced_accuracy: balancedAcc } : {}),
        sensitivity: sensitivity ?? 0,
        specificity: specificity ?? 0,
        precision: precision ?? 0,
        recall: sensitivity ?? 0,
        f1_score: f1Score ?? 0,
        ...(rocAuc !== undefined ? { roc_auc: rocAuc } : {}),
        confusion_matrix: null,
      };

      // Strictly keep DEMONSTRATION_MODE active until an administrator explicitly activates the model
      const activateNow = !forceInactive && String(body?.activate ?? "false") === "true";
      const versionTag =
        String(body?.version_tag || "").trim() ||
        `BrainMRICNN-ONNX-${new Date().toISOString().slice(0, 10)}`;
      const architecture = String(body?.architecture || "").trim() || "BrainMRICNN (PyTorch -> ONNX)";
      const splitWarning =
        String(body?.split_warning || "").trim() ||
        "Exploratory evaluation only: checkpoint was selected using the testing set and patient-level independence has not been established. Not clinically validated.";

      const db = loadDb();
      if (activateNow) {
        for (const m of db.model_versions) m.is_active = false;
      }

      const weightsSha256 = crypto.createHash("sha256").update(onnxBuffer).digest("hex");
      const portableWeightsPath = path.relative(process.cwd(), targetPath).replace(/\\/g, "/");

      const record: ModelVersionRecord = {
        id: modelId,
        version_tag: versionTag,
        architecture,
        modality_domain: "MRI",
        legacy_ct_record: false,
        backend_type: "mri_cnn_onnx",
        is_educational_baseline: false,
        dataset_id: null,
        weights_path: portableWeightsPath,
        class_names: ["NO_TUMOUR", "TUMOUR"],
        input_size: 224,
        preprocessing: {
          ...DEFAULT_MRI_PREPROCESSING,
          weights_sha256: weightsSha256,
          onnx_input_name: inspection.inputName,
          onnx_output_name: inspection.outputName,
          onnx_input_shape: inspection.inputShape,
          onnx_output_shape: inspection.outputShape,
          cpu_smoke_test: inspection.smokeTest,
        },
        metrics,
        validation_passed: true,
        is_active: activateNow,
        split_strategy: "EXPLORATORY_TEST_SELECTED_NO_PATIENT_IDS",
        split_warning: splitWarning,
        created_at: new Date().toISOString(),
      };

      db.model_versions.unshift(record);
      saveDb(db);
      writeAuditLog(
        "ADMIN_MRI_ONNX_VALIDATED",
        req.user!.id,
        "model_version",
        record.id,
        `${record.version_tag} (${onnxBuffer.length} bytes, smoke_test=PASS, active=${activateNow})`,
        req
      );

      return { model: record, inspection };
    } catch (err) {
      if (fs.existsSync(targetPath)) {
        fs.unlinkSync(targetPath);
      }
      throw err;
    }
  }

  app.post(
    "/api/admin/datasets/upload",
    requireAdmin,
    uploadMemory.single("file"),
    async (req: AuthenticatedRequest, res) => {
      const file = req.file;
      if (!file || !file.originalname.toLowerCase().endsWith(".zip")) {
        res.status(400).json({ detail: "Upload must be a .zip archive" });
        return;
      }

      // If this ZIP contains an ONNX model without dataset images/DICOMs, route to ONNX model validation
      // while keeping all dataset ZIP validation behavior 100% unchanged.
      if (isOnnxModelZipBuffer(file.buffer)) {
        try {
          const { onnxFilename, onnxBuffer } = extractSingleOnnxFromZipBuffer(file.buffer);
          const { model, inspection } = await registerValidatedOnnxModelFromBuffer({
            onnxFilename,
            onnxBuffer,
            body: (req.body || {}) as Record<string, unknown>,
            req,
            forceInactive: true, // Always stay in DEMONSTRATION_MODE until admin explicitly activates
          });
          res.json({
            upload_type: "ONNX_MODEL",
            model,
            inspection,
          });
        } catch (err) {
          res.status(422).json({
            detail: `ONNX model ZIP validation failed: ${(err as Error).message}`,
          });
        }
        return;
      }

      const dsId = newUuid();
      const dsDir = path.join(settings.storageRoot, "datasets", dsId);
      fs.mkdirSync(dsDir, { recursive: true });
      const zipPath = path.join(dsDir, "archive.zip");
      fs.writeFileSync(zipPath, file.buffer);

      try {
        const summary = inspectAndValidateDatasetZip(zipPath, path.join(dsDir, "extracted"));
        const db = loadDb();
        const record = {
          id: dsId,
          uploaded_by: req.user!.id,
          name: String(req.body?.name || "Brain MRI Dataset Archive").trim(),
          extracted_dir: path.join(dsDir, "extracted"),
          ...summary,
          created_at: new Date().toISOString(),
        };
        db.dataset_archives.unshift(record);
        saveDb(db);
        writeAuditLog(
          "ADMIN_MRI_DATASET_AUDITED",
          req.user!.id,
          "dataset",
          dsId,
          `MRI=${record.confirmed_mri_count}, CT_rej=${record.rejected_ct_count}, ExactDup=${record.duplicate_count}, NearDup=${record.near_duplicate_count}`,
          req
        );
        res.json(record);
      } catch (err) {
        fs.rmSync(dsDir, { recursive: true, force: true });
        const msg = err instanceof DatasetValidationError ? err.message : (err as Error).message;
        res.status(422).json({ detail: msg });
      }
    }
  );

  app.get("/api/admin/datasets", requireAdmin, (_req, res) => {
    const db = loadDb();
    res.json(db.dataset_archives);
  });

  app.post("/api/admin/training/start", requireAdmin, (req: AuthenticatedRequest, res) => {
    const { dataset_id } = req.body || {};
    const db = loadDb();
    const ds = db.dataset_archives.find((d) => d.id === dataset_id);
    if (!ds) {
      res.status(404).json({ detail: "Dataset not found" });
      return;
    }
    if (ds.legacy_ct_record || ds.modality_domain === "CT_LEGACY") {
      res.status(422).json({
        detail: "Cannot start MRI CNN training on a preserved legacy CT dataset.",
      });
      return;
    }

    const env = inspectTrainingEnvironmentReadiness();
    const hasTorch = Boolean(env.python_packages.torch && env.python_packages.torchvision);
    const reason = !ds.is_eligible_for_mri_training
      ? "Dataset does not meet binary MRI audit requirements."
      : !hasTorch
        ? "Binary MRI CNN training is gated until the Kaggle Brain MRI dataset is audited locally and PyTorch/torchvision CPU runtime feasibility is confirmed. Use scripts/cnn/prepare_mri_manifest.py and scripts/cnn/train_mri_cnn.py offline — no fake weights or metrics are fabricated here."
        : "Run scripts/cnn/prepare_mri_manifest.py and scripts/cnn/train_mri_cnn.py against the audited binary manifest to train and export genuine binary MRI CNN weights (NO_TUMOUR vs TUMOUR).";

    writeAuditLog("ADMIN_MRI_TRAINING_GATED", req.user!.id, "dataset", ds.id, reason, req);
    res.status(422).json({ detail: reason });
  });

  app.get("/api/admin/training/jobs", requireAdmin, (_req, res) => {
    const db = loadDb();
    res.json(db.training_jobs);
  });

  app.post(
    "/api/admin/models/upload-onnx",
    requireAdmin,
    uploadMemory.single("file"),
    async (req: AuthenticatedRequest, res) => {
      const file = req.file;
      const lower = file?.originalname.toLowerCase() || "";
      if (!file || (!lower.endsWith(".onnx") && !lower.endsWith(".zip"))) {
        res.status(400).json({ detail: "Please upload a self-contained '.onnx' file or a '.zip' containing strictly one '.onnx' file." });
        return;
      }

      try {
        let onnxFilename = file.originalname;
        let onnxBuffer = file.buffer;

        if (lower.endsWith(".zip")) {
          const extracted = extractSingleOnnxFromZipBuffer(file.buffer);
          onnxFilename = extracted.onnxFilename;
          onnxBuffer = extracted.onnxBuffer;
        }

        const { model, inspection } = await registerValidatedOnnxModelFromBuffer({
          onnxFilename,
          onnxBuffer,
          body: (req.body || {}) as Record<string, unknown>,
          req,
          forceInactive: true, // Keep DEMONSTRATION_MODE active until Admin explicitly activates
        });

        res.json({
          upload_type: "ONNX_MODEL",
          model,
          inspection,
        });
      } catch (err) {
        res.status(422).json({
          detail: `ONNX model validation failed: ${(err as Error).message}`,
        });
      }
    }
  );

  app.post("/api/admin/models/:modelId/activate", requireAdmin, (req: AuthenticatedRequest, res) => {
    const db = loadDb();
    const mv = db.model_versions.find((m) => m.id === req.params.modelId);
    if (!mv) {
      res.status(404).json({ detail: "Model version not found" });
      return;
    }
    if (mv.legacy_ct_record || mv.modality_domain === "CT_LEGACY") {
      res.status(422).json({
        detail: "Legacy CT model weights are quarantined and cannot be activated for Brain MRI inference.",
      });
      return;
    }
    if (!mv.validation_passed) {
      res.status(422).json({ detail: "Cannot activate a model that has not passed validation checks" });
      return;
    }
    if (mv.backend_type === "mri_cnn_onnx" && !resolveModelWeightsPath(mv.weights_path)) {
      res.status(422).json({ detail: "Cannot activate model: ONNX weights file is missing on disk." });
      return;
    }
    for (const m of db.model_versions) m.is_active = false;
    mv.is_active = true;
    saveDb(db);
    writeAuditLog("ADMIN_MODEL_ACTIVATED", req.user!.id, "model_version", mv.id, mv.version_tag, req);
    res.json({ activated: mv.version_tag });
  });

  app.post("/api/admin/models/deactivate", requireAdmin, (req: AuthenticatedRequest, res) => {
    const db = loadDb();
    for (const m of db.model_versions) m.is_active = false;
    saveDb(db);
    writeAuditLog("ADMIN_MODEL_DEACTIVATED", req.user!.id, "model_version", null, "Returned to Demonstration Mode", req);
    res.json({ deactivated: true });
  });

  app.get("/api/admin/audit-logs", requireAdmin, (_req, res) => {
    const db = loadDb();
    res.json(db.audit_logs.slice(0, 100));
  });

  // ---------- VITE / STATIC FRONTEND ----------
  if (process.env.NODE_ENV !== "production") {
    const vite = await createViteServer({
      server: { middlewareMode: true },
      appType: "spa",
    });
    app.use(vite.middlewares);
  } else {
    const distDir = path.resolve(process.cwd(), "dist");
    app.use(express.static(distDir));
    app.get("*", (_req, res) => {
      res.sendFile(path.join(distDir, "index.html"));
    });
  }

  app.listen(settings.port, "0.0.0.0", () => {
    console.log(`NeuroScan AI server listening on http://0.0.0.0:${settings.port}`);
  });
}

startServer().catch((err) => {
  console.error("Failed to start NeuroScan AI server:", err);
  process.exit(1);
});
