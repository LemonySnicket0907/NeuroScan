import crypto from "node:crypto";
import fs from "node:fs";
import path from "node:path";
import { settings } from "./config.ts";

export interface UserRecord {
  id: string;
  email: string;
  full_name: string;
  password_hash: string;
  role: "user" | "admin";
  is_active: boolean;
  created_at: string;
}

export interface ScanSliceRecord {
  id: string;
  study_id: string;
  slice_index: number;
  original_filename: string;
  file_format: "DICOM" | "PNG" | "JPG";
  encrypted_raw_path: string;
  encrypted_intensity_path?: string;
  encrypted_rgb_path?: string;
  encrypted_preview_path: string;
  slice_location: number | null;
  rows: number;
  cols: number;
  intensity_min?: number;
  intensity_max?: number;
  pixel_scale_note?: string;
  slice_score: number | null;
  // Legacy CT fields preserved untouched for existing CT records
  encrypted_hu_path?: string;
  hu_min?: number;
  hu_max?: number;
}

export interface ScanStudyRecord {
  id: string;
  user_id: string;
  study_label: string;
  modality: "MR" | "MR_UNVERIFIED_RASTER" | "CT" | "CT_LEGACY";
  source_format: "DICOM" | "IMAGE_SERIES" | "ZIP_ARCHIVE";
  num_slices: number;
  processing_status: "UPLOADED" | "READY_FOR_ANALYSIS" | "ANALYZED" | "DEMONSTRATION_MODE";
  dicom_metadata_present?: boolean;
  mri_sequence?: string | null;
  legacy_ct?: boolean;
  // Legacy CT flag preserved only for historical CT studies
  hu_calibrated?: boolean;
  anonymized_metadata: Record<string, unknown>;
  consent_confirmed: boolean;
  expires_at: string;
  created_at: string;
  model_configured: boolean;
  model_version_id: string | null;
  predicted_category: string | null;
  binary_classification?: "TUMOUR" | "NO_TUMOUR" | null;
  class_probabilities?: Record<string, number> | null;
  confidence: number | null;
  uncertainty: number | null;
  suspicious_slice_index: number | null;
  abnormality_location: string | null;
  bounding_boxes: Array<{ label: string; confidence: number; xyxy: number[] }> | null;
  heatmap_rel_path: string | null;
  segmentation_rel_path: string | null;
  analysis_summary: {
    mode?: string;
    banner?: string | null;
    message?: string | null;
    slice_scores?: number[];
    binary_classification?: "TUMOUR" | "NO_TUMOUR" | null;
    class_probabilities?: Record<string, number> | null;
    gradcam_available?: boolean;
  } | null;
  analyzed_at: string | null;
}

export interface DatasetArchiveRecord {
  id: string;
  uploaded_by: string;
  name: string;
  extracted_dir: string;
  detected_format: string;
  modality_domain?: "MRI" | "CT_LEGACY";
  legacy_ct_record?: boolean;
  is_eligible_for_mri_training?: boolean;
  confirmed_mri_count?: number;
  confirmed_dicom_mr_count?: number;
  unverified_raster_mri_count?: number;
  rejected_ct_count?: number;
  near_duplicate_count?: number;
  train_test_overlap_count?: number;
  train_test_exact_overlap_count?: number;
  train_test_near_overlap_count?: number;
  source_subtype_distribution?: Record<string, number>;
  dimension_summary?: Record<string, unknown>;
  // Legacy CT fields preserved for historical dataset records
  is_eligible_for_ct_training?: boolean;
  confirmed_ct_count?: number;
  rejected_mri_count?: number;
  rejected_unknown_count: number;
  corrupted_count: number;
  duplicate_count: number;
  missing_label_count: number;
  patient_level_split_available: boolean;
  missing_patient_id_count?: number;
  split_strategy?: string;
  split_warning?: string | null;
  class_distribution: Record<string, number>;
  manifest_path: string;
  validation_report: Record<string, unknown>;
  created_at: string;
}

export interface ModelMetrics {
  accuracy?: number;
  balanced_accuracy?: number;
  macro_f1?: number;
  sensitivity: number;
  specificity: number;
  precision: number;
  recall: number;
  f1_score: number;
  roc_auc?: number;
  false_negative_rate?: number;
  dice_score?: number | null;
  confusion_matrix?: {
    labels: string[];
    matrix: number[][];
  } | null;
}

export type ModelBackendType = "mri_cnn_onnx" | "mri_cnn_http_adapter" | "linear_baseline_json" | "local_cnn_adapter";

export interface ModelVersionRecord {
  id: string;
  version_tag: string;
  architecture: string;
  modality_domain?: "MRI" | "CT_LEGACY";
  legacy_ct_record?: boolean;
  backend_type?: ModelBackendType;
  is_educational_baseline?: boolean;
  dataset_id: string | null;
  weights_path: string;
  class_names: string[];
  input_size?: number;
  preprocessing?: Record<string, unknown>;
  metrics: ModelMetrics;
  validation_passed: boolean;
  is_active: boolean;
  split_strategy?: string;
  split_warning?: string | null;
  created_at: string;
}

export interface TrainingJobRecord {
  id: string;
  dataset_id: string;
  started_by: string;
  modality_domain?: "MRI" | "CT_LEGACY";
  architecture: string;
  epochs: number;
  batch_size: number;
  learning_rate: number;
  device: string;
  status: "QUEUED" | "RUNNING" | "COMPLETED" | "FAILED" | "BLOCKED";
  current_epoch: number;
  history: Array<{ epoch: number; train_loss: number; val_loss: number; train_acc?: number; val_acc?: number }>;
  allow_stratified_slice_fallback?: boolean;
  split_strategy?: string;
  split_warning?: string | null;
  split_counts?: { train: number; val: number; test: number } | null;
  resulting_model_id: string | null;
  error_message: string | null;
  created_at: string;
  finished_at: string | null;
}

export interface AuditLogRecord {
  id: string;
  user_id: string | null;
  action: string;
  resource_type: string | null;
  resource_id: string | null;
  details: string | null;
  ip_address: string | null;
  created_at: string;
}

export interface DatabaseSchema {
  users: UserRecord[];
  scan_studies: ScanStudyRecord[];
  scan_slices: ScanSliceRecord[];
  dataset_archives: DatasetArchiveRecord[];
  model_versions: ModelVersionRecord[];
  training_jobs: TrainingJobRecord[];
  audit_logs: AuditLogRecord[];
}

const DEFAULT_DB: DatabaseSchema = {
  users: [],
  scan_studies: [],
  scan_slices: [],
  dataset_archives: [],
  model_versions: [],
  training_jobs: [],
  audit_logs: [],
};

let cache: DatabaseSchema | null = null;

function annotateLegacyCtRecords(db: DatabaseSchema): boolean {
  let changed = false;

  for (const st of db.scan_studies) {
    if (!st.legacy_ct && (st.modality === "CT" || st.modality === "CT_LEGACY" || st.hu_calibrated === true)) {
      st.legacy_ct = true;
      changed = true;
    }
  }

  for (const ds of db.dataset_archives) {
    if (!ds.modality_domain && (ds.is_eligible_for_ct_training !== undefined || ds.confirmed_ct_count !== undefined)) {
      ds.modality_domain = "CT_LEGACY";
      ds.legacy_ct_record = true;
      changed = true;
    }
  }

  for (const mv of db.model_versions) {
    if (
      !mv.modality_domain &&
      (mv.architecture.toUpperCase().includes("CT") ||
        mv.version_tag.toUpperCase().includes("CT") ||
        mv.backend_type === "linear_baseline_json")
    ) {
      mv.modality_domain = "CT_LEGACY";
      mv.legacy_ct_record = true;
      if (mv.is_active) {
        mv.is_active = false;
      }
      changed = true;
    }
  }

  for (const job of db.training_jobs) {
    if (!job.modality_domain && job.architecture.toUpperCase().includes("CT")) {
      job.modality_domain = "CT_LEGACY";
      changed = true;
    }
  }

  return changed;
}

export function loadDb(): DatabaseSchema {
  if (cache) return cache;
  fs.mkdirSync(path.dirname(settings.dbFile), { recursive: true });
  if (!fs.existsSync(settings.dbFile)) {
    cache = structuredClone(DEFAULT_DB);
    saveDb(cache);
    return cache;
  }
  try {
    const raw = fs.readFileSync(settings.dbFile, "utf-8");
    const parsed = JSON.parse(raw) as Partial<DatabaseSchema>;
    cache = {
      users: parsed.users || [],
      scan_studies: parsed.scan_studies || [],
      scan_slices: parsed.scan_slices || [],
      dataset_archives: parsed.dataset_archives || [],
      model_versions: parsed.model_versions || [],
      training_jobs: parsed.training_jobs || [],
      audit_logs: parsed.audit_logs || [],
    };
    if (annotateLegacyCtRecords(cache)) {
      saveDb(cache);
    }
    return cache;
  } catch {
    cache = structuredClone(DEFAULT_DB);
    saveDb(cache);
    return cache;
  }
}

export function saveDb(db: DatabaseSchema): void {
  cache = db;
  fs.mkdirSync(path.dirname(settings.dbFile), { recursive: true });
  const tmpPath = `${settings.dbFile}.${crypto.randomBytes(4).toString("hex")}.tmp`;
  fs.writeFileSync(tmpPath, JSON.stringify(db, null, 2), "utf-8");
  fs.renameSync(tmpPath, settings.dbFile);
}

export function newUuid(): string {
  return crypto.randomUUID();
}
