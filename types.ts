export interface UserProfile {
  id: string;
  email: string;
  full_name: string;
  role: "user" | "admin";
}

export interface SliceInfo {
  id: string;
  slice_index: number;
  file_format: string;
  rows: number;
  cols: number;
  intensity_min?: number;
  intensity_max?: number;
  pixel_scale_note?: string;
  hu_min?: number;
  hu_max?: number;
  slice_score: number | null;
}

export interface ModelMetrics {
  accuracy?: number;
  balanced_accuracy?: number;
  macro_f1?: number;
  sensitivity?: number;
  specificity?: number;
  precision?: number;
  recall?: number;
  f1_score?: number;
  roc_auc?: number;
  false_negative_rate?: number;
  dice_score?: number | null;
  confusion_matrix?: {
    labels: string[];
    matrix: number[][];
  } | null;
}

export interface ScanStudy {
  id: string;
  study_label: string;
  modality: string;
  source_format: string;
  num_slices: number;
  processing_status: string;
  legacy_ct?: boolean;
  hu_calibrated?: boolean;
  dicom_metadata_present?: boolean;
  mri_sequence?: string | null;
  anonymized_metadata: Record<string, unknown>;
  created_at: string;
  expires_at: string | null;
  model_configured: boolean;
  model_version: string | null;
  model_metrics: ModelMetrics | null;
  predicted_category: string | null;
  binary_classification?: "TUMOUR" | "NO_TUMOUR" | null;
  class_probabilities?: Record<string, number> | null;
  confidence: number | null;
  uncertainty: number | null;
  suspicious_slice_index: number | null;
  abnormality_location: string | null;
  bounding_boxes: Array<{ label: string; confidence: number; xyxy: number[] }> | null;
  has_heatmap: boolean;
  has_segmentation: boolean;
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
  slices: SliceInfo[];
}

export interface DatasetArchive {
  id: string;
  name: string;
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
  dimension_summary?: {
    min_width?: number;
    max_width?: number;
    min_height?: number;
    max_height?: number;
    unique_resolution_count?: number;
    top_resolutions?: Array<{ resolution: string; count: number }>;
  };
  // Legacy CT fields preserved for historical dataset records
  is_eligible_for_ct_training?: boolean;
  confirmed_ct_count?: number;
  rejected_mri_count?: number;
  total_files: number;
  rejected_unknown_count: number;
  corrupted_count: number;
  duplicate_count: number;
  missing_label_count: number;
  patient_level_split_available: boolean;
  missing_patient_id_count?: number;
  split_strategy?: string;
  split_warning?: string | null;
  class_distribution: Record<string, number>;
  validation_report: Record<string, unknown>;
  created_at: string;
}

export interface TrainingJob {
  id: string;
  dataset_id: string;
  modality_domain?: "MRI" | "CT_LEGACY";
  architecture: string;
  epochs: number;
  current_epoch: number;
  device: string;
  status: string;
  history: Array<{ epoch: number; train_loss: number; val_loss: number; train_acc?: number; val_acc?: number }>;
  allow_stratified_slice_fallback?: boolean;
  split_strategy?: string;
  split_warning?: string | null;
  split_counts?: { train: number; val: number; test: number } | null;
  resulting_model_id: string | null;
  error_message: string | null;
}

export interface ModelAdapterSpec {
  modality_domain: "MRI";
  supported_backends: Array<{
    backend_type: string;
    display_name: string;
    status: "READY_WHEN_TRAINED" | "PLANNED_ADAPTER_INTERFACE" | "LEGACY_CT_QUARANTINED";
    notes: string;
  }>;
  cnn_input_contract: {
    target_classes: string[];
    classification_task: "BINARY_MRI_TUMOUR_CLASSIFICATION";
    preprocessing: {
      image_size: number;
      input_channels: number;
      color_mode: string;
      resize_method: string;
      pixel_scale: string;
      normalize_mean: number[];
      normalize_std: number[];
      tensor_layout: string;
      class_index_mapping: Record<string, string>;
    };
    normalization: string;
    ct_hu_used: false;
  };
}

export interface PublicModelInfo {
  modality_domain: "MRI";
  model_configured: boolean;
  banner: string | null;
  active_model_version: string | null;
  adapter_spec?: ModelAdapterSpec;
  versions: Array<{
    id: string;
    version_tag: string;
    architecture: string;
    modality_domain?: "MRI" | "CT_LEGACY";
    legacy_ct_record?: boolean;
    backend_type?: string;
    is_educational_baseline?: boolean;
    class_names?: string[];
    input_size?: number;
    preprocessing?: Record<string, unknown>;
    split_strategy?: string;
    split_warning?: string | null;
    metrics: ModelMetrics;
    validation_passed: boolean;
    is_active: boolean;
    created_at: string;
  }>;
}

export interface SystemReadinessInfo {
  environment: {
    cpu_count: number;
    total_memory_mb: number;
    free_memory_mb: number;
    gpu_available: boolean;
    python_version: string | null;
    pip_available: boolean;
    python_packages: Record<string, boolean>;
  };
  target_dataset: string;
  target_classes: string[];
  mri_datasets_audited: number;
  legacy_ct_datasets_preserved: number;
  trained_mri_models_count: number;
  ready_for_training: boolean;
}

export interface AuditLogEntry {
  id: string;
  user_id: string | null;
  action: string;
  resource_type: string | null;
  resource_id: string | null;
  details: string | null;
  ip_address: string | null;
  created_at: string;
}
