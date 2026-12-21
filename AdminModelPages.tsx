import React, { useEffect, useState } from "react";
import {
  AlertTriangle,
  CheckCircle2,
  ChevronDown,
  ChevronRight,
  Cpu,
  Database,
  FlaskConical,
  Server,
  Upload,
  XCircle,
} from "lucide-react";
import { apiFetch, getToken, uploadWithProgress } from "../api";
import type { AuditLogEntry, DatasetArchive, PublicModelInfo, SystemReadinessInfo, TrainingJob } from "../types";

export const ModelInfoPage: React.FC = () => {
  const [info, setInfo] = useState<PublicModelInfo | null>(null);

  useEffect(() => {
    apiFetch<PublicModelInfo>("/api/models/public").then(setInfo).catch(() => {});
  }, []);

  const activeValidatedMriModels = (info?.versions ?? []).filter(
    (v) => !v.legacy_ct_record && v.modality_domain === "MRI" && v.is_active && v.validation_passed
  );

  const hasGenuineMetrics = (m: PublicModelInfo["versions"][number]["metrics"]): boolean =>
    m.accuracy !== undefined ||
    m.balanced_accuracy !== undefined ||
    m.roc_auc !== undefined ||
    (m.confusion_matrix !== null && m.confusion_matrix !== undefined) ||
    (m.precision ?? 0) > 0 ||
    (m.recall ?? 0) > 0 ||
    (m.sensitivity ?? 0) > 0 ||
    (m.specificity ?? 0) > 0 ||
    (m.f1_score ?? 0) > 0;

  const showAccuracy = activeValidatedMriModels.some(
    (v) => hasGenuineMetrics(v.metrics) && v.metrics.accuracy !== undefined && v.metrics.accuracy !== null
  );
  const showPrecision = activeValidatedMriModels.some(
    (v) => hasGenuineMetrics(v.metrics) && v.metrics.precision !== undefined && v.metrics.precision !== null
  );
  const showRecall = activeValidatedMriModels.some((v) => {
    const recallVal = v.metrics.recall ?? v.metrics.sensitivity;
    return hasGenuineMetrics(v.metrics) && recallVal !== undefined && recallVal !== null;
  });
  const showF1 = activeValidatedMriModels.some(
    (v) => hasGenuineMetrics(v.metrics) && v.metrics.f1_score !== undefined && v.metrics.f1_score !== null
  );

  return (
    <div className="space-y-6">
      {info?.banner && (
        <div className="p-4 rounded-xl bg-amber-50 border border-amber-300 text-amber-950 text-sm font-semibold">
          {info.banner}
        </div>
      )}

      <div className="bg-white rounded-xl border border-slate-200 p-6 space-y-3">
        <h1 className="font-display text-2xl font-bold text-slate-900">
          AI Model Information &amp; Brain MRI Pipeline
        </h1>
        <p className="text-sm text-slate-700 leading-relaxed max-w-4xl">
          NeuroScan AI performs binary Brain MRI Tumour Classification (<strong>TUMOUR</strong> vs <strong>NO_TUMOUR</strong>), mapping Kaggle <code>glioma</code>, <code>meningioma</code>, and <code>pituitary</code> source folders to <code>TUMOUR</code> and <code>notumor</code> to <code>NO_TUMOUR</code> internally while exposing only binary model outputs.
        </p>
      </div>

      {info?.adapter_spec && (
        <div className="bg-white rounded-xl border border-slate-200 p-6 space-y-4">
          <h2 className="font-display font-semibold text-slate-900">
            Brain MRI CNN Architecture &amp; Inference
          </h2>
          <div className="grid grid-cols-1 lg:grid-cols-2 gap-4 text-xs">
            <div className="p-4 rounded-lg bg-slate-50 border border-slate-200 space-y-3">
              <div className="flex flex-wrap items-center justify-between gap-2">
                <span className="text-sm font-semibold text-slate-900">Binary Brain MRI CNN</span>
                {info.model_configured && activeValidatedMriModels.length > 0 ? (
                  <span className="inline-flex items-center gap-1.5 font-medium text-teal-700">
                    <CheckCircle2 className="w-4 h-4 text-teal-600 shrink-0" />
                    Active (MRI) / Technically Validated
                  </span>
                ) : (
                  <span className="inline-flex items-center gap-1.5 font-medium text-amber-800">
                    <AlertTriangle className="w-4 h-4 text-amber-600 shrink-0" />
                    Inactive — Demonstration Mode
                  </span>
                )}
              </div>
              <dl className="grid grid-cols-1 sm:grid-cols-2 gap-2.5 pt-1">
                <div>
                  <dt className="text-slate-500">Architecture</dt>
                  <dd className="font-medium text-slate-900 mt-0.5">
                    {(activeValidatedMriModels[0]?.architecture ?? "BrainMRICNN (PyTorch -> ONNX)").replace("->", "→")}
                  </dd>
                </div>
                <div>
                  <dt className="text-slate-500">Inference Engine</dt>
                  <dd className="font-medium text-slate-900 mt-0.5">ONNX Runtime</dd>
                </div>
                <div>
                  <dt className="text-slate-500">Classification</dt>
                  <dd className="font-mono font-medium text-slate-900 mt-0.5">TUMOUR / NO_TUMOUR</dd>
                </div>
                <div>
                  <dt className="text-slate-500">Status</dt>
                  <dd className="font-medium text-slate-900 mt-0.5">
                    {info.model_configured && activeValidatedMriModels.length > 0
                      ? "Active (MRI) / Technically Validated"
                      : "Inactive (Demonstration Mode)"}
                  </dd>
                </div>
              </dl>
            </div>

            <div className="p-4 rounded-lg bg-slate-50 border border-slate-200 space-y-2.5">
              <p className="text-sm font-semibold text-slate-900">
                Canonical MRI CNN Tensor &amp; Preprocessing Contract
              </p>
              <div className="space-y-1.5 text-slate-700">
                <p className="font-mono">
                  Classes: {info.adapter_spec.cnn_input_contract.target_classes.join(", ")}
                </p>
                <p className="font-mono">
                  Input: {info.adapter_spec.cnn_input_contract.preprocessing.input_channels}-channel{" "}
                  {info.adapter_spec.cnn_input_contract.preprocessing.image_size}×
                  {info.adapter_spec.cnn_input_contract.preprocessing.image_size} (
                  {info.adapter_spec.cnn_input_contract.preprocessing.color_mode})
                </p>
                <p className="font-mono">
                  Resize: {info.adapter_spec.cnn_input_contract.preprocessing.resize_method}
                </p>
                <p className="text-slate-600 leading-relaxed pt-0.5">
                  {info.adapter_spec.cnn_input_contract.normalization}
                </p>
              </div>
            </div>
          </div>
        </div>
      )}

      <div className="bg-white rounded-xl border border-slate-200 p-6 space-y-4">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <h2 className="font-display font-semibold text-slate-900">Active Brain MRI Model</h2>
          <span className="text-xs text-slate-500">
            Administrators manage model uploads and history in the <strong>Admin</strong> tab.
          </span>
        </div>
        {activeValidatedMriModels.length === 0 ? (
          <p className="text-sm text-slate-600">No active validated MRI model.</p>
        ) : (
          <div className="overflow-x-auto">
            <table className="w-full text-sm text-left">
              <thead className="border-b border-slate-200 text-xs font-mono uppercase text-slate-500">
                <tr>
                  <th className="py-2.5 pr-4">Model Version</th>
                  <th className="py-2.5 pr-4">Domain</th>
                  <th className="py-2.5 pr-4">Architecture</th>
                  {showAccuracy && <th className="py-2.5 pr-4 text-right">Acc.</th>}
                  {showPrecision && <th className="py-2.5 pr-4 text-right">Prec.</th>}
                  {showRecall && <th className="py-2.5 pr-4 text-right">Recall</th>}
                  {showF1 && <th className="py-2.5 pr-4 text-right">F1</th>}
                  <th className="py-2.5">Status</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-100 text-xs tabular-nums">
                {activeValidatedMriModels.map((v) => {
                  const genuine = hasGenuineMetrics(v.metrics);
                  const recallVal = v.metrics.recall ?? v.metrics.sensitivity;
                  return (
                    <tr key={v.id}>
                      <td className="py-3 pr-4 font-mono font-medium text-slate-900">{v.version_tag}</td>
                      <td className="py-3 pr-4 text-slate-700">MRI (Binary)</td>
                      <td className="py-3 pr-4 text-slate-700">{v.architecture.replace("->", "→")}</td>
                      {showAccuracy && (
                        <td className="py-3 pr-4 font-mono text-right text-slate-800">
                          {genuine && v.metrics.accuracy !== undefined && v.metrics.accuracy !== null
                            ? v.metrics.accuracy.toFixed(3)
                            : ""}
                        </td>
                      )}
                      {showPrecision && (
                        <td className="py-3 pr-4 font-mono text-right text-slate-800">
                          {genuine && v.metrics.precision !== undefined && v.metrics.precision !== null
                            ? v.metrics.precision.toFixed(3)
                            : ""}
                        </td>
                      )}
                      {showRecall && (
                        <td className="py-3 pr-4 font-mono text-right text-slate-800">
                          {genuine && recallVal !== undefined && recallVal !== null ? recallVal.toFixed(3) : ""}
                        </td>
                      )}
                      {showF1 && (
                        <td className="py-3 pr-4 font-mono text-right text-slate-800">
                          {genuine && v.metrics.f1_score !== undefined && v.metrics.f1_score !== null
                            ? v.metrics.f1_score.toFixed(3)
                            : ""}
                        </td>
                      )}
                      <td className="py-3 font-medium text-teal-700">
                        <span className="inline-flex items-center gap-1.5">
                          <CheckCircle2 className="w-3.5 h-3.5 text-teal-600 shrink-0" />
                          Active (MRI) / Technically Validated
                        </span>
                      </td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
        )}
        <p className="text-xs text-slate-600 bg-slate-50 border border-slate-200 rounded-lg px-3.5 py-2.5 leading-relaxed">
          <strong>Research &amp; Clinical Disclaimer:</strong> Model evaluation is exploratory; patient-level independence has not been established, and the system is not clinically validated or intended for medical diagnosis.
        </p>
      </div>
    </div>
  );
};

export const AdminTrainingPage: React.FC = () => {
  const [datasets, setDatasets] = useState<DatasetArchive[]>([]);
  const [jobs, setJobs] = useState<TrainingJob[]>([]);
  const [modelInfo, setModelInfo] = useState<PublicModelInfo | null>(null);
  const [readiness, setReadiness] = useState<SystemReadinessInfo | null>(null);
  const [auditLogs, setAuditLogs] = useState<AuditLogEntry[]>([]);
  const [zipFile, setZipFile] = useState<File | null>(null);
  const [dsName, setDsName] = useState("Kaggle Brain Tumor MRI Dataset");
  const [uploadPct, setUploadPct] = useState(0);
  const [onnxFile, setOnnxFile] = useState<File | null>(null);
  const [onnxVersion, setOnnxVersion] = useState("BrainMRICNN-v1-ONNX");
  const [onnxArch, setOnnxArch] = useState("BrainMRICNN (PyTorch -> ONNX)");
  const [onnxUploadPct, setOnnxUploadPct] = useState(0);
  const [selectedDs, setSelectedDs] = useState("");
  const [showHistory, setShowHistory] = useState(false);
  const [msg, setMsg] = useState<string | null>(null);
  const [errMsg, setErrMsg] = useState<string | null>(null);

  const formatMetricParts = (metrics: PublicModelInfo["versions"][number]["metrics"]): string[] => {
    const parts: string[] = [];
    if (metrics.accuracy !== undefined && metrics.accuracy !== null && metrics.accuracy > 0) {
      parts.push(`Acc ${metrics.accuracy.toFixed(3)}`);
    }
    if ((metrics.precision ?? 0) > 0) {
      parts.push(`Prec ${metrics.precision!.toFixed(3)}`);
    }
    const recallVal = metrics.recall ?? metrics.sensitivity ?? 0;
    if (recallVal > 0) {
      parts.push(`Recall ${recallVal.toFixed(3)}`);
    }
    if ((metrics.f1_score ?? 0) > 0) {
      parts.push(`F1 ${metrics.f1_score!.toFixed(3)}`);
    }
    return parts;
  };

  const allVersions = modelInfo?.versions ?? [];
  const primaryModels = allVersions.filter(
    (v) => !v.legacy_ct_record && (v.is_active || v.validation_passed)
  );
  const historicalModels = allVersions.filter(
    (v) => !primaryModels.some((p) => p.id === v.id)
  );

  const refresh = () => {
    apiFetch<DatasetArchive[]>("/api/admin/datasets")
      .then((d) => {
        setDatasets(d);
        const firstMri = d.find((item) => item.modality_domain === "MRI");
        if (!selectedDs && firstMri) setSelectedDs(firstMri.id);
      })
      .catch(() => {});
    apiFetch<TrainingJob[]>("/api/admin/training/jobs").then(setJobs).catch(() => {});
    apiFetch<PublicModelInfo>("/api/models/public").then(setModelInfo).catch(() => {});
    apiFetch<SystemReadinessInfo>("/api/admin/system-readiness").then(setReadiness).catch(() => {});
    apiFetch<AuditLogEntry[]>("/api/admin/audit-logs").then(setAuditLogs).catch(() => {});
  };

  useEffect(() => {
    refresh();
    const timer = setInterval(refresh, 5000);
    return () => clearInterval(timer);
  }, []);

  const uploadZipFile = async (fileToUpload: File, nameToUse: string) => {
    setMsg(null);
    setErrMsg(null);
    try {
      const fd = new FormData();
      fd.append("name", nameToUse);
      fd.append("file", fileToUpload);
      const res = await uploadWithProgress<{
        upload_type?: string;
        model?: { version_tag: string };
        inspection?: { inputShape: number[]; outputShape: number[] };
      }>("/api/admin/datasets/upload", fd, setUploadPct);
      if (res?.upload_type === "ONNX_MODEL" && res.model) {
        setMsg(
          `ONNX model ZIP extracted and validated ([${res.inspection?.inputShape.join(",")}] → [${res.inspection?.outputShape.join(",")}] CPU smoke test passed). Registered '${res.model.version_tag}' as Inactive — click 'Activate MRI Model' below to enable inference.`
        );
      } else {
        setMsg(
          "MRI dataset ZIP extracted and audited for class counts, variable dimensions, exact/near-duplicates, and CT exclusion."
        );
      }
      refresh();
    } catch (err) {
      setErrMsg((err as Error).message);
    }
  };

  const stageAndUploadTestZip = async () => {
    setMsg(null);
    setErrMsg(null);
    try {
      const token = getToken();
      const res = await fetch("/api/admin/datasets/test-zip", {
        headers: token ? { Authorization: `Bearer ${token}` } : {},
      });
      const blob = await res.blob();
      const f = new File([blob], "neuroscan_mri_ct_mixed_test.zip", { type: "application/zip" });
      await uploadZipFile(f, "Synthetic Binary MRI + Overlap + CT Rejection Audit ZIP");
    } catch (err) {
      setErrMsg((err as Error).message);
    }
  };

  const checkTrainingGate = async () => {
    setMsg(null);
    setErrMsg(null);
    try {
      await apiFetch("/api/admin/training/start", {
        method: "POST",
        body: JSON.stringify({ dataset_id: selectedDs }),
      });
    } catch (err) {
      setErrMsg((err as Error).message);
    }
  };

  const activateModel = async (id: string) => {
    setMsg(null);
    setErrMsg(null);
    try {
      await apiFetch(`/api/admin/models/${id}/activate`, { method: "POST" });
      setMsg("MRI model activated.");
      refresh();
    } catch (err) {
      setErrMsg((err as Error).message);
    }
  };

  const deactivateModels = async () => {
    await apiFetch("/api/admin/models/deactivate", { method: "POST" });
    setMsg("Active model deactivated. Inference returned to Demonstration Mode.");
    refresh();
  };

  const uploadOnnxModel = async () => {
    if (!onnxFile) return;
    setMsg(null);
    setErrMsg(null);
    try {
      const fd = new FormData();
      fd.append("file", onnxFile);
      fd.append("version_tag", onnxVersion);
      fd.append("architecture", onnxArch);
      fd.append("activate", "false");
      const res = await uploadWithProgress<{
        model: { version_tag: string };
        inspection: { inputShape: number[]; outputShape: number[]; smokeTest?: { durationMs: number } };
      }>("/api/admin/models/upload-onnx", fd, setOnnxUploadPct);
      setMsg(
        `ONNX model '${res.model.version_tag}' validated ([${res.inspection.inputShape.join(",")}] → [${res.inspection.outputShape.join(",")}] CPU smoke test passed in ${res.inspection.smokeTest?.durationMs ?? 1} ms). DEMONSTRATION_MODE stays active until you click 'Activate MRI Model' below.`
      );
      setOnnxFile(null);
      refresh();
    } catch (err) {
      setErrMsg((err as Error).message);
    }
  };

  return (
    <div className="space-y-6">
      <div>
        <h1 className="font-display text-2xl font-bold text-slate-900">
          Administrator: MRI Dataset Audit, ONNX Model Upload &amp; Registry
        </h1>
        <p className="text-sm text-slate-500 mt-0.5">
          Audits binary Brain MRI datasets (<code>NO_TUMOUR</code> vs <code>TUMOUR</code>, tracking source subtypes internally), validates uploaded ONNX models (<code>.onnx</code> / <code>.zip</code>), isolates legacy CT archives, and manages activation.
        </p>
      </div>

      {modelInfo?.banner && (
        <div className="p-4 rounded-xl bg-amber-50 border border-amber-300 text-amber-950 text-sm font-semibold">
          {modelInfo.banner}
        </div>
      )}

      {msg && (
        <div className="p-3.5 rounded-lg bg-teal-50 border border-teal-200 text-teal-900 text-sm">
          {msg}
        </div>
      )}
      {errMsg && (
        <div className="p-3.5 rounded-lg bg-red-50 border border-red-200 text-red-800 text-sm">
          {errMsg}
        </div>
      )}

      {/* 0. Host & MRI Training Feasibility */}
      {readiness && (
        <div className="bg-white rounded-xl border border-slate-200 p-6 space-y-3">
          <h2 className="font-display font-semibold text-slate-900 flex items-center gap-2">
            <Server className="w-4 h-4 text-teal-600" /> Environment &amp; MRI Training Feasibility
          </h2>
          <div className="grid grid-cols-2 sm:grid-cols-4 gap-3 text-xs">
            <div className="p-3 rounded-lg bg-slate-50 border border-slate-200">
              <span className="block text-slate-500">Compute</span>
              <span className="font-mono font-semibold text-slate-900">
                {readiness.environment.cpu_count} CPU · {readiness.environment.total_memory_mb} MB RAM · {readiness.environment.gpu_available ? "GPU" : "No GPU"}
              </span>
            </div>
            <div className="p-3 rounded-lg bg-slate-50 border border-slate-200">
              <span className="block text-slate-500">Python &amp; PyTorch</span>
              <span className="font-mono font-semibold text-slate-900">
                {readiness.environment.python_version || "N/A"} · torch={String(Boolean(readiness.environment.python_packages.torch))}
              </span>
            </div>
            <div className="p-3 rounded-lg bg-slate-50 border border-slate-200">
              <span className="block text-slate-500">MRI Datasets Audited</span>
              <span className="font-mono font-semibold text-slate-900">{readiness.mri_datasets_audited}</span>
            </div>
            <div className="p-3 rounded-lg bg-slate-50 border border-slate-200">
              <span className="block text-slate-500">Legacy CT Preserved</span>
              <span className="font-mono font-semibold text-slate-900">{readiness.legacy_ct_datasets_preserved}</span>
            </div>
          </div>
        </div>
      )}

      {/* 1. MRI Dataset ZIP Upload & Audit */}
      <div className="bg-white rounded-xl border border-slate-200 p-6 space-y-4">
        <div className="flex flex-wrap items-center justify-between gap-3">
          <h2 className="font-display font-semibold text-slate-900 flex items-center gap-2">
            <Database className="w-4 h-4 text-teal-600" /> 1. Upload &amp; Audit Brain MRI Dataset ZIP
          </h2>
          <button
            type="button"
            onClick={() => void stageAndUploadTestZip()}
            className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-lg border border-slate-300 text-xs font-medium text-slate-700 hover:bg-slate-50"
          >
            <FlaskConical className="w-3.5 h-3.5 text-teal-600" /> Run Test Binary MRI + Overlap + CT-Rejection ZIP Audit
          </button>
        </div>

        <div className="grid grid-cols-1 md:grid-cols-3 gap-3">
          <input
            value={dsName}
            onChange={(e) => setDsName(e.target.value)}
            className="border border-slate-300 rounded-lg px-3 py-2 text-sm"
            placeholder="Dataset Name"
          />
          <input
            type="file"
            accept=".zip"
            onChange={(e) => setZipFile(e.target.files?.[0] || null)}
            className="border border-slate-300 rounded-lg px-3 py-1.5 text-sm"
          />
          <button
            disabled={!zipFile}
            onClick={() => zipFile && void uploadZipFile(zipFile, dsName)}
            className="px-4 py-2 rounded-lg bg-slate-900 text-white text-sm font-medium flex items-center justify-center gap-2 disabled:opacity-50"
          >
            <Upload className="w-4 h-4" /> Upload &amp; Audit ZIP ({uploadPct}%)
          </button>
        </div>

        <div className="space-y-2.5">
          {datasets.map((d) => {
            const isLegacy = Boolean(d.legacy_ct_record || d.modality_domain === "CT_LEGACY");
            return (
              <div
                key={d.id}
                className={`p-4 rounded-lg border text-xs space-y-1.5 ${
                  isLegacy ? "border-slate-200 bg-slate-100/70" : "border-slate-200 bg-slate-50"
                }`}
              >
                <div className="flex flex-wrap justify-between gap-2 font-semibold text-sm text-slate-900">
                  <span>
                    {d.name} · {d.detected_format} {isLegacy ? "· [CT_LEGACY PRESERVED]" : "· [MRI]"}
                  </span>
                  <span
                    className={
                      isLegacy
                        ? "text-slate-600"
                        : d.is_eligible_for_mri_training
                          ? "text-teal-700"
                          : "text-red-700"
                    }
                  >
                    {isLegacy
                      ? "Preserved Legacy CT"
                      : d.is_eligible_for_mri_training
                        ? "Audited for MRI Pipeline"
                        : "Ineligible"}
                  </span>
                </div>
                {isLegacy ? (
                  <p className="font-mono tabular-nums text-slate-600">
                    Legacy Confirmed CT: {d.confirmed_ct_count ?? 0} · Legacy Rejected MRI: {d.rejected_mri_count ?? 0} · Classes: {JSON.stringify(d.class_distribution)}
                  </p>
                ) : (
                  <>
                    <p className="font-mono tabular-nums text-slate-700">
                      Confirmed MRI: {d.confirmed_mri_count ?? 0} (DICOM MR: {d.confirmed_dicom_mr_count ?? 0}, Raster: {d.unverified_raster_mri_count ?? 0}) · Rejected CT: {d.rejected_ct_count ?? 0} · Corrupted: {d.corrupted_count} · Exact SHA256 Dup: {d.duplicate_count} · Near-Dup (dHash ≤4b): {d.near_duplicate_count ?? 0} · Train/Test Overlap: {d.train_test_overlap_count ?? 0} (Exact: {d.train_test_exact_overlap_count ?? 0}, Near: {d.train_test_near_overlap_count ?? 0})
                    </p>
                    {d.dimension_summary && (
                      <p className="font-mono text-slate-600">
                        Dimensions: {d.dimension_summary.min_width}..{d.dimension_summary.max_width}w × {d.dimension_summary.min_height}..{d.dimension_summary.max_height}h ({d.dimension_summary.unique_resolution_count} unique sizes)
                      </p>
                    )}
                    <p className="text-slate-600">
                      Split Strategy:{" "}
                      <span className={`font-mono font-medium ${d.patient_level_split_available ? "text-teal-700" : "text-amber-700"}`}>
                        {d.split_strategy || "UNSPECIFIED"}
                      </span>{" "}
                      · Binary Counts: <span className="font-mono">{JSON.stringify(d.class_distribution)}</span>
                      {d.source_subtype_distribution && (
                        <> · Source Subtypes (Audit Only): <span className="font-mono">{JSON.stringify(d.source_subtype_distribution)}</span></>
                      )}
                    </p>
                  </>
                )}
                {d.split_warning && (
                  <p className="text-amber-900 bg-amber-50 border border-amber-200 rounded px-2.5 py-1.5 flex items-start gap-2">
                    <AlertTriangle className="w-3.5 h-3.5 text-amber-700 shrink-0 mt-0.5" />
                    <span>{d.split_warning}</span>
                  </p>
                )}
              </div>
            );
          })}
        </div>
      </div>

      {/* 2. Dedicated ONNX Model (.onnx / .zip) Upload Control */}
      <div className="bg-white rounded-xl border-2 border-teal-200 p-6 space-y-4">
        <div className="flex flex-wrap items-center justify-between gap-3">
          <h2 className="font-display font-semibold text-slate-900 flex items-center gap-2">
            <Upload className="w-4 h-4 text-teal-600" /> 2. Upload Trained Brain MRI ONNX Model (.onnx or .zip)
          </h2>
          <span className="text-xs font-mono text-teal-700 bg-teal-50 border border-teal-200 px-2.5 py-1 rounded">
            Endpoint: POST /api/admin/models/upload-onnx
          </span>
        </div>

        <p className="text-xs text-slate-700 leading-relaxed">
          Use this control to upload a trained ONNX checkpoint (<code>neuroscan_mri_model.zip</code> containing strictly one <code>.onnx</code> file, or a standalone <code>.onnx</code> file). Do <strong>not</strong> use Section 1 (Dataset ZIP uploader) for model archives.
        </p>

        <div className="grid grid-cols-1 md:grid-cols-4 gap-3 items-end">
          <label className="block space-y-1">
            <span className="text-xs font-medium text-slate-700">Version Tag</span>
            <input
              value={onnxVersion}
              onChange={(e) => setOnnxVersion(e.target.value)}
              className="w-full border border-slate-300 rounded-lg px-3 py-2 text-xs bg-white"
              placeholder="BrainMRICNN-ONNX-2026-11-18"
            />
          </label>
          <label className="block space-y-1">
            <span className="text-xs font-medium text-slate-700">Architecture</span>
            <input
              value={onnxArch}
              onChange={(e) => setOnnxArch(e.target.value)}
              className="w-full border border-slate-300 rounded-lg px-3 py-2 text-xs bg-white"
              placeholder="BrainMRICNN (PyTorch -> ONNX)"
            />
          </label>
          <label className="block space-y-1">
            <span className="text-xs font-medium text-slate-700">ONNX Model / ZIP File</span>
            <input
              type="file"
              accept=".onnx,.zip"
              onChange={(e) => setOnnxFile(e.target.files?.[0] || null)}
              className="w-full border border-slate-300 rounded-lg px-3 py-1.5 text-xs bg-white"
            />
          </label>
          <button
            type="button"
            disabled={!onnxFile}
            onClick={() => void uploadOnnxModel()}
            className="px-4 py-2 rounded-lg bg-teal-700 text-white text-xs font-semibold hover:bg-teal-800 disabled:opacity-50 flex items-center justify-center gap-2"
          >
            <Upload className="w-3.5 h-3.5" /> Upload ONNX Model / ZIP ({onnxUploadPct}%)
          </button>
        </div>

        <p className="text-[11px] text-slate-500">
          Validates tensor contract (<code>[1, 3, 224, 224]</code> → <code>[1, 2]</code>, PIL RGB + direct bilinear <code>Resize((224, 224))</code>, no letterboxing) and executes a CPU smoke test before registering. Uploaded models remain <strong>Inactive</strong> (<code>DEMONSTRATION_MODE</code>) until you explicitly click <em>Activate MRI Model</em> below.
        </p>
      </div>

      {/* 3. MRI CNN Training Gate & Model Registry */}
      <div className="bg-white rounded-xl border border-slate-200 p-6 space-y-4">
        <div className="flex flex-wrap items-center justify-between gap-3">
          <h2 className="font-display font-semibold text-slate-900 flex items-center gap-2">
            <Cpu className="w-4 h-4 text-teal-600" /> 3. MRI CNN Training Gate &amp; Registered Models
          </h2>
          {modelInfo?.model_configured && (
            <button
              onClick={() => void deactivateModels()}
              className="px-3 py-1.5 rounded-lg border border-slate-300 text-xs font-medium text-slate-700 hover:bg-slate-50"
            >
              Return to Demonstration Mode
            </button>
          )}
        </div>

        <p className="text-xs text-slate-600">
          Training is intentionally gated until the Kaggle Brain MRI dataset is audited via <code>scripts/cnn/prepare_mri_manifest.py</code> and executed via <code>scripts/cnn/train_mri_cnn.py</code> (`NO_TUMOUR` vs `TUMOUR`). No synthetic or fabricated MRI weights are created in the browser server.
        </p>

        <div className="grid grid-cols-1 md:grid-cols-2 gap-3">
          <select
            value={selectedDs}
            onChange={(e) => setSelectedDs(e.target.value)}
            className="border border-slate-300 rounded-lg px-3 py-2 text-sm bg-white"
          >
            <option value="">Select audited MRI dataset...</option>
            {datasets
              .filter((d) => d.modality_domain === "MRI" && d.is_eligible_for_mri_training)
              .map((d) => (
                <option key={d.id} value={d.id}>
                  {d.name} ({d.confirmed_mri_count ?? 0} MRI samples)
                </option>
              ))}
          </select>
          <button
            disabled={!selectedDs}
            onClick={() => void checkTrainingGate()}
            className="px-4 py-2 rounded-lg bg-teal-600 text-white text-sm font-medium hover:bg-teal-700 disabled:opacity-50"
          >
            Verify MRI CNN Training Gate
          </button>
        </div>

        <div className="space-y-2 pt-2">
          <h3 className="text-sm font-semibold text-slate-900">Active &amp; Validated MRI Model</h3>
          {primaryModels.length === 0 ? (
            <p className="text-xs text-amber-800 bg-amber-50 border border-amber-200 rounded-lg px-3.5 py-2.5">
              No active or validated MRI model is currently available. Upload and validate an ONNX model above, or inspect Model History / Technical Details below.
            </p>
          ) : (
            primaryModels.map((v) => {
              const metricParts = formatMetricParts(v.metrics);
              return (
                <div
                  key={v.id}
                  className={`p-3.5 border rounded-lg text-xs space-y-1.5 ${
                    v.is_active && !v.validation_passed
                      ? "border-red-300 bg-red-50/50"
                      : v.is_active
                        ? "border-teal-200 bg-teal-50/30"
                        : "border-slate-200"
                  }`}
                >
                  <div className="flex flex-wrap justify-between items-center gap-3">
                    <span className="font-mono tabular-nums text-slate-800">
                      {v.version_tag} · MRI (Binary)
                      {metricParts.length > 0 ? ` · ${metricParts.join(" · ")}` : ""}
                    </span>
                    <div className="flex items-center gap-3">
                      <span className="inline-flex items-center gap-1 text-slate-700">
                        {v.validation_passed ? (
                          <>
                            <CheckCircle2 className="w-4 h-4 text-teal-600" /> Validated
                          </>
                        ) : (
                          <>
                            <XCircle className="w-4 h-4 text-red-600" />{" "}
                            <span className="font-semibold text-red-700">Gate Failed</span>
                          </>
                        )}
                      </span>
                      {v.validation_passed && !v.is_active && (
                        <button
                          onClick={() => void activateModel(v.id)}
                          className="px-3 py-1.5 rounded-md bg-slate-900 text-white font-medium hover:bg-slate-800"
                        >
                          Activate MRI Model
                        </button>
                      )}
                      {v.is_active && (
                        <span className="font-semibold text-teal-700">Active (MRI)</span>
                      )}
                    </div>
                  </div>
                  {v.split_warning && <p className="text-amber-800">{v.split_warning}</p>}
                </div>
              );
            })
          )}
        </div>

        {(historicalModels.length > 0 || jobs.length > 0) && (
          <div className="pt-2 border-t border-slate-200">
            <button
              type="button"
              aria-expanded={showHistory}
              onClick={() => setShowHistory((prev) => !prev)}
              className="w-full flex items-center justify-between py-2 text-left text-xs font-semibold text-slate-700 hover:text-slate-900"
            >
              <span className="inline-flex items-center gap-1.5">
                {showHistory ? (
                  <ChevronDown className="w-4 h-4 text-slate-500" />
                ) : (
                  <ChevronRight className="w-4 h-4 text-slate-500" />
                )}
                Model History / Technical Details
              </span>
              <span className="font-mono text-slate-500">
                {historicalModels.length} archived / legacy record(s)
                {jobs.length > 0 ? ` · ${jobs.length} training job(s)` : ""}
              </span>
            </button>

            {showHistory && (
              <div className="mt-2 space-y-3">
                {historicalModels.length > 0 && (
                  <div className="space-y-2">
                    {historicalModels.map((v) => {
                      const metricParts = formatMetricParts(v.metrics);
                      return (
                        <div
                          key={v.id}
                          className={`p-3.5 border border-slate-200 rounded-lg text-xs space-y-1.5 ${
                            v.legacy_ct_record ? "bg-slate-100/80 opacity-85" : "bg-slate-50"
                          }`}
                        >
                          <div className="flex flex-wrap justify-between items-center gap-3">
                            <span className="font-mono tabular-nums text-slate-800">
                              {v.version_tag} · {v.legacy_ct_record ? "CT_LEGACY (Quarantined)" : "MRI (Binary)"}
                              {metricParts.length > 0 ? ` · ${metricParts.join(" · ")}` : ""}
                            </span>
                            <div className="flex items-center gap-3">
                              <span className="inline-flex items-center gap-1 text-slate-700">
                                {v.validation_passed ? (
                                  <>
                                    <CheckCircle2 className="w-4 h-4 text-teal-600" /> Validated
                                  </>
                                ) : (
                                  <>
                                    <XCircle className="w-4 h-4 text-red-600" /> Gate Failed
                                  </>
                                )}
                              </span>
                              {!v.legacy_ct_record && v.validation_passed && !v.is_active && (
                                <button
                                  onClick={() => void activateModel(v.id)}
                                  className="px-3 py-1.5 rounded-md bg-slate-900 text-white font-medium hover:bg-slate-800"
                                >
                                  Activate MRI Model
                                </button>
                              )}
                            </div>
                          </div>
                          <p className="font-mono text-[11px] text-slate-500">
                            ID: {v.id} · Backend: {v.backend_type} · Split: {v.split_strategy || "LEGACY_RECORD"}
                          </p>
                          {v.split_warning && <p className="text-amber-800">{v.split_warning}</p>}
                        </div>
                      );
                    })}
                  </div>
                )}

                {jobs.length > 0 && (
                  <div className="space-y-1.5 pt-1">
                    <h4 className="text-xs font-semibold text-slate-600 uppercase font-mono">
                      Historical Training Jobs ({jobs.length})
                    </h4>
                    {jobs.slice(0, 4).map((j) => (
                      <div
                        key={j.id}
                        className="p-2.5 rounded border border-slate-200 text-xs font-mono text-slate-600 flex justify-between"
                      >
                        <span>
                          {j.architecture} ({j.modality_domain || "CT_LEGACY"})
                        </span>
                        <span>{j.status}</span>
                      </div>
                    ))}
                  </div>
                )}
              </div>
            )}
          </div>
        )}
      </div>

      {/* 3. Audit Log */}
      <div className="bg-white rounded-xl border border-slate-200 p-6 space-y-3">
        <h2 className="font-display font-semibold text-slate-900 text-base">Security &amp; Workflow Audit Log</h2>
        <div className="overflow-x-auto max-h-64 overflow-y-auto">
          <table className="w-full text-xs text-left">
            <thead className="border-b border-slate-200 font-mono uppercase text-slate-500">
              <tr>
                <th className="py-2 pr-4">Timestamp</th>
                <th className="py-2 pr-4">Action</th>
                <th className="py-2 pr-4">Resource</th>
                <th className="py-2">Details</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-100 font-mono tabular-nums">
              {auditLogs.slice(0, 25).map((log) => (
                <tr key={log.id}>
                  <td className="py-2 pr-4 text-slate-500">{log.created_at.slice(0, 19).replace("T", " ")}</td>
                  <td className="py-2 pr-4 text-slate-900">{log.action}</td>
                  <td className="py-2 pr-4 text-slate-600">{log.resource_type || "-"}</td>
                  <td className="py-2 text-slate-600 truncate max-w-xs">{log.details || "-"}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </div>
    </div>
  );
};
