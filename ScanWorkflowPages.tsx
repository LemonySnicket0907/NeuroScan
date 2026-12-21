import React, { useEffect, useState } from "react";
import { Link, useNavigate, useSearchParams } from "react-router-dom";
import {
  AlertCircle,
  AlertTriangle,
  Eye,
  FileDown,
  FlaskConical,
  Play,
  Trash2,
  UploadCloud,
} from "lucide-react";
import { apiFetch, getToken, uploadWithProgress } from "../api";
import { CTViewer } from "../components/CTViewer";
import { MRIViewer } from "../components/MRIViewer";
import type { PublicModelInfo, ScanStudy } from "../types";

export const DashboardPage: React.FC = () => {
  const [studies, setStudies] = useState<ScanStudy[]>([]);
  const [modelInfo, setModelInfo] = useState<PublicModelInfo | null>(null);
  const [loading, setLoading] = useState(true);

  useEffect(() => {
    apiFetch<ScanStudy[]>("/api/scans")
      .then(setStudies)
      .catch(() => {})
      .finally(() => setLoading(false));
    apiFetch<PublicModelInfo>("/api/models/public").then(setModelInfo).catch(() => {});
  }, []);

  const analyzed = studies.filter((s) => s.processing_status === "ANALYZED").length;
  const demo = studies.filter((s) => s.processing_status === "DEMONSTRATION_MODE").length;

  return (
    <div className="space-y-6">
      {modelInfo?.banner && (
        <div className="p-4 rounded-xl bg-amber-50 border border-amber-300 text-amber-950 flex items-start gap-3">
          <AlertCircle className="w-5 h-5 text-amber-700 shrink-0 mt-0.5" />
          <div className="text-sm space-y-0.5">
            <p className="font-bold">{modelInfo.banner}</p>
            <p className="text-xs">
              Brain MRI JPG/JPEG/PNG/DICOM/ZIP ingestion, interactive MRI viewing, dataset auditing, and PDF export are active. AI predictions remain withheld until a genuinely trained binary MRI CNN (`TUMOUR` vs `NO_TUMOUR`) is connected.
            </p>
          </div>
        </div>
      )}

      <div className="flex flex-wrap justify-between items-center gap-4">
        <div>
          <h1 className="font-display text-2xl font-bold text-slate-900">Researcher Dashboard</h1>
          <p className="text-sm text-slate-500">Overview of encrypted Brain MRI studies and validation states</p>
        </div>
        <Link
          to="/upload"
          className="px-4 py-2 rounded-lg bg-teal-600 text-white text-sm font-medium hover:bg-teal-700 transition-colors whitespace-nowrap"
        >
          Upload Brain MRI Scan
        </Link>
      </div>

      <div className="grid grid-cols-1 md:grid-cols-3 gap-4">
        <div className="bg-white p-5 rounded-xl border border-slate-200">
          <span className="text-xs font-mono uppercase tracking-wider text-slate-500">Total Studies</span>
          <p className="text-3xl font-mono font-bold tabular-nums text-slate-900 mt-1.5">{studies.length}</p>
        </div>
        <div className="bg-white p-5 rounded-xl border border-slate-200">
          <span className="text-xs font-mono uppercase tracking-wider text-slate-500">AI Analyzed (Active Weights)</span>
          <p className="text-3xl font-mono font-bold tabular-nums text-teal-700 mt-1.5">{analyzed}</p>
        </div>
        <div className="bg-white p-5 rounded-xl border border-slate-200">
          <span className="text-xs font-mono uppercase tracking-wider text-slate-500">Demonstration Mode</span>
          <p className="text-3xl font-mono font-bold tabular-nums text-amber-700 mt-1.5">{demo}</p>
        </div>
      </div>

      <div className="bg-white rounded-xl border border-slate-200 p-6">
        <div className="flex items-center justify-between mb-4">
          <h2 className="font-display font-semibold text-slate-900">Recent Brain MRI Studies</h2>
          <Link to="/history" className="text-xs font-medium text-teal-700 hover:underline">
            View Full History
          </Link>
        </div>

        {loading ? (
          <p className="text-sm text-slate-500">Loading studies...</p>
        ) : studies.length === 0 ? (
          <div className="py-6 text-sm text-slate-500 space-y-3">
            <p>No MRI studies uploaded yet. Upload a DICOM MR series, PNG/JPG/JPEG images, or a ZIP archive to begin.</p>
            <Link
              to="/upload"
              className="inline-block px-4 py-2 rounded-lg border border-slate-300 text-slate-800 font-medium hover:bg-slate-50"
            >
              Upload First MRI Study
            </Link>
          </div>
        ) : (
          <div className="divide-y divide-slate-200">
            {studies.slice(0, 6).map((s) => (
              <div key={s.id} className="py-3.5 flex flex-wrap justify-between items-center gap-3 text-sm">
                <div>
                  <span className="font-medium text-slate-900">{s.study_label}</span>
                  <p className="text-xs text-slate-500 font-mono tabular-nums mt-0.5">
                    {s.num_slices} slice(s) · {s.modality} · {s.source_format} ·{" "}
                    {s.legacy_ct
                      ? "Legacy CT Archive"
                      : s.dicom_metadata_present
                        ? "DICOM MR Metadata"
                        : "Raster (No DICOM Metadata)"}{" "}
                    · {s.processing_status}
                  </p>
                </div>
                <div className="flex items-center gap-4">
                  <Link to={`/analysis?study=${s.id}`} className="text-xs font-medium text-slate-600 hover:text-slate-900">
                    Analyze
                  </Link>
                  <Link to={`/results?study=${s.id}`} className="text-xs font-medium text-teal-700 hover:underline">
                    Open Viewer
                  </Link>
                </div>
              </div>
            ))}
          </div>
        )}
      </div>
    </div>
  );
};

export const UploadScanPage: React.FC = () => {
  const [files, setFiles] = useState<File[]>([]);
  const [studyLabel, setStudyLabel] = useState("Brain MRI Study");
  const [consent, setConsent] = useState(true);
  const [progress, setProgress] = useState(0);
  const [uploading, setUploading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [previews, setPreviews] = useState<string[]>([]);
  const [stagingPhantom, setStagingPhantom] = useState(false);
  const navigate = useNavigate();

  const handleSelect = (selected: FileList | File[] | null) => {
    if (!selected) return;
    const arr = Array.isArray(selected) ? selected : Array.from(selected);
    setFiles(arr);
    setError(null);
    const urls = arr
      .filter((f) => /\.(png|jpe?g)$/i.test(f.name))
      .slice(0, 6)
      .map((f) => URL.createObjectURL(f));
    setPreviews(urls);
  };

  const stagePhantomDicom = async (mode: "MRI_NORMAL" | "MRI_LESION" | "CT_REJECT_TEST") => {
    setStagingPhantom(true);
    setError(null);
    try {
      const token = getToken();
      const headers: Record<string, string> = token ? { Authorization: `Bearer ${token}` } : {};

      if (mode === "CT_REJECT_TEST") {
        const res = await fetch("/api/test-phantoms/dicom?modality=CT&slice=0", { headers });
        const blob = await res.blob();
        const file = new File([blob], "test_brain_ct_reject_guardrail.dcm", { type: "application/dicom" });
        setStudyLabel("CT Rejection Guardrail Test");
        handleSelect([file]);
      } else {
        const variant = mode === "MRI_LESION" ? "lesion" : "normal";
        const staged: File[] = [];
        for (let s = 0; s < 3; s++) {
          const res = await fetch(`/api/test-phantoms/dicom?modality=MR&variant=${variant}&slice=${s}`, { headers });
          const blob = await res.blob();
          staged.push(new File([blob], `phantom_mri_${variant}_slice_${s + 1}.dcm`, { type: "application/dicom" }));
        }
        setStudyLabel(
          mode === "MRI_LESION"
            ? "Synthetic Brain MRI Phantom (Focal Hyperintensity)"
            : "Synthetic Brain MRI Phantom (Normal)"
        );
        handleSelect(staged);
      }
    } catch (err) {
      setError((err as Error).message);
    } finally {
      setStagingPhantom(false);
    }
  };

  const handleUpload = async () => {
    if (!files.length) return;
    setUploading(true);
    setError(null);
    try {
      const fd = new FormData();
      fd.append("study_label", studyLabel);
      fd.append("consent_confirmed", String(consent));
      files.forEach((f) => fd.append("files", f));
      const res = await uploadWithProgress<{ study_id: string }>("/api/scans/upload", fd, setProgress);
      navigate(`/analysis?study=${res.study_id}`);
    } catch (err) {
      setError((err as Error).message);
    } finally {
      setUploading(false);
    }
  };

  return (
    <div className="max-w-3xl mx-auto space-y-6">
      <div className="bg-white rounded-xl border border-slate-200 p-6 space-y-5">
        <div>
          <h1 className="font-display text-2xl font-bold text-slate-900">Upload Brain MRI Scan</h1>
          <p className="text-sm text-slate-600 mt-1">
            Accepts single or multi-slice Brain MRI studies in DICOM (.dcm, Modality = MR), PNG, JPG/JPEG (variable dimensions), or .zip archives. CT scans and non-radiological color photos are strictly rejected.
          </p>
        </div>

        <div>
          <label className="block text-xs font-medium text-slate-700 mb-1">Study Label</label>
          <input
            value={studyLabel}
            onChange={(e) => setStudyLabel(e.target.value)}
            className="w-full border border-slate-300 rounded-lg px-3 py-2 text-sm focus:outline-none focus:ring-2 focus:ring-teal-500"
          />
        </div>

        <label
          onDragOver={(e) => e.preventDefault()}
          onDrop={(e) => {
            e.preventDefault();
            handleSelect(e.dataTransfer.files);
          }}
          className="block border-2 border-dashed border-slate-300 hover:border-teal-500 rounded-xl p-8 text-center cursor-pointer hover:bg-slate-50 transition-colors"
        >
          <UploadCloud className="w-9 h-9 text-teal-600 mx-auto mb-2" />
          <p className="font-medium text-slate-900 text-sm">
            Drag and drop MRI DICOM slices, PNG/JPG images, or a .zip archive here
          </p>
          <p className="text-xs text-slate-500 mt-1">
            Supports variable image dimensions; PNG/JPG uploads are clearly marked as raster images without DICOM metadata
          </p>
          <input
            type="file"
            multiple
            accept=".dcm,.png,.jpg,.jpeg,.zip"
            onChange={(e) => handleSelect(e.target.files)}
            className="hidden"
          />
        </label>

        {files.length > 0 && (
          <div className="space-y-2 p-3.5 rounded-lg bg-slate-50 border border-slate-200">
            <p className="text-xs font-mono text-slate-700">
              {files.length} file(s) staged: {files.map((f) => f.name).join(", ")}
            </p>
            {previews.length > 0 && (
              <div className="flex gap-2 overflow-x-auto pt-1">
                {previews.map((u, i) => (
                  <img
                    key={i}
                    src={u}
                    alt={`Staged MRI slice ${i + 1}`}
                    referrerPolicy="no-referrer"
                    className="w-20 h-20 object-contain rounded border border-slate-300 bg-black"
                  />
                ))}
              </div>
            )}
          </div>
        )}

        <label className="flex items-start gap-2.5 text-xs text-slate-600">
          <input
            type="checkbox"
            checked={consent}
            onChange={(e) => setConsent(e.target.checked)}
            className="mt-0.5 accent-teal-600"
          />
          <span>
            I confirm these images are authorized or de-identified educational/research MRI data and understand this prototype is NOT a medical diagnosis.
          </span>
        </label>

        {uploading && (
          <div className="w-full bg-slate-200 rounded-full h-2 overflow-hidden">
            <div className="bg-teal-600 h-2 transition-all" style={{ width: `${progress}%` }} />
          </div>
        )}

        {error && (
          <div className="p-3.5 rounded-lg bg-red-50 border border-red-200 text-red-800 text-sm flex gap-2.5">
            <AlertCircle className="w-5 h-5 text-red-600 shrink-0 mt-0.5" />
            <span>{error}</span>
          </div>
        )}

        <button
          disabled={!files.length || !consent || uploading}
          onClick={handleUpload}
          className="w-full py-2.5 rounded-lg bg-teal-600 text-white text-sm font-medium hover:bg-teal-700 transition-colors disabled:opacity-50"
        >
          {uploading ? `Validating & Encrypting (${progress}%)...` : "Validate MRI Modality & Upload Study"}
        </button>
      </div>

      {/* Built-in DICOM Verification Phantoms */}
      <div className="bg-white rounded-xl border border-slate-200 p-6 space-y-3">
        <div className="flex items-center gap-2 text-slate-900">
          <FlaskConical className="w-4 h-4 text-teal-600" />
          <h2 className="font-display font-semibold text-sm">
            DICOM Parser &amp; Modality Guardrail Test Phantoms
          </h2>
        </div>
        <p className="text-xs text-slate-600 leading-relaxed">
          Stage a synthetic DICOM Part 10 Brain MRI phantom to test MRI signal viewing and PHI anonymization, or stage a CT phantom to verify the strict CT rejection guardrail.
        </p>
        <div className="flex flex-wrap gap-2.5 pt-1">
          <button
            type="button"
            disabled={stagingPhantom}
            onClick={() => void stagePhantomDicom("MRI_NORMAL")}
            className="px-3 py-1.5 rounded-lg border border-slate-300 text-xs font-medium text-slate-700 hover:bg-slate-50"
          >
            Stage Normal MRI Phantom (3 DICOMs)
          </button>
          <button
            type="button"
            disabled={stagingPhantom}
            onClick={() => void stagePhantomDicom("MRI_LESION")}
            className="px-3 py-1.5 rounded-lg border border-slate-300 text-xs font-medium text-slate-700 hover:bg-slate-50"
          >
            Stage Hyperintense Lesion MRI Phantom (3 DICOMs)
          </button>
          <button
            type="button"
            disabled={stagingPhantom}
            onClick={() => void stagePhantomDicom("CT_REJECT_TEST")}
            className="px-3 py-1.5 rounded-lg border border-red-200 bg-red-50 text-xs font-medium text-red-700 hover:bg-red-100"
          >
            Stage CT DICOM (Test Rejection Guardrail)
          </button>
        </div>
      </div>
    </div>
  );
};

export const AnalysisPage: React.FC = () => {
  const [params] = useSearchParams();
  const [studies, setStudies] = useState<ScanStudy[]>([]);
  const [modelInfo, setModelInfo] = useState<PublicModelInfo | null>(null);
  const [selectedId, setSelectedId] = useState(params.get("study") || "");
  const [running, setRunning] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const navigate = useNavigate();

  useEffect(() => {
    apiFetch<ScanStudy[]>("/api/scans")
      .then((list) => {
        setStudies(list);
        if (!selectedId && list.length) setSelectedId(list[0].id);
      })
      .catch(() => {});
    apiFetch<PublicModelInfo>("/api/models/public").then(setModelInfo).catch(() => {});
  }, [selectedId]);

  const runAnalysis = async () => {
    if (!selectedId) return;
    setRunning(true);
    setError(null);
    try {
      await apiFetch(`/api/scans/${selectedId}/analyze`, { method: "POST" });
      navigate(`/results?study=${selectedId}`);
    } catch (err) {
      setError((err as Error).message);
    } finally {
      setRunning(false);
    }
  };

  return (
    <div className="max-w-2xl mx-auto bg-white rounded-xl border border-slate-200 p-6 space-y-4">
      <h1 className="font-display text-2xl font-bold text-slate-900">MRI AI Analysis Pipeline</h1>
      {modelInfo?.banner && (
        <div className="p-3.5 rounded-lg bg-amber-50 border border-amber-300 text-amber-950 text-xs font-semibold">
          {modelInfo.banner} — Running analysis prepares the MRI study viewer and PDF research summary without fabricating predictions or Grad-CAM heatmaps.
        </div>
      )}
      <p className="text-sm text-slate-600">
        Select an uploaded Brain MRI study to execute MRI intensity preprocessing and binary CNN inference (`TUMOUR` vs `NO_TUMOUR`, or Demonstration Mode if no trained MRI weights are active).
      </p>

      {studies.length === 0 ? (
        <div className="text-sm text-slate-500">
          No MRI studies available.{" "}
          <Link to="/upload" className="text-teal-700 font-medium hover:underline">
            Upload an MRI study first
          </Link>
          .
        </div>
      ) : (
        <>
          <select
            value={selectedId}
            onChange={(e) => setSelectedId(e.target.value)}
            className="w-full border border-slate-300 rounded-lg px-3 py-2.5 text-sm bg-white"
          >
            {studies.map((s) => (
              <option key={s.id} value={s.id}>
                {s.study_label} ({s.num_slices} slice(s) · {s.modality} · {s.processing_status})
              </option>
            ))}
          </select>

          {error && (
            <div className="p-3 rounded-lg bg-red-50 border border-red-200 text-red-700 text-sm">
              {error}
            </div>
          )}

          <button
            disabled={!selectedId || running}
            onClick={runAnalysis}
            className="w-full py-2.5 rounded-lg bg-teal-600 text-white text-sm font-medium hover:bg-teal-700 flex items-center justify-center gap-2 disabled:opacity-50"
          >
            <Play className="w-4 h-4" />
            {running ? "Running MRI Pipeline..." : "Run Brain MRI Analysis"}
          </button>
        </>
      )}
    </div>
  );
};

export const ResultsPage: React.FC = () => {
  const [params] = useSearchParams();
  const [study, setStudy] = useState<ScanStudy | null>(null);
  const [studies, setStudies] = useState<ScanStudy[]>([]);
  const studyId = params.get("study") || studies[0]?.id;

  useEffect(() => {
    apiFetch<ScanStudy[]>("/api/scans").then(setStudies).catch(() => {});
  }, []);

  useEffect(() => {
    if (studyId) {
      apiFetch<ScanStudy>(`/api/scans/${studyId}`).then(setStudy).catch(() => {});
    }
  }, [studyId]);

  const downloadPdf = async () => {
    if (!study) return;
    const token = getToken();
    const res = await fetch(`/api/scans/${study.id}/report.pdf`, {
      headers: token ? { Authorization: `Bearer ${token}` } : {},
    });
    const blob = await res.blob();
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = `NeuroScan_MRI_Report_${study.id.slice(0, 8)}.pdf`;
    a.click();
    URL.revokeObjectURL(url);
  };

  if (!study) {
    return (
      <div className="bg-white p-6 rounded-xl border border-slate-200 text-sm text-slate-600">
        No study selected.{" "}
        <Link to="/upload" className="text-teal-700 font-medium hover:underline">
          Upload a Brain MRI study
        </Link>{" "}
        to view results.
      </div>
    );
  }

  const isLegacyCt = Boolean(study.legacy_ct || study.modality === "CT" || study.modality === "CT_LEGACY");

  return (
    <div className="space-y-6">
      <div className="p-3.5 rounded-xl bg-slate-900 text-slate-100 text-xs flex items-start gap-2.5">
        <AlertTriangle className="w-4 h-4 text-amber-400 shrink-0 mt-0.5" />
        <span>
          <strong>Educational &amp; Research Demonstration — Not a Medical Diagnosis.</strong> Real brain scans must always be interpreted by a qualified radiologist or doctor. Experimental AI models are not clinically validated and can make mistakes.
        </span>
      </div>

      {!study.model_configured && (
        <div className="p-4 rounded-xl bg-amber-50 border border-amber-300 text-amber-950 flex items-start gap-3">
          <AlertCircle className="w-5 h-5 text-amber-700 shrink-0 mt-0.5" />
          <div className="text-sm space-y-1">
            <p className="font-bold">AI MODEL NOT CONFIGURED – DEMONSTRATION MODE</p>
            <p>
              {study.analysis_summary?.message ||
                "No genuinely trained Brain MRI CNN weights are active. Interactive MRI viewing, PHI anonymization, and PDF reporting remain active without fabricating predictions or Grad-CAM maps."}
            </p>
          </div>
        </div>
      )}

      <div className="flex flex-wrap justify-between items-center gap-3">
        <div>
          <h1 className="font-display text-2xl font-bold text-slate-900">{study.study_label}</h1>
          <p className="text-xs font-mono text-slate-500 mt-0.5">
            Scan ID {study.id} · {study.num_slices} slice(s) · {study.modality} ({study.source_format}) · {study.processing_status}
          </p>
        </div>
        <button
          onClick={downloadPdf}
          className="inline-flex items-center gap-2 px-4 py-2 rounded-lg bg-slate-900 text-white text-sm font-medium hover:bg-slate-800 transition-colors"
        >
          <FileDown className="w-4 h-4" /> Download PDF Report
        </button>
      </div>

      {/* A & B: Scan Details + Individual AI Findings */}
      <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
        <div className="bg-white p-5 rounded-xl border border-slate-200 space-y-2.5 text-sm">
          <h2 className="font-display font-semibold text-slate-900 text-base pb-2 border-b border-slate-200">
            A. Scan Details &amp; Provenance
          </h2>
          <div className="grid grid-cols-2 gap-y-2 text-xs">
            <span className="text-slate-500">Modality</span>
            <span className="font-mono text-slate-900">{study.modality} ({study.source_format})</span>
            <span className="text-slate-500">Metadata Provenance</span>
            <span className="font-mono text-slate-900">
              {isLegacyCt
                ? study.hu_calibrated
                  ? "Legacy CT (HU Calibrated)"
                  : "Legacy CT Raster"
                : study.dicom_metadata_present
                  ? `DICOM MR (${study.mri_sequence || "MR"})`
                  : "Raster PNG/JPG (No DICOM Metadata)"}
            </span>
            <span className="text-slate-500">Slices</span>
            <span className="font-mono tabular-nums text-slate-900">{study.num_slices}</span>
            <span className="text-slate-500">Anonymized Patient Ref</span>
            <span className="font-mono text-slate-900">
              {String(study.anonymized_metadata?.AnonymizedPatientRef || "De-identified / Raster")}
            </span>
            <span className="text-slate-500">Model Version</span>
            <span className="font-mono text-slate-900">{study.model_version || "Not Configured"}</span>
          </div>
        </div>

        <div className="bg-white p-5 rounded-xl border border-slate-200 space-y-2.5 text-sm">
          <h2 className="font-display font-semibold text-slate-900 text-base pb-2 border-b border-slate-200">
            B. Individual Scan AI Classification
          </h2>
          {study.model_configured ? (
            <div className="space-y-2.5 text-xs">
              <div className="grid grid-cols-2 gap-y-2">
                <span className="text-slate-500">Binary Prediction</span>
                <span className="font-semibold font-mono text-teal-700">
                  {study.binary_classification || study.predicted_category}
                </span>
                <span className="text-slate-500">Confidence</span>
                <span className="font-mono tabular-nums text-slate-900">
                  {study.confidence !== null ? `${(study.confidence * 100).toFixed(1)}%` : "N/A"}
                </span>
                <span className="text-slate-500">Uncertainty (Entropy)</span>
                <span className="font-mono tabular-nums text-slate-900">{study.uncertainty ?? "N/A"}</span>
                {study.class_probabilities && (
                  <>
                    <span className="text-slate-500">P(NO_TUMOUR)</span>
                    <span className="font-mono tabular-nums text-slate-900">
                      {(Number(study.class_probabilities.NO_TUMOUR ?? 0) * 100).toFixed(1)}%
                    </span>
                    <span className="text-slate-500">P(TUMOUR)</span>
                    <span className="font-mono tabular-nums text-slate-900">
                      {(Number(study.class_probabilities.TUMOUR ?? 0) * 100).toFixed(1)}%
                    </span>
                  </>
                )}
              </div>
              <p className="text-amber-800 bg-amber-50 border border-amber-200 rounded px-2.5 py-1.5">
                Educational prototype inference only — not a clinical diagnosis. Grad-CAM spatial heatmaps are not generated by this ONNX classification checkpoint.
              </p>
            </div>
          ) : (
            <p className="text-xs text-amber-800 leading-relaxed">
              Prediction withheld: AI MODEL NOT CONFIGURED – DEMONSTRATION MODE. No binary predictions (`TUMOUR` / `NO_TUMOUR`), confidence scores, or Grad-CAM overlays are fabricated when active trained MRI weights are absent.
            </p>
          )}
        </div>
      </div>

      {/* C: Interactive Viewer (Strictly separated MRI vs Legacy CT) */}
      <div className="space-y-2">
        <h2 className="font-display font-semibold text-slate-900 text-base">
          {isLegacyCt
            ? "C. Legacy CT Slice Viewer (Quarantined Historical Record)"
            : "C. Interactive Brain MRI Viewer & Signal Inspector"}
        </h2>
        {isLegacyCt ? <CTViewer study={study} /> : <MRIViewer study={study} />}
      </div>
    </div>
  );
};

export const HistoryPage: React.FC = () => {
  const [studies, setStudies] = useState<ScanStudy[]>([]);
  const load = () => apiFetch<ScanStudy[]>("/api/scans").then(setStudies).catch(() => {});

  useEffect(() => {
    load();
  }, []);

  const handleDelete = async (id: string) => {
    await apiFetch(`/api/scans/${id}`, { method: "DELETE" });
    load();
  };

  return (
    <div className="bg-white rounded-xl border border-slate-200 p-6 space-y-4">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <h1 className="font-display text-2xl font-bold text-slate-900">Scan History</h1>
        <Link
          to="/upload"
          className="px-3.5 py-2 rounded-lg bg-teal-600 text-white text-xs font-medium hover:bg-teal-700"
        >
          Upload MRI Scan
        </Link>
      </div>

      {studies.length === 0 ? (
        <p className="text-sm text-slate-500">No studies recorded yet.</p>
      ) : (
        <div className="overflow-x-auto">
          <table className="w-full text-sm text-left">
            <thead className="border-b border-slate-200 text-xs font-mono uppercase text-slate-500">
              <tr>
                <th className="py-3 pr-4">Study</th>
                <th className="py-3 pr-4">Modality</th>
                <th className="py-3 pr-4 text-right">Slices</th>
                <th className="py-3 pr-4">Format</th>
                <th className="py-3 pr-4">Status</th>
                <th className="py-3 pr-4">AI Output</th>
                <th className="py-3 text-right">Actions</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-100">
              {studies.map((s) => (
                <tr key={s.id} className="hover:bg-slate-50">
                  <td className="py-3 pr-4 font-medium text-slate-900">{s.study_label}</td>
                  <td className="py-3 pr-4 font-mono text-xs text-slate-700">
                    {s.legacy_ct ? `${s.modality} (Legacy)` : s.modality}
                  </td>
                  <td className="py-3 pr-4 font-mono tabular-nums text-right">{s.num_slices}</td>
                  <td className="py-3 pr-4 font-mono text-xs text-slate-600">{s.source_format}</td>
                  <td className="py-3 pr-4 text-xs text-slate-700">{s.processing_status}</td>
                  <td className="py-3 pr-4 text-xs text-slate-700">
                    {s.predicted_category || "Demonstration / Pending"}
                  </td>
                  <td className="py-3 text-right">
                    <div className="inline-flex items-center gap-4">
                      <Link
                        to={`/results?study=${s.id}`}
                        className="text-xs font-medium text-teal-700 hover:underline inline-flex items-center gap-1"
                      >
                        <Eye className="w-3.5 h-3.5" /> View
                      </Link>
                      <button
                        onClick={() => void handleDelete(s.id)}
                        className="text-xs font-medium text-red-600 hover:underline inline-flex items-center gap-1"
                      >
                        <Trash2 className="w-3.5 h-3.5" /> Secure Delete
                      </button>
                    </div>
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}
    </div>
  );
};
