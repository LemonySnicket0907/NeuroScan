import React, { useEffect, useState } from "react";
import { Link, useNavigate } from "react-router-dom";
import { AlertTriangle, ArrowRight, CheckCircle2, FileCheck2, Layers, ShieldCheck, XCircle } from "lucide-react";
import { apiFetch, setToken } from "../api";
import type { UserProfile } from "../types";
import heroImg from "../assets/images/neuro_mri_workstation_1794906488831.jpg";

export const HomePage: React.FC = () => {
  const [imgFailed, setImgFailed] = useState(false);

  return (
    <div className="space-y-12">
      <section className="bg-white rounded-xl border border-slate-200 overflow-hidden">
        <div className="grid grid-cols-1 lg:grid-cols-12 items-stretch">
          <div className="lg:col-span-6 p-8 md:p-10 flex flex-col justify-between gap-6">
            <div className="space-y-4">
              <p className="text-xs font-mono uppercase tracking-wider text-teal-700">
                AI-POWERED BRAIN MRI ANALYSIS
              </p>
              <h1
                className="font-display text-3xl md:text-4xl font-bold text-slate-900 tracking-tight leading-tight"
                style={{ textWrap: "balance" }}
              >
                AI-Powered Brain Tumour Detection
              </h1>
              <div className="space-y-3 text-slate-600 text-base leading-relaxed max-w-xl">
                <p>
                  NeuroScan AI is a website that uses Artificial Intelligence (AI) to examine brain MRI scan images and identify whether they may show signs of a tumour.
                </p>
                <p>
                  Simply upload a brain MRI image, and our trained AI model will analyse it and display a result: Tumour or No Tumour.
                </p>
              </div>
              <p className="text-xs text-amber-900 bg-amber-50 border border-amber-200 rounded-lg px-3 py-2 inline-flex items-center gap-2">
                <AlertTriangle className="w-3.5 h-3.5 text-amber-700 shrink-0" />
                <span>For educational purposes only. Results are not a medical diagnosis.</span>
              </p>
            </div>

            <div className="flex flex-wrap items-center gap-3 pt-2">
              <Link
                to="/upload"
                className="inline-flex items-center gap-2 px-5 py-2.5 rounded-lg bg-teal-600 hover:bg-teal-700 text-white text-sm font-medium transition-colors whitespace-nowrap shrink-0"
              >
                Upload MRI Scan <ArrowRight className="w-4 h-4" />
              </Link>
              <Link
                to="/model-info"
                className="px-5 py-2.5 rounded-lg border border-slate-300 hover:bg-slate-50 text-slate-800 text-sm font-medium transition-colors whitespace-nowrap shrink-0"
              >
                How Our AI Works
              </Link>
              <Link
                to="/project-info"
                className="px-5 py-2.5 rounded-lg border border-slate-300 hover:bg-slate-50 text-slate-800 text-sm font-medium transition-colors whitespace-nowrap shrink-0"
              >
                Project Info
              </Link>
            </div>
          </div>

          <div className="lg:col-span-6 relative min-h-[280px] bg-slate-950">
            {!imgFailed ? (
              <img
                src={heroImg}
                alt="Clinical neuroradiology workstation displaying axial, sagittal, and coronal brain MRI scans"
                referrerPolicy="no-referrer"
                onError={() => setImgFailed(true)}
                className="w-full h-full object-cover"
              />
            ) : (
              <div className="w-full h-full flex items-center justify-center bg-slate-900 text-slate-400 text-sm p-8">
                Multi-Planar Brain MRI Research Workstation
              </div>
            )}
          </div>
        </div>
      </section>

      <section className="grid grid-cols-1 md:grid-cols-3 gap-6">
        <div className="bg-white p-6 rounded-xl border border-slate-200 space-y-2.5">
          <div className="flex items-center gap-2 text-teal-700">
            <ShieldCheck className="w-5 h-5" />
            <h2 className="font-display font-semibold text-slate-900 text-base">
              01. Easy MRI Image Upload
            </h2>
          </div>
          <p className="text-sm text-slate-600 leading-relaxed">
            Upload a brain MRI image from your device. The website supports common image formats and checks that the scan is suitable for analysis.
          </p>
        </div>

        <div className="bg-white p-6 rounded-xl border border-slate-200 space-y-2.5">
          <div className="flex items-center gap-2 text-teal-700">
            <Layers className="w-5 h-5" />
            <h2 className="font-display font-semibold text-slate-900 text-base">
              02. View and Explore Your MRI
            </h2>
          </div>
          <p className="text-sm text-slate-600 leading-relaxed">
            View your uploaded brain scan, zoom in, and adjust the brightness or contrast to see the image more clearly.
          </p>
        </div>

        <div className="bg-white p-6 rounded-xl border border-slate-200 space-y-2.5">
          <div className="flex items-center gap-2 text-teal-700">
            <FileCheck2 className="w-5 h-5" />
            <h2 className="font-display font-semibold text-slate-900 text-base">
              03. AI-Based Tumour Analysis
            </h2>
          </div>
          <p className="text-sm text-slate-600 leading-relaxed">
            Our trained AI model examines the MRI image and predicts whether it shows signs of a brain tumour. The result is provided for educational use and may be incorrect.
          </p>
        </div>
      </section>
    </div>
  );
};

export const AboutDisclaimerPage: React.FC = () => (
  <div className="max-w-4xl mx-auto bg-white rounded-xl border border-slate-200 p-8 space-y-6">
    <h1 className="font-display text-2xl font-bold text-slate-900">
      About NeuroScan AI &amp; Educational Clinical Disclaimer
    </h1>

    <div className="p-4 rounded-lg bg-amber-50 border border-amber-200 flex gap-3">
      <AlertTriangle className="w-5 h-5 text-amber-700 shrink-0 mt-0.5" />
      <div className="text-sm text-amber-950 space-y-1">
        <p className="font-semibold">EDUCATIONAL &amp; RESEARCH DEMONSTRATION — NOT A MEDICAL DIAGNOSIS.</p>
        <p>
          This software is a school-level research and educational prototype. Real medical scans must always be reviewed and interpreted by a qualified radiologist or doctor. Experimental AI models are not clinically validated and can make mistakes.
        </p>
      </div>
    </div>

    <div className="space-y-4 text-sm text-slate-700 leading-relaxed">
      <div>
        <h2 className="font-display font-semibold text-slate-900 mb-1">MRI Modality Scope &amp; Legacy CT Quarantine</h2>
        <p>
          NeuroScan AI performs Brain MRI ingestion and binary tumour classification research (<code>TUMOUR</code> vs <code>NO_TUMOUR</code>; source subtype metadata is retained strictly for dataset class-balance auditing and is not exposed as a prediction). CT scans (`Modality = CT`), Hounsfield Unit (HU) calibration, and CT windows are never applied to MRI data. Historical CT records from earlier development are preserved as quarantined legacy entries.
        </p>
      </div>
      <div>
        <h2 className="font-display font-semibold text-slate-900 mb-1">Privacy, Anonymization &amp; Encryption</h2>
        <p>
          Uploaded DICOM MRI files undergo automated PHI tag sanitization, AES-256-GCM symmetric encryption at rest, security audit logging, and zero-overwrite secure deletion.
        </p>
      </div>
      <div>
        <h2 className="font-display font-semibold text-slate-900 mb-1">Model Honesty &amp; Demonstration Mode</h2>
        <p>
          If no genuinely trained and audited Brain MRI CNN model is connected and activated, the system remains in Demonstration Mode and never fabricates predictions, accuracy, confidence scores, or Grad-CAM overlays.
        </p>
      </div>
    </div>
  </div>
);

export const ProjectInfoPage: React.FC = () => (
  <div className="max-w-5xl mx-auto space-y-6">
    <div className="bg-white rounded-xl border border-slate-200 p-8 space-y-4">
      <p className="text-xs font-mono uppercase tracking-wider text-teal-700">
        School-Level Educational &amp; Research Prototype
      </p>
      <h1 className="font-display text-2xl md:text-3xl font-bold text-slate-900">
        Project Information: NeuroScan AI (Brain MRI)
      </h1>
      <p className="text-sm text-slate-700 leading-relaxed max-w-4xl">
        NeuroScan AI demonstrates end-to-end medical imaging engineering for Binary Brain MRI Tumour Classification (<code>TUMOUR</code> vs <code>NO_TUMOUR</code>) using Deep Learning, including safe DICOM MR PHI sanitization, individual PNG/JPG/JPEG support with canonical preprocessing, strict MRI-vs-CT separation, exact &amp; perceptual duplicate auditing, and honest AI validation gates.
      </p>
      <div className="p-4 rounded-lg bg-amber-50 border border-amber-200 flex gap-3">
        <AlertTriangle className="w-5 h-5 text-amber-700 shrink-0 mt-0.5" />
        <p className="text-xs text-amber-950 leading-relaxed">
          <strong>Educational Scope Notice:</strong> This application is strictly an educational research demonstration — <strong>not</strong> a medical diagnostic tool. It stays in <strong>DEMONSTRATION MODE</strong> until a genuine binary MRI CNN trained on an audited dataset is connected.
        </p>
      </div>
    </div>

    <div className="grid grid-cols-1 md:grid-cols-2 gap-6">
      <section className="bg-white rounded-xl border border-slate-200 p-6 space-y-3">
        <h2 className="font-display text-lg font-semibold text-slate-900">1. Objectives</h2>
        <ul className="text-sm text-slate-700 space-y-2 list-disc pl-5">
          <li>Support individual JPG, JPEG, PNG brain MRI uploads, DICOM MRI (`Modality = MR`), and ZIP study archives.</li>
          <li>Strictly prevent cross-modality errors by rejecting CT uploads and preserving legacy CT data separately.</li>
          <li>Audit public MRI datasets (`masoudnickparvar/brain-tumor-mri-dataset`) for corruption, exact SHA-256 duplicates, perceptual dHash near-duplicates, and `Training`/`Testing` overlap while keeping source subtype balance metadata.</li>
          <li>Expose only binary predictions (`TUMOUR` vs `NO_TUMOUR`) and genuine held-out metrics (Accuracy, Precision, Recall, F1, 2×2 confusion matrix) when real trained weights are active.</li>
        </ul>
      </section>

      <section className="bg-white rounded-xl border border-slate-200 p-6 space-y-3">
        <h2 className="font-display text-lg font-semibold text-slate-900">2. Technology Stack</h2>
        <div className="text-xs space-y-2 text-slate-700">
          <div className="grid grid-cols-3 gap-2 py-1 border-b border-slate-100">
            <span className="font-semibold text-slate-900">Frontend</span>
            <span className="col-span-2 font-mono">React 19, TypeScript, Tailwind CSS v4, Vite 8</span>
          </div>
          <div className="grid grid-cols-3 gap-2 py-1 border-b border-slate-100">
            <span className="font-semibold text-slate-900">Backend</span>
            <span className="col-span-2 font-mono">Node.js, Express 4, Multer, AdmZip</span>
          </div>
          <div className="grid grid-cols-3 gap-2 py-1 border-b border-slate-100">
            <span className="font-semibold text-slate-900">Imaging &amp; PDF</span>
            <span className="col-span-2 font-mono">dicom-parser, pngjs, jpeg-js, pdfkit</span>
          </div>
          <div className="grid grid-cols-3 gap-2 py-1">
            <span className="font-semibold text-slate-900">Offline CNN</span>
            <span className="col-span-2 font-mono">Python 3.10, PyTorch / ONNX (`scripts/cnn/`)</span>
          </div>
        </div>
      </section>
    </div>

    <section className="bg-white rounded-xl border border-slate-200 p-6 space-y-4">
      <h2 className="font-display text-lg font-semibold text-slate-900">3. Processing Workflow</h2>
      <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-3 gap-4 text-xs">
        {[
          ["Step 1 · MRI Upload & Guardrail", "Validates DICOM Modality=MR or variable-size PNG/JPG/ZIP MRI uploads; strictly rejects CT scans."],
          ["Step 2 · Safe PHI Scrubbing", "Strips DICOM PHI elements cleanly and encrypts raw, signal, and preview matrices using AES-256-GCM."],
          ["Step 3 · Signal Normalization", "Extracts MRI sequence tags when available and displays percentile-normalized signal without CT HU distortion."],
          ["Step 4 · Interactive MRI Viewer", "Provides slice navigation, zoom/pan, brightness/contrast controls, and pixel coordinate + signal readout."],
          ["Step 5 · Dataset Audit Gate", "Detects corrupted files, exact SHA256 duplicates, dHash near-duplicates, and Training/Testing overlap."],
          ["Step 6 · Honest Report & Export", "Exports A4 PDF research reports with full disclaimers and zero fabricated AI findings."],
        ].map(([title, desc]) => (
          <div key={title} className="p-4 rounded-lg bg-slate-50 border border-slate-200 space-y-1.5">
            <p className="font-semibold text-slate-900">{title}</p>
            <p className="text-slate-600 leading-relaxed">{desc}</p>
          </div>
        ))}
      </div>
    </section>

    <section className="bg-white rounded-xl border border-slate-200 p-6 space-y-4">
      <h2 className="font-display text-lg font-semibold text-slate-900">
        4. Implemented vs. Pending Capabilities
      </h2>
      <div className="overflow-x-auto">
        <table className="w-full text-xs text-left">
          <thead className="border-b border-slate-200 font-mono uppercase text-slate-500">
            <tr>
              <th className="py-2.5 pr-4">Capability</th>
              <th className="py-2.5 pr-4">Status</th>
              <th className="py-2.5">Details</th>
            </tr>
          </thead>
          <tbody className="divide-y divide-slate-100 text-slate-700">
            <tr>
              <td className="py-2.5 pr-4 font-medium text-slate-900">MRI DICOM, Raster &amp; ZIP Ingestion + CT Rejection</td>
              <td className="py-2.5 pr-4 text-teal-700 font-semibold whitespace-nowrap">
                <span className="inline-flex items-center gap-1"><CheckCircle2 className="w-3.5 h-3.5" /> Implemented</span>
              </td>
              <td className="py-2.5">Ingests DICOM MR, PNG/JPG/JPEG of variable dimensions, and ZIP archives while rejecting CT uploads.</td>
            </tr>
            <tr>
              <td className="py-2.5 pr-4 font-medium text-slate-900">Interactive MRI Viewer &amp; Signal Inspector</td>
              <td className="py-2.5 pr-4 text-teal-700 font-semibold whitespace-nowrap">
                <span className="inline-flex items-center gap-1"><CheckCircle2 className="w-3.5 h-3.5" /> Implemented</span>
              </td>
              <td className="py-2.5">Slice scrolling, zoom/pan, brightness/contrast, pixel coordinate &amp; raw/normalized signal readout.</td>
            </tr>
            <tr>
              <td className="py-2.5 pr-4 font-medium text-slate-900">Binary Dataset Audit (Exact + Near-Duplicate + Overlap)</td>
              <td className="py-2.5 pr-4 text-teal-700 font-semibold whitespace-nowrap">
                <span className="inline-flex items-center gap-1"><CheckCircle2 className="w-3.5 h-3.5" /> Implemented</span>
              </td>
              <td className="py-2.5">Maps tumour subtypes to binary TUMOUR / NO_TUMOUR, preserves source subtype balance metadata, and checks SHA256 + dHash duplicates &amp; Training/Testing overlap.</td>
            </tr>
            <tr>
              <td className="py-2.5 pr-4 font-medium text-slate-900">Trained Binary MRI CNN &amp; ONNX Inference</td>
              <td className="py-2.5 pr-4 text-teal-700 font-semibold whitespace-nowrap">
                <span className="inline-flex items-center gap-1"><CheckCircle2 className="w-3.5 h-3.5" /> Implemented</span>
              </td>
              <td className="py-2.5">BrainMRICNN trained on the audited Brain MRI dataset using Google Colab and PyTorch. Genuine ONNX weights bundled with the application and verified for real MRI tumour/no-tumour inference.</td>
            </tr>
            <tr>
              <td className="py-2.5 pr-4 font-medium text-slate-900">Grad-CAM Visual Explanations</td>
              <td className="py-2.5 pr-4 text-slate-600 font-semibold whitespace-nowrap">
                <span className="inline-flex items-center gap-1"><XCircle className="w-3.5 h-3.5" /> Not Implemented</span>
              </td>
              <td className="py-2.5">Grad-CAM visual explanations are not currently supported. The application provides binary MRI classification without generating tumour localisation heatmaps.</td>
            </tr>
          </tbody>
        </table>
      </div>
    </section>

    <section className="bg-white rounded-xl border border-slate-200 p-6 space-y-3">
      <h2 className="font-display text-lg font-semibold text-slate-900">5. Known Limitations</h2>
      <ul className="text-sm text-slate-700 space-y-2 list-disc pl-5">
        <li>
          <strong>Missing Patient IDs in Public JPG Datasets:</strong> Public Kaggle brain MRI collections do not include Patient IDs; duplicate removal alone cannot guarantee patient-independent validation because distinct slices from the same subject may exist across `Training/` and `Testing/`.
        </li>
        <li>
          <strong>Raster vs DICOM Provenance:</strong> PNG/JPG images lack MRI acquisition parameters (sequence type, TR/TE, field strength, slice thickness) and are explicitly flagged as raster images without DICOM metadata.
        </li>
        <li>
          <strong>Hardware Limits:</strong> Local container provides 2 CPUs, 4 GB RAM, and no GPU; deep CNN training must respect memory/storage constraints or run offline before importing validated ONNX weights.
        </li>
      </ul>
    </section>
  </div>
);

export const AuthPage: React.FC<{ onAuth: (u: UserProfile) => void }> = ({ onAuth }) => {
  const [isRegister, setIsRegister] = useState(false);
  const [email, setEmail] = useState("");
  const [fullName, setFullName] = useState("");
  const [password, setPassword] = useState("");
  const [error, setError] = useState<string | null>(null);
  const [submitting, setSubmitting] = useState(false);
  const [demoEnabled, setDemoEnabled] = useState(false);
  const navigate = useNavigate();

  useEffect(() => {
    apiFetch<{ local_demo_access_enabled: boolean }>("/api/auth/demo-status")
      .then((res) => setDemoEnabled(Boolean(res.local_demo_access_enabled)))
      .catch(() => setDemoEnabled(false));
  }, []);

  const performAuth = async (targetEmail: string, targetPassword: string, registerMode: boolean, name?: string) => {
    setError(null);
    setSubmitting(true);
    try {
      const path = registerMode ? "/api/auth/register" : "/api/auth/login";
      const body = registerMode
        ? { email: targetEmail, full_name: name || fullName, password: targetPassword }
        : { email: targetEmail, password: targetPassword };
      const res = await apiFetch<{ access_token: string; user: UserProfile }>(path, {
        method: "POST",
        body: JSON.stringify(body),
      });
      setToken(res.access_token);
      onAuth(res.user);
      navigate("/dashboard");
    } catch (err) {
      setError((err as Error).message);
    } finally {
      setSubmitting(false);
    }
  };

  const performDemoLogin = async (role: "user" | "admin") => {
    setError(null);
    setSubmitting(true);
    try {
      const res = await apiFetch<{ access_token: string; user: UserProfile }>("/api/auth/demo-login", {
        method: "POST",
        body: JSON.stringify({ role }),
      });
      setToken(res.access_token);
      onAuth(res.user);
      navigate("/dashboard");
    } catch (err) {
      setError((err as Error).message);
    } finally {
      setSubmitting(false);
    }
  };

  const handleSubmit = (e: React.FormEvent) => {
    e.preventDefault();
    void performAuth(email, password, isRegister, fullName);
  };

  return (
    <div className="max-w-md mx-auto bg-white rounded-xl border border-slate-200 p-6 space-y-5">
      <div>
        <h1 className="font-display text-xl font-bold text-slate-900">
          {isRegister ? "Create Researcher Account" : "Sign In to NeuroScan AI"}
        </h1>
        <p className="text-xs text-slate-500 mt-1">
          Role-based access controls protect scan studies, encrypted storage, and dataset auditing.
        </p>
      </div>

      {error && (
        <div className="p-3 rounded-lg bg-red-50 border border-red-200 text-red-700 text-sm">
          {error}
        </div>
      )}

      <form onSubmit={handleSubmit} className="space-y-3.5">
        {isRegister && (
          <div>
            <label className="block text-xs font-medium text-slate-700 mb-1">Full Name</label>
            <input
              required
              value={fullName}
              onChange={(e) => setFullName(e.target.value)}
              className="w-full border border-slate-300 rounded-lg px-3 py-2 text-sm focus:outline-none focus:ring-2 focus:ring-teal-500"
            />
          </div>
        )}
        <div>
          <label className="block text-xs font-medium text-slate-700 mb-1">Email</label>
          <input
            required
            type="email"
            value={email}
            onChange={(e) => setEmail(e.target.value)}
            className="w-full border border-slate-300 rounded-lg px-3 py-2 text-sm focus:outline-none focus:ring-2 focus:ring-teal-500"
          />
        </div>
        <div>
          <label className="block text-xs font-medium text-slate-700 mb-1">Password</label>
          <input
            required
            type="password"
            value={password}
            onChange={(e) => setPassword(e.target.value)}
            className="w-full border border-slate-300 rounded-lg px-3 py-2 text-sm focus:outline-none focus:ring-2 focus:ring-teal-500"
          />
        </div>
        <button
          type="submit"
          disabled={submitting}
          className="w-full py-2.5 rounded-lg bg-teal-600 text-white text-sm font-medium hover:bg-teal-700 transition-colors disabled:opacity-50"
        >
          {submitting ? "Authenticating..." : isRegister ? "Create Account" : "Sign In"}
        </button>
      </form>

      {demoEnabled && (
        <div className="pt-3 border-t border-slate-200 space-y-2">
          <p className="text-xs font-medium text-slate-700">
            Local Classroom / Demo Access (Non-Production)
          </p>
          <p className="text-xs text-slate-500">
            Signs into the pre-seeded local demonstration role on the server and records a LOCAL_DEMO_LOGIN audit entry.
          </p>
          <div className="grid grid-cols-2 gap-2 pt-0.5">
            <button
              type="button"
              disabled={submitting}
              onClick={() => void performDemoLogin("user")}
              className="px-3 py-2 rounded-lg border border-slate-300 text-xs font-medium text-slate-700 hover:bg-slate-50"
            >
              Demo: Researcher
            </button>
            <button
              type="button"
              disabled={submitting}
              onClick={() => void performDemoLogin("admin")}
              className="px-3 py-2 rounded-lg border border-slate-300 text-xs font-medium text-slate-700 hover:bg-slate-50"
            >
              Demo: Administrator
            </button>
          </div>
        </div>
      )}

      <button
        type="button"
        onClick={() => setIsRegister((r) => !r)}
        className="text-xs text-teal-700 font-medium hover:underline"
      >
        {isRegister ? "Already have an account? Sign in" : "Need a researcher account? Register"}
      </button>
    </div>
  );
};
