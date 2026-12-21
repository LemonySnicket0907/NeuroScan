# NeuroScan AI — Binary Brain MRI Tumour Classification using Deep Learning

Educational and research prototype demonstrating **Binary Brain MRI Tumour Classification** (`TUMOUR` vs `NO_TUMOUR`), with strict MRI-vs-CT separation, encrypted local storage, exact and perceptual dataset duplication auditing, and honest AI validation gates.

> **Educational & Research Disclaimer:** This software is an educational and research demonstration only. **It is NOT a medical diagnosis.** Real brain scans must always be reviewed by a qualified radiologist or doctor. By default, the system runs in **DEMONSTRATION MODE** without active AI model weights until a genuinely trained and evaluated binary MRI CNN model is connected.

## Target Dataset & Binary Classification Scope

- **Intended Dataset:** [Kaggle Brain Tumor MRI Dataset (`masoudnickparvar/brain-tumor-mri-dataset`)](https://www.kaggle.com/datasets/masoudnickparvar/brain-tumor-mri-dataset)
- **Required Binary Label Mapping:**
  - `glioma` → `TUMOUR`
  - `meningioma` → `TUMOUR`
  - `pituitary` → `TUMOUR`
  - `notumor` → `NO_TUMOUR`
  *(Original source subtype labels and `Training/` vs `Testing/` folder provenance are preserved strictly as internal dataset audit metadata for class/subtype balance and are never exposed as model predictions in the application.)*
- **Supported Uploads:** Individual or multi-image `JPG`, `JPEG`, `PNG` brain MRI images, DICOM MRI (`Modality = MR`), and `.zip` study archives
- **Canonical Image Preprocessing Contract (Training, Evaluation & Inference):**
  - BT.601 grayscale luminance (`0.299R + 0.587G + 0.114B`) replicated across 3 channels
  - Aspect-ratio-preserving bilinear resize + black letterbox padding to configurable `image_size x image_size` (default `224x224`)
  - Scale `/ 255.0` and normalize with ImageNet mean `[0.485, 0.456, 0.406]` and std `[0.229, 0.224, 0.225]`
- **Strict Modality Separation:** CT scans (`Modality = CT`), CT Hounsfield Unit (HU) calibration, and CT windows are never applied to MRI images. Pre-existing legacy CT records under `data/` are preserved intact as quarantined `CT_LEGACY` entries and cannot be used for MRI inference.

## Quick Local Startup

1. Install dependencies:
   ```bash
   npm install
   ```
2. Start the local server (serves Express API and Vite React frontend on port `3000`):
   ```bash
   npm run dev
   ```
3. Open [http://localhost:3000](http://localhost:3000) in your browser.

Data is stored locally in `data/neuroscan_db.json` and `data/storage/` (AES-256-GCM encrypted slices).

## Dataset Audit & Offline Binary MRI CNN Scripts (`scripts/cnn/`)

Before any MRI CNN training is started:
1. Run `python3 scripts/cnn/prepare_mri_manifest.py` to audit the dataset for corrupted files, binary class balance (`NO_TUMOUR` vs `TUMOUR`), subtype representation (`glioma`, `meningioma`, `pituitary`, `notumor`), variable image dimensions, exact SHA-256 duplicates, perceptual dHash near-duplicates, and `Training/` vs `Testing/` overlap.
2. Because public JPG/PNG MRI datasets lack `PatientID` tags, the audit explicitly documents that duplicate removal alone cannot guarantee patient-independent validation.
3. `scripts/cnn/train_mri_cnn.py` trains a binary CNN (`NO_TUMOUR` vs `TUMOUR`) with inverse-frequency class weights and stores the exact preprocessing configuration inside `mri_model_metadata.json`; `scripts/cnn/evaluate_mri_holdout.py` computes genuinely measured Accuracy, Precision, Recall, F1, Specificity, and a 2×2 confusion matrix.

## Local Classroom Demo Flow

1. Sign in via **Local Classroom / Demo Access** on `/auth` as **Researcher** or **Administrator**.
2. Go to **Upload MRI** (`/upload`) to upload individual `.jpg`/`.jpeg`/`.png` brain MRI images, `.dcm` studies, or `.zip` archives, or stage the built-in DICOM MRI and CT-rejection guardrail test phantoms.
3. Inspect slices in the interactive **MRI Viewer** with slice navigation, zoom/pan, brightness/contrast, pixel coordinate & signal intensity readout, and PDF export.
4. Visit **Admin** (`/admin`) to inspect MRI dataset ZIPs (binary balance, duplicate/overlap audits), view quarantined legacy CT records, and verify training/activation gates.
