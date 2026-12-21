import PDFDocument from "pdfkit";
import type { ScanStudyRecord } from "./db.ts";

const MANDATORY_DISCLAIMER =
  "EDUCATIONAL & RESEARCH PROTOTYPE ONLY — NOT A MEDICAL DIAGNOSIS. Real medical scans must always be reviewed by a qualified radiologist or doctor. Experimental AI models are not clinically validated and can make mistakes.";

export async function generateScanPdfReport(options: {
  study: ScanStudyRecord;
  originalPngBytes: Buffer;
  heatmapPngBytes: Buffer | null;
  modelVersionTag: string | null;
  modelSplitStrategy?: string | null;
  modelSplitWarning?: string | null;
}): Promise<Buffer> {
  const { study, originalPngBytes, heatmapPngBytes, modelVersionTag, modelSplitStrategy, modelSplitWarning } = options;
  const isLegacyCt = Boolean(study.legacy_ct || study.modality === "CT" || study.modality === "CT_LEGACY");

  return new Promise((resolve, reject) => {
    const doc = new PDFDocument({ size: "A4", margin: 45 });
    const chunks: Buffer[] = [];
    doc.on("data", (c: Buffer) => chunks.push(c));
    doc.on("end", () => resolve(Buffer.concat(chunks)));
    doc.on("error", reject);

    doc
      .fontSize(19)
      .fillColor("#0B1F3A")
      .text(isLegacyCt ? "NeuroScan AI — Legacy Brain CT Archive Report" : "NeuroScan AI — Brain MRI Analysis Report");
    doc.moveDown(0.3);
    doc.fontSize(9).fillColor("#0D9488").text(MANDATORY_DISCLAIMER);
    doc.moveDown(1);

    // Metadata section
    doc.fontSize(12).fillColor("#0B1F3A").text("Study Metadata", { underline: true });
    doc.moveDown(0.4);

    const metadataStatus = isLegacyCt
      ? study.hu_calibrated
        ? "Legacy CT HU Calibrated"
        : "Legacy CT Raster"
      : study.dicom_metadata_present
        ? `DICOM MR Metadata Present (${study.mri_sequence || "MR"})`
        : "Raster Image (PNG/JPG) — No DICOM Metadata";

    const metaRows: Array<[string, string]> = [
      ["Scan ID", study.id],
      ["Study Label", study.study_label],
      ["Modality", `${study.modality} (${study.source_format})`],
      ["Metadata & Calibration", metadataStatus],
      ["Number of Slices", String(study.num_slices)],
      ["Processing Status", study.processing_status],
      ["Model Version", modelVersionTag || "NOT CONFIGURED (DEMONSTRATION MODE)"],
      ["Dataset Split Strategy", modelVersionTag ? modelSplitStrategy || "UNSPECIFIED" : "N/A (Demonstration Mode)"],
      ["Analysis Timestamp", study.analyzed_at || new Date().toISOString()],
    ];

    doc.fontSize(9.5);
    for (const [k, v] of metaRows) {
      doc.fillColor("#475569").text(`${k}: `, { continued: true }).fillColor("#0F172A").text(v);
    }

    doc.moveDown(1);
    doc.fontSize(12).fillColor("#0B1F3A").text("AI Classification Findings", { underline: true });
    doc.moveDown(0.4);

    if (study.model_configured) {
      const confPct = study.confidence !== null ? `${(study.confidence * 100).toFixed(1)}%` : "N/A";
      const unc = study.uncertainty !== null ? study.uncertainty.toFixed(4) : "N/A";
      const binOut = study.binary_classification || study.predicted_category || "N/A";
      doc.fontSize(10).fillColor("#0F172A").text(`Binary Classification Output: ${binOut}`);
      doc.text(`Scan Prediction Confidence: ${confPct}  |  Uncertainty (Entropy): ${unc}`);
      if (study.class_probabilities) {
        const pNo = (Number(study.class_probabilities.NO_TUMOUR ?? 0) * 100).toFixed(1);
        const pTu = (Number(study.class_probabilities.TUMOUR ?? 0) * 100).toFixed(1);
        doc.text(`Class Probabilities: NO_TUMOUR = ${pNo}%  |  TUMOUR = ${pTu}%`);
      }
      doc.text(`Representative Slice: #${(study.suspicious_slice_index ?? 0) + 1}`);
      if (study.abnormality_location) {
        doc.text(`Spatial Region: ${study.abnormality_location}`);
      }
      if (modelSplitWarning) {
        doc.moveDown(0.3);
        doc.fontSize(9).fillColor("#B45309").text(modelSplitWarning);
      }
    } else {
      doc
        .fontSize(10)
        .fillColor("#B45309")
        .text(
          isLegacyCt
            ? "AI MODEL NOT CONFIGURED – DEMONSTRATION MODE (Legacy CT record preserved)."
            : "AI MODEL NOT CONFIGURED – DEMONSTRATION MODE. No trained Brain MRI CNN weights are active; no predictions, confidence scores, or Grad-CAM heatmaps were fabricated."
        );
    }

    doc.moveDown(1);
    doc
      .fontSize(12)
      .fillColor("#0B1F3A")
      .text(isLegacyCt ? "Legacy CT Slice Visualization" : "MRI Slice Visualization", { underline: true });
    doc.moveDown(0.5);

    const imgTop = doc.y;
    doc.image(originalPngBytes, 45, imgTop, { width: 210, height: 210 });
    doc
      .fontSize(8.5)
      .fillColor("#475569")
      .text(
        isLegacyCt
          ? "Representative Legacy CT Slice"
          : study.dicom_metadata_present
            ? "Representative Brain MRI Slice (Percentile Normalized Display)"
            : "Representative Brain MRI Raster Image (No DICOM Metadata)",
        45,
        imgTop + 216,
        { width: 210 }
      );

    if (heatmapPngBytes) {
      doc.image(heatmapPngBytes, 290, imgTop, { width: 210, height: 210 });
      doc.fontSize(8.5).fillColor("#475569").text("AI Grad-CAM Spatial Activation", 290, imgTop + 216, { width: 210 });
    }

    doc.y = imgTop + 245;
    doc.fontSize(11).fillColor("#0B1F3A").text("Limitations & Educational Research Notice", { underline: true });
    doc.moveDown(0.3);
    doc
      .fontSize(9)
      .fillColor("#334155")
      .text(
        `This report was generated by an educational Brain MRI classification research prototype. Output depends on MRI sequence characteristics, raster vs DICOM provenance, and dataset split independence (public Kaggle MRI datasets lack PatientID tags). ${MANDATORY_DISCLAIMER}`
      );

    doc.end();
  });
}
