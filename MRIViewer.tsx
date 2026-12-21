import React, { useEffect, useMemo, useRef, useState } from "react";
import { Columns, Crosshair, Layers, RotateCcw, ZoomIn, ZoomOut } from "lucide-react";
import { fetchAuthorizedBlobUrl, fetchAuthorizedBuffer } from "../api";
import type { ScanStudy } from "../types";
import { computeCanvasImageCoords } from "./CTViewer";

interface Props {
  study: ScanStudy;
}

function computePercentileBounds(values: Float32Array): { low: number; high: number } {
  if (values.length === 0) return { low: 0, high: 255 };
  const stride = Math.max(1, Math.floor(values.length / 8192));
  const sample: number[] = [];
  for (let i = 0; i < values.length; i += stride) {
    const v = values[i];
    if (Number.isFinite(v)) sample.push(v);
  }
  sample.sort((a, b) => a - b);
  const low = sample[Math.floor(sample.length * 0.01)] ?? 0;
  const high = sample[Math.min(sample.length - 1, Math.floor(sample.length * 0.995))] ?? 255;
  return { low, high: high > low ? high : low + 1 };
}

function renderMriRgba(
  signal: Float32Array,
  rows: number,
  cols: number,
  low: number,
  high: number,
  brightness = 100,
  contrast = 100,
  target?: Uint8ClampedArray
): Uint8ClampedArray {
  const pixelCount = rows * cols;
  const data = target ?? new Uint8ClampedArray(pixelCount * 4);
  const safeCount = Math.min(signal.length, pixelCount);
  const denom = Math.max(high - low, 1e-6);
  const bShift = (brightness - 100) * 1.25;
  const cFactor = contrast / 100;

  for (let i = 0; i < safeCount; i++) {
    let lum = ((signal[i] - low) / denom) * 255;
    lum = (lum - 128) * cFactor + 128 + bShift;
    const clamped = lum < 0 ? 0 : lum > 255 ? 255 : Math.round(lum);
    const p = i * 4;
    data[p] = clamped;
    data[p + 1] = clamped;
    data[p + 2] = clamped;
    data[p + 3] = 255;
  }
  return data;
}

export const MRIViewer: React.FC<Props> = ({ study }) => {
  const [sliceIndex, setSliceIndex] = useState<number>(study.suspicious_slice_index ?? 0);
  const [zoom, setZoom] = useState(1);
  const [pan, setPan] = useState({ x: 0, y: 0 });
  const [dragging, setDragging] = useState(false);
  const dragStart = useRef({ x: 0, y: 0 });

  const [brightness, setBrightness] = useState(100);
  const [contrast, setContrast] = useState(100);

  const [showHeatmapOverlay, setShowHeatmapOverlay] = useState(study.has_heatmap);
  const [sideBySide, setSideBySide] = useState(true);

  const [signalData, setSignalData] = useState<{
    signal: Float32Array;
    rows: number;
    cols: number;
    low: number;
    high: number;
  } | null>(null);
  const [heatmapUrl, setHeatmapUrl] = useState<string | null>(null);
  const [inspectorEnabled, setInspectorEnabled] = useState(true);
  const [probe, setProbe] = useState<{ x: number; y: number; raw: number; norm: number } | null>(null);
  const [loadingSlice, setLoadingSlice] = useState(true);

  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const activeSliceMeta = study.slices[sliceIndex];
  const fallbackRows = activeSliceMeta?.rows;
  const fallbackCols = activeSliceMeta?.cols;

  useEffect(() => {
    setSliceIndex(study.suspicious_slice_index ?? 0);
  }, [study.id, study.suspicious_slice_index]);

  useEffect(() => {
    let active = true;
    setLoadingSlice(true);
    setProbe(null);
    fetchAuthorizedBuffer(`/api/scans/${study.id}/slices/${sliceIndex}/intensity`)
      .then(({ buffer, rows, cols }) => {
        if (!active) return;
        const r = rows || fallbackRows || 128;
        const c = cols || fallbackCols || 128;
        const signal = new Float32Array(buffer, 0, Math.floor(buffer.byteLength / Float32Array.BYTES_PER_ELEMENT));
        const { low, high } = computePercentileBounds(signal);
        setSignalData({ signal, rows: r, cols: c, low, high });
        setLoadingSlice(false);
      })
      .catch(() => {
        if (active) setLoadingSlice(false);
      });
    return () => {
      active = false;
    };
  }, [study.id, sliceIndex, fallbackRows, fallbackCols]);

  useEffect(() => {
    let active = true;
    if (study.has_heatmap) {
      fetchAuthorizedBlobUrl(`/api/scans/${study.id}/overlay/heatmap`)
        .then((u) => {
          if (active) setHeatmapUrl(u);
        })
        .catch(() => {});
    } else {
      setHeatmapUrl(null);
    }
    return () => {
      active = false;
    };
  }, [study.id, study.has_heatmap]);

  const rawMinMax = useMemo(() => {
    if (!signalData) return { min: 0, max: 255 };
    let min = Infinity;
    let max = -Infinity;
    for (let i = 0; i < signalData.signal.length; i++) {
      const v = signalData.signal[i];
      if (v < min) min = v;
      if (v > max) max = v;
    }
    return { min: Number.isFinite(min) ? min : 0, max: Number.isFinite(max) ? max : 255 };
  }, [signalData]);

  useEffect(() => {
    if (!signalData || !canvasRef.current) return;
    const { signal, rows, cols, low, high } = signalData;
    const canvas = canvasRef.current;
    if (canvas.width !== cols) canvas.width = cols;
    if (canvas.height !== rows) canvas.height = rows;
    const ctx = canvas.getContext("2d");
    if (!ctx) return;

    const imgData = ctx.createImageData(cols, rows);
    renderMriRgba(signal, rows, cols, low, high, brightness, contrast, imgData.data);
    ctx.putImageData(imgData, 0, 0);
  }, [signalData, brightness, contrast, loadingSlice]);

  const resetView = () => {
    setZoom(1);
    setPan({ x: 0, y: 0 });
    setBrightness(100);
    setContrast(100);
  };

  const handleMouseMoveCanvas = (e: React.MouseEvent<HTMLCanvasElement>) => {
    if (!inspectorEnabled || !signalData || !canvasRef.current) return;
    const rect = canvasRef.current.getBoundingClientRect();
    const coords = computeCanvasImageCoords(e.clientX, e.clientY, rect, signalData.cols, signalData.rows);
    if (!coords) {
      setProbe(null);
      return;
    }
    const idx = coords.y * signalData.cols + coords.x;
    if (idx >= 0 && idx < signalData.signal.length && Number.isFinite(signalData.signal[idx])) {
      const raw = signalData.signal[idx];
      const span = Math.max(rawMinMax.max - rawMinMax.min, 1e-6);
      const norm = Math.max(0, Math.min(1, (raw - rawMinMax.min) / span));
      setProbe({ x: coords.x, y: coords.y, raw, norm });
    } else {
      setProbe(null);
    }
  };

  const metadataBadge = study.dicom_metadata_present
    ? `DICOM MR (${study.mri_sequence || "MR"})`
    : "Raster MRI (No DICOM Metadata)";

  return (
    <div className="bg-slate-950 text-slate-100 rounded-xl border border-slate-800 overflow-hidden">
      {/* Toolbar */}
      <div className="relative z-20 flex flex-wrap items-center justify-between gap-3 px-4 py-3 bg-slate-900 border-b border-slate-800">
        <div className="flex flex-wrap items-center gap-2">
          <span className="text-xs font-mono text-teal-400 whitespace-nowrap">
            MRI Viewer · {metadataBadge}
          </span>
        </div>

        <div className="flex items-center gap-2">
          <button
            type="button"
            aria-pressed={inspectorEnabled}
            onClick={() => {
              setInspectorEnabled((prev) => {
                if (prev) setProbe(null);
                return !prev;
              });
            }}
            className={`px-2.5 py-1.5 text-xs font-medium rounded-md flex items-center gap-1.5 whitespace-nowrap shrink-0 cursor-pointer transition-colors ${
              inspectorEnabled
                ? "bg-teal-600 text-white"
                : "bg-slate-800 text-slate-300 hover:bg-slate-700"
            }`}
            title="Toggle Pixel Coordinate & Signal Intensity Inspector"
          >
            <Crosshair className="w-3.5 h-3.5" /> Signal Inspector
          </button>
          <button
            type="button"
            onClick={() => setZoom((z) => Math.min(4, +(z + 0.25).toFixed(2)))}
            className="p-2 rounded-md bg-slate-800 hover:bg-slate-700 text-slate-200 cursor-pointer"
            title="Zoom In"
            aria-label="Zoom In"
          >
            <ZoomIn className="w-4 h-4" />
          </button>
          <button
            type="button"
            onClick={() => setZoom((z) => Math.max(0.5, +(z - 0.25).toFixed(2)))}
            className="p-2 rounded-md bg-slate-800 hover:bg-slate-700 text-slate-200 cursor-pointer"
            title="Zoom Out"
            aria-label="Zoom Out"
          >
            <ZoomOut className="w-4 h-4" />
          </button>
          {heatmapUrl && (
            <>
              <button
                type="button"
                onClick={() => setSideBySide((s) => !s)}
                className="px-2.5 py-1.5 text-xs rounded-md bg-slate-800 hover:bg-slate-700 flex items-center gap-1.5 whitespace-nowrap shrink-0 cursor-pointer"
              >
                <Columns className="w-3.5 h-3.5" /> {sideBySide ? "Side-by-Side" : "Overlay"}
              </button>
              <button
                type="button"
                onClick={() => setShowHeatmapOverlay((v) => !v)}
                className={`px-2.5 py-1.5 text-xs rounded-md flex items-center gap-1.5 whitespace-nowrap shrink-0 cursor-pointer ${
                  showHeatmapOverlay ? "bg-teal-600 text-white" : "bg-slate-800 text-slate-300"
                }`}
              >
                <Layers className="w-3.5 h-3.5" /> Grad-CAM
              </button>
            </>
          )}
          <button
            type="button"
            onClick={resetView}
            className="p-2 rounded-md bg-slate-800 hover:bg-slate-700 text-slate-200 cursor-pointer"
            title="Reset View"
            aria-label="Reset View"
          >
            <RotateCcw className="w-4 h-4" />
          </button>
        </div>
      </div>

      {/* Viewports */}
      <div
        className={`grid gap-3 p-4 bg-black ${
          sideBySide && heatmapUrl && showHeatmapOverlay ? "grid-cols-1 md:grid-cols-2" : "grid-cols-1"
        }`}
      >
        <div
          className="relative h-96 bg-black rounded-lg border border-slate-800 overflow-hidden flex items-center justify-center select-none"
          onMouseDown={(e) => {
            if (e.shiftKey || e.button === 1) {
              setDragging(true);
              dragStart.current = { x: e.clientX - pan.x, y: e.clientY - pan.y };
            }
          }}
          onMouseMove={(e) => {
            if (dragging) setPan({ x: e.clientX - dragStart.current.x, y: e.clientY - dragStart.current.y });
          }}
          onMouseUp={() => setDragging(false)}
          onMouseLeave={() => {
            setDragging(false);
            setProbe(null);
          }}
          onWheel={(e) => {
            if (study.num_slices > 1) {
              e.preventDefault();
              setSliceIndex((prev) =>
                e.deltaY > 0
                  ? Math.min(study.num_slices - 1, prev + 1)
                  : Math.max(0, prev - 1)
              );
            }
          }}
        >
          <div className="absolute top-2.5 left-3 z-10 text-xs font-mono tabular-nums px-2 py-1 rounded bg-black/75 text-slate-200 pointer-events-none">
            Slice {sliceIndex + 1}/{study.num_slices} · {Math.round(zoom * 100)}%
          </div>

          {inspectorEnabled && probe && (
            <div className="absolute bottom-2.5 left-3 z-10 text-xs font-mono tabular-nums px-2 py-1 rounded bg-black/80 text-teal-300 border border-slate-800 pointer-events-none">
              ({probe.x}, {probe.y}) · Raw {probe.raw.toFixed(0)} · Norm {probe.norm.toFixed(3)}
            </div>
          )}

          {activeSliceMeta && (
            <div className="absolute bottom-2.5 right-3 z-10 text-xs font-mono tabular-nums px-2 py-1 rounded bg-black/75 text-slate-400 pointer-events-none">
              {activeSliceMeta.cols}×{activeSliceMeta.rows} px
            </div>
          )}

          {loadingSlice && (
            <span className="text-slate-400 text-xs font-mono">Loading MRI signal matrix...</span>
          )}

          <canvas
            ref={canvasRef}
            onMouseMove={handleMouseMoveCanvas}
            onMouseLeave={() => setProbe(null)}
            style={{
              transform: `translate(${pan.x}px, ${pan.y}px) scale(${zoom})`,
              imageRendering: "auto",
            }}
            className={
              loadingSlice
                ? "hidden"
                : `max-h-80 max-w-full w-auto h-auto object-contain transition-transform duration-75 ${
                    inspectorEnabled ? "cursor-crosshair" : "cursor-default"
                  }`
            }
          />

          {!sideBySide && showHeatmapOverlay && heatmapUrl && (
            <img
              src={heatmapUrl}
              alt="Grad-CAM Spatial Activation Overlay"
              referrerPolicy="no-referrer"
              style={{ transform: `translate(${pan.x}px, ${pan.y}px) scale(${zoom})` }}
              className="absolute max-h-80 max-w-full object-contain opacity-50 pointer-events-none"
            />
          )}
        </div>

        {sideBySide && showHeatmapOverlay && heatmapUrl && (
          <div className="relative h-96 bg-black rounded-lg border border-slate-800 overflow-hidden flex items-center justify-center">
            <div className="absolute top-2.5 left-3 z-10 text-xs font-mono px-2 py-1 rounded bg-black/75 text-teal-300">
              AI Grad-CAM Activation · Slice #{(study.suspicious_slice_index ?? 0) + 1}
            </div>
            <img
              src={heatmapUrl}
              alt="AI Grad-CAM Activation Map"
              referrerPolicy="no-referrer"
              style={{ transform: `translate(${pan.x}px, ${pan.y}px) scale(${zoom})` }}
              className="max-h-80 max-w-full object-contain"
            />
          </div>
        )}
      </div>

      {/* Signal Readout Bar */}
      <div className="flex flex-wrap items-center justify-between gap-2 px-4 py-2.5 bg-slate-900/80 border-t border-slate-800 text-xs font-mono tabular-nums">
        <div className="flex items-center gap-2 text-slate-300">
          <Crosshair className="w-3.5 h-3.5 text-teal-400 shrink-0" />
          <span className="font-semibold text-teal-300">Signal Inspector:</span>
          {!inspectorEnabled ? (
            <span className="text-slate-400">Disabled — click Signal Inspector in the toolbar to enable.</span>
          ) : probe ? (
            <span className="text-slate-100">
              Pixel ({probe.x}, {probe.y}) · Raw:{" "}
              <strong className="text-teal-300">{probe.raw.toFixed(0)}</strong> · Normalized:{" "}
              <strong className="text-teal-300">{probe.norm.toFixed(3)}</strong>
            </span>
          ) : (
            <span className="text-slate-400">Move cursor over the MRI image to inspect coordinates &amp; intensity.</span>
          )}
        </div>
        <span className="text-slate-400">
          {study.dicom_metadata_present
            ? "DICOM MR arbitrary signal units (not CT Hounsfield Units)"
            : "8-bit raster grayscale [0..255] · No DICOM metadata"}
        </span>
      </div>

      {/* Sliders */}
      <div className="grid grid-cols-1 sm:grid-cols-3 gap-4 px-4 py-3.5 bg-slate-900 border-t border-slate-800 text-xs font-mono tabular-nums">
        <div>
          <label className="block text-slate-400 mb-1.5">
            Slice: {sliceIndex + 1} / {study.num_slices}
          </label>
          <input
            type="range"
            min={0}
            max={Math.max(0, study.num_slices - 1)}
            value={sliceIndex}
            onChange={(e) => setSliceIndex(Number(e.target.value))}
            className="w-full accent-teal-500"
          />
        </div>
        <div>
          <label className="block text-slate-400 mb-1.5">Brightness: {brightness}%</label>
          <input
            type="range"
            min={50}
            max={160}
            value={brightness}
            onChange={(e) => setBrightness(Number(e.target.value))}
            className="w-full accent-teal-500"
          />
        </div>
        <div>
          <label className="block text-slate-400 mb-1.5">Contrast: {contrast}%</label>
          <input
            type="range"
            min={50}
            max={200}
            value={contrast}
            onChange={(e) => setContrast(Number(e.target.value))}
            className="w-full accent-teal-500"
          />
        </div>
      </div>
    </div>
  );
};
