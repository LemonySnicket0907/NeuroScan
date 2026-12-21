import React, { useEffect, useRef, useState } from "react";
import { Columns, Crosshair, Layers, RotateCcw, ZoomIn, ZoomOut } from "lucide-react";
import { fetchAuthorizedBlobUrl, fetchAuthorizedBuffer } from "../api";
import type { ScanStudy } from "../types";

interface Props {
  study: ScanStudy;
}

export const CT_WINDOW_PRESETS = [
  { id: "brain", label: "Brain (40/80)", wl: 40, ww: 80 },
  { id: "subdural", label: "Subdural (75/215)", wl: 75, ww: 215 },
  { id: "stroke", label: "Stroke (32/8)", wl: 32, ww: 8 },
  { id: "bone", label: "Bone (600/2800)", wl: 600, ww: 2800 },
] as const;

export function renderWindowedRgba(
  hu: Float32Array,
  rows: number,
  cols: number,
  windowLevel: number,
  windowWidth: number,
  brightness = 100,
  contrast = 100,
  target?: Uint8ClampedArray
): Uint8ClampedArray {
  const pixelCount = rows * cols;
  const data = target ?? new Uint8ClampedArray(pixelCount * 4);
  const safeCount = Math.min(hu.length, pixelCount);
  const lower = windowLevel - windowWidth / 2;
  const denom = Math.max(windowWidth, 1e-6);
  const bShift = (brightness - 100) * 1.25;
  const cFactor = contrast / 100;

  for (let i = 0; i < safeCount; i++) {
    let lum = ((hu[i] - lower) / denom) * 255;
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

export function computeCanvasImageCoords(
  clientX: number,
  clientY: number,
  rect: { left: number; top: number; width: number; height: number },
  cols: number,
  rows: number
): { x: number; y: number } | null {
  if (rect.width <= 0 || rect.height <= 0 || cols <= 0 || rows <= 0) return null;
  const scale = Math.min(rect.width / cols, rect.height / rows);
  const renderedWidth = cols * scale;
  const renderedHeight = rows * scale;
  const offsetX = (rect.width - renderedWidth) / 2;
  const offsetY = (rect.height - renderedHeight) / 2;
  const relX = (clientX - rect.left - offsetX) / renderedWidth;
  const relY = (clientY - rect.top - offsetY) / renderedHeight;
  if (relX < 0 || relX >= 1 || relY < 0 || relY >= 1) return null;
  const x = Math.floor(relX * cols);
  const y = Math.floor(relY * rows);
  if (x < 0 || x >= cols || y < 0 || y >= rows) return null;
  return { x, y };
}

export const CTViewer: React.FC<Props> = ({ study }) => {
  const [sliceIndex, setSliceIndex] = useState<number>(study.suspicious_slice_index ?? 0);
  const [zoom, setZoom] = useState(1);
  const [pan, setPan] = useState({ x: 0, y: 0 });
  const [dragging, setDragging] = useState(false);
  const dragStart = useRef({ x: 0, y: 0 });

  // Interactive radiological display controls (real-time Hounsfield Unit windowing)
  const [windowWidth, setWindowWidth] = useState(80);
  const [windowLevel, setWindowLevel] = useState(40);
  const [brightness, setBrightness] = useState(100);
  const [contrast, setContrast] = useState(100);

  const [showHeatmapOverlay, setShowHeatmapOverlay] = useState(study.has_heatmap);
  const [sideBySide, setSideBySide] = useState(true);

  const [huData, setHuData] = useState<{ hu: Float32Array; rows: number; cols: number } | null>(null);
  const [heatmapUrl, setHeatmapUrl] = useState<string | null>(null);
  const [huProbeEnabled, setHuProbeEnabled] = useState(true);
  const [probe, setProbe] = useState<{ x: number; y: number; hu: number } | null>(null);
  const [loadingSlice, setLoadingSlice] = useState(true);

  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const activeSliceMeta = study.slices[sliceIndex];
  const fallbackRows = activeSliceMeta?.rows;
  const fallbackCols = activeSliceMeta?.cols;

  useEffect(() => {
    setSliceIndex(study.suspicious_slice_index ?? 0);
  }, [study.id, study.suspicious_slice_index]);

  // Fetch exact decoded Float32 Hounsfield Unit array for real-time windowing & pixel probing
  useEffect(() => {
    let active = true;
    setLoadingSlice(true);
    setProbe(null);
    fetchAuthorizedBuffer(`/api/scans/${study.id}/slices/${sliceIndex}/hu`)
      .then(({ buffer, rows, cols }) => {
        if (!active) return;
        const r = rows || fallbackRows || 128;
        const c = cols || fallbackCols || 128;
        const hu = new Float32Array(buffer, 0, Math.floor(buffer.byteLength / Float32Array.BYTES_PER_ELEMENT));
        setHuData({ hu, rows: r, cols: c });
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

  // Render exact WL/WW windowed CT slice onto Canvas
  useEffect(() => {
    if (!huData || !canvasRef.current) return;
    const { hu, rows, cols } = huData;
    const canvas = canvasRef.current;
    if (canvas.width !== cols) canvas.width = cols;
    if (canvas.height !== rows) canvas.height = rows;
    const ctx = canvas.getContext("2d");
    if (!ctx) return;

    const imgData = ctx.createImageData(cols, rows);
    renderWindowedRgba(hu, rows, cols, windowLevel, windowWidth, brightness, contrast, imgData.data);
    ctx.putImageData(imgData, 0, 0);
  }, [huData, windowLevel, windowWidth, brightness, contrast, loadingSlice]);

  const applyPreset = (wl: number, ww: number) => {
    setWindowLevel(wl);
    setWindowWidth(ww);
  };

  const resetView = () => {
    setZoom(1);
    setPan({ x: 0, y: 0 });
    setBrightness(100);
    setContrast(100);
    applyPreset(40, 80);
  };

  const handleMouseMoveCanvas = (e: React.MouseEvent<HTMLCanvasElement>) => {
    if (!huProbeEnabled || !huData || !canvasRef.current) return;
    const rect = canvasRef.current.getBoundingClientRect();
    const coords = computeCanvasImageCoords(e.clientX, e.clientY, rect, huData.cols, huData.rows);
    if (!coords) {
      setProbe(null);
      return;
    }
    const idx = coords.y * huData.cols + coords.x;
    if (idx >= 0 && idx < huData.hu.length && Number.isFinite(huData.hu[idx])) {
      setProbe({ x: coords.x, y: coords.y, hu: huData.hu[idx] });
    } else {
      setProbe(null);
    }
  };

  return (
    <div className="bg-slate-950 text-slate-100 rounded-xl border border-slate-800 overflow-hidden">
      {/* Toolbar */}
      <div className="relative z-20 flex flex-wrap items-center justify-between gap-3 px-4 py-3 bg-slate-900 border-b border-slate-800">
        <div className="flex flex-wrap items-center gap-2">
          <span className="text-xs font-mono text-teal-400 mr-1 whitespace-nowrap">
            CT Windowing · {study.source_format}
          </span>
          {CT_WINDOW_PRESETS.map((p) => {
            const isActive = windowLevel === p.wl && windowWidth === p.ww;
            return (
              <button
                key={p.id}
                type="button"
                aria-pressed={isActive}
                onClick={() => applyPreset(p.wl, p.ww)}
                className={`px-2.5 py-1.5 text-xs font-medium rounded-md transition-colors whitespace-nowrap shrink-0 cursor-pointer ${
                  isActive
                    ? "bg-teal-600 text-white"
                    : "bg-slate-800 text-slate-300 hover:bg-slate-700"
                }`}
              >
                {p.label}
              </button>
            );
          })}
        </div>

        <div className="flex items-center gap-2">
          <button
            type="button"
            aria-pressed={huProbeEnabled}
            onClick={() => {
              setHuProbeEnabled((prev) => {
                if (prev) setProbe(null);
                return !prev;
              });
            }}
            className={`px-2.5 py-1.5 text-xs font-medium rounded-md flex items-center gap-1.5 whitespace-nowrap shrink-0 cursor-pointer transition-colors ${
              huProbeEnabled
                ? "bg-teal-600 text-white"
                : "bg-slate-800 text-slate-300 hover:bg-slate-700"
            }`}
            title="Toggle Hounsfield Unit (HU) Pixel Probe"
          >
            <Crosshair className="w-3.5 h-3.5" /> HU Probe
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
                <Layers className="w-3.5 h-3.5" /> Heatmap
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
            Slice {sliceIndex + 1}/{study.num_slices} · WL {windowLevel} / WW {windowWidth} · {Math.round(zoom * 100)}%
          </div>

          {huProbeEnabled && probe && (
            <div className="absolute bottom-2.5 left-3 z-10 text-xs font-mono tabular-nums px-2 py-1 rounded bg-black/80 text-teal-300 border border-slate-800 pointer-events-none">
              HU Probe: ({probe.x}, {probe.y}) · {probe.hu.toFixed(1)} {study.hu_calibrated ? "HU" : "pHU"}
            </div>
          )}

          {activeSliceMeta && (
            <div className="absolute bottom-2.5 right-3 z-10 text-xs font-mono tabular-nums px-2 py-1 rounded bg-black/75 text-slate-400 pointer-events-none">
              {activeSliceMeta.cols}×{activeSliceMeta.rows} px
            </div>
          )}

          {loadingSlice && (
            <span className="text-slate-400 text-xs font-mono">Decoding CT Hounsfield matrix...</span>
          )}

          <canvas
            ref={canvasRef}
            onMouseMove={handleMouseMoveCanvas}
            onMouseLeave={() => setProbe(null)}
            style={{
              transform: `translate(${pan.x}px, ${pan.y}px) scale(${zoom})`,
              imageRendering: "pixelated",
            }}
            className={
              loadingSlice
                ? "hidden"
                : `h-80 w-80 object-contain transition-transform duration-75 ${
                    huProbeEnabled ? "cursor-crosshair" : "cursor-default"
                  }`
            }
          />

          {!sideBySide && showHeatmapOverlay && heatmapUrl && (
            <img
              src={heatmapUrl}
              alt="Grad-CAM Spatial Activation Overlay"
              referrerPolicy="no-referrer"
              style={{ transform: `translate(${pan.x}px, ${pan.y}px) scale(${zoom})` }}
              className="absolute h-80 w-80 object-contain opacity-50 pointer-events-none"
            />
          )}
        </div>

        {sideBySide && showHeatmapOverlay && heatmapUrl && (
          <div className="relative h-96 bg-black rounded-lg border border-slate-800 overflow-hidden flex items-center justify-center">
            <div className="absolute top-2.5 left-3 z-10 text-xs font-mono px-2 py-1 rounded bg-black/75 text-teal-300">
              AI Spatial Activation · Slice #{(study.suspicious_slice_index ?? 0) + 1}
            </div>
            <img
              src={heatmapUrl}
              alt="AI Spatial Activation Map"
              referrerPolicy="no-referrer"
              style={{ transform: `translate(${pan.x}px, ${pan.y}px) scale(${zoom})` }}
              className="h-80 w-80 object-contain"
            />
          </div>
        )}
      </div>

      {/* HU Probe Readout Bar */}
      <div className="flex flex-wrap items-center justify-between gap-2 px-4 py-2.5 bg-slate-900/80 border-t border-slate-800 text-xs font-mono tabular-nums">
        <div className="flex items-center gap-2 text-slate-300">
          <Crosshair className="w-3.5 h-3.5 text-teal-400 shrink-0" />
          <span className="font-semibold text-teal-300">HU Probe:</span>
          {!huProbeEnabled ? (
            <span className="text-slate-400">Disabled — click HU Probe in the toolbar to enable.</span>
          ) : probe ? (
            <span className="text-slate-100">
              Pixel ({probe.x}, {probe.y}) ·{" "}
              <strong className="text-teal-300">
                {probe.hu.toFixed(1)} {study.hu_calibrated ? "HU" : "pHU"}
              </strong>
            </span>
          ) : (
            <span className="text-slate-400">Move cursor over the CT scan to read coordinates &amp; HU.</span>
          )}
        </div>
        <span className="text-slate-400">
          {study.hu_calibrated
            ? "Calibrated DICOM HU (RescaleSlope / RescaleIntercept)"
            : "Uncalibrated 8-bit raster (pHU approximation; upload DICOM for true HU)"}
        </span>
      </div>

      {/* Sliders */}
      <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-5 gap-4 px-4 py-3.5 bg-slate-900 border-t border-slate-800 text-xs font-mono tabular-nums">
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
          <label className="block text-slate-400 mb-1.5">Window Level: {windowLevel} HU</label>
          <input
            type="range"
            min={-200}
            max={1000}
            step={1}
            value={windowLevel}
            onChange={(e) => setWindowLevel(Number(e.target.value))}
            aria-label="Window Level"
            className="w-full accent-teal-500 cursor-pointer"
          />
        </div>
        <div>
          <label className="block text-slate-400 mb-1.5">Window Width: {windowWidth} HU</label>
          <input
            type="range"
            min={4}
            max={3000}
            step={1}
            value={windowWidth}
            onChange={(e) => setWindowWidth(Number(e.target.value))}
            aria-label="Window Width"
            className="w-full accent-teal-500 cursor-pointer"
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
