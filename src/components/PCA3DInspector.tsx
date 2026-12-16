import { useEffect, useMemo, useRef, useState } from 'react';
import { Check, Compass, Copy, RotateCw, Shuffle, ZoomIn, ZoomOut } from 'lucide-react';
import {
  beginCameraDrag,
  createSpringCamera,
  endCameraDrag,
  moveCameraDrag,
  setCameraTarget,
  stepSpringCamera
} from '../engine/cameraSpring';
import {
  computeHighDimPCA,
  HIGH_DIM_DATASETS,
  type HighDimDatasetKey
} from '../engine/pcaHighDim';

const CLASS_COLORS = ['#38bdf8', '#10b981', '#f59e0b'] as const;

function proj3D(
  x: number,
  y: number,
  z: number,
  az: number,
  el: number,
  zoom: number,
  cx: number,
  cy: number,
  scale: number
) {
  const rx = x * Math.cos(az) - z * Math.sin(az);
  const rz = x * Math.sin(az) + z * Math.cos(az);
  const ry = y * Math.cos(el) - rz * Math.sin(el);
  const rz2 = y * Math.sin(el) + rz * Math.cos(el);
  const persp = 3.2 / Math.max(1.1, 3.6 - rz2);
  return {
    sx: cx + rx * persp * scale * zoom,
    sy: cy - ry * persp * scale * zoom,
    depth: rz2
  };
}

export function PCA3DInspector() {
  const [datasetKey, setDatasetKey] = useState<HighDimDatasetKey>('wine_chem');
  const [standardize, setStandardize] = useState(true);
  const [noiseSigma, setNoiseSigma] = useState(0.22);
  const [seed, setSeed] = useState(42);
  const [varianceTarget, setVarianceTarget] = useState(0.88);
  const [selectionMode, setSelectionMode] = useState<'variance' | 'manual_k'>('variance');
  const [manualK, setManualK] = useState(3);
  const [showBiplot, setShowBiplot] = useState(true);
  const [showResiduals, setShowResiduals] = useState(true);
  const [autoOrbit, setAutoOrbit] = useState(true);
  const [copiedLatex, setCopiedLatex] = useState(false);
  const [hoveredId, setHoveredId] = useState<number | null>(null);

  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const camRef = useRef(
    createSpringCamera({
      az: 0.62,
      el: 0.44,
      zoom: 1.0,
      minEl: -1.35,
      maxEl: 1.35,
      minZoom: 0.65,
      maxZoom: 1.9
    })
  );

  const pca = useMemo(
    () => computeHighDimPCA(datasetKey, standardize, noiseSigma, seed),
    [datasetKey, standardize, noiseSigma, seed]
  );

  const autoK = useMemo(() => {
    const idx = pca.cumulativeRatios.findIndex((c) => c >= varianceTarget - 1e-6);
    return idx === -1 ? pca.meta.dimensions : idx + 1;
  }, [pca.cumulativeRatios, pca.meta.dimensions, varianceTarget]);

  const kRetained = selectionMode === 'variance' ? autoK : Math.min(manualK, pca.meta.dimensions);
  const retainedVariance = pca.cumulativeRatios[kRetained - 1] ?? 1;
  const reconstructionError = Math.sqrt(Math.max(0, 1 - retainedVariance));
  const dimsSavedPct = Math.round(((pca.meta.dimensions - kRetained) / pca.meta.dimensions) * 100);

  // Smooth interpolated state for point positions, subspace collapse, and biplot loadings
  const animStateRef = useRef({
    curPoints: pca.points.map((p) => [...p.pc3] as [number, number, number]),
    tgtPoints: pca.points.map((p) => [...p.pc3] as [number, number, number]),
    classes: pca.points.map((p) => p.cls),
    ids: pca.points.map((p) => p.id),
    w2Cur: kRetained >= 2 ? 1 : 0,
    w2Tgt: kRetained >= 2 ? 1 : 0,
    w3Cur: kRetained >= 3 ? 1 : 0,
    w3Tgt: kRetained >= 3 ? 1 : 0,
    showBiplot: true,
    showResiduals: true,
    autoOrbit: true,
    loadings: pca.loadings.slice(0, 5),
    screenPts: [] as Array<{ id: number; sx: number; sy: number }>,
    hoveredId: null as number | null
  });

  useEffect(() => {
    const st = animStateRef.current;
    st.tgtPoints = pca.points.map((p) => [...p.pc3] as [number, number, number]);
    if (st.curPoints.length !== st.tgtPoints.length) {
      st.curPoints = st.tgtPoints.map((p) => [...p] as [number, number, number]);
    }
    st.classes = pca.points.map((p) => p.cls);
    st.ids = pca.points.map((p) => p.id);
    st.loadings = pca.loadings.slice(0, 5);
  }, [pca]);

  useEffect(() => {
    const st = animStateRef.current;
    st.w2Tgt = kRetained >= 2 ? 1 : 0;
    st.w3Tgt = kRetained >= 3 ? 1 : 0;
    st.showBiplot = showBiplot;
    st.showResiduals = showResiduals;
    st.autoOrbit = autoOrbit;
  }, [kRetained, showBiplot, showResiduals, autoOrbit]);

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext('2d');
    if (!ctx) return;

    let rafId = 0;
    let lastTs = performance.now();
    let drag: { x: number; y: number } | null = null;

    const onPointerDown = (e: PointerEvent) => {
      drag = { x: e.clientX, y: e.clientY };
      beginCameraDrag(camRef.current);
      canvas.setPointerCapture(e.pointerId);
    };

    const onPointerMove = (e: PointerEvent) => {
      const rect = canvas.getBoundingClientRect();
      const px = e.clientX - rect.left;
      const py = e.clientY - rect.top;

      let closestId: number | null = null;
      let bestDist = 14;
      for (const sp of animStateRef.current.screenPts) {
        const d = Math.hypot(px - sp.sx, py - sp.sy);
        if (d < bestDist) {
          bestDist = d;
          closestId = sp.id;
        }
      }
      animStateRef.current.hoveredId = closestId;
      setHoveredId(closestId);

      if (!drag) return;
      moveCameraDrag(camRef.current, e.clientX - drag.x, e.clientY - drag.y, 0.0095);
      drag = { x: e.clientX, y: e.clientY };
    };

    const onPointerUp = () => {
      if (drag) {
        endCameraDrag(camRef.current);
        drag = null;
      }
    };

    canvas.addEventListener('pointerdown', onPointerDown);
    canvas.addEventListener('pointermove', onPointerMove);
    canvas.addEventListener('pointerup', onPointerUp);
    canvas.addEventListener('pointercancel', onPointerUp);

    const render = (now: number) => {
      const dt = (now - lastTs) / 1000;
      lastTs = now;
      const st = animStateRef.current;
      stepSpringCamera(camRef.current, dt, st.autoOrbit ? 0.24 : 0);

      // Smoothly morph points and subspace dimension projections
      for (let i = 0; i < st.tgtPoints.length; i++) {
        const cur = st.curPoints[i];
        const tgt = st.tgtPoints[i];
        cur[0] += (tgt[0] - cur[0]) * 0.16;
        cur[1] += (tgt[1] - cur[1]) * 0.16;
        cur[2] += (tgt[2] - cur[2]) * 0.16;
      }
      st.w2Cur += (st.w2Tgt - st.w2Cur) * 0.14;
      st.w3Cur += (st.w3Tgt - st.w3Cur) * 0.14;

      const rect = canvas.getBoundingClientRect();
      const dpr = Math.min(window.devicePixelRatio || 1, 2);
      const W = Math.max(320, rect.width);
      const H = Math.max(300, rect.height);
      if (canvas.width !== Math.round(W * dpr) || canvas.height !== Math.round(H * dpr)) {
        canvas.width = Math.round(W * dpr);
        canvas.height = Math.round(H * dpr);
      }

      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
      const gradBg = ctx.createRadialGradient(W * 0.5, H * 0.5, 22, W * 0.5, H * 0.5, Math.max(W, H) * 0.68);
      gradBg.addColorStop(0, '#101829');
      gradBg.addColorStop(1, '#060A12');
      ctx.fillStyle = gradBg;
      ctx.fillRect(0, 0, W, H);

      const cam = camRef.current;
      const cx = W * 0.5;
      const cy = H * 0.54;
      const scale = Math.min(W, H) * 0.28;

      // 3D Floor Grid along PC1 (x) and PC2 (z)
      ctx.strokeStyle = 'rgba(148, 163, 184, 0.13)';
      ctx.lineWidth = 1;
      for (let g = -1.2; g <= 1.21; g += 0.4) {
        const a = proj3D(g, 0, -1.2, cam.az, cam.el, cam.zoom, cx, cy, scale);
        const b = proj3D(g, 0, 1.2, cam.az, cam.el, cam.zoom, cx, cy, scale);
        const c = proj3D(-1.2, 0, g, cam.az, cam.el, cam.zoom, cx, cy, scale);
        const d = proj3D(1.2, 0, g, cam.az, cam.el, cam.zoom, cx, cy, scale);
        ctx.beginPath();
        ctx.moveTo(a.sx, a.sy);
        ctx.lineTo(b.sx, b.sy);
        ctx.moveTo(c.sx, c.sy);
        ctx.lineTo(d.sx, d.sy);
        ctx.stroke();
      }

      // 3D Principal Component Coordinate Triad (PC1 -> X, PC3 -> Y, PC2 -> Z)
      const origin = proj3D(0, 0, 0, cam.az, cam.el, cam.zoom, cx, cy, scale);
      const drawAxis = (tx: number, ty: number, tz: number, col: string, lbl: string, active: boolean) => {
        const tip = proj3D(tx, ty, tz, cam.az, cam.el, cam.zoom, cx, cy, scale);
        ctx.save();
        ctx.globalAlpha = active ? 0.95 : 0.35;
        ctx.strokeStyle = col;
        ctx.lineWidth = active ? 2.1 : 1.2;
        if (!active) ctx.setLineDash([4, 4]);
        ctx.beginPath();
        ctx.moveTo(origin.sx, origin.sy);
        ctx.lineTo(tip.sx, tip.sy);
        ctx.stroke();
        ctx.fillStyle = col;
        ctx.font = '600 10.5px "IBM Plex Mono", monospace';
        ctx.fillText(lbl, tip.sx + 5, tip.sy - 4);
        ctx.restore();
      };

      drawAxis(1.25, 0, 0, '#38bdf8', 'PC1', true);
      drawAxis(0, 0, 1.25, '#10b981', 'PC2', st.w2Tgt > 0.5);
      drawAxis(0, 1.15, 0, '#f59e0b', 'PC3', st.w3Tgt > 0.5);

      // Build depth-sorted sample markers + optional orthogonal residual drops
      const items = st.curPoints.map((pt, idx) => {
        // Mapping: x = PC1, z = PC2, y = PC3
        const full = proj3D(pt[0], pt[2], pt[1], cam.az, cam.el, cam.zoom, cx, cy, scale);
        const sub = proj3D(
          pt[0],
          pt[2] * st.w3Cur,
          pt[1] * st.w2Cur,
          cam.az,
          cam.el,
          cam.zoom,
          cx,
          cy,
          scale
        );
        return {
          idx,
          id: st.ids[idx],
          cls: st.classes[idx],
          full,
          sub
        };
      });
      items.sort((a, b) => a.sub.depth - b.sub.depth);

      const nextScreenPts: Array<{ id: number; sx: number; sy: number }> = [];
      for (const item of items) {
        const col = CLASS_COLORS[item.cls] || '#38bdf8';
        const isHov = st.hoveredId === item.id;

        if (st.showResiduals && (st.w3Cur < 0.95 || st.w2Cur < 0.95)) {
          // Subtle ghost anchor at original 3D PC coordinate + orthogonal drop to retained subspace
          ctx.save();
          ctx.setLineDash([2.5, 3]);
          ctx.strokeStyle = 'rgba(248, 250, 252, 0.24)';
          ctx.lineWidth = 1;
          ctx.beginPath();
          ctx.moveTo(item.full.sx, item.full.sy);
          ctx.lineTo(item.sub.sx, item.sub.sy);
          ctx.stroke();
          ctx.restore();

          ctx.beginPath();
          ctx.arc(item.full.sx, item.full.sy, 2.0, 0, Math.PI * 2);
          ctx.fillStyle = 'rgba(148, 163, 184, 0.35)';
          ctx.fill();
        }

        if (isHov) {
          ctx.beginPath();
          ctx.arc(item.sub.sx, item.sub.sy, 9.5, 0, Math.PI * 2);
          ctx.strokeStyle = '#ffffff';
          ctx.lineWidth = 1.6;
          ctx.stroke();
        }

        ctx.beginPath();
        ctx.arc(item.sub.sx, item.sub.sy, isHov ? 5.6 : 4.1, 0, Math.PI * 2);
        ctx.fillStyle = col;
        ctx.fill();
        ctx.lineWidth = 1.0;
        ctx.strokeStyle = '#070B12';
        ctx.stroke();

        nextScreenPts.push({ id: item.id, sx: item.sub.sx, sy: item.sub.sy });
      }
      st.screenPts = nextScreenPts;

      // Top 5 Original Feature Loading Vectors (3D Biplot arrows)
      if (st.showBiplot) {
        for (const ld of st.loadings) {
          const lx = ld.vec[0] * 1.35;
          const lz = ld.vec[1] * 1.35 * st.w2Cur;
          const ly = ld.vec[2] * 1.35 * st.w3Cur;
          const tip = proj3D(lx, ly, lz, cam.az, cam.el, cam.zoom, cx, cy, scale);

          ctx.strokeStyle = 'rgba(244, 63, 94, 0.85)';
          ctx.lineWidth = 1.8;
          ctx.beginPath();
          ctx.moveTo(origin.sx, origin.sy);
          ctx.lineTo(tip.sx, tip.sy);
          ctx.stroke();

          ctx.beginPath();
          ctx.arc(tip.sx, tip.sy, 3.2, 0, Math.PI * 2);
          ctx.fillStyle = '#fb7185';
          ctx.fill();

          ctx.fillStyle = '#fecdd3';
          ctx.font = '600 10px "IBM Plex Mono", monospace';
          ctx.fillText(ld.name, tip.sx + 5, tip.sy - 3);
        }
      }

      rafId = requestAnimationFrame(render);
    };

    rafId = requestAnimationFrame(render);
    return () => {
      cancelAnimationFrame(rafId);
      canvas.removeEventListener('pointerdown', onPointerDown);
      canvas.removeEventListener('pointermove', onPointerMove);
      canvas.removeEventListener('pointerup', onPointerUp);
      canvas.removeEventListener('pointercancel', onPointerUp);
    };
  }, []);

  const hoveredSample = hoveredId ? pca.points.find((p) => p.id === hoveredId) : null;

  return (
    <div
      id="pca-inspector"
      className="lg:col-span-2 bg-white dark:bg-slate-900 border border-slate-200 dark:border-slate-800 rounded-xl p-5 sm:p-6 shadow-xs dark:shadow-none scroll-mt-20"
    >
      {/* Inspector Header */}
      <div className="flex flex-col lg:flex-row lg:items-center justify-between gap-4 pb-4 mb-5 border-b border-slate-200 dark:border-slate-800">
        <div>
          <div className="text-xs font-mono-tabular text-blue-700 dark:text-sky-400 font-semibold mb-1">
            Instrument 05 · High-Dimensional Subspace Projection
          </div>
          <h3 className="font-display text-xl sm:text-2xl font-bold text-slate-900 dark:text-slate-50">
            Interactive PCA 3D Projection &amp; Variance Inspector
          </h3>
        </div>

        <div className="flex flex-wrap items-center gap-2">
          <button
            type="button"
            onClick={() => {
              const latex =
                '\\mathbf{Z}_k = \\mathbf{X}\\mathbf{V}_k, \\quad \\frac{\\sum_{j=1}^{k} \\lambda_j}{\\operatorname{tr}(\\Sigma)} \\ge \\tau_{\\text{var}}';
              navigator.clipboard?.writeText(latex).catch(() => {});
              setCopiedLatex(true);
              setTimeout(() => setCopiedLatex(false), 1600);
            }}
            className="inline-flex items-center gap-1.5 px-3 py-1.5 text-xs font-medium rounded-md border border-slate-200 dark:border-slate-700 text-slate-700 dark:text-slate-200 hover:border-blue-600 cursor-pointer whitespace-nowrap shrink-0"
          >
            {copiedLatex ? <Check className="w-3.5 h-3.5 text-emerald-500" /> : <Copy className="w-3.5 h-3.5" />}
            <span>{copiedLatex ? 'Copied LaTeX' : 'Copy PCA LaTeX'}</span>
          </button>

          <button
            type="button"
            onClick={() => setAutoOrbit((v) => !v)}
            className={`inline-flex items-center gap-1.5 px-2.5 py-1.5 text-xs font-medium rounded-md cursor-pointer transition-colors whitespace-nowrap shrink-0 ${
              autoOrbit
                ? 'bg-sky-600 text-white hover:bg-sky-700'
                : 'border border-slate-200 dark:border-slate-700 text-slate-700 dark:text-slate-300'
            }`}
          >
            <RotateCw className={`w-3.5 h-3.5 ${autoOrbit ? 'animate-spin' : ''}`} style={autoOrbit ? { animationDuration: '6s' } : undefined} />
            <span>{autoOrbit ? 'Auto-Orbit: On' : 'Auto-Orbit'}</span>
          </button>

          <button
            type="button"
            onClick={() => setCameraTarget(camRef.current, { zoom: camRef.current.targetZoom * 1.15 })}
            className="p-1.5 rounded-md border border-slate-200 dark:border-slate-700 text-slate-700 dark:text-slate-300 hover:border-blue-600 cursor-pointer"
            title="Zoom In"
          >
            <ZoomIn className="w-3.5 h-3.5" />
          </button>
          <button
            type="button"
            onClick={() => setCameraTarget(camRef.current, { zoom: camRef.current.targetZoom * 0.87 })}
            className="p-1.5 rounded-md border border-slate-200 dark:border-slate-700 text-slate-700 dark:text-slate-300 hover:border-blue-600 cursor-pointer"
            title="Zoom Out"
          >
            <ZoomOut className="w-3.5 h-3.5" />
          </button>
          <button
            type="button"
            onClick={() => setCameraTarget(camRef.current, { az: 0.62, el: 0.44, zoom: 1.0 })}
            className="p-1.5 rounded-md border border-slate-200 dark:border-slate-700 text-slate-700 dark:text-slate-300 hover:border-blue-600 cursor-pointer"
            title="Reset 3D Camera"
          >
            <Compass className="w-3.5 h-3.5" />
          </button>
        </div>
      </div>

      {/* Main 2-Zone Inspector Split */}
      <div className="grid grid-cols-1 lg:grid-cols-12 gap-6 items-start">
        {/* Left: 3D Projection Stage + Interactive Scree Plot */}
        <div className="lg:col-span-7 space-y-4">
          <div className="relative rounded-lg overflow-hidden border border-slate-800">
            <canvas
              ref={canvasRef}
              className="w-full h-[380px] block cursor-grab touch-none"
              aria-label="Interactive 3D Principal Component Analysis projection space"
            />
            <div className="pointer-events-none absolute top-3 left-3 bg-slate-950/75 backdrop-blur-md border border-slate-700/70 rounded-md px-2.5 py-1 text-[11px] font-mono-tabular text-slate-200">
              {pca.meta.label} · Retained k = <span className="text-sky-300 font-semibold">{kRetained}/{pca.meta.dimensions}</span> ({(retainedVariance * 100).toFixed(1)}% var)
            </div>
            <div className="pointer-events-none absolute bottom-3 right-3 bg-slate-950/75 backdrop-blur-md border border-slate-700/70 rounded-md px-2.5 py-1 text-[11px] font-mono-tabular text-emerald-300 max-w-[360px] truncate">
              {hoveredSample
                ? `#${hoveredSample.id} (${pca.meta.classLabels[hoveredSample.cls]}) · PC=[${hoveredSample.scores.map((s) => s.toFixed(1)).join(', ')}]`
                : kRetained < 3
                  ? `Subspace collapsed to ${kRetained}D · Recon Loss ${(reconstructionError * 100).toFixed(1)}%`
                  : 'Drag to orbit 3D PC1–PC3 subspace · Hover samples to inspect'}
            </div>
          </div>

          {/* Interactive Scree & Cumulative Variance Bar Plot */}
          <div className="rounded-lg bg-slate-950 border border-slate-800 p-4">
            <div className="flex flex-wrap items-center justify-between gap-2 text-[11px] font-mono-tabular text-slate-400 mb-3">
              <span>Scree Spectrum &amp; Cumulative Variance (Click any PC bar to select k)</span>
              <span className="text-amber-300">
                Target τ = {(varianceTarget * 100).toFixed(0)}% · Active k = {kRetained}
              </span>
            </div>

            <div className="relative h-28 flex items-end gap-1.5 pt-4 pb-1 px-1">
              {/* Dashed Horizontal Target Threshold Line */}
              <div
                aria-hidden="true"
                className="pointer-events-none absolute left-0 right-0 border-t border-dashed border-amber-400/70 z-10"
                style={{ bottom: `${Math.round(varianceTarget * 100)}%` }}
              />
              {pca.explainedRatios.map((ratio, idx) => {
                const comp = idx + 1;
                const cum = pca.cumulativeRatios[idx];
                const isKept = comp <= kRetained;
                return (
                  <button
                    key={comp}
                    type="button"
                    onClick={() => {
                      setSelectionMode('manual_k');
                      setManualK(comp);
                    }}
                    title={`PC${comp}: ${(ratio * 100).toFixed(1)}% individual · ${(cum * 100).toFixed(1)}% cumulative`}
                    className="group flex-1 h-full flex flex-col justify-end items-center gap-1 cursor-pointer relative"
                  >
                    {/* Cumulative marker dot */}
                    <span
                      className={`absolute w-2 h-2 rounded-full z-20 transition-transform group-hover:scale-125 ${
                        isKept ? 'bg-amber-400' : 'bg-slate-600'
                      }`}
                      style={{ bottom: `calc(${Math.round(cum * 100)}% - 4px)` }}
                    />
                    {/* Individual eigenvalue variance bar */}
                    <div
                      className={`w-full rounded-t transition-all duration-200 ${
                        isKept
                          ? 'bg-sky-500/85 group-hover:bg-sky-400'
                          : 'bg-slate-800 group-hover:bg-slate-700'
                      }`}
                      style={{ height: `${Math.max(4, Math.round(ratio * 100))}%` }}
                    />
                  </button>
                );
              })}
            </div>

            <div className="flex gap-1.5 px-1 pt-1.5 border-t border-slate-800 text-[10px] font-mono-tabular text-slate-400">
              {pca.explainedRatios.map((_, idx) => (
                <span
                  key={idx}
                  className={`flex-1 text-center ${idx + 1 <= kRetained ? 'text-sky-300 font-semibold' : ''}`}
                >
                  PC{idx + 1}
                </span>
              ))}
            </div>
          </div>
        </div>

        {/* Right: Feature Controls, Live Variance Explained Sliders & Loadings */}
        <div className="lg:col-span-5 space-y-4">
          {/* Dataset & Scaling Bar */}
          <div className="rounded-lg bg-slate-50 dark:bg-slate-800/40 border border-slate-200 dark:border-slate-800 p-4 space-y-3">
            <div className="flex items-center justify-between gap-2">
              <label htmlFor="pca-dataset" className="text-xs font-mono-tabular font-semibold text-slate-700 dark:text-slate-200">
                High-Dimensional Dataset
              </label>
              <button
                type="button"
                onClick={() => setSeed((s) => s + 13)}
                className="inline-flex items-center gap-1 px-2.5 py-1 rounded border border-slate-200 dark:border-slate-700 bg-white dark:bg-slate-900 text-[11px] font-medium text-slate-700 dark:text-slate-200 hover:border-blue-600 cursor-pointer"
              >
                <Shuffle className="w-3 h-3" />
                <span>Resample</span>
              </button>
            </div>

            <select
              id="pca-dataset"
              value={datasetKey}
              onChange={(e) => setDatasetKey(e.target.value as HighDimDatasetKey)}
              className="w-full rounded-lg border border-slate-200 dark:border-slate-700 bg-white dark:bg-slate-900 px-3 py-2 text-xs font-medium text-slate-900 dark:text-slate-100"
            >
              {Object.values(HIGH_DIM_DATASETS).map((ds) => (
                <option key={ds.key} value={ds.key}>
                  {ds.label} — {ds.samples} samples × {ds.dimensions} features
                </option>
              ))}
            </select>

            <p className="text-xs text-slate-600 dark:text-slate-400 leading-relaxed">
              {pca.meta.summary}
            </p>

            <div className="grid grid-cols-2 gap-2 pt-1">
              <button
                type="button"
                onClick={() => setStandardize(true)}
                className={`py-2 px-3 rounded-md text-xs font-medium border cursor-pointer transition-colors ${
                  standardize
                    ? 'bg-blue-700 text-white border-blue-700 dark:bg-sky-500 dark:text-slate-950 dark:border-sky-500 font-semibold'
                    : 'bg-white dark:bg-slate-900 border-slate-200 dark:border-slate-700 text-slate-700 dark:text-slate-300'
                }`}
              >
                StandardScaler (Z-Score)
              </button>
              <button
                type="button"
                onClick={() => setStandardize(false)}
                className={`py-2 px-3 rounded-md text-xs font-medium border cursor-pointer transition-colors ${
                  !standardize
                    ? 'bg-amber-600 text-white border-amber-600 font-semibold'
                    : 'bg-white dark:bg-slate-900 border-slate-200 dark:border-slate-700 text-slate-700 dark:text-slate-300'
                }`}
              >
                Raw Unscaled Covariance
              </button>
            </div>
          </div>

          {/* Live Variance Explained & Component Retention Sliders */}
          <div className="rounded-lg bg-slate-50 dark:bg-slate-800/40 border border-slate-200 dark:border-slate-800 p-4 space-y-3.5 text-xs font-mono-tabular">
            <div>
              <div className="flex items-center justify-between text-slate-700 dark:text-slate-200 mb-1">
                <span>Variance Explained Target (τ)</span>
                <span className="font-bold text-blue-700 dark:text-sky-400">
                  {(varianceTarget * 100).toFixed(0)}% → k* = {autoK} PCs
                </span>
              </div>
              <input
                type="range"
                min={0.5}
                max={0.99}
                step={0.01}
                value={varianceTarget}
                onChange={(e) => {
                  setSelectionMode('variance');
                  setVarianceTarget(parseFloat(e.target.value));
                }}
                className="w-full"
              />
            </div>

            <div>
              <div className="flex items-center justify-between text-slate-700 dark:text-slate-200 mb-1">
                <span>Retained Components (k)</span>
                <span className="font-bold text-emerald-700 dark:text-emerald-400">
                  k = {kRetained} of {pca.meta.dimensions} ({selectionMode === 'variance' ? 'Auto τ' : 'Manual'})
                </span>
              </div>
              <input
                type="range"
                min={1}
                max={pca.meta.dimensions}
                step={1}
                value={kRetained}
                onChange={(e) => {
                  setSelectionMode('manual_k');
                  setManualK(parseInt(e.target.value, 10));
                }}
                className="w-full"
              />
            </div>

            <div>
              <div className="flex items-center justify-between text-slate-700 dark:text-slate-200 mb-1">
                <span>Feature Noise Perturbation σ</span>
                <span className="font-semibold text-slate-900 dark:text-slate-100">{noiseSigma.toFixed(2)}</span>
              </div>
              <input
                type="range"
                min={0.05}
                max={0.85}
                step={0.05}
                value={noiseSigma}
                onChange={(e) => setNoiseSigma(parseFloat(e.target.value))}
                className="w-full"
              />
            </div>

            <div className="flex flex-wrap gap-2 pt-1">
              <button
                type="button"
                onClick={() => setShowBiplot((v) => !v)}
                className={`flex-1 py-1.5 px-2.5 rounded text-[11px] font-medium border cursor-pointer ${
                  showBiplot
                    ? 'bg-rose-700 text-white border-rose-700'
                    : 'bg-white dark:bg-slate-900 border-slate-200 dark:border-slate-700 text-slate-700 dark:text-slate-300'
                }`}
              >
                {showBiplot ? 'Biplot Vectors: On' : 'Biplot Vectors: Off'}
              </button>
              <button
                type="button"
                onClick={() => setShowResiduals((v) => !v)}
                className={`flex-1 py-1.5 px-2.5 rounded text-[11px] font-medium border cursor-pointer ${
                  showResiduals
                    ? 'bg-slate-900 text-white border-slate-900 dark:bg-sky-600 dark:border-sky-600'
                    : 'bg-white dark:bg-slate-900 border-slate-200 dark:border-slate-700 text-slate-700 dark:text-slate-300'
                }`}
              >
                {showResiduals ? 'Projection Drops: On' : 'Projection Drops: Off'}
              </button>
            </div>
          </div>

          {/* Live Dimensionality Reduction Summary Metrics */}
          <div className="grid grid-cols-3 border border-slate-200 dark:border-slate-800 rounded-lg divide-x divide-slate-200 dark:divide-slate-800 text-center font-mono-tabular">
            <div className="p-3">
              <div className="text-lg font-bold text-blue-700 dark:text-sky-400">
                {(retainedVariance * 100).toFixed(1)}%
              </div>
              <div className="text-[11px] text-slate-500 dark:text-slate-400">Variance Kept</div>
            </div>
            <div className="p-3">
              <div className="text-lg font-bold text-emerald-700 dark:text-emerald-400">
                {pca.meta.dimensions}D → {kRetained}D
              </div>
              <div className="text-[11px] text-slate-500 dark:text-slate-400">{dimsSavedPct}% Reduced</div>
            </div>
            <div className="p-3">
              <div className="text-lg font-bold text-amber-700 dark:text-amber-400">
                {(reconstructionError * 100).toFixed(1)}%
              </div>
              <div className="text-[11px] text-slate-500 dark:text-slate-400">Rel. Recon Error</div>
            </div>
          </div>

          {/* Top Feature Loadings on PC1, PC2, PC3 */}
          <div className="rounded-lg border border-slate-200 dark:border-slate-800 p-3.5 text-xs font-mono-tabular">
            <div className="flex items-center justify-between text-slate-600 dark:text-slate-400 mb-2">
              <span className="font-semibold text-slate-800 dark:text-slate-200">Top Feature Loadings</span>
              <span>PC1 · PC2 · PC3</span>
            </div>
            <div className="space-y-1.5">
              {pca.loadings.slice(0, 5).map((ld) => (
                <div key={ld.name} className="flex items-center justify-between gap-2 text-[11px]">
                  <span className="text-rose-700 dark:text-rose-400 font-medium truncate">{ld.name}</span>
                  <span className="text-slate-700 dark:text-slate-300 shrink-0">
                    {ld.vec[0].toFixed(2)} · {ld.vec[1].toFixed(2)} · {ld.vec[2].toFixed(2)}
                  </span>
                </div>
              ))}
            </div>
          </div>
        </div>
      </div>
    </div>
  );
}
