import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import {
  Check,
  Compass,
  Copy,
  Pause,
  Play,
  RotateCcw,
  RotateCw,
  SkipForward,
  Volume2,
  VolumeX,
  ZoomIn,
  ZoomOut
} from 'lucide-react';
import {
  beginCameraDrag,
  createSpringCamera,
  endCameraDrag,
  moveCameraDrag,
  setCameraTarget,
  stepSpringCamera
} from '../engine/cameraSpring';
import {
  analyzeLocalGeometry,
  compileLossEquation,
  NON_CONVEX_PRESETS,
  type EvalParams
} from '../engine/mathExpression';
import {
  playConvergenceChord,
  playOptimizerStepTone,
  playProbeTone,
  unlockAudio
} from '../engine/audioSynth';

type SimTab = 'landscape' | 'optimizer' | 'neural';
type SurfaceKind = 'saddle' | 'rosenbrock' | 'multiminima' | 'bowl';
type LandscapeRenderMode = 'shaded' | 'wireframe' | 'contour';
type NeuralPattern = 'xor' | 'rings' | 'spiral' | 'diagonal';
type ActivationKind = 'tanh' | 'relu' | 'sigmoid';

interface OptimizerAgent {
  name: 'SGD' | 'Momentum' | 'Adam';
  color: string;
  x: number;
  z: number;
  vx: number;
  vz: number;
  mx: number;
  mz: number;
  v2x: number;
  v2z: number;
  trail: Array<{ x: number; z: number; loss: number }>;
}

interface MlpModel {
  w1: number[][]; // H x 2
  b1: number[]; // H
  w2: number[]; // H
  b2: number;
  epoch: number;
  lossHistory: number[];
  lastGradNorm: number;
  accuracy: number;
}

interface Sample2D {
  x: number;
  y: number;
  label: 0 | 1;
}

function evalLandscape(kind: SurfaceKind, x: number, z: number): { loss: number; gx: number; gz: number } {
  if (kind === 'saddle') {
    const loss = 0.55 * (x * x - z * z) + 0.16 * (x ** 4 + z ** 4) + 0.52;
    const gx = 1.1 * x + 0.64 * x ** 3;
    const gz = -1.1 * z + 0.64 * z ** 3;
    return { loss, gx, gz };
  }
  if (kind === 'rosenbrock') {
    const dx = 1 - x;
    const dz = z - x * x;
    const loss = 0.12 * dx * dx + 0.55 * dz * dz;
    const gx = -0.24 * dx - 2.2 * x * dz;
    const gz = 1.1 * dz;
    return { loss, gx, gz };
  }
  if (kind === 'multiminima') {
    const f = 2.6;
    const loss = 0.28 * (x * x + z * z) - 0.34 * Math.cos(f * x) * Math.cos(f * z) + 0.35;
    const gx = 0.56 * x + 0.34 * f * Math.sin(f * x) * Math.cos(f * z);
    const gz = 0.56 * z + 0.34 * f * Math.cos(f * x) * Math.sin(f * z);
    return { loss, gx, gz };
  }
  // Anisotropic bowl
  const loss = 0.92 * x * x + 0.14 * z * z;
  const gx = 1.84 * x;
  const gz = 0.28 * z;
  return { loss, gx, gz };
}

function defaultStartFor(kind: SurfaceKind): { x: number; z: number } {
  if (kind === 'saddle') return { x: -1.12, z: 0.14 };
  if (kind === 'rosenbrock') return { x: -1.15, z: 1.05 };
  if (kind === 'multiminima') return { x: -1.25, z: 0.95 };
  return { x: -1.15, z: -1.1 };
}

function createInitialAgents(kind: SurfaceKind, start: { x: number; z: number }): OptimizerAgent[] {
  const l0 = evalLandscape(kind, start.x, start.z).loss;
  return [
    { name: 'SGD', color: '#38bdf8', x: start.x, z: start.z, vx: 0, vz: 0, mx: 0, mz: 0, v2x: 0, v2z: 0, trail: [{ x: start.x, z: start.z, loss: l0 }] },
    { name: 'Momentum', color: '#10b981', x: start.x, z: start.z, vx: 0, vz: 0, mx: 0, mz: 0, v2x: 0, v2z: 0, trail: [{ x: start.x, z: start.z, loss: l0 }] },
    { name: 'Adam', color: '#f59e0b', x: start.x, z: start.z, vx: 0, vz: 0, mx: 0, mz: 0, v2x: 0, v2z: 0, trail: [{ x: start.x, z: start.z, loss: l0 }] }
  ];
}

function project3D(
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
  return { sx: cx + rx * persp * scale * zoom, sy: cy - ry * persp * scale * zoom, depth: rz2 };
}

function unprojectGround(
  sx: number,
  sy: number,
  az: number,
  el: number,
  zoom: number,
  cx: number,
  cy: number,
  scale: number
): { x: number; z: number } | null {
  const u = (sx - cx) / (scale * zoom);
  const v = (cy - sy) / (scale * zoom);
  const denom = v * Math.cos(el) - 3.2 * Math.sin(el);
  if (Math.abs(denom) < 1e-4) return null;
  const rz = (3.6 * v) / denom;
  const persp = 3.2 / Math.max(0.8, 3.6 - rz * Math.cos(el));
  const rx = u / persp;
  const wx = rx * Math.cos(az) + rz * Math.sin(az);
  const wz = -rx * Math.sin(az) + rz * Math.cos(az);
  if (Math.abs(wx) > 1.45 || Math.abs(wz) > 1.45) return null;
  return { x: Math.max(-1.35, Math.min(1.35, wx)), z: Math.max(-1.35, Math.min(1.35, wz)) };
}

function makeNeuralData(pattern: NeuralPattern): Sample2D[] {
  const pts: Sample2D[] = [];
  let s = 1337;
  const rnd = () => {
    s = (s * 1664525 + 1013904223) >>> 0;
    return s / 4294967296;
  };
  const n = 96;
  for (let i = 0; i < n; i++) {
    if (pattern === 'xor') {
      const qx = i % 2 === 0 ? 1 : -1;
      const qy = (i >> 1) % 2 === 0 ? 1 : -1;
      const x = qx * (0.26 + rnd() * 0.64);
      const y = qy * (0.26 + rnd() * 0.64);
      pts.push({ x, y, label: qx * qy > 0 ? 1 : 0 });
    } else if (pattern === 'rings') {
      const cls: 0 | 1 = i < n / 2 ? 0 : 1;
      const r = cls === 0 ? 0.16 + rnd() * 0.25 : 0.62 + rnd() * 0.26;
      const a = (i / (n / 2)) * Math.PI * 2 + rnd() * 0.25;
      pts.push({ x: r * Math.cos(a), y: r * Math.sin(a), label: cls });
    } else if (pattern === 'spiral') {
      const cls: 0 | 1 = i % 2 === 0 ? 0 : 1;
      const k = Math.floor(i / 2) / (n / 2);
      const ang = k * Math.PI * 2.5 + (cls === 1 ? Math.PI : 0) + (rnd() - 0.5) * 0.22;
      const r = 0.16 + k * 0.78;
      pts.push({ x: r * Math.cos(ang), y: r * Math.sin(ang), label: cls });
    } else {
      const x = -0.95 + rnd() * 1.9;
      const y = -0.95 + rnd() * 1.9;
      const band = Math.abs(x + y) < 0.52 ? 1 : 0;
      pts.push({ x, y, label: band });
    }
  }
  return pts;
}

function initMlp(hidden: number, seedVal = 7): MlpModel {
  let s = seedVal * 97 + hidden * 31;
  const rnd = () => {
    s = (s * 1664525 + 1013904223) >>> 0;
    return (s / 4294967296 - 0.5) * 2;
  };
  const scale1 = Math.sqrt(2 / (2 + hidden)) * 1.6;
  const scale2 = Math.sqrt(2 / (hidden + 1)) * 1.4;
  return {
    w1: Array.from({ length: hidden }, () => [rnd() * scale1, rnd() * scale1]),
    b1: Array.from({ length: hidden }, () => rnd() * 0.25),
    w2: Array.from({ length: hidden }, () => rnd() * scale2),
    b2: 0,
    epoch: 0,
    lossHistory: [],
    lastGradNorm: 0,
    accuracy: 0.5
  };
}

function actFn(z: number, kind: ActivationKind): number {
  if (kind === 'tanh') return Math.tanh(z);
  if (kind === 'relu') return z > 0 ? z : 0.05 * z;
  return 1 / (1 + Math.exp(-Math.max(-14, Math.min(14, z))));
}

function actDeriv(z: number, a: number, kind: ActivationKind): number {
  if (kind === 'tanh') return 1 - a * a;
  if (kind === 'relu') return z > 0 ? 1 : 0.05;
  return a * (1 - a);
}

function forwardMlp(model: MlpModel, x: number, y: number, kind: ActivationKind) {
  const hiddenZ: number[] = [];
  const hiddenA: number[] = [];
  let logit = model.b2;
  for (let h = 0; h < model.w1.length; h++) {
    const z = model.w1[h][0] * x + model.w1[h][1] * y + model.b1[h];
    const a = actFn(z, kind);
    hiddenZ.push(z);
    hiddenA.push(a);
    logit += model.w2[h] * a;
  }
  const prob = 1 / (1 + Math.exp(-Math.max(-14, Math.min(14, logit))));
  return { hiddenZ, hiddenA, prob };
}

function stepMlpEpoch(model: MlpModel, data: Sample2D[], lr: number, kind: ActivationKind): MlpModel {
  const H = model.w1.length;
  const dw1 = Array.from({ length: H }, () => [0, 0]);
  const db1 = Array.from({ length: H }, () => 0);
  const dw2 = Array.from({ length: H }, () => 0);
  let db2 = 0;
  let lossSum = 0;
  let correct = 0;
  const n = data.length;

  for (const pt of data) {
    const { hiddenZ, hiddenA, prob } = forwardMlp(model, pt.x, pt.y, kind);
    const pClamp = Math.max(1e-6, Math.min(1 - 1e-6, prob));
    lossSum += -(pt.label * Math.log(pClamp) + (1 - pt.label) * Math.log(1 - pClamp));
    if ((prob >= 0.5 ? 1 : 0) === pt.label) correct++;

    const dLogit = prob - pt.label;
    db2 += dLogit;
    for (let h = 0; h < H; h++) {
      dw2[h] += dLogit * hiddenA[h];
      const da = dLogit * model.w2[h];
      const dz = da * actDeriv(hiddenZ[h], hiddenA[h], kind);
      db1[h] += dz;
      dw1[h][0] += dz * pt.x;
      dw1[h][1] += dz * pt.y;
    }
  }

  let gradSq = (db2 / n) ** 2;
  const nextW1 = model.w1.map((row, h) => {
    const g0 = dw1[h][0] / n;
    const g1 = dw1[h][1] / n;
    gradSq += g0 * g0 + g1 * g1;
    return [row[0] - lr * g0, row[1] - lr * g1];
  });
  const nextB1 = model.b1.map((b, h) => {
    const gb = db1[h] / n;
    gradSq += gb * gb;
    return b - lr * gb;
  });
  const nextW2 = model.w2.map((w, h) => {
    const gw = dw2[h] / n;
    gradSq += gw * gw;
    return w - lr * gw;
  });
  const nextB2 = model.b2 - lr * (db2 / n);
  const avgLoss = lossSum / n;

  return {
    w1: nextW1,
    b1: nextB1,
    w2: nextW2,
    b2: nextB2,
    epoch: model.epoch + 1,
    lossHistory: [...model.lossHistory.slice(-79), avgLoss],
    lastGradNorm: Math.sqrt(gradSq),
    accuracy: correct / n
  };
}

export function SimulationStudio() {
  const [activeTab, setActiveTab] = useState<SimTab>('landscape');
  const [copiedLatex, setCopiedLatex] = useState(false);
  const [soundEnabled, setSoundEnabled] = useState(true);
  const soundEnabledRef = useRef(true);
  useEffect(() => {
    soundEnabledRef.current = soundEnabled;
  }, [soundEnabled]);
  const convergedAgentsRef = useRef<Set<string>>(new Set());
  const mlpConvergedRef = useRef(false);

  // --- Tab 0: Customizable 3D Non-Convex Loss Landscape Surface Viewer ---
  const [landPresetId, setLandPresetId] = useState<string>(NON_CONVEX_PRESETS[0].id);
  const [equationText, setEquationText] = useState<string>(NON_CONVEX_PRESETS[0].equation);
  const [landAmp, setLandAmp] = useState<number>(NON_CONVEX_PRESETS[0].a);
  const [landFreq, setLandFreq] = useState<number>(NON_CONVEX_PRESETS[0].w);
  const [landCurv, setLandCurv] = useState<number>(NON_CONVEX_PRESETS[0].k);
  const [landMode, setLandMode] = useState<LandscapeRenderMode>('shaded');
  const [isoLevelNorm, setIsoLevelNorm] = useState<number>(0.36);
  const [isoAnimate, setIsoAnimate] = useState<boolean>(false);
  const [landAutoOrbit, setLandAutoOrbit] = useState<boolean>(true);
  const [probeCoord, setProbeCoord] = useState<{ x: number; z: number }>({ x: 0.42, z: -0.35 });
  const [probeRolling, setProbeRolling] = useState<boolean>(false);
  const probeTrailRef = useRef<Array<{ x: number; z: number }>>([{ x: 0.42, z: -0.35 }]);

  const compiledExpr = useMemo(() => compileLossEquation(equationText), [equationText]);
  const lastValidEvalRef = useRef<{ evaluate: (p: EvalParams) => number; latex: string }>({
    evaluate: (p: EvalParams) => p.k * (p.x * p.x + p.z * p.z) + p.a * (2 - Math.cos(p.w * p.x) - Math.cos(p.w * p.z)),
    latex: NON_CONVEX_PRESETS[0].latex
  });
  if (compiledExpr.ok) {
    lastValidEvalRef.current = {
      evaluate: compiledExpr.evaluate,
      latex: compiledExpr.latex
    };
  }

  const landCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const landCamRef = useRef(
    createSpringCamera({ az: 0.68, el: 0.54, zoom: 1.0, minEl: 0.14, maxEl: 1.42, minZoom: 0.72, maxZoom: 1.7 })
  );
  const landDragRef = useRef<{ x: number; y: number; moved: number } | null>(null);

  const LAND_RES = 22;
  const landGridCurRef = useRef<Float32Array>(new Float32Array((LAND_RES + 1) * (LAND_RES + 1)));
  const landGridTargetRef = useRef<Float32Array>(new Float32Array((LAND_RES + 1) * (LAND_RES + 1)));
  const landRangeRef = useRef<{ minL: number; maxL: number }>({ minL: 0, maxL: 1.5 });

  // Recompute target surface mesh whenever equation or parameters change
  useEffect(() => {
    const fn = lastValidEvalRef.current.evaluate;
    const tgt = landGridTargetRef.current;
    let minL = Infinity;
    let maxL = -Infinity;
    const stride = LAND_RES + 1;
    for (let ix = 0; ix <= LAND_RES; ix++) {
      const wx = -1.35 + (2.7 * ix) / LAND_RES;
      for (let iz = 0; iz <= LAND_RES; iz++) {
        const wz = -1.35 + (2.7 * iz) / LAND_RES;
        const val = fn({ x: wx, z: wz, a: landAmp, w: landFreq, k: landCurv });
        tgt[ix * stride + iz] = val;
        if (val < minL) minL = val;
        if (val > maxL) maxL = val;
      }
    }
    if (Math.abs(maxL - minL) < 1e-4) maxL = minL + 1.0;
    landRangeRef.current = { minL, maxL };
  }, [equationText, landAmp, landFreq, landCurv, compiledExpr]);

  const localGeo = useMemo(() => {
    return analyzeLocalGeometry(
      lastValidEvalRef.current.evaluate,
      probeCoord.x,
      probeCoord.z,
      landAmp,
      landFreq,
      landCurv
    );
  }, [probeCoord, equationText, landAmp, landFreq, landCurv, compiledExpr]);

  const landParamsRef = useRef({
    landAmp,
    landFreq,
    landCurv,
    landMode,
    isoLevelNorm,
    isoAnimate,
    landAutoOrbit,
    probeCoord,
    probeRolling
  });
  useEffect(() => {
    landParamsRef.current = {
      landAmp,
      landFreq,
      landCurv,
      landMode,
      isoLevelNorm,
      isoAnimate,
      landAutoOrbit,
      probeCoord,
      probeRolling
    };
  }, [landAmp, landFreq, landCurv, landMode, isoLevelNorm, isoAnimate, landAutoOrbit, probeCoord, probeRolling]);

  useEffect(() => {
    if (activeTab !== 'landscape') return;
    const canvas = landCanvasRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext('2d');
    if (!ctx) return;

    let rafId = 0;
    let lastTs = performance.now();
    let rollAccum = 0;

    const render = (now: number) => {
      const dt = Math.min(0.05, (now - lastTs) / 1000);
      lastTs = now;
      const lp = landParamsRef.current;
      stepSpringCamera(landCamRef.current, dt, lp.landAutoOrbit ? 0.25 : 0);

      // Optional gradient descent particle rollout on custom surface
      if (lp.probeRolling) {
        rollAccum += dt;
        if (rollAccum >= 0.065) {
          rollAccum = 0;
          const curGeo = analyzeLocalGeometry(
            lastValidEvalRef.current.evaluate,
            lp.probeCoord.x,
            lp.probeCoord.z,
            lp.landAmp,
            lp.landFreq,
            lp.landCurv
          );
          if (curGeo.gradNorm > 0.025) {
            const step = 0.055;
            const nx = Math.max(-1.32, Math.min(1.32, lp.probeCoord.x - step * (curGeo.gx / Math.max(0.6, curGeo.gradNorm))));
            const nz = Math.max(-1.32, Math.min(1.32, lp.probeCoord.z - step * (curGeo.gz / Math.max(0.6, curGeo.gradNorm))));
            probeTrailRef.current = [...probeTrailRef.current.slice(-80), { x: nx, z: nz }];
            setProbeCoord({ x: nx, z: nz });
            playOptimizerStepTone(soundEnabledRef.current, Math.max(0, curGeo.loss), curGeo.gradNorm, 0);
          } else {
            setProbeRolling(false);
            playConvergenceChord(soundEnabledRef.current, 'Probe');
          }
        }
      }

      // Smooth 60fps mesh height interpolation
      const curG = landGridCurRef.current;
      const tgtG = landGridTargetRef.current;
      for (let i = 0; i < curG.length; i++) {
        curG[i] += (tgtG[i] - curG[i]) * 0.18;
      }

      const rect = canvas.getBoundingClientRect();
      const dpr = Math.min(window.devicePixelRatio || 1, 2);
      const W = Math.max(320, rect.width);
      const H = Math.max(280, rect.height);
      if (canvas.width !== Math.round(W * dpr) || canvas.height !== Math.round(H * dpr)) {
        canvas.width = Math.round(W * dpr);
        canvas.height = Math.round(H * dpr);
      }
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);

      const bg = ctx.createRadialGradient(W * 0.5, H * 0.48, 24, W * 0.5, H * 0.5, Math.max(W, H) * 0.68);
      bg.addColorStop(0, '#101829');
      bg.addColorStop(1, '#070B12');
      ctx.fillStyle = bg;
      ctx.fillRect(0, 0, W, H);

      const cx = W * 0.5;
      const cy = H * 0.56;
      const scale = Math.min(W, H) * 0.30;
      const cam = landCamRef.current;

      const { minL, maxL } = landRangeRef.current;
      const span = Math.max(0.25, maxL - minL);
      const normY = (val: number) => -0.44 + ((val - minL) / span) * 0.96;

      const activeIsoNorm = lp.isoAnimate ? 0.5 + 0.42 * Math.sin(now * 0.0018) : lp.isoLevelNorm;
      const isoVal = minL + activeIsoNorm * span;
      const isoY = normY(isoVal);

      // Subtle base floor reference grid
      ctx.strokeStyle = 'rgba(148, 163, 184, 0.12)';
      ctx.lineWidth = 1;
      for (let g = -1.35; g <= 1.36; g += 0.45) {
        const a = project3D(g, -0.48, -1.35, cam.az, cam.el, cam.zoom, cx, cy, scale);
        const b = project3D(g, -0.48, 1.35, cam.az, cam.el, cam.zoom, cx, cy, scale);
        const c = project3D(-1.35, -0.48, g, cam.az, cam.el, cam.zoom, cx, cy, scale);
        const d = project3D(1.35, -0.48, g, cam.az, cam.el, cam.zoom, cx, cy, scale);
        ctx.beginPath();
        ctx.moveTo(a.sx, a.sy);
        ctx.lineTo(b.sx, b.sy);
        ctx.moveTo(c.sx, c.sy);
        ctx.lineTo(d.sx, d.sy);
        ctx.stroke();
      }

      const stride = LAND_RES + 1;
      const quads: Array<{
        pts: Array<{ sx: number; sy: number }>;
        depth: number;
        hNorm: number;
        crossesIso: boolean;
      }> = [];

      for (let ix = 0; ix < LAND_RES; ix++) {
        const x0 = -1.35 + (2.7 * ix) / LAND_RES;
        const x1 = -1.35 + (2.7 * (ix + 1)) / LAND_RES;
        for (let iz = 0; iz < LAND_RES; iz++) {
          const z0 = -1.35 + (2.7 * iz) / LAND_RES;
          const z1 = -1.35 + (2.7 * (iz + 1)) / LAND_RES;

          const v00 = curG[ix * stride + iz];
          const v10 = curG[(ix + 1) * stride + iz];
          const v11 = curG[(ix + 1) * stride + (iz + 1)];
          const v01 = curG[ix * stride + (iz + 1)];

          const p00 = project3D(x0, normY(v00), z0, cam.az, cam.el, cam.zoom, cx, cy, scale);
          const p10 = project3D(x1, normY(v10), z0, cam.az, cam.el, cam.zoom, cx, cy, scale);
          const p11 = project3D(x1, normY(v11), z1, cam.az, cam.el, cam.zoom, cx, cy, scale);
          const p01 = project3D(x0, normY(v01), z1, cam.az, cam.el, cam.zoom, cx, cy, scale);

          const avgV = 0.25 * (v00 + v10 + v11 + v01);
          const hNorm = Math.max(0, Math.min(1, (avgV - minL) / span));
          const minQ = Math.min(v00, v10, v11, v01);
          const maxQ = Math.max(v00, v10, v11, v01);
          const crossesIso = minQ <= isoVal && maxQ >= isoVal;

          quads.push({
            pts: [p00, p10, p11, p01],
            depth: 0.25 * (p00.depth + p10.depth + p11.depth + p01.depth),
            hNorm,
            crossesIso
          });
        }
      }

      quads.sort((a, b) => a.depth - b.depth);
      for (const q of quads) {
        // Viridis/Terrain-inspired elevation tint: deep cobalt -> emerald -> amber -> rose
        const t = q.hNorm;
        let r = 14;
        let g = 90;
        let b = 175;
        if (t < 0.35) {
          const u = t / 0.35;
          r = Math.round(14 + u * 8);
          g = Math.round(80 + u * 105);
          b = Math.round(170 - u * 45);
        } else if (t < 0.7) {
          const u = (t - 0.35) / 0.35;
          r = Math.round(22 + u * 218);
          g = Math.round(185 - u * 28);
          b = Math.round(125 - u * 95);
        } else {
          const u = (t - 0.7) / 0.3;
          r = Math.round(240 + u * 8);
          g = Math.round(157 - u * 92);
          b = Math.round(30 + u * 75);
        }

        ctx.beginPath();
        ctx.moveTo(q.pts[0].sx, q.pts[0].sy);
        ctx.lineTo(q.pts[1].sx, q.pts[1].sy);
        ctx.lineTo(q.pts[2].sx, q.pts[2].sy);
        ctx.lineTo(q.pts[3].sx, q.pts[3].sy);
        ctx.closePath();

        if (lp.landMode === 'shaded') {
          ctx.fillStyle = q.crossesIso ? 'rgba(251, 191, 36, 0.62)' : `rgba(${r}, ${g}, ${b}, 0.56)`;
          ctx.fill();
          ctx.strokeStyle = q.crossesIso ? 'rgba(254, 240, 138, 0.95)' : `rgba(${r}, ${g}, ${b}, 0.38)`;
          ctx.lineWidth = q.crossesIso ? 1.4 : 0.7;
          ctx.stroke();
        } else if (lp.landMode === 'wireframe') {
          ctx.strokeStyle = q.crossesIso ? '#fbbf24' : `rgba(${r}, ${g}, ${b}, 0.85)`;
          ctx.lineWidth = q.crossesIso ? 1.8 : 0.9;
          ctx.stroke();
        } else {
          ctx.fillStyle = q.crossesIso ? 'rgba(245, 158, 11, 0.52)' : `rgba(${r}, ${g}, ${b}, 0.16)`;
          ctx.fill();
          ctx.strokeStyle = q.crossesIso ? '#fde68a' : 'rgba(148, 163, 184, 0.22)';
          ctx.lineWidth = q.crossesIso ? 1.8 : 0.65;
          ctx.stroke();
        }
      }

      // Iso-Contour translucent level-set cutting plane
      if (lp.landMode === 'contour' || lp.isoAnimate) {
        const isoPlane = [
          project3D(-1.35, isoY, -1.35, cam.az, cam.el, cam.zoom, cx, cy, scale),
          project3D(1.35, isoY, -1.35, cam.az, cam.el, cam.zoom, cx, cy, scale),
          project3D(1.35, isoY, 1.35, cam.az, cam.el, cam.zoom, cx, cy, scale),
          project3D(-1.35, isoY, 1.35, cam.az, cam.el, cam.zoom, cx, cy, scale)
        ];
        ctx.beginPath();
        isoPlane.forEach((p, idx) => (idx === 0 ? ctx.moveTo(p.sx, p.sy) : ctx.lineTo(p.sx, p.sy)));
        ctx.closePath();
        ctx.fillStyle = 'rgba(245, 158, 11, 0.06)';
        ctx.fill();
        ctx.strokeStyle = 'rgba(245, 158, 11, 0.5)';
        ctx.lineWidth = 1.2;
        ctx.stroke();
      }

      // Probe Trail + Steepest Descent Arrow + Hessian Probe Beacon
      const evalFn = lastValidEvalRef.current.evaluate;
      if (probeTrailRef.current.length > 1) {
        ctx.beginPath();
        probeTrailRef.current.forEach((pt, idx) => {
          const val = evalFn({ x: pt.x, z: pt.z, a: lp.landAmp, w: lp.landFreq, k: lp.landCurv });
          const pr = project3D(pt.x, normY(val) + 0.03, pt.z, cam.az, cam.el, cam.zoom, cx, cy, scale);
          if (idx === 0) ctx.moveTo(pr.sx, pr.sy);
          else ctx.lineTo(pr.sx, pr.sy);
        });
        ctx.strokeStyle = '#38bdf8';
        ctx.lineWidth = 2.4;
        ctx.stroke();
      }

      const pGeo = analyzeLocalGeometry(evalFn, lp.probeCoord.x, lp.probeCoord.z, lp.landAmp, lp.landFreq, lp.landCurv);
      const pTop = project3D(lp.probeCoord.x, normY(pGeo.loss) + 0.035, lp.probeCoord.z, cam.az, cam.el, cam.zoom, cx, cy, scale);
      const pFloor = project3D(lp.probeCoord.x, -0.48, lp.probeCoord.z, cam.az, cam.el, cam.zoom, cx, cy, scale);

      // Vertical tether from base floor to probed surface point
      ctx.save();
      ctx.setLineDash([3, 3]);
      ctx.strokeStyle = 'rgba(255, 255, 255, 0.55)';
      ctx.lineWidth = 1.2;
      ctx.beginPath();
      ctx.moveTo(pFloor.sx, pFloor.sy);
      ctx.lineTo(pTop.sx, pTop.sy);
      ctx.stroke();
      ctx.restore();

      // Negative gradient tangent arrow -∇L pointing downhill
      if (pGeo.gradNorm > 0.02) {
        const gScale = 0.28 / Math.max(0.65, pGeo.gradNorm);
        const nx = lp.probeCoord.x - pGeo.gx * gScale;
        const nz = lp.probeCoord.z - pGeo.gz * gScale;
        const nVal = evalFn({ x: nx, z: nz, a: lp.landAmp, w: lp.landFreq, k: lp.landCurv });
        const pTip = project3D(nx, normY(nVal) + 0.04, nz, cam.az, cam.el, cam.zoom, cx, cy, scale);
        ctx.strokeStyle = '#10b981';
        ctx.lineWidth = 2.4;
        ctx.beginPath();
        ctx.moveTo(pTop.sx, pTop.sy);
        ctx.lineTo(pTip.sx, pTip.sy);
        ctx.stroke();
        ctx.beginPath();
        ctx.arc(pTip.sx, pTip.sy, 3.6, 0, Math.PI * 2);
        ctx.fillStyle = '#10b981';
        ctx.fill();
      }

      const probePulse = 0.5 + 0.5 * Math.sin(now * 0.007);
      ctx.beginPath();
      ctx.arc(pTop.sx, pTop.sy, 8.2 + probePulse * 3.2, 0, Math.PI * 2);
      ctx.strokeStyle = 'rgba(245, 158, 11, 0.72)';
      ctx.lineWidth = 1.6;
      ctx.stroke();

      ctx.beginPath();
      ctx.arc(pTop.sx, pTop.sy, 4.8, 0, Math.PI * 2);
      ctx.fillStyle = '#ffffff';
      ctx.fill();

      // Corner 3D Axis Orientation Triad
      const axX = 32;
      const axY = H - 28;
      const axes: Array<[number, number, number, string, string]> = [
        [1, 0, 0, 'x', '#38bdf8'],
        [0, 1, 0, 'L', '#10b981'],
        [0, 0, 1, 'z', '#f59e0b']
      ];
      for (const [vx, vy, vz, lbl, col] of axes) {
        const rx = vx * Math.cos(cam.az) - vz * Math.sin(cam.az);
        const rz = vx * Math.sin(cam.az) + vz * Math.cos(cam.az);
        const ry = vy * Math.cos(cam.el) - rz * Math.sin(cam.el);
        const ex = axX + rx * 18;
        const ey = axY - ry * 18;
        ctx.strokeStyle = col;
        ctx.lineWidth = 1.4;
        ctx.beginPath();
        ctx.moveTo(axX, axY);
        ctx.lineTo(ex, ey);
        ctx.stroke();
        ctx.fillStyle = col;
        ctx.font = '600 9.5px "IBM Plex Mono", monospace';
        ctx.fillText(lbl, ex + (rx >= 0 ? 3 : -10), ey + (ry >= 0 ? -3 : 9));
      }

      rafId = requestAnimationFrame(render);
    };

    rafId = requestAnimationFrame(render);
    return () => cancelAnimationFrame(rafId);
  }, [activeTab]);

  const attachLandDrag = () => ({
    onPointerDown: (e: React.PointerEvent<HTMLCanvasElement>) => {
      landDragRef.current = { x: e.clientX, y: e.clientY, moved: 0 };
      beginCameraDrag(landCamRef.current);
      e.currentTarget.setPointerCapture(e.pointerId);
    },
    onPointerMove: (e: React.PointerEvent<HTMLCanvasElement>) => {
      if (!landDragRef.current) return;
      const dx = e.clientX - landDragRef.current.x;
      const dy = e.clientY - landDragRef.current.y;
      landDragRef.current.moved += Math.hypot(dx, dy);
      moveCameraDrag(landCamRef.current, dx, dy, 0.0095);
      landDragRef.current.x = e.clientX;
      landDragRef.current.y = e.clientY;
    },
    onPointerUp: (e: React.PointerEvent<HTMLCanvasElement>) => {
      if (!landDragRef.current) return;
      const moved = landDragRef.current.moved;
      landDragRef.current = null;
      endCameraDrag(landCamRef.current);
      if (moved < 5) {
        const canvas = e.currentTarget;
        const rect = canvas.getBoundingClientRect();
        const scale = Math.min(rect.width, rect.height) * 0.30;
        const hit = unprojectGround(
          e.clientX - rect.left,
          e.clientY - rect.top,
          landCamRef.current.az,
          landCamRef.current.el,
          landCamRef.current.zoom,
          rect.width * 0.5,
          rect.height * 0.56,
          scale
        );
        if (hit) {
          if (soundEnabledRef.current) unlockAudio();
          probeTrailRef.current = [hit];
          setProbeCoord(hit);
          const geo = analyzeLocalGeometry(
            lastValidEvalRef.current.evaluate,
            hit.x,
            hit.z,
            landParamsRef.current.landAmp,
            landParamsRef.current.landFreq,
            landParamsRef.current.landCurv
          );
          playProbeTone(soundEnabledRef.current, geo.regime, geo.loss);
        }
      }
    },
    onPointerCancel: () => {
      landDragRef.current = null;
      endCameraDrag(landCamRef.current);
    }
  });

  // --- Tab 1: 3D Optimizer Landscape Simulation ---
  const [surface, setSurface] = useState<SurfaceKind>('saddle');
  const [eta, setEta] = useState(0.08);
  const [beta, setBeta] = useState(0.84);
  const [optRunning, setOptRunning] = useState(true);
  const [optAutoOrbit, setOptAutoOrbit] = useState(false);
  const [startPt, setStartPt] = useState<{ x: number; z: number }>(() => defaultStartFor('saddle'));
  const [optStepCount, setOptStepCount] = useState(0);

  const optCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const optCamRef = useRef(
    createSpringCamera({ az: 0.62, el: 0.52, zoom: 1.0, minEl: 0.14, maxEl: 1.4, minZoom: 0.72, maxZoom: 1.65 })
  );
  const agentsRef = useRef<OptimizerAgent[]>(createInitialAgents('saddle', defaultStartFor('saddle')));
  const [optSnapshot, setOptSnapshot] = useState<Array<{ name: string; color: string; loss: number; grad: number }>>([]);
  const optDragRef = useRef<{ x: number; y: number; moved: number } | null>(null);

  const optParamsRef = useRef({ surface, eta, beta, optRunning, optAutoOrbit });
  useEffect(() => {
    optParamsRef.current = { surface, eta, beta, optRunning, optAutoOrbit };
  }, [surface, eta, beta, optRunning, optAutoOrbit]);

  const resetOptimizers = useCallback((kind: SurfaceKind, launch: { x: number; z: number }) => {
    convergedAgentsRef.current = new Set();
    agentsRef.current = createInitialAgents(kind, launch);
    setOptStepCount(0);
    setOptSnapshot(
      agentsRef.current.map((a) => {
        const ev = evalLandscape(kind, a.x, a.z);
        return { name: a.name, color: a.color, loss: ev.loss, grad: Math.hypot(ev.gx, ev.gz) };
      })
    );
  }, []);

  const stepOptimizersOnce = useCallback((kind: SurfaceKind, lr: number, mom: number, stepIdx: number) => {
    const t = Math.max(1, stepIdx + 1);
    const b1 = 0.9;
    const b2 = 0.999;
    const eps = 1e-6;
    const clampCoord = (v: number) => Math.max(-1.45, Math.min(1.45, v));

    let toneLoss = 0.5;
    let toneGrad = 0.2;
    let anyActive = false;

    agentsRef.current = agentsRef.current.map((ag) => {
      const { gx, gz } = evalLandscape(kind, ag.x, ag.z);
      let nx = ag.x;
      let nz = ag.z;
      let vx = ag.vx;
      let vz = ag.vz;
      let mx = ag.mx;
      let mz = ag.mz;
      let v2x = ag.v2x;
      let v2z = ag.v2z;

      if (ag.name === 'SGD') {
        nx = clampCoord(ag.x - lr * gx);
        nz = clampCoord(ag.z - lr * gz);
      } else if (ag.name === 'Momentum') {
        vx = mom * ag.vx - lr * gx;
        vz = mom * ag.vz - lr * gz;
        nx = clampCoord(ag.x + vx);
        nz = clampCoord(ag.z + vz);
      } else {
        mx = b1 * ag.mx + (1 - b1) * gx;
        mz = b1 * ag.mz + (1 - b1) * gz;
        v2x = b2 * ag.v2x + (1 - b2) * gx * gx;
        v2z = b2 * ag.v2z + (1 - b2) * gz * gz;
        const mHatX = mx / (1 - Math.pow(b1, t));
        const mHatZ = mz / (1 - Math.pow(b1, t));
        const vHatX = v2x / (1 - Math.pow(b2, t));
        const vHatZ = v2z / (1 - Math.pow(b2, t));
        const adamLr = lr * 1.45;
        nx = clampCoord(ag.x - (adamLr * mHatX) / (Math.sqrt(vHatX) + eps));
        nz = clampCoord(ag.z - (adamLr * mHatZ) / (Math.sqrt(vHatZ) + eps));
      }

      const nextEval = evalLandscape(kind, nx, nz);
      const nextGrad = Math.hypot(nextEval.gx, nextEval.gz);
      if (nextGrad >= 0.045) anyActive = true;
      if (ag.name === 'Adam') {
        toneLoss = nextEval.loss;
        toneGrad = nextGrad;
      }
      if (nextGrad < 0.045 && !convergedAgentsRef.current.has(ag.name)) {
        convergedAgentsRef.current.add(ag.name);
        playConvergenceChord(soundEnabledRef.current, ag.name);
      }
      return {
        ...ag,
        x: nx,
        z: nz,
        vx,
        vz,
        mx,
        mz,
        v2x,
        v2z,
        trail: [...ag.trail.slice(-85), { x: nx, z: nz, loss: nextEval.loss }]
      };
    });

    if (anyActive) {
      playOptimizerStepTone(soundEnabledRef.current, toneLoss, toneGrad, stepIdx % 3);
    }
  }, []);

  useEffect(() => {
    if (activeTab !== 'optimizer') return;
    const canvas = optCanvasRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext('2d');
    if (!ctx) return;

    let rafId = 0;
    let lastTs = performance.now();
    let stepAccum = 0;
    let simCounter = 0;

    const render = (now: number) => {
      const dt = Math.min(0.05, (now - lastTs) / 1000);
      lastTs = now;
      const p = optParamsRef.current;
      stepSpringCamera(optCamRef.current, dt, p.optAutoOrbit ? 0.28 : 0);

      if (p.optRunning) {
        stepAccum += dt;
        if (stepAccum >= 0.085) {
          stepAccum = 0;
          simCounter++;
          if (simCounter <= 140) {
            stepOptimizersOnce(p.surface, p.eta, p.beta, simCounter);
            setOptStepCount((c) => c + 1);
            setOptSnapshot(
              agentsRef.current.map((a) => {
                const ev = evalLandscape(p.surface, a.x, a.z);
                return { name: a.name, color: a.color, loss: ev.loss, grad: Math.hypot(ev.gx, ev.gz) };
              })
            );
          }
        }
      }

      const rect = canvas.getBoundingClientRect();
      const dpr = Math.min(window.devicePixelRatio || 1, 2);
      const W = Math.max(320, rect.width);
      const H = Math.max(260, rect.height);
      if (canvas.width !== Math.round(W * dpr) || canvas.height !== Math.round(H * dpr)) {
        canvas.width = Math.round(W * dpr);
        canvas.height = Math.round(H * dpr);
      }
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);

      const bg = ctx.createRadialGradient(W * 0.5, H * 0.48, 24, W * 0.5, H * 0.5, Math.max(W, H) * 0.68);
      bg.addColorStop(0, '#101829');
      bg.addColorStop(1, '#070B12');
      ctx.fillStyle = bg;
      ctx.fillRect(0, 0, W, H);

      const cx = W * 0.5;
      const cy = H * 0.56;
      const scale = Math.min(W, H) * 0.30;
      const cam = optCamRef.current;

      // 3D Terrain Surface Quads (depth-sorted)
      const G = 18;
      const quads: Array<{ pts: Array<{ sx: number; sy: number }>; depth: number; hNorm: number }> = [];
      const hToY = (loss: number) => Math.max(-0.48, Math.min(0.75, (loss - 0.55) * 0.48));

      for (let ix = 0; ix < G; ix++) {
        for (let iz = 0; iz < G; iz++) {
          const x0 = -1.35 + (2.7 * ix) / G;
          const x1 = -1.35 + (2.7 * (ix + 1)) / G;
          const z0 = -1.35 + (2.7 * iz) / G;
          const z1 = -1.35 + (2.7 * (iz + 1)) / G;
          const coords: Array<[number, number]> = [
            [x0, z0],
            [x1, z0],
            [x1, z1],
            [x0, z1]
          ];
          let avgD = 0;
          let avgL = 0;
          const projPts = coords.map(([wx, wz]) => {
            const l = evalLandscape(p.surface, wx, wz).loss;
            avgL += l;
            const pr = project3D(wx, hToY(l), wz, cam.az, cam.el, cam.zoom, cx, cy, scale);
            avgD += pr.depth;
            return pr;
          });
          quads.push({
            pts: projPts,
            depth: avgD * 0.25,
            hNorm: Math.max(0, Math.min(1, avgL * 0.25 / 1.8))
          });
        }
      }

      quads.sort((a, b) => a.depth - b.depth);
      for (const q of quads) {
        const r = Math.round(14 + q.hNorm * 45);
        const g = Math.round(35 + (1 - Math.abs(q.hNorm - 0.5)) * 75);
        const b = Math.round(85 + (1 - q.hNorm) * 115);
        ctx.fillStyle = `rgba(${r}, ${g}, ${b}, 0.42)`;
        ctx.strokeStyle = 'rgba(148, 163, 184, 0.16)';
        ctx.lineWidth = 0.75;
        ctx.beginPath();
        ctx.moveTo(q.pts[0].sx, q.pts[0].sy);
        ctx.lineTo(q.pts[1].sx, q.pts[1].sy);
        ctx.lineTo(q.pts[2].sx, q.pts[2].sy);
        ctx.lineTo(q.pts[3].sx, q.pts[3].sy);
        ctx.closePath();
        ctx.fill();
        ctx.stroke();
      }

      // Launch anchor ring on surface
      const lStart = evalLandscape(p.surface, startPt.x, startPt.z);
      const pLaunch = project3D(startPt.x, hToY(lStart.loss) + 0.02, startPt.z, cam.az, cam.el, cam.zoom, cx, cy, scale);
      ctx.beginPath();
      ctx.arc(pLaunch.sx, pLaunch.sy, 6.5, 0, Math.PI * 2);
      ctx.strokeStyle = 'rgba(255, 255, 255, 0.7)';
      ctx.lineWidth = 1.4;
      ctx.stroke();

      // Animated 3D Optimizer Trails & Pulsing Heads
      const pulse = 0.5 + 0.5 * Math.sin(now * 0.008);
      for (const ag of agentsRef.current) {
        if (ag.trail.length > 1) {
          ctx.beginPath();
          ag.trail.forEach((pt, idx) => {
            const pr = project3D(pt.x, hToY(pt.loss) + 0.025, pt.z, cam.az, cam.el, cam.zoom, cx, cy, scale);
            if (idx === 0) ctx.moveTo(pr.sx, pr.sy);
            else ctx.lineTo(pr.sx, pr.sy);
          });
          ctx.strokeStyle = ag.color;
          ctx.lineWidth = 2.4;
          ctx.stroke();
        }

        const curEv = evalLandscape(p.surface, ag.x, ag.z);
        const pHead = project3D(ag.x, hToY(curEv.loss) + 0.035, ag.z, cam.az, cam.el, cam.zoom, cx, cy, scale);

        // Pulsing halo ring
        ctx.beginPath();
        ctx.arc(pHead.sx, pHead.sy, 7.5 + pulse * 3.5, 0, Math.PI * 2);
        ctx.strokeStyle = ag.color;
        ctx.globalAlpha = 0.55 - pulse * 0.25;
        ctx.lineWidth = 1.5;
        ctx.stroke();
        ctx.globalAlpha = 1;

        ctx.beginPath();
        ctx.arc(pHead.sx, pHead.sy, 5.2, 0, Math.PI * 2);
        ctx.fillStyle = ag.color;
        ctx.fill();
        ctx.lineWidth = 1.5;
        ctx.strokeStyle = '#ffffff';
        ctx.stroke();
      }

      // Corner XYZ Axis Orientation Triad
      const axX = 32;
      const axY = H - 28;
      const axes: Array<[number, number, number, string, string]> = [
        [1, 0, 0, 'θ₁', '#38bdf8'],
        [0, 1, 0, 'L', '#10b981'],
        [0, 0, 1, 'θ₂', '#f59e0b']
      ];
      for (const [vx, vy, vz, lbl, col] of axes) {
        const rx = vx * Math.cos(cam.az) - vz * Math.sin(cam.az);
        const rz = vx * Math.sin(cam.az) + vz * Math.cos(cam.az);
        const ry = vy * Math.cos(cam.el) - rz * Math.sin(cam.el);
        const ex = axX + rx * 18;
        const ey = axY - ry * 18;
        ctx.strokeStyle = col;
        ctx.lineWidth = 1.4;
        ctx.beginPath();
        ctx.moveTo(axX, axY);
        ctx.lineTo(ex, ey);
        ctx.stroke();
        ctx.fillStyle = col;
        ctx.font = '600 9.5px "IBM Plex Mono", monospace';
        ctx.fillText(lbl, ex + (rx >= 0 ? 3 : -12), ey + (ry >= 0 ? -3 : 9));
      }

      rafId = requestAnimationFrame(render);
    };

    rafId = requestAnimationFrame(render);
    return () => cancelAnimationFrame(rafId);
  }, [activeTab, startPt, stepOptimizersOnce]);

  // --- Tab 2: Live Neural Backpropagation & Activation Flow Simulation ---
  const [nnPattern, setNnPattern] = useState<NeuralPattern>('xor');
  const [nnAct, setNnAct] = useState<ActivationKind>('tanh');
  const [nnHidden, setNnHidden] = useState(4);
  const [nnLr, setNnLr] = useState(0.18);
  const [nnRunning, setNnRunning] = useState(true);

  const nnData = useMemo(() => makeNeuralData(nnPattern), [nnPattern]);
  const [mlp, setMlp] = useState<MlpModel>(() => initMlp(4, 7));
  const mlpRef = useRef(mlp);
  useEffect(() => {
    mlpRef.current = mlp;
  }, [mlp]);

  const nnGraphCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const nnFieldCanvasRef = useRef<HTMLCanvasElement | null>(null);

  useEffect(() => {
    if (activeTab !== 'neural' || !nnRunning) return;
    const id = window.setInterval(() => {
      setMlp((prev) => {
        const next = stepMlpEpoch(prev, nnData, nnLr, nnAct);
        if (next.accuracy >= 0.92 && !mlpConvergedRef.current) {
          mlpConvergedRef.current = true;
          playConvergenceChord(soundEnabledRef.current, 'MLP');
        }
        return next;
      });
    }, 65);
    return () => window.clearInterval(id);
  }, [activeTab, nnRunning, nnData, nnLr, nnAct]);

  useEffect(() => {
    if (activeTab !== 'neural') return;
    const graphCanvas = nnGraphCanvasRef.current;
    const fieldCanvas = nnFieldCanvasRef.current;
    if (!graphCanvas || !fieldCanvas) return;
    const gCtx = graphCanvas.getContext('2d');
    const fCtx = fieldCanvas.getContext('2d');
    if (!gCtx || !fCtx) return;

    let rafId = 0;
    const render = (now: number) => {
      const m = mlpRef.current;

      // 1. Render Neural Architecture & Animated Forward/Backward Signal Pulses
      const gRect = graphCanvas.getBoundingClientRect();
      const dpr = Math.min(window.devicePixelRatio || 1, 2);
      const GW = Math.max(260, gRect.width);
      const GH = Math.max(240, gRect.height);
      if (graphCanvas.width !== Math.round(GW * dpr)) {
        graphCanvas.width = Math.round(GW * dpr);
        graphCanvas.height = Math.round(GH * dpr);
      }
      gCtx.setTransform(dpr, 0, 0, dpr, 0, 0);
      const bgG = gCtx.createRadialGradient(GW * 0.5, GH * 0.5, 20, GW * 0.5, GH * 0.5, Math.max(GW, GH) * 0.65);
      bgG.addColorStop(0, '#101829');
      bgG.addColorStop(1, '#070B12');
      gCtx.fillStyle = bgG;
      gCtx.fillRect(0, 0, GW, GH);

      const xIn = GW * 0.18;
      const xHid = GW * 0.52;
      const xOut = GW * 0.84;

      const inNodes = [
        { x: xIn, y: GH * 0.34, label: 'x₁' },
        { x: xIn, y: GH * 0.66, label: 'x₂' }
      ];
      const hidNodes = m.w1.map((_, idx) => ({
        x: xHid,
        y: GH * (0.16 + ((idx + 0.5) / m.w1.length) * 0.68),
        label: `h${idx + 1}`
      }));
      const outNode = { x: xOut, y: GH * 0.5, label: 'ŷ' };

      const flowPhase = (now * 0.0012) % 1;

      // Input -> Hidden synapses + animated signal droplets
      inNodes.forEach((src, iIdx) => {
        hidNodes.forEach((dst, hIdx) => {
          const w = m.w1[hIdx]?.[iIdx] ?? 0;
          const mag = Math.min(3.8, 0.7 + Math.abs(w) * 1.15);
          const col = w >= 0 ? '#38bdf8' : '#fb7185';
          gCtx.strokeStyle = col;
          gCtx.globalAlpha = Math.min(0.9, 0.25 + Math.abs(w) * 0.32);
          gCtx.lineWidth = mag;
          gCtx.beginPath();
          gCtx.moveTo(src.x, src.y);
          gCtx.lineTo(dst.x, dst.y);
          gCtx.stroke();

          if (nnRunning) {
            const pT = (flowPhase + hIdx * 0.17 + iIdx * 0.33) % 1;
            const px = src.x + (dst.x - src.x) * pT;
            const py = src.y + (dst.y - src.y) * pT;
            gCtx.globalAlpha = 0.95;
            gCtx.fillStyle = '#ffffff';
            gCtx.beginPath();
            gCtx.arc(px, py, 2.3, 0, Math.PI * 2);
            gCtx.fill();
          }
          gCtx.globalAlpha = 1;
        });
      });

      // Hidden -> Output synapses + animated signal droplets
      hidNodes.forEach((src, hIdx) => {
        const w = m.w2[hIdx] ?? 0;
        const mag = Math.min(4.2, 0.8 + Math.abs(w) * 1.25);
        const col = w >= 0 ? '#10b981' : '#f59e0b';
        gCtx.strokeStyle = col;
        gCtx.globalAlpha = Math.min(0.95, 0.28 + Math.abs(w) * 0.35);
        gCtx.lineWidth = mag;
        gCtx.beginPath();
        gCtx.moveTo(src.x, src.y);
        gCtx.lineTo(outNode.x, outNode.y);
        gCtx.stroke();

        if (nnRunning) {
          const pT = (flowPhase + 0.5 + hIdx * 0.21) % 1;
          const px = src.x + (outNode.x - src.x) * pT;
          const py = src.y + (outNode.y - src.y) * pT;
          gCtx.globalAlpha = 0.95;
          gCtx.fillStyle = '#fde68a';
          gCtx.beginPath();
          gCtx.arc(px, py, 2.5, 0, Math.PI * 2);
          gCtx.fill();
        }
        gCtx.globalAlpha = 1;
      });

      // Draw Neurons
      const drawNode = (x: number, y: number, r: number, stroke: string, lbl: string) => {
        gCtx.beginPath();
        gCtx.arc(x, y, r, 0, Math.PI * 2);
        gCtx.fillStyle = '#0f172a';
        gCtx.fill();
        gCtx.lineWidth = 2.2;
        gCtx.strokeStyle = stroke;
        gCtx.stroke();
        gCtx.fillStyle = '#e2e8f0';
        gCtx.font = '600 11px "IBM Plex Mono", monospace';
        gCtx.textAlign = 'center';
        gCtx.textBaseline = 'middle';
        gCtx.fillText(lbl, x, y);
      };

      inNodes.forEach((nd) => drawNode(nd.x, nd.y, 16, '#38bdf8', nd.label));
      hidNodes.forEach((nd, i) => {
        const bias = m.b1[i] ?? 0;
        drawNode(nd.x, nd.y, 15, bias >= 0 ? '#10b981' : '#f59e0b', nd.label);
      });
      drawNode(outNode.x, outNode.y, 18, '#fbbf24', outNode.label);

      gCtx.textAlign = 'left';
      gCtx.textBaseline = 'alphabetic';
      gCtx.fillStyle = '#94a3b8';
      gCtx.font = '600 10.5px "IBM Plex Mono", monospace';
      gCtx.fillText(`2 → ${m.w1.length} (${nnAct}) → 1 · Live Synaptic Weights`, 14, 22);

      // 2. Render Live Decision Probability Field + Samples
      const fRect = fieldCanvas.getBoundingClientRect();
      const FW = Math.max(260, fRect.width);
      const FH = Math.max(240, fRect.height);
      if (fieldCanvas.width !== Math.round(FW * dpr)) {
        fieldCanvas.width = Math.round(FW * dpr);
        fieldCanvas.height = Math.round(FH * dpr);
      }
      fCtx.setTransform(dpr, 0, 0, dpr, 0, 0);
      fCtx.fillStyle = '#090D16';
      fCtx.fillRect(0, 0, FW, FH);

      const cols = 30;
      const rows = 24;
      const cellW = FW / cols;
      const cellH = FH / rows;
      for (let r = 0; r < rows; r++) {
        const wy = 1.15 - ((r + 0.5) / rows) * 2.3;
        for (let c = 0; c < cols; c++) {
          const wx = -1.15 + ((c + 0.5) / cols) * 2.3;
          const pVal = forwardMlp(m, wx, wy, nnAct).prob;
          const isPos = pVal >= 0.5;
          const alpha = 0.14 + Math.abs(pVal - 0.5) * 1.05;
          fCtx.fillStyle = isPos ? `rgba(14, 165, 233, ${alpha})` : `rgba(244, 63, 94, ${alpha})`;
          fCtx.fillRect(c * cellW, r * cellH, cellW + 0.6, cellH + 0.6);
        }
      }

      // Axes crosshair
      fCtx.strokeStyle = 'rgba(148, 163, 184, 0.2)';
      fCtx.lineWidth = 1;
      fCtx.beginPath();
      fCtx.moveTo(FW * 0.5, 0);
      fCtx.lineTo(FW * 0.5, FH);
      fCtx.moveTo(0, FH * 0.5);
      fCtx.lineTo(FW, FH * 0.5);
      fCtx.stroke();

      // Samples
      for (const pt of nnData) {
        const sx = ((pt.x + 1.15) / 2.3) * FW;
        const sy = ((1.15 - pt.y) / 2.3) * FH;
        fCtx.beginPath();
        fCtx.arc(sx, sy, 4.3, 0, Math.PI * 2);
        fCtx.fillStyle = pt.label === 1 ? '#38bdf8' : '#fb7185';
        fCtx.fill();
        fCtx.lineWidth = 1.2;
        fCtx.strokeStyle = '#090D16';
        fCtx.stroke();
      }

      fCtx.fillStyle = '#e2e8f0';
      fCtx.font = '600 10.5px "IBM Plex Mono", monospace';
      fCtx.fillText(`Epoch ${m.epoch} · Acc ${(m.accuracy * 100).toFixed(1)}%`, 12, 20);

      rafId = requestAnimationFrame(render);
    };

    rafId = requestAnimationFrame(render);
    return () => cancelAnimationFrame(rafId);
  }, [activeTab, nnAct, nnData, nnRunning]);

  const attachOptDrag = () => ({
    onPointerDown: (e: React.PointerEvent<HTMLCanvasElement>) => {
      optDragRef.current = { x: e.clientX, y: e.clientY, moved: 0 };
      beginCameraDrag(optCamRef.current);
      e.currentTarget.setPointerCapture(e.pointerId);
    },
    onPointerMove: (e: React.PointerEvent<HTMLCanvasElement>) => {
      if (!optDragRef.current) return;
      const dx = e.clientX - optDragRef.current.x;
      const dy = e.clientY - optDragRef.current.y;
      optDragRef.current.moved += Math.hypot(dx, dy);
      moveCameraDrag(optCamRef.current, dx, dy, 0.0095);
      optDragRef.current.x = e.clientX;
      optDragRef.current.y = e.clientY;
    },
    onPointerUp: (e: React.PointerEvent<HTMLCanvasElement>) => {
      if (!optDragRef.current) return;
      const moved = optDragRef.current.moved;
      optDragRef.current = null;
      endCameraDrag(optCamRef.current);
      if (moved < 5) {
        const canvas = e.currentTarget;
        const rect = canvas.getBoundingClientRect();
        const scale = Math.min(rect.width, rect.height) * 0.30;
        const hit = unprojectGround(
          e.clientX - rect.left,
          e.clientY - rect.top,
          optCamRef.current.az,
          optCamRef.current.el,
          optCamRef.current.zoom,
          rect.width * 0.5,
          rect.height * 0.56,
          scale
        );
        if (hit) {
          if (soundEnabledRef.current) unlockAudio();
          setStartPt(hit);
          resetOptimizers(surface, hit);
        }
      }
    },
    onPointerCancel: () => {
      optDragRef.current = null;
      endCameraDrag(optCamRef.current);
    }
  });

  const simLatex =
    activeTab === 'landscape'
      ? lastValidEvalRef.current.latex
      : activeTab === 'optimizer'
        ? '\\mathbf{m}_t = \\beta_1 \\mathbf{m}_{t-1} + (1-\\beta_1)\\nabla L(\\theta_t), \\quad \\theta_{t+1} = \\theta_t - \\frac{\\eta}{\\sqrt{\\hat{v}_t}+\\epsilon}\\hat{\\mathbf{m}}_t'
        : '\\delta^{(l)} = \\left((W^{(l+1)})^\\top \\delta^{(l+1)}\\right) \\odot \\sigma\'(z^{(l)}), \\qquad \\nabla_{W^{(l)}} L = \\delta^{(l)} (a^{(l-1)})^\\top';

  const simFormulaLabel =
    activeTab === 'landscape'
      ? `L(x, z) = ${equationText}`
      : activeTab === 'optimizer'
        ? 'mₜ = β₁mₜ₋₁ + (1−β₁)∇L,   θₜ₊₁ = θₜ − η · m̂ₜ / (√v̂ₜ + ε)'
        : 'δ⁽ˡ⁾ = ((W⁽ˡ⁺¹⁾)ᵀ δ⁽ˡ⁺¹⁾) ⊙ σ′(z⁽ˡ⁾),   ∇_W L = δ⁽ˡ⁾ (a⁽ˡ⁻¹⁾)ᵀ';

  return (
    <section id="simulations" className="py-14 border-b border-slate-200 dark:border-slate-800 bg-atelier-grid">
      <div className="max-w-[1440px] mx-auto px-6">
        <div className="flex flex-col lg:flex-row lg:items-end justify-between gap-4 mb-6">
          <div>
            <div className="text-xs font-mono-tabular text-blue-700 dark:text-sky-400 font-semibold mb-1.5">
              04. Dynamic Simulations · Custom Non-Convex 3D Surfaces · Optimizer Physics · Web Audio Synth
            </div>
            <h2 className="font-display text-2xl sm:text-3xl font-bold text-slate-900 dark:text-slate-50">
              3D Loss Landscapes & Optimization Simulations
            </h2>
          </div>

          <div className="flex flex-wrap items-center gap-3">
            <div className="flex flex-wrap items-center gap-1 p-1 bg-slate-200/70 dark:bg-slate-800 rounded-lg">
              <button
                type="button"
                onClick={() => {
                  if (soundEnabled) unlockAudio();
                  setActiveTab('landscape');
                }}
                className={`px-3.5 py-1.5 text-xs font-medium rounded-md transition-colors whitespace-nowrap shrink-0 cursor-pointer ${
                  activeTab === 'landscape'
                    ? 'bg-white text-slate-900 shadow-xs dark:bg-slate-900 dark:text-sky-400'
                    : 'text-slate-600 hover:text-slate-900 dark:text-slate-400 dark:hover:text-slate-100'
                }`}
              >
                3D Loss Landscape Explorer
              </button>
              <button
                type="button"
                onClick={() => {
                  if (soundEnabled) unlockAudio();
                  setActiveTab('optimizer');
                }}
                className={`px-3.5 py-1.5 text-xs font-medium rounded-md transition-colors whitespace-nowrap shrink-0 cursor-pointer ${
                  activeTab === 'optimizer'
                    ? 'bg-white text-slate-900 shadow-xs dark:bg-slate-900 dark:text-sky-400'
                    : 'text-slate-600 hover:text-slate-900 dark:text-slate-400 dark:hover:text-slate-100'
                }`}
              >
                3D Optimizer Race (SGD · Momentum · Adam)
              </button>
              <button
                type="button"
                onClick={() => {
                  if (soundEnabled) unlockAudio();
                  setActiveTab('neural');
                }}
                className={`px-3.5 py-1.5 text-xs font-medium rounded-md transition-colors whitespace-nowrap shrink-0 cursor-pointer ${
                  activeTab === 'neural'
                    ? 'bg-white text-slate-900 shadow-xs dark:bg-slate-900 dark:text-sky-400'
                    : 'text-slate-600 hover:text-slate-900 dark:text-slate-400 dark:hover:text-slate-100'
                }`}
              >
                Neural Backprop & Activation Flow
              </button>
            </div>

            <button
              type="button"
              onClick={() => {
                const next = !soundEnabled;
                if (next) unlockAudio();
                setSoundEnabled(next);
              }}
              className={`inline-flex items-center gap-1.5 px-3 py-2 text-xs font-medium rounded-lg border transition-colors whitespace-nowrap shrink-0 cursor-pointer ${
                soundEnabled
                  ? 'border-emerald-600/40 bg-emerald-50 text-emerald-800 dark:bg-emerald-950/50 dark:text-emerald-300 dark:border-emerald-500/40'
                  : 'border-slate-200 dark:border-slate-700 bg-white dark:bg-slate-900 text-slate-600 dark:text-slate-400'
              }`}
              title="Toggle Web Audio synthesizer feedback tones"
            >
              {soundEnabled ? <Volume2 className="w-3.5 h-3.5" /> : <VolumeX className="w-3.5 h-3.5" />}
              <span>{soundEnabled ? 'Synth Audio: On' : 'Synth Audio: Muted'}</span>
            </button>
          </div>
        </div>

        {activeTab === 'landscape' ? (
          <div className="atelier-panel-enter grid grid-cols-1 lg:grid-cols-12 gap-6 items-stretch">
            <div className="lg:col-span-8 bg-white dark:bg-slate-900 border border-slate-200 dark:border-slate-800 rounded-xl p-4 sm:p-5 flex flex-col justify-between shadow-xs dark:shadow-none">
              <div className="flex flex-wrap items-center justify-between gap-2 mb-3">
                <div className="flex flex-wrap items-center gap-1.5">
                  {NON_CONVEX_PRESETS.map((preset) => (
                    <button
                      key={preset.id}
                      type="button"
                      onClick={() => {
                        setLandPresetId(preset.id);
                        setEquationText(preset.equation);
                        setLandAmp(preset.a);
                        setLandFreq(preset.w);
                        setLandCurv(preset.k);
                      }}
                      className={`px-3 py-1.5 text-xs font-medium rounded-md transition-colors whitespace-nowrap shrink-0 cursor-pointer ${
                        landPresetId === preset.id && equationText === preset.equation
                          ? 'bg-blue-700 text-white dark:bg-sky-500 dark:text-slate-950'
                          : 'bg-slate-100 text-slate-700 hover:bg-slate-200 dark:bg-slate-800 dark:text-slate-300'
                      }`}
                    >
                      {preset.label}
                    </button>
                  ))}
                </div>

                <div className="flex flex-wrap items-center gap-1.5">
                  <div className="flex gap-0.5 p-0.5 bg-slate-100 dark:bg-slate-800 rounded-md">
                    {([
                      ['shaded', 'Shaded'],
                      ['wireframe', 'Wireframe'],
                      ['contour', 'Iso-Slice']
                    ] as const).map(([mKey, mLbl]) => (
                      <button
                        key={mKey}
                        type="button"
                        onClick={() => setLandMode(mKey)}
                        className={`px-2 py-1 text-[11px] font-medium rounded transition-colors whitespace-nowrap shrink-0 cursor-pointer ${
                          landMode === mKey
                            ? 'bg-white text-slate-900 shadow-xs dark:bg-slate-900 dark:text-sky-400'
                            : 'text-slate-600 dark:text-slate-400'
                        }`}
                      >
                        {mLbl}
                      </button>
                    ))}
                  </div>
                  <button
                    type="button"
                    onClick={() => setLandAutoOrbit((v) => !v)}
                    className={`inline-flex items-center gap-1 px-2.5 py-1.5 text-xs font-medium rounded-md transition-colors whitespace-nowrap shrink-0 cursor-pointer ${
                      landAutoOrbit
                        ? 'bg-sky-600 text-white hover:bg-sky-700'
                        : 'border border-slate-200 dark:border-slate-700 text-slate-700 dark:text-slate-200'
                    }`}
                  >
                    <RotateCw className={`w-3.5 h-3.5 ${landAutoOrbit ? 'animate-spin' : ''}`} style={landAutoOrbit ? { animationDuration: '6s' } : undefined} />
                    <span>{landAutoOrbit ? 'Auto-Orbit: On' : 'Auto-Orbit: Off'}</span>
                  </button>
                  <button
                    type="button"
                    onClick={() => setCameraTarget(landCamRef.current, { zoom: landCamRef.current.targetZoom * 1.15 })}
                    className="p-1.5 rounded-md border border-slate-200 dark:border-slate-700 text-slate-700 dark:text-slate-200 cursor-pointer"
                    title="Zoom In"
                  >
                    <ZoomIn className="w-3.5 h-3.5" />
                  </button>
                  <button
                    type="button"
                    onClick={() => setCameraTarget(landCamRef.current, { zoom: landCamRef.current.targetZoom * 0.87 })}
                    className="p-1.5 rounded-md border border-slate-200 dark:border-slate-700 text-slate-700 dark:text-slate-200 cursor-pointer"
                    title="Zoom Out"
                  >
                    <ZoomOut className="w-3.5 h-3.5" />
                  </button>
                  <button
                    type="button"
                    onClick={() => setCameraTarget(landCamRef.current, { az: 0.68, el: 0.54, zoom: 1.0 })}
                    className="p-1.5 rounded-md border border-slate-200 dark:border-slate-700 text-slate-700 dark:text-slate-200 cursor-pointer"
                    title="Reset Camera"
                  >
                    <Compass className="w-3.5 h-3.5" />
                  </button>
                </div>
              </div>

              <div className="relative rounded-lg overflow-hidden border border-slate-800">
                <canvas
                  ref={landCanvasRef}
                  {...attachLandDrag()}
                  className="w-full h-[380px] block cursor-grab touch-none"
                  aria-label="Interactive customizable 3D non-convex loss landscape surface viewer"
                />
                <div className="pointer-events-none absolute top-3 left-3 bg-slate-950/75 backdrop-blur-md border border-slate-700/70 rounded-md px-2.5 py-1 text-[11px] font-mono-tabular text-slate-200">
                  Hessian: <span className="text-sky-300 font-semibold">{localGeo.regime}</span> · L = {localGeo.loss.toFixed(3)}
                </div>
                <div className="pointer-events-none absolute bottom-3 right-3 bg-slate-950/75 backdrop-blur-md border border-slate-700/70 rounded-md px-2.5 py-1 text-[11px] font-mono-tabular text-emerald-300">
                  |∇L| = {localGeo.gradNorm.toFixed(3)} · ({probeCoord.x.toFixed(2)}, {probeCoord.z.toFixed(2)})
                </div>
              </div>

              <div className="flex flex-wrap items-center justify-between gap-2 mt-3 pt-2.5 border-t border-slate-200 dark:border-slate-800 text-xs font-mono-tabular text-slate-600 dark:text-slate-400">
                <span>Click surface floor to inspect Hessian curvature &amp; steepest descent −∇L · Drag/flick to orbit</span>
                <span className="font-semibold text-slate-900 dark:text-slate-200">
                  Probe ({probeCoord.x.toFixed(2)}, {probeCoord.z.toFixed(2)}) · L={localGeo.loss.toFixed(3)}
                </span>
              </div>
            </div>

            <div className="lg:col-span-4 bg-white dark:bg-slate-900 border border-slate-200 dark:border-slate-800 rounded-xl p-5 flex flex-col justify-between space-y-4 shadow-xs dark:shadow-none">
              <div className="space-y-4">
                <div>
                  <div className="flex items-center justify-between gap-2 mb-1">
                    <label htmlFor="custom-loss-eq" className="text-xs font-mono-tabular font-semibold text-slate-700 dark:text-slate-200">
                      Custom Equation L(x, z)
                    </label>
                    <span className={`text-[11px] font-mono-tabular font-semibold ${compiledExpr.ok ? 'text-emerald-700 dark:text-emerald-400' : 'text-rose-600 dark:text-rose-400'}`}>
                      {compiledExpr.ok ? 'Valid AST' : 'Syntax Error'}
                    </span>
                  </div>
                  <input
                    id="custom-loss-eq"
                    type="text"
                    value={equationText}
                    onChange={(e) => setEquationText(e.target.value)}
                    spellCheck={false}
                    className="w-full rounded-lg border border-slate-200 dark:border-slate-700 bg-slate-50 dark:bg-slate-950 px-3 py-2 text-xs font-mono-tabular text-slate-900 dark:text-sky-200"
                    placeholder="e.g. k*(x^2 + z^2) + a*sin(w*x)*cos(w*z)"
                  />
                  {!compiledExpr.ok ? (
                    <div className="mt-1 text-[11px] font-mono-tabular text-rose-600 dark:text-rose-400">
                      {compiledExpr.error}
                    </div>
                  ) : (
                    <div className="mt-1 text-[11px] text-slate-500 dark:text-slate-400">
                      Vars: <span className="font-mono-tabular">x, z, a, w, k</span> · Ops: <span className="font-mono-tabular">^ sin cos exp abs sqrt tanh</span>
                    </div>
                  )}
                </div>

                <div className="space-y-2.5 pt-2 border-t border-slate-200 dark:border-slate-800 text-xs font-mono-tabular">
                  <div>
                    <div className="flex justify-between text-slate-600 dark:text-slate-400 mb-0.5">
                      <span>Non-Convex Amplitude a</span>
                      <span className="font-semibold text-slate-900 dark:text-slate-100">{landAmp.toFixed(2)}</span>
                    </div>
                    <input type="range" min={0} max={1.4} step={0.05} value={landAmp} onChange={(e) => setLandAmp(+e.target.value)} className="w-full" />
                  </div>
                  <div>
                    <div className="flex justify-between text-slate-600 dark:text-slate-400 mb-0.5">
                      <span>Ripple Frequency ω</span>
                      <span className="font-semibold text-slate-900 dark:text-slate-100">{landFreq.toFixed(1)}</span>
                    </div>
                    <input type="range" min={0.6} max={6.0} step={0.2} value={landFreq} onChange={(e) => setLandFreq(+e.target.value)} className="w-full" />
                  </div>
                  <div>
                    <div className="flex justify-between text-slate-600 dark:text-slate-400 mb-0.5">
                      <span>Quadratic Curvature k</span>
                      <span className="font-semibold text-slate-900 dark:text-slate-100">{landCurv.toFixed(2)}</span>
                    </div>
                    <input type="range" min={0} max={1.0} step={0.04} value={landCurv} onChange={(e) => setLandCurv(+e.target.value)} className="w-full" />
                  </div>
                  <div>
                    <div className="flex items-center justify-between text-slate-600 dark:text-slate-400 mb-0.5">
                      <span>Iso-Level Slice c</span>
                      <button
                        type="button"
                        onClick={() => setIsoAnimate((v) => !v)}
                        className={`px-2 py-0.5 rounded text-[10.5px] font-medium cursor-pointer ${
                          isoAnimate ? 'bg-amber-600 text-white' : 'border border-slate-200 dark:border-slate-700'
                        }`}
                      >
                        {isoAnimate ? 'Sweep: On' : 'Sweep Slice'}
                      </button>
                    </div>
                    <input
                      type="range"
                      min={0.05}
                      max={0.95}
                      step={0.02}
                      value={isoLevelNorm}
                      onChange={(e) => {
                        setIsoAnimate(false);
                        setIsoLevelNorm(+e.target.value);
                      }}
                      className="w-full"
                    />
                  </div>
                </div>

                <div className="pt-2 border-t border-slate-200 dark:border-slate-800 space-y-2.5">
                  <div className="flex items-center justify-between gap-2">
                    <span className="text-[11px] font-mono-tabular text-slate-500 dark:text-slate-400">
                      Local Hessian Geometry
                    </span>
                    <div className="flex items-center gap-1.5">
                      <button
                        type="button"
                        onClick={() => {
                          if (soundEnabledRef.current) unlockAudio();
                          setProbeRolling((r) => !r);
                        }}
                        className="inline-flex items-center gap-1 px-2.5 py-1 rounded bg-blue-700 text-white dark:bg-sky-500 dark:text-slate-950 text-[11px] font-semibold cursor-pointer"
                      >
                        {probeRolling ? <Pause className="w-3 h-3" /> : <Play className="w-3 h-3" />}
                        <span>{probeRolling ? 'Pause Roll' : 'Drop Gradient Ball'}</span>
                      </button>
                      <button
                        type="button"
                        onClick={() => {
                          setProbeRolling(false);
                          const reset = { x: 0.42, z: -0.35 };
                          probeTrailRef.current = [reset];
                          setProbeCoord(reset);
                        }}
                        className="p-1 rounded border border-slate-200 dark:border-slate-700 text-slate-600 dark:text-slate-300 cursor-pointer"
                        title="Reset Probe"
                      >
                        <RotateCcw className="w-3 h-3" />
                      </button>
                    </div>
                  </div>

                  <div className="grid grid-cols-3 gap-2 text-center font-mono-tabular">
                    <div className="p-2 rounded bg-slate-50 dark:bg-slate-800">
                      <div className="text-sm font-bold text-blue-700 dark:text-sky-400">{localGeo.loss.toFixed(3)}</div>
                      <div className="text-[10.5px] text-slate-500">Loss L</div>
                    </div>
                    <div className="p-2 rounded bg-slate-50 dark:bg-slate-800">
                      <div className="text-sm font-bold text-emerald-700 dark:text-emerald-400">{localGeo.gradNorm.toFixed(2)}</div>
                      <div className="text-[10.5px] text-slate-500">‖∇L‖₂</div>
                    </div>
                    <div className="p-2 rounded bg-slate-50 dark:bg-slate-800">
                      <div className="text-sm font-bold text-amber-700 dark:text-amber-400">
                        {localGeo.lambda1.toFixed(1)}, {localGeo.lambda2.toFixed(1)}
                      </div>
                      <div className="text-[10.5px] text-slate-500">Hessian λ₁,λ₂</div>
                    </div>
                  </div>

                  <div className="flex items-center justify-between text-xs font-mono-tabular px-2.5 py-1.5 rounded bg-slate-50 dark:bg-slate-800/70">
                    <span className="text-slate-500">Local Topology:</span>
                    <span
                      className={`font-semibold ${
                        localGeo.regime === 'Convex Valley'
                          ? 'text-emerald-700 dark:text-emerald-400'
                          : localGeo.regime === 'Saddle Point'
                            ? 'text-amber-700 dark:text-amber-400'
                            : localGeo.regime === 'Concave Peak'
                              ? 'text-rose-700 dark:text-rose-400'
                              : 'text-slate-700 dark:text-slate-300'
                      }`}
                    >
                      {localGeo.regime}
                    </span>
                  </div>
                </div>
              </div>

              <div className="rounded-lg bg-slate-950 border border-slate-800 px-3.5 py-2.5">
                <div className="flex items-center justify-between gap-2 mb-1">
                  <span className="text-[11px] font-mono-tabular text-slate-400">Equation LaTeX</span>
                  <button
                    type="button"
                    onClick={() => {
                      navigator.clipboard?.writeText(simLatex).catch(() => {});
                      setCopiedLatex(true);
                      setTimeout(() => setCopiedLatex(false), 1600);
                    }}
                    className="inline-flex items-center gap-1 px-2 py-0.5 rounded border border-slate-700 text-[11px] font-medium text-sky-300 hover:border-sky-400 cursor-pointer"
                  >
                    {copiedLatex ? <Check className="w-3 h-3 text-emerald-400" /> : <Copy className="w-3 h-3" />}
                    <span>{copiedLatex ? 'Copied' : 'Copy LaTeX'}</span>
                  </button>
                </div>
                <div className="font-math text-xs text-sky-200 overflow-x-auto whitespace-nowrap">
                  {simFormulaLabel}
                </div>
              </div>
            </div>
          </div>
        ) : activeTab === 'optimizer' ? (
          <div className="atelier-panel-enter grid grid-cols-1 lg:grid-cols-12 gap-6 items-stretch">
            <div className="lg:col-span-8 bg-white dark:bg-slate-900 border border-slate-200 dark:border-slate-800 rounded-xl p-4 sm:p-5 flex flex-col justify-between shadow-xs dark:shadow-none">
              <div className="flex flex-wrap items-center justify-between gap-2 mb-3">
                <div className="flex flex-wrap items-center gap-1.5">
                  {([
                    ['saddle', 'Saddle Point'],
                    ['rosenbrock', 'Rosenbrock Ravine'],
                    ['multiminima', 'Multi-Minima'],
                    ['bowl', 'Elliptic Bowl']
                  ] as const).map(([key, lbl]) => (
                    <button
                      key={key}
                      type="button"
                      onClick={() => {
                        const def = defaultStartFor(key);
                        setSurface(key);
                        setStartPt(def);
                        resetOptimizers(key, def);
                      }}
                      className={`px-3 py-1.5 text-xs font-medium rounded-md transition-colors whitespace-nowrap shrink-0 cursor-pointer ${
                        surface === key
                          ? 'bg-blue-700 text-white dark:bg-sky-500 dark:text-slate-950'
                          : 'bg-slate-100 text-slate-700 hover:bg-slate-200 dark:bg-slate-800 dark:text-slate-300'
                      }`}
                    >
                      {lbl}
                    </button>
                  ))}
                </div>

                <div className="flex flex-wrap items-center gap-1.5">
                  <button
                    type="button"
                    onClick={() => setOptAutoOrbit((v) => !v)}
                    className={`inline-flex items-center gap-1 px-2.5 py-1.5 text-xs font-medium rounded-md transition-colors whitespace-nowrap shrink-0 cursor-pointer ${
                      optAutoOrbit
                        ? 'bg-sky-600 text-white hover:bg-sky-700'
                        : 'border border-slate-200 dark:border-slate-700 text-slate-700 dark:text-slate-200'
                    }`}
                  >
                    <RotateCw className={`w-3.5 h-3.5 ${optAutoOrbit ? 'animate-spin' : ''}`} style={optAutoOrbit ? { animationDuration: '6s' } : undefined} />
                    <span>{optAutoOrbit ? 'Auto-Orbit: On' : 'Auto-Orbit: Off'}</span>
                  </button>
                  <button
                    type="button"
                    onClick={() => setCameraTarget(optCamRef.current, { zoom: optCamRef.current.targetZoom * 1.15 })}
                    className="p-1.5 rounded-md border border-slate-200 dark:border-slate-700 text-slate-700 dark:text-slate-200 cursor-pointer"
                    title="Zoom In"
                  >
                    <ZoomIn className="w-3.5 h-3.5" />
                  </button>
                  <button
                    type="button"
                    onClick={() => setCameraTarget(optCamRef.current, { zoom: optCamRef.current.targetZoom * 0.87 })}
                    className="p-1.5 rounded-md border border-slate-200 dark:border-slate-700 text-slate-700 dark:text-slate-200 cursor-pointer"
                    title="Zoom Out"
                  >
                    <ZoomOut className="w-3.5 h-3.5" />
                  </button>
                  <button
                    type="button"
                    onClick={() => setCameraTarget(optCamRef.current, { az: 0.62, el: 0.52, zoom: 1.0 })}
                    className="p-1.5 rounded-md border border-slate-200 dark:border-slate-700 text-slate-700 dark:text-slate-200 cursor-pointer"
                    title="Reset Camera"
                  >
                    <Compass className="w-3.5 h-3.5" />
                  </button>
                </div>
              </div>

              <canvas
                ref={optCanvasRef}
                {...attachOptDrag()}
                className="w-full h-[360px] rounded-lg border border-slate-800 block cursor-grab touch-none"
                aria-label="3D gradient descent optimizer race simulation"
              />

              <div className="flex flex-wrap items-center justify-between gap-2 mt-3 pt-2.5 border-t border-slate-200 dark:border-slate-800 text-xs font-mono-tabular text-slate-600 dark:text-slate-400">
                <span>Click terrain to drop new starting θ₀ · Drag/flick to orbit 3D landscape</span>
                <span className="font-semibold text-slate-900 dark:text-slate-200">
                  Step {optStepCount} · Start ({startPt.x.toFixed(2)}, {startPt.z.toFixed(2)})
                </span>
              </div>
            </div>

            <div className="lg:col-span-4 bg-white dark:bg-slate-900 border border-slate-200 dark:border-slate-800 rounded-xl p-5 flex flex-col justify-between space-y-4 shadow-xs dark:shadow-none">
              <div className="space-y-4">
                <div className="flex flex-wrap items-center gap-2">
                  <button
                    type="button"
                    onClick={() => {
                      if (soundEnabledRef.current) unlockAudio();
                      setOptRunning((r) => !r);
                    }}
                    className="inline-flex items-center gap-1.5 px-3.5 py-2 rounded-lg bg-blue-700 text-white text-xs font-semibold hover:bg-blue-800 dark:bg-sky-500 dark:text-slate-950 cursor-pointer"
                  >
                    {optRunning ? <Pause className="w-3.5 h-3.5" /> : <Play className="w-3.5 h-3.5" />}
                    <span>{optRunning ? 'Pause' : 'Run Race'}</span>
                  </button>
                  <button
                    type="button"
                    onClick={() => {
                      if (soundEnabledRef.current) unlockAudio();
                      stepOptimizersOnce(surface, eta, beta, optStepCount + 1);
                      setOptStepCount((c) => c + 1);
                      setOptSnapshot(
                        agentsRef.current.map((a) => {
                          const ev = evalLandscape(surface, a.x, a.z);
                          return { name: a.name, color: a.color, loss: ev.loss, grad: Math.hypot(ev.gx, ev.gz) };
                        })
                      );
                    }}
                    className="inline-flex items-center gap-1 px-3 py-2 rounded-lg border border-slate-200 dark:border-slate-700 text-xs font-medium cursor-pointer"
                  >
                    <SkipForward className="w-3.5 h-3.5" />
                    <span>Step</span>
                  </button>
                  <button
                    type="button"
                    onClick={() => {
                      if (soundEnabledRef.current) unlockAudio();
                      resetOptimizers(surface, startPt);
                    }}
                    className="inline-flex items-center gap-1 px-3 py-2 rounded-lg border border-slate-200 dark:border-slate-700 text-xs font-medium cursor-pointer"
                  >
                    <RotateCcw className="w-3.5 h-3.5" />
                    <span>Relaunch</span>
                  </button>
                </div>

                <div className="space-y-3 pt-2 border-t border-slate-200 dark:border-slate-800 text-xs font-mono-tabular">
                  <div>
                    <div className="flex justify-between text-slate-600 dark:text-slate-400 mb-1">
                      <span>Learning Rate η</span>
                      <span className="font-semibold text-slate-900 dark:text-slate-100">{eta.toFixed(2)}</span>
                    </div>
                    <input type="range" min={0.02} max={0.22} step={0.01} value={eta} onChange={(e) => setEta(+e.target.value)} className="w-full" />
                  </div>
                  <div>
                    <div className="flex justify-between text-slate-600 dark:text-slate-400 mb-1">
                      <span>Momentum Friction β</span>
                      <span className="font-semibold text-slate-900 dark:text-slate-100">{beta.toFixed(2)}</span>
                    </div>
                    <input type="range" min={0.30} max={0.95} step={0.03} value={beta} onChange={(e) => setBeta(+e.target.value)} className="w-full" />
                  </div>
                </div>

                <div className="space-y-2 pt-2 border-t border-slate-200 dark:border-slate-800">
                  <div className="text-[11px] font-mono-tabular text-slate-500 dark:text-slate-400">
                    Live Trajectory Telemetry
                  </div>
                  {optSnapshot.map((s) => (
                    <div key={s.name} className="flex items-center justify-between text-xs font-mono-tabular py-1.5 px-2.5 rounded bg-slate-50 dark:bg-slate-800/70">
                      <span className="font-semibold" style={{ color: s.color }}>{s.name}</span>
                      <span className="text-slate-700 dark:text-slate-200">
                        L={s.loss.toFixed(3)} · ‖∇‖={s.grad.toFixed(2)}
                      </span>
                    </div>
                  ))}
                </div>

                <div>
                  <div className="text-[11px] font-mono-tabular text-slate-500 dark:text-slate-400 mb-1">
                    Loss Convergence Comparison
                  </div>
                  <svg viewBox="0 0 240 68" className="w-full h-16 rounded bg-slate-950 border border-slate-800">
                    {agentsRef.current.map((ag) => {
                      const vals = ag.trail.map((t) => t.loss);
                      if (vals.length < 2) return null;
                      const maxV = Math.max(0.5, ...vals);
                      const pts = vals
                        .map((v, i) => {
                          const x = 8 + (i / Math.max(1, vals.length - 1)) * 224;
                          const y = 60 - Math.min(1, Math.max(0, v / maxV)) * 52;
                          return `${x.toFixed(1)},${y.toFixed(1)}`;
                        })
                        .join(' ');
                      return <polyline key={ag.name} fill="none" stroke={ag.color} strokeWidth="1.8" points={pts} />;
                    })}
                  </svg>
                </div>
              </div>

              <div className="rounded-lg bg-slate-950 border border-slate-800 px-3.5 py-2.5">
                <div className="flex items-center justify-between gap-2 mb-1">
                  <span className="text-[11px] font-mono-tabular text-slate-400">Update Rule LaTeX</span>
                  <button
                    type="button"
                    onClick={() => {
                      navigator.clipboard?.writeText(simLatex).catch(() => {});
                      setCopiedLatex(true);
                      setTimeout(() => setCopiedLatex(false), 1600);
                    }}
                    className="inline-flex items-center gap-1 px-2 py-0.5 rounded border border-slate-700 text-[11px] font-medium text-sky-300 hover:border-sky-400 cursor-pointer"
                  >
                    {copiedLatex ? <Check className="w-3 h-3 text-emerald-400" /> : <Copy className="w-3 h-3" />}
                    <span>{copiedLatex ? 'Copied' : 'Copy LaTeX'}</span>
                  </button>
                </div>
                <div className="font-math text-xs text-sky-200 overflow-x-auto whitespace-nowrap">
                  {simFormulaLabel}
                </div>
              </div>
            </div>
          </div>
        ) : (
          <div className="atelier-panel-enter grid grid-cols-1 lg:grid-cols-12 gap-6 items-stretch">
            <div className="lg:col-span-8 bg-white dark:bg-slate-900 border border-slate-200 dark:border-slate-800 rounded-xl p-4 sm:p-5 flex flex-col justify-between shadow-xs dark:shadow-none">
              <div className="flex flex-wrap items-center justify-between gap-2 mb-3">
                <div className="flex flex-wrap items-center gap-1.5">
                  {([
                    ['xor', 'XOR Quadrants'],
                    ['rings', 'Concentric Rings'],
                    ['spiral', 'Two Spirals'],
                    ['diagonal', 'Diagonal Band']
                  ] as const).map(([key, lbl]) => (
                    <button
                      key={key}
                      type="button"
                      onClick={() => {
                        setNnPattern(key);
                        setMlp(initMlp(nnHidden, 7));
                      }}
                      className={`px-3 py-1.5 text-xs font-medium rounded-md transition-colors whitespace-nowrap shrink-0 cursor-pointer ${
                        nnPattern === key
                          ? 'bg-blue-700 text-white dark:bg-sky-500 dark:text-slate-950'
                          : 'bg-slate-100 text-slate-700 hover:bg-slate-200 dark:bg-slate-800 dark:text-slate-300'
                      }`}
                    >
                      {lbl}
                    </button>
                  ))}
                </div>

                <div className="flex items-center gap-1.5 text-xs font-mono-tabular text-slate-500 dark:text-slate-400">
                  <span>Sky: +Weight / Class 1</span>
                  <span>·</span>
                  <span>Rose: −Weight / Class 0</span>
                </div>
              </div>

              <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
                <canvas
                  ref={nnGraphCanvasRef}
                  className="w-full h-[320px] rounded-lg border border-slate-800 block"
                  aria-label="Animated neural network synaptic flow"
                />
                <canvas
                  ref={nnFieldCanvasRef}
                  className="w-full h-[320px] rounded-lg border border-slate-800 block"
                  aria-label="Live learned neural decision field"
                />
              </div>

              <div className="flex flex-wrap items-center justify-between gap-2 mt-3 pt-2.5 border-t border-slate-200 dark:border-slate-800 text-xs font-mono-tabular text-slate-600 dark:text-slate-400">
                <span>Forward signal droplets & real-time backpropagation weight updates</span>
                <span className="font-semibold text-emerald-700 dark:text-emerald-400">
                  Epoch {mlp.epoch} · Accuracy {(mlp.accuracy * 100).toFixed(1)}%
                </span>
              </div>
            </div>

            <div className="lg:col-span-4 bg-white dark:bg-slate-900 border border-slate-200 dark:border-slate-800 rounded-xl p-5 flex flex-col justify-between space-y-4 shadow-xs dark:shadow-none">
              <div className="space-y-4">
                <div className="flex flex-wrap items-center gap-2">
                  <button
                    type="button"
                    onClick={() => {
                      if (soundEnabledRef.current) unlockAudio();
                      setNnRunning((r) => !r);
                    }}
                    className="inline-flex items-center gap-1.5 px-3.5 py-2 rounded-lg bg-blue-700 text-white text-xs font-semibold hover:bg-blue-800 dark:bg-sky-500 dark:text-slate-950 cursor-pointer"
                  >
                    {nnRunning ? <Pause className="w-3.5 h-3.5" /> : <Play className="w-3.5 h-3.5" />}
                    <span>{nnRunning ? 'Pause Training' : 'Train Network'}</span>
                  </button>
                  <button
                    type="button"
                    onClick={() => {
                      if (soundEnabledRef.current) unlockAudio();
                      let cur = mlpRef.current;
                      for (let k = 0; k < 5; k++) cur = stepMlpEpoch(cur, nnData, nnLr, nnAct);
                      setMlp(cur);
                    }}
                    className="inline-flex items-center gap-1 px-3 py-2 rounded-lg border border-slate-200 dark:border-slate-700 text-xs font-medium cursor-pointer"
                  >
                    <SkipForward className="w-3.5 h-3.5" />
                    <span>+5 Epochs</span>
                  </button>
                  <button
                    type="button"
                    onClick={() => {
                      if (soundEnabledRef.current) unlockAudio();
                      mlpConvergedRef.current = false;
                      setMlp(initMlp(nnHidden, Math.floor(Math.random() * 50) + 3));
                    }}
                    className="inline-flex items-center gap-1 px-3 py-2 rounded-lg border border-slate-200 dark:border-slate-700 text-xs font-medium cursor-pointer"
                  >
                    <RotateCcw className="w-3.5 h-3.5" />
                    <span>Re-init</span>
                  </button>
                </div>

                <div className="grid grid-cols-2 gap-3 text-xs font-mono-tabular">
                  <div>
                    <label htmlFor="nn-act-sel" className="block text-slate-500 mb-1">Activation σ(z)</label>
                    <select
                      id="nn-act-sel"
                      value={nnAct}
                      onChange={(e) => {
                        setNnAct(e.target.value as ActivationKind);
                        setMlp(initMlp(nnHidden, 7));
                      }}
                      className="w-full rounded-md border border-slate-200 dark:border-slate-700 bg-slate-50 dark:bg-slate-800 px-2.5 py-1.5 text-xs"
                    >
                      <option value="tanh">tanh(z)</option>
                      <option value="relu">Leaky ReLU</option>
                      <option value="sigmoid">Sigmoid</option>
                    </select>
                  </div>
                  <div>
                    <div className="flex justify-between text-slate-500 mb-1">
                      <span>Hidden H</span>
                      <span className="font-semibold text-slate-900 dark:text-slate-100">{nnHidden}</span>
                    </div>
                    <input
                      type="range"
                      min={3}
                      max={6}
                      step={1}
                      value={nnHidden}
                      onChange={(e) => {
                        const h = parseInt(e.target.value, 10);
                        setNnHidden(h);
                        setMlp(initMlp(h, 7));
                      }}
                      className="w-full"
                    />
                  </div>
                </div>

                <div className="text-xs font-mono-tabular">
                  <div className="flex justify-between text-slate-600 dark:text-slate-400 mb-1">
                    <span>Learning Rate η</span>
                    <span className="font-semibold text-slate-900 dark:text-slate-100">{nnLr.toFixed(2)}</span>
                  </div>
                  <input type="range" min={0.04} max={0.45} step={0.02} value={nnLr} onChange={(e) => setNnLr(+e.target.value)} className="w-full" />
                </div>

                <div className="grid grid-cols-3 gap-2 text-center font-mono-tabular">
                  <div className="p-2 rounded bg-slate-50 dark:bg-slate-800">
                    <div className="text-base font-bold text-blue-700 dark:text-sky-400">
                      {(mlp.lossHistory[mlp.lossHistory.length - 1] ?? 0.69).toFixed(3)}
                    </div>
                    <div className="text-[11px] text-slate-500">BCE Loss</div>
                  </div>
                  <div className="p-2 rounded bg-slate-50 dark:bg-slate-800">
                    <div className="text-base font-bold text-emerald-700 dark:text-emerald-400">
                      {(mlp.accuracy * 100).toFixed(0)}%
                    </div>
                    <div className="text-[11px] text-slate-500">Accuracy</div>
                  </div>
                  <div className="p-2 rounded bg-slate-50 dark:bg-slate-800">
                    <div className="text-base font-bold text-amber-700 dark:text-amber-400">
                      {mlp.lastGradNorm.toFixed(2)}
                    </div>
                    <div className="text-[11px] text-slate-500">‖∇W‖₂</div>
                  </div>
                </div>

                <div>
                  <div className="text-[11px] font-mono-tabular text-slate-500 dark:text-slate-400 mb-1">
                    Training Cross-Entropy Loss
                  </div>
                  <svg viewBox="0 0 240 58" className="w-full h-14 rounded bg-slate-950 border border-slate-800">
                    {mlp.lossHistory.length > 1 && (() => {
                      const maxV = Math.max(0.75, ...mlp.lossHistory);
                      const pts = mlp.lossHistory
                        .map((v, i) => {
                          const x = 8 + (i / Math.max(1, mlp.lossHistory.length - 1)) * 224;
                          const y = 52 - (v / maxV) * 44;
                          return `${x.toFixed(1)},${y.toFixed(1)}`;
                        })
                        .join(' ');
                      return <polyline fill="none" stroke="#10b981" strokeWidth="2" points={pts} />;
                    })()}
                  </svg>
                </div>
              </div>

              <div className="rounded-lg bg-slate-950 border border-slate-800 px-3.5 py-2.5">
                <div className="flex items-center justify-between gap-2 mb-1">
                  <span className="text-[11px] font-mono-tabular text-slate-400">Backpropagation LaTeX</span>
                  <button
                    type="button"
                    onClick={() => {
                      navigator.clipboard?.writeText(simLatex).catch(() => {});
                      setCopiedLatex(true);
                      setTimeout(() => setCopiedLatex(false), 1600);
                    }}
                    className="inline-flex items-center gap-1 px-2 py-0.5 rounded border border-slate-700 text-[11px] font-medium text-sky-300 hover:border-sky-400 cursor-pointer"
                  >
                    {copiedLatex ? <Check className="w-3 h-3 text-emerald-400" /> : <Copy className="w-3 h-3" />}
                    <span>{copiedLatex ? 'Copied' : 'Copy LaTeX'}</span>
                  </button>
                </div>
                <div className="font-math text-xs text-sky-200 overflow-x-auto whitespace-nowrap">
                  {simFormulaLabel}
                </div>
              </div>
            </div>
          </div>
        )}
      </div>
    </section>
  );
}
