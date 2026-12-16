import { useEffect, useMemo, useRef, useState } from 'react';
import { Check, Compass, Copy, RotateCw } from 'lucide-react';
import { computeBiasVarianceSweep } from '../engine/mlSolvers';
import {
  beginCameraDrag,
  createSpringCamera,
  endCameraDrag,
  moveCameraDrag,
  setCameraTarget,
  stepSpringCamera,
  type SpringCameraState
} from '../engine/cameraSpring';
import { PCA3DInspector } from './PCA3DInspector';

function normalCDF(z: number): number {
  const t = 1 / (1 + 0.2316419 * Math.abs(z));
  const d = 0.3989423 * Math.exp((-z * z) / 2);
  const p = d * t * (0.3193815 + t * (-0.3565638 + t * (1.781478 + t * (-1.821256 + t * 1.330274))));
  return z > 0 ? 1 - p : p;
}

function proj3D(
  x: number,
  y: number,
  z: number,
  az: number,
  el: number,
  cx: number,
  cy: number,
  scale: number
) {
  const rx = x * Math.cos(az) - z * Math.sin(az);
  const rz = x * Math.sin(az) + z * Math.cos(az);
  const ry = y * Math.cos(el) - rz * Math.sin(el);
  const rz2 = y * Math.sin(el) + rz * Math.cos(el);
  const persp = 3.2 / Math.max(1.1, 3.6 - rz2);
  return { sx: cx + rx * persp * scale, sy: cy - ry * persp * scale, depth: rz2 };
}

export function MathDiagnostics() {
  const [copiedDiag, setCopiedDiag] = useState<'eigen' | 'roc' | 'bv' | null>(null);
  const copyFormula = (key: 'eigen' | 'roc' | 'bv', tex: string) => {
    navigator.clipboard?.writeText(tex).catch(() => {});
    setCopiedDiag(key);
    setTimeout(() => setCopiedDiag((cur) => (cur === key ? null : cur)), 1600);
  };

  // 1. 3D Matrix Eigen & SVD State with smooth interpolation & spring camera
  const [mat, setMat] = useState({ a: 1.5, b: 0.6, c: 0.6, d: 0.9 });
  const [eigenAuto, setEigenAuto] = useState(false);
  const eigenAutoRef = useRef(false);
  useEffect(() => {
    eigenAutoRef.current = eigenAuto;
  }, [eigenAuto]);
  const eigenCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const eigenTargetRef = useRef(mat);
  const eigenCurRef = useRef({ ...mat });
  const eigenCamRef = useRef(createSpringCamera({ az: 0.55, el: 0.48, minEl: 0.1, maxEl: 1.4 }));

  useEffect(() => {
    eigenTargetRef.current = mat;
  }, [mat]);

  const eigenStats = useMemo(() => {
    const { a, b, c, d } = mat;
    const tr = a + d;
    const det = a * d - b * c;
    const disc = tr * tr - 4 * det;
    let eigLabel = '';
    const eigVecs: Array<[number, number]> = [];

    if (disc >= 0) {
      const sq = Math.sqrt(disc);
      const l1 = 0.5 * (tr + sq);
      const l2 = 0.5 * (tr - sq);
      eigLabel = `λ₁ = ${l1.toFixed(2)}, λ₂ = ${l2.toFixed(2)}`;
      for (const lam of [l1, l2]) {
        if (Math.abs(b) > 1e-4) {
          const len = Math.hypot(b, lam - a);
          eigVecs.push([b / len, (lam - a) / len]);
        } else if (Math.abs(c) > 1e-4) {
          const len = Math.hypot(lam - d, c);
          eigVecs.push([(lam - d) / len, c / len]);
        } else {
          eigVecs.push(lam === l1 ? [1, 0] : [0, 1]);
        }
      }
    } else {
      const re = 0.5 * tr;
      const im = 0.5 * Math.sqrt(-disc);
      eigLabel = `λ = ${re.toFixed(2)} ± ${im.toFixed(2)}i`;
    }

    const g11 = a * a + c * c;
    const g12 = a * b + c * d;
    const g22 = b * b + d * d;
    const gTr = g11 + g22;
    const gDet = g11 * g22 - g12 * g12;
    const sDisc = Math.max(0, gTr * gTr - 4 * gDet);
    const sig1 = Math.sqrt(Math.max(0, 0.5 * (gTr + Math.sqrt(sDisc))));
    const sig2 = Math.sqrt(Math.max(0, 0.5 * (gTr - Math.sqrt(sDisc))));

    return { tr, det, eigLabel, eigVecs, sig1, sig2 };
  }, [mat]);

  useEffect(() => {
    const canvas = eigenCanvasRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext('2d');
    if (!ctx) return;
    let rafId = 0;
    let lastTs = performance.now();

    const render = (now: number) => {
      const dt = (now - lastTs) / 1000;
      lastTs = now;
      stepSpringCamera(eigenCamRef.current, dt, eigenAutoRef.current ? 0.34 : 0);

      const cur = eigenCurRef.current;
      const tgt = eigenTargetRef.current;
      cur.a += (tgt.a - cur.a) * 0.16;
      cur.b += (tgt.b - cur.b) * 0.16;
      cur.c += (tgt.c - cur.c) * 0.16;
      cur.d += (tgt.d - cur.d) * 0.16;

      const rect = canvas.getBoundingClientRect();
      const dpr = Math.min(window.devicePixelRatio || 1, 2);
      const W = Math.max(260, rect.width);
      const H = Math.max(200, rect.height);
      if (canvas.width !== Math.round(W * dpr)) {
        canvas.width = Math.round(W * dpr);
        canvas.height = Math.round(H * dpr);
      }
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
      const gradBg1 = ctx.createRadialGradient(W * 0.5, H * 0.5, 18, W * 0.5, H * 0.5, Math.max(W, H) * 0.68);
      gradBg1.addColorStop(0, '#101829');
      gradBg1.addColorStop(1, '#070B12');
      ctx.fillStyle = gradBg1;
      ctx.fillRect(0, 0, W, H);

      const cx = W * 0.5;
      const cy = H * 0.54;
      const scale = Math.min(W, H) * 0.23;
      const { az, el } = eigenCamRef.current;
      const detCur = cur.a * cur.d - cur.b * cur.c;

      // 3D Base Coordinate Grid
      ctx.strokeStyle = 'rgba(148, 163, 184, 0.14)';
      ctx.lineWidth = 1;
      for (let g = -1.2; g <= 1.21; g += 0.4) {
        const p1 = proj3D(g, 0, -1.2, az, el, cx, cy, scale);
        const p2 = proj3D(g, 0, 1.2, az, el, cx, cy, scale);
        const p3 = proj3D(-1.2, 0, g, az, el, cx, cy, scale);
        const p4 = proj3D(1.2, 0, g, az, el, cx, cy, scale);
        ctx.beginPath();
        ctx.moveTo(p1.sx, p1.sy);
        ctx.lineTo(p2.sx, p2.sy);
        ctx.moveTo(p3.sx, p3.sy);
        ctx.lineTo(p4.sx, p4.sy);
        ctx.stroke();
      }

      // 3D Unit Circle on floor
      ctx.save();
      ctx.setLineDash([4, 4]);
      ctx.strokeStyle = 'rgba(148, 163, 184, 0.45)';
      ctx.beginPath();
      for (let i = 0; i <= 64; i++) {
        const th = (i / 64) * Math.PI * 2;
        const p = proj3D(Math.cos(th), 0, Math.sin(th), az, el, cx, cy, scale);
        if (i === 0) ctx.moveTo(p.sx, p.sy);
        else ctx.lineTo(p.sx, p.sy);
      }
      ctx.stroke();
      ctx.restore();

      // 3D Deformed Ellipsoid Wireframe Rings (lifted by determinant area scaling)
      const hLift = Math.max(-0.55, Math.min(0.75, detCur * 0.25));
      for (const ringY of [0, hLift * 0.5, hLift]) {
        ctx.strokeStyle = ringY === hLift ? '#38bdf8' : 'rgba(56, 189, 248, 0.35)';
        ctx.lineWidth = ringY === hLift ? 2.2 : 1.1;
        ctx.beginPath();
        for (let i = 0; i <= 72; i++) {
          const th = (i / 72) * Math.PI * 2;
          const ux = Math.cos(th);
          const uz = Math.sin(th);
          const scaleRing = ringY === hLift * 0.5 ? 0.88 : 1.0;
          const tx = (cur.a * ux + cur.b * uz) * scaleRing;
          const tz = (cur.c * ux + cur.d * uz) * scaleRing;
          const p = proj3D(tx, ringY, tz, az, el, cx, cy, scale);
          if (i === 0) ctx.moveTo(p.sx, p.sy);
          else ctx.lineTo(p.sx, p.sy);
        }
        ctx.stroke();
      }

      // Transformed 3D basis vectors Ae1, Ae2
      const origin = proj3D(0, hLift, 0, az, el, cx, cy, scale);
      const drawVec3D = (vx: number, vz: number, color: string, label: string) => {
        const tip = proj3D(vx, hLift, vz, az, el, cx, cy, scale);
        ctx.strokeStyle = color;
        ctx.lineWidth = 2.4;
        ctx.beginPath();
        ctx.moveTo(origin.sx, origin.sy);
        ctx.lineTo(tip.sx, tip.sy);
        ctx.stroke();
        ctx.beginPath();
        ctx.arc(tip.sx, tip.sy, 4, 0, Math.PI * 2);
        ctx.fillStyle = color;
        ctx.fill();
        ctx.font = '600 11px "IBM Plex Mono", monospace';
        ctx.fillText(label, tip.sx + 6, tip.sy - 4);
      };

      drawVec3D(cur.a, cur.c, '#10b981', 'Ae₁');
      drawVec3D(cur.b, cur.d, '#f59e0b', 'Ae₂');

      // Animated sweeping unit vector u(θ) -> Au(θ) along 3D SVD ellipsoid
      const sweepTheta = now * 0.0016;
      const sxU = Math.cos(sweepTheta);
      const szU = Math.sin(sweepTheta);
      const txU = cur.a * sxU + cur.b * szU;
      const tzU = cur.c * sxU + cur.d * szU;
      const pSweepFloor = proj3D(sxU, 0, szU, az, el, cx, cy, scale);
      const pSweepTop = proj3D(txU, hLift, tzU, az, el, cx, cy, scale);
      ctx.save();
      ctx.setLineDash([3, 3]);
      ctx.strokeStyle = 'rgba(226, 232, 240, 0.55)';
      ctx.lineWidth = 1.1;
      ctx.beginPath();
      ctx.moveTo(pSweepFloor.sx, pSweepFloor.sy);
      ctx.lineTo(pSweepTop.sx, pSweepTop.sy);
      ctx.stroke();
      ctx.restore();
      ctx.beginPath();
      ctx.arc(pSweepTop.sx, pSweepTop.sy, 4.2, 0, Math.PI * 2);
      ctx.fillStyle = '#ffffff';
      ctx.fill();

      rafId = requestAnimationFrame(render);
    };

    rafId = requestAnimationFrame(render);
    return () => cancelAnimationFrame(rafId);
  }, []);

  // 2. 3D ROC-Threshold Trajectory (FPR, TPR, Tau)
  const [rocSep, setRocSep] = useState(1.8);
  const [rocTau, setRocTau] = useState(0.5);
  const [rocAuto, setRocAuto] = useState(false);
  const rocAutoRef = useRef(false);
  useEffect(() => {
    rocAutoRef.current = rocAuto;
  }, [rocAuto]);
  const rocCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const rocTargetRef = useRef({ sep: 1.8, tau: 0.5 });
  const rocCurRef = useRef({ sep: 1.8, tau: 0.5 });
  const rocCamRef = useRef(createSpringCamera({ az: 0.62, el: 0.46, minEl: 0.1, maxEl: 1.4 }));

  useEffect(() => {
    rocTargetRef.current = { sep: rocSep, tau: rocTau };
  }, [rocSep, rocTau]);

  const rocStats = useMemo(() => {
    const zTau = Math.log(rocTau / Math.max(1e-4, 1 - rocTau));
    const fpr = 1 - normalCDF(zTau + rocSep * 0.5);
    const tpr = 1 - normalCDF(zTau - rocSep * 0.5);
    const precision = tpr + fpr > 1e-6 ? tpr / (tpr + fpr) : 1;
    const f1 = precision + tpr > 1e-6 ? (2 * precision * tpr) / (precision + tpr) : 0;
    const auc = normalCDF(rocSep / Math.SQRT2);
    return { fpr, tpr, precision, f1, auc };
  }, [rocSep, rocTau]);

  useEffect(() => {
    const canvas = rocCanvasRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext('2d');
    if (!ctx) return;
    let rafId = 0;
    let lastTs = performance.now();

    const render = (now: number) => {
      const dt = (now - lastTs) / 1000;
      lastTs = now;
      stepSpringCamera(rocCamRef.current, dt, rocAutoRef.current ? 0.34 : 0);

      const cur = rocCurRef.current;
      const tgt = rocTargetRef.current;
      cur.sep += (tgt.sep - cur.sep) * 0.16;
      cur.tau += (tgt.tau - cur.tau) * 0.16;

      const rect = canvas.getBoundingClientRect();
      const dpr = Math.min(window.devicePixelRatio || 1, 2);
      const W = Math.max(260, rect.width);
      const H = Math.max(200, rect.height);
      if (canvas.width !== Math.round(W * dpr)) {
        canvas.width = Math.round(W * dpr);
        canvas.height = Math.round(H * dpr);
      }
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
      const gradBg2 = ctx.createRadialGradient(W * 0.5, H * 0.5, 18, W * 0.5, H * 0.5, Math.max(W, H) * 0.68);
      gradBg2.addColorStop(0, '#101829');
      gradBg2.addColorStop(1, '#070B12');
      ctx.fillStyle = gradBg2;
      ctx.fillRect(0, 0, W, H);

      const cx = W * 0.5;
      const cy = H * 0.58;
      const scale = Math.min(W, H) * 0.34;
      const { az, el } = rocCamRef.current;

      // 3D Floor Grid (FPR x Tau)
      ctx.strokeStyle = 'rgba(148, 163, 184, 0.14)';
      ctx.lineWidth = 1;
      for (let g = -0.8; g <= 0.81; g += 0.4) {
        const a = proj3D(g, -0.45, -0.8, az, el, cx, cy, scale);
        const b = proj3D(g, -0.45, 0.8, az, el, cx, cy, scale);
        const c = proj3D(-0.8, -0.45, g, az, el, cx, cy, scale);
        const d = proj3D(0.8, -0.45, g, az, el, cx, cy, scale);
        ctx.beginPath();
        ctx.moveTo(a.sx, a.sy);
        ctx.lineTo(b.sx, b.sy);
        ctx.moveTo(c.sx, c.sy);
        ctx.lineTo(d.sx, d.sy);
        ctx.stroke();
      }

      // Diagonal baseline on floor
      const d0 = proj3D(-0.8, -0.45, -0.8, az, el, cx, cy, scale);
      const d1 = proj3D(0.8, -0.45, 0.8, az, el, cx, cy, scale);
      ctx.save();
      ctx.setLineDash([4, 4]);
      ctx.strokeStyle = 'rgba(148, 163, 184, 0.45)';
      ctx.beginPath();
      ctx.moveTo(d0.sx, d0.sy);
      ctx.lineTo(d1.sx, d1.sy);
      ctx.stroke();
      ctx.restore();

      // 3D ROC curve elevated by threshold tau
      ctx.strokeStyle = '#38bdf8';
      ctx.lineWidth = 2.5;
      ctx.beginPath();
      for (let i = 0; i <= 50; i++) {
        const t = 0.02 + (0.96 * i) / 50;
        const zt = Math.log(t / (1 - t));
        const xFpr = 1 - normalCDF(zt + cur.sep * 0.5);
        const yTpr = 1 - normalCDF(zt - cur.sep * 0.5);
        const p = proj3D((xFpr - 0.5) * 1.6, -0.45 + t * 0.95, (yTpr - 0.5) * 1.6, az, el, cx, cy, scale);
        if (i === 0) ctx.moveTo(p.sx, p.sy);
        else ctx.lineTo(p.sx, p.sy);
      }
      ctx.stroke();

      // Classic 2D Floor Projection Shadow
      ctx.strokeStyle = 'rgba(16, 185, 129, 0.45)';
      ctx.lineWidth = 1.6;
      ctx.beginPath();
      for (let i = 0; i <= 50; i++) {
        const t = 0.02 + (0.96 * i) / 50;
        const zt = Math.log(t / (1 - t));
        const xFpr = 1 - normalCDF(zt + cur.sep * 0.5);
        const yTpr = 1 - normalCDF(zt - cur.sep * 0.5);
        const p = proj3D((xFpr - 0.5) * 1.6, -0.45, (yTpr - 0.5) * 1.6, az, el, cx, cy, scale);
        if (i === 0) ctx.moveTo(p.sx, p.sy);
        else ctx.lineTo(p.sx, p.sy);
      }
      ctx.stroke();

      // Animated 3D Operating Point + Vertical Drop
      const zTau = Math.log(cur.tau / Math.max(1e-4, 1 - cur.tau));
      const opFpr = 1 - normalCDF(zTau + cur.sep * 0.5);
      const opTpr = 1 - normalCDF(zTau - cur.sep * 0.5);
      const op3 = proj3D((opFpr - 0.5) * 1.6, -0.45 + cur.tau * 0.95, (opTpr - 0.5) * 1.6, az, el, cx, cy, scale);
      const opFloor = proj3D((opFpr - 0.5) * 1.6, -0.45, (opTpr - 0.5) * 1.6, az, el, cx, cy, scale);

      ctx.strokeStyle = '#f59e0b';
      ctx.lineWidth = 1.4;
      ctx.beginPath();
      ctx.moveTo(opFloor.sx, opFloor.sy);
      ctx.lineTo(op3.sx, op3.sy);
      ctx.stroke();

      const rocPulse = 0.5 + 0.5 * Math.sin(now * 0.007);
      ctx.beginPath();
      ctx.arc(op3.sx, op3.sy, 9.2 + rocPulse * 3.5, 0, Math.PI * 2);
      ctx.strokeStyle = 'rgba(245, 158, 11, 0.45)';
      ctx.lineWidth = 1.5;
      ctx.stroke();

      ctx.beginPath();
      ctx.arc(op3.sx, op3.sy, 5.8, 0, Math.PI * 2);
      ctx.fillStyle = '#f59e0b';
      ctx.fill();
      ctx.lineWidth = 1.6;
      ctx.strokeStyle = '#ffffff';
      ctx.stroke();

      ctx.fillStyle = '#10b981';
      ctx.font = '600 11px "IBM Plex Mono", monospace';
      ctx.fillText(`3D ROC (FPR, TPR, τ) · AUC = ${normalCDF(cur.sep / Math.SQRT2).toFixed(3)}`, 14, 22);

      rafId = requestAnimationFrame(render);
    };

    rafId = requestAnimationFrame(render);
    return () => cancelAnimationFrame(rafId);
  }, []);

  // 3. 3D Empirical Bias-Variance Sweep Canvas with smooth interpolation
  const [bvKind, setBvKind] = useState<'tree_depth' | 'knn_k' | 'poly_degree'>('tree_depth');
  const [bvNoise, setBvNoise] = useState(0.24);
  const [bvAuto, setBvAuto] = useState(false);
  const bvAutoRef = useRef(false);
  useEffect(() => {
    bvAutoRef.current = bvAuto;
  }, [bvAuto]);
  const bvCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const bvCamRef = useRef(createSpringCamera({ az: 0.52, el: 0.44, minEl: 0.1, maxEl: 1.4 }));

  const bvCurve = useMemo(() => computeBiasVarianceSweep(bvKind, bvNoise, 42), [bvKind, bvNoise]);
  const bvTargetRef = useRef(bvCurve);
  const bvCurRef = useRef(bvCurve.map((p) => ({ ...p })));

  useEffect(() => {
    bvTargetRef.current = bvCurve;
  }, [bvCurve]);

  useEffect(() => {
    const canvas = bvCanvasRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext('2d');
    if (!ctx) return;
    let rafId = 0;
    let lastTs = performance.now();

    const render = (now: number) => {
      const dt = (now - lastTs) / 1000;
      lastTs = now;
      stepSpringCamera(bvCamRef.current, dt, bvAutoRef.current ? 0.34 : 0);

      const tgt = bvTargetRef.current;
      const cur = bvCurRef.current;
      for (let i = 0; i < tgt.length; i++) {
        if (!cur[i]) cur[i] = { ...tgt[i] };
        cur[i].trainScore += (tgt[i].trainScore - cur[i].trainScore) * 0.16;
        cur[i].testScore += (tgt[i].testScore - cur[i].testScore) * 0.16;
        cur[i].paramLabel = tgt[i].paramLabel;
      }

      const rect = canvas.getBoundingClientRect();
      const dpr = Math.min(window.devicePixelRatio || 1, 2);
      const W = Math.max(260, rect.width);
      const H = Math.max(200, rect.height);
      if (canvas.width !== Math.round(W * dpr)) {
        canvas.width = Math.round(W * dpr);
        canvas.height = Math.round(H * dpr);
      }
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
      const gradBg3 = ctx.createRadialGradient(W * 0.5, H * 0.5, 18, W * 0.5, H * 0.5, Math.max(W, H) * 0.68);
      gradBg3.addColorStop(0, '#101829');
      gradBg3.addColorStop(1, '#070B12');
      ctx.fillStyle = gradBg3;
      ctx.fillRect(0, 0, W, H);

      const cx = W * 0.5;
      const cy = H * 0.58;
      const scale = Math.min(W, H) * 0.34;
      const { az, el } = bvCamRef.current;

      // Floor grid
      ctx.strokeStyle = 'rgba(148, 163, 184, 0.14)';
      ctx.lineWidth = 1;
      for (let g = -0.9; g <= 0.91; g += 0.3) {
        const p1 = proj3D(g, -0.4, -0.6, az, el, cx, cy, scale);
        const p2 = proj3D(g, -0.4, 0.6, az, el, cx, cy, scale);
        ctx.beginPath();
        ctx.moveTo(p1.sx, p1.sy);
        ctx.lineTo(p2.sx, p2.sy);
        ctx.stroke();
      }

      // Draw 3D Train Ribbon (z = -0.35) and Test Ribbon (z = +0.35) + Generalization Gap Bridges
      const drawRibbon = (pick: (p: typeof cur[number]) => number, zLane: number, color: string) => {
        ctx.strokeStyle = color;
        ctx.lineWidth = 2.6;
        ctx.beginPath();
        cur.forEach((pt, i) => {
          const x = -0.85 + (1.7 * i) / Math.max(1, cur.length - 1);
          const y = -0.4 + Math.max(0, pick(pt)) * 0.95;
          const p = proj3D(x, y, zLane, az, el, cx, cy, scale);
          if (i === 0) ctx.moveTo(p.sx, p.sy);
          else ctx.lineTo(p.sx, p.sy);
        });
        ctx.stroke();

        cur.forEach((pt, i) => {
          const x = -0.85 + (1.7 * i) / Math.max(1, cur.length - 1);
          const y = -0.4 + Math.max(0, pick(pt)) * 0.95;
          const p = proj3D(x, y, zLane, az, el, cx, cy, scale);
          ctx.beginPath();
          ctx.arc(p.sx, p.sy, 3.6, 0, Math.PI * 2);
          ctx.fillStyle = color;
          ctx.fill();
        });
      };

      // Gap bridges
      cur.forEach((pt, i) => {
        const x = -0.85 + (1.7 * i) / Math.max(1, cur.length - 1);
        const yTr = -0.4 + Math.max(0, pt.trainScore) * 0.95;
        const yTe = -0.4 + Math.max(0, pt.testScore) * 0.95;
        const pTr = proj3D(x, yTr, -0.35, az, el, cx, cy, scale);
        const pTe = proj3D(x, yTe, 0.35, az, el, cx, cy, scale);
        ctx.strokeStyle = 'rgba(245, 158, 11, 0.45)';
        ctx.lineWidth = 1.2;
        ctx.beginPath();
        ctx.moveTo(pTr.sx, pTr.sy);
        ctx.lineTo(pTe.sx, pTe.sy);
        ctx.stroke();

        const pLbl = proj3D(x, -0.45, 0.65, az, el, cx, cy, scale);
        ctx.fillStyle = '#94a3b8';
        ctx.font = '600 9.5px "IBM Plex Mono", monospace';
        ctx.fillText(pt.paramLabel, pLbl.sx - 10, pLbl.sy + 10);
      });

      drawRibbon((p) => p.trainScore, -0.35, '#38bdf8');
      drawRibbon((p) => p.testScore, 0.35, '#10b981');

      // Animated sweet-spot optimal test-score beacon on Test Ribbon
      if (cur.length > 0) {
        let bestIdx = 0;
        for (let i = 1; i < cur.length; i++) {
          if (cur[i].testScore > cur[bestIdx].testScore) bestIdx = i;
        }
        const bx = -0.85 + (1.7 * bestIdx) / Math.max(1, cur.length - 1);
        const by = -0.4 + Math.max(0, cur[bestIdx].testScore) * 0.95;
        const pBest = proj3D(bx, by, 0.35, az, el, cx, cy, scale);
        const bvPulse = 0.5 + 0.5 * Math.sin(now * 0.0065);
        ctx.beginPath();
        ctx.arc(pBest.sx, pBest.sy, 7.5 + bvPulse * 3.5, 0, Math.PI * 2);
        ctx.strokeStyle = 'rgba(16, 185, 129, 0.65)';
        ctx.lineWidth = 1.6;
        ctx.stroke();
      }

      ctx.fillStyle = '#38bdf8';
      ctx.font = '600 10.5px "IBM Plex Mono", monospace';
      ctx.fillText('Blue: Train · Green: Test · Amber: Gen Gap', 12, 20);

      rafId = requestAnimationFrame(render);
    };

    rafId = requestAnimationFrame(render);
    return () => cancelAnimationFrame(rafId);
  }, []);

  const bestSweetSpot = useMemo(() => {
    let best = bvCurve[0];
    for (const pt of bvCurve) {
      if (pt.testScore > best.testScore) best = pt;
    }
    return best;
  }, [bvCurve]);

  // 4. Pipeline Leakage & Preprocessing Auditor State
  const [prepDs, setPrepDs] = useState<'psx' | 'cancer' | 'housing'>('psx');
  const [imputer, setImputer] = useState<'median' | 'mean'>('median');
  const [scaler, setScaler] = useState<'zscore' | 'minmax'>('zscore');
  const [valPct, setValPct] = useState(20);
  const [leakMode, setLeakMode] = useState<'safe' | 'leaked'>('safe');

  const prepStats = useMemo(() => {
    const meta = {
      psx: { name: 'PSX Daily Series', n: 1240, p: 12, missing: 18, raw: 142.5, mean: 128.0, med: 126.2, min: 74.0, max: 192.0, baseAcc: 0.864 },
      cancer: { name: 'Breast Cancer', n: 569, p: 30, missing: 0, raw: 17.99, mean: 14.13, med: 13.38, min: 6.98, max: 28.11, baseAcc: 0.968 },
      housing: { name: 'Housing Districts', n: 20640, p: 8, missing: 207, raw: 3.85, mean: 3.87, med: 3.53, min: 0.50, max: 15.0, baseAcc: 0.842 }
    }[prepDs];

    const fillVal = imputer === 'median' ? meta.med : meta.mean;
    const stdApprox = Math.max(0.1, (meta.max - meta.min) / 4);
    const scaledVal =
      scaler === 'zscore'
        ? ((meta.raw - meta.mean) / stdApprox).toFixed(2)
        : ((meta.raw - meta.min) / Math.max(0.01, meta.max - meta.min)).toFixed(3);

    const testN = Math.round(meta.n * 0.15);
    const valN = Math.round(meta.n * (valPct / 100));
    const trainN = Math.max(10, meta.n - testN - valN);

    const reportedCv = leakMode === 'safe' ? meta.baseAcc : Math.min(0.996, meta.baseAcc + 0.042);
    const holdoutTrue = leakMode === 'safe' ? meta.baseAcc - 0.004 : meta.baseAcc - 0.031;

    return { meta, fillVal, scaledVal, trainN, valN, testN, reportedCv, holdoutTrue };
  }, [prepDs, imputer, scaler, valPct, leakMode]);

  const attachOrbitDrag = (camRef: React.MutableRefObject<SpringCameraState>) => {
    let start: { x: number; y: number } | null = null;
    const endDrag = () => {
      if (!start) return;
      start = null;
      endCameraDrag(camRef.current);
    };
    return {
      onPointerDown: (e: React.PointerEvent<HTMLCanvasElement>) => {
        start = { x: e.clientX, y: e.clientY };
        beginCameraDrag(camRef.current);
        e.currentTarget.setPointerCapture(e.pointerId);
      },
      onPointerMove: (e: React.PointerEvent<HTMLCanvasElement>) => {
        if (!start) return;
        moveCameraDrag(camRef.current, e.clientX - start.x, e.clientY - start.y, 0.01);
        start = { x: e.clientX, y: e.clientY };
      },
      onPointerUp: endDrag,
      onPointerCancel: endDrag
    };
  };

  return (
    <section id="diagnostics" className="py-14 border-b border-slate-200 dark:border-slate-800">
      <div className="max-w-[1440px] mx-auto px-6">
        <div className="mb-8">
          <div className="text-xs font-mono-tabular text-blue-700 dark:text-sky-400 font-semibold mb-1.5">
            05. Diagnostic Instruments · 3D Spectral Ellipsoids · 3D ROC · Bias-Variance · High-D 3D PCA
          </div>
          <h2 className="font-display text-2xl sm:text-3xl font-bold text-slate-900 dark:text-slate-50">
            3D Mathematical &amp; Pipeline Diagnostic Instruments
          </h2>
        </div>

        <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
          {/* Instrument 1: 3D Eigen-Spectrum */}
          <div className="bg-white dark:bg-slate-900 border border-slate-200 dark:border-slate-800 rounded-xl p-5 flex flex-col justify-between shadow-xs dark:shadow-none">
            <div>
              <div className="flex items-center justify-between gap-2 mb-1">
                <span className="text-xs font-mono-tabular text-slate-500 dark:text-slate-400">
                  Instrument 01 · 3D Spectral Geometry
                </span>
                <div className="flex items-center gap-1.5">
                  <button
                    type="button"
                    onClick={() =>
                      copyFormula(
                        'eigen',
                        'A = U \\Sigma V^{\\top}, \\quad A\\mathbf{v}_i = \\lambda_i \\mathbf{v}_i'
                      )
                    }
                    className="inline-flex items-center gap-1 px-2 py-0.5 text-[11px] font-medium rounded border border-slate-200 dark:border-slate-700 text-slate-600 dark:text-slate-300 hover:border-blue-600 cursor-pointer"
                    title="Copy SVD & Eigen equation LaTeX"
                  >
                    {copiedDiag === 'eigen' ? <Check className="w-3 h-3 text-emerald-500" /> : <Copy className="w-3 h-3" />}
                    <span>{copiedDiag === 'eigen' ? 'Copied' : 'LaTeX'}</span>
                  </button>
                  <button
                    type="button"
                    onClick={() => setEigenAuto((v) => !v)}
                    className={`inline-flex items-center gap-1 px-2 py-0.5 text-[11px] font-medium rounded cursor-pointer transition-colors ${
                      eigenAuto
                        ? 'bg-sky-600 text-white'
                        : 'border border-slate-200 dark:border-slate-700 text-slate-600 dark:text-slate-300'
                    }`}
                    title="Toggle Auto-Orbit"
                  >
                    <RotateCw className={`w-3 h-3 ${eigenAuto ? 'animate-spin' : ''}`} style={eigenAuto ? { animationDuration: '6s' } : undefined} />
                    <span>Auto</span>
                  </button>
                  <button
                    type="button"
                    onClick={() => setCameraTarget(eigenCamRef.current, { az: 0.55, el: 0.48 })}
                    className="p-1 rounded border border-slate-200 dark:border-slate-700 text-slate-600 dark:text-slate-300 cursor-pointer"
                    title="Reset Camera View"
                  >
                    <Compass className="w-3 h-3" />
                  </button>
                </div>
              </div>
              <h3 className="font-display text-lg font-bold text-slate-900 dark:text-slate-50 mb-3">
                3D Eigenvalue & SVD Ellipsoid Deformation
              </h3>
              <canvas
                ref={eigenCanvasRef}
                {...attachOrbitDrag(eigenCamRef)}
                className="w-full h-[220px] rounded-lg border border-slate-800 block mb-4 cursor-grab touch-none"
                aria-label="3D matrix ellipsoid transformation"
              />
              <div className="grid grid-cols-2 sm:grid-cols-4 gap-3 mb-4">
                {(['a', 'b', 'c', 'd'] as const).map((key) => (
                  <div key={key} className="text-xs font-mono-tabular">
                    <div className="flex justify-between text-slate-600 dark:text-slate-400 mb-0.5">
                      <span>Entry {key}</span>
                      <span className="font-semibold text-slate-900 dark:text-slate-100">{mat[key].toFixed(1)}</span>
                    </div>
                    <input
                      type="range"
                      min={-2.2}
                      max={2.2}
                      step={0.1}
                      value={mat[key]}
                      onChange={(e) => setMat((m) => ({ ...m, [key]: parseFloat(e.target.value) }))}
                      className="w-full"
                    />
                  </div>
                ))}
              </div>
            </div>

            <div className="pt-3 border-t border-slate-200 dark:border-slate-800 font-mono-tabular text-xs flex flex-wrap justify-between gap-2">
              <span className="font-semibold text-blue-700 dark:text-sky-400">{eigenStats.eigLabel}</span>
              <span className="text-slate-600 dark:text-slate-300">
                σ₁={eigenStats.sig1.toFixed(2)}, σ₂={eigenStats.sig2.toFixed(2)} · det={eigenStats.det.toFixed(2)}
              </span>
            </div>
          </div>

          {/* Instrument 2: 3D ROC & Threshold Calibration */}
          <div className="bg-white dark:bg-slate-900 border border-slate-200 dark:border-slate-800 rounded-xl p-5 flex flex-col justify-between shadow-xs dark:shadow-none">
            <div>
              <div className="flex items-center justify-between gap-2 mb-1">
                <span className="text-xs font-mono-tabular text-slate-500 dark:text-slate-400">
                  Instrument 02 · 3D Classification Operating Trajectory
                </span>
                <div className="flex items-center gap-1.5">
                  <button
                    type="button"
                    onClick={() =>
                      copyFormula(
                        'roc',
                        '\\mathrm{AUC} = \\int_{0}^{1} \\mathrm{TPR}(\\tau)\\, d\\mathrm{FPR}(\\tau) = \\Phi\\!\\left(\\frac{d\'}{\\sqrt{2}}\\right)'
                      )
                    }
                    className="inline-flex items-center gap-1 px-2 py-0.5 text-[11px] font-medium rounded border border-slate-200 dark:border-slate-700 text-slate-600 dark:text-slate-300 hover:border-blue-600 cursor-pointer"
                    title="Copy ROC AUC LaTeX"
                  >
                    {copiedDiag === 'roc' ? <Check className="w-3 h-3 text-emerald-500" /> : <Copy className="w-3 h-3" />}
                    <span>{copiedDiag === 'roc' ? 'Copied' : 'LaTeX'}</span>
                  </button>
                  <button
                    type="button"
                    onClick={() => setRocAuto((v) => !v)}
                    className={`inline-flex items-center gap-1 px-2 py-0.5 text-[11px] font-medium rounded cursor-pointer transition-colors ${
                      rocAuto
                        ? 'bg-sky-600 text-white'
                        : 'border border-slate-200 dark:border-slate-700 text-slate-600 dark:text-slate-300'
                    }`}
                    title="Toggle Auto-Orbit"
                  >
                    <RotateCw className={`w-3 h-3 ${rocAuto ? 'animate-spin' : ''}`} style={rocAuto ? { animationDuration: '6s' } : undefined} />
                    <span>Auto</span>
                  </button>
                  <button
                    type="button"
                    onClick={() => setCameraTarget(rocCamRef.current, { az: 0.62, el: 0.46 })}
                    className="p-1 rounded border border-slate-200 dark:border-slate-700 text-slate-600 dark:text-slate-300 cursor-pointer"
                    title="Reset Camera View"
                  >
                    <Compass className="w-3 h-3" />
                  </button>
                </div>
              </div>
              <h3 className="font-display text-lg font-bold text-slate-900 dark:text-slate-50 mb-3">
                3D ROC–Threshold Curve (FPR, TPR, τ)
              </h3>
              <canvas
                ref={rocCanvasRef}
                {...attachOrbitDrag(rocCamRef)}
                className="w-full h-[220px] rounded-lg border border-slate-800 block mb-4 cursor-grab touch-none"
                aria-label="3D ROC threshold trajectory"
              />

              <div className="grid grid-cols-1 sm:grid-cols-2 gap-4 mb-4">
                <div className="text-xs font-mono-tabular">
                  <div className="flex justify-between text-slate-600 dark:text-slate-400 mb-0.5">
                    <span>Decision Threshold τ</span>
                    <span className="font-semibold text-amber-700 dark:text-amber-400">{rocTau.toFixed(2)}</span>
                  </div>
                  <input
                    type="range"
                    min={0.05}
                    max={0.95}
                    step={0.05}
                    value={rocTau}
                    onChange={(e) => setRocTau(parseFloat(e.target.value))}
                    className="w-full"
                  />
                </div>

                <div className="text-xs font-mono-tabular">
                  <div className="flex justify-between text-slate-600 dark:text-slate-400 mb-0.5">
                    <span>Class Separability d&apos;</span>
                    <span className="font-semibold text-slate-900 dark:text-slate-100">{rocSep.toFixed(1)} σ</span>
                  </div>
                  <input
                    type="range"
                    min={0.4}
                    max={3.4}
                    step={0.2}
                    value={rocSep}
                    onChange={(e) => setRocSep(parseFloat(e.target.value))}
                    className="w-full"
                  />
                </div>
              </div>
            </div>

            <div className="pt-3 border-t border-slate-200 dark:border-slate-800 font-mono-tabular text-xs flex flex-wrap justify-between gap-2">
              <span className="font-semibold text-emerald-700 dark:text-emerald-400">
                TPR = {(rocStats.tpr * 100).toFixed(1)}% · FPR = {(rocStats.fpr * 100).toFixed(1)}%
              </span>
              <span className="text-slate-600 dark:text-slate-300">
                AUC = {rocStats.auc.toFixed(3)} · F1 = {(rocStats.f1 * 100).toFixed(1)}%
              </span>
            </div>
          </div>

          {/* Instrument 3: 3D Empirical Bias-Variance Sweep */}
          <div className="bg-white dark:bg-slate-900 border border-slate-200 dark:border-slate-800 rounded-xl p-5 flex flex-col justify-between shadow-xs dark:shadow-none">
            <div>
              <div className="flex flex-wrap items-center justify-between gap-2 mb-1">
                <span className="text-xs font-mono-tabular text-slate-500 dark:text-slate-400">
                  Instrument 03 · 3D Validation Ribbon
                </span>
                <div className="flex items-center gap-2">
                  <span className="text-xs font-mono-tabular text-emerald-700 dark:text-emerald-400 font-semibold">
                    Optimal: {bestSweetSpot.paramLabel} ({(bestSweetSpot.testScore * 100).toFixed(1)}%)
                  </span>
                  <button
                    type="button"
                    onClick={() =>
                      copyFormula(
                        'bv',
                        '\\mathbb{E}[(y - \\hat{f}(x))^2] = \\mathrm{Bias}[\\hat{f}(x)]^2 + \\mathrm{Var}[\\hat{f}(x)] + \\sigma^2'
                      )
                    }
                    className="inline-flex items-center gap-1 px-2 py-0.5 text-[11px] font-medium rounded border border-slate-200 dark:border-slate-700 text-slate-600 dark:text-slate-300 hover:border-blue-600 cursor-pointer"
                    title="Copy Bias-Variance Decomposition LaTeX"
                  >
                    {copiedDiag === 'bv' ? <Check className="w-3 h-3 text-emerald-500" /> : <Copy className="w-3 h-3" />}
                    <span>{copiedDiag === 'bv' ? 'Copied' : 'LaTeX'}</span>
                  </button>
                  <button
                    type="button"
                    onClick={() => setBvAuto((v) => !v)}
                    className={`inline-flex items-center gap-1 px-2 py-0.5 text-[11px] font-medium rounded cursor-pointer transition-colors ${
                      bvAuto
                        ? 'bg-sky-600 text-white'
                        : 'border border-slate-200 dark:border-slate-700 text-slate-600 dark:text-slate-300'
                    }`}
                    title="Toggle Auto-Orbit"
                  >
                    <RotateCw className={`w-3 h-3 ${bvAuto ? 'animate-spin' : ''}`} style={bvAuto ? { animationDuration: '6s' } : undefined} />
                    <span>Auto</span>
                  </button>
                  <button
                    type="button"
                    onClick={() => setCameraTarget(bvCamRef.current, { az: 0.52, el: 0.44 })}
                    className="p-1 rounded border border-slate-200 dark:border-slate-700 text-slate-600 dark:text-slate-300 cursor-pointer"
                    title="Reset Camera View"
                  >
                    <Compass className="w-3 h-3" />
                  </button>
                </div>
              </div>
              <h3 className="font-display text-lg font-bold text-slate-900 dark:text-slate-50 mb-3">
                3D Bias-Variance & Complexity Sweep
              </h3>

              <canvas
                ref={bvCanvasRef}
                {...attachOrbitDrag(bvCamRef)}
                className="w-full h-[220px] rounded-lg border border-slate-800 block mb-4 cursor-grab touch-none"
                aria-label="3D bias-variance complexity ribbon"
              />

              <div className="grid grid-cols-1 sm:grid-cols-2 gap-3 mb-4">
                <div>
                  <label htmlFor="bv-kind" className="block text-[11px] font-mono-tabular text-slate-500 mb-1">Complexity Axis</label>
                  <select
                    id="bv-kind"
                    value={bvKind}
                    onChange={(e) => setBvKind(e.target.value as 'tree_depth' | 'knn_k' | 'poly_degree')}
                    className="w-full rounded-md border border-slate-200 dark:border-slate-700 bg-slate-50 dark:bg-slate-800 px-2.5 py-1.5 text-xs"
                  >
                    <option value="tree_depth">Decision Tree Depth (1..7)</option>
                    <option value="knn_k">k-NN Neighbors k (1..25)</option>
                    <option value="poly_degree">Polynomial Degree (1..7)</option>
                  </select>
                </div>
                <div className="text-xs font-mono-tabular">
                  <div className="flex justify-between text-slate-600 dark:text-slate-400 mb-0.5">
                    <span>Data Noise σ</span>
                    <span className="font-semibold text-slate-900 dark:text-slate-100">{bvNoise.toFixed(2)}</span>
                  </div>
                  <input
                    type="range"
                    min={0.08}
                    max={0.45}
                    step={0.04}
                    value={bvNoise}
                    onChange={(e) => setBvNoise(parseFloat(e.target.value))}
                    className="w-full"
                  />
                </div>
              </div>
            </div>

            <div className="pt-3 border-t border-slate-200 dark:border-slate-800 font-mono-tabular text-xs text-slate-600 dark:text-slate-300">
              {bvKind === 'knn_k'
                ? 'Small k memorizes local noise (high variance); large k smooths out curvature (high bias).'
                : 'Low complexity underfits; excessive depth/degree widens the Train–Test generalization gap.'}
            </div>
          </div>

          {/* Instrument 4: Pipeline Leakage & Preprocessing Auditor */}
          <div className="bg-white dark:bg-slate-900 border border-slate-200 dark:border-slate-800 rounded-xl p-5 flex flex-col justify-between shadow-xs dark:shadow-none">
            <div>
              <div className="text-xs font-mono-tabular text-slate-500 dark:text-slate-400 mb-1">
                Instrument 04 · Preprocessing Integrity
              </div>
              <h3 className="font-display text-lg font-bold text-slate-900 dark:text-slate-50 mb-3">
                Pipeline Leakage & Scaling Auditor
              </h3>

              <div className="space-y-3.5 mb-4">
                <div className="grid grid-cols-2 gap-3">
                  <div>
                    <label htmlFor="prep-ds" className="block text-[11px] font-mono-tabular text-slate-500 mb-1">Dataset</label>
                    <select
                      id="prep-ds"
                      value={prepDs}
                      onChange={(e) => setPrepDs(e.target.value as 'psx' | 'cancer' | 'housing')}
                      className="w-full rounded-md border border-slate-200 dark:border-slate-700 bg-slate-50 dark:bg-slate-800 px-2.5 py-1.5 text-xs"
                    >
                      <option value="psx">PSX Series (n=1,240)</option>
                      <option value="cancer">Breast Cancer (n=569)</option>
                      <option value="housing">Housing (n=20,640)</option>
                    </select>
                  </div>
                  <div>
                    <label htmlFor="prep-imp" className="block text-[11px] font-mono-tabular text-slate-500 mb-1">Imputation</label>
                    <select
                      id="prep-imp"
                      value={imputer}
                      onChange={(e) => setImputer(e.target.value as 'median' | 'mean')}
                      className="w-full rounded-md border border-slate-200 dark:border-slate-700 bg-slate-50 dark:bg-slate-800 px-2.5 py-1.5 text-xs"
                    >
                      <option value="median">Median Fill</option>
                      <option value="mean">Mean Fill</option>
                    </select>
                  </div>
                </div>

                <div className="grid grid-cols-2 gap-3">
                  <div>
                    <label htmlFor="prep-scale" className="block text-[11px] font-mono-tabular text-slate-500 mb-1">Scaler</label>
                    <select
                      id="prep-scale"
                      value={scaler}
                      onChange={(e) => setScaler(e.target.value as 'zscore' | 'minmax')}
                      className="w-full rounded-md border border-slate-200 dark:border-slate-700 bg-slate-50 dark:bg-slate-800 px-2.5 py-1.5 text-xs"
                    >
                      <option value="zscore">Z-Score StandardScaler</option>
                      <option value="minmax">Min-Max [0, 1]</option>
                    </select>
                  </div>
                  <div className="text-xs font-mono-tabular">
                    <div className="flex justify-between text-slate-500 mb-1">
                      <span>Val Split</span>
                      <span className="font-semibold text-slate-900 dark:text-slate-100">{valPct}%</span>
                    </div>
                    <input
                      type="range"
                      min={10}
                      max={35}
                      step={5}
                      value={valPct}
                      onChange={(e) => setValPct(parseInt(e.target.value, 10))}
                      className="w-full"
                    />
                  </div>
                </div>

                <div>
                  <div className="text-[11px] font-mono-tabular text-slate-500 mb-1">Execution Order</div>
                  <div className="flex gap-2">
                    <button
                      type="button"
                      onClick={() => setLeakMode('safe')}
                      className={`flex-1 py-2 px-3 text-xs font-medium rounded-md border cursor-pointer ${
                        leakMode === 'safe'
                          ? 'bg-emerald-700 text-white border-emerald-700'
                          : 'border-slate-200 dark:border-slate-700 text-slate-700 dark:text-slate-300'
                      }`}
                    >
                      In-Fold Pipeline (Valid)
                    </button>
                    <button
                      type="button"
                      onClick={() => setLeakMode('leaked')}
                      className={`flex-1 py-2 px-3 text-xs font-medium rounded-md border cursor-pointer ${
                        leakMode === 'leaked'
                          ? 'bg-rose-700 text-white border-rose-700'
                          : 'border-slate-200 dark:border-slate-700 text-slate-700 dark:text-slate-300'
                      }`}
                    >
                      Pre-Split Scale (Leaked)
                    </button>
                  </div>
                </div>
              </div>
            </div>

            <div className="space-y-3 pt-3 border-t border-slate-200 dark:border-slate-800">
              {/* Proportional Split Bar + Fit Scope Indicator */}
              <div>
                <div className="flex items-center justify-between text-[11px] font-mono-tabular mb-1.5">
                  <span className="text-slate-500 dark:text-slate-400">Proportional Data Partition</span>
                  <span className={leakMode === 'safe' ? 'text-emerald-700 dark:text-emerald-400 font-semibold' : 'text-rose-600 dark:text-rose-400 font-semibold'}>
                    {leakMode === 'safe' ? `✓ Scaler fit on Train only (${prepStats.trainN})` : `▲ Scaler leaked all splits (${prepStats.meta.n})`}
                  </span>
                </div>
                <div className="h-2.5 w-full rounded-md overflow-hidden flex bg-slate-200 dark:bg-slate-800">
                  <div
                    className="h-full bg-sky-500 transition-all duration-200"
                    style={{ width: `${Math.round((prepStats.trainN / prepStats.meta.n) * 100)}%` }}
                    title={`Train: ${prepStats.trainN}`}
                  />
                  <div
                    className="h-full bg-amber-500 transition-all duration-200"
                    style={{ width: `${Math.round((prepStats.valN / prepStats.meta.n) * 100)}%` }}
                    title={`Validation: ${prepStats.valN}`}
                  />
                  <div
                    className="h-full bg-emerald-500 transition-all duration-200"
                    style={{ width: `${Math.round((prepStats.testN / prepStats.meta.n) * 100)}%` }}
                    title={`Holdout Test: ${prepStats.testN}`}
                  />
                </div>
                <div className="flex items-center justify-between text-[11px] font-mono-tabular text-slate-500 dark:text-slate-400 mt-1">
                  <span>Train {prepStats.trainN} ({Math.round((prepStats.trainN / prepStats.meta.n) * 100)}%)</span>
                  <span>Val {prepStats.valN} ({valPct}%)</span>
                  <span>Test {prepStats.testN} (15%)</span>
                </div>
              </div>

              <div className="font-mono-tabular text-xs space-y-1.5 pt-2 border-t border-slate-100 dark:border-slate-800/80">
                <div className="flex justify-between">
                  <span className="text-slate-500">Scaled Sample ({scaler}):</span>
                  <span className="font-semibold text-slate-900 dark:text-slate-100">
                    {prepStats.scaledVal} (fill={prepStats.fillVal})
                  </span>
                </div>
                <div className="flex justify-between">
                  <span className="text-slate-500">Reported CV vs Holdout Test:</span>
                  <span className={leakMode === 'safe' ? 'text-emerald-700 dark:text-emerald-400 font-semibold' : 'text-rose-600 dark:text-rose-400 font-semibold'}>
                    {(prepStats.reportedCv * 100).toFixed(1)}% CV → {(prepStats.holdoutTrue * 100).toFixed(1)}% Test
                  </span>
                </div>
              </div>
            </div>
          </div>

          <PCA3DInspector />
        </div>
      </div>
    </section>
  );
}
