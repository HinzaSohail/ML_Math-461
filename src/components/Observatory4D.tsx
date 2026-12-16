import { useEffect, useRef, useState } from 'react';
import { ArrowRight, Check, Compass, Copy, Moon, RotateCw, Sun, ZoomIn, ZoomOut } from 'lucide-react';
import { TOPICS_19, type TopicGroup } from '../data/curriculum';
import {
  beginCameraDrag,
  createSpringCamera,
  endCameraDrag,
  moveCameraDrag,
  setCameraTarget,
  stepSpringCamera
} from '../engine/cameraSpring';

type PolytopeKind = 'tesseract' | 'orthoplex' | 'cell24' | 'clifford' | 'hyperplane4d';

interface Observatory4DProps {
  selectedGroup: 'All' | TopicGroup;
  onSelectGroup: (g: 'All' | TopicGroup) => void;
  onSelectTopic: (topicId: number) => void;
  isDark: boolean;
  onToggleTheme: () => void;
  masteredCount: number;
  activeSolverLabel: string;
  activePresetLabel: string;
  quizCorrect: number;
  quizAnswered: number;
  quizTotal: number;
}

interface PolyData {
  verts: [number, number, number, number][];
  edges: [number, number][];
}

function buildPolytope(type: PolytopeKind): PolyData {
  const verts: [number, number, number, number][] = [];
  const edges: [number, number][] = [];

  if (type === 'tesseract') {
    for (let m = 0; m < 16; m++) {
      verts.push([
        m & 1 ? 0.78 : -0.78,
        m & 2 ? 0.78 : -0.78,
        m & 4 ? 0.78 : -0.78,
        m & 8 ? 0.78 : -0.78
      ]);
    }
    for (let i = 0; i < 16; i++) {
      for (let b = 0; b < 4; b++) {
        const j = i ^ (1 << b);
        if (i < j) edges.push([i, j]);
      }
    }
  } else if (type === 'orthoplex') {
    for (let d = 0; d < 4; d++) {
      for (const s of [-1.15, 1.15]) {
        const v: [number, number, number, number] = [0, 0, 0, 0];
        v[d] = s;
        verts.push(v);
      }
    }
    for (let i = 0; i < verts.length; i++) {
      for (let j = i + 1; j < verts.length; j++) {
        const dot = verts[i].reduce((acc, val, k) => acc + val * verts[j][k], 0);
        if (Math.abs(dot) < 0.01) edges.push([i, j]);
      }
    }
  } else if (type === 'cell24') {
    for (let i = 0; i < 4; i++) {
      for (let j = i + 1; j < 4; j++) {
        for (const s1 of [-0.88, 0.88]) {
          for (const s2 of [-0.88, 0.88]) {
            const v: [number, number, number, number] = [0, 0, 0, 0];
            v[i] = s1;
            v[j] = s2;
            verts.push(v);
          }
        }
      }
    }
    for (let i = 0; i < verts.length; i++) {
      for (let j = i + 1; j < verts.length; j++) {
        let d2 = 0;
        for (let k = 0; k < 4; k++) d2 += (verts[i][k] - verts[j][k]) ** 2;
        if (Math.abs(d2 - 1.5488) < 0.12) edges.push([i, j]);
      }
    }
  } else if (type === 'clifford') {
    const nu = 10, nv = 10, r = 0.92;
    for (let i = 0; i < nu; i++) {
      const u = (i / nu) * Math.PI * 2;
      for (let j = 0; j < nv; j++) {
        const v = (j / nv) * Math.PI * 2;
        verts.push([r * Math.cos(u), r * Math.sin(u), r * Math.cos(v), r * Math.sin(v)]);
      }
    }
    for (let i = 0; i < nu; i++) {
      for (let j = 0; j < nv; j++) {
        const idx = i * nv + j;
        edges.push([idx, ((i + 1) % nu) * nv + j], [idx, i * nv + ((j + 1) % nv)]);
      }
    }
  } else {
    const grid = [-0.75, -0.375, 0, 0.375, 0.75];
    for (const x of grid) {
      for (const y of grid) {
        for (const z of grid) {
          const w4 = -0.48 * x + 0.42 * y - 0.32 * z;
          verts.push([x, y, z, w4]);
        }
      }
    }
    for (let i = 0; i < verts.length; i++) {
      for (let j = i + 1; j < verts.length; j++) {
        let d2 = 0;
        for (let k = 0; k < 4; k++) d2 += (verts[i][k] - verts[j][k]) ** 2;
        if (d2 < 0.42) edges.push([i, j]);
      }
    }
  }
  return { verts, edges };
}

function rotate4D(
  v: [number, number, number, number],
  xw: number,
  yw: number,
  zw: number,
  xy: number,
  xz: number,
  yz: number
): [number, number, number, number] {
  let [x, y, z, w] = v;
  let c = Math.cos(xw), s = Math.sin(xw);
  [x, w] = [x * c - w * s, x * s + w * c];
  c = Math.cos(yw); s = Math.sin(yw);
  [y, w] = [y * c - w * s, y * s + w * c];
  c = Math.cos(zw); s = Math.sin(zw);
  [z, w] = [z * c - w * s, z * s + w * c];
  c = Math.cos(xy); s = Math.sin(xy);
  [x, y] = [x * c - y * s, x * s + y * c];
  c = Math.cos(xz); s = Math.sin(xz);
  [x, z] = [x * c - z * s, x * s + z * c];
  c = Math.cos(yz); s = Math.sin(yz);
  [y, z] = [y * c - z * s, y * s + z * c];
  return [x, y, z, w];
}

export function Observatory4D({
  selectedGroup,
  onSelectGroup,
  onSelectTopic,
  isDark,
  onToggleTheme,
  masteredCount,
  activeSolverLabel,
  activePresetLabel,
  quizCorrect,
  quizAnswered,
  quizTotal
}: Observatory4DProps) {
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const [polyType, setPolyType] = useState<PolytopeKind>('tesseract');
  const [perspective, setPerspective] = useState(true);
  const [spinning, setSpinning] = useState(true);
  const [autoOrbit3D, setAutoOrbit3D] = useState(true);
  const [sliceHalo, setSliceHalo] = useState(true);
  const [angles, setAngles] = useState({ xw: 0.62, yw: 0.38, zw: 0.24, xy: 0.15, xz: 0.10, yz: 0.08 });
  const [focalDW, setFocalDW] = useState(2.7);
  const [sliceW, setSliceW] = useState(0.0);
  const [hoveredTopic, setHoveredTopic] = useState<number | null>(null);
  const [copied4DLatex, setCopied4DLatex] = useState(false);
  const [telemetry, setTelemetry] = useState({ verts: 16, edges: 32, sliceHits: 0, w4Min: -1.0, w4Max: 1.0 });

  const camRef = useRef(
    createSpringCamera({
      az: 0.48,
      el: 0.34,
      zoom: 1.0,
      minEl: -1.32,
      maxEl: 1.32,
      minZoom: 0.65,
      maxZoom: 1.85
    })
  );

  const stateRef = useRef({
    polyType,
    perspective,
    spinning,
    autoOrbit3D,
    sliceHalo,
    angles,
    focalDW,
    sliceW,
    selectedGroup,
    orbitPhase: 0,
    orbitalNodes: [] as Array<{ x: number; y: number; id: number; title: string; group: TopicGroup }>,
    hoveredId: null as number | null
  });

  useEffect(() => {
    stateRef.current.polyType = polyType;
    stateRef.current.perspective = perspective;
    stateRef.current.spinning = spinning;
    stateRef.current.autoOrbit3D = autoOrbit3D;
    stateRef.current.sliceHalo = sliceHalo;
    stateRef.current.angles = angles;
    stateRef.current.focalDW = focalDW;
    stateRef.current.sliceW = sliceW;
    stateRef.current.selectedGroup = selectedGroup;
  }, [polyType, perspective, spinning, autoOrbit3D, sliceHalo, angles, focalDW, sliceW, selectedGroup]);

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext('2d');
    if (!ctx) return;

    let rafId = 0;
    let cachedType: PolytopeKind = stateRef.current.polyType;
    let polyData = buildPolytope(cachedType);
    let drag: { x: number; y: number } | null = null;
    let movedDist = 0;
    let lastTs = performance.now();

    const hitTest = (cx: number, cy: number) => {
      const r = canvas.getBoundingClientRect();
      const x = cx - r.left;
      const y = cy - r.top;
      for (const nd of stateRef.current.orbitalNodes) {
        if (Math.hypot(x - nd.x, y - nd.y) <= 18) return nd;
      }
      return null;
    };

    const onDown = (e: PointerEvent) => {
      drag = { x: e.clientX, y: e.clientY };
      movedDist = 0;
      beginCameraDrag(camRef.current);
      canvas.setPointerCapture(e.pointerId);
    };

    const onMove = (e: PointerEvent) => {
      const hit = hitTest(e.clientX, e.clientY);
      stateRef.current.hoveredId = hit ? hit.id : null;
      setHoveredTopic(hit ? hit.id : null);
      canvas.style.cursor = hit ? 'pointer' : drag ? 'grabbing' : 'grab';

      if (!drag) return;
      const dx = e.clientX - drag.x;
      const dy = e.clientY - drag.y;
      movedDist += Math.hypot(dx, dy);
      moveCameraDrag(camRef.current, dx, dy, 0.009);
      drag = { x: e.clientX, y: e.clientY };
    };

    const onUp = (e: PointerEvent) => {
      if (movedDist < 6) {
        const hit = hitTest(e.clientX, e.clientY);
        if (hit) onSelectTopic(hit.id);
      }
      endCameraDrag(camRef.current);
      drag = null;
    };

    const onCancel = () => {
      endCameraDrag(camRef.current);
      drag = null;
    };

    canvas.addEventListener('pointerdown', onDown);
    canvas.addEventListener('pointermove', onMove);
    canvas.addEventListener('pointerup', onUp);
    canvas.addEventListener('pointercancel', onCancel);

    let frameCounter = 0;
    const render = (now: number) => {
      const dt = (now - lastTs) / 1000;
      lastTs = now;

      const st = stateRef.current;
      if (st.polyType !== cachedType) {
        cachedType = st.polyType;
        polyData = buildPolytope(cachedType);
      }

      stepSpringCamera(camRef.current, dt, st.autoOrbit3D ? 0.24 : 0);

      if (st.spinning) {
        st.angles = {
          ...st.angles,
          xw: ((st.angles.xw + 0.0065 + Math.PI) % (2 * Math.PI)) - Math.PI
        };
        st.orbitPhase += 0.0022;
      }

      const rect = canvas.getBoundingClientRect();
      const dpr = Math.min(window.devicePixelRatio || 1, 2);
      const W = Math.max(320, rect.width);
      const H = Math.max(300, rect.height);
      if (canvas.width !== Math.round(W * dpr) || canvas.height !== Math.round(H * dpr)) {
        canvas.width = Math.round(W * dpr);
        canvas.height = Math.round(H * dpr);
      }

      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
      const gradBg = ctx.createRadialGradient(W * 0.5, H * 0.5, 24, W * 0.5, H * 0.5, Math.max(W, H) * 0.65);
      gradBg.addColorStop(0, '#101829');
      gradBg.addColorStop(1, '#070B12');
      ctx.fillStyle = gradBg;
      ctx.fillRect(0, 0, W, H);

      // Subtle architectural coordinate grid
      ctx.strokeStyle = 'rgba(148, 163, 184, 0.06)';
      ctx.lineWidth = 1;
      for (let gx = 40; gx < W; gx += 48) {
        ctx.beginPath();
        ctx.moveTo(gx, 0);
        ctx.lineTo(gx, H);
        ctx.stroke();
      }
      for (let gy = 40; gy < H; gy += 48) {
        ctx.beginPath();
        ctx.moveTo(0, gy);
        ctx.lineTo(W, gy);
        ctx.stroke();
      }

      const cx = W * 0.5;
      const cy = H * 0.5;
      const rxRing = Math.min(W * 0.43, 305);
      const ryRing = Math.min(H * 0.41, 178);

      ctx.beginPath();
      ctx.ellipse(cx, cy, rxRing, ryRing, 0, 0, Math.PI * 2);
      ctx.strokeStyle = 'rgba(56, 189, 248, 0.22)';
      ctx.lineWidth = 1.2;
      ctx.setLineDash([4, 5]);
      ctx.stroke();
      ctx.setLineDash([]);

      const cam = camRef.current;
      const scale = Math.min(W, H) * 0.23 * cam.zoom;
      let sliceHits = 0;
      let w4Min = Infinity;
      let w4Max = -Infinity;

      const proj = polyData.verts.map((v, idx) => {
        const [x4, y4, z4, w4] = rotate4D(
          v,
          st.angles.xw,
          st.angles.yw,
          st.angles.zw,
          st.angles.xy,
          st.angles.xz,
          st.angles.yz
        );
        if (w4 < w4Min) w4Min = w4;
        if (w4 > w4Max) w4Max = w4;
        const persp4 = st.perspective ? st.focalDW / Math.max(0.85, st.focalDW + 0.35 - w4) : 1.0;
        const x3 = x4 * persp4;
        const y3 = y4 * persp4;
        const z3 = z4 * persp4;

        const rx = x3 * Math.cos(cam.az) - z3 * Math.sin(cam.az);
        const rz = x3 * Math.sin(cam.az) + z3 * Math.cos(cam.az);
        const ry = y3 * Math.cos(cam.el) - rz * Math.sin(cam.el);
        const rz2 = y3 * Math.sin(cam.el) + rz * Math.cos(cam.el);

        const persp3 = st.perspective ? 3.2 / Math.max(1.1, 3.6 - rz2) : 1.0;
        const inSlice = Math.abs(w4 - st.sliceW) < 0.34;
        if (inSlice) sliceHits++;
        return { sx: cx + rx * persp3 * scale, sy: cy - ry * persp3 * scale, inSlice, w4, idx };
      });

      const pulsePhase = (now * 0.0014) % 1;
      for (const [i, j] of polyData.edges) {
        const a = proj[i];
        const b = proj[j];
        const hitSlice = a.inSlice && b.inSlice;
        ctx.beginPath();
        ctx.strokeStyle = hitSlice
          ? 'rgba(245, 158, 11, 0.92)'
          : st.polyType === 'clifford'
            ? 'rgba(16, 185, 129, 0.38)'
            : st.polyType === 'hyperplane4d'
              ? 'rgba(96, 165, 250, 0.38)'
              : 'rgba(56, 189, 248, 0.36)';
        ctx.lineWidth = hitSlice ? 2.2 : 1.15;
        ctx.moveTo(a.sx, a.sy);
        ctx.lineTo(b.sx, b.sy);
        ctx.stroke();

        if (hitSlice) {
          const px = a.sx + (b.sx - a.sx) * pulsePhase;
          const py = a.sy + (b.sy - a.sy) * pulsePhase;
          ctx.beginPath();
          ctx.arc(px, py, 2.3, 0, Math.PI * 2);
          ctx.fillStyle = '#fde68a';
          ctx.fill();
        }
      }

      for (const p of proj) {
        const wRadius = Math.max(1.8, Math.min(5.2, 2.7 + p.w4 * 1.15));
        ctx.beginPath();
        ctx.arc(p.sx, p.sy, p.inSlice ? Math.max(4.4, wRadius) : wRadius, 0, Math.PI * 2);
        if (st.polyType === 'hyperplane4d') {
          ctx.fillStyle = p.inSlice ? '#f59e0b' : p.idx % 2 === 0 ? '#38bdf8' : '#f43f5e';
        } else {
          ctx.fillStyle = p.inSlice ? '#f59e0b' : st.polyType === 'clifford' ? '#10b981' : '#60a5fa';
        }
        ctx.fill();

        if (st.sliceHalo && p.inSlice) {
          ctx.beginPath();
          ctx.arc(p.sx, p.sy, 9.2, 0, Math.PI * 2);
          ctx.strokeStyle = 'rgba(245, 158, 11, 0.42)';
          ctx.lineWidth = 1.25;
          ctx.stroke();
        }
      }

      const grpColors: Record<TopicGroup, string> = {
        Foundations: '#38bdf8',
        Supervised: '#10b981',
        Unsupervised: '#a78bfa',
        Vision: '#fb7185'
      };

      const nodes = TOPICS_19.map((topic, idx) => {
        const theta = st.orbitPhase + (idx / TOPICS_19.length) * Math.PI * 2 - Math.PI / 2;
        return {
          x: cx + Math.cos(theta) * rxRing,
          y: cy + Math.sin(theta) * ryRing,
          id: topic.id,
          title: topic.title,
          group: topic.group
        };
      });
      st.orbitalNodes = nodes;

      for (const nd of nodes) {
        const dimmed = st.selectedGroup !== 'All' && nd.group !== st.selectedGroup;
        const isHov = st.hoveredId === nd.id;
        const col = grpColors[nd.group];

        if (isHov) {
          ctx.save();
          ctx.setLineDash([4, 4]);
          ctx.strokeStyle = 'rgba(245, 158, 11, 0.72)';
          ctx.lineWidth = 1.4;
          ctx.beginPath();
          ctx.moveTo(cx, cy);
          ctx.lineTo(nd.x, nd.y);
          ctx.stroke();
          ctx.restore();
        }

        ctx.globalAlpha = dimmed ? 0.25 : 1.0;
        ctx.beginPath();
        ctx.arc(nd.x, nd.y, isHov ? 16 : 13, 0, Math.PI * 2);
        ctx.fillStyle = isHov ? '#f59e0b' : '#0f172a';
        ctx.fill();
        ctx.lineWidth = isHov ? 2.4 : 1.5;
        ctx.strokeStyle = isHov ? '#ffffff' : col;
        ctx.stroke();

        ctx.fillStyle = isHov ? '#090d16' : col;
        ctx.font = '600 10.5px "IBM Plex Mono", monospace';
        ctx.textAlign = 'center';
        ctx.textBaseline = 'middle';
        ctx.fillText(String(nd.id).padStart(2, '0'), nd.x, nd.y);
        ctx.globalAlpha = 1.0;
      }

      // Corner 3D Axis Orientation Triad
      const axOriginX = 34;
      const axOriginY = H - 30;
      const axisVecs: Array<[number, number, number, string, string]> = [
        [1, 0, 0, 'X', '#38bdf8'],
        [0, 1, 0, 'Y', '#10b981'],
        [0, 0, 1, 'Z', '#f59e0b']
      ];
      for (const [vx, vy, vz, label, col] of axisVecs) {
        const rx = vx * Math.cos(cam.az) - vz * Math.sin(cam.az);
        const rz = vx * Math.sin(cam.az) + vz * Math.cos(cam.az);
        const ry = vy * Math.cos(cam.el) - rz * Math.sin(cam.el);
        const ex = axOriginX + rx * 18;
        const ey = axOriginY - ry * 18;
        ctx.strokeStyle = col;
        ctx.lineWidth = 1.5;
        ctx.beginPath();
        ctx.moveTo(axOriginX, axOriginY);
        ctx.lineTo(ex, ey);
        ctx.stroke();
        ctx.fillStyle = col;
        ctx.font = '600 9.5px "IBM Plex Mono", monospace';
        ctx.fillText(label, ex + (rx >= 0 ? 4 : -9), ey + (ry >= 0 ? -3 : 8));
      }

      frameCounter++;
      if (frameCounter % 8 === 0) {
        setTelemetry({
          verts: polyData.verts.length,
          edges: polyData.edges.length,
          sliceHits,
          w4Min: Number.isFinite(w4Min) ? w4Min : -1,
          w4Max: Number.isFinite(w4Max) ? w4Max : 1
        });
        if (st.spinning) {
          setAngles({ ...st.angles });
        }
      }

      rafId = requestAnimationFrame(render);
    };

    rafId = requestAnimationFrame(render);
    return () => {
      cancelAnimationFrame(rafId);
      canvas.removeEventListener('pointerdown', onDown);
      canvas.removeEventListener('pointermove', onMove);
      canvas.removeEventListener('pointerup', onUp);
      canvas.removeEventListener('pointercancel', onCancel);
    };
  }, [onSelectTopic]);

  const hoveredInfo = hoveredTopic ? TOPICS_19.find((t) => t.id === hoveredTopic) : null;
  const curriculumPct = Math.round((masteredCount / TOPICS_19.length) * 100);
  const quizPct = quizTotal > 0 ? Math.round((quizCorrect / quizTotal) * 100) : 0;

  const trackTabs: Array<{ key: 'All' | TopicGroup; label: string; count: number }> = [
    { key: 'All', label: 'All', count: 19 },
    { key: 'Foundations', label: 'Foundations', count: 7 },
    { key: 'Supervised', label: 'Supervised', count: 8 },
    { key: 'Unsupervised', label: 'Unsupervised', count: 3 },
    { key: 'Vision', label: 'Vision', count: 1 }
  ];

  const polyLabelMap: Record<PolytopeKind, string> = {
    tesseract: '4D Hypercube · 16 Vertices · 32 Edges',
    orthoplex: '16-Cell Orthoplex · 8 Vertices · 24 Edges',
    cell24: '24-Cell Polytope · 24 Vertices · 96 Edges',
    clifford: 'Clifford Torus in S³ · 100 Vertices',
    hyperplane4d: '4D Decision Hyperplane · wᵀx = 0'
  };

  return (
    <section id="observatory" className="relative overflow-hidden bg-atelier-grid pt-8 pb-12 border-b border-slate-200 dark:border-slate-800">
      <div
        aria-hidden="true"
        className="pointer-events-none absolute -top-28 right-1/4 w-[680px] h-[420px] rounded-full bg-sky-500/10 dark:bg-sky-400/12 blur-3xl"
      />
      <div className="relative max-w-[1440px] mx-auto px-6">
        <div className="grid grid-cols-1 lg:grid-cols-12 gap-6 items-stretch">
          {/* Left Editorial Introduction */}
          <div className="lg:col-span-5 flex flex-col justify-between bg-white/95 dark:bg-slate-900/95 backdrop-blur-sm border border-slate-200 dark:border-slate-800 rounded-xl p-7 shadow-sm dark:shadow-none">
            <div>
              <div className="flex items-center justify-between gap-4 text-xs text-slate-500 dark:text-slate-400 font-mono-tabular mb-5">
                <span>01. Spatial Observatory · Applied ML</span>
                <button
                  type="button"
                  onClick={onToggleTheme}
                  className="inline-flex items-center gap-1.5 px-2.5 py-1 rounded-md border border-slate-200 dark:border-slate-700 text-slate-700 dark:text-slate-200 hover:border-blue-600 dark:hover:border-sky-400 transition-colors cursor-pointer whitespace-nowrap shrink-0"
                >
                  {isDark ? <Sun className="w-3.5 h-3.5 text-amber-400" /> : <Moon className="w-3.5 h-3.5 text-blue-700" />}
                  <span>{isDark ? 'Light Paper' : 'Obsidian Lab'}</span>
                </button>
              </div>

              <h1 className="font-display text-3xl sm:text-4xl lg:text-[42px] font-bold tracking-tight text-slate-900 dark:text-slate-50 leading-[1.08] mb-4">
                Geometry-First{' '}
                <span className="bg-gradient-to-r from-blue-700 via-sky-600 to-emerald-600 bg-clip-text text-transparent dark:from-sky-300 dark:via-cyan-300 dark:to-emerald-300">
                  Machine Learning
                </span>{' '}
                Observatory
              </h1>

              <p className="text-slate-600 dark:text-slate-300 text-[15px] leading-relaxed mb-4">
                Explore 19 core statistical learning modules through real-time client-side solvers,
                interpolated 3D decision manifolds, custom non-convex loss equations, and 4D polytope projections.
              </p>

              <div className="flex flex-wrap items-center gap-2 text-xs font-mono-tabular text-slate-500 dark:text-slate-400 pb-5 mb-5 border-b border-slate-100 dark:border-slate-800/80">
                <span>19 Modules</span>
                <span aria-hidden="true">·</span>
                <span>12 Live 3D Solvers</span>
                <span aria-hidden="true">·</span>
                <span>Web Audio Synth</span>
                <span aria-hidden="true">·</span>
                <span>32 Exam Items</span>
              </div>

              <div className="space-y-4 mb-6">
                <div>
                  <div className="flex items-center justify-between text-xs mb-1.5">
                    <span className="font-medium text-slate-600 dark:text-slate-400">
                      Highlight Orbital Syllabus Track
                    </span>
                    <span className="font-mono-tabular text-slate-500 dark:text-slate-400">
                      {selectedGroup === 'All' ? '19 Active Nodes' : `${trackTabs.find((t) => t.key === selectedGroup)?.count} Highlighted`}
                    </span>
                  </div>
                  <div
                    role="group"
                    aria-label="Highlight Orbital Syllabus Track"
                    className="grid grid-cols-3 sm:grid-cols-5 gap-1 p-1 bg-slate-100 dark:bg-slate-800/80 rounded-lg border border-slate-200/80 dark:border-slate-700/70"
                  >
                    {trackTabs.map((tab) => (
                      <button
                        key={tab.key}
                        type="button"
                        onClick={() => onSelectGroup(tab.key)}
                        className={`px-2 py-1.5 text-[11px] font-medium rounded-md transition-colors whitespace-nowrap truncate cursor-pointer ${
                          selectedGroup === tab.key
                            ? 'bg-white text-blue-700 shadow-xs dark:bg-slate-900 dark:text-sky-400 font-semibold'
                            : 'text-slate-600 hover:text-slate-900 dark:text-slate-400 dark:hover:text-slate-100'
                        }`}
                      >
                        {tab.label}
                      </button>
                    ))}
                  </div>
                </div>

                <div className="flex flex-wrap gap-3 pt-1">
                  <a
                    href="#sandbox"
                    className="inline-flex items-center gap-2 px-5 py-2.5 rounded-lg bg-blue-700 text-white text-sm font-semibold hover:bg-blue-800 hover:-translate-y-0.5 dark:bg-sky-500 dark:text-slate-950 dark:hover:bg-sky-400 transition-all duration-150 whitespace-nowrap shrink-0"
                  >
                    <span>Open 3D Sandbox</span>
                    <ArrowRight className="w-4 h-4" />
                  </a>
                  <a
                    href="#curriculum"
                    className="inline-flex items-center gap-2 px-5 py-2.5 rounded-lg border border-slate-300 dark:border-slate-700 text-slate-800 dark:text-slate-200 text-sm font-semibold hover:border-blue-600 hover:bg-slate-50 dark:hover:bg-slate-800/60 dark:hover:border-sky-400 transition-colors whitespace-nowrap shrink-0"
                  >
                    <span>Browse 19 Modules</span>
                  </a>
                </div>
              </div>
            </div>

            <div className="rounded-lg bg-slate-50 dark:bg-slate-800/50 border border-slate-200 dark:border-slate-700/80 p-4 text-xs text-slate-600 dark:text-slate-400 space-y-2">
              <div className="flex items-center justify-between gap-2">
                <span className="font-mono-tabular font-semibold text-slate-800 dark:text-slate-200">
                  4D Perspective Projection Law
                </span>
                <button
                  type="button"
                  onClick={() => {
                    const latex =
                      '\\mathbf{p}_3 = \\frac{d_w}{d_w - w_4}\\begin{bmatrix} x_4 \\\\ y_4 \\\\ z_4 \\end{bmatrix}, \\qquad |w_4 - c| < 0.34';
                    navigator.clipboard?.writeText(latex).catch(() => {});
                    setCopied4DLatex(true);
                    setTimeout(() => setCopied4DLatex(false), 1800);
                  }}
                  className="inline-flex items-center gap-1 px-2.5 py-1 rounded bg-white dark:bg-slate-900 border border-slate-200 dark:border-slate-700 text-[11px] font-medium text-slate-700 dark:text-slate-200 hover:border-blue-600 dark:hover:border-sky-400 transition-colors cursor-pointer whitespace-nowrap shrink-0"
                >
                  {copied4DLatex ? (
                    <>
                      <Check className="w-3 h-3 text-emerald-600 dark:text-emerald-400" />
                      <span>Copied LaTeX</span>
                    </>
                  ) : (
                    <>
                      <Copy className="w-3 h-3" />
                      <span>Copy LaTeX</span>
                    </>
                  )}
                </button>
              </div>
              <div className="font-math text-[15px] text-slate-900 dark:text-sky-200">
                p₃ = (d_w / (d_w − w₄)) · [x₄, y₄, z₄]ᵀ   |   Slice: |w₄ − c| &lt; 0.34
              </div>
            </div>
          </div>

          {/* Right 4D Interactive Canvas */}
          <div className="lg:col-span-7 bg-white dark:bg-slate-900 border border-slate-200 dark:border-slate-800 rounded-xl p-5 flex flex-col justify-between shadow-xs dark:shadow-none">
            <div className="space-y-2 mb-3">
              <div className="flex flex-wrap items-center justify-between gap-2">
                <div className="flex flex-wrap gap-1 p-1 bg-slate-100 dark:bg-slate-800 rounded-lg">
                  {([
                    ['tesseract', 'Tesseract'],
                    ['orthoplex', '16-Cell'],
                    ['cell24', '24-Cell'],
                    ['clifford', 'Clifford Torus'],
                    ['hyperplane4d', '4D Hyperplane']
                  ] as const).map(([key, label]) => (
                    <button
                      key={key}
                      type="button"
                      onClick={() => setPolyType(key)}
                      className={`px-2.5 py-1 text-xs font-medium rounded-md transition-colors whitespace-nowrap shrink-0 cursor-pointer ${
                        polyType === key
                          ? 'bg-white text-blue-700 shadow-xs dark:bg-slate-900 dark:text-sky-400 font-semibold'
                          : 'text-slate-600 hover:text-slate-900 dark:text-slate-300 dark:hover:text-slate-100'
                      }`}
                    >
                      {label}
                    </button>
                  ))}
                </div>

                <div className="flex items-center gap-1.5">
                  <button
                    type="button"
                    onClick={() => setAutoOrbit3D((v) => !v)}
                    className={`inline-flex items-center gap-1.5 px-2.5 py-1.5 text-xs font-medium rounded-md transition-colors whitespace-nowrap shrink-0 cursor-pointer ${
                      autoOrbit3D
                        ? 'bg-sky-600 text-white hover:bg-sky-700'
                        : 'border border-slate-200 dark:border-slate-700 text-slate-700 dark:text-slate-200 hover:border-blue-600'
                    }`}
                    title="Toggle smooth 3D camera auto-rotation"
                  >
                    <RotateCw className={`w-3.5 h-3.5 ${autoOrbit3D ? 'animate-spin' : ''}`} style={autoOrbit3D ? { animationDuration: '6s' } : undefined} />
                    <span>{autoOrbit3D ? 'Auto-Orbit' : 'Manual Orbit'}</span>
                  </button>
                  <button
                    type="button"
                    onClick={() => setCameraTarget(camRef.current, { zoom: camRef.current.targetZoom * 1.15 })}
                    className="p-1.5 rounded-md border border-slate-200 dark:border-slate-700 text-slate-700 dark:text-slate-200 hover:border-blue-600 cursor-pointer"
                    title="Zoom In"
                  >
                    <ZoomIn className="w-3.5 h-3.5" />
                  </button>
                  <button
                    type="button"
                    onClick={() => setCameraTarget(camRef.current, { zoom: camRef.current.targetZoom * 0.87 })}
                    className="p-1.5 rounded-md border border-slate-200 dark:border-slate-700 text-slate-700 dark:text-slate-200 hover:border-blue-600 cursor-pointer"
                    title="Zoom Out"
                  >
                    <ZoomOut className="w-3.5 h-3.5" />
                  </button>
                  <button
                    type="button"
                    onClick={() => setCameraTarget(camRef.current, { az: 0.48, el: 0.34, zoom: 1.0 })}
                    className="p-1.5 rounded-md border border-slate-200 dark:border-slate-700 text-slate-700 dark:text-slate-200 hover:border-blue-600 cursor-pointer"
                    title="Reset 3D Camera (Spring-Damped)"
                  >
                    <Compass className="w-3.5 h-3.5" />
                  </button>
                </div>
              </div>

              <div className="flex flex-wrap items-center justify-between gap-2 text-xs">
                <div className="flex flex-wrap items-center gap-1.5">
                  <button
                    type="button"
                    onClick={() => {
                      setAngles({ xw: 0.78, yw: 0.78, zw: 0.0, xy: 0.78, xz: 0.0, yz: 0.0 });
                      setSliceW(0.0);
                    }}
                    className="px-2.5 py-1 text-[11px] font-medium rounded border border-slate-200 dark:border-slate-700 text-slate-700 dark:text-slate-200 hover:border-blue-600 whitespace-nowrap shrink-0 cursor-pointer"
                  >
                    Isoclinic 4D
                  </button>
                  <button
                    type="button"
                    onClick={() => setSliceHalo((v) => !v)}
                    className={`px-2.5 py-1 text-[11px] font-medium rounded transition-colors whitespace-nowrap shrink-0 cursor-pointer ${
                      sliceHalo
                        ? 'bg-amber-600 text-white hover:bg-amber-700'
                        : 'border border-slate-200 dark:border-slate-700 text-slate-700 dark:text-slate-200 hover:border-blue-600'
                    }`}
                  >
                    {sliceHalo ? 'Slice Halo: On' : 'Slice Halo: Off'}
                  </button>
                  <button
                    type="button"
                    onClick={() => setPerspective((v) => !v)}
                    className="px-2.5 py-1 text-[11px] font-medium rounded border border-slate-200 dark:border-slate-700 text-slate-700 dark:text-slate-200 hover:border-blue-600 whitespace-nowrap shrink-0 cursor-pointer"
                  >
                    {perspective ? '4D Perspective' : 'Orthographic'}
                  </button>
                  <button
                    type="button"
                    onClick={() => setSpinning((v) => !v)}
                    className={`px-2.5 py-1 text-[11px] font-medium rounded transition-colors whitespace-nowrap shrink-0 cursor-pointer ${
                      spinning
                        ? 'bg-emerald-700 text-white hover:bg-emerald-800'
                        : 'border border-slate-200 dark:border-slate-700 text-slate-700 dark:text-slate-200 hover:border-blue-600'
                    }`}
                  >
                    {spinning ? '4D Spin: On' : '4D Spin: Off'}
                  </button>
                </div>

                <span className="text-[11px] font-mono-tabular text-slate-500 dark:text-slate-400">
                  Drag to orbit · Click orbital nodes 01–19
                </span>
              </div>
            </div>

            <div className="relative rounded-lg overflow-hidden border border-slate-800">
              <canvas
                ref={canvasRef}
                className="w-full h-[380px] block touch-none"
                aria-label="Interactive 4D polytope and 19-node syllabus ring"
              />
              <div className="pointer-events-none absolute top-3 left-3 bg-slate-950/75 backdrop-blur-md border border-slate-700/70 rounded-md px-2.5 py-1 text-[11px] font-mono-tabular text-slate-200">
                {polyLabelMap[polyType]}
              </div>
              <div className="pointer-events-none absolute bottom-3 right-3 bg-slate-950/75 backdrop-blur-md border border-slate-700/70 rounded-md px-2.5 py-1 text-[11px] font-mono-tabular text-sky-300 max-w-[340px] truncate">
                {hoveredInfo
                  ? `Module ${String(hoveredInfo.id).padStart(2, '0')} · ${hoveredInfo.title} — Click to open`
                  : `Slice w₄ = ${sliceW.toFixed(2)} · Hits: ${telemetry.sliceHits} · Span [${telemetry.w4Min.toFixed(2)}, ${telemetry.w4Max.toFixed(2)}]`}
              </div>
            </div>

            <div className="grid grid-cols-2 sm:grid-cols-4 gap-3 mt-3.5">
              {([
                ['xw', 'XW Plane'],
                ['yw', 'YW Plane'],
                ['zw', 'ZW Plane'],
                ['xy', 'XY Plane'],
                ['xz', 'XZ Plane'],
                ['yz', 'YZ Plane']
              ] as const).map(([axis, label]) => (
                <div key={axis} className="text-xs">
                  <div className="flex justify-between font-mono-tabular text-slate-600 dark:text-slate-400 mb-0.5">
                    <span>{label}</span>
                    <span className="font-semibold text-slate-900 dark:text-slate-200">
                      {angles[axis].toFixed(2)} rad
                    </span>
                  </div>
                  <input
                    type="range"
                    min={-3.14}
                    max={3.14}
                    step={0.03}
                    value={angles[axis]}
                    onChange={(e) => {
                      const val = parseFloat(e.target.value);
                      setAngles((prev) => ({ ...prev, [axis]: val }));
                    }}
                    className="w-full"
                  />
                </div>
              ))}

              <div className="text-xs">
                <div className="flex justify-between font-mono-tabular text-slate-600 dark:text-slate-400 mb-0.5">
                  <span>Focal d_w</span>
                  <span className="font-semibold text-slate-900 dark:text-slate-200">{focalDW.toFixed(2)}</span>
                </div>
                <input
                  type="range"
                  min={1.8}
                  max={4.2}
                  step={0.1}
                  value={focalDW}
                  onChange={(e) => setFocalDW(parseFloat(e.target.value))}
                  className="w-full"
                />
              </div>

              <div className="text-xs">
                <div className="flex justify-between font-mono-tabular text-slate-600 dark:text-slate-400 mb-0.5">
                  <span>Slice w = c</span>
                  <span className="font-semibold text-amber-700 dark:text-amber-400">{sliceW.toFixed(2)}</span>
                </div>
                <input
                  type="range"
                  min={-1.0}
                  max={1.0}
                  step={0.05}
                  value={sliceW}
                  onChange={(e) => setSliceW(parseFloat(e.target.value))}
                  className="w-full"
                />
              </div>
            </div>
          </div>
        </div>

        {/* Full-Width 4-Column Live Studio Telemetry Strip */}
        <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-4 mt-6">
          <a
            href="#curriculum"
            className="group relative overflow-hidden bg-white dark:bg-slate-900 border border-slate-200 dark:border-slate-800 hover:border-blue-600 dark:hover:border-sky-400 hover:-translate-y-0.5 rounded-xl px-5 py-4 transition-all duration-150 shadow-xs dark:shadow-none flex flex-col justify-between"
          >
            <span aria-hidden="true" className="absolute inset-x-0 top-0 h-[2px] bg-gradient-to-r from-blue-600 to-sky-400" />
            <div>
              <div className="flex items-center justify-between text-[11px] font-mono-tabular text-blue-700 dark:text-sky-400 mb-1">
                <span>02. Curriculum Mastery</span>
                <span className="group-hover:translate-x-0.5 transition-transform">→</span>
              </div>
              <div className="font-mono-tabular text-2xl font-bold text-slate-900 dark:text-slate-100">
                {masteredCount} / 19 Reviewed
              </div>
              <div className="text-xs text-slate-600 dark:text-slate-400 mt-0.5">
                {curriculumPct}% syllabus verified · LaTeX &amp; Python
              </div>
            </div>
            <div className="mt-3 h-1.5 w-full rounded-full bg-slate-100 dark:bg-slate-800 overflow-hidden">
              <div
                className="h-full bg-blue-700 dark:bg-sky-400 transition-all duration-300"
                style={{ width: `${Math.max(4, curriculumPct)}%` }}
              />
            </div>
          </a>

          <a
            href="#sandbox"
            className="group relative overflow-hidden bg-white dark:bg-slate-900 border border-slate-200 dark:border-slate-800 hover:border-emerald-600 dark:hover:border-emerald-400 hover:-translate-y-0.5 rounded-xl px-5 py-4 transition-all duration-150 shadow-xs dark:shadow-none flex flex-col justify-between"
          >
            <span aria-hidden="true" className="absolute inset-x-0 top-0 h-[2px] bg-gradient-to-r from-emerald-600 to-teal-400" />
            <div>
              <div className="flex items-center justify-between text-[11px] font-mono-tabular text-emerald-700 dark:text-emerald-400 mb-1">
                <span>03. Active 3D Workbench</span>
                <span className="group-hover:translate-x-0.5 transition-transform">→</span>
              </div>
              <div className="font-mono-tabular text-xl font-bold text-slate-900 dark:text-slate-100 truncate">
                {activeSolverLabel}
              </div>
              <div className="text-xs text-slate-600 dark:text-slate-400 mt-0.5 font-mono-tabular">
                Dataset: {activePresetLabel} · 60fps 3D surface
              </div>
            </div>
            <div className="mt-3 flex items-center justify-between text-[11px] font-mono-tabular text-slate-500 dark:text-slate-400 pt-2 border-t border-slate-100 dark:border-slate-800">
              <span>12 Client-Side Solvers</span>
              <span className="text-emerald-700 dark:text-emerald-400 font-semibold">Head-to-Head Duel</span>
            </div>
          </a>

          <a
            href="#simulations"
            className="group relative overflow-hidden bg-white dark:bg-slate-900 border border-slate-200 dark:border-slate-800 hover:border-amber-600 dark:hover:border-amber-400 hover:-translate-y-0.5 rounded-xl px-5 py-4 transition-all duration-150 shadow-xs dark:shadow-none flex flex-col justify-between"
          >
            <span aria-hidden="true" className="absolute inset-x-0 top-0 h-[2px] bg-gradient-to-r from-amber-500 to-orange-400" />
            <div>
              <div className="flex items-center justify-between text-[11px] font-mono-tabular text-amber-700 dark:text-amber-400 mb-1">
                <span>04. Simulations &amp; Audio Synth</span>
                <span className="group-hover:translate-x-0.5 transition-transform">→</span>
              </div>
              <div className="font-mono-tabular text-xl font-bold text-slate-900 dark:text-slate-100">
                3D Loss &amp; Optimizer Lab
              </div>
              <div className="text-xs text-slate-600 dark:text-slate-400 mt-0.5">
                Custom equations, Adam race &amp; MLP flow
              </div>
            </div>
            <div className="mt-3 flex items-center justify-between text-[11px] font-mono-tabular text-slate-500 dark:text-slate-400 pt-2 border-t border-slate-100 dark:border-slate-800">
              <span>Hessian Probe</span>
              <span className="text-amber-700 dark:text-amber-400 font-semibold">Pentatonic Synth</span>
            </div>
          </a>

          <a
            href="#assessment"
            className="group relative overflow-hidden bg-white dark:bg-slate-900 border border-slate-200 dark:border-slate-800 hover:border-violet-600 dark:hover:border-violet-400 hover:-translate-y-0.5 rounded-xl px-5 py-4 transition-all duration-150 shadow-xs dark:shadow-none flex flex-col justify-between"
          >
            <span aria-hidden="true" className="absolute inset-x-0 top-0 h-[2px] bg-gradient-to-r from-violet-600 to-indigo-400" />
            <div>
              <div className="flex items-center justify-between text-[11px] font-mono-tabular text-violet-700 dark:text-violet-400 mb-1">
                <span>07. Mastery Exam &amp; Viva</span>
                <span className="group-hover:translate-x-0.5 transition-transform">→</span>
              </div>
              <div className="font-mono-tabular text-2xl font-bold text-slate-900 dark:text-slate-100">
                {quizCorrect} / {quizTotal} ({quizPct}%)
              </div>
              <div className="text-xs text-slate-600 dark:text-slate-400 mt-0.5">
                {quizAnswered} answered · Oral defense deck
              </div>
            </div>
            <div className="mt-3 h-1.5 w-full rounded-full bg-slate-100 dark:bg-slate-800 overflow-hidden">
              <div
                className="h-full bg-violet-600 dark:bg-violet-400 transition-all duration-300"
                style={{ width: `${Math.max(4, quizPct)}%` }}
              />
            </div>
          </a>
        </div>
      </div>
    </section>
  );
}
