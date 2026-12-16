import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import {
  ArrowRight,
  Play,
  Pause,
  SkipForward,
  RotateCcw,
  Shuffle,
  ZoomIn,
  ZoomOut,
  Compass,
  Columns2,
  Square,
  FileSpreadsheet,
  RotateCw,
  Crosshair,
  Check,
  Copy
} from 'lucide-react';
import { SOLVER_LATEX, type SolverKey } from '../data/curriculum';
import {
  beginCameraDrag,
  createSpringCamera,
  endCameraDrag,
  moveCameraDrag,
  setCameraTarget,
  stepSpringCamera
} from '../engine/cameraSpring';
import {
  collectTreeSplits,
  computeManifoldGeodesic,
  computePCA2D,
  evaluateConfusion,
  fitDecisionTree,
  fitGaussianNB,
  fitRandomForest,
  fitRBFSVM,
  formatTreeRules,
  generateDataset2D,
  generateSwissRoll3D,
  generateVisionBoxes,
  getTopNeighbors2D,
  getTopSupportVectors2D,
  initKMeans,
  initPolyRegression,
  parseCsvDataset2D,
  predictGaussianNB,
  predictKNN,
  predictLogistic,
  predictPoly,
  predictRandomForest,
  predictRBFScore,
  predictTree,
  runNMS,
  SOLVER_LABELS,
  splitTrainTest2D,
  stepKMeans,
  stepLinearSVM,
  stepLogisticGD,
  stepPolyRegressionGD,
  type ConfusionCounts,
  type DataPoint2D,
  type DatasetPreset,
  type KMeansState,
  type LinearSVMState,
  type LogisticState,
  type PolyRegressionState
} from '../engine/mlSolvers';

interface InteractiveMLLabProps {
  activeSolver: SolverKey;
  onChangeSolver: (s: SolverKey) => void;
  presetOverride?: string;
}

type PaintMode = 'inspect' | 'probe' | 'add1' | 'add0';

const GRID_RES = 20;
const CLUSTER_COLORS = ['#38bdf8', '#10b981', '#f59e0b', '#fb7185', '#a78bfa'];

const DUEL_COMPATIBLE: SolverKey[] = [
  'logistic',
  'knn',
  'naive_bayes',
  'svm_linear',
  'svm_rbf',
  'decision_tree',
  'random_forest'
];

interface GridCell {
  h: number;
  p: number;
  cIdx: number;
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
  return {
    sx: cx + rx * persp * scale * zoom,
    sy: cy - ry * persp * scale * zoom,
    depth: rz2
  };
}

function unprojectGround3D(
  sx: number,
  sy: number,
  az: number,
  el: number,
  zoom: number,
  cx: number,
  cy: number,
  scale: number
): { x: number; y: number } | null {
  const u = (sx - cx) / (scale * zoom);
  const v = (cy - sy) / (scale * zoom);
  const denom = v * Math.cos(el) - 3.2 * Math.sin(el);
  if (Math.abs(denom) < 1e-4) return null;
  const rz = (3.6 * v) / denom;
  const persp = 3.2 / Math.max(0.8, 3.6 - rz * Math.cos(el));
  const rx = u / persp;
  const wx = rx * Math.cos(az) + rz * Math.sin(az);
  const wz = -rx * Math.sin(az) + rz * Math.cos(az);
  if (Math.abs(wx) > 1.6 || Math.abs(wz) > 1.6) return null;
  return { x: wx, y: wz };
}

function createEmptyGrid(): GridCell[] {
  return Array.from({ length: (GRID_RES + 1) * (GRID_RES + 1) }, () => ({ h: 0, p: 0.5, cIdx: 0 }));
}

export function InteractiveMLLab({ activeSolver, onChangeSolver, presetOverride }: InteractiveMLLabProps) {
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const challengerCanvasRef = useRef<HTMLCanvasElement | null>(null);

  const [duelMode, setDuelMode] = useState(false);
  const [challengerSolver, setChallengerSolver] = useState<SolverKey>('logistic');
  const [holdoutEnabled, setHoldoutEnabled] = useState(true);
  const [csvDrawerOpen, setCsvDrawerOpen] = useState(false);
  const [csvInput, setCsvInput] = useState(
    '-0.65, -0.42, 0\n-0.38, -0.20, 0\n0.45, 0.52, 1\n0.72, 0.34, 1\n0.10, -0.60, 0\n-0.15, 0.65, 1'
  );
  const [csvStatus, setCsvStatus] = useState<string>('');

  const [datasetPreset, setDatasetPreset] = useState<DatasetPreset>('moons');
  const [seed, setSeed] = useState(42);
  const [sampleCount, setSampleCount] = useState(96);
  const [noise, setNoise] = useState(0.14);
  const [paintMode, setPaintMode] = useState<PaintMode>('inspect');
  const [customPoints, setCustomPoints] = useState<DataPoint2D[]>([]);
  const [probePoint, setProbePoint] = useState<{ x: number; y: number } | null>(null);
  const [copiedLabLatex, setCopiedLabLatex] = useState(false);

  // Hyperparameters
  const [knnK, setKnnK] = useState(5);
  const [knnMetric, setKnnMetric] = useState<'l2' | 'l1'>('l2');
  const [svmC, setSvmC] = useState(2.0);
  const [svmGamma, setSvmGamma] = useState(2.4);
  const [treeDepth, setTreeDepth] = useState(4);
  const [forestTrees, setForestTrees] = useState(18);
  const [polyDegree, setPolyDegree] = useState(3);
  const [learningRate, setLearningRate] = useState(0.28);
  const [thresholdTau, setThresholdTau] = useState(0.5);
  const [kmeansK, setKmeansK] = useState(3);
  const [manifoldK, setManifoldK] = useState(7);
  const [nmsConf, setNmsConf] = useState(0.45);
  const [nmsIou, setNmsIou] = useState(0.42);

  // Playback & Smooth Spring-Damped 3D Camera
  const [playing, setPlaying] = useState(false);
  const [autoRotate3D, setAutoRotate3D] = useState(false);
  const autoRotateRef = useRef(false);
  useEffect(() => {
    autoRotateRef.current = autoRotate3D;
  }, [autoRotate3D]);
  const camCurrentRef = useRef(
    createSpringCamera({ az: 0.62, el: 0.52, zoom: 1.0, minEl: 0.08, maxEl: 1.52, minZoom: 0.55, maxZoom: 2.2 })
  );
  const [hoverWorld, setHoverWorld] = useState<{ x: number; y: number } | null>(null);

  // Iterative solver states
  const [polyState, setPolyState] = useState<PolyRegressionState>(() => initPolyRegression(3));
  const [logState, setLogState] = useState<LogisticState>({ w1: 0.4, w2: 0.4, b: 0, lossHistory: [] });
  const [linSvmState, setLinSvmState] = useState<LinearSVMState>({ w1: 0.5, w2: 0.5, b: 0, lossHistory: [] });
  const [kmState, setKmState] = useState<KMeansState>(() => initKMeans([], 3, 42));

  useEffect(() => {
    if (presetOverride && ['moons', 'circles', 'linear', 'blobs', 'regression', 'swiss_roll', 'vision'].includes(presetOverride)) {
      setDatasetPreset(presetOverride as DatasetPreset);
    } else if (activeSolver === 'ols') {
      setDatasetPreset('regression');
    } else if (activeSolver === 'manifold') {
      setDatasetPreset('swiss_roll');
      setDuelMode(false);
    } else if (activeSolver === 'nms') {
      setDatasetPreset('vision');
      setDuelMode(false);
    } else if (activeSolver === 'svm_rbf') {
      setDatasetPreset('circles');
    } else if (activeSolver === 'svm_linear' || activeSolver === 'logistic') {
      setDatasetPreset('linear');
    }
  }, [activeSolver, presetOverride]);

  const basePoints = useMemo(() => {
    if (datasetPreset === 'swiss_roll' || datasetPreset === 'vision') return [];
    return generateDataset2D(datasetPreset, seed, sampleCount, noise);
  }, [datasetPreset, seed, sampleCount, noise]);

  const points2D = useMemo(() => [...basePoints, ...customPoints], [basePoints, customPoints]);
  const { train: trainPts, test: testPts } = useMemo(() => {
    if (!holdoutEnabled) return { train: points2D, test: [] as DataPoint2D[] };
    return splitTrainTest2D(points2D, 0.75, seed);
  }, [points2D, holdoutEnabled, seed]);

  const fitPts = trainPts;
  const swissPoints = useMemo(() => generateSwissRoll3D(seed, 140), [seed]);
  const visionBoxes = useMemo(() => generateVisionBoxes(seed), [seed]);

  const resetIterativeState = useCallback(() => {
    setPlaying(false);
    setPolyState(stepPolyRegressionGD(fitPts, initPolyRegression(polyDegree), polyDegree, learningRate, 0.02, 6));
    setLogState(stepLogisticGD(fitPts, { w1: 0.2, w2: 0.2, b: 0, lossHistory: [] }, learningRate, 0.01, 8));
    setLinSvmState(stepLinearSVM(fitPts, { w1: 0.3, w2: 0.3, b: 0, lossHistory: [] }, svmC, 0.12, 8));
    setKmState(initKMeans(points2D, kmeansK, seed));
  }, [fitPts, points2D, polyDegree, learningRate, svmC, kmeansK, seed]);

  useEffect(() => {
    resetIterativeState();
  }, [resetIterativeState, activeSolver, challengerSolver, duelMode]);

  const stepSolver = useCallback(() => {
    if (activeSolver === 'ols') {
      setPolyState((prev) => stepPolyRegressionGD(fitPts, prev, polyDegree, learningRate, 0.02, 4));
    } else if (activeSolver === 'logistic' || (duelMode && challengerSolver === 'logistic')) {
      setLogState((prev) => stepLogisticGD(fitPts, prev, learningRate, 0.01, 4));
    }
    if (activeSolver === 'svm_linear' || (duelMode && challengerSolver === 'svm_linear')) {
      setLinSvmState((prev) => stepLinearSVM(fitPts, prev, svmC, 0.1, 4));
    } else if (activeSolver === 'kmeans') {
      setKmState((prev) => stepKMeans(points2D, prev));
    } else {
      setCameraTarget(camCurrentRef.current, { az: camCurrentRef.current.targetAz + 0.08 });
    }
  }, [activeSolver, duelMode, challengerSolver, fitPts, points2D, polyDegree, learningRate, svmC]);

  useEffect(() => {
    if (!playing) return;
    const id = window.setInterval(stepSolver, 90);
    return () => window.clearInterval(id);
  }, [playing, stepSolver]);

  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      const tag = (document.activeElement as HTMLElement | null)?.tagName;
      if (tag === 'INPUT' || tag === 'TEXTAREA' || tag === 'SELECT') return;
      if (e.code === 'Space') {
        e.preventDefault();
        setPlaying((p) => !p);
      } else if (e.key === 'ArrowRight') {
        setPlaying(false);
        stepSolver();
      } else if (e.key === 'ArrowLeft') {
        resetIterativeState();
      }
    };
    window.addEventListener('keydown', onKey);
    return () => window.removeEventListener('keydown', onKey);
  }, [stepSolver, resetIterativeState]);

  const nbModel = useMemo(() => fitGaussianNB(fitPts), [fitPts]);
  const rbfModel = useMemo(() => fitRBFSVM(fitPts, svmC, svmGamma, 32), [fitPts, svmC, svmGamma]);
  const treeModel = useMemo(() => fitDecisionTree(fitPts, treeDepth, 3), [fitPts, treeDepth]);
  const treeRules = useMemo(() => formatTreeRules(treeModel, 7), [treeModel]);
  const rfModel = useMemo(() => fitRandomForest(fitPts, forestTrees, treeDepth, seed), [fitPts, forestTrees, treeDepth, seed]);
  const pcaModel = useMemo(() => computePCA2D(points2D), [points2D]);
  const manifoldGeo = useMemo(() => computeManifoldGeodesic(swissPoints, manifoldK), [swissPoints, manifoldK]);
  const nmsResult = useMemo(() => runNMS(visionBoxes, nmsConf, nmsIou), [visionBoxes, nmsConf, nmsIou]);

  const makePredictFn = useCallback(
    (solver: SolverKey) => (x: number, y: number): number => {
      switch (solver) {
        case 'logistic':
          return predictLogistic(logState, x, y);
        case 'knn':
          return predictKNN(fitPts, x, y, knnK, knnMetric).prob;
        case 'naive_bayes':
          return predictGaussianNB(nbModel, x, y);
        case 'svm_linear': {
          const score = linSvmState.w1 * x + linSvmState.w2 * y + linSvmState.b;
          return 1 / (1 + Math.exp(-2.2 * score));
        }
        case 'svm_rbf': {
          const score = predictRBFScore(rbfModel, x, y);
          return 1 / (1 + Math.exp(-2.2 * score));
        }
        case 'decision_tree':
          return predictTree(treeModel, x, y);
        case 'random_forest':
          return predictRandomForest(rfModel, x, y);
        default:
          return 0.5;
      }
    },
    [logState, fitPts, knnK, knnMetric, nbModel, linSvmState, rbfModel, treeModel, rfModel]
  );

  const predictPrimary = useMemo(() => makePredictFn(activeSolver), [makePredictFn, activeSolver]);
  const predictChallenger = useMemo(() => makePredictFn(challengerSolver), [makePredictFn, challengerSolver]);

  const primaryTrainConf: ConfusionCounts | null = useMemo(() => {
    if (['ols', 'pca', 'kmeans', 'manifold', 'nms'].includes(activeSolver)) return null;
    const thresh = activeSolver === 'logistic' ? thresholdTau : 0.5;
    return evaluateConfusion(fitPts, predictPrimary, thresh);
  }, [activeSolver, fitPts, predictPrimary, thresholdTau]);

  const primaryTestConf: ConfusionCounts | null = useMemo(() => {
    if (!holdoutEnabled || testPts.length === 0 || ['ols', 'pca', 'kmeans', 'manifold', 'nms'].includes(activeSolver)) {
      return null;
    }
    const thresh = activeSolver === 'logistic' ? thresholdTau : 0.5;
    return evaluateConfusion(testPts, predictPrimary, thresh);
  }, [holdoutEnabled, testPts, activeSolver, predictPrimary, thresholdTau]);

  const challengerStats = useMemo(() => {
    if (!duelMode || !DUEL_COMPATIBLE.includes(activeSolver)) return null;
    const thresh = challengerSolver === 'logistic' ? thresholdTau : 0.5;
    const tr = evaluateConfusion(fitPts, predictChallenger, thresh);
    const te = holdoutEnabled && testPts.length > 0 ? evaluateConfusion(testPts, predictChallenger, thresh) : null;
    return { tr, te };
  }, [duelMode, activeSolver, challengerSolver, thresholdTau, fitPts, testPts, holdoutEnabled, predictChallenger]);

  const olsMetrics = useMemo(() => {
    if (activeSolver !== 'ols' || fitPts.length < 2) return { trainR2: 0, testR2: 0 };
    const calcR2 = (arr: DataPoint2D[]) => {
      if (arr.length < 2) return 0;
      const yMean = arr.reduce((s, p) => s + p.y, 0) / arr.length;
      let ssRes = 0, ssTot = 0;
      for (const p of arr) {
        const pred = predictPoly(polyState.weights, p.x);
        ssRes += (p.y - pred) ** 2;
        ssTot += (p.y - yMean) ** 2;
      }
      return ssTot > 1e-9 ? Math.max(-1, 1 - ssRes / ssTot) : 0;
    };
    return { trainR2: calcR2(fitPts), testR2: calcR2(testPts) };
  }, [activeSolver, fitPts, testPts, polyState.weights]);

  // Target Grid Builder for Smooth 60fps Interpolation
  const buildTargetGrid = useCallback(
    (solver: SolverKey, predFn: (x: number, y: number) => number): GridCell[] => {
      const cells: GridCell[] = [];
      const thresh = solver === 'logistic' ? thresholdTau : 0.5;
      for (let i = 0; i <= GRID_RES; i++) {
        const wx = -1.15 + (2.3 * i) / GRID_RES;
        for (let j = 0; j <= GRID_RES; j++) {
          const wz = -1.15 + (2.3 * j) / GRID_RES;
          if (solver === 'kmeans') {
            let bestC = 0, bestD = Infinity;
            for (let c = 0; c < kmState.centroids.length; c++) {
              const d = Math.hypot(wx - kmState.centroids[c][0], wz - kmState.centroids[c][1]);
              if (d < bestD) {
                bestD = d;
                bestC = c;
              }
            }
            const basinHeight = Math.max(-0.45, 0.35 - bestD * 0.55);
            cells.push({ h: basinHeight, p: 0.5, cIdx: bestC });
          } else if (solver === 'ols') {
            const yhat = predictPoly(polyState.weights, wx);
            const h = Math.max(-0.65, Math.min(0.65, yhat * 0.55));
            cells.push({ h, p: 0.5 + yhat * 0.4, cIdx: 0 });
          } else if (solver === 'pca') {
            const dx = wx - pcaModel.mean[0];
            const dz = wz - pcaModel.mean[1];
            const score = dx * pcaModel.v1[0] + dz * pcaModel.v1[1];
            cells.push({ h: score * 0.25, p: 0.5 + score * 0.3, cIdx: 0 });
          } else {
            const p = predFn(wx, wz);
            const h = (p - thresh) * 0.82;
            cells.push({ h, p, cIdx: 0 });
          }
        }
      }
      return cells;
    },
    [thresholdTau, kmState.centroids, polyState.weights, pcaModel]
  );

  // Interpolation Buffers
  const currentGridARef = useRef<GridCell[]>(createEmptyGrid());
  const targetGridARef = useRef<GridCell[]>(createEmptyGrid());
  const currentGridBRef = useRef<GridCell[]>(createEmptyGrid());
  const targetGridBRef = useRef<GridCell[]>(createEmptyGrid());

  // NMS smooth height interpolation map
  const nmsHeightsRef = useRef<Record<number, { h: number; alpha: number }>>({});

  useEffect(() => {
    targetGridARef.current = buildTargetGrid(activeSolver, predictPrimary);
  }, [activeSolver, predictPrimary, buildTargetGrid]);

  useEffect(() => {
    if (duelMode && DUEL_COMPATIBLE.includes(activeSolver)) {
      targetGridBRef.current = buildTargetGrid(challengerSolver, predictChallenger);
    }
  }, [duelMode, activeSolver, challengerSolver, predictChallenger, buildTargetGrid]);

  // Unified 3D Canvas Renderer (supports ALL 12 solvers + smooth 60fps surface interpolation!)
  const render3DViewport = useCallback(
    (
      canvas: HTMLCanvasElement,
      solver: SolverKey,
      grid: GridCell[],
      predFn: (x: number, y: number) => number,
      cam: { az: number; el: number; zoom: number }
    ) => {
      const ctx = canvas.getContext('2d');
      if (!ctx) return;

      const rect = canvas.getBoundingClientRect();
      const dpr = Math.min(window.devicePixelRatio || 1, 2);
      const W = Math.max(260, rect.width);
      const H = Math.max(260, rect.height);
      if (canvas.width !== Math.round(W * dpr) || canvas.height !== Math.round(H * dpr)) {
        canvas.width = Math.round(W * dpr);
        canvas.height = Math.round(H * dpr);
      }
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
      const gradBg = ctx.createRadialGradient(W * 0.5, H * 0.48, 20, W * 0.5, H * 0.5, Math.max(W, H) * 0.65);
      gradBg.addColorStop(0, '#101829');
      gradBg.addColorStop(1, '#070B12');
      ctx.fillStyle = gradBg;
      ctx.fillRect(0, 0, W, H);

      const cx = W * 0.5;
      const cy = H * 0.53;
      const scale = Math.min(W, H) * 0.30;

      // Special 3D Renderer: Swiss Roll Manifold
      if (solver === 'manifold') {
        const projPts = swissPoints.map((p) => project3D(p.x, p.y, p.z, cam.az, cam.el, cam.zoom, cx, cy, scale));
        ctx.lineWidth = 0.85;
        ctx.strokeStyle = 'rgba(148, 163, 184, 0.17)';
        for (const [i, j] of manifoldGeo.edges) {
          ctx.beginPath();
          ctx.moveTo(projPts[i].sx, projPts[i].sy);
          ctx.lineTo(projPts[j].sx, projPts[j].sy);
          ctx.stroke();
        }
        const pStart = projPts[manifoldGeo.startIdx];
        const pEnd = projPts[manifoldGeo.endIdx];
        if (pStart && pEnd) {
          ctx.save();
          ctx.setLineDash([5, 5]);
          ctx.strokeStyle = '#fb7185';
          ctx.lineWidth = 2;
          ctx.beginPath();
          ctx.moveTo(pStart.sx, pStart.sy);
          ctx.lineTo(pEnd.sx, pEnd.sy);
          ctx.stroke();
          ctx.restore();
        }
        if (manifoldGeo.path.length > 1) {
          ctx.strokeStyle = '#10b981';
          ctx.lineWidth = 3;
          ctx.beginPath();
          manifoldGeo.path.forEach((idx, step) => {
            const pt = projPts[idx];
            if (step === 0) ctx.moveTo(pt.sx, pt.sy);
            else ctx.lineTo(pt.sx, pt.sy);
          });
          ctx.stroke();

          // Animated geodesic wavefront droplet traveling along shortest graph path
          const segCount = manifoldGeo.path.length - 1;
          const phase = ((performance.now() * 0.00045) % 1) * segCount;
          const segIdx = Math.min(segCount - 1, Math.floor(phase));
          const frac = phase - segIdx;
          const pA = projPts[manifoldGeo.path[segIdx]];
          const pB = projPts[manifoldGeo.path[segIdx + 1]];
          if (pA && pB) {
            const wx = pA.sx + (pB.sx - pA.sx) * frac;
            const wy = pA.sy + (pB.sy - pA.sy) * frac;
            ctx.beginPath();
            ctx.arc(wx, wy, 7.5, 0, Math.PI * 2);
            ctx.strokeStyle = 'rgba(16, 185, 129, 0.55)';
            ctx.lineWidth = 1.6;
            ctx.stroke();
            ctx.beginPath();
            ctx.arc(wx, wy, 4.2, 0, Math.PI * 2);
            ctx.fillStyle = '#fde68a';
            ctx.fill();
          }
        }
        const order = projPts.map((p, idx) => ({ ...p, idx, t: swissPoints[idx].t })).sort((a, b) => a.depth - b.depth);
        for (const p of order) {
          const hue = 195 + p.t * 145;
          ctx.beginPath();
          ctx.arc(p.sx, p.sy, p.idx === manifoldGeo.startIdx || p.idx === manifoldGeo.endIdx ? 6.5 : 3.7, 0, Math.PI * 2);
          ctx.fillStyle = p.idx === manifoldGeo.startIdx || p.idx === manifoldGeo.endIdx ? '#ffffff' : `hsl(${hue}, 82%, 58%)`;
          ctx.fill();
        }
        return;
      }

      // Special 3D Renderer: Vision Detection & NMS Confidence Frustum
      if (solver === 'nms') {
        // Draw 3D image floor grid
        for (let g = -1.0; g <= 1.01; g += 0.25) {
          const a = project3D(g, -0.35, -1.0, cam.az, cam.el, cam.zoom, cx, cy, scale);
          const b = project3D(g, -0.35, 1.0, cam.az, cam.el, cam.zoom, cx, cy, scale);
          const c = project3D(-1.0, -0.35, g, cam.az, cam.el, cam.zoom, cx, cy, scale);
          const d = project3D(1.0, -0.35, g, cam.az, cam.el, cam.zoom, cx, cy, scale);
          ctx.strokeStyle = 'rgba(148, 163, 184, 0.14)';
          ctx.lineWidth = 1;
          ctx.beginPath();
          ctx.moveTo(a.sx, a.sy);
          ctx.lineTo(b.sx, b.sy);
          ctx.moveTo(c.sx, c.sy);
          ctx.lineTo(d.sx, d.sy);
          ctx.stroke();
        }

        // Draw Confidence Threshold Plane y = -0.35 + nmsConf * 0.9
        const threshY = -0.35 + nmsConf * 0.9;
        const planeCorners = [
          project3D(-1, threshY, -1, cam.az, cam.el, cam.zoom, cx, cy, scale),
          project3D(1, threshY, -1, cam.az, cam.el, cam.zoom, cx, cy, scale),
          project3D(1, threshY, 1, cam.az, cam.el, cam.zoom, cx, cy, scale),
          project3D(-1, threshY, 1, cam.az, cam.el, cam.zoom, cx, cy, scale)
        ];
        ctx.beginPath();
        planeCorners.forEach((p, idx) => (idx === 0 ? ctx.moveTo(p.sx, p.sy) : ctx.lineTo(p.sx, p.sy)));
        ctx.closePath();
        ctx.fillStyle = 'rgba(245, 158, 11, 0.08)';
        ctx.fill();
        ctx.strokeStyle = 'rgba(245, 158, 11, 0.45)';
        ctx.stroke();

        const keptIds = new Set(nmsResult.kept.map((k) => k.id));
        const suppIds = new Map(nmsResult.suppressed.map((s) => [s.id, s.suppressedBy]));

        const sortedBoxes = [...visionBoxes]
          .map((b) => {
            const isKept = keptIds.has(b.id);
            const isSupp = suppIds.has(b.id);
            const targetH = -0.35 + b.conf * 0.9;
            const cur = nmsHeightsRef.current[b.id] || { h: targetH, alpha: 1 };
            cur.h += (targetH - cur.h) * 0.18;
            cur.alpha += ((isKept ? 1 : isSupp ? 0.65 : 0.35) - cur.alpha) * 0.18;
            nmsHeightsRef.current[b.id] = cur;

            const wx1 = (b.x - 0.5) * 2.0;
            const wz1 = (b.y - 0.5) * 2.0;
            const wx2 = (b.x + b.w - 0.5) * 2.0;
            const wz2 = (b.y + b.h - 0.5) * 2.0;
            const center = project3D(0.5 * (wx1 + wx2), cur.h, 0.5 * (wz1 + wz2), cam.az, cam.el, cam.zoom, cx, cy, scale);
            return { b, isKept, isSupp, cur, wx1, wz1, wx2, wz2, depth: center.depth };
          })
          .sort((a, b) => a.depth - b.depth);

        for (const item of sortedBoxes) {
          const { b, isKept, isSupp, cur, wx1, wz1, wx2, wz2 } = item;
          const color = isKept ? '#10b981' : isSupp ? '#f59e0b' : '#fb7185';
          const fill = isKept ? 'rgba(16,185,129,0.18)' : isSupp ? 'rgba(245,158,11,0.10)' : 'rgba(244,63,94,0.08)';
          const top = [
            project3D(wx1, cur.h, wz1, cam.az, cam.el, cam.zoom, cx, cy, scale),
            project3D(wx2, cur.h, wz1, cam.az, cam.el, cam.zoom, cx, cy, scale),
            project3D(wx2, cur.h, wz2, cam.az, cam.el, cam.zoom, cx, cy, scale),
            project3D(wx1, cur.h, wz2, cam.az, cam.el, cam.zoom, cx, cy, scale)
          ];
          const bot = [
            project3D(wx1, -0.35, wz1, cam.az, cam.el, cam.zoom, cx, cy, scale),
            project3D(wx2, -0.35, wz1, cam.az, cam.el, cam.zoom, cx, cy, scale),
            project3D(wx2, -0.35, wz2, cam.az, cam.el, cam.zoom, cx, cy, scale),
            project3D(wx1, -0.35, wz2, cam.az, cam.el, cam.zoom, cx, cy, scale)
          ];

          ctx.save();
          ctx.globalAlpha = cur.alpha;
          ctx.strokeStyle = 'rgba(148, 163, 184, 0.28)';
          ctx.lineWidth = 1;
          for (let c = 0; c < 4; c++) {
            ctx.beginPath();
            ctx.moveTo(bot[c].sx, bot[c].sy);
            ctx.lineTo(top[c].sx, top[c].sy);
            ctx.stroke();
          }

          ctx.setLineDash(isKept ? [] : [4, 4]);
          ctx.beginPath();
          top.forEach((p, idx) => (idx === 0 ? ctx.moveTo(p.sx, p.sy) : ctx.lineTo(p.sx, p.sy)));
          ctx.closePath();
          ctx.fillStyle = fill;
          ctx.fill();
          ctx.strokeStyle = color;
          ctx.lineWidth = isKept ? 2.4 : 1.5;
          ctx.stroke();

          ctx.fillStyle = color;
          ctx.font = '600 10.5px "IBM Plex Mono", monospace';
          const tag = isKept ? 'KEPT' : isSupp ? `SUPP #${suppIds.get(b.id)}` : 'LOW';
          ctx.fillText(`#${b.id} ${tag} (${b.conf.toFixed(2)})`, top[0].sx + 3, top[0].sy - 5);
          ctx.restore();
        }
        return;
      }

      // 3D Floor Coordinate Wireframe at y = 0
      ctx.strokeStyle = 'rgba(148, 163, 184, 0.13)';
      ctx.lineWidth = 1;
      for (let g = -1.15; g <= 1.16; g += 0.3833) {
        const a = project3D(g, 0, -1.15, cam.az, cam.el, cam.zoom, cx, cy, scale);
        const b = project3D(g, 0, 1.15, cam.az, cam.el, cam.zoom, cx, cy, scale);
        const c = project3D(-1.15, 0, g, cam.az, cam.el, cam.zoom, cx, cy, scale);
        const d = project3D(1.15, 0, g, cam.az, cam.el, cam.zoom, cx, cy, scale);
        ctx.beginPath();
        ctx.moveTo(a.sx, a.sy);
        ctx.lineTo(b.sx, b.sy);
        ctx.moveTo(c.sx, c.sy);
        ctx.lineTo(d.sx, d.sy);
        ctx.stroke();
      }

      // 3D Interpolated Decision / Regression / Cluster Surface Quads (Painter's Sorted)
      const stride = GRID_RES + 1;
      const quads: Array<{
        pts: Array<{ sx: number; sy: number }>;
        depth: number;
        fill: string;
        stroke: string;
      }> = [];

      for (let i = 0; i < GRID_RES; i++) {
        const wx0 = -1.15 + (2.3 * i) / GRID_RES;
        const wx1 = -1.15 + (2.3 * (i + 1)) / GRID_RES;
        for (let j = 0; j < GRID_RES; j++) {
          const wz0 = -1.15 + (2.3 * j) / GRID_RES;
          const wz1 = -1.15 + (2.3 * (j + 1)) / GRID_RES;

          const c00 = grid[i * stride + j];
          const c10 = grid[(i + 1) * stride + j];
          const c11 = grid[(i + 1) * stride + (j + 1)];
          const c01 = grid[i * stride + (j + 1)];

          const p00 = project3D(wx0, c00.h, wz0, cam.az, cam.el, cam.zoom, cx, cy, scale);
          const p10 = project3D(wx1, c10.h, wz0, cam.az, cam.el, cam.zoom, cx, cy, scale);
          const p11 = project3D(wx1, c11.h, wz1, cam.az, cam.el, cam.zoom, cx, cy, scale);
          const p01 = project3D(wx0, c01.h, wz1, cam.az, cam.el, cam.zoom, cx, cy, scale);

          const avgDepth = 0.25 * (p00.depth + p10.depth + p11.depth + p01.depth);
          const avgH = 0.25 * (c00.h + c10.h + c11.h + c01.h);
          const crossesZero =
            (c00.h >= 0 || c10.h >= 0 || c11.h >= 0 || c01.h >= 0) &&
            (c00.h < 0 || c10.h < 0 || c11.h < 0 || c01.h < 0);

          let fill = 'rgba(56, 189, 248, 0.20)';
          let stroke = 'rgba(56, 189, 248, 0.26)';
          if (solver === 'kmeans') {
            const col = CLUSTER_COLORS[c00.cIdx % CLUSTER_COLORS.length];
            fill = `${col}30`;
            stroke = `${col}60`;
          } else if (solver === 'ols' || solver === 'pca') {
            fill = 'rgba(56, 189, 248, 0.16)';
            stroke = 'rgba(56, 189, 248, 0.35)';
          } else if (crossesZero) {
            fill = 'rgba(245, 158, 11, 0.38)';
            stroke = 'rgba(251, 191, 36, 0.85)';
          } else if (avgH >= 0) {
            const a = Math.min(0.45, 0.14 + Math.abs(avgH) * 0.72);
            fill = `rgba(56, 189, 248, ${a.toFixed(3)})`;
            stroke = 'rgba(56, 189, 248, 0.32)';
          } else {
            const a = Math.min(0.45, 0.14 + Math.abs(avgH) * 0.72);
            fill = `rgba(251, 113, 133, ${a.toFixed(3)})`;
            stroke = 'rgba(251, 113, 133, 0.32)';
          }

          quads.push({ pts: [p00, p10, p11, p01], depth: avgDepth, fill, stroke });
        }
      }

      quads.sort((a, b) => a.depth - b.depth);
      for (const q of quads) {
        ctx.beginPath();
        ctx.moveTo(q.pts[0].sx, q.pts[0].sy);
        ctx.lineTo(q.pts[1].sx, q.pts[1].sy);
        ctx.lineTo(q.pts[2].sx, q.pts[2].sy);
        ctx.lineTo(q.pts[3].sx, q.pts[3].sy);
        ctx.closePath();
        ctx.fillStyle = q.fill;
        ctx.fill();
        ctx.strokeStyle = q.stroke;
        ctx.lineWidth = 0.8;
        ctx.stroke();
      }

      // Translucent Separating Hyperplane y = 0 for Classifiers
      if (!['ols', 'pca', 'kmeans'].includes(solver)) {
        const hp = [
          project3D(-1.15, 0, -1.15, cam.az, cam.el, cam.zoom, cx, cy, scale),
          project3D(1.15, 0, -1.15, cam.az, cam.el, cam.zoom, cx, cy, scale),
          project3D(1.15, 0, 1.15, cam.az, cam.el, cam.zoom, cx, cy, scale),
          project3D(-1.15, 0, 1.15, cam.az, cam.el, cam.zoom, cx, cy, scale)
        ];
        ctx.beginPath();
        hp.forEach((p, idx) => (idx === 0 ? ctx.moveTo(p.sx, p.sy) : ctx.lineTo(p.sx, p.sy)));
        ctx.closePath();
        ctx.fillStyle = 'rgba(245, 158, 11, 0.05)';
        ctx.fill();
        ctx.strokeStyle = 'rgba(245, 158, 11, 0.45)';
        ctx.lineWidth = 1.2;
        ctx.stroke();
      }

      // 3D Solver-Specific Structural Overlays
      if (solver === 'decision_tree') {
        const segs = collectTreeSplits(treeModel);
        ctx.strokeStyle = 'rgba(248, 250, 252, 0.65)';
        ctx.lineWidth = 1.4;
        for (const s of segs) {
          const p1 = project3D(s.x1, 0.01, s.y1, cam.az, cam.el, cam.zoom, cx, cy, scale);
          const p2 = project3D(s.x2, 0.01, s.y2, cam.az, cam.el, cam.zoom, cx, cy, scale);
          ctx.beginPath();
          ctx.moveTo(p1.sx, p1.sy);
          ctx.lineTo(p2.sx, p2.sy);
          ctx.stroke();
        }
      }

      if (solver === 'pca') {
        const [mx, my] = pcaModel.mean;
        const drawPC = (vec: [number, number], len: number, color: string, label: string) => {
          const p1 = project3D(mx - vec[0] * len, 0.04, my - vec[1] * len, cam.az, cam.el, cam.zoom, cx, cy, scale);
          const p2 = project3D(mx + vec[0] * len, 0.04, my + vec[1] * len, cam.az, cam.el, cam.zoom, cx, cy, scale);
          ctx.strokeStyle = color;
          ctx.lineWidth = 2.8;
          ctx.beginPath();
          ctx.moveTo(p1.sx, p1.sy);
          ctx.lineTo(p2.sx, p2.sy);
          ctx.stroke();
          ctx.fillStyle = color;
          ctx.font = '600 11px "IBM Plex Mono", monospace';
          ctx.fillText(label, p2.sx + 6, p2.sy);
        };
        drawPC(pcaModel.v1, 1.05, '#10b981', 'PC1');
        drawPC(pcaModel.v2, 0.65, '#f59e0b', 'PC2');
        const osc = Math.sin(performance.now() * 0.0025) * 0.92;
        const pWave = project3D(mx + pcaModel.v1[0] * osc, 0.04, my + pcaModel.v1[1] * osc, cam.az, cam.el, cam.zoom, cx, cy, scale);
        ctx.beginPath();
        ctx.arc(pWave.sx, pWave.sy, 4.5, 0, Math.PI * 2);
        ctx.fillStyle = '#fde68a';
        ctx.fill();
      }

      if (solver === 'knn' && hoverWorld && paintMode === 'inspect') {
        const { neighbors } = predictKNN(fitPts, hoverWorld.x, hoverWorld.y, knnK, knnMetric);
        const qProj = project3D(hoverWorld.x, 0.05, hoverWorld.y, cam.az, cam.el, cam.zoom, cx, cy, scale);
        ctx.save();
        ctx.setLineDash([4, 4]);
        ctx.strokeStyle = '#f59e0b';
        ctx.lineWidth = 1.6;
        for (const nb of neighbors) {
          const h = (predFn(nb.x, nb.y) - 0.5) * 0.82;
          const nProj = project3D(nb.x, h, nb.y, cam.az, cam.el, cam.zoom, cx, cy, scale);
          ctx.beginPath();
          ctx.moveTo(qProj.sx, qProj.sy);
          ctx.lineTo(nProj.sx, nProj.sy);
          ctx.stroke();
        }
        ctx.restore();
      }

      // Sample Surface Height Lookup
      const sampleSurfaceY = (wx: number, wz: number) => {
        if (solver === 'ols') return Math.max(-0.65, Math.min(0.65, predictPoly(polyState.weights, wx) * 0.55));
        if (solver === 'kmeans') {
          let bestD = Infinity;
          for (const c of kmState.centroids) {
            const d = Math.hypot(wx - c[0], wz - c[1]);
            if (d < bestD) bestD = d;
          }
          return Math.max(-0.45, 0.35 - bestD * 0.55);
        }
        if (solver === 'pca') {
          return ((wx - pcaModel.mean[0]) * pcaModel.v1[0] + (wz - pcaModel.mean[1]) * pcaModel.v1[1]) * 0.25;
        }
        const thresh = solver === 'logistic' ? thresholdTau : 0.5;
        return (predFn(wx, wz) - thresh) * 0.82;
      };

      // Build depth-sorted 3D data points (Train circles + Holdout Test diamonds)
      const drawSet = solver === 'kmeans' || solver === 'pca' ? points2D : fitPts;
      const items3D: Array<{
        sx: number;
        sy: number;
        floorSx: number;
        floorSy: number;
        depth: number;
        color: string;
        isTest: boolean;
        isSV: boolean;
      }> = [];

      drawSet.forEach((pt, idx) => {
        const yTarget = solver === 'ols' ? pt.y * 0.55 : pt.label === 1 ? 0.34 : -0.34;
        const ySurf = solver === 'kmeans' || solver === 'pca' ? sampleSurfaceY(pt.x, pt.y) : yTarget;
        const pTop = project3D(pt.x, ySurf, pt.y, cam.az, cam.el, cam.zoom, cx, cy, scale);
        const pFloor = project3D(pt.x, 0, pt.y, cam.az, cam.el, cam.zoom, cx, cy, scale);
        const color =
          solver === 'kmeans'
            ? CLUSTER_COLORS[(kmState.assignments[idx] ?? 0) % CLUSTER_COLORS.length]
            : solver === 'pca'
              ? '#38bdf8'
              : pt.label === 1
                ? '#38bdf8'
                : '#fb7185';
        const isSV = solver === 'svm_rbf' && idx < rbfModel.alphas.length && Math.abs(rbfModel.alphas[idx]) > 0.35;
        items3D.push({ sx: pTop.sx, sy: pTop.sy, floorSx: pFloor.sx, floorSy: pFloor.sy, depth: pTop.depth, color, isTest: false, isSV });
      });

      if (holdoutEnabled && solver !== 'kmeans' && solver !== 'pca') {
        testPts.forEach((pt) => {
          const yTarget = solver === 'ols' ? pt.y * 0.55 : pt.label === 1 ? 0.34 : -0.34;
          const pTop = project3D(pt.x, yTarget, pt.y, cam.az, cam.el, cam.zoom, cx, cy, scale);
          const pFloor = project3D(pt.x, 0, pt.y, cam.az, cam.el, cam.zoom, cx, cy, scale);
          items3D.push({
            sx: pTop.sx,
            sy: pTop.sy,
            floorSx: pFloor.sx,
            floorSy: pFloor.sy,
            depth: pTop.depth,
            color: pt.label === 1 ? '#38bdf8' : '#fb7185',
            isTest: true,
            isSV: false
          });
        });
      }

      items3D.sort((a, b) => a.depth - b.depth);
      for (const it of items3D) {
        ctx.strokeStyle = 'rgba(148, 163, 184, 0.25)';
        ctx.lineWidth = 1;
        ctx.beginPath();
        ctx.moveTo(it.floorSx, it.floorSy);
        ctx.lineTo(it.sx, it.sy);
        ctx.stroke();

        if (it.isTest) {
          const r = 5.4;
          ctx.beginPath();
          ctx.moveTo(it.sx, it.sy - r);
          ctx.lineTo(it.sx + r, it.sy);
          ctx.lineTo(it.sx, it.sy + r);
          ctx.lineTo(it.sx - r, it.sy);
          ctx.closePath();
          ctx.fillStyle = it.color;
          ctx.fill();
          ctx.lineWidth = 1.5;
          ctx.strokeStyle = '#ffffff';
          ctx.stroke();
        } else {
          ctx.beginPath();
          ctx.arc(it.sx, it.sy, 4.4, 0, Math.PI * 2);
          ctx.fillStyle = it.color;
          ctx.fill();
          ctx.lineWidth = 1.1;
          ctx.strokeStyle = '#090D16';
          ctx.stroke();
          if (it.isSV) {
            ctx.beginPath();
            ctx.arc(it.sx, it.sy, 7.2, 0, Math.PI * 2);
            ctx.strokeStyle = '#f59e0b';
            ctx.lineWidth = 1.4;
            ctx.stroke();
          }
        }
      }

      // 3D Centroid Beacons for k-Means
      if (solver === 'kmeans') {
        kmState.trails.forEach((tr, cIdx) => {
          if (tr.length > 1) {
            ctx.beginPath();
            tr.forEach((pos, step) => {
              const p = project3D(pos[0], 0.36, pos[1], cam.az, cam.el, cam.zoom, cx, cy, scale);
              if (step === 0) ctx.moveTo(p.sx, p.sy);
              else ctx.lineTo(p.sx, p.sy);
            });
            ctx.strokeStyle = CLUSTER_COLORS[cIdx % CLUSTER_COLORS.length];
            ctx.lineWidth = 1.6;
            ctx.stroke();
          }
        });
        kmState.centroids.forEach((c, cIdx) => {
          const pTop = project3D(c[0], 0.36, c[1], cam.az, cam.el, cam.zoom, cx, cy, scale);
          const pFloor = project3D(c[0], 0, c[1], cam.az, cam.el, cam.zoom, cx, cy, scale);
          ctx.strokeStyle = '#ffffff';
          ctx.lineWidth = 1.4;
          ctx.beginPath();
          ctx.moveTo(pFloor.sx, pFloor.sy);
          ctx.lineTo(pTop.sx, pTop.sy);
          ctx.stroke();
          ctx.beginPath();
          ctx.arc(pTop.sx, pTop.sy, 8.0, 0, Math.PI * 2);
          ctx.fillStyle = CLUSTER_COLORS[cIdx % CLUSTER_COLORS.length];
          ctx.fill();
          ctx.lineWidth = 2.2;
          ctx.strokeStyle = '#ffffff';
          ctx.stroke();
        });
      }
      // 3D Query Probe Beacon & Explainer Rays (k-NN Neighbors / RBF Support Vectors / k-Means Centroid)
      if (probePoint) {
        const thresh = solver === 'logistic' ? thresholdTau : 0.5;
        const probeY =
          solver === 'ols'
            ? Math.max(-0.65, Math.min(0.65, predictPoly(polyState.weights, probePoint.x) * 0.55))
            : solver === 'kmeans'
              ? 0.25
              : (predFn(probePoint.x, probePoint.y) - thresh) * 0.82;

        const pProbeTop = project3D(probePoint.x, probeY, probePoint.y, cam.az, cam.el, cam.zoom, cx, cy, scale);
        const pProbeFloor = project3D(probePoint.x, 0, probePoint.y, cam.az, cam.el, cam.zoom, cx, cy, scale);

        if (solver === 'knn') {
          const topN = getTopNeighbors2D(fitPts, probePoint.x, probePoint.y, knnK, knnMetric);
          topN.forEach(({ pt }) => {
            const nbY = pt.label === 1 ? 0.34 : -0.34;
            const pNb = project3D(pt.x, nbY, pt.y, cam.az, cam.el, cam.zoom, cx, cy, scale);
            ctx.save();
            ctx.setLineDash([4, 3]);
            ctx.strokeStyle = pt.label === 1 ? 'rgba(56, 189, 248, 0.88)' : 'rgba(251, 113, 133, 0.88)';
            ctx.lineWidth = 1.6;
            ctx.beginPath();
            ctx.moveTo(pProbeTop.sx, pProbeTop.sy);
            ctx.lineTo(pNb.sx, pNb.sy);
            ctx.stroke();
            ctx.restore();
          });
        } else if (solver === 'svm_rbf') {
          const topSV = getTopSupportVectors2D(rbfModel, probePoint.x, probePoint.y, 6);
          topSV.forEach(({ pt, contrib }) => {
            const svY = pt.label === 1 ? 0.34 : -0.34;
            const pSv = project3D(pt.x, svY, pt.y, cam.az, cam.el, cam.zoom, cx, cy, scale);
            ctx.strokeStyle = contrib >= 0 ? 'rgba(56, 189, 248, 0.85)' : 'rgba(251, 113, 133, 0.85)';
            ctx.lineWidth = Math.max(1.2, Math.min(3.0, Math.abs(contrib) * 2.2));
            ctx.beginPath();
            ctx.moveTo(pProbeTop.sx, pProbeTop.sy);
            ctx.lineTo(pSv.sx, pSv.sy);
            ctx.stroke();
          });
        } else if (solver === 'kmeans' && kmState.centroids.length > 0) {
          let bestC = 0;
          let bestD = Infinity;
          kmState.centroids.forEach((c, idx) => {
            const d = Math.hypot(probePoint.x - c[0], probePoint.y - c[1]);
            if (d < bestD) {
              bestD = d;
              bestC = idx;
            }
          });
          const c = kmState.centroids[bestC];
          const pCen = project3D(c[0], 0.36, c[1], cam.az, cam.el, cam.zoom, cx, cy, scale);
          ctx.save();
          ctx.setLineDash([5, 4]);
          ctx.strokeStyle = CLUSTER_COLORS[bestC % CLUSTER_COLORS.length];
          ctx.lineWidth = 2.0;
          ctx.beginPath();
          ctx.moveTo(pProbeTop.sx, pProbeTop.sy);
          ctx.lineTo(pCen.sx, pCen.sy);
          ctx.stroke();
          ctx.restore();
        }

        // Probe vertical tether + beacon diamond
        ctx.strokeStyle = '#f59e0b';
        ctx.lineWidth = 1.6;
        ctx.beginPath();
        ctx.moveTo(pProbeFloor.sx, pProbeFloor.sy);
        ctx.lineTo(pProbeTop.sx, pProbeTop.sy);
        ctx.stroke();

        ctx.beginPath();
        ctx.arc(pProbeTop.sx, pProbeTop.sy, 8.5, 0, Math.PI * 2);
        ctx.strokeStyle = 'rgba(245, 158, 11, 0.95)';
        ctx.lineWidth = 2.2;
        ctx.stroke();

        ctx.beginPath();
        ctx.arc(pProbeTop.sx, pProbeTop.sy, 4.2, 0, Math.PI * 2);
        ctx.fillStyle = '#ffffff';
        ctx.fill();
      }
    },
    [
      swissPoints,
      manifoldGeo,
      nmsConf,
      nmsResult,
      visionBoxes,
      treeModel,
      pcaModel,
      hoverWorld,
      probePoint,
      paintMode,
      fitPts,
      knnK,
      knnMetric,
      polyState.weights,
      kmState,
      thresholdTau,
      points2D,
      rbfModel,
      holdoutEnabled,
      testPts
    ]
  );

  // Smooth 60fps Animation Loop for Decision Field Interpolation + Spring-Damped Camera
  useEffect(() => {
    let rafId = 0;
    let lastTs = performance.now();

    const tick = (now: number) => {
      const dt = (now - lastTs) / 1000;
      lastTs = now;

      // Second-order spring-damped camera physics + optional auto-rotation
      const cc = camCurrentRef.current;
      stepSpringCamera(cc, dt, autoRotateRef.current ? 0.30 : 0);

      // Smooth Model A decision field interpolation
      const curA = currentGridARef.current;
      const tgtA = targetGridARef.current;
      for (let i = 0; i < curA.length; i++) {
        curA[i].h += (tgtA[i].h - curA[i].h) * 0.18;
        curA[i].p += (tgtA[i].p - curA[i].p) * 0.18;
        curA[i].cIdx = tgtA[i].cIdx;
      }

      if (canvasRef.current) {
        render3DViewport(canvasRef.current, activeSolver, curA, predictPrimary, cc);
      }

      // Smooth Model B decision field interpolation in Head-to-Head Duel
      if (duelMode && DUEL_COMPATIBLE.includes(activeSolver) && challengerCanvasRef.current) {
        const curB = currentGridBRef.current;
        const tgtB = targetGridBRef.current;
        for (let i = 0; i < curB.length; i++) {
          curB[i].h += (tgtB[i].h - curB[i].h) * 0.18;
          curB[i].p += (tgtB[i].p - curB[i].p) * 0.18;
          curB[i].cIdx = tgtB[i].cIdx;
        }
        render3DViewport(challengerCanvasRef.current, challengerSolver, curB, predictChallenger, cc);
      }

      rafId = requestAnimationFrame(tick);
    };

    rafId = requestAnimationFrame(tick);
    return () => cancelAnimationFrame(rafId);
  }, [activeSolver, challengerSolver, duelMode, predictPrimary, predictChallenger, render3DViewport]);

  const dragRef = useRef<{ x: number; y: number } | null>(null);

  const handleCanvasPointerDown = (e: React.PointerEvent<HTMLCanvasElement>) => {
    const canvas = e.currentTarget;
    const rect = canvas.getBoundingClientRect();
    const px = e.clientX - rect.left;
    const py = e.clientY - rect.top;

    if (paintMode !== 'inspect' && activeSolver !== 'manifold' && activeSolver !== 'nms') {
      const scale = Math.min(rect.width, rect.height) * 0.30;
      const hit = unprojectGround3D(
        px,
        py,
        camCurrentRef.current.az,
        camCurrentRef.current.el,
        camCurrentRef.current.zoom,
        rect.width * 0.5,
        rect.height * 0.53,
        scale
      );
      if (hit) {
        if (paintMode === 'probe') {
          setProbePoint(hit);
        } else {
          setCustomPoints((prev) => [...prev, { x: hit.x, y: hit.y, label: paintMode === 'add1' ? 1 : 0 }]);
        }
      }
      return;
    }

    dragRef.current = { x: e.clientX, y: e.clientY };
    beginCameraDrag(camCurrentRef.current);
    canvas.setPointerCapture(e.pointerId);
  };

  const handleCanvasPointerMove = (e: React.PointerEvent<HTMLCanvasElement>) => {
    const canvas = e.currentTarget;
    const rect = canvas.getBoundingClientRect();
    const px = e.clientX - rect.left;
    const py = e.clientY - rect.top;

    if (activeSolver !== 'manifold' && activeSolver !== 'nms') {
      const scale = Math.min(rect.width, rect.height) * 0.30;
      const hit = unprojectGround3D(
        px,
        py,
        camCurrentRef.current.az,
        camCurrentRef.current.el,
        camCurrentRef.current.zoom,
        rect.width * 0.5,
        rect.height * 0.53,
        scale
      );
      setHoverWorld(hit);
    } else {
      setHoverWorld(null);
    }

    if (!dragRef.current) return;
    const dx = e.clientX - dragRef.current.x;
    const dy = e.clientY - dragRef.current.y;
    moveCameraDrag(camCurrentRef.current, dx, dy, 0.01);
    dragRef.current = { x: e.clientX, y: e.clientY };
  };

  const handleCanvasPointerUp = () => {
    if (dragRef.current) {
      endCameraDrag(camCurrentRef.current);
      dragRef.current = null;
    }
  };

  const handleLoadCsv = () => {
    const parsed = parseCsvDataset2D(csvInput);
    if (parsed.length < 2) {
      setCsvStatus('Need at least 2 valid rows: x1, x2, label (0 or 1)');
      return;
    }
    setCustomPoints(parsed);
    setCsvStatus(`Appended ${parsed.length} custom points from CSV.`);
  };

  const handleExportCsv = () => {
    const lines = points2D.map((p) => `${p.x.toFixed(4)}, ${p.y.toFixed(4)}, ${p.label}`).join('\n');
    setCsvInput(lines);
    navigator.clipboard?.writeText(lines).catch(() => {});
    setCsvStatus(`Exported ${points2D.length} points into editor & clipboard.`);
  };

  const activeLossSeries =
    activeSolver === 'ols'
      ? polyState.lossHistory
      : activeSolver === 'logistic'
        ? logState.lossHistory
        : activeSolver === 'svm_linear'
          ? linSvmState.lossHistory
          : activeSolver === 'svm_rbf'
            ? rbfModel.lossHistory
            : activeSolver === 'kmeans'
              ? kmState.inertiaHistory
              : [];

  const duelSupported = DUEL_COMPATIBLE.includes(activeSolver);

  return (
    <section id="sandbox" className="py-14 border-b border-slate-200 dark:border-slate-800">
      <div className="max-w-[1440px] mx-auto px-6">
        <div className="flex flex-col lg:flex-row lg:items-end justify-between gap-4 mb-6">
          <div>
            <div className="text-xs font-mono-tabular text-blue-700 dark:text-sky-400 font-semibold mb-1.5">
              03. 3D Decision Laboratory · Interpolated Surfaces · Train/Holdout Split · Head-to-Head Duel
            </div>
            <h2 className="font-display text-2xl sm:text-3xl font-bold text-slate-900 dark:text-slate-50">
              Interactive 3D Machine Learning Laboratory
            </h2>
          </div>

          <div className="flex flex-wrap items-center gap-2">
            <button
              type="button"
              onClick={() => setDuelMode((d) => !d)}
              disabled={!duelSupported}
              className={`inline-flex items-center gap-1.5 px-3 py-1.5 text-xs font-semibold rounded-md cursor-pointer disabled:opacity-40 ${
                duelSupported && duelMode
                  ? 'bg-amber-600 text-white'
                  : 'bg-white dark:bg-slate-900 border border-slate-200 dark:border-slate-700 text-slate-700 dark:text-slate-200'
              }`}
            >
              {duelSupported && duelMode ? <Square className="w-3.5 h-3.5" /> : <Columns2 className="w-3.5 h-3.5" />}
              <span>{duelSupported && duelMode ? 'Single 3D View' : '3D Head-to-Head Duel'}</span>
            </button>

            <button
              type="button"
              onClick={() => setHoldoutEnabled((h) => !h)}
              disabled={['kmeans', 'pca', 'manifold', 'nms'].includes(activeSolver)}
              className={`px-3 py-1.5 text-xs font-medium rounded-md cursor-pointer disabled:opacity-40 ${
                holdoutEnabled
                  ? 'bg-slate-900 text-white dark:bg-sky-500 dark:text-slate-950'
                  : 'bg-white dark:bg-slate-900 border border-slate-200 dark:border-slate-700 text-slate-700 dark:text-slate-300'
              }`}
            >
              {holdoutEnabled ? '75/25 Split: On' : '75/25 Split: Off'}
            </button>

            <button
              type="button"
              onClick={() => setAutoRotate3D((v) => !v)}
              className={`inline-flex items-center gap-1.5 px-2.5 py-1.5 text-xs font-medium rounded-md cursor-pointer transition-colors ${
                autoRotate3D
                  ? 'bg-sky-600 text-white hover:bg-sky-700'
                  : 'bg-white dark:bg-slate-900 border border-slate-200 dark:border-slate-700 text-slate-700 dark:text-slate-300'
              }`}
              title="Toggle smooth 3D camera auto-rotation"
            >
              <RotateCw className={`w-3.5 h-3.5 ${autoRotate3D ? 'animate-spin' : ''}`} style={autoRotate3D ? { animationDuration: '6s' } : undefined} />
              <span>{autoRotate3D ? 'Auto-Orbit: On' : 'Auto-Orbit'}</span>
            </button>
            <button
              type="button"
              onClick={() => {
                setCameraTarget(camCurrentRef.current, { az: 0.62, el: 0.52, zoom: 1.0 });
              }}
              className="px-2.5 py-1.5 text-xs font-medium rounded-md bg-white dark:bg-slate-900 border border-slate-200 dark:border-slate-700 text-slate-700 dark:text-slate-300 cursor-pointer"
            >
              Isometric 3D
            </button>
            <button
              type="button"
              onClick={() => {
                setCameraTarget(camCurrentRef.current, { az: 0.0, el: 1.50, zoom: 1.05 });
              }}
              className="px-2.5 py-1.5 text-xs font-medium rounded-md bg-white dark:bg-slate-900 border border-slate-200 dark:border-slate-700 text-slate-700 dark:text-slate-300 cursor-pointer"
            >
              Top-Down 3D
            </button>

            <button
              type="button"
              onClick={() => {
                setCameraTarget(camCurrentRef.current, { zoom: camCurrentRef.current.targetZoom * 1.15 });
              }}
              className="p-2 rounded-md bg-white dark:bg-slate-900 border border-slate-200 dark:border-slate-700 text-slate-700 dark:text-slate-300 cursor-pointer"
              title="Zoom In"
            >
              <ZoomIn className="w-3.5 h-3.5" />
            </button>
            <button
              type="button"
              onClick={() => {
                setCameraTarget(camCurrentRef.current, { zoom: camCurrentRef.current.targetZoom * 0.87 });
              }}
              className="p-2 rounded-md bg-white dark:bg-slate-900 border border-slate-200 dark:border-slate-700 text-slate-700 dark:text-slate-300 cursor-pointer"
              title="Zoom Out"
            >
              <ZoomOut className="w-3.5 h-3.5" />
            </button>
            <button
              type="button"
              onClick={() => {
                setCameraTarget(camCurrentRef.current, { az: 0.62, el: 0.52, zoom: 1.0 });
              }}
              className="p-2 rounded-md bg-white dark:bg-slate-900 border border-slate-200 dark:border-slate-700 text-slate-700 dark:text-slate-300 cursor-pointer"
              title="Reset Camera (Spring-Damped)"
            >
              <Compass className="w-3.5 h-3.5" />
            </button>

            <button
              type="button"
              onClick={() => setPlaying((p) => !p)}
              className="inline-flex items-center gap-1.5 px-3.5 py-1.5 text-xs font-semibold rounded-md bg-emerald-700 text-white hover:bg-emerald-800 cursor-pointer"
            >
              {playing ? <Pause className="w-3.5 h-3.5" /> : <Play className="w-3.5 h-3.5" />}
              <span>{playing ? 'Pause' : 'Animate'}</span>
            </button>
            <button
              type="button"
              onClick={() => {
                setPlaying(false);
                stepSolver();
              }}
              className="inline-flex items-center gap-1 px-3 py-1.5 text-xs font-medium rounded-md bg-white dark:bg-slate-900 border border-slate-200 dark:border-slate-700 text-slate-700 dark:text-slate-200 cursor-pointer"
            >
              <SkipForward className="w-3.5 h-3.5" />
              <span>Step</span>
            </button>
            <button
              type="button"
              onClick={resetIterativeState}
              className="inline-flex items-center gap-1 px-3 py-1.5 text-xs font-medium rounded-md bg-white dark:bg-slate-900 border border-slate-200 dark:border-slate-700 text-slate-700 dark:text-slate-200 cursor-pointer"
            >
              <RotateCcw className="w-3.5 h-3.5" />
              <span>Reset</span>
            </button>
            <button
              type="button"
              onClick={() => {
                setCustomPoints([]);
                setSeed((s) => s + 17);
              }}
              className="inline-flex items-center gap-1 px-3 py-1.5 text-xs font-medium rounded-md bg-white dark:bg-slate-900 border border-slate-200 dark:border-slate-700 text-slate-700 dark:text-slate-200 cursor-pointer"
            >
              <Shuffle className="w-3.5 h-3.5" />
              <span>New Seed</span>
            </button>
          </div>
        </div>

        <div className="grid grid-cols-1 lg:grid-cols-12 gap-6 items-start">
          {/* Left 3D Canvas Stage */}
          <div className="lg:col-span-8 bg-white dark:bg-slate-900 border border-slate-200 dark:border-slate-800 rounded-xl p-5 shadow-xs dark:shadow-none">
            <div className="flex flex-wrap items-center justify-between gap-3 mb-3">
              <div className="flex flex-wrap items-center gap-2">
                {([
                  ['inspect', 'Orbit 3D'],
                  ['probe', 'Probe Query'],
                  ['add1', 'Paint +1 (Blue)'],
                  ['add0', 'Paint 0 (Red)']
                ] as const).map(([mode, label]) => (
                  <button
                    key={mode}
                    type="button"
                    onClick={() => setPaintMode(mode)}
                    disabled={activeSolver === 'manifold' || activeSolver === 'nms'}
                    className={`inline-flex items-center gap-1 px-2.5 py-1 text-xs font-medium rounded-md transition-colors cursor-pointer disabled:opacity-40 ${
                      paintMode === mode
                        ? mode === 'probe'
                          ? 'bg-amber-600 text-white'
                          : 'bg-slate-900 text-white dark:bg-sky-500 dark:text-slate-950'
                        : 'bg-slate-100 text-slate-700 dark:bg-slate-800 dark:text-slate-300'
                    }`}
                  >
                    {mode === 'probe' && <Crosshair className="w-3 h-3" />}
                    <span>{label}</span>
                  </button>
                ))}
                {probePoint && (
                  <button
                    type="button"
                    onClick={() => setProbePoint(null)}
                    className="px-2.5 py-1 text-xs font-medium rounded-md text-amber-700 dark:text-amber-400 border border-amber-300 dark:border-amber-700 cursor-pointer"
                  >
                    Clear Probe
                  </button>
                )}
                {customPoints.length > 0 && (
                  <button
                    type="button"
                    onClick={() => setCustomPoints([])}
                    className="px-2.5 py-1 text-xs font-medium rounded-md text-rose-700 dark:text-rose-400 border border-rose-200 dark:border-rose-800 cursor-pointer"
                  >
                    Clear {customPoints.length}
                  </button>
                )}
                <button
                  type="button"
                  onClick={() => setCsvDrawerOpen((v) => !v)}
                  className="inline-flex items-center gap-1 px-2.5 py-1 text-xs font-medium rounded-md border border-slate-200 dark:border-slate-700 text-slate-700 dark:text-slate-300 cursor-pointer"
                >
                  <FileSpreadsheet className="w-3.5 h-3.5" />
                  <span>CSV I/O</span>
                </button>
              </div>

              <div className="text-xs font-mono-tabular text-slate-500 dark:text-slate-400">
                {hoverWorld
                  ? `x₁=${hoverWorld.x.toFixed(2)}, x₂=${hoverWorld.y.toFixed(2)}${
                      primaryTrainConf ? ` · P(y=1)=${predictPrimary(hoverWorld.x, hoverWorld.y).toFixed(2)}` : ''
                    }`
                  : 'Drag to orbit 3D surface · Switch kernels/parameters to watch smooth surface morph'}
              </div>
            </div>

            {csvDrawerOpen && (
              <div className="mb-4 p-4 rounded-lg bg-slate-50 dark:bg-slate-800/70 border border-slate-200 dark:border-slate-700 space-y-2.5">
                <div className="flex flex-wrap items-center justify-between gap-2 text-xs">
                  <span className="font-mono-tabular font-semibold text-slate-800 dark:text-slate-200">
                    Paste 2D CSV (x1, x2, label) or Export Current Dataset
                  </span>
                  <div className="flex gap-2">
                    <button
                      type="button"
                      onClick={handleLoadCsv}
                      className="px-3 py-1 rounded bg-blue-700 text-white text-xs font-semibold cursor-pointer"
                    >
                      Append CSV Points
                    </button>
                    <button
                      type="button"
                      onClick={handleExportCsv}
                      className="px-3 py-1 rounded border border-slate-300 dark:border-slate-600 text-xs font-medium cursor-pointer"
                    >
                      Export Current Points
                    </button>
                  </div>
                </div>
                <textarea
                  rows={3}
                  value={csvInput}
                  onChange={(e) => setCsvInput(e.target.value)}
                  className="w-full rounded-md border border-slate-300 dark:border-slate-700 bg-white dark:bg-slate-900 p-2 font-mono-tabular text-xs"
                />
                {csvStatus && <div className="text-xs font-mono-tabular text-emerald-700 dark:text-emerald-400">{csvStatus}</div>}
              </div>
            )}

            {duelSupported && duelMode ? (
              <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
                <div>
                  <div className="flex items-center justify-between text-xs font-mono-tabular mb-1.5">
                    <span className="font-semibold text-blue-700 dark:text-sky-400">
                      Model A: {SOLVER_LABELS[activeSolver].split(' (')[0]}
                    </span>
                    {primaryTrainConf && (
                      <span>
                        Train {(primaryTrainConf.accuracy * 100).toFixed(0)}%
                        {primaryTestConf ? ` · Test ${(primaryTestConf.accuracy * 100).toFixed(0)}%` : ''}
                      </span>
                    )}
                  </div>
                  <canvas
                    ref={canvasRef}
                    onPointerDown={handleCanvasPointerDown}
                    onPointerMove={handleCanvasPointerMove}
                    onPointerUp={handleCanvasPointerUp}
                    onPointerCancel={handleCanvasPointerUp}
                    onPointerLeave={() => setHoverWorld(null)}
                    className={`w-full h-[420px] rounded-lg border border-slate-800 block touch-none ${
                      paintMode !== 'inspect' ? 'cursor-crosshair' : 'cursor-grab'
                    }`}
                  />
                </div>

                <div>
                  <div className="flex items-center justify-between text-xs font-mono-tabular mb-1.5 gap-2">
                    <select
                      aria-label="Challenger Model B"
                      value={challengerSolver}
                      onChange={(e) => setChallengerSolver(e.target.value as SolverKey)}
                      className="rounded border border-slate-200 dark:border-slate-700 bg-slate-50 dark:bg-slate-800 px-2 py-0.5 text-xs font-semibold text-amber-700 dark:text-amber-400"
                    >
                      {DUEL_COMPATIBLE.map((k) => (
                        <option key={k} value={k}>
                          Model B: {SOLVER_LABELS[k].split(' (')[0]}
                        </option>
                      ))}
                    </select>
                    {challengerStats && (
                      <span>
                        Train {(challengerStats.tr.accuracy * 100).toFixed(0)}%
                        {challengerStats.te ? ` · Test ${(challengerStats.te.accuracy * 100).toFixed(0)}%` : ''}
                      </span>
                    )}
                  </div>
                  <canvas
                    ref={challengerCanvasRef}
                    onPointerDown={handleCanvasPointerDown}
                    onPointerMove={handleCanvasPointerMove}
                    onPointerUp={handleCanvasPointerUp}
                    onPointerCancel={handleCanvasPointerUp}
                    onPointerLeave={() => setHoverWorld(null)}
                    className={`w-full h-[420px] rounded-lg border border-slate-800 block touch-none ${
                      paintMode !== 'inspect' ? 'cursor-crosshair' : 'cursor-grab'
                    }`}
                  />
                </div>
              </div>
            ) : (
              <div className="relative rounded-lg overflow-hidden border border-slate-800">
                <canvas
                  ref={canvasRef}
                  onPointerDown={handleCanvasPointerDown}
                  onPointerMove={handleCanvasPointerMove}
                  onPointerUp={handleCanvasPointerUp}
                  onPointerCancel={handleCanvasPointerUp}
                  onPointerLeave={() => setHoverWorld(null)}
                  className={`w-full h-[460px] block touch-none ${
                    paintMode !== 'inspect' ? 'cursor-crosshair' : 'cursor-grab'
                  }`}
                  aria-label="Interactive 3D Machine Learning Simulation Canvas"
                />
                <div className="pointer-events-none absolute top-3 left-3 bg-slate-950/75 backdrop-blur-md border border-slate-700/70 rounded-md px-2.5 py-1 text-[11px] font-mono-tabular text-slate-200">
                  Solver: <span className="text-sky-300 font-semibold">{SOLVER_LABELS[activeSolver]}</span> · {datasetPreset}
                </div>
                <div className="pointer-events-none absolute bottom-3 right-3 bg-slate-950/75 backdrop-blur-md border border-slate-700/70 rounded-md px-2.5 py-1 text-[11px] font-mono-tabular text-emerald-300">
                  {hoverWorld
                    ? `x₁=${hoverWorld.x.toFixed(2)}, x₂=${hoverWorld.y.toFixed(2)}${
                        primaryTrainConf ? ` · P=${predictPrimary(hoverWorld.x, hoverWorld.y).toFixed(2)}` : ''
                      }`
                    : primaryTrainConf
                      ? `Train ${(primaryTrainConf.accuracy * 100).toFixed(0)}%${
                          primaryTestConf ? ` · Holdout ${(primaryTestConf.accuracy * 100).toFixed(0)}%` : ''
                        }`
                      : '3D Spatial Manifold · 60fps'}
                </div>
              </div>
            )}

            {probePoint && activeSolver !== 'manifold' && activeSolver !== 'nms' && (
              <div className="mt-3 p-3.5 rounded-lg bg-amber-50/70 dark:bg-amber-950/20 border border-amber-200 dark:border-amber-800/70 text-xs font-mono-tabular flex flex-wrap items-center justify-between gap-3">
                <div className="text-slate-800 dark:text-slate-200">
                  <span className="font-semibold text-amber-700 dark:text-amber-400 mr-2">
                    Probe ({probePoint.x.toFixed(2)}, {probePoint.y.toFixed(2)})
                  </span>
                  {activeSolver === 'ols' ? (
                    <span>Predicted ŷ = {predictPoly(polyState.weights, probePoint.x).toFixed(3)}</span>
                  ) : activeSolver === 'kmeans' ? (
                    (() => {
                      let bestC = 0;
                      let bestD = Infinity;
                      kmState.centroids.forEach((c, idx) => {
                        const d = Math.hypot(probePoint.x - c[0], probePoint.y - c[1]);
                        if (d < bestD) {
                          bestD = d;
                          bestC = idx;
                        }
                      });
                      return <span>Assigned Cluster #{bestC + 1} · Dist to Centroid = {bestD.toFixed(3)}</span>;
                    })()
                  ) : (
                    <span>
                      P(y=1) = {(predictPrimary(probePoint.x, probePoint.y) * 100).toFixed(1)}% · Class{' '}
                      {predictPrimary(probePoint.x, probePoint.y) >= (activeSolver === 'logistic' ? thresholdTau : 0.5) ? '+1' : '0'}
                    </span>
                  )}
                </div>

                {activeSolver === 'knn' && (
                  <div className="text-slate-600 dark:text-slate-300">
                    Top-{knnK} Neighbors ({knnMetric.toUpperCase()}):{' '}
                    {getTopNeighbors2D(fitPts, probePoint.x, probePoint.y, Math.min(4, knnK), knnMetric)
                      .map((n) => `y=${n.pt.label} (d=${n.dist.toFixed(2)})`)
                      .join(' · ')}
                  </div>
                )}

                {activeSolver === 'svm_rbf' && (
                  <div className="text-slate-600 dark:text-slate-300">
                    Top SV Influences:{' '}
                    {getTopSupportVectors2D(rbfModel, probePoint.x, probePoint.y, 3)
                      .map((sv) => `${sv.contrib >= 0 ? '+' : ''}${sv.contrib.toFixed(2)} (K=${sv.kernelVal.toFixed(2)})`)
                      .join(' · ')}
                  </div>
                )}
              </div>
            )}
          </div>

          {/* Right Control & Telemetry Deck */}
          <div className="lg:col-span-4 bg-white dark:bg-slate-900 border border-slate-200 dark:border-slate-800 rounded-xl p-5 space-y-5 shadow-xs dark:shadow-none">
            <div>
              <label htmlFor="lab-solver-select" className="block text-xs font-mono-tabular text-slate-500 dark:text-slate-400 mb-1.5">
                Primary Algorithm / Kernel (Model A)
              </label>
              <select
                id="lab-solver-select"
                value={activeSolver}
                onChange={(e) => onChangeSolver(e.target.value as SolverKey)}
                className="w-full rounded-lg border border-slate-200 dark:border-slate-700 bg-slate-50 dark:bg-slate-800 px-3 py-2 text-sm font-medium text-slate-900 dark:text-slate-100"
              >
                {(Object.keys(SOLVER_LABELS) as SolverKey[]).map((key) => (
                  <option key={key} value={key}>
                    {SOLVER_LABELS[key]}
                  </option>
                ))}
              </select>
            </div>

            {/* Active Solver Governing Equation + One-Click Copy LaTeX */}
            <div className="rounded-lg bg-slate-950 border border-slate-800 px-3.5 py-3 space-y-1.5">
              <div className="flex items-center justify-between gap-2">
                <span className="text-[11px] font-mono-tabular text-slate-400 truncate">
                  {SOLVER_LATEX[activeSolver].title}
                </span>
                <button
                  type="button"
                  onClick={() => {
                    navigator.clipboard?.writeText(SOLVER_LATEX[activeSolver].latex).catch(() => {});
                    setCopiedLabLatex(true);
                    setTimeout(() => setCopiedLabLatex(false), 1800);
                  }}
                  className="inline-flex items-center gap-1 px-2 py-0.5 rounded border border-slate-700 text-[11px] font-medium text-sky-300 hover:border-sky-400 transition-colors cursor-pointer whitespace-nowrap shrink-0"
                  title="Copy publication-ready LaTeX equation to clipboard"
                >
                  {copiedLabLatex ? (
                    <>
                      <Check className="w-3 h-3 text-emerald-400" />
                      <span className="text-emerald-300">Copied</span>
                    </>
                  ) : (
                    <>
                      <Copy className="w-3 h-3" />
                      <span>Copy LaTeX</span>
                    </>
                  )}
                </button>
              </div>
              <div className="font-math text-sm text-sky-200 overflow-x-auto whitespace-nowrap">
                {SOLVER_LATEX[activeSolver].unicode}
              </div>
            </div>

            {activeSolver !== 'manifold' && activeSolver !== 'nms' && (
              <div className="grid grid-cols-2 gap-3">
                <div>
                  <label htmlFor="lab-dataset-select" className="block text-xs font-mono-tabular text-slate-500 dark:text-slate-400 mb-1">
                    Dataset Geometry
                  </label>
                  <select
                    id="lab-dataset-select"
                    value={datasetPreset}
                    onChange={(e) => setDatasetPreset(e.target.value as DatasetPreset)}
                    className="w-full rounded-lg border border-slate-200 dark:border-slate-700 bg-slate-50 dark:bg-slate-800 px-2.5 py-1.5 text-xs text-slate-900 dark:text-slate-100"
                  >
                    <option value="moons">Two Moons</option>
                    <option value="circles">Concentric Circles</option>
                    <option value="linear">Linearly Separable</option>
                    <option value="blobs">Multi-Blobs</option>
                    <option value="regression">Nonlinear Curve</option>
                  </select>
                </div>
                <div>
                  <div className="flex justify-between text-xs font-mono-tabular text-slate-500 dark:text-slate-400 mb-1">
                    <span>Noise σ</span>
                    <span className="text-slate-900 dark:text-slate-100 font-semibold">{noise.toFixed(2)}</span>
                  </div>
                  <input
                    type="range"
                    min={0.04}
                    max={0.45}
                    step={0.02}
                    value={noise}
                    onChange={(e) => setNoise(parseFloat(e.target.value))}
                    className="w-full"
                  />
                </div>
              </div>
            )}

            <div className="space-y-3 pt-3 border-t border-slate-200 dark:border-slate-800">
              {activeSolver !== 'manifold' && activeSolver !== 'nms' && (
                <>
                  <div className="flex justify-between text-xs font-mono-tabular">
                    <span className="text-slate-500 dark:text-slate-400">Sample Size n</span>
                    <span className="font-semibold text-slate-900 dark:text-slate-100">
                      {points2D.length} pts ({fitPts.length} train / {testPts.length} test)
                    </span>
                  </div>
                  <input
                    type="range"
                    min={40}
                    max={160}
                    step={10}
                    value={sampleCount}
                    onChange={(e) => setSampleCount(parseInt(e.target.value, 10))}
                    className="w-full"
                  />
                </>
              )}

              {(activeSolver === 'knn' || (duelMode && challengerSolver === 'knn')) && (
                <>
                  <div className="flex justify-between text-xs font-mono-tabular">
                    <span>k-NN Neighbors k</span>
                    <span className="font-semibold">{knnK}</span>
                  </div>
                  <input type="range" min={1} max={25} step={2} value={knnK} onChange={(e) => setKnnK(+e.target.value)} className="w-full" />
                  <div className="flex gap-2">
                    <button
                      type="button"
                      onClick={() => setKnnMetric('l2')}
                      className={`flex-1 py-1.5 text-xs rounded-md border cursor-pointer ${
                        knnMetric === 'l2' ? 'bg-blue-700 text-white border-blue-700' : 'border-slate-200 dark:border-slate-700'
                      }`}
                    >
                      L2 Euclidean
                    </button>
                    <button
                      type="button"
                      onClick={() => setKnnMetric('l1')}
                      className={`flex-1 py-1.5 text-xs rounded-md border cursor-pointer ${
                        knnMetric === 'l1' ? 'bg-blue-700 text-white border-blue-700' : 'border-slate-200 dark:border-slate-700'
                      }`}
                    >
                      L1 Manhattan
                    </button>
                  </div>
                </>
              )}

              {(activeSolver === 'logistic' || (duelMode && challengerSolver === 'logistic')) && (
                <>
                  <div className="flex justify-between text-xs font-mono-tabular">
                    <span>Logistic Threshold τ</span>
                    <span className="font-semibold">{thresholdTau.toFixed(2)}</span>
                  </div>
                  <input type="range" min={0.1} max={0.9} step={0.05} value={thresholdTau} onChange={(e) => setThresholdTau(+e.target.value)} className="w-full" />
                </>
              )}

              {activeSolver === 'ols' && (
                <>
                  <div className="flex justify-between text-xs font-mono-tabular">
                    <span>Polynomial Degree d</span>
                    <span className="font-semibold">{polyDegree}</span>
                  </div>
                  <input type="range" min={1} max={6} step={1} value={polyDegree} onChange={(e) => setPolyDegree(+e.target.value)} className="w-full" />
                  <div className="flex justify-between text-xs font-mono-tabular">
                    <span>Learning Rate η</span>
                    <span className="font-semibold">{learningRate.toFixed(2)}</span>
                  </div>
                  <input type="range" min={0.05} max={0.5} step={0.05} value={learningRate} onChange={(e) => setLearningRate(+e.target.value)} className="w-full" />
                </>
              )}

              {(activeSolver === 'svm_linear' || activeSolver === 'svm_rbf' || (duelMode && (challengerSolver === 'svm_linear' || challengerSolver === 'svm_rbf'))) && (
                <>
                  <div className="flex justify-between text-xs font-mono-tabular">
                    <span>SVM Regularization C</span>
                    <span className="font-semibold">{svmC.toFixed(1)}</span>
                  </div>
                  <input type="range" min={0.2} max={8.0} step={0.2} value={svmC} onChange={(e) => setSvmC(+e.target.value)} className="w-full" />
                </>
              )}

              {(activeSolver === 'svm_rbf' || (duelMode && challengerSolver === 'svm_rbf')) && (
                <>
                  <div className="flex justify-between text-xs font-mono-tabular">
                    <span>RBF Bandwidth γ</span>
                    <span className="font-semibold">{svmGamma.toFixed(1)}</span>
                  </div>
                  <input type="range" min={0.4} max={8.0} step={0.2} value={svmGamma} onChange={(e) => setSvmGamma(+e.target.value)} className="w-full" />
                </>
              )}

              {(activeSolver === 'decision_tree' || activeSolver === 'random_forest' || (duelMode && (challengerSolver === 'decision_tree' || challengerSolver === 'random_forest'))) && (
                <>
                  <div className="flex justify-between text-xs font-mono-tabular">
                    <span>Max Tree Depth</span>
                    <span className="font-semibold">{treeDepth}</span>
                  </div>
                  <input type="range" min={1} max={7} step={1} value={treeDepth} onChange={(e) => setTreeDepth(+e.target.value)} className="w-full" />
                </>
              )}

              {(activeSolver === 'random_forest' || (duelMode && challengerSolver === 'random_forest')) && (
                <>
                  <div className="flex justify-between text-xs font-mono-tabular">
                    <span>Forest Trees B</span>
                    <span className="font-semibold">{forestTrees}</span>
                  </div>
                  <input type="range" min={5} max={45} step={5} value={forestTrees} onChange={(e) => setForestTrees(+e.target.value)} className="w-full" />
                </>
              )}

              {activeSolver === 'kmeans' && (
                <>
                  <div className="flex justify-between text-xs font-mono-tabular">
                    <span>Clusters K</span>
                    <span className="font-semibold">{kmeansK}</span>
                  </div>
                  <input type="range" min={2} max={5} step={1} value={kmeansK} onChange={(e) => setKmeansK(+e.target.value)} className="w-full" />
                </>
              )}

              {activeSolver === 'manifold' && (
                <>
                  <div className="flex justify-between text-xs font-mono-tabular">
                    <span>Isomap k-NN Graph</span>
                    <span className="font-semibold">{manifoldK} neighbors</span>
                  </div>
                  <input type="range" min={3} max={16} step={1} value={manifoldK} onChange={(e) => setManifoldK(+e.target.value)} className="w-full" />
                </>
              )}

              {activeSolver === 'nms' && (
                <>
                  <div className="flex justify-between text-xs font-mono-tabular">
                    <span>Confidence τ</span>
                    <span className="font-semibold">{nmsConf.toFixed(2)}</span>
                  </div>
                  <input type="range" min={0.2} max={0.9} step={0.05} value={nmsConf} onChange={(e) => setNmsConf(+e.target.value)} className="w-full" />
                  <div className="flex justify-between text-xs font-mono-tabular">
                    <span>NMS IoU Threshold</span>
                    <span className="font-semibold">{nmsIou.toFixed(2)}</span>
                  </div>
                  <input type="range" min={0.15} max={0.85} step={0.05} value={nmsIou} onChange={(e) => setNmsIou(+e.target.value)} className="w-full" />
                </>
              )}
            </div>

            {/* Live Metrics & Generalization Telemetry */}
            <div className="pt-3 border-t border-slate-200 dark:border-slate-800 space-y-3">
              {primaryTrainConf && (
                <>
                  <div className="grid grid-cols-3 gap-2 text-center font-mono-tabular">
                    <div className="p-2 rounded bg-slate-50 dark:bg-slate-800">
                      <div className="text-lg font-bold text-blue-700 dark:text-sky-400">
                        {(primaryTrainConf.accuracy * 100).toFixed(1)}%
                      </div>
                      <div className="text-[11px] text-slate-500">Train Acc</div>
                    </div>
                    <div className="p-2 rounded bg-slate-50 dark:bg-slate-800">
                      <div className="text-lg font-bold text-emerald-700 dark:text-emerald-400">
                        {primaryTestConf ? `${(primaryTestConf.accuracy * 100).toFixed(1)}%` : `${(primaryTrainConf.f1 * 100).toFixed(1)}%`}
                      </div>
                      <div className="text-[11px] text-slate-500">{primaryTestConf ? 'Test Acc' : 'F1 Score'}</div>
                    </div>
                    <div className="p-2 rounded bg-slate-50 dark:bg-slate-800">
                      <div className="text-lg font-bold text-slate-900 dark:text-slate-100">
                        {primaryTestConf
                          ? `${((primaryTrainConf.accuracy - primaryTestConf.accuracy) * 100).toFixed(1)}%`
                          : `${(primaryTrainConf.recall * 100).toFixed(0)}%`}
                      </div>
                      <div className="text-[11px] text-slate-500">{primaryTestConf ? 'Gen Gap' : 'Recall'}</div>
                    </div>
                  </div>

                  {(() => {
                    const cm = primaryTestConf || primaryTrainConf;
                    return (
                      <div className="grid grid-cols-2 gap-1.5 text-xs font-mono-tabular text-center">
                        <div className="py-1.5 px-2 rounded bg-emerald-50 text-emerald-900 dark:bg-emerald-950/60 dark:text-emerald-300">
                          TP: {cm.tp}
                        </div>
                        <div className="py-1.5 px-2 rounded bg-rose-50 text-rose-900 dark:bg-rose-950/60 dark:text-rose-300">
                          FP: {cm.fp}
                        </div>
                        <div className="py-1.5 px-2 rounded bg-amber-50 text-amber-900 dark:bg-amber-950/60 dark:text-amber-300">
                          FN: {cm.fn}
                        </div>
                        <div className="py-1.5 px-2 rounded bg-blue-50 text-blue-900 dark:bg-sky-950/60 dark:text-sky-300">
                          TN: {cm.tn}
                        </div>
                      </div>
                    );
                  })()}

                  {activeSolver === 'decision_tree' && (
                    <div className="p-2.5 rounded bg-slate-950 border border-slate-800 text-[11px] font-mono-tabular text-emerald-300 space-y-0.5 overflow-x-auto">
                      <div className="text-slate-400 mb-1">Extracted CART Gini Split Rules:</div>
                      {treeRules.map((line, i) => (
                        <div key={i} className="whitespace-pre">{line}</div>
                      ))}
                    </div>
                  )}

                  {activeSolver === 'random_forest' && (
                    <div className="text-xs font-mono-tabular text-slate-600 dark:text-slate-300">
                      Out-of-Bag (OOB) Accuracy: <strong className="text-emerald-700 dark:text-emerald-400">{(rfModel.oobAccuracy * 100).toFixed(1)}%</strong>
                    </div>
                  )}
                </>
              )}

              {activeSolver === 'ols' && (
                <div className="grid grid-cols-2 gap-2 text-center font-mono-tabular">
                  <div className="p-2.5 rounded bg-slate-50 dark:bg-slate-800">
                    <div className="text-lg font-bold text-blue-700 dark:text-sky-400">
                      {olsMetrics.trainR2.toFixed(3)}
                    </div>
                    <div className="text-[11px] text-slate-500">Train R²</div>
                  </div>
                  <div className="p-2.5 rounded bg-slate-50 dark:bg-slate-800">
                    <div className="text-lg font-bold text-emerald-700 dark:text-emerald-400">
                      {holdoutEnabled ? olsMetrics.testR2.toFixed(3) : (polyState.lossHistory[polyState.lossHistory.length - 1] ?? 0).toFixed(4)}
                    </div>
                    <div className="text-[11px] text-slate-500">{holdoutEnabled ? 'Holdout Test R²' : 'MSE'}</div>
                  </div>
                </div>
              )}

              {activeSolver === 'pca' && (
                <div className="space-y-2.5 font-mono-tabular text-xs">
                  <div className="flex justify-between">
                    <span className="text-slate-500">PC1 Variance Ratio:</span>
                    <span className="font-bold text-emerald-700 dark:text-emerald-400">
                      {(pcaModel.explainedRatio1 * 100).toFixed(1)}%
                    </span>
                  </div>
                  <div className="flex justify-between">
                    <span className="text-slate-500">Eigenvalues (λ₁, λ₂):</span>
                    <span>{pcaModel.lambda1.toFixed(3)}, {pcaModel.lambda2.toFixed(3)}</span>
                  </div>
                  <a
                    href="#pca-inspector"
                    className="mt-1 w-full inline-flex items-center justify-center gap-1.5 px-3 py-2 rounded-md bg-blue-50 dark:bg-sky-950/60 border border-blue-200 dark:border-sky-800 text-blue-700 dark:text-sky-300 font-semibold hover:border-blue-600 transition-colors"
                  >
                    <span>Open 8D/10D PCA 3D Inspector</span>
                    <ArrowRight className="w-3.5 h-3.5" />
                  </a>
                </div>
              )}

              {activeSolver === 'kmeans' && (
                <div className="grid grid-cols-2 gap-2 text-center font-mono-tabular">
                  <div className="p-2.5 rounded bg-slate-50 dark:bg-slate-800">
                    <div className="text-lg font-bold text-blue-700 dark:text-sky-400">
                      {(kmState.inertiaHistory[kmState.inertiaHistory.length - 1] ?? 0).toFixed(2)}
                    </div>
                    <div className="text-[11px] text-slate-500">WCSS Inertia</div>
                  </div>
                  <div className="p-2.5 rounded bg-slate-50 dark:bg-slate-800">
                    <div className="text-lg font-bold text-emerald-700 dark:text-emerald-400">
                      {kmState.silhouette.toFixed(3)}
                    </div>
                    <div className="text-[11px] text-slate-500">Silhouette</div>
                  </div>
                </div>
              )}

              {activeSolver === 'manifold' && (
                <div className="space-y-1.5 font-mono-tabular text-xs">
                  <div className="flex justify-between">
                    <span className="text-slate-500">Euclidean Chord (Red):</span>
                    <span className="font-bold text-rose-600 dark:text-rose-400">{manifoldGeo.euclideanDist.toFixed(3)}</span>
                  </div>
                  <div className="flex justify-between">
                    <span className="text-slate-500">Geodesic Path (Green):</span>
                    <span className="font-bold text-emerald-700 dark:text-emerald-400">{manifoldGeo.geodesicDist.toFixed(3)}</span>
                  </div>
                </div>
              )}

              {activeSolver === 'nms' && (
                <div className="grid grid-cols-3 gap-2 text-center font-mono-tabular">
                  <div className="p-2 rounded bg-emerald-50 dark:bg-emerald-950/50">
                    <div className="text-lg font-bold text-emerald-700 dark:text-emerald-400">{nmsResult.kept.length}</div>
                    <div className="text-[11px] text-slate-500">Kept</div>
                  </div>
                  <div className="p-2 rounded bg-amber-50 dark:bg-amber-950/50">
                    <div className="text-lg font-bold text-amber-700 dark:text-amber-400">{nmsResult.suppressed.length}</div>
                    <div className="text-[11px] text-slate-500">Suppressed</div>
                  </div>
                  <div className="p-2 rounded bg-rose-50 dark:bg-rose-950/50">
                    <div className="text-lg font-bold text-rose-700 dark:text-rose-400">{nmsResult.filteredOut.length}</div>
                    <div className="text-[11px] text-slate-500">Below τ</div>
                  </div>
                </div>
              )}

              {activeLossSeries.length > 1 && (
                <div>
                  <div className="flex justify-between text-[11px] font-mono-tabular text-slate-500 dark:text-slate-400 mb-1">
                    <span>{activeSolver === 'kmeans' ? 'WCSS Inertia Trajectory' : 'Objective Loss Trajectory'}</span>
                    <span>{activeLossSeries.length} steps</span>
                  </div>
                  <svg viewBox="0 0 240 58" className="w-full h-14 rounded bg-slate-950 border border-slate-800">
                    {(() => {
                      const minV = Math.min(...activeLossSeries);
                      const maxV = Math.max(...activeLossSeries);
                      const span = Math.max(1e-6, maxV - minV);
                      const pts = activeLossSeries
                        .map((v, i) => {
                          const x = 8 + (i / Math.max(1, activeLossSeries.length - 1)) * 224;
                          const y = 50 - ((v - minV) / span) * 42;
                          return `${x.toFixed(1)},${y.toFixed(1)}`;
                        })
                        .join(' ');
                      return <polyline fill="none" stroke="#38bdf8" strokeWidth="2" points={pts} />;
                    })()}
                  </svg>
                </div>
              )}
            </div>
          </div>
        </div>
      </div>
    </section>
  );
}
