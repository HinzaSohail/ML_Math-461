import type { SolverKey } from '../data/curriculum';

export interface DataPoint2D {
  x: number;
  y: number;
  label: number; // 0 or 1 for classification; y-value is target for regression
  cluster?: number;
}

export interface Point3D {
  x: number;
  y: number;
  z: number;
  t: number; // manifold color parameter
}

export interface BoxDetection {
  id: number;
  x: number;
  y: number;
  w: number;
  h: number;
  conf: number;
  label: string;
  suppressedBy?: number;
}

export interface ConfusionCounts {
  tp: number;
  fp: number;
  tn: number;
  fn: number;
  accuracy: number;
  precision: number;
  recall: number;
  f1: number;
}

export type DatasetPreset = 'moons' | 'circles' | 'linear' | 'blobs' | 'regression' | 'swiss_roll' | 'vision';

export function mulberry32(seed: number): () => number {
  let a = seed >>> 0;
  return function () {
    a |= 0;
    a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function randn(rng: () => number): number {
  const u1 = Math.max(1e-7, rng());
  const u2 = rng();
  return Math.sqrt(-2 * Math.log(u1)) * Math.cos(2 * Math.PI * u2);
}

export function generateDataset2D(preset: DatasetPreset, seed: number, n = 90, noise = 0.14): DataPoint2D[] {
  const rng = mulberry32(seed);
  const pts: DataPoint2D[] = [];

  if (preset === 'circles') {
    for (let i = 0; i < n; i++) {
      const cls = i < n / 2 ? 0 : 1;
      const r = (cls === 0 ? 0.36 : 0.82) + randn(rng) * noise * 0.45;
      const th = rng() * Math.PI * 2;
      pts.push({ x: r * Math.cos(th), y: r * Math.sin(th), label: cls });
    }
  } else if (preset === 'moons') {
    const half = Math.floor(n / 2);
    for (let i = 0; i < half; i++) {
      const th = (i / half) * Math.PI;
      pts.push({
        x: Math.cos(th) * 0.72 - 0.35 + randn(rng) * noise * 0.5,
        y: Math.sin(th) * 0.72 - 0.15 + randn(rng) * noise * 0.5,
        label: 0
      });
    }
    for (let i = half; i < n; i++) {
      const th = ((i - half) / Math.max(1, n - half)) * Math.PI;
      pts.push({
        x: 0.35 - Math.cos(th) * 0.72 + randn(rng) * noise * 0.5,
        y: 0.20 - Math.sin(th) * 0.72 + randn(rng) * noise * 0.5,
        label: 1
      });
    }
  } else if (preset === 'linear') {
    for (let i = 0; i < n; i++) {
      const cls = i < n / 2 ? 0 : 1;
      const cx = cls === 0 ? -0.45 : 0.45;
      const cy = cls === 0 ? -0.35 : 0.38;
      pts.push({
        x: cx + randn(rng) * (0.28 + noise * 0.35),
        y: cy + randn(rng) * (0.28 + noise * 0.35),
        label: cls
      });
    }
  } else if (preset === 'blobs') {
    const centers = [
      [-0.58, -0.42, 0],
      [0.58, 0.45, 1],
      [-0.25, 0.58, 0],
      [0.45, -0.52, 1]
    ];
    for (let i = 0; i < n; i++) {
      const c = centers[i % centers.length];
      pts.push({
        x: c[0] + randn(rng) * (0.21 + noise * 0.25),
        y: c[1] + randn(rng) * (0.21 + noise * 0.25),
        label: c[2]
      });
    }
  } else {
    // regression curve
    for (let i = 0; i < n; i++) {
      const x = -1.0 + (2.0 * i) / Math.max(1, n - 1) + randn(rng) * 0.03;
      const yTrue = 0.45 * Math.sin(2.4 * x) + 0.38 * x - 0.12 * x * x;
      pts.push({
        x: Math.max(-1.15, Math.min(1.15, x)),
        y: Math.max(-1.15, Math.min(1.15, yTrue + randn(rng) * (0.11 + noise * 0.4))),
        label: x >= 0 ? 1 : 0
      });
    }
  }
  return pts;
}

export function generateSwissRoll3D(seed: number, n = 150): Point3D[] {
  const rng = mulberry32(seed);
  const pts: Point3D[] = [];
  for (let i = 0; i < n; i++) {
    const t = 1.5 * Math.PI * (1 + 2 * (i / n));
    const h = (rng() - 0.5) * 1.4;
    pts.push({
      x: (t * Math.cos(t)) / 12.5,
      y: h * 0.65,
      z: (t * Math.sin(t)) / 12.5,
      t: i / n
    });
  }
  return pts;
}

export function generateVisionBoxes(seed: number): BoxDetection[] {
  const rng = mulberry32(seed);
  const baseCenters = [
    { cx: 0.28, cy: 0.34, w: 0.22, h: 0.27, label: 'Face A' },
    { cx: 0.68, cy: 0.42, w: 0.24, h: 0.29, label: 'Face B' },
    { cx: 0.48, cy: 0.72, w: 0.19, h: 0.23, label: 'Face C' }
  ];
  const boxes: BoxDetection[] = [];
  let id = 1;
  for (const b of baseCenters) {
    boxes.push({
      id: id++,
      x: b.cx - b.w / 2,
      y: b.cy - b.h / 2,
      w: b.w,
      h: b.h,
      conf: Number((0.88 + rng() * 0.10).toFixed(2)),
      label: b.label
    });
    for (let j = 0; j < 2; j++) {
      boxes.push({
        id: id++,
        x: b.cx - b.w / 2 + (rng() - 0.5) * 0.08,
        y: b.cy - b.h / 2 + (rng() - 0.5) * 0.08,
        w: b.w * (0.88 + rng() * 0.22),
        h: b.h * (0.88 + rng() * 0.22),
        conf: Number((0.46 + rng() * 0.36).toFixed(2)),
        label: b.label
      });
    }
  }
  // One low-confidence false positive
  boxes.push({
    id: id++,
    x: 0.12,
    y: 0.68,
    w: 0.16,
    h: 0.18,
    conf: 0.34,
    label: 'False Positive'
  });
  return boxes;
}

export function computeIoU(a: BoxDetection, b: BoxDetection): number {
  const x1 = Math.max(a.x, b.x);
  const y1 = Math.max(a.y, b.y);
  const x2 = Math.min(a.x + a.w, b.x + b.w);
  const y2 = Math.min(a.y + a.h, b.y + b.h);
  const inter = Math.max(0, x2 - x1) * Math.max(0, y2 - y1);
  const union = a.w * a.h + b.w * b.h - inter;
  return union > 1e-9 ? inter / union : 0;
}

export function runNMS(boxes: BoxDetection[], confThresh: number, iouThresh: number): {
  kept: BoxDetection[];
  suppressed: BoxDetection[];
  filteredOut: BoxDetection[];
} {
  const filteredOut = boxes.filter((b) => b.conf < confThresh);
  const candidates = [...boxes.filter((b) => b.conf >= confThresh)].sort((a, b) => b.conf - a.conf);
  const kept: BoxDetection[] = [];
  const suppressed: BoxDetection[] = [];

  for (const cand of candidates) {
    const blocker = kept.find((k) => computeIoU(cand, k) >= iouThresh);
    if (blocker) {
      suppressed.push({ ...cand, suppressedBy: blocker.id });
    } else {
      kept.push(cand);
    }
  }
  return { kept, suppressed, filteredOut };
}

/* ============================================================================
   CLASSIFICATION & REGRESSION SOLVERS
   ============================================================================ */

export function evaluateConfusion(
  pts: DataPoint2D[],
  predictProb: (x: number, y: number) => number,
  threshold = 0.5
): ConfusionCounts {
  let tp = 0, fp = 0, tn = 0, fn = 0;
  for (const p of pts) {
    const pred = predictProb(p.x, p.y) >= threshold ? 1 : 0;
    if (p.label === 1 && pred === 1) tp++;
    else if (p.label === 0 && pred === 1) fp++;
    else if (p.label === 0 && pred === 0) tn++;
    else fn++;
  }
  const total = Math.max(1, pts.length);
  const accuracy = (tp + tn) / total;
  const precision = tp + fp > 0 ? tp / (tp + fp) : 1;
  const recall = tp + fn > 0 ? tp / (tp + fn) : 1;
  const f1 = precision + recall > 0 ? (2 * precision * recall) / (precision + recall) : 0;
  return { tp, fp, tn, fn, accuracy, precision, recall, f1 };
}

// 1. k-NN
export function predictKNN(pts: DataPoint2D[], qx: number, qy: number, k: number, metric: 'l2' | 'l1' = 'l2'): {
  prob: number;
  neighbors: DataPoint2D[];
} {
  if (pts.length === 0) return { prob: 0.5, neighbors: [] };
  const ranked = pts
    .map((p) => {
      const d = metric === 'l2' ? Math.hypot(p.x - qx, p.y - qy) : Math.abs(p.x - qx) + Math.abs(p.y - qy);
      return { p, d };
    })
    .sort((a, b) => a.d - b.d)
    .slice(0, Math.min(k, pts.length));

  const pos = ranked.reduce((acc, item) => acc + (item.p.label === 1 ? 1 : 0), 0);
  return { prob: pos / Math.max(1, ranked.length), neighbors: ranked.map((r) => r.p) };
}

// 2. Gaussian Naive Bayes
export interface GaussianNBModel {
  mean0: [number, number];
  var0: [number, number];
  mean1: [number, number];
  var1: [number, number];
  prior1: number;
}

export function fitGaussianNB(pts: DataPoint2D[]): GaussianNBModel {
  const c0 = pts.filter((p) => p.label === 0);
  const c1 = pts.filter((p) => p.label === 1);
  const stats = (arr: DataPoint2D[]): { mean: [number, number]; variance: [number, number] } => {
    if (arr.length === 0) return { mean: [0, 0], variance: [0.3, 0.3] };
    const mx = arr.reduce((s, p) => s + p.x, 0) / arr.length;
    const my = arr.reduce((s, p) => s + p.y, 0) / arr.length;
    const vx = Math.max(0.03, arr.reduce((s, p) => s + (p.x - mx) ** 2, 0) / Math.max(1, arr.length));
    const vy = Math.max(0.03, arr.reduce((s, p) => s + (p.y - my) ** 2, 0) / Math.max(1, arr.length));
    return { mean: [mx, my], variance: [vx, vy] };
  };
  const s0 = stats(c0);
  const s1 = stats(c1);
  return {
    mean0: s0.mean,
    var0: s0.variance,
    mean1: s1.mean,
    var1: s1.variance,
    prior1: pts.length > 0 ? c1.length / pts.length : 0.5
  };
}

export function predictGaussianNB(model: GaussianNBModel, x: number, y: number): number {
  const g = (val: number, mu: number, v: number) =>
    Math.exp(-((val - mu) ** 2) / (2 * v)) / Math.sqrt(2 * Math.PI * v);
  const p1 = Math.max(1e-6, model.prior1) * g(x, model.mean1[0], model.var1[0]) * g(y, model.mean1[1], model.var1[1]);
  const p0 = Math.max(1e-6, 1 - model.prior1) * g(x, model.mean0[0], model.var0[0]) * g(y, model.mean0[1], model.var0[1]);
  return p1 / Math.max(1e-12, p1 + p0);
}

// 3. Logistic Regression (Iterative GD)
export interface LogisticState {
  w1: number;
  w2: number;
  b: number;
  lossHistory: number[];
}

export function stepLogisticGD(pts: DataPoint2D[], state: LogisticState, lr = 0.35, reg = 0.01, steps = 1): LogisticState {
  let { w1, w2, b } = state;
  const lossHistory = [...state.lossHistory];
  const n = Math.max(1, pts.length);

  for (let s = 0; s < steps; s++) {
    let gw1 = 0, gw2 = 0, gb = 0, loss = 0;
    for (const p of pts) {
      const z = w1 * p.x + w2 * p.y + b;
      const prob = 1 / (1 + Math.exp(-Math.max(-20, Math.min(20, z))));
      const err = prob - p.label;
      gw1 += err * p.x;
      gw2 += err * p.y;
      gb += err;
      loss += -(p.label * Math.log(Math.max(1e-7, prob)) + (1 - p.label) * Math.log(Math.max(1e-7, 1 - prob)));
    }
    w1 -= lr * (gw1 / n + reg * w1);
    w2 -= lr * (gw2 / n + reg * w2);
    b -= lr * (gb / n);
    lossHistory.push(loss / n + 0.5 * reg * (w1 * w1 + w2 * w2));
  }
  return { w1, w2, b, lossHistory: lossHistory.slice(-60) };
}

export function predictLogistic(state: LogisticState, x: number, y: number): number {
  const z = state.w1 * x + state.w2 * y + state.b;
  return 1 / (1 + Math.exp(-Math.max(-20, Math.min(20, z))));
}

// 4. Polynomial OLS Gradient Descent
export interface PolyRegressionState {
  weights: number[]; // length degree + 1
  lossHistory: number[];
}

export function initPolyRegression(degree: number): PolyRegressionState {
  return { weights: new Array(degree + 1).fill(0), lossHistory: [] };
}

export function stepPolyRegressionGD(
  pts: DataPoint2D[],
  state: PolyRegressionState,
  degree: number,
  lr = 0.25,
  reg = 0.02,
  steps = 1
): PolyRegressionState {
  const w = [...state.weights];
  while (w.length < degree + 1) w.push(0);
  if (w.length > degree + 1) w.length = degree + 1;

  const lossHistory = [...state.lossHistory];
  const n = Math.max(1, pts.length);

  for (let s = 0; s < steps; s++) {
    const grads = new Array(degree + 1).fill(0);
    let mse = 0;
    for (const p of pts) {
      let pred = 0;
      let xp = 1;
      for (let d = 0; d <= degree; d++) {
        pred += w[d] * xp;
        xp *= p.x;
      }
      const err = pred - p.y;
      mse += err * err;
      xp = 1;
      for (let d = 0; d <= degree; d++) {
        grads[d] += (2 / n) * err * xp;
        xp *= p.x;
      }
    }
    for (let d = 0; d <= degree; d++) {
      const regTerm = d === 0 ? 0 : reg * w[d];
      w[d] -= lr * (grads[d] + regTerm);
    }
    lossHistory.push(mse / n);
  }
  return { weights: w, lossHistory: lossHistory.slice(-60) };
}

export function predictPoly(weights: number[], x: number): number {
  let y = 0;
  let xp = 1;
  for (let d = 0; d < weights.length; d++) {
    y += weights[d] * xp;
    xp *= x;
  }
  return y;
}

// 5. Linear SVM (Primal Hinge Loss GD)
export interface LinearSVMState {
  w1: number;
  w2: number;
  b: number;
  lossHistory: number[];
}

export function stepLinearSVM(pts: DataPoint2D[], state: LinearSVMState, C = 1.5, lr = 0.12, steps = 1): LinearSVMState {
  let { w1, w2, b } = state;
  const lossHistory = [...state.lossHistory];
  const n = Math.max(1, pts.length);

  for (let s = 0; s < steps; s++) {
    let gw1 = w1, gw2 = w2, gb = 0, hingeSum = 0;
    for (const p of pts) {
      const yi = p.label === 1 ? 1 : -1;
      const margin = yi * (w1 * p.x + w2 * p.y + b);
      if (margin < 1) {
        hingeSum += 1 - margin;
        gw1 -= (C / n) * yi * p.x;
        gw2 -= (C / n) * yi * p.y;
        gb -= (C / n) * yi;
      }
    }
    w1 -= lr * gw1;
    w2 -= lr * gw2;
    b -= lr * gb;
    lossHistory.push(0.5 * (w1 * w1 + w2 * w2) + (C / n) * hingeSum);
  }
  return { w1, w2, b, lossHistory: lossHistory.slice(-60) };
}

// 6. RBF Kernel SVM (Dual Coordinate Ascent / SMO-style solver)
export interface RBFSVMModel {
  alphas: number[]; // signed: yi * alpha_i
  b: number;
  gamma: number;
  pts: DataPoint2D[];
  lossHistory: number[];
}

export function fitRBFSVM(pts: DataPoint2D[], C = 2.0, gamma = 2.0, iters = 35): RBFSVMModel {
  const n = pts.length;
  const alphas = new Array(n).fill(0);
  let b = 0;
  const lossHistory: number[] = [];
  if (n === 0) return { alphas, b, gamma, pts, lossHistory };

  const kernel = (i: number, j: number) => {
    const dx = pts[i].x - pts[j].x;
    const dy = pts[i].y - pts[j].y;
    return Math.exp(-gamma * (dx * dx + dy * dy));
  };

  for (let it = 0; it < iters; it++) {
    let hingeErr = 0;
    for (let i = 0; i < n; i++) {
      const yi = pts[i].label === 1 ? 1 : -1;
      let f = b;
      for (let j = 0; j < n; j++) {
        if (alphas[j] !== 0) {
          f += alphas[j] * kernel(i, j);
        }
      }
      const margin = yi * f;
      if (margin < 1) {
        hingeErr += 1 - margin;
        const rawA = Math.abs(alphas[i]) + 0.14 * (1 - margin);
        const clamped = Math.min(C, Math.max(0, rawA));
        alphas[i] = yi * clamped;
        b += 0.02 * yi * (1 - margin);
      } else {
        const decayed = Math.max(0, Math.abs(alphas[i]) * 0.985);
        alphas[i] = yi * decayed;
      }
    }
    lossHistory.push(hingeErr / n);
  }
  return { alphas, b, gamma, pts, lossHistory };
}

export function predictRBFScore(model: RBFSVMModel, x: number, y: number): number {
  let sum = model.b;
  for (let i = 0; i < model.pts.length; i++) {
    if (Math.abs(model.alphas[i]) < 1e-4) continue;
    const dx = model.pts[i].x - x;
    const dy = model.pts[i].y - y;
    sum += model.alphas[i] * Math.exp(-model.gamma * (dx * dx + dy * dy));
  }
  return sum;
}

// 7. CART Decision Tree (Recursive Gini Impurity)
export interface TreeNode {
  feature?: 'x' | 'y';
  threshold?: number;
  left?: TreeNode;
  right?: TreeNode;
  prob: number;
  samples: number;
  gini: number;
}

function giniImpurity(pts: DataPoint2D[]): number {
  if (pts.length === 0) return 0;
  const p1 = pts.filter((p) => p.label === 1).length / pts.length;
  const p0 = 1 - p1;
  return 1 - (p1 * p1 + p0 * p0);
}

export function fitDecisionTree(pts: DataPoint2D[], maxDepth = 4, minLeaf = 3, rng?: () => number, featureSubsample = false): TreeNode {
  const build = (subset: DataPoint2D[], depth: number): TreeNode => {
    const p1 = subset.length > 0 ? subset.filter((p) => p.label === 1).length / subset.length : 0.5;
    const g = giniImpurity(subset);
    if (depth >= maxDepth || subset.length < minLeaf * 2 || g < 1e-4) {
      return { prob: p1, samples: subset.length, gini: g };
    }

    let bestGain = 0;
    let bestFeat: 'x' | 'y' = 'x';
    let bestThresh = 0;
    let bestLeft: DataPoint2D[] = [];
    let bestRight: DataPoint2D[] = [];

    const features: ('x' | 'y')[] = featureSubsample && rng ? [rng() < 0.5 ? 'x' : 'y'] : ['x', 'y'];

    for (const feat of features) {
      const vals = Array.from(new Set(subset.map((p) => p[feat]))).sort((a, b) => a - b);
      for (let i = 0; i < vals.length - 1; i++) {
        const thresh = 0.5 * (vals[i] + vals[i + 1]);
        const left = subset.filter((p) => p[feat] <= thresh);
        const right = subset.filter((p) => p[feat] > thresh);
        if (left.length < minLeaf || right.length < minLeaf) continue;
        const weightedGini = (left.length * giniImpurity(left) + right.length * giniImpurity(right)) / subset.length;
        const gain = g - weightedGini;
        if (gain > bestGain) {
          bestGain = gain;
          bestFeat = feat;
          bestThresh = thresh;
          bestLeft = left;
          bestRight = right;
        }
      }
    }

    if (bestGain <= 1e-5) {
      return { prob: p1, samples: subset.length, gini: g };
    }

    return {
      feature: bestFeat,
      threshold: bestThresh,
      left: build(bestLeft, depth + 1),
      right: build(bestRight, depth + 1),
      prob: p1,
      samples: subset.length,
      gini: g
    };
  };
  return build(pts, 0);
}

export function predictTree(node: TreeNode, x: number, y: number): number {
  let cur = node;
  while (cur.feature !== undefined && cur.threshold !== undefined && cur.left && cur.right) {
    const val = cur.feature === 'x' ? x : y;
    cur = val <= cur.threshold ? cur.left : cur.right;
  }
  return cur.prob;
}

export function collectTreeSplits(node: TreeNode, xMin = -1.25, xMax = 1.25, yMin = -1.25, yMax = 1.25): Array<{
  x1: number; y1: number; x2: number; y2: number;
}> {
  const segs: Array<{ x1: number; y1: number; x2: number; y2: number }> = [];
  const walk = (n: TreeNode, xmin: number, xmax: number, ymin: number, ymax: number) => {
    if (!n.feature || n.threshold === undefined || !n.left || !n.right) return;
    if (n.feature === 'x') {
      segs.push({ x1: n.threshold, y1: ymin, x2: n.threshold, y2: ymax });
      walk(n.left, xmin, n.threshold, ymin, ymax);
      walk(n.right, n.threshold, xmax, ymin, ymax);
    } else {
      segs.push({ x1: xmin, y1: n.threshold, x2: xmax, y2: n.threshold });
      walk(n.left, xmin, xmax, ymin, n.threshold);
      walk(n.right, xmin, xmax, n.threshold, ymax);
    }
  };
  walk(node, xMin, xMax, yMin, yMax);
  return segs;
}

// 8. Random Forest
export interface RandomForestModel {
  trees: TreeNode[];
  oobAccuracy: number;
}

export function fitRandomForest(pts: DataPoint2D[], nTrees = 18, maxDepth = 4, seed = 42): RandomForestModel {
  const rng = mulberry32(seed);
  const trees: TreeNode[] = [];
  const oobVotes: number[][] = pts.map(() => [0, 0]);

  for (let b = 0; b < nTrees; b++) {
    const inBag = new Set<number>();
    const boot: DataPoint2D[] = [];
    for (let i = 0; i < pts.length; i++) {
      const idx = Math.floor(rng() * pts.length);
      inBag.add(idx);
      boot.push(pts[idx]);
    }
    const tree = fitDecisionTree(boot, maxDepth, 2, rng, true);
    trees.push(tree);
    for (let i = 0; i < pts.length; i++) {
      if (!inBag.has(i)) {
        const pred = predictTree(tree, pts[i].x, pts[i].y) >= 0.5 ? 1 : 0;
        oobVotes[i][pred]++;
      }
    }
  }

  let oobTotal = 0, oobRight = 0;
  for (let i = 0; i < pts.length; i++) {
    const v0 = oobVotes[i][0], v1 = oobVotes[i][1];
    if (v0 + v1 > 0) {
      oobTotal++;
      if ((v1 >= v0 ? 1 : 0) === pts[i].label) oobRight++;
    }
  }
  return { trees, oobAccuracy: oobTotal > 0 ? oobRight / oobTotal : 0.9 };
}

export function predictRandomForest(rf: RandomForestModel, x: number, y: number): number {
  if (rf.trees.length === 0) return 0.5;
  let sum = 0;
  for (const t of rf.trees) sum += predictTree(t, x, y);
  return sum / rf.trees.length;
}

// 9. PCA (Exact 2D Covariance Eigen-Decomposition)
export interface PCAResult {
  mean: [number, number];
  lambda1: number;
  lambda2: number;
  v1: [number, number];
  v2: [number, number];
  explainedRatio1: number;
  projections: Array<{ orig: [number, number]; proj: [number, number] }>;
}

export function computePCA2D(pts: DataPoint2D[]): PCAResult {
  if (pts.length < 2) {
    return { mean: [0, 0], lambda1: 1, lambda2: 0.2, v1: [1, 0], v2: [0, 1], explainedRatio1: 0.83, projections: [] };
  }
  const mx = pts.reduce((s, p) => s + p.x, 0) / pts.length;
  const my = pts.reduce((s, p) => s + p.y, 0) / pts.length;

  let cxx = 0, cxy = 0, cyy = 0;
  for (const p of pts) {
    const dx = p.x - mx, dy = p.y - my;
    cxx += dx * dx;
    cxy += dx * dy;
    cyy += dy * dy;
  }
  cxx /= pts.length;
  cxy /= pts.length;
  cyy /= pts.length;

  const tr = cxx + cyy;
  const det = cxx * cyy - cxy * cxy;
  const disc = Math.sqrt(Math.max(0, tr * tr - 4 * det));
  const l1 = 0.5 * (tr + disc);
  const l2 = Math.max(0, 0.5 * (tr - disc));

  let v1: [number, number] = [1, 0];
  if (Math.abs(cxy) > 1e-8) {
    const len = Math.hypot(l1 - cyy, cxy);
    v1 = [(l1 - cyy) / len, cxy / len];
  } else if (cyy > cxx) {
    v1 = [0, 1];
  }
  const v2: [number, number] = [-v1[1], v1[0]];

  const projections = pts.map((p) => {
    const dx = p.x - mx, dy = p.y - my;
    const projLen = dx * v1[0] + dy * v1[1];
    return {
      orig: [p.x, p.y] as [number, number],
      proj: [mx + projLen * v1[0], my + projLen * v1[1]] as [number, number]
    };
  });

  return {
    mean: [mx, my],
    lambda1: l1,
    lambda2: l2,
    v1,
    v2,
    explainedRatio1: l1 + l2 > 1e-9 ? l1 / (l1 + l2) : 1,
    projections
  };
}

// 10. k-Means (Step-by-step Lloyd's Algorithm + Silhouette)
export interface KMeansState {
  centroids: Array<[number, number]>;
  trails: Array<Array<[number, number]>>;
  assignments: number[];
  inertiaHistory: number[];
  silhouette: number;
}

export function initKMeans(pts: DataPoint2D[], k: number, seed = 42): KMeansState {
  const rng = mulberry32(seed);
  const centroids: Array<[number, number]> = [];
  if (pts.length > 0) {
    // k-Means++ style spread initialization
    const first = pts[Math.floor(rng() * pts.length)];
    centroids.push([first.x, first.y]);
    while (centroids.length < k) {
      const dists = pts.map((p) => {
        let best = Infinity;
        for (const c of centroids) {
          const d = (p.x - c[0]) ** 2 + (p.y - c[1]) ** 2;
          if (d < best) best = d;
        }
        return best;
      });
      const sum = dists.reduce((a, b) => a + b, 0) || 1;
      let target = rng() * sum;
      let chosen = pts[0];
      for (let i = 0; i < pts.length; i++) {
        target -= dists[i];
        if (target <= 0) {
          chosen = pts[i];
          break;
        }
      }
      centroids.push([chosen.x, chosen.y]);
    }
  }
  const trails = centroids.map((c) => [[c[0], c[1]] as [number, number]]);
  const state: KMeansState = { centroids, trails, assignments: new Array(pts.length).fill(0), inertiaHistory: [], silhouette: 0 };
  return assignAndScoreKMeans(pts, state);
}

function assignAndScoreKMeans(pts: DataPoint2D[], state: KMeansState): KMeansState {
  const k = state.centroids.length;
  let wcss = 0;
  const assignments = pts.map((p) => {
    let bestC = 0, bestD = Infinity;
    for (let c = 0; c < k; c++) {
      const d = (p.x - state.centroids[c][0]) ** 2 + (p.y - state.centroids[c][1]) ** 2;
      if (d < bestD) {
        bestD = d;
        bestC = c;
      }
    }
    wcss += bestD;
    return bestC;
  });

  // Silhouette score
  let silSum = 0;
  for (let i = 0; i < pts.length; i++) {
    const ci = assignments[i];
    let aSum = 0, aCnt = 0;
    const bSums = new Array(k).fill(0);
    const bCnts = new Array(k).fill(0);
    for (let j = 0; j < pts.length; j++) {
      if (i === j) continue;
      const d = Math.hypot(pts[i].x - pts[j].x, pts[i].y - pts[j].y);
      const cj = assignments[j];
      if (cj === ci) {
        aSum += d;
        aCnt++;
      } else {
        bSums[cj] += d;
        bCnts[cj]++;
      }
    }
    const a = aCnt > 0 ? aSum / aCnt : 0;
    let b = Infinity;
    for (let c = 0; c < k; c++) {
      if (c !== ci && bCnts[c] > 0) b = Math.min(b, bSums[c] / bCnts[c]);
    }
    if (!Number.isFinite(b)) b = a;
    const denom = Math.max(a, b);
    silSum += denom > 1e-9 ? (b - a) / denom : 0;
  }

  return {
    ...state,
    assignments,
    inertiaHistory: [...state.inertiaHistory, wcss].slice(-40),
    silhouette: pts.length > 0 ? silSum / pts.length : 0
  };
}

export function stepKMeans(pts: DataPoint2D[], state: KMeansState): KMeansState {
  const k = state.centroids.length;
  const sums = Array.from({ length: k }, () => [0, 0, 0]);
  for (let i = 0; i < pts.length; i++) {
    const c = state.assignments[i];
    sums[c][0] += pts[i].x;
    sums[c][1] += pts[i].y;
    sums[c][2]++;
  }
  const nextCentroids = state.centroids.map((old, c) =>
    sums[c][2] > 0 ? ([sums[c][0] / sums[c][2], sums[c][1] / sums[c][2]] as [number, number]) : old
  );
  const nextTrails = state.trails.map((tr, c) => [...tr, nextCentroids[c]].slice(-15));
  return assignAndScoreKMeans(pts, { ...state, centroids: nextCentroids, trails: nextTrails });
}

// 11. 3D Swiss Roll Geodesic Graph (Isomap shortest path vs Euclidean distance)
export function computeManifoldGeodesic(pts: Point3D[], kNeighbors: number): {
  edges: Array<[number, number]>;
  path: number[];
  geodesicDist: number;
  euclideanDist: number;
  startIdx: number;
  endIdx: number;
} {
  const n = pts.length;
  if (n < 4) return { edges: [], path: [], geodesicDist: 0, euclideanDist: 0, startIdx: 0, endIdx: 0 };

  const adj: Array<Array<{ to: number; w: number }>> = Array.from({ length: n }, () => []);
  const edgeSet = new Set<string>();
  const edges: Array<[number, number]> = [];

  for (let i = 0; i < n; i++) {
    const dists: Array<{ j: number; d: number }> = [];
    for (let j = 0; j < n; j++) {
      if (i === j) continue;
      const d = Math.hypot(pts[i].x - pts[j].x, pts[i].y - pts[j].y, pts[i].z - pts[j].z);
      dists.push({ j, d });
    }
    dists.sort((a, b) => a.d - b.d);
    for (let m = 0; m < Math.min(kNeighbors, dists.length); m++) {
      const { j, d } = dists[m];
      adj[i].push({ to: j, w: d });
      adj[j].push({ to: i, w: d });
      const key = i < j ? `${i}-${j}` : `${j}-${i}`;
      if (!edgeSet.has(key)) {
        edgeSet.add(key);
        edges.push([i, j]);
      }
    }
  }

  const startIdx = Math.floor(n * 0.12);
  const endIdx = Math.floor(n * 0.86);
  const dist = new Array(n).fill(Infinity);
  const prev = new Array(n).fill(-1);
  const visited = new Array(n).fill(false);
  dist[startIdx] = 0;

  for (let step = 0; step < n; step++) {
    let u = -1;
    for (let i = 0; i < n; i++) {
      if (!visited[i] && (u === -1 || dist[i] < dist[u])) u = i;
    }
    if (u === -1 || dist[u] === Infinity || u === endIdx) break;
    visited[u] = true;
    for (const e of adj[u]) {
      if (dist[u] + e.w < dist[e.to]) {
        dist[e.to] = dist[u] + e.w;
        prev[e.to] = u;
      }
    }
  }

  const path: number[] = [];
  if (dist[endIdx] < Infinity) {
    let cur = endIdx;
    while (cur !== -1) {
      path.push(cur);
      cur = prev[cur];
    }
    path.reverse();
  }

  const euclideanDist = Math.hypot(
    pts[startIdx].x - pts[endIdx].x,
    pts[startIdx].y - pts[endIdx].y,
    pts[startIdx].z - pts[endIdx].z
  );

  return {
    edges,
    path,
    geodesicDist: dist[endIdx] < Infinity ? dist[endIdx] : euclideanDist,
    euclideanDist,
    startIdx,
    endIdx
  };
}

export const SOLVER_LABELS: Record<SolverKey, string> = {
  ols: 'OLS & Polynomial Gradient Descent',
  logistic: 'Logistic Regression & Thresholding',
  knn: 'k-Nearest Neighbors (Voronoi Voting)',
  naive_bayes: 'Gaussian Naive Bayes',
  svm_linear: 'Linear SVM (Maximum Margin)',
  svm_rbf: 'RBF Kernel SVM (3D Radial Lift)',
  decision_tree: 'Decision Tree (CART Gini Splits)',
  random_forest: 'Random Forest (Bagged OOB Ensemble)',
  pca: 'Principal Component Analysis (PCA)',
  kmeans: 'k-Means Clustering (Lloyd + Silhouette)',
  manifold: '3D Swiss Roll & Isomap Geodesic Graph',
  nms: 'Face/Object Detection & NMS IoU'
};

export function splitTrainTest2D(
  pts: DataPoint2D[],
  trainRatio = 0.75,
  seed = 42
): { train: DataPoint2D[]; test: DataPoint2D[] } {
  if (pts.length < 4) return { train: pts, test: [] };
  const rng = mulberry32(seed + 101);
  const indexed = pts.map((p, idx) => ({ p, r: rng(), idx })).sort((a, b) => a.r - b.r);
  const cut = Math.max(2, Math.min(pts.length - 1, Math.round(pts.length * trainRatio)));
  return {
    train: indexed.slice(0, cut).map((item) => item.p),
    test: indexed.slice(cut).map((item) => item.p)
  };
}

export function parseCsvDataset2D(raw: string): DataPoint2D[] {
  const lines = raw
    .split(/\r?\n/)
    .map((l) => l.trim())
    .filter(Boolean);
  const pts: DataPoint2D[] = [];
  for (const line of lines) {
    const parts = line.split(/[,\t; ]+/).filter(Boolean);
    if (parts.length < 2) continue;
    const x = parseFloat(parts[0]);
    const y = parseFloat(parts[1]);
    if (Number.isNaN(x) || Number.isNaN(y)) continue;
    const lbl = parts.length >= 3 ? (parseFloat(parts[2]) >= 0.5 ? 1 : 0) : x + y >= 0 ? 1 : 0;
    pts.push({
      x: Math.max(-1.25, Math.min(1.25, x)),
      y: Math.max(-1.25, Math.min(1.25, y)),
      label: lbl
    });
  }
  return pts;
}

export function formatTreeRules(node: TreeNode, maxLines = 7): string[] {
  const lines: string[] = [];
  const walk = (n: TreeNode, depth: number, prefix: string) => {
    if (lines.length >= maxLines) return;
    if (!n.feature || n.threshold === undefined || !n.left || !n.right) {
      lines.push(`${prefix}Leaf → P(1)=${n.prob.toFixed(2)} (n=${n.samples}, Gini=${n.gini.toFixed(2)})`);
      return;
    }
    const sym = n.feature === 'x' ? 'x₁' : 'x₂';
    lines.push(`${prefix}${sym} ≤ ${n.threshold.toFixed(2)} ? (n=${n.samples}, Gini=${n.gini.toFixed(2)})`);
    walk(n.left, depth + 1, `${prefix}  `);
    walk(n.right, depth + 1, `${prefix}  `);
  };
  walk(node, 0, '');
  return lines;
}

export interface ComplexityPoint {
  paramLabel: string;
  trainScore: number;
  testScore: number;
}

export function computeBiasVarianceSweep(
  kind: 'tree_depth' | 'knn_k' | 'poly_degree',
  noise = 0.22,
  seed = 42
): ComplexityPoint[] {
  const pts = generateDataset2D(kind === 'poly_degree' ? 'regression' : 'moons', seed, 120, noise);
  const { train, test } = splitTrainTest2D(pts, 0.7, seed);
  const out: ComplexityPoint[] = [];

  if (kind === 'tree_depth') {
    for (let d = 1; d <= 7; d++) {
      const tree = fitDecisionTree(train, d, 2);
      const trAcc = evaluateConfusion(train, (x, y) => predictTree(tree, x, y)).accuracy;
      const teAcc = evaluateConfusion(test, (x, y) => predictTree(tree, x, y)).accuracy;
      out.push({ paramLabel: `d=${d}`, trainScore: trAcc, testScore: teAcc });
    }
  } else if (kind === 'knn_k') {
    for (const k of [1, 3, 5, 9, 13, 19, 25]) {
      const trAcc = evaluateConfusion(train, (x, y) => predictKNN(train, x, y, k).prob).accuracy;
      const teAcc = evaluateConfusion(test, (x, y) => predictKNN(train, x, y, k).prob).accuracy;
      out.push({ paramLabel: `k=${k}`, trainScore: trAcc, testScore: teAcc });
    }
  } else {
    const r2For = (subset: DataPoint2D[], w: number[]) => {
      const ym = subset.reduce((s, p) => s + p.y, 0) / Math.max(1, subset.length);
      let res = 0, tot = 0;
      for (const p of subset) {
        const pred = predictPoly(w, p.x);
        res += (p.y - pred) ** 2;
        tot += (p.y - ym) ** 2;
      }
      return tot > 1e-9 ? Math.max(0, Math.min(1, 1 - res / tot)) : 0;
    };
    for (let deg = 1; deg <= 7; deg++) {
      const st = stepPolyRegressionGD(train, initPolyRegression(deg), deg, 0.22, 0.002, 85);
      out.push({ paramLabel: `deg=${deg}`, trainScore: r2For(train, st.weights), testScore: r2For(test, st.weights) });
    }
  }
  return out;
}

export function getTopNeighbors2D(
  pts: DataPoint2D[],
  qx: number,
  qy: number,
  k: number,
  metric: 'l2' | 'l1' = 'l2'
): Array<{ pt: DataPoint2D; dist: number }> {
  return pts
    .map((pt) => ({
      pt,
      dist: metric === 'l2' ? Math.hypot(pt.x - qx, pt.y - qy) : Math.abs(pt.x - qx) + Math.abs(pt.y - qy)
    }))
    .sort((a, b) => a.dist - b.dist)
    .slice(0, Math.min(k, pts.length));
}

export function getTopSupportVectors2D(
  model: RBFSVMModel,
  qx: number,
  qy: number,
  limit = 6
): Array<{ pt: DataPoint2D; contrib: number; kernelVal: number }> {
  const ranked: Array<{ pt: DataPoint2D; contrib: number; kernelVal: number }> = [];
  for (let i = 0; i < model.pts.length; i++) {
    const a = model.alphas[i];
    if (Math.abs(a) < 0.05) continue;
    const dx = model.pts[i].x - qx;
    const dy = model.pts[i].y - qy;
    const kVal = Math.exp(-model.gamma * (dx * dx + dy * dy));
    ranked.push({
      pt: model.pts[i],
      contrib: a * kVal,
      kernelVal: kVal
    });
  }
  return ranked.sort((a, b) => Math.abs(b.contrib) - Math.abs(a.contrib)).slice(0, limit);
}

export interface KFoldBenchmarkRow {
  solverKey: SolverKey;
  algorithm: string;
  meanValAcc: number;
  stdValAcc: number;
  meanTrainAcc: number;
  genGap: number;
  meanF1: number;
  foldAccs: number[];
  runtimeMs: number;
}

export function runKFoldBenchmark(
  preset: 'moons' | 'circles' | 'linear' | 'blobs',
  folds = 5,
  nSamples = 140,
  noise = 0.22,
  seed = 42
): KFoldBenchmarkRow[] {
  const pts = generateDataset2D(preset, seed, nSamples, noise);
  const rng = mulberry32(seed + 777);

  // Stratified fold partitioning (preserve class proportions across all K folds)
  const c0 = pts.filter((p) => p.label === 0).map((p) => ({ p, r: rng() })).sort((a, b) => a.r - b.r).map((x) => x.p);
  const c1 = pts.filter((p) => p.label === 1).map((p) => ({ p, r: rng() })).sort((a, b) => a.r - b.r).map((x) => x.p);
  const foldBuckets: DataPoint2D[][] = Array.from({ length: folds }, () => []);
  c0.forEach((p, idx) => foldBuckets[idx % folds].push(p));
  c1.forEach((p, idx) => foldBuckets[idx % folds].push(p));

  const specs: Array<{
    solverKey: SolverKey;
    algorithm: string;
    trainEval: (tr: DataPoint2D[], va: DataPoint2D[], fIdx: number) => { trAcc: number; vaAcc: number; f1: number };
  }> = [
    {
      solverKey: 'svm_rbf',
      algorithm: 'SVM (RBF Kernel, C=2.0, γ=2.2)',
      trainEval: (tr, va) => {
        const m = fitRBFSVM(tr, 2.0, 2.2, 24);
        const pred = (x: number, y: number) => 1 / (1 + Math.exp(-2.2 * predictRBFScore(m, x, y)));
        const trC = evaluateConfusion(tr, pred);
        const vaC = evaluateConfusion(va, pred);
        return { trAcc: trC.accuracy, vaAcc: vaC.accuracy, f1: vaC.f1 };
      }
    },
    {
      solverKey: 'random_forest',
      algorithm: 'Random Forest (15 bagged trees)',
      trainEval: (tr, va, fIdx) => {
        const m = fitRandomForest(tr, 15, 4, seed + fIdx * 13);
        const pred = (x: number, y: number) => predictRandomForest(m, x, y);
        const trC = evaluateConfusion(tr, pred);
        const vaC = evaluateConfusion(va, pred);
        return { trAcc: trC.accuracy, vaAcc: vaC.accuracy, f1: vaC.f1 };
      }
    },
    {
      solverKey: 'knn',
      algorithm: 'k-Nearest Neighbors (k=5, L2)',
      trainEval: (tr, va) => {
        const pred = (x: number, y: number) => predictKNN(tr, x, y, 5, 'l2').prob;
        const trC = evaluateConfusion(tr, pred);
        const vaC = evaluateConfusion(va, pred);
        return { trAcc: trC.accuracy, vaAcc: vaC.accuracy, f1: vaC.f1 };
      }
    },
    {
      solverKey: 'decision_tree',
      algorithm: 'Decision Tree (CART, depth=4)',
      trainEval: (tr, va) => {
        const m = fitDecisionTree(tr, 4, 3);
        const pred = (x: number, y: number) => predictTree(m, x, y);
        const trC = evaluateConfusion(tr, pred);
        const vaC = evaluateConfusion(va, pred);
        return { trAcc: trC.accuracy, vaAcc: vaC.accuracy, f1: vaC.f1 };
      }
    },
    {
      solverKey: 'svm_linear',
      algorithm: 'Linear SVM (Primal Hinge, C=1.5)',
      trainEval: (tr, va) => {
        const m = stepLinearSVM(tr, { w1: 0.2, w2: 0.2, b: 0, lossHistory: [] }, 1.5, 0.14, 30);
        const pred = (x: number, y: number) => 1 / (1 + Math.exp(-2.2 * (m.w1 * x + m.w2 * y + m.b)));
        const trC = evaluateConfusion(tr, pred);
        const vaC = evaluateConfusion(va, pred);
        return { trAcc: trC.accuracy, vaAcc: vaC.accuracy, f1: vaC.f1 };
      }
    },
    {
      solverKey: 'logistic',
      algorithm: 'Logistic Regression (L2 GD)',
      trainEval: (tr, va) => {
        const m = stepLogisticGD(tr, { w1: 0.2, w2: 0.2, b: 0, lossHistory: [] }, 0.35, 0.01, 35);
        const pred = (x: number, y: number) => predictLogistic(m, x, y);
        const trC = evaluateConfusion(tr, pred);
        const vaC = evaluateConfusion(va, pred);
        return { trAcc: trC.accuracy, vaAcc: vaC.accuracy, f1: vaC.f1 };
      }
    },
    {
      solverKey: 'naive_bayes',
      algorithm: 'Gaussian Naive Bayes (Diagonal)',
      trainEval: (tr, va) => {
        const m = fitGaussianNB(tr);
        const pred = (x: number, y: number) => predictGaussianNB(m, x, y);
        const trC = evaluateConfusion(tr, pred);
        const vaC = evaluateConfusion(va, pred);
        return { trAcc: trC.accuracy, vaAcc: vaC.accuracy, f1: vaC.f1 };
      }
    }
  ];

  const rows: KFoldBenchmarkRow[] = specs.map((spec) => {
    const t0 = performance.now();
    const foldAccs: number[] = [];
    let sumTr = 0;
    let sumVa = 0;
    let sumF1 = 0;

    for (let f = 0; f < folds; f++) {
      const va = foldBuckets[f];
      const tr: DataPoint2D[] = [];
      for (let j = 0; j < folds; j++) {
        if (j !== f) tr.push(...foldBuckets[j]);
      }
      const res = spec.trainEval(tr, va, f);
      foldAccs.push(res.vaAcc);
      sumTr += res.trAcc;
      sumVa += res.vaAcc;
      sumF1 += res.f1;
    }

    const runtimeMs = Math.max(0.1, performance.now() - t0);
    const meanValAcc = sumVa / folds;
    const meanTrainAcc = sumTr / folds;
    const variance = foldAccs.reduce((acc, v) => acc + (v - meanValAcc) ** 2, 0) / folds;
    return {
      solverKey: spec.solverKey,
      algorithm: spec.algorithm,
      meanValAcc,
      stdValAcc: Math.sqrt(variance),
      meanTrainAcc,
      genGap: meanTrainAcc - meanValAcc,
      meanF1: sumF1 / folds,
      foldAccs,
      runtimeMs
    };
  });

  return rows.sort((a, b) => b.meanValAcc - a.meanValAcc);
}

