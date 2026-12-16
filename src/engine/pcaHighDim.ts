export type HighDimDatasetKey = 'wine_chem' | 'bio_cancer' | 'telemetry_8d' | 'swiss_embed';

export interface HighDimDatasetMeta {
  key: HighDimDatasetKey;
  label: string;
  dimensions: number;
  samples: number;
  featureNames: string[];
  classLabels: [string, string, string];
  summary: string;
}

export interface PCASamplePoint {
  id: number;
  cls: 0 | 1 | 2;
  /** Normalized coordinates projected along PC1, PC2, PC3 in [-1.15, 1.15] */
  pc3: [number, number, number];
  /** Raw PC scores along top 3 principal axes */
  scores: [number, number, number];
  /** Top 3 original feature values for inspector hover tooltip */
  topValues: Array<{ name: string; value: number }>;
}

export interface FeatureLoading3D {
  name: string;
  vec: [number, number, number];
  norm3D: number;
}

export interface HighDimPCAResult {
  meta: HighDimDatasetMeta;
  eigenvalues: number[];
  explainedRatios: number[];
  cumulativeRatios: number[];
  points: PCASamplePoint[];
  loadings: FeatureLoading3D[];
  totalVariance: number;
}

export const HIGH_DIM_DATASETS: Record<HighDimDatasetKey, HighDimDatasetMeta> = {
  wine_chem: {
    key: 'wine_chem',
    label: 'Wine Chemistry (10D)',
    dimensions: 10,
    samples: 120,
    featureNames: [
      'Alcohol',
      'Malic Acid',
      'Ash',
      'Flavanoids',
      'Phenols',
      'Color Int.',
      'Hue',
      'Proline',
      'Magnesium',
      'OD280'
    ],
    classLabels: ['Cultivar A', 'Cultivar B', 'Cultivar C'],
    summary: 'Wide-scale disparity (Proline 400–1500 vs Hue 0.5–1.6) highlights StandardScaler impact.'
  },
  bio_cancer: {
    key: 'bio_cancer',
    label: 'Cell Morphology (10D)',
    dimensions: 10,
    featureNames: [
      'Radius',
      'Texture',
      'Perimeter',
      'Area',
      'Smoothness',
      'Compactness',
      'Concavity',
      'Symmetry',
      'Fractal Dim',
      'Concave Pts'
    ],
    samples: 120,
    classLabels: ['Benign', 'Borderline', 'Malignant'],
    summary: 'Collinear geometric descriptors (Radius, Perimeter, Area) compress tightly into PC1–PC2.'
  },
  telemetry_8d: {
    key: 'telemetry_8d',
    label: 'Robotics Telemetry (8D)',
    dimensions: 8,
    samples: 120,
    featureNames: [
      'Torque-X',
      'Torque-Y',
      'Gyro-Roll',
      'Gyro-Pitch',
      'Temp-Core',
      'Current-RMS',
      'Vibration',
      'Latency-ms'
    ],
    classLabels: ['Nominal', 'High-Load', 'Fault'],
    summary: 'Coupled electromechanical sensors across operational regimes and vibration harmonics.'
  },
  swiss_embed: {
    key: 'swiss_embed',
    label: '3D Helix + 5 Nuisance (8D)',
    dimensions: 8,
    samples: 120,
    featureNames: [
      'Helix-X',
      'Helix-Y',
      'Helix-Z',
      'Harmonic-1',
      'Harmonic-2',
      'Drift-A',
      'Drift-B',
      'Jitter'
    ],
    classLabels: ['Arc I', 'Arc II', 'Arc III'],
    summary: 'Intrinsic 3D helix embedded in 8D space; linear PCA keeps helix structure until noise overwhelms.'
  }
};

function mulberry32(seed: number) {
  let t = seed >>> 0;
  return () => {
    t += 0x6d2b79f5;
    let r = Math.imul(t ^ (t >>> 15), 1 | t);
    r ^= r + Math.imul(r ^ (r >>> 7), 61 | r);
    return ((r ^ (r >>> 14)) >>> 0) / 4294967296;
  };
}

function randNorm(rng: () => number): number {
  const u1 = Math.max(1e-7, rng());
  const u2 = rng();
  return Math.sqrt(-2 * Math.log(u1)) * Math.cos(2 * Math.PI * u2);
}

function generateRawMatrix(
  key: HighDimDatasetKey,
  noiseSigma: number,
  seed: number
): { matrix: number[][]; classes: Array<0 | 1 | 2> } {
  const meta = HIGH_DIM_DATASETS[key];
  const N = meta.samples;
  const D = meta.dimensions;
  const rng = mulberry32(seed + key.length * 131);
  const matrix: number[][] = [];
  const classes: Array<0 | 1 | 2> = [];

  for (let i = 0; i < N; i++) {
    const cls = (i % 3) as 0 | 1 | 2;
    classes.push(cls);

    // 3 latent semantic factors + per-feature noise
    const z1 = (cls - 1) * 1.45 + randNorm(rng) * (0.45 + noiseSigma * 0.45);
    const z2 = (cls === 1 ? 1.25 : -0.65) + randNorm(rng) * (0.45 + noiseSigma * 0.55);
    const z3 = Math.sin((i / N) * Math.PI * 2 + cls * 1.2) * 0.95 + randNorm(rng) * (0.35 + noiseSigma * 0.6);

    const row = new Array<number>(D);
    if (key === 'wine_chem') {
      row[0] = 13.0 + 0.65 * z1 - 0.25 * z2 + randNorm(rng) * noiseSigma * 0.5;
      row[1] = 2.3 - 0.55 * z1 + 0.65 * z2 + randNorm(rng) * noiseSigma * 0.6;
      row[2] = 2.36 + 0.14 * z2 + 0.12 * z3 + randNorm(rng) * noiseSigma * 0.25;
      row[3] = 2.1 + 0.72 * z1 + 0.28 * z3 + randNorm(rng) * noiseSigma * 0.45;
      row[4] = 2.3 + 0.58 * z1 + 0.20 * z2 + randNorm(rng) * noiseSigma * 0.4;
      row[5] = 5.0 - 0.45 * z1 + 1.35 * z2 + randNorm(rng) * noiseSigma * 0.9;
      row[6] = 0.96 + 0.16 * z1 - 0.12 * z2 + randNorm(rng) * noiseSigma * 0.15;
      // Deliberately huge unscaled Proline range to show StandardScaler contrast!
      row[7] = 740 + 260 * z1 - 80 * z2 + randNorm(rng) * noiseSigma * 140;
      row[8] = 99 + 11 * z1 + 8 * z3 + randNorm(rng) * noiseSigma * 9;
      row[9] = 2.6 + 0.55 * z1 + 0.22 * z3 + randNorm(rng) * noiseSigma * 0.35;
    } else if (key === 'bio_cancer') {
      const r = 14.0 + 3.1 * z1 + 0.6 * z2 + randNorm(rng) * noiseSigma * 1.1;
      row[0] = r;
      row[1] = 19.2 + 2.4 * z2 + 1.1 * z3 + randNorm(rng) * noiseSigma * 2.2;
      row[2] = r * 6.45 + randNorm(rng) * noiseSigma * 3.5;
      // Huge quadratic Area scale
      row[3] = r * r * 3.1 + randNorm(rng) * noiseSigma * 65;
      row[4] = 0.096 + 0.012 * z2 + 0.008 * z1 + randNorm(rng) * noiseSigma * 0.014;
      row[5] = 0.105 + 0.042 * z1 + 0.025 * z2 + randNorm(rng) * noiseSigma * 0.028;
      row[6] = 0.088 + 0.055 * z1 + 0.018 * z3 + randNorm(rng) * noiseSigma * 0.032;
      row[7] = 0.181 + 0.021 * z2 + 0.014 * z3 + randNorm(rng) * noiseSigma * 0.022;
      row[8] = 0.062 - 0.006 * z1 + 0.009 * z3 + randNorm(rng) * noiseSigma * 0.008;
      row[9] = 0.049 + 0.029 * z1 + 0.011 * z2 + randNorm(rng) * noiseSigma * 0.018;
    } else if (key === 'telemetry_8d') {
      row[0] = 12.0 + 3.2 * z1 + 1.1 * z3 + randNorm(rng) * noiseSigma * 1.8;
      row[1] = 9.5 + 2.5 * z1 - 1.4 * z2 + randNorm(rng) * noiseSigma * 1.6;
      row[2] = 0.8 + 1.4 * z2 + 0.9 * z3 + randNorm(rng) * noiseSigma * 0.95;
      row[3] = 0.5 - 1.2 * z2 + 1.1 * z3 + randNorm(rng) * noiseSigma * 0.95;
      row[4] = 52 + 8.5 * z1 + 4.2 * z2 + randNorm(rng) * noiseSigma * 5.2;
      row[5] = 4.2 + 1.3 * z1 + 0.4 * z2 + randNorm(rng) * noiseSigma * 0.7;
      row[6] = 28 + 14 * Math.abs(z2) + 7 * z3 + randNorm(rng) * noiseSigma * 8.0;
      row[7] = 18 + 6.5 * z2 + 5.0 * z1 + randNorm(rng) * noiseSigma * 4.0;
    } else {
      const t = (i / N) * Math.PI * 3.1;
      const hx = Math.cos(t) * (0.65 + 0.18 * cls);
      const hy = (i / N) * 2.2 - 1.1;
      const hz = Math.sin(t) * (0.65 + 0.18 * cls);
      row[0] = hx + randNorm(rng) * noiseSigma * 0.25;
      row[1] = hy + randNorm(rng) * noiseSigma * 0.25;
      row[2] = hz + randNorm(rng) * noiseSigma * 0.25;
      row[3] = 0.45 * hx + 0.35 * hz + randNorm(rng) * noiseSigma * 0.65;
      row[4] = -0.38 * hy + 0.28 * hx + randNorm(rng) * noiseSigma * 0.72;
      row[5] = randNorm(rng) * (0.25 + noiseSigma * 0.95);
      row[6] = randNorm(rng) * (0.25 + noiseSigma * 0.95);
      row[7] = randNorm(rng) * (0.22 + noiseSigma * 1.05);
    }

    matrix.push(row);
  }

  return { matrix, classes };
}

/**
 * Exact symmetric Jacobi eigenvalue solver for small D x D matrices (D <= 16).
 * Returns sorted descending eigenvalues and columns as eigenvectors.
 */
function jacobiEigenSymmetric(A: number[][]): { values: number[]; vectors: number[][] } {
  const n = A.length;
  const M = A.map((r) => [...r]);
  const V: number[][] = Array.from({ length: n }, (_, i) =>
    Array.from({ length: n }, (_, j) => (i === j ? 1 : 0))
  );

  const maxIter = 80 * n;
  for (let iter = 0; iter < maxIter; iter++) {
    let p = 0;
    let q = 1;
    let maxVal = 0;
    for (let i = 0; i < n; i++) {
      for (let j = i + 1; j < n; j++) {
        const val = Math.abs(M[i][j]);
        if (val > maxVal) {
          maxVal = val;
          p = i;
          q = j;
        }
      }
    }
    if (maxVal < 1e-10) break;

    const app = M[p][p];
    const aqq = M[q][q];
    const apq = M[p][q];
    const tau = (aqq - app) / (2 * apq);
    const t = tau >= 0 ? 1 / (tau + Math.sqrt(1 + tau * tau)) : -1 / (-tau + Math.sqrt(1 + tau * tau));
    const c = 1 / Math.sqrt(1 + t * t);
    const s = t * c;

    M[p][p] = app - t * apq;
    M[q][q] = aqq + t * apq;
    M[p][q] = 0;
    M[q][p] = 0;

    for (let k = 0; k < n; k++) {
      if (k !== p && k !== q) {
        const mkp = M[k][p];
        const mkq = M[k][q];
        M[k][p] = c * mkp - s * mkq;
        M[p][k] = M[k][p];
        M[k][q] = s * mkp + c * mkq;
        M[q][k] = M[k][q];
      }
    }

    for (let k = 0; k < n; k++) {
      const vkp = V[k][p];
      const vkq = V[k][q];
      V[k][p] = c * vkp - s * vkq;
      V[k][q] = s * vkp + c * vkq;
    }
  }

  const pairs = Array.from({ length: n }, (_, idx) => ({
    val: Math.max(0, M[idx][idx]),
    vec: V.map((row) => row[idx])
  })).sort((a, b) => b.val - a.val);

  // Enforce deterministic eigenvector sign convention (largest abs entry positive)
  for (const p of pairs) {
    let maxIdx = 0;
    for (let k = 1; k < n; k++) {
      if (Math.abs(p.vec[k]) > Math.abs(p.vec[maxIdx])) maxIdx = k;
    }
    if (p.vec[maxIdx] < 0) {
      p.vec = p.vec.map((x) => -x);
    }
  }

  return {
    values: pairs.map((p) => p.val),
    vectors: pairs.map((p) => p.vec)
  };
}

export function computeHighDimPCA(
  key: HighDimDatasetKey,
  standardize: boolean,
  noiseSigma: number,
  seed: number
): HighDimPCAResult {
  const meta = HIGH_DIM_DATASETS[key];
  const { matrix, classes } = generateRawMatrix(key, noiseSigma, seed);
  const N = matrix.length;
  const D = meta.dimensions;

  const means = new Array<number>(D).fill(0);
  for (let i = 0; i < N; i++) {
    for (let j = 0; j < D; j++) means[j] += matrix[i][j];
  }
  for (let j = 0; j < D; j++) means[j] /= N;

  const stds = new Array<number>(D).fill(1);
  if (standardize) {
    for (let j = 0; j < D; j++) {
      let varSum = 0;
      for (let i = 0; i < N; i++) {
        const diff = matrix[i][j] - means[j];
        varSum += diff * diff;
      }
      stds[j] = Math.max(1e-6, Math.sqrt(varSum / Math.max(1, N - 1)));
    }
  }

  // Centered (and optionally standardized) design matrix X
  const X = matrix.map((row) => row.map((v, j) => (v - means[j]) / stds[j]));

  // Covariance / Correlation matrix (D x D)
  const cov = Array.from({ length: D }, () => new Array<number>(D).fill(0));
  for (let i = 0; i < N; i++) {
    const xr = X[i];
    for (let a = 0; a < D; a++) {
      for (let b = a; b < D; b++) {
        cov[a][b] += xr[a] * xr[b];
      }
    }
  }
  const denom = Math.max(1, N - 1);
  for (let a = 0; a < D; a++) {
    for (let b = a; b < D; b++) {
      cov[a][b] /= denom;
      cov[b][a] = cov[a][b];
    }
  }

  const { values, vectors } = jacobiEigenSymmetric(cov);
  const totalVariance = Math.max(1e-8, values.reduce((s, v) => s + v, 0));
  const explainedRatios = values.map((v) => v / totalVariance);
  const cumulativeRatios: number[] = [];
  let acc = 0;
  for (const r of explainedRatios) {
    acc += r;
    cumulativeRatios.push(Math.min(1, acc));
  }

  const v1 = vectors[0] || new Array<number>(D).fill(0);
  const v2 = vectors[1] || new Array<number>(D).fill(0);
  const v3 = vectors[2] || new Array<number>(D).fill(0);

  const rawScores = X.map((xr) => {
    let s1 = 0;
    let s2 = 0;
    let s3 = 0;
    for (let j = 0; j < D; j++) {
      s1 += xr[j] * v1[j];
      s2 += xr[j] * v2[j];
      s3 += xr[j] * v3[j];
    }
    return [s1, s2, s3] as [number, number, number];
  });

  // Normalize 3D viewport coordinates uniformly across axes so aspect ratios preserve real eigenvalue variance
  let maxRadius = 1e-6;
  for (const [s1, s2, s3] of rawScores) {
    maxRadius = Math.max(maxRadius, Math.abs(s1), Math.abs(s2), Math.abs(s3));
  }
  const normScale = 1.08 / maxRadius;

  const points: PCASamplePoint[] = rawScores.map((sc, idx) => ({
    id: idx + 1,
    cls: classes[idx],
    pc3: [sc[0] * normScale, sc[1] * normScale, sc[2] * normScale],
    scores: sc,
    topValues: [0, 1, 2].map((fIdx) => ({
      name: meta.featureNames[fIdx],
      value: matrix[idx][fIdx]
    }))
  }));

  // Top 3D feature loadings (how original basis vectors map onto PC1, PC2, PC3)
  const loadings: FeatureLoading3D[] = meta.featureNames
    .map((name, fIdx) => {
      const l1 = v1[fIdx] || 0;
      const l2 = v2[fIdx] || 0;
      const l3 = v3[fIdx] || 0;
      return {
        name,
        vec: [l1, l2, l3] as [number, number, number],
        norm3D: Math.hypot(l1, l2, l3)
      };
    })
    .sort((a, b) => b.norm3D - a.norm3D);

  return {
    meta,
    eigenvalues: values,
    explainedRatios,
    cumulativeRatios,
    points,
    loadings,
    totalVariance
  };
}
