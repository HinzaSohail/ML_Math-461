import { useMemo, useState } from 'react';
import { ArrowRight, Shuffle } from 'lucide-react';
import type { SolverKey } from '../data/curriculum';
import { runKFoldBenchmark } from '../engine/mlSolvers';

type BenchmarkKey = 'classification' | 'regression' | 'manifold';
type LivePreset = 'moons' | 'circles' | 'linear' | 'blobs';

interface BenchmarkSuiteProps {
  onLaunchLab?: (solver: SolverKey, dataset?: string) => void;
}

interface BenchmarkRow {
  algorithm: string;
  primary: number;
  secondary: string;
  generalization: string;
  complexity: string;
  notes: string;
}

const BENCHMARKS: Record<BenchmarkKey, { summary: string; primaryLabel: string; rows: BenchmarkRow[] }> = {
  classification: {
    summary: 'Synthetic Multi-Feature Classification (n = 500, p = 8, Stratified 5-Fold CV)',
    primaryLabel: 'CV Accuracy',
    rows: [
      { algorithm: 'SVM (RBF Kernel, C=2.0)', primary: 0.968, secondary: 'F1 0.967', generalization: 'AUC 0.992', complexity: 'O(n²p)', notes: 'Smooth nonlinear margin; requires feature scaling' },
      { algorithm: 'Random Forest (100 trees)', primary: 0.956, secondary: 'F1 0.955', generalization: 'AUC 0.988', complexity: 'O(B·n·p log n)', notes: 'Low variance across feature interactions' },
      { algorithm: 'Logistic Regression (L2)', primary: 0.924, secondary: 'F1 0.923', generalization: 'AUC 0.971', complexity: 'O(np)', notes: 'Calibrated probabilities on near-linear boundaries' },
      { algorithm: 'k-Nearest Neighbors (k=7)', primary: 0.918, secondary: 'F1 0.917', generalization: 'AUC 0.965', complexity: 'O(np)', notes: 'Local neighborhood voting; sensitive to noise σ' },
      { algorithm: 'Decision Tree (depth=4)', primary: 0.892, secondary: 'F1 0.890', generalization: 'AUC 0.928', complexity: 'O(n·p log n)', notes: 'Interpretable axis rules; higher estimator variance' }
    ]
  },
  regression: {
    summary: 'Continuous Housing & Price Targets (n = 1,200, p = 6, 5-Fold CV)',
    primaryLabel: 'Explained R²',
    rows: [
      { algorithm: 'Random Forest Regressor', primary: 0.884, secondary: 'MAE 0.19', generalization: 'Gap 0.04', complexity: 'O(B·n·p log n)', notes: 'Captures nonlinear interactions & saturation' },
      { algorithm: 'SVR (RBF Kernel, C=2.0)', primary: 0.869, secondary: 'MAE 0.21', generalization: 'Gap 0.03', complexity: 'O(n²p)', notes: 'ε-insensitive margin resists minor outliers' },
      { algorithm: 'k-NN Regressor (k=9)', primary: 0.835, secondary: 'MAE 0.24', generalization: 'Gap 0.05', complexity: 'O(np)', notes: 'Smooth local interpolation in scaled coordinates' },
      { algorithm: 'Ridge Regression (L2)', primary: 0.812, secondary: 'MAE 0.26', generalization: 'Gap 0.01', complexity: 'O(np)', notes: 'Minimal variance; underfits strong curvature' },
      { algorithm: 'Decision Tree (depth=5)', primary: 0.806, secondary: 'MAE 0.27', generalization: 'Gap 0.07', complexity: 'O(n·p log n)', notes: 'Piecewise constant steps; sharp boundary variance' }
    ]
  },
  manifold: {
    summary: 'Curved Subspace & Manifold Benchmark (n = 450, p = 4, Nonlinear Geometry)',
    primaryLabel: 'Manifold Acc',
    rows: [
      { algorithm: 'SVM (RBF Kernel)', primary: 0.954, secondary: 'F1 0.953', generalization: 'AUC 0.989', complexity: 'O(n²p)', notes: 'Kernel lifting adapts cleanly to curved manifolds' },
      { algorithm: 'k-Nearest Neighbors (k=5)', primary: 0.946, secondary: 'F1 0.945', generalization: 'AUC 0.981', complexity: 'O(np)', notes: 'Follows local geodesic neighborhoods directly' },
      { algorithm: 'Random Forest (80 trees)', primary: 0.931, secondary: 'F1 0.930', generalization: 'AUC 0.976', complexity: 'O(B·n·p log n)', notes: 'Ensembles staircase splits around curves' },
      { algorithm: 'Decision Tree (depth=4)', primary: 0.885, secondary: 'F1 0.884', generalization: 'AUC 0.918', complexity: 'O(n·p log n)', notes: 'Axis-aligned partitions require deeper splits' },
      { algorithm: 'Logistic Regression', primary: 0.784, secondary: 'F1 0.781', generalization: 'AUC 0.852', complexity: 'O(np)', notes: 'Single linear hyperplane cannot bend around folds' }
    ]
  }
};

export function BenchmarkSuite({ onLaunchLab }: BenchmarkSuiteProps) {
  const [suiteMode, setSuiteMode] = useState<'live_cv' | 'reference'>('live_cv');

  // Live Stratified K-Fold Runner state
  const [livePreset, setLivePreset] = useState<LivePreset>('moons');
  const [folds, setFolds] = useState<3 | 5 | 10>(5);
  const [nSamples, setNSamples] = useState(140);
  const [liveNoise, setLiveNoise] = useState(0.22);
  const [liveSeed, setLiveSeed] = useState(42);

  // Reference Matrix state
  const [domain, setDomain] = useState<BenchmarkKey>('classification');
  const [noiseSigma, setNoiseSigma] = useState(0.25);

  const liveResults = useMemo(
    () => runKFoldBenchmark(livePreset, folds, nSamples, liveNoise, liveSeed),
    [livePreset, folds, nSamples, liveNoise, liveSeed]
  );

  const leaderSummary = useMemo(() => {
    const topCv = liveResults[0];
    const tightestGap = [...liveResults].sort((a, b) => Math.abs(a.genGap) - Math.abs(b.genGap))[0];
    const fastest = [...liveResults].sort((a, b) => a.runtimeMs - b.runtimeMs)[0];
    return { topCv, tightestGap, fastest };
  }, [liveResults]);

  const active = BENCHMARKS[domain];
  const penalty = Math.max(0, (noiseSigma - 0.25) * 0.26);

  return (
    <section id="benchmarks" className="py-14 border-b border-slate-200 dark:border-slate-800 bg-atelier-grid">
      <div className="max-w-[1440px] mx-auto px-6">
        <div className="flex flex-col lg:flex-row lg:items-end justify-between gap-4 mb-6">
          <div>
            <div className="text-xs font-mono-tabular text-blue-700 dark:text-sky-400 font-semibold mb-1.5">
              06. Empirical Benchmarking · Live Stratified K-Fold CV &amp; Multi-Dataset Matrix
            </div>
            <h2 className="font-display text-2xl sm:text-3xl font-bold text-slate-900 dark:text-slate-50">
              Algorithm Sensitivity &amp; Benchmark Matrix
            </h2>
          </div>

          <div className="flex flex-wrap items-center gap-3">
            <div className="flex gap-1 p-1 bg-slate-200/70 dark:bg-slate-800 rounded-lg">
              <button
                type="button"
                onClick={() => setSuiteMode('live_cv')}
                className={`px-3 py-1.5 text-xs font-medium rounded-md transition-colors whitespace-nowrap shrink-0 cursor-pointer ${
                  suiteMode === 'live_cv'
                    ? 'bg-white text-slate-900 shadow-xs dark:bg-slate-900 dark:text-sky-400'
                    : 'text-slate-600 hover:text-slate-900 dark:text-slate-400 dark:hover:text-slate-100'
                }`}
              >
                Live {folds}-Fold CV Runner
              </button>
              <button
                type="button"
                onClick={() => setSuiteMode('reference')}
                className={`px-3 py-1.5 text-xs font-medium rounded-md transition-colors whitespace-nowrap shrink-0 cursor-pointer ${
                  suiteMode === 'reference'
                    ? 'bg-white text-slate-900 shadow-xs dark:bg-slate-900 dark:text-sky-400'
                    : 'text-slate-600 hover:text-slate-900 dark:text-slate-400 dark:hover:text-slate-100'
                }`}
              >
                Reference Matrix
              </button>
            </div>
          </div>
        </div>

        {suiteMode === 'live_cv' ? (
          <div className="bg-white dark:bg-slate-900 border border-slate-200 dark:border-slate-800 rounded-xl overflow-hidden">
            <div className="px-6 py-4 border-b border-slate-200 dark:border-slate-800 flex flex-wrap items-center justify-between gap-4 bg-slate-50/70 dark:bg-slate-800/30">
              <div className="flex flex-wrap items-center gap-3">
                <div>
                  <label htmlFor="cv-preset" className="block text-[11px] font-mono-tabular text-slate-500 mb-0.5">
                    Dataset Geometry
                  </label>
                  <select
                    id="cv-preset"
                    value={livePreset}
                    onChange={(e) => setLivePreset(e.target.value as LivePreset)}
                    className="rounded-md border border-slate-200 dark:border-slate-700 bg-white dark:bg-slate-900 px-2.5 py-1.5 text-xs font-medium"
                  >
                    <option value="moons">Interlocking Moons</option>
                    <option value="circles">Concentric Circles</option>
                    <option value="blobs">Gaussian Blobs</option>
                    <option value="linear">Linear Margin</option>
                  </select>
                </div>

                <div>
                  <span className="block text-[11px] font-mono-tabular text-slate-500 mb-0.5">Stratified Folds (K)</span>
                  <div className="flex gap-1">
                    {([3, 5, 10] as const).map((k) => (
                      <button
                        key={k}
                        type="button"
                        onClick={() => setFolds(k)}
                        className={`px-2.5 py-1 text-xs font-mono-tabular font-semibold rounded cursor-pointer ${
                          folds === k
                            ? 'bg-blue-700 text-white dark:bg-sky-500 dark:text-slate-950'
                            : 'bg-white dark:bg-slate-900 border border-slate-200 dark:border-slate-700 text-slate-700 dark:text-slate-300'
                        }`}
                      >
                        {k}
                      </button>
                    ))}
                  </div>
                </div>
              </div>

              <div className="flex flex-wrap items-center gap-5">
                <div className="w-36 text-xs font-mono-tabular">
                  <div className="flex justify-between text-slate-600 dark:text-slate-400 mb-0.5">
                    <span>Samples n</span>
                    <span className="font-semibold text-slate-900 dark:text-slate-100">{nSamples}</span>
                  </div>
                  <input
                    type="range"
                    min={80}
                    max={220}
                    step={20}
                    value={nSamples}
                    onChange={(e) => setNSamples(parseInt(e.target.value, 10))}
                    className="w-full"
                  />
                </div>

                <div className="w-36 text-xs font-mono-tabular">
                  <div className="flex justify-between text-slate-600 dark:text-slate-400 mb-0.5">
                    <span>Noise σ</span>
                    <span className="font-semibold text-slate-900 dark:text-slate-100">{liveNoise.toFixed(2)}</span>
                  </div>
                  <input
                    type="range"
                    min={0.08}
                    max={0.55}
                    step={0.03}
                    value={liveNoise}
                    onChange={(e) => setLiveNoise(parseFloat(e.target.value))}
                    className="w-full"
                  />
                </div>

                <button
                  type="button"
                  onClick={() => setLiveSeed((s) => s + 19)}
                  className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-md border border-slate-200 dark:border-slate-700 bg-white dark:bg-slate-900 text-xs font-medium text-slate-700 dark:text-slate-200 hover:border-blue-600 cursor-pointer"
                >
                  <Shuffle className="w-3.5 h-3.5" />
                  <span>Reseed Folds</span>
                </button>
              </div>
            </div>

            {/* 3-Column Live Leader Strip + SVG Error-Bar Visual Chart */}
            {leaderSummary.topCv && (
              <div className="grid grid-cols-1 lg:grid-cols-12 border-b border-slate-200 dark:border-slate-800">
                <div className="lg:col-span-5 grid grid-cols-1 sm:grid-cols-3 lg:grid-cols-1 divide-y divide-slate-200 dark:divide-slate-800 border-b lg:border-b-0 lg:border-r border-slate-200 dark:border-slate-800">
                  <div className="px-6 py-4 flex items-center justify-between gap-4">
                    <div>
                      <div className="text-[11px] font-mono-tabular text-emerald-700 dark:text-emerald-400 font-semibold">
                        Top Mean {folds}-Fold CV
                      </div>
                      <div className="font-display text-base font-bold text-slate-900 dark:text-slate-100 mt-0.5">
                        {leaderSummary.topCv.algorithm}
                      </div>
                    </div>
                    <div className="font-mono-tabular text-xl font-bold text-emerald-700 dark:text-emerald-400">
                      {(leaderSummary.topCv.meanValAcc * 100).toFixed(1)}%
                    </div>
                  </div>

                  <div className="px-6 py-4 flex items-center justify-between gap-4">
                    <div>
                      <div className="text-[11px] font-mono-tabular text-blue-700 dark:text-sky-400 font-semibold">
                        Tightest Generalization Gap
                      </div>
                      <div className="font-display text-base font-bold text-slate-900 dark:text-slate-100 mt-0.5">
                        {leaderSummary.tightestGap.algorithm}
                      </div>
                    </div>
                    <div className="font-mono-tabular text-xl font-bold text-blue-700 dark:text-sky-400">
                      {leaderSummary.tightestGap.genGap >= 0 ? '+' : ''}
                      {(leaderSummary.tightestGap.genGap * 100).toFixed(1)}%
                    </div>
                  </div>

                  <div className="px-6 py-4 flex items-center justify-between gap-4">
                    <div>
                      <div className="text-[11px] font-mono-tabular text-amber-700 dark:text-amber-400 font-semibold">
                        Fastest {folds}-Fold Execution
                      </div>
                      <div className="font-display text-base font-bold text-slate-900 dark:text-slate-100 mt-0.5">
                        {leaderSummary.fastest.algorithm}
                      </div>
                    </div>
                    <div className="font-mono-tabular text-xl font-bold text-amber-700 dark:text-amber-400">
                      {leaderSummary.fastest.runtimeMs.toFixed(1)} ms
                    </div>
                  </div>
                </div>

                <div className="lg:col-span-7 px-6 py-4 bg-slate-950 text-slate-200 flex flex-col justify-center">
                  <div className="flex items-center justify-between text-[11px] font-mono-tabular text-slate-400 mb-2">
                    <span>Mean CV Accuracy ± 1σ Across {folds} Folds ({livePreset})</span>
                    <span className="text-sky-400">Click any bar to inspect in 3D Sandbox</span>
                  </div>
                  <div className="space-y-2">
                    {liveResults.map((row, idx) => {
                      const pct = Math.max(5, Math.min(100, row.meanValAcc * 100));
                      const stdPct = row.stdValAcc * 100;
                      const lowX = Math.max(0, pct - stdPct);
                      const highX = Math.min(100, pct + stdPct);
                      return (
                        <button
                          key={row.solverKey}
                          type="button"
                          onClick={() => onLaunchLab?.(row.solverKey, livePreset)}
                          className="w-full grid grid-cols-12 items-center gap-3 text-left group cursor-pointer"
                        >
                          <span className="col-span-4 text-xs font-mono-tabular text-slate-300 group-hover:text-sky-300 truncate">
                            {idx + 1}. {row.algorithm}
                          </span>
                          <div className="col-span-6 relative h-3 bg-slate-900 rounded overflow-hidden border border-slate-800">
                            <div
                              className={`h-full transition-all duration-300 ${idx === 0 ? 'bg-emerald-500' : 'bg-sky-500/85 group-hover:bg-sky-400'}`}
                              style={{ width: `${pct}%` }}
                            />
                            <div
                              className="absolute top-1/2 -translate-y-1/2 h-0.5 bg-amber-300"
                              style={{ left: `${lowX}%`, width: `${Math.max(1, highX - lowX)}%` }}
                            />
                          </div>
                          <span className="col-span-2 text-right text-xs font-mono-tabular font-semibold text-slate-200">
                            {pct.toFixed(1)}%
                          </span>
                        </button>
                      );
                    })}
                  </div>
                </div>
              </div>
            )}

            <div className="overflow-x-auto">
              <table className="w-full text-left border-collapse text-sm">
                <thead>
                  <tr className="border-b border-slate-200 dark:border-slate-800 bg-slate-50 dark:bg-slate-800/60 text-xs font-mono-tabular text-slate-600 dark:text-slate-300">
                    <th className="py-3 px-5 font-semibold">Solver (Ranked by Mean CV)</th>
                    <th className="py-3 px-4 font-semibold">Mean ± Std</th>
                    <th className="py-3 px-4 font-semibold w-40">Relative Bar</th>
                    <th className="py-3 px-4 font-semibold">Train–Val Gap</th>
                    <th className="py-3 px-4 font-semibold">Per-Fold Stability</th>
                    <th className="py-3 px-4 font-semibold">F1 / Runtime</th>
                    {onLaunchLab && <th className="py-3 px-5 font-semibold text-right">Sandbox</th>}
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-200 dark:divide-slate-800">
                  {liveResults.map((row, idx) => (
                    <tr
                      key={row.solverKey}
                      className={idx === 0 ? 'bg-blue-50/60 dark:bg-sky-950/20' : 'hover:bg-slate-50 dark:hover:bg-slate-800/40'}
                    >
                      <td className="py-3.5 px-5 font-semibold text-slate-900 dark:text-slate-100 whitespace-nowrap">
                        <span className="font-mono-tabular text-xs text-slate-400 mr-2">#{idx + 1}</span>
                        {row.algorithm}
                      </td>
                      <td className="py-3.5 px-4 font-mono-tabular font-bold text-emerald-700 dark:text-emerald-400 whitespace-nowrap">
                        {(row.meanValAcc * 100).toFixed(1)}%{' '}
                        <span className="text-xs font-normal text-slate-500">±{(row.stdValAcc * 100).toFixed(1)}</span>
                      </td>
                      <td className="py-3.5 px-4">
                        <div className="h-2 w-full rounded-full bg-slate-200 dark:bg-slate-800 overflow-hidden">
                          <div
                            className="h-full bg-blue-700 dark:bg-sky-400 transition-all duration-200"
                            style={{ width: `${Math.round(row.meanValAcc * 100)}%` }}
                          />
                        </div>
                      </td>
                      <td
                        className={`py-3.5 px-4 font-mono-tabular text-xs font-semibold ${
                          row.genGap > 0.08
                            ? 'text-rose-700 dark:text-rose-400'
                            : row.genGap > 0.04
                              ? 'text-amber-700 dark:text-amber-400'
                              : 'text-emerald-700 dark:text-emerald-400'
                        }`}
                      >
                        {row.genGap >= 0 ? '+' : ''}
                        {(row.genGap * 100).toFixed(1)}%
                      </td>
                      <td className="py-3.5 px-4">
                        <div className="flex items-end gap-1 h-5" title={row.foldAccs.map((a, i) => `Fold ${i + 1}: ${(a * 100).toFixed(0)}%`).join(' | ')}>
                          {row.foldAccs.map((acc, fIdx) => (
                            <div
                              key={fIdx}
                              className="w-2 rounded-t bg-sky-500/80 dark:bg-sky-400/80"
                              style={{ height: `${Math.max(20, Math.round(acc * 100))}%` }}
                            />
                          ))}
                        </div>
                      </td>
                      <td className="py-3.5 px-4 font-mono-tabular text-xs text-slate-600 dark:text-slate-400 whitespace-nowrap">
                        F1 {(row.meanF1 * 100).toFixed(0)}% · {row.runtimeMs.toFixed(1)} ms
                      </td>
                      {onLaunchLab && (
                        <td className="py-3.5 px-5 text-right">
                          <button
                            type="button"
                            onClick={() => onLaunchLab(row.solverKey, livePreset)}
                            className="inline-flex items-center gap-1 px-2.5 py-1 rounded border border-slate-200 dark:border-slate-700 text-xs font-medium text-blue-700 dark:text-sky-400 hover:border-blue-600 cursor-pointer whitespace-nowrap"
                          >
                            <span>Inspect</span>
                            <ArrowRight className="w-3 h-3" />
                          </button>
                        </td>
                      )}
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>
        ) : (
          <div className="bg-white dark:bg-slate-900 border border-slate-200 dark:border-slate-800 rounded-xl overflow-hidden">
            <div className="px-6 py-4 border-b border-slate-200 dark:border-slate-800 flex flex-wrap items-center justify-between gap-4">
              <div className="text-sm text-slate-700 dark:text-slate-300 font-medium">{active.summary}</div>

              <div className="flex flex-wrap items-center gap-4">
                <div className="flex gap-1 p-1 bg-slate-200/70 dark:bg-slate-800 rounded-lg">
                  {([
                    ['classification', 'Classification'],
                    ['regression', 'Regression'],
                    ['manifold', 'Manifold']
                  ] as const).map(([key, label]) => (
                    <button
                      key={key}
                      type="button"
                      onClick={() => setDomain(key)}
                      className={`px-3 py-1 text-xs font-medium rounded-md transition-colors whitespace-nowrap shrink-0 cursor-pointer ${
                        domain === key
                          ? 'bg-white text-slate-900 shadow-xs dark:bg-slate-900 dark:text-sky-400'
                          : 'text-slate-600 hover:text-slate-900 dark:text-slate-400 dark:hover:text-slate-100'
                      }`}
                    >
                      {label}
                    </button>
                  ))}
                </div>

                <div className="w-40 text-xs font-mono-tabular">
                  <div className="flex justify-between text-slate-600 dark:text-slate-400 mb-0.5">
                    <span>Feature Noise σ</span>
                    <span className="font-semibold text-slate-900 dark:text-slate-100">{noiseSigma.toFixed(2)}</span>
                  </div>
                  <input
                    type="range"
                    min={0.05}
                    max={0.7}
                    step={0.05}
                    value={noiseSigma}
                    onChange={(e) => setNoiseSigma(parseFloat(e.target.value))}
                    className="w-full"
                  />
                </div>
              </div>
            </div>

            <div className="overflow-x-auto">
              <table className="w-full text-left border-collapse text-sm">
                <thead>
                  <tr className="border-b border-slate-200 dark:border-slate-800 bg-slate-50 dark:bg-slate-800/60 text-xs font-mono-tabular text-slate-600 dark:text-slate-300">
                    <th className="py-3 px-5 font-semibold">Algorithm</th>
                    <th className="py-3 px-4 font-semibold">{active.primaryLabel}</th>
                    <th className="py-3 px-4 font-semibold w-44">Relative Bar</th>
                    <th className="py-3 px-4 font-semibold">Secondary</th>
                    <th className="py-3 px-4 font-semibold">Generalization</th>
                    <th className="py-3 px-4 font-semibold">Complexity</th>
                    <th className="py-3 px-5 font-semibold">Trade-offs</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-200 dark:divide-slate-800">
                  {active.rows.map((row, idx) => {
                    const sensitivity = row.algorithm.includes('k-N')
                      ? 1.25
                      : row.algorithm.includes('Decision Tree')
                        ? 1.15
                        : 0.85;
                    const score = Math.max(0.45, Math.min(0.995, row.primary - penalty * sensitivity));
                    return (
                      <tr
                        key={row.algorithm}
                        className={idx === 0 ? 'bg-blue-50/60 dark:bg-sky-950/20' : 'hover:bg-slate-50 dark:hover:bg-slate-800/40'}
                      >
                        <td className="py-3.5 px-5 font-semibold text-slate-900 dark:text-slate-100 whitespace-nowrap">
                          {row.algorithm}
                        </td>
                        <td className="py-3.5 px-4 font-mono-tabular font-bold text-emerald-700 dark:text-emerald-400">
                          {(score * 100).toFixed(1)}%
                        </td>
                        <td className="py-3.5 px-4">
                          <div className="h-2 w-full rounded-full bg-slate-200 dark:bg-slate-800 overflow-hidden">
                            <div
                              className="h-full bg-blue-700 dark:bg-sky-400 transition-all duration-200"
                              style={{ width: `${Math.round(score * 100)}%` }}
                            />
                          </div>
                        </td>
                        <td className="py-3.5 px-4 font-mono-tabular text-slate-700 dark:text-slate-300">
                          {row.secondary}
                        </td>
                        <td className="py-3.5 px-4 font-mono-tabular text-amber-700 dark:text-amber-400">
                          {row.generalization}
                        </td>
                        <td className="py-3.5 px-4 font-mono-tabular text-slate-500 dark:text-slate-400">
                          {row.complexity}
                        </td>
                        <td className="py-3.5 px-5 text-slate-600 dark:text-slate-300">
                          {row.notes}
                        </td>
                      </tr>
                    );
                  })}
                </tbody>
              </table>
            </div>
          </div>
        )}
      </div>
    </section>
  );
}
