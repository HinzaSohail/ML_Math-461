import { useMemo, useState } from 'react';
import { ArrowRight, Check, CheckCircle2, Copy, Search } from 'lucide-react';
import { TOPICS_19, type SolverKey, type TopicGroup } from '../data/curriculum';
import trackFoundationsImg from '../assets/images/track_foundations_1797441653315.jpg';
import trackSupervisedImg from '../assets/images/track_supervised_1797441653207.jpg';
import trackUnsupervisedImg from '../assets/images/track_unsupervised_1797441654241.jpg';
import trackVisionImg from '../assets/images/track_vision_1797441653854.jpg';

interface CurriculumExplorerProps {
  activeTopicId: number;
  selectedGroup: 'All' | TopicGroup;
  onSelectGroup: (g: 'All' | TopicGroup) => void;
  onSelectTopic: (id: number) => void;
  onLaunchLab: (solver: SolverKey, dataset?: string) => void;
  masteredIds: number[];
  onToggleMastered: (id: number) => void;
}

const GROUPS: Array<'All' | TopicGroup> = ['All', 'Foundations', 'Supervised', 'Unsupervised', 'Vision'];
const TRACK_META: Array<{
  group: TopicGroup;
  accent: string;
  subtitle: string;
  image: string;
  fallbackGrad: string;
}> = [
  {
    group: 'Foundations',
    accent: 'bg-sky-500',
    subtitle: 'Vectors, Norms, Splits & Loss',
    image: trackFoundationsImg,
    fallbackGrad: 'from-slate-950 via-blue-950 to-slate-900'
  },
  {
    group: 'Supervised',
    accent: 'bg-emerald-500',
    subtitle: 'Margins, Kernels & Ensembles',
    image: trackSupervisedImg,
    fallbackGrad: 'from-slate-950 via-emerald-950 to-slate-900'
  },
  {
    group: 'Unsupervised',
    accent: 'bg-violet-500',
    subtitle: 'PCA, Manifolds & Clustering',
    image: trackUnsupervisedImg,
    fallbackGrad: 'from-slate-950 via-violet-950 to-slate-900'
  },
  {
    group: 'Vision',
    accent: 'bg-rose-500',
    subtitle: 'IoU, NMS & Temporal Drift',
    image: trackVisionImg,
    fallbackGrad: 'from-slate-950 via-amber-950 to-slate-900'
  }
];

export function CurriculumExplorer({
  activeTopicId,
  selectedGroup,
  onSelectGroup,
  onSelectTopic,
  onLaunchLab,
  masteredIds,
  onToggleMastered
}: CurriculumExplorerProps) {
  const [copiedId, setCopiedId] = useState<number | null>(null);
  const [copiedLatexId, setCopiedLatexId] = useState<number | null>(null);
  const [latexFormat, setLatexFormat] = useState<'raw' | 'inline' | 'equation'>('raw');
  const [searchQuery, setSearchQuery] = useState('');

  const trackProgress = useMemo(() => {
    return TRACK_META.map((tm) => {
      const items = TOPICS_19.filter((t) => t.group === tm.group);
      const done = items.filter((t) => masteredIds.includes(t.id)).length;
      return {
        ...tm,
        total: items.length,
        done,
        pct: items.length > 0 ? Math.round((done / items.length) * 100) : 0
      };
    });
  }, [masteredIds]);

  const visibleTopics = useMemo(() => {
    const q = searchQuery.trim().toLowerCase();
    return TOPICS_19.filter((t) => {
      if (selectedGroup !== 'All' && t.group !== selectedGroup) return false;
      if (!q) return true;
      return (
        t.title.toLowerCase().includes(q) ||
        t.formula.toLowerCase().includes(q) ||
        t.latex.toLowerCase().includes(q) ||
        t.intuition.toLowerCase().includes(q) ||
        t.group.toLowerCase().includes(q)
      );
    });
  }, [selectedGroup, searchQuery]);

  const activeTopic = TOPICS_19.find((t) => t.id === activeTopicId) || TOPICS_19[0];
  const isActiveMastered = masteredIds.includes(activeTopic.id);

  const formattedLatex = useMemo(() => {
    if (latexFormat === 'inline') return `$$${activeTopic.latex}$$`;
    if (latexFormat === 'equation') {
      return `\\begin{equation}\n  ${activeTopic.latex}\n\\end{equation}`;
    }
    return activeTopic.latex;
  }, [activeTopic.latex, latexFormat]);

  const handleCopy = (id: number, code: string) => {
    navigator.clipboard?.writeText(code).catch(() => {});
    setCopiedId(id);
    setTimeout(() => setCopiedId((cur) => (cur === id ? null : cur)), 1600);
  };

  const handleCopyLatex = (id: number, tex: string) => {
    navigator.clipboard?.writeText(tex).catch(() => {});
    setCopiedLatexId(id);
    setTimeout(() => setCopiedLatexId((cur) => (cur === id ? null : cur)), 1600);
  };

  return (
    <section id="curriculum" className="py-14 border-b border-slate-200 dark:border-slate-800">
      <div className="max-w-[1440px] mx-auto px-6">
        <div className="flex flex-col md:flex-row md:items-end justify-between gap-4 mb-8">
          <div>
            <div className="text-xs font-mono-tabular text-blue-700 dark:text-sky-400 font-semibold mb-1.5">
              02. Curriculum Matrix · {masteredIds.length} / {TOPICS_19.length} Reviewed · Research LaTeX Ready
            </div>
            <h2 className="font-display text-2xl sm:text-3xl font-bold text-slate-900 dark:text-slate-50">
              MATH 461 Core Algorithms &amp; Derivations
            </h2>
          </div>

          <div className="flex flex-wrap items-center gap-3">
            <div className="relative">
              <Search className="w-3.5 h-3.5 text-slate-400 absolute left-3 top-1/2 -translate-y-1/2 pointer-events-none" />
              <input
                type="text"
                value={searchQuery}
                onChange={(e) => setSearchQuery(e.target.value)}
                placeholder="Search algorithms, LaTeX..."
                aria-label="Search curriculum modules"
                className="pl-8 pr-3 py-1.5 rounded-lg border border-slate-200 dark:border-slate-700 bg-white dark:bg-slate-900 text-xs text-slate-900 dark:text-slate-100 w-56"
              />
            </div>

            <div className="flex flex-wrap gap-1 p-1 bg-slate-200/70 dark:bg-slate-800 rounded-lg">
              {GROUPS.map((grp) => (
                <button
                  key={grp}
                  type="button"
                  onClick={() => onSelectGroup(grp)}
                  className={`px-3 py-1.5 text-xs font-medium rounded-md transition-colors whitespace-nowrap shrink-0 cursor-pointer ${
                    selectedGroup === grp
                      ? 'bg-white text-slate-900 shadow-xs dark:bg-slate-900 dark:text-sky-400'
                      : 'text-slate-600 hover:text-slate-900 dark:text-slate-400 dark:hover:text-slate-100'
                  }`}
                >
                  {grp}
                </button>
              ))}
            </div>
          </div>
        </div>

        {/* Interactive Illustrated Track Showcase & Completion Cards */}
        <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-4 mb-6">
          {trackProgress.map((tp) => {
            const isTrackSelected = selectedGroup === tp.group;
            return (
              <button
                key={tp.group}
                type="button"
                onClick={() => onSelectGroup(isTrackSelected ? 'All' : tp.group)}
                className={`group text-left bg-white dark:bg-slate-900 border rounded-xl overflow-hidden transition-all duration-150 hover:-translate-y-0.5 cursor-pointer ${
                  isTrackSelected
                    ? 'border-blue-600 ring-1 ring-blue-600/30 dark:border-sky-400 dark:ring-sky-400/30'
                    : 'border-slate-200 dark:border-slate-800 hover:border-blue-500 dark:hover:border-sky-500'
                }`}
              >
                <div className={`relative h-24 w-full overflow-hidden bg-gradient-to-br ${tp.fallbackGrad}`}>
                  <img
                    src={tp.image}
                    alt={`${tp.group} geometric visualization`}
                    referrerPolicy="no-referrer"
                    className="w-full h-full object-cover opacity-90 group-hover:scale-105 transition-transform duration-300"
                  />
                  <div
                    aria-hidden="true"
                    className="absolute inset-0 bg-gradient-to-t from-slate-950/90 via-slate-950/35 to-transparent"
                  />
                  <div className="absolute bottom-2 left-3.5 right-3.5 flex items-end justify-between gap-2">
                    <div>
                      <div className="font-display text-sm font-bold text-white leading-tight">
                        {tp.group}
                      </div>
                      <div className="text-[11px] font-mono-tabular text-slate-300">
                        {tp.subtitle}
                      </div>
                    </div>
                    <span className="font-mono-tabular text-xs font-semibold text-sky-300">
                      {tp.done}/{tp.total}
                    </span>
                  </div>
                </div>
                <div className="px-3.5 py-2.5">
                  <div className="flex items-center justify-between text-[11px] font-mono-tabular text-slate-500 dark:text-slate-400 mb-1.5">
                    <span>{isTrackSelected ? 'Active Filter' : 'Click to filter'}</span>
                    <span>{tp.pct}% reviewed</span>
                  </div>
                  <div className="h-1.5 w-full rounded-full bg-slate-100 dark:bg-slate-800 overflow-hidden">
                    <div
                      className={`h-full ${tp.accent} transition-all duration-300`}
                      style={{ width: `${Math.max(4, tp.pct)}%` }}
                    />
                  </div>
                </div>
              </button>
            );
          })}
        </div>

        <div className="grid grid-cols-1 lg:grid-cols-12 gap-6 items-start">
          {/* Left Topic Index */}
          <div className="lg:col-span-4 atelier-scroll bg-white dark:bg-slate-900 border border-slate-200 dark:border-slate-800 rounded-xl p-3 max-h-[720px] overflow-y-auto space-y-1 shadow-xs dark:shadow-none">
            {visibleTopics.length === 0 ? (
              <div className="py-8 px-4 text-center text-xs text-slate-500 dark:text-slate-400">
                No modules match &ldquo;{searchQuery}&rdquo;.
              </div>
            ) : (
              visibleTopics.map((topic) => {
                const isActive = topic.id === activeTopic.id;
                const isDone = masteredIds.includes(topic.id);
                return (
                  <button
                    key={topic.id}
                    type="button"
                    onClick={() => onSelectTopic(topic.id)}
                    className={`w-full text-left px-3.5 py-2.5 rounded-lg flex items-center justify-between gap-3 transition-colors cursor-pointer ${
                      isActive
                        ? 'bg-blue-50 text-blue-900 border border-blue-200 dark:bg-sky-500/15 dark:text-sky-200 dark:border-sky-500/40'
                        : 'text-slate-700 hover:bg-slate-50 border border-transparent dark:text-slate-300 dark:hover:bg-slate-800/70'
                    }`}
                  >
                    <span className="text-sm font-medium leading-snug flex items-center gap-1.5">
                      <span className="font-mono-tabular text-xs font-semibold text-blue-700 dark:text-sky-400 mr-1">
                        {String(topic.id).padStart(2, '0')}.
                      </span>
                      <span>{topic.title}</span>
                    </span>
                    <span className="flex items-center gap-1.5 shrink-0">
                      {isDone && <CheckCircle2 className="w-3.5 h-3.5 text-emerald-600 dark:text-emerald-400" />}
                      <span className="text-[11px] font-mono-tabular text-slate-500 dark:text-slate-400">
                        {topic.group}
                      </span>
                    </span>
                  </button>
                );
              })
            )}
          </div>

          {/* Right Detailed Derivation Sheet */}
          <div
            key={activeTopic.id}
            className="atelier-panel-enter lg:col-span-8 bg-white dark:bg-slate-900 border border-slate-200 dark:border-slate-800 rounded-xl p-6 sm:p-8 shadow-xs dark:shadow-none"
          >
            <div className="flex flex-wrap items-center justify-between gap-4 pb-5 border-b border-slate-200 dark:border-slate-800">
              <div>
                <div className="text-xs font-mono-tabular text-slate-500 dark:text-slate-400 mb-1">
                  Module {String(activeTopic.id).padStart(2, '0')} · {activeTopic.group}
                </div>
                <h3 className="font-display text-2xl font-bold text-slate-900 dark:text-slate-50">
                  {activeTopic.title}
                </h3>
              </div>

              <div className="flex flex-wrap items-center gap-2">
                <button
                  type="button"
                  onClick={() => onToggleMastered(activeTopic.id)}
                  className={`inline-flex items-center gap-1.5 px-3 py-2 rounded-lg text-xs font-medium transition-colors whitespace-nowrap shrink-0 cursor-pointer ${
                    isActiveMastered
                      ? 'bg-emerald-700 text-white hover:bg-emerald-800'
                      : 'border border-slate-200 dark:border-slate-700 text-slate-700 dark:text-slate-200 hover:border-emerald-600'
                  }`}
                >
                  <CheckCircle2 className="w-3.5 h-3.5" />
                  <span>{isActiveMastered ? 'Reviewed' : 'Mark Reviewed'}</span>
                </button>
                <button
                  type="button"
                  onClick={() => onLaunchLab(activeTopic.labKey, activeTopic.defaultDataset)}
                  className="inline-flex items-center gap-2 px-4 py-2 rounded-lg bg-blue-700 text-white text-xs font-semibold hover:bg-blue-800 dark:bg-sky-500 dark:text-slate-950 dark:hover:bg-sky-400 transition-colors whitespace-nowrap shrink-0 cursor-pointer"
                >
                  <span>Open in Live Sandbox</span>
                  <ArrowRight className="w-3.5 h-3.5" />
                </button>
              </div>
            </div>

            <div className="my-5 rounded-lg bg-slate-950 border border-slate-800 overflow-hidden">
              <div className="px-4 py-2.5 border-b border-slate-800 flex flex-wrap items-center justify-between gap-2 bg-slate-900/70">
                <span className="text-[11px] font-mono-tabular text-slate-400">
                  Research LaTeX Equation
                </span>
                <div className="flex flex-wrap items-center gap-2">
                  <div className="flex gap-0.5 p-0.5 bg-slate-800 rounded-md">
                    {([
                      ['raw', 'Raw'],
                      ['inline', '$$...$$'],
                      ['equation', '\\begin{equation}']
                    ] as const).map(([fmt, label]) => (
                      <button
                        key={fmt}
                        type="button"
                        onClick={() => setLatexFormat(fmt)}
                        className={`px-2 py-0.5 text-[11px] font-mono-tabular rounded transition-colors whitespace-nowrap shrink-0 cursor-pointer ${
                          latexFormat === fmt
                            ? 'bg-slate-950 text-sky-300'
                            : 'text-slate-400 hover:text-slate-200'
                        }`}
                      >
                        {label}
                      </button>
                    ))}
                  </div>
                  <button
                    type="button"
                    onClick={() => handleCopyLatex(activeTopic.id, formattedLatex)}
                    className="inline-flex items-center gap-1.5 px-2.5 py-1 rounded border border-slate-700 text-[11px] font-medium text-sky-300 hover:border-sky-400 transition-colors whitespace-nowrap shrink-0 cursor-pointer"
                  >
                    {copiedLatexId === activeTopic.id ? (
                      <>
                        <Check className="w-3 h-3 text-emerald-400" />
                        <span className="text-emerald-300">Copied LaTeX</span>
                      </>
                    ) : (
                      <>
                        <Copy className="w-3 h-3" />
                        <span>Copy LaTeX</span>
                      </>
                    )}
                  </button>
                </div>
              </div>
              <div className="px-5 py-4 font-math text-lg text-sky-200 overflow-x-auto">
                {activeTopic.formula}
              </div>
              <div className="px-5 py-2.5 border-t border-slate-800/80 bg-slate-950/90 font-mono-tabular text-[11px] text-slate-400 overflow-x-auto whitespace-pre">
                {formattedLatex}
              </div>
            </div>

            <div className="grid grid-cols-1 md:grid-cols-2 gap-4 py-4 border-b border-slate-200 dark:border-slate-800">
              <div className="rounded-lg bg-slate-50/80 dark:bg-slate-800/35 border border-slate-200/70 dark:border-slate-800 p-4">
                <h4 className="text-xs font-mono-tabular font-semibold text-blue-700 dark:text-sky-400 mb-2">
                  Mathematical Intuition
                </h4>
                <p className="text-sm text-slate-700 dark:text-slate-300 leading-relaxed">
                  {activeTopic.intuition}
                </p>
              </div>
              <div className="rounded-lg bg-slate-50/80 dark:bg-slate-800/35 border border-slate-200/70 dark:border-slate-800 p-4">
                <h4 className="text-xs font-mono-tabular font-semibold text-rose-700 dark:text-rose-400 mb-2">
                  Primary Failure Mode
                </h4>
                <p className="text-sm text-slate-700 dark:text-slate-300 leading-relaxed">
                  {activeTopic.failureMode}
                </p>
              </div>
            </div>

            <div className="grid grid-cols-1 md:grid-cols-2 gap-4 py-4 border-b border-slate-200 dark:border-slate-800">
              <div className="rounded-lg bg-slate-50/80 dark:bg-slate-800/35 border border-slate-200/70 dark:border-slate-800 p-4">
                <h4 className="text-xs font-mono-tabular font-semibold text-emerald-700 dark:text-emerald-400 mb-1.5">
                  Worked Numerical Calculation
                </h4>
                <p className="text-sm text-slate-800 dark:text-slate-200 leading-relaxed font-mono-tabular">
                  {activeTopic.workedExample}
                </p>
              </div>
              <div className="rounded-lg bg-slate-50/80 dark:bg-slate-800/35 border border-slate-200/70 dark:border-slate-800 p-4">
                <h4 className="text-xs font-mono-tabular font-semibold text-amber-700 dark:text-amber-400 mb-1.5">
                  Interactive Exploration Prompt
                </h4>
                <p className="text-sm text-slate-800 dark:text-slate-200 leading-relaxed">
                  {activeTopic.whatIfPrompt}
                </p>
              </div>
            </div>

            <div className="pt-5">
              <div className="flex items-center justify-between gap-4 mb-2">
                <span className="text-xs font-mono-tabular text-slate-500 dark:text-slate-400">
                  Scikit-Learn / NumPy Reference Implementation
                </span>
                <button
                  type="button"
                  onClick={() => handleCopy(activeTopic.id, activeTopic.pythonCode)}
                  className="inline-flex items-center gap-1.5 px-3 py-1 rounded border border-slate-200 dark:border-slate-700 text-xs font-medium text-slate-700 dark:text-slate-300 hover:border-blue-600 transition-colors cursor-pointer"
                >
                  {copiedId === activeTopic.id ? (
                    <>
                      <Check className="w-3.5 h-3.5 text-emerald-600" />
                      <span>Copied</span>
                    </>
                  ) : (
                    <>
                      <Copy className="w-3.5 h-3.5" />
                      <span>Copy Code</span>
                    </>
                  )}
                </button>
              </div>
              <pre className="rounded-lg bg-slate-950 text-emerald-300 p-4 text-xs font-mono-tabular overflow-x-auto leading-relaxed border border-slate-800">
                {activeTopic.pythonCode}
              </pre>
            </div>
          </div>
        </div>
      </div>
    </section>
  );
}
