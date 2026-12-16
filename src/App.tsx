import { useCallback, useEffect, useState } from 'react';
import { Navbar } from './components/Navbar';
import { Observatory4D } from './components/Observatory4D';
import { CurriculumExplorer } from './components/CurriculumExplorer';
import { InteractiveMLLab } from './components/InteractiveMLLab';
import { SimulationStudio } from './components/SimulationStudio';
import { MathDiagnostics } from './components/MathDiagnostics';
import { BenchmarkSuite } from './components/BenchmarkSuite';
import { AssessmentCenter } from './components/AssessmentCenter';
import { QUIZ_QUESTIONS, TOPICS_19, type SolverKey, type TopicGroup } from './data/curriculum';
import { SOLVER_LABELS } from './engine/mlSolvers';

const MASTERED_KEY = 'math461_mastered_topics_v1';
const QUIZ_KEY = 'math461_atelier_quiz_v1';

const TOUR_STEPS = [
  {
    targetId: 'observatory',
    title: '01. 4D Polytope & Hyperplane Observatory',
    caption: 'Rotate the 4D Tesseract, Clifford Torus, or 4D Hyperplane across 6 planar axes and click any orbiting node (01–19) to jump to its derivation.'
  },
  {
    targetId: 'curriculum',
    title: '02. 19-Module Mathematical Curriculum',
    caption: 'Inspect formal equations, failure modes, worked numerical examples, and copyable Scikit-learn implementations.'
  },
  {
    targetId: 'sandbox',
    title: '03. Live 3D ML Laboratory & Custom Point Painting',
    caption: 'Paint custom points onto the 3D ground plane, watch smooth 60fps surface interpolation across kernels, and inspect live confusion matrices.'
  },
  {
    targetId: 'simulations',
    title: '04. 3D Optimizer Race & Neural Signal Flow',
    caption: 'Watch SGD, Momentum, and Adam race across non-convex 3D terrain and observe live synaptic weights morphing a neural decision field.'
  },
  {
    targetId: 'diagnostics',
    title: '05. Spectral, ROC & Pipeline Leakage Instruments',
    caption: 'Test 2×2 matrix deformations, threshold τ vs ROC operating points, and in-fold vs leaked preprocessing splits.'
  },
  {
    targetId: 'assessment',
    title: '06. 32-Item Mastery Exam & Viva Flashcards',
    caption: 'Verify conceptual mastery across all 19 modules with instant mathematical rationales and judge defense prompts.'
  }
];

function computeInitialQuizStats(): { answered: number; correct: number } {
  try {
    const raw = localStorage.getItem(QUIZ_KEY);
    if (!raw) return { answered: 0, correct: 0 };
    const parsed = JSON.parse(raw) as Record<string, number>;
    const entries = Object.entries(parsed);
    const correct = entries.reduce((acc, [idStr, picked]) => {
      const q = QUIZ_QUESTIONS.find((item) => item.id === Number(idStr));
      return q && q.correctIndex === picked ? acc + 1 : acc;
    }, 0);
    return { answered: entries.length, correct };
  } catch {
    return { answered: 0, correct: 0 };
  }
}

export default function App() {
  const [isDark, setIsDark] = useState(false);
  const [selectedGroup, setSelectedGroup] = useState<'All' | TopicGroup>('All');
  const [activeTopicId, setActiveTopicId] = useState<number>(1);
  const [activeSolver, setActiveSolver] = useState<SolverKey>('svm_rbf');
  const [presetOverride, setPresetOverride] = useState<string | undefined>('circles');
  const [tourActive, setTourActive] = useState(false);
  const [tourStep, setTourStep] = useState(0);
  const [activeSection, setActiveSection] = useState<string>('observatory');

  const [masteredIds, setMasteredIds] = useState<number[]>(() => {
    try {
      const raw = localStorage.getItem(MASTERED_KEY);
      if (raw) {
        const parsed = JSON.parse(raw);
        if (Array.isArray(parsed)) return parsed;
      }
    } catch {
      // ignore storage failure
    }
    return [];
  });

  const [quizStats, setQuizStats] = useState<{ answered: number; correct: number }>(computeInitialQuizStats);

  useEffect(() => {
    try {
      localStorage.setItem(MASTERED_KEY, JSON.stringify(masteredIds));
    } catch {
      // ignore storage failure
    }
  }, [masteredIds]);

  const toggleMastered = useCallback((id: number) => {
    setMasteredIds((prev) => (prev.includes(id) ? prev.filter((x) => x !== id) : [...prev, id]));
  }, []);

  useEffect(() => {
    document.documentElement.classList.toggle('dark', isDark);
  }, [isDark]);

  useEffect(() => {
    const ids = ['observatory', 'curriculum', 'sandbox', 'simulations', 'diagnostics', 'benchmarks', 'assessment'];
    const els = ids.map((id) => document.getElementById(id)).filter((el): el is HTMLElement => Boolean(el));
    if (els.length === 0) return;

    const observer = new IntersectionObserver(
      (entries) => {
        const visible = entries
          .filter((entry) => entry.isIntersecting)
          .sort((a, b) => b.intersectionRatio - a.intersectionRatio);
        if (visible.length > 0 && visible[0].target.id) {
          setActiveSection(visible[0].target.id);
        }
      },
      { rootMargin: '-25% 0px -55% 0px', threshold: [0.05, 0.25, 0.5] }
    );

    els.forEach((el) => observer.observe(el));
    return () => observer.disconnect();
  }, []);

  const handleSelectGroup = useCallback((grp: 'All' | TopicGroup) => {
    setSelectedGroup(grp);
    if (grp !== 'All') {
      const first = TOPICS_19.find((t) => t.group === grp);
      if (first) setActiveTopicId(first.id);
    }
  }, []);

  const handleSelectTopicFromOrbit = useCallback((topicId: number) => {
    setSelectedGroup('All');
    setActiveTopicId(topicId);
    const topic = TOPICS_19.find((t) => t.id === topicId);
    if (topic) {
      setActiveSolver(topic.labKey);
      setPresetOverride(topic.defaultDataset);
    }
    document.getElementById('curriculum')?.scrollIntoView({ behavior: 'smooth' });
  }, []);

  const handleLaunchLab = useCallback((solver: SolverKey, dataset?: string) => {
    setActiveSolver(solver);
    setPresetOverride(dataset);
    document.getElementById('sandbox')?.scrollIntoView({ behavior: 'smooth' });
  }, []);

  const handleQuizProgress = useCallback((answered: number, correct: number) => {
    setQuizStats((prev) =>
      prev.answered === answered && prev.correct === correct ? prev : { answered, correct }
    );
  }, []);

  const jumpTourStep = (nextIdx: number) => {
    const clamped = (nextIdx + TOUR_STEPS.length) % TOUR_STEPS.length;
    setTourStep(clamped);
    document.getElementById(TOUR_STEPS[clamped].targetId)?.scrollIntoView({ behavior: 'smooth' });
  };

  return (
    <div className="min-h-screen bg-[#F7F8FA] text-slate-900 dark:bg-[#0B0F17] dark:text-slate-100 transition-colors">
      <Navbar
        tourActive={tourActive}
        activeSection={activeSection}
        onToggleTour={() => {
          const next = !tourActive;
          setTourActive(next);
          if (next) jumpTourStep(0);
        }}
      />

      {tourActive && (
        <div className="bg-blue-50 dark:bg-sky-950/60 border-b border-blue-200 dark:border-sky-800 px-6 py-3">
          <div className="max-w-[1440px] mx-auto flex flex-wrap items-center justify-between gap-4">
            <div className="text-sm">
              <span className="font-mono-tabular font-bold text-blue-800 dark:text-sky-300 mr-2">
                {TOUR_STEPS[tourStep].title}
              </span>
              <span className="text-slate-700 dark:text-slate-300">
                {TOUR_STEPS[tourStep].caption}
              </span>
            </div>
            <div className="flex items-center gap-2 shrink-0">
              <button
                type="button"
                onClick={() => jumpTourStep(tourStep - 1)}
                className="px-3 py-1 text-xs font-medium rounded border border-blue-300 dark:border-sky-700 text-blue-900 dark:text-sky-200 cursor-pointer"
              >
                Previous
              </button>
              <button
                type="button"
                onClick={() => jumpTourStep(tourStep + 1)}
                className="px-3 py-1 text-xs font-semibold rounded bg-blue-700 text-white dark:bg-sky-500 dark:text-slate-950 cursor-pointer"
              >
                Next Stop
              </button>
            </div>
          </div>
        </div>
      )}

      <main>
        <Observatory4D
          selectedGroup={selectedGroup}
          onSelectGroup={handleSelectGroup}
          onSelectTopic={handleSelectTopicFromOrbit}
          isDark={isDark}
          onToggleTheme={() => setIsDark((d) => !d)}
          masteredCount={masteredIds.length}
          activeSolverLabel={SOLVER_LABELS[activeSolver] || activeSolver}
          activePresetLabel={presetOverride || 'custom'}
          quizCorrect={quizStats.correct}
          quizAnswered={quizStats.answered}
          quizTotal={QUIZ_QUESTIONS.length}
        />

        <CurriculumExplorer
          activeTopicId={activeTopicId}
          selectedGroup={selectedGroup}
          onSelectGroup={handleSelectGroup}
          onSelectTopic={setActiveTopicId}
          onLaunchLab={handleLaunchLab}
          masteredIds={masteredIds}
          onToggleMastered={toggleMastered}
        />

        <InteractiveMLLab
          activeSolver={activeSolver}
          onChangeSolver={(s) => {
            setPresetOverride(undefined);
            setActiveSolver(s);
          }}
          presetOverride={presetOverride}
        />

        <SimulationStudio />

        <MathDiagnostics />

        <BenchmarkSuite onLaunchLab={handleLaunchLab} />

        <AssessmentCenter
          onProgressChange={handleQuizProgress}
        />
      </main>

      <footer className="border-t border-slate-200 dark:border-slate-800 bg-white dark:bg-[#0D121C] py-8 px-6 text-xs text-slate-500 dark:text-slate-400">
        <div className="max-w-[1440px] mx-auto flex flex-wrap items-center justify-between gap-4">
          <span>MATH 461 Spatial ML Atelier · Client-Side Numerical &amp; Geometric Laboratory</span>
          <div className="flex flex-wrap items-center gap-5">
            <a href="#observatory" className="hover:text-slate-900 dark:hover:text-slate-200 transition-colors">Observatory</a>
            <a href="#curriculum" className="hover:text-slate-900 dark:hover:text-slate-200 transition-colors">Curriculum</a>
            <a href="#sandbox" className="hover:text-slate-900 dark:hover:text-slate-200 transition-colors">Sandbox</a>
            <a href="#simulations" className="hover:text-slate-900 dark:hover:text-slate-200 transition-colors">Simulations</a>
            <a href="#diagnostics" className="hover:text-slate-900 dark:hover:text-slate-200 transition-colors">Diagnostics</a>
            <a href="#benchmarks" className="hover:text-slate-900 dark:hover:text-slate-200 transition-colors">Benchmarks</a>
            <a href="#assessment" className="hover:text-slate-900 dark:hover:text-slate-200 transition-colors">Assessment</a>
          </div>
        </div>
      </footer>
    </div>
  );
}
