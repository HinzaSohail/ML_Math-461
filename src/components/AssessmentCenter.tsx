import { useEffect, useMemo, useRef, useState } from 'react';
import { QUIZ_QUESTIONS, VIVA_CARDS, type TopicGroup } from '../data/curriculum';

const STORAGE_KEY = 'math461_atelier_quiz_v1';
const EXAM_TRACKS: TopicGroup[] = ['Foundations', 'Supervised', 'Unsupervised', 'Vision'];

interface AssessmentCenterProps {
  onProgressChange?: (answered: number, correct: number) => void;
}

export function AssessmentCenter({ onProgressChange }: AssessmentCenterProps) {
  const onProgressRef = useRef(onProgressChange);
  onProgressRef.current = onProgressChange;
  const [answers, setAnswers] = useState<Record<number, number>>(() => {
    try {
      const raw = localStorage.getItem(STORAGE_KEY);
      return raw ? JSON.parse(raw) : {};
    } catch {
      return {};
    }
  });
  const [filter, setFilter] = useState<'All' | 'Missed' | TopicGroup>('All');
  const [revealedViva, setRevealedViva] = useState<Record<number, boolean>>({});
  const [sprintActive, setSprintActive] = useState(false);
  const [secondsLeft, setSecondsLeft] = useState(300);

  useEffect(() => {
    try {
      localStorage.setItem(STORAGE_KEY, JSON.stringify(answers));
    } catch {
      // ignore storage quota errors
    }
  }, [answers]);

  useEffect(() => {
    if (!sprintActive) return;
    const id = window.setInterval(() => {
      setSecondsLeft((prev) => {
        if (prev <= 1) {
          setSprintActive(false);
          return 0;
        }
        return prev - 1;
      });
    }, 1000);
    return () => window.clearInterval(id);
  }, [sprintActive]);

  const answeredCount = Object.keys(answers).length;
  const correctCount = Object.entries(answers).reduce((acc, [idStr, picked]) => {
    const q = QUIZ_QUESTIONS.find((item) => item.id === Number(idStr));
    return q && q.correctIndex === picked ? acc + 1 : acc;
  }, 0);
  const pct = Math.round((correctCount / QUIZ_QUESTIONS.length) * 100);

  useEffect(() => {
    onProgressRef.current?.(answeredCount, correctCount);
  }, [answeredCount, correctCount]);

  const trackBreakdown = useMemo(() => {
    return EXAM_TRACKS.map((group) => {
      const qs = QUIZ_QUESTIONS.filter((q) => q.group === group);
      const ans = qs.filter((q) => answers[q.id] !== undefined).length;
      const cor = qs.filter((q) => answers[q.id] === q.correctIndex).length;
      return {
        group,
        total: qs.length,
        answered: ans,
        correct: cor,
        pct: qs.length > 0 ? Math.round((cor / qs.length) * 100) : 0
      };
    });
  }, [answers]);

  const visibleQuestions = QUIZ_QUESTIONS.filter((q) => {
    if (filter === 'All') return true;
    if (filter === 'Missed') {
      const picked = answers[q.id];
      return picked !== undefined && picked !== q.correctIndex;
    }
    return q.group === filter;
  });

  const allVivaRevealed = VIVA_CARDS.every((c) => revealedViva[c.id]);
  const mins = String(Math.floor(secondsLeft / 60)).padStart(2, '0');
  const secs = String(secondsLeft % 60).padStart(2, '0');

  const jumpToQuestion = (id: number) => {
    if (filter !== 'All') setFilter('All');
    window.setTimeout(() => {
      document.getElementById(`quiz-q-${id}`)?.scrollIntoView({ behavior: 'smooth', block: 'center' });
    }, 30);
  };

  return (
    <section id="assessment" className="py-14">
      <div className="max-w-[1440px] mx-auto px-6">
        <div className="flex flex-col lg:flex-row lg:items-end justify-between gap-4 mb-6">
          <div>
            <div className="text-xs font-mono-tabular text-blue-700 dark:text-sky-400 font-semibold mb-1.5">
              07. Mastery Exam &amp; Oral Defense · Timed Sprint · Missed-Question Drill
            </div>
            <h2 className="font-display text-2xl sm:text-3xl font-bold text-slate-900 dark:text-slate-50">
              Self-Graded Assessment &amp; Viva Readiness
            </h2>
          </div>

          <div className="flex flex-wrap items-center gap-3 text-sm font-mono-tabular">
            <span className="text-emerald-700 dark:text-emerald-400 font-semibold">
              Score: {correctCount} / {QUIZ_QUESTIONS.length} ({pct}%)
            </span>
            <span className="text-slate-400">·</span>
            <span className="text-slate-600 dark:text-slate-300">
              {answeredCount} of 32 Answered
            </span>
            <button
              type="button"
              onClick={() => {
                if (sprintActive) {
                  setSprintActive(false);
                } else {
                  if (secondsLeft === 0) setSecondsLeft(300);
                  setSprintActive(true);
                }
              }}
              className={`px-3 py-1.5 text-xs font-semibold rounded-md border cursor-pointer ${
                sprintActive
                  ? 'bg-amber-600 text-white border-amber-600'
                  : 'border-slate-200 dark:border-slate-700 text-slate-700 dark:text-slate-200'
              }`}
            >
              {sprintActive ? `Pause Sprint (${mins}:${secs})` : `5-Min Sprint (${mins}:${secs})`}
            </button>
            <button
              type="button"
              onClick={() => {
                setAnswers({});
                setSecondsLeft(300);
                setSprintActive(false);
              }}
              className="px-3 py-1.5 text-xs font-medium rounded-md border border-slate-200 dark:border-slate-700 text-slate-700 dark:text-slate-200 hover:border-rose-500 cursor-pointer"
            >
              Reset Exam
            </button>
          </div>
        </div>

        {/* Readiness Overview Dashboard + 32-Item Status Matrix */}
        <div className="bg-white dark:bg-slate-900 border border-slate-200 dark:border-slate-800 rounded-xl overflow-hidden mb-6">
          <div className="grid grid-cols-2 lg:grid-cols-4 divide-y lg:divide-y-0 lg:divide-x divide-slate-200 dark:divide-slate-800 border-b border-slate-200 dark:border-slate-800">
            {trackBreakdown.map((tb) => (
              <button
                key={tb.group}
                type="button"
                onClick={() => setFilter(filter === tb.group ? 'All' : tb.group)}
                className={`text-left px-5 py-3.5 transition-colors cursor-pointer ${
                  filter === tb.group ? 'bg-blue-50/70 dark:bg-sky-950/25' : 'hover:bg-slate-50 dark:hover:bg-slate-800/40'
                }`}
              >
                <div className="flex items-center justify-between text-xs font-mono-tabular mb-1.5">
                  <span className={`font-semibold ${filter === tb.group ? 'text-blue-700 dark:text-sky-400' : 'text-slate-800 dark:text-slate-200'}`}>
                    {tb.group}
                  </span>
                  <span className="text-slate-500 dark:text-slate-400">
                    {tb.correct}/{tb.total} correct ({tb.pct}%)
                  </span>
                </div>
                <div className="h-1.5 w-full rounded-full bg-slate-100 dark:bg-slate-800 overflow-hidden">
                  <div
                    className="h-full bg-emerald-600 dark:bg-emerald-400 transition-all duration-300"
                    style={{ width: `${tb.pct}%` }}
                  />
                </div>
              </button>
            ))}
          </div>

          <div className="px-5 py-3 flex flex-wrap items-center justify-between gap-3 bg-slate-50/60 dark:bg-slate-800/25">
            <span className="text-[11px] font-mono-tabular text-slate-500 dark:text-slate-400">
              Quick Question Navigator (01–32) · ✓ Correct · ✗ Review · · Open
            </span>
            <div className="flex flex-wrap gap-1">
              {QUIZ_QUESTIONS.map((q) => {
                const picked = answers[q.id];
                const answered = picked !== undefined;
                const ok = answered && picked === q.correctIndex;
                return (
                  <button
                    key={q.id}
                    type="button"
                    onClick={() => jumpToQuestion(q.id)}
                    title={`Jump to Question ${q.id} (${q.group})`}
                    className={`w-7 h-7 rounded text-[11px] font-mono-tabular font-semibold border transition-colors cursor-pointer ${
                      !answered
                        ? 'bg-white dark:bg-slate-900 border-slate-200 dark:border-slate-700 text-slate-500 dark:text-slate-400 hover:border-blue-600'
                        : ok
                          ? 'bg-emerald-50 dark:bg-emerald-950/60 border-emerald-500 text-emerald-700 dark:text-emerald-300'
                          : 'bg-rose-50 dark:bg-rose-950/60 border-rose-500 text-rose-700 dark:text-rose-300'
                    }`}
                  >
                    {String(q.id).padStart(2, '0')}
                  </button>
                );
              })}
            </div>
          </div>
        </div>

        <div className="flex flex-wrap gap-1 p-1 bg-slate-200/70 dark:bg-slate-800 rounded-lg w-fit mb-6">
          {(['All', 'Foundations', 'Supervised', 'Unsupervised', 'Vision', 'Missed'] as const).map((grp) => (
            <button
              key={grp}
              type="button"
              onClick={() => setFilter(grp)}
              className={`px-3 py-1.5 text-xs font-medium rounded-md transition-colors whitespace-nowrap shrink-0 cursor-pointer ${
                filter === grp
                  ? 'bg-white text-slate-900 shadow-xs dark:bg-slate-900 dark:text-sky-400'
                  : 'text-slate-600 hover:text-slate-900 dark:text-slate-400 dark:hover:text-slate-100'
              }`}
            >
              {grp === 'Missed' ? 'Missed Only' : grp}
            </button>
          ))}
        </div>

        {visibleQuestions.length === 0 ? (
          <div className="bg-white dark:bg-slate-900 border border-slate-200 dark:border-slate-800 rounded-xl p-8 text-center text-sm text-slate-600 dark:text-slate-400 mb-12">
            No missed questions to review in this filter.
          </div>
        ) : (
          <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-3 gap-4 mb-12">
            {visibleQuestions.map((q) => {
              const picked = answers[q.id];
              const isCorrect = picked === q.correctIndex;
              return (
                <div
                  key={q.id}
                  id={`quiz-q-${q.id}`}
                  className="bg-white dark:bg-slate-900 border border-slate-200 dark:border-slate-800 rounded-xl p-5 flex flex-col justify-between scroll-mt-24"
                >
                  <div>
                    <div className="flex items-center justify-between text-xs font-mono-tabular mb-2">
                      <span className="text-slate-500 dark:text-slate-400">
                        Q{q.id} · {q.group}
                      </span>
                      {picked !== undefined && (
                        <span
                          className={
                            isCorrect
                              ? 'text-emerald-700 dark:text-emerald-400 font-semibold'
                              : 'text-rose-700 dark:text-rose-400 font-semibold'
                          }
                        >
                          {isCorrect ? '✓ Correct' : '✗ Review'}
                        </span>
                      )}
                    </div>
                    <div className="font-semibold text-sm text-slate-900 dark:text-slate-100 mb-3 leading-snug">
                      {q.question}
                    </div>
                    <div className="space-y-1.5">
                      {q.options.map((opt, idx) => {
                        let btnStyle =
                          'border-slate-200 dark:border-slate-700 text-slate-700 dark:text-slate-300 hover:border-blue-600';
                        if (picked !== undefined) {
                          if (idx === q.correctIndex) {
                            btnStyle =
                              'border-emerald-600 bg-emerald-50 text-emerald-900 dark:bg-emerald-950/50 dark:text-emerald-300 font-semibold';
                          } else if (idx === picked) {
                            btnStyle =
                              'border-rose-600 bg-rose-50 text-rose-900 dark:bg-rose-950/50 dark:text-rose-300';
                          }
                        }
                        return (
                          <button
                            key={opt}
                            type="button"
                            onClick={() => setAnswers((prev) => ({ ...prev, [q.id]: idx }))}
                            className={`w-full text-left px-3 py-2 rounded-lg border text-xs transition-colors cursor-pointer ${btnStyle}`}
                          >
                            {opt}
                          </button>
                        );
                      })}
                    </div>
                  </div>

                  {picked !== undefined && (
                    <p className="mt-3 pt-3 border-t border-slate-200 dark:border-slate-800 text-xs text-slate-600 dark:text-slate-400 leading-relaxed">
                      {q.explanation}
                    </p>
                  )}
                </div>
              );
            })}
          </div>
        )}

        {/* Viva Defense Flashcard Trainer */}
        <div>
          <div className="flex flex-wrap items-center justify-between gap-4 mb-4">
            <h3 className="font-display text-xl font-bold text-slate-900 dark:text-slate-50">
              Interactive Viva Defense Trainer
            </h3>
            <button
              type="button"
              onClick={() => {
                const next: Record<number, boolean> = {};
                if (!allVivaRevealed) {
                  VIVA_CARDS.forEach((c) => { next[c.id] = true; });
                }
                setRevealedViva(next);
              }}
              className="px-3 py-1.5 text-xs font-medium rounded-md border border-slate-200 dark:border-slate-700 text-slate-700 dark:text-slate-200 hover:border-blue-600 cursor-pointer"
            >
              {allVivaRevealed ? 'Collapse All Answers' : 'Reveal All Answers'}
            </button>
          </div>
          <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-3 gap-4">
            {VIVA_CARDS.map((card) => {
              const open = !!revealedViva[card.id];
              return (
                <div
                  key={card.id}
                  className="bg-white dark:bg-slate-900 border border-slate-200 dark:border-slate-800 rounded-xl p-5 flex flex-col justify-between"
                >
                  <div>
                    <div className="text-xs font-mono-tabular text-blue-700 dark:text-sky-400 mb-1.5">
                      {card.category}
                    </div>
                    <div className="font-semibold text-sm text-slate-900 dark:text-slate-100 leading-snug mb-3">
                      {card.question}
                    </div>
                    {open && (
                      <p className="text-xs text-slate-700 dark:text-slate-300 leading-relaxed pt-3 border-t border-slate-200 dark:border-slate-800">
                        {card.defense}
                      </p>
                    )}
                  </div>

                  <button
                    type="button"
                    onClick={() => setRevealedViva((prev) => ({ ...prev, [card.id]: !open }))}
                    className="mt-4 w-full py-2 text-xs font-semibold rounded-lg border border-slate-200 dark:border-slate-700 text-slate-800 dark:text-slate-200 hover:border-blue-600 cursor-pointer"
                  >
                    {open ? 'Hide Defense Answer' : 'Reveal Defense Answer'}
                  </button>
                </div>
              );
            })}
          </div>
        </div>
      </div>
    </section>
  );
}
