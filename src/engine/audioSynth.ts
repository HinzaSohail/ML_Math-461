let audioCtx: AudioContext | null = null;
let lastStepSoundTs = 0;

// C-major pentatonic frequencies across two octaves for pleasant, fatigue-free harmonic steps
const PENTATONIC_HZ = [261.63, 293.66, 329.63, 392.0, 440.0, 523.25, 587.33, 659.25, 783.99];

function getContext(): AudioContext | null {
  if (typeof window === 'undefined') return null;
  const Ctor =
    window.AudioContext ||
    (window as unknown as { webkitAudioContext?: typeof AudioContext }).webkitAudioContext;
  if (!Ctor) return null;
  if (!audioCtx) {
    audioCtx = new Ctor();
  }
  if (audioCtx.state === 'suspended') {
    audioCtx.resume().catch(() => {});
  }
  return audioCtx;
}

export function unlockAudio(): void {
  getContext();
}

export function playOptimizerStepTone(
  enabled: boolean,
  lossVal: number,
  gradNorm: number,
  accentIndex = 0
): void {
  if (!enabled) return;
  const nowMs = performance.now();
  if (nowMs - lastStepSoundTs < 75) return;
  lastStepSoundTs = nowMs;

  const ctx = getContext();
  if (!ctx || ctx.state !== 'running') return;

  const t = ctx.currentTime;
  const clampedLoss = Math.max(0, Math.min(1, lossVal / 2.2));
  const noteIdx = Math.min(
    PENTATONIC_HZ.length - 1,
    Math.max(0, Math.round(clampedLoss * (PENTATONIC_HZ.length - 1)))
  );
  const detuneRatio = accentIndex === 0 ? 1 : accentIndex === 1 ? 1.004 : 0.996;
  const freq = PENTATONIC_HZ[noteIdx] * detuneRatio;

  const osc = ctx.createOscillator();
  const filter = ctx.createBiquadFilter();
  const gain = ctx.createGain();

  osc.type = gradNorm > 0.7 ? 'triangle' : 'sine';
  osc.frequency.setValueAtTime(freq, t);
  osc.frequency.exponentialRampToValueAtTime(Math.max(110, freq * 0.94), t + 0.055);

  filter.type = 'lowpass';
  filter.frequency.setValueAtTime(900 + Math.min(1800, gradNorm * 850), t);

  const peakGain = Math.min(0.055, 0.018 + Math.min(1, gradNorm) * 0.028);
  gain.gain.setValueAtTime(0.0001, t);
  gain.gain.linearRampToValueAtTime(peakGain, t + 0.008);
  gain.gain.exponentialRampToValueAtTime(0.0001, t + 0.062);

  osc.connect(filter);
  filter.connect(gain);
  gain.connect(ctx.destination);

  osc.start(t);
  osc.stop(t + 0.068);
}

export function playProbeTone(
  enabled: boolean,
  regime: 'Convex Valley' | 'Saddle Point' | 'Concave Peak' | 'Flat / Degenerate',
  lossVal: number
): void {
  if (!enabled) return;
  const ctx = getContext();
  if (!ctx || ctx.state !== 'running') return;

  const t = ctx.currentTime;
  const baseHz =
    regime === 'Convex Valley'
      ? 392.0
      : regime === 'Saddle Point'
        ? 329.63
        : regime === 'Concave Peak'
          ? 587.33
          : 261.63;
  const interval = regime === 'Convex Valley' ? 1.5 : regime === 'Saddle Point' ? 1.334 : 1.25;
  const shift = 1 + Math.max(-0.15, Math.min(0.2, (lossVal - 0.5) * 0.1));

  [baseHz * shift, baseHz * interval * shift].forEach((freq, idx) => {
    const osc = ctx.createOscillator();
    const gain = ctx.createGain();
    const start = t + idx * 0.032;
    osc.type = 'sine';
    osc.frequency.setValueAtTime(freq, start);

    gain.gain.setValueAtTime(0.0001, start);
    gain.gain.linearRampToValueAtTime(0.045, start + 0.01);
    gain.gain.exponentialRampToValueAtTime(0.0001, start + 0.16);

    osc.connect(gain);
    gain.connect(ctx.destination);
    osc.start(start);
    osc.stop(start + 0.17);
  });
}

export function playConvergenceChord(enabled: boolean, role: 'SGD' | 'Momentum' | 'Adam' | 'Probe' | 'MLP' = 'Adam'): void {
  if (!enabled) return;
  const ctx = getContext();
  if (!ctx || ctx.state !== 'running') return;

  const t = ctx.currentTime;
  const root =
    role === 'Adam'
      ? 523.25
      : role === 'Momentum'
        ? 440.0
        : role === 'SGD'
          ? 392.0
          : role === 'MLP'
            ? 587.33
            : 493.88;
  // Major 9th arpeggio ratios
  const ratios = [1, 1.25, 1.5, 1.875];

  ratios.forEach((ratio, idx) => {
    const osc = ctx.createOscillator();
    const filter = ctx.createBiquadFilter();
    const gain = ctx.createGain();
    const start = t + idx * 0.045;

    osc.type = idx % 2 === 0 ? 'sine' : 'triangle';
    osc.frequency.setValueAtTime(root * ratio, start);

    filter.type = 'lowpass';
    filter.frequency.setValueAtTime(2200, start);

    gain.gain.setValueAtTime(0.0001, start);
    gain.gain.linearRampToValueAtTime(0.048, start + 0.014);
    gain.gain.exponentialRampToValueAtTime(0.0001, start + 0.34);

    osc.connect(filter);
    filter.connect(gain);
    gain.connect(ctx.destination);

    osc.start(start);
    osc.stop(start + 0.36);
  });
}
