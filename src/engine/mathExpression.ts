export interface EvalParams {
  x: number;
  z: number;
  a: number;
  w: number;
  k: number;
}

type ExprNode =
  | { type: 'num'; val: number }
  | { type: 'var'; name: 'x' | 'z' | 'a' | 'w' | 'k' }
  | { type: 'unary'; op: '-' | '+'; arg: ExprNode }
  | { type: 'bin'; op: '+' | '-' | '*' | '/' | '^'; left: ExprNode; right: ExprNode }
  | { type: 'call'; fn: string; arg: ExprNode };

type Token =
  | { type: 'num'; val: number }
  | { type: 'ident'; name: string }
  | { type: 'op'; op: string }
  | { type: 'lparen' }
  | { type: 'rparen' };

export interface CompiledLossEquation {
  ok: true;
  evaluate: (p: EvalParams) => number;
  latex: string;
}

export interface CompileLossError {
  ok: false;
  error: string;
}

export interface LandscapePreset {
  id: string;
  label: string;
  equation: string;
  latex: string;
  a: number;
  w: number;
  k: number;
  summary: string;
}

export const NON_CONVEX_PRESETS: LandscapePreset[] = [
  {
    id: 'rastrigin',
    label: 'Rastrigin Ripples',
    equation: 'k*(x^2 + z^2) + a*(2 - cos(w*x) - cos(w*z))',
    latex: 'L(x, z) = k(x^2 + z^2) + a\\bigl(2 - \\cos(\\omega x) - \\cos(\\omega z)\\bigr)',
    a: 0.35,
    w: 3.1,
    k: 0.35,
    summary: 'Multimodal grid of local minima trapped around a global quadratic basin.'
  },
  {
    id: 'himmelblau',
    label: 'Himmelblau 4-Minima',
    equation: 'a*((1.6*x)^2 + (1.6*z) - 1.8)^2 + k*((1.6*x) + (1.6*z)^2 - 1.4)^2',
    latex: 'L(x, z) = a\\bigl((1.6x)^2 + 1.6z - 1.8\\bigr)^2 + k\\bigl(1.6x + (1.6z)^2 - 1.4\\bigr)^2',
    a: 0.22,
    w: 2.6,
    k: 0.22,
    summary: 'Classic quartic surface featuring four distinct symmetric local valleys and a central ridge.'
  },
  {
    id: 'monkey',
    label: 'Monkey Saddle',
    equation: 'a*(x^3 - 3*x*z^2) + k*(x^4 + z^4)',
    latex: 'L(x, z) = a(x^3 - 3xz^2) + k(x^4 + z^4)',
    a: 0.55,
    w: 2.0,
    k: 0.16,
    summary: 'Degenerate higher-order saddle point at the origin where Hessian vanishes (λ₁ = λ₂ = 0).'
  },
  {
    id: 'double_well',
    label: 'Double-Well Coupled',
    equation: 'k*(x^4 - 2.1*x^2 + z^2) + a*sin(w*x*z)',
    latex: 'L(x, z) = k(x^4 - 2.1x^2 + z^2) + a\\sin(\\omega x z)',
    a: 0.32,
    w: 2.2,
    k: 0.42,
    summary: 'Symmetric twin minima separated by an energy barrier and twisted by cross-term coupling.'
  },
  {
    id: 'gaussian_traps',
    label: 'Gaussian Traps',
    equation: 'k*(x^2 + z^2) - a*exp(-((x-0.65)^2 + (z-0.5)^2)*w) - a*0.8*exp(-((x+0.7)^2 + (z+0.55)^2)*w)',
    latex: 'L(x, z) = k(x^2+z^2) - a e^{-\\omega((x-0.65)^2+(z-0.5)^2)} - 0.8a e^{-\\omega((x+0.7)^2+(z+0.55)^2)}',
    a: 0.95,
    w: 3.4,
    k: 0.35,
    summary: 'Competing sharp Gaussian wells embedded in a global convex regularizer.'
  }
];

const SUPPORTED_FNS = new Set(['sin', 'cos', 'tan', 'exp', 'log', 'ln', 'abs', 'sqrt', 'tanh', 'sinh', 'cosh']);

function tokenize(input: string): Token[] | string {
  const tokens: Token[] = [];
  let i = 0;
  const s = input.trim();
  while (i < s.length) {
    const ch = s[i];
    if (/\s/.test(ch)) {
      i++;
      continue;
    }
    if ((ch >= '0' && ch <= '9') || ch === '.') {
      let end = i;
      let dotSeen = false;
      while (end < s.length && ((s[end] >= '0' && s[end] <= '9') || (s[end] === '.' && !dotSeen))) {
        if (s[end] === '.') dotSeen = true;
        end++;
      }
      const val = Number(s.slice(i, end));
      if (!Number.isFinite(val)) return `Invalid number "${s.slice(i, end)}"`;
      tokens.push({ type: 'num', val });
      i = end;
      continue;
    }
    if (/[a-zA-Z_]/.test(ch)) {
      let end = i;
      while (end < s.length && /[a-zA-Z0-9_]/.test(s[end])) end++;
      tokens.push({ type: 'ident', name: s.slice(i, end).toLowerCase() });
      i = end;
      continue;
    }
    if ('+-*/^'.includes(ch)) {
      tokens.push({ type: 'op', op: ch });
      i++;
      continue;
    }
    if (ch === '(') {
      tokens.push({ type: 'lparen' });
      i++;
      continue;
    }
    if (ch === ')') {
      tokens.push({ type: 'rparen' });
      i++;
      continue;
    }
    return `Unsupported character "${ch}"`;
  }
  return tokens;
}

function insertImplicitMul(raw: Token[]): Token[] {
  const out: Token[] = [];
  const isValueEnd = (t: Token) =>
    t.type === 'num' || t.type === 'rparen' || (t.type === 'ident' && !SUPPORTED_FNS.has(t.name));
  const isValueStart = (t: Token) => t.type === 'num' || t.type === 'lparen' || t.type === 'ident';

  for (let i = 0; i < raw.length; i++) {
    const cur = raw[i];
    if (out.length > 0) {
      const prev = out[out.length - 1];
      if (isValueEnd(prev) && isValueStart(cur)) {
        out.push({ type: 'op', op: '*' });
      }
    }
    out.push(cur);
  }
  return out;
}

export function compileLossEquation(rawInput: string): CompiledLossEquation | CompileLossError {
  const trimmed = rawInput.trim();
  if (!trimmed) return { ok: false, error: 'Enter an equation in x and z, e.g. 0.3*(x^2+z^2) + 0.4*sin(3*x)*cos(3*z)' };

  const tokOrErr = tokenize(trimmed);
  if (typeof tokOrErr === 'string') return { ok: false, error: tokOrErr };

  const tokens = insertImplicitMul(tokOrErr);
  let pos = 0;

  const peek = () => tokens[pos];
  const consume = () => tokens[pos++];

  const parseExpr = (): ExprNode | string => parseAddSub();

  const parseAddSub = (): ExprNode | string => {
    let left = parseMulDiv();
    if (typeof left === 'string') return left;
    while (peek()?.type === 'op' && (peek() as { op: string }).op.match(/^[+-]$/)) {
      const op = (consume() as { op: '+' | '-' }).op;
      const right = parseMulDiv();
      if (typeof right === 'string') return right;
      left = { type: 'bin', op, left, right };
    }
    return left;
  };

  const parseMulDiv = (): ExprNode | string => {
    let left = parseUnary();
    if (typeof left === 'string') return left;
    while (peek()?.type === 'op' && (peek() as { op: string }).op.match(/^[*/]$/)) {
      const op = (consume() as { op: '*' | '/' }).op;
      const right = parseUnary();
      if (typeof right === 'string') return right;
      left = { type: 'bin', op, left, right };
    }
    return left;
  };

  const parseUnary = (): ExprNode | string => {
    const t = peek();
    if (t?.type === 'op' && (t.op === '+' || t.op === '-')) {
      consume();
      const arg = parseUnary();
      if (typeof arg === 'string') return arg;
      return { type: 'unary', op: t.op, arg };
    }
    return parsePow();
  };

  const parsePow = (): ExprNode | string => {
    const base = parsePrimary();
    if (typeof base === 'string') return base;
    const t = peek();
    if (t?.type === 'op' && t.op === '^') {
      consume();
      const exp = parseUnary();
      if (typeof exp === 'string') return exp;
      return { type: 'bin', op: '^', left: base, right: exp };
    }
    return base;
  };

  const parsePrimary = (): ExprNode | string => {
    const t = peek();
    if (!t) return 'Unexpected end of equation';
    if (t.type === 'num') {
      consume();
      return { type: 'num', val: t.val };
    }
    if (t.type === 'lparen') {
      consume();
      const inner = parseExpr();
      if (typeof inner === 'string') return inner;
      if (peek()?.type !== 'rparen') return 'Missing closing ")"';
      consume();
      return inner;
    }
    if (t.type === 'ident') {
      consume();
      const name = t.name;
      if (SUPPORTED_FNS.has(name)) {
        if (peek()?.type !== 'lparen') return `Function ${name} requires parentheses: ${name}(...)`;
        consume();
        const arg = parseExpr();
        if (typeof arg === 'string') return arg;
        if (peek()?.type !== 'rparen') return `Missing ")" after ${name}(...)`;
        consume();
        return { type: 'call', fn: name, arg };
      }
      if (name === 'pi') return { type: 'num', val: Math.PI };
      if (name === 'e') return { type: 'num', val: Math.E };
      if (name === 'x' || name === 'z' || name === 'a' || name === 'w' || name === 'k') {
        return { type: 'var', name };
      }
      if (name === 'y') return { type: 'var', name: 'z' };
      return `Unknown symbol "${name}". Use x, z (or y), a, w, k.`;
    }
    return 'Unexpected operator';
  };

  const ast = parseExpr();
  if (typeof ast === 'string') return { ok: false, error: ast };
  if (pos < tokens.length) return { ok: false, error: 'Unexpected trailing syntax' };

  const evalNode = (node: ExprNode, p: EvalParams): number => {
    switch (node.type) {
      case 'num':
        return node.val;
      case 'var':
        return p[node.name];
      case 'unary':
        return node.op === '-' ? -evalNode(node.arg, p) : evalNode(node.arg, p);
      case 'bin': {
        const l = evalNode(node.left, p);
        const r = evalNode(node.right, p);
        if (node.op === '+') return l + r;
        if (node.op === '-') return l - r;
        if (node.op === '*') return l * r;
        if (node.op === '/') return Math.abs(r) < 1e-6 ? l / (r >= 0 ? 1e-6 : -1e-6) : l / r;
        return Math.pow(l, r);
      }
      case 'call': {
        const v = evalNode(node.arg, p);
        switch (node.fn) {
          case 'sin':
            return Math.sin(v);
          case 'cos':
            return Math.cos(v);
          case 'tan':
            return Math.max(-8, Math.min(8, Math.tan(v)));
          case 'exp':
            return Math.exp(Math.max(-12, Math.min(8, v)));
          case 'log':
          case 'ln':
            return Math.log(Math.max(1e-5, Math.abs(v)));
          case 'abs':
            return Math.abs(v);
          case 'sqrt':
            return Math.sqrt(Math.max(0, v));
          case 'tanh':
            return Math.tanh(v);
          case 'sinh':
            return Math.sinh(Math.max(-8, Math.min(8, v)));
          case 'cosh':
            return Math.cosh(Math.max(-8, Math.min(8, v)));
          default:
            return v;
        }
      }
    }
  };

  const evaluate = (p: EvalParams): number => {
    const val = evalNode(ast, p);
    if (!Number.isFinite(val)) return 0;
    return Math.max(-12, Math.min(12, val));
  };

  return {
    ok: true,
    evaluate,
    latex: `L(x, z) = ${toLatexString(trimmed)}`
  };
}

function toLatexString(expr: string): string {
  return expr
    .replace(/\bpi\b/gi, '\\pi')
    .replace(/\b(sin|cos|tan|exp|log|ln|tanh|sinh|cosh|abs|sqrt)\b/gi, (m) =>
      m.toLowerCase() === 'abs' ? '\\lvert\\cdot\\rvert ' : `\\${m.toLowerCase()}`
    )
    .replace(/\bw\b/g, '\\omega')
    .replace(/\s*\*\s*/g, ' ');
}

export interface LocalGeometryTelemetry {
  loss: number;
  gx: number;
  gz: number;
  gradNorm: number;
  lambda1: number;
  lambda2: number;
  regime: 'Convex Valley' | 'Saddle Point' | 'Concave Peak' | 'Flat / Degenerate';
}

export function analyzeLocalGeometry(
  evaluate: (p: EvalParams) => number,
  x: number,
  z: number,
  a: number,
  w: number,
  k: number
): LocalGeometryTelemetry {
  const h = 1e-3;
  const f00 = evaluate({ x, z, a, w, k });
  const fxP = evaluate({ x: x + h, z, a, w, k });
  const fxM = evaluate({ x: x - h, z, a, w, k });
  const fzP = evaluate({ x, z: z + h, a, w, k });
  const fzM = evaluate({ x, z: z - h, a, w, k });

  const gx = (fxP - fxM) / (2 * h);
  const gz = (fzP - fzM) / (2 * h);

  const hxx = (fxP - 2 * f00 + fxM) / (h * h);
  const hzz = (fzP - 2 * f00 + fzM) / (h * h);
  const fPP = evaluate({ x: x + h, z: z + h, a, w, k });
  const fPM = evaluate({ x: x + h, z: z - h, a, w, k });
  const fMP = evaluate({ x: x - h, z: z + h, a, w, k });
  const fMM = evaluate({ x: x - h, z: z - h, a, w, k });
  const hxz = (fPP - fPM - fMP + fMM) / (4 * h * h);

  const tr = hxx + hzz;
  const det = hxx * hzz - hxz * hxz;
  const disc = Math.sqrt(Math.max(0, tr * tr - 4 * det));
  const lambda1 = 0.5 * (tr + disc);
  const lambda2 = 0.5 * (tr - disc);

  let regime: LocalGeometryTelemetry['regime'] = 'Flat / Degenerate';
  if (lambda1 > 0.04 && lambda2 > 0.04) regime = 'Convex Valley';
  else if (lambda1 < -0.04 && lambda2 < -0.04) regime = 'Concave Peak';
  else if (lambda1 * lambda2 < -0.002) regime = 'Saddle Point';

  return {
    loss: f00,
    gx,
    gz,
    gradNorm: Math.hypot(gx, gz),
    lambda1,
    lambda2,
    regime
  };
}
