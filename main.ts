// Nonogram solver: exact line propagation + belief propagation with
// decimation + CDCL repair over a block-start order encoding.
// Deterministic: no clock reads; all limits are work counters.
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const I = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const O = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';

// ---------- puzzle ----------
function parsePuzzle(text) {
  const lines = text.split('\n').map(s => s.trim()).filter(s => s.length > 0);
  const [W, H] = lines[0].split(/\s+/).map(Number);
  const parseClue = s => { const a = s.split(/\s+/).map(Number); return (a.length === 1 && a[0] === 0) ? [] : a; };
  const rowClues = [], colClues = [];
  for (let r = 0; r < H; r++) rowClues.push(parseClue(lines[1 + r]));
  for (let c = 0; c < W; c++) colClues.push(parseClue(lines[1 + H + c]));
  return { W, H, rowClues, colClues };
}
function puzzleHash(p) {
  let h = 2166136261 >>> 0;
  const mix = n => { h ^= (n + 0x9e3779b9) & 0xffffffff; h = Math.imul(h, 16777619) >>> 0; };
  mix(p.W); mix(p.H);
  for (const cl of [...p.rowClues, ...p.colClues]) { mix(cl.length + 7); for (const v of cl) mix(v); }
  return h >>> 0;
}
function mulberry32(seed) {
  let a = seed >>> 0;
  return function () {
    a = (a + 0x6D2B79F5) >>> 0;
    let t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

// ---------- line automaton ----------
// States: (j,0) = j blocks done, previous cell empty/start, ready.
// (j,r) 1<=r<=len_j = inside block j with r filled placed (r==len_j: next must be empty).
function buildAutomaton(clue, L) {
  const k = clue.length;
  const startId = []; const runId = [];
  let S = 0;
  for (let j = 0; j <= k; j++) startId.push(S++);
  for (let j = 0; j < k; j++) { runId.push([]); for (let r = 1; r <= clue[j]; r++) runId[j].push(S++); }
  const t0 = new Int32Array(S).fill(-1), t1 = new Int32Array(S).fill(-1);
  const accept = new Uint8Array(S);
  for (let j = 0; j <= k; j++) {
    const s = startId[j];
    t0[s] = s;
    if (j < k) t1[s] = runId[j][0];
  }
  for (let j = 0; j < k; j++) {
    for (let r = 1; r <= clue[j]; r++) {
      const s = runId[j][r - 1];
      if (r < clue[j]) t1[s] = runId[j][r];
      else t0[s] = startId[j + 1];
    }
  }
  accept[startId[k]] = 1;
  if (k > 0) accept[runId[k - 1][clue[k - 1] - 1]] = 1;
  return { clue, L, k, S, t0, t1, accept, start: startId[0] };
}
// vals: Int8Array length L (-1 unknown, 0, 1). Returns ok; can0/can1 in scratch.
function linePossible(auto, vals, scratch) {
  const { L, S, t0, t1, accept, start } = auto;
  const fwd = scratch.fwd, bwd = scratch.bwd;
  fwd.fill(0); bwd.fill(0);
  fwd[start] = 1;
  for (let i = 0; i < L; i++) {
    const v = vals[i], base = i * S, nb = (i + 1) * S;
    for (let s = 0; s < S; s++) {
      if (!fwd[base + s]) continue;
      if (v !== 1 && t0[s] >= 0) fwd[nb + t0[s]] = 1;
      if (v !== 0 && t1[s] >= 0) fwd[nb + t1[s]] = 1;
    }
  }
  for (let s = 0; s < S; s++) if (accept[s]) bwd[L * S + s] = 1;
  for (let i = L - 1; i >= 0; i--) {
    const v = vals[i], base = i * S, nb = (i + 1) * S;
    for (let s = 0; s < S; s++) {
      let ok = 0;
      if (v !== 1 && t0[s] >= 0 && bwd[nb + t0[s]]) ok = 1;
      if (!ok && v !== 0 && t1[s] >= 0 && bwd[nb + t1[s]]) ok = 1;
      bwd[base + s] = ok;
    }
  }
  const can0 = scratch.can0, can1 = scratch.can1;
  can0.fill(0); can1.fill(0);
  let ok = true;
  for (let i = 0; i < L; i++) {
    const base = i * S, nb = (i + 1) * S;
    let c0 = 0, c1 = 0;
    for (let s = 0; s < S; s++) {
      if (!fwd[base + s]) continue;
      if (t0[s] >= 0 && bwd[nb + t0[s]]) c0 = 1;
      if (t1[s] >= 0 && bwd[nb + t1[s]]) c1 = 1;
    }
    can0[i] = c0; can1[i] = c1;
    if (!c0 && !c1) ok = false;
  }
  if (ok) {
    let any = 0; for (let s = 0; s < S; s++) if (fwd[L * S + s] && accept[s]) any = 1;
    if (!any) ok = false;
  }
  return ok;
}
// min flips to satisfy clue (for local search / scoring a grid line)
function lineMinFlips(auto, vals, scratch) {
  const { L, S, t0, t1, accept, start } = auto;
  const INF = 1e9;
  let cur = scratch.dpA, nxt = scratch.dpB;
  cur.fill(INF); cur[start] = 0;
  for (let i = 0; i < L; i++) {
    nxt.fill(INF);
    const v = vals[i];
    for (let s = 0; s < S; s++) {
      const c = cur[s]; if (c >= INF) continue;
      if (t0[s] >= 0) { const nc = c + (v === 1 ? 1 : 0); if (nc < nxt[t0[s]]) nxt[t0[s]] = nc; }
      if (t1[s] >= 0) { const nc = c + (v === 0 ? 1 : 0); if (nc < nxt[t1[s]]) nxt[t1[s]] = nc; }
    }
    const tmp = cur; cur = nxt; nxt = tmp;
  }
  let best = INF;
  for (let s = 0; s < S; s++) if (accept[s] && cur[s] < best) best = cur[s];
  return best;
}
function makeScratch(maxL, maxS) {
  return {
    fwd: new Uint8Array((maxL + 1) * maxS), bwd: new Uint8Array((maxL + 1) * maxS),
    can0: new Uint8Array(maxL), can1: new Uint8Array(maxL),
    vals: new Int8Array(maxL),
    alpha: new Float64Array((maxL + 1) * maxS), beta: new Float64Array((maxL + 1) * maxS),
    dpA: new Float64Array(maxS), dpB: new Float64Array(maxS),
    w1: new Float64Array(maxL),
  };
}

// ---------- solver state ----------
class PuzzleSolver {
  constructor(p) {
    this.p = p; this.W = p.W; this.H = p.H; this.N = p.W * p.H;
    this.lines = [];
    let maxL = 0, maxS = 0;
    for (let r = 0; r < p.H; r++) {
      const cells = new Int32Array(p.W);
      for (let c = 0; c < p.W; c++) cells[c] = r * p.W + c;
      const auto = buildAutomaton(p.rowClues[r], p.W);
      this.lines.push({ auto, cells, isRow: true, idx: r });
      maxL = Math.max(maxL, p.W); maxS = Math.max(maxS, auto.S);
    }
    for (let c = 0; c < p.W; c++) {
      const cells = new Int32Array(p.H);
      for (let r = 0; r < p.H; r++) cells[r] = r * p.W + c;
      const auto = buildAutomaton(p.colClues[c], p.H);
      this.lines.push({ auto, cells, isRow: false, idx: c });
      maxL = Math.max(maxL, p.H); maxS = Math.max(maxS, auto.S);
    }
    this.scratch = makeScratch(maxL, maxS);
    this.grid = new Int8Array(this.N).fill(-1);
    this.kind = new Uint8Array(this.N); // 0 none 1 base 2 decimated 3 derived
    this.rowMsg = new Float64Array(this.N);
    this.colMsg = new Float64Array(this.N);
    this.work = { bpOps: 0, lineOps: 0, cdclProps: 0, cdclConflicts: 0 };
    this.rng = mulberry32(puzzleHash(p));
    this.solution = null;
  }
  lineVals(line, grid) {
    const vals = this.scratch.vals;
    for (let i = 0; i < line.cells.length; i++) vals[i] = grid[line.cells[i]];
    return vals;
  }
  propagate(seedLines) {
    const inQ = new Uint8Array(this.lines.length);
    const queue = [];
    const push = li => { if (!inQ[li]) { inQ[li] = 1; queue.push(li); } };
    if (seedLines) for (const li of seedLines) push(li);
    else for (let li = 0; li < this.lines.length; li++) push(li);
    let qh = 0;
    while (qh < queue.length) {
      const li = queue[qh++]; inQ[li] = 0;
      const line = this.lines[li];
      const vals = this.lineVals(line, this.grid);
      this.work.lineOps += line.auto.L * line.auto.S;
      if (!linePossible(line.auto, vals, this.scratch)) return false;
      const { can0, can1 } = this.scratch;
      for (let i = 0; i < line.cells.length; i++) {
        const c = line.cells[i];
        if (this.grid[c] !== -1) continue;
        if (can0[i] && !can1[i]) this.setCell(c, 0, push);
        else if (can1[i] && !can0[i]) this.setCell(c, 1, push);
      }
    }
    return true;
  }
  setCell(c, v, push) {
    this.grid[c] = v;
    if (this.kind[c] === 0) this.kind[c] = 3;
    const r = (c / this.W) | 0, col = c % this.W;
    push(r); push(this.H + col);
  }
  countFixed() { let n = 0; for (let i = 0; i < this.N; i++) if (this.grid[i] !== -1) n++; return n; }
  isComplete() { return this.countFixed() === this.N; }
  verifyGrid(grid) {
    for (const line of this.lines) {
      const vals = this.lineVals(line, grid);
      if (lineMinFlips(line.auto, vals, this.scratch) !== 0) return false;
    }
    return true;
  }
  basePropagate() {
    if (!this.propagate(null)) return false;
    for (let i = 0; i < this.N; i++) if (this.grid[i] !== -1) this.kind[i] = 1;
    return true;
  }
  snapshot() { return { grid: Int8Array.from(this.grid), kind: Uint8Array.from(this.kind) }; }
  restore(s) { this.grid.set(s.grid); this.kind.set(s.kind); }
  recomputeDerived() {
    for (let i = 0; i < this.N; i++) if (this.kind[i] === 3) { this.grid[i] = -1; this.kind[i] = 0; }
    return this.propagate(null);
  }
}

// ---------- belief propagation ----------
const LOGIT_CLAMP = 30;
function sigmoid(x) { return x >= 0 ? 1 / (1 + Math.exp(-x)) : (e => e / (1 + e))(Math.exp(x)); }
// One factor->variable update for a line. Returns max |message change|, or -1 on contradiction.
PuzzleSolver.prototype.bpFactor = function (line, damping) {
  const { L, S, t0, t1, accept, start } = line.auto;
  const sc = this.scratch, alpha = sc.alpha, beta = sc.beta, w1 = sc.w1;
  const other = line.isRow ? this.colMsg : this.rowMsg;
  const mine = line.isRow ? this.rowMsg : this.colMsg;
  for (let i = 0; i < L; i++) {
    const c = line.cells[i];
    if (this.grid[c] !== -1) w1[i] = this.grid[c]; // 0 or 1 hard
    else w1[i] = sigmoid(Math.max(-LOGIT_CLAMP, Math.min(LOGIT_CLAMP, other[c])));
  }
  this.work.bpOps += 2 * L * S;
  alpha.fill(0, 0, (L + 1) * S); beta.fill(0, 0, (L + 1) * S);
  alpha[start] = 1;
  for (let i = 0; i < L; i++) {
    const base = i * S, nb = (i + 1) * S, p1 = w1[i], p0 = 1 - p1;
    let sum = 0;
    for (let s = 0; s < S; s++) {
      const a = alpha[base + s]; if (a === 0) continue;
      if (p0 > 0 && t0[s] >= 0) alpha[nb + t0[s]] += a * p0;
      if (p1 > 0 && t1[s] >= 0) alpha[nb + t1[s]] += a * p1;
    }
    for (let s = 0; s < S; s++) sum += alpha[nb + s];
    if (sum === 0) return -1;
    const inv = 1 / sum;
    for (let s = 0; s < S; s++) alpha[nb + s] *= inv;
  }
  {
    let sum = 0;
    for (let s = 0; s < S; s++) if (accept[s]) { beta[L * S + s] = 1; sum++; }
    if (sum === 0) return -1;
    const inv = 1 / sum;
    for (let s = 0; s < S; s++) beta[L * S + s] *= inv;
  }
  for (let i = L - 1; i >= 0; i--) {
    const base = i * S, nb = (i + 1) * S, p1 = w1[i], p0 = 1 - p1;
    let sum = 0;
    for (let s = 0; s < S; s++) {
      let v = 0;
      if (p0 > 0 && t0[s] >= 0) v += p0 * beta[nb + t0[s]];
      if (p1 > 0 && t1[s] >= 0) v += p1 * beta[nb + t1[s]];
      beta[base + s] = v; sum += v;
    }
    if (sum === 0) return -1;
    const inv = 1 / sum;
    for (let s = 0; s < S; s++) beta[base + s] *= inv;
  }
  let maxChange = 0;
  for (let i = 0; i < L; i++) {
    const c = line.cells[i];
    if (this.grid[c] !== -1) continue;
    const base = i * S, nb = (i + 1) * S, p1 = w1[i], p0 = 1 - p1;
    let n1 = 0, n0 = 0;
    for (let s = 0; s < S; s++) {
      const a = alpha[base + s]; if (a === 0) continue;
      if (t0[s] >= 0) n0 += a * p0 * beta[nb + t0[s]];
      if (t1[s] >= 0) n1 += a * p1 * beta[nb + t1[s]];
    }
    const tot = n0 + n1;
    if (tot === 0) return -1;
    const m = n1 / tot;
    const eps = 1e-12;
    const mc = Math.max(eps, Math.min(1 - eps, m));
    let f = Math.log(mc / (1 - mc)) - other[c];
    f = Math.max(-LOGIT_CLAMP, Math.min(LOGIT_CLAMP, f));
    const old = mine[c];
    const nv = old + (1 - damping) * (f - old);
    mine[c] = nv;
    const ch = Math.abs(nv - old);
    if (ch > maxChange) maxChange = ch;
  }
  return maxChange;
};
// Run BP iterations until convergence or budget. Returns 'ok' | 'contra' | 'budget'.
PuzzleSolver.prototype.runBP = function (maxIter, tol, damping, bpBudget) {
  for (let it = 0; it < maxIter; it++) {
    let maxChange = 0;
    for (const line of this.lines) {
      const ch = this.bpFactor(line, damping);
      if (ch < 0) return 'contra';
      if (ch > maxChange) maxChange = ch;
    }
    if (this.work.bpOps > bpBudget) return 'budget';
    if (maxChange < tol) return 'ok';
  }
  return 'ok';
};
PuzzleSolver.prototype.belief = function (c) { return this.rowMsg[c] + this.colMsg[c]; };
// Completion grid from current beliefs (fixed cells keep their value).
PuzzleSolver.prototype.completionGrid = function () {
  const g = new Int8Array(this.N);
  for (let c = 0; c < this.N; c++) g[c] = this.grid[c] !== -1 ? this.grid[c] : (this.belief(c) >= 0 ? 1 : 0);
  return g;
};
// Decimation round: fix confident cells greedily, each followed by exact
// propagation; on contradiction try the opposite value, else leave unfixed.
// Returns number of newly decimated cells.
PuzzleSolver.prototype.decimateRound = function (thresh, topFrac) {
  const unfixed = [];
  for (let c = 0; c < this.N; c++) if (this.grid[c] === -1) unfixed.push(c);
  if (unfixed.length === 0) return 0;
  unfixed.sort((a, b) => (Math.abs(this.belief(b)) - Math.abs(this.belief(a))) || (a - b));
  const topN = Math.max(1, Math.ceil(unfixed.length * topFrac));
  let newly = 0;
  for (let rank = 0; rank < unfixed.length; rank++) {
    const c = unfixed[rank];
    const b = this.belief(c);
    if (Math.abs(b) <= thresh && rank >= topN) break;
    if (this.grid[c] !== -1) continue; // derived by earlier propagation in this round
    const v = b >= 0 ? 1 : 0;
    const snap = this.snapshot();
    this.grid[c] = v; this.kind[c] = 2;
    if (this.propagate([(c / this.W) | 0, this.H + (c % this.W)])) { newly++; continue; }
    this.restore(snap);
    // opposite value is forced by line logic given current fixings, if consistent
    this.grid[c] = 1 - v; this.kind[c] = 2;
    if (this.propagate([(c / this.W) | 0, this.H + (c % this.W)])) { newly++; continue; }
    this.restore(snap); // both contradict: earlier fixings suspect; leave for CDCL core expansion
  }
  return newly;
};
