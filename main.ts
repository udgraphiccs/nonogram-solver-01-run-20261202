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
  const start = startId[0];
  const reachF = [], reachB = [];
  {
    let cur = new Set([start]); reachF.push(Int32Array.from(cur));
    for (let i = 0; i < L; i++) {
      const nxt = new Set();
      for (const s of cur) { if (t0[s] >= 0) nxt.add(t0[s]); if (t1[s] >= 0) nxt.add(t1[s]); }
      cur = nxt; reachF.push(Int32Array.from(cur));
    }
    let curB = new Set(); for (let s = 0; s < S; s++) if (accept[s]) curB.add(s);
    reachB[L] = Int32Array.from(curB);
    for (let i = L - 1; i >= 0; i--) {
      const prev = new Set();
      for (let s = 0; s < S; s++) if ((t0[s] >= 0 && curB.has(t0[s])) || (t1[s] >= 0 && curB.has(t1[s]))) prev.add(s);
      curB = prev; reachB[i] = Int32Array.from(curB);
    }
  }
  const reachBFlag = reachB.map(list => { const f = new Uint8Array(S); for (const s of list) f[s] = 1; return f; });
  return { clue, L, k, S, t0, t1, accept, start, reachF, reachB, reachBFlag };
}
// vals: Int8Array length L (-1 unknown, 0, 1). Returns ok; can0/can1 in scratch.
function linePossible(auto, vals, scratch) {
  const { L, S, t0, t1, accept, start, reachF, reachB, reachBFlag } = auto;
  const fwd = scratch.fwd, bwd = scratch.bwd, fwdS = scratch.fwdS, bwdS = scratch.bwdS;
  const id = ++scratch.callId;
  fwd[start] = 1; fwdS[start] = id;
  for (let i = 0; i < L; i++) {
    const v = vals[i], base = i * S, nb = (i + 1) * S;
    for (const s of reachF[i]) {
      if (fwdS[base + s] !== id || !fwd[base + s]) continue;
      if (v !== 1 && t0[s] >= 0) { fwd[nb + t0[s]] = 1; fwdS[nb + t0[s]] = id; }
      if (v !== 0 && t1[s] >= 0) { fwd[nb + t1[s]] = 1; fwdS[nb + t1[s]] = id; }
    }
  }
  for (const s of reachB[L]) { bwd[L * S + s] = 1; bwdS[L * S + s] = id; }
  for (let i = L - 1; i >= 0; i--) {
    const v = vals[i], base = i * S, nb = (i + 1) * S;
    for (const s of reachB[i]) {
      let ok = 0;
      if (v !== 1 && t0[s] >= 0 && reachBFlag[i + 1][t0[s]] && bwdS[nb + t0[s]] === id && bwd[nb + t0[s]]) ok = 1;
      if (!ok && v !== 0 && t1[s] >= 0 && reachBFlag[i + 1][t1[s]] && bwdS[nb + t1[s]] === id && bwd[nb + t1[s]]) ok = 1;
      bwd[base + s] = ok; bwdS[base + s] = id;
    }
  }
  const can0 = scratch.can0, can1 = scratch.can1;
  let ok = true;
  for (let i = 0; i < L; i++) {
    const base = i * S, nb = (i + 1) * S;
    let c0 = 0, c1 = 0;
    for (const s of reachF[i]) {
      if (fwdS[base + s] !== id || !fwd[base + s]) continue;
      if (t0[s] >= 0 && reachBFlag[i + 1][t0[s]] && bwdS[nb + t0[s]] === id && bwd[nb + t0[s]]) c0 = 1;
      if (t1[s] >= 0 && reachBFlag[i + 1][t1[s]] && bwdS[nb + t1[s]] === id && bwd[nb + t1[s]]) c1 = 1;
    }
    if (vals[i] === 0) c1 = 0;
    if (vals[i] === 1) c0 = 0;
    can0[i] = c0; can1[i] = c1;
    if (!c0 && !c1) ok = false;
  }
  if (ok) {
    let any = 0; for (const s of reachB[L]) if (fwdS[L * S + s] === id && fwd[L * S + s]) any = 1;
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
    fwdS: new Int32Array((maxL + 1) * maxS), bwdS: new Int32Array((maxL + 1) * maxS),
    alphaS: new Int32Array((maxL + 1) * maxS), betaS: new Int32Array((maxL + 1) * maxS),
    callId: 0,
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
    if (!this._pInQ) { this._pInQ = new Uint8Array(this.lines.length); this._pQueue = []; }
    const inQ = this._pInQ, queue = this._pQueue;
    queue.length = 0;
    const push = li => { if (!inQ[li]) { inQ[li] = 1; queue.push(li); } };
    if (seedLines) for (const li of seedLines) push(li);
    else for (let li = 0; li < this.lines.length; li++) push(li);
    let qh = 0;
    while (qh < queue.length) {
      const li = queue[qh++]; inQ[li] = 0;
      const line = this.lines[li];
      const vals = this.lineVals(line, this.grid);
      this.work.lineOps += line.auto.L * line.auto.S;
      if (!linePossible(line.auto, vals, this.scratch)) { for (let q = qh; q < queue.length; q++) inQ[queue[q]] = 0; return false; }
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
    if (this.baseDone) return this.resetToBase();
    if (!this.propagate(null)) return false;
    for (let i = 0; i < this.N; i++) if (this.grid[i] !== -1) this.kind[i] = 1;
    this.baseDone = true;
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
  const { L, S, t0, t1, accept, start, reachF, reachB, reachBFlag } = line.auto;
  const sc = this.scratch, alpha = sc.alpha, beta = sc.beta, w1 = sc.w1;
  const other = line.isRow ? this.colMsg : this.rowMsg;
  const mine = line.isRow ? this.rowMsg : this.colMsg;
  for (let i = 0; i < L; i++) {
    const c = line.cells[i];
    if (this.grid[c] !== -1) w1[i] = this.grid[c]; // 0 or 1 hard
    else w1[i] = sigmoid(Math.max(-LOGIT_CLAMP, Math.min(LOGIT_CLAMP, other[c])));
  }
  this.work.bpOps += 2 * L * S;
  const alphaS = sc.alphaS, betaS = sc.betaS, id = ++sc.callId;
  alpha[start] = 1; alphaS[start] = id;
  for (let i = 0; i < L; i++) {
    const base = i * S, nb = (i + 1) * S, p1 = w1[i], p0 = 1 - p1;
    let sum = 0;
    for (const s of reachF[i]) {
      if (alphaS[base + s] !== id) continue;
      const a = alpha[base + s]; if (a === 0) continue;
      if (p0 > 0 && t0[s] >= 0) { const t = nb + t0[s]; alpha[t] = alphaS[t] === id ? alpha[t] + a * p0 : a * p0; alphaS[t] = id; }
      if (p1 > 0 && t1[s] >= 0) { const t = nb + t1[s]; alpha[t] = alphaS[t] === id ? alpha[t] + a * p1 : a * p1; alphaS[t] = id; }
    }
    for (const s of reachF[i + 1]) if (alphaS[nb + s] === id) sum += alpha[nb + s];
    if (sum === 0) return -1;
    const inv = 1 / sum;
    for (const s of reachF[i + 1]) if (alphaS[nb + s] === id) alpha[nb + s] *= inv;
  }
  {
    const acc = reachB[L];
    if (acc.length === 0) return -1;
    const inv = 1 / acc.length;
    for (const s of acc) { beta[L * S + s] = inv; betaS[L * S + s] = id; }
  }
  for (let i = L - 1; i >= 0; i--) {
    const base = i * S, nb = (i + 1) * S, p1 = w1[i], p0 = 1 - p1;
    let sum = 0;
    for (const s of reachB[i]) {
      let v = 0;
      if (p0 > 0 && t0[s] >= 0 && reachBFlag[i + 1][t0[s]] && betaS[nb + t0[s]] === id) v += p0 * beta[nb + t0[s]];
      if (p1 > 0 && t1[s] >= 0 && reachBFlag[i + 1][t1[s]] && betaS[nb + t1[s]] === id) v += p1 * beta[nb + t1[s]];
      beta[base + s] = v; betaS[base + s] = id; sum += v;
    }
    if (sum === 0) return -1;
    const inv = 1 / sum;
    for (const s of reachB[i]) beta[base + s] *= inv;
  }
  let maxChange = 0;
  for (let i = 0; i < L; i++) {
    const c = line.cells[i];
    if (this.grid[c] !== -1) continue;
    const base = i * S, nb = (i + 1) * S, p1 = w1[i], p0 = 1 - p1;
    let n1 = 0, n0 = 0;
    for (const s of reachF[i]) {
      if (alphaS[base + s] !== id) continue;
      const a = alpha[base + s]; if (a === 0) continue;
      if (t0[s] >= 0 && reachBFlag[i + 1][t0[s]] && betaS[nb + t0[s]] === id) n0 += a * p0 * beta[nb + t0[s]];
      if (t1[s] >= 0 && reachBFlag[i + 1][t1[s]] && betaS[nb + t1[s]] === id) n1 += a * p1 * beta[nb + t1[s]];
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
    if (ch > 0.002 && this.bpInQ) {
      const cross = line.isRow ? this.H + (c % this.W) : ((c / this.W) | 0);
      if (!this.bpInQ[cross]) { this.bpInQ[cross] = 1; this.bpQueue.push(cross); }
    }
  }
  return maxChange;
};
// Residual BP: process dirty lines until the queue drains or budget hits.
PuzzleSolver.prototype.runBP = function (maxIter, tol, damping, bpBudget) {
  const nLines = this.lines.length;
  if (!this.bpInQ) { this.bpInQ = new Uint8Array(nLines); this.bpQueue = []; this.bpQh = 0; this.bpNeedAll = true; }
  if (this.bpNeedAll) {
    for (let li = 0; li < nLines; li++) if (!this.bpInQ[li]) { this.bpInQ[li] = 1; this.bpQueue.push(li); }
    this.bpNeedAll = false;
  }
  const cap = maxIter * nLines;
  let updates = 0;
  while (this.bpQh < this.bpQueue.length) {
    const li = this.bpQueue[this.bpQh++];
    this.bpInQ[li] = 0;
    const ch = this.bpFactor(this.lines[li], damping);
    if (ch < 0) return 'contra';
    updates++;
    if (updates >= cap) break;
    if (this.work.bpOps > bpBudget) return 'budget';
  }
  if (this.bpQh >= this.bpQueue.length) { this.bpQueue = []; this.bpQh = 0; }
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
    if (this.banned && this.banned[c]) continue;
    const v = b >= 0 ? 1 : 0;
    if (!this._snapG) { this._snapG = new Int8Array(this.N); this._snapK = new Uint8Array(this.N); }
    this._snapG.set(this.grid); this._snapK.set(this.kind);
    const restore = () => { this.grid.set(this._snapG); this.kind.set(this._snapK); };
    this.grid[c] = v; this.kind[c] = 2;
    if (this.propagate([(c / this.W) | 0, this.H + (c % this.W)])) { newly++; continue; }
    restore();
    // opposite value is forced by line logic given current fixings, if consistent
    this.grid[c] = 1 - v; this.kind[c] = 2;
    if (this.propagate([(c / this.W) | 0, this.H + (c % this.W)])) { newly++; continue; }
    restore(); // both contradict: earlier fixings suspect; leave for CDCL core expansion
  }
  this.bpNeedAll = true;
  return newly;
};

// ---------- CDCL over block-start order encoding ----------
function litOf(v, neg) { return (v << 1) | (neg ? 1 : 0); }
function varOf(l) { return l >> 1; }
function negLit(l) { return l ^ 1; }

function buildEncoding(solver) {
  const N = solver.N;
  let nVars = N;
  const clauses = []; // arrays of lits, size>=2
  const units = [];   // lits
  const varInfo = [null];
  for (let c = 0; c < N; c++) varInfo.push({ type: 'cell', c });
  const newVar = info => { varInfo.push(info || { type: 'aux' }); return ++nVars; };
  const addClause = lits => { if (lits.length === 1) units.push(lits[0]); else clauses.push(lits); };
  const cellLit = (c, neg) => litOf(c + 1, neg);
  for (const line of solver.lines) {
    const clue = line.auto.clue, L = line.auto.L, k = clue.length, cells = line.cells;
    if (k === 0) { for (let i = 0; i < L; i++) units.push(cellLit(cells[i], true)); continue; }
    const sMin = [], sMax = [];
    for (let j = 0; j < k; j++) {
      let pre = 0; for (let t = 0; t < j; t++) pre += clue[t] + 1;
      let suf = 0; for (let t = j; t < k; t++) suf += clue[t];
      sMin.push(pre); sMax.push(L - suf - (k - 1 - j));
    }
    const q = [], p = [];
    for (let j = 0; j < k; j++) {
      q.push(new Map());
      for (let s = sMin[j]; s <= sMax[j] + 1; s++) q[j].set(s, newVar({ type: 'q', line: line.isRow ? 'r' + line.idx : 'c' + line.idx, j, s }));
      p.push(new Map());
      for (let s = sMin[j]; s <= sMax[j]; s++) p[j].set(s, newVar({ type: 'p', line: line.isRow ? 'r' + line.idx : 'c' + line.idx, j, s }));
    }
    for (let j = 0; j < k; j++) {
      for (let s = sMin[j]; s <= sMax[j]; s++) addClause([litOf(q[j].get(s + 1), true), litOf(q[j].get(s), false)]);
      units.push(litOf(q[j].get(sMin[j]), false));
      units.push(litOf(q[j].get(sMax[j] + 1), true));
      if (j < k - 1) for (let s = sMin[j]; s <= sMax[j] + 1; s++) {
        const t = s + clue[j] + 1;
        if (t <= sMin[j + 1]) continue; // q[j+1][t] is constantly true
        if (t > sMax[j + 1] + 1) { units.push(litOf(q[j].get(s), true)); continue; }
        addClause([litOf(q[j].get(s), true), litOf(q[j + 1].get(t), false)]);
      }
      for (let s = sMin[j]; s <= sMax[j]; s++) {
        const pv = p[j].get(s);
        addClause([litOf(pv, true), litOf(q[j].get(s), false)]);
        addClause([litOf(pv, true), litOf(q[j].get(s + 1), true)]);
        addClause([litOf(q[j].get(s), true), litOf(q[j].get(s + 1), false), litOf(pv, false)]);
        for (let t = 0; t < clue[j]; t++) addClause([litOf(pv, true), cellLit(cells[s + t], false)]);
        if (s > 0) addClause([litOf(pv, true), cellLit(cells[s - 1], true)]);
        if (s + clue[j] < L) addClause([litOf(pv, true), cellLit(cells[s + clue[j]], true)]);
      }
    }
    for (let c = 0; c < L; c++) {
      const lits = [cellLit(cells[c], true)];
      for (let j = 0; j < k; j++)
        for (let s = sMin[j]; s <= sMax[j]; s++)
          if (s <= c && c < s + clue[j]) lits.push(litOf(p[j].get(s), false));
      addClause(lits);
    }
  }
  return { nVars, clauses, units, varInfo };
}

class CDCL {
  constructor(enc, solver) {
    this.enc = enc; this.solver = solver;
    this.nVars = enc.nVars;
    this.origCount = enc.clauses.length;
    this.clauses = enc.clauses.map(l => ({ lits: Int32Array.from(l), learnt: false, lbd: 0, deleted: false }));
    this.assign = new Int8Array(this.nVars + 1).fill(-1);
    this.level = new Int32Array(this.nVars + 1);
    this.reason = new Int32Array(this.nVars + 1).fill(-1);
    this.polarity = new Uint8Array(this.nVars + 1);
    this.activity = new Float64Array(this.nVars + 1);
    for (let c = 0; c < solver.N; c++) {
      this.polarity[c + 1] = solver.belief(c) >= 0 ? 1 : 0;
      this.activity[c + 1] = 1 + Math.min(4, Math.abs(solver.belief(c)) * 0.1);
    }
    this.varInc = 1;
    this.seen = new Uint8Array(this.nVars + 1);
    this.seenLevel = new Int32Array(this.nVars + 1);
    this.levelStamp = 0;
    this.heap = []; this.heapPos = new Int32Array(this.nVars + 1).fill(-1);
    this.trail = []; this.trailLim = []; this.qhead = 0;
    this.decisionLevel = 0; this.cellsAssigned = 0;
    this.conflicts = 0; this.restarts = 0;
    this.implLit = Array.from({ length: 2 * (this.nVars + 1) }, () => []);
    this.implCi = Array.from({ length: 2 * (this.nVars + 1) }, () => []);
    for (let ci = 0; ci < this.origCount; ci++) {
      const lits = this.clauses[ci].lits;
      if (lits.length === 2) {
        this.implLit[lits[0]].push(lits[1]); this.implCi[lits[0]].push(ci);
        this.implLit[lits[1]].push(lits[0]); this.implCi[lits[1]].push(ci);
      }
    }
    this.implAdds = [];
    this.reset();
  }
  val(l) { const a = this.assign[varOf(l)]; return a < 0 ? -1 : (((a === 1) !== ((l & 1) === 1)) ? 1 : 0); }
  heapLess(a, b) { return this.activity[a] > this.activity[b] || (this.activity[a] === this.activity[b] && a < b); }
  heapSwap(i, j) { const h = this.heap; const t = h[i]; h[i] = h[j]; h[j] = t; this.heapPos[h[i]] = i; this.heapPos[h[j]] = j; }
  heapUp(i) { const h = this.heap; while (i > 0) { const par = (i - 1) >> 1; if (!this.heapLess(h[i], h[par])) break; this.heapSwap(i, par); i = par; } }
  heapDown(i) {
    const h = this.heap;
    for (;;) { let m = i; const l = 2 * i + 1, r = l + 1;
      if (l < h.length && this.heapLess(h[l], h[m])) m = l;
      if (r < h.length && this.heapLess(h[r], h[m])) m = r;
      if (m === i) break; this.heapSwap(i, m); i = m; }
  }
  heapInsert(v) { if (this.heapPos[v] >= 0) return; this.heapPos[v] = this.heap.length; this.heap.push(v); this.heapUp(this.heap.length - 1); }
  heapPopMax() {
    const h = this.heap; if (h.length === 0) return 0;
    const top = h[0], last = h.pop(); this.heapPos[top] = -1;
    if (h.length > 0) { h[0] = last; this.heapPos[last] = 0; this.heapDown(0); }
    return top;
  }
  bumpVar(v) {
    this.activity[v] += this.varInc;
    if (this.activity[v] > 1e100) { for (let i = 1; i <= this.nVars; i++) this.activity[i] *= 1e-100; this.varInc *= 1e-100; }
    const pos = this.heapPos[v]; if (pos >= 0) this.heapUp(pos);
  }
  reset() {
    this.clauses.length = this.origCount;
    for (let i = 0; i < this.origCount; i++) this.clauses[i].deleted = false;
    for (const lit of this.implAdds) { this.implLit[lit].pop(); this.implCi[lit].pop(); }
    this.implAdds = [];
    if (!this.watch) this.watch = Array.from({ length: 2 * (this.nVars + 1) }, () => []);
    else for (let i = 0; i < this.watch.length; i++) this.watch[i].length = 0;
    for (let ci = 0; ci < this.origCount; ci++) {
      const lits = this.clauses[ci].lits;
      if (lits.length >= 3) { this.watch[lits[0]].push(ci); this.watch[lits[1]].push(ci); }
    }
    this.assign.fill(-1); this.reason.fill(-1); this.level.fill(0); this.seen.fill(0);
    this.trail = []; this.trailLim = []; this.qhead = 0;
    this.decisionLevel = 0; this.cellsAssigned = 0; this.conflicts = 0; this.restarts = 0;
    this.heap = []; this.heapPos.fill(-1);
    for (let v = 1; v <= this.nVars; v++) { this.heapPos[v] = this.heap.length; this.heap.push(v); }
    for (let i = (this.heap.length >> 1) - 1; i >= 0; i--) this.heapDown(i);
  }
  enqueue(l, reason) {
    const v = varOf(l), cur = this.val(l);
    if (cur >= 0) return cur === 1;
    this.assign[v] = (l & 1) === 1 ? 0 : 1;
    this.level[v] = this.decisionLevel;
    this.reason[v] = reason;
    this.trail.push(l);
    if (v <= this.solver.N) this.cellsAssigned++;
    return true;
  }
  propagate() {
    const assign = this.assign, clauses = this.clauses;
    const valOf = l => { const a = assign[l >> 1]; return a < 0 ? -1 : (((a === 1) !== ((l & 1) === 1)) ? 1 : 0); };
    while (this.qhead < this.trail.length) {
      const p = this.trail[this.qhead++];
      const falseLit = negLit(p);
      const il = this.implLit[falseLit], ic = this.implCi[falseLit];
      for (let ii = 0; ii < il.length; ii++) {
        const ci = ic[ii], cl = clauses[ci];
        if (cl.deleted) continue;
        const implied = il[ii], v = valOf(implied);
        if (v === 0) return ci;
        if (v === -1) {
          if (cl.lits[0] !== implied) { const t = cl.lits[0]; cl.lits[0] = implied; cl.lits[1] = t; }
          this.enqueue(implied, ci);
        }
      }
      const ws = this.watch[falseLit];
      let i = 0, j = 0;
      let conflict = -1;
      while (i < ws.length) {
        const ci = ws[i++];
        const cl = clauses[ci];
        if (cl.deleted) continue;
        const lits = cl.lits;
        if (lits[0] === falseLit) { lits[0] = lits[1]; lits[1] = falseLit; }
        // lits[1] is the false watched lit
        if (valOf(lits[0]) === 1) { ws[j++] = ci; continue; }
        let found = -1;
        for (let k = 2; k < lits.length; k++) if (valOf(lits[k]) !== 0) { found = k; break; }
        if (found >= 0) {
          const t = lits[1]; lits[1] = lits[found]; lits[found] = t;
          this.watch[lits[1]].push(ci);
          continue;
        }
        ws[j++] = ci;
        const v0 = valOf(lits[0]);
        if (v0 === 0) { conflict = ci; break; }
        if (!this.enqueue(lits[0], ci)) { conflict = ci; break; }
      }
      while (i < ws.length) ws[j++] = ws[i++];
      ws.length = j;
      this.solver.work.cdclProps++;
      if (conflict >= 0) return conflict;
    }
    return -1;
  }
  cancelUntil(lvl) {
    if (this.decisionLevel <= lvl) return;
    const target = this.trailLim[lvl];
    for (let i = this.trail.length - 1; i >= target; i--) {
      const v = varOf(this.trail[i]);
      this.polarity[v] = this.assign[v];
      this.assign[v] = -1; this.reason[v] = -1;
      if (v <= this.solver.N) this.cellsAssigned--;
      this.heapInsert(v);
    }
    this.trail.length = target;
    this.trailLim.length = lvl;
    this.qhead = Math.min(this.qhead, this.trail.length);
    this.decisionLevel = lvl;
  }
  analyze(conflictCi) {
    const learnt = [0];
    let pathC = 0, p = -1, idx = this.trail.length - 1;
    let clause = this.clauses[conflictCi];
    this.levelStamp++;
    let lbd = 0;
    do {
      const lits = clause.lits;
      for (let j = (p === -1 ? 0 : 1); j < lits.length; j++) {
        const v = varOf(lits[j]);
        if (!this.seen[v] && this.level[v] > 0) {
          this.bumpVar(v);
          this.seen[v] = 1;
          if (this.level[v] >= this.decisionLevel) pathC++;
          else {
            learnt.push(lits[j]);
            if (this.seenLevel[this.level[v]] !== this.levelStamp) { this.seenLevel[this.level[v]] = this.levelStamp; lbd++; }
          }
        }
      }
      while (!this.seen[varOf(this.trail[idx])]) idx--;
      p = this.trail[idx--];
      clause = this.clauses[this.reason[varOf(p)]];
      this.seen[varOf(p)] = 0;
      pathC--;
      if (!clause && pathC > 0) { // should not happen; bail out with current learnt set
        if (process.env.NONO_DEBUG) console.error('analyze bail p=', p, 'pathC=', pathC);
        break;
      }
    } while (pathC > 0);
    learnt[0] = negLit(p);
    this.varInc *= 1 / 0.95;
    for (let i = 1; i < learnt.length; i++) this.seen[varOf(learnt[i])] = 0;
    let bt = 0;
    for (let i = 1; i < learnt.length; i++) bt = Math.max(bt, this.level[varOf(learnt[i])]);
    if (learnt.length > 1) lbd++; // UIP level counts too
    return { learnt, bt, lbd: Math.max(1, lbd) };
  }
  addLearnt(lits, lbd) {
    const ci = this.clauses.length;
    this.clauses.push({ lits: Int32Array.from(lits), learnt: true, lbd, deleted: false });
    if (lits.length === 2) {
      this.implLit[lits[0]].push(lits[1]); this.implCi[lits[0]].push(ci); this.implAdds.push(lits[0]);
      this.implLit[lits[1]].push(lits[0]); this.implCi[lits[1]].push(ci); this.implAdds.push(lits[1]);
    } else if (lits.length >= 3) { this.watch[lits[0]].push(ci); this.watch[lits[1]].push(ci); }
    return ci;
  }
  reduceDB() {
    const learntIdx = [];
    for (let ci = this.origCount; ci < this.clauses.length; ci++) {
      const cl = this.clauses[ci];
      if (cl.deleted || cl.lits.length === 2) continue;
      const v0 = varOf(cl.lits[0]);
      const locked = this.reason[v0] === ci && this.val(cl.lits[0]) === 1;
      if (!locked) learntIdx.push(ci);
    }
    learntIdx.sort((a, b) => (this.clauses[b].lbd - this.clauses[a].lbd) || (this.clauses[b].lits.length - this.clauses[a].lits.length));
    const del = Math.floor(learntIdx.length / 2);
    for (let i = 0; i < del; i++) {
      const cl = this.clauses[learntIdx[i]];
      if (cl.lbd > 2) cl.deleted = true;
    }
  }
  coreRoots(conflictCi) {
    const visited = new Uint8Array(this.nVars + 1);
    const stack = [];
    if (conflictCi >= 0) for (const l of this.clauses[conflictCi].lits) stack.push(varOf(l));
    else if (this.conflictVar) stack.push(this.conflictVar);
    const roots = [];
    while (stack.length) {
      const v = stack.pop();
      if (visited[v]) continue;
      visited[v] = 1;
      const r = this.reason[v];
      if (r >= 0 && this.clauses[r] && !this.clauses[r].deleted) {
        for (const l of this.clauses[r].lits) stack.push(varOf(l));
      } else roots.push(v);
    }
    return roots;
  }
  // units: extra cell unit lits (base+decimated). Returns {status, coreCells?}
  solve(cellUnits, conflictBudget) {
    this.reset();
    this.conflictVar = 0;
    for (const u of this.enc.units) if (!this.enqueue(u, -1)) { this.conflictVar = varOf(u); return { status: 'unsat0', coreCells: this.coreCellsFrom(-1) }; }
    for (const u of cellUnits) if (!this.enqueue(u, -1)) { this.conflictVar = varOf(u); return { status: 'unsat0', coreCells: this.coreCellsFrom(-1) }; }
    let conflict = this.propagate();
    if (conflict >= 0) return { status: 'unsat0', coreCells: this.coreCellsFrom(conflict) };
    let restartBase = 100, conflictsAtRestart = 0, lubyIdx = 1;
    const luby = i => { // standard luby sequence
      let k = 1; while ((1 << k) - 1 < i) k++;
      if (i === (1 << k) - 1) return 1 << (k - 1);
      return luby(i - (1 << (k - 1)) + 1);
    };
    let nextReduce = 2000;
    for (;;) {
      conflict = this.propagate();
      if (conflict >= 0) {
        this.conflicts++; this.solver.work.cdclConflicts++;
        if (this.decisionLevel === 0) return { status: 'unsat0', coreCells: this.coreCellsFrom(conflict) };
        if (this.conflicts >= conflictBudget) return { status: 'unknown' };
        const { learnt, bt, lbd } = this.analyze(conflict);
        this.cancelUntil(bt);
        if (learnt.length === 1) {
          if (!this.enqueue(learnt[0], -1)) { this.conflictVar = varOf(learnt[0]); return { status: 'unsat0', coreCells: this.coreCellsFrom(-1) }; }
        } else {
          // watch the highest-level lit second
          let mi = 1;
          for (let i = 2; i < learnt.length; i++) if (this.level[varOf(learnt[i])] > this.level[varOf(learnt[mi])]) mi = i;
          const t = learnt[1]; learnt[1] = learnt[mi]; learnt[mi] = t;
          const ci = this.addLearnt(learnt, lbd);
          this.enqueue(learnt[0], ci);
        }
        if (this.conflicts - conflictsAtRestart >= restartBase * luby(lubyIdx)) {
          this.cancelUntil(0); conflictsAtRestart = this.conflicts; lubyIdx++; this.restarts++;
          if (this.conflicts >= nextReduce) { this.reduceDB(); nextReduce += 2000; }
        }
      } else {
        if (this.cellsAssigned === this.solver.N) {
          const g = this.extractGrid();
          if (this.solver.verifyGrid(g)) return { status: 'sat', grid: g };
          if (this.trail.length === this.nVars) return { status: 'unsat0', coreCells: [] }; // should not happen
        }
        if (this.trail.length === this.nVars) return { status: 'sat', grid: this.extractGrid() };
        let v = 0;
        while (this.heap.length) { const cand = this.heapPopMax(); if (this.assign[cand] < 0) { v = cand; break; } }
        if (v === 0) return { status: 'sat', grid: this.extractGrid() };
        this.trailLim.push(this.trail.length);
        this.decisionLevel++;
        this.enqueue(litOf(v, this.polarity[v] === 0), -1);
      }
    }
  }
  coreCellsFrom(conflictCi) {
    const roots = this.coreRoots(conflictCi);
    const cells = [];
    for (const v of roots) if (v >= 1 && v <= this.solver.N && this.solver.kind[v - 1] === 2) cells.push(v - 1);
    return cells;
  }
  extractGrid() {
    const g = new Int8Array(this.solver.N);
    for (let c = 0; c < this.solver.N; c++) g[c] = this.assign[c + 1] === 1 ? 1 : 0;
    return g;
  }
}

// ---------- orchestration ----------
PuzzleSolver.prototype.gridCost = function (grid) {
  let total = 0;
  for (const line of this.lines) total += lineMinFlips(line.auto, this.lineVals(line, grid), this.scratch);
  return total;
};
PuzzleSolver.prototype.resetToBase = function () {
  for (let i = 0; i < this.N; i++) if (this.kind[i] !== 1) { this.grid[i] = -1; this.kind[i] = 0; }
  return this.propagate(null);
};
PuzzleSolver.prototype.unfixCells = function (cells) {
  for (const c of cells) if (this.kind[c] === 2) { this.kind[c] = 0; this.grid[c] = -1; if (this.banned) this.banned[c] = 1; }
};
PuzzleSolver.prototype.unfixLowest = function (frac) {
  const dec = [];
  for (let c = 0; c < this.N; c++) if (this.kind[c] === 2) dec.push(c);
  if (dec.length === 0) return 0;
  dec.sort((a, b) => (Math.abs(this.belief(a)) - Math.abs(this.belief(b))) || (a - b));
  const n = Math.max(1, Math.ceil(dec.length * frac));
  this.unfixCells(dec.slice(0, n));
  return n;
};
PuzzleSolver.prototype.cellUnits = function (includeDecimated) {
  const units = [];
  for (let c = 0; c < this.N; c++) {
    if (this.kind[c] === 1 || (includeDecimated && this.kind[c] === 2))
      units.push(litOf(c + 1, this.grid[c] === 0));
  }
  return units;
};
PuzzleSolver.prototype.ensureCDCL = function () {
  if (!this.cdcl) {
    this.enc = buildEncoding(this);
    this.cdcl = new CDCL(this.enc, this);
  }
  for (let c = 0; c < this.N; c++) this.cdcl.polarity[c + 1] = this.belief(c) >= 0 ? 1 : 0;
  return this.cdcl;
};
// One BP+decimation+CDCL-repair attempt. Returns true if solved.
PuzzleSolver.prototype.attempt = function (cfg, budgets) {
  if (!this.resetToBase()) return false;
  this.banned = new Uint8Array(this.N);
  if (this.isComplete()) { if (this.verifyGrid(this.grid)) { this.solution = Int8Array.from(this.grid); return true; } return false; }
  const bpStart = this.work.bpOps;
  const bpDecimate = () => {
    this.bpNeedAll = true;
    for (let round = 0; round < 120; round++) {
      const r = this.runBP(30, 0.005, 0.3, bpStart + budgets.bpOps);
      if (r === 'contra') return;
      const comp = this.completionGrid();
      if (this.verifyGrid(comp)) { this.solution = comp; return; }
      if (this.countFixed() >= cfg.target * this.N) return;
      const newly = this.decimateRound(cfg.thresh, cfg.topFrac);
      if (this.isComplete()) {
        if (this.verifyGrid(this.grid)) this.solution = Int8Array.from(this.grid);
        return;
      }
      if (newly === 0) return;
      if (this.work.bpOps - bpStart > budgets.bpOps) return;
    }
  };
  bpDecimate();
  if (this.solution) return true;
  const cdcl = this.ensureCDCL();
  if (process.env.NONO_DEBUG) console.error(`  attempt thresh=${cfg.thresh} target=${cfg.target} fixed=${this.countFixed()}/${this.N} bpOps=${this.work.bpOps}`);
  for (let coreRound = 0; coreRound < 40; coreRound++) {
    const res = cdcl.solve(this.cellUnits(true), budgets.conflicts);
    if (process.env.NONO_DEBUG) console.error(`  cdcl round=${coreRound} status=${res.status} core=${res.coreCells ? res.coreCells.length : '-'} conflicts=${cdcl.conflicts} trail=${cdcl.trail.length} fixed=${this.countFixed()}`);
    if (res.status === 'sat') { if (this.verifyGrid(res.grid)) { this.solution = res.grid; return true; } break; }
    if (res.status === 'unknown') {
      // search budget exhausted with current fixings: release weakest decimated cells and retry once in a while
      if (coreRound % 3 === 2 && this.unfixLowest(0.08) > 0) {
        if (!this.recomputeDerived()) break;
        for (let c = 0; c < this.N; c++) cdcl.polarity[c + 1] = this.belief(c) >= 0 ? 1 : 0;
        continue;
      }
      break;
    }
    if (res.status !== 'unsat0') break;
    if (res.coreCells.length > 0) this.unfixCells(res.coreCells);
    else if (this.unfixLowest(0.05) === 0) break;
    let ok = this.recomputeDerived();
    let guard = 0;
    while (!ok && guard++ < 8) { if (this.unfixLowest(0.1) === 0) break; ok = this.recomputeDerived(); }
    if (!ok) break;
    if (this.isComplete() && this.verifyGrid(this.grid)) { this.solution = Int8Array.from(this.grid); return true; }
    bpDecimate();
    if (this.solution) return true;
    for (let c = 0; c < this.N; c++) cdcl.polarity[c + 1] = this.belief(c) >= 0 ? 1 : 0;
  }
  return false;
};
PuzzleSolver.prototype.fullCDCL = function (conflictBudget) {
  if (!this.resetToBase()) return false;
  const cdcl = this.ensureCDCL();
  const res = cdcl.solve(this.cellUnits(false), conflictBudget);
  if (process.env.NONO_DEBUG) console.error(`  fullCDCL status=${res.status} core=${res.coreCells ? res.coreCells.length : '-'} conflicts=${cdcl.conflicts} trail=${cdcl.trail.length} cellsAssigned=${cdcl.cellsAssigned}`);
  if (res.status === 'sat' && this.verifyGrid(res.grid)) { this.solution = res.grid; return true; }
  return false;
};
// ---------- local search fallback (min-conflicts on line flip costs) ----------
function lineMarginals(auto, vals, scratch, out0, out1) {
  const { L, S, t0, t1, accept, start } = auto;
  const INF = 1e9;
  const fwd = scratch.alpha, bwd = scratch.beta; // reuse as cost arrays (values < INF)
  fwd.fill(INF, 0, (L + 1) * S); bwd.fill(INF, 0, (L + 1) * S);
  fwd[start] = 0;
  for (let i = 0; i < L; i++) {
    const base = i * S, nb = (i + 1) * S, v = vals[i];
    for (let s = 0; s < S; s++) {
      const c = fwd[base + s]; if (c >= INF) continue;
      if (t0[s] >= 0) { const nc = c + (v === 1 ? 1 : 0); if (nc < fwd[nb + t0[s]]) fwd[nb + t0[s]] = nc; }
      if (t1[s] >= 0) { const nc = c + (v === 0 ? 1 : 0); if (nc < fwd[nb + t1[s]]) fwd[nb + t1[s]] = nc; }
    }
  }
  for (let s = 0; s < S; s++) if (accept[s]) bwd[L * S + s] = 0;
  for (let i = L - 1; i >= 0; i--) {
    const base = i * S, nb = (i + 1) * S, v = vals[i];
    for (let s = 0; s < S; s++) {
      let best = INF;
      if (t0[s] >= 0 && bwd[nb + t0[s]] < INF) best = Math.min(best, (v === 1 ? 1 : 0) + bwd[nb + t0[s]]);
      if (t1[s] >= 0 && bwd[nb + t1[s]] < INF) best = Math.min(best, (v === 0 ? 1 : 0) + bwd[nb + t1[s]]);
      bwd[base + s] = best;
    }
  }
  let total = INF;
  for (let s = 0; s < S; s++) if (accept[s]) total = Math.min(total, fwd[L * S + s]);
  for (let i = 0; i < L; i++) {
    const base = i * S, nb = (i + 1) * S, v = vals[i];
    let c0 = INF, c1 = INF;
    for (let s = 0; s < S; s++) {
      const f = fwd[base + s]; if (f >= INF) continue;
      if (t0[s] >= 0 && bwd[nb + t0[s]] < INF) c0 = Math.min(c0, f + (v === 1 ? 1 : 0) + bwd[nb + t0[s]]);
      if (t1[s] >= 0 && bwd[nb + t1[s]] < INF) c1 = Math.min(c1, f + (v === 0 ? 1 : 0) + bwd[nb + t1[s]]);
    }
    out0[i] = c0; out1[i] = c1;
  }
  return total;
}
PuzzleSolver.prototype.localSearch = function (maxSteps) {
  const grid = this.completionGrid();
  const nLines = this.lines.length;
  const lineCost = new Float64Array(nLines);
  const marg0 = [], marg1 = [];
  for (let li = 0; li < nLines; li++) {
    marg0.push(new Float64Array(this.lines[li].cells.length));
    marg1.push(new Float64Array(this.lines[li].cells.length));
  }
  const computeLine = li => {
    const line = this.lines[li];
    lineCost[li] = lineMarginals(line.auto, this.lineVals(line, grid), this.scratch, marg0[li], marg1[li]);
  };
  let total = 0;
  for (let li = 0; li < nLines; li++) { computeLine(li); total += lineCost[li]; }
  let best = Int8Array.from(grid), bestTotal = total;
  if (total === 0) { this.solution = grid; return true; }
  const tabuUntil = new Int32Array(this.N).fill(-1);
  const flipDelta = c => {
    const r = (c / this.W) | 0, col = c % this.W, liR = r, liC = this.H + col;
    const v = grid[c];
    const newCost = (li, pos) => {
      const keep = v === 1 ? marg1[li][pos] : marg0[li][pos];
      const flip = v === 1 ? marg0[li][pos] : marg1[li][pos];
      return Math.min(flip - 1, keep + 1);
    };
    return (newCost(liR, col) - lineCost[liR]) + (newCost(liC, r) - lineCost[liC]);
  };
  for (let step = 0; step < maxSteps; step++) {
    // pick a violated line (deterministic rng)
    const violated = [];
    for (let li = 0; li < nLines; li++) if (lineCost[li] > 0) violated.push(li);
    if (violated.length === 0) break;
    const li = violated[(this.rng() * violated.length) | 0];
    const cells = this.lines[li].cells;
    let chosen = -1, chosenDelta = Infinity;
    const randomWalk = this.rng() < 0.08;
    for (let i = 0; i < cells.length; i++) {
      const c = cells[i];
      const d = flipDelta(c);
      const tabu = tabuUntil[c] > step && total + d >= bestTotal;
      if (tabu) continue;
      if (randomWalk) { if (this.rng() < 0.3) { chosen = c; chosenDelta = d; break; } }
      else if (d < chosenDelta || (d === chosenDelta && this.rng() < 0.5)) { chosen = c; chosenDelta = d; }
    }
    if (chosen < 0) { // all tabu: pick first cell
      chosen = cells[(this.rng() * cells.length) | 0];
      chosenDelta = flipDelta(chosen);
    }
    grid[chosen] = 1 - grid[chosen];
    tabuUntil[chosen] = step + 7 + ((this.rng() * 10) | 0);
    const r = (chosen / this.W) | 0, col = chosen % this.W;
    total -= lineCost[r] + lineCost[this.H + col];
    computeLine(r); computeLine(this.H + col);
    total += lineCost[r] + lineCost[this.H + col];
    if (total < bestTotal) { bestTotal = total; best = Int8Array.from(grid); if (total === 0) break; }
  }
  this.bestGrid = best; this.bestCost = bestTotal;
  if (bestTotal === 0 && this.verifyGrid(best)) { this.solution = best; return true; }
  return false;
};
// ---------- driver ----------
function solveOne(solver, pass) {
  if (!solver.basePropagate()) { solver.bestGrid = solver.completionGrid(); return false; }
  if (solver.isComplete() && solver.verifyGrid(solver.grid)) { solver.solution = Int8Array.from(solver.grid); return true; }
  let iterCost = 0;
  for (const line of solver.lines) iterCost += 2 * line.auto.L * line.auto.S;
  if (pass === 1) {
    const budgets = { bpOps: iterCost * 700, conflicts: 60000 };
    if (solver.attempt({ thresh: 6, topFrac: 0.03, target: 0.95 }, budgets)) return true;
    solver.localSearch(3000);
    return !!solver.solution;
  }
  const budgets = { bpOps: iterCost * 1600, conflicts: 200000 };
  if (solver.attempt({ thresh: 9, topFrac: 0.01, target: 0.90 }, budgets)) return true;
  if (solver.fullCDCL(220000)) return true;
  if (solver.attempt({ thresh: 4, topFrac: 0.03, target: 0.97 }, budgets)) return true;
  if (solver.localSearch(30000)) return true;
  if (solver.fullCDCL(400000)) return true;
  return !!solver.solution;
}
function main() {
  const ids = readdirSync(I).sort();
  const solvers = ids.map(id => {
    const p = parsePuzzle(readFileSync(join(I, id, 'puzzle.txt'), 'utf8'));
    return { id, solver: new PuzzleSolver(p) };
  });
  const order = [...solvers].sort((a, b) => a.solver.N - b.solver.N);
  for (const { solver } of order) { try { solveOne(solver, 1); } catch (e) { if (process.env.NONO_DEBUG) console.error('pass1 error', e); } }
  for (const { solver } of order) if (!solver.solution) { try { solveOne(solver, 2); } catch (e) { if (process.env.NONO_DEBUG) console.error('pass2 error', e); } }
  for (const { id, solver } of solvers) {
    let grid = solver.solution;
    if (!grid) {
      grid = solver.bestGrid && solver.bestCost !== undefined && solver.bestCost <= solver.gridCost(solver.completionGrid())
        ? solver.bestGrid : solver.completionGrid();
    }
    const rows = [];
    for (let r = 0; r < solver.H; r++) {
      let s = '';
      for (let c = 0; c < solver.W; c++) s += grid[r * solver.W + c] === 1 ? '#' : '.';
      rows.push(s);
    }
    mkdirSync(join(O, id), { recursive: true });
    writeFileSync(join(O, id, 'solution.txt'), rows.join('\n') + '\n');
    if (process.env.NONO_DEBUG) {
      console.error(`${id} ${solver.W}x${solver.H} solved=${!!solver.solution} bpOps=${solver.work.bpOps} lineOps=${solver.work.lineOps} cdclConflicts=${solver.work.cdclConflicts} cdclProps=${solver.work.cdclProps} cost=${solver.gridCost(grid)}`);
    }
  }
}
export { PuzzleSolver, parsePuzzle, buildEncoding, CDCL, buildAutomaton, linePossible, makeScratch, litOf, varOf };
if (!process.env.NONO_LIB) main();
