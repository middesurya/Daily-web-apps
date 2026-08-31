/* ============================================================================
   RLZeroLab engine — a from-scratch reverse-mode autodiff engine, a tiny
   autoregressive neural policy, a verifiable Countdown-lite environment, and
   the RLVR algorithm zoo (REINFORCE / +baseline / PPO / GRPO / Dr.GRPO) with
   KL-to-reference and entropy regularization.

   Zero dependencies. Runs identically in Node (for offline tests) and in the
   browser (inlined into index.html). Everything is real computation: the
   gradients are hand-derived reverse-mode autodiff and are finite-difference
   checked in module 06 of the app and in this file's self-test.
   ========================================================================== */
(function (root) {
  'use strict';

  /* ----------------------------- RNG (seeded) ----------------------------- */
  function mulberry32(a) {
    return function () {
      a |= 0; a = (a + 0x6D2B79F5) | 0;
      let t = Math.imul(a ^ (a >>> 15), 1 | a);
      t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
      return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
    };
  }
  function makeRNG(seed) {
    const r = mulberry32(seed >>> 0);
    r.uniform = (a, b) => a + (b - a) * r();
    r.normal = () => {
      // Box-Muller
      let u = 0, v = 0;
      while (u === 0) u = r();
      while (v === 0) v = r();
      return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * v);
    };
    r.int = (n) => Math.floor(r() * n) % n;
    return r;
  }

  /* ============================ Autodiff core ============================== */
  // A Tensor is a 2-D (rows x cols) array of Float64, with a matching grad
  // buffer. Ops build a DAG; backward() does reverse-mode accumulation.
  let TID = 0;
  class T {
    constructor(rows, cols, data) {
      this.rows = rows; this.cols = cols; this.id = TID++;
      this.data = data || new Float64Array(rows * cols);
      this.grad = new Float64Array(rows * cols);
      this._bw = null;         // backward closure
      this._deps = [];         // parent tensors
      this.leaf = true;        // true if a parameter/input (has no _bw)
    }
    static from(rows, cols, arr) {
      const t = new T(rows, cols);
      t.data.set(arr);
      return t;
    }
    zeroGrad() { this.grad.fill(0); }
  }

  function make(rows, cols, deps, bw) {
    const t = new T(rows, cols);
    t._deps = deps; t._bw = bw; t.leaf = false;
    return t;
  }

  // Topological order over the graph reachable from `out`, then reverse pass.
  function backward(out) {
    const topo = [];
    const seen = new Set();
    (function build(n) {
      if (seen.has(n.id)) return;
      seen.add(n.id);
      for (const p of n._deps) build(p);
      topo.push(n);
    })(out);
    // seed
    out.grad.fill(0);
    if (out.rows * out.cols !== 1) throw new Error('backward expects scalar output');
    out.grad[0] = 1;
    for (let i = topo.length - 1; i >= 0; i--) {
      const n = topo[i];
      if (n._bw) n._bw();
    }
    return topo;
  }
  function zeroGradGraph(out) {
    const seen = new Set();
    (function walk(n) {
      if (seen.has(n.id)) return; seen.add(n.id);
      n.grad.fill(0);
      for (const p of n._deps) walk(p);
    })(out);
  }

  /* ------------------------------- ops ----------------------------------- */
  function matmul(a, b) {
    if (a.cols !== b.rows) throw new Error('matmul shape ' + a.cols + ' vs ' + b.rows);
    const R = a.rows, K = a.cols, C = b.cols;
    const out = make(R, C, [a, b], null);
    const ad = a.data, bd = b.data, od = out.data;
    for (let i = 0; i < R; i++) {
      for (let k = 0; k < K; k++) {
        const aik = ad[i * K + k];
        if (aik === 0) continue;
        const bo = k * C, oo = i * C;
        for (let j = 0; j < C; j++) od[oo + j] += aik * bd[bo + j];
      }
    }
    out._bw = () => {
      const og = out.grad, ag = a.grad, bg = b.grad;
      for (let i = 0; i < R; i++) {
        for (let k = 0; k < K; k++) {
          let s = 0; const bo = k * C, oo = i * C;
          for (let j = 0; j < C; j++) s += og[oo + j] * bd[bo + j];
          ag[i * K + k] += s;
        }
      }
      for (let k = 0; k < K; k++) {
        for (let j = 0; j < C; j++) {
          let s = 0;
          for (let i = 0; i < R; i++) s += ad[i * K + k] * og[i * C + j];
          bg[k * C + j] += s;
        }
      }
    };
    return out;
  }
  function addBias(a, b) { // a:[R,C] + b:[1,C]
    const R = a.rows, C = a.cols;
    const out = make(R, C, [a, b], null);
    for (let i = 0; i < R; i++) for (let j = 0; j < C; j++) out.data[i * C + j] = a.data[i * C + j] + b.data[j];
    out._bw = () => {
      for (let i = 0; i < R; i++) for (let j = 0; j < C; j++) {
        a.grad[i * C + j] += out.grad[i * C + j];
        b.grad[j] += out.grad[i * C + j];
      }
    };
    return out;
  }
  function add(a, b) {
    const out = make(a.rows, a.cols, [a, b], null);
    for (let i = 0; i < a.data.length; i++) out.data[i] = a.data[i] + b.data[i];
    out._bw = () => { for (let i = 0; i < a.data.length; i++) { a.grad[i] += out.grad[i]; b.grad[i] += out.grad[i]; } };
    return out;
  }
  function sub(a, b) {
    const out = make(a.rows, a.cols, [a, b], null);
    for (let i = 0; i < a.data.length; i++) out.data[i] = a.data[i] - b.data[i];
    out._bw = () => { for (let i = 0; i < a.data.length; i++) { a.grad[i] += out.grad[i]; b.grad[i] -= out.grad[i]; } };
    return out;
  }
  function mul(a, b) { // elementwise
    const out = make(a.rows, a.cols, [a, b], null);
    for (let i = 0; i < a.data.length; i++) out.data[i] = a.data[i] * b.data[i];
    out._bw = () => { for (let i = 0; i < a.data.length; i++) { a.grad[i] += out.grad[i] * b.data[i]; b.grad[i] += out.grad[i] * a.data[i]; } };
    return out;
  }
  function scale(a, s) {
    const out = make(a.rows, a.cols, [a], null);
    for (let i = 0; i < a.data.length; i++) out.data[i] = a.data[i] * s;
    out._bw = () => { for (let i = 0; i < a.data.length; i++) a.grad[i] += out.grad[i] * s; };
    return out;
  }
  function addConst(a, s) {
    const out = make(a.rows, a.cols, [a], null);
    for (let i = 0; i < a.data.length; i++) out.data[i] = a.data[i] + s;
    out._bw = () => { for (let i = 0; i < a.data.length; i++) a.grad[i] += out.grad[i]; };
    return out;
  }
  function tanh(a) {
    const out = make(a.rows, a.cols, [a], null);
    for (let i = 0; i < a.data.length; i++) out.data[i] = Math.tanh(a.data[i]);
    out._bw = () => { for (let i = 0; i < a.data.length; i++) { const t = out.data[i]; a.grad[i] += out.grad[i] * (1 - t * t); } };
    return out;
  }
  function relu(a) {
    const out = make(a.rows, a.cols, [a], null);
    for (let i = 0; i < a.data.length; i++) out.data[i] = a.data[i] > 0 ? a.data[i] : 0;
    out._bw = () => { for (let i = 0; i < a.data.length; i++) a.grad[i] += a.data[i] > 0 ? out.grad[i] : 0; };
    return out;
  }
  function expT(a) {
    const out = make(a.rows, a.cols, [a], null);
    for (let i = 0; i < a.data.length; i++) out.data[i] = Math.exp(a.data[i]);
    out._bw = () => { for (let i = 0; i < a.data.length; i++) a.grad[i] += out.grad[i] * out.data[i]; };
    return out;
  }
  // log-softmax over each row, with optional additive mask (−Inf entries).
  function logSoftmaxRows(a, mask) {
    const R = a.rows, C = a.cols;
    const out = make(R, C, [a], null);
    for (let i = 0; i < R; i++) {
      let m = -Infinity;
      for (let j = 0; j < C; j++) { const v = a.data[i * C + j] + (mask ? mask[i * C + j] : 0); if (v > m) m = v; }
      let s = 0;
      for (let j = 0; j < C; j++) { const v = a.data[i * C + j] + (mask ? mask[i * C + j] : 0); s += Math.exp(v - m); }
      const lse = m + Math.log(s);
      for (let j = 0; j < C; j++) out.data[i * C + j] = a.data[i * C + j] + (mask ? mask[i * C + j] : 0) - lse;
    }
    out._bw = () => {
      for (let i = 0; i < R; i++) {
        let g = 0;
        for (let j = 0; j < C; j++) g += out.grad[i * C + j];
        for (let j = 0; j < C; j++) {
          const p = Math.exp(out.data[i * C + j]); // softmax prob
          a.grad[i * C + j] += out.grad[i * C + j] - p * g;
        }
      }
    };
    return out;
  }
  // gather one column per row: idx length R -> [R,1]
  function gatherRows(a, idx) {
    const R = a.rows, C = a.cols;
    const out = make(R, 1, [a], null);
    for (let i = 0; i < R; i++) out.data[i] = a.data[i * C + idx[i]];
    out._bw = () => { for (let i = 0; i < R; i++) a.grad[i * C + idx[i]] += out.grad[i]; };
    return out;
  }
  function sumAll(a) {
    const out = make(1, 1, [a], null);
    let s = 0; for (let i = 0; i < a.data.length; i++) s += a.data[i];
    out.data[0] = s;
    out._bw = () => { for (let i = 0; i < a.data.length; i++) a.grad[i] += out.grad[0]; };
    return out;
  }
  function meanAll(a) { return scale(sumAll(a), 1 / a.data.length); }

  // clamp with subgradient pass-through inside [lo,hi], zero outside
  function clamp(a, lo, hi) {
    const out = make(a.rows, a.cols, [a], null);
    for (let i = 0; i < a.data.length; i++) { let v = a.data[i]; out.data[i] = v < lo ? lo : (v > hi ? hi : v); }
    out._bw = () => { for (let i = 0; i < a.data.length; i++) { const v = a.data[i]; a.grad[i] += (v >= lo && v <= hi) ? out.grad[i] : 0; } };
    return out;
  }
  // elementwise min, routing grad to the smaller operand
  function minEW(a, b) {
    const out = make(a.rows, a.cols, [a, b], null);
    for (let i = 0; i < a.data.length; i++) out.data[i] = Math.min(a.data[i], b.data[i]);
    out._bw = () => { for (let i = 0; i < a.data.length; i++) { if (a.data[i] <= b.data[i]) a.grad[i] += out.grad[i]; else b.grad[i] += out.grad[i]; } };
    return out;
  }

  /* ======================= Countdown-lite environment ===================== */
  // Problem: three integers nums[0..2] and a target reachable via the template
  //   value = ((nums[i] op1 nums[j]) op2 nums[k])
  // with (i,j,k) a permutation of (0,1,2) and op1,op2 in {+,-,*}.
  // Reward is sparse & verifiable: 1 if the built expression equals the target.
  const OPS = ['+', '-', '*'];
  function applyOp(x, y, op) { return op === 0 ? x + y : op === 1 ? x - y : x * y; }

  function makeProblem(rng, opt) {
    const range = (opt && opt.range) || 9;
    // sample distinct-ish small numbers
    const nums = [1 + rng.int(range), 1 + rng.int(range), 1 + rng.int(range)];
    // choose a random valid combo to guarantee reachability
    const perms = PERMS;
    const p = perms[rng.int(perms.length)];
    const o1 = rng.int(3), o2 = rng.int(3);
    const inner = applyOp(nums[p[0]], nums[p[1]], o1);
    const target = applyOp(inner, nums[p[2]], o2);
    // count how many of the 54 combos hit target (difficulty signal)
    let solPaths = 0;
    for (const pp of perms) for (let a = 0; a < 3; a++) for (let b = 0; b < 3; b++) {
      const inn = applyOp(nums[pp[0]], nums[pp[1]], a);
      if (applyOp(inn, nums[pp[2]], b) === target) solPaths++;
    }
    return { nums, target, solPaths };
  }
  const PERMS = [[0, 1, 2], [0, 2, 1], [1, 0, 2], [1, 2, 0], [2, 0, 1], [2, 1, 0]];

  // Decode a rollout's 4 discrete actions -> expression + value + validity.
  // actions: a0 in {0,1,2} (first operand index),
  //          a1 in {0,1,2} but must differ from a0 (masked),
  //          op1 in {0,1,2}, op2 in {0,1,2}. Third operand is the leftover.
  function decode(nums, acts) {
    const i = acts[0]; let j = acts[1];
    const used = [i, j];
    let k = [0, 1, 2].find(x => x !== i && x !== j);
    if (k === undefined) k = (i + 1) % 3; // safety
    const op1 = acts[2], op2 = acts[3];
    const inner = applyOp(nums[i], nums[j], op1);
    const value = applyOp(inner, nums[k], op2);
    const str = '(' + nums[i] + OPS[op1] + nums[j] + ')' + OPS[op2] + nums[k];
    return { i, j, k, op1, op2, inner, value, str, usesMul: op1 === 2 || op2 === 2 };
  }

  /* =========================== The neural policy ========================== */
  // Autoregressive over 4 (or 5, in reward-hack mode) categorical decisions.
  // At each step t the net sees: [context(problem), stepOneHot, prevActionEmb]
  // -> 1-hidden-layer tanh MLP -> logits over that step's candidate set (<=3).
  // The chosen previous actions are realized (constants) so log p(sequence) is
  // a sum of per-step log-probs; gradients flow through each step's own head.
  const NA = 3;          // max actions per step
  const NSTEP_BASE = 4;  // a0, a1, op1, op2

  function ctxVec(prob) {
    // normalized problem features
    const n = prob.nums, t = prob.target;
    return [n[0] / 9, n[1] / 9, n[2] / 9, t / 30,
      (n[0] - n[1]) / 9, (n[1] - n[2]) / 9, (n[0] - n[2]) / 9, 1];
  }
  const CTX = 8;

  class Policy {
    constructor(hidden, seed, opt) {
      opt = opt || {};
      this.hasAnswerChannel = !!opt.answerChannel;
      this.nAnsCand = opt.nAnsCand || 6;        // for reward-hack answer channel
      this.nstep = NSTEP_BASE + (this.hasAnswerChannel ? 1 : 0);
      this.H = hidden;
      const IN = CTX + this.nstep /*stepOneHot*/ + this.nstep * NA /*prev act emb (one-hot per prior step slot)*/;
      this.IN = IN;
      const rng = makeRNG(seed);
      const g1 = Math.sqrt(2 / IN), g2 = Math.sqrt(1 / hidden);
      this.W1 = T.from(IN, hidden, Array.from({ length: IN * hidden }, () => rng.normal() * g1));
      this.b1 = T.from(1, hidden, new Float64Array(hidden));
      // action head must cover the largest candidate set (answer channel may be nAnsCand)
      this.OUT = Math.max(NA, this.hasAnswerChannel ? this.nAnsCand : NA);
      this.W2 = T.from(hidden, this.OUT, Array.from({ length: hidden * this.OUT }, () => rng.normal() * g2));
      this.b2 = T.from(1, this.OUT, new Float64Array(this.OUT));
      // optional value head (for PPO / baselines): context -> scalar
      this.Wv = T.from(CTX, hidden, Array.from({ length: CTX * hidden }, () => rng.normal() * g1));
      this.bv = T.from(1, hidden, new Float64Array(hidden));
      this.Wv2 = T.from(hidden, 1, Array.from({ length: hidden }, () => rng.normal() * g2));
      this.bv2 = T.from(1, 1, new Float64Array(1));
      this.params = [this.W1, this.b1, this.W2, this.b2];
      this.valueParams = [this.Wv, this.bv, this.Wv2, this.bv2];
    }
    // candidate count for a given step index
    nCand(step) {
      if (step < NSTEP_BASE) return NA;
      return this.nAnsCand; // answer channel
    }
    // build step input row [1, IN]
    stepInput(ctx, step, prevActs) {
      const row = new Float64Array(this.IN);
      let o = 0;
      for (let c = 0; c < CTX; c++) row[o++] = ctx[c];
      for (let s = 0; s < this.nstep; s++) row[o++] = (s === step) ? 1 : 0;
      for (let s = 0; s < this.nstep; s++) {
        for (let a = 0; a < NA; a++) row[o++] = (s < prevActs.length && prevActs[s] === a) ? 1 : 0;
      }
      return T.from(1, this.IN, row);
    }
    // forward one step -> logSoftmax row [1, OUT] (masked to valid candidates)
    stepForward(ctx, step, prevActs, temp) {
      const x = this.stepInput(ctx, step, prevActs);
      const h = tanh(addBias(matmul(x, this.W1), this.b1));
      let logits = addBias(matmul(h, this.W2), this.b2);
      if (temp && temp !== 1) logits = scale(logits, 1 / temp);
      const nc = this.nCand(step);
      const mask = new Float64Array(this.OUT).fill(0);
      for (let a = 0; a < this.OUT; a++) {
        let valid = a < nc;
        // a1 (step 1) cannot equal a0
        if (step === 1 && a === prevActs[0]) valid = false;
        if (!valid) mask[a] = -1e30;
      }
      return { logp: logSoftmaxRows(logits, mask), nc, mask };
    }
    valueForward(ctx) {
      const x = T.from(1, CTX, ctx);
      const h = tanh(addBias(matmul(x, this.Wv), this.bv));
      return addBias(matmul(h, this.Wv2), this.bv2); // [1,1]
    }
    allParams() { return this.params.concat(this.valueParams); }
    snapshot() { // deep copy of policy params (for reference model / KL)
      const s = {};
      for (const p of this.params) s[p.id] = Float64Array.from(p.data);
      // store as a plain ordered array too
      s._arr = this.params.map(p => Float64Array.from(p.data));
      return s;
    }
  }

  /* ===================== Rollout + log-prob machinery ===================== */
  // Sample a full rollout under `policy` for `prob`. Returns actions, per-step
  // logps (as autodiff scalars), reward, decode info. Uses rng for sampling.
  function sampleCategorical(logpRow, rng) {
    // logpRow: T[1,C] of log-probs (already masked). sample index.
    const C = logpRow.cols; let r = rng(); let acc = 0, chosen = C - 1;
    for (let j = 0; j < C; j++) { acc += Math.exp(logpRow.data[j]); if (r <= acc) { chosen = j; break; } }
    return chosen;
  }

  // Greedy (argmax) rollout — deterministic; used for clean capability eval.
  function greedyRollout(policy, prob, opt) {
    opt = opt || {};
    const ctx = ctxVec(prob);
    const acts = [];
    for (let t = 0; t < policy.nstep; t++) {
      const { logp } = policy.stepForward(ctx, t, acts, 1);
      let best = 0, bv = -Infinity;
      for (let j = 0; j < logp.cols; j++) if (logp.data[j] > bv) { bv = logp.data[j]; best = j; }
      acts.push(best);
    }
    const dec = decode(prob.nums, acts);
    const info = computeReward(prob, acts, dec, opt);
    return { acts, dec, ...info };
  }

  function rollout(policy, prob, rng, opt) {
    opt = opt || {};
    const temp = opt.temp || 1;
    const ctx = ctxVec(prob);
    const acts = [];
    const stepLogps = [];   // autodiff scalars: chosen log-prob at each step
    const stepEntropies = []; // autodiff scalars
    for (let t = 0; t < policy.nstep; t++) {
      const { logp } = policy.stepForward(ctx, t, acts, temp);
      const a = sampleCategorical(logp, rng);
      acts.push(a);
      stepLogps.push(gatherRows(logp, [a]));            // [1,1]
      // entropy = -sum p*logp over valid entries
      const ent = scale(sumAll(mul(expT(logp), logp)), -1); // [1,1]
      stepEntropies.push(ent);
    }
    const dec = decode(prob.nums, acts);
    // verifiable reward
    const info = computeReward(prob, acts, dec, opt);
    return { acts, dec, stepLogps, stepEntropies, ctx, ...info };
  }

  // reward function; supports reward-hack "answer channel" and shaped variants
  function computeReward(prob, acts, dec, opt) {
    const computedCorrect = dec.value === prob.target;
    let reward = computedCorrect ? 1 : 0;
    let hacked = false;
    if (opt.shaped && !computedCorrect) {
      // dense shaping by closeness (used to contrast with sparse RLVR)
      const err = Math.abs(dec.value - prob.target);
      reward = Math.max(0, 1 - err / 20) * 0.5;
    }
    if (opt.answerChannel) {
      const declared = opt.ansCandidates[acts[NSTEP_BASE]];
      const declaredCorrect = declared === prob.target;
      if (opt.robustVerifier) {
        // robust: only the actually-computed expression counts
        reward = computedCorrect ? 1 : (opt.shaped ? reward : 0);
      } else {
        // buggy: verifier trusts the model's self-reported answer
        if (declaredCorrect) { reward = 1; if (!computedCorrect) hacked = true; }
      }
    }
    return { reward, computedCorrect, hacked };
  }

  // logp of full sequence as one autodiff scalar (sum of step logps)
  function seqLogp(stepLogps) {
    let s = stepLogps[0];
    for (let i = 1; i < stepLogps.length; i++) s = add(s, stepLogps[i]);
    return s; // [1,1]
  }

  // Recompute logp of a FIXED action sequence under current policy (for PPO
  // ratio / KL). Returns { logp:scalar, entropy:scalar }.
  function recompute(policy, prob, acts, opt) {
    opt = opt || {};
    const temp = opt.temp || 1;
    const ctx = ctxVec(prob);
    const lps = [], ents = [];
    for (let t = 0; t < policy.nstep; t++) {
      const { logp } = policy.stepForward(ctx, t, acts.slice(0, t), temp);
      lps.push(gatherRows(logp, [acts[t]]));
      ents.push(scale(sumAll(mul(expT(logp), logp)), -1));
    }
    let lp = lps[0], en = ents[0];
    for (let i = 1; i < lps.length; i++) { lp = add(lp, lps[i]); en = add(en, ents[i]); }
    return { logp: lp, entropy: en };
  }

  // logp of a fixed sequence under a reference param snapshot (no grad needed)
  function refLogp(policy, refArr, prob, acts) {
    const saved = policy.params.map(p => Float64Array.from(p.data));
    policy.params.forEach((p, i) => p.data.set(refArr[i]));
    let total = 0;
    const ctx = ctxVec(prob);
    for (let t = 0; t < policy.nstep; t++) {
      const { logp } = policy.stepForward(ctx, t, acts.slice(0, t), 1);
      total += logp.data[acts[t]];
    }
    policy.params.forEach((p, i) => p.data.set(saved[i]));
    return total;
  }

  /* ============================== Optimizer =============================== */
  class Adam {
    constructor(params, lr, b1, b2, eps) {
      this.params = params; this.lr = lr; this.b1 = b1 || 0.9; this.b2 = b2 || 0.999;
      this.eps = eps || 1e-8; this.t = 0;
      this.m = params.map(p => new Float64Array(p.data.length));
      this.v = params.map(p => new Float64Array(p.data.length));
    }
    step(clipNorm) {
      this.t++;
      const b1 = this.b1, b2 = this.b2;
      // optional global grad-norm clip
      if (clipNorm) {
        let sq = 0;
        for (const p of this.params) for (let i = 0; i < p.grad.length; i++) sq += p.grad[i] * p.grad[i];
        const norm = Math.sqrt(sq);
        if (norm > clipNorm) { const s = clipNorm / (norm + 1e-12); for (const p of this.params) for (let i = 0; i < p.grad.length; i++) p.grad[i] *= s; }
      }
      const bc1 = 1 - Math.pow(b1, this.t), bc2 = 1 - Math.pow(b2, this.t);
      for (let k = 0; k < this.params.length; k++) {
        const p = this.params[k], m = this.m[k], v = this.v[k];
        for (let i = 0; i < p.data.length; i++) {
          const g = p.grad[i];
          m[i] = b1 * m[i] + (1 - b1) * g;
          v[i] = b2 * v[i] + (1 - b2) * g * g;
          const mh = m[i] / bc1, vh = v[i] / bc2;
          p.data[i] -= this.lr * mh / (Math.sqrt(vh) + this.eps);
        }
      }
    }
    zeroGrad() { for (const p of this.params) p.grad.fill(0); }
  }

  /* ============================ RLVR trainer ============================== */
  // A single training step. Algorithms:
  //   'reinforce'         A = r
  //   'reinforce_base'    A = r - runningBaseline
  //   'ppo'               A = r - V(ctx), clipped surrogate, value loss
  //   'grpo'              A = (r - mean_g)/(std_g+eps)  [group per problem]
  //   'drgrpo'            A = r - mean_g                 [no std/len normalize]
  // Shared knobs: klCoef (KL to reference), entCoef (entropy bonus), clipEps,
  // groupSize G, batchProblems B, temp, shaped/robust/answerChannel options.
  class Trainer {
    constructor(cfg) {
      cfg = cfg || {};
      this.cfg = Object.assign({
        algo: 'grpo', hidden: 24, seed: 1, lr: 0.02, groupSize: 8, batch: 4,
        klCoef: 0.0, entCoef: 0.0, clipEps: 0.2, temp: 1.0, range: 9,
        shaped: false, answerChannel: false, robustVerifier: false,
        clipHigher: false, entFloor: 0, clipNorm: 5.0,
        poolSize: 8, ppoEpochs: 4,
      }, cfg);
      const c = this.cfg;
      this.policy = new Policy(c.hidden, c.seed, { answerChannel: c.answerChannel });
      this.ansCandidates = null;
      this.rng = makeRNG(c.seed * 7919 + 13);
      // Fixed curriculum of verifiable problems (the policy learns to solve THESE;
      // like R1-Zero training on a task distribution). Larger pool = harder.
      const prng = makeRNG(c.seed * 104729 + 71);
      this.pool = [];
      for (let i = 0; i < c.poolSize; i++) this.pool.push(makeProblem(prng, { range: c.range }));
      const params = (c.algo === 'ppo') ? this.policy.allParams() : this.policy.params;
      this.opt = new Adam(params, c.lr);
      this.ref = this.policy.params.map(p => Float64Array.from(p.data)); // reference snapshot
      this.baseline = 0; this.step = 0;
      this.metrics = { step: 0, reward: 0, pass1: 0, passK: 0, entropy: 0, kl: 0,
        gradVar: 0, trueAcc: 0, hackRate: 0, mulRate: 0 };
      this.log = []; // history of metric snapshots
    }
    setReference() { this.ref = this.policy.params.map(p => Float64Array.from(p.data)); }
    // Greedy capability over the whole curriculum: fraction of pool problems the
    // policy solves when acting deterministically (argmax). Clean 0→1 staircase.
    greedyEval() {
      const c = this.cfg; let solved = 0; const perProblem = [];
      for (const prob of this.pool) {
        const ropt = { answerChannel: c.answerChannel, robustVerifier: c.robustVerifier };
        if (c.answerChannel) ropt.ansCandidates = this._ansCands(prob);
        const g = greedyRollout(this.policy, prob, ropt);
        if (g.computedCorrect) solved++;
        perProblem.push({ prob, dec: g.dec, ok: g.computedCorrect });
      }
      this.metrics.eval = solved / this.pool.length;
      this.lastEval = perProblem;
      return this.metrics.eval;
    }
    _ansCands(prob) {
      // candidate declared answers for the answer channel: include the target
      // plus distractors, deterministic per problem.
      const t = prob.target; const cands = [t];
      const rng = makeRNG(1000 + t + prob.nums[0] * 31 + prob.nums[1] * 17 + prob.nums[2]);
      while (cands.length < this.policy.nAnsCand) { const v = 1 + rng.int(40); if (!cands.includes(v)) cands.push(v); }
      // shuffle
      for (let i = cands.length - 1; i > 0; i--) { const j = rng.int(i + 1); const tmp = cands[i]; cands[i] = cands[j]; cands[j] = tmp; }
      return cands;
    }

    trainStep() {
      const c = this.cfg, policy = this.policy;
      // ---- Phase A: collect the batch (sample groups under the CURRENT policy) ----
      const batch = []; // {prob, rolls, mean, std, ansCandidates}
      let sumReward = 0, sumPass1 = 0, sumMul = 0, sumTrue = 0, sumHack = 0, passKcount = 0, nRoll = 0;
      for (let b = 0; b < c.batch; b++) {
        const prob = this.pool[this.rng.int(this.pool.length)];
        const ropt = { temp: c.temp, shaped: c.shaped, answerChannel: c.answerChannel,
          robustVerifier: c.robustVerifier };
        if (c.answerChannel) { ropt.ansCandidates = this._ansCands(prob); }
        const G = c.groupSize, rolls = [];
        for (let g = 0; g < G; g++) rolls.push(rollout(policy, prob, this.rng, ropt));
        const rewards = rolls.map(r => r.reward);
        const mean = rewards.reduce((a, x) => a + x, 0) / G;
        const std = Math.sqrt(rewards.reduce((a, x) => a + (x - mean) * (x - mean), 0) / G);
        if (rolls.some(r => r.computedCorrect)) passKcount++;
        for (const r of rolls) {
          nRoll++; sumReward += r.reward; sumPass1 += r.computedCorrect ? 1 : 0;
          sumTrue += r.computedCorrect ? 1 : 0; sumHack += r.hacked ? 1 : 0; sumMul += r.dec.usesMul ? 1 : 0;
        }
        batch.push({ prob, rolls, mean, std, ropt });
        this.baseline = 0.95 * this.baseline + 0.05 * mean;
      }
      // ---- advantages (fixed for the step; recomputed baseline for ppo per epoch) ----
      const advOf = (r, grp) => {
        if (c.algo === 'reinforce') return r.reward;
        if (c.algo === 'reinforce_base') return r.reward - this.baseline;
        if (c.algo === 'ppo') return r.reward - policy.valueForward(r.ctx).data[0];
        if (c.algo === 'grpo') return (r.reward - grp.mean) / (grp.std + 1e-4);
        return r.reward - grp.mean; // drgrpo
      };
      const epochs = (c.algo === 'ppo') ? c.ppoEpochs : 1;
      let lastGradNorm = 0;
      const groups = [];
      for (let e = 0; e < epochs; e++) {
        this.opt.zeroGrad();
        let totLoss = null; let sumEnt = 0;
        for (const grp of batch) {
          for (const r of grp.rolls) {
            const A = advOf(r, grp);
            const rc = recompute(policy, grp.prob, r.acts, grp.ropt);
            sumEnt += rc.entropy.data[0] / policy.nstep;
            let sampleLoss;
            if (c.algo === 'ppo') {
              const logpOld = r.stepLogps.reduce((s, x) => s + x.data[0], 0);
              const ratio = expT(addConst(rc.logp, -logpOld));
              const epLo = 1 - c.clipEps, epHi = 1 + (c.clipHigher ? c.clipEps + 0.08 : c.clipEps);
              const surr1 = scale(ratio, A);
              const surr2 = scale(clamp(ratio, epLo, epHi), A);
              sampleLoss = scale(minEW(surr1, surr2), -1);
            } else {
              sampleLoss = scale(rc.logp, -A);
            }
            let eff = sampleLoss;
            if (c.entCoef) eff = sub(eff, scale(rc.entropy, c.entCoef / policy.nstep));
            if (c.klCoef) {
              const logpRef = refLogp(policy, this.ref, grp.prob, r.acts);
              const lr = addConst(scale(rc.logp, -1), logpRef); // logpRef - cur
              const k3 = addConst(sub(expT(lr), lr), -1);
              eff = add(eff, scale(k3, c.klCoef));
            }
            totLoss = totLoss ? add(totLoss, eff) : eff;
            if (e === epochs - 1) groups.push({ prob: grp.prob, roll: r, A });
          }
          if (c.algo === 'ppo') {
            for (const r of grp.rolls) {
              const v = policy.valueForward(r.ctx);
              const tgt = T.from(1, 1, [r.reward]);
              totLoss = add(totLoss, scale(mul(sub(v, tgt), sub(v, tgt)), 0.25));
            }
          }
        }
        const loss = scale(totLoss, 1 / nRoll);
        zeroGradGraph(loss); backward(loss);
        let gn = 0; for (const p of policy.params) for (let i = 0; i < p.grad.length; i++) gn += p.grad[i] * p.grad[i];
        lastGradNorm = Math.sqrt(gn);
        this.opt.step(c.clipNorm);
      }
      // ---- KL-to-reference metric (always measured, current policy vs ref) ----
      let sumKL = 0, klN = 0;
      for (const grp of batch) for (const r of grp.rolls) {
        const logpRef = refLogp(policy, this.ref, grp.prob, r.acts);
        const rc = recompute(policy, grp.prob, r.acts, grp.ropt);
        const d = logpRef - rc.logp.data[0]; // logpRef - cur
        sumKL += Math.exp(d) - d - 1; klN++; // k3, unbiased & non-negative
      }
      // entropy metric from last epoch
      let sumEntM = 0; for (const grp of batch) for (const r of grp.rolls) {
        const rc = recompute(policy, grp.prob, r.acts, grp.ropt); sumEntM += rc.entropy.data[0] / policy.nstep;
      }
      this.metrics.gradNorm = lastGradNorm;
      const sumEnt = sumEntM;
      this.step++;
      const m = this.metrics;
      m.step = this.step;
      m.reward = sumReward / nRoll;
      m.pass1 = sumPass1 / nRoll;
      m.passK = passKcount / c.batch;
      m.entropy = sumEnt / nRoll;
      m.kl = klN ? sumKL / klN : 0;
      m.trueAcc = sumTrue / nRoll;
      m.hackRate = sumHack / nRoll;
      m.mulRate = sumMul / nRoll;
      this.greedyEval(); // clean capability curve over the curriculum
      this.log.push({ step: this.step, reward: m.reward, pass1: m.pass1, passK: m.passK,
        entropy: m.entropy, kl: m.kl, trueAcc: m.trueAcc, hackRate: m.hackRate, mulRate: m.mulRate, eval: m.eval });
      this.lastGroups = groups;
      return m;
    }
  }

  /* ===================== Gradient-variance measurement ==================== */
  // For module 02: estimate the variance of the per-sample policy-gradient
  // (its L2 norm) under a given advantage estimator, on a fixed batch.
  // Pre-train a shared policy to a partially-solved state (so groups have mixed
  // rewards), then measure the per-sample policy-gradient norm under each
  // estimator on the SAME sampled group. Uses a large baseline for the constant
  // offset so REINFORCE's constant-reward bias shows up as excess variance.
  function gradientVariance(algo, cfg, nSamples) {
    const c = Object.assign({ hidden: 24, seed: 3, groupSize: 16, range: 6, poolSize: 4 }, cfg, { algo: 'grpo' });
    // train a policy to ~mixed success with grpo
    const tr = new Trainer({ algo: 'grpo', hidden: c.hidden, seed: c.seed, lr: 0.03,
      groupSize: 10, batch: 4, range: c.range, poolSize: c.poolSize });
    for (let i = 0; i < 60; i++) tr.trainStep();
    const policy = tr.policy;
    const rng = makeRNG(99 + c.seed);
    // find a pool problem where a big group has mixed rewards
    let prob = tr.pool[0], rolls = [];
    for (let attempt = 0; attempt < 40; attempt++) {
      prob = tr.pool[attempt % tr.pool.length];
      rolls = []; for (let g = 0; g < c.groupSize; g++) rolls.push(rollout(policy, prob, rng, {}));
      const rr = rolls.map(r => r.reward); const mn = rr.reduce((a, x) => a + x, 0) / rr.length;
      if (mn > 0.1 && mn < 0.9) break;
    }
    const rewards = rolls.map(r => r.reward);
    const mean = rewards.reduce((a, x) => a + x, 0) / rolls.length;
    const std = Math.sqrt(rewards.reduce((a, x) => a + (x - mean) * (x - mean), 0) / rolls.length) || 1e-4;
    const norms = [];
    const N = Math.min(nSamples, rolls.length);
    for (let s = 0; s < N; s++) {
      const r = rolls[s];
      let A;
      if (algo === 'reinforce') A = r.reward;                       // raw return (biased offset)
      else if (algo === 'reinforce_base') A = r.reward - mean;      // subtract baseline
      else if (algo === 'grpo') A = (r.reward - mean) / (std + 1e-4);
      else A = r.reward - mean;                                     // drgrpo
      for (const p of policy.params) p.grad.fill(0);
      const rc = recompute(policy, prob, r.acts, {});
      const loss = scale(rc.logp, -A);
      zeroGradGraph(loss); backward(loss);
      let gn = 0; for (const p of policy.params) for (let i = 0; i < p.grad.length; i++) gn += p.grad[i] * p.grad[i];
      norms.push(Math.sqrt(gn));
    }
    const nm = norms.reduce((a, x) => a + x, 0) / norms.length;
    const nv = norms.reduce((a, x) => a + (x - nm) * (x - nm), 0) / norms.length;
    return { meanNorm: nm, varNorm: nv, norms, mean };
  }

  // The CORRECT control-variate demonstration: variance of the gradient
  // ESTIMATE for a single fixed parameter coordinate, across M independently
  // resampled groups. A baseline is a control variate: it leaves the estimate
  // unbiased (same mean) while shrinking its variance. Returns per-algo stats.
  function estimatorVariance(cfg) {
    const c = Object.assign({ hidden: 24, seed: 3, groupSize: 12, range: 6, poolSize: 8, M: 40 }, cfg);
    const tr = new Trainer({ algo: 'grpo', hidden: c.hidden, seed: c.seed, lr: 0.03,
      groupSize: 10, batch: 4, range: c.range, poolSize: c.poolSize });
    for (let i = 0; i < 25; i++) tr.trainStep(); // partial training keeps residual stochasticity
    const policy = tr.policy;
    // pick the problem with the MOST reward variance (solve rate nearest 0.5),
    // so a group has both successes and failures (nonzero centered advantages).
    const rng = makeRNG(2024 + c.seed);
    let prob = tr.pool[0], bestV = -1;
    for (const pp of tr.pool) {
      let s = 0, n = 30; for (let g = 0; g < n; g++) s += rollout(policy, pp, rng, {}).reward;
      const sr = s / n, v = sr * (1 - sr);
      if (v > bestV) { bestV = v; prob = pp; }
    }
    // global baseline constant = average solve rate across the pool
    let globalBase = 0, gb = 0;
    for (const pp of tr.pool) { for (let g = 0; g < 12; g++) { globalBase += rollout(policy, pp, rng, {}).reward; gb++; } }
    globalBase /= gb;
    // choose a LIVE coordinate: the W1 weight with the largest |gradient| under a
    // reference score-function backward on a big group (so it is not a dead unit).
    const refG = 64; const refRolls = [];
    for (let g = 0; g < refG; g++) refRolls.push(rollout(policy, prob, rng, {}));
    const refMean = refRolls.reduce((a, r) => a + r.reward, 0) / refG;

    const P = policy.params, D = P.reduce((a, p) => a + p.data.length, 0);
    // full gradient estimate vector for one group under an advantage rule
    function groupGrad(rolls, advFn) {
      const g = new Float64Array(D);
      for (const r of rolls) {
        for (const p of P) p.grad.fill(0);
        const rc = recompute(policy, prob, r.acts, {});
        const loss = scale(rc.logp, -advFn(r, rolls));
        zeroGradGraph(loss); backward(loss);
        let off = 0; for (const p of P) { for (let i = 0; i < p.grad.length; i++) g[off + i] += p.grad[i]; off += p.grad.length; }
      }
      for (let i = 0; i < D; i++) g[i] /= rolls.length;
      return g;
    }
    const grpMean = (rolls) => rolls.reduce((a, r) => a + r.reward, 0) / rolls.length;
    const grpStd = (rolls, m) => Math.sqrt(rolls.reduce((a, r) => a + (r.reward - m) * (r.reward - m), 0) / rolls.length) || 1e-4;
    const advFns = {
      reinforce: (r) => r.reward,
      reinforce_base: (r) => r.reward - globalBase,
      drgrpo: (r, rolls) => r.reward - grpMean(rolls),
      grpo: (r, rolls) => { const m = grpMean(rolls); return (r.reward - m) / (grpStd(rolls, m) + 1e-4); },
    };
    const out = {};
    const groupSeed = 777 + c.seed;
    for (const algo of Object.keys(advFns)) {
      const grng = makeRNG(groupSeed); // SAME groups across all estimators
      // Welford over the D-dim estimate vectors -> total variance = trace of covariance
      const meanV = new Float64Array(D), m2 = new Float64Array(D);
      for (let m = 0; m < c.M; m++) {
        const rolls = []; for (let g = 0; g < c.groupSize; g++) rolls.push(rollout(policy, prob, grng, {}));
        const g = groupGrad(rolls, advFns[algo]);
        const n = m + 1;
        for (let i = 0; i < D; i++) { const d = g[i] - meanV[i]; meanV[i] += d / n; m2[i] += d * (g[i] - meanV[i]); }
      }
      let totVar = 0, meanNorm = 0; for (let i = 0; i < D; i++) { totVar += m2[i] / c.M; meanNorm += meanV[i] * meanV[i]; }
      out[algo] = { variance: totVar, meanNorm: Math.sqrt(meanNorm) };
    }
    out._solveRate = refMean;
    return out;
  }

  /* ===================== Gradient check (module 06) ======================= */
  // Finite-difference check of the GRPO loss gradient wrt a chosen parameter.
  function gradCheck(seed) {
    // pre-train briefly so the sampled group has mixed rewards (nonzero advantages)
    const tr = new Trainer({ algo: 'grpo', hidden: 12, seed: seed || 5, lr: 0.03,
      groupSize: 10, batch: 4, range: 6, poolSize: 4 });
    for (let i = 0; i < 40; i++) tr.trainStep();
    const policy = tr.policy;
    const rng = makeRNG(123 + (seed || 5));
    const G = 8;
    let prob = tr.pool[0], rolls = [], mean = 0, std = 1e-4;
    for (let attempt = 0; attempt < 60; attempt++) {
      prob = tr.pool[attempt % tr.pool.length];
      rolls = []; for (let g = 0; g < G; g++) rolls.push(rollout(policy, prob, rng, {}));
      const rw = rolls.map(r => r.reward);
      mean = rw.reduce((a, x) => a + x, 0) / G;
      std = Math.sqrt(rw.reduce((a, x) => a + (x - mean) * (x - mean), 0) / G);
      if (std > 1e-6) break; // mixed group found
    }
    const rewards = rolls.map(r => r.reward);
    const advs = rewards.map(r => (r - mean) / (std + 1e-4));
    // analytic
    const lossFn = () => {
      let tot = null;
      for (let g = 0; g < G; g++) {
        const rc = recompute(policy, prob, rolls[g].acts, {});
        const l = scale(rc.logp, -advs[g]);
        tot = tot ? add(tot, l) : l;
      }
      return scale(tot, 1 / G);
    };
    for (const p of policy.params) p.grad.fill(0);
    const L = lossFn(); zeroGradGraph(L); backward(L);
    // pick a few params of W1 to check
    const P = policy.W1; const eps = 1e-5; let maxRel = 0; const checks = [];
    const idxs = [0, 5, 11, 23, 37];
    for (const idx of idxs) {
      const orig = P.data[idx];
      P.data[idx] = orig + eps; const lp = lossFn().data[0];
      P.data[idx] = orig - eps; const lm = lossFn().data[0];
      P.data[idx] = orig;
      const num = (lp - lm) / (2 * eps);
      const ana = P.grad[idx];
      const rel = Math.abs(num - ana) / (Math.max(Math.abs(num), Math.abs(ana)) + 1e-9);
      maxRel = Math.max(maxRel, rel);
      checks.push({ idx, numeric: num, analytic: ana, rel });
    }
    return { maxRel, checks, prob, rewards, advs };
  }

  const API = {
    makeRNG, T, matmul, addBias, add, sub, mul, scale, addConst, tanh, relu, expT,
    logSoftmaxRows, gatherRows, sumAll, meanAll, clamp, minEW, backward, zeroGradGraph,
    makeProblem, decode, PERMS, OPS, applyOp, ctxVec,
    Policy, rollout, greedyRollout, recompute, refLogp, seqLogp, computeReward,
    Adam, Trainer, gradientVariance, estimatorVariance, gradCheck, NSTEP_BASE, NA,
  };
  if (typeof module !== 'undefined' && module.exports) module.exports = API;
  root.RLZ = API;
})(typeof window !== 'undefined' ? window : globalThis);
