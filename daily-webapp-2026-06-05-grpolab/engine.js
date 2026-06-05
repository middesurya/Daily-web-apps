/* ============================================================================
   GRPOLab core engine — reverse-mode tensor autodiff + RLVR environments
   + REINFORCE / GRPO trainers with KL anchoring, entropy bonus, reward shaping.

   DOM-free on purpose: verified in Node (engine_test.js), then inlined verbatim
   into index.html. Zero dependencies.

   The star of this lab is the *algorithm* (verifiable-reward RL), so the policy
   is kept deliberately small and legible — a 1-hidden-layer MLP over numeric
   state features — so the GRPO mechanism stays the thing you actually watch.
   ============================================================================ */
(function (root) {
  'use strict';

  // ---- RNG (seedable, deterministic) --------------------------------------
  function mulberry32(seed) {
    let a = seed >>> 0;
    return function () {
      a |= 0; a = (a + 0x6D2B79F5) | 0;
      let t = Math.imul(a ^ (a >>> 15), 1 | a);
      t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
      return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
    };
  }
  // Explicit integer state so callers (eval/visualization) can snapshot &
  // restore the stream and avoid perturbing a training run.
  let RS = 12345 >>> 0;
  function rand() {
    RS = (RS + 0x6D2B79F5) | 0;
    let t = Math.imul(RS ^ (RS >>> 15), 1 | RS);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  }
  function setSeed(s) { RS = s >>> 0; }
  function snapRng() { return RS; }
  function setRng(s) { RS = s >>> 0; }
  function randn() {
    let u = 0, v = 0;
    while (u === 0) u = rand();
    while (v === 0) v = rand();
    return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * v);
  }
  function sampleCategorical(probs) {
    let r = rand(), c = 0;
    for (let i = 0; i < probs.length; i++) { c += probs[i]; if (r < c) return i; }
    return probs.length - 1;
  }

  // ---- Tensor (matrix) with autograd tape ----------------------------------
  let TAPE = [];
  let RECORD = true;
  function noGrad(fn) { const p = RECORD; RECORD = false; try { return fn(); } finally { RECORD = p; } }

  class T {
    constructor(rows, cols, data) {
      this.rows = rows; this.cols = cols;
      this.data = data || new Float64Array(rows * cols);
      this.grad = null; this._bw = null; this._parents = null;
    }
    static zeros(r, c) { return new T(r, c); }
    ensureGrad() { if (!this.grad) this.grad = new Float64Array(this.rows * this.cols); return this.grad; }
    clone() { return new T(this.rows, this.cols, this.data.slice()); }
  }
  function record(out, parents, bw) { if (RECORD) { out._parents = parents; out._bw = bw; TAPE.push(out); } return out; }

  function matmul(A, B) {
    const m = A.rows, k = A.cols, n = B.cols, out = new T(m, n);
    const ad = A.data, bd = B.data, od = out.data;
    for (let i = 0; i < m; i++)
      for (let p = 0; p < k; p++) {
        const a = ad[i * k + p]; if (a === 0) continue;
        const bo = p * n, oo = i * n;
        for (let j = 0; j < n; j++) od[oo + j] += a * bd[bo + j];
      }
    return record(out, [A, B], (g) => {
      const Ag = A.ensureGrad(), Bg = B.ensureGrad();
      for (let i = 0; i < m; i++)
        for (let p = 0; p < k; p++) {
          let s = 0; const oo = i * n, bo = p * n;
          for (let j = 0; j < n; j++) s += g[oo + j] * bd[bo + j];
          Ag[i * k + p] += s;
        }
      for (let p = 0; p < k; p++)
        for (let j = 0; j < n; j++) {
          let s = 0; for (let i = 0; i < m; i++) s += A.data[i * k + p] * g[i * n + j];
          Bg[p * n + j] += s;
        }
    });
  }
  function addBias(X, b) {
    const m = X.rows, n = X.cols, out = new T(m, n);
    for (let i = 0; i < m; i++) for (let j = 0; j < n; j++) out.data[i * n + j] = X.data[i * n + j] + b.data[j];
    return record(out, [X, b], (g) => {
      const Xg = X.ensureGrad(), bg = b.ensureGrad();
      for (let i = 0; i < m * n; i++) Xg[i] += g[i];
      for (let i = 0; i < m; i++) for (let j = 0; j < n; j++) bg[j] += g[i * n + j];
    });
  }
  function add(A, B) {
    const out = new T(A.rows, A.cols);
    for (let i = 0; i < out.data.length; i++) out.data[i] = A.data[i] + B.data[i];
    return record(out, [A, B], (g) => { const Ag = A.ensureGrad(), Bg = B.ensureGrad(); for (let i = 0; i < g.length; i++) { Ag[i] += g[i]; Bg[i] += g[i]; } });
  }
  function scale(A, s) {
    const out = new T(A.rows, A.cols);
    for (let i = 0; i < A.data.length; i++) out.data[i] = A.data[i] * s;
    return record(out, [A], (g) => { const Ag = A.ensureGrad(); for (let i = 0; i < g.length; i++) Ag[i] += g[i] * s; });
  }
  function tanh(A) {
    const out = new T(A.rows, A.cols);
    for (let i = 0; i < A.data.length; i++) out.data[i] = Math.tanh(A.data[i]);
    return record(out, [A], (g) => { const Ag = A.ensureGrad(); for (let i = 0; i < g.length; i++) { const t = out.data[i]; Ag[i] += g[i] * (1 - t * t); } });
  }

  // Weighted policy-gradient loss.
  //   logits[m,A], actions[m], weights[m] (advantage; may be negative)
  //   loss = mean_i weights_i * (-log softmax(logits_i)[actions_i])
  function pgLoss(logits, actions, weights) {
    const m = logits.rows, n = logits.cols, probsAll = new Float64Array(m * n);
    let lossVal = 0; const logp = new Float64Array(m), ent = new Float64Array(m);
    for (let i = 0; i < m; i++) {
      let mx = -Infinity; for (let j = 0; j < n; j++) mx = Math.max(mx, logits.data[i * n + j]);
      let s = 0; for (let j = 0; j < n; j++) { const e = Math.exp(logits.data[i * n + j] - mx); probsAll[i * n + j] = e; s += e; }
      let e2 = 0;
      for (let j = 0; j < n; j++) { const p = probsAll[i * n + j] / s; probsAll[i * n + j] = p; if (p > 1e-12) e2 -= p * Math.log(p); }
      ent[i] = e2;
      const a = actions[i], lp = Math.log(Math.max(probsAll[i * n + a], 1e-12));
      logp[i] = lp; lossVal += weights[i] * (-lp);
    }
    lossVal /= m;
    const out = new T(1, 1, new Float64Array([lossVal]));
    out._logp = logp; out._entropy = ent;
    return record(out, [logits], (g) => {
      const Lg = logits.ensureGrad(); const scl = g[0] / m;
      for (let i = 0; i < m; i++) {
        const a = actions[i], w = weights[i];
        for (let j = 0; j < n; j++) Lg[i * n + j] += scl * w * (probsAll[i * n + j] - (j === a ? 1 : 0));
      }
    });
  }

  // mean entropy of rows of logits, as a scalar tensor (for entropy bonus)
  function entropyTerm(logits) {
    const m = logits.rows, n = logits.cols, P = new Float64Array(m * n); let H = 0;
    for (let i = 0; i < m; i++) {
      let mx = -Infinity; for (let j = 0; j < n; j++) mx = Math.max(mx, logits.data[i * n + j]);
      let s = 0; for (let j = 0; j < n; j++) { const e = Math.exp(logits.data[i * n + j] - mx); P[i * n + j] = e; s += e; }
      for (let j = 0; j < n; j++) { const p = P[i * n + j] / s; P[i * n + j] = p; if (p > 1e-12) H -= p * Math.log(p); }
    }
    H /= m;
    const out = new T(1, 1, new Float64Array([H]));
    return record(out, [logits], (g) => {
      const Lg = logits.ensureGrad(); const scl = g[0] / m;
      for (let i = 0; i < m; i++) {
        let sumk = 0; for (let k = 0; k < n; k++) { const p = P[i * n + k]; sumk += p * (Math.log(Math.max(p, 1e-12)) + 1); }
        for (let j = 0; j < n; j++) { const p = P[i * n + j]; Lg[i * n + j] += scl * (-p * (Math.log(Math.max(p, 1e-12)) + 1) + p * sumk); }
      }
    });
  }

  function backward(loss) {
    loss.ensureGrad()[0] = 1;
    for (let i = TAPE.length - 1; i >= 0; i--) { const node = TAPE[i]; if (node._bw && node.grad) node._bw(node.grad); }
  }
  function resetTape() { TAPE = []; }

  // ---- Parameter & Adam ----------------------------------------------------
  function param(rows, cols, scale) {
    const t = new T(rows, cols);
    const sd = scale == null ? Math.sqrt(2 / (rows + cols)) : scale;
    for (let i = 0; i < t.data.length; i++) t.data[i] = randn() * sd;
    t.isParam = true; return t;
  }
  class Adam {
    constructor(params, lr, b1, b2, eps) {
      this.params = params; this.lr = lr || 0.01; this.b1 = b1 || 0.9; this.b2 = b2 || 0.999; this.eps = eps || 1e-8; this.t = 0;
      this.m = params.map(p => new Float64Array(p.data.length));
      this.v = params.map(p => new Float64Array(p.data.length));
    }
    zeroGrad() { for (const p of this.params) if (p.grad) p.grad.fill(0); }
    step(clip) {
      this.t++;
      const bc1 = 1 - Math.pow(this.b1, this.t), bc2 = 1 - Math.pow(this.b2, this.t);
      for (let k = 0; k < this.params.length; k++) {
        const p = this.params[k]; if (!p.grad) continue; const m = this.m[k], v = this.v[k];
        if (clip) {
          let nrm = 0; for (let i = 0; i < p.grad.length; i++) nrm += p.grad[i] * p.grad[i]; nrm = Math.sqrt(nrm);
          if (nrm > clip) { const s = clip / nrm; for (let i = 0; i < p.grad.length; i++) p.grad[i] *= s; }
        }
        for (let i = 0; i < p.data.length; i++) {
          const g = p.grad[i];
          m[i] = this.b1 * m[i] + (1 - this.b1) * g;
          v[i] = this.b2 * v[i] + (1 - this.b2) * g * g;
          p.data[i] -= this.lr * (m[i] / bc1) / (Math.sqrt(v[i] / bc2) + this.eps);
        }
      }
    }
  }

  // ---- MLP policy: featDim -> hidden(tanh) -> nActions logits ---------------
  class MLPPolicy {
    constructor(featDim, hidden, nActions) {
      this.fd = featDim; this.h = hidden; this.na = nActions;
      this.W1 = param(featDim, hidden); this.b1 = param(1, hidden, 0);
      this.W2 = param(hidden, nActions); this.b2 = param(1, nActions, 0);
    }
    params() { return [this.W1, this.b1, this.W2, this.b2]; }
    logits(X) { return addBias(matmul(tanh(addBias(matmul(X, this.W1), this.b1)), this.W2), this.b2); }
    // fast single-state forward (no tape) -> Float64Array logits
    fwd1(feat) {
      const h = new Float64Array(this.h);
      for (let j = 0; j < this.h; j++) { let s = this.b1.data[j]; for (let i = 0; i < this.fd; i++) s += feat[i] * this.W1.data[i * this.h + j]; h[j] = Math.tanh(s); }
      const o = new Float64Array(this.na);
      for (let a = 0; a < this.na; a++) { let s = this.b2.data[a]; for (let j = 0; j < this.h; j++) s += h[j] * this.W2.data[j * this.na + a]; o[a] = s; }
      return o;
    }
  }
  function softmaxArr(a, temp) {
    temp = temp || 1; const n = a.length, o = new Float64Array(n); let mx = -Infinity;
    for (let i = 0; i < n; i++) mx = Math.max(mx, a[i]);
    let s = 0; for (let i = 0; i < n; i++) { const e = Math.exp((a[i] - mx) / temp); o[i] = e; s += e; }
    for (let i = 0; i < n; i++) o[i] /= s; return o;
  }
  function cloneMLP(m) {
    const c = new MLPPolicy(m.fd, m.h, m.na), ps = m.params(), cs = c.params();
    for (let i = 0; i < ps.length; i++) cs[i].data.set(ps[i].data); return c;
  }

  // ============================================================================
  // ENVIRONMENTS
  // ============================================================================

  // --- k-armed Gaussian bandit (Modules 01/02) ---
  function makeBandit(k, gap) {
    const means = []; for (let i = 0; i < k; i++) means.push(randn());
    let best = 0; for (let i = 1; i < k; i++) if (means[i] > means[best]) best = i;
    means[best] += (gap || 1.0);
    return { k, means, best, pull(a) { return means[a] + randn() * 0.5; } };
  }

  // --- Countdown: a 2-step arithmetic MDP (Modules 03 / 05 / 06) ---
  // Given numbers n1,n2,n3 and a target t = ((n1 o1 n2) o2 n3), the agent must
  // recover the ops by acting: step0 picks o1 (combine running value with n2),
  // step1 picks o2 (combine with n3). Reward is VERIFIABLE: +1 iff the value it
  // builds equals the target. Numeric state features make the inverse-arithmetic
  // genuinely learnable from scratch by a small policy.
  const OPS = ['+', '-', '×'];
  function applyOp(a, op, b) { return op === 0 ? a + b : op === 1 ? a - b : a * b; }
  function makeCountdownProblem() {
    let n1, n2, n3, o1, o2, t, ok = false, guard = 0;
    while (!ok && guard++ < 300) {
      n1 = 1 + (rand() * 9 | 0); n2 = 1 + (rand() * 9 | 0); n3 = 1 + (rand() * 9 | 0);
      o1 = rand() * 3 | 0; o2 = rand() * 3 | 0;
      t = applyOp(applyOp(n1, o1, n2), o2, n3);
      if (t >= -50 && t <= 100) {
        let cnt = 0; for (let a = 0; a < 3; a++) for (let b = 0; b < 3; b++) if (applyOp(applyOp(n1, a, n2), b, n3) === t) cnt++;
        if (cnt <= 2 || rand() < 0.25) ok = true;
      }
    }
    return { n1, n2, n3, o1, o2, t };
  }
  function makeCountdownEnv(rewardMode) {
    const p = makeCountdownProblem();
    return {
      kind: 'countdown', p, nActions: 3, featDim: 7, rewardMode: rewardMode || 'verifiable',
      reset() { this.c = p.n1; this.s = 0; this.ops = []; return this; },
      // fully-observable state: all numbers + target + running value + step.
      // (step0 needs n3 to plan the second op — partial observability caps pass@1.)
      feat() { return [p.n1 / 12, p.n2 / 12, p.n3 / 12, p.t / 24, this.c / 24, this.s === 0 ? 1 : 0, this.s === 1 ? 1 : 0]; },
      act(a) {
        const nn = this.s === 0 ? p.n2 : p.n3; this.c = applyOp(this.c, a, nn); this.ops.push(a); this.s++;
        const done = this.s >= 2;
        let reward = 0;
        if (done) {
          const correct = this.c === p.t;
          if (this.rewardMode === 'verifiable') reward = correct ? 1 : 0;
          else if (this.rewardMode === 'partial') reward = correct ? 1 : Math.max(0, 1 - Math.abs(this.c - p.t) / 20) * 0.6;
          else if (this.rewardMode === 'hack') reward = (correct ? 1 : 0) + (this.ops.filter(o => o === 2).length) * 0.5; // proxy: rewards using ×
          this.correct = correct;
        }
        return { done, reward };
      }
    };
  }

  // --- Countdown-Reach: the headline MDP (Modules 03 / 04 / 05 / 06) ---
  // Given a START value and a TARGET, the agent transforms start -> target by
  // applying operations from a small toolbox, one per step, then STOPs. Reward
  // is VERIFIABLE: +1 iff the value it builds equals the target exactly. Unlike
  // *inverting* a fixed expression (which a tiny legible policy literally cannot
  // represent — multiplication has no easy inverse), forward search is learnable:
  // the agent sees the running value and closes the gap. Variable length means
  // harder (bigger-gap) problems require MORE steps — the toy analogue of the
  // "aha moment" / test-time compute emerging from RL.
  const REACH_TOOLS = [
    { l: '+1', f: (v) => v + 1 }, { l: '+2', f: (v) => v + 2 },
    { l: '×2', f: (v) => v * 2 }, { l: '−3', f: (v) => v - 3 }
  ]; // action index 4 == STOP
  const REACH_SCALE = 24, REACH_MAXSTEPS = 12;
  function makeReachProblem() {
    const s = 1 + (rand() * 4 | 0); let v = s; const k = 2 + (rand() * 4 | 0);
    for (let i = 0; i < k; i++) { const nv = REACH_TOOLS[rand() * REACH_TOOLS.length | 0].f(v); if (nv >= 0 && nv <= 40) v = nv; }
    return { s, t: v };
  }
  function makeReachEnv(rewardMode) {
    const p = makeReachProblem();
    return {
      kind: 'reach', p, nActions: 5, featDim: 6, rewardMode: rewardMode || 'verifiable',
      maxT: REACH_SCALE, maxSteps: REACH_MAXSTEPS,
      reset() { this.v = p.s; this.n = 0; this.traj = [p.s]; return this; },
      feat() { return [p.s / REACH_SCALE, this.v / REACH_SCALE, p.t / REACH_SCALE, (p.t - this.v) / REACH_SCALE, this.n / REACH_MAXSTEPS, this.v === p.t ? 1 : 0]; },
      act(a) {
        if (a === 4 || this.n >= REACH_MAXSTEPS) {
          this.done = true; this.correct = this.v === p.t;
          const exact = this.correct ? 1 : 0, shaped = -Math.abs(this.v - p.t) / REACH_SCALE * 0.5;
          if (this.rewardMode === 'ramble') return { done: true, reward: exact + shaped + 0.05 * this.n }; // proxy PAYS for length -> rambling
          return { done: true, reward: exact + shaped - 0.03 * this.n };
        }
        this.v = REACH_TOOLS[a].f(this.v); this.n++; this.traj.push(this.v);
        return { done: false, reward: 0 };
      }
    };
  }

  // --- Accumulator: a variable-length MDP that reveals emergent reasoning length
  //     (Module 04). Start at 0; actions {+1,+2,+3,STOP}. Reward at STOP is +1 if
  //     value==target minus a small per-step "thinking cost". Optimal #steps grows
  //     with the target, so RL makes the policy *spend more steps on harder problems*
  //     — the toy analogue of the "aha moment" / test-time-compute emerging from RL.
  function makeAccumEnv(maxT, stepCost) {
    const t = 1 + (rand() * maxT | 0);
    return {
      kind: 'accum', t, maxT, stepCost: stepCost == null ? 0.03 : stepCost, nActions: 4, featDim: 4, maxSteps: 14,
      reset() { this.v = 0; this.n = 0; return this; },
      feat() { return [this.v / this.maxT, this.t / this.maxT, this.n / this.maxSteps, (this.t - this.v) / this.maxT]; },
      act(a) {
        if (a === 3 || this.n >= this.maxSteps) {
          this.done = true; this.correct = this.v === this.t;
          // verifiable exact-hit bonus (+1) is the real signal; a small distance
          // shaping term makes it learnable from scratch (a true-from-zero RL agent
          // almost never lands the exact sum by chance). Step cost buys the
          // length/accuracy tradeoff that yields *emergent* reasoning length.
          const exact = this.v === this.t ? 1 : 0;
          const shaped = -Math.abs(this.v - this.t) / this.maxT * 0.5;
          return { done: true, reward: exact + shaped - this.stepCost * this.n };
        }
        this.v += (a + 1); this.n++;
        return { done: false, reward: 0 };
      }
    };
  }

  // ============================================================================
  // TRAINERS
  // ============================================================================

  // --- Bandit policy-gradient (Modules 01/02) ---
  class BanditPolicy {
    constructor(k) { this.logits = new Float64Array(k); this.k = k; }
    probs() {
      let mx = -Infinity; for (const l of this.logits) mx = Math.max(mx, l);
      let s = 0; const p = new Float64Array(this.k);
      for (let i = 0; i < this.k; i++) { p[i] = Math.exp(this.logits[i] - mx); s += p[i]; }
      for (let i = 0; i < this.k; i++) p[i] /= s; return p;
    }
    update(actions, advs, lr) {
      const p = this.probs(), g = new Float64Array(this.k);
      for (let n = 0; n < actions.length; n++) { const a = actions[n], A = advs[n]; for (let j = 0; j < this.k; j++) g[j] += A * ((j === a ? 1 : 0) - p[j]); }
      for (let j = 0; j < this.k; j++) this.logits[j] += lr * g[j] / actions.length;
    }
  }
  // baseline ∈ {'none','mean','grpo'}
  function trainBanditStep(env, pol, opts) {
    const G = opts.group || 8, lr = opts.lr || 0.1, baseline = opts.baseline || 'none';
    const p = pol.probs(), actions = [], rewards = [];
    for (let g = 0; g < G; g++) { const a = sampleCategorical(p); actions.push(a); rewards.push(env.pull(a)); }
    let advs;
    if (baseline === 'none') advs = rewards.slice();
    else if (baseline === 'mean') { const mu = mean(rewards); advs = rewards.map(r => r - mu); }
    else { const mu = mean(rewards), sd = std(rewards, mu) + 1e-6; advs = rewards.map(r => (r - mu) / sd); }
    pol.update(actions, advs, lr);
    return { actions, rewards, advs, probs: pol.probs(), gradVar: variance(advs) };
  }

  // --- Generic GRPO / REINFORCE trainer over an MDP environment ---
  // envFactory() must return a fresh env (same problem replayed across the group).
  function makeRLTrainer(envFactory, opts) {
    opts = opts || {};
    const probe = envFactory();
    const policy = new MLPPolicy(probe.featDim, opts.hidden || 24, probe.nActions);
    const ref = opts.kl ? cloneMLP(policy) : null;
    const opt = new Adam(policy.params(), opts.lr || 0.05);
    const st = {
      policy, ref, opt, step: 0, na: probe.nActions, fd: probe.featDim,
      group: opts.group || 8, batch: opts.batch || 6,
      klBeta: opts.kl || 0, entBeta: opts.ent || 0, temp: opts.temp || 1,
      baseline: opts.baseline || 'grpo', // 'grpo' | 'mean' | 'none'
      rewardMode: opts.rewardMode || probe.rewardMode || 'verifiable',
      envFactory, history: [], lastBatch: null
    };

    // roll out one episode on a (reset) env, sampling actions from the policy
    function rollout(env, temp) {
      env.reset(); const states = [], actions = []; let R = 0, steps = 0;
      while (true) {
        const f = env.feat(); const lg = policy.fwd1(f); const pr = softmaxArr(lg, temp);
        const a = sampleCategorical(pr);
        states.push(f); actions.push(a); steps++;
        const r = env.act(a); R += r.reward;
        if (r.done) break;
        if (steps > (env.maxSteps || 8) + 2) break;
      }
      return { states, actions, R, steps, correct: !!env.correct };
    }

    function trainStep() {
      st.opt.zeroGrad(); resetTape();
      const display = [];
      let totR = 0, totCorrect = 0, nEp = 0, totSteps = 0;
      const featRows = [], actionList = [], weightList = [];

      for (let b = 0; b < st.batch; b++) {
        // one problem; replay it across the group (GRPO needs comparable samples)
        const seed = (rand() * 1e9) >>> 0;
        const eps = [];
        for (let g = 0; g < st.group; g++) {
          setSeedKeepProblem(seed, g); // re-instantiate same problem, vary rollout noise
          const env = st._envForSeed(seed);
          const ep = rollout(env, st.temp);
          eps.push(ep); totR += ep.R; totCorrect += ep.correct ? 1 : 0; nEp++; totSteps += ep.steps;
        }
        const Rs = eps.map(e => e.R);
        const mu = mean(Rs);
        let advs;
        if (st.baseline === 'none') advs = Rs.slice();
        else if (st.baseline === 'mean') advs = Rs.map(r => r - mu);
        else { const sd = std(Rs, mu) + 1e-4; advs = Rs.map(r => (r - mu) / sd); }
        for (let g = 0; g < eps.length; g++) {
          const ep = eps[g], adv = advs[g];
          for (let s = 0; s < ep.states.length; s++) { featRows.push(ep.states[s]); actionList.push(ep.actions[s]); weightList.push(adv); }
        }
        display.push({ eps, mu });
      }

      // batched policy-gradient
      const X = new T(featRows.length, st.fd);
      for (let i = 0; i < featRows.length; i++) for (let j = 0; j < st.fd; j++) X.data[i * st.fd + j] = featRows[i][j];
      const logits = policy.logits(X);
      const loss = pgLoss(logits, actionList, weightList);
      let total = loss;
      if (st.entBeta) total = add(total, scale(entropyTerm(logits), -st.entBeta));
      // KL-to-reference penalty (forward + analytic grad via extra pgLoss-like term)
      let klVal = 0;
      if (st.ref && st.klBeta) { const klT = klTerm(logits, st.ref, featRows, st.fd, st.na); klVal = klT._val; total = add(total, scale(klT, st.klBeta)); }
      backward(total);
      st.opt.step(1.0);

      // diagnostics
      let meanEnt = 0; for (let i = 0; i < loss._entropy.length; i++) meanEnt += loss._entropy[i]; meanEnt /= loss._entropy.length;
      st.step++;
      const rec = { step: st.step, reward: totR / nEp, acc: totCorrect / nEp, entropy: meanEnt, loss: loss.data[0], kl: klVal, avgLen: totSteps / nEp };
      st.history.push(rec); st.lastBatch = display;
      return rec;
    }

    // helper: build an env for a given problem seed (replays identical problem)
    st._envForSeed = function (seed) {
      const saved = snapRng(); setRng(seed); let env;
      if (probe.kind === 'reach') env = makeReachEnv(st.rewardMode);
      else if (probe.kind === 'countdown') env = makeCountdownEnv(st.rewardMode);
      else env = makeAccumEnv(probe.maxT, probe.stepCost);
      setRng(saved); return env;
    };

    st.trainStep = trainStep;
    st.rollout = rollout;
    // greedy evaluation: pass@1 over fresh problems
    st.evalAcc = function (n) {
      let c = 0; const savedRng = snapRng();   // side-effect-free: never perturbs the training stream
      noGrad(() => {
        for (let i = 0; i < n; i++) {
          const env = (probe.kind === 'reach') ? makeReachEnv(st.rewardMode)
            : (probe.kind === 'countdown') ? makeCountdownEnv(st.rewardMode) : makeAccumEnv(probe.maxT, probe.stepCost);
          env.reset(); let steps = 0;
          while (true) {
            const lg = policy.fwd1(env.feat()); let bj = 0, bv = -Infinity;
            for (let a = 0; a < env.nActions; a++) if (lg[a] > bv) { bv = lg[a]; bj = a; }
            const r = env.act(bj); steps++;
            if (r.done || steps > (env.maxSteps || 8) + 2) break;
          }
          if (env.correct) c++;
        }
      });
      setRng(savedRng);
      return c / n;
    };
    return st;
  }

  // KL(current || reference) over states, as a scalar tensor with analytic grad.
  function klTerm(logits, ref, featRows, fd, na) {
    const m = logits.rows, refP = new Float64Array(m * na);
    noGrad(() => {
      for (let i = 0; i < m; i++) { const rl = ref.fwd1(featRows[i]); const p = softmaxArr(rl, 1); for (let a = 0; a < na; a++) refP[i * na + a] = p[a]; }
    });
    // forward KL value + grad. cur p computed from logits.
    const P = new Float64Array(m * na); let klSum = 0;
    for (let i = 0; i < m; i++) {
      let mx = -Infinity; for (let a = 0; a < na; a++) mx = Math.max(mx, logits.data[i * na + a]);
      let s = 0; for (let a = 0; a < na; a++) { const e = Math.exp(logits.data[i * na + a] - mx); P[i * na + a] = e; s += e; }
      for (let a = 0; a < na; a++) { const p = P[i * na + a] / s; P[i * na + a] = p; klSum += p * Math.log((p + 1e-12) / (refP[i * na + a] + 1e-12)); }
    }
    klSum /= m;
    const out = new T(1, 1, new Float64Array([klSum])); out._val = klSum;
    return record(out, [logits], (g) => {
      const Lg = logits.ensureGrad(); const scl = g[0] / m;
      // d KL/d logit_j : with c_a = log(p_a/r_a), grad = p_j*(c_j - sum_a p_a c_a)
      for (let i = 0; i < m; i++) {
        let dot = 0; const c = new Float64Array(na);
        for (let a = 0; a < na; a++) { c[a] = Math.log((P[i * na + a] + 1e-12) / (refP[i * na + a] + 1e-12)); dot += P[i * na + a] * c[a]; }
        for (let a = 0; a < na; a++) Lg[i * na + a] += scl * P[i * na + a] * (c[a] - dot);
      }
    });
  }
  // re-seed RNG so the *problem* is fixed for a group but rollout sampling differs
  function setSeedKeepProblem(seed, g) { /* fix the problem per group-seed, vary rollout noise by mixing g */ setRng((seed ^ (g * 0x9E3779B1)) >>> 0); }

  // ---- stats ----
  function mean(a) { let s = 0; for (const x of a) s += x; return s / a.length; }
  function std(a, mu) { let s = 0; for (const x of a) s += (x - mu) * (x - mu); return Math.sqrt(s / a.length); }
  function variance(a) { const mu = mean(a); let s = 0; for (const x of a) s += (x - mu) * (x - mu); return s / a.length; }

  const API = {
    setSeed, snapRng, setRng, rand, randn, sampleCategorical, mulberry32, softmaxArr,
    T, matmul, addBias, add, scale, tanh, pgLoss, entropyTerm, backward, resetTape, noGrad,
    param, Adam, MLPPolicy, cloneMLP,
    makeBandit, BanditPolicy, trainBanditStep,
    OPS, applyOp, makeCountdownProblem, makeCountdownEnv, makeAccumEnv, makeRLTrainer, klTerm,
    REACH_TOOLS, makeReachProblem, makeReachEnv,
    mean, std, variance
  };
  if (typeof module !== 'undefined' && module.exports) module.exports = API;
  root.GRPOLab = API;
})(typeof self !== 'undefined' ? self : this);
