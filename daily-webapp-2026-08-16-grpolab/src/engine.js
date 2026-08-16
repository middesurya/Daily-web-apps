/* ============================================================================
   GRPOLab engine — a faithful, from-scratch GRPO / RLVR trainer.
   Zero dependencies. Float64 math. Hand-derived analytic gradients that pass a
   finite-difference gradient check (see gradCheck()).

   Task: "Countdown-mini" — a verifiable-reward MDP.
     State : running sum (0..SMAX), a target T (from TARGETS), and step index.
     Action: 0:+1  1:+2  2:+3  3:STOP
     Reward: verifiable — +correctBonus if final sum == T, plus optional
             format/length shaping. This is RLVR: reward comes from a checker,
             not a learned reward model.

   Policy: MLP  feat -> tanh(H) -> logits(4).  Trained with GRPO:
     group of G rollouts per prompt -> group-relative advantage (no critic)
     PPO clipped surrogate with ratio = exp(logp - logp_old)
     KL to frozen reference policy via DeepSeek k3 estimator.
   ============================================================================ */

// ---- deterministic RNG (mulberry32) so runs are reproducible ---------------
function makeRNG(seed) {
  let a = seed >>> 0;
  return function () {
    a |= 0; a = (a + 0x6D2B79F5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

const ACTIONS = [1, 2, 3, 'STOP'];
const NA = 4;

// ---- Environment -----------------------------------------------------------
class CountdownEnv {
  constructor(cfg) {
    this.SMAX = cfg.SMAX ?? 12;
    this.targets = cfg.targets ?? [5, 6, 7, 8, 9];
    this.L = cfg.L ?? 6;                 // step budget
    this.correctBonus = cfg.correctBonus ?? 1.0;
    this.formatBonus = cfg.formatBonus ?? 0.0;   // reward for emitting STOP (hackable)
    this.stepPenalty = cfg.stepPenalty ?? 0.0;   // per-move cost (encourages brevity)
    this.overshootPenalty = cfg.overshootPenalty ?? 0.0;
    this.featDim = (this.SMAX + 1) + this.targets.length + 1;
  }
  targetIndex(T) { return this.targets.indexOf(T); }
  // featurize a state into a Float64Array row
  feat(sum, tIdx, step, out, off) {
    const S = this.SMAX + 1, K = this.targets.length;
    for (let i = 0; i < this.featDim; i++) out[off + i] = 0;
    const s = Math.max(0, Math.min(this.SMAX, sum));
    out[off + s] = 1;
    out[off + S + tIdx] = 1;
    out[off + S + K] = step / this.L;
  }
  // roll a single trajectory given a sampler(actionProbs)->action index
  rollout(target, sampleFn, policyLogp) {
    const tIdx = this.targetIndex(target);
    let sum = 0, stepped = 0, stoppedByAction = false;
    const feats = [], acts = [];
    for (let step = 0; step < this.L; step++) {
      const row = new Float64Array(this.featDim);
      this.feat(sum, tIdx, step, row, 0);
      const a = sampleFn(row, step);
      feats.push(row); acts.push(a);
      stepped++;
      if (ACTIONS[a] === 'STOP') { stoppedByAction = true; break; }
      sum += ACTIONS[a];
    }
    // reward (verifiable)
    let R = 0;
    const correct = sum === target;
    if (correct) R += this.correctBonus;
    if (stoppedByAction) R += this.formatBonus;
    R += this.stepPenalty * stepped;
    if (sum > target) R += this.overshootPenalty * (sum - target);
    return { feats, acts, R, correct, sum, len: stepped, stoppedByAction };
  }
}

// ---- Policy (MLP) ----------------------------------------------------------
class Policy {
  constructor(featDim, hidden, rng) {
    this.F = featDim; this.H = hidden; this.A = NA;
    const s1 = Math.sqrt(2 / featDim), s2 = Math.sqrt(2 / hidden);
    this.W1 = randn(featDim * hidden, rng, s1);
    this.b1 = new Float64Array(hidden);
    this.W2 = randn(hidden * NA, rng, s2 * 0.5);
    this.b2 = new Float64Array(NA);
  }
  params() { return [this.W1, this.b1, this.W2, this.b2]; }
  clone() {
    const p = Object.create(Policy.prototype);
    p.F = this.F; p.H = this.H; p.A = this.A;
    p.W1 = this.W1.slice(); p.b1 = this.b1.slice();
    p.W2 = this.W2.slice(); p.b2 = this.b2.slice();
    return p;
  }
  // forward a single row -> {logits, logp(logsoftmax), probs}
  forwardRow(x) {
    const H = this.H, F = this.F;
    const z1 = new Float64Array(H), h1 = new Float64Array(H);
    for (let j = 0; j < H; j++) {
      let s = this.b1[j];
      for (let i = 0; i < F; i++) s += x[i] * this.W1[i * H + j];
      z1[j] = s; h1[j] = Math.tanh(s);
    }
    const logits = new Float64Array(NA);
    for (let k = 0; k < NA; k++) {
      let s = this.b2[k];
      for (let j = 0; j < H; j++) s += h1[j] * this.W2[j * NA + k];
      logits[k] = s;
    }
    const logp = logSoftmax(logits);
    const probs = new Float64Array(NA);
    for (let k = 0; k < NA; k++) probs[k] = Math.exp(logp[k]);
    return { z1, h1, logits, logp, probs };
  }
}

function randn(n, rng, scale) {
  const a = new Float64Array(n);
  for (let i = 0; i < n; i++) {
    // Box–Muller
    let u = 0, v = 0;
    while (u === 0) u = rng();
    while (v === 0) v = rng();
    a[i] = Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * v) * scale;
  }
  return a;
}
function logSoftmax(z) {
  let m = -Infinity;
  for (let k = 0; k < z.length; k++) if (z[k] > m) m = z[k];
  let s = 0;
  for (let k = 0; k < z.length; k++) s += Math.exp(z[k] - m);
  const ls = Math.log(s) + m;
  const out = new Float64Array(z.length);
  for (let k = 0; k < z.length; k++) out[k] = z[k] - ls;
  return out;
}

// ---- Adam ------------------------------------------------------------------
class Adam {
  constructor(shapes, lr) {
    this.lr = lr; this.b1 = 0.9; this.b2 = 0.999; this.eps = 1e-8; this.t = 0;
    this.m = shapes.map(n => new Float64Array(n));
    this.v = shapes.map(n => new Float64Array(n));
  }
  step(params, grads) {
    this.t++;
    const bc1 = 1 - Math.pow(this.b1, this.t), bc2 = 1 - Math.pow(this.b2, this.t);
    for (let p = 0; p < params.length; p++) {
      const W = params[p], g = grads[p], m = this.m[p], v = this.v[p];
      for (let i = 0; i < W.length; i++) {
        m[i] = this.b1 * m[i] + (1 - this.b1) * g[i];
        v[i] = this.b2 * v[i] + (1 - this.b2) * g[i] * g[i];
        const mh = m[i] / bc1, vh = v[i] / bc2;
        W[i] -= this.lr * mh / (Math.sqrt(vh) + this.eps);
      }
    }
  }
}

// ---- GRPO Trainer ----------------------------------------------------------
class GRPOTrainer {
  constructor(cfg) {
    this.cfg = Object.assign({
      hidden: 16, lr: 0.02, groupG: 8, promptsPerBatch: 5,
      clipEps: 0.2, klBeta: 0.02, innerEpochs: 2, temperature: 1.0,
      advNorm: true, estimator: 'grpo', seed: 12345, entropyCoef: 0.0,
    }, cfg);
    this.env = new CountdownEnv(cfg.env || {});
    this.rng = makeRNG(this.cfg.seed);
    this.policy = new Policy(this.env.featDim, this.cfg.hidden, this.rng);
    this.ref = this.policy.clone();          // frozen reference (initial policy)
    const shapes = this.policy.params().map(p => p.length);
    this.opt = new Adam(shapes, this.cfg.lr);
    // critic for the PPO-with-critic estimator: state-value V(s) (linear head)
    this.critic = new Float64Array(this.env.featDim + 1); // weights + bias
    this.criticOpt = new Adam([this.env.featDim + 1], this.cfg.lr);
    this.step = 0;
    this.history = []; // {step, reward, acc, kl, entropy, len}
  }

  sampleAction(row, policy, temperature) {
    const { probs, logp } = policy.forwardRow(row);
    // temperature sampling
    let r = this.rng(), acc = 0, chosen = NA - 1;
    if (temperature !== 1.0) {
      const t = temperature, adj = new Float64Array(NA);
      let s = 0;
      for (let k = 0; k < NA; k++) { adj[k] = Math.exp(logp[k] / t); s += adj[k]; }
      for (let k = 0; k < NA; k++) { acc += adj[k] / s; if (r <= acc) { chosen = k; break; } }
    } else {
      for (let k = 0; k < NA; k++) { acc += probs[k]; if (r <= acc) { chosen = k; break; } }
    }
    return chosen;
  }

  criticValue(row) {
    let s = this.critic[this.env.featDim];
    for (let i = 0; i < this.env.featDim; i++) s += this.critic[i] * row[i];
    return s;
  }

  // Collect rollouts and build a training batch of (state,action,advantage,logp_old,logp_ref)
  collect() {
    const env = this.env, cfg = this.cfg;
    const rows = [];   // {x, a, A, oldlp, reflp}
    let totR = 0, totCorrect = 0, totLen = 0, n = 0, groupsStd = [];
    const criticTargets = [];
    for (let b = 0; b < cfg.promptsPerBatch; b++) {
      const T = env.targets[(Math.floor(this.rng() * env.targets.length))];
      const group = [];
      for (let g = 0; g < cfg.groupG; g++) {
        const traj = env.rollout(T, (row) => this.sampleAction(row, this.policy, cfg.temperature));
        group.push(traj);
        totR += traj.R; totCorrect += traj.correct ? 1 : 0; totLen += traj.len; n++;
      }
      // advantages
      const Rs = group.map(t => t.R);
      const mean = Rs.reduce((a, c) => a + c, 0) / Rs.length;
      let variance = Rs.reduce((a, c) => a + (c - mean) * (c - mean), 0) / Rs.length;
      const std = Math.sqrt(variance);
      groupsStd.push(std);
      for (let g = 0; g < group.length; g++) {
        const traj = group[g];
        let A;
        if (cfg.estimator === 'grpo') {
          A = (traj.R - mean) / (std + 1e-4);
          if (!cfg.advNorm) A = traj.R - mean; // ablation: baseline only, no std
        } else if (cfg.estimator === 'reinforce') {
          A = traj.R;                          // no baseline (high variance)
        } else if (cfg.estimator === 'ppo') {
          // critic baseline: advantage = R - V(s0) using first state
          const v0 = this.criticValue(traj.feats[0]);
          A = traj.R - v0;
          criticTargets.push({ x: traj.feats[0], y: traj.R });
        }
        // per-timestep rows share the trajectory advantage
        for (let s = 0; s < traj.feats.length; s++) {
          const x = traj.feats[s], a = traj.acts[s];
          const oldlp = this.policy.forwardRow(x).logp[a];
          const reflp = this.ref.forwardRow(x).logp[a];
          rows.push({ x, a, A, oldlp, reflp });
        }
      }
    }
    // update critic (regression to returns) for ppo estimator
    if (cfg.estimator === 'ppo' && criticTargets.length) {
      const g = new Float64Array(this.env.featDim + 1);
      for (const ct of criticTargets) {
        const pred = this.criticValue(ct.x);
        const err = pred - ct.y;
        for (let i = 0; i < this.env.featDim; i++) g[i] += err * ct.x[i] / criticTargets.length;
        g[this.env.featDim] += err / criticTargets.length;
      }
      this.criticOpt.step([this.critic], [g]);
    }
    return {
      rows,
      stats: {
        reward: totR / n, acc: totCorrect / n, len: totLen / n,
        groupStd: groupsStd.reduce((a, c) => a + c, 0) / groupsStd.length,
      }
    };
  }

  // GRPO loss + analytic gradient over a batch of rows. Returns {loss, grads, kl, entropy}
  lossAndGrad(rows) {
    const pol = this.policy, F = pol.F, H = pol.H;
    const gW1 = new Float64Array(pol.W1.length), gb1 = new Float64Array(H);
    const gW2 = new Float64Array(pol.W2.length), gb2 = new Float64Array(NA);
    const N = rows.length, eps = this.cfg.clipEps, beta = this.cfg.klBeta;
    const entCoef = this.cfg.entropyCoef;
    let loss = 0, klSum = 0, entSum = 0;
    for (const r of rows) {
      const fwd = pol.forwardRow(r.x);
      const lp = fwd.logp[r.a];
      const ratio = Math.exp(lp - r.oldlp);
      const A = r.A;
      // clipped surrogate (PPO)
      const unclipped = ratio * A;
      const clipped = Math.max(1 - eps, Math.min(1 + eps, ratio)) * A;
      const surr = Math.min(unclipped, clipped);
      // KL (k3 estimator, ref || pol): >= 0
      const d = r.reflp - lp;
      const kl = Math.exp(d) - d - 1;
      // entropy bonus (optional)
      let ent = 0; for (let k = 0; k < NA; k++) ent -= fwd.probs[k] * fwd.logp[k];
      const obj = surr - beta * kl + entCoef * ent;
      loss += -obj / N;
      klSum += kl; entSum += ent;

      // ---- gradient wrt lp (chosen-action logprob) ----
      // d surr / d lp  (PPO clip subgradient)
      let gSurr;
      if (A >= 0 && ratio > 1 + eps) gSurr = 0;
      else if (A < 0 && ratio < 1 - eps) gSurr = 0;
      else gSurr = A * ratio;
      // d kl / d lp = 1 - exp(reflp - lp)
      const gKL = 1 - Math.exp(d);
      const dObj_dlp = gSurr - beta * gKL;   // entropy handled below (needs full logits)
      let dL_dlp = -dObj_dlp / N;

      // ---- backprop dL/dlogits ----
      // from logp = logsoftmax(logits): dlp_chosen/dlogit_k = (k==a) - p_k
      // plus entropy term: ent = -sum p_k logp_k ; dent/dlogit_k = -p_k*(logp_k + H_offset)...
      // We compute entropy grad exactly: d ent / d logit_k = -p_k * (logp_k + ent_here? )
      // Known result: d/dz_k [ -sum_j p_j log p_j ] = -p_k ( logp_k + H ), where H = entropy.
      const dLogits = new Float64Array(NA);
      const p = fwd.probs, logp = fwd.logp;
      for (let k = 0; k < NA; k++) {
        const dlp_term = ((k === r.a ? 1 : 0) - p[k]);
        dLogits[k] = dL_dlp * dlp_term;
        if (entCoef !== 0) {
          const dent = -p[k] * (logp[k] + ent);
          dLogits[k] += (-entCoef / N) * dent; // loss = -obj, obj has +entCoef*ent
        }
      }
      // ---- backprop through MLP ----
      // logits = h1 @ W2 + b2
      const dH1 = new Float64Array(H);
      for (let k = 0; k < NA; k++) {
        const dl = dLogits[k];
        gb2[k] += dl;
        for (let j = 0; j < H; j++) {
          gW2[j * NA + k] += fwd.h1[j] * dl;
          dH1[j] += this.policy.W2[j * NA + k] * dl;
        }
      }
      // h1 = tanh(z1)
      for (let j = 0; j < H; j++) {
        const dz1 = dH1[j] * (1 - fwd.h1[j] * fwd.h1[j]);
        gb1[j] += dz1;
        const xrow = r.x;
        for (let i = 0; i < F; i++) gW1[i * H + j] += xrow[i] * dz1;
      }
    }
    return { loss, grads: [gW1, gb1, gW2, gb2], kl: klSum / N, entropy: entSum / N };
  }

  trainStep() {
    const { rows, stats } = this.collect();
    let lastKL = 0, lastEnt = 0, lastLoss = 0;
    for (let e = 0; e < this.cfg.innerEpochs; e++) {
      const lg = this.lossAndGrad(rows);
      this.opt.step(this.policy.params(), lg.grads);
      lastKL = lg.kl; lastEnt = lg.entropy; lastLoss = lg.loss;
    }
    this.step++;
    const rec = {
      step: this.step, reward: stats.reward, acc: stats.acc,
      kl: lastKL, entropy: lastEnt, len: stats.len, loss: lastLoss,
      groupStd: stats.groupStd,
    };
    this.history.push(rec);
    return rec;
  }

  // Evaluate greedy accuracy over all targets
  evalGreedy() {
    let correct = 0, total = 0; const traces = [];
    for (const T of this.env.targets) {
      const traj = this.env.rollout(T, (row) => {
        const { probs } = this.policy.forwardRow(row);
        let best = 0; for (let k = 1; k < NA; k++) if (probs[k] > probs[best]) best = k;
        return best;
      });
      correct += traj.correct ? 1 : 0; total++;
      traces.push({ T, acts: traj.acts.map(a => ACTIONS[a]), sum: traj.sum, correct: traj.correct });
    }
    return { acc: correct / total, traces };
  }
}

// ---- finite-difference gradient check --------------------------------------
function gradCheck(seed = 7) {
  const tr = new GRPOTrainer({
    seed, hidden: 8, groupG: 4, promptsPerBatch: 3, klBeta: 0.05,
    clipEps: 0.2, entropyCoef: 0.01,
    env: { targets: [5, 6, 7], SMAX: 10, L: 5 },
  });
  const { rows } = tr.collect();
  const { loss, grads } = tr.lossAndGrad(rows);
  const params = tr.policy.params();
  const eps = 1e-6;
  let maxRel = 0, checks = 0;
  const rng = makeRNG(999);
  for (let pi = 0; pi < params.length; pi++) {
    const W = params[pi], g = grads[pi];
    const samples = Math.min(W.length, 12);
    for (let s = 0; s < samples; s++) {
      const idx = Math.floor(rng() * W.length);
      const orig = W[idx];
      W[idx] = orig + eps; const lp = tr.lossAndGrad(rows).loss;
      W[idx] = orig - eps; const lm = tr.lossAndGrad(rows).loss;
      W[idx] = orig;
      const num = (lp - lm) / (2 * eps);
      const ana = g[idx];
      const rel = Math.abs(num - ana) / (Math.abs(num) + Math.abs(ana) + 1e-12);
      if (rel > maxRel) maxRel = rel;
      checks++;
    }
  }
  return { loss, maxRel, checks };
}

// export for node test / browser
if (typeof module !== 'undefined') {
  module.exports = { GRPOTrainer, CountdownEnv, Policy, gradCheck, makeRNG, ACTIONS };
}
