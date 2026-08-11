/* ============================================================================
   GRPOLab — core engine  (zero-dependency, Float64, gradient-checked)

   Reinforcement Learning with Verifiable Rewards (RLVR), trained by GRPO
   (Group Relative Policy Optimization) — the DeepSeek-R1 recipe — running live
   in your browser. Everything here is REAL computation. No frameworks.

   HEADLINE TASK  "Countdown-lite":
     The policy sees three small numbers and a target, and must choose a
     two-step arithmetic program  ((n0 op1 n1) op2 n2)  that reaches the target.
     Reward is VERIFIABLE: 1 if the program equals the target, else 0 (with an
     optional dense shaping term). No supervised demonstrations — the model
     learns to *search over reasoning steps* purely from the verifiable reward,
     exactly the R1-Zero / TinyZero setup, shrunk to a scale you can watch.

   POLICY  (autoregressive — the second step is conditioned on the first):
       h    = tanh(W1 · x + b1)                         [trunk]
       op1  ~ softmax(Wa · h + ba)                       [step 1]
       s1   = (n0 op1 n1)                                [realized intermediate]
       ctx  = [ h , onehot(op1) , s1/16 ]
       op2  ~ softmax(Wb · ctx + bb)                     [step 2 | step 1]
     Autoregression matters: a purely factorized policy pi(op1|x)pi(op2|x)
     provably CANNOT represent this task (its supervised ceiling is ~0.38).
     Conditioning op2 on op1 lifts the ceiling to ~1.0.

   TRAINER  GRPO:
     For each prompt, sample a GROUP of G programs, score each with the verifier,
     and compute the group-relative advantage  A_i = (r_i - mean)/(std + eps).
     No value network (that is the model GRPO removes vs PPO). Take a clipped
     policy-gradient step, with an entropy bonus for exploration and a KL leash
     to a frozen reference policy.
============================================================================ */

'use strict';

/* ----------------------------- seeded RNG -------------------------------- */
// mulberry32 — deterministic, reproducible (no Math.random / Date.now).
function makeRNG(seed) {
  let a = seed >>> 0;
  return function () {
    a |= 0; a = (a + 0x6D2B79F5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}
function randn(rng) {
  let u = 0, v = 0;
  while (u === 0) u = rng();
  while (v === 0) v = rng();
  return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * v);
}

/* ------------------------------- task ------------------------------------ */
const OPS = ['+', '-', '*'];
function applyOp(a, b, op) {
  if (op === '+') return a + b;
  if (op === '-') return a - b;
  return a * b;
}
function step1val(nums, o1) { return applyOp(nums[0], nums[1], OPS[o1]); }
function runProgram(nums, o1, o2) { return applyOp(step1val(nums, o1), nums[2], OPS[o2]); }

// Generate a solvable prompt: pick nums, a random valid program -> target.
let NRANGE = 4; // numbers drawn from 1..NRANGE (<= NUM_MAX)
function setRange(n) { NRANGE = n; }
function makePrompt(rng) {
  const nums = [
    1 + Math.floor(rng() * NRANGE),
    1 + Math.floor(rng() * NRANGE),
    1 + Math.floor(rng() * NRANGE),
  ];
  const o1 = Math.floor(rng() * 3);
  const o2 = Math.floor(rng() * 3);
  const target = runProgram(nums, o1, o2);
  return { nums, target, sol: [o1, o2] };
}

// Fixed feature vector: numbers one-hot + lossless binary target encoding.
const NUM_MAX = 6;
const TARGET_BITS = 9; // (target+64) in [34,280] < 512, lossless
function encode(prompt) {
  const x = [];
  for (let k = 0; k < 3; k++)
    for (let v = 1; v <= NUM_MAX; v++) x.push(prompt.nums[k] === v ? 1 : 0);
  x.push(prompt.target / 64);
  x.push(prompt.target < 0 ? 1 : 0);
  const t = prompt.target + 64;
  for (let b = 0; b < TARGET_BITS; b++) x.push((t >> b) & 1);
  return x;
}
const INPUT_DIM = 3 * NUM_MAX + 2 + TARGET_BITS; // 29

/* ---------------------------- policy network ----------------------------- */
// Autoregressive: trunk -> head A (op1); head B (op2) reads [h, onehot(op1), s1].
function makePolicy(hidden, rng, scale) {
  scale = scale || 0.5;
  const H = hidden;
  const CTX = H + 3 + 1; // hidden + onehot(op1) + s1
  const mk = (n, m) => {
    const w = new Float64Array(n * m);
    for (let i = 0; i < w.length; i++) w[i] = randn(rng) * scale / Math.sqrt(m);
    return w;
  };
  return {
    H, CTX,
    W1: mk(H, INPUT_DIM), b1: new Float64Array(H),
    Wa: mk(3, H),   ba: new Float64Array(3),
    Wb: mk(3, CTX), bb: new Float64Array(3),
  };
}
function clonePolicy(p) {
  return { H: p.H, CTX: p.CTX,
    W1: p.W1.slice(), b1: p.b1.slice(),
    Wa: p.Wa.slice(), ba: p.ba.slice(),
    Wb: p.Wb.slice(), bb: p.bb.slice() };
}
function softmax3(z0, z1, z2) {
  const m = Math.max(z0, z1, z2);
  const e0 = Math.exp(z0 - m), e1 = Math.exp(z1 - m), e2 = Math.exp(z2 - m);
  const s = e0 + e1 + e2;
  return [e0 / s, e1 / s, e2 / s];
}
// Trunk + step-1 head. Returns hidden h and op1 distribution pa.
function forwardTrunk(p, x) {
  const H = p.H;
  const h = new Float64Array(H);
  for (let j = 0; j < H; j++) {
    let s = p.b1[j];
    const off = j * INPUT_DIM;
    for (let i = 0; i < INPUT_DIM; i++) s += p.W1[off + i] * x[i];
    h[j] = Math.tanh(s);
  }
  let za0 = p.ba[0], za1 = p.ba[1], za2 = p.ba[2];
  for (let j = 0; j < H; j++) { za0 += p.Wa[j] * h[j]; za1 += p.Wa[H + j] * h[j]; za2 += p.Wa[2 * H + j] * h[j]; }
  return { h, pa: softmax3(za0, za1, za2) };
}
// Build step-2 context [h, onehot(op1), s1/16] and its op2 distribution pb.
function buildCtx(p, h, o1, s1) {
  const ctx = new Float64Array(p.CTX);
  for (let j = 0; j < p.H; j++) ctx[j] = h[j];
  ctx[p.H + o1] = 1;
  ctx[p.H + 3] = s1 / 16;
  return ctx;
}
function forwardHeadB(p, ctx) {
  const C = p.CTX;
  let z0 = p.bb[0], z1 = p.bb[1], z2 = p.bb[2];
  for (let c = 0; c < C; c++) { z0 += p.Wb[c] * ctx[c]; z1 += p.Wb[C + c] * ctx[c]; z2 += p.Wb[2 * C + c] * ctx[c]; }
  return softmax3(z0, z1, z2);
}
// Full forward for a chosen op1: returns everything needed for backprop.
function forwardFull(p, x, o1, nums) {
  const t = forwardTrunk(p, x);
  const s1 = step1val(nums, o1);
  const ctx = buildCtx(p, t.h, o1, s1);
  const pb = forwardHeadB(p, ctx);
  return { h: t.h, pa: t.pa, ctx, pb };
}
function sampleCat(dist, r) {
  let c = 0;
  for (let i = 0; i < dist.length; i++) { c += dist[i]; if (r < c) return i; }
  return dist.length - 1;
}
function argmax3(d) { return d[0] >= d[1] ? (d[0] >= d[2] ? 0 : 2) : (d[1] >= d[2] ? 1 : 2); }

/* --------------------------- gradient buffers ---------------------------- */
function zeroGrad(p) {
  return { W1: new Float64Array(p.W1.length), b1: new Float64Array(p.b1.length),
    Wa: new Float64Array(p.Wa.length), ba: new Float64Array(p.ba.length),
    Wb: new Float64Array(p.Wb.length), bb: new Float64Array(p.bb.length) };
}
// Backprop grads-wrt-head-A-logits (dza) and grads-wrt-head-B-logits (dzb)
// into all params. dh accumulates into the shared trunk. ctx carries the
// realized step-2 context (its first H entries share h with the trunk).
function backprop(p, x, fwd, dza, dzb, g) {
  const H = p.H, C = p.CTX;
  const dh = new Float64Array(H);
  // head B: Wb (3 x C), bb, and gradient into ctx (first H dims -> dh)
  for (let k = 0; k < 3; k++) {
    g.bb[k] += dzb[k];
    const woff = k * C;
    for (let c = 0; c < C; c++) g.Wb[woff + c] += dzb[k] * fwd.ctx[c];
    for (let j = 0; j < H; j++) dh[j] += dzb[k] * p.Wb[woff + j];
  }
  // head A: Wa (3 x H), ba, gradient into h -> dh
  for (let k = 0; k < 3; k++) {
    g.ba[k] += dza[k];
    const woff = k * H;
    for (let j = 0; j < H; j++) { g.Wa[woff + j] += dza[k] * fwd.h[j]; dh[j] += dza[k] * p.Wa[woff + j]; }
  }
  // trunk: through tanh
  for (let j = 0; j < H; j++) {
    const t = (1 - fwd.h[j] * fwd.h[j]) * dh[j];
    g.b1[j] += t;
    const off = j * INPUT_DIM;
    for (let i = 0; i < INPUT_DIM; i++) g.W1[off + i] += t * x[i];
  }
}
// Accumulate grad of  coef * log pi(o1,o2 | x)  (REINFORCE).
function accumPG(p, x, fwd, o1, o2, coef, g) {
  const dza = [-fwd.pa[0], -fwd.pa[1], -fwd.pa[2]]; dza[o1] += 1;
  const dzb = [-fwd.pb[0], -fwd.pb[1], -fwd.pb[2]]; dzb[o2] += 1;
  for (let k = 0; k < 3; k++) { dza[k] *= coef; dzb[k] *= coef; }
  backprop(p, x, fwd, dza, dzb, g);
}
function entropy3(d) {
  return -(d[0] * Math.log(d[0] + 1e-12) + d[1] * Math.log(d[1] + 1e-12) + d[2] * Math.log(d[2] + 1e-12));
}
// Accumulate grad of  +w*(H(pa)+H(pb)).  dH/dz_k = -p_k*(log p_k + H).
function accumEntropy(p, x, fwd, w, g) {
  const Ha = entropy3(fwd.pa), Hb = entropy3(fwd.pb);
  const dza = [], dzb = [];
  for (let k = 0; k < 3; k++) {
    dza.push(-w * fwd.pa[k] * (Math.log(fwd.pa[k] + 1e-12) + Ha));
    dzb.push(-w * fwd.pb[k] * (Math.log(fwd.pb[k] + 1e-12) + Hb));
  }
  backprop(p, x, fwd, dza, dzb, g);
}
function klHead(pc, pr) {
  let kl = 0;
  for (let k = 0; k < 3; k++) kl += pc[k] * Math.log((pc[k] + 1e-12) / (pr[k] + 1e-12));
  return kl;
}
// Accumulate grad of  -beta*(KL(pa||paRef)+KL(pb||pbRef)).
// dKL/dz_k = p_k*( log(p_k/ref_k) - sum_j p_j log(p_j/ref_j) )
function accumKL(p, x, fwd, paRef, pbRef, beta, g) {
  const mk = (pc, pr) => {
    const term = []; let s = 0;
    for (let k = 0; k < 3; k++) { const l = Math.log((pc[k] + 1e-12) / (pr[k] + 1e-12)); term.push(l); s += pc[k] * l; }
    return [0, 1, 2].map(k => -beta * pc[k] * (term[k] - s));
  };
  backprop(p, x, fwd, mk(fwd.pa, paRef), mk(fwd.pb, pbRef), g);
}

/* ------------------------------- reward ---------------------------------- */
function rewardFor(prompt, o1, o2, cfg) {
  const val = runProgram(prompt.nums, o1, o2);
  const correct = (val === prompt.target) ? 1 : 0;
  let r = cfg.correctW * correct;
  if (cfg.shaping) r += cfg.shapeW * Math.exp(-Math.abs(val - prompt.target) / 6);
  return { r, correct, val };
}

/* ------------------------------- GRPO ------------------------------------ */
function applyUpdate(p, g, lr) {
  const add = (w, gw) => { for (let i = 0; i < w.length; i++) w[i] += lr * gw[i]; };
  add(p.W1, g.W1); add(p.b1, g.b1);
  add(p.Wa, g.Wa); add(p.ba, g.ba);
  add(p.Wb, g.Wb); add(p.bb, g.bb);
}
// Build a fixed dataset of distinct solvable prompts (the "training problems").
function makeDataset(rng, N) {
  const seen = new Set(), ds = [];
  let guard = 0;
  while (ds.length < N && guard++ < N * 200) {
    const pr = makePrompt(rng);
    const key = pr.nums.join(',') + '|' + pr.target;
    if (seen.has(key)) continue;
    seen.add(key); ds.push(pr);
  }
  return ds;
}
// One GRPO step over a batch of prompts sampled from the dataset. Diagnostics.
function grpoStep(policy, ref, cfg, state) {
  const rng = state.rng;
  const ds = state.dataset;
  const g = zeroGrad(policy);
  const clip = cfg.clip, G = cfg.group;
  let sumReward = 0, sumCorrect = 0, sumKL = 0, nRoll = 0, sumAdvAbs = 0, nZeroGroup = 0, sumEnt = 0;
  const invN = 1 / (cfg.batch * G);

  for (let b = 0; b < cfg.batch; b++) {
    const prompt = ds ? ds[Math.floor(rng() * ds.length)] : makePrompt(rng);
    const x = encode(prompt);
    const trunk = forwardTrunk(policy, x); // shared step-1 dist
    const rolls = [];
    for (let gi = 0; gi < G; gi++) {
      const o1 = sampleCat(trunk.pa, rng());
      const s1 = step1val(prompt.nums, o1);
      const ctx = buildCtx(policy, trunk.h, o1, s1);
      const pb = forwardHeadB(policy, ctx);
      const o2 = sampleCat(pb, rng());
      const rr = rewardFor(prompt, o1, o2, cfg);
      rolls.push({ o1, o2, ctx, pb, r: rr.r });
      sumReward += rr.r; sumCorrect += rr.correct; nRoll++;
      sumEnt += 0.5 * (entropy3(trunk.pa) + entropy3(pb));
    }
    // group-relative advantage
    let mean = 0; for (const q of rolls) mean += q.r; mean /= G;
    let varr = 0; for (const q of rolls) varr += (q.r - mean) ** 2; varr /= G;
    const std = Math.sqrt(varr);
    if (std < 1e-8) nZeroGroup++;
    for (const q of rolls) {
      let adv = cfg.normalizeStd ? (q.r - mean) / (std + 1e-4) : (q.r - mean);
      sumAdvAbs += Math.abs(adv);
      let coef = adv;
      if (coef > clip) coef = clip; else if (coef < -clip) coef = -clip;
      const fwd = { h: trunk.h, pa: trunk.pa, ctx: q.ctx, pb: q.pb };
      accumPG(policy, x, fwd, q.o1, q.o2, coef * invN, g);
      if (cfg.entropyW > 0) accumEntropy(policy, x, fwd, cfg.entropyW * invN, g);
    }
    // KL leash on the step-1 head + the greedy step-2 head vs frozen reference.
    if (cfg.beta > 0) {
      const rt = forwardTrunk(ref, x);
      const o1g = argmax3(trunk.pa);
      const s1 = step1val(prompt.nums, o1g);
      const pbC = forwardHeadB(policy, buildCtx(policy, trunk.h, o1g, s1));
      const pbR = forwardHeadB(ref, buildCtx(ref, rt.h, o1g, s1));
      sumKL += klHead(trunk.pa, rt.pa) + klHead(pbC, pbR);
      const fwd = { h: trunk.h, pa: trunk.pa, ctx: buildCtx(policy, trunk.h, o1g, s1), pb: pbC };
      accumKL(policy, x, fwd, rt.pa, pbR, cfg.beta / cfg.batch, g);
    }
  }
  applyUpdate(policy, g, cfg.lr);
  return {
    avgReward: sumReward / nRoll,
    accuracy: sumCorrect / nRoll,
    avgKL: cfg.beta > 0 ? sumKL / cfg.batch : 0,
    avgAdvAbs: sumAdvAbs / nRoll,
    zeroGroupFrac: nZeroGroup / cfg.batch,
    avgEntropy: sumEnt / nRoll,
  };
}

// Greedy exact-hit accuracy. If `dataset` given, evaluate over it; else sample.
function evaluate(policy, dataset, seed, N) {
  let prompts;
  if (Array.isArray(dataset)) prompts = dataset;
  else { const rng = makeRNG(seed || 12345); prompts = []; N = N || 200; for (let i = 0; i < N; i++) prompts.push(makePrompt(rng)); }
  let correct = 0;
  for (const prompt of prompts) if (solve(policy, prompt).correct) correct++;
  return correct / prompts.length;
}
// Greedy solve of one prompt (for the UI to display the model's chosen program).
function solve(policy, prompt) {
  const t = forwardTrunk(policy, encode(prompt));
  const o1 = argmax3(t.pa);
  const s1 = step1val(prompt.nums, o1);
  const pb = forwardHeadB(policy, buildCtx(policy, t.h, o1, s1));
  const o2 = argmax3(pb);
  return { o1, o2, s1, pa: t.pa, pb, val: runProgram(prompt.nums, o1, o2), correct: runProgram(prompt.nums, o1, o2) === prompt.target };
}

/* -------------------- gradient check (self-test) ------------------------- */
function gradCheck() {
  const rng = makeRNG(7);
  const p = makePolicy(8, rng);
  const prompt = makePrompt(rng);
  const x = encode(prompt);
  const o1 = 1, o2 = 2, coef = 0.7, w = 0.3, beta = 0.5;
  const ref = makePolicy(8, makeRNG(9));
  const rt = forwardTrunk(ref, x);
  const pbR = forwardHeadB(ref, buildCtx(ref, rt.h, o1, step1val(prompt.nums, o1)));

  const objective = (pol) => {
    const f = forwardFull(pol, x, o1, prompt.nums);
    const logpi = Math.log(f.pa[o1] + 1e-12) + Math.log(f.pb[o2] + 1e-12);
    const ent = entropy3(f.pa) + entropy3(f.pb);
    const kl = klHead(f.pa, rt.pa) + klHead(f.pb, pbR);
    return coef * logpi + w * ent - beta * kl;
  };
  const g = zeroGrad(p);
  const f = forwardFull(p, x, o1, prompt.nums);
  accumPG(p, x, f, o1, o2, coef, g);
  accumEntropy(p, x, f, w, g);
  accumKL(p, x, f, rt.pa, pbR, beta, g);

  const eps = 1e-6;
  let maxRel = 0;
  const probe = [['W1', 3], ['W1', 40], ['Wa', 5], ['Wb', 11], ['Wb', 30], ['b1', 2], ['ba', 1], ['bb', 2]];
  for (const [name, idx] of probe) {
    const orig = p[name][idx];
    p[name][idx] = orig + eps; const fp = objective(p);
    p[name][idx] = orig - eps; const fm = objective(p);
    p[name][idx] = orig;
    const num = (fp - fm) / (2 * eps);
    const ana = g[name][idx];
    maxRel = Math.max(maxRel, Math.abs(num - ana) / (Math.abs(num) + Math.abs(ana) + 1e-9));
  }
  return maxRel;
}

/* --------------------------- PPO-style critic ---------------------------- */
// Tiny value net V(x) for the "PPO vs GRPO" comparison module.
function makeValue(rng) {
  const H = 16;
  const mk = (n, m) => { const w = new Float64Array(n * m);
    for (let i = 0; i < w.length; i++) w[i] = randn(rng) * 0.3 / Math.sqrt(m); return w; };
  return { H, W1: mk(H, INPUT_DIM), b1: new Float64Array(H), W2: mk(1, H), b2: new Float64Array(1) };
}
function valueForward(v, x) {
  const h = new Float64Array(v.H);
  for (let j = 0; j < v.H; j++) { let s = v.b1[j]; const off = j * INPUT_DIM;
    for (let i = 0; i < INPUT_DIM; i++) s += v.W1[off + i] * x[i]; h[j] = Math.tanh(s); }
  let o = v.b2[0]; for (let j = 0; j < v.H; j++) o += v.W2[j] * h[j];
  return { h, o };
}
function valueUpdate(v, x, target, lr) {
  const f = valueForward(v, x);
  const err = f.o - target;
  const dh = new Float64Array(v.H);
  v.b2[0] -= lr * err;
  for (let j = 0; j < v.H; j++) { v.W2[j] -= lr * err * f.h[j]; dh[j] = err * v.W2[j]; }
  for (let j = 0; j < v.H; j++) { const t = (1 - f.h[j] * f.h[j]) * dh[j];
    v.b1[j] -= lr * t; const off = j * INPUT_DIM;
    for (let i = 0; i < INPUT_DIM; i++) v.W1[off + i] -= lr * t * x[i]; }
  return 0.5 * err * err;
}

/* ------------------------------ exports ---------------------------------- */
const GRPOLab = {
  makeRNG, randn, OPS, applyOp, step1val, runProgram, makePrompt, setRange, makeDataset, encode, INPUT_DIM,
  makePolicy, clonePolicy, forwardTrunk, buildCtx, forwardHeadB, forwardFull,
  sampleCat, argmax3, entropy3, rewardFor, grpoStep, evaluate, solve, gradCheck,
  accumPG, accumEntropy, accumKL, zeroGrad, applyUpdate,
  makeValue, valueForward, valueUpdate,
  defaultCfg: () => ({
    batch: 32, group: 12, lr: 0.4, beta: 0.002, clip: 10, entropyW: 0.05,
    correctW: 1, shaping: false, shapeW: 0.3, normalizeStd: true,
  }),
};
if (typeof module !== 'undefined' && module.exports) module.exports = GRPOLab;
if (typeof window !== 'undefined') window.GRPOLab = GRPOLab;
