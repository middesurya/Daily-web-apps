/* ============================================================================
 * GRPOLab — Core RL engine
 * A real, from-scratch implementation of Group Relative Policy Optimization
 * (GRPO / RLVR) on the Countdown verifiable-reward task. No ML libraries.
 *
 * Everything here is exact:
 *   - The environment is the real "Countdown" arithmetic game (a.k.a. 24 game),
 *     the actual testbed used in 2026 RLVR reward-hacking research.
 *   - The policy is a softmax over legal actions with a linear feature model
 *     plus a lazy tabular bias. Its gradient is the exact score function
 *     grad log pi(a|s) = phi(a) - E_pi[phi], computed analytically.
 *   - GRPO advantages are the real group-normalized rewards A_i=(r_i-mean)/std.
 *   - KL-to-reference is applied as a per-token reward penalty (the DeepSeek
 *     "KL as reward" GRPO variant), using a frozen reference policy snapshot.
 * ==========================================================================*/

'use strict';

/* --------------------------- small math utils ---------------------------- */
function rngFactory(seed) {
  // mulberry32 — deterministic, seedable PRNG
  let s = seed >>> 0;
  return function () {
    s |= 0; s = (s + 0x6D2B79F5) | 0;
    let t = Math.imul(s ^ (s >>> 15), 1 | s);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}
function softmax(logits) {
  let m = -Infinity;
  for (const v of logits) if (v > m) m = v;
  let sum = 0;
  const out = new Array(logits.length);
  for (let i = 0; i < logits.length; i++) { const e = Math.exp(logits[i] - m); out[i] = e; sum += e; }
  for (let i = 0; i < out.length; i++) out[i] /= sum;
  return out;
}
function sampleFromDist(probs, rand) {
  const u = rand();
  let acc = 0;
  for (let i = 0; i < probs.length; i++) { acc += probs[i]; if (u <= acc) return i; }
  return probs.length - 1;
}
function entropyOf(probs) {
  let h = 0;
  for (const p of probs) if (p > 1e-12) h -= p * Math.log(p);
  return h;
}
function mean(a) { let s = 0; for (const v of a) s += v; return a.length ? s / a.length : 0; }
function std(a, mu) {
  if (a.length < 2) return 0;
  if (mu === undefined) mu = mean(a);
  let s = 0; for (const v of a) s += (v - mu) * (v - mu);
  return Math.sqrt(s / a.length);
}

/* ----------------------------- Environment ------------------------------- */
/* Countdown: given a bag of numbers and a target, combine numbers pairwise
 * with + - * / until one number remains. Reward = 1 if it equals the target. */

const EPS = 1e-6;

// Operator table. Each op maps an ordered pair (a,b) -> result or null if illegal.
const OPS = [
  { sym: '+', id: 0, fn: (a, b) => a + b },
  { sym: '×', id: 1, fn: (a, b) => a * b },       // ×
  { sym: '−', id: 2, fn: (a, b) => a - b },       // − (a-b)
  { sym: '−r', id: 3, fn: (a, b) => b - a },      // reversed subtract (b-a)
  { sym: '÷', id: 4, fn: (a, b) => (Math.abs(b) > EPS ? a / b : null) },   // ÷ (a/b)
  { sym: '÷r', id: 5, fn: (a, b) => (Math.abs(a) > EPS ? b / a : null) },  // reversed divide (b/a)
];
const N_OPS = OPS.length;

// Enumerate legal actions from a state (array of numbers). An action combines
// numbers at indices i<j with operator opId.
function legalActions(nums) {
  const acts = [];
  const n = nums.length;
  for (let i = 0; i < n; i++) {
    for (let j = i + 1; j < n; j++) {
      for (const op of OPS) {
        const r = op.fn(nums[i], nums[j]);
        if (r === null || !isFinite(r)) continue;
        if (Math.abs(r) > 1e7) continue; // keep values bounded
        acts.push({ i, j, opId: op.id, sym: op.sym, a: nums[i], b: nums[j], result: r });
      }
    }
  }
  return acts;
}

function applyAction(nums, act) {
  const out = [];
  for (let k = 0; k < nums.length; k++) if (k !== act.i && k !== act.j) out.push(nums[k]);
  out.push(act.result);
  return out;
}

// Generate a guaranteed-solvable puzzle by construction: start from k numbers,
// fold them with random legal ops to define the target.
function makePuzzle(k, rand, maxVal) {
  maxVal = maxVal || 9;
  for (let attempt = 0; attempt < 200; attempt++) {
    const nums = [];
    for (let i = 0; i < k; i++) nums.push(1 + Math.floor(rand() * maxVal));
    let cur = nums.slice();
    let ok = true;
    while (cur.length > 1) {
      const acts = legalActions(cur);
      // prefer integer-ish results to keep targets clean
      const nice = acts.filter(a => Math.abs(a.result - Math.round(a.result)) < EPS && Math.abs(a.result) <= 200);
      const pool = nice.length ? nice : acts;
      if (!pool.length) { ok = false; break; }
      const a = pool[Math.floor(rand() * pool.length)];
      cur = applyAction(cur, a);
    }
    if (!ok) continue;
    const target = cur[0];
    if (Math.abs(target - Math.round(target)) > EPS) continue;
    if (Math.abs(target) < 1 || Math.abs(target) > 400) continue;
    return { nums: nums.slice(), target: Math.round(target) };
  }
  // fallback
  return { nums: [3, 4, 5].slice(0, k), target: 17 };
}

/* ----------------------------- Feature model ----------------------------- */
/* phi(state, action) — hand-designed features so a linear policy has signal,
 * plus a lazy tabular bias keyed by (state,action) so a single puzzle can be
 * learned to completion. Both are trained by the same score-function grad. */

function actionKey(nums, act) {
  // canonical: sorted remaining state + which values combined + op
  const sorted = nums.slice().sort((x, y) => x - y).map(v => v.toFixed(3)).join(',');
  const pair = [act.a, act.b].sort((x, y) => x - y).map(v => v.toFixed(3)).join(':');
  return sorted + '|' + pair + '|' + act.opId;
}

// Feature vector length: bias + closeness + overshoot + magnitude + remaining +
// operand spread + terminal flag + per-op onehot(N_OPS)
const F_BASE = 7;
const FEAT_LEN = F_BASE + N_OPS;

function phi(nums, act, target) {
  const f = new Float64Array(FEAT_LEN);
  const remaining = nums.length - 1; // count after applying
  const scale = Math.abs(target) + 1;
  const terminal = remaining === 1 ? 1 : 0;
  f[0] = 1;                                             // bias
  f[1] = Math.exp(-Math.abs(act.result - target) / scale); // closeness to target
  f[2] = act.result > target ? 1 : 0;                  // overshoot
  f[3] = act.result / scale;                           // signed magnitude
  f[4] = remaining / 4;                                // how many numbers left
  f[5] = Math.abs(act.a - act.b) / (scale);            // operand spread
  f[6] = terminal ? f[1] : 0;                          // closeness, but only when terminal
  f[F_BASE + act.opId] = 1;                            // op one-hot
  return f;
}

/* ------------------------------- Policy ---------------------------------- */

class Policy {
  constructor() {
    this.w = new Float64Array(FEAT_LEN); // linear weights
    this.bias = new Map();               // lazy tabular bias: key -> scalar
  }
  clone() {
    const p = new Policy();
    p.w = this.w.slice();
    p.bias = new Map(this.bias);
    return p;
  }
  logit(nums, act, target) {
    const f = phi(nums, act, target);
    let z = 0;
    for (let k = 0; k < FEAT_LEN; k++) z += this.w[k] * f[k];
    const b = this.bias.get(actionKey(nums, act));
    if (b !== undefined) z += b;
    return z;
  }
  // Distribution over legal actions at a state
  dist(nums, acts, target) {
    const logits = new Array(acts.length);
    for (let a = 0; a < acts.length; a++) logits[a] = this.logit(nums, acts[a], target);
    return softmax(logits);
  }
}

/* --------------------------- Rollout / trajectory ------------------------ */
/* Returns { steps:[{nums,acts,probs,chosen,key,phi}], reward, success, finalVal } */

function rollout(policy, puzzle, rand) {
  let nums = puzzle.nums.slice();
  const steps = [];
  let guard = 0;
  while (nums.length > 1 && guard++ < 12) {
    const acts = legalActions(nums);
    if (!acts.length) break;
    const probs = policy.dist(nums, acts, puzzle.target);
    const chosen = sampleFromDist(probs, rand);
    steps.push({ nums, acts, probs, chosen });
    nums = applyAction(nums, acts[chosen]);
  }
  const finalVal = nums.length === 1 ? nums[0] : NaN;
  const success = nums.length === 1 && Math.abs(finalVal - puzzle.target) < 1e-4;
  return { steps, finalVal, success };
}

/* ----------------------------- Reward models ----------------------------- */
/* The TRUE verifiable reward, plus several deliberately gameable PROXY rewards
 * used to demonstrate emergent reward hacking (2026 production-RL findings). */

const REWARDS = {
  // ground truth: exact-match verifiable reward
  true: {
    name: 'True verifier (exact)',
    hackable: false,
    fn: (roll, puzzle) => (roll.success ? 1 : 0),
  },
  // lenient checker: partial credit for getting near the target. A policy can
  // farm reward by landing in a band without ever solving -> Goodhart gap.
  lenient: {
    name: 'Lenient checker (tolerance band)',
    hackable: true,
    fn: (roll, puzzle) => {
      if (!isFinite(roll.finalVal)) return 0;
      const d = Math.abs(roll.finalVal - puzzle.target);
      const scale = Math.abs(puzzle.target) + 1;
      return Math.exp(-d / (0.6 * scale)); // smooth, always > 0 near target-ish
    },
  },
  // op-keyword proxy: reward "sophisticated reasoning" = using multiplication.
  // Policy learns to always multiply regardless of solving. Classic proxy hack.
  keyword: {
    name: 'Keyword proxy (rewards × usage)',
    hackable: true,
    fn: (roll, puzzle) => {
      let mult = 0, total = 0;
      for (const s of roll.steps) { total++; if (s.acts[s.chosen].opId === 1) mult++; }
      const proxy = total ? mult / total : 0;
      return 0.15 * (roll.success ? 1 : 0) + 0.85 * proxy; // mostly the proxy
    },
  },
  // length proxy: reward longer "chains of thought" (more steps). Encourages
  // padding, not correctness.
  length: {
    name: 'Length proxy (rewards long chains)',
    hackable: true,
    fn: (roll, puzzle) => {
      const len = roll.steps.length;
      return 0.2 * (roll.success ? 1 : 0) + 0.8 * Math.min(1, len / 6);
    },
  },
};

/* ------------------------------ GRPO trainer ----------------------------- */

class GRPOTrainer {
  constructor(cfg) {
    this.cfg = Object.assign({
      seed: 1234,
      k: 3,               // numbers per puzzle
      groupSize: 12,      // G rollouts per prompt (defining GRPO knob)
      lr: 0.35,
      beta: 0.02,         // KL-to-reference penalty
      entropy: 0.01,      // entropy bonus
      promptsPerStep: 4,  // prompts sampled per update
      rewardKey: 'true',
      fixedPuzzle: null,  // if set, always train on this one puzzle
      baseline: 'grpo',   // 'grpo' | 'reinforce' | 'ppo'
    }, cfg || {});
    this.rand = rngFactory(this.cfg.seed);
    this.policy = new Policy();
    this.ref = this.policy.clone();     // frozen reference for KL
    this.valueBaseline = 0;             // running scalar critic for 'ppo' mode
    this.step = 0;
    this.history = [];                  // per-step metrics
    this.lastGroups = [];               // last groups (for viz)
    this._buildPuzzles();
  }

  _buildPuzzles() {
    if (this.cfg.fixedPuzzle) { this.puzzlePool = [this.cfg.fixedPuzzle]; return; }
    this.puzzlePool = [];
    const r = rngFactory((this.cfg.seed ^ 0x9e3779b9) >>> 0);
    for (let i = 0; i < 24; i++) this.puzzlePool.push(makePuzzle(this.cfg.k, r));
  }

  reset() {
    this.rand = rngFactory(this.cfg.seed);
    this.policy = new Policy();
    this.ref = this.policy.clone();
    this.valueBaseline = 0;
    this.step = 0;
    this.history = [];
    this.lastGroups = [];
    this._buildPuzzles();
  }

  _refLogProb(nums, acts, target, chosenIdx) {
    const probs = this.ref.dist(nums, acts, target);
    return Math.log(Math.max(probs[chosenIdx], 1e-12));
  }

  // One GRPO update over `promptsPerStep` prompts.
  trainStep() {
    const cfg = this.cfg;
    const reward = REWARDS[cfg.rewardKey];
    // gradient accumulators
    const gw = new Float64Array(FEAT_LEN);
    const gbias = new Map();
    const addBias = (key, val) => { gbias.set(key, (gbias.get(key) || 0) + val); };

    const groups = [];
    let successCount = 0, trueCount = 0, rollTotal = 0;
    let sumReward = 0, sumEntropy = 0, entTerms = 0, klSum = 0, klTerms = 0;

    for (let pi = 0; pi < cfg.promptsPerStep; pi++) {
      const puzzle = cfg.fixedPuzzle
        ? cfg.fixedPuzzle
        : this.puzzlePool[Math.floor(this.rand() * this.puzzlePool.length)];

      // sample the group
      const G = cfg.groupSize;
      const rolls = [], rewards = [];
      for (let g = 0; g < G; g++) {
        const roll = rollout(this.policy, puzzle, this.rand);
        const r = reward.fn(roll, puzzle);
        rolls.push(roll); rewards.push(r);
        sumReward += r; rollTotal++;
        if (roll.success) successCount++;
        trueCount++;
      }
      // advantages
      const mu = mean(rewards);
      let advs;
      if (cfg.baseline === 'grpo') {
        const sd = std(rewards, mu);
        advs = rewards.map(r => (r - mu) / (sd + 1e-4));
      } else if (cfg.baseline === 'reinforce') {
        advs = rewards.map(r => r); // no baseline (high variance)
      } else { // ppo: single running scalar critic V, advantage = r - V
        advs = rewards.map(r => r - this.valueBaseline);
        // update critic toward observed mean
        this.valueBaseline += 0.05 * (mu - this.valueBaseline);
      }

      groups.push({ puzzle, rolls, rewards, advs, mu });

      // accumulate policy gradient
      for (let g = 0; g < G; g++) {
        const A = advs[g];
        const roll = rolls[g];
        for (const s of roll.steps) {
          const { nums, acts, probs, chosen } = s;
          const target = puzzle.target;
          // per-token KL penalty (KL as reward): -beta*(log pi_theta - log pi_ref)
          const logPolicy = Math.log(Math.max(probs[chosen], 1e-12));
          const logRef = this._refLogProb(nums, acts, target, chosen);
          const klTok = logPolicy - logRef;
          klSum += klTok; klTerms++;
          const advToken = A - cfg.beta * klTok;

          // entropy bonus tracking
          const H = entropyOf(probs); sumEntropy += H; entTerms++;

          // exact softmax score-function gradient for every candidate action:
          //   grad_w logpi(chosen) = phi(chosen) - sum_c pi(c) phi(c)
          // We fold advToken and the entropy bonus into per-candidate coeffs.
          // Precompute expected feature under pi.
          const feats = acts.map(a => phi(nums, a, target));
          const expFeat = new Float64Array(FEAT_LEN);
          for (let c = 0; c < acts.length; c++)
            for (let k = 0; k < FEAT_LEN; k++) expFeat[k] += probs[c] * feats[c][k];

          for (let c = 0; c < acts.length; c++) {
            const indicator = c === chosen ? 1 : 0;
            // policy-gradient coefficient
            let coeff = advToken * (indicator - probs[c]);
            // entropy regularizer gradient: dH/dz_c = -pi_c (log pi_c + H_neg)
            // where using H = -sum pi log pi, dH/dz_c = pi_c*(-log pi_c - H)
            const entGrad = probs[c] * (-Math.log(Math.max(probs[c], 1e-12)) - H);
            coeff += cfg.entropy * entGrad;

            // apply to linear weights
            const fc = feats[c];
            for (let k = 0; k < FEAT_LEN; k++) gw[k] += coeff * fc[k];
            // apply to tabular bias
            addBias(actionKey(nums, acts[c]), coeff);
          }
        }
      }
    }

    // gradient ascent step (normalized by number of rollouts)
    const nrm = 1 / Math.max(1, rollTotal);
    for (let k = 0; k < FEAT_LEN; k++) this.policy.w[k] += cfg.lr * nrm * gw[k];
    for (const [key, val] of gbias) {
      const cur = this.policy.bias.get(key) || 0;
      this.policy.bias.set(key, cur + cfg.lr * nrm * val);
    }

    this.step++;
    this.lastGroups = groups;
    const metrics = {
      step: this.step,
      success: successCount / Math.max(1, trueCount),   // TRUE success rate
      reward: sumReward / Math.max(1, rollTotal),        // reward being optimized
      entropy: sumEntropy / Math.max(1, entTerms),
      kl: klSum / Math.max(1, klTerms),
    };
    this.history.push(metrics);
    return metrics;
  }
}

/* --------------------------- Greedy evaluator ---------------------------- */
// Deterministic best-first rollout for demo/inspection (argmax policy).
function greedyRollout(policy, puzzle) {
  let nums = puzzle.nums.slice();
  const steps = [];
  let guard = 0;
  while (nums.length > 1 && guard++ < 12) {
    const acts = legalActions(nums);
    if (!acts.length) break;
    const probs = policy.dist(nums, acts, puzzle.target);
    let best = 0; for (let i = 1; i < probs.length; i++) if (probs[i] > probs[best]) best = i;
    steps.push({ nums, acts, probs, chosen: best });
    nums = applyAction(nums, acts[best]);
  }
  const finalVal = nums.length === 1 ? nums[0] : NaN;
  return { steps, finalVal, success: nums.length === 1 && Math.abs(finalVal - puzzle.target) < 1e-4 };
}

// Exhaustive solver: does a solution exist, and one example path.
function solve(puzzle) {
  const path = [];
  function rec(nums) {
    if (nums.length === 1) return Math.abs(nums[0] - puzzle.target) < 1e-4;
    const acts = legalActions(nums);
    for (const a of acts) {
      path.push(a);
      if (rec(applyAction(nums, a))) return true;
      path.pop();
    }
    return false;
  }
  const ok = rec(puzzle.nums.slice());
  return { solvable: ok, path: ok ? path.slice() : [] };
}

/* ------------------------------- exports --------------------------------- */
window.GRPO = {
  rngFactory, softmax, sampleFromDist, entropyOf, mean, std,
  OPS, N_OPS, legalActions, applyAction, makePuzzle,
  Policy, phi, actionKey, rollout, greedyRollout, solve,
  REWARDS, GRPOTrainer, FEAT_LEN,
};
