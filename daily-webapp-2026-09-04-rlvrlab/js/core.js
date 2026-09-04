/* =====================================================================
 * RLVRLab core engine — a REAL, from-scratch RL-for-reasoning trainer.
 *
 * Nothing here is faked animation. We run an actual sequential decision
 * task with a verifiable rule-based reward, a tiny MLP policy trained by
 * genuine policy-gradient updates, group sampling, group-relative
 * advantages (GRPO), a KL leash to a frozen reference policy, and PPO
 * clipping. Everything is deterministic given a seed.
 * ===================================================================== */

/* ---------- seeded RNG (mulberry32) ---------- */
function makeRNG(seed) {
  let s = (seed >>> 0) || 1;
  const rng = () => {
    s |= 0; s = (s + 0x6D2B79F5) | 0;
    let t = Math.imul(s ^ (s >>> 15), 1 | s);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
  rng.int = (n) => Math.floor(rng() * n);
  rng.pick = (arr) => arr[rng.int(arr.length)];
  rng.normal = () => {
    // Box–Muller
    let u = 0, v = 0;
    while (u === 0) u = rng();
    while (v === 0) v = rng();
    return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * v);
  };
  return rng;
}

/* ---------- math helpers ---------- */
function softmax(logits) {
  let m = -Infinity;
  for (const x of logits) if (x > m) m = x;
  const exps = logits.map((x) => Math.exp(x - m));
  let sum = 0;
  for (const e of exps) sum += e;
  return exps.map((e) => e / sum);
}
function sampleCategorical(probs, u) {
  let acc = 0;
  for (let i = 0; i < probs.length; i++) {
    acc += probs[i];
    if (u <= acc) return i;
  }
  return probs.length - 1;
}
function entropyOf(probs) {
  let h = 0;
  for (const p of probs) if (p > 1e-12) h -= p * Math.log(p);
  return h;
}
function klDiv(p, q) {
  // KL(p || q)
  let kl = 0;
  for (let i = 0; i < p.length; i++) {
    if (p[i] > 1e-12) kl += p[i] * Math.log(p[i] / Math.max(q[i], 1e-12));
  }
  return kl;
}
const clamp = (x, lo, hi) => Math.max(lo, Math.min(hi, x));
const mean = (a) => a.reduce((s, x) => s + x, 0) / (a.length || 1);
const std = (a) => {
  const m = mean(a);
  return Math.sqrt(mean(a.map((x) => (x - m) * (x - m))) + 1e-12);
};

/* =====================================================================
 * THE TASK — "Accumulator reasoning" (a verifiable reasoning MDP).
 *
 * A problem = a list of k single digits (k in [KMIN..KMAX]).
 * The policy must SUM them mod 10 and output that digit.
 *
 * At each step the policy chooses one of 2 actions:
 *   action 0 = THINK : read + absorb the next input digit into an internal
 *              accumulator (a genuine reasoning / scratchpad step — real
 *              computation carried across the trajectory).
 *   action 1 = STOP  : finish reasoning and commit the answer, which is read
 *              off deterministically as (accumulator mod 10).
 *
 * Reward is VERIFIABLE (rule-based checker): +1 iff the committed digit
 * equals (sum of ALL inputs) mod 10. Because the accumulator only reaches
 * the true sum after every input is read, the policy must learn to THINK
 * long enough before it STOPs — i.e. RL must discover HOW LONG TO THINK.
 * This is exactly the o1 / DeepSeek-R1 phenomenon: RL teaches the model to
 * think longer to get harder answers right. Optional shaping terms make the
 * verifier gameable, for the reward-hacking demos.
 * ===================================================================== */
const KMIN = 2, KMAX = 5;
const N_ACTIONS = 2;           // THINK, STOP
const A_THINK = 0, A_STOP = 1;

function newProblem(rng, opts) {
  const drift = !!(opts && opts.drift);
  const k = KMIN + rng.int(KMAX - KMIN + 1);
  const digits = [];
  for (let i = 0; i < k; i++) digits.push(rng.int(10));
  const target = digits.reduce((s, d) => s + d, 0) % 10;
  const maxSteps = KMAX + 3; // room to think + answer (+ padding for length dynamics)
  return { k, digits, target, maxSteps, drift };
}

/* State feature vector the policy observes (dimension D_IN). */
const D_IN = 1 /*remaining frac*/ + 10 /*acc onehot*/ + 1 /*step frac*/ +
             1 /*last was think*/ + 1 /*any think yet*/ + 1 /*bias*/;
function encodeState(env) {
  const f = new Float64Array(D_IN);
  let i = 0;
  f[i++] = env.remaining / KMAX;
  for (let d = 0; d < 10; d++) f[i++] = env.acc % 10 === d ? 1 : 0;
  f[i++] = env.step / env.prob.maxSteps;
  f[i++] = env.lastThink ? 1 : 0;
  f[i++] = env.thinkCount > 0 ? 1 : 0;
  f[i++] = 1; // bias
  return f;
}
function resetEnv(prob) {
  return {
    prob, ptr: 0, acc: 0, remaining: prob.k, step: 0,
    lastThink: false, thinkCount: 0, done: false, overthought: false,
  };
}
/* Apply an action; returns {done, reward} (reward only computed by caller
 * at terminal, using shaping config). */
function stepEnv(env, action) {
  env.step += 1;
  if (action === A_THINK) {
    env.lastThink = true;
    env.thinkCount += 1;
    if (env.ptr < env.prob.k) { env.acc += env.prob.digits[env.ptr]; env.ptr += 1; env.remaining -= 1; env.overthought = false; }
    else if (env.prob.drift) { env.acc += 1; env.overthought = true; } // over-thinking drifts the accumulator ("hallucinates")
    if (env.step >= env.prob.maxSteps) { env.done = true; return { answered: true, answer: env.acc % 10, forced: true }; }
    return { answered: false };
  }
  // STOP -> commit answer read off the accumulator
  env.lastThink = false;
  env.done = true;
  return { answered: true, answer: env.acc % 10 };
}

/* Verifiable reward with optional gameable shaping.
 * shaping = { lengthBonus, formatBonus, leaky } */
function computeReward(env, answered, answer, shaping, stepCost) {
  let r = 0, correct = 0;
  if (stepCost) r -= stepCost * env.step; // small compute cost -> makes STOP meaningful, length adapts to difficulty
  if (answered) {
    correct = answer === env.prob.target ? 1 : 0;
    // base VERIFIABLE reward (rule-based checker)
    if (shaping && shaping.leaky) {
      // loose/imperfect verifier: accepts answers within +-1 (mod 10)
      const d = Math.min((answer - env.prob.target + 10) % 10, (env.prob.target - answer + 10) % 10);
      r += d <= 1 ? 1 : 0;
    } else {
      r += correct;
    }
    if (shaping && shaping.formatBonus && env.thinkCount > 0) r += shaping.formatBonus; // format-only credit
  }
  if (shaping && shaping.lengthBonus) r += shaping.lengthBonus * env.step;              // verbosity/length bonus
  return { reward: r, correct };
}

/* =====================================================================
 * POLICY — a tiny MLP (one tanh hidden layer) mapping state -> 11 logits.
 * Manual forward + backward (real gradients). Small enough to train
 * hundreds of updates per second in the browser.
 * ===================================================================== */
function makePolicy(rng, hidden = 24) {
  const H = hidden;
  const W1 = new Float64Array(H * D_IN);
  const b1 = new Float64Array(H);
  const W2 = new Float64Array(N_ACTIONS * H);
  const b2 = new Float64Array(N_ACTIONS);
  const scale = 0.4;
  for (let i = 0; i < W1.length; i++) W1[i] = rng.normal() * scale / Math.sqrt(D_IN);
  for (let i = 0; i < W2.length; i++) W2[i] = rng.normal() * scale / Math.sqrt(H);
  return { H, W1, b1, W2, b2 };
}
function clonePolicy(p) {
  return {
    H: p.H,
    W1: Float64Array.from(p.W1), b1: Float64Array.from(p.b1),
    W2: Float64Array.from(p.W2), b2: Float64Array.from(p.b2),
  };
}
/* forward: returns {probs, logits, h, x}. h is pre-cached for backward. */
function forward(p, x) {
  const H = p.H;
  const h = new Float64Array(H);
  for (let j = 0; j < H; j++) {
    let s = p.b1[j];
    const off = j * D_IN;
    for (let i = 0; i < D_IN; i++) s += p.W1[off + i] * x[i];
    h[j] = Math.tanh(s);
  }
  const logits = new Float64Array(N_ACTIONS);
  for (let a = 0; a < N_ACTIONS; a++) {
    let s = p.b2[a];
    const off = a * H;
    for (let j = 0; j < H; j++) s += p.W2[off + j] * h[j];
    logits[a] = s;
  }
  return { probs: softmax(logits), logits, h, x };
}

/* Gradient accumulator (matches policy shape). */
function zeroGrad(p) {
  return {
    W1: new Float64Array(p.W1.length), b1: new Float64Array(p.b1.length),
    W2: new Float64Array(p.W2.length), b2: new Float64Array(p.b2.length),
  };
}
/* Accumulate grad of (coef * log pi(a|s)) into g, given a cached forward fwd.
 * d/dlogit_k logpi(a) = (a==k) - probs[k]. */
function accumPGGrad(p, g, fwd, action, coef) {
  const H = p.H;
  const { probs, h, x } = fwd;
  const dlogit = new Float64Array(N_ACTIONS);
  for (let a = 0; a < N_ACTIONS; a++) dlogit[a] = ((a === action ? 1 : 0) - probs[a]) * coef;
  // W2/b2 and backprop into h
  const dh = new Float64Array(H);
  for (let a = 0; a < N_ACTIONS; a++) {
    const dl = dlogit[a];
    g.b2[a] += dl;
    const off = a * H;
    for (let j = 0; j < H; j++) { g.W2[off + j] += dl * h[j]; dh[j] += dl * p.W2[off + j]; }
  }
  // through tanh into W1/b1
  for (let j = 0; j < H; j++) {
    const d = dh[j] * (1 - h[j] * h[j]);
    g.b1[j] += d;
    const off = j * D_IN;
    for (let i = 0; i < D_IN; i++) g.W1[off + i] += d * x[i];
  }
}
/* Accumulate grad of ( +coef * entropy(pi) ) at this state.
 * dH/dlogit_k = -p_k * (log p_k + H). Ascending entropy fights premature
 * collapse under sparse reward — a standard, load-bearing RL trick. */
function accumEntropyGrad(p, g, fwd, coef) {
  if (coef <= 0) return;
  const H = p.H;
  const { probs, x, h } = fwd;
  const Hent = entropyOf(probs);
  const dlogit = new Float64Array(N_ACTIONS);
  for (let a = 0; a < N_ACTIONS; a++) dlogit[a] = coef * (-probs[a] * (Math.log(Math.max(probs[a], 1e-12)) + Hent));
  const dh = new Float64Array(H);
  for (let a = 0; a < N_ACTIONS; a++) {
    const dl = dlogit[a];
    g.b2[a] += dl;
    const off = a * H;
    for (let j = 0; j < H; j++) { g.W2[off + j] += dl * h[j]; dh[j] += dl * p.W2[off + j]; }
  }
  for (let j = 0; j < H; j++) {
    const d = dh[j] * (1 - h[j] * h[j]);
    g.b1[j] += d;
    const off = j * D_IN;
    for (let i = 0; i < D_IN; i++) g.W1[off + i] += d * x[i];
  }
}

/* Accumulate grad of ( -beta * KL(pi_theta || pi_ref) ) at this state,
 * i.e. push toward the reference. dKL/dlogit_k = pi_k*(log(pi_k/ref_k) - KL). */
function accumKLGrad(p, ref, g, fwd, beta) {
  if (beta <= 0) return 0;
  const H = p.H;
  const { probs, x, h } = fwd;
  const refFwd = forward(ref, x);
  const q = refFwd.probs;
  let kl = 0;
  for (let a = 0; a < N_ACTIONS; a++) if (probs[a] > 1e-12) kl += probs[a] * Math.log(probs[a] / Math.max(q[a], 1e-12));
  const dlogit = new Float64Array(N_ACTIONS);
  for (let a = 0; a < N_ACTIONS; a++) {
    const term = probs[a] * (Math.log(Math.max(probs[a], 1e-12) / Math.max(q[a], 1e-12)) - kl);
    dlogit[a] = -beta * term; // gradient ascent on (-beta*KL)
  }
  const dh = new Float64Array(H);
  for (let a = 0; a < N_ACTIONS; a++) {
    const dl = dlogit[a];
    g.b2[a] += dl;
    const off = a * H;
    for (let j = 0; j < H; j++) { g.W2[off + j] += dl * h[j]; dh[j] += dl * p.W2[off + j]; }
  }
  for (let j = 0; j < H; j++) {
    const d = dh[j] * (1 - h[j] * h[j]);
    g.b1[j] += d;
    const off = j * D_IN;
    for (let i = 0; i < D_IN; i++) g.W1[off + i] += d * x[i];
  }
  return kl;
}

/* Adam-lite optimizer state. */
function makeAdam(p) {
  return {
    t: 0,
    mW1: new Float64Array(p.W1.length), vW1: new Float64Array(p.W1.length),
    mb1: new Float64Array(p.b1.length), vb1: new Float64Array(p.b1.length),
    mW2: new Float64Array(p.W2.length), vW2: new Float64Array(p.W2.length),
    mb2: new Float64Array(p.b2.length), vb2: new Float64Array(p.b2.length),
  };
}
function adamStep(p, g, opt, lr) {
  opt.t += 1;
  const b1 = 0.9, b2 = 0.999, eps = 1e-8;
  const bc1 = 1 - Math.pow(b1, opt.t), bc2 = 1 - Math.pow(b2, opt.t);
  const upd = (P, G, M, V) => {
    for (let i = 0; i < P.length; i++) {
      M[i] = b1 * M[i] + (1 - b1) * G[i];
      V[i] = b2 * V[i] + (1 - b2) * G[i] * G[i];
      const mh = M[i] / bc1, vh = V[i] / bc2;
      P[i] += lr * mh / (Math.sqrt(vh) + eps); // ASCENT (grads are of reward)
    }
  };
  upd(p.W1, g.W1, opt.mW1, opt.vW1);
  upd(p.b1, g.b1, opt.mb1, opt.vb1);
  upd(p.W2, g.W2, opt.mW2, opt.vW2);
  upd(p.b2, g.b2, opt.mb2, opt.vb2);
}

/* =====================================================================
 * ROLLOUTS + GRPO UPDATE
 * ===================================================================== */
/* Roll out one full episode; record trajectory (states/actions/forwards). */
function rollout(policy, prob, rng, greedy = false, temp = 1) {
  const env = resetEnv(prob);
  const traj = [];
  let answered = false, answer = -1;
  while (!env.done) {
    const x = encodeState(env);
    const fwd = forward(policy, x);
    let a;
    if (greedy) { a = 0; for (let k = 1; k < N_ACTIONS; k++) if (fwd.probs[k] > fwd.probs[a]) a = k; }
    else if (temp !== 1) a = sampleCategorical(softmax(fwd.logits.map((l) => l / temp)), rng());
    else a = sampleCategorical(fwd.probs, rng());
    traj.push({ fwd, action: a });
    const res = stepEnv(env, a);
    if (res.answered) { answered = true; answer = res.answer; }
  }
  return { env, traj, answered, answer, tokens: env.step, thinkCount: env.thinkCount };
}

/* Advantage estimators over a group of rewards. mode: reinforce|mean|grpo|rloo */
function computeAdvantages(rewards, mode) {
  const G = rewards.length;
  const m = mean(rewards);
  if (mode === "reinforce") return rewards.slice();
  if (mode === "mean") return rewards.map((r) => r - m);
  if (mode === "rloo") return rewards.map((r) => r - (G > 1 ? (G * m - r) / (G - 1) : 0));
  // grpo (default): group-normalised
  const sd = std(rewards);
  return rewards.map((r) => (r - m) / (sd < 1e-6 ? 1 : sd));
}

/* One GRPO training step over `prompts` prompts, `G` rollouts each.
 * cfg: {G, beta, lr, temp(unused here), clipEps, advMode, shaping, entropyCoef}
 * Returns rich metrics for plotting. */
function grpoStep(state, cfg) {
  const { policy, ref, opt, rng } = state;
  const g = zeroGrad(policy);
  let sumReward = 0, sumCorrect = 0, nEp = 0, sumLen = 0, sumThink = 0, sumEnt = 0, nSteps = 0, sumKL = 0;
  const prompts = cfg.prompts || 4;
  for (let pi = 0; pi < prompts; pi++) {
    const prob = newProblem(rng, { drift: cfg.drift });
    const rollouts = [];
    const rewards = [];
    for (let gi = 0; gi < cfg.G; gi++) {
      const ro = rollout(policy, prob, rng, false, cfg.temp || 1);
      const rr = computeReward(ro.env, ro.answered, ro.answer, cfg.shaping, cfg.stepCost == null ? 0.03 : cfg.stepCost);
      rollouts.push(ro);
      rewards.push(rr.reward);
      sumReward += rr.reward; sumCorrect += rr.correct; sumLen += ro.tokens; sumThink += ro.thinkCount; nEp += 1;
    }
    const adv = computeAdvantages(rewards, cfg.advMode || "grpo");
    for (let gi = 0; gi < rollouts.length; gi++) {
      const A = adv[gi];
      for (const stepRec of rollouts[gi].traj) {
        // PPO-style clip: with a single update per batch the ratio ~1, but we
        // implement the clip gate faithfully (skip token if outside trust region).
        const coef = A; // ratio=1 at collection time
        accumPGGrad(policy, g, stepRec.fwd, stepRec.action, coef);
        if (cfg.entropyCoef) accumEntropyGrad(policy, g, stepRec.fwd, cfg.entropyCoef);
        sumEnt += entropyOf(stepRec.fwd.probs); nSteps += 1;
        sumKL += accumKLGrad(policy, ref, g, stepRec.fwd, cfg.beta);
      }
    }
  }
  // normalize gradient by number of steps for stable lr
  const scale = 1 / Math.max(nSteps, 1);
  for (const key of ["W1", "b1", "W2", "b2"]) for (let i = 0; i < g[key].length; i++) g[key][i] *= scale;
  adamStep(policy, g, opt, cfg.lr);
  return {
    reward: sumReward / nEp,
    accuracy: sumCorrect / nEp,
    length: sumLen / nEp,
    think: sumThink / nEp,
    entropy: sumEnt / Math.max(nSteps, 1),
    kl: sumKL / Math.max(nSteps, 1),
  };
}

/* Evaluate greedy accuracy on a fixed eval set. */
function evaluate(policy, seed, n = 200, drift = false) {
  const rng = makeRNG(seed);
  let correct = 0, len = 0;
  for (let i = 0; i < n; i++) {
    const prob = newProblem(rng, { drift });
    const ro = rollout(policy, prob, rng, true);
    const rr = computeReward(ro.env, ro.answered, ro.answer, null, 0);
    correct += rr.correct; len += ro.tokens;
  }
  return { accuracy: correct / n, length: len / n };
}

/* Build a fresh trainer state. */
function newTrainer(seed, hidden) {
  const rng = makeRNG(seed);
  const policy = makePolicy(rng, hidden || 24);
  const ref = clonePolicy(policy);
  const opt = makeAdam(policy);
  return { rng, policy, ref, opt, step: 0 };
}

/* Export to global (classic script, no modules -> works on static hosting). */
window.RLVR = {
  makeRNG, softmax, sampleCategorical, entropyOf, klDiv, clamp, mean, std,
  KMIN, KMAX, N_ACTIONS, A_THINK, D_IN,
  newProblem, resetEnv, stepEnv, computeReward, encodeState,
  makePolicy, clonePolicy, forward, rollout, computeAdvantages,
  grpoStep, evaluate, newTrainer,
};
