/* ============================================================================
 * GRPOLab engine.js  —  a real, dependency-free reinforcement-learning trainer
 * ----------------------------------------------------------------------------
 * Trains a genuine char-level GRU *policy* with Group Relative Policy
 * Optimization (GRPO) — the algorithm behind DeepSeekMath (arXiv:2402.03300)
 * and DeepSeek-R1 / R1-Zero (arXiv:2501.12948) — on a verifiable-reward
 * arithmetic task. No labeled reasoning traces. No value network. No backend.
 *
 * Everything is written from scratch: a tiny reverse-mode autodiff engine,
 * a GRU language model, autoregressive sampling, and the GRPO objective with
 * a k3 KL penalty to a frozen reference policy. Runs in the browser AND node.
 * ==========================================================================*/
(function (root) {
  'use strict';

  // ---- deterministic RNG (mulberry32) so runs are reproducible -------------
  function makeRng(seed) {
    let s = seed >>> 0;
    return function () {
      s |= 0; s = (s + 0x6D2B79F5) | 0;
      let t = Math.imul(s ^ (s >>> 15), 1 | s);
      t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
      return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
    };
  }
  function gauss(rng) {
    // Box-Muller
    let u = 0, v = 0;
    while (u === 0) u = rng();
    while (v === 0) v = rng();
    return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * v);
  }

  /* ==========================================================================
   * 1. Minimal reverse-mode autodiff over flat Float64Array vectors.
   *    Each Node holds `data` and `grad`; ops push a backward closure onto a
   *    tape. We only implement the handful of vector ops a GRU-LM needs.
   * ========================================================================*/
  function Tape() { this.nodes = []; }
  Tape.prototype.node = function (data) {
    const n = { data: data, grad: new Float64Array(data.length), bw: null, id: this.nodes.length };
    this.nodes.push(n);
    return n;
  };
  Tape.prototype.backward = function (outNode) {
    // seed handled by caller (we seed grads directly). Run tape in reverse.
    for (let i = this.nodes.length - 1; i >= 0; i--) {
      const n = this.nodes[i];
      if (n.bw) n.bw();
    }
  };
  Tape.prototype.reset = function () { this.nodes.length = 0; };

  // y = W (out x in) times x (in) + b(out)
  function matvec(tape, W, inDim, outDim, x, b) {
    const y = new Float64Array(outDim);
    for (let o = 0; o < outDim; o++) {
      let s = b ? b.data[o] : 0;
      const base = o * inDim;
      for (let i = 0; i < inDim; i++) s += W.data[base + i] * x.data[i];
      y[o] = s;
    }
    const yn = tape.node(y);
    yn.bw = function () {
      const gy = yn.grad;
      for (let o = 0; o < outDim; o++) {
        const g = gy[o];
        if (g === 0) continue;
        const base = o * inDim;
        for (let i = 0; i < inDim; i++) {
          W.grad[base + i] += g * x.data[i];
          x.grad[i] += g * W.data[base + i];
        }
        if (b) b.grad[o] += g;
      }
    };
    return yn;
  }

  function sigmoid(tape, a) {
    const n = a.data.length, y = new Float64Array(n);
    for (let i = 0; i < n; i++) y[i] = 1 / (1 + Math.exp(-a.data[i]));
    const yn = tape.node(y);
    yn.bw = function () {
      for (let i = 0; i < n; i++) a.grad[i] += yn.grad[i] * y[i] * (1 - y[i]);
    };
    return yn;
  }
  function tanh(tape, a) {
    const n = a.data.length, y = new Float64Array(n);
    for (let i = 0; i < n; i++) y[i] = Math.tanh(a.data[i]);
    const yn = tape.node(y);
    yn.bw = function () {
      for (let i = 0; i < n; i++) a.grad[i] += yn.grad[i] * (1 - y[i] * y[i]);
    };
    return yn;
  }
  function mul(tape, a, b) { // elementwise
    const n = a.data.length, y = new Float64Array(n);
    for (let i = 0; i < n; i++) y[i] = a.data[i] * b.data[i];
    const yn = tape.node(y);
    yn.bw = function () {
      for (let i = 0; i < n; i++) {
        a.grad[i] += yn.grad[i] * b.data[i];
        b.grad[i] += yn.grad[i] * a.data[i];
      }
    };
    return yn;
  }
  function concat(tape, a, b) {
    const na = a.data.length, nb = b.data.length, y = new Float64Array(na + nb);
    y.set(a.data, 0); y.set(b.data, na);
    const yn = tape.node(y);
    yn.bw = function () {
      for (let i = 0; i < na; i++) a.grad[i] += yn.grad[i];
      for (let i = 0; i < nb; i++) b.grad[i] += yn.grad[na + i];
    };
    return yn;
  }
  // GRU state mix: h' = (1 - z) * h + z * hh
  function gruMix(tape, z, h, hh) {
    const n = z.data.length, y = new Float64Array(n);
    for (let i = 0; i < n; i++) y[i] = (1 - z.data[i]) * h.data[i] + z.data[i] * hh.data[i];
    const yn = tape.node(y);
    yn.bw = function () {
      for (let i = 0; i < n; i++) {
        const g = yn.grad[i];
        z.grad[i] += g * (hh.data[i] - h.data[i]);
        h.grad[i] += g * (1 - z.data[i]);
        hh.grad[i] += g * z.data[i];
      }
    };
    return yn;
  }
  // scalar log-prob of chosen token from logits, plus softmax cached for reuse
  function logprob(tape, logits, idx) {
    const n = logits.data.length;
    let m = -Infinity;
    for (let i = 0; i < n; i++) if (logits.data[i] > m) m = logits.data[i];
    let sum = 0;
    const p = new Float64Array(n);
    for (let i = 0; i < n; i++) { p[i] = Math.exp(logits.data[i] - m); sum += p[i]; }
    for (let i = 0; i < n; i++) p[i] /= sum;
    const lse = m + Math.log(sum);
    const lp = logits.data[idx] - lse;
    const yn = tape.node(new Float64Array([lp]));
    yn.softmax = p;
    yn.bw = function () {
      const g = yn.grad[0];
      if (g === 0) return;
      for (let j = 0; j < n; j++) logits.grad[j] += g * ((j === idx ? 1 : 0) - p[j]);
    };
    return yn;
  }

  /* ==========================================================================
   * 2. Vocabulary + verifiable-reward arithmetic task
   *    Prompt: "a o1 b o2 c =" ; policy freely generates tokens (its "reasoning
   *    trace"), and the trailing digit-run before EOS is parsed as its answer.
   *    Reward = 1 if the answer is correct (verifiable), else 0 (+ optional
   *    format / length shaping the user can toggle in the Reward-Hacking lab).
   * ========================================================================*/
  const TOK = ['0','1','2','3','4','5','6','7','8','9','+','-','*','=','.','#'];
  const EOS = TOK.indexOf('#');   // end of sequence
  const SEP = TOK.indexOf('=');   // separates prompt from generation
  const THINK = TOK.indexOf('.'); // a neutral "scratch/think" token
  const VOCAB = TOK.length;
  const ID = {}; TOK.forEach((t, i) => ID[t] = i);

  function digitTokens(nStr) { return nStr.split('').map(c => ID[c]); }

  function makeProblem(rng, cfg) {
    // difficulty controls number of operands (2 or 3) and operator set.
    // We constrain the ANSWER to [answerMin, answerMax] (default a single
    // digit 0..9) so that a from-scratch policy occasionally stumbles onto a
    // correct completion — giving GRPO a non-zero group-relative signal to
    // climb. (R1-Zero elicits reasoning from an already-pretrained base; here
    // we make the verifiable task learnable by RL alone, in-browser.)
    const task = cfg.task || 'addsub';
    const maxOp = cfg.maxOperand || 9;    // operands drawn from 1..maxOp
    if (task === 'echo') {
      // sanity task: repeat the operand. Tests the conditional pathway.
      const a = Math.floor(rng() * (maxOp + 1));
      return { promptToks: [ID[String(a)], SEP], answer: a, answerStr: String(a) };
    }
    const ops = task === 'add' ? ['+'] : (cfg.mul ? ['+','-','*'] : ['+','-']);
    const lo = (cfg.answerMin != null) ? cfg.answerMin : 0;
    const hi = (cfg.answerMax != null) ? cfg.answerMax : 9;
    for (let tries = 0; tries < 200; tries++) {
      const a = 1 + Math.floor(rng() * maxOp);
      const b = 1 + Math.floor(rng() * maxOp);
      const c = 1 + Math.floor(rng() * maxOp);
      const o1 = ops[Math.floor(rng() * ops.length)];
      let promptToks, answer;
      if (cfg.threeOperand) {
        const o2 = ops[Math.floor(rng() * ops.length)];
        answer = apply(apply(a, o1, b), o2, c);
        promptToks = [ID[String(a)], ID[o1], ID[String(b)], ID[o2], ID[String(c)], SEP];
      } else {
        answer = apply(a, o1, b);
        promptToks = [ID[String(a)], ID[o1], ID[String(b)], SEP];
      }
      if (answer >= lo && answer <= hi) return { promptToks: promptToks, answer: answer, answerStr: String(answer) };
    }
    // fallback: guaranteed in-range trivial problem
    return { promptToks: [ID['1'], ID['+'], ID['1'], SEP], answer: 2, answerStr: '2' };
  }
  function apply(x, op, y) { return op === '+' ? x + y : op === '-' ? x - y : x * y; }

  // parse the trailing maximal digit run of a generated token list as the answer
  function parseAnswer(genToks) {
    let end = genToks.length;
    // skip trailing EOS if present
    while (end > 0 && genToks[end - 1] === EOS) end--;
    let i = end;
    while (i > 0 && genToks[i - 1] <= 9) i--;   // token ids 0..9 are digits
    if (i === end) return null;                 // no trailing digits
    let s = '';
    for (let k = i; k < end; k++) s += TOK[genToks[k]];
    // handle a single leading '-' if the token right before the run is '-'
    let neg = (i > 0 && genToks[i - 1] === ID['-']);
    const val = parseInt(s, 10);
    return neg ? -val : val;
  }

  /* ==========================================================================
   * 3. GRU policy — a real recurrent language model with trainable params.
   * ========================================================================*/
  function Policy(cfg) {
    const rng = makeRng(cfg.seed >>> 0);
    this.E = cfg.embed; this.H = cfg.hidden; this.V = VOCAB;
    const E = this.E, H = this.H, V = this.V, IN = E + H;
    function W(rows, cols, scale) {
      const a = new Float64Array(rows * cols);
      for (let i = 0; i < a.length; i++) a[i] = gauss(rng) * scale;
      return a;
    }
    const sx = 1 / Math.sqrt(IN), se = 0.1, so = 1 / Math.sqrt(H);
    this.p = {
      emb: W(V, E, se),
      Wz: W(H, IN, sx), bz: new Float64Array(H),
      Wr: W(H, IN, sx), br: new Float64Array(H),
      Wh: W(H, IN, sx), bh: new Float64Array(H),
      Wo: W(V, H, so),  bo: new Float64Array(V)
    };
    this.keys = ['emb','Wz','bz','Wr','br','Wh','bh','Wo','bo'];
    this._initAdam();
  }
  Policy.prototype._initAdam = function () {
    this.m = {}; this.v = {}; this.t = 0;
    for (const k of this.keys) { this.m[k] = new Float64Array(this.p[k].length); this.v[k] = new Float64Array(this.p[k].length); }
  };
  Policy.prototype.clone = function () {
    const c = Object.create(Policy.prototype);
    c.E = this.E; c.H = this.H; c.V = this.V; c.keys = this.keys.slice();
    c.p = {};
    for (const k of this.keys) c.p[k] = Float64Array.from(this.p[k]);
    return c; // frozen copy (no optimizer) — used as reference policy
  };
  Policy.prototype.copyFrom = function (o) { for (const k of this.keys) this.p[k].set(o.p[k]); };

  // wrap params as tape leaves (data references the live Float64Array so grads
  // accumulate straight into policy.grad buffers we allocate here)
  Policy.prototype._leaves = function (tape) {
    const L = {};
    this.grad = this.grad || {};
    for (const k of this.keys) {
      this.grad[k] = this.grad[k] || new Float64Array(this.p[k].length);
      L[k] = { data: this.p[k], grad: this.grad[k] };
    }
    return L;
  };
  Policy.prototype.zeroGrad = function () { for (const k of this.keys) this.grad[k].fill(0); };

  // one GRU step; returns {h, logits} nodes on the tape
  function gruStep(tape, L, cfg, tokId, hPrev) {
    const E = cfg.embed, H = cfg.hidden, IN = E + H;
    // embedding lookup as a node
    const emb = tape.node(Float64Array.from(L.emb.data.subarray(tokId * E, tokId * E + E)));
    emb.bw = function () { for (let i = 0; i < E; i++) L.emb.grad[tokId * E + i] += emb.grad[i]; };
    const xh = concat(tape, emb, hPrev);
    const z = sigmoid(tape, matvec(tape, L.Wz, IN, H, xh, L.bz));
    const r = sigmoid(tape, matvec(tape, L.Wr, IN, H, xh, L.br));
    const rh = mul(tape, r, hPrev);
    const xrh = concat(tape, emb, rh);
    const hh = tanh(tape, matvec(tape, L.Wh, IN, H, xrh, L.bh));
    const h = gruMix(tape, z, hPrev, hh);
    const logits = matvec(tape, L.Wo, H, VOCAB, h, L.bo);
    return { h: h, logits: logits };
  }

  // ---- no-grad forward for fast sampling / evaluation ----------------------
  Policy.prototype.forwardStepFast = function (tokId, hPrev) {
    const E = this.E, H = this.H, IN = E + H, p = this.p;
    const x = new Float64Array(IN);
    for (let i = 0; i < E; i++) x[i] = p.emb[tokId * E + i];
    for (let i = 0; i < H; i++) x[E + i] = hPrev[i];
    const z = new Float64Array(H), r = new Float64Array(H);
    for (let o = 0; o < H; o++) {
      let sz = p.bz[o], sr = p.br[o], base = o * IN;
      for (let i = 0; i < IN; i++) { sz += p.Wz[base + i] * x[i]; sr += p.Wr[base + i] * x[i]; }
      z[o] = 1 / (1 + Math.exp(-sz)); r[o] = 1 / (1 + Math.exp(-sr));
    }
    const xrh = new Float64Array(IN);
    for (let i = 0; i < E; i++) xrh[i] = x[i];
    for (let i = 0; i < H; i++) xrh[E + i] = r[i] * hPrev[i];
    const h = new Float64Array(H);
    for (let o = 0; o < H; o++) {
      let s = p.bh[o], base = o * IN;
      for (let i = 0; i < IN; i++) s += p.Wh[base + i] * xrh[i];
      const hh = Math.tanh(s);
      h[o] = (1 - z[o]) * hPrev[o] + z[o] * hh;
    }
    const logits = new Float64Array(VOCAB);
    for (let o = 0; o < VOCAB; o++) {
      let s = p.bo[o], base = o * H;
      for (let i = 0; i < H; i++) s += p.Wo[base + i] * h[i];
      logits[o] = s;
    }
    return { h: h, logits: logits };
  };

  function softmaxTemp(logits, temp) {
    const n = logits.length, out = new Float64Array(n);
    let m = -Infinity;
    for (let i = 0; i < n; i++) { const v = logits[i] / temp; if (v > m) m = v; }
    let sum = 0;
    for (let i = 0; i < n; i++) { out[i] = Math.exp(logits[i] / temp - m); sum += out[i]; }
    for (let i = 0; i < n; i++) out[i] /= sum;
    return out;
  }

  // sample one completion given a prompt; returns tokens + per-step logprob(sampled)
  Policy.prototype.sample = function (promptToks, cfg, rng) {
    let h = new Float64Array(this.H);
    // consume prompt
    for (let i = 0; i < promptToks.length; i++) h = this.forwardStepFast(promptToks[i], h).h;
    const gen = [];
    let last = promptToks[promptToks.length - 1];
    let sumLP = 0;
    for (let step = 0; step < cfg.maxGen; step++) {
      const out = this.forwardStepFast(last, h);
      h = out.h;
      const probs = softmaxTemp(out.logits, cfg.temp);
      // sample
      let x = rng(), acc = 0, tok = probs.length - 1;
      for (let i = 0; i < probs.length; i++) { acc += probs[i]; if (x <= acc) { tok = i; break; } }
      gen.push(tok);
      sumLP += Math.log(Math.max(probs[tok], 1e-9));
      last = tok;
      if (tok === EOS) break;
    }
    return { gen: gen, logp: sumLP };
  };

  // teacher-forced log-probs of a given completion under this policy (no grad)
  Policy.prototype.scoreFast = function (promptToks, gen) {
    let h = new Float64Array(this.H);
    for (let i = 0; i < promptToks.length; i++) h = this.forwardStepFast(promptToks[i], h).h;
    let last = promptToks[promptToks.length - 1];
    const lps = new Float64Array(gen.length);
    for (let t = 0; t < gen.length; t++) {
      const out = this.forwardStepFast(last, h); h = out.h;
      // log-softmax at temperature 1 (the policy distribution used by GRPO)
      let m = -Infinity; for (let i = 0; i < VOCAB; i++) if (out.logits[i] > m) m = out.logits[i];
      let sum = 0; for (let i = 0; i < VOCAB; i++) sum += Math.exp(out.logits[i] - m);
      lps[t] = out.logits[gen[t]] - (m + Math.log(sum));
      last = gen[t];
    }
    return lps;
  };

  // grad forward: builds a tape over the sampled completion, returns per-step
  // {lp node, logits node, softmax p} so GRPO can seed both the policy-gradient
  // term (on lp) and an entropy bonus (on the full logits vector).
  Policy.prototype.scoreGrad = function (tape, L, cfg, promptToks, gen) {
    let h = tape.node(new Float64Array(this.H));
    for (let i = 0; i < promptToks.length; i++) h = gruStep(tape, L, cfg, promptToks[i], h).h;
    let last = promptToks[promptToks.length - 1];
    const steps = [];
    for (let t = 0; t < gen.length; t++) {
      const out = gruStep(tape, L, cfg, last, h); h = out.h;
      const lp = logprob(tape, out.logits, gen[t]);
      steps.push({ lp: lp, logits: out.logits, p: lp.softmax });
      last = gen[t];
    }
    return steps;
  };

  Policy.prototype.adamStep = function (lr, clip) {
    this.t++;
    const b1 = 0.9, b2 = 0.999, eps = 1e-8;
    const bc1 = 1 - Math.pow(b1, this.t), bc2 = 1 - Math.pow(b2, this.t);
    // global grad-norm clip
    if (clip && clip > 0) {
      let sq = 0;
      for (const k of this.keys) { const g = this.grad[k]; for (let i = 0; i < g.length; i++) sq += g[i] * g[i]; }
      const norm = Math.sqrt(sq);
      if (norm > clip) { const s = clip / (norm + 1e-12); for (const k of this.keys) { const g = this.grad[k]; for (let i = 0; i < g.length; i++) g[i] *= s; } }
    }
    for (const k of this.keys) {
      const g = this.grad[k], p = this.p[k], m = this.m[k], v = this.v[k];
      for (let i = 0; i < p.length; i++) {
        m[i] = b1 * m[i] + (1 - b1) * g[i];
        v[i] = b2 * v[i] + (1 - b2) * g[i] * g[i];
        p[i] -= lr * (m[i] / bc1) / (Math.sqrt(v[i] / bc2) + eps);
      }
    }
  };

  /* ==========================================================================
   * 4. Reward function (verifiable + optional shaping) & GRPO training step
   * ========================================================================*/
  function computeReward(gen, problem, reward) {
    const ans = parseAnswer(gen);
    const correct = (ans !== null && ans === problem.answer);
    let r = 0;
    r += correct ? reward.correct : 0;
    // format bonus: produced any parseable answer and terminated with EOS
    if (reward.format) {
      const term = gen.length > 0 && gen[gen.length - 1] === EOS;
      if (ans !== null && term) r += reward.format;
    }
    // length bonus/penalty (per generated token) — used to demonstrate hacking
    if (reward.lengthBonus) r += reward.lengthBonus * gen.length;
    return { reward: r, correct: correct, answer: ans, len: gen.length };
  }

  // One GRPO iteration over a batch of prompts. Returns rich telemetry.
  function grpoStep(policy, ref, cfg) {
    const rng = cfg._rng;
    const G = cfg.group, B = cfg.batch;
    let totalTokens = 0, sumReward = 0, sumCorrect = 0, sumLen = 0, nComp = 0;
    let sumAdvMag = 0;
    const samples = []; // for UI inspection of the last batch
    // accumulate per-token coefficients then one backward pass
    const tape = new Tape();
    const L = policy._leaves(tape);
    policy.zeroGrad();

    // We build ONE big tape across the whole batch, seeding grads per token.
    const perGroup = [];
    for (let bi = 0; bi < B; bi++) {
      const prob = makeProblem(rng, cfg);
      const comps = [];
      let rSum = 0;
      for (let gi = 0; gi < G; gi++) {
        const s = policy.sample(prob.promptToks, cfg, rng);
        const rw = computeReward(s.gen, prob, cfg.reward);
        comps.push({ gen: s.gen, reward: rw.reward, correct: rw.correct, answer: rw.answer, len: rw.len });
        rSum += rw.reward;
      }
      // group-relative advantage: (r - mean) / (std + eps)
      const mean = rSum / G;
      let varSum = 0; for (const c of comps) varSum += (c.reward - mean) * (c.reward - mean);
      const std = Math.sqrt(varSum / G);
      const denom = cfg.stdNorm ? (std + 1e-4) : 1;   // Dr.GRPO toggle removes std scaling
      for (const c of comps) {
        c.adv = (c.reward - mean) / denom;
        sumAdvMag += Math.abs(c.adv);
        sumReward += c.reward; sumCorrect += c.correct ? 1 : 0; sumLen += c.len; nComp++;
      }
      perGroup.push({ prob: prob, comps: comps, mean: mean, std: std });
      if (bi < 2) samples.push({ prob: prob, comps: comps, mean: mean, std: std });
    }

    // token normalizer: GRPO averages over all tokens in the batch
    for (const g of perGroup) for (const c of g.comps) totalTokens += c.gen.length;
    const N = cfg.tokenMean ? Math.max(totalTokens, 1) : (B * G); // per-token vs per-seq mean

    // forward+seed+backward
    const entCoef = cfg.entropy || 0;
    let sumEntropy = 0, entN = 0;
    for (const g of perGroup) {
      for (const c of g.comps) {
        if (c.gen.length === 0) continue;
        // when there is no KL term, a zero-advantage completion contributes no
        // gradient at all — skip its (expensive) grad forward entirely.
        if (Math.abs(c.adv) < 1e-9 && !(ref && cfg.beta > 0) && !(cfg.entropy > 0)) continue;
        const refLps = (ref && cfg.beta > 0) ? ref.scoreFast(g.prob.promptToks, c.gen) : null;
        const steps = policy.scoreGrad(tape, L, cfg, g.prob.promptToks, c.gen);
        for (let t = 0; t < c.gen.length; t++) {
          const lp = steps[t].lp.data[0];
          // policy-gradient term: -A * dlogp
          let coef = -c.adv;
          // k3 KL penalty to reference: d/dlogp [ r - log r - 1 ], r = exp(lpref-lp)
          if (refLps) {
            const ratio = Math.exp(refLps[t] - lp);
            coef += cfg.beta * (1 - ratio);
          }
          steps[t].lp.grad[0] = coef / N;
          // entropy bonus (maximize H): dLoss/dlogit_k = entCoef * p_k*(log p_k + H)
          if (entCoef > 0) {
            const p = steps[t].p, logits = steps[t].logits;
            let H = 0;
            for (let k = 0; k < p.length; k++) if (p[k] > 1e-12) H -= p[k] * Math.log(p[k]);
            for (let k = 0; k < p.length; k++) {
              const lpk = p[k] > 1e-12 ? Math.log(p[k]) : -30;
              logits.grad[k] += (entCoef / N) * p[k] * (lpk + H);
            }
            sumEntropy += H; entN++;
          }
        }
      }
    }
    tape.backward();
    policy.adamStep(cfg.lr, cfg.clip);

    return {
      acc: sumCorrect / nComp,
      meanReward: sumReward / nComp,
      meanLen: sumLen / nComp,
      advMag: sumAdvMag / nComp,
      entropy: entN ? sumEntropy / entN : 0,
      tokens: totalTokens,
      samples: samples
    };
  }

  // ---- supervised "base model" pretraining --------------------------------
  // Teaches FORMAT only: emit one random digit then EOS. The base becomes
  // fluent/terminating (like a pretrained LM) but knows NOTHING about the
  // arithmetic answer — exactly the starting point R1-Zero's RL builds on.
  function pretrainStep(policy, cfg) {
    const rng = cfg._prng || (cfg._prng = makeRng((cfg.seed ^ 0x51ed270b) >>> 0));
    const tape = new Tape();
    const L = policy._leaves(tape);
    policy.zeroGrad();
    const B = cfg.preBatch || 24;
    const items = [];
    let N = 0;
    for (let b = 0; b < B; b++) {
      const prob = makeProblem(rng, cfg);
      const d = Math.floor(rng() * 10);         // RANDOM digit — not the answer
      const target = [d, EOS];
      const steps = policy.scoreGrad(tape, L, cfg, prob.promptToks, target);
      items.push({ steps: steps, target: target });
      N += target.length;
    }
    let loss = 0;
    for (const it of items) for (let t = 0; t < it.target.length; t++) {
      loss += -it.steps[t].lp.data[0];
      it.steps[t].lp.grad[0] = -1 / N;          // maximize logprob of target token
    }
    tape.backward();
    policy.adamStep(cfg.preLr || 0.02, cfg.clip);
    return loss / N;
  }

  // greedy/eval accuracy over freshly sampled problems (temperature from cfg.evalTemp)
  function evaluate(policy, cfg, nProblems) {
    const rng = makeRng((cfg.seed ^ 0x9e3779b9) >>> 0);
    let correct = 0, len = 0;
    const evalCfg = Object.assign({}, cfg, { temp: cfg.evalTemp || 0.2 });
    for (let i = 0; i < nProblems; i++) {
      const prob = makeProblem(rng, cfg);
      const s = policy.sample(prob.promptToks, evalCfg, rng);
      const rw = computeReward(s.gen, prob, cfg.reward);
      correct += rw.correct ? 1 : 0; len += s.gen.length;
    }
    return { acc: correct / nProblems, meanLen: len / nProblems };
  }

  function decodeProblem(prob) {
    return prob.promptToks.map(t => TOK[t]).join(' ');
  }
  function decodeGen(gen) {
    return gen.map(t => TOK[t]).join('');
  }

  const API = {
    makeRng: makeRng, Policy: Policy, grpoStep: grpoStep, pretrainStep: pretrainStep, evaluate: evaluate,
    makeProblem: makeProblem, computeReward: computeReward, parseAnswer: parseAnswer,
    decodeProblem: decodeProblem, decodeGen: decodeGen, TOK: TOK, VOCAB: VOCAB, EOS: EOS,
    defaultConfig: function () {
      return {
        seed: 1234, embed: 16, hidden: 56,
        group: 12, batch: 6, lr: 0.03, beta: 0.05, entropy: 0.005, clip: 1.0,
        temp: 1.0, evalTemp: 0.15, maxGen: 3,
        task: 'add', maxOperand: 4, answerMin: 0, answerMax: 8,
        threeOperand: false, mul: false,
        stdNorm: true, tokenMean: true,
        reward: { correct: 1.0, format: 0.0, lengthBonus: 0.0 }
      };
    }
  };

  if (typeof module !== 'undefined' && module.exports) module.exports = API;
  root.GRPO = API;
})(typeof window !== 'undefined' ? window : globalThis);
