/* ============================================================================
 * RLVRLab engine — reverse-mode autodiff + a compact neural policy + GRPO/RLVR.
 * Zero dependencies. Runs identically in Node (for testing) and the browser.
 *
 * The policy is deliberately tiny (an embedding + one-hidden-layer MLP that
 * autoregresses over a 2-token answer). We shrink the *network* so that the
 * thing you watch is the *reinforcement learning*, not the architecture. The
 * GRPO objective implemented here — group-relative advantage, a PPO ratio with
 * asymmetric (DAPO "clip-higher") clipping, a KL leash to a frozen reference,
 * and an entropy bonus — is exactly the RLVR post-training stack used to train
 * frontier reasoning models (DeepSeek-R1, DAPO, ...), only miniaturised.
 * ==========================================================================*/
(function (root) {
  'use strict';

  // ----- deterministic RNG (so runs are reproducible & seedable) ------------
  function mulberry32(a) {
    return function () {
      a |= 0; a = (a + 0x6D2B79F5) | 0;
      let t = Math.imul(a ^ (a >>> 15), 1 | a);
      t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
      return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
    };
  }
  let RAND = mulberry32(1234567);
  function setSeed(s) { RAND = mulberry32(s >>> 0); }
  function randn() { // Box–Muller
    let u = 0, v = 0;
    while (u === 0) u = RAND();
    while (v === 0) v = RAND();
    return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * v);
  }

  // ========================================================================
  //  Minimal reverse-mode autodiff over 2-D tensors (row-major Float64Array)
  // ========================================================================
  let TAPE = [];
  let RECORD = true;
  function tape(fn) { if (RECORD) TAPE.push(fn); }

  class T {
    constructor(rows, cols, data) {
      this.r = rows; this.c = cols;
      this.data = data || new Float64Array(rows * cols);
      this.grad = new Float64Array(rows * cols);
    }
    static from(rows, cols, arr) { return new T(rows, cols, Float64Array.from(arr)); }
    zeroGrad() { this.grad.fill(0); }
  }

  function zeros(r, c) { return new T(r, c); }

  // matmul A[m,k] · B[k,n] -> [m,n]
  function matmul(A, B) {
    const m = A.r, k = A.c, n = B.c;
    const out = new T(m, n);
    const a = A.data, b = B.data, o = out.data;
    for (let i = 0; i < m; i++) {
      for (let p = 0; p < k; p++) {
        const av = a[i * k + p];
        if (av === 0) continue;
        const bo = p * n, io = i * n;
        for (let j = 0; j < n; j++) o[io + j] += av * b[bo + j];
      }
    }
    tape(() => {
      const ga = A.grad, gb = B.grad, go = out.grad, ad = A.data, bd = B.data;
      for (let i = 0; i < m; i++) {
        for (let p = 0; p < k; p++) {
          let s = 0; const bo = p * n, io = i * n;
          for (let j = 0; j < n; j++) s += go[io + j] * bd[bo + j];
          ga[i * k + p] += s;
        }
      }
      for (let p = 0; p < k; p++) {
        for (let j = 0; j < n; j++) {
          let s = 0;
          for (let i = 0; i < m; i++) s += ad[i * k + p] * go[i * n + j];
          gb[p * n + j] += s;
        }
      }
    });
    return out;
  }

  // add a row-vector bias b[1,n] to every row of A[m,n]
  function addBias(A, b) {
    const m = A.r, n = A.c;
    const out = new T(m, n);
    for (let i = 0; i < m; i++) for (let j = 0; j < n; j++) out.data[i * n + j] = A.data[i * n + j] + b.data[j];
    tape(() => {
      for (let i = 0; i < m; i++) for (let j = 0; j < n; j++) {
        A.grad[i * n + j] += out.grad[i * n + j];
        b.grad[j] += out.grad[i * n + j];
      }
    });
    return out;
  }

  // elementwise add of two equal-shaped tensors
  function add(A, B) {
    const out = new T(A.r, A.c);
    for (let i = 0; i < out.data.length; i++) out.data[i] = A.data[i] + B.data[i];
    tape(() => { for (let i = 0; i < out.data.length; i++) { A.grad[i] += out.grad[i]; B.grad[i] += out.grad[i]; } });
    return out;
  }

  function tanh(A) {
    const out = new T(A.r, A.c);
    for (let i = 0; i < A.data.length; i++) out.data[i] = Math.tanh(A.data[i]);
    tape(() => { for (let i = 0; i < A.data.length; i++) A.grad[i] += out.grad[i] * (1 - out.data[i] * out.data[i]); });
    return out;
  }

  // Gather rows from an embedding table[V,d] given integer idx[m] -> [m,d]
  function gatherRows(table, idx) {
    const m = idx.length, d = table.c;
    const out = new T(m, d);
    for (let i = 0; i < m; i++) { const src = idx[i] * d; for (let j = 0; j < d; j++) out.data[i * d + j] = table.data[src + j]; }
    tape(() => {
      for (let i = 0; i < m; i++) { const src = idx[i] * d; for (let j = 0; j < d; j++) table.grad[src + j] += out.grad[i * d + j]; }
    });
    return out;
  }

  // Row-wise log-softmax of logits[m,V] -> [m,V]
  function logSoftmaxRows(A) {
    const m = A.r, V = A.c;
    const out = new T(m, V);
    for (let i = 0; i < m; i++) {
      let mx = -Infinity; const off = i * V;
      for (let j = 0; j < V; j++) if (A.data[off + j] > mx) mx = A.data[off + j];
      let se = 0; for (let j = 0; j < V; j++) se += Math.exp(A.data[off + j] - mx);
      const lse = mx + Math.log(se);
      for (let j = 0; j < V; j++) out.data[off + j] = A.data[off + j] - lse;
    }
    tape(() => {
      for (let i = 0; i < m; i++) {
        const off = i * V; let gsum = 0;
        for (let j = 0; j < V; j++) gsum += out.grad[off + j];
        for (let j = 0; j < V; j++) A.grad[off + j] += out.grad[off + j] - Math.exp(out.data[off + j]) * gsum;
      }
    });
    return out;
  }

  // Gather one column per row: logp[m,V], cols[m] -> [m,1]
  function gatherCol(A, cols) {
    const m = A.r, V = A.c;
    const out = new T(m, 1);
    for (let i = 0; i < m; i++) out.data[i] = A.data[i * V + cols[i]];
    tape(() => { for (let i = 0; i < m; i++) A.grad[i * V + cols[i]] += out.grad[i]; });
    return out;
  }

  // Row entropy of a distribution given its log-probs logp[m,V] -> [m,1]
  // H = -sum_j exp(logp)*logp
  function rowEntropy(logp) {
    const m = logp.r, V = logp.c;
    const out = new T(m, 1);
    for (let i = 0; i < m; i++) {
      let h = 0; const off = i * V;
      for (let j = 0; j < V; j++) { const p = Math.exp(logp.data[off + j]); h -= p * logp.data[off + j]; }
      out.data[i] = h;
    }
    tape(() => {
      for (let i = 0; i < m; i++) {
        const off = i * V, g = out.grad[i];
        // dH/dlogp_j = -p_j*(1+logp_j) ; but logp are coupled via softmax.
        // We treat logp as produced by logSoftmax (already handled upstream),
        // so here d out / d logp_j = -(exp(logp_j)*(1+logp_j)).
        for (let j = 0; j < V; j++) { const p = Math.exp(logp.data[off + j]); logp.grad[off + j] += g * (-(p * (1 + logp.data[off + j]))); }
      }
    });
    return out;
  }

  function backward(loss) {
    loss.grad[0] = 1;
    for (let i = TAPE.length - 1; i >= 0; i--) TAPE[i]();
    TAPE = [];
  }
  function resetTape() { TAPE = []; }

  // ========================================================================
  //  Adam optimizer
  // ========================================================================
  class Adam {
    constructor(params, lr) {
      this.params = params; this.lr = lr; this.b1 = 0.9; this.b2 = 0.999; this.eps = 1e-8; this.t = 0;
      this.m = params.map(p => new Float64Array(p.data.length));
      this.v = params.map(p => new Float64Array(p.data.length));
    }
    step() {
      this.t++;
      const bc1 = 1 - Math.pow(this.b1, this.t), bc2 = 1 - Math.pow(this.b2, this.t);
      for (let k = 0; k < this.params.length; k++) {
        const p = this.params[k], m = this.m[k], v = this.v[k];
        for (let i = 0; i < p.data.length; i++) {
          const g = p.grad[i];
          m[i] = this.b1 * m[i] + (1 - this.b1) * g;
          v[i] = this.b2 * v[i] + (1 - this.b2) * g * g;
          p.data[i] -= this.lr * (m[i] / bc1) / (Math.sqrt(v[i] / bc2) + this.eps);
        }
      }
    }
    zeroGrad() { for (const p of this.params) p.grad.fill(0); }
  }

  // ========================================================================
  //  The environment: single-operand arithmetic with a VERIFIABLE reward.
  //  Prompt "A op B" ; answer is a 2-token (tens, units) number.
  //  Vocabulary: 0..9 digits (0-9), and a BOS token (10) for the answer start.
  // ========================================================================
  const NDIG = 10;            // digit tokens 0..9
  const BOS = 10;             // answer-start token
  const VOCAB = 11;           // digit vocab for the answer head
  const D = 16;               // embedding dim
  const H = 64;               // hidden units

  function makeProblems(op) {
    // op: 'add' | 'mul'. Returns list of {a,b,ans,tens,units}
    const probs = [];
    for (let a = 0; a < 10; a++) for (let b = 0; b < 10; b++) {
      const ans = op === 'mul' ? a * b : a + b;
      probs.push({ a, b, ans, tens: Math.floor(ans / 10), units: ans % 10 });
    }
    return probs;
  }

  // ------- the policy network -------------------------------------------------
  // Features for predicting answer token at step s given (a,b,prevToken):
  //   x = embA[a] + embB[b] + embPos[s] + embPrev[prev]   (all in R^D)
  //   h = tanh(x·W1 + b1)         (R^H)
  //   logits = h·W2 + b2          (R^VOCAB)
  function makePolicy() {
    const scale = 0.3;
    const initTab = (n, d) => { const t = new T(n, d); for (let i = 0; i < t.data.length; i++) t.data[i] = randn() * scale; return t; };
    const initW = (n, d, s) => { const t = new T(n, d); for (let i = 0; i < t.data.length; i++) t.data[i] = randn() * s; return t; };
    return {
      embA: initTab(10, D), embB: initTab(10, D), embPos: initTab(2, D), embPrev: initTab(VOCAB + 1, D),
      W1: initW(D, H, Math.sqrt(2 / D)), b1: zeros(1, H),
      W2: initW(H, VOCAB, Math.sqrt(1 / H)), b2: zeros(1, VOCAB),
      params() { return [this.embA, this.embB, this.embPos, this.embPrev, this.W1, this.b1, this.W2, this.b2]; }
    };
  }

  function clonePolicy(p) {
    const q = makePolicy();
    const src = p.params(), dst = q.params();
    for (let i = 0; i < src.length; i++) dst[i].data.set(src[i].data);
    return q;
  }

  // Forward a batch of rows. rows: array of {a,b,s,prev}. Returns logits node [N,VOCAB].
  function forwardBatch(P, rows) {
    const N = rows.length;
    const aIdx = new Int32Array(N), bIdx = new Int32Array(N), sIdx = new Int32Array(N), pIdx = new Int32Array(N);
    for (let i = 0; i < N; i++) { aIdx[i] = rows[i].a; bIdx[i] = rows[i].b; sIdx[i] = rows[i].s; pIdx[i] = rows[i].prev; }
    const x = add(add(gatherRows(P.embA, aIdx), gatherRows(P.embB, bIdx)),
                  add(gatherRows(P.embPos, sIdx), gatherRows(P.embPrev, pIdx)));
    const h = tanh(addBias(matmul(x, P.W1), P.b1));
    const logits = addBias(matmul(h, P.W2), P.b2);
    return logits;
  }

  // Forward WITHOUT recording (for sampling / reference / eval). Returns Float64Array logits[N,VOCAB].
  function forwardBatchNoGrad(P, rows) {
    RECORD = false; const l = forwardBatch(P, rows); RECORD = true; resetTape();
    return l.data;
  }

  function softmaxRow(logits, off, V, temp) {
    const out = new Float64Array(V);
    let mx = -Infinity; for (let j = 0; j < V; j++) { const z = logits[off + j] / temp; if (z > mx) mx = z; }
    let se = 0; for (let j = 0; j < V; j++) { out[j] = Math.exp(logits[off + j] / temp - mx); se += out[j]; }
    for (let j = 0; j < V; j++) out[j] /= se;
    return out;
  }
  function sampleFrom(probs) {
    let r = RAND(), c = 0;
    for (let j = 0; j < probs.length; j++) { c += probs[j]; if (r <= c) return j; }
    return probs.length - 1;
  }
  function argmax(arr, off, V) { let bi = 0, bv = -Infinity; for (let j = 0; j < V; j++) if (arr[off + j] > bv) { bv = arr[off + j]; bi = j; } return bi; }

  // Roll out G samples for each problem in `batch`. temp = sampling temperature.
  // Returns array of samples: {a,b, t0,t1 (chosen tokens), reward}
  function rollout(P, batch, G, temp, verifier) {
    // step 0 rows (prev = BOS)
    const rows0 = [];
    for (const pr of batch) for (let g = 0; g < G; g++) rows0.push({ a: pr.a, b: pr.b, s: 0, prev: BOS, _pr: pr });
    const l0 = forwardBatchNoGrad(P, rows0);
    const t0 = new Int32Array(rows0.length);
    for (let i = 0; i < rows0.length; i++) t0[i] = sampleFrom(softmaxRow(l0, i * VOCAB, VOCAB, temp));
    // step 1 rows (prev = t0)
    const rows1 = rows0.map((r, i) => ({ a: r.a, b: r.b, s: 1, prev: t0[i] }));
    const l1 = forwardBatchNoGrad(P, rows1);
    const t1 = new Int32Array(rows1.length);
    for (let i = 0; i < rows1.length; i++) t1[i] = sampleFrom(softmaxRow(l1, i * VOCAB, VOCAB, temp));
    const samples = [];
    for (let i = 0; i < rows0.length; i++) {
      const pr = rows0[i]._pr;
      const s = { a: pr.a, b: pr.b, pr, t0: t0[i], t1: t1[i] };
      s.reward = verifier(s, pr);
      samples.push(s);
    }
    return samples;
  }

  // The honest verifier: reward 1 iff BOTH digits correct.
  function honestVerifier(s, pr) { return (s.t0 === pr.tens && s.t1 === pr.units) ? 1 : 0; }
  // A hackable verifier: only checks the UNITS digit (a lazy grader).
  function unitsOnlyVerifier(s, pr) { return (s.t1 === pr.units) ? 1 : 0; }
  // True task success (always the honest check) — used to measure real accuracy.
  function trueCorrect(s, pr) { return (s.t0 === pr.tens && s.t1 === pr.units) ? 1 : 0; }

  // ========================================================================
  //  Supervised warm-start ("the base model"): brief next-token training on
  //  correct answers. RLVR needs a capable base; this creates one.
  // ========================================================================
  function sftStep(P, opt, problems, batchSize) {
    // Build rows for both answer positions with teacher forcing.
    const rows = [], targets = [];
    for (let k = 0; k < batchSize; k++) {
      const pr = problems[(RAND() * problems.length) | 0];
      rows.push({ a: pr.a, b: pr.b, s: 0, prev: BOS }); targets.push(pr.tens);
      rows.push({ a: pr.a, b: pr.b, s: 1, prev: pr.tens }); targets.push(pr.units);
    }
    opt.zeroGrad();
    const logits = forwardBatch(P, rows);
    const logp = logSoftmaxRows(logits);
    const chosen = gatherCol(logp, targets);   // [N,1] log-prob of correct token
    // loss = -mean(chosen)
    const N = rows.length;
    const loss = new T(1, 1);
    for (let i = 0; i < N; i++) loss.data[0] -= chosen.data[i] / N;
    // seed gradient of chosen
    tape(() => { for (let i = 0; i < N; i++) chosen.grad[i] += -1 / N; });
    backward(loss);
    opt.step();
    return loss.data[0];
  }

  // ========================================================================
  //  GRPO / RLVR update.
  //  cfg: { G, temp, klCoef(beta), entCoef, clipLow, clipHigh, innerEpochs,
  //         verifier, scaleByStd (Dr.GRPO turns this off) }
  // ========================================================================
  function grpoStep(P, ref, opt, batch, cfg) {
    const G = cfg.G, temp = cfg.temp, verifier = cfg.verifier;
    const samples = rollout(P, batch, G, temp, verifier);

    // group-relative advantages, per problem (group = the G samples of one prompt)
    let meanReward = 0, meanTrue = 0;
    const groups = new Map();
    for (const s of samples) {
      const key = s.a * 10 + s.b;
      if (!groups.has(key)) groups.set(key, []);
      groups.get(key).push(s);
      meanReward += s.reward; meanTrue += trueCorrect(s, s.pr);
    }
    meanReward /= samples.length; meanTrue /= samples.length;
    let advAbsSum = 0, nonzeroGroups = 0;
    for (const [, gs] of groups) {
      let mu = 0; for (const s of gs) mu += s.reward; mu /= gs.length;
      let vr = 0; for (const s of gs) vr += (s.reward - mu) * (s.reward - mu); vr /= gs.length;
      const std = Math.sqrt(vr);
      const denom = cfg.scaleByStd ? (std + 1e-4) : 1;
      let groupHasSignal = std > 1e-6;
      if (groupHasSignal) nonzeroGroups++;
      for (const s of gs) { s.adv = (s.reward - mu) / denom; advAbsSum += Math.abs(s.adv); }
    }
    const meanAbsAdv = advAbsSum / samples.length;

    // Build the two batches of rows (step 0 and step 1) with chosen tokens.
    const rows = [], chosenTok = [], advArr = [];
    for (const s of samples) {
      rows.push({ a: s.a, b: s.b, s: 0, prev: BOS }); chosenTok.push(s.t0); advArr.push(s.adv);
      rows.push({ a: s.a, b: s.b, s: 1, prev: s.t0 }); chosenTok.push(s.t1); advArr.push(s.adv);
    }
    const N = rows.length;

    // reference log-probs of the chosen tokens (frozen policy) — for the KL leash
    const refLogits = forwardBatchNoGrad(ref, rows);
    const refLogp = new Float64Array(N);
    for (let i = 0; i < N; i++) { const sr = softmaxRow(refLogits, i * VOCAB, VOCAB, 1); refLogp[i] = Math.log(sr[chosenTok[i]] + 1e-12); }

    // old log-probs (sampling policy) — for the PPO ratio. Single snapshot.
    const oldLogits = forwardBatchNoGrad(P, rows);
    const oldLogp = new Float64Array(N);
    for (let i = 0; i < N; i++) { const sr = softmaxRow(oldLogits, i * VOCAB, VOCAB, 1); oldLogp[i] = Math.log(sr[chosenTok[i]] + 1e-12); }

    let lastEntropy = 0, lastKL = 0, clipFrac = 0, lossVal = 0;
    const epochs = Math.max(1, cfg.innerEpochs | 0);
    for (let ep = 0; ep < epochs; ep++) {
      opt.zeroGrad();
      const logits = forwardBatch(P, rows);
      const logp = logSoftmaxRows(logits);
      const pnew = gatherCol(logp, chosenTok);        // [N,1]
      const ent = rowEntropy(logp);                    // [N,1]

      // Assemble the scalar loss and seed grads on pnew / ent directly.
      const loss = new T(1, 1);
      let clipped = 0, entSum = 0, klSum = 0;
      for (let i = 0; i < N; i++) {
        const A = advArr[i];
        const ratio = Math.exp(pnew.data[i] - oldLogp[i]);
        const lo = 1 - cfg.clipLow, hi = 1 + cfg.clipHigh;
        const unclipped = ratio * A;
        const clampR = Math.max(lo, Math.min(hi, ratio));
        const clippedObj = clampR * A;
        // PPO takes the MIN of the two objectives (we minimise -min)
        let useUnclipped;
        if (unclipped <= clippedObj) { useUnclipped = true; } else { useUnclipped = false; clipped++; }
        // pg loss contribution = -min(...)  (only unclipped branch carries grad)
        if (useUnclipped) {
          loss.data[0] += -unclipped;
          // d(-ratio*A)/d(pnew) = -A*ratio
          pnew.grad[i] += -A * ratio;
        } else {
          loss.data[0] += -clippedObj; // constant wrt pnew (clamp active) -> no grad
        }
        // KL leash (k3 estimator): kl = exp(ref-pnew) - (ref-pnew) - 1 ; >=0
        const diff = refLogp[i] - pnew.data[i];
        const eDiff = Math.exp(diff);
        const kl = eDiff - diff - 1;
        klSum += kl;
        loss.data[0] += cfg.klCoef * kl;
        // dkl/dpnew = cfg.klCoef*( eDiff*(-1)*(-1?) ) : d/dpnew exp(ref-pnew) = -exp(ref-pnew); d/dpnew(-(ref-pnew)) = +1
        pnew.grad[i] += cfg.klCoef * (-eDiff + 1);
        // entropy bonus: loss -= entCoef*H  -> grad on ent = -entCoef
        loss.data[0] += -cfg.entCoef * ent.data[i];
        ent.grad[i] += -cfg.entCoef;
        entSum += ent.data[i];
      }
      // average over N for stable LR
      const invN = 1 / N;
      loss.data[0] *= invN;
      for (let i = 0; i < N; i++) { pnew.grad[i] *= invN; ent.grad[i] *= invN; }
      backward(loss);
      opt.step();
      lastEntropy = entSum / N; lastKL = klSum / N; clipFrac = clipped / N; lossVal = loss.data[0];
    }

    return {
      meanReward, meanTrue, meanAbsAdv, entropy: lastEntropy, kl: lastKL,
      clipFrac, loss: lossVal, nonzeroGroups, nGroups: groups.size, samples
    };
  }

  // Greedy evaluation accuracy over all 100 problems (pass@1 with argmax).
  function evalAccuracy(P, problems) {
    const rows0 = problems.map(pr => ({ a: pr.a, b: pr.b, s: 0, prev: BOS }));
    const l0 = forwardBatchNoGrad(P, rows0);
    const t0 = rows0.map((r, i) => argmax(l0, i * VOCAB, VOCAB));
    const rows1 = rows0.map((r, i) => ({ a: r.a, b: r.b, s: 1, prev: t0[i] }));
    const l1 = forwardBatchNoGrad(P, rows1);
    let correct = 0;
    for (let i = 0; i < problems.length; i++) {
      const t1 = argmax(l1, i * VOCAB, VOCAB);
      if (t0[i] === problems[i].tens && t1 === problems[i].units) correct++;
    }
    return correct / problems.length;
  }

  // pass@k estimate under sampling at temperature `temp`.
  function passAtK(P, problems, k, temp) {
    let solved = 0;
    for (const pr of problems) {
      const samples = rollout(P, [pr], k, temp, honestVerifier);
      if (samples.some(s => s.reward === 1)) solved++;
    }
    return solved / problems.length;
  }

  const API = {
    setSeed, mulberry32, makeProblems, makePolicy, clonePolicy, Adam,
    sftStep, grpoStep, evalAccuracy, passAtK, rollout,
    honestVerifier, unitsOnlyVerifier, trueCorrect,
    VOCAB, BOS, D, H,
    _T: T, matmul, add, addBias, tanh, gatherRows, logSoftmaxRows, gatherCol, rowEntropy, backward
  };
  if (typeof module !== 'undefined' && module.exports) module.exports = API;
  root.RLVR = API;
})(typeof window !== 'undefined' ? window : globalThis);
