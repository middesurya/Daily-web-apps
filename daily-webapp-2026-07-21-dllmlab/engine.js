/* ============================================================================
   dLLMLab core engine — a compact reverse-mode autodiff over 2D matrices, a
   bidirectional (mask-and-predict) diffusion transformer, an autoregressive
   twin, and the discrete-diffusion training + sampling loops.

   Zero dependencies. Runs identically in Node (for verification) and the
   browser (inlined into index.html). All math is hand-written Float64.
   ============================================================================ */
(function (global) {
  'use strict';

  // ---- RNG (seedable, deterministic) ---------------------------------------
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
  function randn() { // Box-Muller
    let u = 0, v = 0;
    while (u === 0) u = RAND();
    while (v === 0) v = RAND();
    return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * v);
  }
  function randint(n) { return Math.floor(RAND() * n); }

  // ---- Tensor (2D matrix autodiff node) ------------------------------------
  // t.data / t.grad are Float64Array of length r*c, row-major.
  let TAPE = null; // when non-null, ops push their backward closures
  class T {
    constructor(r, c, data) {
      this.r = r; this.c = c;
      this.data = data || new Float64Array(r * c);
      this.grad = new Float64Array(r * c);
    }
    static zeros(r, c) { return new T(r, c); }
    static randn(r, c, scale) {
      const t = new T(r, c); scale = scale == null ? 1 : scale;
      for (let i = 0; i < r * c; i++) t.data[i] = randn() * scale;
      return t;
    }
    zeroGrad() { this.grad.fill(0); }
  }

  // Every op records a backward closure onto TAPE (if recording).
  function record(fn) { if (TAPE) TAPE.push(fn); }

  // out = A @ B   (A:[r,k], B:[k,c])
  function matmul(A, B) {
    const r = A.r, k = A.c, c = B.c;
    const out = new T(r, c);
    const ad = A.data, bd = B.data, od = out.data;
    for (let i = 0; i < r; i++) {
      for (let p = 0; p < k; p++) {
        const a = ad[i * k + p];
        if (a === 0) continue;
        const bo = p * c, oo = i * c;
        for (let j = 0; j < c; j++) od[oo + j] += a * bd[bo + j];
      }
    }
    record(function () {
      const og = out.grad, ag = A.grad, bg = B.grad, adl = A.data, bdl = B.data;
      for (let i = 0; i < r; i++) {
        for (let p = 0; p < k; p++) {
          let s = 0; const oo = i * c, bo = p * c;
          for (let j = 0; j < c; j++) s += og[oo + j] * bdl[bo + j];
          ag[i * k + p] += s;
        }
      }
      for (let p = 0; p < k; p++) {
        for (let j = 0; j < c; j++) {
          let s = 0;
          for (let i = 0; i < r; i++) s += adl[i * k + p] * og[i * c + j];
          bg[p * c + j] += s;
        }
      }
    });
    return out;
  }

  // out = A + b  where b is a [1,c] bias row broadcast over rows
  function addRow(A, b) {
    const r = A.r, c = A.c; const out = new T(r, c);
    for (let i = 0; i < r; i++) for (let j = 0; j < c; j++) out.data[i * c + j] = A.data[i * c + j] + b.data[j];
    record(function () {
      for (let i = 0; i < r; i++) for (let j = 0; j < c; j++) {
        A.grad[i * c + j] += out.grad[i * c + j];
        b.grad[j] += out.grad[i * c + j];
      }
    });
    return out;
  }

  // elementwise add (same shape) — residual connections
  function add(A, B) {
    const n = A.r * A.c; const out = new T(A.r, A.c);
    for (let i = 0; i < n; i++) out.data[i] = A.data[i] + B.data[i];
    record(function () {
      for (let i = 0; i < n; i++) { A.grad[i] += out.grad[i]; B.grad[i] += out.grad[i]; }
    });
    return out;
  }

  function scale(A, s) {
    const n = A.r * A.c; const out = new T(A.r, A.c);
    for (let i = 0; i < n; i++) out.data[i] = A.data[i] * s;
    record(function () { for (let i = 0; i < n; i++) A.grad[i] += out.grad[i] * s; });
    return out;
  }

  // GELU (tanh approximation)
  function gelu(A) {
    const n = A.r * A.c; const out = new T(A.r, A.c);
    const k = Math.sqrt(2 / Math.PI);
    for (let i = 0; i < n; i++) {
      const x = A.data[i];
      out.data[i] = 0.5 * x * (1 + Math.tanh(k * (x + 0.044715 * x * x * x)));
    }
    record(function () {
      for (let i = 0; i < n; i++) {
        const x = A.data[i];
        const x3 = x * x * x;
        const inner = k * (x + 0.044715 * x3);
        const th = Math.tanh(inner);
        const sech2 = 1 - th * th;
        const dinner = k * (1 + 3 * 0.044715 * x * x);
        const dydx = 0.5 * (1 + th) + 0.5 * x * sech2 * dinner;
        A.grad[i] += out.grad[i] * dydx;
      }
    });
    return out;
  }

  // LayerNorm over each row, with gain g:[1,c] and bias b:[1,c]
  function layernorm(A, g, b) {
    const r = A.r, c = A.c; const out = new T(r, c);
    const eps = 1e-5;
    const mean = new Float64Array(r), inv = new Float64Array(r);
    const norm = new Float64Array(r * c);
    for (let i = 0; i < r; i++) {
      let m = 0; for (let j = 0; j < c; j++) m += A.data[i * c + j]; m /= c;
      let v = 0; for (let j = 0; j < c; j++) { const d = A.data[i * c + j] - m; v += d * d; } v /= c;
      const iv = 1 / Math.sqrt(v + eps);
      mean[i] = m; inv[i] = iv;
      for (let j = 0; j < c; j++) { const nx = (A.data[i * c + j] - m) * iv; norm[i * c + j] = nx; out.data[i * c + j] = nx * g.data[j] + b.data[j]; }
    }
    record(function () {
      for (let i = 0; i < r; i++) {
        const iv = inv[i];
        // grad wrt normalized
        const dn = new Float64Array(c);
        let dnorm_sum = 0, dnorm_dot = 0;
        for (let j = 0; j < c; j++) {
          const go = out.grad[i * c + j];
          g.grad[j] += go * norm[i * c + j];
          b.grad[j] += go;
          const d = go * g.data[j];
          dn[j] = d; dnorm_sum += d; dnorm_dot += d * norm[i * c + j];
        }
        for (let j = 0; j < c; j++) {
          A.grad[i * c + j] += iv * (dn[j] - dnorm_sum / c - norm[i * c + j] * dnorm_dot / c);
        }
      }
    });
    return out;
  }

  // Softmax over each row (used for attention). Returns probs.
  function softmaxRows(A) {
    const r = A.r, c = A.c; const out = new T(r, c);
    for (let i = 0; i < r; i++) {
      let mx = -Infinity; for (let j = 0; j < c; j++) mx = Math.max(mx, A.data[i * c + j]);
      let s = 0; for (let j = 0; j < c; j++) { const e = Math.exp(A.data[i * c + j] - mx); out.data[i * c + j] = e; s += e; }
      for (let j = 0; j < c; j++) out.data[i * c + j] /= s;
    }
    record(function () {
      for (let i = 0; i < r; i++) {
        let dot = 0; for (let j = 0; j < c; j++) dot += out.grad[i * c + j] * out.data[i * c + j];
        for (let j = 0; j < c; j++) A.grad[i * c + j] += out.data[i * c + j] * (out.grad[i * c + j] - dot);
      }
    });
    return out;
  }

  // Gather embedding rows: idx:int[] length L -> [L, d], from table W:[V,d]
  function gather(W, idx) {
    const L = idx.length, d = W.c; const out = new T(L, d);
    for (let i = 0; i < L; i++) { const t = idx[i]; for (let j = 0; j < d; j++) out.data[i * d + j] = W.data[t * d + j]; }
    record(function () {
      for (let i = 0; i < L; i++) { const t = idx[i]; for (let j = 0; j < d; j++) W.grad[t * d + j] += out.grad[i * d + j]; }
    });
    return out;
  }

  // Apply causal mask (for AR twin): scores[i][j] = -inf if j>i, in place-ish on a fresh tensor
  function causalMask(A) {
    const r = A.r, c = A.c; const out = new T(r, c);
    for (let i = 0; i < r; i++) for (let j = 0; j < c; j++) out.data[i * c + j] = (j > i) ? -1e9 : A.data[i * c + j];
    record(function () {
      for (let i = 0; i < r; i++) for (let j = 0; j < c; j++) if (j <= i) A.grad[i * c + j] += out.grad[i * c + j];
    });
    return out;
  }

  // Cross-entropy over logits rows [L,V] at a set of active positions vs targets.
  // Returns {loss, probs(Float64Array L*V)} and records grad only at active rows.
  function crossEntropyMasked(logits, targets, active) {
    const L = logits.r, V = logits.c;
    const probs = new Float64Array(L * V);
    let loss = 0, count = 0;
    for (let i = 0; i < L; i++) {
      let mx = -Infinity; for (let j = 0; j < V; j++) mx = Math.max(mx, logits.data[i * V + j]);
      let s = 0; for (let j = 0; j < V; j++) { const e = Math.exp(logits.data[i * V + j] - mx); probs[i * V + j] = e; s += e; }
      for (let j = 0; j < V; j++) probs[i * V + j] /= s;
      if (active[i]) { loss += -Math.log(probs[i * V + targets[i]] + 1e-12); count++; }
    }
    loss /= Math.max(1, count);
    record(function () {
      const scaleF = 1 / Math.max(1, count);
      for (let i = 0; i < L; i++) {
        if (!active[i]) continue;
        for (let j = 0; j < V; j++) {
          logits.grad[i * V + j] += (probs[i * V + j] - (j === targets[i] ? 1 : 0)) * scaleF;
        }
      }
    });
    return { loss: loss, probs: probs, count: count };
  }

  // Run the recorded tape backward from a scalar-seeded output.
  function backward(tape) { for (let i = tape.length - 1; i >= 0; i--) tape[i](); }

  // ---- Model ---------------------------------------------------------------
  // A tiny bidirectional transformer for masked-diffusion, with an optional
  // causal flag turning it into an autoregressive twin (same code path).
  class Model {
    constructor(cfg) {
      this.cfg = cfg;
      const V = cfg.vocab, d = cfg.dim, L = cfg.seqLen, nl = cfg.layers, hid = cfg.hidden;
      const es = 0.08;                 // embedding init
      const xd = 1 / Math.sqrt(d);     // Xavier-scale for d->d projections
      const xh = 1 / Math.sqrt(hid);   // Xavier-scale for hid->d
      this.p = {};
      const P = this.p;
      P.emb = T.randn(V, d, es);
      P.pos = T.randn(L, d, es);
      this.layers = [];
      for (let l = 0; l < nl; l++) {
        this.layers.push({
          ln1g: ones(1, d), ln1b: T.zeros(1, d),
          Wq: T.randn(d, d, xd), Wk: T.randn(d, d, xd), Wv: T.randn(d, d, xd), Wo: T.randn(d, d, xd),
          ln2g: ones(1, d), ln2b: T.zeros(1, d),
          W1: T.randn(d, hid, xd), b1: T.zeros(1, hid), W2: T.randn(hid, d, xh), b2: T.zeros(1, d)
        });
      }
      this.lnfg = ones(1, d); this.lnfb = T.zeros(1, d);
      this.head = T.randn(d, V, xd); // untied output head
    }
    params() {
      const out = [this.p.emb, this.p.pos, this.lnfg, this.lnfb, this.head];
      for (const L of this.layers) {
        out.push(L.ln1g, L.ln1b, L.Wq, L.Wk, L.Wv, L.Wo, L.ln2g, L.ln2b, L.W1, L.b1, L.W2, L.b2);
      }
      return out;
    }
    // forward: tokens int[] length L -> logits T[L,V]. causal toggles AR mode.
    forward(tokens, causal) {
      const cfg = this.cfg, d = cfg.dim, L = tokens.length;
      let x = add(gather(this.p.emb, tokens), sliceRows(this.p.pos, L));
      const scaleAttn = 1 / Math.sqrt(d);
      for (const lyr of this.layers) {
        const h = layernorm(x, lyr.ln1g, lyr.ln1b);
        const Q = matmul(h, lyr.Wq), K = matmul(h, lyr.Wk), Vv = matmul(h, lyr.Wv);
        let scores = scale(matmul(Q, transpose(K)), scaleAttn);
        if (causal) scores = causalMask(scores);
        const att = softmaxRows(scores);
        const ctx = matmul(att, Vv);
        const attnOut = matmul(ctx, lyr.Wo);
        x = add(x, attnOut);
        const h2 = layernorm(x, lyr.ln2g, lyr.ln2b);
        const ff = matmul(gelu(addRow(matmul(h2, lyr.W1), lyr.b1)), lyr.W2);
        x = add(x, addRow(ff, lyr.b2));
      }
      x = layernorm(x, this.lnfg, this.lnfb);
      return matmul(x, this.head);
    }
  }

  function ones(r, c) { const t = new T(r, c); t.data.fill(1); return t; }
  function sliceRows(A, L) { // first L rows of A, differentiable
    const out = new T(L, A.c);
    for (let i = 0; i < L * A.c; i++) out.data[i] = A.data[i];
    record(function () { for (let i = 0; i < L * A.c; i++) A.grad[i] += out.grad[i]; });
    return out;
  }
  function transpose(A) {
    const r = A.r, c = A.c; const out = new T(c, r);
    for (let i = 0; i < r; i++) for (let j = 0; j < c; j++) out.data[j * r + i] = A.data[i * c + j];
    record(function () { for (let i = 0; i < r; i++) for (let j = 0; j < c; j++) A.grad[i * c + j] += out.grad[j * r + i]; });
    return out;
  }

  // ---- Adam optimizer ------------------------------------------------------
  class Adam {
    constructor(params, lr) {
      this.params = params; this.lr = lr || 0.01; this.b1 = 0.9; this.b2 = 0.999; this.eps = 1e-8; this.t = 0;
      this.m = params.map(p => new Float64Array(p.data.length));
      this.v = params.map(p => new Float64Array(p.data.length));
    }
    step() {
      this.t++;
      const b1 = this.b1, b2 = this.b2, lr = this.lr, eps = this.eps;
      const c1 = 1 - Math.pow(b1, this.t), c2 = 1 - Math.pow(b2, this.t);
      for (let pi = 0; pi < this.params.length; pi++) {
        const p = this.params[pi], m = this.m[pi], v = this.v[pi];
        for (let i = 0; i < p.data.length; i++) {
          const g = p.grad[i];
          m[i] = b1 * m[i] + (1 - b1) * g;
          v[i] = b2 * v[i] + (1 - b2) * g * g;
          const mh = m[i] / c1, vh = v[i] / c2;
          p.data[i] -= lr * mh / (Math.sqrt(vh) + eps);
        }
      }
    }
    zeroGrad() { for (const p of this.params) p.grad.fill(0); }
  }

  // ==========================================================================
  //  Discrete-diffusion training. The data format is generic: a `batch` is an
  //  array of int[] token sequences and `vocab` only needs a `.MASK` id — the
  //  grammar/language itself lives in lang.js, keeping the engine task-agnostic.
  // ==========================================================================

  // Masked-diffusion training step (absorbing-state / LLaDA objective): for each
  // sequence sample a mask ratio t~U(0.15,1], mask each position independently
  // with prob t, and train the network to predict the originals at masked spots.
  function trainStep(model, opt, batch, vocab) {
    TAPE = []; let total = 0, nTok = 0;
    const grads = model.params(); for (const p of grads) p.grad.fill(0);
    for (const seq of batch) {
      const L = seq.length;
      const t = 0.15 + RAND() * 0.85; // avoid all-clean
      const inp = seq.slice(); const active = new Array(L).fill(false);
      let anyMask = false;
      for (let i = 0; i < L; i++) { if (RAND() < t) { inp[i] = vocab.MASK; active[i] = true; anyMask = true; } }
      if (!anyMask) { const j = randint(L); inp[j] = vocab.MASK; active[j] = true; }
      const logits = model.forward(inp, false);
      const ce = crossEntropyMasked(logits, seq, active);
      total += ce.loss * ce.count; nTok += ce.count;
    }
    backward(TAPE); TAPE = null;
    // average gradient over sequences already handled per-seq; scale by 1/batch
    const invB = 1 / batch.length;
    for (const p of grads) for (let i = 0; i < p.grad.length; i++) p.grad[i] *= invB;
    opt.step();
    return total / Math.max(1, nTok);
  }

  // ---- Inference: single forward probs (no grad) ---------------------------
  function forwardProbs(model, tokens, causal) {
    TAPE = null; // no recording
    const logits = model.forward(tokens, causal);
    const L = logits.r, V = logits.c; const probs = new Float64Array(L * V);
    for (let i = 0; i < L; i++) {
      let mx = -Infinity; for (let j = 0; j < V; j++) mx = Math.max(mx, logits.data[i * V + j]);
      let s = 0; for (let j = 0; j < V; j++) { const e = Math.exp(logits.data[i * V + j] - mx); probs[i * V + j] = e; s += e; }
      for (let j = 0; j < V; j++) probs[i * V + j] /= s;
    }
    return { probs: probs, V: V, L: L };
  }
  function argmaxRow(probs, i, V) {
    let bi = 0, bv = -Infinity; for (let j = 0; j < V; j++) if (probs[i * V + j] > bv) { bv = probs[i * V + j]; bi = j; }
    return { idx: bi, p: bv };
  }
  // Temperature sample a token from row i of a probs matrix. temp<=0 -> argmax.
  // `ban` optionally forbids a token id (e.g., MASK). Returns {idx, p} where p is
  // the *model* probability of the chosen token (used as commit confidence).
  function sampleRow(probs, i, V, temp, ban) {
    if (!temp || temp <= 1e-6) {
      let bi = 0, bv = -Infinity;
      for (let j = 0; j < V; j++) { if (j === ban) continue; if (probs[i * V + j] > bv) { bv = probs[i * V + j]; bi = j; } }
      return { idx: bi, p: bv };
    }
    // re-temper: p^(1/temp), renormalize
    let s = 0; const w = new Float64Array(V);
    for (let j = 0; j < V; j++) { if (j === ban) { w[j] = 0; continue; } const v = Math.pow(Math.max(1e-12, probs[i * V + j]), 1 / temp); w[j] = v; s += v; }
    let r = RAND() * s, acc = 0, pick = 0;
    for (let j = 0; j < V; j++) { acc += w[j]; if (r <= acc) { pick = j; break; } pick = j; }
    return { idx: pick, p: probs[i * V + pick] };
  }

  // ---- Diffusion sampling with confidence-based parallel unmasking ---------
  // Returns a trace of steps: each step lists which positions were committed,
  // the full token state, and per-position confidence. `steps` = number of
  // denoising iterations; `fixed` = map of position->token to keep (inpainting).
  function diffusionSample(model, vocab, opts) {
    opts = opts || {};
    const L = vocab.seqLen;
    const steps = opts.steps || L;
    const fixed = opts.fixed || {};
    const temp = opts.temp != null ? opts.temp : 0;
    const banMask = opts.banMask != null ? opts.banMask : vocab.MASK;
    let state = new Array(L);
    for (let i = 0; i < L; i++) state[i] = (i in fixed) ? fixed[i] : vocab.MASK;
    const isMasked = i => state[i] === vocab.MASK;
    const trace = [];
    let maskedCount = state.filter((v) => v === vocab.MASK).length;
    for (let step = 0; step < steps; step++) {
      const remaining = state.map((v, i) => i).filter(i => isMasked(i));
      if (remaining.length === 0) break;
      const fp = forwardProbs(model, state, false);
      // how many to commit this step (linear schedule to empty by last step)
      const stepsLeft = steps - step;
      let k = Math.max(1, Math.ceil(remaining.length / stepsLeft));
      // score each masked position: sample a token (temperature) and use the
      // model's probability of that token as the commit confidence.
      const scored = remaining.map(i => { const a = sampleRow(fp.probs, i, fp.V, temp, banMask); return { i: i, tok: a.idx, conf: a.p }; });
      scored.sort((x, y) => y.conf - x.conf);
      const commit = scored.slice(0, k);
      const committed = [];
      const newState = state.slice();
      for (const cell of commit) { newState[cell.i] = cell.tok; committed.push({ pos: cell.i, tok: cell.tok, conf: cell.conf }); }
      state = newState;
      const confMap = {}; for (const s of scored) confMap[s.i] = s.conf;
      trace.push({ step: step, state: state.slice(), committed: committed, conf: confMap, remaining: remaining.slice() });
    }
    return { state: state, trace: trace };
  }

  // Deterministic single-example loss + populated grads (for gradient checking).
  function debugLossGrad(model, inp, targets, active) {
    TAPE = [];
    for (const p of model.params()) p.grad.fill(0);
    const logits = model.forward(inp, false);
    const ce = crossEntropyMasked(logits, targets, active);
    backward(TAPE); TAPE = null;
    return ce.loss;
  }
  function noGradLoss(model, inp, targets, active) {
    const fp = forwardProbs(model, inp, false);
    let l = 0, n = 0;
    for (let i = 0; i < fp.L; i++) if (active[i]) { l += -Math.log(fp.probs[i * fp.V + targets[i]] + 1e-12); n++; }
    return l / Math.max(1, n);
  }

  const API = {
    T, Model, Adam, mulberry32, setSeed, randn, randint, debugLossGrad, noGradLoss,
    trainStep, forwardProbs, argmaxRow, sampleRow, diffusionSample,
    _internals: { matmul, add, addRow, gelu, layernorm, softmaxRows }
  };
  if (typeof module !== 'undefined' && module.exports) module.exports = API;
  global.DLLM = API;
})(typeof window !== 'undefined' ? window : globalThis);
