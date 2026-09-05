/* ============================================================================
 * GRPO-Lab engine.js  —  a dependency-free micro deep-learning + RL stack
 * ----------------------------------------------------------------------------
 * Everything needed to actually TRAIN a tiny transformer policy with
 * Group Relative Policy Optimization (GRPO) on verifiable-reward tasks, in a
 * browser Web Worker or in Node. No tensorflow, no wasm, no CDN. Pure JS +
 * Float32Array. Written to be read: this file is the lab bench.
 *
 * Contents:
 *   1. RNG + math helpers
 *   2. Tensor  — 2-D reverse-mode autodiff (the tape)
 *   3. Adam    — optimizer
 *   4. GPT     — tiny decoder-only transformer policy
 *   5. Environments — Countdown (RLVR) & Arithmetic-CoT, verifiable rewards
 *   6. Rollout — autoregressive sampling with per-token logprobs
 *   7. GRPO    — the training algorithm (group baseline, PPO-clip, KL, entropy)
 * ==========================================================================*/
(function (root) {
  'use strict';

  // Numeric array type. Float32 in the browser (fast, memory-light); tests can
  // switch to Float64 to gradient-check without finite-difference roundoff.
  let ARR = Float32Array;
  function setDtype(t) { ARR = t === 'f64' ? Float64Array : Float32Array; }

  /* ---------------------------------------------------------------- 1. RNG */
  function mulberry32(seed) {
    let a = seed >>> 0;
    return function () {
      a |= 0; a = (a + 0x6D2B79F5) | 0;
      let t = Math.imul(a ^ (a >>> 15), 1 | a);
      t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
      return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
    };
  }
  function makeRNG(seed) {
    const r = mulberry32(seed);
    r.normal = function () {           // Box–Muller
      let u = 0, v = 0;
      while (u === 0) u = r();
      while (v === 0) v = r();
      return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * v);
    };
    r.int = function (n) { return Math.floor(r() * n); };
    r.pick = function (arr) { return arr[r.int(arr.length)]; };
    return r;
  }

  /* -------------------------------------------------- 2. Tensor / autodiff */
  // A Tensor is a dense 2-D matrix [rows, cols] stored row-major in a
  // Float32Array. Ops append a closure to a shared tape; backward() walks it
  // in reverse. Only the handful of ops a tiny GPT needs are implemented, but
  // they are implemented correctly (checked with finite differences).
  let TAPE = [];          // list of backward closures, in forward order
  let RECORD = true;      // when false we run a fast no-grad forward

  function noGrad(fn) {
    const prev = RECORD; RECORD = false;
    try { return fn(); } finally { RECORD = prev; }
  }
  function newTape() { TAPE = []; }
  function backwardTape() { for (let i = TAPE.length - 1; i >= 0; i--) TAPE[i](); }

  class Tensor {
    constructor(rows, cols, data) {
      this.rows = rows; this.cols = cols;
      this.data = data || new ARR(rows * cols);
      this.grad = null;               // lazily allocated when needed
      this.requiresGrad = false;
    }
    static from(rows, cols, arr) { return new Tensor(rows, cols, Float32Array.from(arr)); }
    ensureGrad() { if (!this.grad) this.grad = new ARR(this.rows * this.cols); return this.grad; }
    zeroGrad() { if (this.grad) this.grad.fill(0); }
    param() { this.requiresGrad = true; this.ensureGrad(); return this; }
    clone() { const t = new Tensor(this.rows, this.cols, this.data.slice()); return t; }

    // out = this @ B     [n,k] @ [k,m] -> [n,m]
    matmul(B) {
      const n = this.rows, k = this.cols, m = B.cols;
      const out = new Tensor(n, m);
      const A = this.data, Bd = B.data, O = out.data;
      for (let i = 0; i < n; i++) {
        const ai = i * k, oi = i * m;
        for (let p = 0; p < k; p++) {
          const a = A[ai + p]; if (a === 0) continue;
          const bp = p * m;
          for (let j = 0; j < m; j++) O[oi + j] += a * Bd[bp + j];
        }
      }
      if (RECORD && (this.requiresGrad || B.requiresGrad)) {
        out.requiresGrad = true;
        const self = this;
        TAPE.push(function () {
          const gO = out.grad; if (!gO) return;
          if (self.requiresGrad) {
            const gA = self.ensureGrad();
            for (let i = 0; i < n; i++) {
              const oi = i * m, ai = i * k;
              for (let p = 0; p < k; p++) {
                let s = 0; const bp = p * m;
                for (let j = 0; j < m; j++) s += gO[oi + j] * Bd[bp + j];
                gA[ai + p] += s;
              }
            }
          }
          if (B.requiresGrad) {
            const gB = B.ensureGrad();
            for (let p = 0; p < k; p++) {
              const bp = p * m;
              for (let i = 0; i < n; i++) {
                const a = A[i * k + p]; if (a === 0) continue;
                const oi = i * m;
                for (let j = 0; j < m; j++) gB[bp + j] += a * gO[oi + j];
              }
            }
          }
        });
      }
      return out;
    }

    // add a [1,cols] bias broadcast across rows  (out = this + b)
    addBias(b) {
      const n = this.rows, m = this.cols, out = new Tensor(n, m);
      const A = this.data, B = b.data, O = out.data;
      for (let i = 0; i < n; i++) for (let j = 0; j < m; j++) O[i * m + j] = A[i * m + j] + B[j];
      if (RECORD && (this.requiresGrad || b.requiresGrad)) {
        out.requiresGrad = true;
        const self = this;
        TAPE.push(function () {
          const gO = out.grad; if (!gO) return;
          if (self.requiresGrad) { const gA = self.ensureGrad(); for (let i = 0; i < gO.length; i++) gA[i] += gO[i]; }
          if (b.requiresGrad) { const gB = b.ensureGrad(); for (let i = 0; i < n; i++) for (let j = 0; j < m; j++) gB[j] += gO[i * m + j]; }
        });
      }
      return out;
    }

    // elementwise add, same shape
    add(o) {
      const out = new Tensor(this.rows, this.cols);
      for (let i = 0; i < this.data.length; i++) out.data[i] = this.data[i] + o.data[i];
      if (RECORD && (this.requiresGrad || o.requiresGrad)) {
        out.requiresGrad = true;
        const self = this;
        TAPE.push(function () {
          const gO = out.grad; if (!gO) return;
          if (self.requiresGrad) { const g = self.ensureGrad(); for (let i = 0; i < gO.length; i++) g[i] += gO[i]; }
          if (o.requiresGrad) { const g = o.ensureGrad(); for (let i = 0; i < gO.length; i++) g[i] += gO[i]; }
        });
      }
      return out;
    }

    scale(s) {
      const out = new Tensor(this.rows, this.cols);
      for (let i = 0; i < this.data.length; i++) out.data[i] = this.data[i] * s;
      if (RECORD && this.requiresGrad) {
        out.requiresGrad = true;
        const self = this;
        TAPE.push(function () { const gO = out.grad; if (!gO) return; const g = self.ensureGrad(); for (let i = 0; i < gO.length; i++) g[i] += gO[i] * s; });
      }
      return out;
    }

    // GELU (tanh approx)
    gelu() {
      const out = new Tensor(this.rows, this.cols);
      const A = this.data, O = out.data;
      const c = Math.sqrt(2 / Math.PI);
      for (let i = 0; i < A.length; i++) {
        const x = A[i]; const x3 = x * x * x;
        O[i] = 0.5 * x * (1 + Math.tanh(c * (x + 0.044715 * x3)));
      }
      if (RECORD && this.requiresGrad) {
        out.requiresGrad = true;
        const self = this;
        TAPE.push(function () {
          const gO = out.grad; if (!gO) return; const g = self.ensureGrad();
          for (let i = 0; i < A.length; i++) {
            const x = A[i]; const x3 = x * x * x;
            const t = Math.tanh(c * (x + 0.044715 * x3));
            const sech2 = 1 - t * t;
            const dt = c * (1 + 3 * 0.044715 * x * x);
            const d = 0.5 * (1 + t) + 0.5 * x * sech2 * dt;
            g[i] += gO[i] * d;
          }
        });
      }
      return out;
    }

    // per-row LayerNorm with learnable gain g[1,cols] and bias b[1,cols]
    layerNorm(g, b, eps) {
      eps = eps || 1e-5;
      const n = this.rows, m = this.cols, out = new Tensor(n, m);
      const A = this.data, O = out.data, G = g.data, B = b.data;
      const mean = new ARR(n), inv = new ARR(n), norm = new ARR(n * m);
      for (let i = 0; i < n; i++) {
        let mu = 0; for (let j = 0; j < m; j++) mu += A[i * m + j]; mu /= m;
        let v = 0; for (let j = 0; j < m; j++) { const d = A[i * m + j] - mu; v += d * d; } v /= m;
        const iv = 1 / Math.sqrt(v + eps); mean[i] = mu; inv[i] = iv;
        for (let j = 0; j < m; j++) { const nh = (A[i * m + j] - mu) * iv; norm[i * m + j] = nh; O[i * m + j] = nh * G[j] + B[j]; }
      }
      if (RECORD && (this.requiresGrad || g.requiresGrad || b.requiresGrad)) {
        out.requiresGrad = true;
        const self = this;
        TAPE.push(function () {
          const gO = out.grad; if (!gO) return;
          if (g.requiresGrad) { const gg = g.ensureGrad(); for (let i = 0; i < n; i++) for (let j = 0; j < m; j++) gg[j] += gO[i * m + j] * norm[i * m + j]; }
          if (b.requiresGrad) { const gb = b.ensureGrad(); for (let i = 0; i < n; i++) for (let j = 0; j < m; j++) gb[j] += gO[i * m + j]; }
          if (self.requiresGrad) {
            const gA = self.ensureGrad();
            for (let i = 0; i < n; i++) {
              const iv = inv[i]; let dnormMean = 0, dnormDotNorm = 0;
              for (let j = 0; j < m; j++) { const dn = gO[i * m + j] * G[j]; dnormMean += dn; dnormDotNorm += dn * norm[i * m + j]; }
              dnormMean /= m; dnormDotNorm /= m;
              for (let j = 0; j < m; j++) { const dn = gO[i * m + j] * G[j]; gA[i * m + j] += iv * (dn - dnormMean - norm[i * m + j] * dnormDotNorm); }
            }
          }
        });
      }
      return out;
    }

    // gather rows by index -> [idx.length, cols]; used for embeddings
    gatherRows(idx) {
      const n = idx.length, m = this.cols, out = new Tensor(n, m);
      for (let i = 0; i < n; i++) { const r = idx[i]; for (let j = 0; j < m; j++) out.data[i * m + j] = this.data[r * m + j]; }
      if (RECORD && this.requiresGrad) {
        out.requiresGrad = true;
        const self = this;
        TAPE.push(function () { const gO = out.grad; if (!gO) return; const g = self.ensureGrad(); for (let i = 0; i < n; i++) { const r = idx[i]; for (let j = 0; j < m; j++) g[r * m + j] += gO[i * m + j]; } });
      }
      return out;
    }
  }

  // Numerically-stable row softmax → returns plain arrays (no grad); used at
  // sampling time.  For training we use logSoftmax fused with the loss below.
  function softmaxRow(logits, off, m, temp) {
    let mx = -Infinity; for (let j = 0; j < m; j++) { const v = logits[off + j] / temp; if (v > mx) mx = v; }
    let s = 0; const p = new ARR(m);
    for (let j = 0; j < m; j++) { const e = Math.exp(logits[off + j] / temp - mx); p[j] = e; s += e; }
    for (let j = 0; j < m; j++) p[j] /= s;
    return p;
  }

  /* -------------------------------------------------------------- 3. Adam */
  class Adam {
    constructor(params, lr, b1, b2, eps, wd) {
      this.params = params; this.lr = lr; this.b1 = b1 || 0.9; this.b2 = b2 || 0.999;
      this.eps = eps || 1e-8; this.wd = wd || 0; this.t = 0;
      this.m = params.map(p => new ARR(p.data.length));
      this.v = params.map(p => new ARR(p.data.length));
    }
    zeroGrad() { for (const p of this.params) p.zeroGrad(); }
    step(clipNorm) {
      this.t++;
      const b1 = this.b1, b2 = this.b2;
      const bc1 = 1 - Math.pow(b1, this.t), bc2 = 1 - Math.pow(b2, this.t);
      // optional global grad-norm clip
      if (clipNorm && clipNorm > 0) {
        let tot = 0;
        for (const p of this.params) { const g = p.grad; if (!g) continue; for (let i = 0; i < g.length; i++) tot += g[i] * g[i]; }
        tot = Math.sqrt(tot);
        if (tot > clipNorm) { const s = clipNorm / (tot + 1e-6); for (const p of this.params) { const g = p.grad; if (!g) continue; for (let i = 0; i < g.length; i++) g[i] *= s; } }
      }
      for (let k = 0; k < this.params.length; k++) {
        const p = this.params[k], g = p.grad; if (!g) continue;
        const m = this.m[k], v = this.v[k], d = p.data, lr = this.lr, wd = this.wd;
        for (let i = 0; i < d.length; i++) {
          let gi = g[i]; if (wd) gi += wd * d[i];
          m[i] = b1 * m[i] + (1 - b1) * gi;
          v[i] = b2 * v[i] + (1 - b2) * gi * gi;
          const mh = m[i] / bc1, vh = v[i] / bc2;
          d[i] -= lr * mh / (Math.sqrt(vh) + this.eps);
        }
      }
    }
  }

  /* --------------------------------------------------------------- 4. GPT */
  // Tiny decoder-only transformer. One "sequence" is processed at a time as a
  // [T, d] matrix (batching is done by the trainer looping over sequences and
  // accumulating gradients — keeps the tensor lib clean 2-D).
  class GPT {
    constructor(cfg, rng) {
      this.cfg = cfg;                       // {vocab, dModel, nLayer, nHead, maxLen}
      const { vocab, dModel, nLayer, nHead, maxLen } = cfg;
      this.headDim = dModel / nHead;
      const N = rng || makeRNG(1234);
      const rand = (r, c, scale) => { const t = new Tensor(r, c); for (let i = 0; i < r * c; i++) t.data[i] = N.normal() * scale; return t.param(); };
      const ones = (c) => { const t = new Tensor(1, c); t.data.fill(1); return t.param(); };
      const zeros = (c) => { const t = new Tensor(1, c); return t.param(); };
      const s = 0.02;
      this.wte = rand(vocab, dModel, s);    // token embedding
      this.wpe = rand(maxLen, dModel, s);   // positional embedding
      this.blocks = [];
      for (let l = 0; l < nLayer; l++) {
        this.blocks.push({
          ln1g: ones(dModel), ln1b: zeros(dModel),
          wq: rand(dModel, dModel, s), wk: rand(dModel, dModel, s), wv: rand(dModel, dModel, s), wo: rand(dModel, dModel, s),
          ln2g: ones(dModel), ln2b: zeros(dModel),
          fc: rand(dModel, dModel * 4, s), fcb: zeros(dModel * 4),
          proj: rand(dModel * 4, dModel, s), projb: zeros(dModel),
          bq: zeros(dModel), bk: zeros(dModel), bv: zeros(dModel), bo: zeros(dModel),
        });
      }
      this.lnfg = ones(dModel); this.lnfb = zeros(dModel);
      this.head = rand(dModel, vocab, s);   // unembedding (untied)
    }
    params() {
      const p = [this.wte, this.wpe, this.lnfg, this.lnfb, this.head];
      for (const b of this.blocks) p.push(b.ln1g, b.ln1b, b.wq, b.wk, b.wv, b.wo, b.bq, b.bk, b.bv, b.bo, b.ln2g, b.ln2b, b.fc, b.fcb, b.proj, b.projb);
      return p;
    }
    paramCount() { return this.params().reduce((a, p) => a + p.data.length, 0); }
    // deep copy of weights into a frozen reference model (no grad)
    copyFrom(other) { const ps = this.params(), qs = other.params(); for (let i = 0; i < ps.length; i++) ps[i].data.set(qs[i].data); }
    snapshot() { const g = new GPT(this.cfg, makeRNG(1)); g.copyFrom(this); return g; }

    // Forward: tokens (Int array length T) -> logits Tensor [T, vocab].
    // Causal masked multi-head attention. Records tape unless in noGrad.
    forward(tokens) {
      const T = tokens.length, cfg = this.cfg, d = cfg.dModel, H = cfg.nHead, hd = this.headDim;
      let x = this.wte.gatherRows(tokens);                     // [T,d]
      const posIdx = new Int32Array(T); for (let i = 0; i < T; i++) posIdx[i] = i;
      x = x.add(this.wpe.gatherRows(posIdx));
      for (const b of this.blocks) {
        const h = x.layerNorm(b.ln1g, b.ln1b);
        const q = h.matmul(b.wq).addBias(b.bq);
        const k = h.matmul(b.wk).addBias(b.bk);
        const v = h.matmul(b.wv).addBias(b.bv);
        const attn = this._mha(q, k, v, T, H, hd);            // [T,d]
        const ao = attn.matmul(b.wo).addBias(b.bo);
        x = x.add(ao);
        const h2 = x.layerNorm(b.ln2g, b.ln2b);
        const ff = h2.matmul(b.fc).addBias(b.fcb).gelu().matmul(b.proj).addBias(b.projb);
        x = x.add(ff);
      }
      x = x.layerNorm(this.lnfg, this.lnfb);
      return x.matmul(this.head);                             // [T, vocab]
    }

    // Multi-head causal attention built from the primitive ops so it is fully
    // differentiable through the tape.
    _mha(q, k, v, T, H, hd) {
      const d = H * hd, out = new Tensor(T, d);
      const scale = 1 / Math.sqrt(hd);
      // store per-head softmax probs for backward
      const probsAll = [];
      const Q = q.data, K = k.data, V = v.data, O = out.data;
      for (let h = 0; h < H; h++) {
        const base = h * hd;
        const probs = new ARR(T * T);               // [i,j]
        for (let i = 0; i < T; i++) {
          let mx = -Infinity;
          for (let j = 0; j <= i; j++) { let s = 0; for (let c = 0; c < hd; c++) s += Q[i * d + base + c] * K[j * d + base + c]; s *= scale; probs[i * T + j] = s; if (s > mx) mx = s; }
          let sum = 0;
          for (let j = 0; j <= i; j++) { const e = Math.exp(probs[i * T + j] - mx); probs[i * T + j] = e; sum += e; }
          for (let j = 0; j <= i; j++) probs[i * T + j] /= sum;
          for (let c = 0; c < hd; c++) { let acc = 0; for (let j = 0; j <= i; j++) acc += probs[i * T + j] * V[j * d + base + c]; O[i * d + base + c] = acc; }
        }
        probsAll.push(probs);
      }
      if (RECORD && (q.requiresGrad || k.requiresGrad || v.requiresGrad)) {
        out.requiresGrad = true;
        TAPE.push(function () {
          const gO = out.grad; if (!gO) return;
          const gQ = q.ensureGrad(), gK = k.ensureGrad(), gV = v.ensureGrad();
          for (let h = 0; h < H; h++) {
            const base = h * hd, probs = probsAll[h];
            for (let i = 0; i < T; i++) {
              // dV and dprobs from output
              const dp = new ARR(T);
              for (let j = 0; j <= i; j++) {
                let dpj = 0;
                for (let c = 0; c < hd; c++) { const go = gO[i * d + base + c]; gV[j * d + base + c] += probs[i * T + j] * go; dpj += go * V[j * d + base + c]; }
                dp[j] = dpj;
              }
              // softmax jacobian: ds_j = p_j*(dp_j - sum_k p_k dp_k)
              let dot = 0; for (let j = 0; j <= i; j++) dot += probs[i * T + j] * dp[j];
              for (let j = 0; j <= i; j++) {
                const ds = probs[i * T + j] * (dp[j] - dot) * scale;
                for (let c = 0; c < hd; c++) { gQ[i * d + base + c] += ds * K[j * d + base + c]; gK[j * d + base + c] += ds * Q[i * d + base + c]; }
              }
            }
          }
        });
      }
      return out;
    }
  }

  /* ------------------------------------------------------ 5. Environments */
  // A verifiable-reward environment defines a token vocabulary, a way to sample
  // prompts, an expert demonstration (for optional SFT cold-start), and a
  // deterministic reward() that a machine can check — the essence of RLVR.
  function Tokenizer(tokens) {
    const id = {}; tokens.forEach((t, i) => id[t] = i);
    return {
      tokens, id, size: tokens.length,
      enc: (arr) => arr.map(t => id[t]),
      dec: (ids) => ids.map(i => tokens[i]),
    };
  }

  // ---- Environment A: Arithmetic with answer (dense, cold-start friendly) --
  function ArithmeticEnv(opts) {
    opts = opts || {};
    const maxDigit = opts.maxDigit || 9;         // operands 0..maxDigit
    const toks = ['0','1','2','3','4','5','6','7','8','9','+','=','∎','·','⊘'];
    const tk = Tokenizer(toks);
    const EOS = tk.id['∎'], PAD = tk.id['⊘'], BOS = tk.id['·'], PLUS = tk.id['+'], EQ = tk.id['='];
    const digitId = (d) => d;                     // '0'..'9' map to 0..9
    function samplePrompt(rng) {
      const a = rng.int(maxDigit + 1), b = rng.int(maxDigit + 1);
      return { tokens: [BOS, digitId(a), PLUS, digitId(b), EQ], a, b, answer: a + b };
    }
    function demo(meta) {                          // expert completion (digits + EOS)
      const s = String(meta.answer).split('').map(c => digitId(+c));
      return s.concat([EOS]);
    }
    function reward(meta, comp) {
      // trim at first EOS
      let end = comp.indexOf(EOS); if (end < 0) end = comp.length;
      const body = comp.slice(0, end);
      const t = meta.answer;
      const allDigits = body.length > 0 && body.length <= 2 && body.every(x => x >= 0 && x <= 9);
      const hasEos = comp.indexOf(EOS) >= 0 && comp.indexOf(EOS) <= 2;
      const fmt = (allDigits && hasEos) ? 0.1 : 0;
      let corr = 0, val = null, ok = false;
      if (allDigits) {
        val = parseInt(body.map(x => String(x)).join(''), 10);
        if (val === t) { corr = 1; ok = true; }
        else corr = 0.3 * Math.exp(-Math.abs(val - t) / 4);
      }
      return { reward: fmt + corr, correct: ok, format: fmt, correctness: corr, value: val };
    }
    return {
      name: 'arithmetic', tk, EOS, PAD, BOS, promptLen: 5, maxNew: opts.maxNew || 4,
      samplePrompt, demo, reward,
      describe: (m) => `${m.a} + ${m.b} = ?  (${m.answer})`,
      renderCompletion: (comp) => tk.dec(comp).join('').replace('∎', '⏹'),
    };
  }

  // ---- Environment B: Countdown (the trending RLVR task; hard mode) --------
  function CountdownEnv(opts) {
    opts = opts || {};
    const K = opts.nNumbers || 3;                 // count of source numbers
    const toks = ['0','1','2','3','4','5','6','7','8','9','+','-','*','=','|','∎','·','⊘'];
    const tk = Tokenizer(toks);
    const EOS = tk.id['∎'], PAD = tk.id['⊘'], BOS = tk.id['·'], BAR = tk.id['|'], EQ = tk.id['='];
    const OPS = { '+': tk.id['+'], '-': tk.id['-'], '*': tk.id['*'] };
    const OPCH = { [tk.id['+']]: '+', [tk.id['-']]: '-', [tk.id['*']]: '*' };
    function evalExpr(nums, ops) {                 // left-to-right with * precedence
      // build value with standard precedence over single-digit operands
      let vals = [nums[0]], operators = [];
      for (let i = 0; i < ops.length; i++) {
        const op = ops[i], n = nums[i + 1];
        if (op === '*') vals[vals.length - 1] *= n;
        else { operators.push(op); vals.push(n); }
      }
      let acc = vals[0];
      for (let i = 0; i < operators.length; i++) acc = operators[i] === '+' ? acc + vals[i + 1] : acc - vals[i + 1];
      return acc;
    }
    function samplePrompt(rng) {
      const nums = []; for (let i = 0; i < K; i++) nums.push(1 + rng.int(9));
      const ops = []; for (let i = 0; i < K - 1; i++) ops.push(rng.pick(['+', '-', '*']));
      let target = evalExpr(nums, ops);
      // keep targets in a friendly range; resample sign/magnitude if needed
      if (target < 0) target = Math.abs(target);
      const tdig = String(target).split('').map(c => +c);
      const prompt = [BOS].concat(nums, [EQ], tdig, [BAR]);
      return { tokens: prompt, nums: nums.slice(), target, solution: { nums, ops } };
    }
    function demo(meta) {
      const { nums, ops } = meta.solution; const out = [nums[0]];
      for (let i = 0; i < ops.length; i++) { out.push(OPS[ops[i]]); out.push(nums[i + 1]); }
      out.push(EOS); return out;
    }
    function parse(comp, avail) {                  // returns {ok, value, usedValid}
      let end = comp.indexOf(EOS); if (end < 0) end = comp.length;
      const body = comp.slice(0, end);
      if (body.length === 0) return { ok: false };
      // expect: num (op num)*  with single-digit nums
      const nums = [], ops = []; let expectNum = true;
      const pool = avail.slice();
      for (const t of body) {
        if (expectNum) {
          if (t < 0 || t > 9) return { ok: false };
          const idx = pool.indexOf(t); if (idx < 0) return { ok: false }; // must use available numbers
          pool.splice(idx, 1); nums.push(t); expectNum = false;
        } else {
          if (!(t in OPCH)) return { ok: false };
          ops.push(OPCH[t]); expectNum = true;
        }
      }
      if (expectNum) return { ok: false };         // trailing operator
      return { ok: true, value: evalExpr(nums, ops), n: nums.length };
    }
    function reward(meta, comp) {
      const t = meta.target;
      const p = parse(comp, meta.nums);
      if (!p.ok) return { reward: 0, correct: false, format: 0, correctness: 0, value: null };
      const fmt = 0.1 + 0.05 * (p.n - 1);          // reward for a valid, longer expression
      let corr, ok = false;
      if (p.value === t) { corr = 1; ok = true; }
      else corr = 0.5 * Math.exp(-Math.abs(p.value - t) / 5);
      return { reward: Math.min(1, fmt) * 0.5 + corr, correct: ok, format: Math.min(1, fmt), correctness: corr, value: p.value };
    }
    return {
      name: 'countdown', tk, EOS, PAD, BOS, maxNew: opts.maxNew || 7,
      samplePrompt, demo, reward,
      describe: (m) => `use ${m.nums.join(', ')} → ${m.target}`,
      renderCompletion: (comp) => tk.dec(comp).join('').replace('∎', '⏹'),
    };
  }

  const ENVS = { arithmetic: ArithmeticEnv, countdown: CountdownEnv };

  /* ----------------------------------------------------------- 6. Rollout */
  // Autoregressively sample one completion, recording the per-token log-prob
  // under the (temperature-scaled) sampling policy — this is π_old in GRPO.
  function sampleCompletion(model, promptTokens, env, temp, rng, greedy) {
    const seq = promptTokens.slice();
    const genTokens = [], oldLogp = [];
    for (let s = 0; s < env.maxNew; s++) {
      const logits = noGrad(() => model.forward(seq));
      const V = logits.cols, off = (seq.length - 1) * V;
      const p = softmaxRow(logits.data, off, V, temp);
      let a;
      if (greedy) { a = 0; for (let j = 1; j < V; j++) if (p[j] > p[a]) a = j; }
      else { let r = rng(), c = 0; a = V - 1; for (let j = 0; j < V; j++) { c += p[j]; if (r <= c) { a = j; break; } } }
      genTokens.push(a); oldLogp.push(Math.log(p[a] + 1e-12));
      seq.push(a);
      if (a === env.EOS) break;
    }
    return { tokens: genTokens, oldLogp, fullSeq: seq, promptLen: promptTokens.length };
  }

  /* -------------------------------------------------------------- 7. GRPO */
  // One GRPO update. Returns rich diagnostics for the dashboard.
  function grpoStep(model, refModel, opt, env, cfg, rng) {
    const {
      nPrompts, groupSize, temp, klCoef, clipEps, entCoef, innerEpochs,
      gradClip, lengthNorm, klMode, // klMode: 'k3' | 'none'
    } = cfg;

    // ---- 1. Roll out groups -------------------------------------------------
    const groups = [];
    let sumLen = 0, nComp = 0, sumReward = 0, sumCorrect = 0, sumFmt = 0, sumCorrPart = 0;
    const rewardSpread = [];
    for (let g = 0; g < nPrompts; g++) {
      const meta = env.samplePrompt(rng);
      const comps = [];
      const rewards = [];
      for (let i = 0; i < groupSize; i++) {
        const roll = sampleCompletion(model, meta.tokens, env, temp, rng, false);
        const rw = env.reward(meta, roll.tokens);
        // reward weighting lets you starve a component (e.g. wc=0) and watch
        // the policy hack the surviving term — a live reward-hacking demo.
        if (cfg.rw) rw.reward = cfg.rw.f * rw.format + cfg.rw.c * rw.correctness;
        comps.push({ roll, rw });
        rewards.push(rw.reward);
        sumLen += roll.tokens.length; nComp++;
        sumReward += rw.reward; sumCorrect += rw.correct ? 1 : 0; sumFmt += rw.format; sumCorrPart += rw.correctness;
      }
      // group-relative advantage (the GRPO baseline: no value network)
      const mean = rewards.reduce((a, b) => a + b, 0) / rewards.length;
      let vv = 0; for (const r of rewards) vv += (r - mean) * (r - mean); vv /= rewards.length;
      const std = Math.sqrt(vv);
      rewardSpread.push(std);
      const adv = rewards.map(r => (r - mean) / (std + 1e-4));
      comps.forEach((c, i) => c.adv = adv[i]);
      groups.push({ meta, comps });
    }

    // ---- 2. Reference log-probs (frozen π_ref), computed once --------------
    for (const grp of groups) for (const c of grp.comps) {
      const seq = c.roll.fullSeq, P = c.roll.promptLen, C = c.roll.tokens.length;
      const refLogp = new Float64Array(C);
      noGrad(() => {
        const logits = refModel.forward(seq);
        const V = logits.cols;
        for (let s = 0; s < C; s++) {
          const pos = P + s - 1, a = seq[P + s];
          const pr = softmaxRow(logits.data, pos * V, V, temp);
          refLogp[s] = Math.log(pr[a] + 1e-12);
        }
      });
      c.refLogp = refLogp;
    }

    // ---- 3. Optimize: PPO-clip surrogate + KL + entropy, over inner epochs -
    let lastObj = 0, lastKL = 0, lastEnt = 0, clipFrac = 0, clipCount = 0, tokCount = 0;
    for (let ep = 0; ep < innerEpochs; ep++) {
      opt.zeroGrad();
      let epObj = 0, epKL = 0, epEnt = 0; tokCount = 0; clipCount = 0;
      // total token count for normalization
      let Ntot = 0; for (const grp of groups) for (const c of grp.comps) Ntot += c.roll.tokens.length;
      if (Ntot === 0) Ntot = 1;
      for (const grp of groups) {
        for (const c of grp.comps) {
          const seq = c.roll.fullSeq, P = c.roll.promptLen, C = c.roll.tokens.length;
          if (C === 0) continue;
          const A = c.adv, old = c.roll.oldLogp, ref = c.refLogp;
          const norm = lengthNorm ? (1 / (C * groups.length * grp.comps.length)) : (1 / Ntot);
          newTape();
          const logits = model.forward(seq);       // with grad
          const V = logits.cols;
          const gL = logits.ensureGrad();
          for (let s = 0; s < C; s++) {
            const pos = P + s - 1, a = seq[P + s], base = pos * V;
            // policy probs at temperature
            const pv = softmaxRow(logits.data, base, V, temp);
            const curLogp = Math.log(pv[a] + 1e-12);
            const ratio = Math.exp(curLogp - old[s]);
            // PPO-clip gradient coefficient on cur_logp
            const active = A >= 0 ? (ratio <= 1 + clipEps) : (ratio >= 1 - clipEps);
            if (!active) clipCount++;
            const gSurr = active ? A * ratio : 0;
            // KL (k3 estimator) penalty: kl = exp(d) - d - 1, d = ref - cur
            let gKL = 0, klVal = 0;
            if (klMode !== 'none' && klCoef > 0) {
              const d = ref[s] - curLogp;
              klVal = Math.exp(d) - d - 1;
              gKL = klCoef * (Math.exp(d) - 1);     // d(-kl*coef)/dcur = coef*(exp(d)-1)
            }
            // entropy of pv
            let H = 0; for (let j = 0; j < V; j++) { const pj = pv[j]; if (pj > 1e-12) H -= pj * Math.log(pj); }
            // assemble dObjective/dz  (z = logits/temp)
            const gLin = gSurr + gKL;                // multiplies (δ_ja - p_j)
            for (let j = 0; j < V; j++) {
              const pj = pv[j];
              let dz = gLin * ((j === a ? 1 : 0) - pj);
              // entropy term: +entCoef * dH/dz = entCoef * (-p_j (log p_j + H))
              dz += entCoef * (-pj * ((pj > 1e-12 ? Math.log(pj) : 0) + H));
              // minimize loss = -objective, and dz/dlogit = 1/temp
              gL[base + j] += -(norm) * dz / temp;
            }
            epObj += norm * (gSurr !== 0 ? Math.min(ratio * A, (A >= 0 ? 1 + clipEps : 1 - clipEps) * A) : Math.min(ratio * A, ratio * A));
            epKL += norm * klVal; epEnt += norm * H; tokCount++;
          }
          backwardTape();
        }
      }
      opt.step(gradClip);
      lastObj = epObj; lastKL = epKL; lastEnt = epEnt;
      clipFrac = tokCount ? clipCount / tokCount : 0;
    }

    return {
      meanReward: sumReward / Math.max(1, nComp),
      accuracy: sumCorrect / Math.max(1, nComp),
      meanFormat: sumFmt / Math.max(1, nComp),
      meanCorrectness: sumCorrPart / Math.max(1, nComp),
      meanLen: sumLen / Math.max(1, nComp),
      kl: lastKL, entropy: lastEnt, objective: lastObj, clipFrac,
      rewardStd: rewardSpread.reduce((a, b) => a + b, 0) / Math.max(1, rewardSpread.length),
      groups, // for inspector
    };
  }

  // Supervised (SFT) cold-start: teach format via next-token prediction on demos.
  function sftStep(model, opt, env, cfg, rng) {
    opt.zeroGrad();
    let loss = 0, ntok = 0;
    const n = cfg.nPrompts;
    let Ntot = 0; const items = [];
    for (let g = 0; g < n; g++) {
      const meta = env.samplePrompt(rng);
      const comp = env.demo(meta);
      const seq = meta.tokens.concat(comp);
      items.push({ seq, P: meta.tokens.length, C: comp.length });
      Ntot += comp.length;
    }
    if (Ntot === 0) Ntot = 1;
    for (const it of items) {
      const { seq, P, C } = it;
      newTape();
      const logits = model.forward(seq);
      const V = logits.cols, gL = logits.ensureGrad();
      for (let s = 0; s < C; s++) {
        const pos = P + s - 1, a = seq[P + s], base = pos * V;
        let mx = -Infinity; for (let j = 0; j < V; j++) mx = Math.max(mx, logits.data[base + j]);
        let sum = 0; for (let j = 0; j < V; j++) sum += Math.exp(logits.data[base + j] - mx);
        const lse = mx + Math.log(sum);
        loss += -(logits.data[base + a] - lse); ntok++;
        for (let j = 0; j < V; j++) { const p = Math.exp(logits.data[base + j] - lse); gL[base + j] += (p - (j === a ? 1 : 0)) / Ntot; }
      }
      backwardTape();
    }
    opt.step(cfg.gradClip);
    return { loss: loss / Math.max(1, ntok) };
  }

  // Deterministic (greedy) evaluation accuracy over a fresh prompt set.
  function evaluate(model, env, nEval, temp, seed) {
    const rng = makeRNG(seed || 999);
    let correct = 0, fmt = 0; const samples = [];
    for (let i = 0; i < nEval; i++) {
      const meta = env.samplePrompt(rng);
      const roll = sampleCompletion(model, meta.tokens, env, temp, rng, true);
      const rw = env.reward(meta, roll.tokens);
      if (rw.correct) correct++; if (rw.format > 0) fmt++;
      if (samples.length < 8) samples.push({ prompt: env.describe(meta), out: env.renderCompletion(roll.tokens), correct: rw.correct });
    }
    return { accuracy: correct / nEval, formatRate: fmt / nEval, samples };
  }

  root.GRPO_ENGINE = {
    makeRNG, Tensor, Adam, GPT, noGrad, newTape, backwardTape, softmaxRow, setDtype,
    Tokenizer, ArithmeticEnv, CountdownEnv, ENVS, sampleCompletion, grpoStep, sftStep, evaluate,
  };
  root.GRPO_ENGINE.setDtype = setDtype;
  if (typeof module !== 'undefined' && module.exports) module.exports = root.GRPO_ENGINE;
})(typeof self !== 'undefined' ? self : globalThis);
