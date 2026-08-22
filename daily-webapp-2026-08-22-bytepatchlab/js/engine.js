/* engine.js — REAL byte-level entropy models, trained in-browser, no libraries.
 *
 * The Byte Latent Transformer (Pagnoni et al., Meta FAIR, arXiv:2412.09871)
 * uses a small byte-level language model to estimate next-byte entropy H(x_t),
 * then places patch boundaries where entropy is high. This file implements two
 * genuine entropy models so the rest of the lab runs on real predictions:
 *
 *   1) NGramModel  — order-k byte n-gram with linear interpolation (Jelinek-
 *      Mercer style backoff). Counts are real; entropy is the true model
 *      cross-entropy. Trains instantly, always available.
 *
 *   2) NeuralByteLM — a tiny neural next-byte predictor: byte-embedding of a
 *      fixed context window -> concat -> ReLU hidden -> linear -> softmax over
 *      256 bytes. Real forward pass and real manual backprop (SGD). This is the
 *      "train a real network in your browser" core, honouring the lab format.
 *
 * All probabilities are over the 256 possible byte values. We operate on UTF-8
 * bytes, exactly like a tokenizer-free model would.
 */
(function (global) {
  "use strict";

  const LOG2 = Math.log(2);
  function log2(x) { return Math.log(x) / LOG2; }

  // UTF-8 encode/decode via TextEncoder (native, dependency-free).
  const ENC = new TextEncoder();
  const DEC = new TextDecoder();
  function toBytes(str) { return Array.from(ENC.encode(str)); }
  function bytesToStr(arr) { return DEC.decode(new Uint8Array(arr)); }

  /* ------------------------------------------------------------------ */
  /*  1) N-GRAM ENTROPY MODEL                                            */
  /* ------------------------------------------------------------------ */
  function NGramModel(order) {
    this.order = order || 3;           // max context length in bytes
    this.tables = [];                  // tables[k] = Map(contextKey -> Map(byte->count))
    this.totals = [];                  // totals[k] = Map(contextKey -> total count)
    for (let k = 0; k <= this.order; k++) {
      this.tables[k] = new Map();
      this.totals[k] = new Map();
    }
    this.V = 256;
    this.lambdas = null;               // interpolation weights, high order first
  }

  NGramModel.prototype._key = function (ctx) { return ctx.join(","); };

  NGramModel.prototype.train = function (bytes) {
    for (let i = 0; i < bytes.length; i++) {
      const b = bytes[i];
      for (let k = 0; k <= this.order; k++) {
        if (i - k < 0) continue;
        const ctx = bytes.slice(i - k, i);      // k previous bytes
        const key = this._key(ctx);
        let tbl = this.tables[k].get(key);
        if (!tbl) { tbl = new Map(); this.tables[k].set(key, tbl); }
        tbl.set(b, (tbl.get(b) || 0) + 1);
        this.totals[k].set(key, (this.totals[k].get(key) || 0) + 1);
      }
    }
    // Interpolation weights: favour higher order but keep mass for backoff.
    const w = [];
    let s = 0;
    for (let k = this.order; k >= 0; k--) { const v = Math.pow(2, k); w.push(v); s += v; }
    this.lambdas = w.map(function (v) { return v / s; }); // index 0 = highest order
    return this;
  };

  // Full probability distribution over 256 bytes given a context (array of prev bytes).
  NGramModel.prototype.dist = function (ctxBytes) {
    const probs = new Float64Array(this.V);
    const uniform = 1 / this.V;
    let li = 0;
    for (let k = this.order; k >= 0; k--) {
      const lam = this.lambdas[li++];
      const ctx = ctxBytes.slice(Math.max(0, ctxBytes.length - k), ctxBytes.length);
      const key = this._key(ctx);
      const tbl = this.tables[k].get(key);
      const tot = this.totals[k].get(key) || 0;
      if (tbl && tot > 0) {
        for (let b = 0; b < this.V; b++) {
          const c = tbl.get(b) || 0;
          if (c) probs[b] += lam * (c / tot);
        }
      } else {
        // No data at this order: distribute this level's mass uniformly.
        for (let b = 0; b < this.V; b++) probs[b] += lam * uniform;
      }
    }
    // Numerical safety: renormalise.
    let z = 0; for (let b = 0; b < this.V; b++) z += probs[b];
    if (z > 0) for (let b = 0; b < this.V; b++) probs[b] /= z;
    return probs;
  };

  // Shannon entropy (bits) of the predictive distribution at the next position.
  NGramModel.prototype.entropy = function (ctxBytes) {
    const p = this.dist(ctxBytes);
    let h = 0;
    for (let b = 0; b < this.V; b++) { const v = p[b]; if (v > 0) h -= v * log2(v); }
    return h;
  };

  // Per-position entropy for a whole byte sequence (H used just before each byte).
  NGramModel.prototype.entropyCurve = function (bytes) {
    const out = new Float64Array(bytes.length);
    for (let i = 0; i < bytes.length; i++) out[i] = this.entropy(bytes.slice(0, i));
    return out;
  };

  // Bits-per-byte on held-out text (true model cross-entropy).
  NGramModel.prototype.bitsPerByte = function (bytes) {
    if (!bytes.length) return 0;
    let sum = 0;
    for (let i = 0; i < bytes.length; i++) {
      const p = this.dist(bytes.slice(0, i));
      const pi = Math.max(p[bytes[i]], 1e-12);
      sum += -log2(pi);
    }
    return sum / bytes.length;
  };

  /* ------------------------------------------------------------------ */
  /*  2) TINY NEURAL BYTE LANGUAGE MODEL (real backprop)                */
  /* ------------------------------------------------------------------ */
  // Architecture: [ctx bytes] -> embed(each, D) -> concat(ctx*D)
  //   -> W1 (H x ctx*D) + b1 -> ReLU -> W2 (V x H) + b2 -> softmax(V)
  function NeuralByteLM(opts) {
    opts = opts || {};
    this.V = 256;
    this.ctx = opts.ctx || 4;          // context window (bytes)
    this.D = opts.embed || 12;         // embedding dim per byte
    this.H = opts.hidden || 48;        // hidden units
    this.lr = opts.lr || 0.3;
    const IN = this.ctx * this.D;
    this.IN = IN;
    // Parameters — small random init.
    this.E = randMat(this.V, this.D, 0.6);        // byte embeddings
    this.W1 = randMat(this.H, IN, Math.sqrt(2 / IN));
    this.b1 = new Float64Array(this.H);
    this.W2 = randMat(this.V, this.H, Math.sqrt(2 / this.H));
    this.b2 = new Float64Array(this.V);
    this.step = 0;
  }

  function randMat(r, c, scale) {
    const m = new Array(r);
    for (let i = 0; i < r; i++) {
      const row = new Float64Array(c);
      for (let j = 0; j < c; j++) row[j] = (Math.random() * 2 - 1) * scale;
      m[i] = row;
    }
    return m;
  }

  // Forward pass for one context (array of ctx byte values). Returns cached acts.
  NeuralByteLM.prototype.forward = function (ctxArr) {
    const D = this.D, ctx = this.ctx, H = this.H, V = this.V;
    // Left-pad context with 0 bytes if short.
    const c = new Array(ctx);
    for (let i = 0; i < ctx; i++) {
      const idx = ctxArr.length - ctx + i;
      c[i] = idx >= 0 ? ctxArr[idx] : 0;
    }
    // Concatenated embedding.
    const x = new Float64Array(this.IN);
    for (let i = 0; i < ctx; i++) {
      const e = this.E[c[i]];
      for (let d = 0; d < D; d++) x[i * D + d] = e[d];
    }
    // Hidden.
    const z1 = new Float64Array(H);
    for (let h = 0; h < H; h++) {
      let s = this.b1[h]; const w = this.W1[h];
      for (let j = 0; j < this.IN; j++) s += w[j] * x[j];
      z1[h] = s;
    }
    const a1 = new Float64Array(H);
    for (let h = 0; h < H; h++) a1[h] = z1[h] > 0 ? z1[h] : 0;   // ReLU
    // Logits.
    const logits = new Float64Array(V);
    for (let v = 0; v < V; v++) {
      let s = this.b2[v]; const w = this.W2[v];
      for (let h = 0; h < H; h++) s += w[h] * a1[h];
      logits[v] = s;
    }
    // Softmax (stable).
    let mx = -Infinity; for (let v = 0; v < V; v++) if (logits[v] > mx) mx = logits[v];
    const probs = new Float64Array(V); let z = 0;
    for (let v = 0; v < V; v++) { const e = Math.exp(logits[v] - mx); probs[v] = e; z += e; }
    for (let v = 0; v < V; v++) probs[v] /= z;
    return { c: c, x: x, a1: a1, z1: z1, probs: probs };
  };

  // One SGD step on a single (context -> target) example. Returns loss (bits).
  NeuralByteLM.prototype.trainStep = function (ctxArr, target) {
    const f = this.forward(ctxArr);
    const V = this.V, H = this.H, D = this.D, ctx = this.ctx, lr = this.lr;
    const probs = f.probs, a1 = f.a1, x = f.x;
    // dLogits = probs - onehot(target)
    const dLogits = new Float64Array(V);
    for (let v = 0; v < V; v++) dLogits[v] = probs[v];
    dLogits[target] -= 1;
    // Grad W2, b2 and dA1.
    const dA1 = new Float64Array(H);
    for (let v = 0; v < V; v++) {
      const g = dLogits[v]; if (g === 0) continue;
      const w = this.W2[v];
      for (let h = 0; h < H; h++) { dA1[h] += g * w[h]; w[h] -= lr * g * a1[h]; }
      this.b2[v] -= lr * g;
    }
    // Back through ReLU.
    const dZ1 = new Float64Array(H);
    for (let h = 0; h < H; h++) dZ1[h] = f.z1[h] > 0 ? dA1[h] : 0;
    // Grad W1, b1 and dX.
    const dX = new Float64Array(this.IN);
    for (let h = 0; h < H; h++) {
      const g = dZ1[h]; const w = this.W1[h];
      if (g !== 0) {
        for (let j = 0; j < this.IN; j++) { dX[j] += g * w[j]; w[j] -= lr * g * x[j]; }
        this.b1[h] -= lr * g;
      }
    }
    // Grad embeddings (accumulate into the rows used).
    for (let i = 0; i < ctx; i++) {
      const bidx = f.c[i]; const e = this.E[bidx];
      for (let d = 0; d < D; d++) e[d] -= lr * dX[i * D + d];
    }
    this.step++;
    const pt = Math.max(probs[target], 1e-12);
    return -log2(pt); // bits of surprise on this example
  };

  // Distribution / entropy API matching NGramModel (so the lab can swap models).
  NeuralByteLM.prototype.dist = function (ctxBytes) { return this.forward(ctxBytes).probs; };
  NeuralByteLM.prototype.entropy = function (ctxBytes) {
    const p = this.forward(ctxBytes).probs; let h = 0;
    for (let v = 0; v < this.V; v++) { const q = p[v]; if (q > 1e-12) h -= q * log2(q); }
    return h;
  };
  NeuralByteLM.prototype.entropyCurve = function (bytes) {
    const out = new Float64Array(bytes.length);
    for (let i = 0; i < bytes.length; i++) out[i] = this.entropy(bytes.slice(0, i));
    return out;
  };
  NeuralByteLM.prototype.bitsPerByte = function (bytes) {
    if (!bytes.length) return 0; let sum = 0;
    for (let i = 0; i < bytes.length; i++) {
      const p = this.forward(bytes.slice(0, i)).probs;
      sum += -log2(Math.max(p[bytes[i]], 1e-12));
    }
    return sum / bytes.length;
  };

  // Train for N epochs over a byte array; calls onProgress(epoch, avgBits) per epoch.
  // Runs synchronously per-epoch; caller schedules epochs across frames for UI.
  NeuralByteLM.prototype.trainEpoch = function (bytes) {
    // Build examples on the fly; shuffle order lightly by strided passes.
    let loss = 0, n = 0;
    for (let i = 0; i < bytes.length; i++) {
      const target = bytes[i];
      const ctxArr = bytes.slice(Math.max(0, i - this.ctx), i);
      loss += this.trainStep(ctxArr, target); n++;
    }
    return n ? loss / n : 0;
  };

  global.ByteEngine = {
    NGramModel: NGramModel,
    NeuralByteLM: NeuralByteLM,
    toBytes: toBytes,
    bytesToStr: bytesToStr,
    log2: log2
  };
})(window);
