// ============================================================================
// MORLab core — a compact reverse-mode tensor autograd + a real
// Mixture-of-Recursions language model, trainable in pure JS (no deps).
// This file is authored & unit-tested in Node, then inlined into index.html.
// ============================================================================

// ---------- Deterministic RNG (mulberry32) ----------
function makeRng(seed) {
  let a = seed >>> 0;
  return function () {
    a |= 0; a = (a + 0x6D2B79F5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}
function randn(rng) {
  // Box-Muller
  let u = 0, v = 0;
  while (u === 0) u = rng();
  while (v === 0) v = rng();
  return Math.sqrt(-2.0 * Math.log(u)) * Math.cos(2.0 * Math.PI * v);
}

// ---------- Tensor (2D, row-major) with autograd ----------
// Every op records a backward closure. Shapes are [rows, cols].
let TAPE = null; // when non-null, ops push their nodes for backward
class T {
  constructor(rows, cols, data, requiresGrad = false) {
    this.r = rows; this.c = cols;
    this.data = data || new Float32Array(rows * cols);
    this.grad = null;
    this.requiresGrad = requiresGrad;
    this._back = null;     // backward fn
    this._parents = [];    // for topo
  }
  static zeros(r, c, req = false) { return new T(r, c, new Float32Array(r * c), req); }
  ensureGrad() { if (!this.grad) this.grad = new Float32Array(this.r * this.c); }
}

function param(r, c, scale, rng) {
  const t = new T(r, c, new Float32Array(r * c), true);
  for (let i = 0; i < t.data.length; i++) t.data[i] = randn(rng) * scale;
  return t;
}

// Register a node onto the tape. Output requires grad if any parent does,
// so the requiresGrad guards in each op propagate transitively.
function node(out, parents, back) {
  for (let i = 0; i < parents.length; i++) if (parents[i].requiresGrad) { out.requiresGrad = true; break; }
  if (TAPE && out.requiresGrad) { out._parents = parents; out._back = back; TAPE.push(out); }
  return out;
}

// ---- Ops ----
function matmul(a, b) {
  // [n,k] x [k,m] -> [n,m]
  const n = a.r, k = a.c, m = b.c;
  const out = new T(n, m);
  const A = a.data, B = b.data, O = out.data;
  for (let i = 0; i < n; i++) {
    for (let p = 0; p < k; p++) {
      const av = A[i * k + p];
      if (av === 0) continue;
      const bo = p * m, oo = i * m;
      for (let j = 0; j < m; j++) O[oo + j] += av * B[bo + j];
    }
  }
  return node(out, [a, b], () => {
    const G = out.grad;
    if (a.requiresGrad) {
      a.ensureGrad();
      const Ag = a.grad;
      for (let i = 0; i < n; i++)
        for (let j = 0; j < m; j++) {
          const g = G[i * m + j];
          if (g === 0) continue;
          const bo = j; // B[p*m+j]
          for (let p = 0; p < k; p++) Ag[i * k + p] += g * B[p * m + bo];
        }
    }
    if (b.requiresGrad) {
      b.ensureGrad();
      const Bg = b.grad;
      for (let i = 0; i < n; i++)
        for (let p = 0; p < k; p++) {
          const av = A[i * k + p];
          if (av === 0) continue;
          const oo = i * m;
          for (let j = 0; j < m; j++) Bg[p * m + j] += av * G[oo + j];
        }
    }
  });
}

function addBias(a, bvec) {
  // a:[n,m] + bvec:[1,m] broadcast over rows
  const n = a.r, m = a.c, out = new T(n, m);
  for (let i = 0; i < n; i++)
    for (let j = 0; j < m; j++) out.data[i * m + j] = a.data[i * m + j] + bvec.data[j];
  return node(out, [a, bvec], () => {
    const G = out.grad;
    if (a.requiresGrad) { a.ensureGrad(); for (let i = 0; i < n * m; i++) a.grad[i] += G[i]; }
    if (bvec.requiresGrad) { bvec.ensureGrad(); for (let i = 0; i < n; i++) for (let j = 0; j < m; j++) bvec.grad[j] += G[i * m + j]; }
  });
}

function add(a, b) {
  const n = a.r * a.c, out = new T(a.r, a.c);
  for (let i = 0; i < n; i++) out.data[i] = a.data[i] + b.data[i];
  return node(out, [a, b], () => {
    const G = out.grad;
    if (a.requiresGrad) { a.ensureGrad(); for (let i = 0; i < n; i++) a.grad[i] += G[i]; }
    if (b.requiresGrad) { b.ensureGrad(); for (let i = 0; i < n; i++) b.grad[i] += G[i]; }
  });
}

// scale each row i of a:[n,m] by w[i] (w:[n,1] tensor). Used for depth mixing.
function scaleRows(a, w) {
  const n = a.r, m = a.c, out = new T(n, m);
  for (let i = 0; i < n; i++) { const s = w.data[i]; for (let j = 0; j < m; j++) out.data[i * m + j] = a.data[i * m + j] * s; }
  return node(out, [a, w], () => {
    const G = out.grad;
    if (a.requiresGrad) { a.ensureGrad(); for (let i = 0; i < n; i++) { const s = w.data[i]; for (let j = 0; j < m; j++) a.grad[i * m + j] += s * G[i * m + j]; } }
    if (w.requiresGrad) { w.ensureGrad(); for (let i = 0; i < n; i++) { let acc = 0; for (let j = 0; j < m; j++) acc += a.data[i * m + j] * G[i * m + j]; w.grad[i] += acc; } }
  });
}

function gelu(a) {
  const n = a.r * a.c, out = new T(a.r, a.c);
  const c = Math.sqrt(2 / Math.PI);
  const cache = new Float32Array(n);
  for (let i = 0; i < n; i++) {
    const x = a.data[i];
    const t = Math.tanh(c * (x + 0.044715 * x * x * x));
    out.data[i] = 0.5 * x * (1 + t);
    cache[i] = t;
  }
  return node(out, [a], () => {
    const G = out.grad; a.ensureGrad();
    for (let i = 0; i < n; i++) {
      const x = a.data[i], t = cache[i];
      const dt = c * (1 + 3 * 0.044715 * x * x) * (1 - t * t);
      const d = 0.5 * (1 + t) + 0.5 * x * dt;
      a.grad[i] += G[i] * d;
    }
  });
}

function layernorm(a, g, b) {
  const n = a.r, m = a.c, out = new T(n, m);
  const mean = new Float32Array(n), istd = new Float32Array(n);
  const eps = 1e-5;
  for (let i = 0; i < n; i++) {
    let mu = 0; for (let j = 0; j < m; j++) mu += a.data[i * m + j]; mu /= m;
    let v = 0; for (let j = 0; j < m; j++) { const d = a.data[i * m + j] - mu; v += d * d; } v /= m;
    const is = 1 / Math.sqrt(v + eps);
    mean[i] = mu; istd[i] = is;
    for (let j = 0; j < m; j++) out.data[i * m + j] = (a.data[i * m + j] - mu) * is * g.data[j] + b.data[j];
  }
  return node(out, [a, g, b], () => {
    const G = out.grad;
    if (g.requiresGrad) { g.ensureGrad(); for (let i = 0; i < n; i++) for (let j = 0; j < m; j++) g.grad[j] += G[i * m + j] * (a.data[i * m + j] - mean[i]) * istd[i]; }
    if (b.requiresGrad) { b.ensureGrad(); for (let i = 0; i < n; i++) for (let j = 0; j < m; j++) b.grad[j] += G[i * m + j]; }
    if (a.requiresGrad) {
      a.ensureGrad();
      for (let i = 0; i < n; i++) {
        const is = istd[i];
        let sumDy = 0, sumDyX = 0;
        const dy = new Float32Array(m);
        for (let j = 0; j < m; j++) { const d = G[i * m + j] * g.data[j]; dy[j] = d; sumDy += d; sumDyX += d * (a.data[i * m + j] - mean[i]) * is; }
        for (let j = 0; j < m; j++) {
          const xhat = (a.data[i * m + j] - mean[i]) * is;
          a.grad[i * m + j] += is * (dy[j] - sumDy / m - xhat * sumDyX / m);
        }
      }
    }
  });
}

// Single-head causal self-attention. q,k,v are [n,d]. Returns [n,d].
function causalAttention(q, k, v, nHeads) {
  const n = q.r, d = q.c, hd = d / nHeads;
  const scale = 1 / Math.sqrt(hd);
  const out = new T(n, d);
  // store attention weights per head for backward & viz
  const attn = []; // attn[h] = Float32Array(n*n) lower-triangular
  for (let h = 0; h < nHeads; h++) {
    const A = new Float32Array(n * n);
    for (let i = 0; i < n; i++) {
      // scores
      let mx = -Infinity;
      const sc = new Float32Array(i + 1);
      for (let j = 0; j <= i; j++) {
        let s = 0; for (let t = 0; t < hd; t++) s += q.data[i * d + h * hd + t] * k.data[j * d + h * hd + t];
        s *= scale; sc[j] = s; if (s > mx) mx = s;
      }
      let sum = 0; for (let j = 0; j <= i; j++) { sc[j] = Math.exp(sc[j] - mx); sum += sc[j]; }
      for (let j = 0; j <= i; j++) { const w = sc[j] / sum; A[i * n + j] = w; for (let t = 0; t < hd; t++) out.data[i * d + h * hd + t] += w * v.data[j * d + h * hd + t]; }
    }
    attn.push(A);
  }
  out._attn = attn; out._nHeads = nHeads;
  return node(out, [q, k, v], () => {
    const G = out.grad;
    q.ensureGrad(); k.ensureGrad(); v.ensureGrad();
    for (let h = 0; h < nHeads; h++) {
      const A = attn[h];
      for (let i = 0; i < n; i++) {
        // dV and build dScore
        const dScore = new Float32Array(i + 1);
        for (let j = 0; j <= i; j++) {
          const w = A[i * n + j];
          let dw = 0;
          for (let t = 0; t < hd; t++) {
            const go = G[i * d + h * hd + t];
            v.grad[j * d + h * hd + t] += w * go;
            dw += go * v.data[j * d + h * hd + t];
          }
          dScore[j] = dw;
        }
        // softmax jacobian: ds_j = w_j*(dw_j - sum_l w_l dw_l)
        let dot = 0; for (let j = 0; j <= i; j++) dot += A[i * n + j] * dScore[j];
        for (let j = 0; j <= i; j++) {
          const ds = A[i * n + j] * (dScore[j] - dot) * scale;
          for (let t = 0; t < hd; t++) {
            q.grad[i * d + h * hd + t] += ds * k.data[j * d + h * hd + t];
            k.grad[j * d + h * hd + t] += ds * q.data[i * d + h * hd + t];
          }
        }
      }
    }
  });
}

// Row-wise softmax over cols (for router). Returns [n, C].
function softmaxRows(a) {
  const n = a.r, m = a.c, out = new T(n, m);
  for (let i = 0; i < n; i++) {
    let mx = -Infinity; for (let j = 0; j < m; j++) if (a.data[i * m + j] > mx) mx = a.data[i * m + j];
    let s = 0; for (let j = 0; j < m; j++) { const e = Math.exp(a.data[i * m + j] - mx); out.data[i * m + j] = e; s += e; }
    for (let j = 0; j < m; j++) out.data[i * m + j] /= s;
  }
  return node(out, [a], () => {
    const G = out.grad; a.ensureGrad();
    for (let i = 0; i < n; i++) {
      let dot = 0; for (let j = 0; j < m; j++) dot += out.data[i * m + j] * G[i * m + j];
      for (let j = 0; j < m; j++) a.grad[i * m + j] += out.data[i * m + j] * (G[i * m + j] - dot);
    }
  });
}

// Cross-entropy over rows with integer targets. logits:[n,V]. Returns scalar T[1,1].
function crossEntropy(logits, targets) {
  const n = logits.r, V = logits.c, out = new T(1, 1);
  const probs = new Float32Array(n * V);
  let loss = 0;
  for (let i = 0; i < n; i++) {
    let mx = -Infinity; for (let j = 0; j < V; j++) if (logits.data[i * V + j] > mx) mx = logits.data[i * V + j];
    let s = 0; for (let j = 0; j < V; j++) { const e = Math.exp(logits.data[i * V + j] - mx); probs[i * V + j] = e; s += e; }
    for (let j = 0; j < V; j++) probs[i * V + j] /= s;
    loss += -Math.log(Math.max(probs[i * V + targets[i]], 1e-9));
  }
  out.data[0] = loss / n;
  out._probs = probs;
  return node(out, [logits], () => {
    const g = out.grad[0] / n; logits.ensureGrad();
    for (let i = 0; i < n; i++)
      for (let j = 0; j < V; j++)
        logits.grad[i * V + j] += g * (probs[i * V + j] - (j === targets[i] ? 1 : 0));
  });
}

// backprop from a scalar
function backward(scalar) {
  scalar.ensureGrad(); scalar.grad[0] = 1;
  for (let i = TAPE.length - 1; i >= 0; i--) { const nd = TAPE[i]; if (nd.grad && nd._back) nd._back(); }
}

// global-norm gradient clipping
function clipGrad(params, maxNorm) {
  let sq = 0;
  for (const p of params) if (p.grad) for (let i = 0; i < p.grad.length; i++) sq += p.grad[i] * p.grad[i];
  const norm = Math.sqrt(sq);
  if (norm > maxNorm) { const s = maxNorm / (norm + 1e-8); for (const p of params) if (p.grad) for (let i = 0; i < p.grad.length; i++) p.grad[i] *= s; }
  return norm;
}

// ---------- Adam optimizer ----------
class Adam {
  constructor(params, lr = 0.01, b1 = 0.9, b2 = 0.999, wd = 0.0) {
    this.p = params; this.lr = lr; this.b1 = b1; this.b2 = b2; this.wd = wd; this.t = 0;
    this.m = params.map(p => new Float32Array(p.data.length));
    this.v = params.map(p => new Float32Array(p.data.length));
  }
  step() {
    this.t++;
    const bc1 = 1 - Math.pow(this.b1, this.t), bc2 = 1 - Math.pow(this.b2, this.t);
    for (let k = 0; k < this.p.length; k++) {
      const p = this.p[k]; if (!p.grad) continue;
      const m = this.m[k], v = this.v[k];
      for (let i = 0; i < p.data.length; i++) {
        let g = p.grad[i];
        if (this.wd) g += this.wd * p.data[i];
        m[i] = this.b1 * m[i] + (1 - this.b1) * g;
        v[i] = this.b2 * v[i] + (1 - this.b2) * g * g;
        const mh = m[i] / bc1, vh = v[i] / bc2;
        p.data[i] -= this.lr * mh / (Math.sqrt(vh) + 1e-8);
      }
    }
  }
  zero() { for (const p of this.p) if (p.grad) p.grad.fill(0); }
}

module.exports = { makeRng, randn, T, param, matmul, addBias, add, scaleRows, gelu, layernorm, causalAttention, softmaxRows, crossEntropy, backward, Adam, clipGrad,
  setTape: (t) => { TAPE = t; }, getTape: () => TAPE };
