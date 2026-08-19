/* nn.js — a tiny hand-written tensor + reverse-mode autodiff engine.
 * Zero dependencies. Matrices are stored row-major in Float64Array.
 * Everything the lab trains (MLPs, fast-weight cells, optimizers) runs on
 * this. Sizes are kept tiny so the mechanism stays legible and fast.  */
(function (global) {
  'use strict';

  // ---- deterministic RNG (mulberry32) so results are reproducible ---------
  function rng(seed) {
    let a = seed >>> 0;
    return function () {
      a |= 0; a = (a + 0x6D2B79F5) | 0;
      let t = Math.imul(a ^ (a >>> 15), 1 | a);
      t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
      return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
    };
  }
  // gaussian via Box-Muller
  function randn(rand) {
    let u = 0, v = 0;
    while (u === 0) u = rand();
    while (v === 0) v = rand();
    return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * v);
  }

  // ---- Tensor -------------------------------------------------------------
  class T {
    constructor(data, rows, cols) {
      this.data = data instanceof Float64Array ? data : Float64Array.from(data);
      this.rows = rows; this.cols = cols;
      this.grad = new Float64Array(this.data.length);
      this._backward = null;   // closure that pushes grad to parents
      this._prev = [];         // parent tensors
    }
    static zeros(r, c) { return new T(new Float64Array(r * c), r, c); }
    static filled(r, c, v) { const d = new Float64Array(r * c); d.fill(v); return new T(d, r, c); }
    static randn(r, c, scale, rand) {
      const d = new Float64Array(r * c);
      for (let i = 0; i < d.length; i++) d[i] = randn(rand) * scale;
      return new T(d, r, c);
    }
    clone() { const t = new T(this.data.slice(), this.rows, this.cols); return t; }
    zeroGrad() { this.grad.fill(0); }

    backward() {
      // topological order
      const topo = [], seen = new Set();
      (function build(v) {
        if (seen.has(v)) return; seen.add(v);
        for (const p of v._prev) build(p);
        topo.push(v);
      })(this);
      this.grad.fill(0);
      this.grad[0] = 1; // assume scalar loss (1x1)
      for (let i = topo.length - 1; i >= 0; i--) {
        if (topo[i]._backward) topo[i]._backward();
      }
    }

    // backward from an already-seeded output gradient (e.g. BCE-with-logits,
    // where the caller sets this.grad = sigmoid(z) - y). Does not overwrite
    // the seed; intermediate/param grads must be zeroed by the caller.
    backwardSeeded() {
      const topo = [], seen = new Set();
      (function build(v) {
        if (seen.has(v)) return; seen.add(v);
        for (const p of v._prev) build(p);
        topo.push(v);
      })(this);
      for (let i = topo.length - 1; i >= 0; i--) {
        if (topo[i]._backward) topo[i]._backward();
      }
    }
  }

  // ---- primitive ops ------------------------------------------------------
  function matmul(a, b) {
    // a: [m,k], b: [k,n] -> [m,n]
    const m = a.rows, k = a.cols, n = b.cols;
    const out = T.zeros(m, n);
    const A = a.data, B = b.data, O = out.data;
    for (let i = 0; i < m; i++) {
      for (let p = 0; p < k; p++) {
        const av = A[i * k + p];
        if (av === 0) continue;
        for (let j = 0; j < n; j++) O[i * n + j] += av * B[p * n + j];
      }
    }
    out._prev = [a, b];
    out._backward = function () {
      const gO = out.grad;
      for (let i = 0; i < m; i++) {
        for (let p = 0; p < k; p++) {
          let s = 0;
          for (let j = 0; j < n; j++) s += gO[i * n + j] * B[p * n + j];
          a.grad[i * k + p] += s;
        }
      }
      for (let p = 0; p < k; p++) {
        for (let j = 0; j < n; j++) {
          let s = 0;
          for (let i = 0; i < m; i++) s += gO[i * n + j] * A[i * k + p];
          b.grad[p * n + j] += s;
        }
      }
    };
    return out;
  }

  function addBias(a, bias) {
    // a: [m,n], bias: [1,n] broadcast over rows
    const m = a.rows, n = a.cols, out = T.zeros(m, n);
    for (let i = 0; i < m; i++) for (let j = 0; j < n; j++) out.data[i * n + j] = a.data[i * n + j] + bias.data[j];
    out._prev = [a, bias];
    out._backward = function () {
      for (let i = 0; i < m * n; i++) a.grad[i] += out.grad[i];
      for (let i = 0; i < m; i++) for (let j = 0; j < n; j++) bias.grad[j] += out.grad[i * n + j];
    };
    return out;
  }

  function add(a, b) { // elementwise, same shape
    const out = T.zeros(a.rows, a.cols);
    for (let i = 0; i < a.data.length; i++) out.data[i] = a.data[i] + b.data[i];
    out._prev = [a, b];
    out._backward = function () {
      for (let i = 0; i < a.data.length; i++) { a.grad[i] += out.grad[i]; b.grad[i] += out.grad[i]; }
    };
    return out;
  }

  function scale(a, s) {
    const out = T.zeros(a.rows, a.cols);
    for (let i = 0; i < a.data.length; i++) out.data[i] = a.data[i] * s;
    out._prev = [a];
    out._backward = function () { for (let i = 0; i < a.data.length; i++) a.grad[i] += out.grad[i] * s; };
    return out;
  }

  function tanh(a) {
    const out = T.zeros(a.rows, a.cols);
    for (let i = 0; i < a.data.length; i++) out.data[i] = Math.tanh(a.data[i]);
    out._prev = [a];
    out._backward = function () {
      for (let i = 0; i < a.data.length; i++) { const t = out.data[i]; a.grad[i] += out.grad[i] * (1 - t * t); }
    };
    return out;
  }

  function relu(a) {
    const out = T.zeros(a.rows, a.cols);
    for (let i = 0; i < a.data.length; i++) out.data[i] = a.data[i] > 0 ? a.data[i] : 0;
    out._prev = [a];
    out._backward = function () {
      for (let i = 0; i < a.data.length; i++) a.grad[i] += out.grad[i] * (a.data[i] > 0 ? 1 : 0);
    };
    return out;
  }

  function sigmoid(a) {
    const out = T.zeros(a.rows, a.cols);
    for (let i = 0; i < a.data.length; i++) out.data[i] = 1 / (1 + Math.exp(-a.data[i]));
    out._prev = [a];
    out._backward = function () {
      for (let i = 0; i < a.data.length; i++) { const s = out.data[i]; a.grad[i] += out.grad[i] * s * (1 - s); }
    };
    return out;
  }

  function mseLoss(pred, target) {
    // target: plain Float64Array/array, pred: T -> scalar 1x1
    const n = pred.data.length, out = T.zeros(1, 1);
    let s = 0;
    for (let i = 0; i < n; i++) { const d = pred.data[i] - target[i]; s += d * d; }
    out.data[0] = s / n;
    out._prev = [pred];
    out._backward = function () {
      const g = out.grad[0];
      for (let i = 0; i < n; i++) pred.grad[i] += g * 2 * (pred.data[i] - target[i]) / n;
    };
    return out;
  }

  function softmaxCE(logits, targetIdx) {
    // logits: [1, C], targetIdx int -> scalar loss. Also stores .probs
    const C = logits.cols, out = T.zeros(1, 1);
    let mx = -Infinity;
    for (let j = 0; j < C; j++) mx = Math.max(mx, logits.data[j]);
    let sum = 0; const probs = new Float64Array(C);
    for (let j = 0; j < C; j++) { probs[j] = Math.exp(logits.data[j] - mx); sum += probs[j]; }
    for (let j = 0; j < C; j++) probs[j] /= sum;
    out.data[0] = -Math.log(Math.max(probs[targetIdx], 1e-12));
    out.probs = probs;
    out._prev = [logits];
    out._backward = function () {
      const g = out.grad[0];
      for (let j = 0; j < C; j++) logits.grad[j] += g * (probs[j] - (j === targetIdx ? 1 : 0));
    };
    return out;
  }

  // ---- optimizers (also the subject of Module 01) -------------------------
  // SGD, Momentum, Adam — each keeps its own "memory" buffers over gradients.
  class SGD {
    constructor(params, lr) { this.params = params; this.lr = lr; }
    step() { for (const p of this.params) for (let i = 0; i < p.data.length; i++) p.data[i] -= this.lr * p.grad[i]; }
    zeroGrad() { for (const p of this.params) p.zeroGrad(); }
  }
  class Momentum {
    constructor(params, lr, beta) {
      this.params = params; this.lr = lr; this.beta = beta;
      this.m = params.map(p => new Float64Array(p.data.length));
    }
    step() {
      for (let k = 0; k < this.params.length; k++) {
        const p = this.params[k], m = this.m[k];
        for (let i = 0; i < p.data.length; i++) { m[i] = this.beta * m[i] + p.grad[i]; p.data[i] -= this.lr * m[i]; }
      }
    }
    zeroGrad() { for (const p of this.params) p.zeroGrad(); }
  }
  class Adam {
    constructor(params, lr, b1, b2) {
      this.params = params; this.lr = lr; this.b1 = b1 || 0.9; this.b2 = b2 || 0.999; this.t = 0; this.eps = 1e-8;
      this.m = params.map(p => new Float64Array(p.data.length));
      this.v = params.map(p => new Float64Array(p.data.length));
    }
    step() {
      this.t++;
      const bc1 = 1 - Math.pow(this.b1, this.t), bc2 = 1 - Math.pow(this.b2, this.t);
      for (let k = 0; k < this.params.length; k++) {
        const p = this.params[k], m = this.m[k], v = this.v[k];
        for (let i = 0; i < p.data.length; i++) {
          m[i] = this.b1 * m[i] + (1 - this.b1) * p.grad[i];
          v[i] = this.b2 * v[i] + (1 - this.b2) * p.grad[i] * p.grad[i];
          const mh = m[i] / bc1, vh = v[i] / bc2;
          p.data[i] -= this.lr * mh / (Math.sqrt(vh) + this.eps);
        }
      }
    }
    zeroGrad() { for (const p of this.params) p.zeroGrad(); }
  }

  global.NN = {
    T, rng, randn, matmul, addBias, add, scale, tanh, relu, sigmoid,
    mseLoss, softmaxCE, SGD, Momentum, Adam
  };
})(typeof window !== 'undefined' ? window : globalThis);
