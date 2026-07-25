/* ============================================================================
   PFNLab core — a tiny reverse-mode autodiff engine + a real Prior-Data Fitted
   Network (cross-attention set-transformer) that meta-learns to do amortized
   Bayesian inference on tabular/1-D regression tasks.

   Zero dependencies. Runs identically in Node (for offline verification) and in
   the browser. All tensors are 2-D Float64 with an explicit backward tape.
   ============================================================================ */

// ---------- seeded RNG (deterministic, reproducible) ------------------------
function makeRNG(seed) {
  let s = (seed >>> 0) || 1;
  const rnd = () => { // mulberry32
    s |= 0; s = (s + 0x6D2B79F5) | 0;
    let t = Math.imul(s ^ (s >>> 15), 1 | s);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
  rnd.normal = (mu = 0, sd = 1) => { // Box–Muller
    let u = 0, v = 0;
    while (u === 0) u = rnd();
    while (v === 0) v = rnd();
    return mu + sd * Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * v);
  };
  return rnd;
}

// ---------- Tensor (2-D) with autodiff --------------------------------------
class T {
  constructor(rows, cols, data) {
    this.r = rows; this.c = cols;
    this.data = data || new Float64Array(rows * cols);
    this.grad = new Float64Array(rows * cols);
    this._parents = [];
    this._backward = null;
  }
  static from(arr2d) {
    const r = arr2d.length, c = arr2d[0].length;
    const t = new T(r, c);
    for (let i = 0; i < r; i++) for (let j = 0; j < c; j++) t.data[i * c + j] = arr2d[i][j];
    return t;
  }
  static randn(rows, cols, rng, scale = 1) {
    const t = new T(rows, cols);
    for (let i = 0; i < t.data.length; i++) t.data[i] = rng.normal(0, 1) * scale;
    return t;
  }
  zeroGrad() { this.grad.fill(0); }
}

// Build backward topological order and run it.
function backward(loss) {
  const topo = [], seen = new Set();
  (function visit(n) {
    if (seen.has(n)) return; seen.add(n);
    for (const p of n._parents) visit(p);
    topo.push(n);
  })(loss);
  loss.grad.fill(0); loss.grad[0] = 1;
  for (let i = topo.length - 1; i >= 0; i--) if (topo[i]._backward) topo[i]._backward();
  return topo;
}

// ---------- primitive ops ----------------------------------------------------
function matmul(a, b) { // [m,k] x [k,n] -> [m,n]
  const m = a.r, k = a.c, n = b.c;
  const out = new T(m, n);
  const ad = a.data, bd = b.data, od = out.data;
  for (let i = 0; i < m; i++) {
    for (let p = 0; p < k; p++) {
      const av = ad[i * k + p];
      if (av === 0) continue;
      const bo = p * n, io = i * n;
      for (let j = 0; j < n; j++) od[io + j] += av * bd[bo + j];
    }
  }
  out._parents = [a, b];
  out._backward = () => {
    const gd = out.grad;
    for (let i = 0; i < m; i++)
      for (let p = 0; p < k; p++) {
        let s = 0; const bo = p * n, io = i * n;
        for (let j = 0; j < n; j++) s += gd[io + j] * bd[bo + j];
        a.grad[i * k + p] += s;
      }
    for (let p = 0; p < k; p++)
      for (let j = 0; j < n; j++) {
        let s = 0;
        for (let i = 0; i < m; i++) s += gd[i * n + j] * ad[i * k + p];
        b.grad[p * n + j] += s;
      }
  };
  return out;
}

function addBias(a, b) { // a:[m,n], b:[1,n]
  const m = a.r, n = a.c, out = new T(m, n);
  for (let i = 0; i < m; i++) for (let j = 0; j < n; j++) out.data[i * n + j] = a.data[i * n + j] + b.data[j];
  out._parents = [a, b];
  out._backward = () => {
    for (let i = 0; i < m; i++) for (let j = 0; j < n; j++) {
      a.grad[i * n + j] += out.grad[i * n + j];
      b.grad[j] += out.grad[i * n + j];
    }
  };
  return out;
}

function add(a, b) { // same shape
  const out = new T(a.r, a.c);
  for (let i = 0; i < a.data.length; i++) out.data[i] = a.data[i] + b.data[i];
  out._parents = [a, b];
  out._backward = () => {
    for (let i = 0; i < a.data.length; i++) { a.grad[i] += out.grad[i]; b.grad[i] += out.grad[i]; }
  };
  return out;
}

function scale(a, s) {
  const out = new T(a.r, a.c);
  for (let i = 0; i < a.data.length; i++) out.data[i] = a.data[i] * s;
  out._parents = [a];
  out._backward = () => { for (let i = 0; i < a.data.length; i++) a.grad[i] += out.grad[i] * s; };
  return out;
}

function gelu(a) {
  const out = new T(a.r, a.c);
  const c = Math.sqrt(2 / Math.PI);
  for (let i = 0; i < a.data.length; i++) {
    const x = a.data[i];
    out.data[i] = 0.5 * x * (1 + Math.tanh(c * (x + 0.044715 * x * x * x)));
  }
  out._parents = [a];
  out._backward = () => {
    for (let i = 0; i < a.data.length; i++) {
      const x = a.data[i];
      const t = Math.tanh(c * (x + 0.044715 * x * x * x));
      const dt = c * (1 + 3 * 0.044715 * x * x) * (1 - t * t);
      const d = 0.5 * (1 + t) + 0.5 * x * dt;
      a.grad[i] += out.grad[i] * d;
    }
  };
  return out;
}

function softmaxRows(a) { // [m,n] softmax over cols
  const m = a.r, n = a.c, out = new T(m, n);
  for (let i = 0; i < m; i++) {
    let mx = -Infinity;
    for (let j = 0; j < n; j++) mx = Math.max(mx, a.data[i * n + j]);
    let sum = 0;
    for (let j = 0; j < n; j++) { const e = Math.exp(a.data[i * n + j] - mx); out.data[i * n + j] = e; sum += e; }
    for (let j = 0; j < n; j++) out.data[i * n + j] /= sum;
  }
  out._parents = [a];
  out._backward = () => {
    for (let i = 0; i < m; i++) {
      let dot = 0;
      for (let j = 0; j < n; j++) dot += out.grad[i * n + j] * out.data[i * n + j];
      for (let j = 0; j < n; j++) {
        const y = out.data[i * n + j];
        a.grad[i * n + j] += y * (out.grad[i * n + j] - dot);
      }
    }
  };
  return out;
}

function transpose(a) {
  const out = new T(a.c, a.r);
  for (let i = 0; i < a.r; i++) for (let j = 0; j < a.c; j++) out.data[j * a.r + i] = a.data[i * a.c + j];
  out._parents = [a];
  out._backward = () => {
    for (let i = 0; i < a.r; i++) for (let j = 0; j < a.c; j++) a.grad[i * a.c + j] += out.grad[j * a.r + i];
  };
  return out;
}

function sliceRows(a, start, end) { // [start,end)
  const m = end - start, n = a.c, out = new T(m, n);
  for (let i = 0; i < m; i++) for (let j = 0; j < n; j++) out.data[i * n + j] = a.data[(start + i) * n + j];
  out._parents = [a];
  out._backward = () => {
    for (let i = 0; i < m; i++) for (let j = 0; j < n; j++) a.grad[(start + i) * n + j] += out.grad[i * n + j];
  };
  return out;
}

function concatCols(mats) { // list of [m,ci] -> [m, sum ci]
  const m = mats[0].r; let tot = 0; for (const x of mats) tot += x.c;
  const out = new T(m, tot);
  let off = 0;
  for (const x of mats) {
    for (let i = 0; i < m; i++) for (let j = 0; j < x.c; j++) out.data[i * tot + off + j] = x.data[i * x.c + j];
    off += x.c;
  }
  out._parents = mats.slice();
  out._backward = () => {
    let o = 0;
    for (const x of mats) {
      for (let i = 0; i < m; i++) for (let j = 0; j < x.c; j++) x.grad[i * x.c + j] += out.grad[i * tot + o + j];
      o += x.c;
    }
  };
  return out;
}

function concatRows(a, b) { // [ma,n] , [mb,n] -> [ma+mb,n]
  const n = a.c, out = new T(a.r + b.r, n);
  out.data.set(a.data, 0); out.data.set(b.data, a.r * n);
  out._parents = [a, b];
  out._backward = () => {
    for (let i = 0; i < a.data.length; i++) a.grad[i] += out.grad[i];
    for (let i = 0; i < b.data.length; i++) b.grad[i] += out.grad[a.data.length + i];
  };
  return out;
}

// layer norm (row-wise)
function layerNorm(a, gain, bias) {
  const m = a.r, n = a.c, out = new T(m, n);
  const mean = new Float64Array(m), inv = new Float64Array(m);
  for (let i = 0; i < m; i++) {
    let mu = 0; for (let j = 0; j < n; j++) mu += a.data[i * n + j]; mu /= n;
    let v = 0; for (let j = 0; j < n; j++) { const d = a.data[i * n + j] - mu; v += d * d; } v /= n;
    const iv = 1 / Math.sqrt(v + 1e-5); mean[i] = mu; inv[i] = iv;
    for (let j = 0; j < n; j++) out.data[i * n + j] = (a.data[i * n + j] - mu) * iv * gain.data[j] + bias.data[j];
  }
  out._parents = [a, gain, bias];
  out._backward = () => {
    for (let i = 0; i < m; i++) {
      const iv = inv[i];
      let dnorm_sum = 0, dnorm_xhat = 0;
      const xhat = new Float64Array(n), dnorm = new Float64Array(n);
      for (let j = 0; j < n; j++) {
        xhat[j] = (a.data[i * n + j] - mean[i]) * iv;
        dnorm[j] = out.grad[i * n + j] * gain.data[j];
        dnorm_sum += dnorm[j]; dnorm_xhat += dnorm[j] * xhat[j];
        gain.grad[j] += out.grad[i * n + j] * xhat[j];
        bias.grad[j] += out.grad[i * n + j];
      }
      for (let j = 0; j < n; j++) {
        a.grad[i * n + j] += iv / n * (n * dnorm[j] - dnorm_sum - xhat[j] * dnorm_xhat);
      }
    }
  };
  return out;
}

// Gaussian negative-log-likelihood of targets y under N(mean, exp(logvar))
function gaussianNLL(mean, logvar, y) { // all [m,1]
  const m = mean.r, out = new T(1, 1);
  let loss = 0;
  for (let i = 0; i < m; i++) {
    const mu = mean.data[i], lv = logvar.data[i], t = y.data[i];
    const iv = Math.exp(-lv);
    loss += 0.5 * (lv + (t - mu) * (t - mu) * iv + Math.log(2 * Math.PI));
  }
  out.data[0] = loss / m;
  out._parents = [mean, logvar];
  out._backward = () => {
    const g = out.grad[0] / m;
    for (let i = 0; i < m; i++) {
      const mu = mean.data[i], lv = logvar.data[i], t = y.data[i];
      const iv = Math.exp(-lv);
      mean.grad[i] += g * (-(t - mu) * iv);
      logvar.grad[i] += g * 0.5 * (1 - (t - mu) * (t - mu) * iv);
    }
  };
  return out;
}

// ---------- Adam optimizer ---------------------------------------------------
class Adam {
  constructor(params, lr = 2e-3, b1 = 0.9, b2 = 0.999) {
    this.params = params; this.lr = lr; this.b1 = b1; this.b2 = b2; this.t = 0;
    this.m = params.map(p => new Float64Array(p.data.length));
    this.v = params.map(p => new Float64Array(p.data.length));
  }
  step() {
    this.t++;
    const { b1, b2, lr } = this;
    const bc1 = 1 - Math.pow(b1, this.t), bc2 = 1 - Math.pow(b2, this.t);
    for (let k = 0; k < this.params.length; k++) {
      const p = this.params[k], m = this.m[k], v = this.v[k];
      for (let i = 0; i < p.data.length; i++) {
        const g = p.grad[i];
        m[i] = b1 * m[i] + (1 - b1) * g;
        v[i] = b2 * v[i] + (1 - b2) * g * g;
        p.data[i] -= lr * (m[i] / bc1) / (Math.sqrt(v[i] / bc2) + 1e-8);
      }
    }
  }
  zeroGrad() { for (const p of this.params) p.grad.fill(0); }
}

// ============================================================================
//  PFN — a cross-attention set transformer.
//  Tokens = [ context rows (x,y) ; query rows (x) ]. Keys/Values come ONLY from
//  context tokens, so every token reads the labeled set. Query tokens are read
//  out to a predictive Gaussian (mean, logvar). One forward pass = one dataset.
// ============================================================================
class PFN {
  constructor(cfg = {}) {
    this.d = cfg.d || 40;
    this.nLayers = cfg.nLayers || 2;
    this.nHeads = cfg.nHeads || 2;
    this.dh = this.d / this.nHeads;
    const rng = makeRNG(cfg.seed || 42);
    this.rng = rng;
    const s = (a, b) => Math.sqrt(2 / (a + b));
    this.P = {};
    const reg = (name, r, c, sc) => (this.P[name] = T.randn(r, c, rng, sc));
    // embeddings: context (x,y)->d ; query (x)->d
    reg('embC_w', 2, this.d, s(2, this.d)); reg('embC_b', 1, this.d, 0);
    reg('embQ_w', 1, this.d, s(1, this.d)); reg('embQ_b', 1, this.d, 0);
    for (let l = 0; l < this.nLayers; l++) {
      reg(`Wq${l}`, this.d, this.d, s(this.d, this.d));
      reg(`Wk${l}`, this.d, this.d, s(this.d, this.d));
      reg(`Wv${l}`, this.d, this.d, s(this.d, this.d));
      reg(`Wo${l}`, this.d, this.d, s(this.d, this.d));
      reg(`ln1g${l}`, 1, this.d, 0); reg(`ln2g${l}`, 1, this.d, 0);
      reg(`ln1b${l}`, 1, this.d, 0); reg(`ln2b${l}`, 1, this.d, 0);
      this.P[`ln1g${l}`].data.fill(1); this.P[`ln2g${l}`].data.fill(1);
      reg(`ff1${l}`, this.d, this.d * 2, s(this.d, this.d * 2)); reg(`ff1b${l}`, 1, this.d * 2, 0);
      reg(`ff2${l}`, this.d * 2, this.d, s(this.d * 2, this.d)); reg(`ff2b${l}`, 1, this.d, 0);
    }
    reg('head', this.d, 2, s(this.d, 2)); reg('head_b', 1, 2, 0);
  }
  params() { return Object.values(this.P); }

  // xC:[n,1], yC:[n,1], xQ:[q,1] -> {mean:[q,1], logvar:[q,1]}
  forward(xC, yC, xQ) {
    const P = this.P, n = xC.r, q = xQ.r;
    // embed context: concat [x,y]
    const cxy = concatCols([xC, yC]);
    let ctx = gelu(addBias(matmul(cxy, P.embC_w), P.embC_b));
    let qry = gelu(addBias(matmul(xQ, P.embQ_w), P.embQ_b));
    for (let l = 0; l < this.nLayers; l++) {
      let tokens = concatRows(ctx, qry);              // [n+q, d]
      const ctxTok = sliceRows(tokens, 0, n);         // keys/values source
      const Qh = [], Kh = [], Vh = [];
      const Q = matmul(tokens, P[`Wq${l}`]);
      const K = matmul(ctxTok, P[`Wk${l}`]);
      const V = matmul(ctxTok, P[`Wv${l}`]);
      const heads = [];
      for (let h = 0; h < this.nHeads; h++) {
        const qh = sliceCols(Q, h * this.dh, (h + 1) * this.dh);
        const kh = sliceCols(K, h * this.dh, (h + 1) * this.dh);
        const vh = sliceCols(V, h * this.dh, (h + 1) * this.dh);
        const scores = scale(matmul(qh, transpose(kh)), 1 / Math.sqrt(this.dh));
        const attn = softmaxRows(scores);
        heads.push(matmul(attn, vh));
        if (h === 0) this._lastAttn = attn; // stash for viz (query rows)
      }
      const concat = this.nHeads === 1 ? heads[0] : concatCols(heads);
      const attnOut = matmul(concat, P[`Wo${l}`]);
      tokens = layerNorm(add(tokens, attnOut), P[`ln1g${l}`], P[`ln1b${l}`]);
      // feed-forward
      const ff = matmul(gelu(addBias(matmul(tokens, P[`ff1${l}`]), P[`ff1b${l}`])), P[`ff2${l}`]);
      const ffOut = addBias(ff, P[`ff2b${l}`]);
      tokens = layerNorm(add(tokens, ffOut), P[`ln2g${l}`], P[`ln2b${l}`]);
      ctx = sliceRows(tokens, 0, n);
      qry = sliceRows(tokens, n, n + q);
    }
    const out = addBias(matmul(qry, P.head), P.head_b); // [q,2]
    const mean = sliceCols(out, 0, 1);
    const logvar = sliceCols(out, 1, 2);
    return { mean, logvar };
  }
}

function sliceCols(a, start, end) {
  const m = a.r, w = end - start, out = new T(m, w);
  for (let i = 0; i < m; i++) for (let j = 0; j < w; j++) out.data[i * w + j] = a.data[i * a.c + start + j];
  out._parents = [a];
  out._backward = () => {
    for (let i = 0; i < m; i++) for (let j = 0; j < w; j++) a.grad[i * a.c + start + j] += out.grad[i * w + j];
  };
  return out;
}

// ============================================================================
//  GP prior — sample tasks; and the EXACT posterior predictive (ground truth).
// ============================================================================
function rbf(a, b, ell, sf2) { const d = a - b; return sf2 * Math.exp(-0.5 * d * d / (ell * ell)); }

// Cholesky of SPD matrix (n x n, row-major Float64Array)
function cholesky(A, n) {
  const L = new Float64Array(n * n);
  for (let i = 0; i < n; i++) {
    for (let j = 0; j <= i; j++) {
      let s = A[i * n + j];
      for (let k = 0; k < j; k++) s -= L[i * n + k] * L[j * n + k];
      if (i === j) L[i * n + j] = Math.sqrt(Math.max(s, 1e-12));
      else L[i * n + j] = s / L[j * n + j];
    }
  }
  return L;
}
function cholSolve(L, n, b) { // solve (L L^T) x = b
  const y = new Float64Array(n);
  for (let i = 0; i < n; i++) { let s = b[i]; for (let k = 0; k < i; k++) s -= L[i * n + k] * y[k]; y[i] = s / L[i * n + i]; }
  const x = new Float64Array(n);
  for (let i = n - 1; i >= 0; i--) { let s = y[i]; for (let k = i + 1; k < n; k++) s -= L[k * n + i] * x[k]; x[i] = s / L[i * n + i]; }
  return x;
}

// Sample a GP function value vector at points xs (deterministic given rng).
function sampleGP(xs, ell, sf2, noise, rng) {
  const n = xs.length, K = new Float64Array(n * n);
  for (let i = 0; i < n; i++) for (let j = 0; j < n; j++) K[i * n + j] = rbf(xs[i], xs[j], ell, sf2) + (i === j ? 1e-6 : 0);
  const L = cholesky(K, n);
  const z = new Float64Array(n); for (let i = 0; i < n; i++) z[i] = rng.normal();
  const f = new Float64Array(n);
  for (let i = 0; i < n; i++) { let s = 0; for (let k = 0; k <= i; k++) s += L[i * n + k] * z[k]; f[i] = s; }
  const y = new Float64Array(n); for (let i = 0; i < n; i++) y[i] = f[i] + rng.normal(0, Math.sqrt(noise));
  return { f, y };
}

// Exact GP posterior predictive at test points, given context (xc,yc).
function gpPosterior(xc, yc, xt, ell, sf2, noise) {
  const n = xc.length, K = new Float64Array(n * n);
  for (let i = 0; i < n; i++) for (let j = 0; j < n; j++) K[i * n + j] = rbf(xc[i], xc[j], ell, sf2) + (i === j ? noise : 0);
  const L = cholesky(K, n);
  const alpha = cholSolve(L, n, Float64Array.from(yc));
  const mean = new Float64Array(xt.length), varr = new Float64Array(xt.length);
  for (let t = 0; t < xt.length; t++) {
    const ks = new Float64Array(n);
    for (let i = 0; i < n; i++) ks[i] = rbf(xc[i], xt[t], ell, sf2);
    let mu = 0; for (let i = 0; i < n; i++) mu += ks[i] * alpha[i];
    const vsol = cholSolve(L, n, ks);
    let kv = 0; for (let i = 0; i < n; i++) kv += ks[i] * vsol[i];
    mean[t] = mu; varr[t] = Math.max(sf2 - kv + noise, 1e-9);
  }
  return { mean, varr };
}

// ---------- data helpers -----------------------------------------------------
// Sample a training task for the PFN from the GP prior over [-3,3].
function sampleTask(rng, cfg) {
  const nCtx = cfg.nCtxMin + Math.floor(rng() * (cfg.nCtxMax - cfg.nCtxMin + 1));
  const nTgt = cfg.nTgt;
  const N = nCtx + nTgt;
  const xs = [];
  for (let i = 0; i < N; i++) xs.push(-3 + 6 * rng());
  // randomize prior hyperparams within a band (so PFN meta-learns a prior family)
  const ell = cfg.ellFixed != null ? cfg.ellFixed : (cfg.ellMin + rng() * (cfg.ellMax - cfg.ellMin));
  const sf2 = cfg.sf2 != null ? cfg.sf2 : 1.0;
  const noise = cfg.noise != null ? cfg.noise : 0.05;
  const { y } = sampleGP(xs, ell, sf2, noise, rng);
  return {
    xC: xs.slice(0, nCtx), yC: Array.from(y.slice(0, nCtx)),
    xT: xs.slice(nCtx), yT: Array.from(y.slice(nCtx)),
    ell, sf2, noise
  };
}

// convert flat arrays to column tensors
const col = (arr) => { const t = new T(arr.length, 1); for (let i = 0; i < arr.length; i++) t.data[i] = arr[i]; return t; };

// One meta-training step on a batch of tasks. Returns mean loss.
function metaStep(pfn, opt, rng, cfg) {
  let total = 0;
  for (let b = 0; b < cfg.batch; b++) {
    const task = sampleTask(rng, cfg);
    const { mean, logvar } = pfn.forward(col(task.xC), col(task.yC), col(task.xT));
    const loss = gaussianNLL(mean, logvar, col(task.yT));
    opt.zeroGrad();
    backward(loss);
    // accumulate grads across batch: scale by 1/batch then step once
    if (b === 0) { pfn._acc = pfn.params().map(p => Float64Array.from(p.grad)); }
    else { const P = pfn.params(); for (let k = 0; k < P.length; k++) for (let i = 0; i < P[k].grad.length; i++) pfn._acc[k][i] += P[k].grad[i]; }
    total += loss.data[0];
  }
  const P = pfn.params();
  for (let k = 0; k < P.length; k++) for (let i = 0; i < P[k].grad.length; i++) P[k].grad[i] = pfn._acc[k][i] / cfg.batch;
  opt.step();
  return total / cfg.batch;
}

// ---------- serialization (for shipping a pretrained checkpoint) ------------
function exportWeights(pfn) {
  const o = { cfg: { d: pfn.d, nLayers: pfn.nLayers, nHeads: pfn.nHeads }, P: {} };
  for (const [k, v] of Object.entries(pfn.P)) o.P[k] = { r: v.r, c: v.c, d: Array.from(v.data).map(x => +x.toFixed(5)) };
  return o;
}
function importWeights(pfn, o) {
  for (const [k, v] of Object.entries(o.P)) { pfn.P[k].data = Float64Array.from(v.d); }
  return pfn;
}

if (typeof module !== 'undefined' && module.exports) {
  module.exports = {
    makeRNG, T, backward, matmul, addBias, add, scale, gelu, softmaxRows, transpose,
    sliceRows, sliceCols, concatCols, concatRows, layerNorm, gaussianNLL, Adam, PFN,
    rbf, cholesky, cholSolve, sampleGP, gpPosterior, sampleTask, col, metaStep,
    exportWeights, importWeights
  };
}
