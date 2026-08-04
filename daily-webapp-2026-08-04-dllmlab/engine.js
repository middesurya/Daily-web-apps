/* ============================================================================
 * dLLMLab engine — a tiny masked (absorbing-state) DIFFUSION LANGUAGE MODEL
 * trained from scratch in the browser with a hand-written reverse-mode autograd.
 *
 * Architecture: a small bidirectional Transformer (no causal mask) that, given a
 * partially-[MASK]ed sequence, predicts a distribution over the vocabulary at
 * every position. Training follows the MDLM / LLaDA absorbing-state recipe:
 *   forward:  x_t = each token independently replaced by [MASK] w.p. t,  t~U(0,1)
 *   loss:     (1/t) * mean cross-entropy over the MASKED positions only
 *   sampling: start all-[MASK], iteratively unmask from t=1 -> 0 using either
 *             random or low-confidence remasking (LLaDA), optionally block-wise.
 *
 * Everything is dependency-free and runs on plain Float64Array matrices.
 * ==========================================================================*/
'use strict';

// ---- deterministic RNG (mulberry32) so runs are reproducible --------------
function makeRNG(seed) {
  let a = seed >>> 0;
  return function () {
    a |= 0; a = (a + 0x6D2B79F5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}
function gaussian(rng) {
  let u = 0, v = 0;
  while (u === 0) u = rng();
  while (v === 0) v = rng();
  return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * v);
}

// ============================================================================
// Autograd core. A Tensor is a dense matrix [rows, cols] with a gradient buffer
// and a closure that pushes grad to its parents. Backprop = reverse topo walk.
// ============================================================================
class T {
  constructor(rows, cols, data) {
    this.r = rows; this.c = cols;
    this.data = data || new Float64Array(rows * cols);
    this.grad = new Float64Array(rows * cols);
    this._back = null;      // function(): void
    this._prev = [];        // parent Tensors
    this.param = false;     // is a learnable parameter?
  }
  static param(rows, cols, data) { const t = new T(rows, cols, data); t.param = true; return t; }
  zeroGrad() { this.grad.fill(0); }
}

// Build a child tensor wired into the graph.
function make(rows, cols, prev, back) {
  const t = new T(rows, cols);
  t._prev = prev; t._back = back;
  return t;
}

function backward(loss) {
  // topological order
  const topo = [], seen = new Set();
  (function build(v) {
    if (seen.has(v)) return; seen.add(v);
    for (const p of v._prev) build(p);
    topo.push(v);
  })(loss);
  for (const v of topo) v.grad.fill(0);
  loss.grad[0] = 1;
  for (let i = topo.length - 1; i >= 0; i--) if (topo[i]._back) topo[i]._back();
}

// ---- ops -------------------------------------------------------------------
// C = A @ B ; A:[n,k] B:[k,m] -> [n,m]
function matmul(A, B) {
  const n = A.r, k = A.c, m = B.c;
  const out = make(n, m, [A, B], null);
  const a = A.data, b = B.data, o = out.data;
  for (let i = 0; i < n; i++) {
    for (let p = 0; p < k; p++) {
      const av = a[i * k + p]; if (av === 0) continue;
      const bo = p * m, io = i * m;
      for (let j = 0; j < m; j++) o[io + j] += av * b[bo + j];
    }
  }
  out._back = () => {
    const og = out.grad, ag = A.grad, bg = B.grad;
    for (let i = 0; i < n; i++) {
      for (let p = 0; p < k; p++) {
        let s = 0; const bo = p * m, io = i * m;
        for (let j = 0; j < m; j++) s += og[io + j] * b[bo + j];
        ag[i * k + p] += s;
      }
    }
    for (let p = 0; p < k; p++) {
      for (let j = 0; j < m; j++) {
        let s = 0;
        for (let i = 0; i < n; i++) s += A.data[i * k + p] * og[i * m + j];
        bg[p * m + j] += s;
      }
    }
  };
  return out;
}

// add a bias row vector b:[1,m] to each row of A:[n,m]
function addBias(A, b) {
  const n = A.r, m = A.c;
  const out = make(n, m, [A, b], null);
  for (let i = 0; i < n; i++) for (let j = 0; j < m; j++) out.data[i * m + j] = A.data[i * m + j] + b.data[j];
  out._back = () => {
    for (let i = 0; i < n * m; i++) A.grad[i] += out.grad[i];
    for (let j = 0; j < m; j++) { let s = 0; for (let i = 0; i < n; i++) s += out.grad[i * m + j]; b.grad[j] += s; }
  };
  return out;
}

// elementwise add, same shape (residual)
function add(A, B) {
  const out = make(A.r, A.c, [A, B], null);
  for (let i = 0; i < A.data.length; i++) out.data[i] = A.data[i] + B.data[i];
  out._back = () => { for (let i = 0; i < out.grad.length; i++) { A.grad[i] += out.grad[i]; B.grad[i] += out.grad[i]; } };
  return out;
}

function scale(A, s) {
  const out = make(A.r, A.c, [A], null);
  for (let i = 0; i < A.data.length; i++) out.data[i] = A.data[i] * s;
  out._back = () => { for (let i = 0; i < out.grad.length; i++) A.grad[i] += out.grad[i] * s; };
  return out;
}

// GELU (tanh approximation)
function gelu(A) {
  const out = make(A.r, A.c, [A], null);
  const c = Math.sqrt(2 / Math.PI);
  const x = A.data, o = out.data;
  for (let i = 0; i < x.length; i++) {
    const v = x[i];
    o[i] = 0.5 * v * (1 + Math.tanh(c * (v + 0.044715 * v * v * v)));
  }
  out._back = () => {
    for (let i = 0; i < x.length; i++) {
      const v = x[i];
      const t = Math.tanh(c * (v + 0.044715 * v * v * v));
      const sech2 = 1 - t * t;
      const dg = 0.5 * (1 + t) + 0.5 * v * sech2 * c * (1 + 3 * 0.044715 * v * v);
      A.grad[i] += out.grad[i] * dg;
    }
  };
  return out;
}

// LayerNorm over each row, with gain g:[1,d] and bias b:[1,d]
function layerNorm(A, g, b) {
  const n = A.r, d = A.c, out = make(n, d, [A, g, b], null);
  const mean = new Float64Array(n), inv = new Float64Array(n);
  const eps = 1e-5;
  for (let i = 0; i < n; i++) {
    let mu = 0; for (let j = 0; j < d; j++) mu += A.data[i * d + j]; mu /= d;
    let va = 0; for (let j = 0; j < d; j++) { const dd = A.data[i * d + j] - mu; va += dd * dd; } va /= d;
    const iv = 1 / Math.sqrt(va + eps); mean[i] = mu; inv[i] = iv;
    for (let j = 0; j < d; j++) out.data[i * d + j] = (A.data[i * d + j] - mu) * iv * g.data[j] + b.data[j];
  }
  out._back = () => {
    for (let i = 0; i < n; i++) {
      const iv = inv[i], mu = mean[i];
      // xhat and grads wrt xhat
      let sum_dy = 0, sum_dy_xhat = 0;
      const dxhat = new Float64Array(d), xhat = new Float64Array(d);
      for (let j = 0; j < d; j++) {
        const xh = (A.data[i * d + j] - mu) * iv; xhat[j] = xh;
        const og = out.grad[i * d + j];
        g.grad[j] += og * xh; b.grad[j] += og;
        const dxh = og * g.data[j]; dxhat[j] = dxh;
        sum_dy += dxh; sum_dy_xhat += dxh * xh;
      }
      for (let j = 0; j < d; j++) {
        A.grad[i * d + j] += (iv / d) * (d * dxhat[j] - sum_dy - xhat[j] * sum_dy_xhat);
      }
    }
  };
  return out;
}

// slice columns [c0, c1) from A -> [n, c1-c0]
function sliceCols(A, c0, c1) {
  const n = A.r, d = A.c, w = c1 - c0, out = make(n, w, [A], null);
  for (let i = 0; i < n; i++) for (let j = 0; j < w; j++) out.data[i * w + j] = A.data[i * d + (c0 + j)];
  out._back = () => { for (let i = 0; i < n; i++) for (let j = 0; j < w; j++) A.grad[i * d + (c0 + j)] += out.grad[i * w + j]; };
  return out;
}

// concat list of [n, *] tensors along columns
function concatCols(list) {
  const n = list[0].r; let total = 0; for (const t of list) total += t.c;
  const out = make(n, total, list.slice(), null);
  let off = 0;
  for (const t of list) {
    for (let i = 0; i < n; i++) for (let j = 0; j < t.c; j++) out.data[i * total + off + j] = t.data[i * t.c + j];
    off += t.c;
  }
  out._back = () => {
    let o = 0;
    for (const t of list) { for (let i = 0; i < n; i++) for (let j = 0; j < t.c; j++) t.grad[i * t.c + j] += out.grad[i * total + o + j]; o += t.c; }
  };
  return out;
}

// row-wise softmax with optional additive mask (mask same shape, -Inf for blocked)
function rowSoftmax(A) {
  const n = A.r, m = A.c, out = make(n, m, [A], null);
  for (let i = 0; i < n; i++) {
    let mx = -Infinity; for (let j = 0; j < m; j++) mx = Math.max(mx, A.data[i * m + j]);
    let s = 0; for (let j = 0; j < m; j++) { const e = Math.exp(A.data[i * m + j] - mx); out.data[i * m + j] = e; s += e; }
    for (let j = 0; j < m; j++) out.data[i * m + j] /= s;
  }
  out._back = () => {
    for (let i = 0; i < n; i++) {
      let dot = 0; for (let j = 0; j < m; j++) dot += out.grad[i * m + j] * out.data[i * m + j];
      for (let j = 0; j < m; j++) A.grad[i * m + j] += out.data[i * m + j] * (out.grad[i * m + j] - dot);
    }
  };
  return out;
}

// ============================================================================
// Model: token embedding + learned positional embedding + N transformer blocks
// (bidirectional multi-head self-attention) + final LN + tied/untied head.
// ============================================================================
class Model {
  constructor(cfg, rng) {
    this.cfg = cfg; this.rng = rng;
    const { vocab, dModel, nHeads, nLayers, dFF, maxLen } = cfg;
    this.params = [];
    const P = (r, c, scalev) => {
      const t = T.param(r, c);
      for (let i = 0; i < r * c; i++) t.data[i] = gaussian(rng) * scalev;
      this.params.push(t); return t;
    };
    const ones = (r, c) => { const t = T.param(r, c); t.data.fill(1); this.params.push(t); return t; };
    const zeros = (r, c) => { const t = T.param(r, c); this.params.push(t); return t; };

    this.tok = P(vocab, dModel, 0.02);      // token embedding
    this.pos = P(maxLen, dModel, 0.02);     // positional embedding
    this.blocks = [];
    const dh = dModel / nHeads;
    for (let l = 0; l < nLayers; l++) {
      this.blocks.push({
        ln1g: ones(1, dModel), ln1b: zeros(1, dModel),
        Wq: P(dModel, dModel, 1 / Math.sqrt(dModel)), bq: zeros(1, dModel),
        Wk: P(dModel, dModel, 1 / Math.sqrt(dModel)), bk: zeros(1, dModel),
        Wv: P(dModel, dModel, 1 / Math.sqrt(dModel)), bv: zeros(1, dModel),
        Wo: P(dModel, dModel, 1 / Math.sqrt(dModel)), bo: zeros(1, dModel),
        ln2g: ones(1, dModel), ln2b: zeros(1, dModel),
        W1: P(dModel, dFF, 1 / Math.sqrt(dModel)), b1: zeros(1, dFF),
        W2: P(dFF, dModel, 1 / Math.sqrt(dFF)), b2: zeros(1, dModel),
      });
    }
    this.lnfg = ones(1, dModel); this.lnfb = zeros(1, dModel);
    this.head = P(dModel, vocab, 1 / Math.sqrt(dModel));
    this.headb = zeros(1, vocab);
    this.nParams = this.params.reduce((s, p) => s + p.data.length, 0);
  }

  // forward: ids Int array length L (values in [0,vocab)). returns logits Tensor [L, vocab]
  forward(ids) {
    const { dModel, nHeads } = this.cfg; const L = ids.length; const dh = dModel / nHeads;
    // embed (bind to a stable const — the `x` variable is reassigned by residuals)
    const emb = new T(L, dModel);
    for (let i = 0; i < L; i++) {
      const tr = ids[i] * dModel, pr = i * dModel;
      for (let j = 0; j < dModel; j++) emb.data[i * dModel + j] = this.tok.data[tr + j] + this.pos.data[pr + j];
    }
    const tokT = this.tok, posT = this.pos, ids0 = ids.slice();
    emb._prev = [tokT, posT];
    emb._back = () => {
      for (let i = 0; i < L; i++) {
        const tr = ids0[i] * dModel, pr = i * dModel;
        for (let j = 0; j < dModel; j++) { const g = emb.grad[i * dModel + j]; tokT.grad[tr + j] += g; posT.grad[pr + j] += g; }
      }
    };
    let x = emb;

    for (const blk of this.blocks) {
      const h = layerNorm(x, blk.ln1g, blk.ln1b);
      const Q = addBias(matmul(h, blk.Wq), blk.bq);
      const K = addBias(matmul(h, blk.Wk), blk.bk);
      const V = addBias(matmul(h, blk.Wv), blk.bv);
      const heads = [];
      for (let hd = 0; hd < nHeads; hd++) {
        const qh = sliceCols(Q, hd * dh, (hd + 1) * dh);
        const kh = sliceCols(K, hd * dh, (hd + 1) * dh);
        const vh = sliceCols(V, hd * dh, (hd + 1) * dh);
        let scores = matmul(qh, transpose(kh));        // [L,L]
        scores = scale(scores, 1 / Math.sqrt(dh));
        const att = rowSoftmax(scores);                 // bidirectional (no mask)
        heads.push(matmul(att, vh));                    // [L,dh]
      }
      const concat = nHeads === 1 ? heads[0] : concatCols(heads);
      const attnOut = addBias(matmul(concat, blk.Wo), blk.bo);
      x = add(x, attnOut);                              // residual
      const h2 = layerNorm(x, blk.ln2g, blk.ln2b);
      const ff = addBias(matmul(gelu(addBias(matmul(h2, blk.W1), blk.b1)), blk.W2), blk.b2);
      x = add(x, ff);
    }
    const xf = layerNorm(x, this.lnfg, this.lnfb);
    const logits = addBias(matmul(xf, this.head), this.headb);
    return logits;
  }
}

// transpose [n,m] -> [m,n]
function transpose(A) {
  const n = A.r, m = A.c, out = make(m, n, [A], null);
  for (let i = 0; i < n; i++) for (let j = 0; j < m; j++) out.data[j * n + i] = A.data[i * m + j];
  out._back = () => { for (let i = 0; i < n; i++) for (let j = 0; j < m; j++) A.grad[i * m + j] += out.grad[j * n + i]; };
  return out;
}

// masked cross-entropy: logits [L,vocab], targets Int[L], maskFlags bool[L]
// returns { loss: Tensor[1,1], nMasked }
function maskedCE(logits, targets, maskFlags, weight) {
  const L = logits.r, V = logits.c;
  // softmax computed internally (NOT as a graph node) so the CE gradient wrt
  // the logits is exactly (p - onehot); routing through a rowSoftmax node would
  // apply the softmax Jacobian a second time.
  const probs = new Float64Array(L * V);
  const out = make(1, 1, [logits], null);
  let loss = 0, nM = 0;
  for (let i = 0; i < L; i++) {
    let mx = -Infinity; for (let j = 0; j < V; j++) mx = Math.max(mx, logits.data[i * V + j]);
    let s = 0; for (let j = 0; j < V; j++) { const e = Math.exp(logits.data[i * V + j] - mx); probs[i * V + j] = e; s += e; }
    for (let j = 0; j < V; j++) probs[i * V + j] /= s;
    if (maskFlags[i]) { nM++; loss += -Math.log(Math.max(probs[i * V + targets[i]], 1e-12)); }
  }
  const denom = Math.max(nM, 1);
  out.data[0] = (loss / denom) * weight;
  out.probs = probs;                 // exposed for confidence read-out
  out._back = () => {
    const g = out.grad[0] * weight / denom;
    for (let i = 0; i < L; i++) if (maskFlags[i]) {
      for (let j = 0; j < V; j++) logits.grad[i * V + j] += g * (probs[i * V + j] - (j === targets[i] ? 1 : 0));
    }
  };
  return { loss: out, nMasked: nM, probs };
}

// ---- Adam optimizer --------------------------------------------------------
class Adam {
  constructor(params, lr, b1 = 0.9, b2 = 0.999, wd = 0.0) {
    this.params = params; this.lr = lr; this.b1 = b1; this.b2 = b2; this.wd = wd; this.t = 0;
    this.m = params.map(p => new Float64Array(p.data.length));
    this.v = params.map(p => new Float64Array(p.data.length));
  }
  step() {
    this.t++;
    const bc1 = 1 - Math.pow(this.b1, this.t), bc2 = 1 - Math.pow(this.b2, this.t);
    for (let k = 0; k < this.params.length; k++) {
      const p = this.params[k], m = this.m[k], v = this.v[k];
      for (let i = 0; i < p.data.length; i++) {
        let g = p.grad[i] + this.wd * p.data[i];
        m[i] = this.b1 * m[i] + (1 - this.b1) * g;
        v[i] = this.b2 * v[i] + (1 - this.b2) * g * g;
        const mh = m[i] / bc1, vh = v[i] / bc2;
        p.data[i] -= this.lr * mh / (Math.sqrt(vh) + 1e-8);
      }
    }
  }
}

const ENGINE_EXPORTS = {
  T, make, backward, matmul, addBias, add, scale, gelu, layerNorm, sliceCols,
  concatCols, rowSoftmax, transpose, maskedCE, Model, Adam, makeRNG, gaussian
};
if (typeof module !== 'undefined') module.exports = ENGINE_EXPORTS;
if (typeof self !== 'undefined') self.ENG = ENGINE_EXPORTS;
