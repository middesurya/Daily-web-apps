/* =====================================================================
   DiffusionLMLab — core engine
   A tiny reverse-mode tensor autodiff + a small bidirectional / causal
   transformer + masked-discrete-diffusion and autoregressive training.

   Zero dependencies. This same file is inlined into index.html; it is kept
   standalone so the math can be verified under Node before shipping.
   ===================================================================== */
'use strict';

/* ----------------------------- RNG --------------------------------- */
// Deterministic, seedable PRNG (mulberry32) so runs are reproducible.
function makeRNG(seed) {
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

/* --------------------------- Tensor -------------------------------- */
// 2-D row-major tensor with reverse-mode autodiff. shape = [rows, cols].
let TAPE = null; // when non-null, ops register their backward closures
class T {
  constructor(rows, cols, data) {
    this.rows = rows; this.cols = cols;
    this.data = data || new Float32Array(rows * cols);
    this.grad = null;       // lazily allocated Float32Array
    this._bw = null;        // backward closure
    this._id = T._n++;
  }
  static _n = 0;
  size() { return this.rows * this.cols; }
  ensureGrad() { if (!this.grad) this.grad = new Float32Array(this.rows * this.cols); return this.grad; }
}

// Param: a learnable tensor, always taped.
function param(rows, cols, init) {
  const t = new T(rows, cols);
  if (init) for (let i = 0; i < t.data.length; i++) t.data[i] = init(i);
  return t;
}

// register node on the tape
function rec(out, parents, bw) {
  if (TAPE) { out._bw = bw; out._parents = parents; TAPE.push(out); }
  return out;
}

/* ---- core differentiable ops (manual backward for speed) ---------- */

// linear: x[N,Din] @ W[Din,Dout] + b[1,Dout]  -> [N,Dout]
function linear(x, W, b) {
  const N = x.rows, Din = x.cols, Dout = W.cols;
  const out = new T(N, Dout);
  const xd = x.data, wd = W.data, od = out.data;
  for (let i = 0; i < N; i++) {
    for (let k = 0; k < Din; k++) {
      const xik = xd[i * Din + k];
      if (xik === 0) continue;
      const wrow = k * Dout;
      for (let j = 0; j < Dout; j++) od[i * Dout + j] += xik * wd[wrow + j];
    }
    if (b) for (let j = 0; j < Dout; j++) od[i * Dout + j] += b.data[j];
  }
  return rec(out, b ? [x, W, b] : [x, W], () => {
    const go = out.grad;
    const xg = x.ensureGrad(), wg = W.ensureGrad();
    const bg = b ? b.ensureGrad() : null;
    for (let i = 0; i < N; i++) {
      for (let j = 0; j < Dout; j++) {
        const g = go[i * Dout + j];
        if (g === 0) continue;
        if (bg) bg[j] += g;
        for (let k = 0; k < Din; k++) {
          xg[i * Din + k] += g * wd[k * Dout + j];
          wg[k * Dout + j] += g * xd[i * Din + k];
        }
      }
    }
  });
}

// add two equally-shaped tensors
function add(a, c) {
  const out = new T(a.rows, a.cols);
  for (let i = 0; i < out.data.length; i++) out.data[i] = a.data[i] + c.data[i];
  return rec(out, [a, c], () => {
    const g = out.grad, ag = a.ensureGrad(), cg = c.ensureGrad();
    for (let i = 0; i < g.length; i++) { ag[i] += g[i]; cg[i] += g[i]; }
  });
}

// GELU (tanh approx)
function gelu(x) {
  const out = new T(x.rows, x.cols);
  const c = Math.sqrt(2 / Math.PI);
  const xd = x.data, od = out.data;
  for (let i = 0; i < xd.length; i++) {
    const v = xd[i];
    od[i] = 0.5 * v * (1 + Math.tanh(c * (v + 0.044715 * v * v * v)));
  }
  return rec(out, [x], () => {
    const g = out.grad, xg = x.ensureGrad();
    for (let i = 0; i < xd.length; i++) {
      const v = xd[i];
      const u = c * (v + 0.044715 * v * v * v);
      const th = Math.tanh(u);
      const sech2 = 1 - th * th;
      const dudv = c * (1 + 3 * 0.044715 * v * v);
      const d = 0.5 * (1 + th) + 0.5 * v * sech2 * dudv;
      xg[i] += g[i] * d;
    }
  });
}

// LayerNorm over last dim, with learnable gamma[1,D], beta[1,D]
function layernorm(x, g, b) {
  const N = x.rows, D = x.cols, eps = 1e-5;
  const out = new T(N, D);
  const mean = new Float32Array(N), inv = new Float32Array(N);
  const xd = x.data, od = out.data;
  for (let i = 0; i < N; i++) {
    let m = 0; for (let j = 0; j < D; j++) m += xd[i * D + j]; m /= D; mean[i] = m;
    let v = 0; for (let j = 0; j < D; j++) { const d = xd[i * D + j] - m; v += d * d; } v /= D;
    const iv = 1 / Math.sqrt(v + eps); inv[i] = iv;
    for (let j = 0; j < D; j++) od[i * D + j] = (xd[i * D + j] - m) * iv * g.data[j] + b.data[j];
  }
  return rec(out, [x, g, b], () => {
    const go = out.grad, xg = x.ensureGrad(), gg = g.ensureGrad(), bg = b.ensureGrad();
    for (let i = 0; i < N; i++) {
      const iv = inv[i], m = mean[i];
      let dvar = 0, dmean = 0;
      // grads wrt gamma/beta and accumulate
      const xhat = new Float32Array(D);
      for (let j = 0; j < D; j++) {
        const xh = (xd[i * D + j] - m) * iv; xhat[j] = xh;
        gg[j] += go[i * D + j] * xh;
        bg[j] += go[i * D + j];
      }
      // dL/dxhat
      const dxhat = new Float32Array(D);
      for (let j = 0; j < D; j++) dxhat[j] = go[i * D + j] * g.data[j];
      let sum1 = 0, sum2 = 0;
      for (let j = 0; j < D; j++) { sum1 += dxhat[j]; sum2 += dxhat[j] * xhat[j]; }
      for (let j = 0; j < D; j++) {
        xg[i * D + j] += iv * (dxhat[j] - sum1 / D - xhat[j] * sum2 / D);
      }
    }
  });
}

// Multi-head self-attention (fused, manual backward).
// x:[L,D]; heads H; optional causal mask. Returns [L,D].
function mhsa(x, Wqkv, Wo, H, causal) {
  const L = x.rows, D = x.cols, dh = D / H, scale = 1 / Math.sqrt(dh);
  // qkv projection: [L, 3D]
  const qkv = linear(x, Wqkv, null);
  const q = qkv.data; // share buffer; slices: q at 0, k at D, v at 2D within each row of 3D
  const out = new T(L, D);
  // store per-head attention weights for backward
  const attn = []; // attn[h] is Float32Array(L*L)
  const od = out.data;
  for (let h = 0; h < H; h++) {
    const aw = new Float32Array(L * L);
    for (let i = 0; i < L; i++) {
      const jmax = causal ? i : L - 1;
      // scores
      let mx = -Infinity;
      const sc = new Float32Array(jmax + 1);
      for (let j = 0; j <= jmax; j++) {
        let s = 0;
        for (let d = 0; d < dh; d++) s += q[i * 3 * D + h * dh + d] * q[j * 3 * D + D + h * dh + d];
        s *= scale; sc[j] = s; if (s > mx) mx = s;
      }
      let den = 0;
      for (let j = 0; j <= jmax; j++) { sc[j] = Math.exp(sc[j] - mx); den += sc[j]; }
      for (let j = 0; j <= jmax; j++) { const a = sc[j] / den; aw[i * L + j] = a;
        for (let d = 0; d < dh; d++) od[i * D + h * dh + d] += a * q[j * 3 * D + 2 * D + h * dh + d];
      }
    }
    attn.push(aw);
  }
  // backward through fused attention into qkv — must be taped BEFORE the
  // output projection so it runs AFTER proj's backward fills out.grad.
  rec(out, [qkv], () => {
    const go = out.grad;            // [L,D]
    const qkvg = qkv.ensureGrad();  // [L,3D]
    for (let h = 0; h < H; h++) {
      const aw = attn[h];
      for (let i = 0; i < L; i++) {
        const jmax = causal ? i : L - 1;
        // dL/dv and dL/da
        const da = new Float32Array(jmax + 1);
        for (let j = 0; j <= jmax; j++) {
          const a = aw[i * L + j];
          let dot = 0;
          for (let d = 0; d < dh; d++) {
            const g = go[i * D + h * dh + d];
            qkvg[j * 3 * D + 2 * D + h * dh + d] += g * a;      // dV
            dot += g * q[j * 3 * D + 2 * D + h * dh + d];        // for dA
          }
          da[j] = dot;
        }
        // softmax backward: ds_j = a_j (da_j - sum_k a_k da_k)
        let sumad = 0;
        for (let j = 0; j <= jmax; j++) sumad += aw[i * L + j] * da[j];
        for (let j = 0; j <= jmax; j++) {
          const a = aw[i * L + j];
          const ds = a * (da[j] - sumad) * scale;
          for (let d = 0; d < dh; d++) {
            qkvg[i * 3 * D + h * dh + d] += ds * q[j * 3 * D + D + h * dh + d];  // dQ
            qkvg[j * 3 * D + D + h * dh + d] += ds * q[i * 3 * D + h * dh + d];  // dK
          }
        }
      }
    }
  });
  const proj = linear(out, Wo, null); // [L,D]
  return proj;
}

// Cross-entropy over selected rows. logits:[N,V]; targets:int[N]; weight:float[N]
// Returns scalar loss tensor (1x1). Only rows with weight>0 contribute.
function crossEntropy(logits, targets, weights) {
  const N = logits.rows, V = logits.cols;
  const out = new T(1, 1);
  const probsCache = new Float32Array(N * V);
  let total = 0, wsum = 0;
  const ld = logits.data;
  for (let i = 0; i < N; i++) {
    const w = weights[i];
    let mx = -Infinity;
    for (let j = 0; j < V; j++) if (ld[i * V + j] > mx) mx = ld[i * V + j];
    let den = 0;
    for (let j = 0; j < V; j++) { const e = Math.exp(ld[i * V + j] - mx); probsCache[i * V + j] = e; den += e; }
    for (let j = 0; j < V; j++) probsCache[i * V + j] /= den;
    if (w > 0) { total += -w * Math.log(probsCache[i * V + targets[i]] + 1e-12); wsum += w; }
  }
  out.data[0] = wsum > 0 ? total / wsum : 0;
  return rec(out, [logits], () => {
    const g = out.grad[0] / (wsum > 0 ? wsum : 1);
    const lg = logits.ensureGrad();
    for (let i = 0; i < N; i++) {
      const w = weights[i]; if (w <= 0) continue;
      for (let j = 0; j < V; j++) {
        let d = probsCache[i * V + j]; if (j === targets[i]) d -= 1;
        lg[i * V + j] += g * w * d;
      }
    }
  });
}

/* ---- autodiff driver ---- */
function backward(loss) {
  loss.ensureGrad()[0] = 1;
  for (let i = TAPE.length - 1; i >= 0; i--) { const n = TAPE[i]; if (n._bw) n._bw(); }
}

/* --------------------------- Model --------------------------------- */
class DiffLM {
  constructor(cfg, rng) {
    this.cfg = cfg; const { V, D, H, layers, L } = cfg;
    const s = () => randn(rng);
    const sc = Math.sqrt(1 / D);
    this.tok = param(V, D, () => s() * 0.02);
    this.pos = param(L, D, () => s() * 0.02);
    this.blocks = [];
    for (let l = 0; l < layers; l++) {
      this.blocks.push({
        ln1g: param(1, D, () => 1), ln1b: param(1, D, () => 0),
        Wqkv: param(D, 3 * D, () => s() * sc), Wo: param(D, D, () => s() * sc),
        ln2g: param(1, D, () => 1), ln2b: param(1, D, () => 0),
        W1: param(D, 4 * D, () => s() * sc), b1: param(1, 4 * D, () => 0),
        W2: param(4 * D, D, () => s() * Math.sqrt(1 / (4 * D))), b2: param(1, D, () => 0),
      });
    }
    this.lnfg = param(1, D, () => 1); this.lnfb = param(1, D, () => 0);
    // tied output head reuses tok embedding (W^T)
    this.params = this.collect();
    this.initAdam();
  }
  collect() {
    const ps = [this.tok, this.pos, this.lnfg, this.lnfb];
    for (const b of this.blocks) ps.push(b.ln1g, b.ln1b, b.Wqkv, b.Wo, b.ln2g, b.ln2b, b.W1, b.b1, b.W2, b.b2);
    return ps;
  }
  initAdam() {
    this.m = this.params.map(p => new Float32Array(p.size()));
    this.v = this.params.map(p => new Float32Array(p.size()));
    this.t = 0;
  }
  zeroGrad() { for (const p of this.params) if (p.grad) p.grad.fill(0); }
  // checkpoint helpers — training of these tiny unconditional generators
  // oscillates, so we keep the best-accuracy weights rather than the last.
  snapshot() { return this.params.map(p => Float32Array.from(p.data)); }
  restore(snap) { for (let i = 0; i < this.params.length; i++) this.params[i].data.set(snap[i]); }

  // forward one sequence of token ids -> logits tensor [L, V]
  forward(ids, causal) {
    const { D, H, L, V } = this.cfg;
    let x = new T(L, D);
    for (let i = 0; i < L; i++)
      for (let d = 0; d < D; d++) x.data[i * D + d] = this.tok.data[ids[i] * D + d] + this.pos.data[i * D + d];
    rec(x, [this.tok, this.pos], () => {
      const g = x.grad, tg = this.tok.ensureGrad(), pg = this.pos.ensureGrad();
      for (let i = 0; i < L; i++) for (let d = 0; d < D; d++) {
        const gv = g[i * D + d]; tg[ids[i] * D + d] += gv; pg[i * D + d] += gv;
      }
    });
    for (const b of this.blocks) {
      const a = mhsa(layernorm(x, b.ln1g, b.ln1b), b.Wqkv, b.Wo, H, causal);
      x = add(x, a);
      const h = linear(gelu(linear(layernorm(x, b.ln2g, b.ln2b), b.W1, b.b1)), b.W2, b.b2);
      x = add(x, h);
    }
    x = layernorm(x, this.lnfg, this.lnfb);
    // tied head: logits = x @ tok^T  -> [L,V]
    const out = new T(L, V);
    const xd = x.data, td = this.tok.data, od = out.data;
    for (let i = 0; i < L; i++) for (let vv = 0; vv < V; vv++) {
      let s = 0; for (let d = 0; d < D; d++) s += xd[i * D + d] * td[vv * D + d];
      od[i * V + vv] = s;
    }
    rec(out, [x, this.tok], () => {
      const go = out.grad, xg = x.ensureGrad(), tg = this.tok.ensureGrad();
      for (let i = 0; i < L; i++) for (let vv = 0; vv < V; vv++) {
        const g = go[i * V + vv]; if (g === 0) continue;
        for (let d = 0; d < D; d++) { xg[i * D + d] += g * td[vv * D + d]; tg[vv * D + d] += g * xd[i * D + d]; }
      }
    });
    return out;
  }

  step(lr, beta1 = 0.9, beta2 = 0.999, wd = 0.0) {
    this.t++;
    const b1 = beta1, b2 = beta2, eps = 1e-8;
    const bc1 = 1 - Math.pow(b1, this.t), bc2 = 1 - Math.pow(b2, this.t);
    for (let pi = 0; pi < this.params.length; pi++) {
      const p = this.params[pi]; if (!p.grad) continue;
      const m = this.m[pi], v = this.v[pi], g = p.grad, d = p.data;
      for (let i = 0; i < d.length; i++) {
        let gi = g[i];
        m[i] = b1 * m[i] + (1 - b1) * gi;
        v[i] = b2 * v[i] + (1 - b2) * gi * gi;
        const mh = m[i] / bc1, vh = v[i] / bc2;
        d[i] -= lr * (mh / (Math.sqrt(vh) + eps) + wd * d[i]);
      }
    }
  }
}

/* --------------------------- Tasks --------------------------------- */
// Each task is a small formal "language". A task defines: its vocabulary,
// the MASK id, fixed (never-masked) structural positions, a sampler of clean
// sequences, and a validity checker. The model just learns p(token | context).

// SORT: sort four digits. "abcd>wxyz" (len 9). '>' fixed at position 4.
// vocab: 0..9 (=0..9), '>'=10, MASK=11. Right side = ascending sort of left.
const SORT = (() => {
  const VOCAB = ['0','1','2','3','4','5','6','7','8','9','>','_'];
  const MASK = 11, SEP = 10, L = 9, V = 12;
  const FIXED = { 4: SEP };
  function sample(rng) {
    const ids = new Int32Array(L);
    const a = [];
    for (let i = 0; i < 4; i++) { const d = Math.floor(rng() * 10); a.push(d); ids[i] = d; }
    ids[4] = SEP;
    const s = a.slice().sort((x, y) => x - y);
    for (let i = 0; i < 4; i++) ids[5 + i] = s[i];
    return ids;
  }
  function isCorrect(ids) {
    if (ids[4] !== SEP) return false;
    for (const i of [0,1,2,3,5,6,7,8]) if (ids[i] > 9) return false;
    const left = [ids[0],ids[1],ids[2],ids[3]].sort((a,b)=>a-b);
    const right = [ids[5],ids[6],ids[7],ids[8]];
    for (let i = 0; i < 4; i++) if (left[i] !== right[i]) return false;
    return true;
  }
  return { name:'sort', label:'Sort-4', VOCAB, MASK, FIXED, L, V, sample, isCorrect,
    // infilling: hide an INPUT digit; the sorted output (to its right) determines it.
    infillHide: 0,
    desc:'Sort four digits ascending, "abcd&gt;wxyz" — a harder, more coupled distribution that is slower &amp; less stable to train than Add (a feature, not a bug: watch the curve).' };
})();

// ADD: single-digit addition with two-digit (carry) output. "d+d=dd" (len 6).
// vocab: 0..9, '+'=10, '='=11, MASK=12.
const ADD = (() => {
  const VOCAB = ['0','1','2','3','4','5','6','7','8','9','+','=','_'];
  const MASK = 12, PLUS = 10, EQ = 11, L = 6, V = 13;
  const FIXED = { 1: PLUS, 3: EQ };
  function sample(rng) {
    const a = Math.floor(rng()*10), b = Math.floor(rng()*10), s = a+b;
    return Int32Array.from([a, PLUS, b, EQ, Math.floor(s/10), s%10]);
  }
  function isCorrect(ids) {
    if (ids[1] !== PLUS || ids[3] !== EQ) return false;
    for (const i of [0,2,4,5]) if (ids[i] > 9) return false;
    return ids[0] + ids[2] === ids[4]*10 + ids[5];
  }
  return { name:'add', label:'Add', VOCAB, MASK, FIXED, L, V, sample, isCorrect,
    // infilling: hide operand b; the answer (to its right) determines it.
    infillHide: 2,
    desc:'Single-digit addition with carry. "d+d=dd".' };
})();

const TASKS = { sort: SORT, add: ADD };

function decode(task, ids) { return Array.from(ids).map(i => task.VOCAB[i]).join(''); }

/* --------------- Masked-diffusion training & sampling -------------- */
// Noise schedule: probability a token is *kept* (not masked) at time t in [0,1].
// alpha(t): cosine or linear. At t=0 keep all; at t=1 keep none.
function alphaBar(t, schedule) {
  if (schedule === 'linear') return 1 - t;
  // cosine
  return Math.cos((t * Math.PI) / 2);
}

// LR schedule: linear warmup then cosine decay to 10% of peak. Stabilizes the
// late-training collapse seen at high constant LR.
function lrAt(it, total, peak) {
  const warm = Math.min(150, total * 0.1);
  if (it < warm) return peak * (it / warm);
  const p = (it - warm) / Math.max(1, total - warm);
  return peak * (0.1 + 0.9 * 0.5 * (1 + Math.cos(Math.PI * Math.min(1, p))));
}

// One masked-diffusion training step over a batch. Returns avg loss.
function trainStepDiffusion(model, task, batchN, rng, schedule, lr) {
  TAPE = [];
  model.zeroGrad();
  let lossSum = 0;
  const L = task.L, MASK_ID = task.MASK, FIXED = task.FIXED;
  // Accumulate gradients over batch by averaging losses.
  const losses = [];
  for (let bi = 0; bi < batchN; bi++) {
    const clean = task.sample(rng);
    const t = rng();
    const keep = alphaBar(t, schedule);
    const inp = Int32Array.from(clean);
    const weights = new Float32Array(L);
    let anyMasked = false;
    for (let i = 0; i < L; i++) {
      if (FIXED[i] !== undefined) continue;       // never mask structural tokens
      if (rng() > keep) { inp[i] = MASK_ID; weights[i] = 1; anyMasked = true; } // masked -> predict
    }
    if (!anyMasked) {                              // guarantee >=1 target
      const free = []; for (let i = 0; i < L; i++) if (FIXED[i] === undefined) free.push(i);
      const p = free[Math.floor(rng()*free.length)]; inp[p] = MASK_ID; weights[p] = 1;
    }
    const logits = model.forward(inp, false);
    const tgt = Array.from(clean);
    const loss = crossEntropy(logits, tgt, weights);
    losses.push(loss);
  }
  // sum losses, scale by 1/batch
  let totalT = losses[0];
  for (let i = 1; i < losses.length; i++) totalT = add(totalT, losses[i]);
  const scaled = new T(1, 1); scaled.data[0] = totalT.data[0] / batchN;
  rec(scaled, [totalT], () => { totalT.ensureGrad()[0] += scaled.grad[0] / batchN; });
  backward(scaled);
  lossSum = scaled.data[0];
  model.step(lr);
  TAPE = null;
  return lossSum;
}

// Autoregressive training step (causal, predict next token at every position).
function trainStepAR(model, task, batchN, rng, lr) {
  TAPE = [];
  model.zeroGrad();
  const L = task.L;
  const losses = [];
  for (let bi = 0; bi < batchN; bi++) {
    const clean = task.sample(rng);
    const inp = Int32Array.from(clean);
    const logits = model.forward(inp, true); // causal
    // predict token i+1 from position i
    const tgt = new Array(L);
    const weights = new Float32Array(L);
    for (let i = 0; i < L - 1; i++) { tgt[i] = clean[i + 1]; weights[i] = 1; }
    tgt[L - 1] = 0; weights[L - 1] = 0;
    losses.push(crossEntropy(logits, tgt, weights));
  }
  let totalT = losses[0];
  for (let i = 1; i < losses.length; i++) totalT = add(totalT, losses[i]);
  const scaled = new T(1, 1); scaled.data[0] = totalT.data[0] / batchN;
  rec(scaled, [totalT], () => { totalT.ensureGrad()[0] += scaled.grad[0] / batchN; });
  backward(scaled);
  model.step(lr);
  TAPE = null;
  return scaled.data[0];
}

function softmaxRow(logits, i, V, temp) {
  let mx = -Infinity;
  for (let j = 0; j < V; j++) if (logits[i * V + j] > mx) mx = logits[i * V + j];
  const p = new Float32Array(V); let den = 0;
  for (let j = 0; j < V; j++) { const e = Math.exp((logits[i * V + j] - mx) / temp); p[j] = e; den += e; }
  for (let j = 0; j < V; j++) p[j] /= den;
  return p;
}
function argmaxRow(p) { let bi = 0, bv = -Infinity; for (let j = 0; j < p.length; j++) if (p[j] > bv) { bv = p[j]; bi = j; } return [bi, bv]; }
function sampleRow(p, rng) { let r = rng(), c = 0; for (let j = 0; j < p.length; j++) { c += p[j]; if (r <= c) return j; } return p.length - 1; }

// Parallel diffusion sampler. Returns {seq, history:[{step, seq, justFilled}]}.
// strategy: 'confidence' (fill highest-confidence masks) or 'random'
// clamp: optional Int32Array with non-MASK entries forced (for infilling).
function sampleDiffusion(model, task, steps, strategy, temp, rng, clamp) {
  const V = task.V, L = task.L, MASK_ID = task.MASK, FIXED = task.FIXED;
  const seq = new Int32Array(L).fill(MASK_ID);
  for (const k in FIXED) seq[k] = FIXED[k];
  if (clamp) for (let i = 0; i < L; i++) if (clamp[i] !== MASK_ID && clamp[i] >= 0) seq[i] = clamp[i];
  const positions = []; for (let i = 0; i < L; i++) if (seq[i] === MASK_ID) positions.push(i);
  const history = [{ step: 0, seq: Int32Array.from(seq), justFilled: [], conf: null }];
  let remaining = positions.length;
  for (let s = 0; s < steps && remaining > 0; s++) {
    TAPE = null;
    const logits = model.forward(seq, false).data;
    // how many to commit this step (linear schedule)
    const toCommit = Math.max(1, Math.round(remaining / (steps - s)));
    const cands = [];
    const confMap = {};
    for (let i = 0; i < L; i++) {
      if (seq[i] !== MASK_ID) continue;
      const p = softmaxRow(logits, i, V, temp <= 0.01 ? 1 : temp);
      let tok, conf;
      if (temp <= 0.01) { const [bi, bv] = argmaxRow(p); tok = bi; conf = bv; }
      else { tok = sampleRow(p, rng); conf = p[tok]; }
      cands.push({ pos: i, tok, conf }); confMap[i] = conf;
    }
    if (strategy === 'random') for (let i = cands.length - 1; i > 0; i--) { const j = Math.floor(rng() * (i + 1)); [cands[i], cands[j]] = [cands[j], cands[i]]; }
    else cands.sort((a, b) => b.conf - a.conf);
    const filled = [];
    for (let c = 0; c < Math.min(toCommit, cands.length); c++) { seq[cands[c].pos] = cands[c].tok; filled.push(cands[c].pos); remaining--; }
    history.push({ step: s + 1, seq: Int32Array.from(seq), justFilled: filled, conf: confMap });
  }
  return { seq, history };
}

// Autoregressive sampler (left to right). clamp positions are forced.
// NFE-fair: one forward per generated token. For diffusion-style infilling the
// AR model can only condition on the LEFT, exposing its key limitation.
function sampleAR(model, task, temp, rng, clamp) {
  const V = task.V, L = task.L, MASK_ID = task.MASK, FIXED = task.FIXED;
  const seq = new Int32Array(L).fill(MASK_ID);
  const history = [{ step: 0, seq: Int32Array.from(seq), justFilled: [] }];
  // index of the first free (non-structural) position: it has NO left context,
  // and with no BOS token an AR model cannot predict it. Both tasks make this
  // an operand drawn uniformly from the digits, so we sample it from that prior
  // — a fair seed that lets the AR model condition the rest of the sequence.
  let firstFree = 0; while (firstFree < L && FIXED[firstFree] !== undefined) firstFree++;
  for (let i = 0; i < L; i++) {
    if (clamp && clamp[i] !== MASK_ID && clamp[i] >= 0) { seq[i] = clamp[i]; }
    else if (FIXED[i] !== undefined) { seq[i] = FIXED[i]; }
    else if (i === firstFree) { seq[i] = Math.floor(rng() * 10); } // uniform digit prior
    else {
      TAPE = null;
      const logits = model.forward(seq, true).data;
      // logits[i-1] predicts token i (causal next-token objective).
      const pp = softmaxRow(logits, i - 1, V, temp <= 0.01 ? 1 : temp);
      seq[i] = temp <= 0.01 ? argmaxRow(pp)[0] : sampleRow(pp, rng);
    }
    history.push({ step: i + 1, seq: Int32Array.from(seq), justFilled: [i] });
  }
  return { seq, history };
}

// evaluate accuracy of a model under a sampler
function evalAccuracy(task, n, sampler) {
  let ok = 0;
  for (let i = 0; i < n; i++) { const { seq } = sampler(); if (task.isCorrect(seq)) ok++; }
  return ok / n;
}

/* ------------------------- Node self-test -------------------------- */
if (typeof module !== 'undefined' && require.main === module) {
  const taskName = process.argv[2] || 'sort';
  const D = +(process.argv[3] || 48), layers = +(process.argv[4] || 2);
  const steps = +(process.argv[5] || 2000), lr = +(process.argv[6] || 3e-3);
  const task = TASKS[taskName];
  const rng = makeRNG(+(process.argv[7] || 42));
  const model = new DiffLM({ V: task.V, D, H: 4, layers, L: task.L }, rng);
  console.log(`task=${task.name} params=${model.params.reduce((a, p) => a + p.size(), 0)} D=${D} layers=${layers}`);
  const t0 = Date.now();
  let loss = 0, bestAcc = -1, best = null;
  for (let it = 0; it <= steps; it++) {
    let l = lrAt(it, steps, lr);
    loss = trainStepDiffusion(model, task, 16, rng, 'cosine', l);
    if (it % 100 === 0 && it > 0) {
      const acc = evalAccuracy(task, 60, () => sampleDiffusion(model, task, task.L, 'confidence', 0.01, rng));
      if (acc > bestAcc) { bestAcc = acc; best = model.snapshot(); }
      if (it % 300 === 0) console.log(`it ${it} loss ${loss.toFixed(3)} acc ${(acc*100).toFixed(1)}% best ${(bestAcc*100).toFixed(0)}% sps ${(it/((Date.now()-t0)/1000)||0).toFixed(0)} t ${((Date.now()-t0)/1000).toFixed(0)}s`);
    }
  }
  if (best) model.restore(best);
  const full = task.L;
  console.log('acc (full steps, confidence):', (evalAccuracy(task,300,()=>sampleDiffusion(model,task,full,'confidence',0.01,rng))*100).toFixed(1)+'%');
  console.log('acc (full steps, random):    ', (evalAccuracy(task,300,()=>sampleDiffusion(model,task,full,'random',0.01,rng))*100).toFixed(1)+'%');
  console.log('acc (1 step):                ', (evalAccuracy(task,300,()=>sampleDiffusion(model,task,1,'confidence',0.01,rng))*100).toFixed(1)+'%');
  console.log('acc (2 steps):               ', (evalAccuracy(task,300,()=>sampleDiffusion(model,task,2,'confidence',0.01,rng))*100).toFixed(1)+'%');
  const { seq, history } = sampleDiffusion(model, task, full, 'confidence', 0.01, rng);
  console.log('sample:', decode(task, seq), 'correct:', task.isCorrect(seq));
  console.log('steps:', history.map(h => decode(task, h.seq)).join('  ->  '));
}

/* ------------------------------ exports ---------------------------- */
if (typeof module !== 'undefined') module.exports = {
  makeRNG, DiffLM, trainStepDiffusion, trainStepAR, sampleDiffusion, sampleAR,
  evalAccuracy, decode, alphaBar, lrAt, TASKS, SORT, ADD
};
