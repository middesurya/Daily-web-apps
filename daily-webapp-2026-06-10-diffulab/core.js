/* ============================================================================
   DiffuLab core — a tiny reverse-mode autodiff engine + Transformer that
   supports BOTH masked-diffusion (bidirectional) and autoregressive (causal)
   training, plus a synthetic micro-grammar. Pure logic, no DOM.

   Everything is a 2-D matrix (Mat) with {r, c, data, grad}. A global tape
   records the op order; backward() walks it in reverse. Parameters persist
   across forward passes so grads accumulate over a minibatch; the optimizer
   zeroes them between steps.
   ========================================================================== */
(function (global) {
'use strict';

// ----- deterministic RNG (mulberry32) so runs are reproducible -------------
function RNG(seed) { this.s = seed >>> 0; }
RNG.prototype.next = function () {
  this.s |= 0; this.s = (this.s + 0x6D2B79F5) | 0;
  let t = Math.imul(this.s ^ (this.s >>> 15), 1 | this.s);
  t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
  return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
};
RNG.prototype.normal = function () {
  let u = 0, v = 0;
  while (u === 0) u = this.next();
  while (v === 0) v = this.next();
  return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * v);
};
RNG.prototype.int = function (n) { return Math.floor(this.next() * n); };

// ----- tensor / tape -------------------------------------------------------
let TAPE = [];
function resetTape() { TAPE = []; }

function Mat(r, c, data) {
  this.r = r; this.c = c;
  this.data = data || new Float64Array(r * c);
  this.grad = new Float64Array(r * c);
  this._backward = null;
  this.param = false;
}
function mat(r, c, data) { return new Mat(r, c, data); }
function param(r, c, data) { const m = new Mat(r, c, data); m.param = true; return m; }
function push(m, bw) { m._backward = bw; TAPE.push(m); return m; }

// matmul: A[m,k] @ B[k,n] -> [m,n]
function matmul(A, B) {
  const m = A.r, k = A.c, n = B.c;
  const out = mat(m, n);
  const ad = A.data, bd = B.data, od = out.data;
  for (let i = 0; i < m; i++) {
    for (let p = 0; p < k; p++) {
      const a = ad[i * k + p];
      if (a === 0) continue;
      const boff = p * n, ooff = i * n;
      for (let j = 0; j < n; j++) od[ooff + j] += a * bd[boff + j];
    }
  }
  return push(out, () => {
    const ag = A.grad, bg = B.grad, og = out.data && out.grad;
    const ad2 = A.data, bd2 = B.data;
    for (let i = 0; i < m; i++) {
      for (let j = 0; j < n; j++) {
        const g = og[i * n + j];
        if (g === 0) continue;
        for (let p = 0; p < k; p++) {
          ag[i * k + p] += g * bd2[p * n + j];
          bg[p * n + j] += g * ad2[i * k + p];
        }
      }
    }
  });
}

// add bias row vector b[1,n] to every row of A[m,n]
function addBias(A, b) {
  const m = A.r, n = A.c, out = mat(m, n);
  for (let i = 0; i < m; i++) for (let j = 0; j < n; j++) out.data[i * n + j] = A.data[i * n + j] + b.data[j];
  return push(out, () => {
    for (let i = 0; i < m; i++) for (let j = 0; j < n; j++) {
      const g = out.grad[i * n + j];
      A.grad[i * n + j] += g; b.grad[j] += g;
    }
  });
}

// elementwise add (same shape)
function add(A, B) {
  const out = mat(A.r, A.c);
  for (let i = 0; i < A.data.length; i++) out.data[i] = A.data[i] + B.data[i];
  return push(out, () => {
    for (let i = 0; i < A.data.length; i++) { A.grad[i] += out.grad[i]; B.grad[i] += out.grad[i]; }
  });
}

function scale(A, s) {
  const out = mat(A.r, A.c);
  for (let i = 0; i < A.data.length; i++) out.data[i] = A.data[i] * s;
  return push(out, () => { for (let i = 0; i < A.data.length; i++) A.grad[i] += out.grad[i] * s; });
}

// gelu (tanh approx)
function gelu(A) {
  const out = mat(A.r, A.c);
  const c = Math.sqrt(2 / Math.PI);
  for (let i = 0; i < A.data.length; i++) {
    const x = A.data[i];
    const t = Math.tanh(c * (x + 0.044715 * x * x * x));
    out.data[i] = 0.5 * x * (1 + t);
  }
  return push(out, () => {
    for (let i = 0; i < A.data.length; i++) {
      const x = A.data[i];
      const u = c * (x + 0.044715 * x * x * x);
      const t = Math.tanh(u);
      const sech2 = 1 - t * t;
      const du = c * (1 + 3 * 0.044715 * x * x);
      const d = 0.5 * (1 + t) + 0.5 * x * sech2 * du;
      A.grad[i] += out.grad[i] * d;
    }
  });
}

// row-wise layernorm with gain g[1,d] and bias b[1,d]
function layernorm(A, g, b) {
  const m = A.r, d = A.c, out = mat(m, d);
  const mean = new Float64Array(m), inv = new Float64Array(m);
  const eps = 1e-5;
  for (let i = 0; i < m; i++) {
    let mu = 0; for (let j = 0; j < d; j++) mu += A.data[i * d + j]; mu /= d;
    let v = 0; for (let j = 0; j < d; j++) { const x = A.data[i * d + j] - mu; v += x * x; } v /= d;
    const is = 1 / Math.sqrt(v + eps);
    mean[i] = mu; inv[i] = is;
    for (let j = 0; j < d; j++) out.data[i * d + j] = (A.data[i * d + j] - mu) * is * g.data[j] + b.data[j];
  }
  return push(out, () => {
    for (let i = 0; i < m; i++) {
      const is = inv[i], mu = mean[i];
      // grad through affine
      const xhat = new Float64Array(d), dxhat = new Float64Array(d);
      for (let j = 0; j < d; j++) {
        const xh = (A.data[i * d + j] - mu) * is;
        xhat[j] = xh;
        const go = out.grad[i * d + j];
        g.grad[j] += go * xh; b.grad[j] += go;
        dxhat[j] = go * g.data[j];
      }
      let sdx = 0, sdxx = 0;
      for (let j = 0; j < d; j++) { sdx += dxhat[j]; sdxx += dxhat[j] * xhat[j]; }
      for (let j = 0; j < d; j++) {
        A.grad[i * d + j] += is / d * (d * dxhat[j] - sdx - xhat[j] * sdxx);
      }
    }
  });
}

// slice columns [c0,c1) of A -> [r, c1-c0]
function sliceCols(A, c0, c1) {
  const w = c1 - c0, out = mat(A.r, w);
  for (let i = 0; i < A.r; i++) for (let j = 0; j < w; j++) out.data[i * w + j] = A.data[i * A.c + (c0 + j)];
  return push(out, () => {
    for (let i = 0; i < A.r; i++) for (let j = 0; j < w; j++) A.grad[i * A.c + (c0 + j)] += out.grad[i * w + j];
  });
}

// concat list of [r, w] matrices along columns
function concatCols(list) {
  const r = list[0].r; let tc = 0; for (const m of list) tc += m.c;
  const out = mat(r, tc);
  let off = 0;
  for (const m of list) {
    for (let i = 0; i < r; i++) for (let j = 0; j < m.c; j++) out.data[i * tc + off + j] = m.data[i * m.c + j];
    off += m.c;
  }
  return push(out, () => {
    let o2 = 0;
    for (const m of list) {
      for (let i = 0; i < r; i++) for (let j = 0; j < m.c; j++) m.grad[i * m.c + j] += out.grad[i * tc + o2 + j];
      o2 += m.c;
    }
  });
}

// scaled attention for one head: Q,K,V [s,hd]; causal flag. returns [s,hd]
function attention(Q, K, V, causal) {
  const s = Q.r, hd = Q.c;
  const scale_ = 1 / Math.sqrt(hd);
  const A = mat(s, s);          // attention weights (post-softmax), saved for backward
  const scores = new Float64Array(s * s);
  for (let i = 0; i < s; i++) {
    const lim = causal ? i : s - 1;
    let mx = -1e30;
    for (let j = 0; j <= lim; j++) {
      let dot = 0; for (let d = 0; d < hd; d++) dot += Q.data[i * hd + d] * K.data[j * hd + d];
      dot *= scale_; scores[i * s + j] = dot; if (dot > mx) mx = dot;
    }
    let sum = 0;
    for (let j = 0; j <= lim; j++) { const e = Math.exp(scores[i * s + j] - mx); scores[i * s + j] = e; sum += e; }
    for (let j = 0; j <= lim; j++) A.data[i * s + j] = scores[i * s + j] / sum;
  }
  const out = mat(s, hd);
  for (let i = 0; i < s; i++) for (let d = 0; d < hd; d++) {
    let acc = 0; for (let j = 0; j < s; j++) acc += A.data[i * s + j] * V.data[j * hd + d];
    out.data[i * hd + d] = acc;
  }
  return push(out, () => {
    // dV and dA
    const dA = new Float64Array(s * s);
    for (let i = 0; i < s; i++) for (let j = 0; j < s; j++) {
      const a = A.data[i * s + j]; if (a === 0) continue;
      for (let d = 0; d < hd; d++) {
        V.grad[j * hd + d] += a * out.grad[i * hd + d];
        dA[i * s + j] += out.grad[i * hd + d] * V.data[j * hd + d];
      }
    }
    // softmax backward per row -> dscores, then to Q,K
    for (let i = 0; i < s; i++) {
      const lim = causal ? i : s - 1;
      let dot = 0; for (let j = 0; j <= lim; j++) dot += dA[i * s + j] * A.data[i * s + j];
      for (let j = 0; j <= lim; j++) {
        const ds = A.data[i * s + j] * (dA[i * s + j] - dot) * scale_;
        if (ds === 0) continue;
        for (let d = 0; d < hd; d++) {
          Q.grad[i * hd + d] += ds * K.data[j * hd + d];
          K.grad[j * hd + d] += ds * Q.data[i * hd + d];
        }
      }
    }
  });
}

// cross-entropy over a set of rows; targets[i] is the gold id for row i (or -1 to skip)
// returns {loss: Mat(1,1), probs: Float64Array[r*vocab]}
function crossEntropy(logits, targets) {
  const s = logits.r, V = logits.c;
  const probs = new Float64Array(s * V);
  let loss = 0, count = 0;
  for (let i = 0; i < s; i++) {
    let mx = -1e30; for (let j = 0; j < V; j++) { const v = logits.data[i * V + j]; if (v > mx) mx = v; }
    let sum = 0; for (let j = 0; j < V; j++) { const e = Math.exp(logits.data[i * V + j] - mx); probs[i * V + j] = e; sum += e; }
    for (let j = 0; j < V; j++) probs[i * V + j] /= sum;
    if (targets[i] >= 0) { loss += -Math.log(probs[i * V + targets[i]] + 1e-12); count++; }
  }
  count = count || 1;
  const out = mat(1, 1); out.data[0] = loss / count;
  push(out, () => {
    const g = out.grad[0] / count;
    for (let i = 0; i < s; i++) {
      if (targets[i] < 0) continue;
      for (let j = 0; j < V; j++) {
        logits.grad[i * V + j] += g * (probs[i * V + j] - (j === targets[i] ? 1 : 0));
      }
    }
  });
  return { loss: out, probs };
}

function backward(root) {
  root.grad[0] = 1;
  for (let i = TAPE.length - 1; i >= 0; i--) { const n = TAPE[i]; if (n._backward) n._backward(); }
}

// ----- model ---------------------------------------------------------------
function initMat(r, c, rng, sd) {
  const m = param(r, c);
  for (let i = 0; i < r * c; i++) m.data[i] = rng.normal() * sd;
  return m;
}
function ones(r, c) { const m = param(r, c); m.data.fill(1); return m; }
function zeros(r, c) { return param(r, c); }

function Model(cfg) {
  const rng = new RNG(cfg.seed || 42);
  const d = cfg.d, V = cfg.vocab, S = cfg.seq, H = cfg.heads, L = cfg.layers;
  const ff = cfg.ff || d * 4;
  const sd = 1 / Math.sqrt(d);
  this.cfg = cfg;
  this.tok = initMat(V, d, rng, 0.2);          // token embedding
  this.pos = initMat(S, d, rng, 0.2);          // positional embedding (learned)
  this.layers = [];
  for (let l = 0; l < L; l++) {
    this.layers.push({
      ln1g: ones(1, d), ln1b: zeros(1, d),
      Wq: initMat(d, d, rng, sd), Wk: initMat(d, d, rng, sd), Wv: initMat(d, d, rng, sd), Wo: initMat(d, d, rng, sd),
      ln2g: ones(1, d), ln2b: zeros(1, d),
      W1: initMat(d, ff, rng, sd), b1: zeros(1, ff),
      W2: initMat(ff, d, rng, 1 / Math.sqrt(ff)), b2: zeros(1, d),
    });
  }
  this.lnfg = ones(1, d); this.lnfb = zeros(1, d);
  this.head = initMat(d, V, rng, sd);
  this.headb = zeros(1, V);

  this.params = [this.tok, this.pos, this.lnfg, this.lnfb, this.head, this.headb];
  for (const ly of this.layers) for (const k in ly) this.params.push(ly[k]);
}

// forward: ids = Int array length S; causal bool. returns logits Mat[S,V]
Model.prototype.forward = function (ids, causal) {
  const cfg = this.cfg, d = cfg.d, S = ids.length, H = cfg.heads, hd = d / H;
  // embed
  let x = mat(S, d);
  for (let i = 0; i < S; i++) for (let j = 0; j < d; j++) x.data[i * d + j] = this.tok.data[ids[i] * d + j] + this.pos.data[i * d + j];
  // we need x to participate in autograd for token/pos grads:
  const xparam = x;
  push(xparam, () => {
    for (let i = 0; i < S; i++) for (let j = 0; j < d; j++) {
      const g = xparam.grad[i * d + j];
      this.tok.grad[ids[i] * d + j] += g;
      this.pos.grad[i * d + j] += g;
    }
  });
  let h = xparam;
  for (const ly of this.layers) {
    const a = layernorm(h, ly.ln1g, ly.ln1b);
    const Q = matmul(a, ly.Wq), K = matmul(a, ly.Wk), Vv = matmul(a, ly.Wv);
    const heads = [];
    for (let hh = 0; hh < H; hh++) {
      const qh = sliceCols(Q, hh * hd, hh * hd + hd);
      const kh = sliceCols(K, hh * hd, hh * hd + hd);
      const vh = sliceCols(Vv, hh * hd, hh * hd + hd);
      heads.push(attention(qh, kh, vh, causal));
    }
    const cat = concatCols(heads);
    const proj = matmul(cat, ly.Wo);
    h = add(h, proj);
    const b = layernorm(h, ly.ln2g, ly.ln2b);
    const m1 = gelu(addBias(matmul(b, ly.W1), ly.b1));
    const m2 = addBias(matmul(m1, ly.W2), ly.b2);
    h = add(h, m2);
  }
  const f = layernorm(h, this.lnfg, this.lnfb);
  const logits = addBias(matmul(f, this.head), this.headb);
  return logits;
};

// ----- Adam ----------------------------------------------------------------
function Adam(params, lr, wd) {
  this.params = params; this.lr = lr; this.wd = wd || 0;
  this.b1 = 0.9; this.b2 = 0.999; this.eps = 1e-8; this.t = 0;
  this.m = params.map(p => new Float64Array(p.data.length));
  this.v = params.map(p => new Float64Array(p.data.length));
}
Adam.prototype.zeroGrad = function () { for (const p of this.params) p.grad.fill(0); };
Adam.prototype.step = function () {
  this.t++;
  const b1 = this.b1, b2 = this.b2;
  const c1 = 1 - Math.pow(b1, this.t), c2 = 1 - Math.pow(b2, this.t);
  for (let k = 0; k < this.params.length; k++) {
    const p = this.params[k], m = this.m[k], v = this.v[k];
    for (let i = 0; i < p.data.length; i++) {
      let g = p.grad[i];
      if (this.wd) g += this.wd * p.data[i];
      m[i] = b1 * m[i] + (1 - b1) * g;
      v[i] = b2 * v[i] + (1 - b2) * g * g;
      const mh = m[i] / c1, vh = v[i] / c2;
      p.data[i] -= this.lr * mh / (Math.sqrt(vh) + this.eps);
    }
  }
};

// ----- synthetic micro-grammar ---------------------------------------------
// Sentence layout (fixed length 8):
//   0:DET 1:ADJ 2:NOUN 3:VERB 4:DET 5:ADJ 6:NOUN 7:STOP(".")
// Agreement rule: subject ADJ (pos 1) constrains VERB (pos 3):
//   "angry"/"fierce"  -> verb in {chased, feared, fought}
//   "happy"/"gentle"  -> verb in {liked, saw, watched}
// This is a real learned dependency (mood -> action), not just slot filling.
const GR = {
  DET: ['the', 'a'],
  ADJ_aggr: ['angry', 'fierce'],
  ADJ_calm: ['happy', 'gentle'],
  NOUN: ['cat', 'dog', 'fox', 'bird', 'wolf', 'child', 'robot'],
  VERB_aggr: ['chased', 'feared', 'fought'],
  VERB_calm: ['liked', 'saw', 'watched'],
  STOP: ['.'],
};
function buildVocab() {
  const words = ['[MASK]', '[BOS]'];
  const add = a => a.forEach(w => { if (!words.includes(w)) words.push(w); });
  add(GR.DET); add(GR.ADJ_aggr); add(GR.ADJ_calm); add(GR.NOUN);
  add(GR.VERB_aggr); add(GR.VERB_calm); add(GR.STOP);
  const id = {}; words.forEach((w, i) => id[w] = i);
  return { words, id, MASK: 0, BOS: 1 };
}
function sampleSentence(rng, vocab) {
  const pick = a => a[rng.int(a.length)];
  const aggr = rng.next() < 0.5;
  const adj1 = aggr ? pick(GR.ADJ_aggr) : pick(GR.ADJ_calm);
  const verb = aggr ? pick(GR.VERB_aggr) : pick(GR.VERB_calm);
  const s = [pick(GR.DET), adj1, pick(GR.NOUN), verb, pick(GR.DET),
            (rng.next() < 0.5 ? pick(GR.ADJ_aggr) : pick(GR.ADJ_calm)), pick(GR.NOUN), '.'];
  return s.map(w => vocab.id[w]);
}
// grammaticality + agreement checks for verification / live metrics
function slotCategory(pos, wordId, vocab) {
  const w = vocab.words[wordId];
  const inA = a => a.includes(w);
  if (pos === 0 || pos === 4) return inA(GR.DET);
  if (pos === 1 || pos === 5) return inA(GR.ADJ_aggr) || inA(GR.ADJ_calm);
  if (pos === 2 || pos === 6) return inA(GR.NOUN);
  if (pos === 3) return inA(GR.VERB_aggr) || inA(GR.VERB_calm);
  if (pos === 7) return inA(GR.STOP);
  return false;
}
function isGrammatical(ids, vocab) {
  for (let p = 0; p < ids.length; p++) if (!slotCategory(p, ids[p], vocab)) return false;
  return true;
}
function agreementOK(ids, vocab) {
  const adj = vocab.words[ids[1]], verb = vocab.words[ids[3]];
  const aggrAdj = GR.ADJ_aggr.includes(adj), aggrVerb = GR.VERB_aggr.includes(verb);
  const calmAdj = GR.ADJ_calm.includes(adj), calmVerb = GR.VERB_calm.includes(verb);
  if (aggrAdj) return aggrVerb;
  if (calmAdj) return calmVerb;
  return false;
}

// ----- masked-diffusion training step --------------------------------------
// For each sequence sample t~U(0,1); mask each token w.p. t (>=1 masked).
function trainStepDiffusion(model, opt, batch, vocab, rng) {
  opt.zeroGrad();
  let totalLoss = 0;
  const S = model.cfg.seq;
  for (const x0 of batch) {
    resetTape();
    const t = 0.15 + rng.next() * 0.85;
    const ids = x0.slice();
    const targets = new Array(S).fill(-1);
    let nm = 0;
    for (let i = 0; i < S; i++) if (rng.next() < t) { ids[i] = vocab.MASK; targets[i] = x0[i]; nm++; }
    if (nm === 0) { const i = rng.int(S); ids[i] = vocab.MASK; targets[i] = x0[i]; }
    const logits = model.forward(ids, false);
    const { loss } = crossEntropy(logits, targets);
    backward(loss);
    totalLoss += loss.data[0];
  }
  // average grads over batch
  const inv = 1 / batch.length;
  for (const p of model.params) for (let i = 0; i < p.grad.length; i++) p.grad[i] *= inv;
  opt.step();
  return totalLoss * inv;
}

// ----- autoregressive training step ----------------------------------------
function trainStepAR(model, opt, batch, vocab, rng) {
  opt.zeroGrad();
  let totalLoss = 0;
  const S = model.cfg.seq;
  for (const x0 of batch) {
    resetTape();
    // input = [BOS, t0..t_{S-2}]; position i (causal) predicts token t_i
    const ids = new Array(S);
    ids[0] = vocab.BOS;
    for (let i = 1; i < S; i++) ids[i] = x0[i - 1];
    const targets = new Array(S).fill(-1);
    for (let i = 0; i < S; i++) targets[i] = x0[i]; // position i predicts t_i
    const logits = model.forward(ids, true);
    const { loss } = crossEntropy(logits, targets);
    backward(loss);
    totalLoss += loss.data[0];
  }
  const inv = 1 / batch.length;
  for (const p of model.params) for (let i = 0; i < p.grad.length; i++) p.grad[i] *= inv;
  opt.step();
  return totalLoss * inv;
}

function argmaxRow(probs, row, V) {
  let best = 0, bv = -1e30;
  for (let j = 0; j < V; j++) { const v = probs[row * V + j]; if (v > bv) { bv = v; best = j; } }
  return [best, bv];
}

// softmax of a logits row with temperature; returns Float64Array length V
function softmaxRowTemp(logits, row, V, temp) {
  const out = new Float64Array(V);
  let mx = -1e30;
  for (let j = 0; j < V; j++) { const v = logits.data[row * V + j] / temp; out[j] = v; if (v > mx) mx = v; }
  let sum = 0;
  for (let j = 0; j < V; j++) { out[j] = Math.exp(out[j] - mx); sum += out[j]; }
  for (let j = 0; j < V; j++) out[j] /= sum;
  return out;
}
// sample an id from a probability row; banned set of ids excluded
function sampleFrom(p, rng, banned) {
  let total = 0; for (let j = 0; j < p.length; j++) if (!(banned && banned.has(j))) total += p[j];
  let r = rng.next() * total;
  for (let j = 0; j < p.length; j++) {
    if (banned && banned.has(j)) continue;
    r -= p[j]; if (r <= 0) return j;
  }
  for (let j = p.length - 1; j >= 0; j--) if (!(banned && banned.has(j))) return j;
  return 0;
}

// ----- diffusion generation: iterative confidence-based unmasking ----------
// Returns {ids, steps:[{ids, justFilled, confidences}]}
function generateDiffusion(model, vocab, opts) {
  const S = model.cfg.seq, V = model.cfg.vocab;
  opts = opts || {};
  const numSteps = opts.steps || 4;
  const clamp = opts.clamp || {};        // {pos:id} fixed conditioning tokens (inpainting)
  const temp = opts.temp == null ? 0.7 : opts.temp;
  const rng = opts.rng || new RNG((Math.random() * 1e9) | 0);
  const banned = new Set([vocab.MASK, vocab.BOS]);
  const remask = opts.remask;            // optional: re-mask lowest-confidence revealed tokens
  let ids = new Array(S).fill(vocab.MASK);
  for (const k in clamp) ids[k] = clamp[k];
  const isClamp = p => (p in clamp);
  const stepsLog = [];
  // schedule: number of tokens still masked target after each step (cosine-ish)
  const maskable = []; for (let p = 0; p < S; p++) if (!isClamp(p)) maskable.push(p);
  const total = maskable.length;
  for (let step = 0; step < numSteps; step++) {
    resetTape();
    const logits = model.forward(ids, false);
    // how many should remain masked after this step
    const frac = Math.cos(0.5 * Math.PI * (step + 1) / numSteps); // 1 -> 0
    let keepMasked = Math.round(total * frac);
    if (step === numSteps - 1) keepMasked = 0;
    // candidate predictions + confidence for currently masked positions
    const cand = [];
    for (const p of maskable) {
      if (ids[p] !== vocab.MASK) continue;
      const pr = softmaxRowTemp(logits, p, V, temp);
      const id = temp <= 0.02 ? argmaxRow(pr, 0, V)[0] : sampleFrom(pr, rng, banned);
      cand.push({ p, id, conf: pr[id] });
    }
    cand.sort((a, b) => b.conf - a.conf);
    const numMaskedNow = cand.length;
    const toReveal = Math.max(0, numMaskedNow - keepMasked);
    const justFilled = [];
    for (let i = 0; i < toReveal; i++) { ids[cand[i].p] = cand[i].id; justFilled.push(cand[i].p); }
    stepsLog.push({
      ids: ids.slice(),
      justFilled,
      confidences: cand.map(c => ({ p: c.p, conf: c.conf, id: c.id })),
    });
    if (toReveal === numMaskedNow && keepMasked === 0) break;
  }
  return { ids, steps: stepsLog };
}

// ----- autoregressive generation -------------------------------------------
function generateAR(model, vocab, opts) {
  const S = model.cfg.seq, V = model.cfg.vocab;
  opts = opts || {};
  const temp = opts.temp == null ? 0.7 : opts.temp;
  const rng = opts.rng || new RNG((Math.random() * 1e9) | 0);
  const banned = new Set([vocab.MASK, vocab.BOS]);
  // input buffer: [BOS, t0, t1, ...]; position i predicts t_i
  const buf = new Array(S).fill(vocab.MASK);
  buf[0] = vocab.BOS;
  const out = [];           // generated tokens t0..t_{S-1}
  const stepsLog = [];
  for (let i = 0; i < S; i++) {
    resetTape();
    const logits = model.forward(buf, true);
    const pr = softmaxRowTemp(logits, i, V, temp);
    const id = temp <= 0.02 ? argmaxRow(pr, 0, V)[0] : sampleFrom(pr, rng, banned);
    out[i] = id;
    if (i + 1 < S) buf[i + 1] = id;       // feed generated token as next input
    stepsLog.push({ ids: out.slice(), justFilled: [i] });
  }
  return { ids: out, steps: stepsLog };
}

const API = {
  RNG, Mat, mat, param, resetTape, matmul, addBias, add, scale, gelu, layernorm,
  sliceCols, concatCols, attention, crossEntropy, backward,
  Model, Adam, buildVocab, sampleSentence, isGrammatical, agreementOK, slotCategory,
  trainStepDiffusion, trainStepAR, generateDiffusion, generateAR, argmaxRow, GR,
};
if (typeof module !== 'undefined' && module.exports) module.exports = API;
global.DiffuLab = API;

})(typeof window !== 'undefined' ? window : globalThis);
