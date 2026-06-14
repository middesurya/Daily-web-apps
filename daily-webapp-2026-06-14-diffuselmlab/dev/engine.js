/* DiffuseLM Lab — reverse-mode tensor autodiff + tiny transformer + discrete
   (absorbing-state / masked) diffusion language model.  Pure JS, no deps.
   Authored to be testable in Node and embeddable verbatim in the browser. */
(function (root) {
  'use strict';

  // ---------- deterministic RNG (mulberry32) ----------
  function RNG(seed) {
    let s = seed >>> 0;
    const f = function () {
      s |= 0; s = (s + 0x6D2B79F5) | 0;
      let t = Math.imul(s ^ (s >>> 15), 1 | s);
      t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
      return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
    };
    f.int = function (n) { return Math.floor(f() * n); };
    f.normal = function () {
      let u = 0, v = 0;
      while (u === 0) u = f();
      while (v === 0) v = f();
      return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * v);
    };
    f.pick = function (arr) { return arr[f.int(arr.length)]; };
    return f;
  }

  // ---------- Tensor: a node in the autodiff graph (row-major rows x cols) ----------
  let TAPE = null; // when non-null, ops push themselves for backward
  function T(rows, cols, data) {
    this.r = rows; this.c = cols;
    this.data = data || new Float64Array(rows * cols);
    this.grad = new Float64Array(rows * cols);
    this._back = null; this._prev = [];
  }
  function tensor(r, c, data) { return new T(r, c, data); }

  function record(node) { if (TAPE) TAPE.push(node); return node; }

  // out = a @ b   (a: r x k, b: k x c)
  function matmul(a, b) {
    const r = a.r, k = a.c, c = b.c;
    const out = new T(r, c);
    const ad = a.data, bd = b.data, od = out.data;
    for (let i = 0; i < r; i++) {
      for (let p = 0; p < k; p++) {
        const av = ad[i * k + p];
        if (av === 0) continue;
        const bo = p * c, oo = i * c;
        for (let j = 0; j < c; j++) od[oo + j] += av * bd[bo + j];
      }
    }
    out._prev = [a, b];
    out._back = function () {
      const og = out.grad;
      // dA += dOut @ B^T ; dB += A^T @ dOut
      for (let i = 0; i < r; i++) {
        for (let j = 0; j < c; j++) {
          const g = og[i * c + j];
          if (g === 0) continue;
          const bo = j, oo = i * k;
          for (let p = 0; p < k; p++) a.grad[oo + p] += g * bd[p * c + bo];
        }
      }
      for (let p = 0; p < k; p++) {
        for (let j = 0; j < c; j++) {
          let acc = 0;
          for (let i = 0; i < r; i++) acc += ad[i * k + p] * og[i * c + j];
          b.grad[p * c + j] += acc;
        }
      }
    };
    return record(out);
  }

  // add bias row-vector b (1 x c) to every row of a (r x c)
  function addBias(a, b) {
    const r = a.r, c = a.c, out = new T(r, c);
    for (let i = 0; i < r; i++) for (let j = 0; j < c; j++) out.data[i * c + j] = a.data[i * c + j] + b.data[j];
    out._prev = [a, b];
    out._back = function () {
      for (let i = 0; i < r; i++) for (let j = 0; j < c; j++) {
        const g = out.grad[i * c + j];
        a.grad[i * c + j] += g; b.grad[j] += g;
      }
    };
    return record(out);
  }

  function add(a, b) { // elementwise, same shape
    const n = a.r * a.c, out = new T(a.r, a.c);
    for (let i = 0; i < n; i++) out.data[i] = a.data[i] + b.data[i];
    out._prev = [a, b];
    out._back = function () { for (let i = 0; i < n; i++) { a.grad[i] += out.grad[i]; b.grad[i] += out.grad[i]; } };
    return record(out);
  }

  function scale(a, s) {
    const n = a.r * a.c, out = new T(a.r, a.c);
    for (let i = 0; i < n; i++) out.data[i] = a.data[i] * s;
    out._prev = [a];
    out._back = function () { for (let i = 0; i < n; i++) a.grad[i] += out.grad[i] * s; };
    return record(out);
  }

  function gelu(a) {
    const n = a.r * a.c, out = new T(a.r, a.c);
    const k = Math.sqrt(2 / Math.PI);
    const cache = new Float64Array(n);
    for (let i = 0; i < n; i++) {
      const x = a.data[i];
      const t = Math.tanh(k * (x + 0.044715 * x * x * x));
      out.data[i] = 0.5 * x * (1 + t);
      cache[i] = t;
    }
    out._prev = [a];
    out._back = function () {
      for (let i = 0; i < n; i++) {
        const x = a.data[i], t = cache[i];
        const sech2 = 1 - t * t;
        const dt = k * (1 + 3 * 0.044715 * x * x);
        const d = 0.5 * (1 + t) + 0.5 * x * sech2 * dt;
        a.grad[i] += out.grad[i] * d;
      }
    };
    return record(out);
  }

  // layernorm per row, with gain g (1xc) and bias b (1xc)
  function layernorm(a, g, b) {
    const r = a.r, c = a.c, out = new T(r, c);
    const mean = new Float64Array(r), istd = new Float64Array(r);
    const norm = new Float64Array(r * c);
    const eps = 1e-5;
    for (let i = 0; i < r; i++) {
      let m = 0; for (let j = 0; j < c; j++) m += a.data[i * c + j]; m /= c;
      let v = 0; for (let j = 0; j < c; j++) { const d = a.data[i * c + j] - m; v += d * d; } v /= c;
      const is = 1 / Math.sqrt(v + eps);
      mean[i] = m; istd[i] = is;
      for (let j = 0; j < c; j++) { const nn = (a.data[i * c + j] - m) * is; norm[i * c + j] = nn; out.data[i * c + j] = nn * g.data[j] + b.data[j]; }
    }
    out._prev = [a, g, b];
    out._back = function () {
      for (let i = 0; i < r; i++) {
        const is = istd[i];
        let dnormSum = 0, dnormDotNorm = 0;
        const dnorm = new Float64Array(c);
        for (let j = 0; j < c; j++) {
          const go = out.grad[i * c + j];
          g.grad[j] += go * norm[i * c + j];
          b.grad[j] += go;
          const dn = go * g.data[j];
          dnorm[j] = dn; dnormSum += dn; dnormDotNorm += dn * norm[i * c + j];
        }
        for (let j = 0; j < c; j++) {
          a.grad[i * c + j] += is / c * (c * dnorm[j] - dnormSum - norm[i * c + j] * dnormDotNorm);
        }
      }
    };
    return record(out);
  }

  // softmax over each row (with optional additive mask already applied to scores)
  function softmaxRows(a) {
    const r = a.r, c = a.c, out = new T(r, c);
    for (let i = 0; i < r; i++) {
      let mx = -Infinity; for (let j = 0; j < c; j++) mx = Math.max(mx, a.data[i * c + j]);
      let s = 0; for (let j = 0; j < c; j++) { const e = Math.exp(a.data[i * c + j] - mx); out.data[i * c + j] = e; s += e; }
      for (let j = 0; j < c; j++) out.data[i * c + j] /= s;
    }
    out._prev = [a];
    out._back = function () {
      for (let i = 0; i < r; i++) {
        let dot = 0; for (let j = 0; j < c; j++) dot += out.grad[i * c + j] * out.data[i * c + j];
        for (let j = 0; j < c; j++) a.grad[i * c + j] += out.data[i * c + j] * (out.grad[i * c + j] - dot);
      }
    };
    return record(out);
  }

  function transpose(a) {
    const r = a.r, c = a.c, out = new T(c, r);
    for (let i = 0; i < r; i++) for (let j = 0; j < c; j++) out.data[j * r + i] = a.data[i * c + j];
    out._prev = [a];
    out._back = function () { for (let i = 0; i < r; i++) for (let j = 0; j < c; j++) a.grad[i * c + j] += out.grad[j * r + i]; };
    return record(out);
  }

  // slice columns [start, start+len) of a (r x c) -> (r x len)
  function sliceCols(a, start, len) {
    const r = a.r, c = a.c, out = new T(r, len);
    for (let i = 0; i < r; i++) for (let j = 0; j < len; j++) out.data[i * len + j] = a.data[i * c + start + j];
    out._prev = [a];
    out._back = function () { for (let i = 0; i < r; i++) for (let j = 0; j < len; j++) a.grad[i * c + start + j] += out.grad[i * len + j]; };
    return record(out);
  }

  // concat list of (r x ci) along columns
  function concatCols(list) {
    const r = list[0].r; let c = 0; for (const t of list) c += t.c;
    const out = new T(r, c);
    let off = 0;
    for (const t of list) { for (let i = 0; i < r; i++) for (let j = 0; j < t.c; j++) out.data[i * c + off + j] = t.data[i * t.c + j]; off += t.c; }
    out._prev = list.slice();
    out._back = function () {
      let o = 0;
      for (const t of list) { for (let i = 0; i < r; i++) for (let j = 0; j < t.c; j++) t.grad[i * t.c + j] += out.grad[i * c + o + j]; o += t.c; }
    };
    return record(out);
  }

  // add a (precomputed, constant) additive mask matrix (r x c) — no grad to mask
  function addConst(a, m /*Float64Array r*c*/) {
    const out = new T(a.r, a.c);
    const n = a.r * a.c;
    for (let i = 0; i < n; i++) out.data[i] = a.data[i] + m[i];
    out._prev = [a];
    out._back = function () { for (let i = 0; i < n; i++) a.grad[i] += out.grad[i]; };
    return record(out);
  }

  // embedding lookup: ids (length r) into table (V x D) -> (r x D)
  function gather(table, ids) {
    const r = ids.length, D = table.c, out = new T(r, D);
    for (let i = 0; i < r; i++) { const base = ids[i] * D; for (let j = 0; j < D; j++) out.data[i * D + j] = table.data[base + j]; }
    out._prev = [table];
    out._back = function () { for (let i = 0; i < r; i++) { const base = ids[i] * D; for (let j = 0; j < D; j++) table.grad[base + j] += out.grad[i * D + j]; } };
    return record(out);
  }

  // cross-entropy over rows of logits (r x V) vs targets[i]; only rows where weight[i]>0
  // returns {loss, node} where node carries grad. mean over active rows.
  function maskedCE(logits, targets, weights) {
    const r = logits.r, V = logits.c;
    let active = 0; for (let i = 0; i < r; i++) if (weights[i] > 0) active++;
    if (active === 0) active = 1;
    const probs = new Float64Array(r * V);
    let loss = 0;
    for (let i = 0; i < r; i++) {
      if (weights[i] <= 0) continue;
      let mx = -Infinity; for (let j = 0; j < V; j++) mx = Math.max(mx, logits.data[i * V + j]);
      let s = 0; for (let j = 0; j < V; j++) { const e = Math.exp(logits.data[i * V + j] - mx); probs[i * V + j] = e; s += e; }
      for (let j = 0; j < V; j++) probs[i * V + j] /= s;
      loss += -Math.log(Math.max(probs[i * V + targets[i]], 1e-12)) * weights[i];
    }
    loss /= active;
    const out = new T(1, 1); out.data[0] = loss;
    out._prev = [logits];
    out._back = function () {
      const go = out.grad[0] / active;
      for (let i = 0; i < r; i++) {
        if (weights[i] <= 0) continue;
        for (let j = 0; j < V; j++) {
          let d = probs[i * V + j];
          if (j === targets[i]) d -= 1;
          logits.grad[i * V + j] += go * d * weights[i];
        }
      }
    };
    record(out);
    return out;
  }

  function backward(loss) {
    // topo sort
    const topo = [], seen = new Set();
    (function build(n) { if (seen.has(n)) return; seen.add(n); for (const p of n._prev) build(p); topo.push(n); })(loss);
    loss.grad[0] = 1;
    for (let i = topo.length - 1; i >= 0; i--) if (topo[i]._back) topo[i]._back();
  }

  // ---------- parameter container + Adam ----------
  function Param(r, c, init) { const t = new T(r, c); if (init) init(t.data, r, c); t.isParam = true; return t; }

  function makeAdam(params, lr) {
    const m = params.map(p => new Float64Array(p.data.length));
    const v = params.map(p => new Float64Array(p.data.length));
    let t = 0; const b1 = 0.9, b2 = 0.999, eps = 1e-8;
    return {
      lr: lr,
      step: function (wd) {
        t++;
        const bc1 = 1 - Math.pow(b1, t), bc2 = 1 - Math.pow(b2, t);
        for (let k = 0; k < params.length; k++) {
          const p = params[k], g = p.grad, mk = m[k], vk = v[k];
          for (let i = 0; i < g.length; i++) {
            let gi = g[i];
            if (wd) gi += wd * p.data[i];
            mk[i] = b1 * mk[i] + (1 - b1) * gi;
            vk[i] = b2 * vk[i] + (1 - b2) * gi * gi;
            const mh = mk[i] / bc1, vh = vk[i] / bc2;
            p.data[i] -= this.lr * mh / (Math.sqrt(vh) + eps);
          }
        }
      },
      zero: function () { for (const p of params) p.grad.fill(0); }
    };
  }

  // ---------- Tiny Transformer ----------
  // config: {V, D, H, L (layers), seq, causal}
  function Transformer(cfg, rng) {
    const { V, D, H, layers, seq } = cfg;
    const hd = D / H;
    const params = [];
    const reg = (p) => { params.push(p); return p; };
    const randn = (scale) => (data) => { for (let i = 0; i < data.length; i++) data[i] = rng.normal() * scale; };
    const zeros = (data) => data.fill(0);
    const ones = (data) => data.fill(1);

    const Emb = reg(Param(V, D, randn(0.08)));
    const Pos = reg(Param(seq, D, randn(0.02)));
    const blocks = [];
    for (let l = 0; l < layers; l++) {
      const s = 1 / Math.sqrt(D);
      blocks.push({
        ln1g: reg(Param(1, D, ones)), ln1b: reg(Param(1, D, zeros)),
        Wq: reg(Param(D, D, randn(s))), bq: reg(Param(1, D, zeros)),
        Wk: reg(Param(D, D, randn(s))), bk: reg(Param(1, D, zeros)),
        Wv: reg(Param(D, D, randn(s))), bv: reg(Param(1, D, zeros)),
        Wo: reg(Param(D, D, randn(s))), bo: reg(Param(1, D, zeros)),
        ln2g: reg(Param(1, D, ones)), ln2b: reg(Param(1, D, zeros)),
        W1: reg(Param(D, 4 * D, randn(s))), b1: reg(Param(1, 4 * D, zeros)),
        W2: reg(Param(4 * D, D, randn(1 / Math.sqrt(4 * D)))), b2: reg(Param(1, D, zeros))
      });
    }
    const lnFg = reg(Param(1, D, ones)), lnFb = reg(Param(1, D, zeros));
    const Wout = reg(Param(D, V, randn(1 / Math.sqrt(D))));
    const bout = reg(Param(1, V, zeros));

    // precompute causal mask (seq x seq) if needed
    const causalMask = new Float64Array(seq * seq);
    if (cfg.causal) for (let i = 0; i < seq; i++) for (let j = 0; j < seq; j++) causalMask[i * seq + j] = j > i ? -1e9 : 0;

    function attention(x, blk) {
      const L = x.r;
      const q = addBias(matmul(x, blk.Wq), blk.bq);
      const k = addBias(matmul(x, blk.Wk), blk.bk);
      const v = addBias(matmul(x, blk.Wv), blk.bv);
      const heads = [];
      for (let h = 0; h < H; h++) {
        const qh = sliceCols(q, h * hd, hd);
        const kh = sliceCols(k, h * hd, hd);
        const vh = sliceCols(v, h * hd, hd);
        let scores = scale(matmul(qh, transpose(kh)), 1 / Math.sqrt(hd)); // L x L
        if (cfg.causal) scores = addConst(scores, causalMask);
        const attn = softmaxRows(scores);
        heads.push(matmul(attn, vh)); // L x hd
      }
      const cat = H === 1 ? heads[0] : concatCols(heads);
      return addBias(matmul(cat, blk.Wo), blk.bo);
    }

    function forward(ids) {
      let x = add(gather(Emb, ids), posSlice(ids.length));
      for (const blk of blocks) {
        const a = attention(layernorm(x, blk.ln1g, blk.ln1b), blk);
        x = add(x, a);
        const h = addBias(matmul(gelu(addBias(matmul(layernorm(x, blk.ln2g, blk.ln2b), blk.W1), blk.b1)), blk.W2), blk.b2);
        x = add(x, h);
      }
      x = layernorm(x, lnFg, lnFb);
      return addBias(matmul(x, Wout), bout); // L x V
    }

    function posSlice(L) {
      const out = new T(L, D);
      for (let i = 0; i < L; i++) for (let j = 0; j < D; j++) out.data[i * D + j] = Pos.data[i * D + j];
      out._prev = [Pos];
      out._back = function () { for (let i = 0; i < L; i++) for (let j = 0; j < D; j++) Pos.grad[i * D + j] += out.grad[i * D + j]; };
      return record(out);
    }

    return { params, forward, cfg };
  }

  function startTape() { TAPE = []; }
  function endTape() { const t = TAPE; TAPE = null; return t; }

  const api = { RNG, tensor, T, matmul, addBias, add, scale, gelu, layernorm, softmaxRows, transpose, sliceCols, concatCols, addConst, gather, maskedCE, backward, Param, makeAdam, Transformer, startTape, endTape };
  if (typeof module !== 'undefined' && module.exports) module.exports = api;
  root.DLM = api;
})(typeof window !== 'undefined' ? window : globalThis);
