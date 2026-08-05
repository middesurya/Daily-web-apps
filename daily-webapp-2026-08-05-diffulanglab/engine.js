/* ============================================================================
   DiffuLangLab — pure-JS ML engine (no dependencies)
   Reverse-mode autograd over 2D tensors + a bidirectional Transformer
   mask-predictor trained with the masked-diffusion (absorbing-state) objective.
   Shared by the browser app; also runnable under Node for self-tests.
   ========================================================================== */
(function (root) {
  'use strict';

  /* ---------- seeded RNG (mulberry32) + gaussian ---------- */
  function RNG(seed) {
    let s = seed >>> 0;
    const r = () => {
      s |= 0; s = (s + 0x6D2B79F5) | 0;
      let t = Math.imul(s ^ (s >>> 15), 1 | s);
      t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
      return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
    };
    r.normal = () => {
      let u = 0, v = 0;
      while (u === 0) u = r();
      while (v === 0) v = r();
      return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * v);
    };
    return r;
  }

  /* ---------- tensor node ---------- */
  function node(r, c, d) {
    return { r, c, d: d || new Float64Array(r * c), g: new Float64Array(r * c), bk: null, pr: null };
  }

  /* ---------- ops (each returns a node with a backward closure) ---------- */
  function matmul(a, b) {
    // a:[r,k] b:[k,c] -> [r,c]
    const r = a.r, k = a.c, c = b.c;
    const o = node(r, c);
    const ad = a.d, bd = b.d, od = o.d;
    for (let i = 0; i < r; i++) {
      for (let j = 0; j < c; j++) {
        let s = 0;
        for (let p = 0; p < k; p++) s += ad[i * k + p] * bd[p * c + j];
        od[i * c + j] = s;
      }
    }
    o.pr = [a, b];
    o.bk = () => {
      const og = o.g, ag = a.g, bg = b.g;
      for (let i = 0; i < r; i++) {
        for (let p = 0; p < k; p++) {
          let s = 0;
          for (let j = 0; j < c; j++) s += og[i * c + j] * bd[p * c + j];
          ag[i * k + p] += s;
        }
      }
      for (let p = 0; p < k; p++) {
        for (let j = 0; j < c; j++) {
          let s = 0;
          for (let i = 0; i < r; i++) s += ad[i * k + p] * og[i * c + j];
          bg[p * c + j] += s;
        }
      }
    };
    return o;
  }

  function addRow(x, b) {
    // x:[r,c] + b:[1,c]
    const r = x.r, c = x.c, o = node(r, c);
    for (let i = 0; i < r; i++) for (let j = 0; j < c; j++) o.d[i * c + j] = x.d[i * c + j] + b.d[j];
    o.pr = [x, b];
    o.bk = () => {
      for (let i = 0; i < r; i++) for (let j = 0; j < c; j++) {
        x.g[i * c + j] += o.g[i * c + j];
        b.g[j] += o.g[i * c + j];
      }
    };
    return o;
  }

  function add(a, b) { // same shape residual
    const r = a.r, c = a.c, o = node(r, c);
    for (let i = 0; i < r * c; i++) o.d[i] = a.d[i] + b.d[i];
    o.pr = [a, b];
    o.bk = () => { for (let i = 0; i < r * c; i++) { a.g[i] += o.g[i]; b.g[i] += o.g[i]; } };
    return o;
  }

  function scale(a, s) {
    const o = node(a.r, a.c);
    for (let i = 0; i < a.d.length; i++) o.d[i] = a.d[i] * s;
    o.pr = [a];
    o.bk = () => { for (let i = 0; i < a.d.length; i++) a.g[i] += o.g[i] * s; };
    return o;
  }

  function gelu(a) {
    const o = node(a.r, a.c), k = Math.sqrt(2 / Math.PI);
    const cache = new Float64Array(a.d.length);
    for (let i = 0; i < a.d.length; i++) {
      const x = a.d[i], x3 = x * x * x;
      const t = Math.tanh(k * (x + 0.044715 * x3));
      o.d[i] = 0.5 * x * (1 + t);
      cache[i] = t;
    }
    o.pr = [a];
    o.bk = () => {
      for (let i = 0; i < a.d.length; i++) {
        const x = a.d[i], t = cache[i];
        const sech2 = 1 - t * t;
        const dt = k * (1 + 3 * 0.044715 * x * x);
        const dgelu = 0.5 * (1 + t) + 0.5 * x * sech2 * dt;
        a.g[i] += o.g[i] * dgelu;
      }
    };
    return o;
  }

  function layernorm(x, g, b) {
    const r = x.r, c = x.c, o = node(r, c), eps = 1e-5;
    const xhat = new Float64Array(r * c), inv = new Float64Array(r);
    for (let i = 0; i < r; i++) {
      let m = 0; for (let j = 0; j < c; j++) m += x.d[i * c + j]; m /= c;
      let v = 0; for (let j = 0; j < c; j++) { const d = x.d[i * c + j] - m; v += d * d; } v /= c;
      const is = 1 / Math.sqrt(v + eps); inv[i] = is;
      for (let j = 0; j < c; j++) {
        const h = (x.d[i * c + j] - m) * is; xhat[i * c + j] = h;
        o.d[i * c + j] = h * g.d[j] + b.d[j];
      }
    }
    o.pr = [x, g, b];
    o.bk = () => {
      for (let i = 0; i < r; i++) {
        const is = inv[i];
        let dh_sum = 0, dh_xhat = 0;
        const dh = new Float64Array(c);
        for (let j = 0; j < c; j++) {
          const gg = o.g[i * c + j];
          g.g[j] += gg * xhat[i * c + j];
          b.g[j] += gg;
          dh[j] = gg * g.d[j];
          dh_sum += dh[j];
          dh_xhat += dh[j] * xhat[i * c + j];
        }
        for (let j = 0; j < c; j++) {
          x.g[i * c + j] += is / c * (c * dh[j] - dh_sum - xhat[i * c + j] * dh_xhat);
        }
      }
    };
    return o;
  }

  function softmaxRows(a) {
    const r = a.r, c = a.c, o = node(r, c);
    for (let i = 0; i < r; i++) {
      let mx = -Infinity;
      for (let j = 0; j < c; j++) mx = Math.max(mx, a.d[i * c + j]);
      let s = 0;
      for (let j = 0; j < c; j++) { const e = Math.exp(a.d[i * c + j] - mx); o.d[i * c + j] = e; s += e; }
      for (let j = 0; j < c; j++) o.d[i * c + j] /= s;
    }
    o.pr = [a];
    o.bk = () => {
      for (let i = 0; i < r; i++) {
        let dot = 0;
        for (let j = 0; j < c; j++) dot += o.g[i * c + j] * o.d[i * c + j];
        for (let j = 0; j < c; j++) a.g[i * c + j] += o.d[i * c + j] * (o.g[i * c + j] - dot);
      }
    };
    return o;
  }

  function transpose(a) {
    const r = a.r, c = a.c, o = node(c, r);
    for (let i = 0; i < r; i++) for (let j = 0; j < c; j++) o.d[j * r + i] = a.d[i * c + j];
    o.pr = [a];
    o.bk = () => { for (let i = 0; i < r; i++) for (let j = 0; j < c; j++) a.g[i * c + j] += o.g[j * r + i]; };
    return o;
  }

  function concatCols(list) {
    const r = list[0].r; let tc = 0; for (const t of list) tc += t.c;
    const o = node(r, tc);
    let off = 0;
    for (const t of list) {
      for (let i = 0; i < r; i++) for (let j = 0; j < t.c; j++) o.d[i * tc + off + j] = t.d[i * t.c + j];
      off += t.c;
    }
    o.pr = list.slice();
    o.bk = () => {
      let of2 = 0;
      for (const t of list) {
        for (let i = 0; i < r; i++) for (let j = 0; j < t.c; j++) t.g[i * t.c + j] += o.g[i * tc + of2 + j];
        of2 += t.c;
      }
    };
    return o;
  }

  function embedRows(table, idx) {
    // table:[V,d], idx: int[T] -> [T,d]
    const T = idx.length, d = table.c, o = node(T, d);
    for (let t = 0; t < T; t++) for (let j = 0; j < d; j++) o.d[t * d + j] = table.d[idx[t] * d + j];
    o.pr = [table];
    o.bk = () => { for (let t = 0; t < T; t++) for (let j = 0; j < d; j++) table.g[idx[t] * d + j] += o.g[t * d + j]; };
    return o;
  }

  function ceMasked(logits, tgt, w) {
    // logits:[T,V], tgt:int[T], w:float[T] -> scalar loss node [1,1]
    const T = logits.r, V = logits.c, o = node(1, 1);
    const probs = new Float64Array(T * V);
    let loss = 0, W = 0;
    for (let t = 0; t < T; t++) {
      let mx = -Infinity;
      for (let j = 0; j < V; j++) mx = Math.max(mx, logits.d[t * V + j]);
      let s = 0;
      for (let j = 0; j < V; j++) { const e = Math.exp(logits.d[t * V + j] - mx); probs[t * V + j] = e; s += e; }
      for (let j = 0; j < V; j++) probs[t * V + j] /= s;
      if (w[t] > 0) { loss += w[t] * -Math.log(Math.max(probs[t * V + tgt[t]], 1e-12)); W += w[t]; }
    }
    W = W || 1;
    o.d[0] = loss / W;
    o.pr = [logits];
    o.bk = () => {
      const seed = o.g[0] / W;
      for (let t = 0; t < T; t++) {
        if (w[t] <= 0) continue;
        for (let j = 0; j < V; j++) {
          logits.g[t * V + j] += seed * w[t] * (probs[t * V + j] - (j === tgt[t] ? 1 : 0));
        }
      }
    };
    return o;
  }

  function backward(loss) {
    const topo = [], seen = new Set();
    (function build(n) {
      if (!n || seen.has(n)) return;
      seen.add(n);
      if (n.pr) for (const p of n.pr) build(p);
      topo.push(n);
    })(loss);
    loss.g[0] = 1;
    for (let i = topo.length - 1; i >= 0; i--) if (topo[i].bk) topo[i].bk();
  }

  /* ---------- toy grammar (the training distribution) ---------- */
  const GRAMMAR = {
    ART: ['the', 'a'],
    ADJ: ['small', 'ancient', 'silver', 'curious', 'distant', 'golden', 'restless', 'hidden'],
    NOUN: ['cat', 'robot', 'river', 'comet', 'garden', 'engine', 'sailor', 'signal', 'planet', 'forest'],
    VERB: ['watches', 'follows', 'builds', 'crosses', 'ignites', 'guards', 'echoes', 'remembers'],
    ADV: ['quietly', 'slowly', 'brightly', 'softly'],
    END: ['.']
  };
  const TEMPLATES = [
    ['ART', 'ADJ', 'NOUN', 'VERB', 'ART', 'ADJ', 'NOUN', 'END'],
    ['ART', 'NOUN', 'VERB', 'ADV', 'ART', 'ADJ', 'NOUN', 'END'],
    ['ART', 'ADJ', 'NOUN', 'ADV', 'VERB', 'ART', 'NOUN', 'END']
  ];
  const SEQLEN = 8;

  function buildVocab() {
    const words = [];
    const seen = new Set();
    for (const pos of Object.keys(GRAMMAR)) for (const w of GRAMMAR[pos]) if (!seen.has(w)) { seen.add(w); words.push(w); }
    const MASK = words.length;
    const vocab = words.length + 1;
    const w2i = {}; words.forEach((w, i) => w2i[w] = i);
    // allowed POS per position, and allowed word-id sets
    const posAllowed = [];
    for (let p = 0; p < SEQLEN; p++) {
      const set = new Set();
      for (const tpl of TEMPLATES) set.add(tpl[p]);
      posAllowed.push(set);
    }
    const wordAllowed = posAllowed.map(set => {
      const ids = new Set();
      for (const pos of set) for (const w of GRAMMAR[pos]) ids.add(w2i[w]);
      return ids;
    });
    return { words, w2i, MASK, vocab, posAllowed, wordAllowed };
  }

  function sampleSentence(rng, vb) {
    const tpl = TEMPLATES[(rng() * TEMPLATES.length) | 0];
    const ids = new Int32Array(SEQLEN);
    for (let p = 0; p < SEQLEN; p++) {
      const opts = GRAMMAR[tpl[p]];
      ids[p] = vb.w2i[opts[(rng() * opts.length) | 0]];
    }
    return ids;
  }

  // grammaticality score in [0,1]: per-position word-in-allowed-set + exact-template bonus handled by caller
  function grammaticality(ids, vb) {
    let ok = 0;
    for (let p = 0; p < SEQLEN; p++) if (vb.wordAllowed[p].has(ids[p])) ok++;
    return ok / SEQLEN;
  }
  function matchesTemplate(ids, vb) {
    // returns true if the POS pattern equals some template
    const posOf = {};
    for (const pos of Object.keys(GRAMMAR)) for (const w of GRAMMAR[pos]) posOf[vb.w2i[w]] = pos;
    for (const tpl of TEMPLATES) {
      let all = true;
      for (let p = 0; p < SEQLEN; p++) if (posOf[ids[p]] !== tpl[p]) { all = false; break; }
      if (all) return true;
    }
    return false;
  }

  /* ---------- the model ---------- */
  function Model(cfg) {
    cfg = cfg || {};
    const d = cfg.d || 48, H = cfg.H || 3, L = cfg.L || 2, dff = cfg.dff || (d * 2);
    const dh = Math.floor(d / H);
    const vb = buildVocab();
    const V = vb.vocab, T = SEQLEN;
    const rng = RNG(cfg.seed || 1234);
    const params = [];
    function P(r, c, sc) {
      const n = node(r, c);
      for (let i = 0; i < r * c; i++) n.d[i] = rng.normal() * sc;
      n.m = new Float64Array(r * c); n.v = new Float64Array(r * c);
      params.push(n); return n;
    }
    function Pconst(r, c, val) {
      const n = node(r, c); n.d.fill(val);
      n.m = new Float64Array(r * c); n.v = new Float64Array(r * c);
      params.push(n); return n;
    }
    const tok = P(V, d, 0.06);
    const pos = P(T, d, 0.02);
    const blocks = [];
    for (let l = 0; l < L; l++) {
      const blk = {
        ln1g: Pconst(1, d, 1), ln1b: Pconst(1, d, 0),
        Wq: [], Wk: [], Wv: [],
        Wo: P(d, d, 0.06 / Math.sqrt(L)),
        ln2g: Pconst(1, d, 1), ln2b: Pconst(1, d, 0),
        W1: P(d, dff, 0.06), b1: Pconst(1, dff, 0),
        W2: P(dff, d, 0.06 / Math.sqrt(L)), b2: Pconst(1, d, 0)
      };
      for (let h = 0; h < H; h++) { blk.Wq.push(P(d, dh, 0.08)); blk.Wk.push(P(d, dh, 0.08)); blk.Wv.push(P(d, dh, 0.08)); }
      blocks.push(blk);
    }
    const lnfg = Pconst(1, d, 1), lnfb = Pconst(1, d, 0);
    const unemb = P(d, V, 0.06), unembB = Pconst(1, V, 0);

    function forward(idx) {
      let x = add(embedRows(tok, idx), sliceRows(pos, idx.length));
      for (const blk of blocks) {
        const a = layernorm(x, blk.ln1g, blk.ln1b);
        const heads = [];
        for (let h = 0; h < H; h++) {
          const q = matmul(a, blk.Wq[h]), k = matmul(a, blk.Wk[h]), v = matmul(a, blk.Wv[h]);
          const sc = scale(matmul(q, transpose(k)), 1 / Math.sqrt(dh)); // [T,T] bidirectional (no mask)
          const att = softmaxRows(sc);
          heads.push(matmul(att, v));
        }
        const attnOut = matmul(concatCols(heads), blk.Wo);
        x = add(x, attnOut);
        const f = layernorm(x, blk.ln2g, blk.ln2b);
        const ff = matmul(gelu(addRow(matmul(f, blk.W1), blk.b1)), blk.W2);
        x = add(x, addRow(ff, blk.b2));
      }
      x = layernorm(x, lnfg, lnfb);
      const logits = addRow(matmul(x, unemb), unembB);
      return logits;
    }

    function sliceRows(mat, n) { // first n rows of pos [T,d] -> [n,d] (n<=T)
      const o = node(n, mat.c);
      for (let i = 0; i < n; i++) for (let j = 0; j < mat.c; j++) o.d[i * mat.c + j] = mat.d[i * mat.c + j];
      o.pr = [mat];
      o.bk = () => { for (let i = 0; i < n; i++) for (let j = 0; j < mat.c; j++) mat.g[i * mat.c + j] += o.g[i * mat.c + j]; };
      return o;
    }

    // corrupt a clean sequence by masking each position w.p. t
    function corrupt(idx, t, rng2) {
      const inp = idx.slice(), masked = new Uint8Array(idx.length);
      for (let i = 0; i < idx.length; i++) if (rng2() < t) { inp[i] = vb.MASK; masked[i] = 1; }
      return { inp, masked };
    }

    let adamT = 0;
    function zeroGrad() { for (const p of params) p.g.fill(0); }
    function adamStep(lr) {
      adamT++;
      const b1 = 0.9, b2 = 0.999, eps = 1e-8;
      const c1 = 1 - Math.pow(b1, adamT), c2 = 1 - Math.pow(b2, adamT);
      for (const p of params) {
        for (let i = 0; i < p.d.length; i++) {
          const g = p.g[i];
          p.m[i] = b1 * p.m[i] + (1 - b1) * g;
          p.v[i] = b2 * p.v[i] + (1 - b2) * g * g;
          p.d[i] -= lr * (p.m[i] / c1) / (Math.sqrt(p.v[i] / c2) + eps);
        }
      }
    }

    // one training step over `batch` fresh samples; returns {loss, acc}
    function trainStep(batch, lr, trng, weightByT) {
      zeroGrad();
      let lossSum = 0, correct = 0, tot = 0;
      for (let b = 0; b < batch; b++) {
        const clean = sampleSentence(trng, vb);
        const t = 0.05 + trng() * 0.9;
        const { inp, masked } = corrupt(clean, t, trng);
        // ensure at least one masked position
        let any = false; for (let i = 0; i < masked.length; i++) if (masked[i]) any = true;
        if (!any) { const p = (trng() * SEQLEN) | 0; inp[p] = vb.MASK; masked[p] = 1; }
        const w = new Float64Array(SEQLEN);
        const wt = weightByT ? (1 / t) : 1;
        for (let i = 0; i < SEQLEN; i++) w[i] = masked[i] ? wt : 0;
        const logits = forward(inp);
        const loss = ceMasked(logits, clean, w);
        backward(loss);
        lossSum += loss.d[0];
        // accuracy on masked positions (argmax)
        for (let i = 0; i < SEQLEN; i++) {
          if (!masked[i]) continue;
          let best = 0, bv = -Infinity;
          for (let j = 0; j < V; j++) { if (j === vb.MASK) continue; const val = logits.d[i * V + j]; if (val > bv) { bv = val; best = j; } }
          if (best === clean[i]) correct++;
          tot++;
        }
      }
      // gradient clipping (global norm)
      let gn = 0; for (const p of params) for (let i = 0; i < p.g.length; i++) gn += p.g[i] * p.g[i];
      gn = Math.sqrt(gn); const clip = 5;
      if (gn > clip) { const s = clip / gn; for (const p of params) for (let i = 0; i < p.g.length; i++) p.g[i] *= s; }
      adamStep(lr);
      return { loss: lossSum / batch, acc: tot ? correct / tot : 0 };
    }

    // plain inference forward (no grad needed) -> Float64Array logits [T,V]
    function logitsOf(idx) {
      const lg = forward(idx);
      return lg.d;
    }
    function probsAt(logitsArr, pos, temperature, forbidMask) {
      const V2 = V, out = new Float64Array(V2);
      let mx = -Infinity;
      const invT = 1 / Math.max(1e-3, temperature || 1);
      for (let j = 0; j < V2; j++) { let z = logitsArr[pos * V2 + j] * invT; if (forbidMask && j === vb.MASK) z = -1e9; out[j] = z; if (z > mx) mx = z; }
      let s = 0; for (let j = 0; j < V2; j++) { const e = Math.exp(out[j] - mx); out[j] = e; s += e; }
      for (let j = 0; j < V2; j++) out[j] /= s;
      return out;
    }

    return {
      cfg: { d, H, L, dff, dh }, vb, params,
      forward, logitsOf, probsAt, corrupt, trainStep, sampleSentence: (rng2) => sampleSentence(rng2, vb),
      grammaticality: (ids) => grammaticality(ids, vb), matchesTemplate: (ids) => matchesTemplate(ids, vb),
      numParams: () => params.reduce((a, p) => a + p.d.length, 0),
      SEQLEN
    };
  }

  const API = { RNG, node, matmul, addRow, add, scale, gelu, layernorm, softmaxRows, transpose, concatCols, embedRows, ceMasked, backward, Model, GRAMMAR, TEMPLATES, buildVocab, SEQLEN };
  if (typeof module !== 'undefined' && module.exports) module.exports = API;
  root.DLL = API;
})(typeof window !== 'undefined' ? window : globalThis);
