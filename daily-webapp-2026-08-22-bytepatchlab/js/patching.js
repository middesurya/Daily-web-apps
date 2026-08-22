/* patching.js — segmentation algorithms for the tokenizer-free lab.
 *
 *  A) BLT entropy patching (Byte Latent Transformer, arXiv:2412.09871)
 *     Two schemes from the paper:
 *       - Global threshold: boundary where H(x_t) > theta.
 *       - Approx. monotonicity: boundary where H(x_t) - H(x_{t-1}) > delta
 *         (a *relative* entropy spike). Captures onsets even in high-H regions.
 *
 *  B) H-Net dynamic chunking (Hwang, Wang, Gu — arXiv:2507.07955)
 *     A routing module scores boundaries from adjacent-vector similarity:
 *       p_t = clamp( 0.5 * (1 - cos(q_t, k_{t-1})), 0, 1 )
 *     A boundary is placed where p_t > 0.5. The target compression ratio is
 *     encouraged by a ratio loss; here we expose the ratio live.
 *
 *  C) GreedyBPE — a small real byte-pair-encoding tokenizer trained on the
 *     corpus, used as the fixed-vocabulary baseline to contrast against.
 */
(function (global) {
  "use strict";

  /* ---------------- A) BLT entropy patching ---------------- */
  // curve: Float64Array of per-position entropy (bits). Returns array of
  // {start,end} patches over [0, n).
  function patchByGlobal(curve, theta) {
    const n = curve.length, patches = [];
    if (!n) return patches;
    let start = 0;
    for (let t = 1; t < n; t++) {
      if (curve[t] > theta) { patches.push({ start: start, end: t }); start = t; }
    }
    patches.push({ start: start, end: n });
    return patches;
  }

  function patchByMonotonic(curve, delta) {
    const n = curve.length, patches = [];
    if (!n) return patches;
    let start = 0;
    for (let t = 1; t < n; t++) {
      if (curve[t] - curve[t - 1] > delta) { patches.push({ start: start, end: t }); start = t; }
    }
    patches.push({ start: start, end: n });
    return patches;
  }

  function patchStats(patches, nBytes) {
    const sizes = patches.map(function (p) { return p.end - p.start; });
    const total = sizes.reduce(function (a, b) { return a + b; }, 0) || 1;
    const mean = total / (patches.length || 1);
    let varr = 0; sizes.forEach(function (s) { varr += (s - mean) * (s - mean); });
    varr = sizes.length ? varr / sizes.length : 0;
    return {
      count: patches.length,
      meanSize: mean,
      std: Math.sqrt(varr),
      minSize: sizes.length ? Math.min.apply(null, sizes) : 0,
      maxSize: sizes.length ? Math.max.apply(null, sizes) : 0,
      compression: nBytes / (patches.length || 1),
      sizes: sizes
    };
  }

  /* ---------------- B) H-Net dynamic chunking ---------------- */
  // vectors: array of Float64Array (one per byte position), typically byte
  // embeddings from the neural model. Returns {boundaries:[bool], probs:[num],
  // patches:[{start,end}]}.
  function cosine(a, b) {
    let dot = 0, na = 0, nb = 0;
    for (let i = 0; i < a.length; i++) { dot += a[i] * b[i]; na += a[i] * a[i]; nb += b[i] * b[i]; }
    if (na === 0 || nb === 0) return 0;
    return dot / (Math.sqrt(na) * Math.sqrt(nb));
  }

  function dynamicChunk(vectors, tau, normalize) {
    const n = vectors.length;
    const probs = new Float64Array(n);
    const boundaries = new Array(n).fill(false);
    if (!n) return { probs: probs, boundaries: boundaries, patches: [] };
    boundaries[0] = true; probs[0] = 1;
    // Raw H-Net boundary score: p_t = 1/2 (1 - cos(q_t, k_{t-1})).
    const raw = new Float64Array(n); raw[0] = 1;
    for (let t = 1; t < n; t++) raw[t] = Math.min(1, Math.max(0, 0.5 * (1 - cosine(vectors[t], vectors[t - 1]))));
    // With an UNTRAINED proxy encoder the raw scores 1/2(1-cos) sit in a narrow,
    // off-centre band. We standardise them (z-score) and pass through a logistic
    // so tau is a smooth, well-behaved boundary control centred at the median
    // dissimilarity (H-Net itself targets a compression ratio during training).
    if (normalize !== false && n > 2) {
      let mean = 0; for (let t = 1; t < n; t++) mean += raw[t]; mean /= (n - 1);
      let v = 0; for (let t = 1; t < n; t++) { const d = raw[t] - mean; v += d * d; }
      const sd = Math.sqrt(v / (n - 1)) || 1e-6;
      const k = 1.6; // logistic steepness
      for (let t = 1; t < n; t++) probs[t] = 1 / (1 + Math.exp(-k * (raw[t] - mean) / sd));
    } else {
      for (let t = 1; t < n; t++) probs[t] = raw[t];
    }
    for (let t = 1; t < n; t++) if (probs[t] > (tau == null ? 0.5 : tau)) boundaries[t] = true;
    // Build patches from boundaries.
    const patches = [];
    let start = 0;
    for (let t = 1; t < n; t++) if (boundaries[t]) { patches.push({ start: start, end: t }); start = t; }
    patches.push({ start: start, end: n });
    return { probs: probs, boundaries: boundaries, patches: patches };
  }

  /* ---------------- C) Greedy BPE tokenizer (real) ---------------- */
  function GreedyBPE(numMerges) {
    this.numMerges = numMerges || 200;
    this.merges = [];        // ordered list of [a,b] token-id pairs merged
    this.vocab = new Map();  // id -> byte array (for display)
    this.nextId = 256;
    for (let b = 0; b < 256; b++) this.vocab.set(b, [b]);
  }

  GreedyBPE.prototype.train = function (bytes) {
    // Work on a copy as a list of ids (start = raw bytes).
    let ids = bytes.slice();
    for (let m = 0; m < this.numMerges; m++) {
      // Count adjacent pairs.
      const counts = new Map();
      for (let i = 0; i < ids.length - 1; i++) {
        const k = ids[i] + "|" + ids[i + 1];
        counts.set(k, (counts.get(k) || 0) + 1);
      }
      // Best pair.
      let bestK = null, bestC = 1;
      counts.forEach(function (c, k) { if (c > bestC) { bestC = c; bestK = k; } });
      if (!bestK) break; // nothing repeats
      const parts = bestK.split("|").map(Number);
      const newId = this.nextId++;
      this.merges.push({ pair: parts, id: newId });
      this.vocab.set(newId, this.vocab.get(parts[0]).concat(this.vocab.get(parts[1])));
      // Apply merge.
      const merged = [];
      for (let i = 0; i < ids.length; i++) {
        if (i < ids.length - 1 && ids[i] === parts[0] && ids[i + 1] === parts[1]) { merged.push(newId); i++; }
        else merged.push(ids[i]);
      }
      ids = merged;
    }
    return this;
  };

  // Encode a byte array into token ids using learned merges (greedy, in order).
  GreedyBPE.prototype.encode = function (bytes) {
    let ids = bytes.slice();
    for (let m = 0; m < this.merges.length; m++) {
      const pair = this.merges[m].pair, id = this.merges[m].id;
      const merged = [];
      for (let i = 0; i < ids.length; i++) {
        if (i < ids.length - 1 && ids[i] === pair[0] && ids[i + 1] === pair[1]) { merged.push(id); i++; }
        else merged.push(ids[i]);
      }
      ids = merged;
    }
    return ids;
  };

  // Return token spans over the ORIGINAL byte stream: [{start,end,id}].
  GreedyBPE.prototype.segments = function (bytes) {
    const ids = this.encode(bytes);
    const spans = []; let pos = 0;
    for (let i = 0; i < ids.length; i++) {
      const len = this.vocab.get(ids[i]).length;
      spans.push({ start: pos, end: pos + len, id: ids[i] });
      pos += len;
    }
    return spans;
  };

  global.Patching = {
    patchByGlobal: patchByGlobal,
    patchByMonotonic: patchByMonotonic,
    patchStats: patchStats,
    dynamicChunk: dynamicChunk,
    cosine: cosine,
    GreedyBPE: GreedyBPE
  };
})(window);
