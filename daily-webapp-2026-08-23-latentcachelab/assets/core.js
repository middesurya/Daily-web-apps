/* =====================================================================
   LatentCacheLab — core.js
   Dependency-free numerical core: seeded RNG, tiny linear algebra,
   a compact symmetric-Jacobi SVD, and attention-variant constructors.
   Everything runs in the browser. No fetch, no libraries.
   ===================================================================== */
(function (global) {
  "use strict";

  /* ---------- Seeded RNG (mulberry32) ---------- */
  function mulberry32(seed) {
    let a = seed >>> 0;
    return function () {
      a |= 0; a = (a + 0x6D2B79F5) | 0;
      let t = Math.imul(a ^ (a >>> 15), 1 | a);
      t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
      return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
    };
  }
  // Standard-normal sampler from a uniform rng (Box–Muller).
  function makeGauss(rng) {
    let spare = null;
    return function () {
      if (spare !== null) { const v = spare; spare = null; return v; }
      let u = 0, v = 0, s = 0;
      do {
        u = rng() * 2 - 1; v = rng() * 2 - 1; s = u * u + v * v;
      } while (s >= 1 || s === 0);
      const mul = Math.sqrt((-2 * Math.log(s)) / s);
      spare = v * mul;
      return u * mul;
    };
  }

  /* ---------- Matrices as {r, c, d:Float64Array (row-major)} ---------- */
  function mat(r, c, fill) {
    const d = new Float64Array(r * c);
    if (fill !== undefined) d.fill(fill);
    return { r, c, d };
  }
  function randn(r, c, gauss, scale) {
    scale = scale === undefined ? 1 : scale;
    const m = mat(r, c);
    for (let i = 0; i < m.d.length; i++) m.d[i] = gauss() * scale;
    return m;
  }
  function matmul(A, B) {
    if (A.c !== B.r) throw new Error("matmul dim mismatch " + A.c + "x" + B.r);
    const C = mat(A.r, B.c);
    for (let i = 0; i < A.r; i++) {
      const ai = i * A.c;
      for (let k = 0; k < A.c; k++) {
        const a = A.d[ai + k];
        if (a === 0) continue;
        const bk = k * B.c, ci = i * B.c;
        for (let j = 0; j < B.c; j++) C.d[ci + j] += a * B.d[bk + j];
      }
    }
    return C;
  }
  function transpose(A) {
    const T = mat(A.c, A.r);
    for (let i = 0; i < A.r; i++)
      for (let j = 0; j < A.c; j++) T.d[j * A.r + i] = A.d[i * A.c + j];
    return T;
  }
  function frob(A) { let s = 0; for (let i = 0; i < A.d.length; i++) s += A.d[i] * A.d[i]; return Math.sqrt(s); }

  // row-wise softmax with optional causal mask on a square score matrix
  function softmaxRows(S, causal) {
    const out = mat(S.r, S.c);
    for (let i = 0; i < S.r; i++) {
      const lim = causal ? i : S.c - 1;
      let mx = -Infinity;
      for (let j = 0; j <= lim; j++) mx = Math.max(mx, S.d[i * S.c + j]);
      let sum = 0;
      for (let j = 0; j <= lim; j++) { const e = Math.exp(S.d[i * S.c + j] - mx); out.d[i * S.c + j] = e; sum += e; }
      for (let j = 0; j <= lim; j++) out.d[i * S.c + j] /= sum;
    }
    return out;
  }

  /* ---------- Symmetric Jacobi eigen-decomposition (small n) ----------
     Returns eigenvalues (desc) of a symmetric n x n matrix. Used to get
     singular values of tall matrices via the Gram matrix AᵀA. Robust for
     the modest dimensions used in the lab (n <= ~160).                   */
  function jacobiEigenvalues(Ain) {
    const n = Ain.r;
    const a = Float64Array.from(Ain.d); // work copy, row-major n x n
    const idx = (i, j) => i * n + j;
    let sweeps = 0;
    const maxSweeps = 100;
    while (sweeps++ < maxSweeps) {
      // off-diagonal magnitude
      let off = 0;
      for (let i = 0; i < n; i++)
        for (let j = i + 1; j < n; j++) off += a[idx(i, j)] * a[idx(i, j)];
      if (off < 1e-18) break;
      for (let p = 0; p < n; p++) {
        for (let q = p + 1; q < n; q++) {
          const apq = a[idx(p, q)];
          if (Math.abs(apq) < 1e-15) continue;
          const app = a[idx(p, p)], aqq = a[idx(q, q)];
          const phi = 0.5 * Math.atan2(2 * apq, aqq - app);
          const c = Math.cos(phi), s = Math.sin(phi);
          for (let k = 0; k < n; k++) {
            const akp = a[idx(k, p)], akq = a[idx(k, q)];
            a[idx(k, p)] = c * akp - s * akq;
            a[idx(k, q)] = s * akp + c * akq;
          }
          for (let k = 0; k < n; k++) {
            const apk = a[idx(p, k)], aqk = a[idx(q, k)];
            a[idx(p, k)] = c * apk - s * aqk;
            a[idx(q, k)] = s * apk + c * aqk;
          }
        }
      }
    }
    const eig = new Array(n);
    for (let i = 0; i < n; i++) eig[i] = a[idx(i, i)];
    eig.sort((x, y) => y - x);
    return eig;
  }

  // Singular values (desc) of A (r x c) via eigen of the smaller Gram matrix.
  function singularValues(A) {
    const small = Math.min(A.r, A.c);
    let G;
    if (A.r >= A.c) { G = matmul(transpose(A), A); } // c x c
    else { G = matmul(A, transpose(A)); }            // r x r
    const eig = jacobiEigenvalues(G);
    const sv = new Array(small);
    for (let i = 0; i < small; i++) sv[i] = Math.sqrt(Math.max(0, eig[i]));
    return sv;
  }

  /* Eckart–Young: relative Frobenius error of best rank-k approximation,
     for k = 0..min(r,c). error(k) = sqrt(Σ_{i>k} σ_i²  /  Σ σ_i²).       */
  function lowRankErrorCurve(A) {
    const sv = singularValues(A);
    const sq = sv.map((s) => s * s);
    const total = sq.reduce((a, b) => a + b, 0) || 1;
    const suffix = new Array(sq.length + 1);
    suffix[sq.length] = 0;
    for (let k = sq.length - 1; k >= 0; k--) suffix[k] = suffix[k + 1] + sq[k];
    const curve = [];
    for (let k = 0; k <= sq.length; k++) curve.push(Math.sqrt(suffix[k] / total));
    return { sv, curve }; // curve[k] = rel error keeping top-k
  }

  /* ---------- Attention variants ----------
     We compute REAL attention on a seeded toy sequence so the maps and
     footprints reflect an actual mechanism, not a mock-up.

     cfg: { T, dModel, nHeads, headDim, kvHeads (for GQA/MQA), latentDim,
            ropeDim, seed, causal }
     variant: 'mha' | 'mqa' | 'gqa' | 'mla'
  */
  function buildAttention(variant, cfg) {
    const { T, dModel, nHeads, headDim, seed, causal } = cfg;
    const rng = mulberry32(seed);
    const g = makeGauss(rng);
    const scaleX = 1;
    const X = randn(T, dModel, g, scaleX); // token hidden states

    // number of distinct K/V heads that are actually stored
    let kvHeads;
    if (variant === "mha") kvHeads = nHeads;
    else if (variant === "mqa") kvHeads = 1;
    else if (variant === "gqa") kvHeads = Math.max(1, cfg.kvHeads || 2);
    else kvHeads = nHeads; // mla reconstructs all heads from a shared latent

    const wScale = 1 / Math.sqrt(dModel);
    const Wq = []; // per query head: dModel x headDim
    for (let h = 0; h < nHeads; h++) Wq.push(randn(dModel, headDim, g, wScale));

    let Wk, Wv, Kh, Vh; // per stored kv head
    let latentInfo = null;

    if (variant === "mla") {
      // Down-projection to a shared latent, then per-head up-projections.
      const c = cfg.latentDim;
      const Wdkv = randn(dModel, c, g, wScale);           // dModel -> c
      const Latent = matmul(X, Wdkv);                      // T x c  (this is what is cached)
      const Wuk = [], Wuv = [];
      Kh = []; Vh = [];
      for (let h = 0; h < nHeads; h++) {
        const wuk = randn(c, headDim, g, 1 / Math.sqrt(c));
        const wuv = randn(c, headDim, g, 1 / Math.sqrt(c));
        Wuk.push(wuk); Wuv.push(wuv);
        Kh.push(matmul(Latent, wuk)); // reconstructed per-head K
        Vh.push(matmul(Latent, wuv));
      }
      latentInfo = { c, Latent };
    } else {
      Wk = []; Wv = []; Kh = []; Vh = [];
      for (let h = 0; h < kvHeads; h++) {
        const wk = randn(dModel, headDim, g, wScale);
        const wv = randn(dModel, headDim, g, wScale);
        Wk.push(wk); Wv.push(wv);
        Kh.push(matmul(X, wk));
        Vh.push(matmul(X, wv));
      }
    }

    // Compute attention maps per query head (map kv head by grouping).
    const invSqrt = 1 / Math.sqrt(headDim);
    const maps = [];       // attention probability matrices per query head
    const perHeadOut = []; // T x headDim outputs (not heavily used in UI)
    for (let h = 0; h < nHeads; h++) {
      const Q = matmul(X, Wq[h]); // T x headDim
      let kvIndex;
      if (variant === "mha" || variant === "mla") kvIndex = h;
      else if (variant === "mqa") kvIndex = 0;
      else { const perGroup = nHeads / kvHeads; kvIndex = Math.floor(h / perGroup); }
      const K = Kh[kvIndex];
      const V = Vh[kvIndex];
      const S = matmul(Q, transpose(K)); // T x T
      for (let i = 0; i < S.d.length; i++) S.d[i] *= invSqrt;
      const P = softmaxRows(S, causal);
      maps.push(P);
      perHeadOut.push(matmul(P, V));
    }

    return { variant, kvHeads, maps, perHeadOut, latentInfo, X };
  }

  /* ---------- KV-cache footprint math (bytes per token, per layer) ---------- */
  // Returns bytes/token/layer for a given method and config.
  function kvBytesPerTokenPerLayer(method, cfg, bytesPerElem) {
    const be = bytesPerElem;
    const { nHeads, headDim } = cfg;
    if (method === "mha") return 2 * nHeads * headDim * be;
    if (method === "mqa") return 2 * 1 * headDim * be;
    if (method === "gqa") return 2 * cfg.kvHeads * headDim * be;
    if (method === "mla") return (cfg.latentDim + cfg.ropeDim) * be; // single latent + shared decoupled rope key
    throw new Error("unknown method " + method);
  }

  /* ---------- RoPE helper: rotate a 2D pair by angle ---------- */
  function ropeAngle(pos, dimPairIndex, dimTotal, base) {
    base = base || 10000;
    const theta = 1 / Math.pow(base, (2 * dimPairIndex) / dimTotal);
    return pos * theta;
  }

  global.LCL = {
    mulberry32, makeGauss, mat, randn, matmul, transpose, frob,
    softmaxRows, jacobiEigenvalues, singularValues, lowRankErrorCurve,
    buildAttention, kvBytesPerTokenPerLayer, ropeAngle
  };
})(window);
