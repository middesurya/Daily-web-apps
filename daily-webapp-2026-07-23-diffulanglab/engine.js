/* ============================================================================
   DiffuLangLab — engine.js
   A REAL masked discrete-diffusion language model (LLaDA / MDLM style),
   with a from-scratch bidirectional Transformer + manual backprop, trained
   entirely in the browser. Works in Node (for gradient-checking) and browser.

   Masked (absorbing-state) discrete diffusion, in one screen of math:
     forward:  each clean token is replaced by [MASK] independently with
               probability t, where t ~ U(0,1). alpha_t = 1 - t is the
               "keep" probability (linear schedule).
     model:    a bidirectional Transformer sees the whole noised sequence and
               predicts p_theta(x0 | x_t) at every masked position.
     loss:     weighted cross-entropy on masked tokens (Rao-Blackwellized
               NELBO):  L = E_{t,x0,xt}[ (1/t) * mean_{i in masked} CE_i ].
     sample:   start from all-[MASK]; reverse t: 1 -> 0 in T steps. At each
               step predict x0 for masked slots, then keep a fraction masked
               (ancestral: unmask prob (t-s)/t; or low-confidence remasking).
   ==========================================================================*/
(function (root) {
  'use strict';

  // ---- deterministic RNG (mulberry32) -------------------------------------
  function makeRng(seed) {
    let a = seed >>> 0;
    return function () {
      a |= 0; a = (a + 0x6D2B79F5) | 0;
      let t = Math.imul(a ^ (a >>> 15), 1 | a);
      t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
      return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
    };
  }
  function gauss(rng) { // Box-Muller
    let u = 0, v = 0;
    while (u === 0) u = rng();
    while (v === 0) v = rng();
    return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * v);
  }

  // ---- tiny matrix helpers (nested arrays) --------------------------------
  function zeros(m, n) { const A = new Array(m); for (let i = 0; i < m; i++) A[i] = new Float64Array(n); return A; }
  function zeros1(n) { return new Float64Array(n); }
  function randMat(m, n, scale, rng) {
    const A = zeros(m, n);
    for (let i = 0; i < m; i++) for (let j = 0; j < n; j++) A[i][j] = gauss(rng) * scale;
    return A;
  }
  function matmul(A, B, m, k, n) { // A:m x k, B:k x n
    const C = zeros(m, n);
    for (let i = 0; i < m; i++) {
      const Ai = A[i], Ci = C[i];
      for (let p = 0; p < k; p++) {
        const a = Ai[p]; if (a === 0) continue;
        const Bp = B[p];
        for (let j = 0; j < n; j++) Ci[j] += a * Bp[j];
      }
    }
    return C;
  }
  function addRows(A, m, n, bias) { // add bias[n] to each row (in place)
    for (let i = 0; i < m; i++) { const Ai = A[i]; for (let j = 0; j < n; j++) Ai[j] += bias[j]; }
  }

  // ---- activations --------------------------------------------------------
  function sigmoid(x) { return 1 / (1 + Math.exp(-x)); }
  function silu(x) { return x * sigmoid(x); }
  function siluGrad(x) { const s = sigmoid(x); return s + x * s * (1 - s); }

  // ============================================================================
  //  MODEL
  // ============================================================================
  function Model(cfg) {
    this.cfg = Object.assign({ V: 22, L: 8, d: 48, H: 3, layers: 2, dff: 96, seed: 1 }, cfg);
    this.rng = makeRng(this.cfg.seed);
    this.init();
  }

  Model.prototype.init = function () {
    const c = this.cfg, rng = this.rng;
    const s = 0.02;
    const P = {};
    P.emb = randMat(c.V, c.d, s, rng);
    P.pos = randMat(c.L, c.d, s, rng);
    P.layers = [];
    for (let l = 0; l < c.layers; l++) {
      const lp = {};
      lp.ln1g = ones(c.d); lp.ln1b = zeros1(c.d);
      lp.Wq = randMat(c.d, c.d, s, rng);
      lp.Wk = randMat(c.d, c.d, s, rng);
      lp.Wv = randMat(c.d, c.d, s, rng);
      lp.Wo = randMat(c.d, c.d, s, rng);
      lp.ln2g = ones(c.d); lp.ln2b = zeros1(c.d);
      lp.W1 = randMat(c.d, c.dff, s, rng); lp.b1 = zeros1(c.dff);
      lp.W2 = randMat(c.dff, c.d, s, rng); lp.b2 = zeros1(c.d);
      P.layers.push(lp);
    }
    P.lnfg = ones(c.d); P.lnfb = zeros1(c.d);
    P.Wout = randMat(c.d, c.V, s, rng); P.bout = zeros1(c.V);
    this.P = P;
    this.initAdam();
  };
  function ones(n) { const a = new Float64Array(n); a.fill(1); return a; }

  // iterate every parameter tensor (for optimizer / grad-check)
  Model.prototype.eachParam = function (fn) {
    const P = this.P, c = this.cfg;
    fn('emb', P.emb, c.V, c.d);
    fn('pos', P.pos, c.L, c.d);
    for (let l = 0; l < c.layers; l++) {
      const lp = P.layers[l], pre = 'L' + l + '.';
      fn(pre + 'ln1g', [lp.ln1g], 1, c.d); fn(pre + 'ln1b', [lp.ln1b], 1, c.d);
      fn(pre + 'Wq', lp.Wq, c.d, c.d); fn(pre + 'Wk', lp.Wk, c.d, c.d);
      fn(pre + 'Wv', lp.Wv, c.d, c.d); fn(pre + 'Wo', lp.Wo, c.d, c.d);
      fn(pre + 'ln2g', [lp.ln2g], 1, c.d); fn(pre + 'ln2b', [lp.ln2b], 1, c.d);
      fn(pre + 'W1', lp.W1, c.d, c.dff); fn(pre + 'b1', [lp.b1], 1, c.dff);
      fn(pre + 'W2', lp.W2, c.dff, c.d); fn(pre + 'b2', [lp.b2], 1, c.d);
    }
    fn('lnfg', [P.lnfg], 1, c.d); fn('lnfb', [P.lnfb], 1, c.d);
    fn('Wout', P.Wout, c.d, c.V); fn('bout', [P.bout], 1, c.V);
  };

  // ---- LayerNorm (row-wise over d) ---------------------------------------
  function layerNorm(x, L, d, g, b) {
    const out = zeros(L, d), cache = { mu: new Float64Array(L), inv: new Float64Array(L), xhat: zeros(L, d), g: g };
    const eps = 1e-5;
    for (let i = 0; i < L; i++) {
      const xi = x[i]; let mu = 0;
      for (let j = 0; j < d; j++) mu += xi[j]; mu /= d;
      let v = 0;
      for (let j = 0; j < d; j++) { const dd = xi[j] - mu; v += dd * dd; } v /= d;
      const inv = 1 / Math.sqrt(v + eps);
      cache.mu[i] = mu; cache.inv[i] = inv;
      const oi = out[i], xh = cache.xhat[i];
      for (let j = 0; j < d; j++) { const h = (xi[j] - mu) * inv; xh[j] = h; oi[j] = g[j] * h + b[j]; }
    }
    return { out: out, cache: cache };
  }
  function layerNormBack(dout, cache, L, d, dg, db) {
    const dx = zeros(L, d), g = cache.g;
    for (let i = 0; i < L; i++) {
      const doi = dout[i], xh = cache.xhat[i], inv = cache.inv[i], dxi = dx[i];
      let sdy = 0, sdyx = 0;
      for (let j = 0; j < d; j++) {
        const dy = doi[j] * g[j];
        sdy += dy; sdyx += dy * xh[j];
        dg[j] += doi[j] * xh[j]; db[j] += doi[j];
      }
      for (let j = 0; j < d; j++) {
        const dy = doi[j] * g[j];
        dxi[j] = inv / d * (d * dy - sdy - xh[j] * sdyx);
      }
    }
    return dx;
  }

  // ============================================================================
  //  FORWARD  (single sequence of token ids, length L)
  //  returns logits [L x V] and a cache for backward
  // ============================================================================
  Model.prototype.forward = function (ids) {
    const c = this.cfg, P = this.P, L = c.L, d = c.d, H = c.H, dk = d / H;
    const cache = { ids: ids, layers: [] };
    // embeddings
    let x = zeros(L, d);
    for (let i = 0; i < L; i++) { const e = P.emb[ids[i]], p = P.pos[i], xi = x[i]; for (let j = 0; j < d; j++) xi[j] = e[j] + p[j]; }
    cache.x0 = x;

    for (let l = 0; l < c.layers; l++) {
      const lp = P.layers[l], lc = {};
      // --- attention sublayer (pre-LN) ---
      const ln1 = layerNorm(x, L, d, lp.ln1g, lp.ln1b); lc.ln1 = ln1.cache;
      const h = ln1.out;
      const Q = matmul(h, lp.Wq, L, d, d);
      const K = matmul(h, lp.Wk, L, d, d);
      const Vv = matmul(h, lp.Wv, L, d, d);
      lc.h = h; lc.Q = Q; lc.K = K; lc.V = Vv;
      const ctx = zeros(L, d);
      lc.A = []; // per head attention matrices
      const scale = 1 / Math.sqrt(dk);
      for (let hd = 0; hd < H; hd++) {
        const off = hd * dk;
        const A = zeros(L, L);
        for (let i = 0; i < L; i++) {
          const Qi = Q[i]; let mx = -Infinity;
          const Ai = A[i];
          for (let j = 0; j < L; j++) {
            let s = 0; const Kj = K[j];
            for (let p = 0; p < dk; p++) s += Qi[off + p] * Kj[off + p];
            s *= scale; Ai[j] = s; if (s > mx) mx = s;
          }
          let sum = 0;
          for (let j = 0; j < L; j++) { const e = Math.exp(Ai[j] - mx); Ai[j] = e; sum += e; }
          for (let j = 0; j < L; j++) Ai[j] /= sum;
          // ctx_i += A_ij * V_j  (head slice)
          const ci = ctx[i];
          for (let j = 0; j < L; j++) { const a = Ai[j], Vj = Vv[j]; for (let p = 0; p < dk; p++) ci[off + p] += a * Vj[off + p]; }
        }
        lc.A.push(A);
      }
      lc.ctx = ctx;
      const attn = matmul(ctx, lp.Wo, L, d, d);
      // residual
      const x1 = zeros(L, d);
      for (let i = 0; i < L; i++) { const xi = x[i], ai = attn[i], oi = x1[i]; for (let j = 0; j < d; j++) oi[j] = xi[j] + ai[j]; }
      lc.x1 = x1;
      // --- MLP sublayer ---
      const ln2 = layerNorm(x1, L, d, lp.ln2g, lp.ln2b); lc.ln2 = ln2.cache;
      const h2 = ln2.out; lc.h2 = h2;
      const pre = matmul(h2, lp.W1, L, d, c.dff); addRows(pre, L, c.dff, lp.b1);
      lc.pre = pre;
      const act = zeros(L, c.dff);
      for (let i = 0; i < L; i++) { const pi = pre[i], ai = act[i]; for (let j = 0; j < c.dff; j++) ai[j] = silu(pi[j]); }
      lc.act = act;
      const ff = matmul(act, lp.W2, L, c.dff, d); addRows(ff, L, d, lp.b2);
      const x2 = zeros(L, d);
      for (let i = 0; i < L; i++) { const xi = x1[i], fi = ff[i], oi = x2[i]; for (let j = 0; j < d; j++) oi[j] = xi[j] + fi[j]; }
      lc.xout = x2;
      cache.layers.push(lc);
      x = x2;
    }
    // final LN + head
    const lnf = layerNorm(x, L, d, P.lnfg, P.lnfb); cache.lnf = lnf.cache; cache.xf = lnf.out;
    const logits = matmul(lnf.out, P.Wout, L, d, c.V); addRows(logits, L, c.V, P.bout);
    cache.logits = logits;
    return { logits: logits, cache: cache };
  };

  // softmax row (returns probs)
  function softmaxRow(logits, n) {
    let mx = -Infinity; for (let j = 0; j < n; j++) if (logits[j] > mx) mx = logits[j];
    const p = new Float64Array(n); let s = 0;
    for (let j = 0; j < n; j++) { const e = Math.exp(logits[j] - mx); p[j] = e; s += e; }
    for (let j = 0; j < n; j++) p[j] /= s;
    return p;
  }

  // ============================================================================
  //  BACKWARD  — accumulates grads into G. targets=x0 ids, maskArr[i]=1 if
  //  position i is masked (contributes to loss), weight = scalar (e.g. 1/t / nMasked)
  //  returns the (weighted) loss for this sequence.
  // ============================================================================
  Model.prototype.backward = function (fwd, targets, maskArr, weight, G) {
    const c = this.cfg, P = this.P, L = c.L, d = c.d, H = c.H, dk = d / H;
    const cache = fwd.cache;
    let loss = 0;
    // dLogits
    const dLogits = zeros(L, c.V);
    for (let i = 0; i < L; i++) {
      if (!maskArr[i]) continue;
      const p = softmaxRow(cache.logits[i], c.V);
      const tgt = targets[i];
      loss += -Math.log(Math.max(p[tgt], 1e-12)) * weight;
      const dl = dLogits[i];
      for (let j = 0; j < c.V; j++) dl[j] = p[j] * weight;
      dl[tgt] -= weight;
    }
    // head: logits = xf Wout + bout
    // dWout = xf^T dLogits ; dbout = sum dLogits ; dxf = dLogits Wout^T
    accumMatmulBack(cache.xf, P.Wout, dLogits, L, d, c.V, G.Wout, null, G.bout, gDxf(L, d));
    const dxf = gDxf.last;
    // final LN back
    let dx = layerNormBack(dxf, cache.lnf, L, d, G.lnfg, G.lnfb);

    for (let l = c.layers - 1; l >= 0; l--) {
      const lp = P.layers[l], lc = cache.layers[l], G_l = G.layers[l];
      // x2 = x1 + ff  -> dx1 += dx ; dff = dx
      const dff = dx; // through residual, ff branch gets dx; x1 branch gets dx too
      // ff = act W2 + b2
      const dact = zeros(L, c.dff);
      accumMatmulBack(lc.act, lp.W2, dff, L, c.dff, d, G_l.W2, dact, G_l.b2, null);
      // silu back
      const dpre = zeros(L, c.dff);
      for (let i = 0; i < L; i++) { const pi = lc.pre[i], di = dact[i], oi = dpre[i]; for (let j = 0; j < c.dff; j++) oi[j] = di[j] * siluGrad(pi[j]); }
      // pre = h2 W1 + b1
      const dh2 = zeros(L, d);
      accumMatmulBack(lc.h2, lp.W1, dpre, L, d, c.dff, G_l.W1, dh2, G_l.b1, null);
      // ln2 back -> dx1 (add to residual dx)
      const dx1_mlp = layerNormBack(dh2, lc.ln2, L, d, G_l.ln2g, G_l.ln2b);
      const dx1 = zeros(L, d);
      for (let i = 0; i < L; i++) { const a = dx[i], b = dx1_mlp[i], o = dx1[i]; for (let j = 0; j < d; j++) o[j] = a[j] + b[j]; }
      // x1 = x + attn -> dx_res = dx1 ; dattn = dx1
      const dattn = dx1;
      // attn = ctx Wo
      const dctx = zeros(L, d);
      accumMatmulBack(lc.ctx, lp.Wo, dattn, L, d, d, G_l.Wo, dctx, null, null);
      // attention back: ctx_i = sum_j A_ij V_j (per head). Need dQ,dK,dV and dA.
      const dQ = zeros(L, d), dK = zeros(L, d), dVv = zeros(L, d);
      const scale = 1 / Math.sqrt(dk);
      for (let hd = 0; hd < H; hd++) {
        const off = hd * dk, A = lc.A[hd];
        // dA_ij = dctx_i . V_j (head slice) ; dV_j += sum_i A_ij dctx_i
        const dA = zeros(L, L);
        for (let i = 0; i < L; i++) {
          const dci = dctx[i], Ai = A[i], dAi = dA[i];
          for (let j = 0; j < L; j++) {
            let s = 0; const Vj = lc.V[j];
            for (let p = 0; p < dk; p++) s += dci[off + p] * Vj[off + p];
            dAi[j] = s;
          }
          for (let j = 0; j < L; j++) { const a = Ai[j], dVj = dVv[j]; for (let p = 0; p < dk; p++) dVj[off + p] += a * dci[off + p]; }
        }
        // softmax back per row: dS_ij = A_ij (dA_ij - sum_k A_ik dA_ik)
        // then scores_ij = scale * Q_i.K_j -> dQ_i += scale*dS_ij*K_j ; dK_j += scale*dS_ij*Q_i
        for (let i = 0; i < L; i++) {
          const Ai = A[i], dAi = dA[i]; let dot = 0;
          for (let j = 0; j < L; j++) dot += Ai[j] * dAi[j];
          const Qi = lc.Q[i], dQi = dQ[i];
          for (let j = 0; j < L; j++) {
            const dS = Ai[j] * (dAi[j] - dot) * scale;
            const Kj = lc.K[j], dKj = dK[j];
            for (let p = 0; p < dk; p++) { dQi[off + p] += dS * Kj[off + p]; dKj[off + p] += dS * Qi[off + p]; }
          }
        }
      }
      // Q=h Wq etc -> dh from three, plus dWq..
      const dh = zeros(L, d);
      accumMatmulBack(lc.h, lp.Wq, dQ, L, d, d, G_l.Wq, dh, null, null);
      accumMatmulBack(lc.h, lp.Wk, dK, L, d, d, G_l.Wk, dh, null, null);
      accumMatmulBack(lc.h, lp.Wv, dVv, L, d, d, G_l.Wv, dh, null, null);
      // ln1 back
      const dx_attn = layerNormBack(dh, lc.ln1, L, d, G_l.ln1g, G_l.ln1b);
      // total dx into this layer's input x = residual(dattn path -> dx1) + dx_attn
      const dxin = zeros(L, d);
      for (let i = 0; i < L; i++) { const a = dx1[i], b = dx_attn[i], o = dxin[i]; for (let j = 0; j < d; j++) o[j] = a[j] + b[j]; }
      dx = dxin;
    }
    // embeddings: x0_i = emb[ids_i] + pos_i
    for (let i = 0; i < L; i++) {
      const gi = dx[i], id = cache.ids[i];
      const ge = G.emb[id], gp = G.pos[i];
      for (let j = 0; j < d; j++) { ge[j] += gi[j]; gp[j] += gi[j]; }
    }
    return loss;
  };

  // helper: given Y = X W (+ bias), and dY, accumulate dW (X^T dY), db (sum dY),
  // and dX (dY W^T) into provided accumulators (any may be null).
  function accumMatmulBack(X, W, dY, m, k, n, dW, dX, db, dXout) {
    // dW[k][n] += X^T dY
    if (dW) {
      for (let i = 0; i < m; i++) {
        const Xi = X[i], dYi = dY[i];
        for (let p = 0; p < k; p++) { const x = Xi[p]; if (x === 0) continue; const dWp = dW[p]; for (let j = 0; j < n; j++) dWp[j] += x * dYi[j]; }
      }
    }
    if (db) { for (let i = 0; i < m; i++) { const dYi = dY[i]; for (let j = 0; j < n; j++) db[j] += dYi[j]; } }
    if (dX || dXout) {
      const target = dX || zeros(m, k);
      for (let i = 0; i < m; i++) {
        const dYi = dY[i], ti = target[i];
        for (let j = 0; j < n; j++) { const g = dYi[j]; if (g === 0) continue; for (let p = 0; p < k; p++) ti[p] += g * W[p][j]; }
      }
      if (dXout) dXout(target);
    }
  }
  // capture holder for dxf (final LN input grad)
  function gDxf(L, d) { const t = zeros(L, d); gDxf.last = t; return function (v) { gDxf.last = v; }; }

  // ---- gradient container mirroring params (zeroed) -----------------------
  Model.prototype.zeroGrad = function () {
    const c = this.cfg;
    const G = { emb: zeros(c.V, c.d), pos: zeros(c.L, c.d), layers: [] };
    for (let l = 0; l < c.layers; l++) {
      G.layers.push({
        ln1g: zeros1(c.d), ln1b: zeros1(c.d),
        Wq: zeros(c.d, c.d), Wk: zeros(c.d, c.d), Wv: zeros(c.d, c.d), Wo: zeros(c.d, c.d),
        ln2g: zeros1(c.d), ln2b: zeros1(c.d),
        W1: zeros(c.d, c.dff), b1: zeros1(c.dff), W2: zeros(c.dff, c.d), b2: zeros1(c.d)
      });
    }
    G.lnfg = zeros1(c.d); G.lnfb = zeros1(c.d);
    G.Wout = zeros(c.d, c.V); G.bout = zeros1(c.V);
    return G;
  };

  // ---- Adam optimizer -----------------------------------------------------
  Model.prototype.initAdam = function () {
    this.adam = { t: 0, m: this.zeroGrad(), v: this.zeroGrad() };
  };
  Model.prototype.step = function (G, lr, wd) {
    const b1 = 0.9, b2 = 0.999, eps = 1e-8;
    this.adam.t++;
    const t = this.adam.t;
    const bc1 = 1 - Math.pow(b1, t), bc2 = 1 - Math.pow(b2, t);
    wd = wd || 0;
    const M = this.adam.m, Vv = this.adam.v;
    const upd = (Pn, Gn, Mn, Vn, rows, cols) => {
      for (let i = 0; i < rows; i++) {
        const Pi = Pn[i], Gi = Gn[i], Mi = Mn[i], Vi = Vn[i];
        for (let j = 0; j < cols; j++) {
          let g = Gi[j];
          Mi[j] = b1 * Mi[j] + (1 - b1) * g;
          Vi[j] = b2 * Vi[j] + (1 - b2) * g * g;
          const mh = Mi[j] / bc1, vh = Vi[j] / bc2;
          Pi[j] -= lr * (mh / (Math.sqrt(vh) + eps) + wd * Pi[j]);
        }
      }
    };
    const P = this.P, c = this.cfg;
    upd(P.emb, G.emb, M.emb, Vv.emb, c.V, c.d);
    upd(P.pos, G.pos, M.pos, Vv.pos, c.L, c.d);
    for (let l = 0; l < c.layers; l++) {
      const lp = P.layers[l], g = G.layers[l], m = M.layers[l], v = Vv.layers[l];
      upd([lp.ln1g], [g.ln1g], [m.ln1g], [v.ln1g], 1, c.d);
      upd([lp.ln1b], [g.ln1b], [m.ln1b], [v.ln1b], 1, c.d);
      upd(lp.Wq, g.Wq, m.Wq, v.Wq, c.d, c.d);
      upd(lp.Wk, g.Wk, m.Wk, v.Wk, c.d, c.d);
      upd(lp.Wv, g.Wv, m.Wv, v.Wv, c.d, c.d);
      upd(lp.Wo, g.Wo, m.Wo, v.Wo, c.d, c.d);
      upd([lp.ln2g], [g.ln2g], [m.ln2g], [v.ln2g], 1, c.d);
      upd([lp.ln2b], [g.ln2b], [m.ln2b], [v.ln2b], 1, c.d);
      upd(lp.W1, g.W1, m.W1, v.W1, c.d, c.dff);
      upd([lp.b1], [g.b1], [m.b1], [v.b1], 1, c.dff);
      upd(lp.W2, g.W2, m.W2, v.W2, c.dff, c.d);
      upd([lp.b2], [g.b2], [m.b2], [v.b2], 1, c.d);
    }
    upd([P.lnfg], [G.lnfg], [M.lnfg], [Vv.lnfg], 1, c.d);
    upd([P.lnfb], [G.lnfb], [M.lnfb], [Vv.lnfb], 1, c.d);
    upd(P.Wout, G.Wout, M.Wout, Vv.Wout, c.d, c.V);
    upd([P.bout], [G.bout], [M.bout], [Vv.bout], 1, c.V);
  };

  // ============================================================================
  //  DIFFUSION utilities
  // ============================================================================
  // Corrupt a clean id sequence at level t (mask prob t). Returns {xt, mask}.
  function corrupt(ids, t, MASK, rng) {
    const xt = ids.slice(), mask = new Array(ids.length).fill(0);
    for (let i = 0; i < ids.length; i++) { if (rng() < t) { xt[i] = MASK; mask[i] = 1; } }
    return { xt: xt, mask: mask };
  }

  // ---- training step over a batch -----------------------------------------
  // data: function -> returns a clean id array (length L). tMin avoids 1/t blowups.
  Model.prototype.trainBatch = function (sampleClean, batch, MASK, rng, lr, wd, tMin) {
    const G = this.zeroGrad();
    let totLoss = 0, totTok = 0;
    tMin = tMin || 0.02;
    for (let b = 0; b < batch; b++) {
      const clean = sampleClean();
      let t = tMin + (1 - tMin) * rng();
      const cr = corrupt(clean, t, MASK, rng);
      let nMasked = 0; for (let i = 0; i < cr.mask.length; i++) nMasked += cr.mask[i];
      if (nMasked === 0) { // force at least one mask
        const j = Math.floor(rng() * clean.length); cr.mask[j] = 1; cr.xt[j] = MASK; nMasked = 1;
      }
      const weight = (1 / t) / (nMasked * batch); // (1/t) NELBO weight, averaged
      const fwd = this.forward(cr.xt);
      totLoss += this.backward(fwd, clean, cr.mask, weight, G) * nMasked * batch / (1 / t); // report raw CE mean
      totTok += nMasked;
    }
    this.step(G, lr, wd);
    return { loss: totLoss / batch, perToken: totLoss / Math.max(totTok, 1), tokens: totTok };
  };

  // ---- SAMPLING (reverse diffusion) ---------------------------------------
  // strategy: 'ancestral' | 'lowconf' | 'random'
  // Returns {frames:[{ids, revealed, conf}], final}
  Model.prototype.sample = function (opts) {
    const c = this.cfg, L = c.L, MASK = opts.MASK, T = opts.steps || 8, rng = opts.rng;
    const strat = opts.strategy || 'lowconf';
    const temp = opts.temp == null ? 0.9 : opts.temp;
    // start: all mask, unless a template with fixed positions provided
    const fixed = opts.fixed || new Array(L).fill(-1); // -1 = free
    let ids = new Array(L);
    let masked = new Array(L);
    for (let i = 0; i < L; i++) { if (fixed[i] >= 0) { ids[i] = fixed[i]; masked[i] = 0; } else { ids[i] = MASK; masked[i] = 1; } }
    const frames = [{ ids: ids.slice(), revealed: [], conf: new Float64Array(L) }];
    for (let s = 0; s < T; s++) {
      const t = 1 - s / T;        // current level
      const tn = 1 - (s + 1) / T; // next level (lower)
      const fwd = this.forward(ids);
      // predicted x0 dist + argmax + confidence per masked pos
      const pred = new Array(L), conf = new Float64Array(L), samp = new Array(L);
      for (let i = 0; i < L; i++) {
        if (!masked[i]) { conf[i] = 1; continue; }
        const p = softmaxRow(fwd.logits[i], c.V);
        // block MASK token from being predicted
        p[MASK] = 0; let z = 0; for (let j = 0; j < c.V; j++) z += p[j]; for (let j = 0; j < c.V; j++) p[j] /= z;
        let am = 0, best = -1; for (let j = 0; j < c.V; j++) if (p[j] > best) { best = p[j]; am = j; }
        pred[i] = am; conf[i] = best;
        // temperature sampling for the actual token
        samp[i] = temp <= 0.01 ? am : sampleFromProbs(p, temp, rng, c.V);
      }
      // decide which masked positions to reveal this step
      const maskedIdx = []; for (let i = 0; i < L; i++) if (masked[i]) maskedIdx.push(i);
      const revealNow = [];
      if (strat === 'lowconf') {
        // LLaDA-style: each step commit the most-confident ceil(remaining/stepsLeft)
        // tokens, re-mask the rest. Uniform schedule -> monotonic quality in steps.
        const stepsLeft = T - s;
        const nReveal = s === T - 1 ? maskedIdx.length : Math.ceil(maskedIdx.length / stepsLeft);
        maskedIdx.sort((a, b) => conf[b] - conf[a]);
        for (let k = 0; k < nReveal; k++) revealNow.push(maskedIdx[k]);
      } else if (strat === 'random') {
        const pReveal = t > 1e-6 ? (t - tn) / t : 1;
        for (const i of maskedIdx) if (rng() < pReveal || s === T - 1) revealNow.push(i);
      } else { // ancestral (MDLM) — each masked token unmasked w.p. (t-tn)/t
        const pReveal = t > 1e-6 ? (t - tn) / t : 1;
        for (const i of maskedIdx) if (rng() < pReveal || s === T - 1) revealNow.push(i);
      }
      for (const i of revealNow) { ids[i] = samp[i]; masked[i] = 0; }
      frames.push({ ids: ids.slice(), revealed: revealNow.slice(), conf: conf.slice(), t: t, tn: tn });
      let anyMasked = false; for (let i = 0; i < L; i++) if (masked[i]) anyMasked = true;
      if (!anyMasked) break;
    }
    return { frames: frames, final: ids.slice() };
  };

  function sampleFromProbs(p, temp, rng, n) {
    // apply temperature: p^(1/temp) renormalized
    const q = new Float64Array(n); let z = 0;
    for (let j = 0; j < n; j++) { const v = Math.pow(p[j], 1 / temp); q[j] = v; z += v; }
    let r = rng() * z, acc = 0;
    for (let j = 0; j < n; j++) { acc += q[j]; if (r <= acc) return j; }
    return n - 1;
  }

  // predict full x0 distribution given a (partly-masked) id sequence — for
  // infilling / confidence visualization utilities.
  Model.prototype.predict = function (ids, MASK) {
    const c = this.cfg;
    const fwd = this.forward(ids);
    const out = [];
    for (let i = 0; i < c.L; i++) {
      const p = softmaxRow(fwd.logits[i], c.V);
      out.push(p);
    }
    return out;
  };

  // ---- serialize / load (round to 5 sig digits to keep size down) ---------
  Model.prototype.serialize = function () {
    const flat = [];
    this.eachParam(function (name, T, rows, cols) {
      for (let i = 0; i < rows; i++) for (let j = 0; j < cols; j++) flat.push(Math.round(T[i][j] * 1e5) / 1e5);
    });
    return { cfg: this.cfg, w: flat };
  };
  Model.prototype.load = function (obj) {
    const flat = obj.w; let k = 0;
    this.eachParam(function (name, T, rows, cols) {
      for (let i = 0; i < rows; i++) for (let j = 0; j < cols; j++) T[i][j] = flat[k++];
    });
    this.initAdam();
    return this;
  };

  const API = { Model: Model, makeRng: makeRng, corrupt: corrupt, softmaxRow: softmaxRow };
  if (typeof module !== 'undefined' && module.exports) module.exports = API;
  root.DLL = API;
})(typeof window !== 'undefined' ? window : globalThis);
