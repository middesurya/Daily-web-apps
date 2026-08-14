/* ==========================================================================
   GRPOLab engine — a from-scratch, Float64, reverse-mode autodiff micro-lib,
   a tiny causal Transformer language model, and RL-with-verifiable-rewards
   trainers (GRPO / REINFORCE / REINFORCE+baseline / PPO-value / Best-of-N).

   Zero dependencies. Runs identically in the browser and in Node (for tests).
   Everything is deterministic given a seed so the UI is reproducible.
   ========================================================================== */
(function (root) {
  "use strict";

  /* ----------------------------- RNG (deterministic) --------------------- */
  // mulberry32 — small, fast, good enough, fully reproducible.
  function RNG(seed) {
    let s = seed >>> 0;
    const r = function () {
      s |= 0; s = (s + 0x6D2B79F5) | 0;
      let t = Math.imul(s ^ (s >>> 15), 1 | s);
      t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
      return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
    };
    r.seed = function (x) { s = x >>> 0; };
    r.normal = function () { // Box–Muller
      let u = 0, v = 0;
      while (u === 0) u = r();
      while (v === 0) v = r();
      return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * v);
    };
    r.int = function (n) { return Math.floor(r() * n); };
    return r;
  }

  /* =========================================================================
     Autodiff core.  A Tensor is a 2D array (rows x cols) backed by Float64Array.
     Each op records a backward closure; backward() runs reverse-topo.
     ========================================================================= */
  let TAPE = null; // when non-null, ops push their backward closures here.

  class T {
    constructor(rows, cols, data) {
      this.r = rows; this.c = cols;
      this.data = data || new Float64Array(rows * cols);
      this.grad = null; // lazily allocated Float64Array
    }
    static from(rows, cols, arr) {
      const t = new T(rows, cols);
      for (let i = 0; i < arr.length; i++) t.data[i] = arr[i];
      return t;
    }
    zeroGrad() { if (this.grad) this.grad.fill(0); }
    ensureGrad() { if (!this.grad) this.grad = new Float64Array(this.r * this.c); return this.grad; }
  }

  function record(bw) { if (TAPE) TAPE.push(bw); }

  // out = A (r x k) @ B (k x c)
  function matmul(A, B) {
    const r = A.r, k = A.c, c = B.c;
    const out = new T(r, c);
    const ad = A.data, bd = B.data, od = out.data;
    for (let i = 0; i < r; i++) {
      for (let p = 0; p < k; p++) {
        const a = ad[i * k + p];
        if (a === 0) continue;
        const bo = p * c, oo = i * c;
        for (let j = 0; j < c; j++) od[oo + j] += a * bd[bo + j];
      }
    }
    record(function () {
      const og = out.grad; if (!og) return;
      const Ag = A.ensureGrad(), Bg = B.ensureGrad();
      for (let i = 0; i < r; i++) {
        for (let p = 0; p < k; p++) {
          let acc = 0; const oo = i * c, bo = p * c;
          for (let j = 0; j < c; j++) acc += og[oo + j] * bd[bo + j];
          Ag[i * k + p] += acc;
        }
      }
      for (let p = 0; p < k; p++) {
        for (let j = 0; j < c; j++) {
          let acc = 0;
          for (let i = 0; i < r; i++) acc += A.data[i * k + p] * og[i * c + j];
          Bg[p * c + j] += acc;
        }
      }
    });
    return out;
  }

  // out = X + bias (bias is 1 x c, broadcast over rows)
  function addBias(X, b) {
    const r = X.r, c = X.c, out = new T(r, c);
    for (let i = 0; i < r; i++) for (let j = 0; j < c; j++) out.data[i * c + j] = X.data[i * c + j] + b.data[j];
    record(function () {
      const og = out.grad; if (!og) return;
      const Xg = X.ensureGrad(), bg = b.ensureGrad();
      for (let i = 0; i < r; i++) for (let j = 0; j < c; j++) { Xg[i * c + j] += og[i * c + j]; bg[j] += og[i * c + j]; }
    });
    return out;
  }

  // elementwise add, same shape (residual)
  function add(A, B) {
    const out = new T(A.r, A.c);
    for (let i = 0; i < A.data.length; i++) out.data[i] = A.data[i] + B.data[i];
    record(function () {
      const og = out.grad; if (!og) return;
      const Ag = A.ensureGrad(), Bg = B.ensureGrad();
      for (let i = 0; i < og.length; i++) { Ag[i] += og[i]; Bg[i] += og[i]; }
    });
    return out;
  }

  function scale(A, s) {
    const out = new T(A.r, A.c);
    for (let i = 0; i < A.data.length; i++) out.data[i] = A.data[i] * s;
    record(function () { const og = out.grad; if (!og) return; const Ag = A.ensureGrad(); for (let i = 0; i < og.length; i++) Ag[i] += og[i] * s; });
    return out;
  }

  // GELU (tanh approximation, matches GPT-2)
  function gelu(A) {
    const out = new T(A.r, A.c);
    const c0 = Math.sqrt(2 / Math.PI);
    const cache = new Float64Array(A.data.length);
    for (let i = 0; i < A.data.length; i++) {
      const x = A.data[i];
      const inner = c0 * (x + 0.044715 * x * x * x);
      const t = Math.tanh(inner);
      out.data[i] = 0.5 * x * (1 + t);
      cache[i] = t; // store tanh for backward
    }
    record(function () {
      const og = out.grad; if (!og) return; const Ag = A.ensureGrad();
      for (let i = 0; i < og.length; i++) {
        const x = A.data[i], t = cache[i];
        const dinner = c0 * (1 + 3 * 0.044715 * x * x);
        const dt = (1 - t * t) * dinner;
        const dydx = 0.5 * (1 + t) + 0.5 * x * dt;
        Ag[i] += og[i] * dydx;
      }
    });
    return out;
  }

  // Per-row LayerNorm with gain g (1xc) and bias b (1xc)
  function layernorm(X, g, b) {
    const r = X.r, c = X.c, out = new T(r, c);
    const mean = new Float64Array(r), invstd = new Float64Array(r);
    const norm = new Float64Array(r * c);
    const eps = 1e-5;
    for (let i = 0; i < r; i++) {
      let m = 0; for (let j = 0; j < c; j++) m += X.data[i * c + j]; m /= c;
      let v = 0; for (let j = 0; j < c; j++) { const d = X.data[i * c + j] - m; v += d * d; } v /= c;
      const is = 1 / Math.sqrt(v + eps);
      mean[i] = m; invstd[i] = is;
      for (let j = 0; j < c; j++) { const nz = (X.data[i * c + j] - m) * is; norm[i * c + j] = nz; out.data[i * c + j] = nz * g.data[j] + b.data[j]; }
    }
    record(function () {
      const og = out.grad; if (!og) return;
      const Xg = X.ensureGrad(), gg = g.ensureGrad(), bg = b.ensureGrad();
      for (let i = 0; i < r; i++) {
        const is = invstd[i];
        // grads wrt gain/bias
        let dnormDot = 0, dnormSum = 0;
        const dnorm = new Float64Array(c);
        for (let j = 0; j < c; j++) {
          const o = og[i * c + j];
          gg[j] += o * norm[i * c + j];
          bg[j] += o;
          const dn = o * g.data[j];
          dnorm[j] = dn;
          dnormSum += dn;
          dnormDot += dn * norm[i * c + j];
        }
        for (let j = 0; j < c; j++) {
          Xg[i * c + j] += is / c * (c * dnorm[j] - dnormSum - norm[i * c + j] * dnormDot);
        }
      }
    });
    return out;
  }

  // Causal single-head self attention over H (T x d). Returns (T x d).
  function causalAttention(Q, K, V, scalev) {
    const Tn = Q.r, d = Q.c, out = new T(Tn, d);
    const probs = new Float64Array(Tn * Tn); // row-softmax weights (causal)
    // scores = Q K^T * scalev ; softmax over j<=i ; out = probs @ V
    for (let i = 0; i < Tn; i++) {
      let mx = -Infinity;
      const sc = new Float64Array(i + 1);
      for (let j = 0; j <= i; j++) {
        let s = 0; for (let p = 0; p < d; p++) s += Q.data[i * d + p] * K.data[j * d + p];
        s *= scalev; sc[j] = s; if (s > mx) mx = s;
      }
      let sum = 0; for (let j = 0; j <= i; j++) { const e = Math.exp(sc[j] - mx); sc[j] = e; sum += e; }
      for (let j = 0; j <= i; j++) { const w = sc[j] / sum; probs[i * Tn + j] = w; for (let p = 0; p < d; p++) out.data[i * d + p] += w * V.data[j * d + p]; }
    }
    record(function () {
      const og = out.grad; if (!og) return;
      const Qg = Q.ensureGrad(), Kg = K.ensureGrad(), Vg = V.ensureGrad();
      for (let i = 0; i < Tn; i++) {
        // dV and dprobs
        const dprob = new Float64Array(i + 1);
        for (let j = 0; j <= i; j++) {
          const w = probs[i * Tn + j];
          let dp = 0;
          for (let p = 0; p < d; p++) { const go = og[i * d + p]; Vg[j * d + p] += w * go; dp += go * V.data[j * d + p]; }
          dprob[j] = dp;
        }
        // softmax backward -> dscore
        let dot = 0; for (let j = 0; j <= i; j++) dot += dprob[j] * probs[i * Tn + j];
        for (let j = 0; j <= i; j++) {
          const dscore = probs[i * Tn + j] * (dprob[j] - dot) * scalev;
          for (let p = 0; p < d; p++) { Qg[i * d + p] += dscore * K.data[j * d + p]; Kg[j * d + p] += dscore * Q.data[i * d + p]; }
        }
      }
    });
    return out;
  }

  /* =========================================================================
     Tiny Transformer LM.
     tokens -> embed(+pos) -> [ln, attn, residual, ln, mlp, residual] -> ln -> logits
     ========================================================================= */
  function xavier(rng, fan_in, fan_out, n) {
    const a = Math.sqrt(6 / (fan_in + fan_out)), out = new Float64Array(n);
    for (let i = 0; i < n; i++) out[i] = (rng() * 2 - 1) * a;
    return out;
  }

  class GPT {
    constructor(cfg, rng) {
      this.cfg = cfg;
      const { vocab, d, dff, maxT, layers } = cfg;
      this.rng = rng;
      const P = {}; // parameters (Tensors)
      P.Wte = T.from(vocab, d, xavier(rng, vocab, d, vocab * d)); // token emb
      P.Wpe = T.from(maxT, d, xavier(rng, maxT, d, maxT * d));    // pos emb
      P.blocks = [];
      for (let l = 0; l < (layers || 1); l++) {
        const b = {};
        b.ln1g = T.from(1, d, ones(d)); b.ln1b = T.from(1, d, zeros(d));
        b.Wq = T.from(d, d, xavier(rng, d, d, d * d));
        b.Wk = T.from(d, d, xavier(rng, d, d, d * d));
        b.Wv = T.from(d, d, xavier(rng, d, d, d * d));
        b.Wo = T.from(d, d, xavier(rng, d, d, d * d));
        b.ln2g = T.from(1, d, ones(d)); b.ln2b = T.from(1, d, zeros(d));
        b.W1 = T.from(d, dff, xavier(rng, d, dff, d * dff)); b.b1 = T.from(1, dff, zeros(dff));
        b.W2 = T.from(dff, d, xavier(rng, dff, d, dff * d)); b.b2 = T.from(1, d, zeros(d));
        P.blocks.push(b);
      }
      P.lnfg = T.from(1, d, ones(d)); P.lnfb = T.from(1, d, zeros(d));
      P.Wu = T.from(d, vocab, xavier(rng, d, vocab, d * vocab)); P.bu = T.from(1, vocab, zeros(vocab));
      this.P = P;
      this.params = this._collect();
    }
    _collect() {
      const P = this.P, out = [P.Wte, P.Wpe, P.lnfg, P.lnfb, P.Wu, P.bu];
      for (const b of P.blocks) out.push(b.ln1g, b.ln1b, b.Wq, b.Wk, b.Wv, b.Wo, b.ln2g, b.ln2b, b.W1, b.b1, b.W2, b.b2);
      return out;
    }
    zeroGrad() { for (const p of this.params) p.zeroGrad(); }

    // embedding lookup with autodiff (scatter on backward)
    _embed(tokens) {
      const d = this.cfg.d, Tn = tokens.length, out = new T(Tn, d);
      const Wte = this.P.Wte, Wpe = this.P.Wpe;
      for (let i = 0; i < Tn; i++) for (let j = 0; j < d; j++) out.data[i * d + j] = Wte.data[tokens[i] * d + j] + Wpe.data[i * d + j];
      record(function () {
        const og = out.grad; if (!og) return;
        const wg = Wte.ensureGrad(), pg = Wpe.ensureGrad();
        for (let i = 0; i < Tn; i++) for (let j = 0; j < d; j++) { wg[tokens[i] * d + j] += og[i * d + j]; pg[i * d + j] += og[i * d + j]; }
      });
      return out;
    }

    // full forward producing logits (T x vocab). Builds tape if grad=true.
    forward(tokens, grad) {
      const prev = TAPE; TAPE = grad ? [] : null;
      const d = this.cfg.d, scalev = 1 / Math.sqrt(d);
      let x = this._embed(tokens);
      for (const b of this.P.blocks) {
        const h = layernorm(x, b.ln1g, b.ln1b);
        const Q = matmul(h, b.Wq), K = matmul(h, b.Wk), V = matmul(h, b.Wv);
        const att = causalAttention(Q, K, V, scalev);
        const ao = matmul(att, b.Wo);
        x = add(x, ao);
        const h2 = layernorm(x, b.ln2g, b.ln2b);
        const ff = matmul(gelu(addBias(matmul(h2, b.W1), b.b1)), b.W2);
        x = add(x, addBias(ff, b.b2));
      }
      const hf = layernorm(x, this.P.lnfg, this.P.lnfb);
      const logits = addBias(matmul(hf, this.P.Wu), this.P.bu);
      const tape = TAPE; TAPE = prev;
      logits._tape = tape;
      return logits;
    }

    // run backward from a logits tensor whose .grad has been filled
    backward(logits) {
      const tape = logits._tape;
      for (let i = tape.length - 1; i >= 0; i--) tape[i]();
    }
  }

  function ones(n) { const a = new Float64Array(n); a.fill(1); return a; }
  function zeros(n) { return new Float64Array(n); }

  /* ---- helpers on logits ---- */
  function logSoftmaxRow(logits, i, vocab) {
    let mx = -Infinity; for (let j = 0; j < vocab; j++) { const v = logits.data[i * vocab + j]; if (v > mx) mx = v; }
    let sum = 0; for (let j = 0; j < vocab; j++) sum += Math.exp(logits.data[i * vocab + j] - mx);
    const lse = mx + Math.log(sum);
    return function (tok) { return logits.data[i * vocab + tok] - lse; };
  }
  function softmaxRow(logits, i, vocab, out) {
    let mx = -Infinity; for (let j = 0; j < vocab; j++) { const v = logits.data[i * vocab + j]; if (v > mx) mx = v; }
    let sum = 0; for (let j = 0; j < vocab; j++) { const e = Math.exp(logits.data[i * vocab + j] - mx); out[j] = e; sum += e; }
    for (let j = 0; j < vocab; j++) out[j] /= sum;
  }

  /* =========================================================================
     RL objective op. Given a forward pass `logits` for a full sequence,
     and per-position (target, mask, advantage, refLogp), compute the surrogate
     loss and fill logits.grad. Returns diagnostics.
       mode 'pg'  : loss = mean_over_masked( -adv*logp + beta*KL_k3 )   [GRPO/REINFORCE]
       mode 'ppo' : loss = mean( -min(ratio*adv, clip(ratio,1±eps)*adv) + beta*KL )
                     ratio = exp(logp - logpOld)
     ========================================================================= */
  function rlObjective(logits, spec) {
    const vocab = logits.c, Tn = logits.r;
    const { targets, mask, adv, refLogp, oldLogp, beta, eps, mode } = spec;
    logits.ensureGrad(); const g = logits.grad;
    let N = 0; for (let i = 0; i < Tn; i++) if (mask[i]) N++;
    if (N === 0) N = 1;
    let loss = 0, klSum = 0, entSum = 0, lpSum = 0;
    const probs = new Float64Array(vocab);
    for (let i = 0; i < Tn; i++) {
      if (!mask[i]) continue;
      softmaxRow(logits, i, vocab, probs);
      const tgt = targets[i];
      const lp = Math.log(Math.max(probs[tgt], 1e-12));
      lpSum += lp;
      // entropy (diagnostic only)
      let ent = 0; for (let j = 0; j < vocab; j++) { const p = probs[j]; if (p > 1e-12) ent -= p * Math.log(p); }
      entSum += ent;
      // dLoss/dlp
      let dlp;
      if (mode === 'ppo') {
        const ratio = Math.exp(lp - oldLogp[i]);
        const a = adv[i];
        const unclipped = ratio * a;
        const clipped = Math.min(Math.max(ratio, 1 - eps), 1 + eps) * a;
        // surrogate = min(unclipped, clipped); loss += -surrogate
        if (unclipped <= clipped) { loss += -unclipped; dlp = -a * ratio; }
        else { loss += -clipped; dlp = 0; } // clipped branch: no gradient
      } else {
        loss += -adv[i] * lp; dlp = -adv[i];
      }
      // KL to reference (k3 unbiased estimator on the sampled token)
      if (refLogp && beta) {
        const diff = refLogp[i] - lp;            // logref - logp
        const e = Math.exp(diff);
        klSum += (e - diff - 1);
        loss += beta * (e - diff - 1);
        dlp += beta * (1 - e);                    // d/dlp [e^{ref-lp} - (ref-lp) -1] = -e + 1
      }
      // chain dlp/dlogits = onehot(tgt) - softmax
      const scaleN = 1 / N;
      for (let j = 0; j < vocab; j++) {
        const oneHot = (j === tgt) ? 1 : 0;
        g[i * vocab + j] += scaleN * dlp * (oneHot - probs[j]);
      }
    }
    return { loss: loss / N, meanKL: klSum / N, entropy: entSum / N, meanLogp: lpSum / N, nTokens: N };
  }

  /* --------- supervised cross-entropy (used only by gradient-check test) --- */
  function crossEntropy(logits, targets, mask) {
    const vocab = logits.c, Tn = logits.r; logits.ensureGrad(); const g = logits.grad;
    let N = 0; for (let i = 0; i < Tn; i++) if (mask[i]) N++; if (N === 0) N = 1;
    let loss = 0; const probs = new Float64Array(vocab);
    for (let i = 0; i < Tn; i++) {
      if (!mask[i]) continue;
      softmaxRow(logits, i, vocab, probs);
      const tgt = targets[i];
      loss += -Math.log(Math.max(probs[tgt], 1e-12));
      for (let j = 0; j < vocab; j++) g[i * vocab + j] += (probs[j] - (j === tgt ? 1 : 0)) / N;
    }
    return loss / N;
  }

  /* =========================================================================
     Adam optimizer over a param list.
     ========================================================================= */
  class Adam {
    constructor(params, lr, b1, b2, wd) {
      this.params = params; this.lr = lr || 3e-3; this.b1 = b1 || 0.9; this.b2 = b2 || 0.95; this.wd = wd || 0;
      this.m = params.map(p => new Float64Array(p.data.length));
      this.v = params.map(p => new Float64Array(p.data.length));
      this.t = 0;
    }
    step(clip) {
      this.t++;
      const b1 = this.b1, b2 = this.b2, lr = this.lr;
      // global grad-norm clipping
      if (clip) {
        let tot = 0; for (const p of this.params) if (p.grad) for (let i = 0; i < p.grad.length; i++) tot += p.grad[i] * p.grad[i];
        const norm = Math.sqrt(tot);
        if (norm > clip) { const s = clip / (norm + 1e-8); for (const p of this.params) if (p.grad) for (let i = 0; i < p.grad.length; i++) p.grad[i] *= s; }
      }
      const bc1 = 1 - Math.pow(b1, this.t), bc2 = 1 - Math.pow(b2, this.t);
      for (let k = 0; k < this.params.length; k++) {
        const p = this.params[k]; if (!p.grad) continue;
        const m = this.m[k], v = this.v[k];
        for (let i = 0; i < p.data.length; i++) {
          const gi = p.grad[i] + this.wd * p.data[i];
          m[i] = b1 * m[i] + (1 - b1) * gi;
          v[i] = b2 * v[i] + (1 - b2) * gi * gi;
          const mh = m[i] / bc1, vh = v[i] / bc2;
          p.data[i] -= lr * mh / (Math.sqrt(vh) + 1e-8);
        }
      }
    }
  }

  /* =========================================================================
     TASKS — verifiable reward environments.  Each task builds a prompt and a
     verifier.  The policy generates tokens after the prompt; reward is computed
     by the verifier from the generated answer.  This is RLVR: reward comes ONLY
     from a checker, never from labels the model is trained to imitate.
     ========================================================================= */

  // shared symbol table
  const VOCAB_LIST = ['0','1','2','3','4','5','6','7','8','9',' ', ':', '#', '?', '<eos>', '<pad>'];
  const TOK = {}; VOCAB_LIST.forEach((s, i) => TOK[s] = i);
  const EOS = TOK['<eos>'], PAD = TOK['<pad>'], HASH = TOK['#'], SEP = TOK[':'];
  function enc(str) { const out = []; for (const ch of str) out.push(TOK[ch]); return out; }

  // Task: sort 3 digits.  prompt "d d d :" -> answer "sorted# <eos>"
  //   verifier: the tokens between ':' region equal the ascending digits.
  const Tasks = {
    echo: {
      name: 'Echo',
      desc: 'Output the given digit. The easy end of the ladder — proves RL optimizes toward reward with NO labels, only a 0/1 checker.',
      maxNew: 2, answerTokens: 1,
      sample(rng) { const d = rng.int(9) + 1; return { prompt: enc(d + ' :'), meta: { a: d } }; },
      verify(gen, meta) { const t = gen[0]; const c = (t !== undefined && t === meta.a); return { reward: c ? 1 : 0, correct: c, partial: c ? 1 : 0 }; }
    },
    select: {
      name: 'Select',
      desc: 'Output the k-th digit (1-indexed) named after "#". Requires attending to the index — an induction/attention skill that emerges from reward alone.',
      maxNew: 2, answerTokens: 1,
      sample(rng) {
        const n = 3 + rng.int(1), ds = [];
        for (let i = 0; i < n; i++) ds.push(rng.int(9) + 1);
        const k = rng.int(n);
        return { prompt: enc(ds.join(' ') + ' # ' + (k + 1) + ' :'), meta: { a: ds[k] } };
      },
      verify(gen, meta) { const t = gen[0]; const c = (t !== undefined && t < 10 && t === meta.a); return { reward: c ? 1 : 0, correct: c, partial: c ? 1 : 0 }; }
    },
    sort3: {
      name: 'Sort-3',
      desc: 'Given three digits, output them in ascending order. Verifiable: exact sort match.',
      maxNew: 4,
      answerTokens: 3,
      sample(rng) {
        const ds = [rng.int(9) + 1, rng.int(9) + 1, rng.int(9) + 1];
        const prompt = enc(ds.join(' ') + ' :');
        const sorted = ds.slice().sort((a, b) => a - b);
        return { prompt, meta: { sorted } };
      },
      verify(gen, meta) {
        // gen: array of generated token ids (after prompt). expect 3 digit tokens then eos
        const want = meta.sorted;
        let ok = 0;
        for (let i = 0; i < 3; i++) { const t = gen[i]; if (t !== undefined && t < 10 && t === want[i]) ok++; }
        const correct = ok === 3;
        return { reward: correct ? 1 : 0, correct, partial: ok / 3 };
      }
    },
    count: {
      name: 'Count',
      desc: 'Count how many of the target digit appear. Verifiable: exact count.',
      maxNew: 2,
      answerTokens: 1,
      sample(rng) {
        const n = 4 + rng.int(2);
        const tgt = rng.int(4) + 1; // digit to count 1..4
        let c = 0; const seq = [];
        for (let i = 0; i < n; i++) { const d = rng.int(5) + 1; seq.push(d); if (d === tgt) c++; }
        const prompt = enc(seq.join(' ') + ' ? ' + tgt + ' :');
        return { prompt, meta: { count: c } };
      },
      verify(gen, meta) {
        const t = gen[0];
        const correct = (t !== undefined && t < 10 && t === meta.count);
        return { reward: correct ? 1 : 0, correct, partial: correct ? 1 : 0 };
      }
    },
    parity: {
      name: 'Parity',
      desc: 'Output 0 if the sum of digits is even, 1 if odd. Verifiable: exact parity.',
      maxNew: 2,
      answerTokens: 1,
      sample(rng) {
        const n = 3 + rng.int(2); const seq = []; let s = 0;
        for (let i = 0; i < n; i++) { const d = rng.int(9) + 1; seq.push(d); s += d; }
        const prompt = enc(seq.join(' ') + ' :');
        return { prompt, meta: { par: s % 2 } };
      },
      verify(gen, meta) {
        const t = gen[0];
        const correct = (t !== undefined && (t === meta.par));
        return { reward: correct ? 1 : 0, correct, partial: correct ? 1 : 0 };
      }
    }
  };

  /* =========================================================================
     Sampling — autoregressive generation from the policy (no grad).
     Returns the generated tokens, their per-token logprobs under the policy,
     and the full sequence (prompt+gen) for later grad recompute.
     ========================================================================= */
  function generate(model, prompt, maxNew, temp, rng, greedy) {
    const seq = prompt.slice();
    const gen = [], genLogp = [];
    const vocab = model.cfg.vocab;
    for (let step = 0; step < maxNew; step++) {
      const logits = model.forward(seq, false);
      const i = seq.length - 1;
      // sample next token from row i
      const probs = new Float64Array(vocab);
      // temperature
      let mx = -Infinity; for (let j = 0; j < vocab; j++) { const v = logits.data[i * vocab + j] / temp; if (v > mx) mx = v; }
      let sum = 0; for (let j = 0; j < vocab; j++) { const e = Math.exp(logits.data[i * vocab + j] / temp - mx); probs[j] = e; sum += e; }
      for (let j = 0; j < vocab; j++) probs[j] /= sum;
      let tok;
      if (greedy) { let bi = 0, bv = -1; for (let j = 0; j < vocab; j++) if (probs[j] > bv) { bv = probs[j]; bi = j; } tok = bi; }
      else { let rr = rng(), acc = 0; tok = vocab - 1; for (let j = 0; j < vocab; j++) { acc += probs[j]; if (rr <= acc) { tok = j; break; } } }
      // logprob under the *untempered* policy (for RL we use sampling temp's dist)
      genLogp.push(Math.log(Math.max(probs[tok], 1e-12)));
      gen.push(tok); seq.push(tok);
      if (tok === EOS) break;
    }
    return { seq, gen, genLogp };
  }

  /* =========================================================================
     Advantage estimators (methods) for the Algorithm Arena.
     Given a group of rewards (array) return advantages.
     ========================================================================= */
  const Advantage = {
    reinforce(rewards) { return rewards.slice(); }, // raw return, high variance
    reinforce_baseline(rewards, state) {
      const b = state.baseline == null ? mean(rewards) : state.baseline;
      state.baseline = 0.9 * (state.baseline == null ? mean(rewards) : state.baseline) + 0.1 * mean(rewards);
      return rewards.map(r => r - b);
    },
    grpo(rewards) {
      const m = mean(rewards); const s = std(rewards, m);
      return rewards.map(r => (r - m) / (s + 1e-4));
    }
  };
  function mean(a) { let s = 0; for (const x of a) s += x; return s / a.length; }
  function std(a, m) { m = m == null ? mean(a) : m; let s = 0; for (const x of a) s += (x - m) * (x - m); return Math.sqrt(s / a.length); }

  /* =========================================================================
     GRPO / policy-gradient training step over a batch of prompts.
       For each prompt: sample G completions, verify -> rewards,
       compute group advantages, then accumulate policy-gradient over all
       (prompt, completion) sequences and take one optimizer step.
     opts: { task, G, batch, temp, beta, method, refModel, clip }
     ========================================================================= */
  function trainStep(model, opt, rng, opts) {
    const task = opts.task, G = opts.G || 8, B = opts.batch || 4;
    const temp = opts.temp == null ? 1.0 : opts.temp;
    const beta = opts.beta || 0;
    const method = opts.method || 'grpo';
    const maxNew = task.maxNew;
    model.zeroGrad();
    let totReward = 0, totCorrect = 0, nSeq = 0, totLen = 0;
    let lossAcc = 0, klAcc = 0, entAcc = 0;
    const advState = opts.advState || {};

    for (let b = 0; b < B; b++) {
      const s = task.sample(rng);
      const comps = [];
      const rewards = [];
      for (let gci = 0; gci < G; gci++) {
        const roll = generate(model, s.prompt, maxNew, temp, rng, false);
        const v = task.verify(roll.gen, s.meta);
        comps.push(roll); rewards.push(v.reward);
        totReward += v.reward; totCorrect += v.correct ? 1 : 0; nSeq++; totLen += roll.gen.length;
      }
      // advantages
      let adv;
      if (method === 'grpo') adv = Advantage.grpo(rewards);
      else if (method === 'reinforce') adv = Advantage.reinforce(rewards);
      else if (method === 'reinforce_baseline') adv = Advantage.reinforce_baseline(rewards, advState);
      else adv = Advantage.grpo(rewards);

      // accumulate gradient per completion
      for (let gci = 0; gci < G; gci++) {
        const roll = comps[gci];
        const seq = roll.seq, pl = s.prompt.length;
        const logits = model.forward(seq, true);
        // targets/mask/adv arrays over positions 0..T-1 (predict token at pos i+1 from pos i)
        const Tn = seq.length;
        const targets = new Int32Array(Tn), mask = new Float64Array(Tn), advA = new Float64Array(Tn);
        let refLogp = null;
        if (opts.refModel && beta) {
          refLogp = new Float64Array(Tn);
          const rl = opts.refModel.forward(seq, false);
          for (let i = pl - 1; i < Tn - 1; i++) { const f = logSoftmaxRow(rl, i, model.cfg.vocab); refLogp[i] = f(seq[i + 1]); }
        }
        for (let i = pl - 1; i < Tn - 1; i++) { // positions whose *next* token is generated
          targets[i] = seq[i + 1]; mask[i] = 1; advA[i] = adv[gci];
        }
        const diag = rlObjective(logits, { targets, mask, adv: advA, refLogp, beta, mode: 'pg' });
        model.backward(logits);
        lossAcc += diag.loss; klAcc += diag.meanKL; entAcc += diag.entropy;
      }
    }
    // scale grads by 1/(B*G) since we summed
    const denom = B * G;
    for (const p of model.params) if (p.grad) for (let i = 0; i < p.grad.length; i++) p.grad[i] /= denom;
    opt.step(opts.clip || 1.0);
    return {
      reward: totReward / nSeq, accuracy: totCorrect / nSeq, avgLen: totLen / nSeq,
      loss: lossAcc / denom, kl: klAcc / denom, entropy: entAcc / denom, advState
    };
  }

  /* -------- evaluation: greedy pass@1 and pass@k over fresh prompts -------- */
  function evaluate(model, task, rng, n, k, temp) {
    let pass1 = 0, passk = 0;
    for (let i = 0; i < n; i++) {
      const s = task.sample(rng);
      const g1 = generate(model, s.prompt, task.maxNew, 1e-6, rng, true); // greedy
      if (task.verify(g1.gen, s.meta).correct) pass1++;
      let any = false;
      for (let j = 0; j < (k || 1); j++) { const gj = generate(model, s.prompt, task.maxNew, temp || 1.0, rng, false); if (task.verify(gj.gen, s.meta).correct) { any = true; break; } }
      if (any) passk++;
    }
    return { pass1: pass1 / n, passk: passk / n };
  }

  /* ============================== exports ================================= */
  const API = {
    RNG, T, GPT, Adam, matmul, addBias, add, scale, gelu, layernorm, causalAttention,
    rlObjective, crossEntropy, logSoftmaxRow, softmaxRow, generate, trainStep, evaluate,
    Advantage, Tasks, VOCAB_LIST, TOK, EOS, PAD, enc, mean, std,
    _internal: { xavier }
  };
  if (typeof module !== 'undefined' && module.exports) module.exports = API;
  root.GRPOLab = API;
})(typeof window !== 'undefined' ? window : globalThis);
