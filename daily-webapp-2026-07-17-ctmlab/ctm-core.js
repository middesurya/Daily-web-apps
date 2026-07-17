/* ============================================================================
   CTMLab core — a faithful, dependency-free Continuous Thought Machine.
   Reverse-mode autodiff (tensor tape) + the CTM architecture + tasks.
   Runs identically in Node (tests) and the browser (embedded in index.html).
   ----------------------------------------------------------------------------
   CTM (Darlow et al., Sakana AI, 2025) core ideas reproduced here:
     (1) neuron-level models  — each neuron has PRIVATE weights that map a short
         history (memory length M) of its own pre-activations to a post-activation.
     (2) synchronisation as representation — the model reads out from how pairs of
         neurons co-fire over the internal ticks (a recursive, decayed dot product),
         NOT from instantaneous activations.
     (3) adaptive internal ticks + cross-attention into the input, and a loss that
         aggregates per-tick predictions via a min-loss tick and a max-certainty tick.
   ========================================================================== */
(function (root) {
'use strict';

/* -------------------------------------------------------------------------- */
/* Deterministic RNG (mulberry32) so training is reproducible across runs.     */
/* -------------------------------------------------------------------------- */
function RNG(seed) { this.s = seed >>> 0; }
RNG.prototype.next = function () {
  this.s |= 0; this.s = (this.s + 0x6D2B79F5) | 0;
  var t = Math.imul(this.s ^ (this.s >>> 15), 1 | this.s);
  t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
  return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
};
RNG.prototype.normal = function () {
  var u = 1 - this.next(), v = this.next();
  return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * v);
};
RNG.prototype.int = function (n) { return Math.floor(this.next() * n); };

/* -------------------------------------------------------------------------- */
/* Autodiff engine. A Node holds row-major data + grad. A tape records the      */
/* topological creation order; backward() walks it in reverse.                  */
/* -------------------------------------------------------------------------- */
var TAPE = null;              // active tape (array of nodes) or null (no-grad)
function tapePush(n) { if (TAPE) TAPE.push(n); }

function Node(r, c, data) {
  this.r = r; this.c = c;
  this.data = data || new Float64Array(r * c);
  this.grad = new Float64Array(r * c);
  this._back = null;          // backward closure
}
function node(r, c, data) { return new Node(r, c, data); }

/* leaf/parameter — participates in grad but has no backward of its own */
function param(r, c, data) { var n = new Node(r, c, data); tapePush(n); return n; }

/* ---- ops. each returns a Node and registers a backward on the tape -------- */

function matmul(A, B) {                       // [r,k] x [k,c] -> [r,c]
  var r = A.r, k = A.c, c = B.c;
  var out = new Node(r, c);
  var ad = A.data, bd = B.data, od = out.data;
  for (var i = 0; i < r; i++)
    for (var p = 0; p < k; p++) {
      var a = ad[i * k + p]; if (a === 0) continue;
      var bo = p * c, oo = i * c;
      for (var j = 0; j < c; j++) od[oo + j] += a * bd[bo + j];
    }
  out._back = function () {
    var og = out.grad, ag = A.grad, bg = B.grad;
    for (var i = 0; i < r; i++)
      for (var p = 0; p < k; p++) {
        var s = 0, bo = p * c, oo = i * c;
        for (var j = 0; j < c; j++) s += og[oo + j] * bd[bo + j];
        ag[i * k + p] += s;
      }
    for (var p2 = 0; p2 < k; p2++)
      for (var j2 = 0; j2 < c; j2++) {
        var s2 = 0;
        for (var i2 = 0; i2 < r; i2++) s2 += A.data[i2 * k + p2] * og[i2 * c + j2];
        bg[p2 * c + j2] += s2;
      }
  };
  tapePush(out); return out;
}

function addBias(A, b) {                       // A[r,c] + b[1,c] (broadcast rows)
  var r = A.r, c = A.c, out = new Node(r, c);
  for (var i = 0; i < r; i++) for (var j = 0; j < c; j++) out.data[i * c + j] = A.data[i * c + j] + b.data[j];
  out._back = function () {
    for (var i = 0; i < r; i++) for (var j = 0; j < c; j++) { A.grad[i * c + j] += out.grad[i * c + j]; b.grad[j] += out.grad[i * c + j]; }
  };
  tapePush(out); return out;
}

function add(A, B) {                            // elementwise, same shape
  var n = A.data.length, out = new Node(A.r, A.c);
  for (var i = 0; i < n; i++) out.data[i] = A.data[i] + B.data[i];
  out._back = function () { for (var i = 0; i < n; i++) { A.grad[i] += out.grad[i]; B.grad[i] += out.grad[i]; } };
  tapePush(out); return out;
}

function mul(A, B) {                            // elementwise (Hadamard)
  var n = A.data.length, out = new Node(A.r, A.c);
  for (var i = 0; i < n; i++) out.data[i] = A.data[i] * B.data[i];
  out._back = function () { for (var i = 0; i < n; i++) { A.grad[i] += out.grad[i] * B.data[i]; B.grad[i] += out.grad[i] * A.data[i]; } };
  tapePush(out); return out;
}

function tanh(A) {
  var n = A.data.length, out = new Node(A.r, A.c);
  for (var i = 0; i < n; i++) out.data[i] = Math.tanh(A.data[i]);
  out._back = function () { for (var i = 0; i < n; i++) A.grad[i] += out.grad[i] * (1 - out.data[i] * out.data[i]); };
  tapePush(out); return out;
}

function gelu(A) {                              // smooth activation for the synapse
  var n = A.data.length, out = new Node(A.r, A.c);
  var c = Math.sqrt(2 / Math.PI);
  for (var i = 0; i < n; i++) { var x = A.data[i]; out.data[i] = 0.5 * x * (1 + Math.tanh(c * (x + 0.044715 * x * x * x))); }
  out._back = function () {
    for (var i = 0; i < n; i++) {
      var x = A.data[i];
      var t = Math.tanh(c * (x + 0.044715 * x * x * x));
      var d = 0.5 * (1 + t) + 0.5 * x * (1 - t * t) * c * (1 + 3 * 0.044715 * x * x);
      A.grad[i] += out.grad[i] * d;
    }
  };
  tapePush(out); return out;
}

function concat(list) {                         // concat row-vectors [1,ci] -> [1,sum ci]
  var c = 0, i; for (i = 0; i < list.length; i++) c += list[i].c;
  var out = new Node(1, c), off = 0;
  for (i = 0; i < list.length; i++) { for (var j = 0; j < list[i].c; j++) out.data[off + j] = list[i].data[j]; off += list[i].c; }
  out._back = function () { var o = 0; for (var k = 0; k < list.length; k++) { for (var j = 0; j < list[k].c; j++) list[k].grad[j] += out.grad[o + j]; o += list[k].c; } };
  tapePush(out); return out;
}

/* single-head cross-attention: q[1,dk] attends over K[Nf,dk] / V[Nf,dv].
   returns { o:[1,dv], attn:Float64Array(Nf) } — attn kept for visualisation. */
function attention(q, K, V) {
  var Nf = K.r, dk = K.c, dv = V.c;
  var scores = new Float64Array(Nf), scale = 1 / Math.sqrt(dk), mx = -1e30, i, j;
  for (i = 0; i < Nf; i++) { var s = 0; for (j = 0; j < dk; j++) s += q.data[j] * K.data[i * dk + j]; s *= scale; scores[i] = s; if (s > mx) mx = s; }
  var ex = new Float64Array(Nf), Z = 0;
  for (i = 0; i < Nf; i++) { ex[i] = Math.exp(scores[i] - mx); Z += ex[i]; }
  var attn = new Float64Array(Nf); for (i = 0; i < Nf; i++) attn[i] = ex[i] / Z;
  var out = new Node(1, dv);
  for (i = 0; i < Nf; i++) { var a = attn[i]; for (j = 0; j < dv; j++) out.data[j] += a * V.data[i * dv + j]; }
  out._back = function () {
    // dL/dV
    for (i = 0; i < Nf; i++) { var a = attn[i]; for (j = 0; j < dv; j++) V.grad[i * dv + j] += a * out.grad[j]; }
    // dL/dattn_i = sum_j og_j V_ij ; then softmax jacobian -> dscores
    var dscore = new Float64Array(Nf), dot = 0;
    for (i = 0; i < Nf; i++) { var da = 0; for (j = 0; j < dv; j++) da += out.grad[j] * V.data[i * dv + j]; dscore[i] = da; dot += da * attn[i]; }
    for (i = 0; i < Nf; i++) dscore[i] = attn[i] * (dscore[i] - dot) * scale;   // through softmax + scale
    // dL/dq and dL/dK
    for (i = 0; i < Nf; i++) { var ds = dscore[i]; for (j = 0; j < dk; j++) { q.grad[j] += ds * K.data[i * dk + j]; K.grad[i * dk + j] += ds * q.data[j]; } }
  };
  out.attn = attn; tapePush(out); return out;
}

/* neuron-level models: PRIVATE weights per neuron. hist[D,M] -> z[1,D].
   Each neuron d: z_d = w2_d . gelu( W1_d @ hist_d + b1_d ) + b2_d,  (Hn hidden units)
   packed: W1 [D, Hn, M], b1 [D, Hn], w2 [D, Hn], b2 [D]. */
function neuronModels(hist, P, D, M, Hn) {
  var out = new Node(1, D);
  var pre = new Float64Array(D * Hn), act = new Float64Array(D * Hn);
  var W1 = P.W1.data, b1 = P.b1.data, w2 = P.w2.data, b2 = P.b2.data;
  var cA = Math.sqrt(2 / Math.PI);
  for (var d = 0; d < D; d++) {
    var acc = b2[d];
    for (var h = 0; h < Hn; h++) {
      var s = b1[d * Hn + h], wo = (d * Hn + h) * M, ho = d * M;
      for (var m = 0; m < M; m++) s += W1[wo + m] * hist.data[ho + m];
      pre[d * Hn + h] = s;
      var g = 0.5 * s * (1 + Math.tanh(cA * (s + 0.044715 * s * s * s)));
      act[d * Hn + h] = g;
      acc += w2[d * Hn + h] * g;
    }
    out.data[d] = acc;
  }
  out._back = function () {
    for (var d = 0; d < D; d++) {
      var go = out.grad[d];
      P.b2.grad[d] += go;
      for (var h = 0; h < Hn; h++) {
        var idx = d * Hn + h;
        P.w2.grad[idx] += go * act[idx];
        // gelu'
        var s = pre[idx], t = Math.tanh(cA * (s + 0.044715 * s * s * s));
        var dg = 0.5 * (1 + t) + 0.5 * s * (1 - t * t) * cA * (1 + 3 * 0.044715 * s * s);
        var dpre = go * w2[idx] * dg;
        P.b1.grad[idx] += dpre;
        var wo = idx * M, ho = d * M;
        for (var m = 0; m < M; m++) { P.W1.grad[wo + m] += dpre * hist.data[ho + m]; hist.grad[ho + m] += dpre * W1[wo + m]; }
      }
    }
  };
  tapePush(out); return out;
}

/* pair product for synchronisation: given z[1,D] and index arrays Ai,Bi (len Pn),
   returns [1,Pn] with prod_k = z[Ai_k]*z[Bi_k]. */
function pairProduct(z, Ai, Bi) {
  var Pn = Ai.length, out = new Node(1, Pn);
  for (var k = 0; k < Pn; k++) out.data[k] = z.data[Ai[k]] * z.data[Bi[k]];
  out._back = function () {
    for (var k = 0; k < Pn; k++) { var g = out.grad[k]; z.grad[Ai[k]] += g * z.data[Bi[k]]; z.grad[Bi[k]] += g * z.data[Ai[k]]; }
  };
  tapePush(out); return out;
}

/* softmax + cross-entropy for a single [1,C] logit row. returns {loss, probs}. */
function softmaxCE(logits, target) {
  var C = logits.c, mx = -1e30, i;
  for (i = 0; i < C; i++) if (logits.data[i] > mx) mx = logits.data[i];
  var ex = new Float64Array(C), Z = 0;
  for (i = 0; i < C; i++) { ex[i] = Math.exp(logits.data[i] - mx); Z += ex[i]; }
  var probs = new Float64Array(C); for (i = 0; i < C; i++) probs[i] = ex[i] / Z;
  var loss = new Node(1, 1); loss.data[0] = -Math.log(Math.max(probs[target], 1e-12));
  loss._back = function () { var g = loss.grad[0]; for (var i = 0; i < C; i++) logits.grad[i] += g * (probs[i] - (i === target ? 1 : 0)); };
  loss.probs = probs; tapePush(loss); return loss;
}

function backward(lossNode) {
  lossNode.grad[0] = 1;
  for (var i = TAPE.length - 1; i >= 0; i--) { var n = TAPE[i]; if (n._back) n._back(); }
}

/* -------------------------------------------------------------------------- */
/* Adam optimiser over a flat list of parameter Nodes.                         */
/* -------------------------------------------------------------------------- */
function Adam(params, lr) {
  this.p = params; this.lr = lr || 0.01; this.b1 = 0.9; this.b2 = 0.999; this.eps = 1e-8; this.t = 0;
  this.m = params.map(function (p) { return new Float64Array(p.data.length); });
  this.v = params.map(function (p) { return new Float64Array(p.data.length); });
}
Adam.prototype.zero = function () { for (var i = 0; i < this.p.length; i++) this.p[i].grad.fill(0); };
Adam.prototype.step = function (clip) {
  this.t++; var bc1 = 1 - Math.pow(this.b1, this.t), bc2 = 1 - Math.pow(this.b2, this.t);
  for (var i = 0; i < this.p.length; i++) {
    var g = this.p[i].grad, d = this.p[i].data, m = this.m[i], v = this.v[i];
    for (var j = 0; j < g.length; j++) {
      var gj = g[j];
      if (clip) { if (gj > clip) gj = clip; else if (gj < -clip) gj = -clip; }
      m[j] = this.b1 * m[j] + (1 - this.b1) * gj;
      v[j] = this.b2 * v[j] + (1 - this.b2) * gj * gj;
      d[j] -= this.lr * (m[j] / bc1) / (Math.sqrt(v[j] / bc2) + this.eps);
    }
  }
};

/* ========================================================================== */
/* The Continuous Thought Machine.                                            */
/* ========================================================================== */
function CTM(cfg) {
  this.cfg = cfg;
  var D = cfg.D, M = cfg.M, Hn = cfg.Hn, dk = cfg.dk, din = cfg.din;
  var Pout = cfg.Pout, Pact = cfg.Pact, nclass = cfg.nclass;
  var rng = new RNG(cfg.seed || 1234);
  this.rng = rng;
  function P(r, c, scale) { var a = new Float64Array(r * c); for (var i = 0; i < r * c; i++) a[i] = rng.normal() * scale; return { data: a, grad: new Float64Array(r * c), r: r, c: c }; }
  function Z(r, c) { return { data: new Float64Array(r * c), grad: new Float64Array(r * c), r: r, c: c }; }

  // input backbone: project din-dim cell features -> keys and values (dk)
  this.Wk = P(din, dk, 1 / Math.sqrt(din));
  this.Wv = P(din, dk, 1 / Math.sqrt(din));
  // query projection from action-synchronisation -> dk
  this.Wq = P(Pact, dk, 1 / Math.sqrt(Pact));
  // synapse U: [dk + D] -> Hs -> D  (recurrent pre-activation generator)
  var Hs = cfg.Hs;
  this.U1 = P(dk + D, Hs, 1 / Math.sqrt(dk + D)); this.Ub1 = Z(1, Hs);
  this.U2 = P(Hs, D, 1 / Math.sqrt(Hs)); this.Ub2 = Z(1, D);
  // neuron-level private weights
  this.nW1 = P(D * Hn, M, 1 / Math.sqrt(M)); this.nb1 = Z(1, D * Hn);
  this.nw2 = P(D * Hn, 1, 1 / Math.sqrt(Hn)); this.nb2 = Z(1, D);
  // output readout from output-synchronisation
  this.Wout = P(Pout, nclass, 1 / Math.sqrt(Pout)); this.bout = Z(1, nclass);
  // fixed synchronisation retention (decay) — an architectural constant in (0,1).
  // 1.0 => plain running mean over ticks; <1 => recency-weighted co-firing.
  this.decay = (cfg.decay == null) ? 1.0 : cfg.decay;
  // learnable initial pre-activation trace that seeds the neuron history (start of thought)
  this.a0 = P(1, D, 0.1);

  // fixed random neuron-pair selections (indices into D) for the two sync readouts
  this.outAi = new Int32Array(Pout); this.outBi = new Int32Array(Pout);
  this.actAi = new Int32Array(Pact); this.actBi = new Int32Array(Pact);
  for (var k = 0; k < Pout; k++) { this.outAi[k] = rng.int(D); this.outBi[k] = rng.int(D); }
  for (var k2 = 0; k2 < Pact; k2++) { this.actAi[k2] = rng.int(D); this.actBi[k2] = rng.int(D); }

  this.params = [this.Wk, this.Wv, this.Wq, this.U1, this.Ub1, this.U2, this.Ub2,
    this.nW1, this.nb1, this.nw2, this.nb2, this.Wout, this.bout,
    this.a0];
}

/* neuron model param bundle in the shape neuronModels() expects */
CTM.prototype._nparams = function () {
  var D = this.cfg.D, Hn = this.cfg.Hn;
  return { W1: this.nW1, b1: this.nb1, w2: { data: this.nw2.data, grad: this.nw2.grad }, b2: this.nb2 };
};

/* Forward the full thought over T ticks on one example.
   X: {data:Float64Array(Nf*din), Nf} feature matrix. Returns rich trace. */
CTM.prototype.forward = function (X, record) {
  var cfg = this.cfg, D = cfg.D, M = cfg.M, Hn = cfg.Hn, dk = cfg.dk, T = cfg.T;
  var Pout = cfg.Pout, Pact = cfg.Pact;
  // features node (leaf); keys/values are linear projections of the input cells
  var Xn = param(X.Nf, cfg.din, X.data);
  var K = matmul(Xn, this.Wk), V = matmul(Xn, this.Wv);

  // sync running accumulators (as plain arrays; we rebuild sync nodes each tick
  // from decayed accumulation implemented with engine ops so grads flow).
  var self = this;
  var np = this._nparams();

  // pre-activation history buffer as engine nodes: we keep the last M pre-activations.
  // Represent hist as a [D,M] node rebuilt each tick from a rolling list of a-vectors.
  var aHist = [];            // list of [1,D] pre-activation nodes, newest last
  // seed history with a0 repeated
  for (var s = 0; s < M; s++) aHist.push(this.a0);
  // (neuron history is seeded by a0 above)

  // synchronisation accumulators as nodes (start at 0). We keep acc & cnt for each readout.
  var accOut = param(1, Pout, null), cntOut = new Float64Array(Pout);
  var accAct = param(1, Pact, null), cntAct = new Float64Array(Pact);
  // fixed decay in (0,1] applied to every pair
  var decOutV = new Float64Array(Pout), decActV = new Float64Array(Pact);
  decOutV.fill(this.decay); decActV.fill(this.decay);

  var trace = record ? { z: [], attn: [], probs: [], syncOut: [], certainty: [] } : null;
  var ticks = [];            // per-tick output logits (nodes) for the loss

  for (var t = 0; t < T; t++) {
    // 1. build hist [D,M] node from last M pre-activation vectors
    var hist = buildHist(aHist, D, M);
    // 2. neuron-level models -> post-activations z [1,D]
    var z = neuronModels(hist, np, D, M, Hn);
    z = tanh(z);
    // 3. synchronisation update (recursive, decayed): acc = dec*acc + z_i*z_j ; cnt = dec*cnt + 1
    var prodOut = pairProduct(z, this.outAi, this.outBi);
    var prodAct = pairProduct(z, this.actAi, this.actBi);
    accOut = decayAdd(accOut, decOutV, prodOut);
    accAct = decayAdd(accAct, decActV, prodAct);
    for (var q = 0; q < Pout; q++) cntOut[q] = decOutV[q] * cntOut[q] + 1;
    for (var q2 = 0; q2 < Pact; q2++) cntAct[q2] = decActV[q2] * cntAct[q2] + 1;
    var syncOut = normSync(accOut, cntOut);      // [1,Pout]
    var syncAct = normSync(accAct, cntAct);      // [1,Pact]
    // 4. output logits from output-sync
    var logits = addBias(matmul(syncOut, this.Wout), this.bout);
    ticks.push(logits);
    // 5. cross-attention using action-sync as query, then synapse -> next pre-activation
    var qy = matmul(syncAct, this.Wq);           // [1,dk]
    var att = attention(qy, K, V);               // [1,dk]
    var u = concat([att, z]);                    // [1, dk+D]
    var h = gelu(addBias(matmul(u, this.U1), this.Ub1));
    var aNext = addBias(matmul(h, this.U2), this.Ub2);   // [1,D] new pre-activation
    // roll history
    aHist.push(aNext); if (aHist.length > M) aHist.shift();

    if (record) {
      trace.z.push(Float64Array.from(z.data));
      trace.attn.push(Float64Array.from(att.attn));
      var pr = softmaxRow(logits.data);
      trace.probs.push(pr);
      trace.syncOut.push(Float64Array.from(syncOut.data));
      trace.certainty.push(certaintyOf(pr));
    }
  }
  return { ticks: ticks, trace: trace, K: K, V: V };
};

/* helpers used by forward that also register grads -------------------------- */
function buildHist(list, D, M) {                 // list newest-last, len>=M -> [D,M]
  var out = new Node(D, M);
  var base = list.length - M;
  var refs = new Array(M);                        // snapshot node refs NOW; `list` is mutated later
  for (var m = 0; m < M; m++) { var v = list[base + m]; refs[m] = v; for (var d = 0; d < D; d++) out.data[d * M + m] = v.data[d]; }
  out._back = function () {
    for (var m = 0; m < M; m++) { var v = refs[m]; for (var d = 0; d < D; d++) v.grad[d] += out.grad[d * M + m]; }
  };
  tapePush(out); return out;
}
function decayAdd(acc, dec, prod) {              // out = dec*acc + prod (elementwise)
  var P = acc.c, out = new Node(1, P);
  for (var i = 0; i < P; i++) out.data[i] = dec[i] * acc.data[i] + prod.data[i];
  out._back = function () { for (var i = 0; i < P; i++) { acc.grad[i] += out.grad[i] * dec[i]; prod.grad[i] += out.grad[i]; } };
  tapePush(out); return out;
}
function normSync(acc, cnt) {                    // out = acc / sqrt(cnt)
  var P = acc.c, out = new Node(1, P), inv = new Float64Array(P);
  for (var i = 0; i < P; i++) { inv[i] = 1 / Math.sqrt(cnt[i] + 1e-6); out.data[i] = acc.data[i] * inv[i]; }
  out._back = function () { for (var i = 0; i < P; i++) acc.grad[i] += out.grad[i] * inv[i]; };
  tapePush(out); return out;
}
function softmaxRow(d) { var C = d.length, mx = -1e30, i; for (i = 0; i < C; i++) if (d[i] > mx) mx = d[i]; var ex = new Float64Array(C), Z = 0; for (i = 0; i < C; i++) { ex[i] = Math.exp(d[i] - mx); Z += ex[i]; } for (i = 0; i < C; i++) ex[i] /= Z; return ex; }
function certaintyOf(p) { var C = p.length, H = 0; for (var i = 0; i < C; i++) if (p[i] > 1e-12) H -= p[i] * Math.log(p[i]); return 1 - H / Math.log(C); }

/* Loss over ticks: CE at every tick; pick min-loss tick & max-certainty tick.  */
CTM.prototype.lossFromTicks = function (ticks, target) {
  var T = ticks.length, losses = [], probs = [], cert = [];
  for (var t = 0; t < T; t++) {
    var l = softmaxCE(ticks[t], target);         // registers backward on tape
    losses.push(l); probs.push(l.probs); cert.push(certaintyOf(l.probs));
  }
  // choose ticks by DETACHED values (indices only) — standard CTM aggregation
  var tMin = 0, tCert = 0;
  for (var i = 1; i < T; i++) { if (losses[i].data[0] < losses[tMin].data[0]) tMin = i; if (cert[i] > cert[tCert]) tCert = i; }
  // final scalar loss = 0.5*(L[tMin] + L[tCert]); seed grads on those two nodes
  var val = 0.5 * (losses[tMin].data[0] + losses[tCert].data[0]);
  return { value: val, losses: losses, tMin: tMin, tCert: tCert, probs: probs, certainty: cert };
};

/* one training step over a minibatch. returns {loss, acc}. */
CTM.prototype.trainBatch = function (batch, opt, clip) {
  opt.zero();
  var totLoss = 0, correct = 0;
  for (var b = 0; b < batch.length; b++) {
    TAPE = [];
    var ex = batch[b];
    var fwd = this.forward(ex.X, false);
    var L = this.lossFromTicks(fwd.ticks, ex.y);
    // seed grads: backprop only through the two selected ticks' losses
    for (var i = 0; i < TAPE.length; i++) { /* grads zeroed by construction (fresh nodes) */ }
    L.losses[L.tMin].grad[0] += 0.5;
    L.losses[L.tCert].grad[0] += 0.5;
    // walk tape backward (grad already seeded on the two loss nodes)
    for (var k = TAPE.length - 1; k >= 0; k--) { var n = TAPE[k]; if (n._back) n._back(); }
    totLoss += L.value;
    // prediction = argmax of the max-certainty tick
    var p = L.probs[L.tCert], pred = 0; for (var c = 1; c < p.length; c++) if (p[c] > p[pred]) pred = c;
    if (pred === ex.y) correct++;
    TAPE = null;
  }
  // average grads over batch
  var inv = 1 / batch.length;
  for (var pi = 0; pi < this.params.length; pi++) { var g = this.params[pi].grad; for (var j = 0; j < g.length; j++) g[j] *= inv; }
  opt.step(clip || 0);
  return { loss: totLoss * inv, acc: correct * inv };
};

/* inference with full trace for visualisation (no grad). */
CTM.prototype.infer = function (X) {
  TAPE = null;
  var fwd = this.forward(X, true);
  // decide predicted class = argmax of max-certainty tick
  var tr = fwd.trace, T = tr.probs.length, tCert = 0;
  for (var i = 1; i < T; i++) if (tr.certainty[i] > tr.certainty[tCert]) tCert = i;
  var p = tr.probs[tCert], pred = 0; for (var c = 1; c < p.length; c++) if (p[c] > p[pred]) pred = c;
  tr.predTick = tCert; tr.pred = pred;
  return tr;
};

/* ========================================================================== */
/* Tasks.                                                                      */
/* ========================================================================== */

/* --- Maze reachability: is (goal) reachable from (start) through open cells? */
function mazeTask(rng, G, wallP) {
  // grid G x G. start = top-left, goal = bottom-right, both forced open.
  var N = G * G, grid = new Int8Array(N);        // 1 = wall, 0 = open
  for (var i = 0; i < N; i++) grid[i] = rng.next() < wallP ? 1 : 0;
  grid[0] = 0; grid[N - 1] = 0;
  // BFS reachability
  var seen = new Uint8Array(N), stack = [0]; seen[0] = 1;
  while (stack.length) {
    var cur = stack.pop(), r = (cur / G) | 0, c = cur % G;
    var nb = [[r - 1, c], [r + 1, c], [r, c - 1], [r, c + 1]];
    for (var k = 0; k < 4; k++) {
      var nr = nb[k][0], nc = nb[k][1];
      if (nr < 0 || nc < 0 || nr >= G || nc >= G) continue;
      var idx = nr * G + nc; if (grid[idx] === 0 && !seen[idx]) { seen[idx] = 1; stack.push(idx); }
    }
  }
  var y = seen[N - 1] ? 1 : 0;
  // features per cell: [isWall, isOpen, isStart, isGoal, rowPos, colPos]
  var din = 6, data = new Float64Array(N * din);
  for (var idx2 = 0; idx2 < N; idx2++) {
    var rr = (idx2 / G) | 0, cc = idx2 % G, w = grid[idx2];
    var o = idx2 * din;
    data[o] = w; data[o + 1] = 1 - w;
    data[o + 2] = idx2 === 0 ? 1 : 0; data[o + 3] = idx2 === N - 1 ? 1 : 0;
    data[o + 4] = rr / (G - 1); data[o + 5] = cc / (G - 1);
  }
  return { X: { data: data, Nf: N, din: din }, y: y, grid: grid, seen: seen, G: G };
}

/* balanced maze dataset (≈50/50 reachable/unreachable). */
function makeMazeSet(rng, n, G, wallP) {
  var pos = [], neg = [], half = n >> 1, guard = 0;
  while ((pos.length < half || neg.length < half) && guard < n * 200) {
    guard++;
    var m = mazeTask(rng, G, wallP);
    if (m.y === 1 && pos.length < half) pos.push(m);
    else if (m.y === 0 && neg.length < half) neg.push(m);
  }
  var all = pos.concat(neg);
  // shuffle
  for (var i = all.length - 1; i > 0; i--) { var j = rng.int(i + 1); var t = all[i]; all[i] = all[j]; all[j] = t; }
  return all;
}

/* --- Parity: XOR of N bits. classic CTM "think step by step" benchmark. ---- */
function parityTask(rng, N) {
  var bits = new Int8Array(N), par = 0, din = 3, data = new Float64Array(N * din);
  for (var i = 0; i < N; i++) { var b = rng.next() < 0.5 ? 1 : 0; bits[i] = b; par ^= b; var o = i * din; data[o] = b; data[o + 1] = 1 - b; data[o + 2] = i / (N - 1); }
  return { X: { data: data, Nf: N, din: din }, y: par, bits: bits, N: N };
}
function makeParitySet(rng, n, N) { var a = []; for (var i = 0; i < n; i++) a.push(parityTask(rng, N)); return a; }

/* --- Majority (counting): are there more 1s than 0s among N bits? ---------- */
function majorityTask(rng, N) {
  var bits = new Int8Array(N), ones = 0, din = 3, data = new Float64Array(N * din);
  for (var i = 0; i < N; i++) { var b = rng.next() < 0.5 ? 1 : 0; bits[i] = b; if (b) ones++; var o = i * din; data[o] = b; data[o + 1] = 1 - b; data[o + 2] = i / (N - 1); }
  return { X: { data: data, Nf: N, din: din }, y: ones * 2 > N ? 1 : 0, bits: bits, ones: ones, N: N };
}
function makeMajoritySet(rng, n, N) { var a = []; for (var i = 0; i < n; i++) a.push(majorityTask(rng, N)); return a; }

/* evaluate accuracy over a set (no grad). */
CTM.prototype.evaluate = function (set) {
  var correct = 0;
  for (var i = 0; i < set.length; i++) { var tr = this.infer(set[i].X); if (tr.pred === set[i].y) correct++; }
  return correct / set.length;
};

/* -------------------------------------------------------------------------- */
var API = {
  RNG: RNG, CTM: CTM, Adam: Adam,
  mazeTask: mazeTask, makeMazeSet: makeMazeSet,
  parityTask: parityTask, makeParitySet: makeParitySet,
  majorityTask: majorityTask, makeMajoritySet: makeMajoritySet,
  // exposed for gradient tests
  _internal: { Node: Node, param: param, matmul: matmul, addBias: addBias, add: add, mul: mul, tanh: tanh, gelu: gelu, concat: concat, attention: attention, neuronModels: neuronModels, pairProduct: pairProduct, softmaxCE: softmaxCE, backward: backward, setTape: function (t) { TAPE = t; }, getTape: function () { return TAPE; } }
};
if (typeof module !== 'undefined' && module.exports) module.exports = API;
root.CTMLab = API;
})(typeof window !== 'undefined' ? window : globalThis);
