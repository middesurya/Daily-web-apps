"use strict";
/* ============================================================================
 * DiffuLangLab engine — Float64 reverse-mode autodiff + a real bidirectional
 * masked-diffusion language model (LLaDA / MDLM style).
 *
 * Everything here is genuine computation. No frameworks. This file is
 * gradient-checked and convergence-verified in Node, then inlined into
 * index.html verbatim.
 * ==========================================================================*/

/* ---- deterministic RNG (mulberry32) so results are reproducible ---------- */
function makeRNG(seed){
  let s = seed >>> 0;
  return function(){
    s |= 0; s = (s + 0x6D2B79F5) | 0;
    let t = Math.imul(s ^ (s >>> 15), 1 | s);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}
function randn(rng){
  // Box-Muller
  let u = 0, v = 0;
  while (u === 0) u = rng();
  while (v === 0) v = rng();
  return Math.sqrt(-2.0 * Math.log(u)) * Math.cos(2.0 * Math.PI * v);
}

/* ======================= Tensor (2-D) + autodiff tape ===================== */
class T {
  constructor(rows, cols, data){
    this.rows = rows; this.cols = cols;
    this.data = data || new Float64Array(rows * cols);
    this.grad = new Float64Array(rows * cols);
    this._backward = null;
    this._prev = [];
  }
  static from(rows, cols, arr){ return new T(rows, cols, Float64Array.from(arr)); }
  static randn(rows, cols, scale, rng){
    const t = new T(rows, cols);
    for (let i = 0; i < rows * cols; i++) t.data[i] = randn(rng) * scale;
    return t;
  }
  static zeros(rows, cols){ return new T(rows, cols); }
  at(r, c){ return this.data[r * this.cols + c]; }
}

/* A tape records nodes in creation order; backward walks it in reverse. */
class Tape {
  constructor(){ this.nodes = []; }
  push(node){ this.nodes.push(node); return node; }
  zeroGrad(){ for (const n of this.nodes){ n.grad.fill(0); } }
  backward(loss){
    // loss is a 1x1 T. Seed and walk in reverse creation order.
    loss.grad[0] = 1;
    for (let i = this.nodes.length - 1; i >= 0; i--){
      const n = this.nodes[i];
      if (n._backward) n._backward();
    }
  }
}

/* ---- ops. Each returns a new T whose _backward pushes grads to parents. --- */
function mk(tape, rows, cols, prev, bwd){
  const o = new T(rows, cols);
  o._prev = prev; o._backward = bwd;
  tape.push(o);
  return o;
}

function matmul(tape, A, B){
  const m = A.rows, k = A.cols, n = B.cols;
  const o = mk(tape, m, n, [A, B], null);
  const ad = A.data, bd = B.data, od = o.data;
  for (let i = 0; i < m; i++){
    for (let p = 0; p < k; p++){
      const a = ad[i * k + p];
      if (a === 0) continue;
      const bo = p * n, oo = i * n;
      for (let j = 0; j < n; j++) od[oo + j] += a * bd[bo + j];
    }
  }
  o._backward = function(){
    const og = o.grad, ag = A.grad, bg = B.grad;
    for (let i = 0; i < m; i++){
      for (let p = 0; p < k; p++){
        let s = 0; const bo = p * n, oo = i * n;
        for (let j = 0; j < n; j++) s += og[oo + j] * bd[bo + j];
        ag[i * k + p] += s;
      }
    }
    for (let p = 0; p < k; p++){
      for (let j = 0; j < n; j++){
        let s = 0;
        for (let i = 0; i < m; i++) s += A.data[i * k + p] * og[i * n + j];
        bg[p * n + j] += s;
      }
    }
  };
  return o;
}

// add row-bias b:[1,cols] broadcast across all rows of A:[m,cols]
function addBias(tape, A, b){
  const m = A.rows, n = A.cols;
  const o = mk(tape, m, n, [A, b], null);
  for (let i = 0; i < m; i++) for (let j = 0; j < n; j++) o.data[i*n+j] = A.data[i*n+j] + b.data[j];
  o._backward = function(){
    for (let i = 0; i < m; i++) for (let j = 0; j < n; j++){
      A.grad[i*n+j] += o.grad[i*n+j];
      b.grad[j] += o.grad[i*n+j];
    }
  };
  return o;
}

function add(tape, A, B){ // elementwise, same shape
  const m = A.rows, n = A.cols;
  const o = mk(tape, m, n, [A, B], null);
  for (let i = 0; i < m*n; i++) o.data[i] = A.data[i] + B.data[i];
  o._backward = function(){
    for (let i = 0; i < m*n; i++){ A.grad[i] += o.grad[i]; B.grad[i] += o.grad[i]; }
  };
  return o;
}

function scale(tape, A, s){
  const m = A.rows, n = A.cols;
  const o = mk(tape, m, n, [A], null);
  for (let i = 0; i < m*n; i++) o.data[i] = A.data[i] * s;
  o._backward = function(){ for (let i = 0; i < m*n; i++) A.grad[i] += o.grad[i] * s; };
  return o;
}

function relu(tape, A){
  const m = A.rows, n = A.cols;
  const o = mk(tape, m, n, [A], null);
  for (let i = 0; i < m*n; i++) o.data[i] = A.data[i] > 0 ? A.data[i] : 0;
  o._backward = function(){ for (let i = 0; i < m*n; i++) if (A.data[i] > 0) A.grad[i] += o.grad[i]; };
  return o;
}

function transpose(tape, A){
  const m = A.rows, n = A.cols;
  const o = mk(tape, n, m, [A], null);
  for (let i = 0; i < m; i++) for (let j = 0; j < n; j++) o.data[j*m+i] = A.data[i*n+j];
  o._backward = function(){ for (let i = 0; i < m; i++) for (let j = 0; j < n; j++) A.grad[i*n+j] += o.grad[j*m+i]; };
  return o;
}

// row-wise softmax
function softmaxRows(tape, A){
  const m = A.rows, n = A.cols;
  const o = mk(tape, m, n, [A], null);
  for (let i = 0; i < m; i++){
    let mx = -Infinity; for (let j = 0; j < n; j++) mx = Math.max(mx, A.data[i*n+j]);
    let s = 0; for (let j = 0; j < n; j++){ const e = Math.exp(A.data[i*n+j]-mx); o.data[i*n+j]=e; s+=e; }
    for (let j = 0; j < n; j++) o.data[i*n+j] /= s;
  }
  o._backward = function(){
    for (let i = 0; i < m; i++){
      let dot = 0; for (let j = 0; j < n; j++) dot += o.grad[i*n+j]*o.data[i*n+j];
      for (let j = 0; j < n; j++) A.grad[i*n+j] += o.data[i*n+j]*(o.grad[i*n+j]-dot);
    }
  };
  return o;
}

// per-row layernorm with learned gamma/beta (row vectors [1,n])
function layernorm(tape, A, gamma, beta, eps){
  eps = eps || 1e-5;
  const m = A.rows, n = A.cols;
  const o = mk(tape, m, n, [A, gamma, beta], null);
  const mean = new Float64Array(m), inv = new Float64Array(m), xhat = new Float64Array(m*n);
  for (let i = 0; i < m; i++){
    let mu = 0; for (let j = 0; j < n; j++) mu += A.data[i*n+j]; mu /= n;
    let v = 0; for (let j = 0; j < n; j++){ const d = A.data[i*n+j]-mu; v += d*d; } v /= n;
    const iv = 1/Math.sqrt(v+eps); mean[i]=mu; inv[i]=iv;
    for (let j = 0; j < n; j++){ const xh=(A.data[i*n+j]-mu)*iv; xhat[i*n+j]=xh; o.data[i*n+j]=xh*gamma.data[j]+beta.data[j]; }
  }
  o._backward = function(){
    for (let i = 0; i < m; i++){
      const iv = inv[i];
      // grads wrt gamma/beta
      let dxhat = new Float64Array(n);
      for (let j = 0; j < n; j++){
        gamma.grad[j] += o.grad[i*n+j]*xhat[i*n+j];
        beta.grad[j]  += o.grad[i*n+j];
        dxhat[j] = o.grad[i*n+j]*gamma.data[j];
      }
      let sum1 = 0, sum2 = 0;
      for (let j = 0; j < n; j++){ sum1 += dxhat[j]; sum2 += dxhat[j]*xhat[i*n+j]; }
      for (let j = 0; j < n; j++){
        A.grad[i*n+j] += (iv/n)*(n*dxhat[j] - sum1 - xhat[i*n+j]*sum2);
      }
    }
  };
  return o;
}

// embedding lookup: table E:[V+1, d], ids:int[L] -> [L, d]
function embed(tape, E, ids){
  const L = ids.length, d = E.cols;
  const o = mk(tape, L, d, [E], null);
  for (let i = 0; i < L; i++){ const r = ids[i]; for (let j = 0; j < d; j++) o.data[i*d+j] = E.data[r*d+j]; }
  o._backward = function(){ for (let i = 0; i < L; i++){ const r = ids[i]; for (let j = 0; j < d; j++) E.grad[r*d+j] += o.grad[i*d+j]; } };
  return o;
}

/* Fused masked cross-entropy over a logits matrix [L, V].
 * For each position i with maskWeights[i] > 0, adds
 *   maskWeights[i] * (-log softmax(logits_i)[target_i])
 * Returns scalar (1x1). Also stashes per-position probs for inspection. */
function maskedCE(tape, logits, targets, maskWeights){
  const L = logits.rows, V = logits.cols;
  const o = mk(tape, 1, 1, [logits], null);
  const probs = new Float64Array(L*V);
  let loss = 0;
  for (let i = 0; i < L; i++){
    let mx = -Infinity; for (let j = 0; j < V; j++) mx = Math.max(mx, logits.data[i*V+j]);
    let s = 0; for (let j = 0; j < V; j++){ const e = Math.exp(logits.data[i*V+j]-mx); probs[i*V+j]=e; s+=e; }
    for (let j = 0; j < V; j++) probs[i*V+j] /= s;
    const w = maskWeights[i];
    if (w > 0){ loss += w * (-Math.log(probs[i*V+targets[i]] + 1e-12)); }
  }
  o.data[0] = loss;
  o._backward = function(){
    const g = o.grad[0];
    for (let i = 0; i < L; i++){
      const w = maskWeights[i];
      if (w <= 0) continue;
      for (let j = 0; j < V; j++){
        const ind = (j === targets[i]) ? 1 : 0;
        logits.grad[i*V+j] += g * w * (probs[i*V+j] - ind);
      }
    }
  };
  o._probs = probs;
  return o;
}

// additive causal mask: scores[i][j] += -1e30 for j>i (identity grad to scores)
function addCausalMask(tape, scores){
  const L = scores.rows, n = scores.cols;
  const o = mk(tape, L, n, [scores], null);
  for (let i = 0; i < L; i++) for (let j = 0; j < n; j++) o.data[i*n+j] = scores.data[i*n+j] + (j > i ? -1e30 : 0);
  o._backward = function(){ for (let i = 0; i < L*n; i++) scores.grad[i] += o.grad[i]; };
  return o;
}

/* ============================ the MDLM model ============================== */
/* Bidirectional (non-causal) transformer. Vocab has V real tokens; MASK id=V.
 * Embedding table is size (V+1) x d. Output head predicts over V real tokens. */
class MDLM {
  constructor(cfg, rng){
    this.cfg = cfg;
    const {V, d, L, dff, nLayer} = cfg;
    const sc = 1/Math.sqrt(d);
    this.params = [];
    const P = (t, name)=>{ t.name = name; this.params.push(t); return t; };
    this.E   = P(T.randn(V+1, d, 0.2, rng), "E");        // token embeddings (incl MASK row)
    this.Pos = P(T.randn(L, d, 0.02, rng), "Pos");       // learned positional
    this.layers = [];
    for (let l = 0; l < nLayer; l++){
      this.layers.push({
        ln1g: P(ones(1,d),"ln1g"), ln1b: P(T.zeros(1,d),"ln1b"),
        Wq: P(T.randn(d,d,sc,rng),"Wq"), Wk: P(T.randn(d,d,sc,rng),"Wk"),
        Wv: P(T.randn(d,d,sc,rng),"Wv"), Wo: P(T.randn(d,d,sc,rng),"Wo"),
        ln2g: P(ones(1,d),"ln2g"), ln2b: P(T.zeros(1,d),"ln2b"),
        W1: P(T.randn(d,dff,sc,rng),"W1"), b1: P(T.zeros(1,dff),"b1"),
        W2: P(T.randn(dff,d,1/Math.sqrt(dff),rng),"W2"), b2: P(T.zeros(1,d),"b2"),
      });
    }
    this.lnfg = P(ones(1,d),"lnfg"); this.lnfb = P(T.zeros(1,d),"lnfb");
    this.Wout = P(T.randn(d,V,sc,rng),"Wout"); this.bout = P(T.zeros(1,V),"bout");
    // Adam state
    this.mt = this.params.map(p=>new Float64Array(p.data.length));
    this.vt = this.params.map(p=>new Float64Array(p.data.length));
    this.tstep = 0;
  }
  // forward one sequence of ids -> logits T [L,V] on given tape.
  // causal=true masks future positions (autoregressive baseline).
  forward(tape, ids, causal){
    const {d} = this.cfg;
    let h = add(tape, embed(tape, this.E, ids), this.Pos);
    for (const ly of this.layers){
      const hn = layernorm(tape, h, ly.ln1g, ly.ln1b);
      const Q = matmul(tape, hn, ly.Wq), K = matmul(tape, hn, ly.Wk), Vv = matmul(tape, hn, ly.Wv);
      let sc = matmul(tape, Q, transpose(tape, K));
      sc = scale(tape, sc, 1/Math.sqrt(d));
      if (causal) sc = addCausalMask(tape, sc);
      const A = softmaxRows(tape, sc);
      const ctx = matmul(tape, A, Vv);
      const attn = matmul(tape, ctx, ly.Wo);
      h = add(tape, h, attn);
      const hn2 = layernorm(tape, h, ly.ln2g, ly.ln2b);
      const m1 = relu(tape, addBias(tape, matmul(tape, hn2, ly.W1), ly.b1));
      const m2 = addBias(tape, matmul(tape, m1, ly.W2), ly.b2);
      h = add(tape, h, m2);
    }
    const hf = layernorm(tape, h, this.lnfg, this.lnfb);
    const logits = addBias(tape, matmul(tape, hf, this.Wout), this.bout);
    return logits;
  }
  adamStep(lr, beta1, beta2, eps, wd){
    beta1 = beta1||0.9; beta2 = beta2||0.999; eps = eps||1e-8; wd = wd||0;
    this.tstep++;
    const t = this.tstep;
    const bc1 = 1-Math.pow(beta1,t), bc2 = 1-Math.pow(beta2,t);
    for (let pi = 0; pi < this.params.length; pi++){
      const p = this.params[pi], m = this.mt[pi], v = this.vt[pi];
      for (let i = 0; i < p.data.length; i++){
        let g = p.grad[i];
        if (wd) g += wd * p.data[i];
        m[i] = beta1*m[i] + (1-beta1)*g;
        v[i] = beta2*v[i] + (1-beta2)*g*g;
        const mh = m[i]/bc1, vh = v[i]/bc2;
        p.data[i] -= lr * mh/(Math.sqrt(vh)+eps);
      }
    }
  }
}
function ones(r,c){ const t = new T(r,c); t.data.fill(1); return t; }

/* ============================ noise schedules ============================= */
// mask probability at continuous time t in [0,1]; returns prob a token is masked.
const SCHEDULES = {
  linear: t => t,
  cosine: t => 1 - Math.cos(Math.PI * t / 2), // slow start
  geometric: t => Math.pow(t, 1.5),
};
// alpha_t = 1 - maskProb (survival prob). LLaDA linear: alpha=1-t.

/* forward corruption: given clean ids and mask prob p, return noised ids + mask flags */
function corrupt(ids, p, MASK, rng){
  const L = ids.length, out = ids.slice(), mask = new Array(L).fill(0);
  for (let i = 0; i < L; i++){ if (rng() < p){ out[i] = MASK; mask[i] = 1; } }
  return {out, mask};
}

/* ============================ Markov grammar ============================== */
/* Ground-truth data generator: a ring Markov chain over K symbols. Symbol i
 * strongly transitions to (i+1)%K, with some noise. Sequences drift around a
 * cycle — structure a bidirectional model can exploit for infilling. */
function makeGrammar(K, stay, fwd){
  // transition matrix Tr[a][b]
  const Tr = [];
  for (let a = 0; a < K; a++){
    const row = new Array(K).fill(0);
    const rest = 1 - stay - fwd;
    for (let b = 0; b < K; b++) row[b] = rest/(K); // small uniform floor
    row[a] += stay;
    row[(a+1)%K] += fwd;
    // renormalize
    let s = row.reduce((x,y)=>x+y,0);
    for (let b = 0; b < K; b++) row[b] /= s;
    Tr.push(row);
  }
  return Tr;
}
function sampleSeq(Tr, L, rng){
  const K = Tr.length; const seq = new Array(L);
  seq[0] = Math.floor(rng()*K);
  for (let i = 1; i < L; i++){
    const row = Tr[seq[i-1]]; let r = rng(), acc = 0, b = 0;
    for (; b < K; b++){ acc += row[b]; if (r <= acc) break; }
    seq[i] = Math.min(b, K-1);
  }
  return seq;
}

/* =============================== sampling ================================= */
/* Reverse diffusion generation with confidence-based remasking (LLaDA-style).
 * Start all-MASK (or with fixed clamp), run `steps` denoising rounds; each round
 * predict x0 for masked positions, keep the most-confident (schedule of how many
 * to reveal), remask the rest. `clamp` fixes given positions (infilling). */
function generate(model, cfg, opts){
  const {L, V} = cfg; const MASK = V;
  const steps = opts.steps || 8;
  const rng = opts.rng;
  const strategy = opts.strategy || "confidence"; // "confidence" | "random"
  const clamp = opts.clamp || {}; // {pos:tokenId}
  let ids = new Array(L).fill(MASK);
  const fixed = new Array(L).fill(false);
  for (const k in clamp){ ids[+k] = clamp[k]; fixed[+k] = true; }
  const history = [];
  const isMasked = () => ids.map((v,i)=> v===MASK ? 1:0);
  // number of maskable (non-fixed) positions
  const total = ids.filter((v,i)=>!fixed[i]).length;
  for (let s = 0; s < steps; s++){
    const tape = new Tape();
    const logits = model.forward(tape, ids);
    // probs per position
    const probs = new Float64Array(L*V);
    const argmax = new Array(L), conf = new Array(L);
    for (let i = 0; i < L; i++){
      let mx=-Infinity; for (let j=0;j<V;j++) mx=Math.max(mx,logits.data[i*V+j]);
      let sm=0; for (let j=0;j<V;j++){ const e=Math.exp(logits.data[i*V+j]-mx); probs[i*V+j]=e; sm+=e; }
      let best=0,bp=-1; for (let j=0;j<V;j++){ probs[i*V+j]/=sm; if(probs[i*V+j]>bp){bp=probs[i*V+j];best=j;} }
      argmax[i]=best; conf[i]=bp;
    }
    // how many should be unmasked after this step (linear reveal)
    const keepMasked = Math.max(0, Math.round(total * (1 - (s+1)/steps)));
    // candidate masked positions
    const cand = [];
    for (let i = 0; i < L; i++) if (!fixed[i] && ids[i]===MASK) cand.push(i);
    // sample a token for each masked candidate (argmax for determinism-ish; could sample)
    const newTok = {};
    for (const i of cand){
      if (opts.sample){
        // categorical sample with temperature
        const tmp = opts.temperature || 1.0; let sm=0; const pr=new Float64Array(V);
        for (let j=0;j<V;j++){ pr[j]=Math.pow(probs[i*V+j],1/tmp); sm+=pr[j]; }
        let r=rng()*sm, acc=0, pick=0; for (let j=0;j<V;j++){ acc+=pr[j]; if(r<=acc){pick=j;break;} }
        newTok[i]=pick;
      } else newTok[i]=argmax[i];
    }
    // decide which candidates to reveal this step
    let reveal;
    if (strategy === "confidence"){
      reveal = cand.slice().sort((a,b)=>conf[b]-conf[a]);
    } else {
      reveal = cand.slice(); for (let i=reveal.length-1;i>0;i--){ const j=Math.floor(rng()*(i+1)); [reveal[i],reveal[j]]=[reveal[j],reveal[i]]; }
    }
    const nReveal = cand.length - keepMasked;
    for (let k = 0; k < reveal.length; k++){
      if (k < nReveal){ ids[reveal[k]] = newTok[reveal[k]]; }
    }
    history.push({ids: ids.slice(), conf: conf.slice(), argmax: argmax.slice(), masked: isMasked()});
  }
  // final: fill any leftover masks with argmax
  {
    const tape = new Tape();
    const logits = model.forward(tape, ids);
    for (let i = 0; i < L; i++) if (ids[i]===MASK && !fixed[i]){
      let mx=-Infinity,best=0; for (let j=0;j<V;j++) if(logits.data[i*V+j]>mx){mx=logits.data[i*V+j];best=j;}
      ids[i]=best;
    }
  }
  return {ids, history};
}

/* =============================== training ================================= */
function trainStep(model, cfg, batch, tsampler, wtMode){
  const {L, V} = cfg; const MASK = V;
  const tape = new Tape();
  const losses = [];
  const parts = [];
  for (const seq of batch){
    const t = tsampler();
    const p = t; // linear schedule mask prob = t
    const noised = seq.slice(); const w = new Float64Array(L); let nMask = 0;
    for (let i = 0; i < L; i++){
      if (model._rng() < p){ noised[i] = MASK; nMask++; }
    }
    // weight per masked position: LLaDA uses 1/t; normalize by L
    let wt;
    if (wtMode === "uniform") wt = 1;
    else wt = 1 / Math.max(t, 1e-3); // clamp for stability
    for (let i = 0; i < L; i++) w[i] = (noised[i]===MASK) ? wt / L : 0;
    if (nMask === 0){ continue; }
    const logits = model.forward(tape, noised);
    const l = maskedCE(tape, logits, seq, w);
    parts.push(l);
  }
  if (parts.length === 0) return 0;
  // sum losses
  let total = parts[0];
  for (let i = 1; i < parts.length; i++) total = add(tape, total, parts[i]);
  total = scale(tape, total, 1/parts.length);
  // IMPORTANT: params are leaves not on this tape, so zero their grads explicitly.
  for (const p of model.params) p.grad.fill(0);
  tape.zeroGrad();
  tape.backward(total);
  // global grad-norm clip for stability (the 1/t weighting is high-variance)
  const clip = 5.0;
  let gn = 0; for (const p of model.params){ const g=p.grad; for (let i=0;i<g.length;i++) gn += g[i]*g[i]; }
  gn = Math.sqrt(gn);
  if (gn > clip){ const s = clip/gn; for (const p of model.params){ const g=p.grad; for (let i=0;i<g.length;i++) g[i]*=s; } }
  return total.data[0];
}

/* ---- autoregressive (causal) baseline: same transformer, causal mask ----- */
function trainStepAR(model, cfg, batch){
  const {L, V} = cfg;
  const tape = new Tape();
  const parts = [];
  for (const seq of batch){
    // predict token i+1 from prefix; use position i's logits, target seq[i+1]
    const inp = seq.slice();
    const targ = new Array(L); const w = new Float64Array(L);
    for (let i = 0; i < L-1; i++){ targ[i] = seq[i+1]; w[i] = 1/(L-1); }
    targ[L-1] = 0; w[L-1] = 0; // last position has no target
    const logits = model.forward(tape, inp, true);
    parts.push(maskedCE(tape, logits, targ, w));
  }
  let total = parts[0];
  for (let i = 1; i < parts.length; i++) total = add(tape, total, parts[i]);
  total = scale(tape, total, 1/parts.length);
  for (const p of model.params) p.grad.fill(0);
  tape.zeroGrad();
  tape.backward(total);
  const clip = 5.0;
  let gn = 0; for (const p of model.params){ const g=p.grad; for (let i=0;i<g.length;i++) gn += g[i]*g[i]; }
  gn = Math.sqrt(gn);
  if (gn > clip){ const s = clip/gn; for (const p of model.params){ const g=p.grad; for (let i=0;i<g.length;i++) g[i]*=s; } }
  return total.data[0];
}
// AR generation left-to-right. Returns {ids, nfe}. nfe = forward passes used.
function generateAR(model, cfg, opts){
  const {L, V} = cfg; const rng = opts.rng;
  const ids = new Array(L).fill(0);
  const clamp = opts.clamp || {};
  let nfe = 0;
  for (let pos = 0; pos < L; pos++){
    if (clamp[pos] !== undefined){ ids[pos] = clamp[pos]; continue; }
    if (pos === 0 && opts.p0){
      // AR needs a start distribution; sample position-0 from the data marginal.
      let r = rng(), acc = 0, pick = 0;
      for (let j = 0; j < V; j++){ acc += opts.p0[j]; if (r <= acc){ pick = j; break; } }
      ids[0] = pick; continue;
    }
    const tape = new Tape(); nfe++;
    const logits = model.forward(tape, ids, true);
    const src = pos === 0 ? 0 : pos - 1; // token at position pos predicted from logits at pos-1
    // logits row (pos-1) gives distribution over token at pos; for pos 0 use its own row 0 prior
    const row = pos === 0 ? 0 : pos - 1;
    const pr = new Float64Array(V); let mx=-Infinity;
    for (let j=0;j<V;j++) mx=Math.max(mx,logits.data[row*V+j]);
    let sm=0; for (let j=0;j<V;j++){ pr[j]=Math.exp(logits.data[row*V+j]-mx); sm+=pr[j]; }
    for (let j=0;j<V;j++) pr[j]/=sm;
    let pick;
    if (opts.sample){ const tmp=opts.temperature||1; let s2=0; const q=new Float64Array(V);
      for (let j=0;j<V;j++){ q[j]=Math.pow(pr[j],1/tmp); s2+=q[j]; }
      let r=rng()*s2, acc=0; pick=0; for (let j=0;j<V;j++){ acc+=q[j]; if(r<=acc){pick=j;break;} }
    } else { let bp=-1; pick=0; for (let j=0;j<V;j++) if(pr[j]>bp){bp=pr[j];pick=j;} }
    ids[pos]=pick;
  }
  return {ids, nfe};
}

/* evaluate masked-token reconstruction accuracy at a fixed mask prob */
function evalAcc(model, cfg, seqs, p, rng){
  const {L, V} = cfg; const MASK = V;
  let correct = 0, tot = 0;
  for (const seq of seqs){
    const noised = seq.slice(); const mpos = [];
    for (let i = 0; i < L; i++){ if (rng() < p){ noised[i]=MASK; mpos.push(i); } }
    if (mpos.length===0) continue;
    const tape = new Tape();
    const logits = model.forward(tape, noised);
    for (const i of mpos){
      let mx=-Infinity,best=0; for (let j=0;j<V;j++) if(logits.data[i*V+j]>mx){mx=logits.data[i*V+j];best=j;}
      if (best===seq[i]) correct++; tot++;
    }
  }
  return tot? correct/tot : 0;
}

module.exports = { T, Tape, matmul, addBias, add, scale, relu, transpose, softmaxRows,
  layernorm, embed, maskedCE, addCausalMask, MDLM, ones, SCHEDULES, corrupt, makeGrammar,
  sampleSeq, generate, generateAR, trainStep, trainStepAR, evalAcc, makeRNG, randn };
