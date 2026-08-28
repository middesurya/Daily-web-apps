// MoR model built on core.js — tested in Node before inlining.
const C = require('./core.js');
const { T, param, matmul, addBias, add, scaleRows, gelu, layernorm, causalAttention, softmaxRows, crossEntropy, backward, Adam, makeRng } = C;

// Build a transformer block's params (shared or per-layer).
function makeBlock(d, ff, rng) {
  const s1 = 1 / Math.sqrt(d), s2 = 1 / Math.sqrt(ff);
  return {
    ln1g: onesVec(d), ln1b: T.zeros(1, d, true),
    Wq: param(d, d, s1, rng), Wk: param(d, d, s1, rng), Wv: param(d, d, s1, rng),
    Wo: param(d, d, s1, rng), bo: T.zeros(1, d, true),
    ln2g: onesVec(d), ln2b: T.zeros(1, d, true),
    W1: param(d, ff, s1, rng), b1: T.zeros(1, ff, true),
    W2: param(ff, d, s2, rng), b2: T.zeros(1, d, true),
  };
}
function onesVec(d) { const t = T.zeros(1, d, true); t.data.fill(1); return t; }
function blockParams(b) { return [b.ln1g, b.ln1b, b.Wq, b.Wk, b.Wv, b.Wo, b.bo, b.ln2g, b.ln2b, b.W1, b.b1, b.W2, b.b2]; }

function applyBlock(x, b, nHeads) {
  const h = layernorm(x, b.ln1g, b.ln1b);
  const q = matmul(h, b.Wq), k = matmul(h, b.Wk), v = matmul(h, b.Wv);
  const a = causalAttention(q, k, v, nHeads);
  const ao = addBias(matmul(a, b.Wo), b.bo);
  const x1 = add(x, ao);
  const h2 = layernorm(x1, b.ln2g, b.ln2b);
  const f = addBias(matmul(gelu(addBias(matmul(h2, b.W1), b.b1)), b.W2), b.b2);
  return { out: add(x1, f), attn: a._attn };
}

class MoRModel {
  constructor(cfg) {
    const { V, d, ff, R, Tmax, nHeads, mode, seed } = cfg;
    this.cfg = cfg;
    const rng = makeRng(seed || 42);
    this.tok = param(V, d, 0.02, rng);
    this.pos = param(Tmax, d, 0.02, rng);
    this.blocks = [];
    if (mode === 'vanilla') { for (let r = 0; r < R; r++) this.blocks.push(makeBlock(d, ff, rng)); }
    else { this.blocks.push(makeBlock(d, ff, rng)); } // shared for UT & MoR
    this.router = mode === 'mor' ? { Wr: param(d, R, 1 / Math.sqrt(d), rng), br: T.zeros(1, R, true) } : null;
    this.lnfg = onesVec(d); this.lnfb = T.zeros(1, d, true);
    this.unemb = param(d, V, 1 / Math.sqrt(d), rng); this.ub = T.zeros(1, V, true);
  }
  params() {
    let p = [this.tok, this.pos, this.lnfg, this.lnfb, this.unemb, this.ub];
    for (const b of this.blocks) p = p.concat(blockParams(b));
    if (this.router) p = p.concat([this.router.Wr, this.router.br]);
    return p;
  }
  // ids: Int array length n. Returns {logits, depthProbs, expDepth, attn}
  forward(ids) {
    const { d, R, nHeads, mode } = this.cfg;
    const n = ids.length;
    let x = new T(n, d, new Float32Array(n * d), false);
    for (let i = 0; i < n; i++) for (let j = 0; j < d; j++) x.data[i * d + j] = this.tok.data[ids[i] * d + j] + this.pos.data[i * d + j];
    // Make x participate in graph by adding zero param? tok/pos are params; recompute via ops for grad.
    x = embedAdd(this.tok, this.pos, ids, d); // proper autograd embedding
    let depthProbs = null, expDepth = null, attn = null;
    if (mode === 'vanilla') {
      let h = x; for (let r = 0; r < R; r++) { const res = applyBlock(h, this.blocks[r], nHeads); h = res.out; attn = res.attn; }
      x = h;
    } else if (mode === 'ut') {
      let h = x; for (let r = 0; r < R; r++) { const res = applyBlock(h, this.blocks[0], nHeads); h = res.out; attn = res.attn; }
      x = h;
    } else { // mor: soft token-choice over depths {1..R}
      const hs = []; let h = x;
      for (let r = 0; r < R; r++) { const res = applyBlock(h, this.blocks[0], nHeads); h = res.out; hs.push(h); attn = res.attn; }
      const logitsR = addBias(matmul(x, this.router.Wr), this.router.br);
      depthProbs = softmaxRows(logitsR); // [n,R]
      // mixed = sum_r p[:,r] * hs[r]
      let mixed = null;
      for (let r = 0; r < R; r++) {
        const w = colSlice(depthProbs, r); // [n,1]
        const term = scaleRows(hs[r], w);
        mixed = mixed ? add(mixed, term) : term;
      }
      x = mixed;
      // expected depth (for regularizer & viz) — numeric, not needed in graph for loss except via reg
      expDepth = expectedDepth(depthProbs, R);
    }
    const hf = layernorm(x, this.lnfg, this.lnfb);
    const logits = addBias(matmul(hf, this.unemb), this.ub);
    return { logits, depthProbs, expDepth, attn };
  }
}

// autograd embedding: gather rows of tok by ids and add pos rows
function embedAdd(tok, pos, ids, d) {
  const n = ids.length; const out = new T(n, d);
  for (let i = 0; i < n; i++) for (let j = 0; j < d; j++) out.data[i * d + j] = tok.data[ids[i] * d + j] + pos.data[i * d + j];
  return C.getTape() ? regEmbed(out, tok, pos, ids, d) : out;
}
function regEmbed(out, tok, pos, ids, d) {
  const n = ids.length;
  out.requiresGrad = true;
  out._parents = [tok, pos]; out._back = () => {
    const G = out.grad;
    if (tok.requiresGrad) { tok.ensureGrad(); for (let i = 0; i < n; i++) for (let j = 0; j < d; j++) tok.grad[ids[i] * d + j] += G[i * d + j]; }
    if (pos.requiresGrad) { pos.ensureGrad(); for (let i = 0; i < n; i++) for (let j = 0; j < d; j++) pos.grad[i * d + j] += G[i * d + j]; }
  };
  C.getTape().push(out); return out;
}
// slice column r of a:[n,C] -> [n,1] with grad
function colSlice(a, r) {
  const n = a.r, Cn = a.c, out = new T(n, 1);
  for (let i = 0; i < n; i++) out.data[i] = a.data[i * Cn + r];
  out.requiresGrad = a.requiresGrad;
  out._parents = [a]; out._back = () => { a.ensureGrad(); for (let i = 0; i < n; i++) a.grad[i * Cn + r] += out.grad[i]; };
  if (C.getTape()) C.getTape().push(out);
  return out;
}
// expected depth scalar mean = mean_i sum_r p[i,r]*(r+1)
function expectedDepth(p, R) {
  const n = p.r; const out = new T(1, 1);
  let acc = 0; for (let i = 0; i < n; i++) for (let r = 0; r < R; r++) acc += p.data[i * R + r] * (r + 1);
  out.data[0] = acc / n;
  out.requiresGrad = p.requiresGrad;
  out._parents = [p]; out._back = () => { const g = out.grad[0] / n; p.ensureGrad(); for (let i = 0; i < n; i++) for (let r = 0; r < R; r++) p.grad[i * R + r] += g * (r + 1); };
  if (C.getTape()) C.getTape().push(out);
  return out;
}

module.exports = { MoRModel, Adam, crossEntropy, backward, T, colSlice, expectedDepth };

// ---------------- Node self-test ----------------
if (require.main === module) {
  // toy corpus
  const text = "the cat sat on the mat . the dog ran in the fog . a cat and a dog sat . ";
  const chars = Array.from(new Set(text.split(''))).sort();
  const stoi = {}; chars.forEach((c, i) => stoi[c] = i);
  const V = chars.length;
  const data = text.split('').map(c => stoi[c]);
  const Tseq = 16;
  function batch(rng) {
    const i = Math.floor(rng() * (data.length - Tseq - 1));
    const ids = data.slice(i, i + Tseq), tgt = data.slice(i + 1, i + Tseq + 1);
    return { ids, tgt };
  }
  const rng = makeRng(1);
  for (const mode of ['vanilla', 'ut', 'mor']) {
    const m = new MoRModel({ V, d: 32, ff: 64, R: 3, Tmax: 32, nHeads: 2, mode, seed: 7 });
    const opt = new Adam(m.params(), 0.01, 0.9, 0.999, 1e-4);
    let first = 0, last = 0;
    for (let step = 0; step < 250; step++) {
      const tape = []; C.setTape(tape); opt.zero();
      const { ids, tgt } = batch(rng);
      const { logits, expDepth } = m.forward(ids);
      let loss = crossEntropy(logits, tgt);
      if (mode === 'mor' && expDepth) { // add compute regularizer
        const reg = new T(1, 1); reg.data[0] = 0.02 * expDepth.data[0]; reg.requiresGrad = true;
        reg._parents = [expDepth]; reg._back = () => { expDepth.ensureGrad(); expDepth.grad[0] += 0.02 * reg.grad[0]; };
        tape.push(reg);
        const tot = add(loss, reg); loss = tot;
      }
      backward(loss);
      opt.step();
      C.setTape(null);
      if (step === 0) first = loss.data[0];
      if (step === 249) last = loss.data[0];
    }
    console.log(`mode=${mode}  loss ${first.toFixed(3)} -> ${last.toFixed(3)}`);
  }
  console.log("V=", V);
}
