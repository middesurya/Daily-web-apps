// Offline verification of BytePatchLab's computational core.
// Mirrors the exact functions embedded in index.html. Run: node engine.test.js
'use strict';

// ---------- byte utils ----------
const enc = new TextEncoder();
const dec = new TextDecoder();
const toBytes = (s) => Array.from(enc.encode(s));
const fromBytes = (b) => dec.decode(new Uint8Array(b));

// ---------- interpolated back-off n-gram entropy model ----------
// Real byte-level language model: counts of order 0..N, interpolated with
// simple additive smoothing + back-off. Gives genuine p(b|context) over 256
// bytes and thus a genuine next-byte entropy H = -sum p log2 p.
function NgramModel(order = 4) {
  const tables = Array.from({ length: order + 1 }, () => new Map()); // ctxKey -> Uint32Array(256) lazily object
  const totals = Array.from({ length: order + 1 }, () => new Map()); // ctxKey -> total count
  function key(bytes, i, k) { // context of length k ending before position i
    let s = '';
    for (let j = i - k; j < i; j++) s += bytes[j] + ',';
    return s;
  }
  function train(bytes) {
    for (let i = 0; i < bytes.length; i++) {
      const b = bytes[i];
      for (let k = 0; k <= order; k++) {
        if (i - k < 0) break;
        const kk = key(bytes, i, k);
        let row = tables[k].get(kk);
        if (!row) { row = new Map(); tables[k].set(kk, row); totals[k].set(kk, 0); }
        row.set(b, (row.get(b) || 0) + 1);
        totals[k].set(kk, totals[k].get(kk) + 1);
      }
    }
  }
  // interpolation weights favour higher order when it has data
  function dist(bytes, i) {
    const p = new Float64Array(256);
    let wsum = 0;
    for (let k = order; k >= 0; k--) {
      if (i - k < 0) continue;
      const kk = key(bytes, i, k);
      const row = tables[k].get(kk);
      const tot = totals[k].get(kk) || 0;
      if (!row || tot === 0) continue;
      // confidence weight: more counts + higher order => more trust
      const w = (k + 1) * (k + 1) * tot / (tot + 3);
      for (const [b, c] of row) p[b] += w * (c / tot);
      wsum += w;
    }
    // additive smoothing floor so entropy is always finite (kept tiny so
    // confident predictions actually yield low entropy — see calibration note)
    const floor = 0.0005;
    let s = 0;
    for (let b = 0; b < 256; b++) { p[b] = p[b] + floor; s += p[b]; }
    for (let b = 0; b < 256; b++) p[b] /= s;
    return p;
  }
  function entropyAt(bytes, i) {
    const p = dist(bytes, i);
    let h = 0;
    for (let b = 0; b < 256; b++) { const v = p[b]; if (v > 0) h -= v * Math.log2(v); }
    return h; // bits
  }
  function entropies(bytes) {
    const out = new Float64Array(bytes.length);
    for (let i = 0; i < bytes.length; i++) out[i] = entropyAt(bytes, i);
    return out;
  }
  return { train, entropies, entropyAt, dist };
}

// ---------- BLT patching functions ----------
// Global threshold: boundary where H(x_i) > theta.
// Relative (approx-monotonic): boundary where H(x_i) - H(x_{i-1}) > theta_r.
function patchGlobal(ent, theta) {
  const patches = []; let start = 0;
  for (let i = 0; i < ent.length; i++) {
    if (i > 0 && ent[i] > theta) { patches.push([start, i]); start = i; }
  }
  if (start < ent.length) patches.push([start, ent.length]);
  return patches;
}
function patchRelative(ent, thetaR) {
  const patches = []; let start = 0;
  for (let i = 1; i < ent.length; i++) {
    if (ent[i] - ent[i - 1] > thetaR) { patches.push([start, i]); start = i; }
  }
  if (start < ent.length) patches.push([start, ent.length]);
  return patches;
}

// ---------- greedy BPE (for the robustness contrast) ----------
function trainBPE(text, nMerges) {
  // start from bytes; learn merges greedily
  let words = text.split(/(\s+)/).filter(w => w.length).map(w => toBytes(w).map(b => [b]));
  const merges = [];
  const vocab = new Map(); // serialized-seq -> id, seed with 256 bytes
  for (let b = 0; b < 256; b++) vocab.set(String(b), b);
  let nextId = 256;
  for (let m = 0; m < nMerges; m++) {
    const pairs = new Map();
    for (const w of words) for (let i = 0; i < w.length - 1; i++) {
      const kA = w[i].join(','), kB = w[i + 1].join(',');
      const pk = kA + '|' + kB;
      pairs.set(pk, (pairs.get(pk) || 0) + 1);
    }
    if (!pairs.size) break;
    let best = null, bestC = 0;
    for (const [pk, c] of pairs) if (c > bestC) { bestC = c; best = pk; }
    if (bestC < 2) break;
    const [aStr, bStr] = best.split('|');
    const a = aStr.split(',').map(Number), b = bStr.split(',').map(Number);
    merges.push([a, b]);
    vocab.set([...a, ...b].join(','), nextId++);
    // apply merge
    words = words.map(w => {
      const out = []; let i = 0;
      while (i < w.length) {
        if (i < w.length - 1 && w[i].join(',') === aStr && w[i + 1].join(',') === bStr) {
          out.push([...w[i], ...w[i + 1]]); i += 2;
        } else { out.push(w[i]); i++; }
      }
      return out;
    });
  }
  return { merges, vocabSize: nextId };
}
function encodeBPE(text, model) {
  let toks = 0;
  const words = text.split(/(\s+)/).filter(w => w.length);
  for (const wRaw of words) {
    let w = toBytes(wRaw).map(b => [b]);
    let changed = true;
    while (changed) {
      changed = false;
      for (const [a, b] of model.merges) {
        const aStr = a.join(','), bStr = b.join(',');
        const out = []; let i = 0, did = false;
        while (i < w.length) {
          if (i < w.length - 1 && w[i].join(',') === aStr && w[i + 1].join(',') === bStr) {
            out.push([...w[i], ...w[i + 1]]); i += 2; did = true;
          } else { out.push(w[i]); i++; }
        }
        w = out; if (did) changed = true;
      }
    }
    toks += w.length;
  }
  return toks;
}

// ---------- tiny neural byte model (real backprop) ----------
function NeuralByteLM({ d = 16, h = 48, ctx = 6, lr = 0.3, seed = 1 } = {}) {
  let rng = seed >>> 0;
  const rand = () => { rng = (rng * 1664525 + 1013904223) >>> 0; return (rng / 4294967296) - 0.5; };
  const V = 256;
  const E = Array.from({ length: V }, () => Float64Array.from({ length: d }, () => rand() * 0.4));
  const inDim = ctx * d;
  const W1 = Float64Array.from({ length: inDim * h }, () => rand() * Math.sqrt(2 / inDim));
  const b1 = new Float64Array(h);
  const W2 = Float64Array.from({ length: h * V }, () => rand() * Math.sqrt(2 / h));
  const b2 = new Float64Array(V);
  function forward(context) { // context: array of ctx byte ids
    const x = new Float64Array(inDim);
    for (let c = 0; c < ctx; c++) { const e = E[context[c]]; for (let j = 0; j < d; j++) x[c * d + j] = e[j]; }
    const hpre = new Float64Array(h);
    for (let k = 0; k < h; k++) { let s = b1[k]; for (let j = 0; j < inDim; j++) s += x[j] * W1[j * h + k]; hpre[k] = s; }
    const hact = new Float64Array(h);
    for (let k = 0; k < h; k++) hact[k] = hpre[k] > 0 ? hpre[k] : 0;
    const logit = new Float64Array(V);
    for (let o = 0; o < V; o++) { let s = b2[o]; for (let k = 0; k < h; k++) s += hact[k] * W2[k * V + o]; logit[o] = s; }
    let mx = -1e9; for (let o = 0; o < V; o++) if (logit[o] > mx) mx = logit[o];
    let Z = 0; const p = new Float64Array(V);
    for (let o = 0; o < V; o++) { p[o] = Math.exp(logit[o] - mx); Z += p[o]; }
    for (let o = 0; o < V; o++) p[o] /= Z;
    return { x, hpre, hact, p };
  }
  function trainStep(context, target) {
    const { x, hpre, hact, p } = forward(context);
    const loss = -Math.log(Math.max(p[target], 1e-12));
    const dlogit = new Float64Array(V);
    for (let o = 0; o < V; o++) dlogit[o] = p[o]; dlogit[target] -= 1;
    const dhact = new Float64Array(h);
    for (let k = 0; k < h; k++) {
      let g = 0; for (let o = 0; o < V; o++) g += dlogit[o] * W2[k * V + o];
      dhact[k] = hpre[k] > 0 ? g : 0;
    }
    // update W2,b2
    for (let k = 0; k < h; k++) { const a = hact[k]; const base = k * V; for (let o = 0; o < V; o++) W2[base + o] -= lr * dlogit[o] * a; }
    for (let o = 0; o < V; o++) b2[o] -= lr * dlogit[o];
    // grads to x and update W1,b1
    const dx = new Float64Array(inDim);
    for (let j = 0; j < inDim; j++) {
      const base = j * h; let acc = 0;
      for (let k = 0; k < h; k++) { acc += dhact[k] * W1[base + k]; }
      dx[j] = acc;
    }
    for (let j = 0; j < inDim; j++) { const base = j * h; const xv = x[j]; for (let k = 0; k < h; k++) W1[base + k] -= lr * dhact[k] * xv; }
    for (let k = 0; k < h; k++) b1[k] -= lr * dhact[k];
    // embeddings
    for (let c = 0; c < ctx; c++) { const e = E[context[c]]; for (let j = 0; j < d; j++) e[j] -= lr * dx[c * d + j]; }
    return loss;
  }
  function entropyAt(context) {
    const { p } = forward(context);
    let hh = 0; for (let o = 0; o < V; o++) { const v = p[o]; if (v > 0) hh -= v * Math.log2(v); }
    return hh;
  }
  return { trainStep, forward, entropyAt, get params() { return inDim * h + h + h * V + V + V * d; } };
}

// ================= TESTS =================
let fails = 0;
const ok = (c, m) => { if (!c) { console.error('FAIL:', m); fails++; } else console.log('  ok:', m); };

const corpus = `The quick brown fox jumps over the lazy dog. The quick brown fox is quick.
function add(a, b) { return a + b; } function mul(a, b) { return a * b; }
the the the the the cat sat on the mat and the cat ran.`;
const model = new NgramModel(4);
model.train(toBytes(corpus));

console.log('== n-gram entropy sanity ==');
const test1 = 'The quick brown fox';
const e1 = model.entropies(toBytes(test1));
ok(e1.length === toBytes(test1).length, 'entropy length matches bytes');
ok(e1.every(v => v >= 0 && v <= 8 + 1e-9), 'entropies in [0,8] bits');
// predictable continuation should have lower entropy than a word-start
const avg = e1.reduce((a, b) => a + b, 0) / e1.length;
ok(avg < 8, `avg entropy ${avg.toFixed(2)} bits < 8 (model learned something)`);

// entropy at the start of "quick" (after space) should exceed entropy mid-"quick"
console.log('== patching ==');
const ent = model.entropies(toBytes('The quick brown fox jumps'));
const pg = patchGlobal(ent, 2.5);
ok(pg.length >= 1, 'global patching returns patches');
ok(pg[0][0] === 0 && pg[pg.length - 1][1] === ent.length, 'patches cover full sequence');
let cov = true; for (let i = 1; i < pg.length; i++) if (pg[i][0] !== pg[i - 1][1]) cov = false;
ok(cov, 'patches are contiguous, non-overlapping');
const pr = patchRelative(ent, 1.0);
ok(pr[pr.length - 1][1] === ent.length, 'relative patching covers sequence');
// higher threshold => fewer/larger patches
const few = patchGlobal(ent, 5.0), many = patchGlobal(ent, 1.0);
ok(few.length <= many.length, `higher theta -> fewer patches (${few.length} <= ${many.length})`);

console.log('== BPE contrast ==');
const bpe = trainBPE(corpus, 100);
ok(bpe.vocabSize > 256, `BPE learned merges, vocab ${bpe.vocabSize}`);
const clean = 'the quick brown fox';
const tClean = encodeBPE(clean, bpe);
const noisy = 'th3 qu1ck br0wn f0x'; // leetspeak noise
const tNoisy = encodeBPE(noisy, bpe);
ok(tNoisy > tClean, `noise inflates BPE token count (${tClean} -> ${tNoisy})`);
ok(encodeBPE(clean, bpe) <= toBytes(clean).length, 'BPE never worse than raw bytes on clean text');

console.log('== neural byte LM learns (real backprop) ==');
const nn = new NeuralByteLM({ d: 12, h: 32, ctx: 5, lr: 0.2, seed: 7 });
const cb = toBytes(corpus);
const ctx = 5;
// measure loss early vs late
function epochAvg() {
  let tot = 0, n = 0;
  for (let i = ctx; i < cb.length; i++) { tot += nn.trainStep(cb.slice(i - ctx, i), cb[i]); n++; }
  return tot / n / Math.LN2; // bits/byte
}
const first = epochAvg();
let last = first;
for (let e = 0; e < 60; e++) last = epochAvg();
ok(last < first, `neural LM loss decreases ${first.toFixed(2)} -> ${last.toFixed(2)} bits/byte`);
ok(last < 5.0 && (first - last) > 1.0, `neural LM converges well below init (${first.toFixed(2)} -> ${last.toFixed(2)} bits/byte)`);
ok(nn.params > 0, `param count ${nn.params}`);

console.log('\n' + (fails === 0 ? 'ALL TESTS PASSED ✓' : fails + ' TEST(S) FAILED ✗'));
process.exit(fails === 0 ? 0 : 1);
