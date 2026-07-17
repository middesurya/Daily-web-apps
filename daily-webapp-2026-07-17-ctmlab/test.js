/* Headless verification for ctm-core.js: gradient checks + real training. */
const L = require('./ctm-core.js');
const I = L._internal;
const { Node, param, backward } = I;

let pass = 0, fail = 0;
function ok(name, cond, extra) { if (cond) { pass++; console.log('  ok  ' + name); } else { fail++; console.log('  FAIL ' + name + (extra ? '  ' + extra : '')); } }

/* generic finite-difference gradient check. `mk` returns the persistent param
   nodes ONCE; `fwd(params)` builds a fresh graph from those SAME nodes on a
   fresh tape and returns a scalar loss node. Perturbing params[i].data then
   re-running fwd correctly changes the loss. */
function gradCheck(name, mk, fwd) {
  const params = mk();
  // analytic grads
  for (const p of params) p.grad.fill(0);
  I.setTape([]);
  const loss = fwd(params);
  loss.grad[0] = 1;
  backward(loss);
  const analytic = params.map(p => Float64Array.from(p.grad));
  // numeric
  const eps = 1e-5;
  let maxRel = 0;
  for (let pi = 0; pi < params.length; pi++) {
    const p = params[pi];
    for (let i = 0; i < p.data.length; i++) {
      const orig = p.data[i];
      p.data[i] = orig + eps; I.setTape([]); const lp = fwd(params).data[0];
      p.data[i] = orig - eps; I.setTape([]); const lm = fwd(params).data[0];
      p.data[i] = orig;
      const num = (lp - lm) / (2 * eps);
      const ana = analytic[pi][i];
      const rel = Math.abs(num - ana) / (Math.max(1, Math.abs(num) + Math.abs(ana)));
      if (rel > maxRel) maxRel = rel;
    }
  }
  ok(name + ' (maxRel=' + maxRel.toExponential(2) + ')', maxRel < 2e-3, 'maxRel too high');
}

const RNG = L.RNG;

// make a raw (untaped) param node so perturbations persist across rebuilds
function raw(r, c, fill) { I.setTape(null); const p = param(r, c, fill); return p; }
function randArr(n, r, s) { return Float64Array.from({ length: n }, () => r.normal() * (s || 1)); }

/* sum-all helper as a taped op */
function sumAll(A) {
  const out = new Node(1, 1);
  for (let i = 0; i < A.data.length; i++) out.data[0] += A.data[i];
  out._back = function () { for (let i = 0; i < A.data.length; i++) A.grad[i] += out.grad[0]; };
  I.getTape().push(out); return out;
}

/* ---- op-level gradient checks -------------------------------------------- */
gradCheck('matmul+addBias+tanh',
  () => { const r = new RNG(1); return [raw(2, 3, randArr(6, r)), raw(3, 2, randArr(6, r)), raw(1, 2, randArr(2, r))]; },
  ([A, W, b]) => sumAll(I.tanh(I.addBias(I.matmul(A, W), b))));

gradCheck('gelu+mul',
  () => { const r = new RNG(2); return [raw(1, 4, randArr(4, r)), raw(1, 4, randArr(4, r))]; },
  ([A, B]) => sumAll(I.mul(I.gelu(A), B)));

gradCheck('attention',
  () => { const r = new RNG(3); return [raw(1, 4, randArr(4, r)), raw(5, 4, randArr(20, r)), raw(5, 3, randArr(15, r))]; },
  ([q, K, V]) => sumAll(I.attention(q, K, V)));

gradCheck('neuronModels',
  () => { const r = new RNG(4); const D = 3, M = 4, Hn = 2; return [raw(D, M, randArr(D * M, r)), raw(D * Hn, M, randArr(D * Hn * M, r, 0.5)), raw(1, D * Hn, randArr(D * Hn, r, 0.1)), raw(D * Hn, 1, randArr(D * Hn, r, 0.5)), raw(1, D, randArr(D, r, 0.1))]; },
  ([hist, W1, b1, w2, b2]) => sumAll(I.neuronModels(hist, { W1, b1, w2, b2 }, 3, 4, 2)));

gradCheck('pairProduct',
  () => { const r = new RNG(5); return [raw(1, 5, randArr(5, r))]; },
  ([z]) => sumAll(I.pairProduct(z, [0, 1, 2, 3], [4, 0, 1, 2])));

gradCheck('softmaxCE',
  () => { const r = new RNG(6); return [raw(1, 4, randArr(4, r))]; },
  ([logits]) => I.softmaxCE(logits, 2));

gradCheck('concat',
  () => { const r = new RNG(7); return [raw(1, 3, randArr(3, r)), raw(1, 2, randArr(2, r))]; },
  ([a, b]) => sumAll(I.concat([a, b])));

/* ---- full-model gradient check (tiny CTM, T=3) --------------------------- */
const _tinyCfg = { D: 4, M: 3, Hn: 2, Hs: 5, dk: 4, din: 3, T: 3, Pout: 4, Pact: 4, nclass: 2, seed: 11 };
let _tinyModel = null, _tinyEx = null;
gradCheck('CTM end-to-end (tiny)',
  () => { I.setTape(null); _tinyModel = new L.CTM(_tinyCfg); _tinyEx = L.parityTask(new RNG(99), 4); return _tinyModel.params; },
  (params) => { const fwd = _tinyModel.forward(_tinyEx.X, false); return I.softmaxCE(fwd.ticks[fwd.ticks.length - 1], _tinyEx.y); });

console.log('\n=== gradient checks: ' + pass + ' passed, ' + fail + ' failed ===\n');

/* ---- training sanity: parity ------------------------------------------- */
function trainRun(label, makeSet, cfg, opts) {
  console.log('--- training: ' + label + ' ---');
  const rng = new RNG(cfg.seed);
  const m = new L.CTM(cfg);
  const train = makeSet(rng, opts.ntrain);
  const test = makeSet(new RNG(cfg.seed + 777), opts.ntest);
  const opt = new L.Adam(m.params, opts.lr);
  const t0 = Date.now();
  let acc0 = m.evaluate(test);
  for (let step = 0; step < opts.steps; step++) {
    if (opts.decayAt && step === opts.decayAt) opt.lr *= 0.3;   // LR decay, as in the app
    const batch = [];
    for (let b = 0; b < opts.bs; b++) batch.push(train[rng.int(train.length)]);
    const r = m.trainBatch(batch, opt, opts.clip);
    if (step % opts.report === 0 || step === opts.steps - 1) {
      const acc = m.evaluate(test);
      console.log('  step ' + String(step).padStart(4) + '  loss ' + r.loss.toFixed(3) + '  trainAcc ' + r.acc.toFixed(2) + '  testAcc ' + acc.toFixed(3));
    }
  }
  const accF = m.evaluate(test);
  const secs = ((Date.now() - t0) / 1000).toFixed(1);
  console.log('  init testAcc ' + acc0.toFixed(3) + ' -> final ' + accF.toFixed(3) + '  (' + secs + 's)');
  ok(label + ' learns (final>' + opts.target + ')', accF >= opts.target, 'got ' + accF.toFixed(3));
  return accF;
}

// Majority of 9 bits (fast, should hit ~100%)
function makeMaj(rng, n, N) {
  var a = [];
  for (var i = 0; i < n; i++) {
    var din = 3, data = new Float64Array(N * din), ones = 0;
    for (var k = 0; k < N; k++) { var b = rng.next() < 0.5 ? 1 : 0; if (b) ones++; var o = k * din; data[o] = b; data[o + 1] = 1 - b; data[o + 2] = k / (N - 1); }
    a.push({ X: { data: data, Nf: N, din: din }, y: ones * 2 > N ? 1 : 0 });
  }
  return a;
}
trainRun('majority-9', (r, n) => makeMaj(r, n, 9),
  { D: 56, M: 12, Hn: 4, Hs: 56, dk: 16, din: 3, T: 16, Pout: 36, Pact: 28, nclass: 2, seed: 5, decay: 1.0 },
  { ntrain: 700, ntest: 250, steps: 120, bs: 24, lr: 0.01, clip: 1.0, report: 40, target: 0.92 });

// Maze reachability 4x4 — a genuinely hard, non-local reasoning task; with LR
// decay it reliably clears ~0.75 in-browser (the app trains it interactively).
trainRun('maze-4x4', (r, n) => L.makeMazeSet(r, n, 4, 0.30),
  { D: 60, M: 12, Hn: 4, Hs: 60, dk: 20, din: 6, T: 18, Pout: 40, Pact: 28, nclass: 2, seed: 41, decay: 1.0 },
  { ntrain: 1000, ntest: 300, steps: 320, bs: 32, lr: 0.01, clip: 1.0, report: 50, decayAt: 200, target: 0.74 });

console.log('\n=== TOTAL: ' + pass + ' passed, ' + fail + ' failed ===');
process.exit(fail > 0 ? 1 : 0);
