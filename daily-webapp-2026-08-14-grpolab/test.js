/* Node tests: (1) finite-difference gradient check of the whole transformer,
   (2) rlObjective gradient check, (3) end-to-end learning sanity for GRPO. */
const L = require('./engine.js');

let failures = 0;
function ok(name, cond, extra) { console.log((cond ? 'PASS ' : 'FAIL ') + name + (extra ? '  ' + extra : '')); if (!cond) failures++; }

/* ---------- 1. gradient check: cross-entropy through the full model -------- */
(function gradCheck() {
  const rng = L.RNG(7);
  const cfg = { vocab: L.VOCAB_LIST.length, d: 8, dff: 16, maxT: 12, layers: 1 };
  const m = new L.GPT(cfg, rng);
  const seq = L.enc('3 1 2 :'); // arbitrary
  const targets = new Int32Array(seq.length), mask = new Float64Array(seq.length);
  for (let i = 0; i < seq.length - 1; i++) { targets[i] = seq[i + 1]; mask[i] = 1; }

  function lossOf() {
    const logits = m.forward(seq, true);
    const loss = L.crossEntropy(logits, targets, mask);
    m.backward(logits);
    return loss;
  }
  m.zeroGrad();
  lossOf();

  function plainLoss() { const logits = m.forward(seq, false); return L.crossEntropy(logits, targets, mask); }

  // pick a few params across different tensors and finite-difference them
  const targetsToCheck = [m.P.Wte, m.P.blocks[0].Wq, m.P.blocks[0].W1, m.P.blocks[0].ln1g, m.P.Wu, m.P.blocks[0].Wo, m.P.blocks[0].Wv];
  const eps = 1e-5;
  let maxRel = 0;
  for (const P of targetsToCheck) {
    for (let trial = 0; trial < 4; trial++) {
      const idx = Math.floor(rng() * P.data.length);
      const ana = P.grad[idx];
      const orig = P.data[idx];
      P.data[idx] = orig + eps; const lp = plainLoss();
      P.data[idx] = orig - eps; const lm = plainLoss();
      P.data[idx] = orig;
      const num = (lp - lm) / (2 * eps);
      const rel = Math.abs(ana - num) / (Math.abs(ana) + Math.abs(num) + 1e-9);
      if (rel > maxRel) maxRel = rel;
    }
  }

  ok('transformer gradient check (max rel err < 1e-4)', maxRel < 1e-4, 'maxRel=' + maxRel.toExponential(2));
})();

/* ---------- 2. gradient check: rlObjective (policy grad + KL) -------------- */
(function rlGradCheck() {
  const rng = L.RNG(3);
  const cfg = { vocab: L.VOCAB_LIST.length, d: 6, dff: 12, maxT: 12, layers: 1 };
  const m = new L.GPT(cfg, rng);
  const ref = new L.GPT(cfg, L.RNG(99));
  const seq = L.enc('5 2 :');
  const pl = 3;
  const Tn = seq.length;
  const targets = new Int32Array(Tn), mask = new Float64Array(Tn), adv = new Float64Array(Tn);
  for (let i = pl - 1; i < Tn - 1; i++) { targets[i] = seq[i + 1]; mask[i] = 1; adv[i] = 0.7; }
  const beta = 0.2;

  function refLogpArr() {
    const rl = ref.forward(seq, false); const arr = new Float64Array(Tn);
    for (let i = pl - 1; i < Tn - 1; i++) { const f = L.logSoftmaxRow(rl, i, cfg.vocab); arr[i] = f(seq[i + 1]); }
    return arr;
  }
  const refLogp = refLogpArr();

  function fullLossGrad() {
    const logits = m.forward(seq, true);
    const d = L.rlObjective(logits, { targets, mask, adv, refLogp, beta, mode: 'pg' });
    m.backward(logits);
    return d.loss;
  }
  function plainLoss() {
    const logits = m.forward(seq, false);
    logits.grad = new Float64Array(logits.r * logits.c);
    const d = L.rlObjective(logits, { targets, mask, adv, refLogp, beta, mode: 'pg' });
    return d.loss;
  }
  m.zeroGrad(); fullLossGrad();
  const eps = 1e-5; let maxRel = 0;
  const Ps = [m.P.Wte, m.P.blocks[0].Wq, m.P.blocks[0].W1, m.P.Wu, m.P.blocks[0].Wv];
  for (const P of Ps) {
    for (let trial = 0; trial < 4; trial++) {
      const idx = Math.floor(rng() * P.data.length);
      const ana = P.grad[idx], orig = P.data[idx];
      P.data[idx] = orig + eps; const lp = plainLoss();
      P.data[idx] = orig - eps; const lm = plainLoss();
      P.data[idx] = orig;
      const num = (lp - lm) / (2 * eps);
      const rel = Math.abs(ana - num) / (Math.abs(ana) + Math.abs(num) + 1e-9);
      if (rel > maxRel) maxRel = rel;
    }
  }
  ok('rlObjective (pg+KL) gradient check (max rel err < 1e-4)', maxRel < 1e-4, 'maxRel=' + maxRel.toExponential(2));
})();

/* ---------- 3. end-to-end: GRPO raises pass@1 with only 0/1 reward -------- */
(function learn() {
  const rng = L.RNG(42);
  const cfg = { vocab: L.VOCAB_LIST.length, d: 24, dff: 48, maxT: 20, layers: 1 };
  const m = new L.GPT(cfg, rng);
  const ref = new L.GPT(cfg, L.RNG(42)); // snapshot copy for KL
  copyParams(m, ref);
  const opt = new L.Adam(m.params, 4e-3, 0.9, 0.95, 0);
  const task = L.Tasks.count;

  const evalRng = L.RNG(1234);
  const before = L.evaluate(m, task, evalRng, 60, 4, 1.0);
  let last = before;
  const advState = {};
  for (let it = 0; it < 60; it++) {
    L.trainStep(m, opt, rng, { task, G: 8, batch: 6, temp: 1.0, beta: 0.02, method: 'grpo', refModel: ref, clip: 1.0, advState });
  }
  const after = L.evaluate(m, task, L.RNG(1234), 60, 4, 1.0);
  console.log('  count pass@1: ' + before.pass1.toFixed(3) + ' -> ' + after.pass1.toFixed(3));
  ok('GRPO improves pass@1 on Count (RLVR, 0/1 reward only)', after.pass1 > before.pass1 + 0.15, 'before=' + before.pass1.toFixed(2) + ' after=' + after.pass1.toFixed(2));
})();

/* ---------- 4. GRPO advantage has zero mean per group --------------------- */
(function advCheck() {
  const r = [1, 0, 0, 1, 0, 1];
  const a = L.Advantage.grpo(r);
  const m = L.mean(a);
  ok('GRPO group advantages ~ zero mean', Math.abs(m) < 1e-6, 'mean=' + m.toExponential(2));
})();

function copyParams(src, dst) { for (let i = 0; i < src.params.length; i++) dst.params[i].data.set(src.params[i].data); }

console.log(failures === 0 ? '\nALL TESTS PASSED' : '\n' + failures + ' TEST(S) FAILED');
process.exit(failures === 0 ? 0 : 1);
