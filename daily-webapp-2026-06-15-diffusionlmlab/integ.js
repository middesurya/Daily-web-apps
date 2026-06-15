// Integration test: exercise the exact engine paths the app uses for
// modules 02-06 (diffusion train, AR train, arena, infill, scaling).
const E = require('./engine.js');
const { makeRNG, DiffLM, trainStepDiffusion, trainStepAR, sampleDiffusion, sampleAR, evalAccuracy, decode, lrAt, TASKS } = E;
const rng = makeRNG(2026);
const t = TASKS.add;
const cfg = { V: t.V, D: 48, H: 4, layers: 2, L: t.L };

const consistent = (seq, clamp) => { for (let i = 0; i < t.L; i++) if (clamp[i] !== t.MASK && seq[i] !== clamp[i]) return false; return true; };
const infillEval = (m, n) => { let ok = 0; for (let k = 0; k < n; k++) { const cl = t.sample(rng); const c = Int32Array.from(cl); c[t.infillHide] = t.MASK; const r = sampleDiffusion(m, t, t.L, 'confidence', 0.01, rng, c); if (t.isCorrect(r.seq) && consistent(r.seq, c)) ok++; } return ok / n; };

console.log('== train diffusion (add) — combined best-checkpoint ==');
const diff = new DiffLM(cfg, rng);
const total = 2600; let bestScore = -1, best = null;
for (let i = 0; i <= total; i++) {
  trainStepDiffusion(diff, t, 16, rng, 'cosine', lrAt(i, total, 3e-3));
  if (i % 120 === 0 && i > 0) {
    const a = evalAccuracy(t, 40, () => sampleDiffusion(diff, t, t.L, 'confidence', 0.01, rng));
    const f = infillEval(diff, 40);
    const score = Math.min(a, f) + 0.001 * (a + f);
    if (score > bestScore) { bestScore = score; best = diff.snapshot(); }
  }
}
if (best) diff.restore(best);
const dAcc = evalAccuracy(t, 300, () => sampleDiffusion(diff, t, t.L, 'confidence', 0.01, rng));
console.log('diffusion acc (full, conf):', (dAcc * 100).toFixed(1) + '%');

console.log('== train AR twin — best-checkpoint ==');
const ar = new DiffLM(cfg, rng);
let arBest = -1, arSnap = null;
for (let i = 0; i <= total; i++) {
  trainStepAR(ar, t, 16, rng, lrAt(i, total, 3e-3));
  if (i % 120 === 0 && i > 0) { const a = evalAccuracy(t, 40, () => sampleAR(ar, t, 0.01, rng)); if (a > arBest) { arBest = a; arSnap = ar.snapshot(); } }
}
if (arSnap) ar.restore(arSnap);
const aAcc = evalAccuracy(t, 200, () => sampleAR(ar, t, 0.01, rng));
console.log('AR acc:', (aAcc * 100).toFixed(1) + '%');

console.log('== scaling sweep (confidence vs random) ==');
for (let s = 1; s <= t.L; s++) {
  const c = evalAccuracy(t, 120, () => sampleDiffusion(diff, t, s, 'confidence', 0.01, rng));
  const r = evalAccuracy(t, 120, () => sampleDiffusion(diff, t, s, 'random', 0.01, rng));
  console.log(`  T=${s}: conf ${(c*100).toFixed(0)}%  rand ${(r*100).toFixed(0)}%`);
}

console.log('== infilling: hide the operand b; reveal everything else (answer is to its RIGHT) ==');
const hide = t.infillHide;
let arOk = 0, dfOk = 0, N = 200;
for (let k = 0; k < N; k++) {
  const clean = t.sample(rng);
  const clamp = Int32Array.from(clean); clamp[hide] = t.MASK;
  const d = sampleDiffusion(diff, t, t.L, 'confidence', 0.01, rng, clamp);
  const a = sampleAR(ar, t, 0.01, rng, clamp);
  if (t.isCorrect(d.seq) && consistent(d.seq, clamp)) dfOk++;
  if (t.isCorrect(a.seq) && consistent(a.seq, clamp)) arOk++;
  if (k < 3) console.log('  clamp', decode(t, clamp), '| AR', decode(t, a.seq), '| diff', decode(t, d.seq));
}
console.log(`infill acc — AR ${(arOk/N*100).toFixed(1)}%   diffusion ${(dfOk/N*100).toFixed(1)}%`);
console.log('DONE');
