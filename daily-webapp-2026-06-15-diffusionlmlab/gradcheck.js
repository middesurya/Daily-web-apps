// Sanity check that the autodiff engine actually optimizes: train for a while
// on a held-out *fixed* batch and confirm its loss goes down. (A broken
// backward pass would leave the held-out loss flat or rising.)
const E = require('./engine.js');
const { makeRNG, DiffLM, trainStepDiffusion, lrAt, TASKS } = E;
const t = TASKS.add;
const rng = makeRNG(3);
const model = new DiffLM({ V: t.V, D: 32, H: 2, layers: 1, L: t.L }, rng);

// loss on a fixed held-out batch, computed WITHOUT updating (lr = 0)
function fixedBatchLoss(seed) { return trainStepDiffusion(model, t, 64, makeRNG(seed), 'cosine', 0); }

const before = fixedBatchLoss(99);
console.log('held-out loss (before):', before.toFixed(4));
const r = makeRNG(5);
const total = 400;
for (let i = 0; i < total; i++) trainStepDiffusion(model, t, 32, r, 'cosine', lrAt(i, total, 3e-3));
const after = fixedBatchLoss(99);
console.log('held-out loss (after) :', after.toFixed(4));
console.log(after < before ? 'PASS: autodiff reduced held-out loss' : 'FAIL: loss did not decrease');
process.exit(after < before ? 0 : 1);
