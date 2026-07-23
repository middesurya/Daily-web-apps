const fs = require('fs');
const { Model, makeRng } = require('./engine.js');
const G = require('./grammar.js');
const rng = makeRng(42);
const sampleClean = () => G.build(rng);
const m = new Model({ V: G.V, L: G.L, d: 64, H: 4, layers: 2, dff: 128, seed: 3 });
let loss = 0;
const STEPS = 1600;
for (let step = 0; step < STEPS; step++) {
  const r = m.trainBatch(sampleClean, 32, G.MASK, rng, 3e-3, 1e-5, 0.02); loss = r.perToken;
  if (step % 200 === 0) console.log('step', step, 'perTokenCE', loss.toFixed(4));
}
console.log('final perTokenCE', loss.toFixed(4), 'floor', G.FLOOR.toFixed(4));
// eval: grammaticality across step budgets
for (const steps of [1, 2, 4, 8]) {
  let good = 0; for (let n = 0; n < 300; n++) { const o = m.sample({ MASK: G.MASK, steps, rng, strategy: 'lowconf', temp: 0.5 }); if (G.isGram(o.final)) good++; }
  console.log(`  steps=${steps}  grammatical ${good}/300`);
}
for (let n = 0; n < 6; n++) console.log('   >', G.txt(m.sample({ MASK: G.MASK, steps: 8, rng, strategy: 'lowconf', temp: 0.6 }).final));
const ck = m.serialize();
fs.writeFileSync('weights.js', 'window.DLL_CKPT=' + JSON.stringify(ck) + ';\n');
console.log('wrote weights.js', (fs.statSync('weights.js').size / 1024).toFixed(0) + 'KB', 'params', ck.w.length);
