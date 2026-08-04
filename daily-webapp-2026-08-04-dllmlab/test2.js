const A = require('./app-core.js');
const { Trainer, generate, sweepSteps, arena, WORDS, makeRNG } = A;

const t0 = Date.now();
const tr = new Trainer({ seed: 1234 });
console.log('params:', tr.model.nParams);
let loss = 0;
const N = 2000;
for (let s = 1; s <= N; s++) { loss = tr.trainStep(); if (s % 250 === 0) console.log('step', s, 'loss', loss.toFixed(3)); }
const secs = (Date.now() - t0) / 1000;
console.log('train time', secs.toFixed(1) + 's for', N, 'batched steps =', (secs * 1000 / (N * tr.cfg.batch)).toFixed(2) + 'ms/sample');

const show = seq => seq.map(x => WORDS[x]).join(' ');
console.log('\n--- parallel diffusion, lowconf, T=4, temp=0.9 (sampled) ---');
for (let k = 0; k < 8; k++) { const g = generate(tr, { steps: 4, strategy: 'lowconf', temp: 0.9, greedy: false, seed: 10 + k }); console.log(show(g.seq), g.valid ? '✓' : '✗', 'nfe=' + g.nfe); }

console.log('\n--- validity vs steps (lowconf, 60 samples each) ---');
const sw = sweepSteps(tr, [1, 2, 3, 4, 6, 8], ['lowconf', 'random'], 60);
for (const strat of Object.keys(sw)) console.log(strat.padEnd(8), sw[strat].map(r => `T${r.steps}:${(r.valid * 100).toFixed(0)}%`).join('  '));

console.log('\n--- arena: sequential vs parallel (T=4) ---');
const ar = arena(tr, 4, 80);
console.log('sequential  valid', (ar.sequential.valid * 100).toFixed(0) + '%', 'NFE', ar.sequential.nfe.toFixed(1));
console.log('parallel T4 valid', (ar.parallel.valid * 100).toFixed(0) + '%', 'NFE', ar.parallel.nfe.toFixed(1),
  '-> speedup', (ar.sequential.nfe / ar.parallel.nfe).toFixed(1) + 'x fewer forward passes');

console.log('\n--- block/semi-AR (blockSize=4, T=4) ---');
for (let k = 0; k < 3; k++) { const g = generate(tr, { mode: 'block', blockSize: 4, steps: 4, strategy: 'lowconf', seed: 30 + k }); console.log(show(g.seq), g.valid ? '✓' : '✗'); }
