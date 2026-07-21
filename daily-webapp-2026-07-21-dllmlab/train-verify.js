/* Reproduces the exact model the web app trains (same seed, data, steps) and
   verifies it offline: generation is grammatical AND diverse, and infilling
   respects the fixed context. Run: `node train-verify.js`                     */
const D = require('./engine.js');
const L = require('./lang.js');

const SEED = 20260721, N_DATA = 700, STEPS = 850, BATCH = 24, LR = 0.006;
D.setSeed(SEED);
const vocab = L.buildLang();
const rnd = () => D.randint(1e9) / 1e9;
const TRAIN = []; for (let i = 0; i < N_DATA; i++) TRAIN.push(L.sampleSentence(vocab, rnd));
D.setSeed(SEED); // app resets the seed before model init
const model = new D.Model({ vocab: vocab.size, dim: 64, seqLen: vocab.seqLen, layers: 2, hidden: 128 });
const opt = new D.Adam(model.params(), LR);

const t0 = Date.now();
for (let s = 0; s < STEPS; s++) {
  const batch = []; for (let i = 0; i < BATCH; i++) batch.push(TRAIN[D.randint(TRAIN.length)]);
  const loss = D.trainStep(model, opt, batch, vocab);
  if (s % 170 === 0 || s === STEPS - 1) console.log(`  step ${s}\tloss ${loss.toFixed(3)}`);
}
console.log(`  trained ${STEPS} steps in ${((Date.now() - t0) / 1000).toFixed(0)}s\n`);

function evalGen(temp, T) {
  let g = 0; const u = new Set();
  for (let i = 0; i < T; i++) { const r = D.diffusionSample(model, vocab, { steps: vocab.seqLen, temp }); if (L.isGrammatical(vocab, r.state)) g++; u.add(r.state.join()); }
  return { gram: g / T, uniq: u.size / T };
}
let infOk = 0, infTot = 0, fixedPreserved = true;
for (let i = 0; i < 300; i++) {
  const s = L.sampleSentence(vocab, rnd);
  const fixed = { 0: s[0], 2: s[2], 4: s[4] };
  const r = D.diffusionSample(model, vocab, { fixed, steps: 3, temp: 0.6 });
  for (const p of [1, 3, 5]) { infTot++; if (L.validAt(vocab, p, r.state[p])) infOk++; }
  for (const p in fixed) if (r.state[p] !== fixed[p]) fixedPreserved = false;
}

const g5 = evalGen(0.5, 300), g7 = evalGen(0.7, 300);
console.log(`  gram@0.5 ${(g5.gram*100).toFixed(1)}%  diversity ${(g5.uniq*100).toFixed(0)}%`);
console.log(`  gram@0.7 ${(g7.gram*100).toFixed(1)}%  diversity ${(g7.uniq*100).toFixed(0)}%`);
console.log(`  infill slot-validity ${(infOk/infTot*100).toFixed(1)}%  (fixed tokens preserved: ${fixedPreserved})`);
console.log('\n  sample generations (temp 0.7):');
for (let i = 0; i < 6; i++) console.log('    ' + L.decode(vocab, D.diffusionSample(model, vocab, { steps: vocab.seqLen, temp: 0.7 }).state));

const pass = g5.gram > 0.97 && g7.gram > 0.95 && g7.uniq > 0.6 && infOk / infTot > 0.97 && fixedPreserved;
console.log(pass ? '\nTRAIN-VERIFY PASS ✅' : '\nTRAIN-VERIFY FAIL ❌');
process.exit(pass ? 0 : 1);
