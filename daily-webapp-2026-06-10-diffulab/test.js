const L = require('./core.js');

const vocab = L.buildVocab();
console.log('vocab size', vocab.words.length, vocab.words.join(' '));

const cfg = { d: 48, vocab: vocab.words.length, seq: 8, heads: 3, layers: 2, ff: 96, seed: 7 };
const rng = new L.RNG(123);

// dataset
const data = [];
for (let i = 0; i < 2000; i++) data.push(L.sampleSentence(rng, vocab));

function makeBatch(bs) { const b = []; for (let i = 0; i < bs; i++) b.push(data[rng.int(data.length)]); return b; }

// ---- diffusion model ----
console.log('\n=== training DIFFUSION model ===');
const md = new L.Model(cfg);
console.log('params:', md.params.reduce((a, p) => a + p.data.length, 0));
const od = new L.Adam(md.params, 0.003, 1e-4);
const tStart = Date.now();
let lastLoss = 0;
const STEPS = 700, BS = 16;
for (let s = 0; s < STEPS; s++) {
  const loss = L.trainStepDiffusion(md, od, makeBatch(BS), vocab, rng);
  lastLoss = loss;
  if (s % 100 === 0 || s === STEPS - 1) console.log(`step ${s}  loss ${loss.toFixed(4)}`);
}
console.log('train time', ((Date.now() - tStart) / 1000).toFixed(1), 's for', STEPS, 'steps');

// evaluate generation
let gram = 0, agree = 0, N = 200;
for (let i = 0; i < N; i++) {
  const g = L.generateDiffusion(md, vocab, { steps: 4 });
  if (L.isGrammatical(g.ids, vocab)) gram++;
  if (L.agreementOK(g.ids, vocab)) agree++;
}
console.log(`DIFFUSION gen: grammatical ${gram}/${N}  agreement ${agree}/${N}`);
for (let i = 0; i < 5; i++) {
  const g = L.generateDiffusion(md, vocab, { steps: 4 });
  console.log('  ', g.ids.map(id => vocab.words[id]).join(' '), '| steps used', g.steps.length);
}

// infilling: clamp subject adjective to "angry", mask verb -> should predict aggressive verb
console.log('\n=== infilling test (clamp adj=angry, observe verb) ===');
let aggrVerb = 0, M = 100;
for (let i = 0; i < M; i++) {
  const g = L.generateDiffusion(md, vocab, { steps: 4, clamp: { 1: vocab.id['angry'], 0: vocab.id['the'] } });
  const verb = vocab.words[g.ids[3]];
  if (L.GR.VERB_aggr.includes(verb)) aggrVerb++;
}
console.log(`angry -> aggressive verb: ${aggrVerb}/${M}`);
let calmVerb = 0;
for (let i = 0; i < M; i++) {
  const g = L.generateDiffusion(md, vocab, { steps: 4, clamp: { 1: vocab.id['happy'], 0: vocab.id['the'] } });
  const verb = vocab.words[g.ids[3]];
  if (L.GR.VERB_calm.includes(verb)) calmVerb++;
}
console.log(`happy -> calm verb: ${calmVerb}/${M}`);

// ---- AR model ----
console.log('\n=== training AR model ===');
const ma = new L.Model(cfg);
const oa = new L.Adam(ma.params, 0.003, 1e-4);
const rng2 = new L.RNG(123);
for (let s = 0; s < STEPS; s++) {
  const loss = L.trainStepAR(ma, oa, makeBatch(BS), vocab, rng2);
  if (s % 100 === 0 || s === STEPS - 1) console.log(`step ${s}  loss ${loss.toFixed(4)}`);
}
let gram2 = 0, agree2 = 0;
for (let i = 0; i < N; i++) {
  const g = L.generateAR(ma, vocab, {});
  if (L.isGrammatical(g.ids, vocab)) gram2++;
  if (L.agreementOK(g.ids, vocab)) agree2++;
}
console.log(`AR gen: grammatical ${gram2}/${N}  agreement ${agree2}/${N}`);
for (let i = 0; i < 5; i++) {
  const g = L.generateAR(ma, vocab, {});
  console.log('  ', g.ids.map(id => vocab.words[id]).join(' '));
}
console.log('\nDONE');
