/* Offline validation: does the masked-diffusion LM actually learn and sample valid sentences? */
const DLM = require('./engine.js');
const LANG = require('./lang.js');

const rng = DLM.RNG(1234);
const cfg = { V: LANG.V, D: 48, H: 3, layers: 2, seq: LANG.SEQ, causal: false };
const model = DLM.Transformer(cfg, rng);
const opt = DLM.makeAdam(model.params, 3e-3);

let nparams = 0; for (const p of model.params) nparams += p.data.length;
console.log('params:', nparams);

// --- training: continuous-time absorbing-state (masking) diffusion ---
const BATCH = 24;
function trainStep() {
  let lossSum = 0;
  opt.zero();
  // accumulate grads over a batch, then one Adam step (grads sum; CE already mean over masked)
  for (let b = 0; b < BATCH; b++) {
    const s = LANG.sample(rng);
    const t = 0.15 + 0.8 * rng();            // mask ratio in [0.15,0.95]
    const ids = s.slice();
    const weights = new Float64Array(LANG.SEQ);
    let nmask = 0;
    for (let i = 0; i < LANG.SEQ; i++) if (rng() < t) { ids[i] = LANG.MASK; weights[i] = 1; nmask++; }
    if (nmask === 0) { const j = rng.int(LANG.SEQ); ids[j] = LANG.MASK; weights[j] = 1; }
    DLM.startTape();
    const logits = model.forward(ids);
    const loss = DLM.maskedCE(logits, s, weights);
    DLM.endTape();
    DLM.backward(loss);
    lossSum += loss.data[0];
  }
  // average grads
  for (const p of model.params) for (let i = 0; i < p.grad.length; i++) p.grad[i] /= BATCH;
  opt.step(1e-4);
  return lossSum / BATCH;
}

function softmaxRow(logits, row, V) {
  let mx = -Infinity; for (let j = 0; j < V; j++) mx = Math.max(mx, logits.data[row * V + j]);
  let s = 0; const p = new Float64Array(V);
  for (let j = 0; j < V; j++) { p[j] = Math.exp(logits.data[row * V + j] - mx); s += p[j]; }
  for (let j = 0; j < V; j++) p[j] /= s;
  return p;
}

function sampleCat(p, temp) {
  // sample token (excluding [MASK]=last) with temperature
  const n = p.length - 1; const q = new Float64Array(n); let s = 0;
  for (let j = 0; j < n; j++) { q[j] = Math.pow(Math.max(p[j], 1e-12), 1 / temp); s += q[j]; }
  let r = rng() * s, c = 0; for (let j = 0; j < n; j++) { c += q[j]; if (r <= c) return j; } return n - 1;
}
// confidence-ordered parallel sampling (MaskGIT-style), stochastic per-token
function sample(steps, temp) {
  temp = temp || 0.9;
  const ids = new Array(LANG.SEQ).fill(LANG.MASK);
  for (let step = 0; step < steps; step++) {
    DLM.startTape();
    const logits = model.forward(ids);
    DLM.endTape();
    const masked = ids.map((x, i) => x === LANG.MASK ? i : -1).filter(i => i >= 0);
    if (masked.length === 0) break;
    const frac = (step + 1) / steps;
    const target = Math.round(LANG.SEQ * (1 - Math.cos(frac * Math.PI / 2)));
    const reveal = Math.max(1, Math.min(masked.length, target - (LANG.SEQ - masked.length)));
    const scored = masked.map(i => {
      const p = softmaxRow(logits, i, LANG.V);
      let mx = -1; for (let j = 0; j < LANG.V - 1; j++) if (p[j] > mx) mx = p[j];
      return { i, tok: sampleCat(p, temp), conf: mx };
    });
    scored.sort((a, b) => b.conf - a.conf);
    for (let k = 0; k < reveal; k++) ids[scored[k].i] = scored[k].tok;
  }
  DLM.startTape(); const logits = model.forward(ids); DLM.endTape();
  for (let i = 0; i < LANG.SEQ; i++) if (ids[i] === LANG.MASK) ids[i] = sampleCat(softmaxRow(logits, i, LANG.V), temp);
  return ids;
}

console.time('train');
const STEPS = 1500;
for (let i = 0; i <= STEPS; i++) {
  const l = trainStep();
  if (i % 150 === 0) console.log('step', i, 'loss', l.toFixed(4));
}
console.timeEnd('train');

// evaluate sampling validity for several step counts
for (const steps of [1, 2, 4, 7]) {
  let ok = 0, N = 300; const seen = new Set();
  for (let n = 0; n < N; n++) { const s = sample(steps); if (LANG.valid(s)) ok++; seen.add(LANG.text(s)); }
  console.log(`sampling T=${steps}: valid ${(100 * ok / N).toFixed(1)}%  unique ${seen.size}`);
}
console.log('\nexamples (T=4):');
for (let n = 0; n < 6; n++) console.log('  ', LANG.text(sample(4)));

// infilling check: clamp subject=robot (pos2), mask rest -> verb must be sees/holds
let infOk = 0;
for (let n = 0; n < 100; n++) {
  const ids = new Array(LANG.SEQ).fill(LANG.MASK); ids[2] = 7; // robot
  for (let step = 0; step < 4; step++) {
    DLM.startTape(); const logits = model.forward(ids); DLM.endTape();
    const masked = ids.map((x, i) => x === LANG.MASK ? i : -1).filter(i => i >= 0);
    if (!masked.length) break;
    const reveal = Math.ceil(masked.length / (4 - step));
    const scored = masked.map(i => { const p = softmaxRow(logits, i, LANG.V); let a = 0, m = -1; for (let j = 0; j < LANG.V - 1; j++) if (p[j] > m) { m = p[j]; a = j; } return { i, a, m }; });
    scored.sort((x, y) => y.m - x.m);
    for (let k = 0; k < reveal; k++) ids[scored[k].i] = scored[k].a;
  }
  if (LANG.valid(ids) && ids[2] === 7) infOk++;
}
console.log('infilling (subject=robot clamped) valid:', infOk + '%');
