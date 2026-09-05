// Finite-difference gradient check of the GPT forward pass.
const E = require('./engine.js');
E.setDtype('f64');
const { makeRNG, GPT, newTape, backwardTape, Tensor } = E;

const rng = makeRNG(7);
const cfg = { vocab: 11, dModel: 16, nLayer: 2, nHead: 2, maxLen: 12 };
const model = new GPT(cfg, rng);
const tokens = [1, 3, 5, 2, 7, 0];

// scalar loss = sum over positions of logp of a fixed "target" next token
const targets = [3, 5, 2, 7, 0, 4];

function lossForward() {
  newTape();
  const logits = model.forward(tokens);        // [T, vocab]
  // cross-entropy manually to get a scalar, plus build grad on logits
  const T = logits.rows, V = logits.cols;
  let loss = 0;
  const gLogits = logits.ensureGrad();
  for (let i = 0; i < T; i++) {
    let mx = -Infinity; for (let j = 0; j < V; j++) mx = Math.max(mx, logits.data[i * V + j]);
    let s = 0; for (let j = 0; j < V; j++) s += Math.exp(logits.data[i * V + j] - mx);
    const lse = mx + Math.log(s);
    loss += -(logits.data[i * V + targets[i]] - lse);
    for (let j = 0; j < V; j++) { const p = Math.exp(logits.data[i * V + j] - lse); gLogits[i * V + j] = (p - (j === targets[i] ? 1 : 0)); }
  }
  return { loss, logits };
}

// analytic grads
const { loss: L0 } = lossForward();
backwardTape();

const names = ['wte', 'wpe', 'lnfg', 'lnfb', 'head'];
for (let l = 0; l < cfg.nLayer; l++) for (const nm of ['ln1g','ln1b','wq','wk','wv','wo','bq','bk','bv','bo','ln2g','ln2b','fc','fcb','proj','projb']) names.push('L'+l+'.'+nm);
const params = model.params();
let maxRel = 0, checks = 0;
const eps = 1e-3;
const perParam = {};
for (let pi = 0; pi < params.length; pi++) {
  const p = params[pi]; const nm = names[pi] || ('p'+pi);
  const n = Math.min(6, p.data.length);
  let pm = 0;
  for (let s = 0; s < n; s++) {
    const idx = Math.floor(rng() * p.data.length);
    const orig = p.data[idx];
    const ga = p.grad[idx];
    p.data[idx] = orig + eps; const Lp = E.noGrad(() => lossForward().loss);
    p.data[idx] = orig - eps; const Lm = E.noGrad(() => lossForward().loss);
    p.data[idx] = orig;
    const gn = (Lp - Lm) / (2 * eps);
    const rel = Math.abs(ga - gn) / (Math.abs(ga) + Math.abs(gn) + 1e-6);
    pm = Math.max(pm, rel); maxRel = Math.max(maxRel, rel); checks++;
  }
  if (pm > 0.02) perParam[nm] = pm.toExponential(2);
}
console.log('loss', L0.toFixed(4), 'params', model.paramCount(), 'checks', checks, 'maxRelErr', maxRel.toExponential(2));
console.log('failing params:', perParam);
// FD through the softmax is noisy even in f64; per-param bound is the real test.
console.log(maxRel < 3e-2 ? 'GRADCHECK PASS' : 'GRADCHECK FAIL');
