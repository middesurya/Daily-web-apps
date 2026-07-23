const { Model, makeRng, corrupt } = require('./engine.js');

// tiny config for grad-check
const cfg = { V: 9, L: 5, d: 12, H: 2, layers: 2, dff: 16, seed: 7 };
const m = new Model(cfg);
const MASK = cfg.V - 1;
const rng = makeRng(123);

// one fixed sample
const clean = [0, 1, 2, 3, 4];
const cr = corrupt(clean, 0.6, MASK, rng);
let nMasked = 0; for (const x of cr.mask) nMasked += x;
if (nMasked === 0) { cr.mask[0] = 1; cr.xt[0] = MASK; nMasked = 1; }
const weight = 1 / nMasked;

function lossOnly() {
  const fwd = m.forward(cr.xt);
  let loss = 0;
  for (let i = 0; i < cfg.L; i++) {
    if (!cr.mask[i]) continue;
    const p = require('./engine.js').softmaxRow(fwd.logits[i], cfg.V);
    loss += -Math.log(Math.max(p[clean[i]], 1e-12)) * weight;
  }
  return loss;
}

// analytic grad
const G = m.zeroGrad();
const fwd = m.forward(cr.xt);
m.backward(fwd, clean, cr.mask, weight, G);

// numeric grad on a sampling of params
const eps = 1e-5;
function checkTensor(name, P, Gt, rows, cols, nSamples) {
  let maxRel = 0, worst = '';
  for (let s = 0; s < nSamples; s++) {
    const i = Math.floor(rng() * rows), j = Math.floor(rng() * cols);
    const orig = P[i][j];
    P[i][j] = orig + eps; const lp = lossOnly();
    P[i][j] = orig - eps; const lm = lossOnly();
    P[i][j] = orig;
    const num = (lp - lm) / (2 * eps);
    const ana = Gt[i][j];
    const rel = Math.abs(num - ana) / (Math.abs(num) + Math.abs(ana) + 1e-9);
    if (rel > maxRel) { maxRel = rel; worst = `num=${num.toFixed(6)} ana=${ana.toFixed(6)}`; }
  }
  const ok = maxRel < 2e-3;
  console.log(`${ok ? 'PASS' : 'FAIL'}  ${name.padEnd(10)} maxRel=${maxRel.toExponential(2)}  ${ok ? '' : worst}`);
  return ok;
}

let all = true;
all &= checkTensor('emb', m.P.emb, G.emb, cfg.V, cfg.d, 8);
all &= checkTensor('pos', m.P.pos, G.pos, cfg.L, cfg.d, 8);
all &= checkTensor('Wout', m.P.Wout, G.Wout, cfg.d, cfg.V, 8);
all &= checkTensor('bout', [m.P.bout], [G.bout], 1, cfg.V, 6);
all &= checkTensor('lnfg', [m.P.lnfg], [G.lnfg], 1, cfg.d, 6);
for (let l = 0; l < cfg.layers; l++) {
  const lp = m.P.layers[l], g = G.layers[l];
  all &= checkTensor(`L${l}.Wq`, lp.Wq, g.Wq, cfg.d, cfg.d, 6);
  all &= checkTensor(`L${l}.Wk`, lp.Wk, g.Wk, cfg.d, cfg.d, 6);
  all &= checkTensor(`L${l}.Wv`, lp.Wv, g.Wv, cfg.d, cfg.d, 6);
  all &= checkTensor(`L${l}.Wo`, lp.Wo, g.Wo, cfg.d, cfg.d, 6);
  all &= checkTensor(`L${l}.W1`, lp.W1, g.W1, cfg.d, cfg.dff, 6);
  all &= checkTensor(`L${l}.W2`, lp.W2, g.W2, cfg.dff, cfg.d, 6);
  all &= checkTensor(`L${l}.ln1g`, [lp.ln1g], [g.ln1g], 1, cfg.d, 6);
  all &= checkTensor(`L${l}.b1`, [lp.b1], [g.b1], 1, cfg.dff, 6);
}
console.log(all ? '\nALL GRADIENT CHECKS PASSED' : '\nSOME CHECKS FAILED');
process.exit(all ? 0 : 1);
