/* Numerically verify the hand-written autodiff: compares analytic gradients
   from the reverse-mode tape against central finite differences, for every
   parameter group of the diffusion transformer. Run: `node gradcheck.js`      */
const D = require('./engine.js');
const L = require('./lang.js');
D.setSeed(11);
const vocab = L.buildLang();
const model = new D.Model({ vocab: vocab.size, dim: 16, seqLen: vocab.seqLen, layers: 2, hidden: 32 });
const clean = L.sampleSentence(vocab, () => D.randint(1e9) / 1e9);
const inp = clean.slice(); const active = new Array(vocab.seqLen).fill(false);
[1, 3, 5].forEach(i => { inp[i] = vocab.MASK; active[i] = true; }); // mask a few positions

D.debugLossGrad(model, inp, clean, active); // populate analytic grads on the tape

const eps = 1e-4;
function check(param, name) {
  let maxRel = 0, worst = null;
  const N = Math.min(param.data.length, 40);
  for (let idx = 0; idx < N; idx++) {
    const o = param.data[idx];
    param.data[idx] = o + eps; const lp = D.noGradLoss(model, inp, clean, active);
    param.data[idx] = o - eps; const lm = D.noGradLoss(model, inp, clean, active);
    param.data[idx] = o;
    const num = (lp - lm) / (2 * eps), ana = param.grad[idx];
    const rel = Math.abs(num - ana) / Math.max(1e-6, Math.abs(num) + Math.abs(ana));
    if (rel > maxRel) { maxRel = rel; worst = { idx, num, ana }; }
  }
  const ok = maxRel < 1e-4;
  console.log((ok ? '  OK  ' : ' FAIL ') + name.padEnd(8) + 'maxRelErr ' + maxRel.toExponential(2));
  return ok;
}
let pass = true;
pass &= check(model.head, 'head');
pass &= check(model.p.emb, 'emb');
pass &= check(model.p.pos, 'pos');
[0, 1].forEach(l => {
  pass &= check(model.layers[l].Wq, `L${l}.Wq`);
  pass &= check(model.layers[l].Wk, `L${l}.Wk`);
  pass &= check(model.layers[l].Wv, `L${l}.Wv`);
  pass &= check(model.layers[l].Wo, `L${l}.Wo`);
  pass &= check(model.layers[l].W1, `L${l}.W1`);
  pass &= check(model.layers[l].W2, `L${l}.W2`);
  pass &= check(model.layers[l].ln1g, `L${l}.ln1g`);
});
console.log(pass ? '\nGRADCHECK PASS ✅ (autodiff matches finite differences)' : '\nGRADCHECK FAIL ❌');
process.exit(pass ? 0 : 1);
