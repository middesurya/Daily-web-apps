const E = require('./engine.js');
const { Model, Adam, maskedCE, backward, makeRNG } = E;

// ---------- 1. numerical gradient check on the full model loss ----------
(function gradCheck() {
  const rng = makeRNG(42);
  const cfg = { vocab: 7, dModel: 8, nHeads: 2, nLayers: 2, dFF: 16, maxLen: 5 };
  const m = new Model(cfg, rng);
  const ids = [1, 0, 3, 0, 2];              // 0 == [MASK]
  const targets = [1, 4, 3, 5, 2];
  const maskFlags = [false, true, false, true, false];

  function lossOf() {
    const logits = m.forward(ids);
    return maskedCE(logits, targets, maskFlags, 1.3);
  }
  const { loss } = lossOf();
  backward(loss);

  // pick a few params to check
  const checks = [m.tok, m.blocks[0].Wq, m.blocks[1].W1, m.head, m.lnfg];
  let maxRel = 0;
  for (const P of checks) {
    for (let trial = 0; trial < 4; trial++) {
      const idx = Math.floor(rng() * P.data.length);
      const eps = 1e-5, orig = P.data[idx];
      P.data[idx] = orig + eps; const lp = lossOf().loss.data[0];
      P.data[idx] = orig - eps; const lm = lossOf().loss.data[0];
      P.data[idx] = orig;
      const num = (lp - lm) / (2 * eps);
      const ana = P.grad[idx];
      const rel = Math.abs(num - ana) / (Math.abs(num) + Math.abs(ana) + 1e-9);
      maxRel = Math.max(maxRel, rel);
    }
  }
  console.log('grad-check max relative error:', maxRel.toExponential(3),
    maxRel < 1e-4 ? 'PASS ✓' : 'FAIL ✗');
})();

// ---------- 2. train a tiny masked-diffusion LM on a toy grammar ----------
(function trainToy() {
  const rng = makeRNG(7);
  // vocab: 0=[MASK], 1='the',2='cat',3='dog',4='runs',5='sleeps',6='.'  (+subj/verb agreement-free toy)
  // sentences: the <noun> <verb> .   noun in {cat,dog} verb in {runs,sleeps}
  const V = 7, MASK = 0;
  function sample() {
    const noun = rng() < 0.5 ? 2 : 3, verb = rng() < 0.5 ? 4 : 5;
    return [1, noun, verb, 6];
  }
  const cfg = { vocab: V, dModel: 24, nHeads: 3, nLayers: 2, dFF: 48, maxLen: 4 };
  const m = new Model(cfg, rng);
  const opt = new Adam(m.params, 3e-3);
  console.log('params:', m.nParams);

  let ema = 0;
  for (let step = 1; step <= 400; step++) {
    const x0 = sample();
    let t = rng(); if (t < 0.05) t = 0.05;
    const xin = x0.slice(), mask = [false, false, false, false];
    for (let i = 0; i < x0.length; i++) if (rng() < t) { xin[i] = MASK; mask[i] = true; }
    if (!mask.some(Boolean)) { const i = Math.floor(rng() * x0.length); xin[i] = MASK; mask[i] = true; }
    const logits = m.forward(xin);
    const { loss } = maskedCE(logits, x0, mask, 1 / t);   // LLaDA 1/t weighting
    backward(loss);
    opt.step();
    ema = ema === 0 ? loss.data[0] : 0.98 * ema + 0.02 * loss.data[0];
    if (step % 100 === 0) console.log('step', step, 'ema-loss', ema.toFixed(3));
  }

  // ---------- 3. sample by iterative low-confidence unmasking ----------
  function argmaxRow(logits, i) {
    const V = logits.c; let bj = 0, bv = -Infinity, row = [];
    for (let j = 0; j < V; j++) { const v = logits.data[i * V + j]; row.push(v); if (v > bv) { bv = v; bj = j; } }
    // softmax confidence
    let mx = -Infinity; for (const v of row) mx = Math.max(mx, v);
    let s = 0; for (const v of row) s += Math.exp(v - mx);
    return { id: bj, conf: Math.exp(bv - mx) / s };
  }
  function generate(L, steps) {
    let seq = new Array(L).fill(0);      // all MASK
    for (let s = 0; s < steps; s++) {
      const logits = m.forward(seq);
      const cand = seq.map((tok, i) => tok === 0 ? argmaxRow(logits, i) : null);
      const maskedIdx = [];
      for (let i = 0; i < L; i++) if (seq[i] === 0) maskedIdx.push(i);
      if (maskedIdx.length === 0) break;
      // number to reveal this step (linear schedule)
      const reveal = Math.max(1, Math.round(maskedIdx.length * (1 / (steps - s))));
      maskedIdx.sort((a, b) => cand[b].conf - cand[a].conf);
      for (let k = 0; k < reveal; k++) seq[maskedIdx[k]] = cand[maskedIdx[k]].id;
    }
    return seq;
  }
  const names = ['[M]', 'the', 'cat', 'dog', 'runs', 'sleeps', '.'];
  let ok = 0, N = 20;
  for (let i = 0; i < N; i++) {
    const s = generate(4, 4);
    const valid = s[0] === 1 && (s[1] === 2 || s[1] === 3) && (s[2] === 4 || s[2] === 5) && s[3] === 6;
    if (valid) ok++;
    if (i < 6) console.log('gen:', s.map(x => names[x]).join(' '), valid ? '✓' : '✗');
  }
  console.log(`grammatical samples: ${ok}/${N}`, ok >= N * 0.8 ? 'PASS ✓' : '(low)');
})();
