const E = require('./engine.js');
const { makeRNG, T, backward, Policy, Adam, SumTask, rollout, grpoAdvantages,
        rowEntropy, rowKL, logSoftmax, addBias, mm, tanhT, gatherRows, weightedSum, meanT } = E;

let PASS = 0, FAIL = 0;
function check(name, got, exp, tol = 1e-5) {
  const ok = Math.abs(got - exp) <= tol * (1 + Math.abs(exp));
  console.log(`${ok ? 'PASS' : 'FAIL'}  ${name}  got=${got.toExponential(4)} exp=${exp.toExponential(4)}`);
  if (ok) PASS++; else FAIL++;
}
function relmax(a, b) { let m = 0; for (let i = 0; i < a.length; i++) m = Math.max(m, Math.abs(a[i] - b[i]) / (1 + Math.abs(b[i]))); return m; }

// ---------- 1. Gradient check: supervised CE loss through full policy graph ----------
(function gradCheckPolicy() {
  const rng = makeRNG(7);
  const nFeat = 6, nHidden = 8, nAct = 4, B = 5;
  const pol = new Policy(nFeat, nHidden, nAct, rng);
  const X = T.zeros([B, nFeat]);
  for (let i = 0; i < X.data.length; i++) X.data[i] = E.gaussian(rng);
  const targets = [0, 1, 2, 3, 1];
  const adv = [1.0, -0.5, 0.7, -1.2, 0.3]; // arbitrary advantage weights

  function loss() {
    const { lp } = pol.forward(X);
    const chosen = gatherRows(lp, targets);        // [B]
    const surr = weightedSum(chosen, adv.map(a => -a / B)); // -mean adv*logp
    const H = rowEntropy(lp);
    const ent = meanT(H);
    // ref logprobs = uniform
    const ref = new Float64Array(B * nAct).fill(Math.log(1 / nAct));
    const kl = rowKL(lp, ref);
    const klm = meanT(kl);
    return E.addScaled(E.addScaled(surr, klm, 0.1), ent, -0.05);
  }
  // analytic grads
  for (const p of pol.params) p.grad.fill(0);
  const L = loss();
  backward(L);
  const analytic = pol.params.map(p => p.grad.slice());

  // finite diff on each param tensor (sample a few entries)
  const eps = 1e-6;
  let worst = 0;
  pol.params.forEach((p, pi) => {
    const idxs = [];
    for (let k = 0; k < Math.min(6, p.data.length); k++) idxs.push((k * 7) % p.data.length);
    for (const idx of idxs) {
      const orig = p.data[idx];
      p.data[idx] = orig + eps; const lp1 = loss().data[0];
      p.data[idx] = orig - eps; const lm1 = loss().data[0];
      p.data[idx] = orig;
      const fd = (lp1 - lm1) / (2 * eps);
      const rel = Math.abs(fd - analytic[pi][idx]) / (1 + Math.abs(fd));
      worst = Math.max(worst, rel);
    }
  });
  check('policy full-loss gradient (worst rel err)', worst, 0, 1e-4);
})();

// ---------- 2. Entropy op gradient check ----------
(function gradCheckEntropy() {
  const rng = makeRNG(3);
  const n = 3, m = 5;
  const x = T.zeros([n, m]); for (let i = 0; i < x.data.length; i++) x.data[i] = E.gaussian(rng);
  const lp = logSoftmax(x);
  const H = rowEntropy(lp);
  const s = meanT(H);
  for (const t of [x]) t.grad.fill(0);
  backward(s);
  const ana = x.grad.slice();
  const eps = 1e-6; let worst = 0;
  for (let idx = 0; idx < x.data.length; idx++) {
    const o = x.data[idx];
    x.data[idx] = o + eps; const a = meanT(rowEntropy(logSoftmax(x))).data[0];
    x.data[idx] = o - eps; const b = meanT(rowEntropy(logSoftmax(x))).data[0];
    x.data[idx] = o;
    const fd = (a - b) / (2 * eps);
    worst = Math.max(worst, Math.abs(fd - ana[idx]) / (1 + Math.abs(fd)));
  }
  check('entropy gradient (worst rel err)', worst, 0, 1e-4);
})();

// ---------- 3. KL op gradient check ----------
(function gradCheckKL() {
  const rng = makeRNG(11);
  const n = 3, m = 5;
  const x = T.zeros([n, m]); for (let i = 0; i < x.data.length; i++) x.data[i] = E.gaussian(rng);
  const ref = new Float64Array(n * m); for (let i = 0; i < ref.length; i++) ref[i] = E.gaussian(rng) - 1;
  // normalize ref to be logprobs per row
  for (let i = 0; i < n; i++) {
    let mx = -Infinity; for (let j = 0; j < m; j++) mx = Math.max(mx, ref[i * m + j]);
    let se = 0; for (let j = 0; j < m; j++) se += Math.exp(ref[i * m + j] - mx);
    const lse = mx + Math.log(se);
    for (let j = 0; j < m; j++) ref[i * m + j] -= lse;
  }
  const lp = logSoftmax(x);
  const kl = rowKL(lp, ref);
  const s = meanT(kl);
  x.grad.fill(0); backward(s);
  const ana = x.grad.slice();
  const eps = 1e-6; let worst = 0;
  for (let idx = 0; idx < x.data.length; idx++) {
    const o = x.data[idx];
    x.data[idx] = o + eps; const a = meanT(rowKL(logSoftmax(x), ref)).data[0];
    x.data[idx] = o - eps; const b = meanT(rowKL(logSoftmax(x), ref)).data[0];
    x.data[idx] = o;
    const fd = (a - b) / (2 * eps);
    worst = Math.max(worst, Math.abs(fd - ana[idx]) / (1 + Math.abs(fd)));
  }
  check('KL gradient (worst rel err)', worst, 0, 1e-4);
})();

// ---------- 4. GRPO advantage sanity ----------
(function advSanity() {
  const r = [1, 0, 0, 1];
  const a = grpoAdvantages(r);
  const mean = a.reduce((x, y) => x + y, 0);
  check('GRPO advantages sum ~ 0', mean, 0, 1e-6);
  // equal rewards -> zero advantage (no gradient signal)
  const a2 = grpoAdvantages([1, 1, 1]);
  check('equal rewards -> zero advantage', Math.max(...a2.map(Math.abs)), 0, 1e-6);
})();

// ---------- 5. End-to-end LEARNING: GRPO actually solves sum-to-target ----------
(function learn() {
  const rng = makeRNG(42);
  const task = new SumTask(2, 9);           // 2 digits, target in [0..18]
  const pol = new Policy(task.nFeat, 24, task.nAct, rng);
  const opt = new Adam(pol.params, 0.03);
  const G = 8, promptsPerStep = 6, betaKL = 0.0, betaEnt = 0.01;
  const refSnap = pol.snapshot();
  const refLP = (feat) => {   // reference logprobs from snapshot (frozen init)
    // rebuild forward numerically from snapshot
    const F = task.nFeat, H = 24, A = task.nAct;
    const h = new Float64Array(H);
    for (let j = 0; j < H; j++) { let s = refSnap.b1[j]; for (let i = 0; i < F; i++) s += feat[i] * refSnap.W1[i * H + j]; h[j] = Math.tanh(s); }
    const lg = new Float64Array(A);
    for (let a = 0; a < A; a++) { let s = refSnap.b2[a]; for (let j = 0; j < H; j++) s += h[j] * refSnap.W2[j * A + a]; lg[a] = s; }
    let mx = -Infinity; for (let a = 0; a < A; a++) mx = Math.max(mx, lg[a]);
    let se = 0; for (let a = 0; a < A; a++) se += Math.exp(lg[a] - mx); const lse = mx + Math.log(se);
    const o = new Float64Array(A); for (let a = 0; a < A; a++) o[a] = lg[a] - lse; return o;
  };

  function trainStep() {
    const feats = [], actions = [], advs = [], refs = [];
    let totR = 0, nC = 0;
    for (let pp = 0; pp < promptsPerStep; pp++) {
      const target = Math.floor(rng() * (task.Tmax + 1));
      const comps = rollout(pol, task, target, G, rng, 1.0);
      const rewards = comps.map(c => c.reward);
      const adv = grpoAdvantages(rewards);
      comps.forEach((c, ci) => {
        totR += c.reward; nC++;
        for (const st of c.states) { feats.push(st.feat); actions.push(st.action); advs.push(adv[ci]); refs.push(refLP(st.feat)); }
      });
    }
    const B = feats.length;
    const X = T.zeros([B, task.nFeat]);
    for (let i = 0; i < B; i++) X.data.set(feats[i], i * task.nFeat);
    const refFlat = new Float64Array(B * task.nAct);
    for (let i = 0; i < B; i++) refFlat.set(refs[i], i * task.nAct);
    opt.zeroGrad();
    const { lp } = pol.forward(X);
    const chosen = gatherRows(lp, actions);
    const surr = weightedSum(chosen, advs.map(a => -a / B));
    let L = surr;
    if (betaEnt) L = E.addScaled(L, meanT(rowEntropy(lp)), -betaEnt);
    if (betaKL) L = E.addScaled(L, meanT(rowKL(lp, refFlat)), betaKL);
    backward(L);
    opt.step();
    return totR / nC;
  }

  function evalAcc() {
    let ok = 0, tot = 0;
    for (let t = 0; t <= task.Tmax; t++) {
      // greedy decode
      let run = 0; const digits = [];
      for (let pos = 0; pos < task.L; pos++) {
        const lp = pol.logprobsRaw(task.feat(t, pos, run));
        let best = 0; for (let a = 1; a < task.nAct; a++) if (lp[a] > lp[best]) best = a;
        digits.push(best); run = Math.min(task.Tmax, run + best);
      }
      if (digits.reduce((a, b) => a + b, 0) === t) ok++;
      tot++;
    }
    return ok / tot;
  }

  let avgR0 = evalAcc();
  for (let step = 0; step < 400; step++) trainStep();
  const acc = evalAcc();
  console.log(`  init greedy-acc=${avgR0.toFixed(3)}  ->  after 400 steps greedy-acc=${acc.toFixed(3)}`);
  check('GRPO learns sum-to-target (greedy accuracy)', acc, 1.0, 0.15); // expect >=0.85
})();

console.log(`\n==== ${PASS} passed, ${FAIL} failed ====`);
process.exit(FAIL ? 1 : 0);
