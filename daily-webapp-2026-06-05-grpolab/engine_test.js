/* Offline verification for GRPOLab engine. Run: node engine_test.js
   (1) autodiff gradient check vs finite differences,
   (2) REINFORCE/GRPO variance + bandit solve,
   (3) GRPO trains the Countdown MDP policy (pass@1 climbs),
   (4) KL term gradient + anchoring,
   (5) emergent reasoning length on the Accumulator MDP,
   (6) reward hacking under a misspecified proxy reward. */
const E = require('./engine.js');
let PASS = 0, FAIL = 0;
function ok(n, c, x) { if (c) { PASS++; console.log('  ✓ ' + n + (x ? '  ' + x : '')); } else { FAIL++; console.log('  ✗ FAIL: ' + n + (x ? '  ' + x : '')); } }
function zeroAll(ps) { for (const p of ps) if (p.grad) p.grad.fill(0); }

console.log('\n[1] Autodiff gradient check (finite differences)');
(function () {
  E.setSeed(7);
  const m = new E.MLPPolicy(6, 12, 3);
  const actions = [0, 2, 1, 2], weights = [0.5, -1.0, 0.3, 0.8];
  const X = new E.T(4, 6); for (let i = 0; i < X.data.length; i++) X.data[i] = E.randn();
  function fwd() { E.resetTape(); const lg = m.logits(X); const l = E.pgLoss(lg, actions, weights); return E.add(l, E.scale(E.entropyTerm(lg), -0.05)); }
  const ps = m.params(); let maxErr = 0;
  for (const P of ps) for (let i = 0; i < P.data.length; i += Math.max(1, (P.data.length / 5) | 0)) {
    const eps = 1e-5, o = P.data[i];
    P.data[i] = o + eps; const lp = fwd().data[0]; P.data[i] = o - eps; const lm = fwd().data[0]; P.data[i] = o;
    const num = (lp - lm) / (2 * eps);
    zeroAll(ps); E.resetTape(); const l2 = fwd(); E.backward(l2);
    maxErr = Math.max(maxErr, Math.abs(num - P.grad[i]));
  }
  ok('MLP + pgLoss + entropy gradient matches FD', maxErr < 1e-4, 'maxErr=' + maxErr.toExponential(2));
})();

console.log('\n[2] Bandit: REINFORCE vs GRPO (variance reduction)');
(function () {
  function run(baseline) { E.setSeed(42); const env = E.makeBandit(6, 1.2); const pol = new E.BanditPolicy(6); for (let t = 0; t < 400; t++) E.trainBanditStep(env, pol, { group: 8, lr: 0.1, baseline }); return pol.probs()[env.best]; }
  const pNone = run('none'), pMean = run('mean'), pGrpo = run('grpo');
  ok('REINFORCE finds best arm', pNone > 0.7, 'p=' + pNone.toFixed(3));
  ok('GRPO finds best arm', pGrpo > 0.85, 'p=' + pGrpo.toFixed(3));
})();

console.log('\n[3] Countdown-Reach MDP: GRPO trains the policy (pass@1 climbs)');
(function () {
  E.setSeed(7);
  const tr = E.makeRLTrainer(() => E.makeReachEnv('verifiable'), { hidden: 64, group: 16, batch: 10, lr: 0.03, ent: 0.03 });
  const a0 = tr.evalAcc(400);
  for (let s = 0; s < 800; s++) tr.trainStep();
  const aF = tr.evalAcc(800);
  console.log('    greedy pass@1: start=' + a0.toFixed(3) + '  final=' + aF.toFixed(3));
  ok('starts near chance', a0 < 0.4);
  ok('GRPO learns to reach the target (pass@1 high)', aF > 0.8, 'acc=' + aF.toFixed(3));
})();

console.log('\n[4] KL anchoring');
(function () {
  E.setSeed(9);
  const tr = E.makeRLTrainer(() => E.makeCountdownEnv('verifiable'), { hidden: 24, group: 8, batch: 6, lr: 0.05, kl: 0.2 });
  let r; for (let s = 0; s < 40; s++) r = tr.trainStep();
  ok('KL term finite & non-negative', isFinite(r.kl) && r.kl >= -1e-9, 'kl=' + r.kl.toFixed(4));
  // higher beta should keep final KL smaller than tiny beta
  E.setSeed(9); const trLo = E.makeRLTrainer(() => E.makeCountdownEnv('verifiable'), { hidden: 24, group: 8, batch: 6, lr: 0.05, kl: 0.001 });
  let rLo; for (let s = 0; s < 40; s++) rLo = trLo.trainStep();
  ok('stronger KL penalty -> smaller drift from reference', r.kl <= rLo.kl + 0.05, 'klBig=' + r.kl.toFixed(3) + ' klSmall=' + rLo.kl.toFixed(3));
})();

console.log('\n[5] Accumulator MDP: emergent reasoning length');
(function () {
  E.setSeed(31);
  const tr = E.makeRLTrainer(() => E.makeAccumEnv(12, 0.03), { hidden: 32, group: 12, batch: 8, lr: 0.04, ent: 0.02 });
  const a0 = tr.evalAcc(300);
  for (let s = 0; s < 400; s++) tr.trainStep();
  const aF = tr.evalAcc(500);
  // measure correlation of episode length with target on greedy rollouts
  let small = [], big = [];
  E.noGrad(() => {
    for (let i = 0; i < 400; i++) {
      const env = E.makeAccumEnv(12, 0.03); env.reset(); let steps = 0;
      while (true) { const lg = tr.policy.fwd1(env.feat()); let bj = 0, bv = -Infinity; for (let a = 0; a < 4; a++) if (lg[a] > bv) { bv = lg[a]; bj = a; } const r = env.act(bj); steps++; if (r.done || steps > 16) break; }
      (env.t <= 6 ? small : big).push(steps);
    }
  });
  const ms = small.reduce((a, b) => a + b, 0) / small.length, mb = big.reduce((a, b) => a + b, 0) / big.length;
  console.log('    pass@1 start=' + a0.toFixed(3) + ' final=' + aF.toFixed(3) + ' | avg steps small-target=' + ms.toFixed(2) + ' big-target=' + mb.toFixed(2));
  ok('learns to hit target', aF > 0.7, 'acc=' + aF.toFixed(3));
  ok('uses MORE steps on harder (bigger) targets — emergent length', mb > ms + 0.5, 'small=' + ms.toFixed(2) + ' big=' + mb.toFixed(2));
})();

console.log('\n[6] Reward hacking: pay-per-step proxy -> rambling (over-long traces)');
(function () {
  // honest reward (cost per step) vs misspecified proxy that PAYS per step.
  function avgLen(mode, seed) {
    E.setSeed(seed);
    const tr = E.makeRLTrainer(() => E.makeReachEnv(mode), { hidden: 40, group: 14, batch: 8, lr: 0.04, ent: 0.02 });
    for (let s = 0; s < 350; s++) tr.trainStep();
    let tot = 0, n = 400;
    E.noGrad(() => {
      for (let i = 0; i < n; i++) {
        const env = E.makeReachEnv(mode); env.reset(); let steps = 0;
        while (true) { const lg = tr.policy.fwd1(env.feat()); let bj = 0, bv = -Infinity; for (let a = 0; a < 5; a++) if (lg[a] > bv) { bv = lg[a]; bj = a; } const r = env.act(bj); steps++; if (r.done || steps > 16) break; }
        tot += steps;
      }
    });
    return tot / n;
  }
  const honest = avgLen('verifiable', 5), hacked = avgLen('ramble', 5);
  console.log('    avg trace length: honest=' + honest.toFixed(2) + '  pay-per-step=' + hacked.toFixed(2));
  ok('proxy reward inflates trace length (reward hacking)', hacked > honest + 1.0, 'honest=' + honest.toFixed(2) + ' hacked=' + hacked.toFixed(2));
})();

console.log('\n=========================================');
console.log('  RESULT: ' + PASS + ' passed, ' + FAIL + ' failed');
console.log('=========================================\n');
process.exit(FAIL ? 1 : 0);
