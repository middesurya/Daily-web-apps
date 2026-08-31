const RLZ = require('./engine.js');

function line(s) { console.log(s); }
let failures = 0;
function check(name, cond, extra) { line((cond ? 'PASS ' : 'FAIL ') + name + (extra ? '  ' + extra : '')); if (!cond) failures++; }

// 1) Gradient check
line('== 1. GRPO gradient check (analytic vs finite-difference) ==');
const gc = RLZ.gradCheck(5);
for (const c of gc.checks) line(`  W1[${c.idx}] num=${c.numeric.toExponential(4)} ana=${c.analytic.toExponential(4)} rel=${c.rel.toExponential(2)}`);
check('grad check max-rel-error < 1e-4', gc.maxRel < 1e-4, 'maxRel=' + gc.maxRel.toExponential(3));

// 2) GRPO actually learns Countdown-lite (pass@1 climbs on a fixed problem dist)
line('\n== 2. GRPO training convergence ==');
const tr = new RLZ.Trainer({ algo: 'grpo', hidden: 24, seed: 7, lr: 0.03, groupSize: 10, batch: 6, range: 6 });
let first = null, last = null;
for (let i = 0; i < 200; i++) { const m = tr.trainStep(); if (i === 0) first = m.pass1; last = m.pass1; }
// running average of last 20 steps
const tail = tr.log.slice(-20).reduce((a, x) => a + x.pass1, 0) / 20;
line(`  pass@1 first-step=${first.toFixed(3)}  final-step=${last.toFixed(3)}  tail20-avg=${tail.toFixed(3)}`);
check('GRPO reaches >0.6 pass@1 (tail avg)', tail > 0.6, 'tail=' + tail.toFixed(3));
check('GRPO improves over random start', tail > first + 0.2);

// 3) Estimator comparison: stable methods (GRPO/PPO) should learn well; all run
line('\n== 3. Estimator comparison (tail-20 pass@1) ==');
const res3 = {};
for (const algo of ['reinforce', 'reinforce_base', 'ppo', 'grpo', 'drgrpo']) {
  const t = new RLZ.Trainer({ algo, hidden: 24, seed: 7, lr: 0.04, groupSize: 12, batch: 6, range: 6, poolSize: 6 });
  for (let i = 0; i < 240; i++) t.trainStep();
  const ta = t.log.slice(-20).reduce((a, x) => a + x.pass1, 0) / 20;
  res3[algo] = ta;
  line(`  ${algo.padEnd(16)} tail@1=${ta.toFixed(3)}`);
  check(`${algo} produced finite results`, Number.isFinite(ta));
}
check('GRPO learns well (>0.5)', res3.grpo > 0.5, 'grpo=' + res3.grpo.toFixed(3));
check('PPO learns well (>0.5)', res3.ppo > 0.5, 'ppo=' + res3.ppo.toFixed(3));

// 4) Estimator variance: a baseline is a variance-reducing control variate
line('\n== 4. Gradient-estimate variance by estimator (fixed coordinate) ==');
let baseWins = 0;
for (const seed of [3, 7, 11, 1]) {
  const ev = RLZ.estimatorVariance({ seed, M: 40, groupSize: 12 });
  line(`  seed ${seed} solve=${ev._solveRate.toFixed(2)}  reinf=${ev.reinforce.variance.toExponential(2)} +base=${ev.reinforce_base.variance.toExponential(2)} drgrpo=${ev.drgrpo.variance.toExponential(2)} grpo=${ev.grpo.variance.toExponential(2)}`);
  if (ev.reinforce_base.variance < ev.reinforce.variance) baseWins++;
}
check('constant baseline is a variance-reducing control variate (all seeds)', baseWins === 4, baseWins + '/4');

// 5) Reward hacking: buggy verifier -> reward high but true acc lags; robust fixes it
line('\n== 5. Reward hacking demo ==');
const hack = new RLZ.Trainer({ algo: 'grpo', hidden: 24, seed: 2, lr: 0.03, groupSize: 10, batch: 6, range: 6, answerChannel: true, robustVerifier: false });
for (let i = 0; i < 220; i++) hack.trainStep();
const hTailR = hack.log.slice(-20).reduce((a, x) => a + x.reward, 0) / 20;
const hTailT = hack.log.slice(-20).reduce((a, x) => a + x.trueAcc, 0) / 20;
const hTailH = hack.log.slice(-20).reduce((a, x) => a + x.hackRate, 0) / 20;
line(`  BUGGY  reward=${hTailR.toFixed(3)} trueAcc=${hTailT.toFixed(3)} hackRate=${hTailH.toFixed(3)}`);
check('buggy verifier: reward > trueAcc (hacking gap)', hTailR > hTailT + 0.1);
check('buggy verifier: nonzero hack rate', hTailH > 0.1);
const rob = new RLZ.Trainer({ algo: 'grpo', hidden: 24, seed: 2, lr: 0.03, groupSize: 10, batch: 6, range: 6, answerChannel: true, robustVerifier: true });
for (let i = 0; i < 220; i++) rob.trainStep();
const rTailR = rob.log.slice(-20).reduce((a, x) => a + x.reward, 0) / 20;
const rTailT = rob.log.slice(-20).reduce((a, x) => a + x.trueAcc, 0) / 20;
line(`  ROBUST reward=${rTailR.toFixed(3)} trueAcc=${rTailT.toFixed(3)}`);
check('robust verifier: reward ~= trueAcc (no hack gap)', Math.abs(rTailR - rTailT) < 0.12);

// 6) KL leash: higher beta keeps policy closer to reference (lower drift), lower reward
line('\n== 6. KL leash sweep ==');
function runKL(beta) {
  const t = new RLZ.Trainer({ algo: 'grpo', hidden: 24, seed: 9, lr: 0.03, groupSize: 10, batch: 6, range: 6, klCoef: beta });
  for (let i = 0; i < 160; i++) t.trainStep();
  const r = t.log.slice(-20).reduce((a, x) => a + x.reward, 0) / 20;
  const k = t.log.slice(-20).reduce((a, x) => a + Math.abs(x.kl), 0) / 20;
  return { r, k };
}
const klLo = runKL(0.0), klHi = runKL(0.5);
line(`  beta=0.0  reward=${klLo.r.toFixed(3)} kl=${klLo.k.toFixed(4)}`);
line(`  beta=0.5  reward=${klHi.r.toFixed(3)} kl=${klHi.k.toFixed(4)}`);
check('higher KL beta lowers drift (kl)', klHi.k <= klLo.k + 1e-6);

// 7) Determinism
line('\n== 7. Determinism ==');
function seedRun(){ const t=new RLZ.Trainer({algo:'grpo',hidden:16,seed:11,lr:0.03,groupSize:8,batch:4,range:6}); for(let i=0;i<30;i++) t.trainStep(); return t.metrics.reward; }
check('same seed -> same reward', Math.abs(seedRun()-seedRun())<1e-12);

line('\n' + (failures === 0 ? 'ALL TESTS PASSED' : failures + ' TEST(S) FAILED'));
process.exit(failures === 0 ? 0 : 1);
