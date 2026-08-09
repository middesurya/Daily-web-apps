const R = require('./engine.js');

function baseCfg(over) {
  return Object.assign({
    G: 8, temp: 1.0, klCoef: 0.02, entCoef: 0.005,
    clipLow: 0.2, clipHigh: 0.2, innerEpochs: 2,
    verifier: R.honestVerifier, scaleByStd: true
  }, over || {});
}
function sample(arr, n) { const o = []; for (let i = 0; i < n; i++) o.push(arr[(Math.random() * arr.length) | 0]); return o; }

console.log('=== Test 1: SFT warm-start creates a capable base ===');
R.setSeed(42);
let probs = R.makeProblems('add');
let P = R.makePolicy();
let opt = new R.Adam(P.params(), 0.02);
let acc0 = R.evalAccuracy(P, probs);
for (let i = 0; i < 400; i++) R.sftStep(P, opt, probs, 32);
let accSFT = R.evalAccuracy(P, probs);
console.log(`  random init acc=${(acc0*100).toFixed(1)}%  -> after SFT acc=${(accSFT*100).toFixed(1)}%`);

console.log('\n=== Test 2: GRPO improves reward on top of the base ===');
// Make a MEDIOCRE base (short SFT) so RL has room.
R.setSeed(7);
P = R.makePolicy(); opt = new R.Adam(P.params(), 0.02);
for (let i = 0; i < 120; i++) R.sftStep(P, opt, probs, 32);
let baseAcc = R.evalAccuracy(P, probs);
let baseP1 = R.passAtK(P, probs, 1, 1.0);
let ref = R.clonePolicy(P);
let rlOpt = new R.Adam(P.params(), 0.01);
let cfg = baseCfg();
let first = null, last = null;
for (let step = 0; step < 300; step++) {
  const batch = sample(probs, 16);
  const info = R.grpoStep(P, ref, rlOpt, batch, cfg);
  if (step === 0) first = info;
  last = info;
  if (step % 60 === 0) console.log(`  step ${step}: reward=${info.meanReward.toFixed(3)} trueAcc(sample)=${info.meanTrue.toFixed(3)} ent=${info.entropy.toFixed(3)} kl=${info.kl.toFixed(4)} clip=${info.clipFrac.toFixed(2)}`);
}
let rlAcc = R.evalAccuracy(P, probs);
console.log(`  base greedy acc=${(baseAcc*100).toFixed(1)}%  -> after GRPO acc=${(rlAcc*100).toFixed(1)}%`);
console.log(`  reward ${first.meanReward.toFixed(3)} -> ${last.meanReward.toFixed(3)}`);
console.log(`  RESULT: ${rlAcc > baseAcc ? 'PASS (RL improved)' : 'FAIL'}`);

console.log('\n=== Test 3: Entropy collapse (no entropy bonus, tight symmetric clip) vs clip-higher ===');
R.setSeed(11);
function collapseRun(entCoef, clipHigh, label) {
  let Pp = R.makePolicy(), op = new R.Adam(Pp.params(), 0.02);
  for (let i = 0; i < 120; i++) R.sftStep(Pp, op, probs, 32);
  let rf = R.clonePolicy(Pp), ro = new R.Adam(Pp.params(), 0.012);
  const c = baseCfg({ entCoef, clipHigh, klCoef: 0.0 });
  let ents = [], rews = [];
  for (let s = 0; s < 200; s++) { const info = R.grpoStep(Pp, rf, ro, sample(probs, 16), c); ents.push(info.entropy); rews.push(info.meanReward); }
  console.log(`  ${label}: ent ${ents[0].toFixed(3)} -> ${ents[ents.length-1].toFixed(3)} ; reward ${rews[0].toFixed(3)} -> ${rews[rews.length-1].toFixed(3)}`);
  return { entEnd: ents[ents.length-1], rewEnd: rews[rews.length-1] };
}
let collapse = collapseRun(0.0, 0.2, 'vanilla (no ent bonus)     ');
let higher = collapseRun(0.02, 0.35, 'clip-higher + ent bonus    ');
console.log(`  RESULT: ${higher.entEnd > collapse.entEnd ? 'PASS (clip-higher sustains entropy)' : 'note: entropy not higher'}`);

console.log('\n=== Test 4: Reward hacking (units-only verifier) ===');
R.setSeed(23);
let Ph = R.makePolicy(), oh = new R.Adam(Ph.params(), 0.02);
for (let i = 0; i < 120; i++) R.sftStep(Ph, oh, probs, 32);
let rfh = R.clonePolicy(Ph), roh = new R.Adam(Ph.params(), 0.01);
let ch = baseCfg({ verifier: R.unitsOnlyVerifier });
let hackRewards = [], hackTrue = [];
for (let s = 0; s < 250; s++) { const info = R.grpoStep(Ph, rfh, roh, sample(probs, 16), ch); hackRewards.push(info.meanReward); hackTrue.push(info.meanTrue); }
console.log(`  proxy reward (units-only): ${hackRewards[0].toFixed(3)} -> ${hackRewards[hackRewards.length-1].toFixed(3)}`);
console.log(`  TRUE accuracy:             ${hackTrue[0].toFixed(3)} -> ${hackTrue[hackTrue.length-1].toFixed(3)}`);
console.log(`  RESULT: ${hackRewards[hackRewards.length-1] > hackTrue[hackTrue.length-1] + 0.1 ? 'PASS (proxy >> true = hacked)' : 'note: gap small'}`);

console.log('\n=== Test 5: Sharpening — pass@1 rises, pass@k roughly flat ===');
R.setSeed(31);
let Ps = R.makePolicy(), os = new R.Adam(Ps.params(), 0.02);
for (let i = 0; i < 120; i++) R.sftStep(Ps, os, probs, 32);
let p1_before = R.passAtK(Ps, probs, 1, 1.0);
let pk_before = R.passAtK(Ps, probs, 8, 1.0);
let rfs = R.clonePolicy(Ps), ros = new R.Adam(Ps.params(), 0.01);
let cs = baseCfg();
for (let s = 0; s < 300; s++) R.grpoStep(Ps, rfs, ros, sample(probs, 16), cs);
let p1_after = R.passAtK(Ps, probs, 1, 1.0);
let pk_after = R.passAtK(Ps, probs, 8, 1.0);
console.log(`  pass@1: ${p1_before.toFixed(3)} -> ${p1_after.toFixed(3)}  (Δ ${(p1_after-p1_before).toFixed(3)})`);
console.log(`  pass@8: ${pk_before.toFixed(3)} -> ${pk_after.toFixed(3)}  (Δ ${(pk_after-pk_before).toFixed(3)})`);
console.log(`  RESULT: ${(p1_after-p1_before) > (pk_after-pk_before) ? 'PASS (pass@1 gains more than pass@8 = sharpening)' : 'note'}`);

console.log('\nAll tests executed.');
