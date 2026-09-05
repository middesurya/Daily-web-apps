// Convergence test: SFT cold-start then GRPO on the Arithmetic env.
const E = require('./engine.js');
const { makeRNG, GPT, ArithmeticEnv, CountdownEnv, Adam, grpoStep, sftStep, evaluate } = E;

const which = process.argv[2] || 'arithmetic';
const env = which === 'countdown' ? CountdownEnv({ nNumbers: 3 }) : ArithmeticEnv({ maxDigit: 9 });
const rng = makeRNG(42);
const cfg = {
  vocab: env.tk.size, dModel: 48, nLayer: 2, nHead: 4, maxLen: 24,
};
const model = new GPT(cfg, makeRNG(1));
console.log('env', env.name, 'vocab', env.tk.size, 'params', model.paramCount());

const trainCfg = {
  nPrompts: 8, groupSize: 8, temp: 1.0, klCoef: 0.02, clipEps: 0.2, entCoef: 0.005,
  innerEpochs: 1, gradClip: 1.0, lengthNorm: false, klMode: 'k3',
};

function evalNow(tag) {
  const ev = evaluate(model, env, 200, 0.7, 12345);
  console.log(tag, 'acc', (ev.accuracy * 100).toFixed(1) + '%', 'fmt', (ev.formatRate * 100).toFixed(1) + '%');
  return ev.accuracy;
}

console.time('total');
evalNow('init  ');

// --- SFT cold-start ---
const sftOpt = new Adam(model.params(), 3e-3);
for (let i = 0; i < 60; i++) { const r = sftStep(model, sftOpt, env, trainCfg, rng); if (i % 20 === 0) console.log('sft', i, 'loss', r.loss.toFixed(3)); }
const accAfterSFT = evalNow('sft   ');

// --- GRPO ---
const refModel = model.snapshot();
const opt = new Adam(model.params(), 1e-3);
const NSTEPS = which === 'countdown' ? 120 : 80;
for (let step = 0; step < NSTEPS; step++) {
  const d = grpoStep(model, refModel, opt, env, trainCfg, rng);
  if (step % 10 === 0 || step === NSTEPS - 1)
    console.log('grpo', String(step).padStart(3), 'R', d.meanReward.toFixed(3), 'acc', (d.accuracy * 100).toFixed(1) + '%',
      'fmt', d.meanFormat.toFixed(2), 'len', d.meanLen.toFixed(1), 'KL', d.kl.toFixed(3), 'H', d.entropy.toFixed(2), 'clip', (d.clipFrac * 100).toFixed(0) + '%');
}
const accFinal = evalNow('final ');
console.timeEnd('total');
console.log('\nRESULT: init<sft<final ?  sft', (accAfterSFT * 100).toFixed(1), '-> final', (accFinal * 100).toFixed(1));
console.log(accFinal > accAfterSFT + 0.03 || accFinal > 0.6 ? 'TRAIN PASS (GRPO improved)' : 'TRAIN WEAK');
