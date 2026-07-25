const fs = require('fs');
const E = require('./engine.js');
const { makeRNG, PFN, Adam, gpPosterior, sampleGP, col, metaStep } = E;

const cfg = {
  d: 64, nLayers: 3, nHeads: 4, batch: 16,
  nCtxMin: 3, nCtxMax: 20, nTgt: 16,
  ellFixed: 0.8, sf2: 1.0, noise: 0.05, seed: 7
};
const pfn = new PFN(cfg);
const lr0 = 3e-3, lrMin = 3e-4;
const opt = new Adam(pfn.params(), lr0);
const rng = makeRNG(2025);
const STEPS = parseInt(process.env.STEPS || '2600', 10);
const t0 = Date.now();
let ema = 0;
for (let s = 0; s < STEPS; s++) {
  const frac = s / STEPS;
  opt.lr = lrMin + 0.5 * (lr0 - lrMin) * (1 + Math.cos(Math.PI * frac)); // cosine decay
  const loss = metaStep(pfn, opt, rng, cfg);
  ema = s === 0 ? loss : 0.98 * ema + 0.02 * loss;
  if (s % 200 === 0 || s === STEPS - 1) console.log(`step ${s}  NLL ${loss.toFixed(4)}  ema ${ema.toFixed(4)}  lr ${opt.lr.toExponential(2)}  ${((Date.now()-t0)/1000).toFixed(0)}s`);
}

function pearson(a, b) {
  const n = a.length; let ma = 0, mb = 0; for (let i = 0; i < n; i++) { ma += a[i]; mb += b[i]; } ma /= n; mb /= n;
  let num = 0, da = 0, db = 0;
  for (let i = 0; i < n; i++) { const x = a[i] - ma, y = b[i] - mb; num += x * y; da += x * x; db += y * y; }
  return num / (Math.sqrt(da * db) + 1e-12);
}

const evalRng = makeRNG(99);
let corrSum = 0, rmseSum = 0, varCorrSum = 0, K = 30;
const grid = []; for (let i = 0; i < 60; i++) grid.push(-3 + 6 * i / 59);
for (let k = 0; k < K; k++) {
  const nc = 5 + Math.floor(evalRng() * 8);
  const xs = []; for (let i = 0; i < nc; i++) xs.push(-3 + 6 * evalRng());
  const { y } = sampleGP(xs, cfg.ellFixed, cfg.sf2, cfg.noise, evalRng);
  const yc = Array.from(y);
  const gp = gpPosterior(xs, yc, grid, cfg.ellFixed, cfg.sf2, cfg.noise);
  const { mean, logvar } = pfn.forward(col(xs), col(yc), col(grid));
  const pm = Array.from(mean.data), pv = Array.from(logvar.data).map(Math.exp);
  corrSum += pearson(pm, Array.from(gp.mean));
  varCorrSum += pearson(pv, Array.from(gp.varr));
  let se = 0; for (let i = 0; i < grid.length; i++) se += (pm[i] - gp.mean[i]) ** 2; rmseSum += Math.sqrt(se / grid.length);
}
console.log(`\nPFN vs exact GP posterior over ${K} fresh tasks:`);
console.log(`  mean-curve Pearson r : ${(corrSum/K).toFixed(3)}`);
console.log(`  variance   Pearson r : ${(varCorrSum/K).toFixed(3)}`);
console.log(`  mean RMSE            : ${(rmseSum/K).toFixed(3)}`);

const ckpt = E.exportWeights(pfn);
ckpt.meta = { ell: cfg.ellFixed, sf2: cfg.sf2, noise: cfg.noise,
  meanPearson: +(corrSum/K).toFixed(3), varPearson: +(varCorrSum/K).toFixed(3), rmse: +(rmseSum/K).toFixed(3), steps: STEPS };
fs.writeFileSync('checkpoint.json', JSON.stringify(ckpt));
console.log(`\ncheckpoint.json written: ${(JSON.stringify(ckpt).length/1024).toFixed(1)} KB`);
