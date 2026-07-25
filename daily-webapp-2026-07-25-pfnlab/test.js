const E = require('./engine.js');
const { makeRNG, T, backward, matmul, gaussianNLL, PFN, Adam, gpPosterior, sampleGP, col, metaStep, gelu, softmaxRows, layerNorm } = E;

// ---- 1. numeric gradient check on a small composite graph ----
function gradCheck() {
  const rng = makeRNG(7);
  const a = T.randn(3, 4, rng), b = T.randn(4, 2, rng), g = T.randn(1, 2, rng), bias = T.randn(1,2,rng);
  const y = T.from([[0.3, -0.2], [1.1, 0.4], [-0.7, 0.9]]);
  const yv = col([0.1, -0.3, 0.5]);
  function fwd() {
    const h = gelu(E.addBias(matmul(a, b), bias));
    const sm = softmaxRows(h);
    const mean = E.sliceCols(sm, 0, 1), lv = E.sliceCols(sm, 1, 2);
    return gaussianNLL(mean, lv, yv);
  }
  const loss = fwd(); backward(loss);
  let maxErr = 0;
  for (const p of [a, b, bias]) {
    for (let i = 0; i < p.data.length; i++) {
      const orig = p.data[i], eps = 1e-5;
      p.data[i] = orig + eps; const lp = fwd().data[0];
      p.data[i] = orig - eps; const lm = fwd().data[0];
      p.data[i] = orig;
      const num = (lp - lm) / (2 * eps);
      maxErr = Math.max(maxErr, Math.abs(num - p.grad[i]));
    }
  }
  console.log('grad-check max abs error:', maxErr.toExponential(3), maxErr < 1e-4 ? 'PASS' : 'FAIL');
  return maxErr < 1e-4;
}

// ---- 2. GP posterior sanity: at a context point, posterior mean ~ y, var ~ noise ----
function gpCheck() {
  const xc = [-2, -0.5, 1.2], yc = [0.4, -0.8, 0.6];
  const { mean, varr } = gpPosterior(xc, yc, xc, 0.8, 1.0, 0.02);
  let ok = true;
  for (let i = 0; i < xc.length; i++) { if (Math.abs(mean[i] - yc[i]) > 0.1) ok = false; }
  console.log('GP posterior at context pts — mean err:', mean.map((m,i)=>+(m-yc[i]).toFixed(3)), 'var:', Array.from(varr).map(v=>+v.toFixed(3)), ok?'PASS':'FAIL');
  return ok;
}

// ---- 3. Meta-train PFN, then compare to exact GP posterior on fresh tasks ----
function trainAndVerify() {
  const cfg = {
    d: 48, nLayers: 2, nHeads: 2, batch: 8,
    nCtxMin: 4, nCtxMax: 14, nTgt: 12,
    ellFixed: 0.8, sf2: 1.0, noise: 0.05, seed: 123
  };
  const pfn = new PFN(cfg);
  const opt = new Adam(pfn.params(), 2.5e-3);
  const rng = makeRNG(2024);
  const t0 = Date.now();
  const STEPS = 900;
  for (let s = 0; s < STEPS; s++) {
    const loss = metaStep(pfn, opt, rng, cfg);
    if (s % 100 === 0 || s === STEPS - 1) console.log(`  step ${s}  NLL ${loss.toFixed(4)}  (${((Date.now()-t0)/1000).toFixed(1)}s)`);
  }
  // evaluate: for several fresh tasks, correlation between PFN mean & GP mean over a dense grid
  const evalRng = makeRNG(99);
  let corrSum = 0, rmseSum = 0, varCorrSum = 0, K = 12;
  const grid = []; for (let i = 0; i < 60; i++) grid.push(-3 + 6 * i / 59);
  for (let k = 0; k < K; k++) {
    // fresh context from same prior
    const nc = 6 + Math.floor(evalRng() * 6);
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
  const pass = corrSum/K > 0.9 && rmseSum/K < 0.35;
  console.log('  verdict:', pass ? 'PASS (PFN approximates Bayesian GP posterior)' : 'WEAK');
  // export weights size
  const w = E.exportWeights(pfn);
  const bytes = JSON.stringify(w).length;
  console.log(`  checkpoint size: ${(bytes/1024).toFixed(1)} KB`);
  return { pass, pfn, cfg };
}

function pearson(a, b) {
  const n = a.length; let ma = 0, mb = 0; for (let i = 0; i < n; i++) { ma += a[i]; mb += b[i]; } ma /= n; mb /= n;
  let num = 0, da = 0, db = 0;
  for (let i = 0; i < n; i++) { const x = a[i] - ma, y = b[i] - mb; num += x * y; da += x * x; db += y * y; }
  return num / (Math.sqrt(da * db) + 1e-12);
}

console.log('=== PFNLab engine verification ===');
gradCheck();
gpCheck();
trainAndVerify();
