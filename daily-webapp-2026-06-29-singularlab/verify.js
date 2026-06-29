// Offline verification of the SLT core math before porting into index.html.
// 1) Monte-Carlo volume scaling V(eps) ~ eps^lambda  -> extract RLCT lambda.
// 2) SGLD-based Local Learning Coefficient (LLC) estimator (Lau-Murfet-Wei / devinterp).
// Canonical losses with KNOWN real log canonical thresholds (RLCTs):
//   regular bowl   L=w1^2+w2^2            lambda=1,   m=1
//   line valley    L=w1^2                 lambda=1/2, m=1
//   normal crossing L=(w1*w2)^2           lambda=1/2, m=2
//   quartic well   L=(w1^2+w2^2)^2        lambda=1/2, m=1

function gaussian() { // Box-Muller
  let u = 0, v = 0;
  while (u === 0) u = Math.random();
  while (v === 0) v = Math.random();
  return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * v);
}

const LOSSES = {
  regular:  { f: (w) => w[0]*w[0] + w[1]*w[1],
              g: (w) => [2*w[0], 2*w[1]],                       lambda: 1.0 },
  line:     { f: (w) => w[0]*w[0],
              g: (w) => [2*w[0], 0],                            lambda: 0.5 },
  crossing: { f: (w) => (w[0]*w[1])*(w[0]*w[1]),
              g: (w) => [2*w[0]*w[1]*w[1], 2*w[1]*w[0]*w[0]],   lambda: 0.5 },
  quartic:  { f: (w) => { const r2 = w[0]*w[0]+w[1]*w[1]; return r2*r2; },
              g: (w) => { const r2 = w[0]*w[0]+w[1]*w[1]; return [4*r2*w[0], 4*r2*w[1]]; }, lambda: 0.5 },
};

// ---- (1) Volume scaling: fit log V(eps) = lambda*log(eps) + c over small eps ----
function volumeScaling(name, box = 1.0, N = 4_000_000) {
  const L = LOSSES[name].f;
  const eps = [0.02, 0.01, 0.005, 0.0025, 0.00125];
  const counts = eps.map(() => 0);
  for (let i = 0; i < N; i++) {
    const w = [(Math.random()*2-1)*box, (Math.random()*2-1)*box];
    const v = L(w);
    for (let k = 0; k < eps.length; k++) if (v < eps[k]) counts[k]++;
  }
  // linear regression of log(count) on log(eps)
  const xs = eps.map(e => Math.log(e));
  const ys = counts.map(c => Math.log(c / N));
  const mx = xs.reduce((a,b)=>a+b)/xs.length, my = ys.reduce((a,b)=>a+b)/ys.length;
  let num=0, den=0;
  for (let i=0;i<xs.length;i++){ num += (xs[i]-mx)*(ys[i]-my); den += (xs[i]-mx)**2; }
  return num/den; // slope ~ lambda
}

// ---- (2) SGLD LLC estimator ----
// Posterior ~ exp(-n*beta*L(w) - gamma/2 |w-w*|^2). SGLD step:
//   dw = -(eps/2)[ n*beta*gradL(w) + gamma*(w-w*) ] + sqrt(eps)*N(0,I)
// LLC: lambda_hat = n*beta*( mean_t L(w_t) - L(w*) )
function estimateLLC(name, { n = 5000, eps = 5e-5, gamma = 1.0, steps = 60000, burn = 10000 } = {}) {
  const L = LOSSES[name].f, G = LOSSES[name].g;
  const beta = 1 / Math.log(n);
  const wStar = [0, 0];
  const Lstar = L(wStar);
  let w = [wStar[0], wStar[1]];
  let acc = 0, cnt = 0;
  for (let t = 0; t < steps; t++) {
    const g = G(w);
    for (let d = 0; d < 2; d++) {
      const drift = -(eps/2) * (n * beta * g[d] + gamma * (w[d] - wStar[d]));
      w[d] += drift + Math.sqrt(eps) * gaussian();
    }
    if (t >= burn) { acc += L(w); cnt++; }
  }
  return n * beta * (acc / cnt - Lstar);
}

console.log('=== (1) Volume-scaling RLCT (slope of log V vs log eps) ===');
for (const name of Object.keys(LOSSES)) {
  const slope = volumeScaling(name);
  console.log(`${name.padEnd(9)} measured lambda=${slope.toFixed(3)}  expected=${LOSSES[name].lambda}`);
}

console.log('\n=== (2) SGLD LLC estimate ===');
for (const name of Object.keys(LOSSES)) {
  const vals = [];
  for (let r = 0; r < 5; r++) vals.push(estimateLLC(name));
  const m = vals.reduce((a,b)=>a+b)/vals.length;
  const sd = Math.sqrt(vals.reduce((a,b)=>a+(b-m)**2,0)/vals.length);
  console.log(`${name.padEnd(9)} LLC=${m.toFixed(3)} +/- ${sd.toFixed(3)}  expected=${LOSSES[name].lambda}`);
}
