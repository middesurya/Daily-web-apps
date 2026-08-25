// ============================================================================
// GRPOLab core engine — vanilla Float64 reverse-mode autodiff + RLVR/GRPO.
// This scratch file is node-tested (gradient checks + learning) before being
// embedded into index.html. No dependencies.
// ============================================================================

// ---- deterministic RNG (mulberry32) so runs are reproducible ----------------
function makeRNG(seed) {
  let a = seed >>> 0;
  return function () {
    a |= 0; a = (a + 0x6D2B79F5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}
function gaussian(rng) {
  let u = 0, v = 0;
  while (u === 0) u = rng();
  while (v === 0) v = rng();
  return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * v);
}

// ============================ Tensor autograd ================================
class T {
  constructor(data, shape) {
    this.data = data instanceof Float64Array ? data : Float64Array.from(data);
    this.shape = shape;
    this.grad = new Float64Array(this.data.length);
    this._backward = () => {};
    this._prev = [];
  }
  static zeros(shape) {
    const n = shape.reduce((a, b) => a * b, 1);
    return new T(new Float64Array(n), shape.slice());
  }
  size() { return this.data.length; }
  zeroGrad() { this.grad.fill(0); }
}

// Build topo order and run reverse-mode backprop from a scalar root.
function backward(root) {
  const topo = [], seen = new Set();
  (function build(v) {
    if (seen.has(v)) return;
    seen.add(v);
    for (const p of v._prev) build(p);
    topo.push(v);
  })(root);
  root.grad[0] = 1;
  for (let i = topo.length - 1; i >= 0; i--) topo[i]._backward();
}

// out[n,m] = a[n,k] · b[k,m]
function mm(a, b) {
  const [n, k] = a.shape, [k2, m] = b.shape;
  if (k !== k2) throw new Error(`mm shape ${a.shape} x ${b.shape}`);
  const out = T.zeros([n, m]);
  const A = a.data, B = b.data, O = out.data;
  for (let i = 0; i < n; i++)
    for (let p = 0; p < k; p++) {
      const av = A[i * k + p]; if (av === 0) continue;
      const bo = p * m, oo = i * m;
      for (let j = 0; j < m; j++) O[oo + j] += av * B[bo + j];
    }
  out._prev = [a, b];
  out._backward = () => {
    const dO = out.grad;
    for (let i = 0; i < n; i++)
      for (let p = 0; p < k; p++) {
        let s = 0; const bo = p * m, oo = i * m;
        for (let j = 0; j < m; j++) s += dO[oo + j] * B[bo + j];
        a.grad[i * k + p] += s;
      }
    for (let p = 0; p < k; p++)
      for (let j = 0; j < m; j++) {
        let s = 0;
        for (let i = 0; i < n; i++) s += a.data[i * k + p] * dO[i * m + j];
        b.grad[p * m + j] += s;
      }
  };
  return out;
}

// y[n,m] = x[n,m] + bias[m]  (row broadcast)
function addBias(x, bias) {
  const [n, m] = x.shape;
  const out = T.zeros([n, m]);
  for (let i = 0; i < n; i++)
    for (let j = 0; j < m; j++) out.data[i * m + j] = x.data[i * m + j] + bias.data[j];
  out._prev = [x, bias];
  out._backward = () => {
    for (let i = 0; i < n; i++)
      for (let j = 0; j < m; j++) {
        const g = out.grad[i * m + j];
        x.grad[i * m + j] += g;
        bias.grad[j] += g;
      }
  };
  return out;
}

function tanhT(x) {
  const out = T.zeros(x.shape.slice());
  for (let i = 0; i < x.data.length; i++) out.data[i] = Math.tanh(x.data[i]);
  out._prev = [x];
  out._backward = () => {
    for (let i = 0; i < x.data.length; i++) {
      const y = out.data[i];
      x.grad[i] += out.grad[i] * (1 - y * y);
    }
  };
  return out;
}

// row-wise log-softmax over last dim of x[n,m]
function logSoftmax(x) {
  const [n, m] = x.shape;
  const out = T.zeros([n, m]);
  for (let i = 0; i < n; i++) {
    let mx = -Infinity;
    for (let j = 0; j < m; j++) mx = Math.max(mx, x.data[i * m + j]);
    let s = 0;
    for (let j = 0; j < m; j++) s += Math.exp(x.data[i * m + j] - mx);
    const lse = mx + Math.log(s);
    for (let j = 0; j < m; j++) out.data[i * m + j] = x.data[i * m + j] - lse;
  }
  out._prev = [x];
  out._backward = () => {
    for (let i = 0; i < n; i++) {
      let gsum = 0;
      for (let j = 0; j < m; j++) gsum += out.grad[i * m + j];
      for (let j = 0; j < m; j++) {
        const soft = Math.exp(out.data[i * m + j]);
        x.grad[i * m + j] += out.grad[i * m + j] - soft * gsum;
      }
    }
  };
  return out;
}

// gather lp[i, idx[i]] -> vector [n]
function gatherRows(lp, idx) {
  const [n, m] = lp.shape;
  const out = T.zeros([n]);
  for (let i = 0; i < n; i++) out.data[i] = lp.data[i * m + idx[i]];
  out._prev = [lp];
  out._backward = () => {
    for (let i = 0; i < n; i++) lp.grad[i * m + idx[i]] += out.grad[i];
  };
  return out;
}

// weighted sum: sum_i w[i] * v[i]  (w constant array, v is T[n]) -> scalar
function weightedSum(v, w) {
  const n = v.data.length;
  const out = T.zeros([1]);
  let s = 0;
  for (let i = 0; i < n; i++) s += w[i] * v.data[i];
  out.data[0] = s;
  out._prev = [v];
  out._backward = () => {
    for (let i = 0; i < n; i++) v.grad[i] += out.grad[0] * w[i];
  };
  return out;
}

function meanT(v) {
  const n = v.data.length;
  const out = T.zeros([1]);
  let s = 0; for (let i = 0; i < n; i++) s += v.data[i];
  out.data[0] = s / n;
  out._prev = [v];
  out._backward = () => { for (let i = 0; i < n; i++) v.grad[i] += out.grad[0] / n; };
  return out;
}

function addScaled(a, b, sb) { // a + sb*b  (both T same shape) -> T
  const out = T.zeros(a.shape.slice());
  for (let i = 0; i < a.data.length; i++) out.data[i] = a.data[i] + sb * b.data[i];
  out._prev = [a, b];
  out._backward = () => {
    for (let i = 0; i < a.data.length; i++) { a.grad[i] += out.grad[i]; b.grad[i] += sb * out.grad[i]; }
  };
  return out;
}

// entropy per row of a log-prob tensor lp[n,m] -> vector[n]; H = -sum p*lp
function rowEntropy(lp) {
  const [n, m] = lp.shape;
  const out = T.zeros([n]);
  for (let i = 0; i < n; i++) {
    let h = 0;
    for (let j = 0; j < m; j++) { const p = Math.exp(lp.data[i * m + j]); h += -p * lp.data[i * m + j]; }
    out.data[i] = h;
  }
  out._prev = [lp];
  out._backward = () => {
    // dH/dlp_j = -p_j*(1+lp_j) + p_j*sum_k p_k*(1+lp_k)   [through p=exp(lp)]
    for (let i = 0; i < n; i++) {
      let acc = 0;
      for (let j = 0; j < m; j++) { const p = Math.exp(lp.data[i * m + j]); acc += p * (1 + lp.data[i * m + j]); }
      for (let j = 0; j < m; j++) {
        const p = Math.exp(lp.data[i * m + j]);
        out.grad ? 0 : 0;
        lp.grad[i * m + j] += out.grad[i] * (-p * (1 + lp.data[i * m + j]) + p * acc);
      }
    }
  };
  return out;
}

// KL( p_cur || p_ref ) per row given current logprobs lp[n,m] and constant ref logprobs lpRef[n,m]
function rowKL(lp, lpRef) {
  const [n, m] = lp.shape;
  const out = T.zeros([n]);
  for (let i = 0; i < n; i++) {
    let kl = 0;
    for (let j = 0; j < m; j++) { const p = Math.exp(lp.data[i * m + j]); kl += p * (lp.data[i * m + j] - lpRef[i * m + j]); }
    out.data[i] = kl;
  }
  out._prev = [lp];
  out._backward = () => {
    // d/dlp_j sum_k p_k (lp_k - r_k), p=exp(lp): = p_j(lp_j - r_j) + p_j - p_j*sum_k p_k(lp_k-r_k+... )
    // exact: dKL/dlp_j = p_j*(lp_j - r_j + 1) - p_j*S, S=sum_k p_k*(lp_k - r_k + 1)... derive carefully:
    // KL=sum p_k(lp_k-r_k); dp_k/dlp_j = p_k(δ_kj - p_j).
    // dKL/dlp_j = sum_k [dp_k(lp_k-r_k) + p_k dlp_k] = sum_k p_k(δ_kj-p_j)(lp_k-r_k) + p_j
    //           = p_j(lp_j-r_j) - p_j*sum_k p_k(lp_k-r_k) + p_j
    for (let i = 0; i < n; i++) {
      let S = 0;
      for (let j = 0; j < m; j++) { const p = Math.exp(lp.data[i * m + j]); S += p * (lp.data[i * m + j] - lpRef[i * m + j]); }
      for (let j = 0; j < m; j++) {
        const p = Math.exp(lp.data[i * m + j]);
        lp.grad[i * m + j] += out.grad[i] * (p * (lp.data[i * m + j] - lpRef[i * m + j]) - p * S + p);
      }
    }
  };
  return out;
}

// ============================ Policy (MLP) ==================================
// State features -> hidden(tanh) -> logits over A actions.
// Feature layout is defined by the task (see Task below).
class Policy {
  constructor(nFeat, nHidden, nAct, rng) {
    this.nFeat = nFeat; this.nHidden = nHidden; this.nAct = nAct;
    const s1 = Math.sqrt(2 / nFeat), s2 = Math.sqrt(1 / nHidden);
    this.W1 = T.zeros([nFeat, nHidden]);
    this.b1 = T.zeros([nHidden]);
    this.W2 = T.zeros([nHidden, nAct]);
    this.b2 = T.zeros([nAct]);
    for (let i = 0; i < this.W1.data.length; i++) this.W1.data[i] = gaussian(rng) * s1;
    for (let i = 0; i < this.W2.data.length; i++) this.W2.data[i] = gaussian(rng) * s2;
    this.params = [this.W1, this.b1, this.W2, this.b2];
  }
  // X: T[n, nFeat] -> logSoftmax lp T[n, nAct]  (also returns logits)
  forward(X) {
    const h = tanhT(addBias(mm(X, this.W1), this.b1));
    const logits = addBias(mm(h, this.W2), this.b2);
    const lp = logSoftmax(logits);
    return { lp, logits };
  }
  // pure numeric forward (no graph) for fast sampling
  logprobsRaw(feat) { // feat: Float64Array[nFeat] -> Float64Array[nAct] logprobs
    const H = this.nHidden, A = this.nAct, F = this.nFeat;
    const h = new Float64Array(H);
    for (let j = 0; j < H; j++) {
      let s = this.b1.data[j];
      for (let i = 0; i < F; i++) s += feat[i] * this.W1.data[i * H + j];
      h[j] = Math.tanh(s);
    }
    const logits = new Float64Array(A);
    for (let a = 0; a < A; a++) {
      let s = this.b2.data[a];
      for (let j = 0; j < H; j++) s += h[j] * this.W2.data[j * A + a];
      logits[a] = s;
    }
    let mx = -Infinity; for (let a = 0; a < A; a++) mx = Math.max(mx, logits[a]);
    let se = 0; for (let a = 0; a < A; a++) se += Math.exp(logits[a] - mx);
    const lse = mx + Math.log(se);
    const lp = new Float64Array(A);
    for (let a = 0; a < A; a++) lp[a] = logits[a] - lse;
    return lp;
  }
  snapshot() { // deep copy of params (for reference policy)
    const c = { W1: this.W1.data.slice(), b1: this.b1.data.slice(), W2: this.W2.data.slice(), b2: this.b2.data.slice() };
    return c;
  }
}

// Adam optimizer over a param list
class Adam {
  constructor(params, lr = 0.02, b1 = 0.9, b2 = 0.999, eps = 1e-8) {
    this.params = params; this.lr = lr; this.b1 = b1; this.b2 = b2; this.eps = eps; this.t = 0;
    this.m = params.map(p => new Float64Array(p.data.length));
    this.v = params.map(p => new Float64Array(p.data.length));
  }
  step() {
    this.t++;
    const { b1, b2, eps, lr } = this;
    const bc1 = 1 - Math.pow(b1, this.t), bc2 = 1 - Math.pow(b2, this.t);
    for (let k = 0; k < this.params.length; k++) {
      const p = this.params[k], m = this.m[k], v = this.v[k];
      for (let i = 0; i < p.data.length; i++) {
        const g = p.grad[i];
        m[i] = b1 * m[i] + (1 - b1) * g;
        v[i] = b2 * v[i] + (1 - b2) * g * g;
        const mh = m[i] / bc1, vh = v[i] / bc2;
        p.data[i] -= lr * mh / (Math.sqrt(vh) + eps);
      }
    }
  }
  zeroGrad() { for (const p of this.params) p.grad.fill(0); }
}

// ============================ Task: sum-to-target ============================
// Emit L digits (each 0..9) whose sum equals target T. Verifiable reward.
// State features for step t: [ target one-hot (Tmax+1), position one-hot (L),
//                              runningSum one-hot (Tmax+1) ]  (nact=10 digits)
class SumTask {
  constructor(L = 2, digitMax = 9) {
    this.L = L; this.digitMax = digitMax;
    this.Tmax = L * digitMax;               // max achievable sum
    this.nAct = digitMax + 1;               // digits 0..digitMax
    this.nFeat = (this.Tmax + 1) + L + (this.Tmax + 1);
  }
  feat(target, pos, runningSum) {
    const f = new Float64Array(this.nFeat);
    f[target] = 1;
    f[(this.Tmax + 1) + pos] = 1;
    f[(this.Tmax + 1) + this.L + runningSum] = 1;
    return f;
  }
  // reward: 1 if sum==target else shaped in [0,1) by closeness (for a denser signal option)
  reward(target, digits, shaped = false) {
    const s = digits.reduce((a, b) => a + b, 0);
    if (s === target) return 1;
    if (!shaped) return 0;
    return Math.max(0, 1 - Math.abs(s - target) / this.Tmax) * 0.5; // partial credit, capped < 1
  }
}

// ============================ GRPO rollouts =================================
// Sample G completions for a prompt (target) from the current policy.
function rollout(policy, task, target, G, rng, temp = 1.0) {
  const comps = [];
  for (let g = 0; g < G; g++) {
    const digits = [], states = [];
    let run = 0;
    for (let pos = 0; pos < task.L; pos++) {
      const f = task.feat(target, pos, run);
      const lp = policy.logprobsRaw(f);
      // sample with temperature
      const probs = new Float64Array(task.nAct);
      let z = 0;
      for (let a = 0; a < task.nAct; a++) { probs[a] = Math.exp(lp[a] / temp); z += probs[a]; }
      let r = rng() * z, a = 0;
      for (; a < task.nAct - 1; a++) { r -= probs[a]; if (r <= 0) break; }
      digits.push(a);
      states.push({ feat: f, action: a });
      run += a;
      if (run > task.Tmax) run = task.Tmax;
    }
    comps.push({ digits, states, reward: task.reward(target, digits) });
  }
  return comps;
}

// group-relative advantage (GRPO): (r - mean)/(std+eps), normalized within group
function grpoAdvantages(rewards, normStd = true) {
  const n = rewards.length;
  const mean = rewards.reduce((a, b) => a + b, 0) / n;
  let varr = 0; for (const r of rewards) varr += (r - mean) * (r - mean); varr /= n;
  const std = Math.sqrt(varr);
  return rewards.map(r => normStd ? (r - mean) / (std + 1e-4) : (r - mean));
}

module.exports = {
  makeRNG, gaussian, T, backward, mm, addBias, tanhT, logSoftmax, gatherRows,
  weightedSum, meanT, addScaled, rowEntropy, rowKL, Policy, Adam, SumTask,
  rollout, grpoAdvantages,
};
