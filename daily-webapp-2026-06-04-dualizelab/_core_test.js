// Standalone numerical core for verification in Node.
// Mirrors the math that will live in index.html.

// ---------- dense matrix helpers (flat Float64Array, row-major) ----------
function mat(r, c, fill = 0) { const m = new Float64Array(r * c); if (fill) m.fill(fill); m.r = r; m.c = c; return m; }
function fromRows(rows) { const r = rows.length, c = rows[0].length; const m = mat(r, c); for (let i = 0; i < r; i++) for (let j = 0; j < c; j++) m[i * c + j] = rows[i][j]; return m; }
function matmul(A, B) { const r = A.r, k = A.c, c = B.c; const O = mat(r, c); for (let i = 0; i < r; i++) for (let p = 0; p < k; p++) { const a = A[i * k + p]; if (a === 0) continue; for (let j = 0; j < c; j++) O[i * c + j] += a * B[p * c + j]; } return O; }
function transpose(A) { const r = A.r, c = A.c; const O = mat(c, r); for (let i = 0; i < r; i++) for (let j = 0; j < c; j++) O[j * r + i] = A[i * c + j]; return O; }
function addScaled(A, B, s) { const O = mat(A.r, A.c); for (let i = 0; i < A.length; i++) O[i] = A[i] + s * B[i]; return O; }
function scale(A, s) { const O = mat(A.r, A.c); for (let i = 0; i < A.length; i++) O[i] = A[i] * s; return O; }
function fro(A) { let s = 0; for (let i = 0; i < A.length; i++) s += A[i] * A[i]; return Math.sqrt(s); }

// ---------- Jacobi eigendecomposition for symmetric matrices ----------
// Returns {vals:[], vecs: columns as matrix V (n x n)} for symmetric S (n x n).
function jacobiSym(S0) {
  const n = S0.r; const S = mat(n, n); S.set(S0);
  const V = mat(n, n); for (let i = 0; i < n; i++) V[i * n + i] = 1;
  for (let sweep = 0; sweep < 100; sweep++) {
    let off = 0; for (let p = 0; p < n; p++) for (let q = p + 1; q < n; q++) off += S[p * n + q] * S[p * n + q];
    if (off < 1e-20) break;
    for (let p = 0; p < n; p++) for (let q = p + 1; q < n; q++) {
      const apq = S[p * n + q]; if (Math.abs(apq) < 1e-18) continue;
      const app = S[p * n + p], aqq = S[q * n + q];
      const phi = 0.5 * Math.atan2(2 * apq, aqq - app);
      const c = Math.cos(phi), s = Math.sin(phi);
      for (let i = 0; i < n; i++) {
        const sip = S[i * n + p], siq = S[i * n + q];
        S[i * n + p] = c * sip - s * siq; S[i * n + q] = s * sip + c * siq;
      }
      for (let i = 0; i < n; i++) {
        const spi = S[p * n + i], sqi = S[q * n + i];
        S[p * n + i] = c * spi - s * sqi; S[q * n + i] = s * spi + c * sqi;
      }
      for (let i = 0; i < n; i++) {
        const vip = V[i * n + p], viq = V[i * n + q];
        V[i * n + p] = c * vip - s * viq; V[i * n + q] = s * vip + c * viq;
      }
    }
  }
  const vals = []; for (let i = 0; i < n; i++) vals.push(S[i * n + i]);
  return { vals, V };
}

// Singular values of A via eigenvalues of A^T A (small matrices only).
function singularValues(A) {
  const AtA = matmul(transpose(A), A);
  const { vals } = jacobiSym(AtA);
  return vals.map(v => Math.sqrt(Math.max(0, v))).sort((a, b) => b - a);
}

// ---------- Newton-Schulz orthogonalization (Muon core) ----------
const NS = { a: 3.4445, b: -4.7750, c: 2.0315 };
function newtonSchulz(G, steps = 5) {
  let X = scale(G, 1 / (fro(G) + 1e-7));
  let transposed = false;
  if (X.r > X.c) { X = transpose(X); transposed = true; }
  for (let t = 0; t < steps; t++) {
    const A = matmul(X, transpose(X));          // X Xt
    const B = addScaled(scale(A, NS.b), matmul(A, A), NS.c); // bA + cA^2
    X = addScaled(scale(X, NS.a), matmul(B, X), 1);          // aX + B X
  }
  if (transposed) X = transpose(X);
  return X;
}

// ---------- tiny reverse-mode autodiff over matrices ----------
let TAPE = [];
class T {
  constructor(r, c, data) { this.r = r; this.c = c; this.data = data || mat(r, c); this.grad = mat(r, c); this.bw = null; this.parents = []; }
  static rand(r, c, s = 0.1) { const t = new T(r, c); for (let i = 0; i < r * c; i++) t.data[i] = (Math.random() * 2 - 1) * s; return t; }
}
function rec(t) { TAPE.push(t); return t; }
function mm(a, b) {
  const out = rec(new T(a.r, b.c, matmul(a.data, b.data))); out.parents = [a, b];
  out.bw = () => { // dA = dY Bt ; dB = At dY
    const bt = transpose(b.data), at = transpose(a.data);
    const dA = matmul(out.grad, bt), dB = matmul(at, out.grad);
    for (let i = 0; i < a.data.length; i++) a.grad[i] += dA[i];
    for (let i = 0; i < b.data.length; i++) b.grad[i] += dB[i];
  };
  return out;
}
function addBias(x, bvec) { // x: r×c, bvec: 1×c
  const out = rec(new T(x.r, x.c)); out.parents = [x, bvec];
  for (let i = 0; i < x.r; i++) for (let j = 0; j < x.c; j++) out.data[i * x.c + j] = x.data[i * x.c + j] + bvec.data[j];
  out.bw = () => {
    for (let i = 0; i < x.data.length; i++) x.grad[i] += out.grad[i];
    for (let i = 0; i < x.r; i++) for (let j = 0; j < x.c; j++) bvec.grad[j] += out.grad[i * x.c + j];
  };
  return out;
}
function relu(x) {
  const out = rec(new T(x.r, x.c)); out.parents = [x];
  for (let i = 0; i < x.data.length; i++) out.data[i] = Math.max(0, x.data[i]);
  out.bw = () => { for (let i = 0; i < x.data.length; i++) if (x.data[i] > 0) x.grad[i] += out.grad[i]; };
  return out;
}
function softmaxCE(logits, labels) { // logits r×c, labels int[r]; returns scalar T loss
  const r = logits.r, c = logits.c; const probs = mat(r, c);
  let loss = 0;
  for (let i = 0; i < r; i++) {
    let mx = -Infinity; for (let j = 0; j < c; j++) mx = Math.max(mx, logits.data[i * c + j]);
    let sum = 0; for (let j = 0; j < c; j++) { const e = Math.exp(logits.data[i * c + j] - mx); probs[i * c + j] = e; sum += e; }
    for (let j = 0; j < c; j++) probs[i * c + j] /= sum;
    loss += -Math.log(probs[i * c + labels[i]] + 1e-12);
  }
  loss /= r;
  const out = rec(new T(1, 1)); out.data[0] = loss; out.parents = [logits];
  out.bw = () => {
    for (let i = 0; i < r; i++) for (let j = 0; j < c; j++) {
      logits.grad[i * c + j] += (probs[i * c + j] - (labels[i] === j ? 1 : 0)) / r * out.grad[0];
    }
  };
  return out;
}
function backward(loss) { loss.grad[0] = 1; for (let i = TAPE.length - 1; i >= 0; i--) if (TAPE[i].bw) TAPE[i].bw(); }
function newTape() { TAPE = []; }

// ===================== TESTS =====================
function approx(a, b, tol = 1e-4) { return Math.abs(a - b) <= tol; }
let pass = 0, fail = 0;
function check(name, cond, extra = '') { if (cond) { pass++; console.log('  ok  ', name, extra); } else { fail++; console.log('  FAIL', name, extra); } }

console.log('\n[1] Newton-Schulz drives singular values -> 1');
{
  // deliberately ill-conditioned: one huge direction, one tiny one
  const A = fromRows([[8, 0.1, 0], [0.1, 0.05, 0.02], [0, 0.03, 0.6], [0.2, 0, 3]]);
  const before = singularValues(A);
  const O = newtonSchulz(A, 5);
  const after = singularValues(O);
  const spreadBefore = before[0] / before[before.length - 1];
  const spreadAfter = after[0] / after[after.length - 1];
  console.log('   sv before:', before.map(x => x.toFixed(3)).join(', '), '(ratio', spreadBefore.toFixed(2) + ')');
  console.log('   sv after :', after.map(x => x.toFixed(3)).join(', '), '(ratio', spreadAfter.toFixed(2) + ')');
  // Jordan's NS5 lands SVs in ~[0.6,1.4] and collapses the dynamic range.
  check('singular values land in band [0.5,1.5]', after.every(v => v > 0.5 && v < 1.5));
  check('spread (cond number) collapses toward 1', spreadAfter < spreadBefore * 0.4, 'ratio ' + spreadBefore.toFixed(2) + ' -> ' + spreadAfter.toFixed(2));
}

console.log('\n[2] singularValues matches known matrix');
{
  const A = fromRows([[2, 0], [0, 3]]);
  const sv = singularValues(A);
  check('diag sv = [3,2]', approx(sv[0], 3) && approx(sv[1], 2), JSON.stringify(sv));
}

console.log('\n[3] Muon update has unit-ish spectral norm regardless of grad scale');
{
  // momentum buffer big and skewed
  const G = fromRows([[10, 2, -3], [4, 9, 1], [-2, 5, 8], [0, 1, 6]]);
  const upd = newtonSchulz(G, 5);
  const sv = singularValues(upd);
  check('top singular value controlled ~1 (in [0.85,1.2])', sv[0] > 0.85 && sv[0] < 1.2, 'top=' + sv[0].toFixed(3));
}

console.log('\n[4] Autodiff gradient check vs finite differences (MLP loss)');
{
  // tiny net: x(4x2) -> W1(2x3) relu -> W2(3x2) -> softmaxCE
  const X = T.rand(4, 2, 1.0);
  const labels = [0, 1, 1, 0];
  const W1 = T.rand(2, 3, 0.5), b1 = new T(1, 3);
  const W2 = T.rand(3, 2, 0.5), b2 = new T(1, 2);
  function forward() {
    newTape();
    const h = relu(addBias(mm(X, W1), b1));
    const logits = addBias(mm(h, W2), b2);
    return softmaxCE(logits, labels);
  }
  let loss = forward();
  backward(loss);
  // pick a few params in W1 and compare grad to FD
  const eps = 1e-5; let maxErr = 0;
  for (let idx = 0; idx < W1.data.length; idx++) {
    const ana = W1.grad[idx];
    const old = W1.data[idx];
    W1.data[idx] = old + eps; const lp = forward().data[0];
    W1.data[idx] = old - eps; const lm = forward().data[0];
    W1.data[idx] = old;
    const num = (lp - lm) / (2 * eps);
    maxErr = Math.max(maxErr, Math.abs(ana - num));
  }
  console.log('   max |analytic-FD| grad error on W1:', maxErr.toExponential(2));
  check('autodiff matches finite-diff', maxErr < 1e-4);
}

console.log('\n[5] Optimizers reduce loss on a real spiral-ish task');
{
  // generate xor-like 2-class blobs
  const N = 80; const rows = []; const labels = [];
  for (let i = 0; i < N; i++) {
    const x = Math.random() * 2 - 1, y = Math.random() * 2 - 1;
    rows.push([x, y]); labels.push((x * y > 0) ? 0 : 1); // XOR pattern
  }
  const X = new T(N, 2, fromRows(rows));
  function makeModel() {
    return { W1: T.rand(2, 16, 0.7), b1: new T(1, 16), W2: T.rand(16, 2, 0.5), b2: new T(1, 2) };
  }
  function loss(m) {
    newTape();
    const h = relu(addBias(mm(X, m.W1), m.b1));
    const logits = addBias(mm(h, m.W2), m.b2);
    return softmaxCE(logits, labels);
  }
  function zero(m) { for (const k in m) m[k].grad.fill(0); }
  // Muon trains 2D weights, Adam the biases
  function trainMuon(steps, lr) {
    const m = makeModel(); const mom = { W1: mat(2, 16), W2: mat(16, 2) };
    const adam = {}; for (const k of ['b1', 'b2']) adam[k] = { m: mat(m[k].r, m[k].c), v: mat(m[k].r, m[k].c) };
    let L;
    for (let s = 0; s < steps; s++) {
      zero(m); L = loss(m); backward(L);
      for (const k of ['W1', 'W2']) {
        const g = m[k].grad; const buf = mom[k];
        for (let i = 0; i < g.length; i++) buf[i] = 0.95 * buf[i] + g[i];
        buf.r = m[k].r; buf.c = m[k].c;
        const o = newtonSchulz(buf, 5);
        const sc = Math.sqrt(Math.max(1, m[k].r / m[k].c));
        for (let i = 0; i < o.length; i++) m[k].data[i] -= lr * sc * o[i];
      }
      const t = s + 1;
      for (const k of ['b1', 'b2']) {
        const g = m[k].grad, a = adam[k];
        for (let i = 0; i < g.length; i++) {
          a.m[i] = 0.9 * a.m[i] + 0.1 * g[i]; a.v[i] = 0.999 * a.v[i] + 0.001 * g[i] * g[i];
          const mh = a.m[i] / (1 - Math.pow(0.9, t)), vh = a.v[i] / (1 - Math.pow(0.999, t));
          m[k].data[i] -= lr * mh / (Math.sqrt(vh) + 1e-8);
        }
      }
    }
    return L.data[0];
  }
  function trainAdam(steps, lr) {
    const m = makeModel(); const adam = {}; for (const k in m) adam[k] = { m: mat(m[k].r, m[k].c), v: mat(m[k].r, m[k].c) };
    let L;
    for (let s = 0; s < steps; s++) {
      zero(m); L = loss(m); backward(L); const t = s + 1;
      for (const k in m) { const g = m[k].grad, a = adam[k];
        for (let i = 0; i < g.length; i++) { a.m[i] = 0.9 * a.m[i] + 0.1 * g[i]; a.v[i] = 0.999 * a.v[i] + 0.001 * g[i] * g[i];
          const mh = a.m[i] / (1 - Math.pow(0.9, t)), vh = a.v[i] / (1 - Math.pow(0.999, t));
          m[k].data[i] -= lr * mh / (Math.sqrt(vh) + 1e-8); } }
    }
    return L.data[0];
  }
  function trainSGD(steps, lr) {
    const m = makeModel(); let L;
    for (let s = 0; s < steps; s++) { zero(m); L = loss(m); backward(L);
      for (const k in m) for (let i = 0; i < m[k].data.length; i++) m[k].data[i] -= lr * m[k].grad[i]; }
    return L.data[0];
  }
  const l0 = loss(makeModel()).data[0];
  const lAdam = trainAdam(200, 0.05);
  const lMuon = trainMuon(200, 0.05);
  const lSGD = trainSGD(200, 0.2);
  console.log('   init loss ~', l0.toFixed(3), '| Adam', lAdam.toFixed(4), '| Muon', lMuon.toFixed(4), '| SGD', lSGD.toFixed(4));
  check('Adam reduces loss', lAdam < l0 * 0.6);
  check('Muon reduces loss', lMuon < l0 * 0.6);
  check('SGD reduces loss', lSGD < l0 * 0.8);
}

console.log(`\n==== ${pass} passed, ${fail} failed ====`);
process.exit(fail ? 1 : 0);
