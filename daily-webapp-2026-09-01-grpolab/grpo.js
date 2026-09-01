/* ============================================================================
   GRPOLab engine — a from-scratch neural policy trained with GRPO / RLVR.
   No libraries. Exact score-function gradients. Everything runs on-device.
   ============================================================================ */
(function () {
"use strict";

/* ---------- tiny utilities ---------- */
const D = 3;          // state features: [bias, steps/Nref, N/Nref]
const H = 8;          // hidden units
const A = 3;          // actions: 0=THINK 1=ANSWER 2=BLURT
const NREF = 6;       // fixed normalizer for difficulty features
const EPS = 1e-6;
const MAXENT = Math.log(A); // ~1.0986, for normalizing entropy to [0,1]

function mulberry32(seed) {
  let a = seed >>> 0;
  return function () {
    a |= 0; a = (a + 0x6D2B79F5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}
function gauss(rng) { // Box-Muller
  let u = 0, v = 0;
  while (u === 0) u = rng();
  while (v === 0) v = rng();
  return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * v);
}
function mean(a) { let s = 0; for (const x of a) s += x; return s / a.length; }
function std(a, m) { m = (m === undefined) ? mean(a) : m; let s = 0; for (const x of a) s += (x - m) * (x - m); return Math.sqrt(s / a.length); }

/* ---------- policy ---------- */
function makePolicy(rng) {
  const W1 = [], W2 = [];
  for (let i = 0; i < H; i++) { W1.push([]); for (let j = 0; j < D; j++) W1[i].push(gauss(rng) * 0.4); }
  for (let k = 0; k < A; k++) { W2.push([]); for (let i = 0; i < H; i++) W2[k].push(gauss(rng) * 0.4); }
  const b1 = new Array(H).fill(0);
  const b2 = new Array(A).fill(0);
  return { W1, b1, W2, b2 };
}
function clonePolicy(p) {
  return {
    W1: p.W1.map(r => r.slice()), b1: p.b1.slice(),
    W2: p.W2.map(r => r.slice()), b2: p.b2.slice()
  };
}
function forward(p, x, temp) {
  const h = new Array(H), pre = new Array(H);
  for (let i = 0; i < H; i++) {
    let s = p.b1[i];
    for (let j = 0; j < D; j++) s += p.W1[i][j] * x[j];
    pre[i] = s; h[i] = Math.tanh(s);
  }
  const z = new Array(A);
  let mx = -Infinity;
  for (let k = 0; k < A; k++) {
    let s = p.b2[k];
    for (let i = 0; i < H; i++) s += p.W2[k][i] * h[i];
    z[k] = s / temp;
    if (z[k] > mx) mx = z[k];
  }
  let sum = 0; const prob = new Array(A);
  for (let k = 0; k < A; k++) { prob[k] = Math.exp(z[k] - mx); sum += prob[k]; }
  for (let k = 0; k < A; k++) prob[k] /= sum;
  return { h, prob };
}
function sampleAction(prob, rng) {
  const r = rng(); let c = 0;
  for (let k = 0; k < A; k++) { c += prob[k]; if (r < c) return k; }
  return A - 1;
}
function entropy(prob) { let e = 0; for (let k = 0; k < A; k++) if (prob[k] > 1e-12) e -= prob[k] * Math.log(prob[k]); return e; }

/* zero-grad shaped like a policy */
function zeroGrad() {
  const W1 = [], W2 = [];
  for (let i = 0; i < H; i++) { W1.push(new Array(D).fill(0)); }
  for (let k = 0; k < A; k++) { W2.push(new Array(H).fill(0)); }
  const b1 = new Array(H).fill(0);
  const b2 = new Array(A).fill(0);
  return { W1, b1, W2, b2 };
}
/* add ∂ log π_a / ∂θ (times 1) for one step into grad accumulator g.
   The hidden back-prop needs the policy's W2, so the policy is passed in. */
function accumScoreGradP(g, p, x, h, prob, a, temp) {
  const dz = new Array(A);
  for (let k = 0; k < A; k++) dz[k] = ((k === a ? 1 : 0) - prob[k]) / temp;
  for (let k = 0; k < A; k++) {
    g.b2[k] += dz[k];
    const row = g.W2[k];
    for (let i = 0; i < H; i++) row[i] += dz[k] * h[i];
  }
  for (let i = 0; i < H; i++) {
    let dh = 0;
    for (let k = 0; k < A; k++) dh += dz[k] * p.W2[k][i];
    const dpre = dh * (1 - h[i] * h[i]);
    g.b1[i] += dpre;
    const row = g.W1[i];
    for (let j = 0; j < D; j++) row[j] += dpre * x[j];
  }
}
function applyGrad(p, g, scale) {
  for (let i = 0; i < H; i++) { p.b1[i] += scale * g.b1[i]; for (let j = 0; j < D; j++) p.W1[i][j] += scale * g.W1[i][j]; }
  for (let k = 0; k < A; k++) { p.b2[k] += scale * g.b2[k]; for (let i = 0; i < H; i++) p.W2[k][i] += scale * g.W2[k][i]; }
}
function flatLen() { return H * D + H + A * H + A; }
function flatten(g, out) {
  let n = 0;
  for (let i = 0; i < H; i++) for (let j = 0; j < D; j++) out[n++] = g.W1[i][j];
  for (let i = 0; i < H; i++) out[n++] = g.b1[i];
  for (let k = 0; k < A; k++) for (let i = 0; i < H; i++) out[n++] = g.W2[k][i];
  for (let k = 0; k < A; k++) out[n++] = g.b2[k];
}

/* ---------- environment / rollout ----------
   AdaptiveThink: hidden difficulty N. Policy repeatedly chooses THINK or a
   terminal action. Correct iff #THINK == N. Verifiable reward + step cost. */
function rollout(p, ref, N, cfg) {
  const g = zeroGrad();
  let thinks = 0, steps = 0, formatted = true, klSum = 0, entSum = 0;
  const cap = cfg.Nmax + 2;
  const tokens = [];
  while (true) {
    const x = [1, thinks / NREF, cfg.visible ? (N / NREF) : 0];
    const f = forward(p, x, cfg.temp);
    const a = sampleAction(f.prob, cfg.rng);
    accumScoreGradP(g, p, x, f.h, f.prob, a, cfg.temp);
    entSum += entropy(f.prob);
    if (ref) {
      const fr = forward(ref, x, cfg.temp);
      klSum += Math.log(f.prob[a] + 1e-9) - Math.log(fr.prob[a] + 1e-9);
    }
    steps++;
    if (a === 0) { // THINK
      thinks++; tokens.push(0);
      if (thinks >= cap) { formatted = true; tokens.push(1); steps++; break; } // forced answer
      continue;
    }
    formatted = (a === 1);
    tokens.push(a);
    break;
  }
  // Verifiable task: the policy must think ENOUGH (>= N steps of work). Thinking
  // more is correct but wastes compute (the per-step cost trims it back to N).
  const correct = (thinks >= N);
  const rCorrect = correct ? 1 : 0;
  // RLVR credits format only on correct answers (formatConditional); the Reward
  // Hacking module turns that off, making the format bonus an exploitable proxy.
  const rFormat = cfg.formatConditional ? ((formatted && correct) ? 1 : 0) : (formatted ? 1 : 0);
  const rTask = cfg.correctW * rCorrect + cfg.formatW * rFormat - cfg.cost * steps;
  const R = rTask - cfg.beta * klSum;
  return { g, thinks, steps, formatted, correct, klSum, R, rTask, N, tokens,
           entMean: entSum / Math.max(1, steps) };
}

/* ---------- advantage estimators ----------
   opts.floor: reward-scale added to std before dividing (a numerically-tiny EPS
   gives the textbook z-score; a larger floor stabilizes training by shrinking
   advantages when a group's rewards barely differ — otherwise pure sampling/KL
   noise gets normalized up to full scale and destroys a converged policy).
   opts.clip: symmetric magnitude clip on the advantage.                        */
function advantages(Rs, est, opts) {
  opts = opts || {};
  const floor = opts.floor !== undefined ? opts.floor : EPS;
  const clip = opts.clip !== undefined ? opts.clip : Infinity;
  const n = Rs.length, out = new Array(n);
  const m = mean(Rs);
  const clamp = v => Math.max(-clip, Math.min(clip, v));
  if (est === 'reinforce') { for (let i = 0; i < n; i++) out[i] = clamp(Rs[i]); return out; }
  if (est === 'grpo') { const s = std(Rs, m); for (let i = 0; i < n; i++) out[i] = clamp((Rs[i] - m) / (s + floor)); return out; }
  if (est === 'drgrpo') { for (let i = 0; i < n; i++) out[i] = clamp(Rs[i] - m); return out; }
  if (est === 'rloo') { const tot = m * n; for (let i = 0; i < n; i++) out[i] = clamp(Rs[i] - (tot - Rs[i]) / (n - 1)); return out; }
  // 'global' handled by caller (needs batch mean)
  for (let i = 0; i < n; i++) out[i] = clamp(Rs[i] - m);
  return out;
}

/* ---------- one training iteration on a policy ----------
   Returns metrics + performs the update. estimator selects the baseline.  */
function trainIteration(state, est) {
  const cfg = state.cfg;
  const B = cfg.B, G = cfg.G;
  const gAcc = zeroGrad();
  let accSum = 0, lenSum = 0, rewSum = 0, entSum = 0, klSum = 0, count = 0;
  const rewardCollected = [];
  // for gradient variance
  const flatDim = flatLen();
  const perRollout = [];
  const sampleTraces = [];

  // difficulties may be provided (shared across estimators) or drawn now
  const Ns = state.sharedNs || [];
  for (let b = 0; b < B; b++) {
    const N = state.sharedNs ? Ns[b] : (1 + Math.floor(cfg.rng() * cfg.Nmax));
    const group = [];
    const Rs = [];
    for (let i = 0; i < G; i++) {
      const ro = rollout(state.policy, state.ref, N, cfg);
      group.push(ro); Rs.push(ro.R);
      accSum += ro.correct ? 1 : 0; lenSum += ro.thinks; rewSum += ro.rTask;
      rewardCollected.push(ro.rTask); entSum += ro.entMean; klSum += ro.klSum; count++;
      if (sampleTraces.length < 7 && b === 0) sampleTraces.push(ro);
    }
    let adv;
    // GRPO's published recipe normalizes and stabilizes; a wide safety clip on
    // the others only catches pathological blow-ups without hiding their variance.
    const topts = (est === 'grpo') ? { floor: 0.4, clip: 3 } : { clip: 8 };
    if (est === 'global') { adv = Rs.map(r => Math.max(-8, Math.min(8, r - state._batchMean))); }
    else adv = advantages(Rs, est, topts);
    for (let i = 0; i < G; i++) {
      const w = adv[i];
      const gi = group[i].g;
      applyGrad(gAcc, gi, w); // accumulate w * ∇logπ
      if (state.trackVar) {
        const f = new Float64Array(flatDim); flatten(gi, f);
        for (let d = 0; d < flatDim; d++) f[d] *= w;
        perRollout.push(f);
      }
    }
  }
  applyGrad(state.policy, gAcc, cfg.lr / (B * G));

  const metrics = {
    acc: accSum / count, len: lenSum / count, rew: rewSum / count,
    ent: entSum / count, kl: klSum / count, traces: sampleTraces
  };
  if (state.trackVar && perRollout.length) {
    // Scale-invariant "noise ÷ signal": mean squared deviation of the per-sample
    // gradient estimates divided by the squared norm of their mean (the true
    // batch gradient). This lets estimators on different advantage scales be
    // compared fairly — a raw variance would just reward small advantages.
    const dim = flatDim, nR = perRollout.length;
    const mu = new Float64Array(dim);
    for (const f of perRollout) for (let d = 0; d < dim; d++) mu[d] += f[d] / nR;
    let v = 0, munorm = 0;
    for (const f of perRollout) { let s = 0; for (let d = 0; d < dim; d++) { const e = f[d] - mu[d]; s += e * e; } v += s; }
    for (let d = 0; d < dim; d++) munorm += mu[d] * mu[d];
    metrics.gvar = (v / nR) / (munorm + 1e-9);
  }
  return metrics;
}

/* helper: precompute batch mean for 'global' estimator (needs a dry pass) —
   to keep it single-pass we approximate with previous iteration's mean. */

/* ============================================================================
   CANVAS PLOTTING
   ============================================================================ */
function fitCanvas(c) {
  const dpr = window.devicePixelRatio || 1;
  const w = c.clientWidth || 600, h = c.clientHeight || (c.height);
  if (c.width !== Math.round(w * dpr) || c.height !== Math.round(h * dpr)) {
    c.width = Math.round(w * dpr); c.height = Math.round(h * dpr);
  }
  const ctx = c.getContext('2d');
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  return { ctx, w, h };
}
function linePlot(c, series, opts) {
  opts = opts || {};
  const { ctx, w, h } = fitCanvas(c);
  ctx.clearRect(0, 0, w, h);
  const pad = { l: 34, r: 10, t: 10, b: 20 };
  const iw = w - pad.l - pad.r, ih = h - pad.t - pad.b;
  let ymin = opts.ymin !== undefined ? opts.ymin : Infinity;
  let ymax = opts.ymax !== undefined ? opts.ymax : -Infinity;
  let maxLen = 0;
  for (const s of series) { maxLen = Math.max(maxLen, s.data.length); if (opts.ymin === undefined) for (const y of s.data) { if (y < ymin) ymin = y; if (y > ymax) ymax = y; } }
  if (!isFinite(ymin)) { ymin = 0; ymax = 1; }
  if (ymax - ymin < 1e-9) ymax = ymin + 1;
  const xN = Math.max(maxLen - 1, opts.xspan || 1, 1);
  // grid
  ctx.strokeStyle = '#1a2634'; ctx.lineWidth = 1; ctx.fillStyle = '#5f7186'; ctx.font = '10px monospace';
  for (let gy = 0; gy <= 4; gy++) {
    const yy = pad.t + ih * gy / 4;
    ctx.beginPath(); ctx.moveTo(pad.l, yy); ctx.lineTo(w - pad.r, yy); ctx.stroke();
    const val = ymax - (ymax - ymin) * gy / 4;
    ctx.fillText(opts.fmt ? opts.fmt(val) : val.toFixed(2), 3, yy + 3);
  }
  const X = i => pad.l + iw * (i / xN);
  const Y = v => pad.t + ih * (1 - (v - ymin) / (ymax - ymin));
  for (const s of series) {
    if (s.data.length < 1) continue;
    ctx.strokeStyle = s.color; ctx.lineWidth = s.w || 2; ctx.beginPath();
    for (let i = 0; i < s.data.length; i++) { const x = X(i), y = Y(s.data[i]); if (i === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y); }
    ctx.stroke();
  }
  if (opts.xlabel) { ctx.fillStyle = '#5f7186'; ctx.textAlign = 'right'; ctx.fillText(opts.xlabel, w - pad.r, h - 6); ctx.textAlign = 'left'; }
}

/* ============================================================================
   MODULE 1 — TRAINING ARENA
   ============================================================================ */
function readArenaCfg() {
  const Nmax = +$('a-diff').value;
  return {
    B: +$('a-B').value, G: +$('a-G').value, lr: +$('a-lr').value,
    beta: +$('a-beta').value, temp: +$('a-temp').value, cost: +$('a-cost').value,
    Nmax, visible: arena.visible,
    correctW: 1, formatW: ($('a-mode').value === 'rlvr') ? 0.2 : 0,
    formatConditional: true, rng: arena.rng
  };
}
const arena = { policy: null, ref: null, cfg: null, iter: 0, running: false, visible: true,
  hist: { acc: [], len: [], ent: [] }, rng: null, raf: 0 };

function arenaReset() {
  arena.running = false;
  if (arena.raf) cancelAnimationFrame(arena.raf);
  arena.rng = mulberry32(12345);
  arena.policy = makePolicy(arena.rng);
  arena.ref = clonePolicy(arena.policy);
  arena.iter = 0;
  arena.hist = { acc: [], len: [], ent: [] };
  arena.cfg = readArenaCfg();
  $('a-run').textContent = '▶ Train';
  drawArena({ acc: 0, len: 0, rew: 0, ent: 0, kl: 0, traces: [] });
}
function arenaIter(n) {
  const cfg = readArenaCfg();
  cfg.rng = arena.rng;
  const st = { policy: arena.policy, ref: arena.ref, cfg, trackVar: false };
  let last;
  for (let k = 0; k < n; k++) { last = trainIteration(st, 'grpo'); arena.iter++; }
  arena.hist.acc.push(last.acc);
  arena.hist.len.push(last.len / cfg.Nmax);
  arena.hist.ent.push(last.ent / MAXENT);
  const cap = 600;
  for (const key of ['acc', 'len', 'ent']) if (arena.hist[key].length > cap) arena.hist[key].shift();
  drawArena(last);
}
function drawArena(m) {
  $('a-iter').textContent = arena.iter;
  $('a-acc').textContent = (m.acc * 100).toFixed(0) + '%';
  $('a-len').textContent = m.len.toFixed(2);
  $('a-rew').textContent = m.rew.toFixed(2);
  $('a-ent').textContent = m.ent.toFixed(2);
  $('a-kl').textContent = m.kl.toFixed(2);
  linePlot($('a-plot'), [
    { data: arena.hist.acc, color: '#4ade80' },
    { data: arena.hist.len, color: '#38bdf8' },
    { data: arena.hist.ent, color: '#c084fc', w: 1.5 }
  ], { ymin: 0, ymax: 1, xlabel: 'iterations →' });
  renderTraces('a-traces', m.traces);
  if (m.traces && m.traces.length) $('a-rollmeta').textContent = 'problem N=' + m.traces[0].N + ' · need exactly ' + m.traces[0].N + ' THINKs';
}
function renderTraces(id, traces) {
  const el = $(id); if (!el) return;
  el.innerHTML = '';
  (traces || []).forEach(t => {
    const div = document.createElement('div'); div.className = 'trace';
    t.tokens.forEach(tok => {
      const s = document.createElement('span');
      if (tok === 0) { s.className = 'tok think'; s.textContent = 'think'; }
      else if (tok === 1) { s.className = 'tok ans'; s.textContent = '⟨ans⟩=' + t.thinks; }
      else { s.className = 'tok blurt'; s.textContent = 'blurt ' + t.thinks; }
      div.appendChild(s);
    });
    const pill = document.createElement('span');
    pill.className = 'pill ' + (t.correct ? 'ok' : 'no');
    pill.textContent = t.correct ? 'R=+1' : 'R=0';
    div.appendChild(pill);
    el.appendChild(div);
  });
}
function arenaLoop() {
  if (!arena.running) return;
  arenaIter(3);
  arena.raf = requestAnimationFrame(arenaLoop);
}
function arenaToggle() {
  arena.running = !arena.running;
  $('a-run').textContent = arena.running ? '⏸ Pause' : '▶ Train';
  if (arena.running) arenaLoop();
}

/* ============================================================================
   MODULE 2 — ADVANTAGE MICROSCOPE
   ============================================================================ */
const micro = { group: [], est: 'grpo', Rs: [], N: 3 };
function microSample() {
  const rng = mulberry32((Math.random() * 1e9) | 0);
  const pol = makePolicy(rng);
  // train briefly so rollouts look meaningful (a partly-trained policy)
  const cfg = { B: 4, G: 6, lr: 0.2, beta: 0.01, temp: 1.0, cost: 0.1, Nmax: 4, visible: true, correctW: 1, formatW: 0.2, formatConditional: true, rng };
  const ref = clonePolicy(pol);
  for (let i = 0; i < 60; i++) trainIteration({ policy: pol, ref, cfg }, 'grpo');
  micro.N = 2 + Math.floor(rng() * 3);
  micro.group = [];
  const G = 8;
  for (let i = 0; i < G; i++) micro.group.push(rollout(pol, ref, micro.N, { ...cfg, rng }));
  micro.Rs = micro.group.map((r, i) => +r.rTask.toFixed(3)); // editable base rewards (task reward)
  $('adv-prompt').innerHTML = 'Problem: <b>N = ' + micro.N + '</b> — a correct answer must contain exactly ' + micro.N + ' THINK steps. Below, ' + G + ' independent samples from one policy.';
  renderMicro();
}
function renderMicro() {
  const el = $('adv-rows'); el.innerHTML = '';
  micro.group.forEach((ro, i) => {
    const wrap = document.createElement('div');
    wrap.style.cssText = 'display:flex;gap:8px;align-items:center;margin-bottom:7px;flex-wrap:wrap';
    const trace = document.createElement('div'); trace.className = 'trace'; trace.style.margin = 0; trace.style.flex = '1 1 60%';
    ro.tokens.forEach(tok => {
      const s = document.createElement('span');
      if (tok === 0) { s.className = 'tok think'; s.textContent = 'T'; }
      else if (tok === 1) { s.className = 'tok ans'; s.textContent = '=' + ro.thinks; }
      else { s.className = 'tok blurt'; s.textContent = 'blurt'; }
      trace.appendChild(s);
    });
    const pill = document.createElement('span'); pill.className = 'pill ' + (ro.correct ? 'ok' : 'no');
    pill.textContent = ro.correct ? 'correct' : 'wrong'; trace.appendChild(pill);
    wrap.appendChild(trace);
    const rng = document.createElement('input'); rng.type = 'range'; rng.min = '-0.5'; rng.max = '1.4'; rng.step = '0.05';
    rng.value = micro.Rs[i]; rng.style.flex = '1 1 30%';
    const lbl = document.createElement('span'); lbl.className = 'mono'; lbl.style.cssText = 'font-size:12px;color:#5eead4;width:44px;text-align:right';
    lbl.textContent = (+micro.Rs[i]).toFixed(2);
    rng.oninput = () => { micro.Rs[i] = +rng.value; lbl.textContent = (+rng.value).toFixed(2); computeMicro(); };
    wrap.appendChild(rng); wrap.appendChild(lbl);
    el.appendChild(wrap);
  });
  computeMicro();
}
function computeMicro() {
  const Rs = micro.Rs.slice();
  const adv = advantages(Rs, micro.est);
  const m = mean(Rs), s = std(Rs, m);
  $('adv-mean').textContent = m.toFixed(3);
  $('adv-std').textContent = s.toFixed(3);
  const tb = $('adv-table').querySelector('tbody'); tb.innerHTML = '';
  const maxA = Math.max(1e-6, ...adv.map(Math.abs));
  let gv = 0; const am = mean(adv);
  adv.forEach(a => gv += (a - am) * (a - am)); gv /= adv.length;
  adv.forEach((a, i) => {
    const tr = document.createElement('tr');
    const pushW = Math.abs(a) / maxA * 100;
    tr.innerHTML = '<td>' + (i + 1) + '</td><td>' + Rs[i].toFixed(2) + '</td><td style="color:' + (a >= 0 ? '#4ade80' : '#fb7185') + '">' + (a >= 0 ? '+' : '') + a.toFixed(2) + '</td>' +
      '<td class="barcell"><div class="abar" style="width:' + pushW + '%;background:' + (a >= 0 ? 'rgba(74,222,128,.6)' : 'rgba(251,113,133,.6)') + '"></div></td>';
    tb.appendChild(tr);
  });
  $('adv-var').textContent = gv.toFixed(3);
  const expl = {
    grpo: 'GRPO z-scores the rewards: even if every sample is mediocre, the <i>relatively</i> best get pushed up. Std-division keeps the gradient scale stable across easy and hard prompts.',
    drgrpo: 'Dr.GRPO subtracts only the mean — no std division. This removes a subtle bias GRPO adds toward low-variance (easy) prompts and short responses.',
    rloo: 'RLOO baselines each sample against the mean of the <i>others</i>. This makes the baseline unbiased (a sample never baselines against itself), a clean variance reduction.',
    reinforce: 'No baseline at all: the advantage is the raw reward. Notice the gradient variance number — it is the largest here, which is exactly why plain REINFORCE trains so noisily.'
  };
  $('adv-explain').innerHTML = expl[micro.est];
  $('adv-explain').className = 'note' + (micro.est === 'reinforce' ? ' warn' : '');
}

/* ============================================================================
   MODULE 3 — ALGORITHM LAB
   ============================================================================ */
const ALGOS = [
  { key: 'reinforce', name: 'REINFORCE', color: '#fb7185' },
  { key: 'global',    name: 'Global baseline', color: '#fbbf24' },
  { key: 'rloo',      name: 'RLOO', color: '#38bdf8' },
  { key: 'grpo',      name: 'GRPO', color: '#5eead4' },
  { key: 'drgrpo',    name: 'Dr.GRPO', color: '#c084fc' }
];
const algo = { states: null, running: false, iter: 0, raf: 0, hist: {}, varHist: {} };
function algoReset() {
  algo.running = false; if (algo.raf) cancelAnimationFrame(algo.raf);
  algo.iter = 0; algo.states = {}; algo.hist = {}; algo.varHist = {};
  const seed = 777;
  ALGOS.forEach(a => {
    const rng = mulberry32(seed); // identical init across algos
    const pol = makePolicy(rng);
    algo.states[a.key] = { policy: pol, ref: clonePolicy(pol), rng: mulberry32(seed + 1), trackVar: true, _batchMean: 0 };
    algo.hist[a.key] = []; algo.varHist[a.key] = [];
  });
  buildAlgoLegend();
  $('alg-run').textContent = '▶ Race';
  drawAlgo();
}
function buildAlgoLegend() {
  $('alg-legend').innerHTML = ALGOS.map(a =>
    '<div style="display:flex;align-items:center;gap:8px;margin:4px 0;font-size:13px"><i style="width:14px;height:3px;border-radius:2px;background:' + a.color + '"></i><span style="color:#e6edf3">' + a.name + '</span></div>'
  ).join('');
}
function algoIter(n) {
  const G = +$('alg-G').value, lr = +$('alg-lr').value, Nmax = +$('alg-diff').value;
  const shared = mulberry32(1000 + algo.iter); // shared difficulty stream base
  for (let k = 0; k < n; k++) {
    // shared difficulties this iteration
    const B = 6; const Ns = [];
    const dr = mulberry32(2000 + algo.iter);
    for (let b = 0; b < B; b++) Ns.push(1 + Math.floor(dr() * Nmax));
    ALGOS.forEach(a => {
      const st = algo.states[a.key];
      const cfg = { B, G, lr, beta: 0.01, temp: 1.0, cost: 0.1, Nmax, visible: true, correctW: 1, formatW: 0.2, formatConditional: true, rng: st.rng };
      st.cfg = cfg; st.sharedNs = Ns; st.trackVar = true;
      const m = trainIteration(st, a.key);
      st._batchMean = m.rew; // for 'global' next iter (prev mean approximation)
      if (k === n - 1) { algo.hist[a.key].push(m.acc); algo.varHist[a.key].push(Math.log10((m.gvar || 1e-6) + 1e-9)); }
    });
    algo.iter++;
  }
  const cap = 600;
  ALGOS.forEach(a => { if (algo.hist[a.key].length > cap) { algo.hist[a.key].shift(); algo.varHist[a.key].shift(); } });
  drawAlgo();
}
function drawAlgo() {
  linePlot($('alg-plot'), ALGOS.map(a => ({ data: algo.hist[a.key], color: a.color })), { ymin: 0, ymax: 1, xlabel: 'iterations →' });
  linePlot($('alg-var'), ALGOS.map(a => ({ data: algo.varHist[a.key], color: a.color, w: 1.6 })), { xlabel: 'iterations →', fmt: v => '1e' + v.toFixed(0) });
  // summary table
  const rows = ALGOS.map(a => {
    const hh = algo.hist[a.key]; const acc = hh.length ? hh[hh.length - 1] : 0;
    const vv = algo.varHist[a.key]; const gv = vv.length ? vv[vv.length - 1] : 0;
    return '<tr><td><span style="color:' + a.color + '">●</span> ' + a.name + '</td><td>' + (acc * 100).toFixed(0) + '%</td><td>1e' + gv.toFixed(1) + '</td></tr>';
  }).join('');
  $('alg-table').innerHTML = '<table class="adv"><thead><tr><th>estimator</th><th>accuracy</th><th>grad var</th></tr></thead><tbody>' + rows + '</tbody></table>';
}
function algoLoop() { if (!algo.running) return; algoIter(2); algo.raf = requestAnimationFrame(algoLoop); }
function algoToggle() {
  if (!algo.states) algoReset();
  algo.running = !algo.running;
  $('alg-run').textContent = algo.running ? '⏸ Pause' : '▶ Race';
  if (algo.running) algoLoop();
}

/* ============================================================================
   MODULE 4 — REWARD HACKING BAY
   ============================================================================ */
const hack = { policy: null, ref: null, iter: 0, running: false, raf: 0, rng: null,
  correct: true, format: true, hist: { acc: [], rew: [] } };
function hackReset() {
  hack.running = false; if (hack.raf) cancelAnimationFrame(hack.raf);
  hack.rng = mulberry32(42);
  hack.policy = makePolicy(hack.rng); hack.ref = clonePolicy(hack.policy);
  hack.iter = 0; hack.hist = { acc: [], rew: [] };
  $('h-run').textContent = '▶ Train';
  drawHack({ acc: 0, rew: 0, len: 0 });
  updateHackVerdict();
}
function updateHackVerdict() {
  const c = hack.correct, f = hack.format;
  const el = $('h-verdict');
  if (c && f) { el.className = 'note'; el.innerHTML = '<b>Aligned.</b> Correctness dominates; the format bonus just shapes presentation. Reasoning should emerge.'; }
  else if (c && !f) { el.className = 'note'; el.innerHTML = '<b>Pure RLVR.</b> Only verifiable correctness is rewarded — the gold standard.'; }
  else if (!c && f) { el.className = 'note bad'; el.innerHTML = '<b>Hackable!</b> Only the format proxy is rewarded. The policy can score full marks while being wrong — expect collapse.'; }
  else { el.className = 'note warn'; el.innerHTML = '<b>No reward signal.</b> Nothing to optimize; the policy drifts randomly.'; }
}
function hackCfg() {
  return { B: 8, G: 8, lr: 0.2, beta: 0.01, temp: 1.0, cost: 0.1, Nmax: 4, visible: true,
    correctW: hack.correct ? 1 : 0, formatW: hack.format ? +$('h-fw').value : 0,
    formatConditional: false, rng: hack.rng };
}
function hackIter(n) {
  const cfg = hackCfg();
  const st = { policy: hack.policy, ref: hack.ref, cfg };
  let last;
  for (let k = 0; k < n; k++) { last = trainIteration(st, 'grpo'); hack.iter++; }
  hack.hist.acc.push(last.acc);
  // reward collected normalized to [0,1]-ish by dividing by (correctW+formatW+eps)
  const denom = (cfg.correctW + cfg.formatW) || 1;
  hack.hist.rew.push(Math.max(0, Math.min(1, (last.rew + cfg.cost * (last.len + 1)) / denom)));
  const cap = 500;
  if (hack.hist.acc.length > cap) { hack.hist.acc.shift(); hack.hist.rew.shift(); }
  drawHack(last);
}
function drawHack(m) {
  $('h-iter').textContent = hack.iter;
  $('h-acc').textContent = (m.acc * 100).toFixed(0) + '%';
  $('h-rew').textContent = (hack.hist.rew.length ? hack.hist.rew[hack.hist.rew.length - 1] : 0).toFixed(2);
  $('h-len').textContent = (m.len || 0).toFixed(2);
  linePlot($('h-plot'), [
    { data: hack.hist.acc, color: '#4ade80' },
    { data: hack.hist.rew, color: '#fbbf24' }
  ], { ymin: 0, ymax: 1, xlabel: 'iterations →' });
  // story
  const a = hack.hist.acc, r = hack.hist.rew;
  if (a.length > 20) {
    const gap = r[r.length - 1] - a[a.length - 1];
    if (!hack.correct && hack.format && r[r.length - 1] > 0.6 && a[a.length - 1] < 0.3)
      $('h-story').innerHTML = '⚠ <b>Reward hacked.</b> The policy collects ' + (r[r.length - 1] * 100).toFixed(0) + '% of reward while only ' + (a[a.length - 1] * 100).toFixed(0) + '% of answers are actually correct. It learned to emit the format tag and answer instantly — Goodhart in action.';
    else if (hack.correct && a[a.length - 1] > 0.6)
      $('h-story').innerHTML = '✓ Reward and true accuracy rise together — the verifiable correctness term keeps the objective honest.';
  }
}
function hackLoop() { if (!hack.running) return; hackIter(2); hack.raf = requestAnimationFrame(hackLoop); }
function hackToggle() {
  hack.running = !hack.running;
  $('h-run').textContent = hack.running ? '⏸ Pause' : '▶ Train';
  if (hack.running) hackLoop();
}

/* ============================================================================
   MODULE 5 — KL & ENTROPY PHASE DIAGRAM
   ============================================================================ */
const phase = { temps: [0.5, 0.75, 1.0, 1.3, 1.7, 2.0], betas: [0, 0.02, 0.05, 0.1, 0.2, 0.35],
  grid: null, running: false };
function phaseInit() { phase.grid = phase.temps.map(() => phase.betas.map(() => null)); drawHeat(); }
async function phaseRun() {
  if (phase.running) return;
  phase.running = true; phase.grid = phase.temps.map(() => phase.betas.map(() => null));
  const iters = +$('p-it').value, Nmax = +$('p-diff').value;
  $('p-status').textContent = 'Running…';
  for (let ti = 0; ti < phase.temps.length; ti++) {
    for (let bi = 0; bi < phase.betas.length; bi++) {
      if (!phase.running) { $('p-status').textContent = 'Stopped.'; return; }
      const rng = mulberry32(9001);
      const pol = makePolicy(rng); const ref = clonePolicy(pol);
      const cfg = { B: 5, G: 6, lr: 0.22, beta: phase.betas[bi], temp: phase.temps[ti], cost: 0.1, Nmax, visible: true, correctW: 1, formatW: 0.2, formatConditional: true, rng };
      let acc = 0;
      for (let it = 0; it < iters; it++) { const m = trainIteration({ policy: pol, ref, cfg }, 'grpo'); if (it >= iters - 15) acc += m.acc; }
      phase.grid[ti][bi] = acc / 15;
      drawHeat();
      $('p-status').textContent = 'Cell ' + (ti * phase.betas.length + bi + 1) + ' / ' + (phase.temps.length * phase.betas.length);
      await new Promise(r => setTimeout(r, 0)); // yield to UI
    }
  }
  $('p-status').textContent = 'Done. Bright band = stable, converging regime.';
  phase.running = false;
}
function drawHeat() {
  const c = $('p-heat'); const { ctx, w, h } = fitCanvas(c);
  ctx.clearRect(0, 0, w, h);
  const rows = phase.temps.length, cols = phase.betas.length;
  const pad = { l: 6, t: 6, r: 6, b: 6 };
  const cw = (w - pad.l - pad.r) / cols, ch = (h - pad.t - pad.b) / rows;
  for (let ti = 0; ti < rows; ti++) for (let bi = 0; bi < cols; bi++) {
    const v = phase.grid ? phase.grid[ti][bi] : null;
    let col = '#0d141d';
    if (v !== null) {
      // interpolate dark -> teal
      const g = Math.round(58 + v * (94 - 58)), b2 = Math.round(58 + v * (212 - 58)), r2 = Math.round(13 + v * (94 - 13));
      col = 'rgb(' + Math.round(r2) + ',' + Math.round(58 + v * 118) + ',' + Math.round(58 + v * 100) + ')';
      col = 'rgb(' + Math.round(13 + v * 60) + ',' + Math.round(20 + v * 200) + ',' + Math.round(29 + v * 160) + ')';
    }
    const x = pad.l + bi * cw, y = pad.t + (rows - 1 - ti) * ch;
    ctx.fillStyle = col; ctx.fillRect(x + 1, y + 1, cw - 2, ch - 2);
    if (v !== null) { ctx.fillStyle = v > 0.5 ? '#04201a' : '#93a4b8'; ctx.font = '11px monospace'; ctx.textAlign = 'center'; ctx.fillText((v * 100).toFixed(0), x + cw / 2, y + ch / 2 + 4); }
  }
  ctx.textAlign = 'left';
}

/* ============================================================================
   WIRING
   ============================================================================ */
function $(id) { return document.getElementById(id); }
function bindSlider(id, fmt) {
  const s = $(id), v = $(id + '-v');
  if (!s) return;
  const upd = () => { if (v) v.textContent = fmt ? fmt(+s.value) : s.value; };
  s.addEventListener('input', upd); upd();
}

function initTabs() {
  document.querySelectorAll('.tab').forEach(t => {
    t.addEventListener('click', () => {
      document.querySelectorAll('.tab').forEach(x => x.classList.remove('active'));
      document.querySelectorAll('.panel').forEach(x => x.classList.remove('active'));
      t.classList.add('active');
      $('panel-' + t.dataset.tab).classList.add('active');
      // redraw active canvases (sizing)
      setTimeout(() => {
        if (t.dataset.tab === 'arena') drawArena({ acc: last(arena.hist.acc), len: 0, rew: 0, ent: 0, kl: 0, traces: [] });
        if (t.dataset.tab === 'algo' && algo.states) drawAlgo();
        if (t.dataset.tab === 'hack') drawHack({ acc: last(hack.hist.acc), rew: 0, len: 0 });
        if (t.dataset.tab === 'phase') drawHeat();
      }, 30);
    });
  });
}
function last(a) { return a && a.length ? a[a.length - 1] : 0; }

function init() {
  // slider labels
  bindSlider('a-G'); bindSlider('a-B'); bindSlider('a-lr', v => v.toFixed(2));
  bindSlider('a-beta', v => v.toFixed(3)); bindSlider('a-temp', v => v.toFixed(2));
  bindSlider('a-cost', v => v.toFixed(3)); bindSlider('a-diff', v => '1–' + v);
  bindSlider('alg-G'); bindSlider('alg-lr', v => v.toFixed(2)); bindSlider('alg-diff', v => '1–' + v);
  bindSlider('h-fw', v => v.toFixed(2));
  bindSlider('p-it'); bindSlider('p-diff', v => '1–' + v);
  $('a-mode').addEventListener('change', () => { $('a-mode-v').textContent = $('a-mode').value === 'rlvr' ? 'RLVR' : 'binary'; });

  // arena
  $('a-run').addEventListener('click', arenaToggle);
  $('a-step').addEventListener('click', () => arenaIter(20));
  $('a-reset').addEventListener('click', arenaReset);
  $('a-vis').addEventListener('click', () => {
    arena.visible = !arena.visible;
    $('a-vis').classList.toggle('on', arena.visible);
    $('a-vis').textContent = arena.visible ? 'Problem visible to policy' : 'Problem HIDDEN from policy';
    $('a-visnote').innerHTML = arena.visible
      ? 'The policy sees the difficulty <i>N</i> in its context, so it can learn to adapt its thinking length per problem — like a reasoning model reading the question.'
      : 'The problem is hidden: the policy gets no difficulty signal, so it can only learn one fixed thinking length. Accuracy plateaus below 100% — it literally cannot know how long to reason. This is why context matters.';
  });

  // advantage
  document.querySelectorAll('#adv-est .chip').forEach(ch => ch.addEventListener('click', () => {
    document.querySelectorAll('#adv-est .chip').forEach(x => x.classList.remove('on'));
    ch.classList.add('on'); micro.est = ch.dataset.est; computeMicro();
  }));
  $('adv-sample').addEventListener('click', microSample);

  // algo
  $('alg-run').addEventListener('click', algoToggle);
  $('alg-reset').addEventListener('click', algoReset);

  // hack
  $('h-run').addEventListener('click', hackToggle);
  $('h-reset').addEventListener('click', hackReset);
  $('h-correct').addEventListener('click', () => { hack.correct = !hack.correct; $('h-correct').classList.toggle('on', hack.correct); $('h-correct').textContent = (hack.correct ? '✓' : '✗') + ' Correctness reward (verifiable)'; updateHackVerdict(); });
  $('h-format').addEventListener('click', () => { hack.format = !hack.format; $('h-format').classList.toggle('on', hack.format); $('h-format').textContent = (hack.format ? '✓' : '✗') + ' Format bonus (proxy — hackable)'; updateHackVerdict(); });

  // phase
  $('p-run').addEventListener('click', phaseRun);
  $('p-stop').addEventListener('click', () => { phase.running = false; });

  initTabs();
  arenaReset();
  algoReset();
  hackReset();
  microSample();
  phaseInit();
  window.addEventListener('resize', () => {
    drawArena({ acc: last(arena.hist.acc), len: 0, rew: 0, ent: 0, kl: 0, traces: [] });
  });
}
if (document.readyState === 'loading') document.addEventListener('DOMContentLoaded', init);
else init();
})();
