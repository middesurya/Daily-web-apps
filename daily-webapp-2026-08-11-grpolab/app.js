/* GRPOLab — app controller. Drives 6 modules over the shared engine (GRPOLab). */
'use strict';
(function () {
const G = window.GRPOLab;
const OPS = G.OPS;
const $ = (s, r) => (r || document).querySelector(s);
const el = (tag, cls, txt) => { const e = document.createElement(tag); if (cls) e.className = cls; if (txt != null) e.textContent = txt; return e; };
const fmt = (x, d) => (x == null || isNaN(x)) ? '–' : x.toFixed(d == null ? 2 : d);
const exprStr = (nums, o1, o2) => `(${nums[0]}${OPS[o1]}${nums[1]})${OPS[o2]}${nums[2]}`;

/* --------- animation frame registry (stop loops on tab switch) --------- */
let rafs = [];
function loop(fn) { let id; const tick = () => { if (fn() !== false) id = requestAnimationFrame(tick); }; id = requestAnimationFrame(tick); const h = { stop: () => cancelAnimationFrame(id) }; rafs.push(h); return h; }
function stopAll() { rafs.forEach(h => h.stop()); rafs = []; }

/* ----------------------------- chart helper ---------------------------- */
function Chart(canvas, opts) {
  opts = opts || {};
  const ctx = canvas.getContext('2d');
  let W = 0, H = 0, dpr = Math.min(window.devicePixelRatio || 1, 2);
  function resize() {
    const r = canvas.getBoundingClientRect();
    W = r.width; H = opts.height || 260;
    canvas.width = W * dpr; canvas.height = H * dpr;
    canvas.style.height = H + 'px';
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  }
  const pad = { l: 44, r: 14, t: 14, b: 26 };
  function draw(series, cfg) {
    cfg = cfg || {};
    resize();
    ctx.clearRect(0, 0, W, H);
    const x0 = pad.l, x1 = W - pad.r, y0 = H - pad.b, y1 = pad.t;
    const xmax = cfg.xmax || Math.max(1, ...series.map(s => s.data.length - 1));
    const ymin = cfg.ymin != null ? cfg.ymin : 0;
    const ymax = cfg.ymax != null ? cfg.ymax : 1;
    const xToPx = i => x0 + (x1 - x0) * (xmax ? i / xmax : 0);
    const yToPx = v => y0 + (y1 - y0) * ((v - ymin) / (ymax - ymin));
    // grid
    ctx.strokeStyle = 'rgba(255,255,255,.05)'; ctx.lineWidth = 1;
    ctx.fillStyle = '#6b719c'; ctx.font = '10px ui-monospace,monospace';
    const yt = cfg.yticks || [0, .25, .5, .75, 1];
    yt.forEach(v => { const y = yToPx(v); ctx.beginPath(); ctx.moveTo(x0, y); ctx.lineTo(x1, y); ctx.stroke();
      ctx.textAlign = 'right'; ctx.fillText(cfg.ylab ? cfg.ylab(v) : v.toFixed(2), x0 - 6, y + 3); });
    // x axis label
    ctx.textAlign = 'center'; ctx.fillText(cfg.xlabel || 'step', (x0 + x1) / 2, H - 6);
    ctx.textAlign = 'right'; ctx.fillText(String(Math.round(xmax)), x1, H - 6);
    // series
    series.forEach(s => {
      if (!s.data.length) return;
      ctx.strokeStyle = s.color; ctx.lineWidth = s.w || 2; ctx.beginPath();
      s.data.forEach((v, i) => { const x = xToPx(i), y = yToPx(v); i ? ctx.lineTo(x, y) : ctx.moveTo(x, y); });
      ctx.stroke();
      if (s.fill) { ctx.lineTo(xToPx(s.data.length - 1), y0); ctx.lineTo(xToPx(0), y0); ctx.closePath();
        ctx.fillStyle = s.fill; ctx.fill(); }
      // last-point dot
      const li = s.data.length - 1; ctx.fillStyle = s.color;
      ctx.beginPath(); ctx.arc(xToPx(li), yToPx(s.data[li]), 2.6, 0, 7); ctx.fill();
    });
  }
  return { draw };
}
function legend(items) {
  const d = el('div', 'legend');
  items.forEach(it => { const s = el('span'); const i = el('i'); i.style.background = it.color; s.appendChild(i); s.appendChild(document.createTextNode(it.label)); d.appendChild(s); });
  return d;
}
function slider(label, min, max, step, val, fmtf, on) {
  const w = el('div', 'slider');
  const lab = el('label'); const name = el('span', null, label); const b = el('b', null, fmtf(val));
  lab.appendChild(name); lab.appendChild(b);
  const inp = el('input'); inp.type = 'range'; inp.min = min; inp.max = max; inp.step = step; inp.value = val;
  inp.addEventListener('input', () => { const v = parseFloat(inp.value); b.textContent = fmtf(v); on(v); });
  w.appendChild(lab); w.appendChild(inp); w.set = v => { inp.value = v; b.textContent = fmtf(v); };
  return w;
}
function toggle(label, val, on) {
  const t = el('div', 'toggle' + (val ? ' on' : '')); const sw = el('span', 'sw'); t.appendChild(sw); t.appendChild(document.createTextNode(label));
  t.addEventListener('click', () => { const nv = !t.classList.contains('on'); t.classList.toggle('on', nv); on(nv); });
  return t;
}
function stat(k) { const s = el('div', 'stat'); s.appendChild(el('div', 'k', k)); const v = el('div', 'v', '–'); s.appendChild(v); s.set = (t, sm) => { v.innerHTML = t + (sm ? ` <small>${sm}</small>` : ''); }; return s; }

/* a reusable trainer wrapper */
function newTrainer(cfg, seed, N, hidden) {
  G.setRange(4);
  const rng = G.makeRNG(seed);
  const dataset = G.makeDataset(G.makeRNG(9000 + seed), N);
  const policy = G.makePolicy(hidden || 64, rng);
  const ref = G.clonePolicy(policy);
  return { policy, ref, cfg, state: { rng, dataset }, step: 0,
    hist: { acc: [], reward: [], ent: [], kl: [], zg: [] } };
}
function trainerStep(T) {
  const d = G.grpoStep(T.policy, T.ref, T.cfg, T.state);
  T.step++;
  const acc = G.evaluate(T.policy, T.state.dataset);
  T.hist.acc.push(acc); T.hist.reward.push(d.avgReward);
  T.hist.ent.push(d.avgEntropy / 1.0986); // normalize by ln3
  T.hist.kl.push(d.kl != null ? d.kl : d.avgKL); T.hist.zg.push(d.zeroGroupFrac);
  T._last = d; T._acc = acc;
  return d;
}

/* ============================ MODULES =============================== */
const MODULES = [];
function mod(name, title, kicker, desc, mount) { MODULES.push({ name, title, kicker, desc, mount }); }

/* ---------- Module 1: The GRPO Trainer (headline) ---------- */
mod('trainer', 'The GRPO Trainer', 'Reinforcement learning with verifiable rewards',
  'A real autoregressive policy trains live via GRPO on “Countdown-lite”: given three numbers and a target, choose a two-step arithmetic program that hits the target. The only signal is a verifiable reward — 1 if the program equals the target, else 0. Press Train and watch it learn to reason.',
  function (root) {
  let T = newTrainer(G.defaultCfg(), 7, 32, 64);
  let running = false, maxSteps = 320, focusPrompt = null;

  const grid = el('div', 'grid three'); root.appendChild(grid);

  // LEFT: chart + stats + controls
  const left = el('div', 'card');
  left.appendChild(Object.assign(el('h3'), { textContent: 'Training dynamics' }));
  left.appendChild(Object.assign(el('div', 'sub'), { textContent: 'accuracy · reward · policy entropy · KL(π‖π_ref)' }));
  const cv = el('canvas'); left.appendChild(cv);
  left.appendChild(legend([
    { color: '#3fe08f', label: 'accuracy (greedy exact-hit)' },
    { color: '#7c6cff', label: 'avg reward' },
    { color: '#ffb84d', label: 'policy entropy (÷ln3)' },
    { color: '#ff7ab6', label: 'KL to reference ÷6' },
  ]));
  const chart = Chart(cv, { height: 250 });

  const stbox = el('div', 'stats'); stbox.style.marginTop = '14px';
  const sStep = stat('step'), sAcc = stat('accuracy'), sRew = stat('avg reward'), sEnt = stat('entropy'), sKL = stat('KL↔ref'), sZG = stat('group-collapse');
  [sStep, sAcc, sRew, sEnt, sKL, sZG].forEach(s => stbox.appendChild(s));
  left.appendChild(stbox);

  const ctrls = el('div', 'ctrls'); ctrls.style.marginTop = '16px';
  const bTrain = el('button', 'btn primary', '▶ Train'); const bStep = el('button', 'btn', 'Step'); const bReset = el('button', 'btn ghost', '↺ Reset');
  ctrls.appendChild(bTrain); ctrls.appendChild(bStep); ctrls.appendChild(bReset);
  left.appendChild(ctrls);

  const sl = el('div', 'ctrls'); sl.style.marginTop = '14px';
  const slG = slider('group size G', 4, 24, 1, T.cfg.group, v => v.toFixed(0), v => T.cfg.group = v);
  const slLR = slider('learning rate', 0.05, 1.0, 0.05, T.cfg.lr, v => v.toFixed(2), v => T.cfg.lr = v);
  const slEnt = slider('entropy bonus', 0, 0.15, 0.005, T.cfg.entropyW, v => v.toFixed(3), v => T.cfg.entropyW = v);
  const slBeta = slider('KL β', 0, 0.03, 0.001, T.cfg.beta, v => v.toFixed(3), v => T.cfg.beta = v);
  [slG, slLR, slEnt, slBeta].forEach(s => sl.appendChild(s));
  left.appendChild(sl);
  const tg = el('div', 'ctrls'); tg.style.marginTop = '12px';
  tg.appendChild(toggle('std-normalize advantage', T.cfg.normalizeStd, v => T.cfg.normalizeStd = v));
  left.appendChild(tg);
  grid.appendChild(left);

  // RIGHT: rollout theater + prompts
  const right = el('div');
  const rc = el('div', 'card');
  rc.appendChild(Object.assign(el('h3'), { textContent: 'Group rollout theater' }));
  const rcsub = el('div', 'sub'); rcsub.textContent = 'one prompt · G sampled programs · group-relative advantage';
  rc.appendChild(rcsub);
  const rollsBox = el('div', 'rolls'); rc.appendChild(rollsBox);
  const rcInfo = el('div', 'kv'); rcInfo.style.marginTop = '10px'; rc.appendChild(rcInfo);
  const bResample = el('button', 'btn ghost', '⟳ new prompt'); bResample.style.marginTop = '10px';
  rc.appendChild(bResample);
  right.appendChild(rc);

  const pc = el('div', 'card'); pc.style.marginTop = '18px';
  pc.appendChild(Object.assign(el('h3'), { textContent: 'What the model answers now' }));
  pc.appendChild(Object.assign(el('div', 'sub'), { textContent: 'greedy program on sample training prompts' }));
  const promptsBox = el('div', 'prompts'); pc.appendChild(promptsBox);
  right.appendChild(pc);
  grid.appendChild(right);

  function renderRolls() {
    if (!focusPrompt) focusPrompt = T.state.dataset[Math.floor(T.state.rng() * T.state.dataset.length)];
    const p = focusPrompt;
    const trunk = G.forwardTrunk(T.policy, G.encode(p));
    const G_ = Math.min(T.cfg.group, 16);
    const rolls = [];
    const rng = G.makeRNG(1234 + T.step); // stable-ish per step
    for (let i = 0; i < G_; i++) {
      const o1 = G.sampleCat(trunk.pa, rng());
      const s1 = G.step1val(p.nums, o1);
      const pb = G.forwardHeadB(T.policy, G.buildCtx(T.policy, trunk.h, o1, s1));
      const o2 = G.sampleCat(pb, rng());
      const r = G.rewardFor(p, o1, o2, T.cfg);
      rolls.push({ o1, o2, r: r.r, val: r.val });
    }
    let mean = 0; rolls.forEach(q => mean += q.r); mean /= G_;
    let v = 0; rolls.forEach(q => v += (q.r - mean) ** 2); v /= G_; const std = Math.sqrt(v);
    rollsBox.innerHTML = '';
    rolls.forEach(q => {
      const adv = T.cfg.normalizeStd ? (q.r - mean) / (std + 1e-4) : (q.r - mean);
      const d = el('div', 'roll ' + (adv > 1e-6 ? 'pos' : adv < -1e-6 ? 'neg' : ''));
      d.innerHTML = `<div class="expr">${exprStr(p.nums, q.o1, q.o2)}</div>` +
        `<div class="rw">=${q.val} · r=${q.r.toFixed(2)}</div>` +
        `<div class="rw adv" style="color:${adv > 1e-6 ? 'var(--good)' : adv < -1e-6 ? 'var(--bad)' : 'var(--faint)'}">A=${adv >= 0 ? '+' : ''}${adv.toFixed(2)}</div>`;
      const bar = el('div', 'bar'); bar.style.width = Math.min(100, Math.abs(adv) * 40) + '%';
      bar.style.background = adv >= 0 ? 'var(--good)' : 'var(--bad)'; d.appendChild(bar);
      rollsBox.appendChild(d);
    });
    rcInfo.innerHTML = `prompt <b>${p.nums.join(' , ')}</b> → target <b>${p.target}</b> &nbsp; | &nbsp; group mean r = <b>${mean.toFixed(2)}</b>, std = <b>${std.toFixed(2)}</b>` +
      (std < 1e-8 ? ' &nbsp;<span style="color:var(--warn)">⚠ collapsed → zero advantage → no gradient</span>' : '');
  }
  function renderPrompts() {
    promptsBox.innerHTML = '';
    const ds = T.state.dataset;
    for (let i = 0; i < 6; i++) {
      const p = ds[i * Math.max(1, Math.floor(ds.length / 6)) % ds.length];
      const s = G.solve(T.policy, p);
      const row = el('div', 'prow');
      row.innerHTML = `<span class="q">${p.nums.join(' , ')} → ${p.target}</span>` +
        `<span class="a ${s.correct ? 'ok' : 'no'}">${exprStr(p.nums, s.o1, s.o2)}=${s.val} ${s.correct ? '✓' : '✗'}</span>`;
      promptsBox.appendChild(row);
    }
  }
  function redraw() {
    chart.draw([
      { data: T.hist.acc, color: '#3fe08f', w: 2.4 },
      { data: T.hist.reward, color: '#7c6cff' },
      { data: T.hist.ent, color: '#ffb84d' },
      { data: T.hist.kl.map(k => Math.min(1, k / 6)), color: '#ff7ab6', w: 1.6 },
    ], { xmax: Math.max(maxSteps, T.step), ymin: 0, ymax: 1 });
    sStep.set(T.step + '', '/ ' + maxSteps);
    sAcc.set('<span class="hl">' + (T._acc != null ? (T._acc * 100).toFixed(0) : '–') + '%</span>');
    sRew.set(fmt(T._last && T._last.avgReward, 2));
    sEnt.set('<span class="hlv">' + fmt(T._last && T._last.avgEntropy, 2) + '</span>', 'nats');
    sKL.set('<span class="hp">' + fmt(T._last && T._last.avgKL, 2) + '</span>');
    sZG.set(fmt(T._last && T._last.zeroGroupFrac * 100, 0) + '%');
  }
  function doStep() { trainerStep(T); if (T.step % 2 === 0) renderRolls(); renderPrompts(); redraw(); }

  bTrain.addEventListener('click', () => {
    running = !running; bTrain.textContent = running ? '❚❚ Pause' : '▶ Train';
    bTrain.classList.toggle('primary', !running);
    if (running) loop(() => {
      if (!running) return false;
      for (let k = 0; k < 2 && T.step < maxSteps; k++) trainerStep(T);
      renderRolls(); renderPrompts(); redraw();
      if (T.step >= maxSteps) { running = false; bTrain.textContent = '▶ Train'; bTrain.classList.add('primary'); return false; }
    });
  });
  bStep.addEventListener('click', doStep);
  bReset.addEventListener('click', () => {
    running = false; bTrain.textContent = '▶ Train'; bTrain.classList.add('primary');
    const keep = T.cfg; T = newTrainer(keep, 7, 32, 64); focusPrompt = null;
    renderRolls(); renderPrompts(); redraw();
  });
  bResample.addEventListener('click', () => { focusPrompt = T.state.dataset[Math.floor(Math.abs(T.state.rng()) * T.state.dataset.length)]; renderRolls(); });

  root.appendChild(noteEl('This is the DeepSeek-R1-Zero recipe in miniature. There are no example solutions anywhere — the policy discovers reasoning programs purely by trying groups of them and reinforcing the ones that verify. Watch <b>entropy</b> fall (exploration → exploitation), <b>KL</b> rise (the policy drifts from its random start), and <b>group-collapse</b> climb: once the policy is confident on a prompt, all rollouts agree and the advantage vanishes — GRPO’s built-in signal runs dry.'));
  renderRolls(); renderPrompts(); redraw();
});

/* ---------- Module 2: Group Advantage Anatomy ---------- */
mod('advantage', 'Group Advantage Anatomy', 'The critic-free baseline',
  'GRPO’s one trick: instead of a learned value network estimating “how good is this response,” it samples a GROUP of responses to the same prompt and scores each one relative to the group’s own average. Toggle rewards below and watch the advantages — and the learning signal — appear and vanish.',
  function (root) {
  let Gn = 8, normStd = true;
  let rewards = [1, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0];
  const grid = el('div', 'grid two'); root.appendChild(grid);

  const c1 = el('div', 'card');
  c1.appendChild(Object.assign(el('h3'), { textContent: 'The group' }));
  c1.appendChild(Object.assign(el('div', 'sub'), { textContent: 'click a rollout to flip its verifier reward (1 = solved, 0 = not)' }));
  const rb = el('div', 'rolls'); c1.appendChild(rb);
  const info = el('div', 'kv'); info.style.marginTop = '12px'; c1.appendChild(info);
  const sl = el('div', 'ctrls'); sl.style.marginTop = '14px';
  const slG = slider('group size G', 2, 16, 1, Gn, v => v.toFixed(0), v => { Gn = v; render(); });
  sl.appendChild(slG);
  c1.appendChild(sl);
  const tgs = el('div', 'ctrls'); tgs.style.marginTop = '10px';
  tgs.appendChild(toggle('std-normalize (÷σ)', normStd, v => { normStd = v; render(); }));
  const bAll1 = el('button', 'btn ghost', 'all solved'); const bAll0 = el('button', 'btn ghost', 'all fail'); const bMix = el('button', 'btn ghost', 'mix');
  tgs.appendChild(bAll1); tgs.appendChild(bAll0); tgs.appendChild(bMix);
  c1.appendChild(tgs);
  grid.appendChild(c1);

  const c2 = el('div', 'card');
  c2.appendChild(Object.assign(el('h3'), { textContent: 'The math' }));
  c2.appendChild(Object.assign(el('div', 'sub'), { textContent: 'group-relative advantage' }));
  const eq = el('div', 'eq');
  eq.innerHTML = `A<sub>i</sub> = ( r<sub>i</sub> − <span class="c">mean</span>(r) ) / ( <span class="c">std</span>(r) + ε )<br><span class="m"># the gradient step nudges π toward rollouts with A&gt;0, away from A&lt;0</span>`;
  c2.appendChild(eq);
  const canvas = el('canvas'); canvas.style.marginTop = '14px'; c2.appendChild(canvas);
  const advChart = Chart(canvas, { height: 200 });
  const takeaway = el('div'); c2.appendChild(takeaway);
  grid.appendChild(c2);

  function render() {
    const rs = rewards.slice(0, Gn);
    rb.innerHTML = '';
    let mean = 0; rs.forEach(r => mean += r); mean /= Gn;
    let v = 0; rs.forEach(r => v += (r - mean) ** 2); v /= Gn; const std = Math.sqrt(v);
    const advs = rs.map(r => normStd ? (r - mean) / (std + 1e-4) : (r - mean));
    rs.forEach((r, i) => {
      const adv = advs[i];
      const d = el('div', 'roll ' + (adv > 1e-6 ? 'pos' : adv < -1e-6 ? 'neg' : ''));
      d.style.cursor = 'pointer';
      d.innerHTML = `<div class="expr">rollout ${i + 1}</div><div class="rw">reward r=${r}</div>` +
        `<div class="rw adv" style="color:${adv > 1e-6 ? 'var(--good)' : adv < -1e-6 ? 'var(--bad)' : 'var(--faint)'}">A=${adv >= 0 ? '+' : ''}${adv.toFixed(2)}</div>`;
      d.addEventListener('click', () => { rewards[i] = rewards[i] ? 0 : 1; render(); });
      rb.appendChild(d);
    });
    const collapsed = std < 1e-8;
    info.innerHTML = `mean r = <b>${mean.toFixed(3)}</b> &nbsp; std = <b>${std.toFixed(3)}</b> &nbsp; Σ|A| = <b>${advs.reduce((a, b) => a + Math.abs(b), 0).toFixed(2)}</b>`;
    advChart.draw([{ data: advs.map((a, i) => a), color: '#7c6cff', w: 0 }].length ? [] : [], {}); // clear
    // custom bar draw
    drawBars(canvas, advs);
    takeaway.innerHTML = collapsed
      ? `<div class="note" style="border-color:var(--warn);background:rgba(255,184,77,.08)"><b>Group collapse.</b> Every rollout got the same reward, so every advantage is exactly zero. The policy gradient is <b>0</b> — this prompt teaches the model nothing this step. GRPO needs <b>variance within the group</b> to learn. This is why sparse binary rewards struggle early (all rollouts fail) and late (all rollouts succeed).</div>`
      : `<div class="note"><b>No value network needed.</b> The group’s own mean is the baseline that PPO would normally train a critic to estimate. Rollouts above average are reinforced; below average, suppressed. That is the entire idea — and it removes two of the four models classic RLHF juggled.</div>`;
  }
  function drawBars(cv, advs) {
    const ctx = cv.getContext('2d'); const dpr = Math.min(window.devicePixelRatio || 1, 2);
    const r = cv.getBoundingClientRect(); const W = r.width, H = 200; cv.width = W * dpr; cv.height = H * dpr; cv.style.height = H + 'px'; ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, W, H);
    const mid = H / 2; const n = advs.length; const bw = (W - 20) / n * 0.7; const gap = (W - 20) / n;
    const maxA = Math.max(1, ...advs.map(a => Math.abs(a)));
    ctx.strokeStyle = 'rgba(255,255,255,.12)'; ctx.beginPath(); ctx.moveTo(10, mid); ctx.lineTo(W - 10, mid); ctx.stroke();
    ctx.fillStyle = '#6b719c'; ctx.font = '9px ui-monospace'; ctx.textAlign = 'left'; ctx.fillText('A > 0  (reinforce)', 12, 14); ctx.fillText('A < 0  (suppress)', 12, H - 6);
    advs.forEach((a, i) => {
      const x = 12 + gap * i + (gap - bw) / 2; const h = (Math.abs(a) / maxA) * (mid - 22);
      ctx.fillStyle = a >= 0 ? '#3fe08f' : '#ff6b6b';
      if (a >= 0) ctx.fillRect(x, mid - h, bw, h); else ctx.fillRect(x, mid, bw, h);
    });
  }
  bAll1.addEventListener('click', () => { for (let i = 0; i < Gn; i++) rewards[i] = 1; render(); });
  bAll0.addEventListener('click', () => { for (let i = 0; i < Gn; i++) rewards[i] = 0; render(); });
  bMix.addEventListener('click', () => { const rng = G.makeRNG((Gn * 97 + 3) | 0); for (let i = 0; i < 16; i++) rewards[i] = rng() < 0.35 ? 1 : 0; render(); });
  render();
});

/* ---------- Module 3: The Aha Moment / Emergence ---------- */
mod('emergence', 'The Aha Moment', 'Where reasoning comes from',
  'DeepSeek-R1-Zero’s headline finding: with no supervised reasoning traces, the model spontaneously develops self-verification, reflection, and an “aha” pause — purely from RL. Here we surface the mechanical signature of that emergence: entropy collapse, the exploration→exploitation transition, and a policy sharpening from a fog of guesses into confident programs.',
  function (root) {
  const T = newTrainer(G.defaultCfg(), 21, 32, 64);
  const snaps = []; // sharpening snapshots
  const grid = el('div', 'grid two'); root.appendChild(grid);

  const c1 = el('div', 'card');
  c1.appendChild(Object.assign(el('h3'), { textContent: 'Emergence curve' }));
  c1.appendChild(Object.assign(el('div', 'sub'), { textContent: 'accuracy rising as exploration (entropy) is spent' }));
  const cv = el('canvas'); c1.appendChild(cv); const chart = Chart(cv, { height: 250 });
  c1.appendChild(legend([{ color: '#3fe08f', label: 'accuracy' }, { color: '#ffb84d', label: 'entropy (exploration budget)' }]));
  const phase = el('div', 'kv'); phase.style.marginTop = '10px'; c1.appendChild(phase);
  const bRun = el('button', 'btn primary', '▶ Run emergence'); bRun.style.marginTop = '12px'; c1.appendChild(bRun);
  grid.appendChild(c1);

  const c2 = el('div', 'card');
  c2.appendChild(Object.assign(el('h3'), { textContent: 'Policy sharpening' }));
  c2.appendChild(Object.assign(el('div', 'sub'), { textContent: 'confidence in the chosen program, one prompt, over training' }));
  const shBox = el('div'); shBox.style.display = 'flex'; shBox.style.flexDirection = 'column'; shBox.style.gap = '7px'; c2.appendChild(shBox);
  const ahaBox = el('div'); c2.appendChild(ahaBox);
  grid.appendChild(c2);

  const watch = T.state.dataset[3];
  function snapshot() {
    const s = G.solve(T.policy, watch);
    // confidence = pa[o1]*pb[o2]
    const conf = s.pa[s.o1] * s.pb[s.o2];
    snaps.push({ step: T.step, o1: s.o1, o2: s.o2, conf, correct: s.correct, val: s.val });
  }
  function renderSharp() {
    shBox.innerHTML = '';
    const show = snaps.filter((_, i) => i % Math.max(1, Math.floor(snaps.length / 9)) === 0).slice(-9);
    show.forEach(sn => {
      const row = el('div', 'prow');
      row.innerHTML = `<span class="q">step ${String(sn.step).padStart(3)}</span>` +
        `<span style="flex:1;margin:0 8px"><span style="display:inline-block;height:8px;border-radius:4px;background:${sn.correct ? 'var(--good)' : 'var(--bad)'};width:${(sn.conf * 100).toFixed(0)}%;min-width:2px"></span></span>` +
        `<span class="a">${exprStr(watch.nums, sn.o1, sn.o2)}=${sn.val} · ${(sn.conf * 100).toFixed(0)}%</span>`;
      shBox.appendChild(row);
    });
  }
  function renderCurve() {
    chart.draw([
      { data: T.hist.acc, color: '#3fe08f', w: 2.4 },
      { data: T.hist.ent, color: '#ffb84d' },
    ], { xmax: 300, ymin: 0, ymax: 1 });
    const e = T.hist.ent[T.hist.ent.length - 1] || 1;
    let ph = e > 0.75 ? '① exploration — trying many programs' : e > 0.35 ? '② transition — signal found, policy concentrating' : '③ exploitation — confident reasoning, exploration nearly spent';
    phase.innerHTML = `phase: <b>${ph}</b> &nbsp; · &nbsp; entropy ${fmt(T.hist.ent[T.hist.ent.length - 1], 2)} · acc ${fmt((T._acc || 0) * 100, 0)}%`;
  }
  bRun.addEventListener('click', () => {
    bRun.disabled = true; bRun.textContent = 'running…';
    snapshot();
    loop(() => {
      for (let k = 0; k < 2 && T.step < 300; k++) trainerStep(T);
      if (T.step % 10 === 0) snapshot();
      renderCurve(); renderSharp();
      if (T.step >= 300) { snapshot(); renderCurve(); renderSharp(); bRun.disabled = false; bRun.textContent = '▶ Run again'; showAha(); return false; }
    });
  });
  function showAha() {
    ahaBox.innerHTML = `<div class="note"><b>The mechanical “aha.”</b> Early on the policy is a fog — its probability mass spread across programs (high entropy). As verified rewards trickle in, mass collapses onto programs that work. In a full LLM this same collapse is what looks like the model “deciding to reconsider” — the RL objective simply makes previously-rare reasoning tokens (“wait, let me check…”) high-probability because groups containing them verified more often. No new capability is injected; RL <i>amplifies</i> reasoning that already had nonzero probability.</div>`;
  }
  renderCurve(); renderSharp();
  root.appendChild(noteEl('This is an honest, small-scale reconstruction. Our task is fixed two-step arithmetic, so “reasoning length” can’t grow the way it does in R1 — but the underlying driver, <b>entropy being converted into verified competence</b>, is exactly the same and fully visible here.'));
});

/* ---------- Module 4: PPO vs GRPO Arena ---------- */
mod('arena', 'PPO vs GRPO Arena', 'What GRPO removes',
  'Classic PPO estimates the baseline with a separate learned value network (a “critic”) — another whole model to train, store, and tune. GRPO throws it away and uses the group mean instead. Race them head-to-head on the same problems and the same policy-gradient machinery — only the baseline differs.',
  function (root) {
  const grid = el('div', 'grid two'); root.appendChild(grid);
  const c1 = el('div', 'card');
  c1.appendChild(Object.assign(el('h3'), { textContent: 'Head-to-head' }));
  c1.appendChild(Object.assign(el('div', 'sub'), { textContent: 'accuracy vs training step · identical policy, identical data' }));
  const cv = el('canvas'); c1.appendChild(cv); const chart = Chart(cv, { height: 250 });
  c1.appendChild(legend([{ color: '#7c6cff', label: 'GRPO (group baseline)' }, { color: '#ffb84d', label: 'PPO-lite (value-net baseline)' }]));
  const b = el('button', 'btn primary', '▶ Race'); b.style.marginTop = '12px'; c1.appendChild(b);
  const status = el('div', 'kv'); status.style.marginTop = '10px'; c1.appendChild(status);
  grid.appendChild(c1);

  const c2 = el('div', 'card');
  c2.appendChild(Object.assign(el('h3'), { textContent: 'The ledger' }));
  c2.appendChild(Object.assign(el('div', 'sub'), { textContent: 'why practitioners switched' }));
  const tbl = el('table', 'cmp');
  tbl.innerHTML = `<tr><th>property</th><th>PPO</th><th>GRPO</th></tr>
    <tr><td>baseline</td><td class="p">learned value net V(s)</td><td class="g">group mean</td></tr>
    <tr><td>models to train</td><td class="p">policy + critic (+ref +RM)</td><td class="g">policy (+ref +RM)</td></tr>
    <tr><td>extra params</td><td class="p" id="ppoParams">–</td><td class="g">0</td></tr>
    <tr><td>baseline bias early</td><td class="p">critic underfit → biased</td><td class="g">unbiased (Monte-Carlo)</td></tr>
    <tr><td>cost per prompt</td><td class="p">1 rollout + value fit</td><td class="g">G rollouts</td></tr></table>`;
  c2.appendChild(tbl);
  const varc = el('div'); c2.appendChild(varc);
  grid.appendChild(c2);

  b.addEventListener('click', () => {
    b.disabled = true; b.textContent = 'racing…';
    // GRPO learner
    const Tg = newTrainer(G.defaultCfg(), 5, 28, 48);
    // PPO-lite learner: same policy init + a value net; advantage = r - V(x)
    G.setRange(4);
    const rngP = G.makeRNG(5); const dsP = Tg.state.dataset; // same dataset
    const polP = G.makePolicy(48, rngP); const refP = G.clonePolicy(polP); const val = G.makeValue(G.makeRNG(77));
    const histP = [];
    const cfgP = G.defaultCfg();
    $('#ppoParams', tbl).textContent = '+' + (val.W1.length + val.b1.length + val.W2.length + 1) + ' (V-net)';
    function ppoStep() {
      const g = G.zeroGrad(polP); let vloss = 0; const invN = 1 / (cfgP.batch * 2);
      for (let bx = 0; bx < cfgP.batch; bx++) {
        const p = dsP[Math.floor(rngP() * dsP.length)]; const x = G.encode(p);
        const vb = G.valueForward(val, x).o;
        const trunk = G.forwardTrunk(polP, x);
        // 2 samples so we can measure variance fairly
        for (let s = 0; s < 2; s++) {
          const o1 = G.sampleCat(trunk.pa, rngP()); const s1 = G.step1val(p.nums, o1);
          const pb = G.forwardHeadB(polP, G.buildCtx(polP, trunk.h, o1, s1));
          const o2 = G.sampleCat(pb, rngP());
          const r = G.rewardFor(p, o1, o2, cfgP).r;
          const adv = r - vb; // value-net baseline
          const fwd = { h: trunk.h, pa: trunk.pa, ctx: G.buildCtx(polP, trunk.h, o1, s1), pb };
          G.accumPG(polP, x, fwd, o1, o2, adv * invN, g);
          G.accumEntropy(polP, x, fwd, cfgP.entropyW * invN, g);
          vloss += G.valueUpdate(val, x, r, 0.05);
        }
      }
      G.applyUpdate(polP, g, cfgP.lr);
    }
    loop(() => {
      for (let k = 0; k < 2; k++) { if (Tg.step < 300) trainerStep(Tg); if (histP.length < 302) { ppoStep(); histP.push(G.evaluate(polP, dsP)); } }
      chart.draw([
        { data: Tg.hist.acc, color: '#7c6cff', w: 2.4 },
        { data: histP, color: '#ffb84d', w: 2.4 },
      ], { xmax: 300, ymin: 0, ymax: 1 });
      status.innerHTML = `step <b>${Tg.step}</b> · GRPO acc <b class="hlv">${fmt((Tg._acc || 0) * 100, 0)}%</b> · PPO-lite acc <b style="color:var(--warn)">${fmt((histP[histP.length - 1] || 0) * 100, 0)}%</b>`;
      if (Tg.step >= 300) {
        b.disabled = false; b.textContent = '▶ Race again';
        varc.innerHTML = `<div class="note"><b>Same engine, different baseline.</b> GRPO’s Monte-Carlo group mean is unbiased from step one; the PPO critic must itself be learned and lags early, injecting bias while it catches up — all for an extra network. On tasks with a cheap verifier and affordable group sampling, that trade lands squarely in GRPO’s favor, which is exactly why the reasoning-model wave adopted it.</div>`;
        return false;
      }
    });
  });
  chart.draw([], { xmax: 300 });
});

/* ---------- Module 5: KL Leash & Over-optimization ---------- */
mod('klleash', 'The KL Leash', 'Staying close to home',
  'RL will happily wreck a model to squeeze out reward — drifting into degenerate policies that game the signal. The fix is a KL penalty tethering the policy to a frozen reference. Too loose and it over-optimizes; too tight and it can’t learn. Sweep β and see the whole frontier.',
  function (root) {
  const grid = el('div', 'grid two'); root.appendChild(grid);
  const c1 = el('div', 'card');
  c1.appendChild(Object.assign(el('h3'), { textContent: 'One run at your β' }));
  c1.appendChild(Object.assign(el('div', 'sub'), { textContent: 'reward vs KL(π‖π_ref) over training' }));
  const cv = el('canvas'); c1.appendChild(cv); const chart = Chart(cv, { height: 230 });
  c1.appendChild(legend([{ color: '#7c6cff', label: 'avg reward' }, { color: '#ff7ab6', label: 'KL to reference (÷4)' }]));
  const sl = el('div', 'ctrls'); sl.style.marginTop = '12px';
  let beta = 0.002;
  const slB = slider('KL β', 0, 0.02, 0.0005, beta, v => v.toFixed(4), v => beta = v);
  sl.appendChild(slB); c1.appendChild(sl);
  const bRun = el('button', 'btn primary', '▶ Train at β'); bRun.style.marginTop = '10px'; c1.appendChild(bRun);
  const st = el('div', 'kv'); st.style.marginTop = '10px'; c1.appendChild(st);
  grid.appendChild(c1);

  const c2 = el('div', 'card');
  c2.appendChild(Object.assign(el('h3'), { textContent: 'The β frontier' }));
  c2.appendChild(Object.assign(el('div', 'sub'), { textContent: 'final reward and final drift across β' }));
  const cv2 = el('canvas'); c2.appendChild(cv2);
  const bSweep = el('button', 'btn', '▶ Sweep β'); bSweep.style.marginTop = '12px'; c2.appendChild(bSweep);
  const frontierNote = el('div'); c2.appendChild(frontierNote);
  grid.appendChild(c2);

  function runOne(betaV, steps, seed) {
    const cfg = G.defaultCfg(); cfg.beta = betaV;
    const T = newTrainer(cfg, seed || 11, 28, 48);
    for (let s = 0; s < steps; s++) trainerStep(T);
    return T;
  }
  bRun.addEventListener('click', () => {
    bRun.disabled = true; bRun.textContent = 'training…';
    const cfg = G.defaultCfg(); cfg.beta = beta;
    const T = newTrainer(cfg, 11, 28, 48);
    loop(() => {
      for (let k = 0; k < 3 && T.step < 260; k++) trainerStep(T);
      chart.draw([
        { data: T.hist.reward, color: '#7c6cff', w: 2.2 },
        { data: T.hist.kl.map(k => Math.min(1, k / 4)), color: '#ff7ab6', w: 2 },
      ], { xmax: 260, ymin: 0, ymax: 1 });
      const kl = T.hist.kl[T.hist.kl.length - 1] || 0;
      st.innerHTML = `β=<b>${beta.toFixed(4)}</b> · reward <b class="hlv">${fmt(T._last && T._last.avgReward, 2)}</b> · KL <b class="hp">${fmt(kl, 2)}</b>`;
      if (T.step >= 260) { bRun.disabled = false; bRun.textContent = '▶ Train at β'; return false; }
    });
  });
  bSweep.addEventListener('click', () => {
    bSweep.disabled = true; bSweep.textContent = 'sweeping…';
    const betas = [0, 0.0005, 0.001, 0.002, 0.004, 0.008, 0.016];
    const pts = [];
    let i = 0;
    loop(() => {
      if (i < betas.length) {
        const T = runOne(betas[i], 220, 11);
        pts.push({ beta: betas[i], reward: T.hist.reward[T.hist.reward.length - 1], kl: T.hist.kl[T.hist.kl.length - 1] });
        i++;
        drawFrontier(cv2, pts);
        return true;
      }
      bSweep.disabled = false; bSweep.textContent = '▶ Sweep again';
      frontierNote.innerHTML = `<div class="note"><b>The leash is a dial, not a switch.</b> At β→0 the policy maximizes reward but drifts far (high KL) — fine on a verifiable toy, dangerous on a real model where drift means degenerate, hacked outputs. Crank β up and drift shrinks toward zero, but so does learning. Production RLHF/RLVR lives in the knee of this curve.</div>`;
      return false;
    });
  });
  function drawFrontier(cv, pts) {
    const ctx = cv.getContext('2d'); const dpr = Math.min(window.devicePixelRatio || 1, 2);
    const r = cv.getBoundingClientRect(); const W = r.width, H = 230; cv.width = W * dpr; cv.height = H * dpr; cv.style.height = H + 'px'; ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, W, H);
    const pad = { l: 42, r: 16, t: 16, b: 30 };
    const klMax = Math.max(1, ...pts.map(p => p.kl)) * 1.1;
    const xT = k => pad.l + (W - pad.l - pad.r) * (k / klMax);
    const yT = rw => (H - pad.b) + (pad.t - (H - pad.b)) * rw;
    ctx.strokeStyle = 'rgba(255,255,255,.06)';
    [0, .25, .5, .75, 1].forEach(v => { const y = yT(v); ctx.beginPath(); ctx.moveTo(pad.l, y); ctx.lineTo(W - pad.r, y); ctx.stroke(); ctx.fillStyle = '#6b719c'; ctx.font = '10px ui-monospace'; ctx.textAlign = 'right'; ctx.fillText(v.toFixed(2), pad.l - 5, y + 3); });
    ctx.textAlign = 'center'; ctx.fillText('KL drift →', W / 2, H - 8); ctx.save(); ctx.translate(12, H / 2); ctx.rotate(-Math.PI / 2); ctx.fillText('final reward', 0, 0); ctx.restore();
    // path
    ctx.strokeStyle = 'rgba(124,108,255,.5)'; ctx.lineWidth = 1.5; ctx.beginPath();
    pts.slice().sort((a, b) => a.kl - b.kl).forEach((p, i) => { const x = xT(p.kl), y = yT(p.reward); i ? ctx.lineTo(x, y) : ctx.moveTo(x, y); }); ctx.stroke();
    pts.forEach(p => { const x = xT(p.kl), y = yT(p.reward); ctx.fillStyle = '#00d4c8'; ctx.beginPath(); ctx.arc(x, y, 4, 0, 7); ctx.fill();
      ctx.fillStyle = '#9aa0c8'; ctx.font = '9px ui-monospace'; ctx.textAlign = 'left'; ctx.fillText('β=' + p.beta, x + 6, y - 5); });
  }
  chart.draw([], { xmax: 260 });
  drawFrontier(cv2, []);
});

/* ---------- Module 6: Reward Design Studio ---------- */
mod('verifier', 'Reward Design Studio', 'The verifier is the whole game',
  'In RLVR there is no reward model — just a verifier: a function that checks the answer. Its exact shape decides what the policy becomes. Compare a pure sparse verifier (1 if exactly right) against a dense shaped reward (partial credit for getting close), and watch how each rewrites the model’s incentives.',
  function (root) {
  const grid = el('div', 'grid two'); root.appendChild(grid);
  const c1 = el('div', 'card');
  c1.appendChild(Object.assign(el('h3'), { textContent: 'Sparse vs shaped' }));
  c1.appendChild(Object.assign(el('div', 'sub'), { textContent: 'exact-hit accuracy under each reward' }));
  const cv = el('canvas'); c1.appendChild(cv); const chart = Chart(cv, { height: 240 });
  c1.appendChild(legend([{ color: '#00d4c8', label: 'sparse verifier (binary)' }, { color: '#ff7ab6', label: 'dense shaping (partial credit)' }]));
  const b = el('button', 'btn primary', '▶ Compare'); b.style.marginTop = '12px'; c1.appendChild(b);
  const st = el('div', 'kv'); st.style.marginTop = '10px'; c1.appendChild(st);
  grid.appendChild(c1);

  const c2 = el('div', 'card');
  c2.appendChild(Object.assign(el('h3'), { textContent: 'Verifier inspector' }));
  c2.appendChild(Object.assign(el('div', 'sub'), { textContent: 'reward assigned to each candidate program of one prompt' }));
  const shOn = { on: false };
  const tg = el('div', 'ctrls'); tg.appendChild(toggle('dense shaping', false, v => { shOn.on = v; renderInspect(); })); c2.appendChild(tg);
  const insBox = el('div', 'rolls'); insBox.style.marginTop = '12px'; c2.appendChild(insBox);
  const bNew = el('button', 'btn ghost', '⟳ new prompt'); bNew.style.marginTop = '10px'; c2.appendChild(bNew);
  const insNote = el('div'); c2.appendChild(insNote);
  grid.appendChild(c2);

  G.setRange(4);
  let inspectP = G.makeDataset(G.makeRNG(4242), 40)[0];
  function renderInspect() {
    insBox.innerHTML = '';
    const cfg = G.defaultCfg(); cfg.shaping = shOn.on; cfg.shapeW = 0.6;
    for (let o1 = 0; o1 < 3; o1++) for (let o2 = 0; o2 < 3; o2++) {
      const rr = G.rewardFor(inspectP, o1, o2, cfg);
      const d = el('div', 'roll ' + (rr.correct ? 'pos' : ''));
      const intensity = Math.min(1, rr.r);
      d.style.background = rr.correct ? 'rgba(63,224,143,.12)' : `rgba(255,122,182,${(rr.r * 0.25).toFixed(2)})`;
      d.innerHTML = `<div class="expr">${exprStr(inspectP.nums, o1, o2)}</div><div class="rw">=${rr.val}</div><div class="rw adv">r=${rr.r.toFixed(2)}</div>`;
      insBox.appendChild(d);
    }
    insNote.innerHTML = shOn.on
      ? `<div class="note"><b>Dense reward = a hint… and a trap.</b> Near-misses now pay out, so early learning is faster — but the policy is also being told “close is good.” Push shaping too hard and it optimizes proximity instead of correctness: <b>reward hacking</b> the proxy. The verified exact-hit metric can even stall while reward keeps rising.</div>`
      : `<div class="note"><b>Pure verifier = honest but sparse.</b> Only the exactly-correct program pays. No proxy to hack — the reward <i>is</i> the objective — but the policy must stumble onto a hit before it learns anything, which is why exploration (entropy, group size) matters so much here.</div>`;
  }
  bNew.addEventListener('click', () => { inspectP = G.makeDataset(G.makeRNG((Math.abs(inspectP.target) * 131 + inspectP.nums[0] * 7 + 1) | 0), 40)[0]; renderInspect(); });
  b.addEventListener('click', () => {
    b.disabled = true; b.textContent = 'comparing…';
    const cfgS = G.defaultCfg(); cfgS.shaping = false;
    const cfgD = G.defaultCfg(); cfgD.shaping = true; cfgD.shapeW = 0.6;
    const Ts = newTrainer(cfgS, 33, 32, 64);
    const Td = newTrainer(cfgD, 33, 32, 64);
    loop(() => {
      for (let k = 0; k < 2; k++) { if (Ts.step < 300) trainerStep(Ts); if (Td.step < 300) trainerStep(Td); }
      chart.draw([
        { data: Ts.hist.acc, color: '#00d4c8', w: 2.4 },
        { data: Td.hist.acc, color: '#ff7ab6', w: 2.4 },
      ], { xmax: 300, ymin: 0, ymax: 1 });
      st.innerHTML = `sparse exact-hit <b class="hl">${fmt((Ts._acc || 0) * 100, 0)}%</b> · shaped exact-hit <b class="hp">${fmt((Td._acc || 0) * 100, 0)}%</b>`;
      if (Ts.step >= 300 && Td.step >= 300) { b.disabled = false; b.textContent = '▶ Compare again'; return false; }
    });
  });
  chart.draw([], { xmax: 300 });
  renderInspect();
});

function noteEl(html) { const d = el('div', 'note'); d.innerHTML = html; d.style.marginTop = '18px'; return d; }

/* ============================ ROUTER =============================== */
const tabrow = $('#tabrow'), main = $('#main');
let current = null;
MODULES.forEach((m, i) => {
  const t = el('div', 'tab'); t.innerHTML = `<span class="n">0${i + 1}</span>${m.title}`;
  t.addEventListener('click', () => show(i));
  tabrow.appendChild(t); m._tab = t;
});
function show(i) {
  stopAll();
  MODULES.forEach((m, j) => m._tab.classList.toggle('active', i === j));
  main.innerHTML = '';
  const m = MODULES[i];
  const sec = el('section', 'mod active');
  const head = el('div', 'modhead');
  head.innerHTML = `<div class="kicker">${m.kicker}</div><h2>${m.title}</h2><p>${m.desc}</p>`;
  sec.appendChild(head);
  main.appendChild(sec);
  m.mount(sec);
  current = i;
  window.scrollTo({ top: 0, behavior: 'instant' in window ? 'instant' : 'auto' });
}
show(0);
})();
