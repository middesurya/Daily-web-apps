/* =====================================================================
   DiffusionLMLab — application / UI layer.
   Relies on globals from engine.js: makeRNG, DiffLM, trainStepDiffusion,
   trainStepAR, sampleDiffusion, sampleAR, evalAccuracy, decode, alphaBar,
   lrAt, TASKS.
   ===================================================================== */
'use strict';
(function () {
const $ = id => document.getElementById(id);
const css = n => getComputedStyle(document.documentElement).getPropertyValue(n).trim();
const C = { acc: '#56e0c8', acc2: '#7aa2ff', acc3: '#c08bff', warn: '#ffb454', bad: '#ff6b6b',
  line: '#26344b', mut: '#8b9bb4', dim: '#5b6b85', bg2: '#0e131c', good: '#46e6a0' };

const App = {
  taskName: 'add',
  get task() { return TASKS[this.taskName]; },
  diff: null, diffCfg: null, ar: null,
  rng: makeRNG(1234567),
  training: false, arTraining: false,
  lossHist: [], accHist: [], arLossHist: [],
};

/* --------------------------- tabs ---------------------------------- */
const tabs = $('tabs');
tabs.addEventListener('click', e => {
  const b = e.target.closest('button'); if (!b) return;
  document.querySelectorAll('nav.tabs button').forEach(x => x.classList.toggle('active', x === b));
  const id = b.dataset.tab;
  document.querySelectorAll('.panel').forEach(p => p.classList.toggle('active', p.id === 'tab-' + id));
  if (id === 'intro') drawIntro();
  if (id === 'forward') renderForward();
  if (id === 'sample') renderSampleIdle();
  if (id === 'infill') renderInfill();
  if (id === 'arena') drawArLoss();
});

/* ---------------------- task selector ------------------------------ */
$('taskSeg').addEventListener('click', e => {
  const b = e.target.closest('button'); if (!b) return;
  if (b.dataset.task === App.taskName) return;
  App.taskName = b.dataset.task;
  document.querySelectorAll('#taskSeg button').forEach(x => x.classList.toggle('on', x === b));
  // models are vocab/length-specific -> invalidate on task switch
  App.diff = null; App.ar = null; App.diffCfg = null;
  App.lossHist = []; App.accHist = []; App.arLossHist = [];
  updateStatus(); refreshAll();
});
function refreshAll() {
  $('taskDesc').innerHTML = App.task.desc;
  applyTaskDefaults();
  renderForward(); resetTrainUI(); renderSampleIdle(); renderInfill();
  clearArena(); drawIntro();
}
// Sort-4 has more coupled free variables and needs more capacity/steps than Add.
function applyTaskDefaults() {
  const sort = App.taskName === 'sort';
  $('tdm').value = sort ? 64 : 48;
  $('tsteps').value = sort ? 2800 : 2600;
  $('tlr').value = 3;
  syncTrainLabels();
}

/* ----------------------- status indicators ------------------------- */
function updateStatus() {
  const d = $('dot-diff'), a = $('dot-ar');
  d.className = 'dot' + (App.diff ? ' ok' : '');
  a.className = 'dot' + (App.ar ? ' ok' : '');
  $('st-diff').textContent = App.diff ? `trained (gen ${App.diff._acc != null ? (App.diff._acc * 100).toFixed(0) : '?'}% · infill ${App.diff._inf != null ? (App.diff._inf * 100).toFixed(0) : '?'}%)` : 'untrained';
  $('st-ar').textContent = App.ar ? 'trained' : 'untrained';
}

/* ----------------------- token rendering --------------------------- */
function tokCells(container, ids, opts = {}) {
  const t = App.task; const fresh = opts.fresh || []; const clamp = opts.clamp || [];
  container.innerHTML = '';
  for (let i = 0; i < t.L; i++) {
    const el = document.createElement('div'); el.className = 'tok';
    const v = ids[i];
    if (t.FIXED[i] !== undefined) { el.classList.add('fixed'); el.textContent = t.VOCAB[v]; }
    else if (v === t.MASK) { el.classList.add('mask'); el.textContent = '·'; }
    else { el.textContent = t.VOCAB[v]; }
    if (fresh.includes(i)) el.classList.add('fresh');
    if (clamp.includes(i)) el.classList.add('clamp');
    if (opts.pos) { const p = document.createElement('span'); p.className = 'pos'; p.textContent = i; el.appendChild(p); }
    if (opts.onClick) { el.style.cursor = 'pointer'; el.dataset.i = i; }
    container.appendChild(el);
  }
  if (opts.onClick) container.onclick = e => { const c = e.target.closest('.tok'); if (c && c.dataset.i != null) opts.onClick(+c.dataset.i, e); };
}

/* =================================================================== */
/* 01 — FORWARD MASKING                                                 */
/* =================================================================== */
let fSample = null;
function newFSample() { fSample = App.task.sample(App.rng); }
function renderForward() {
  if (!fSample || fSample.length !== App.task.L) newFSample();
  drawForward();
}
function drawForward() {
  const t = App.task, sched = $('fsched').value, tt = +$('ft').value;
  $('lt').textContent = tt.toFixed(2);
  const keep = alphaBar(tt, sched);
  $('fkeep').textContent = keep.toFixed(2);
  // deterministic mask draw for this t using a per-position hash so the slider is smooth
  const masked = maskAt(fSample, tt, sched, fSeed);
  let nm = 0, free = 0;
  for (let i = 0; i < t.L; i++) { if (t.FIXED[i] !== undefined) continue; free++; if (masked[i] === t.MASK) nm++; }
  $('fmasked').textContent = `${nm} / ${free}`;
  // ladder of increasing t
  const lad = $('fladder'); lad.innerHTML = '';
  const levels = [0, 0.2, 0.4, 0.6, 0.8, 1.0];
  for (const lv of levels) {
    const row = document.createElement('div'); row.className = 'seqrow';
    const sl = document.createElement('span'); sl.className = 'sl'; sl.textContent = 't=' + lv.toFixed(1);
    const sc = document.createElement('div'); sc.className = 'toks'; sc.style.margin = '0';
    const mk = maskAt(fSample, lv, sched, fSeed);
    tokCells(sc, mk, {});
    row.appendChild(sl); row.appendChild(sc); lad.appendChild(row);
  }
  drawSchedule(tt, sched);
}
let fSeed = 0.371;
function maskAt(clean, tt, sched, seed) {
  const t = App.task; const keep = alphaBar(tt, sched); const out = Int32Array.from(clean);
  for (let i = 0; i < t.L; i++) {
    if (t.FIXED[i] !== undefined) continue;
    // stable pseudo-random threshold per position
    const h = Math.abs(Math.sin((i + 1) * 12.9898 + seed * 78.233) * 43758.5453) % 1;
    if (h > keep) out[i] = t.MASK;
  }
  return out;
}
function drawSchedule(tt, sched) {
  const cv = $('fcanvas'), ctx = cv.getContext('2d'); const W = cv.width, H = cv.height;
  ctx.clearRect(0, 0, W, H); const pad = 32;
  ctx.strokeStyle = C.line; ctx.lineWidth = 1;
  ctx.strokeRect(pad, 10, W - pad - 10, H - pad - 10);
  ctx.fillStyle = C.dim; ctx.font = '10px monospace';
  ctx.fillText('1', pad - 14, 16); ctx.fillText('0', pad - 14, H - pad - 8);
  ctx.fillText('t=0', pad, H - 12); ctx.fillText('t=1', W - 30, H - 12);
  ctx.fillText('keep ᾱ(t)', pad + 4, 24);
  const x = u => pad + u * (W - pad - 10);
  const y = v => (10) + (1 - v) * (H - pad - 20);
  for (const [s, col] of [['cosine', C.acc], ['linear', C.acc3]]) {
    ctx.strokeStyle = col; ctx.lineWidth = 2; ctx.beginPath();
    for (let i = 0; i <= 100; i++) { const u = i / 100; const v = alphaBar(u, s); if (i === 0) ctx.moveTo(x(u), y(v)); else ctx.lineTo(x(u), y(v)); }
    ctx.stroke();
  }
  // current t marker
  ctx.strokeStyle = C.warn; ctx.setLineDash([4, 4]); ctx.beginPath(); ctx.moveTo(x(tt), 10); ctx.lineTo(x(tt), H - pad - 10); ctx.stroke(); ctx.setLineDash([]);
  const v = alphaBar(tt, sched); ctx.fillStyle = C.warn; ctx.beginPath(); ctx.arc(x(tt), y(v), 4, 0, 7); ctx.fill();
}
$('ft').addEventListener('input', drawForward);
$('fsched').addEventListener('change', drawForward);
$('fresample').addEventListener('click', () => { newFSample(); fSeed = Math.random(); drawForward(); });

/* =================================================================== */
/* 02 — TRAIN                                                           */
/* =================================================================== */
['tdm','tlay','tlr','tsteps'].forEach(id => $(id).addEventListener('input', syncTrainLabels));
function syncTrainLabels() {
  $('ldm').textContent = $('tdm').value;
  $('llay').textContent = $('tlay').value;
  $('llr').textContent = (+$('tlr').value).toFixed(1) + 'e-3';
  $('lsteps').textContent = $('tsteps').value;
}
function resetTrainUI() {
  $('tstep').textContent = '0'; $('tloss').textContent = '—'; $('tacc').textContent = '—'; $('tsps').textContent = '—';
  $('tsamples').textContent = '— train to generate —';
  App.lossHist = []; App.accHist = []; drawTrain();
}
$('treset').addEventListener('click', () => { App.diff = null; App.diffCfg = null; updateStatus(); resetTrainUI(); });

let trainState = null;
$('ttrain').addEventListener('click', startTrain);
$('tstop').addEventListener('click', () => { App.training = false; });
function startTrain() {
  if (App.training) return;
  const cfg = { V: App.task.V, D: +$('tdm').value, H: 4, layers: +$('tlay').value, L: App.task.L };
  // H must divide D; clamp heads
  while (cfg.D % cfg.H !== 0) cfg.H--;
  App.diff = new DiffLM(cfg, App.rng); App.diffCfg = cfg;
  App.lossHist = []; App.accHist = [];
  const total = +$('tsteps').value, peak = (+$('tlr').value) * 1e-3, sched = $('tsched').value;
  trainState = { step: 0, total, peak, sched, t0: performance.now(), ema: 0, bestAcc: -1, best: null };
  App.training = true; $('ttrain').disabled = true; $('tstop').disabled = false; $('treset').disabled = true;
  updateStatus(); requestAnimationFrame(trainLoop);
}
function trainLoop() {
  if (!App.training) return finishTrain();
  const s = trainState, chunk = 18;
  for (let i = 0; i < chunk && s.step < s.total; i++) {
    const lr = lrAt(s.step, s.total, s.peak);
    const loss = trainStepDiffusion(App.diff, App.task, 16, App.rng, s.sched, lr);
    s.ema = s.ema === 0 ? loss : s.ema * 0.92 + loss * 0.08;
    s.step++;
  }
  App.lossHist.push(s.ema);
  if (s.step % 120 < chunk && s.step > 0) {
    const acc = evalAccuracy(App.task, 40, () => sampleDiffusion(App.diff, App.task, App.task.L, 'confidence', 0.01, App.rng));
    const inf = infillEval(App.diff, 40);
    App.accHist.push({ x: s.step, y: acc });
    App.diff._acc = acc; App.diff._inf = inf;
    // keep the checkpoint that is best at BOTH generating and infilling
    const score = Math.min(acc, inf) + 0.001 * (acc + inf);
    if (score > s.bestAcc) { s.bestAcc = score; s.best = App.diff.snapshot(); s.bestU = acc; s.bestI = inf; }
    if (acc > (s.bestUncond || 0)) s.bestUncond = acc;
    $('tacc').textContent = (acc * 100).toFixed(0) + '% · best ' + ((s.bestUncond || 0) * 100).toFixed(0) + '%';
    showSamples();
  }
  $('tstep').textContent = s.step;
  $('tloss').textContent = s.ema.toFixed(3);
  const sps = s.step / ((performance.now() - s.t0) / 1000);
  $('tsps').textContent = sps.toFixed(0);
  drawTrain();
  if (s.step >= s.total) { App.training = false; return finishTrain(); }
  requestAnimationFrame(trainLoop);
}
function finishTrain() {
  $('ttrain').disabled = false; $('tstop').disabled = true; $('treset').disabled = false;
  if (App.diff && trainState && trainState.best && trainState.bestAcc > 0) App.diff.restore(trainState.best);
  if (App.diff) {
    const acc = evalAccuracy(App.task, 150, () => sampleDiffusion(App.diff, App.task, App.task.L, 'confidence', 0.01, App.rng));
    const inf = infillEval(App.diff, 120);
    App.diff._acc = acc; App.diff._inf = inf; $('tacc').textContent = (acc * 100).toFixed(0) + '%';
    showSamples();
  }
  updateStatus();
}
function showSamples() {
  const out = [];
  for (let i = 0; i < 6; i++) {
    const { seq } = sampleDiffusion(App.diff, App.task, App.task.L, 'confidence', 0.01, App.rng);
    const ok = App.task.isCorrect(seq);
    out.push(`<span style="color:${ok ? C.good : C.bad}">${decode(App.task, seq)}</span>`);
  }
  $('tsamples').innerHTML = out.join('&nbsp;&nbsp;&nbsp;');
}
function drawTrain() {
  const cv = $('tcanvas'), ctx = cv.getContext('2d'), W = cv.width, H = cv.height; const pad = 34;
  ctx.clearRect(0, 0, W, H);
  ctx.strokeStyle = C.line; ctx.strokeRect(pad, 10, W - pad - 10, H - pad - 10);
  const x = u => pad + u * (W - pad - 10);
  // loss (left axis 0..maxloss)
  const lh = App.lossHist; const maxL = Math.max(2.7, ...lh.slice(0, 5), 0.1);
  ctx.fillStyle = C.dim; ctx.font = '10px monospace';
  ctx.fillText('loss', pad + 4, 22); ctx.fillText('acc', W - 60, 22);
  if (lh.length > 1) {
    ctx.strokeStyle = C.acc2; ctx.lineWidth = 1.8; ctx.beginPath();
    for (let i = 0; i < lh.length; i++) { const u = i / (lh.length - 1); const v = 1 - Math.min(1, lh[i] / maxL); const yy = 10 + (1 - v) * (H - pad - 20); i ? ctx.lineTo(x(u), yy) : ctx.moveTo(x(u), yy); }
    ctx.stroke();
  }
  // accuracy (right axis 0..1), x by step fraction
  const ah = App.accHist, total = trainState ? trainState.total : 1;
  if (ah.length > 1) {
    ctx.strokeStyle = C.acc; ctx.lineWidth = 2; ctx.beginPath();
    for (let i = 0; i < ah.length; i++) { const u = ah[i].x / total; const yy = 10 + (1 - ah[i].y) * (H - pad - 20); i ? ctx.lineTo(x(u), yy) : ctx.moveTo(x(u), yy); }
    ctx.stroke();
    const last = ah[ah.length - 1]; ctx.fillStyle = C.acc; ctx.beginPath(); ctx.arc(x(last.x / total), 10 + (1 - last.y) * (H - pad - 20), 3, 0, 7); ctx.fill();
  }
  ctx.fillStyle = C.dim; ctx.fillText('0', pad - 8, H - pad - 6); ctx.fillText('steps →', W / 2 - 20, H - 12);
}

/* =================================================================== */
/* 03 — PARALLEL DENOISING                                              */
/* =================================================================== */
function needDiff(elId) {
  if (App.diff) return true;
  const el = $(elId); if (el) el.innerHTML = '<div class="note">No trained model yet. Go to <b>Module 02</b> and hit <b>Train</b> first.</div>';
  return false;
}
['sds','stemp'].forEach(id => $(id).addEventListener('input', () => {
  $('lds').textContent = $('sds').value === String(App.task.L) ? 'full (' + App.task.L + ')' : $('sds').value;
  $('ltemp').textContent = (+$('stemp').value).toFixed(2);
}));
function renderSampleIdle() {
  $('sds').max = App.task.L; $('sds').value = App.task.L;
  $('lds').textContent = 'full (' + App.task.L + ')'; $('ltemp').textContent = (+$('stemp').value).toFixed(2);
  if (!App.diff) { $('straj').innerHTML = '<div class="note">Train a model in <b>Module 02</b> to generate.</div>'; }
}
$('sgen').addEventListener('click', () => { if (needDiff('straj')) runSample(); });
let autoTimer = null;
$('sauto').addEventListener('click', () => {
  if (autoTimer) { clearInterval(autoTimer); autoTimer = null; $('sauto').textContent = '▷ Auto-play'; return; }
  if (!needDiff('straj')) return;
  $('sauto').textContent = '⏸ Stop'; autoTimer = setInterval(runSample, 1400);
});
function runSample() {
  const steps = +$('sds').value, strat = $('sstrat').value, temp = +$('stemp').value;
  const r = sampleDiffusion(App.diff, App.task, steps, strat, temp, App.rng);
  $('snfe').textContent = r.history.length - 1;
  const ok = App.task.isCorrect(r.seq);
  $('sok').innerHTML = `<span style="color:${ok ? C.good : C.bad}">${decode(App.task, r.seq)} ${ok ? '✓' : '✗'}</span>`;
  drawTraj($('straj'), r.history);
  drawConf(r.history[r.history.length - 1]);
}
function drawTraj(container, history) {
  container.innerHTML = '';
  for (const h of history) {
    const row = document.createElement('div'); row.className = 'seqrow';
    const sl = document.createElement('span'); sl.className = 'sl'; sl.textContent = h.step === 0 ? 'init' : 'step ' + h.step;
    const sc = document.createElement('div'); sc.className = 'toks'; sc.style.margin = '0';
    tokCells(sc, h.seq, { fresh: h.justFilled });
    row.appendChild(sl); row.appendChild(sc); container.appendChild(row);
  }
}
function drawConf(step) {
  const cv = $('scanvas'), ctx = cv.getContext('2d'), W = cv.width, H = cv.height;
  ctx.clearRect(0, 0, W, H);
  if (!step || !step.conf) { ctx.fillStyle = C.dim; ctx.font = '11px monospace'; ctx.fillText('confidence shown during multi-step generation', 14, H / 2); return; }
  const t = App.task; const bw = (W - 20) / t.L;
  for (let i = 0; i < t.L; i++) {
    const c = step.conf[i];
    ctx.fillStyle = C.bg2; ctx.fillRect(10 + i * bw, 10, bw - 4, H - 40);
    if (c != null) { ctx.fillStyle = C.acc; ctx.globalAlpha = .25 + .75 * c; ctx.fillRect(10 + i * bw, 10 + (1 - c) * (H - 40), bw - 4, c * (H - 40)); ctx.globalAlpha = 1; }
    ctx.fillStyle = C.mut; ctx.font = '10px monospace'; ctx.textAlign = 'center';
    ctx.fillText(t.VOCAB[step.seq[i]], 10 + i * bw + (bw - 4) / 2, H - 12);
  }
  ctx.textAlign = 'left';
}
$('sstrat').addEventListener('change', () => { if (App.diff) runSample(); });

/* =================================================================== */
/* 04 — AR vs DIFFUSION                                                 */
/* =================================================================== */
let arState = null;
$('artrain').addEventListener('click', () => {
  if (!App.diffCfg) { $('arinfill').innerHTML = '<span style="color:' + C.warn + '">Train the diffusion model in Module 02 first (the AR twin copies its size).</span>'; return; }
  if (App.arTraining) return;
  App.ar = new DiffLM(App.diffCfg, App.rng); App.arLossHist = [];
  // AR (causal next-token) converges faster & more stably than the diffusion LM.
  arState = { step: 0, total: App.taskName === 'sort' ? 2200 : 1600, peak: 3e-3, t0: performance.now(), ema: 0, bestAcc: -1, best: null };
  App.arTraining = true; $('artrain').disabled = true; $('arstop').disabled = false; arLoop();
});
$('arstop').addEventListener('click', () => { App.arTraining = false; });
function arLoop() {
  if (!App.arTraining) return finishAr();
  const s = arState, chunk = 18;
  for (let i = 0; i < chunk && s.step < s.total; i++) {
    const lr = lrAt(s.step, s.total, s.peak);
    const loss = trainStepAR(App.ar, App.task, 16, App.rng, lr);
    s.ema = s.ema === 0 ? loss : s.ema * 0.92 + loss * 0.08; s.step++;
  }
  App.arLossHist.push(s.ema);
  if (s.step % 120 < chunk && s.step > 0) {
    const acc = evalAccuracy(App.task, 40, () => sampleAR(App.ar, App.task, 0.01, App.rng));
    if (acc > s.bestAcc) { s.bestAcc = acc; s.best = App.ar.snapshot(); }
  }
  $('arstep').textContent = s.step; $('arloss').textContent = s.ema.toFixed(3);
  drawArLoss();
  if (s.step >= s.total) { App.arTraining = false; return finishAr(); }
  requestAnimationFrame(arLoop);
}
function finishAr() {
  if (App.ar && arState && arState.best && arState.bestAcc > 0) App.ar.restore(arState.best);
  $('artrain').disabled = false; $('arstop').disabled = true; updateStatus();
}
function drawArLoss() {
  const cv = $('arcanvas'); if (!cv) return; const ctx = cv.getContext('2d'), W = cv.width, H = cv.height;
  ctx.clearRect(0, 0, W, H); ctx.strokeStyle = C.line; ctx.strokeRect(2, 2, W - 4, H - 4);
  const lh = App.arLossHist; if (lh.length < 2) return; const maxL = Math.max(2.7, lh[0]);
  ctx.strokeStyle = C.acc3; ctx.lineWidth = 1.8; ctx.beginPath();
  for (let i = 0; i < lh.length; i++) { const u = i / (lh.length - 1); const yy = 4 + Math.min(1, lh[i] / maxL) * (H - 8); i ? ctx.lineTo(2 + u * (W - 4), yy) : ctx.moveTo(2 + u * (W - 4), yy); }
  ctx.stroke();
}
function clearArena() {
  ['m-ar-acc','m-df-acc','m-df2-acc','m-ar-nfe','m-df-nfe','m-df2-nfe','m-ar-inf','m-df-inf'].forEach(id => { const e = $(id); if (e) e.textContent = '—'; });
  $('arinfill').textContent = 'run a comparison to see a worked infilling example';
  $('arstep').textContent = '0'; $('arloss').textContent = '—'; drawArLoss();
}
$('arrun').addEventListener('click', () => {
  if (!App.diff) { $('arinfill').innerHTML = '<span style="color:' + C.warn + '">Train the diffusion model (Module 02) first.</span>'; return; }
  if (!App.ar) { $('arinfill').innerHTML = '<span style="color:' + C.warn + '">Train the AR twin (left) first.</span>'; return; }
  const N = 200, t = App.task;
  const arAcc = evalAccuracy(t, N, () => sampleAR(App.ar, t, 0.01, App.rng));
  const dfAcc = evalAccuracy(t, N, () => sampleDiffusion(App.diff, t, t.L, 'confidence', 0.01, App.rng));
  const df2Acc = evalAccuracy(t, N, () => sampleDiffusion(App.diff, t, 2, 'confidence', 0.01, App.rng));
  $('m-ar-acc').innerHTML = pct(arAcc); $('m-df-acc').innerHTML = pct(dfAcc); $('m-df2-acc').innerHTML = pct(df2Acc);
  // NFEs — measure actual forward passes (diffusion stops once all filled)
  const free = freeCount();
  const dfFull = sampleDiffusion(App.diff, t, t.L, 'confidence', 0.01, App.rng);
  const df2 = sampleDiffusion(App.diff, t, 2, 'confidence', 0.01, App.rng);
  $('m-ar-nfe').textContent = free; $('m-df-nfe').textContent = dfFull.history.length - 1; $('m-df2-nfe').textContent = df2.history.length - 1;
  // infilling: reveal first & last free token, hide the middle
  const inf = infillTest(N);
  $('m-ar-inf').innerHTML = pct(inf.ar); $('m-df-inf').innerHTML = pct(inf.diff);
  $('arinfill').innerHTML = inf.example;
});
function pct(x) { const c = x > .85 ? C.good : x > .5 ? C.warn : C.bad; return `<b style="color:${c}">${(x * 100).toFixed(1)}%</b>`; }
function freeCount() { const t = App.task; let n = 0; for (let i = 0; i < t.L; i++) if (t.FIXED[i] === undefined) n++; return n; }
function infillTest(N) {
  const t = App.task;
  // Hide exactly the token whose decisive clue lies to its RIGHT, reveal the
  // rest. A left-to-right model cannot use that right-side context; diffusion can.
  const hide = t.infillHide;
  let arOk = 0, dfOk = 0, example = '';
  for (let k = 0; k < N; k++) {
    const clean = t.sample(App.rng);
    const clamp = Int32Array.from(clean); clamp[hide] = t.MASK;
    // diffusion respects clamp & both-side context
    const d = sampleDiffusion(App.diff, t, t.L, 'confidence', 0.01, App.rng, clamp);
    const dOk = t.isCorrect(d.seq) && consistent(d.seq, clamp);
    // AR can only use left context; clamp still forces revealed cells but the
    // right reveal sits AFTER the holes, so AR can't condition on it.
    const a = sampleAR(App.ar, t, 0.01, App.rng, clamp);
    const aOk = t.isCorrect(a.seq) && consistent(a.seq, clamp);
    if (dOk) dfOk++; if (aOk) arOk++;
    if (k === 0) {
      example = `prompt&nbsp; <b>${decode(t, clampShow(clamp))}</b><br>` +
        `<span class="col-ar">AR&nbsp;&nbsp;→ ${decode(t, a.seq)} ${aOk ? '✓' : '✗'}</span><br>` +
        `<span class="col-diff">diff → ${decode(t, d.seq)} ${dOk ? '✓' : '✗'}</span>`;
    }
  }
  return { ar: arOk / N, diff: dfOk / N, example };
}
function clampShow(clamp) { const t = App.task; const s = Int32Array.from(clamp); for (const k in t.FIXED) s[k] = t.FIXED[k]; return s; }
function consistent(seq, clamp) { const t = App.task; for (let i = 0; i < t.L; i++) if (clamp[i] !== t.MASK && seq[i] !== clamp[i]) return false; return true; }
// infill accuracy: hide the decisive token, reveal the rest; used to select a
// checkpoint that is good at BOTH unconditional generation and infilling.
function infillEval(model, n) {
  const t = App.task; let ok = 0;
  for (let k = 0; k < n; k++) {
    const clean = t.sample(App.rng); const clamp = Int32Array.from(clean); clamp[t.infillHide] = t.MASK;
    const r = sampleDiffusion(model, t, t.L, 'confidence', 0.01, App.rng, clamp);
    if (t.isCorrect(r.seq) && consistent(r.seq, clamp)) ok++;
  }
  return ok / n;
}

/* =================================================================== */
/* 05 — STEPS vs QUALITY                                                */
/* =================================================================== */
$('scn').addEventListener('input', () => $('lsn').textContent = $('scn').value);
$('sctemp').addEventListener('input', () => $('lstemp2').textContent = (+$('sctemp').value).toFixed(2));
$('scrun').addEventListener('click', () => {
  if (!App.diff) { alert('Train the diffusion model in Module 02 first.'); return; }
  const n = +$('scn').value, temp = +$('sctemp').value, t = App.task;
  const conf = [], rand = [];
  for (let s = 1; s <= t.L; s++) {
    conf.push(evalAccuracy(t, n, () => sampleDiffusion(App.diff, t, s, 'confidence', temp, App.rng)));
    rand.push(evalAccuracy(t, n, () => sampleDiffusion(App.diff, t, s, 'random', temp, App.rng)));
  }
  drawScaling(conf, rand);
  const best = Math.max(...conf); $('scbest').textContent = (best * 100).toFixed(0) + '%';
  let cheap = t.L; for (let i = 0; i < conf.length; i++) if (conf[i] >= 0.95 * best && best > 0) { cheap = i + 1; break; }
  $('sccheap').textContent = best > 0 ? cheap + ' steps' : '—';
});
function drawScaling(conf, rand) {
  const cv = $('sccanvas'), ctx = cv.getContext('2d'), W = cv.width, H = cv.height; const pad = 40;
  ctx.clearRect(0, 0, W, H); ctx.strokeStyle = C.line; ctx.strokeRect(pad, 10, W - pad - 10, H - pad - 10);
  ctx.fillStyle = C.dim; ctx.font = '10px monospace';
  ctx.fillText('100%', 6, 16); ctx.fillText('0%', 16, H - pad - 6); ctx.fillText('denoising steps T →', W / 2 - 50, H - 12);
  const n = conf.length; const x = i => pad + (n === 1 ? .5 : i / (n - 1)) * (W - pad - 10);
  const y = v => 10 + (1 - v) * (H - pad - 20);
  for (let i = 0; i < n; i++) { ctx.fillStyle = C.dim; ctx.fillText(String(i + 1), x(i) - 3, H - pad + 6); }
  for (const [arr, col] of [[rand, C.acc3], [conf, C.acc]]) {
    ctx.strokeStyle = col; ctx.lineWidth = 2.2; ctx.beginPath();
    for (let i = 0; i < n; i++) { i ? ctx.lineTo(x(i), y(arr[i])) : ctx.moveTo(x(i), y(arr[i])); } ctx.stroke();
    ctx.fillStyle = col; for (let i = 0; i < n; i++) { ctx.beginPath(); ctx.arc(x(i), y(arr[i]), 3, 0, 7); ctx.fill(); }
  }
}

/* =================================================================== */
/* 06 — INFILLING STUDIO                                                */
/* =================================================================== */
let ifPrompt = null; // Int32Array with MASK for free, value for pinned
function initIfPrompt() { ifPrompt = new Int32Array(App.task.L).fill(App.task.MASK); for (const k in App.task.FIXED) ifPrompt[k] = App.task.FIXED[k]; }
function renderInfill() {
  if (!ifPrompt || ifPrompt.length !== App.task.L) initIfPrompt();
  const t = App.task;
  const clampIdx = []; for (let i = 0; i < t.L; i++) if (ifPrompt[i] !== t.MASK && t.FIXED[i] === undefined) clampIdx.push(i);
  tokCells($('ifprompt'), ifPrompt, { clamp: clampIdx, onClick: ifClick });
  if ($('ifsteps').max !== String(t.L)) { $('ifsteps').max = t.L; $('ifsteps').value = t.L; }
  $('lifs').textContent = $('ifsteps').value === String(t.L) ? 'full' : $('ifsteps').value;
}
function ifClick(i, e) {
  const t = App.task; if (t.FIXED[i] !== undefined) return;
  if (e.shiftKey) { ifPrompt[i] = t.MASK; }
  else {
    let v = ifPrompt[i] === t.MASK ? 0 : ifPrompt[i] + 1;
    // only cycle through digit values (0..9) for these tasks
    if (v > 9) v = t.MASK;
    ifPrompt[i] = v;
  }
  renderInfill();
}
$('ifsteps').addEventListener('input', () => $('lifs').textContent = $('ifsteps').value === String(App.task.L) ? 'full' : $('ifsteps').value);
$('ifclear').addEventListener('click', () => { initIfPrompt(); renderInfill(); $('iftraj').innerHTML = ''; $('ifok').textContent = '—'; $('ifcons').textContent = '—'; });
$('ifex').addEventListener('click', () => {
  const t = App.task; initIfPrompt();
  // reverse-reasoning demo: pin a real example except the decisive token, whose
  // clue is to its right (Add: solve for operand b; Sort: solve for an input).
  const clean = t.sample(App.rng);
  for (let i = 0; i < t.L; i++) if (t.FIXED[i] === undefined) ifPrompt[i] = clean[i];
  ifPrompt[t.infillHide] = t.MASK;
  renderInfill();
});
$('ifgen').addEventListener('click', () => {
  if (!App.diff) { $('iftraj').innerHTML = '<div class="note">Train a model in <b>Module 02</b> first.</div>'; return; }
  const t = App.task, steps = +$('ifsteps').value;
  const clamp = Int32Array.from(ifPrompt);
  const r = sampleDiffusion(App.diff, t, steps, 'confidence', 0.01, App.rng, clamp);
  drawTraj($('iftraj'), r.history);
  const ok = t.isCorrect(r.seq), cons = consistent(r.seq, clamp);
  $('ifok').innerHTML = `<span style="color:${ok ? C.good : C.bad}">${ok ? 'valid ✓' : 'invalid ✗'}</span>`;
  $('ifcons').innerHTML = `<span style="color:${cons ? C.good : C.bad}">${cons ? 'yes' : 'no'}</span>`;
});

/* =================================================================== */
/* INTRO animation                                                     */
/* =================================================================== */
let introHist = null, introIdx = 0, introTimer = null;
function drawIntro() {
  if (!App.diff) { $('introStatus').textContent = 'train a model in Module 02 to animate'; $('introViz').innerHTML = '<div class="mini">— awaiting a trained model —</div>'; return; }
  const r = sampleDiffusion(App.diff, App.task, App.task.L, 'confidence', 0.01, App.rng);
  introHist = r.history; introIdx = 0; $('introStatus').textContent = '';
  if (introTimer) clearInterval(introTimer);
  introTimer = setInterval(() => {
    if (!introHist) return; const h = introHist[introIdx];
    tokCells($('introViz'), h.seq, { fresh: h.justFilled });
    introIdx++; if (introIdx >= introHist.length) { clearInterval(introTimer); introTimer = setTimeout(() => { if ($('tab-intro').classList.contains('active')) drawIntro(); }, 1600); }
  }, 520);
}
$('introPlay').addEventListener('click', drawIntro);

/* --------------------------- boot ---------------------------------- */
function boot() {
  document.querySelectorAll('#taskSeg button').forEach(x => x.classList.toggle('on', x.dataset.task === App.taskName));
  $('taskDesc').innerHTML = App.task.desc;
  applyTaskDefaults(); updateStatus(); renderForward(); resetTrainUI(); renderSampleIdle(); renderInfill();
  drawIntro();
}
boot();
})();
