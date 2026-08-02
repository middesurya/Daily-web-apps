/* =====================================================================
   DiffuLab UI controller. Drives the engine exposed on window.DiffuLab.
   ===================================================================== */
"use strict";
(function () {
const D = window.DiffuLab;
const { makeRNG, DiffuLM, generate, ITOS, STOI, MASK, NUM, L, validIdx, NUMSET, DATA } = D;

const $ = s => document.querySelector(s);
const toast = (() => { const el = $('#toast'); let t; return m => { el.textContent = m; el.classList.add('show'); clearTimeout(t); t = setTimeout(() => el.classList.remove('show'), 2200); }; })();
$('#fdate').textContent = new Date().toISOString().slice(0, 10);

// ---------- load pretrained weights ----------
const rng = makeRNG(20260802);
let model = new DiffuLM(makeRNG(1234));   // same seed used in training (structure only)
let PRETRAINED = null;

function loadPretrained() {
  const raw = document.getElementById('weights').textContent.trim();
  if (!raw || raw.indexOf('__WEIGHTS') === 0) return false;
  try {
    const bin = atob(raw);
    const bytes = new Uint8Array(bin.length);
    for (let i = 0; i < bin.length; i++) bytes[i] = bin.charCodeAt(i);
    const f32 = new Float32Array(bytes.buffer);
    let off = 0;
    for (const p of model.params) { for (let i = 0; i < p.data.length; i++) p.data[i] = f32[off++]; }
    PRETRAINED = f32;
    return true;
  } catch (e) { console.warn('weight load failed', e); return false; }
}
function restorePretrained() {
  if (!PRETRAINED) return false;
  let off = 0;
  for (const p of model.params) { for (let i = 0; i < p.data.length; i++) p.data[i] = PRETRAINED[off++]; }
  model.optInit();
  return true;
}
const hasWeights = loadPretrained();

// =====================================================================
// helper: render a token strip
// =====================================================================
function word(i) { return i === MASK ? '[MASK]' : ITOS[i]; }
function confColor(c) {
  if (c == null) return null;
  // interpolate mask-blue -> teal by confidence
  const t = Math.max(0, Math.min(1, c));
  const a = [14, 26, 41], b = [94, 234, 212];
  const mix = a.map((x, k) => Math.round(x + (b[k] - x) * t));
  return `rgb(${mix[0]},${mix[1]},${mix[2]})`;
}
function makeStrip(container, idx, opts) {
  opts = opts || {};
  container.innerHTML = '';
  for (let i = 0; i < L; i++) {
    const cell = document.createElement('div');
    cell.className = 'cell';
    const masked = idx[i] === MASK;
    if (masked) cell.classList.add('masked');
    else cell.classList.add('revealed');
    if (opts.frozen && opts.frozen[i]) { cell.classList.remove('revealed'); cell.classList.add('frozen'); }
    if (opts.just && opts.just.indexOf(i) >= 0) cell.classList.add('just');
    if (opts.clickable) cell.classList.add('clickable');
    if (!masked && opts.conf && opts.conf[i] != null) {
      cell.style.background = `linear-gradient(180deg, ${confColor(opts.conf[i])}, #0e1a29)`;
    }
    const pos = document.createElement('div'); pos.className = 'pos'; pos.textContent = ['A', 'op', 'B', '=', 'C'][i];
    const w = document.createElement('div'); w.className = 'w'; w.textContent = masked ? '▨▨▨' : word(idx[i]);
    cell.appendChild(pos); cell.appendChild(w);
    if (opts.conf && opts.conf[i] != null && !masked) {
      const cf = document.createElement('div'); cf.className = 'cf'; cf.textContent = (opts.conf[i] * 100).toFixed(0) + '%';
      cell.appendChild(cf);
    }
    if (opts.onCell) cell.addEventListener('click', () => opts.onCell(i, cell));
    container.appendChild(cell);
  }
}
function seqHTML(idx) {
  return idx.map(i => i === MASK ? '<span class="m">▨</span>' : `<span class="n">${ITOS[i]}</span>`).join(' ');
}

// =====================================================================
// diagram (static)
// =====================================================================
(function () {
  const steps = [
    [1, 1, 1, 1, 1], [0, 1, 1, 1, 0], [0, 1, 0, 1, 0], [0, 0, 0, 0, 0]
  ]; // 1 = masked
  const labels = ['all masked', 'operator locks', 'operands', 'answer solved'];
  const words = ['three', 'plus', 'four', 'equals', 'seven'];
  const host = $('#diagram');
  steps.forEach((s, si) => {
    const wrap = document.createElement('div'); wrap.className = 'dstep';
    const row = document.createElement('div'); row.className = 'dtok';
    s.forEach((m, i) => { const sp = document.createElement('span'); sp.className = m ? 'm' : 'f'; sp.textContent = m ? '▨' : words[i].slice(0, 3); row.appendChild(sp); });
    const lbl = document.createElement('div'); lbl.className = 'dlbl'; lbl.textContent = labels[si];
    wrap.appendChild(row); wrap.appendChild(lbl); host.appendChild(wrap);
    if (si < steps.length - 1) { const ar = document.createElement('div'); ar.className = 'arrow'; ar.textContent = '→'; host.appendChild(ar); }
  });
})();

// =====================================================================
// THEATER
// =====================================================================
const theater = {
  idx: new Array(L).fill(MASK), traj: null, ptr: 0, playing: false, timer: null
};
function theaterReset() {
  theater.idx = new Array(L).fill(MASK); theater.traj = null; theater.ptr = 0;
  makeStrip($('#strip'), theater.idx, {});
  $('#stStep').textContent = '0'; $('#stMask').textContent = L; $('#stSent').textContent = '— — —';
  $('#traj').innerHTML = ''; $('#verdict').innerHTML = '';
}
function buildTheaterRun() {
  const temp = parseFloat($('#temp').value), rev = parseInt($('#reveal').value);
  const g = generate(model, rng, null, temp, rev);
  theater.traj = g.traj; theater.ptr = 0; theater.idx = new Array(L).fill(MASK);
  $('#traj').innerHTML = '';
}
function theaterRenderStep(step, isFinal) {
  theater.idx = step.after.slice();
  makeStrip($('#strip'), theater.idx, { just: step.reveal, conf: step.conf });
  $('#stStep').textContent = theater.ptr;
  const nm = theater.idx.filter(x => x === MASK).length;
  $('#stMask').textContent = nm;
  $('#stSent').textContent = theater.idx.map(word).map(w => w === '[MASK]' ? '▨' : w).join(' ');
  // trajectory log
  const row = document.createElement('div'); row.className = 'row';
  const revWords = step.reveal.map(i => ITOS[step.after[i]]).join(', ');
  row.innerHTML = `<span class="t">t=${theater.ptr}</span><span class="seq">${seqHTML(step.after)}</span><span class="rv">+ ${revWords}</span>`;
  $('#traj').appendChild(row); $('#traj').scrollTop = $('#traj').scrollHeight;
  if (isFinal) {
    const ok = validIdx(theater.idx);
    const v = $('#verdict'); v.className = 'verdict ' + (ok ? 'ok' : 'bad');
    v.innerHTML = ok ? `✓ valid — the model solved it: <b>${theater.idx.map(word).join(' ')}</b>` : `✗ arithmetic slip: <b>${theater.idx.map(word).join(' ')}</b> — nudge temperature down`;
  }
}
function theaterStep() {
  if (!theater.traj) buildTheaterRun();
  if (theater.ptr >= theater.traj.length) return false;
  const step = theater.traj[theater.ptr]; theater.ptr++;
  theaterRenderStep(step, theater.ptr >= theater.traj.length);
  return theater.ptr < theater.traj.length;
}
function theaterPlay() {
  if (theater.playing) { theaterStop(); return; }
  if (!theater.traj || theater.ptr >= theater.traj.length) { theaterReset(); buildTheaterRun(); }
  theater.playing = true; $('#btnPlay').textContent = '⏸ Pause';
  const tick = () => {
    const more = theaterStep();
    if (more && theater.playing) theater.timer = setTimeout(tick, parseInt($('#speed').value));
    else theaterStop();
  };
  tick();
}
function theaterStop() { theater.playing = false; clearTimeout(theater.timer); $('#btnPlay').textContent = '▶ Generate'; }
$('#btnPlay').onclick = theaterPlay;
$('#btnStep').onclick = () => { theaterStop(); if (!theater.traj || theater.ptr >= theater.traj.length) { if (theater.ptr >= (theater.traj ? theater.traj.length : 0)) theaterReset(); buildTheaterRun(); } theaterStep(); };
$('#btnReset').onclick = () => { theaterStop(); theaterReset(); };
$('#temp').oninput = e => { $('#tv').textContent = (+e.target.value).toFixed(2); };
$('#reveal').oninput = e => { $('#rv').textContent = e.target.value; };
$('#speed').oninput = e => { const v = +e.target.value; $('#spv').textContent = v < 300 ? 'fast' : v < 650 ? 'medium' : 'slow'; };
theaterReset();

// =====================================================================
// CONSTRAINT LAB
// =====================================================================
const clab = { clamp: {}, idx: new Array(L).fill(MASK) };
function clabRender(opts) {
  opts = opts || {};
  const frozen = new Array(L).fill(false);
  for (const k in clab.clamp) frozen[k] = true;
  makeStrip($('#strip2'), clab.idx, {
    frozen, conf: opts.conf, just: opts.just, clickable: true,
    onCell: openPicker
  });
}
function clabResetView() { clab.idx = clab.idx.map((v, i) => clab.clamp[i] != null ? clab.clamp[i] : MASK); clabRender(); }

// picker for clamping a cell
const picker = $('#picker');
let pickerPos = -1;
function optionsFor(pos) {
  if (pos === 1) return ['plus', 'minus'];
  if (pos === 3) return ['equals'];
  return NUM; // number positions
}
function openPicker(pos, cell) {
  pickerPos = pos;
  const opts = optionsFor(pos);
  picker.innerHTML = '<b>set position ' + ['A', 'op', 'B', '=', 'C'][pos] + '</b>';
  const rel = document.createElement('div'); // clear
  opts.forEach(w => { const b = document.createElement('div'); b.className = 'pk'; b.textContent = w; b.onclick = () => { setClamp(pos, STOI[w]); closePicker(); }; picker.appendChild(b); });
  const clr = document.createElement('div'); clr.className = 'pk'; clr.style.gridColumn = '1/-1'; clr.style.color = 'var(--hot)'; clr.textContent = '✕ release (mask)'; clr.onclick = () => { releaseClamp(pos); closePicker(); }; picker.appendChild(clr);
  const r = cell.getBoundingClientRect();
  picker.style.left = Math.min(window.innerWidth - 290, r.left + window.scrollX) + 'px';
  picker.style.top = (r.bottom + window.scrollY + 8) + 'px';
  picker.classList.add('show');
}
function closePicker() { picker.classList.remove('show'); pickerPos = -1; }
document.addEventListener('click', e => { if (!picker.contains(e.target) && !e.target.closest('#strip2 .cell')) closePicker(); });
function setClamp(pos, tok) { clab.clamp[pos] = tok; clab.idx[pos] = tok; clabRender(); }
function releaseClamp(pos) { delete clab.clamp[pos]; clab.idx[pos] = MASK; clabRender(); }

function clabGen() {
  const temp = parseFloat($('#temp2').value);
  const clamp = Object.keys(clab.clamp).length ? clab.clamp : null;
  const g = generate(model, rng, clamp, temp, 1);
  clab.idx = g.idx.slice();
  // build conf map from last trajectory step per position
  const conf = new Array(L).fill(null);
  for (const st of g.traj) for (let i = 0; i < L; i++) if (st.reveal.indexOf(i) >= 0 && st.conf[i] != null) conf[i] = st.conf[i];
  clabRender({ conf });
  const ok = validIdx(clab.idx);
  const v = $('#verdict2'); v.className = 'verdict ' + (ok ? 'ok' : 'bad');
  const held = Object.keys(clab.clamp).map(k => ITOS[clab.clamp[k]]).join(', ') || 'nothing';
  v.innerHTML = ok
    ? `✓ satisfied — held <b>{${held}}</b>, inferred the rest: <b>${clab.idx.map(word).join(' ')}</b>`
    : `✗ <b>${clab.idx.map(word).join(' ')}</b> — try again or lower temperature`;
}
$('#btnGen2').onclick = clabGen;
$('#btnClear2').onclick = () => { clab.clamp = {}; clab.idx = new Array(L).fill(MASK); clabRender(); $('#verdict2').innerHTML = ''; };
$('#temp2').oninput = e => { $('#tv2').textContent = (+e.target.value).toFixed(2); };

// presets
const PRESETS = [
  { name: 'answer = seven', clamp: { 1: STOI['plus'], 3: STOI['equals'], 4: STOI['seven'] } },
  { name: 'nine minus ? = ?', clamp: { 0: STOI['nine'], 1: STOI['minus'], 3: STOI['equals'] } },
  { name: '? + ? = twelve', clamp: { 1: STOI['plus'], 3: STOI['equals'], 4: STOI['twelve'] } },
  { name: 'four + ? = ?', clamp: { 0: STOI['four'], 1: STOI['plus'], 3: STOI['equals'] } },
  { name: 'free (unconditional)', clamp: {} },
];
(function () {
  const host = $('#presets');
  PRESETS.forEach((p, i) => {
    const c = document.createElement('div'); c.className = 'chip'; c.textContent = p.name;
    c.onclick = () => {
      host.querySelectorAll('.chip').forEach(x => x.classList.remove('on')); c.classList.add('on');
      clab.clamp = Object.assign({}, p.clamp);
      clab.idx = new Array(L).fill(MASK); for (const k in clab.clamp) clab.idx[k] = clab.clamp[k];
      clabRender(); $('#verdict2').innerHTML = '';
    };
    host.appendChild(c);
  });
})();
clabRender();

// =====================================================================
// TEMPERATURE EXPLORER
// =====================================================================
function drawChart(points) {
  const cv = $('#chart'); const dpr = window.devicePixelRatio || 1;
  const W = cv.clientWidth, H = 260; cv.width = W * dpr; cv.height = H * dpr;
  const ctx = cv.getContext('2d'); ctx.scale(dpr, dpr);
  ctx.clearRect(0, 0, W, H);
  const padL = 42, padR = 42, padT = 18, padB = 34;
  const x0 = padL, x1 = W - padR, y0 = H - padB, y1 = padT;
  const tmin = 0.1, tmax = 1.2;
  const X = t => x0 + (t - tmin) / (tmax - tmin) * (x1 - x0);
  const Yv = v => y0 + (0 - v) * (y0 - y1) / 100 + (0) ; // validity 0..100 mapped
  const Yval = v => y0 - v / 100 * (y0 - y1);
  const maxDiv = Math.max(1, ...points.map(p => p.div));
  const Ydiv = d => y0 - d / maxDiv * (y0 - y1);
  // grid
  ctx.strokeStyle = '#182234'; ctx.lineWidth = 1; ctx.font = '11px ui-monospace,monospace'; ctx.fillStyle = '#5d6b83';
  for (let g = 0; g <= 100; g += 25) { const y = Yval(g); ctx.beginPath(); ctx.moveTo(x0, y); ctx.lineTo(x1, y); ctx.stroke(); ctx.fillText(g + '%', 6, y + 3); }
  for (let t = 0.2; t <= 1.2; t += 0.2) { const x = X(t); ctx.fillText(t.toFixed(1), x - 8, y0 + 18); }
  ctx.fillStyle = '#5d6b83'; ctx.fillText('temperature →', (x0 + x1) / 2 - 40, H - 6);
  if (!points.length) { ctx.fillStyle = '#5d6b83'; ctx.fillText('press "Run sweep"', (x0 + x1) / 2 - 50, (y0 + y1) / 2); return; }
  // validity line
  const line = (col, Y, key) => { ctx.strokeStyle = col; ctx.lineWidth = 2.4; ctx.beginPath(); points.forEach((p, i) => { const x = X(p.t), y = Y(p[key]); i ? ctx.lineTo(x, y) : ctx.moveTo(x, y); }); ctx.stroke();
    ctx.fillStyle = col; points.forEach(p => { ctx.beginPath(); ctx.arc(X(p.t), Y(p[key]), 3.2, 0, 7); ctx.fill(); }); };
  line('#4ade80', Yval, 'val');
  line('#38bdf8', Ydiv, 'div');
  // right axis label for diversity
  ctx.fillStyle = '#38bdf8'; ctx.fillText(maxDiv + ' distinct', x1 - 30, y1 + 4);
}
drawChart([]);
let sweeping = false;
$('#batch').oninput = e => { $('#bv').textContent = e.target.value; };
$('#btnSweep').onclick = async () => {
  if (sweeping) return; sweeping = true; $('#btnSweep').disabled = true; $('#btnSweep').textContent = 'sweeping…';
  const N = parseInt($('#batch').value); const temps = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.85, 1.0, 1.2];
  const points = [];
  for (const t of temps) {
    let ok = 0; const seen = new Set();
    for (let n = 0; n < N; n++) { const g = generate(model, rng, null, t, 1); if (validIdx(g.idx)) ok++; seen.add(g.idx.join(',')); }
    points.push({ t, val: 100 * ok / N, div: seen.size });
    window.__lastPts = points;
    drawChart(points);
    $('#sweepStat').innerHTML = `<div class="s"><div class="k">temp</div><div class="v">${t.toFixed(2)}</div></div><div class="s"><div class="k">validity</div><div class="v g">${(100 * ok / N).toFixed(0)}%</div></div><div class="s"><div class="k">distinct</div><div class="v">${seen.size}</div></div>`;
    await new Promise(r => setTimeout(r, 20));
  }
  const best = points.reduce((a, b) => (b.val * 0.7 + b.div * 0.3 > a.val * 0.7 + a.div * 0.3 ? b : a));
  $('#sweepNote').innerHTML = `Frontier mapped. Low temp buys accuracy; high temp buys variety. A balanced pick sits near <b>temp ≈ ${best.t.toFixed(1)}</b>.`;
  sweeping = false; $('#btnSweep').disabled = false; $('#btnSweep').textContent = 'Run sweep';
};

// =====================================================================
// LIVE TRAINING
// =====================================================================
let trainState = { running: false, iter: 0, losses: [], raf: null };
function drawLoss() {
  const cv = $('#loss'); const dpr = window.devicePixelRatio || 1;
  const W = cv.clientWidth, H = 260; cv.width = W * dpr; cv.height = H * dpr;
  const ctx = cv.getContext('2d'); ctx.scale(dpr, dpr); ctx.clearRect(0, 0, W, H);
  const padL = 40, padR = 16, padT = 16, padB = 28; const x0 = padL, x1 = W - padR, y0 = H - padB, y1 = padT;
  const L2 = trainState.losses; const n = L2.length;
  ctx.strokeStyle = '#182234'; ctx.fillStyle = '#5d6b83'; ctx.font = '11px ui-monospace,monospace';
  const ymax = 4, ymin = 0;
  for (let g = 0; g <= 4; g++) { const y = y0 - (g - ymin) / (ymax - ymin) * (y0 - y1); ctx.beginPath(); ctx.moveTo(x0, y); ctx.lineTo(x1, y); ctx.stroke(); ctx.fillText(g.toFixed(1), 8, y + 3); }
  ctx.fillText('iteration →', (x0 + x1) / 2 - 30, H - 6);
  if (!n) { ctx.fillText('reset weights and press Train', (x0 + x1) / 2 - 70, (y0 + y1) / 2); return; }
  const X = i => x0 + i / Math.max(1, n - 1) * (x1 - x0);
  const Y = v => y0 - (Math.max(ymin, Math.min(ymax, v)) - ymin) / (ymax - ymin) * (y0 - y1);
  ctx.strokeStyle = '#fb7185'; ctx.lineWidth = 2; ctx.beginPath();
  L2.forEach((v, i) => { const x = X(i), y = Y(v); i ? ctx.lineTo(x, y) : ctx.moveTo(x, y); }); ctx.stroke();
}
drawLoss();

function trainStepBatch(bs, lr) {
  model.zero(); let totNll = 0, totCnt = 0;
  for (let b = 0; b < bs; b++) {
    const seq = DATA[Math.floor(rng() * DATA.length)];
    let t = rng(); if (t < 0.05) t = 0.05;
    const mask = [], idx = []; let any = false;
    for (let i = 0; i < L; i++) { const m = rng() < t; mask.push(m); if (m) any = true; idx.push(m ? MASK : seq[i]); }
    if (!any) { const k = Math.floor(rng() * L); mask[k] = true; idx[k] = MASK; }
    const logits = model.forward(idx);
    const r = D.ceMasked(logits, seq, mask, 1 / t);
    D.backward(r.loss); totNll += r.nll * r.cnt; totCnt += r.cnt;
  }
  const g = 1 / bs; for (const p of model.params) for (let i = 0; i < p.grad.length; i++) p.grad[i] *= g;
  model.step(lr);
  return totNll / Math.max(1, totCnt);
}
function quickValidity(n) { let ok = 0; for (let i = 0; i < n; i++) { const g = generate(model, rng, null, 0.5, 1); if (validIdx(g.idx)) ok++; } return 100 * ok / n; }

const TOTAL_ITERS = 2600, BS = 40;
function trainLoop() {
  if (!trainState.running) return;
  const t0 = performance.now();
  // run as many iters as fit in ~28ms to keep UI responsive
  while (performance.now() - t0 < 28 && trainState.iter < TOTAL_ITERS) {
    const it = trainState.iter;
    const lr = 3e-3 * Math.min(1, (it + 1) / 100) * (0.5 + 0.5 * Math.cos(Math.PI * Math.min(1, it / TOTAL_ITERS)));
    const loss = trainStepBatch(BS, lr);
    if (it % 10 === 0) trainState.losses.push(loss);
    trainState.iter++;
  }
  $('#tIter').textContent = trainState.iter;
  $('#tLoss').textContent = (trainState.losses[trainState.losses.length - 1] || 0).toFixed(3);
  drawLoss();
  if (trainState.iter % 200 === 0 || trainState.iter >= TOTAL_ITERS) {
    const v = quickValidity(60); $('#tVal').textContent = v.toFixed(0) + '%';
  }
  if (trainState.iter < TOTAL_ITERS) { trainState.raf = requestAnimationFrame(trainLoop); }
  else { stopTrain(); toast('Training complete — try the Theater!'); }
}
function startTrain() {
  model = new DiffuLM(makeRNG((Math.floor(rng() * 1e9)) >>> 0));
  trainState = { running: true, iter: 0, losses: [], raf: null };
  $('#btnTrain').disabled = true; $('#btnStop').disabled = false; $('#tVal').textContent = '—';
  toast('Training from scratch — weights reset to noise');
  trainLoop();
}
function stopTrain() { trainState.running = false; cancelAnimationFrame(trainState.raf); $('#btnTrain').disabled = false; $('#btnStop').disabled = true; }
$('#btnTrain').onclick = startTrain;
$('#btnStop').onclick = stopTrain;
$('#btnRestore').onclick = () => { stopTrain(); if (restorePretrained()) { toast('Pretrained weights restored'); trainState.losses = []; drawLoss(); $('#tIter').textContent = '0'; $('#tLoss').textContent = '—'; $('#tVal').textContent = '—'; } else toast('No pretrained weights embedded'); };

// initial status
if (!hasWeights) { toast('No pretrained weights — train from scratch below'); }
window.addEventListener('resize', () => { drawChart(window.__lastPts || []); drawLoss(); });
})();
