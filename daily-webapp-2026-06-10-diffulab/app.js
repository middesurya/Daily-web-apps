/* DiffuLab UI — wires the verified core engine to six interactive modules. */
(function () {
'use strict';
const L = window.DiffuLab;
const $ = s => document.querySelector(s);
const el = (t, c) => { const e = document.createElement(t); if (c) e.className = c; return e; };
const nextTick = () => new Promise(r => setTimeout(r, 0));

// ---------- global model state ----------
const vocab = L.buildVocab();
const CFG = { d: 48, vocab: vocab.words.length, seq: 8, heads: 3, layers: 2, ff: 96, seed: 7 };
const SEQ = CFG.seq;
let DM = new L.Model(CFG);            // diffusion model
let DMopt = new L.Adam(DM.params, 0.003, 1e-4);
let DMstep = 0, DMtrained = false;
let AM = null, AMtrained = false;     // autoregressive twin
const lossHist = [];
const genRng = new L.RNG(987654);     // shared rng for stochastic generation

// dataset (resampled on demand)
const dataRng = new L.RNG(2024);
function batch(bs) { const b = []; for (let i = 0; i < bs; i++) b.push(L.sampleSentence(dataRng, vocab)); return b; }

// ---------- token rendering ----------
function w(id) { return vocab.words[id]; }
function renderSeq(container, ids, opts) {
  opts = opts || {};
  container.innerHTML = '';
  ids.forEach((id, p) => {
    const t = el('div', 'tok');
    const isMask = id === vocab.MASK;
    if (isMask) { t.classList.add('mask'); t.textContent = '∅'; }
    else t.textContent = w(id);
    if (opts.clamp && opts.clamp.has(p)) t.classList.add('clamp');
    if (opts.just && opts.just.has(p)) t.classList.add('justfill');
    if (opts.badPos && opts.badPos.has(p)) t.classList.add('bad');
    if (opts.showPos) { const pp = el('span', 'pos'); pp.textContent = p; t.appendChild(pp); }
    if (opts.onclick) { t.style.cursor = 'pointer'; t.addEventListener('click', () => opts.onclick(p)); }
    container.appendChild(t);
  });
}

function setStatus() {
  const dot = $('#mstatus'), txt = $('#mstatustext');
  dot.className = 'dot' + (DMtrained ? ' live' : '');
  if (DMtrained) txt.innerHTML = `Diffusion denoiser — <b>trained ${DMstep} steps</b>, last loss <b>${lossHist.length ? lossHist[lossHist.length - 1].toFixed(3) : '—'}</b>. Modules 03–06 are live.`;
  else txt.innerHTML = `Diffusion denoiser — <b>untrained</b>. Go to <b>02 · Train the Denoiser</b> to bring it to life.`;
  document.querySelectorAll('[id$="_needtrain"]').forEach(n => n.style.display = DMtrained ? 'none' : '');
  ['#pd_main', '#ar_main', '#cf_main', '#ip_main'].forEach(s => { const n = $(s); if (n) n.style.display = DMtrained ? '' : 'none'; });
}

// quick eval: grammatical% / agreement% over n diffusion samples
function evalDiffusion(n, steps) {
  let g = 0, a = 0;
  for (let i = 0; i < n; i++) {
    const r = L.generateDiffusion(DM, vocab, { steps, temp: 0.6, rng: genRng });
    if (L.isGrammatical(r.ids, vocab)) g++;
    if (L.agreementOK(r.ids, vocab)) a++;
  }
  return { gram: g / n, agree: a / n };
}

// ================= TABS =================
const TABS = [
  ['00', 'The Absorbing Process'],
  ['01', 'Train the Denoiser'],
  ['02', 'Parallel Decoding'],
  ['03', 'Diffusion vs AR Arena'],
  ['04', 'Confidence & Remasking'],
  ['05', 'Infilling Superpower'],
];
const tabrow = $('#tabrow');
TABS.forEach((t, i) => {
  const d = el('div', 'tab' + (i === 0 ? ' active' : ''));
  d.innerHTML = `<span class="n">${t[0]}</span>${t[1]}`;
  d.addEventListener('click', () => selectTab(i));
  tabrow.appendChild(d);
});
function selectTab(i) {
  document.querySelectorAll('.tab').forEach((t, k) => t.classList.toggle('active', k === i));
  document.querySelectorAll('section.mod').forEach((s, k) => s.classList.toggle('active', k === i));
  window.scrollTo({ top: 0, behavior: 'smooth' });
  if (i === 0) fwdRender();
}

// ================= MODULE 00 : forward process =================
let fwdSentence = L.sampleSentence(dataRng, vocab);
let fwdNoise = [];
function rollNoise() { fwdNoise = []; for (let i = 0; i < SEQ; i++) fwdNoise.push(Math.random()); }
rollNoise();
function fwdRender() {
  const t = +$('#fwd_t').value;
  $('#fwd_tv').textContent = t.toFixed(2);
  renderSeq($('#fwd_clean'), fwdSentence, { showPos: true });
  const noisy = fwdSentence.map((id, i) => fwdNoise[i] < t ? vocab.MASK : id);
  const nmask = noisy.filter(x => x === vocab.MASK).length;
  renderSeq($('#fwd_noisy'), noisy, { showPos: true });
  $('#fwd_nmask').textContent = `${nmask} / ${SEQ}`;
  $('#fwd_rate').textContent = Math.round(t * 100) + '%';
  $('#fwd_tgt').textContent = `${nmask} token${nmask === 1 ? '' : 's'}`;
}
$('#fwd_t').addEventListener('input', fwdRender);
$('#fwd_roll').addEventListener('click', () => { rollNoise(); fwdRender(); });
$('#fwd_new').addEventListener('click', () => { fwdSentence = L.sampleSentence(dataRng, vocab); rollNoise(); fwdRender(); });
fwdRender();

// ================= MODULE 01 : training =================
$('#tr_lr').addEventListener('input', e => $('#tr_lrv').textContent = (+e.target.value / 1000).toExponential(1));
$('#tr_bs').addEventListener('input', e => $('#tr_bsv').textContent = e.target.value);
let trRunning = false, trTarget = 0;

function drawLoss() {
  const cv = $('#tr_canvas'), dpr = window.devicePixelRatio || 1;
  const W = cv.clientWidth, H = 180;
  cv.width = W * dpr; cv.height = H * dpr;
  const x = cv.getContext('2d'); x.scale(dpr, dpr);
  x.clearRect(0, 0, W, H);
  // axes
  x.strokeStyle = '#1e2535'; x.lineWidth = 1;
  for (let g = 0; g <= 4; g++) { const yy = 12 + g / 4 * (H - 30); x.beginPath(); x.moveTo(40, yy); x.lineTo(W - 8, yy); x.stroke(); }
  if (lossHist.length < 2) { x.fillStyle = '#5b6781'; x.font = '12px monospace'; x.fillText('loss curve appears as training runs…', 50, H / 2); return; }
  const maxL = Math.max(...lossHist.slice(0, 20), 2.2), minL = 0.8;
  const xs = i => 40 + i / (lossHist.length - 1) * (W - 50);
  const ys = v => 12 + (1 - (v - minL) / (maxL - minL)) * (H - 30);
  // labels
  x.fillStyle = '#5b6781'; x.font = '10px monospace';
  x.fillText(maxL.toFixed(1), 6, 16); x.fillText(minL.toFixed(1), 6, H - 16);
  x.strokeStyle = '#5cc8ff'; x.lineWidth = 1.8; x.beginPath();
  lossHist.forEach((v, i) => { const X = xs(i), Y = ys(Math.min(v, maxL)); i ? x.lineTo(X, Y) : x.moveTo(X, Y); });
  x.stroke();
  // gradient fill
  x.lineTo(xs(lossHist.length - 1), H - 18); x.lineTo(40, H - 18); x.closePath();
  const grd = x.createLinearGradient(0, 0, 0, H); grd.addColorStop(0, 'rgba(92,200,255,.22)'); grd.addColorStop(1, 'rgba(92,200,255,0)');
  x.fillStyle = grd; x.fill();
}
window.addEventListener('resize', () => { if ($('section.mod[data-mod="1"]').classList.contains('active')) drawLoss(); });

function showSamples() {
  const box = $('#tr_samples'); box.innerHTML = '';
  for (let i = 0; i < 4; i++) {
    const r = L.generateDiffusion(DM, vocab, { steps: 6, temp: 0.7, rng: genRng });
    const ok = L.isGrammatical(r.ids, vocab), ag = L.agreementOK(r.ids, vocab);
    const line = el('div');
    line.innerHTML = `<span style="color:${ok ? 'var(--good)' : 'var(--hot)'}">${ok ? '✓' : '✕'}</span> ` +
      r.ids.map(id => w(id)).join(' ') +
      (ok && ag ? ' <span style="color:var(--dim)">· in agreement</span>' : ok && !ag ? ' <span style="color:var(--warm)">· mood mismatch</span>' : '');
    box.appendChild(line);
  }
}

async function trainLoop() {
  trRunning = true;
  $('#tr_go').disabled = true; $('#tr_more').disabled = true; $('#tr_stop').disabled = false;
  $('#mstatus').className = 'dot train';
  const lr = +$('#tr_lr').value / 1000, bs = +$('#tr_bs').value;
  DMopt.lr = lr;
  while (trRunning && DMstep < trTarget) {
    const chunk = Math.min(5, trTarget - DMstep);
    let last = 0;
    for (let c = 0; c < chunk; c++) { last = L.trainStepDiffusion(DM, DMopt, batch(bs), vocab, dataRng); DMstep++; }
    lossHist.push(last);
    $('#tr_step').textContent = DMstep;
    $('#tr_loss').textContent = last.toFixed(3);
    drawLoss();
    if (DMstep % 20 === 0 || DMstep === trTarget) {
      DMtrained = true;
      const m = evalDiffusion(30, 6);
      $('#tr_gram').textContent = Math.round(m.gram * 100) + '%';
      $('#tr_agree').textContent = Math.round(m.agree * 100) + '%';
      showSamples();
    }
    await nextTick();
  }
  trRunning = false;
  DMtrained = DMstep > 0;
  $('#tr_go').disabled = false; $('#tr_more').disabled = false; $('#tr_stop').disabled = true;
  setStatus();
}
$('#tr_go').addEventListener('click', () => { trTarget = DMstep + 600; trainLoop(); });
$('#tr_more').addEventListener('click', () => { trTarget = DMstep + 300; if (!trRunning) trainLoop(); });
$('#tr_stop').addEventListener('click', () => { trRunning = false; });
$('#tr_reset').addEventListener('click', () => {
  trRunning = false; DM = new L.Model(CFG); DMopt = new L.Adam(DM.params, 0.003, 1e-4);
  DMstep = 0; DMtrained = false; lossHist.length = 0;
  $('#tr_step').textContent = '0'; $('#tr_loss').textContent = '—'; $('#tr_gram').textContent = '—'; $('#tr_agree').textContent = '—';
  $('#tr_samples').innerHTML = ''; drawLoss(); setStatus();
});

// ================= MODULE 02 : parallel decoding =================
$('#pd_k').addEventListener('input', e => $('#pd_kv').textContent = e.target.value);
$('#pd_t').addEventListener('input', e => $('#pd_tv').textContent = (+e.target.value).toFixed(2));

function renderMatrix(run, K) {
  const mx = $('#pd_matrix');
  mx.style.gridTemplateColumns = `64px repeat(${SEQ}, 1fr)`;
  mx.innerHTML = '';
  // header
  mx.appendChild(Object.assign(el('div', 'mlabel'), { textContent: 'step' }));
  for (let p = 0; p < SEQ; p++) mx.appendChild(Object.assign(el('div', 'mlabel'), { textContent: 'p' + p, style: 'justify-content:center' }));
  // initial all-masked row
  const rows = [{ ids: new Array(SEQ).fill(vocab.MASK), justFilled: [], confidences: [] }].concat(run.steps);
  rows.forEach((st, si) => {
    const lab = el('div', 'mlabel'); lab.textContent = si === 0 ? 'init' : 's' + si; mx.appendChild(lab);
    const confMap = {}; (st.confidences || []).forEach(c => confMap[c.p] = c.conf);
    const justSet = new Set(st.justFilled || []);
    for (let p = 0; p < SEQ; p++) {
      const c = el('div', 'mcell');
      const id = st.ids[p];
      if (id === vocab.MASK) {
        c.textContent = '∅'; c.style.background = 'var(--mask)'; c.style.color = 'var(--dim)';
        if (confMap[p] != null) { const a = 0.12 + confMap[p] * 0.5; c.style.background = `rgba(92,200,255,${a})`; c.style.color = '#cfe8ff'; }
      } else {
        c.textContent = w(id);
        if (justSet.has(p)) { c.style.background = 'var(--acc)'; c.style.color = '#06121c'; c.style.borderColor = 'var(--acc)'; }
        else { c.style.background = 'var(--panel2)'; c.style.color = 'var(--ink)'; }
      }
      mx.appendChild(c);
    }
  });
}

function runDecode(animate) {
  const K = +$('#pd_k').value, temp = +$('#pd_t').value;
  const run = L.generateDiffusion(DM, vocab, { steps: K, temp, rng: genRng });
  const nfe = run.steps.length;
  const tps = (SEQ / nfe);
  renderMatrix(run, K);
  renderSeq($('#pd_final'), run.ids, { badPos: new Set(run.ids.map((id, p) => L.slotCategory(p, id, vocab) ? -1 : p).filter(p => p >= 0)) });
  $('#pd_nfe').textContent = nfe;
  $('#pd_tps').textContent = tps.toFixed(1);
  $('#pd_speed').textContent = (SEQ / nfe).toFixed(1) + '×';
  const ok = L.isGrammatical(run.ids, vocab);
  const okEl = $('#pd_ok'); okEl.textContent = ok ? 'yes' : 'no'; okEl.className = 'v ' + (ok ? 'good' : 'hot');
  if (animate) animateMatrix();
}
function animateMatrix() {
  const rows = $('#pd_matrix').querySelectorAll('.mlabel');
  // simple staggered reveal using opacity on cells grouped by row
  const cells = Array.from($('#pd_matrix').children);
  const cols = SEQ + 1;
  const totalRows = cells.length / cols;
  for (let r = 1; r < totalRows; r++) {
    for (let cI = 0; cI < cols; cI++) {
      const node = cells[r * cols + cI];
      node.style.opacity = '0'; node.style.transition = 'opacity .25s';
      setTimeout(() => node.style.opacity = '1', r * 260);
    }
  }
}
$('#pd_go').addEventListener('click', () => runDecode(false));
$('#pd_auto').addEventListener('click', () => runDecode(true));

// ================= MODULE 03 : arena =================
function trainAR(steps, cb) {
  if (!AM) { AM = new L.Model(CFG); }
  const opt = new L.Adam(AM.params, 0.003, 1e-4);
  const rng = new L.RNG(555);
  let s = 0;
  (async () => {
    $('#ar_arstat').textContent = 'training AR twin…';
    while (s < steps) {
      const ch = Math.min(10, steps - s);
      for (let c = 0; c < ch; c++) { L.trainStepAR(AM, opt, batch(16), vocab, rng); s++; }
      $('#ar_arstat').textContent = `training AR twin… ${s}/${steps}`;
      await nextTick();
    }
    AMtrained = true;
    $('#ar_arstat').textContent = 'AR twin trained ✓';
    if (cb) cb();
  })();
}
$('#ar_train').addEventListener('click', () => trainAR(600));

async function arena() {
  if (!DMtrained) return;
  if (!AMtrained) { await new Promise(res => trainAR(600, res)); }
  // animate one representative race
  const arRun = L.generateAR(AM, vocab, { temp: 0.6, rng: genRng });
  const dRun = L.generateDiffusion(DM, vocab, { steps: 4, temp: 0.6, rng: genRng });
  const aSteps = arRun.steps, dSteps = dRun.steps;
  $('#ar_seqA').innerHTML = ''; $('#ar_seqD').innerHTML = '';
  renderSeq($('#ar_seqA'), new Array(SEQ).fill(vocab.MASK));
  renderSeq($('#ar_seqD'), new Array(SEQ).fill(vocab.MASK));
  const maxTicks = Math.max(aSteps.length, dSteps.length);
  for (let tk = 0; tk < maxTicks; tk++) {
    if (tk < aSteps.length) {
      const ids = aSteps[tk].ids.concat(new Array(SEQ - aSteps[tk].ids.length).fill(vocab.MASK));
      renderSeq($('#ar_seqA'), ids, { just: new Set(aSteps[tk].justFilled) });
      $('#ar_nfeA').textContent = tk + 1; $('#ar_barA').style.width = ((tk + 1) / SEQ * 100) + '%';
    }
    if (tk < dSteps.length) {
      renderSeq($('#ar_seqD'), dSteps[tk].ids, { just: new Set(dSteps[tk].justFilled) });
      $('#ar_nfeD').textContent = tk + 1; $('#ar_barD').style.width = ((tk + 1) / dSteps.length * 100) + '%';
    }
    await new Promise(r => setTimeout(r, 420));
  }
  // best-of-20 stats
  let nfeA = 0, nfeD = 0, both = 0, N = 20;
  for (let i = 0; i < N; i++) {
    const a = L.generateAR(AM, vocab, { temp: 0.6, rng: genRng });
    const d = L.generateDiffusion(DM, vocab, { steps: 4, temp: 0.6, rng: genRng });
    nfeA += a.steps.length; nfeD += d.steps.length;
    if (L.isGrammatical(a.ids, vocab) && L.isGrammatical(d.ids, vocab)) both++;
  }
  $('#ar_mA').textContent = (nfeA / N).toFixed(1);
  $('#ar_mD').textContent = (nfeD / N).toFixed(1);
  $('#ar_mS').textContent = (nfeA / nfeD).toFixed(1) + '×';
  $('#ar_mQ').textContent = Math.round(both / N * 100) + '%';
}
$('#ar_go').addEventListener('click', arena);

// ================= MODULE 04 : confidence sweep =================
let cfData = null;
async function sweepK() {
  $('#cf_go').disabled = true;
  const Ks = [1, 2, 3, 4, 5, 6, 7, 8];
  const res = [];
  for (const K of Ks) {
    let g = 0, a = 0, N = 100;
    for (let i = 0; i < N; i++) {
      const r = L.generateDiffusion(DM, vocab, { steps: K, temp: 0.7, rng: genRng });
      if (L.isGrammatical(r.ids, vocab)) g++;
      if (L.agreementOK(r.ids, vocab)) a++;
      if (i % 40 === 0) { $('#cf_go').textContent = `sweeping… K=${K} (${i}/${N})`; await nextTick(); }
    }
    res.push({ K, gram: g / N, agree: a / N });
    cfData = res; drawSweep();
    await nextTick();
  }
  $('#cf_go').disabled = false; $('#cf_go').textContent = '▶ Re-run sweep';
}
function drawSweep() {
  const cv = $('#cf_canvas'), dpr = window.devicePixelRatio || 1;
  const W = cv.clientWidth, H = 220; cv.width = W * dpr; cv.height = H * dpr;
  const x = cv.getContext('2d'); x.scale(dpr, dpr); x.clearRect(0, 0, W, H);
  const padL = 40, padB = 28, padT = 14, padR = 40;
  const plotW = W - padL - padR, plotH = H - padB - padT;
  x.strokeStyle = '#1e2535'; x.fillStyle = '#5b6781'; x.font = '10px monospace';
  for (let g = 0; g <= 5; g++) { const yy = padT + g / 5 * plotH; x.beginPath(); x.moveTo(padL, yy); x.lineTo(W - padR, yy); x.stroke(); x.fillText((100 - g * 20) + '%', 8, yy + 3); }
  if (!cfData) { x.fillStyle = '#5b6781'; x.fillText('run the sweep to plot the steps↔quality frontier', padL + 20, H / 2); return; }
  const X = i => padL + i / 7 * plotW;
  const Y = v => padT + (1 - v) * plotH;
  for (let i = 0; i < cfData.length; i++) { x.fillStyle = '#5b6781'; x.fillText('K=' + cfData[i].K, X(i) - 8, H - 10); }
  function line(key, color) {
    x.strokeStyle = color; x.lineWidth = 2; x.beginPath();
    cfData.forEach((d, i) => { const xx = X(i), yy = Y(d[key]); i ? x.lineTo(xx, yy) : x.moveTo(xx, yy); });
    x.stroke();
    cfData.forEach((d, i) => { x.fillStyle = color; x.beginPath(); x.arc(X(i), Y(d[key]), 3, 0, 7); x.fill(); });
  }
  // NFE cost line (normalized: K/8)
  x.strokeStyle = '#a978ff'; x.setLineDash([4, 4]); x.lineWidth = 1.4; x.beginPath();
  cfData.forEach((d, i) => { const xx = X(i), yy = Y(d.K / 8); i ? x.lineTo(xx, yy) : x.moveTo(xx, yy); }); x.stroke(); x.setLineDash([]);
  line('gram', '#46e0a8'); line('agree', '#ffb14e');
}
$('#cf_go').addEventListener('click', sweepK);
window.addEventListener('resize', () => { if ($('section.mod[data-mod="4"]').classList.contains('active') && cfData) drawSweep(); });

// ================= MODULE 05 : inpainting =================
const CAT = {
  0: ['the', 'a'], 4: ['the', 'a'],
  1: ['angry', 'fierce', 'happy', 'gentle'], 5: ['angry', 'fierce', 'happy', 'gentle'],
  2: ['cat', 'dog', 'fox', 'bird', 'wolf', 'child', 'robot'], 6: ['cat', 'dog', 'fox', 'bird', 'wolf', 'child', 'robot'],
  3: ['chased', 'feared', 'fought', 'liked', 'saw', 'watched'],
  7: ['.'],
};
let ipState = new Array(SEQ).fill(vocab.MASK);
function cycleSlot(p) {
  const opts = CAT[p];
  const cur = ipState[p];
  if (cur === vocab.MASK) ipState[p] = vocab.id[opts[0]];
  else {
    const idx = opts.indexOf(w(cur));
    if (idx === opts.length - 1) ipState[p] = vocab.MASK;
    else ipState[p] = vocab.id[opts[idx + 1]];
  }
  renderBuilder();
}
function renderBuilder() {
  const clamp = new Set(); ipState.forEach((id, p) => { if (id !== vocab.MASK) clamp.add(p); });
  renderSeq($('#ip_builder'), ipState, { clamp, showPos: true, onclick: cycleSlot });
}
function infill() {
  const clamp = {}; ipState.forEach((id, p) => { if (id !== vocab.MASK) clamp[p] = id; });
  const run = L.generateDiffusion(DM, vocab, { steps: Math.max(2, SEQ - Object.keys(clamp).length), temp: 0.6, rng: genRng, clamp });
  const clampSet = new Set(Object.keys(clamp).map(Number));
  renderSeq($('#ip_result'), run.ids, { clamp: clampSet });
}
$('#ip_go').addEventListener('click', infill);
$('#ip_clear').addEventListener('click', () => { ipState = new Array(SEQ).fill(vocab.MASK); renderBuilder(); $('#ip_result').innerHTML = ''; });
$('#ip_preset1').addEventListener('click', () => {
  ipState = new Array(SEQ).fill(vocab.MASK);
  ipState[0] = vocab.id['the']; ipState[1] = vocab.id['angry']; ipState[7] = vocab.id['.'];
  renderBuilder(); infill();
});
$('#ip_preset2').addEventListener('click', () => {
  ipState = new Array(SEQ).fill(vocab.MASK);
  ipState[3] = vocab.id['liked']; ipState[7] = vocab.id['.'];
  renderBuilder(); infill();
});
$('#ip_probe').addEventListener('click', () => {
  let aggr = 0, calm = 0, M = 80;
  for (let i = 0; i < M; i++) {
    const r1 = L.generateDiffusion(DM, vocab, { steps: 4, temp: 0.6, rng: genRng, clamp: { 0: vocab.id['the'], 1: vocab.id['angry'], 7: vocab.id['.'] } });
    if (L.GR.VERB_aggr.includes(w(r1.ids[3]))) aggr++;
    const r2 = L.generateDiffusion(DM, vocab, { steps: 4, temp: 0.6, rng: genRng, clamp: { 0: vocab.id['the'], 1: vocab.id['happy'], 7: vocab.id['.'] } });
    if (L.GR.VERB_calm.includes(w(r2.ids[3]))) calm++;
  }
  $('#ip_aggr').textContent = aggr + '/' + M;
  $('#ip_calm').textContent = calm + '/' + M;
});
renderBuilder();

// ---------- init ----------
setStatus();
})();
