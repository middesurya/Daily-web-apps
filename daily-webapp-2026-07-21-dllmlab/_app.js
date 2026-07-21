/* ================= dLLMLab UI controller ================= */
(function () {
'use strict';
const D = window.DLLM, L = window.LANG;
const $ = s => document.querySelector(s);
const el = (t, c, h) => { const e = document.createElement(t); if (c) e.className = c; if (h != null) e.innerHTML = h; return e; };
const sleep = ms => new Promise(r => setTimeout(r, ms));

// ---- shared state --------------------------------------------------------
const vocab = L.buildLang();
const rnd = () => D.randint(1e9) / 1e9;
D.setSeed(20260721);
const TRAIN = []; for (let i = 0; i < 700; i++) TRAIN.push(L.sampleSentence(vocab, rnd));
let model = null, opt = null, trained = false, stopFlag = false;
const state = { step: 0, lossHist: [] };

// slot color accents for a little life
const SLOTCOL = { ART: '#7c9cff', ADJ: '#ffc46b', NOUN: '#5eead4', VERB: '#ff7597' };

// ---- navigation ----------------------------------------------------------
const MODS = [
  ['denoise', '01', 'The Denoiser'],
  ['forward', '02', 'Forward Process'],
  ['parallel', '03', 'Parallel Decoding'],
  ['infill', '04', 'Infilling'],
  ['sched', '05', 'Schedules'],
  ['theory', '06', 'Theory'],
];
const nav = $('#nav');
MODS.forEach(([id, n, name], i) => {
  const b = el('button', i === 0 ? 'on' : '', `<span class="n">${n}</span>${name}`);
  b.onclick = () => {
    document.querySelectorAll('nav.mods button').forEach(x => x.classList.remove('on'));
    b.classList.add('on');
    document.querySelectorAll('.mod').forEach(m => m.classList.toggle('on', m.dataset.mod === id));
    if (id === 'forward') drawForwardCurve();
  };
  nav.appendChild(b);
});

// ---- token rendering -----------------------------------------------------
function tokEl(tokId, opts) {
  opts = opts || {};
  const masked = tokId === vocab.MASK;
  const word = masked ? '▒' : vocab.words[tokId];
  const cls = 'tok' + (masked ? ' mask' : '') + (opts.just ? ' just' : '') + (opts.fixed ? ' fixed' : '');
  const e = el('div', cls);
  const slot = vocab.slots[opts.pos];
  e.innerHTML = `<span class="pos">${opts.pos}</span>${word}<span class="slot" style="color:${SLOTCOL[slot]}88">${slot}</span>` +
    (opts.conf != null ? `<span class="cf" style="width:${Math.round(opts.conf * 100)}%"></span>` : '');
  return e;
}
function renderSeq(container, seqState, meta) {
  meta = meta || {};
  container.innerHTML = '';
  seqState.forEach((t, i) => container.appendChild(tokEl(t, {
    pos: i, just: meta.just && meta.just.has(i), fixed: meta.fixed && (i in meta.fixed), conf: meta.conf ? meta.conf[i] : null
  })));
}

// ---- model status --------------------------------------------------------
function setStatus(txt, ok) {
  $('#modelStatus').innerHTML = txt;
  $('#modelDot').classList.toggle('ok', !!ok);
}
function unlock() {
  ['#btnGen', '#btnGen5', '#btnRace', '#btnInfill', '#btnSweep'].forEach(s => $(s).disabled = false);
}

// ==========================================================================
// MODULE 1 — training + generation
// ==========================================================================
function newModel() {
  D.setSeed(20260721);
  model = new D.Model({ vocab: vocab.size, dim: 64, seqLen: vocab.seqLen, layers: 2, hidden: 128 });
  opt = new D.Adam(model.params(), 0.006);
  state.step = 0; state.lossHist = [];
}
async function train() {
  if (!model) newModel();
  stopFlag = false;
  $('#btnTrain').disabled = true; $('#btnStop').disabled = false;
  const TOTAL = 850, B = 24, t0 = performance.now();
  let emaLoss = 0;
  for (let s = 0; s < TOTAL; s++) {
    if (stopFlag) break;
    const batch = []; for (let i = 0; i < B; i++) batch.push(TRAIN[D.randint(TRAIN.length)]);
    const loss = D.trainStep(model, opt, batch, vocab);
    emaLoss = emaLoss ? emaLoss * 0.9 + loss * 0.1 : loss;
    state.step++;
    if (s % 6 === 0) {
      state.lossHist.push(emaLoss);
      $('#kStep').textContent = state.step;
      $('#kLoss').textContent = emaLoss.toFixed(3);
      $('#trainBar').style.width = (100 * s / TOTAL) + '%';
      drawLoss();
      const secs = ((performance.now() - t0) / 1000).toFixed(0);
      setStatus(`Training… step ${state.step}/${TOTAL} · loss ${emaLoss.toFixed(3)} · ${secs}s`, false);
      await sleep(0);
    }
  }
  $('#trainBar').style.width = '100%';
  trained = true; unlock();
  window.__dllm = { model, vocab, D, L }; // exposed for the curious (and for tests)
  const g = quickGram(0.7);
  $('#kGram').textContent = (g * 100).toFixed(0) + '%';
  setStatus(`✓ Model trained — ${state.step} steps, loss ${emaLoss.toFixed(3)}, ${(g*100).toFixed(0)}% grammatical. Explore all six modules.`, true);
  $('#btnTrain').disabled = false; $('#btnStop').disabled = true;
  $('#btnTrain').textContent = '↻ Retrain';
}
function quickGram(temp) {
  let g = 0, N = 120;
  for (let i = 0; i < N; i++) { const r = D.diffusionSample(model, vocab, { steps: vocab.seqLen, temp }); if (L.isGrammatical(vocab, r.state)) g++; }
  return g / N;
}
$('#btnTrain').onclick = train;
$('#btnStop').onclick = () => { stopFlag = true; };

// loss curve
function drawLoss() {
  const cv = $('#lossCanvas'); fitCanvas(cv);
  const ctx = cv.getContext('2d'), W = cv.clientWidth, H = cv.clientHeight;
  ctx.clearRect(0, 0, W, H);
  const h = state.lossHist; if (h.length < 2) return;
  const maxL = Math.max(...h, 2.2), minL = 1.7;
  // floor line
  ctx.strokeStyle = '#2a3550'; ctx.setLineDash([4, 4]); ctx.lineWidth = 1;
  const yFloor = H - 18 - (1.92 - minL) / (maxL - minL) * (H - 30);
  ctx.beginPath(); ctx.moveTo(30, yFloor); ctx.lineTo(W - 6, yFloor); ctx.stroke(); ctx.setLineDash([]);
  ctx.fillStyle = '#5c6a82'; ctx.font = '10px monospace'; ctx.fillText('1.92 floor', 32, yFloor - 4);
  // curve
  const grad = ctx.createLinearGradient(0, 0, W, 0); grad.addColorStop(0, '#7c9cff'); grad.addColorStop(1, '#5eead4');
  ctx.strokeStyle = grad; ctx.lineWidth = 2; ctx.beginPath();
  h.forEach((v, i) => { const x = 30 + i / (h.length - 1) * (W - 36); const y = H - 18 - (v - minL) / (maxL - minL) * (H - 30); i ? ctx.lineTo(x, y) : ctx.moveTo(x, y); });
  ctx.stroke();
  ctx.fillStyle = '#5c6a82'; ctx.font = '10px monospace'; ctx.fillText('loss', 4, 14);
}

// animated generation
async function animateGen(container, fixed, temp, steps, outEl) {
  const trace = D.diffusionSample(model, vocab, { fixed: fixed || {}, temp, steps });
  // build initial state
  let cur = new Array(vocab.seqLen).fill(vocab.MASK);
  if (fixed) for (const k in fixed) cur[k] = fixed[k];
  renderSeq(container, cur, { fixed });
  await sleep(260);
  for (const st of trace.trace) {
    const just = new Set(st.committed.map(c => c.pos));
    renderSeq(container, st.state, { just, fixed, conf: st.conf });
    await sleep(430);
    renderSeq(container, st.state, { fixed, conf: st.conf });
    await sleep(90);
  }
  if (outEl) {
    const ok = L.isGrammatical(vocab, trace.state);
    outEl.innerHTML = `<span class="mono" style="color:${ok ? 'var(--good)' : 'var(--hot)'}">“${L.decode(vocab, trace.state)}”</span> ${ok ? '✓ grammatical' : '✗ slipped'}`;
  }
  return trace;
}
let genTemp = 0.7, genSteps = 6;
$('#temp').oninput = e => { genTemp = +e.target.value; $('#tempVal').textContent = genTemp.toFixed(2); };
$('#dsteps').oninput = e => { genSteps = +e.target.value; $('#stepsVal').textContent = genSteps; };
$('#btnGen').onclick = async () => { $('#btnGen').disabled = true; await animateGen($('#genSeq'), {}, genTemp, genSteps, $('#genOut')); $('#btnGen').disabled = false; };
$('#btnGen5').onclick = async () => {
  $('#btnGen5').disabled = true; const lines = [];
  for (let i = 0; i < 6; i++) { const r = D.diffusionSample(model, vocab, { steps: genSteps, temp: genTemp }); const ok = L.isGrammatical(vocab, r.state); lines.push(`<span class="mono" style="color:${ok?'var(--good)':'var(--hot)'}">“${L.decode(vocab, r.state)}”</span>`); }
  renderSeq($('#genSeq'), D.diffusionSample(model, vocab, { steps: genSteps, temp: genTemp }).state, {});
  $('#genOut').innerHTML = lines.join('<br>');
  $('#btnGen5').disabled = false;
};

// ==========================================================================
// MODULE 2 — forward process
// ==========================================================================
let fwdBase = L.sampleSentence(vocab, rnd), fwdT = 0.4;
function renderForward() {
  D.setSeed(999);
  const s = fwdBase.slice(); let m = 0;
  const cur = s.map((t, i) => { const masked = rnd() < fwdT; if (masked) m++; return masked ? vocab.MASK : t; });
  renderSeq($('#fwdSeq'), cur, {});
  $('#maskCount').textContent = `${m}/${vocab.seqLen} tokens masked · original: “${L.decode(vocab, fwdBase)}”`;
}
$('#tSlider').oninput = e => { fwdT = +e.target.value; $('#tVal').textContent = fwdT.toFixed(2); renderForward(); };
$('#btnResample').onclick = () => { fwdBase = L.sampleSentence(vocab, rnd); renderForward(); };
function drawForwardCurve() {
  const cv = $('#fwdCanvas'); fitCanvas(cv);
  const ctx = cv.getContext('2d'), W = cv.clientWidth, H = cv.clientHeight;
  ctx.clearRect(0, 0, W, H);
  const pad = 30;
  ctx.strokeStyle = '#22304a'; ctx.lineWidth = 1; ctx.beginPath(); ctx.moveTo(pad, H - pad); ctx.lineTo(W - 8, H - pad); ctx.moveTo(pad, 10); ctx.lineTo(pad, H - pad); ctx.stroke();
  ctx.fillStyle = '#5c6a82'; ctx.font = '10px monospace';
  ctx.fillText('surviving', 4, 14); ctx.fillText('t=0', pad - 6, H - 12); ctx.fillText('t=1', W - 26, H - 12);
  // line survivors = L*(1-t)
  ctx.strokeStyle = '#5eead4'; ctx.lineWidth = 2; ctx.beginPath();
  for (let i = 0; i <= 100; i++) { const t = i / 100; const x = pad + t * (W - pad - 8); const y = 10 + t * (H - pad - 10); i ? ctx.lineTo(x, y) : ctx.moveTo(x, y); }
  ctx.stroke();
  // current t marker
  const x = pad + fwdT * (W - pad - 8);
  ctx.strokeStyle = '#ff7597'; ctx.setLineDash([3, 3]); ctx.beginPath(); ctx.moveTo(x, 10); ctx.lineTo(x, H - pad); ctx.stroke(); ctx.setLineDash([]);
  ctx.fillStyle = '#ff7597'; ctx.fillText(`t=${fwdT.toFixed(2)} → ${(vocab.seqLen*(1-fwdT)).toFixed(1)} survive`, Math.min(x + 6, W - 130), 24);
}

// ==========================================================================
// MODULE 3 — parallel vs sequential
// ==========================================================================
function tokLine(seq, justSet, prev) {
  const wrap = el('span', 'tokline');
  seq.forEach((t, i) => {
    const masked = t === vocab.MASK;
    const isNew = justSet && justSet.has(i);
    const tk = el('span', 'tk' + (masked ? ' m' : (isNew ? ' n' : '')), masked ? '▒' : vocab.words[t]);
    wrap.appendChild(tk);
  });
  return wrap;
}
function renderTrace(container, trace, initFixed) {
  container.innerHTML = '';
  let cur = new Array(vocab.seqLen).fill(vocab.MASK); if (initFixed) for (const k in initFixed) cur[k] = initFixed[k];
  const row0 = el('div', 'stp'); row0.appendChild(el('span', 'idx', 'init')); const t0 = el('span', 'txt'); t0.appendChild(tokLine(cur, null)); row0.appendChild(t0); container.appendChild(row0);
  trace.forEach((st, k) => {
    const row = el('div', 'stp'); row.appendChild(el('span', 'idx', 'pass ' + (k + 1)));
    const txt = el('span', 'txt'); txt.appendChild(tokLine(st.state, new Set(st.committed.map(c => c.pos)))); row.appendChild(txt);
    container.appendChild(row);
  });
}
$('#thr').oninput = e => $('#thrVal').textContent = (+e.target.value).toFixed(2);
$('#btnRace').onclick = () => {
  const thr = +$('#thr').value;
  // Both decoders are greedy (temp 0) so the race is purely about the commit
  // *schedule*, not sampling luck. Parallel commits every position clearing the
  // confidence bar; sequential commits exactly one (the most confident) per pass.
  const par = confidenceDecode(thr);
  const seq = confidenceDecode(2); // threshold 2 is unreachable -> falls back to 1/pass
  renderTrace($('#parSteps'), par.trace, {});
  renderTrace($('#seqSteps'), seq.trace, {});
  $('#pNFE').textContent = par.trace.length;
  $('#sNFE').textContent = seq.trace.length;
  const speed = (seq.trace.length / Math.max(1, par.trace.length)).toFixed(1);
  $('#raceNote').innerHTML = `Same model, same greedy decode — only the schedule differs. Parallel finished in <b>${par.trace.length}</b> forward passes vs sequential's <b>${seq.trace.length}</b>: a <b style="color:var(--acc)">${speed}×</b> cut in network calls. The absolute confidences are low (~0.13–0.27) because this toy language is deliberately random <i>within</i> each slot — a worst case for parallel decoding. Real language is far more predictable token-to-token, which is why Fast-dLLM &amp; LLaDA-2 reach 5–10× in practice. Lower the threshold to commit more per pass (and trust the model less).`;
};
// confidence-threshold decode: each pass, commit every masked position with conf>=thr (at least 1)
function confidenceDecode(thr) {
  let state = new Array(vocab.seqLen).fill(vocab.MASK);
  const trace = [];
  for (let pass = 0; pass < vocab.seqLen; pass++) {
    const rem = state.map((v, i) => i).filter(i => state[i] === vocab.MASK);
    if (!rem.length) break;
    const fp = D.forwardProbs(model, state, false);
    const scored = rem.map(i => { const a = D.argmaxRow(fp.probs, i, fp.V); return { i, tok: a.idx, conf: a.p }; });
    scored.sort((a, b) => b.conf - a.conf);
    let commit = scored.filter(s => s.conf >= thr);
    if (!commit.length) commit = [scored[0]];
    const committed = [];
    commit.forEach(c => { state[c.i] = c.tok; committed.push({ pos: c.i, tok: c.tok, conf: c.conf }); });
    trace.push({ state: state.slice(), committed });
  }
  return { state, trace };
}

// ==========================================================================
// MODULE 4 — infilling
// ==========================================================================
let infState = null; // {tok, fixed}
function defaultTemplate() {
  const id = w => vocab.words.indexOf(w);
  return { tok: [id('the'), vocab.MASK, id('dragon'), id('summoned'), id('a'), vocab.MASK], fixed: { 0: true, 2: true, 3: true, 4: true } };
}
function renderInfill() {
  const c = $('#infSeq'); c.innerHTML = '';
  infState.tok.forEach((t, i) => {
    const isFixed = infState.fixed[i];
    const e = tokEl(isFixed ? t : vocab.MASK, { pos: i, fixed: isFixed });
    e.style.cursor = 'pointer';
    e.title = 'click to ' + (isFixed ? 'mask' : 'fix') + ' this slot';
    e.onclick = () => {
      if (infState.fixed[i]) { delete infState.fixed[i]; }
      else { infState.fixed[i] = true; if (infState.tok[i] === vocab.MASK) infState.tok[i] = vocab.slotIds[i][0]; }
      renderInfill();
    };
    // fixed cells: allow cycling the word by right-click / shift-click
    if (isFixed) {
      const cyc = () => { const opts = vocab.slotIds[i]; const cur = opts.indexOf(infState.tok[i]); infState.tok[i] = opts[(cur + 1) % opts.length]; renderInfill(); };
      e.oncontextmenu = ev => { ev.preventDefault(); cyc(); };
      const btn = el('span', 'slot', '↔ cycle'); btn.style.cursor = 'pointer'; btn.style.color = '#7c9cff';
      btn.onclick = ev => { ev.stopPropagation(); cyc(); };
      e.appendChild(btn);
    }
    c.appendChild(e);
  });
}
$('#btnInfReset').onclick = () => { infState = defaultTemplate(); renderInfill(); $('#infOut').textContent = ''; };
$('#itemp').oninput = e => $('#itempVal').textContent = (+e.target.value).toFixed(2);
$('#btnInfill').onclick = async () => {
  $('#btnInfill').disabled = true;
  const fixed = {}; for (const i in infState.fixed) fixed[i] = infState.tok[i];
  await animateGen($('#infSeq'), fixed, +$('#itemp').value, Math.max(1, vocab.seqLen - Object.keys(fixed).length), $('#infOut'));
  // restore clickable template with filled values shown
  $('#btnInfill').disabled = false;
};

// ==========================================================================
// MODULE 5 — sweeps
// ==========================================================================
$('#btnSweep').onclick = async () => {
  $('#btnSweep').disabled = true;
  const stepVals = [1, 2, 3, 4, 5, 6];
  const stepG = [], stepU = [];
  for (const st of stepVals) { const r = measure(st, 0.7); stepG.push(r.g); stepU.push(r.u); $('#sweepStat').textContent = `steps sweep… ${st}/6`; await sleep(0); drawSweep('#stepCanvas', stepVals, stepG, stepU, 'steps'); }
  const tVals = [0, 0.2, 0.4, 0.6, 0.8, 1.0, 1.2];
  const tG = [], tU = [];
  for (const t of tVals) { const r = measure(6, t); tG.push(r.g); tU.push(r.u); $('#sweepStat').textContent = `temp sweep… ${t.toFixed(1)}`; await sleep(0); drawSweep('#tempCanvas', tVals, tG, tU, 'temp'); }
  $('#sweepStat').textContent = 'done ✓';
  $('#btnSweep').disabled = false;
};
function measure(steps, temp) {
  let g = 0; const set = new Set(); const N = 300;
  for (let i = 0; i < N; i++) { const r = D.diffusionSample(model, vocab, { steps, temp }); if (L.isGrammatical(vocab, r.state)) g++; set.add(r.state.join()); }
  return { g: g / N, u: set.size / N };
}
function drawSweep(sel, xs, g, u, xlab) {
  const cv = $(sel); fitCanvas(cv);
  const ctx = cv.getContext('2d'), W = cv.clientWidth, H = cv.clientHeight, pad = 30;
  ctx.clearRect(0, 0, W, H);
  ctx.strokeStyle = '#22304a'; ctx.beginPath(); ctx.moveTo(pad, 10); ctx.lineTo(pad, H - pad); ctx.lineTo(W - 8, H - pad); ctx.stroke();
  ctx.fillStyle = '#5c6a82'; ctx.font = '10px monospace';
  ctx.fillText('100%', 2, 14); ctx.fillText('0', pad - 12, H - pad + 2); ctx.fillText(xlab, W / 2, H - 6);
  const X = i => pad + (xs.length === 1 ? 0.5 : i / (xs.length - 1)) * (W - pad - 10);
  const Y = v => (H - pad) - v * (H - pad - 10);
  const plot = (arr, col) => {
    ctx.strokeStyle = col; ctx.lineWidth = 2; ctx.beginPath();
    arr.forEach((v, i) => { const x = X(i), y = Y(v); i ? ctx.lineTo(x, y) : ctx.moveTo(x, y); }); ctx.stroke();
    arr.forEach((v, i) => { ctx.fillStyle = col; ctx.beginPath(); ctx.arc(X(i), Y(v), 3, 0, 7); ctx.fill(); });
  };
  plot(g, '#5eead4'); plot(u, '#ff7597');
  ctx.fillStyle = '#5c6a82';
  xs.forEach((x, i) => ctx.fillText(typeof x === 'number' && x % 1 ? x.toFixed(1) : x, X(i) - 4, H - pad + 14));
}

// ---- canvas hi-dpi -------------------------------------------------------
// The <canvas height="…"> attribute is our intended CSS height. We fix the CSS
// height once, then size the backing store to devicePixelRatio for crispness.
function fitCanvas(cv) {
  const dpr = window.devicePixelRatio || 1;
  if (!cv._cssH) { cv._cssH = cv.getAttribute('height') ? +cv.getAttribute('height') : cv.clientHeight || 180; cv.style.height = cv._cssH + 'px'; }
  const w = cv.clientWidth || cv.parentElement.clientWidth || 300;
  const h = cv._cssH;
  cv.width = Math.round(w * dpr);
  cv.height = Math.round(h * dpr);
  cv.style.height = h + 'px';
  const ctx = cv.getContext('2d'); ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
}

// ---- init ----------------------------------------------------------------
renderSeq($('#genSeq'), new Array(vocab.seqLen).fill(vocab.MASK), {});
renderForward(); drawForwardCurve();
infState = defaultTemplate(); renderInfill();
window.addEventListener('resize', () => { drawLoss(); drawForwardCurve(); });
})();
