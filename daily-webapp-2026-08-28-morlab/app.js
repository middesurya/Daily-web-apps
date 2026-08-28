/* ========================================================================
   MORLab application logic. Depends on the inlined engine (T, MoRModel,
   Adam, crossEntropy, backward, clipGrad, setTape, makeRng, add).
   ======================================================================== */
'use strict';
const $ = (id) => document.getElementById(id);
const clamp = (x, a, b) => Math.max(a, Math.min(b, x));
const lerp = (a, b, t) => a + (b - a) * t;

// ---- Corpora (heterogeneous difficulty highlights adaptive depth) ----
function buildAddition() {
  let s = '';
  const rng = makeRng(99);
  for (let n = 0; n < 60; n++) {
    const a = Math.floor(rng() * 9), b = Math.floor(rng() * 9);
    s += `${a}+${b}=${a + b} ; `;
  }
  return s;
}
function buildBrackets() {
  let s = '', depth = 0; const rng = makeRng(7);
  for (let i = 0; i < 240; i++) {
    if (depth > 0 && (rng() < 0.5 || depth > 4)) { s += ') '; depth--; }
    else { s += '( '; depth++; }
  }
  while (depth-- > 0) s += ') ';
  return s;
}
const CORPORA = {
  nursery: {
    label: 'Nursery rhyme',
    text: 'the quick brown fox jumps over the lazy dog . the dog barks and the fox runs away fast . a quick brown fox and a lazy old dog nap in the warm sun . ',
    probe: 'the quick brown fox',
    note: 'Natural language — function words are predictable, content words need more computation.'
  },
  addition: {
    label: 'Addition facts',
    text: buildAddition(),
    probe: '7+5=',
    note: 'The answer digit after "=" is the hard token; MoR learns to spend recursion there.'
  },
  brackets: {
    label: 'Bracket matching',
    text: buildBrackets(),
    probe: '( ( ) ( ) )',
    note: 'Closing brackets require tracking nesting depth — a computation MoR can allocate.'
  }
};

function makeVocab(text) {
  const chars = Array.from(new Set(text.split(''))).sort();
  const stoi = {}, itos = {};
  chars.forEach((c, i) => { stoi[c] = i; itos[i] = c; });
  return { chars, stoi, itos, V: chars.length };
}

// ---- Trainer: manages up to 3 models (for architecture comparison) ----
const ARCH_COLORS = { vanilla: '#f472b6', ut: '#fbbf24', mor: '#38bdf8' };
const ARCH_NAMES = { vanilla: 'Vanilla (R distinct blocks)', ut: 'Universal (1 block ×R, fixed)', mor: 'MoR (1 block, adaptive depth)' };

const Trainer = {
  running: false, models: {}, vocab: null, data: null, corpusKey: 'nursery',
  cfg: { d: 40, ff: 80, R: 4, Tmax: 32, nHeads: 4, lr: 0.006, lambda: 0.03, B: 4, Tseq: 24 },
  hist: { vanilla: [], ut: [], mor: [] }, step: 0, active: ['mor'],
  depthHist: [], entropyHist: [],

  init(corpusKey, archs) {
    this.corpusKey = corpusKey;
    const c = CORPORA[corpusKey];
    this.vocab = makeVocab(c.text);
    this.data = c.text.split('').map(ch => this.vocab.stoi[ch]);
    this.models = {}; this.hist = { vanilla: [], ut: [], mor: [] };
    this.depthHist = []; this.entropyHist = [];
    this.step = 0; this.active = archs;
    for (const a of archs) {
      const m = new MoRModel({ V: this.vocab.V, d: this.cfg.d, ff: this.cfg.ff, R: this.cfg.R, Tmax: this.cfg.Tmax, nHeads: this.cfg.nHeads, mode: a, seed: 1234 });
      m._opt = new Adam(m.params(), this.cfg.lr, 0.9, 0.999, 1e-4);
      this.models[a] = m;
    }
  },
  batch(rng) {
    const T = this.cfg.Tseq, d = this.data;
    const i = Math.floor(rng() * (d.length - T - 1));
    return { ids: d.slice(i, i + T), tgt: d.slice(i + 1, i + T + 1) };
  },
  trainStep(rng) {
    const { B, lambda } = this.cfg;
    for (const a of this.active) {
      const m = this.models[a]; const opt = m._opt;
      const tape = []; setTape(tape); opt.zero();
      let total = null, lossSum = 0;
      for (let b = 0; b < B; b++) {
        const { ids, tgt } = this.batch(rng);
        const o = m.forward(ids);
        let l = crossEntropy(o.logits, tgt);
        lossSum += o.logits._probsLoss = l.data[0];
        if (a === 'mor' && o.expDepth) {
          const reg = new T(1, 1); reg.data[0] = lambda * o.expDepth.data[0]; reg.requiresGrad = true;
          reg._parents = [o.expDepth]; reg._back = () => { o.expDepth.ensureGrad(); o.expDepth.grad[0] += lambda * reg.grad[0]; };
          tape.push(reg); l = add(l, reg);
        }
        total = total ? add(total, l) : l;
      }
      const avg = new T(1, 1); avg.data[0] = total.data[0] / B; avg.requiresGrad = true;
      avg._parents = [total]; avg._back = () => { total.ensureGrad(); total.grad[0] += avg.grad[0] / B; };
      tape.push(avg);
      backward(avg); clipGrad(m.params(), 1.0); opt.step(); setTape(null);
      this.hist[a].push(lossSum / B);
    }
    this.step++;
    // record MoR router stats
    if (this.models.mor) this.recordRouter();
  },
  recordRouter() {
    const c = CORPORA[this.corpusKey];
    const probe = c.probe.split('').map(ch => this.vocab.stoi[ch] ?? 0);
    setTape(null);
    const o = this.models.mor.forward(probe);
    const R = this.cfg.R, n = probe.length;
    const counts = new Array(R).fill(0); let ent = 0;
    for (let i = 0; i < n; i++) {
      let best = 0, bv = -1, e = 0;
      for (let r = 0; r < R; r++) { const p = o.depthProbs.data[i * R + r]; if (p > bv) { bv = p; best = r; } if (p > 1e-9) e += -p * Math.log(p); }
      counts[best]++; ent += e;
    }
    this.depthHist = counts.map(x => x / n);
    this.entropyHist.push(ent / n);
    this._lastProbe = { probe, depthProbs: o.depthProbs, n, R };
  }
};

// ---- Canvas helpers ----
function fitCanvas(cv) {
  const r = cv.getBoundingClientRect();
  const dpr = window.devicePixelRatio || 1;
  cv.width = Math.max(1, Math.floor(r.width * dpr));
  cv.height = Math.max(1, Math.floor(r.height * dpr));
  const ctx = cv.getContext('2d'); ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  return { ctx, w: r.width, h: r.height };
}
function depthColor(depth, R) {
  // 1 -> cool teal, R -> hot magenta
  const t = (depth - 1) / Math.max(1e-6, R - 1);
  const r = Math.round(lerp(56, 244, t));
  const g = Math.round(lerp(189, 63, t) * (1 - 0.25 * t) + 40 * t);
  const b = Math.round(lerp(248, 148, t));
  return `rgb(${r},${clamp(g,40,220)},${b})`;
}

function drawLossCurve() {
  const cv = $('lossCanvas'); if (!cv) return;
  const { ctx, w, h } = fitCanvas(cv);
  ctx.clearRect(0, 0, w, h);
  const pad = { l: 44, r: 12, t: 14, b: 24 };
  const series = Trainer.active.map(a => ({ a, data: Trainer.hist[a] })).filter(s => s.data.length);
  let maxLen = 1, maxV = 0.5, minV = 0;
  for (const s of series) { maxLen = Math.max(maxLen, s.data.length); for (const v of s.data) maxV = Math.max(maxV, v); }
  maxV = Math.min(maxV, 6);
  // grid
  ctx.strokeStyle = 'rgba(148,163,184,0.12)'; ctx.lineWidth = 1; ctx.fillStyle = '#64748b'; ctx.font = '10px ui-monospace,monospace';
  for (let g = 0; g <= 4; g++) {
    const y = pad.t + (h - pad.t - pad.b) * g / 4;
    ctx.beginPath(); ctx.moveTo(pad.l, y); ctx.lineTo(w - pad.r, y); ctx.stroke();
    ctx.fillText((maxV * (1 - g / 4)).toFixed(1), 6, y + 3);
  }
  for (const s of series) {
    ctx.strokeStyle = ARCH_COLORS[s.a]; ctx.lineWidth = 1.8; ctx.beginPath();
    for (let i = 0; i < s.data.length; i++) {
      const x = pad.l + (w - pad.l - pad.r) * i / Math.max(1, maxLen - 1);
      const y = pad.t + (h - pad.t - pad.b) * (1 - clamp(s.data[i], minV, maxV) / maxV);
      i === 0 ? ctx.moveTo(x, y) : ctx.lineTo(x, y);
    }
    ctx.stroke();
  }
  ctx.fillStyle = '#94a3b8'; ctx.fillText('cross-entropy loss vs step', pad.l + 4, h - 8);
}

function drawDepthHeatmap() {
  const cv = $('heatCanvas'); if (!cv || !Trainer.models.mor || !Trainer._lastProbe) return;
  const { ctx, w, h } = fitCanvas(cv);
  ctx.clearRect(0, 0, w, h);
  const { probe, depthProbs, n, R } = Trainer._lastProbe;
  const itos = Trainer.vocab.itos;
  const cw = Math.min(46, (w - 8) / n), x0 = 4, cellH = 34, y0 = 10;
  for (let i = 0; i < n; i++) {
    let e = 0; for (let r = 0; r < R; r++) e += depthProbs.data[i * R + r] * (r + 1);
    const x = x0 + i * cw;
    ctx.fillStyle = depthColor(e, R);
    roundRect(ctx, x + 1, y0, cw - 2, cellH, 5); ctx.fill();
    ctx.fillStyle = 'rgba(2,6,23,0.85)'; ctx.font = 'bold 15px ui-monospace,monospace'; ctx.textAlign = 'center';
    const ch = itos[probe[i]] === ' ' ? '␣' : itos[probe[i]];
    ctx.fillText(ch, x + cw / 2, y0 + 22);
    ctx.fillStyle = '#cbd5e1'; ctx.font = '9px ui-monospace,monospace';
    ctx.fillText(e.toFixed(1), x + cw / 2, y0 + cellH + 12);
  }
  ctx.textAlign = 'left';
  // legend
  const ly = y0 + cellH + 22;
  for (let r = 1; r <= R; r++) {
    ctx.fillStyle = depthColor(r, R); roundRect(ctx, x0 + (r - 1) * 62, ly, 12, 12, 3); ctx.fill();
    ctx.fillStyle = '#94a3b8'; ctx.font = '10px ui-monospace,monospace'; ctx.fillText('depth ' + r, x0 + (r - 1) * 62 + 16, ly + 10);
  }
}
function roundRect(ctx, x, y, w, h, r) {
  ctx.beginPath(); ctx.moveTo(x + r, y);
  ctx.arcTo(x + w, y, x + w, y + h, r); ctx.arcTo(x + w, y + h, x, y + h, r);
  ctx.arcTo(x, y + h, x, y, r); ctx.arcTo(x, y, x + w, y, r); ctx.closePath();
}

function drawRouterBars() {
  const cv = $('routerCanvas'); if (!cv) return;
  const { ctx, w, h } = fitCanvas(cv);
  ctx.clearRect(0, 0, w, h);
  const R = Trainer.cfg.R, hist = Trainer.depthHist;
  if (!hist.length) { ctx.fillStyle = '#64748b'; ctx.font = '12px system-ui'; ctx.fillText('Train MoR to populate routing histogram', 14, h / 2); return; }
  const bw = (w - 40) / R, base = h - 26;
  for (let r = 0; r < R; r++) {
    const frac = hist[r]; const bh = frac * (base - 16);
    ctx.fillStyle = depthColor(r + 1, R);
    roundRect(ctx, 24 + r * bw + 6, base - bh, bw - 12, bh, 4); ctx.fill();
    ctx.fillStyle = '#e2e8f0'; ctx.font = '11px ui-monospace,monospace'; ctx.textAlign = 'center';
    ctx.fillText((frac * 100).toFixed(0) + '%', 24 + r * bw + bw / 2, base - bh - 6);
    ctx.fillStyle = '#94a3b8'; ctx.fillText('r=' + (r + 1), 24 + r * bw + bw / 2, base + 16);
  }
  ctx.textAlign = 'left';
}

// ---- Training loop control ----
let rafId = null; const trainRng = makeRng(2025);
function loopTick() {
  if (!Trainer.running) return;
  const micro = 3;
  for (let k = 0; k < micro; k++) Trainer.trainStep(trainRng);
  drawLossCurve(); drawDepthHeatmap(); drawRouterBars(); updateStats();
  rafId = setTimeout(loopTick, 0);
}
function startTrain() {
  if (Trainer.running) return;
  const corpus = $('corpusSel').value;
  const archs = Array.from(document.querySelectorAll('.archChk:checked')).map(c => c.value);
  if (!archs.length) { archs.push('mor'); }
  Trainer.cfg.R = parseInt($('rSlider').value);
  Trainer.cfg.lambda = parseFloat($('lamSlider').value);
  Trainer.cfg.lr = parseFloat($('lrSlider').value);
  Trainer.init(corpus, archs);
  Trainer.running = true; $('trainBtn').textContent = '⏸ Pause';
  loopTick();
}
function stopTrain() { Trainer.running = false; if (rafId) clearTimeout(rafId); $('trainBtn').textContent = '▶ Resume'; }
function toggleTrain() { Trainer.running ? stopTrain() : (Trainer.models.mor || Object.keys(Trainer.models).length ? (Trainer.running = true, $('trainBtn').textContent = '⏸ Pause', loopTick()) : startTrain()); }

function updateStats() {
  const s = $('statBox'); if (!s) return;
  const rows = [];
  rows.push(`<div class="statline"><span>step</span><b>${Trainer.step}</b></div>`);
  for (const a of Trainer.active) {
    const hh = Trainer.hist[a]; const v = hh.length ? hh[hh.length - 1] : NaN;
    rows.push(`<div class="statline"><span style="color:${ARCH_COLORS[a]}">${a}</span><b>${isFinite(v) ? v.toFixed(3) : '–'}</b></div>`);
  }
  if (Trainer.depthHist.length) {
    let avg = 0; Trainer.depthHist.forEach((f, r) => avg += f * (r + 1));
    rows.push(`<div class="statline"><span>avg depth</span><b>${avg.toFixed(2)} / ${Trainer.cfg.R}</b></div>`);
    const ent = Trainer.entropyHist.length ? Trainer.entropyHist[Trainer.entropyHist.length - 1] : 0;
    rows.push(`<div class="statline"><span>route entropy</span><b>${ent.toFixed(2)}</b></div>`);
    // compute saving vs universal (depth R for all)
    const save = 100 * (1 - avg / Trainer.cfg.R);
    rows.push(`<div class="statline"><span>compute saved</span><b style="color:#4ade80">${save.toFixed(0)}%</b></div>`);
  }
  s.innerHTML = rows.join('');
  const s2 = $('statBox2'); if (s2) s2.innerHTML = rows.join('');
}

/* ================= Module 2: Adaptive Depth Explorer ================= */
function explore() {
  const out = $('exploreOut');
  if (!Trainer.models.mor) { out.innerHTML = '<div class="hint">Train a MoR model in the <b>Trainer</b> tab first (the explorer reads its live weights).</div>'; return; }
  const raw = $('exploreInput').value;
  const stoi = Trainer.vocab.stoi;
  const ids = [], chs = [];
  for (const ch of raw) { if (ch in stoi) { ids.push(stoi[ch]); chs.push(ch); } }
  if (!ids.length) { out.innerHTML = '<div class="hint">No characters from this corpus\' vocabulary. Vocab: <code>' + Trainer.vocab.chars.join('').replace(/ /g, '␣') + '</code></div>'; return; }
  setTape(null);
  const o = Trainer.models.mor.forward(ids);
  const R = Trainer.cfg.R;
  let html = '<div class="tokrow">';
  for (let i = 0; i < ids.length; i++) {
    let e = 0, dist = [];
    for (let r = 0; r < R; r++) { const p = o.depthProbs.data[i * R + r]; e += p * (r + 1); dist.push((p * 100).toFixed(0)); }
    const ch = chs[i] === ' ' ? '␣' : chs[i];
    html += `<div class="tok" style="background:${depthColor(e, R)}" title="depth dist: ${dist.map((p, r) => 'r' + (r + 1) + '=' + p + '%').join('  ')}"><span class="tokch">${ch}</span><span class="tokd">${e.toFixed(1)}</span></div>`;
  }
  html += '</div>';
  let mean = 0; for (let i = 0; i < ids.length; i++) { let e = 0; for (let r = 0; r < R; r++) e += o.depthProbs.data[i * R + r] * (r + 1); mean += e; }
  mean /= ids.length;
  html += `<div class="hint">Mean recursion depth <b>${mean.toFixed(2)}</b> of ${R}. Hotter (magenta) tokens received more recursive computation. Hover a token for its full depth distribution.</div>`;
  out.innerHTML = html;
}

/* ================= Module 3: Routing Playground ================= */
const RP = { n: 16, scores: [], R: 3, capacity: 1.0, seed: 4 };
function rpInit() {
  const rng = makeRng(RP.seed);
  RP.scores = []; for (let i = 0; i < RP.n; i++) RP.scores.push(rng());
  rpDraw();
}
function rpDraw() {
  const R = RP.R = parseInt($('rpR').value);
  RP.capacity = parseFloat($('rpCap').value);
  $('rpCapVal').textContent = RP.capacity.toFixed(2);
  // token-choice: depth = 1 + round(score*(R-1))
  const tc = RP.scores.map(s => 1 + Math.round(s * (R - 1)));
  // expert-choice: at each depth level, keep top (capacity * n / R)?? MoR expert-choice: capacity per depth = k; tokens ranked by router score; top-k continue at each successive recursion.
  // We model: capacity fraction c; at recursion step r (1..R), number kept = ceil(n * c^r)?? Use hierarchical top-k with ratio.
  const order = RP.scores.map((s, i) => [s, i]).sort((a, b) => b[0] - a[0]).map(x => x[1]);
  const ecDepth = new Array(RP.n).fill(1);
  let keep = RP.n;
  for (let r = 2; r <= R; r++) {
    keep = Math.floor(keep * RP.capacity + 1e-9);
    for (let j = 0; j < keep; j++) ecDepth[order[j]] = r;
  }
  renderRoute('rpTC', tc, R, 'Token-choice: each token independently commits to a depth from its router score.');
  renderRoute('rpEC', ecDepth, R, `Expert-choice: only the top ${(RP.capacity * 100).toFixed(0)}% survive each recursion (guaranteed compute budget, perfect load balance).`);
  // FLOP accounting
  const full = RP.n * R;
  const costTC = tc.reduce((a, b) => a + b, 0);
  const costEC = ecDepth.reduce((a, b) => a + b, 0);
  $('rpFlops').innerHTML = `<div class="statline"><span>dense (all depth ${R})</span><b>${full} block-applications</b></div>` +
    `<div class="statline"><span style="color:#38bdf8">token-choice</span><b>${costTC} (${(100 * costTC / full).toFixed(0)}%)</b></div>` +
    `<div class="statline"><span style="color:#a78bfa">expert-choice</span><b>${costEC} (${(100 * costEC / full).toFixed(0)}%)</b></div>`;
}
function renderRoute(id, depths, R, caption) {
  let html = '<div class="tokrow">';
  for (let i = 0; i < depths.length; i++) {
    html += `<div class="tok sm" style="background:${depthColor(depths[i], R)}"><span class="tokch">${i}</span><span class="tokd">×${depths[i]}</span></div>`;
  }
  html += '</div><div class="hint">' + caption + '</div>';
  $(id).innerHTML = html;
}

/* ================= Module 4: KV Cache Lab ================= */
function kvDraw() {
  const n = parseInt($('kvSeq').value), R = parseInt($('kvR').value), cap = parseFloat($('kvCap').value);
  $('kvSeqVal').textContent = n; $('kvRVal').textContent = R; $('kvCapVal').textContent = cap.toFixed(2);
  // Vanilla: R distinct layers each cache n tokens -> R*n KV entries
  // Universal: shared params but still R passes, cache R*n (recompute each depth)
  // MoR recursion-wise: at depth r, only active tokens cache. active_r = n*cap^(r-1). sum -> n*(1-cap^R)/(1-cap)
  // MoR recursive-sharing: KV computed once at depth1 for n tokens, reused -> n entries total
  let active = n, rwCache = 0;
  const actives = [];
  for (let r = 1; r <= R; r++) { actives.push(Math.round(active)); rwCache += Math.round(active); active *= cap; }
  const vanilla = R * n, shared = n;
  const cv = $('kvCanvas'); const { ctx, w, h } = fitCanvas(cv);
  ctx.clearRect(0, 0, w, h);
  // draw per-depth active token bars
  const rowH = (h - 20) / R;
  for (let r = 0; r < R; r++) {
    const y = 8 + r * rowH;
    const cells = actives[r], cw = Math.min(16, (w - 90) / n);
    ctx.fillStyle = '#94a3b8'; ctx.font = '10px ui-monospace,monospace'; ctx.fillText('depth ' + (r + 1), 4, y + rowH / 2 + 3);
    for (let i = 0; i < n; i++) {
      ctx.fillStyle = i < cells ? depthColor(r + 1, R) : 'rgba(148,163,184,0.12)';
      roundRect(ctx, 62 + i * cw, y + 4, cw - 2, rowH - 10, 2); ctx.fill();
    }
  }
  $('kvStats').innerHTML =
    `<div class="statline"><span>Vanilla / Universal cache</span><b>${vanilla} KV</b></div>` +
    `<div class="statline"><span style="color:#38bdf8">MoR recursion-wise</span><b>${rwCache} KV (${(100 * rwCache / vanilla).toFixed(0)}%)</b></div>` +
    `<div class="statline"><span style="color:#4ade80">MoR recursive-sharing</span><b>${shared} KV (${(100 * shared / vanilla).toFixed(0)}%)</b></div>`;
}

/* ================= Module 5: Compute–Quality Pareto ================= */
const PARETO = { pts: [], running: false };
function paretoFlops(mode, R, avgDepth, d, ff) {
  const blockMac = 4 * d * d + 2 * d * ff; // per token per block
  if (mode === 'vanilla') return R * blockMac;
  if (mode === 'ut') return R * blockMac;
  return avgDepth * blockMac + d * R; // mor + router
}
function paretoParams(mode, R, d, ff, V) {
  const blockP = 4 * d * d + 2 * d * ff + 4 * d;
  const emb = 2 * V * d + d * V;
  return emb + (mode === 'vanilla' ? R * blockP : blockP) + (mode === 'mor' ? d * R : 0);
}
async function runSweep() {
  if (PARETO.running) return; PARETO.running = true;
  $('sweepBtn').textContent = 'Running…'; PARETO.pts = [];
  const corpus = $('corpusSel').value || 'nursery';
  const c = CORPORA[corpus]; const vocab = makeVocab(c.text);
  const data = c.text.split('').map(ch => vocab.stoi[ch]);
  const d = 32, ff = 64, Tseq = 20, B = 4, steps = 120;
  const configs = [
    { mode: 'vanilla', R: 1 }, { mode: 'vanilla', R: 2 }, { mode: 'vanilla', R: 4 },
    { mode: 'ut', R: 3 }, { mode: 'ut', R: 4 },
    { mode: 'mor', R: 4, lambda: 0.02 }, { mode: 'mor', R: 4, lambda: 0.08 }, { mode: 'mor', R: 4, lambda: 0.2 }
  ];
  const rng = makeRng(77);
  for (let ci = 0; ci < configs.length; ci++) {
    const cf = configs[ci];
    const m = new MoRModel({ V: vocab.V, d, ff, R: cf.R, Tmax: 32, nHeads: 4, mode: cf.mode, seed: 321 });
    const opt = new Adam(m.params(), 0.007, 0.9, 0.999, 1e-4);
    let finalLoss = 0, avgDepthAcc = 0, cnt = 0;
    for (let s = 0; s < steps; s++) {
      const tape = []; setTape(tape); opt.zero(); let total = null, ls = 0;
      for (let b = 0; b < B; b++) {
        const i = Math.floor(rng() * (data.length - Tseq - 1));
        const ids = data.slice(i, i + Tseq), tgt = data.slice(i + 1, i + Tseq + 1);
        const o = m.forward(ids); let l = crossEntropy(o.logits, tgt); ls += l.data[0];
        if (cf.mode === 'mor') {
          const reg = new T(1, 1); reg.data[0] = cf.lambda * o.expDepth.data[0]; reg.requiresGrad = true;
          reg._parents = [o.expDepth]; reg._back = () => { o.expDepth.ensureGrad(); o.expDepth.grad[0] += cf.lambda * reg.grad[0]; };
          tape.push(reg); l = add(l, reg);
          if (s > steps - 30) { let ad = 0; for (let k = 0; k < o.depthProbs.r; k++) for (let r = 0; r < cf.R; r++) ad += o.depthProbs.data[k * cf.R + r] * (r + 1); avgDepthAcc += ad / o.depthProbs.r; cnt++; }
        }
        total = total ? add(total, l) : l;
      }
      const avg = new T(1, 1); avg.data[0] = total.data[0] / B; avg.requiresGrad = true;
      avg._parents = [total]; avg._back = () => { total.ensureGrad(); total.grad[0] += avg.grad[0] / B; };
      tape.push(avg); backward(avg); clipGrad(m.params(), 1.0); opt.step(); setTape(null);
      if (s > steps - 20) finalLoss += ls / B;
    }
    finalLoss /= 20;
    const avgDepth = cf.mode === 'mor' ? avgDepthAcc / Math.max(1, cnt) : cf.R;
    const flops = paretoFlops(cf.mode, cf.R, avgDepth, d, ff);
    const params = paretoParams(cf.mode, cf.R, d, ff, vocab.V);
    PARETO.pts.push({ mode: cf.mode, R: cf.R, lambda: cf.lambda, loss: finalLoss, flops, params, avgDepth });
    drawPareto(); $('sweepBtn').textContent = `Running… ${ci + 1}/${configs.length}`;
    await new Promise(r => setTimeout(r, 5));
  }
  PARETO.running = false; $('sweepBtn').textContent = '↻ Re-run sweep';
}
function drawPareto() {
  const cv = $('paretoCanvas'); const { ctx, w, h } = fitCanvas(cv);
  ctx.clearRect(0, 0, w, h);
  const pad = { l: 48, r: 16, t: 16, b: 34 };
  const pts = PARETO.pts; if (!pts.length) { ctx.fillStyle = '#64748b'; ctx.font = '12px system-ui'; ctx.fillText('Press "Run sweep" to train 8 models and plot the compute–quality frontier.', 16, h / 2); return; }
  const xs = pts.map(p => p.flops), ys = pts.map(p => p.loss);
  const xmin = Math.min(...xs) * 0.9, xmax = Math.max(...xs) * 1.05;
  const ymin = Math.min(...ys) * 0.95, ymax = Math.max(...ys) * 1.05;
  const X = v => pad.l + (w - pad.l - pad.r) * (v - xmin) / (xmax - xmin);
  const Y = v => pad.t + (h - pad.t - pad.b) * (1 - (v - ymin) / (ymax - ymin));
  ctx.strokeStyle = 'rgba(148,163,184,0.12)';
  for (let g = 0; g <= 4; g++) { const y = pad.t + (h - pad.t - pad.b) * g / 4; ctx.beginPath(); ctx.moveTo(pad.l, y); ctx.lineTo(w - pad.r, y); ctx.stroke(); ctx.fillStyle = '#64748b'; ctx.font = '10px ui-monospace,monospace'; ctx.fillText((ymax - (ymax - ymin) * g / 4).toFixed(2), 6, y + 3); }
  for (const p of pts) {
    ctx.fillStyle = ARCH_COLORS[p.mode];
    const x = X(p.flops), y = Y(p.loss);
    ctx.beginPath(); ctx.arc(x, y, 6, 0, 7); ctx.fill();
    ctx.fillStyle = '#cbd5e1'; ctx.font = '9px ui-monospace,monospace';
    const tag = p.mode === 'mor' ? `MoR λ${p.lambda}` : p.mode + 'R' + p.R;
    ctx.fillText(tag, x + 8, y + 3);
  }
  ctx.fillStyle = '#94a3b8'; ctx.font = '10px ui-monospace,monospace';
  ctx.fillText('FLOPs / token  →', w - 130, h - 10);
  ctx.save(); ctx.translate(12, pad.t + 40); ctx.rotate(-Math.PI / 2); ctx.fillText('final loss →', 0, 0); ctx.restore();
}

/* ================= Nav & init ================= */
function showTab(name) {
  document.querySelectorAll('.tabpane').forEach(p => p.classList.toggle('active', p.id === 'tab-' + name));
  document.querySelectorAll('.tabbtn').forEach(b => b.classList.toggle('active', b.dataset.tab === name));
  if (name === 'trainer') { drawLossCurve(); drawDepthHeatmap(); drawRouterBars(); }
  if (name === 'routing') rpDraw();
  if (name === 'kv') kvDraw();
  if (name === 'pareto') drawPareto();
  if (name === 'dynamics') drawRouterBars();
}

window.addEventListener('resize', () => {
  drawLossCurve(); drawDepthHeatmap(); drawRouterBars(); if (PARETO.pts.length) drawPareto();
  const act = document.querySelector('.tabbtn.active'); if (act && act.dataset.tab === 'kv') kvDraw();
});

function boot() {
  document.querySelectorAll('.tabbtn').forEach(b => b.addEventListener('click', () => showTab(b.dataset.tab)));
  $('trainBtn').addEventListener('click', toggleTrain);
  $('resetBtn').addEventListener('click', () => { stopTrain(); startTrain(); });
  $('rSlider').addEventListener('input', () => $('rVal').textContent = $('rSlider').value);
  $('lamSlider').addEventListener('input', () => { $('lamVal').textContent = parseFloat($('lamSlider').value).toFixed(2); Trainer.cfg.lambda = parseFloat($('lamSlider').value); });
  $('lrSlider').addEventListener('input', () => $('lrVal').textContent = parseFloat($('lrSlider').value).toFixed(3));
  $('exploreBtn').addEventListener('click', explore);
  $('rpR').addEventListener('input', rpDraw); $('rpCap').addEventListener('input', rpDraw);
  $('rpReseed').addEventListener('click', () => { RP.seed = Math.floor(Math.random() * 1e4); rpInit(); });
  ['kvSeq', 'kvR', 'kvCap'].forEach(id => $(id).addEventListener('input', kvDraw));
  $('sweepBtn').addEventListener('click', runSweep);
  rpInit(); kvDraw(); updateStats();
  // auto-start a MoR training so other tabs have a live model
  setTimeout(startTrain, 300);
}
document.addEventListener('DOMContentLoaded', boot);
