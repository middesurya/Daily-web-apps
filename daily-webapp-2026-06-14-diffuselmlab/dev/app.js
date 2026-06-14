/* DiffuseLM Lab — application logic. Uses globals DLM (engine) and LANG (toy language). */
(function () {
  'use strict';
  const $ = (id) => document.getElementById(id);
  const W = LANG.WORDS, SEQ = LANG.SEQ, V = LANG.V, MASK = LANG.MASK;
  const rng = DLM.RNG((Math.random() * 1e9) | 0);

  // ---- word classes for coloring ----
  const CLASS_OF = {};
  ['the'].forEach(() => {}); // placeholder
  W.forEach((w, i) => {
    if (i === 0 || i === 4) {} // handled by index
  });
  function classOf(tok) {
    if (tok === MASK) return 'mask';
    if (tok === 0) return 'det';
    if (LANG.ADJ.includes(tok)) return 'adj';
    if (LANG.NOUN.includes(tok)) return 'noun';
    if (LANG.VERB.includes(tok)) return 'verb';
    return 'det';
  }
  const CLASS_COLOR = { det: '#5b6577', adj: '#7c5cff', noun: '#2dd4bf', verb: '#f472b6', mask: '#f59e0b' };

  // ---------- shared model state ----------
  const cfg = { V: V, D: 48, H: 3, layers: 2, seq: SEQ, causal: false };
  const state = {
    model: null, opt: null, step: 0, lossHist: [], training: false, raf: 0,
    ar: null, arOpt: null, arStep: 0, arLossHist: [], arTraining: false, arRaf: 0
  };

  function newModel() {
    state.model = DLM.Transformer(cfg, DLM.RNG(42));
    state.opt = DLM.makeAdam(state.model.params, 3e-3);
    state.step = 0; state.lossHist = [];
  }
  function newAR() {
    state.ar = DLM.Transformer({ V: V, D: 48, H: 3, layers: 2, seq: SEQ, causal: true }, DLM.RNG(7));
    state.arOpt = DLM.makeAdam(state.ar.params, 3e-3);
    state.arStep = 0; state.arLossHist = [];
  }

  // ---------- inference helpers ----------
  function forward(model, ids) { return model.forward(ids); } // TAPE null -> no recording
  function softmaxRow(logits, row) {
    let mx = -Infinity; for (let j = 0; j < V; j++) mx = Math.max(mx, logits.data[row * V + j]);
    let s = 0; const p = new Float64Array(V);
    for (let j = 0; j < V; j++) { p[j] = Math.exp(logits.data[row * V + j] - mx); s += p[j]; }
    for (let j = 0; j < V; j++) p[j] /= s;
    return p;
  }
  function sampleCat(p, temp) {
    const n = V - 1; const q = new Float64Array(n); let s = 0;
    for (let j = 0; j < n; j++) { q[j] = Math.pow(Math.max(p[j], 1e-12), 1 / temp); s += q[j]; }
    let r = rng() * s, c = 0; for (let j = 0; j < n; j++) { c += q[j]; if (r <= c) return j; } return n - 1;
  }
  function entropy(p) { let h = 0; for (let j = 0; j < V - 1; j++) if (p[j] > 1e-12) h -= p[j] * Math.log(p[j]); return h; }

  // produce a full denoising trajectory; order = 'confidence' | 'random'
  function denoise(model, steps, temp, order, clamp) {
    const ids = new Array(SEQ).fill(MASK);
    if (clamp) for (const k in clamp) ids[k] = clamp[k];
    const clampSet = new Set(clamp ? Object.keys(clamp).map(Number) : []);
    const traj = [{ ids: ids.slice(), revealed: [], confs: null }];
    let nfe = 0;
    for (let step = 0; step < steps; step++) {
      const logits = forward(model, ids); nfe++;
      const masked = [];
      for (let i = 0; i < SEQ; i++) if (ids[i] === MASK) masked.push(i);
      if (!masked.length) break;
      const frac = (step + 1) / steps;
      const target = Math.round(SEQ * (1 - Math.cos(frac * Math.PI / 2)));
      const reveal = Math.max(1, Math.min(masked.length, target - (SEQ - masked.length)));
      const confs = {};
      const scored = masked.map(i => {
        const p = softmaxRow(logits, i);
        let mx = -1; for (let j = 0; j < V - 1; j++) if (p[j] > mx) mx = p[j];
        confs[i] = { conf: mx, ent: entropy(p), p: p };
        return { i, tok: sampleCat(p, temp), conf: mx };
      });
      if (order === 'random') for (let i = scored.length - 1; i > 0; i--) { const j = rng.int(i + 1); const t = scored[i]; scored[i] = scored[j]; scored[j] = t; }
      else scored.sort((a, b) => b.conf - a.conf);
      const rev = [];
      for (let k = 0; k < reveal; k++) { ids[scored[k].i] = scored[k].tok; rev.push(scored[k].i); }
      traj.push({ ids: ids.slice(), revealed: rev, confs: confs });
    }
    // greedy fill leftovers
    const logits = forward(model, ids);
    let filled = false;
    for (let i = 0; i < SEQ; i++) if (ids[i] === MASK) { ids[i] = sampleCat(softmaxRow(logits, i), temp); filled = true; }
    if (filled) traj.push({ ids: ids.slice(), revealed: [], confs: null });
    return { ids, traj, nfe };
  }

  // autoregressive left-to-right generation
  function arGenerate(model, temp) {
    const ids = new Array(SEQ).fill(MASK);
    const traj = [{ ids: ids.slice(), revealed: [] }];
    for (let i = 0; i < SEQ; i++) {
      // feed prefix with MASKs after; model is causal so position i attends to <= i
      const inp = ids.slice();
      const logits = forward(model, inp);
      ids[i] = sampleCat(softmaxRow(logits, i), temp);
      traj.push({ ids: ids.slice(), revealed: [i] });
    }
    return { ids, traj, nfe: SEQ };
  }

  // ---------- token chip rendering ----------
  function chip(tok, opts) {
    opts = opts || {};
    const d = document.createElement('span');
    const cl = classOf(tok);
    d.className = 'chip chip-' + cl + (tok === MASK ? ' chip-mask' : '') + (opts.flash ? ' flash' : '') + (opts.clamp ? ' clamp' : '');
    d.textContent = tok === MASK ? '▒' : W[tok];
    d.style.setProperty('--cc', CLASS_COLOR[cl]);
    if (opts.title) d.title = opts.title;
    return d;
  }
  function renderSeq(container, ids, opts) {
    opts = opts || {};
    container.innerHTML = '';
    for (let i = 0; i < ids.length; i++) {
      const o = { flash: opts.flash && opts.flash.includes(i), clamp: opts.clamp && opts.clamp.has(i) };
      container.appendChild(chip(ids[i], o));
    }
  }

  // =======================================================================
  // MODULE 1 — The Corruption Process
  // =======================================================================
  const m1 = { sent: null, schedule: 'linear', noise: 'absorbing' };
  function m1New() { m1.sent = LANG.sample(rng); m1Render(); }
  function alpha(t, sched) { return sched === 'cosine' ? Math.cos(t * Math.PI / 2) : (1 - t); }
  function m1Render() {
    const t = +$('m1-t').value;
    $('m1-tval').textContent = t.toFixed(2);
    const a = alpha(t, m1.schedule);
    $('m1-alpha').textContent = a.toFixed(2);
    // deterministic per-position corruption using a fixed hash so dragging is smooth
    const ids = m1.sent.slice();
    const seedvals = m1.sent.map((_, i) => fract(Math.sin((i + 1) * 12.9898 + 7.0) * 43758.5453));
    let nm = 0;
    for (let i = 0; i < SEQ; i++) {
      if (seedvals[i] > a) {
        nm++;
        ids[i] = m1.noise === 'absorbing' ? MASK : (1 + rng2(i, t));
      }
    }
    renderSeq($('m1-seq'), ids);
    $('m1-nmask').textContent = nm;
    $('m1-keep').textContent = SEQ - nm;
    drawSchedule();
  }
  function fract(x) { return x - Math.floor(x); }
  function rng2(i, t) { return Math.floor(fract(Math.sin((i + 1) * 3.17 + Math.floor(t * 7) * 1.7) * 1000) * (V - 2)); }
  function drawSchedule() {
    const cv = $('m1-canvas'), ctx = cv.getContext('2d');
    const w = cv.width, h = cv.height;
    ctx.clearRect(0, 0, w, h);
    const pad = 28;
    // axes
    ctx.strokeStyle = '#2a3145'; ctx.lineWidth = 1;
    ctx.beginPath(); ctx.moveTo(pad, 8); ctx.lineTo(pad, h - pad); ctx.lineTo(w - 8, h - pad); ctx.stroke();
    ctx.fillStyle = '#6b7689'; ctx.font = '11px ui-monospace,monospace';
    ctx.fillText('α(t) = P(keep)', pad + 6, 18);
    ctx.fillText('t', w - 14, h - pad + 16);
    for (const sched of ['linear', 'cosine']) {
      ctx.beginPath();
      for (let k = 0; k <= 100; k++) {
        const tt = k / 100, av = alpha(tt, sched);
        const x = pad + tt * (w - pad - 12), y = (h - pad) - av * (h - pad - 12);
        if (k === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
      }
      ctx.strokeStyle = sched === m1.schedule ? '#7c5cff' : '#39405a';
      ctx.lineWidth = sched === m1.schedule ? 2.4 : 1.2;
      ctx.stroke();
    }
    // current t marker
    const t = +$('m1-t').value;
    const x = pad + t * (w - pad - 12);
    ctx.strokeStyle = '#f59e0b'; ctx.lineWidth = 1; ctx.setLineDash([3, 3]);
    ctx.beginPath(); ctx.moveTo(x, 8); ctx.lineTo(x, h - pad); ctx.stroke(); ctx.setLineDash([]);
  }

  // =======================================================================
  // MODULE 2 — Train the Denoiser
  // =======================================================================
  const BATCH = 16;
  function trainStepDiff() {
    state.opt.zero();
    let lossSum = 0;
    for (let b = 0; b < BATCH; b++) {
      const s = LANG.sample(rng);
      const t = 0.15 + 0.8 * rng();
      const ids = s.slice(); const w = new Float64Array(SEQ); let nm = 0;
      for (let i = 0; i < SEQ; i++) if (rng() < t) { ids[i] = MASK; w[i] = 1; nm++; }
      if (!nm) { const j = rng.int(SEQ); ids[j] = MASK; w[j] = 1; }
      DLM.startTape();
      const logits = state.model.forward(ids);
      const loss = DLM.maskedCE(logits, s, w);
      DLM.endTape();
      DLM.backward(loss);
      lossSum += loss.data[0];
    }
    for (const p of state.model.params) for (let i = 0; i < p.grad.length; i++) p.grad[i] /= BATCH;
    state.opt.step(1e-4);
    state.step++;
    state.lossHist.push(lossSum / BATCH);
  }
  function m2Loop() {
    if (!state.training) return;
    for (let k = 0; k < 6; k++) trainStepDiff();
    m2Render();
    state.raf = requestAnimationFrame(m2Loop);
  }
  function m2Render() {
    $('m2-step').textContent = state.step;
    $('m2-loss').textContent = state.lossHist.length ? state.lossHist[state.lossHist.length - 1].toFixed(3) : '—';
    drawLoss($('m2-canvas'), state.lossHist, '#7c5cff');
    m2Probe();
    updateModelBadges();
  }
  function m2Probe() {
    // fixed probe sentence with a couple masked slots -> show predicted distributions
    if (!state.model) return;
    const probe = m2.probe;
    const logits = forward(state.model, probe.ids);
    const host = $('m2-probe'); host.innerHTML = '';
    const seqDiv = document.createElement('div'); seqDiv.className = 'seqline';
    for (let i = 0; i < SEQ; i++) seqDiv.appendChild(chip(probe.ids[i], { flash: probe.masked.has(i) }));
    host.appendChild(seqDiv);
    for (const i of probe.masked) {
      const p = softmaxRow(logits, i);
      const row = document.createElement('div'); row.className = 'distrow';
      const lab = document.createElement('div'); lab.className = 'distlab'; lab.textContent = 'pos ' + i;
      row.appendChild(lab);
      const bars = document.createElement('div'); bars.className = 'bars';
      // show top words by prob (exclude mask)
      const order = [];
      for (let j = 0; j < V - 1; j++) order.push(j);
      order.sort((a, b) => p[b] - p[a]);
      for (let r = 0; r < 5; r++) {
        const j = order[r];
        const b = document.createElement('div'); b.className = 'bar';
        const fill = document.createElement('div'); fill.className = 'barfill';
        fill.style.height = Math.max(2, p[j] * 60) + 'px';
        fill.style.background = CLASS_COLOR[classOf(j)];
        const t = document.createElement('div'); t.className = 'barlab'; t.textContent = W[j];
        b.appendChild(fill); b.appendChild(t); bars.appendChild(b);
      }
      row.appendChild(bars);
      host.appendChild(row);
    }
  }
  const m2 = { probe: null };
  function m2NewProbe() {
    const s = LANG.sample(rng);
    const ids = s.slice(); const masked = new Set();
    // mask the subject and verb to show the learned correlation
    ids[2] = MASK; masked.add(2); ids[3] = MASK; masked.add(3); ids[5] = MASK; masked.add(5);
    m2.probe = { ids, masked, gold: s };
    m2Probe();
  }

  // =======================================================================
  // MODULE 3 — Parallel Sampling
  // =======================================================================
  const m3 = { traj: null, frame: 0, timer: 0 };
  function m3Generate() {
    if (!requireModel()) return;
    const steps = +$('m3-steps').value, temp = +$('m3-temp').value;
    const r = denoise(state.model, steps, temp, 'confidence', null);
    m3.traj = r.traj; m3.frame = 0;
    clearInterval(m3.timer);
    m3.timer = setInterval(() => {
      m3DrawFrame(m3.frame);
      if (m3.frame >= m3.traj.length - 1) { clearInterval(m3.timer); m3Final(r); }
      else m3.frame++;
    }, 420);
  }
  function m3DrawFrame(f) {
    const t = m3.traj[f];
    const host = $('m3-grid'); host.innerHTML = '';
    const line = document.createElement('div'); line.className = 'seqline big';
    for (let i = 0; i < SEQ; i++) {
      const c = chip(t.ids[i], { flash: t.revealed.includes(i) });
      if (t.confs && t.confs[i]) c.title = 'confidence ' + t.confs[i].conf.toFixed(2);
      line.appendChild(c);
    }
    host.appendChild(line);
    $('m3-stepn').textContent = f + ' / ' + (m3.traj.length - 1);
    const nm = t.ids.filter(x => x === MASK).length;
    $('m3-remaining').textContent = nm;
  }
  function m3Final(r) {
    const ok = LANG.valid(r.ids);
    const el = $('m3-verdict');
    el.textContent = ok ? '✓ grammatical & rule-consistent' : '✗ violates the subject→verb rule';
    el.className = 'verdict ' + (ok ? 'good' : 'bad');
    $('m3-nfe').textContent = r.nfe;
  }

  // =======================================================================
  // MODULE 4 — Confidence vs Random remasking
  // =======================================================================
  function m4Run() {
    if (!requireModel()) return;
    const steps = +$('m4-steps').value, temp = 0.8, N = 400;
    const res = {};
    for (const order of ['confidence', 'random']) {
      let ok = 0; const seen = new Set();
      let example = null;
      for (let n = 0; n < N; n++) { const r = denoise(state.model, steps, temp, order, null); if (LANG.valid(r.ids)) ok++; seen.add(LANG.text(r.ids)); if (n === 0) example = r; }
      res[order] = { valid: 100 * ok / N, unique: seen.size, example };
    }
    $('m4-conf').textContent = res.confidence.valid.toFixed(1) + '%';
    $('m4-rand').textContent = res.random.valid.toFixed(1) + '%';
    drawCompareBars($('m4-canvas'), [
      { label: 'confidence', val: res.confidence.valid, color: '#2dd4bf' },
      { label: 'random', val: res.random.valid, color: '#f472b6' }
    ]);
    // show one confidence example trajectory with reveal-order badges
    m4ShowOrder(res.confidence.example);
  }
  function m4ShowOrder(r) {
    const host = $('m4-order'); host.innerHTML = '';
    const orderAt = new Array(SEQ).fill('');
    let n = 1;
    for (let f = 1; f < r.traj.length; f++) for (const i of r.traj[f].revealed) if (orderAt[i] === '') orderAt[i] = n++;
    const line = document.createElement('div'); line.className = 'seqline big';
    for (let i = 0; i < SEQ; i++) {
      const wrap = document.createElement('div'); wrap.className = 'ordwrap';
      const badge = document.createElement('div'); badge.className = 'ordbadge'; badge.textContent = orderAt[i] || '–';
      wrap.appendChild(badge); wrap.appendChild(chip(r.ids[i]));
      line.appendChild(wrap);
    }
    host.appendChild(line);
  }

  // =======================================================================
  // MODULE 5 — AR vs Diffusion Arena
  // =======================================================================
  function trainStepAR() {
    state.arOpt.zero();
    let lossSum = 0;
    for (let b = 0; b < BATCH; b++) {
      const s = LANG.sample(rng);
      // next-token: input s[0..L-2] predict s[1..L-1]; we train all positions, target = shifted
      const ids = s.slice();
      const w = new Float64Array(SEQ); for (let i = 0; i < SEQ - 1; i++) w[i] = 1;
      const targets = new Array(SEQ); for (let i = 0; i < SEQ - 1; i++) targets[i] = s[i + 1]; targets[SEQ - 1] = 0;
      DLM.startTape();
      const logits = state.ar.forward(ids);
      const loss = DLM.maskedCE(logits, targets, w);
      DLM.endTape();
      DLM.backward(loss);
      lossSum += loss.data[0];
    }
    for (const p of state.ar.params) for (let i = 0; i < p.grad.length; i++) p.grad[i] /= BATCH;
    state.arOpt.step(1e-4);
    state.arStep++; state.arLossHist.push(lossSum / BATCH);
  }
  function m5Loop() {
    if (!state.arTraining) return;
    for (let k = 0; k < 6; k++) trainStepAR();
    $('m5-arstep').textContent = state.arStep;
    $('m5-arloss').textContent = state.arLossHist[state.arLossHist.length - 1].toFixed(3);
    drawLoss($('m5-canvas'), state.arLossHist, '#f472b6');
    state.arRaf = requestAnimationFrame(m5Loop);
  }
  function m5Arena() {
    if (!requireModel()) return;
    if (!state.ar || state.arStep < 100) { toast('Train the autoregressive baseline first (button above).'); return; }
    const temp = 0.8, N = 400;
    const rows = [];
    // diffusion at several step counts
    for (const steps of [1, 2, 4, 7]) {
      let ok = 0; const seen = new Set();
      for (let n = 0; n < N; n++) { const r = denoise(state.model, steps, temp, 'confidence', null); if (LANG.valid(r.ids)) ok++; seen.add(LANG.text(r.ids)); }
      rows.push({ name: 'Diffusion T=' + steps, nfe: steps, valid: 100 * ok / N, unique: seen.size, kind: 'diff' });
    }
    // AR
    let ok = 0; const seen = new Set();
    for (let n = 0; n < N; n++) { const r = arGenerate(state.ar, temp); if (LANG.valid(r.ids)) ok++; seen.add(LANG.text(r.ids)); }
    rows.push({ name: 'Autoregressive', nfe: SEQ, valid: 100 * ok / N, unique: seen.size, kind: 'ar' });
    m5Table(rows);
    drawArena($('m5-arena-cv'), rows);
  }
  function m5Table(rows) {
    const host = $('m5-table'); host.innerHTML = '';
    const head = ['method', 'fwd passes', 'valid %', 'unique/400'];
    const tbl = document.createElement('table'); tbl.className = 'tbl';
    const tr = document.createElement('tr'); head.forEach(h => { const th = document.createElement('th'); th.textContent = h; tr.appendChild(th); }); tbl.appendChild(tr);
    for (const r of rows) {
      const t = document.createElement('tr'); t.className = r.kind;
      [r.name, r.nfe, r.valid.toFixed(1), r.unique].forEach((c, k) => { const td = document.createElement('td'); td.textContent = c; if (k === 0) td.style.color = r.kind === 'ar' ? '#f472b6' : '#2dd4bf'; t.appendChild(td); });
      tbl.appendChild(t);
    }
    host.appendChild(tbl);
  }
  // animated race: AR left-to-right vs diffusion parallel
  function m5Race() {
    if (!requireModel() || !state.ar || state.arStep < 100) { toast('Train the AR baseline first.'); return; }
    const temp = 0.8;
    const dr = denoise(state.model, 4, temp, 'confidence', null);
    const ar = arGenerate(state.ar, temp);
    animateRace($('m5-race-diff'), dr.traj, 'diffusion (T=4)');
    animateRace($('m5-race-ar'), ar.traj, 'autoregressive (7 steps)');
  }
  function animateRace(host, traj, label) {
    let f = 0; clearInterval(host._timer);
    host._timer = setInterval(() => {
      const t = traj[Math.min(f, traj.length - 1)];
      host.innerHTML = '<div class="racelabel">' + label + ' — step ' + Math.min(f, traj.length - 1) + '</div>';
      const line = document.createElement('div'); line.className = 'seqline';
      for (let i = 0; i < SEQ; i++) line.appendChild(chip(t.ids[i], { flash: t.revealed.includes(i) }));
      host.appendChild(line);
      if (f >= traj.length - 1) clearInterval(host._timer); else f++;
    }, 450);
  }

  // =======================================================================
  // MODULE 6 — Infilling & Editing
  // =======================================================================
  const m6 = { ids: null, clamp: {} };
  function m6Init() { m6.ids = LANG.sample(rng); m6.clamp = {}; for (let i = 0; i < SEQ; i++) m6.clamp[i] = m6.ids[i]; m6Render(); }
  function m6Render() {
    const host = $('m6-seq'); host.innerHTML = '';
    for (let i = 0; i < SEQ; i++) {
      const wrap = document.createElement('div'); wrap.className = 'slot';
      const isClamp = m6.clamp.hasOwnProperty(i);
      const c = chip(isClamp ? m6.clamp[i] : MASK, { clamp: isClamp });
      c.onclick = () => toggleSlot(i);
      wrap.appendChild(c);
      const tag = document.createElement('div'); tag.className = 'slottag'; tag.textContent = isClamp ? 'fixed' : 'fill';
      wrap.appendChild(tag);
      // word picker
      const sel = document.createElement('select'); sel.className = 'wsel';
      const optMask = document.createElement('option'); optMask.value = -1; optMask.textContent = '▒ fill';
      sel.appendChild(optMask);
      const allowed = LANG.CLASS[i] === 'the' ? [0] : (LANG.CLASS[i] === 'ADJ' ? LANG.ADJ : LANG.CLASS[i] === 'NOUN' ? LANG.NOUN : LANG.VERB);
      for (const tk of allowed) { const o = document.createElement('option'); o.value = tk; o.textContent = W[tk]; sel.appendChild(o); }
      sel.value = isClamp ? m6.clamp[i] : -1;
      sel.onchange = () => { if (+sel.value < 0) delete m6.clamp[i]; else m6.clamp[i] = +sel.value; m6Render(); };
      wrap.appendChild(sel);
      host.appendChild(wrap);
    }
  }
  function toggleSlot(i) { if (m6.clamp.hasOwnProperty(i)) delete m6.clamp[i]; else m6.clamp[i] = m6.ids[i]; m6Render(); }
  function m6Infill() {
    if (!requireModel()) return;
    const temp = +$('m6-temp').value;
    const r = denoise(state.model, 6, temp, 'confidence', m6.clamp);
    m6.ids = r.ids;
    const host = $('m6-out'); host.innerHTML = '';
    const clampSet = new Set(Object.keys(m6.clamp).map(Number));
    const line = document.createElement('div'); line.className = 'seqline big';
    for (let i = 0; i < SEQ; i++) line.appendChild(chip(r.ids[i], { clamp: clampSet.has(i), flash: !clampSet.has(i) }));
    host.appendChild(line);
    const ok = LANG.valid(r.ids);
    const v = $('m6-verdict'); v.textContent = ok ? '✓ the filled tokens respect every fixed constraint' : '✗ inconsistent'; v.className = 'verdict ' + (ok ? 'good' : 'bad');
  }

  // =======================================================================
  // shared drawing
  // =======================================================================
  function drawLoss(cv, hist, color) {
    const ctx = cv.getContext('2d'), w = cv.width, h = cv.height;
    ctx.clearRect(0, 0, w, h);
    const pad = 30;
    ctx.strokeStyle = '#2a3145'; ctx.lineWidth = 1;
    ctx.beginPath(); ctx.moveTo(pad, 8); ctx.lineTo(pad, h - 22); ctx.lineTo(w - 6, h - 22); ctx.stroke();
    ctx.fillStyle = '#6b7689'; ctx.font = '10px ui-monospace,monospace';
    if (!hist.length) { ctx.fillText('loss — press Train', pad + 8, h / 2); return; }
    const max = Math.max(...hist.slice(0, 50), 1.2), min = 0;
    // smooth
    ctx.beginPath();
    for (let i = 0; i < hist.length; i++) {
      const x = pad + (i / Math.max(hist.length - 1, 1)) * (w - pad - 6);
      const y = (h - 22) - ((hist[i] - min) / (max - min)) * (h - 30);
      if (i === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
    }
    ctx.strokeStyle = color; ctx.lineWidth = 1.6; ctx.stroke();
    ctx.fillStyle = '#6b7689';
    ctx.fillText('CE loss', pad + 6, 16);
    ctx.fillText(max.toFixed(1), 4, 14); ctx.fillText('0', 16, h - 24);
    ctx.fillText('steps →', w - 50, h - 8);
  }
  function drawCompareBars(cv, items) {
    const ctx = cv.getContext('2d'), w = cv.width, h = cv.height;
    ctx.clearRect(0, 0, w, h);
    const pad = 30, bw = 70, gap = 60;
    ctx.strokeStyle = '#2a3145'; ctx.beginPath(); ctx.moveTo(pad, 8); ctx.lineTo(pad, h - 24); ctx.lineTo(w - 6, h - 24); ctx.stroke();
    ctx.fillStyle = '#6b7689'; ctx.font = '10px ui-monospace'; ctx.fillText('100', 6, 14); ctx.fillText('valid %', pad + 4, 14);
    items.forEach((it, k) => {
      const x = pad + 40 + k * (bw + gap);
      const bh = (it.val / 100) * (h - 40);
      ctx.fillStyle = it.color; ctx.fillRect(x, (h - 24) - bh, bw, bh);
      ctx.fillStyle = '#c9d2e3'; ctx.font = '12px ui-monospace'; ctx.fillText(it.val.toFixed(0) + '%', x + 14, (h - 24) - bh - 6);
      ctx.fillStyle = '#9aa5bb'; ctx.font = '11px ui-monospace'; ctx.fillText(it.label, x + 2, h - 8);
    });
  }
  function drawArena(cv, rows) {
    const ctx = cv.getContext('2d'), w = cv.width, h = cv.height;
    ctx.clearRect(0, 0, w, h);
    const pad = 36;
    ctx.strokeStyle = '#2a3145'; ctx.beginPath(); ctx.moveTo(pad, 8); ctx.lineTo(pad, h - pad); ctx.lineTo(w - 8, h - pad); ctx.stroke();
    ctx.fillStyle = '#6b7689'; ctx.font = '10px ui-monospace';
    ctx.fillText('valid %', 4, 16); ctx.fillText('forward passes (compute) →', pad + 4, h - 8);
    const maxNfe = 7.5;
    for (const r of rows) {
      const x = pad + (r.nfe / maxNfe) * (w - pad - 16);
      const y = (h - pad) - (r.valid / 100) * (h - pad - 12);
      ctx.fillStyle = r.kind === 'ar' ? '#f472b6' : '#2dd4bf';
      ctx.beginPath(); ctx.arc(x, y, 6, 0, 7); ctx.fill();
      ctx.fillStyle = '#9aa5bb'; ctx.font = '10px ui-monospace';
      ctx.fillText(r.kind === 'ar' ? 'AR' : 'T' + r.nfe, x - 8, y - 10);
    }
    ctx.fillStyle = '#2dd4bf'; ctx.fillText('● diffusion', w - 90, 16);
    ctx.fillStyle = '#f472b6'; ctx.fillText('● autoregressive', w - 110, 30);
  }

  // =======================================================================
  // plumbing
  // =======================================================================
  function requireModel() {
    if (!state.model || state.step < 150) { toast('Train the denoiser first → Module 2 (a few seconds).'); switchTab('m2'); return false; }
    return true;
  }
  let toastT = 0;
  function toast(msg) { const el = $('toast'); el.textContent = msg; el.classList.add('show'); clearTimeout(toastT); toastT = setTimeout(() => el.classList.remove('show'), 3200); }
  function updateModelBadges() {
    const trained = state.model && state.step >= 150;
    document.querySelectorAll('.needs-model').forEach(e => e.classList.toggle('ready', !!trained));
    $('model-status').textContent = trained ? 'denoiser trained · ' + state.step + ' steps' : (state.model ? 'training… ' + state.step : 'not trained');
    $('model-status').className = 'mstat ' + (trained ? 'ok' : '');
  }

  function switchTab(id) {
    document.querySelectorAll('.tab').forEach(t => t.classList.toggle('active', t.dataset.tab === id));
    document.querySelectorAll('.module').forEach(m => m.classList.toggle('active', m.id === 'mod-' + id));
    if (id === 'm1') { if (!m1.sent) m1New(); else m1Render(); }
  }

  // wire up after DOM ready
  function init() {
    newModel(); updateModelBadges();
    // nav
    document.querySelectorAll('.tab').forEach(t => t.onclick = () => switchTab(t.dataset.tab));
    // M1
    $('m1-t').oninput = m1Render;
    $('m1-new').onclick = m1New;
    document.querySelectorAll('input[name=m1noise]').forEach(r => r.onchange = () => { m1.noise = r.value; m1Render(); });
    document.querySelectorAll('input[name=m1sched]').forEach(r => r.onchange = () => { m1.schedule = r.value; m1Render(); });
    m1New();
    // M2
    $('m2-train').onclick = () => { state.training = !state.training; $('m2-train').textContent = state.training ? '⏸ Pause' : '▶ Train'; if (state.training) m2Loop(); };
    $('m2-reset').onclick = () => { state.training = false; cancelAnimationFrame(state.raf); $('m2-train').textContent = '▶ Train'; newModel(); m2Render(); };
    $('m2-newprobe').onclick = m2NewProbe;
    m2NewProbe(); m2Render();
    // M3
    $('m3-steps').oninput = () => $('m3-stepsval').textContent = $('m3-steps').value;
    $('m3-temp').oninput = () => $('m3-tempval').textContent = (+$('m3-temp').value).toFixed(2);
    $('m3-gen').onclick = m3Generate;
    // M4
    $('m4-steps').oninput = () => $('m4-stepsval').textContent = $('m4-steps').value;
    $('m4-run').onclick = m4Run;
    // M5
    $('m5-traina').onclick = () => { if (!state.ar) newAR(); state.arTraining = !state.arTraining; $('m5-traina').textContent = state.arTraining ? '⏸ Pause AR' : '▶ Train AR baseline'; if (state.arTraining) m5Loop(); };
    $('m5-arena').onclick = m5Arena;
    $('m5-race').onclick = m5Race;
    // M6
    $('m6-temp').oninput = () => $('m6-tempval').textContent = (+$('m6-temp').value).toFixed(2);
    $('m6-infill').onclick = m6Infill;
    $('m6-reset').onclick = m6Init;
    $('m6-clear').onclick = () => { m6.clamp = {}; m6Render(); };
    $('m6-robot').onclick = () => { m6.clamp = { 2: 7 }; m6Render(); };
    m6Init();

    switchTab('intro');
  }
  if (document.readyState === 'loading') document.addEventListener('DOMContentLoaded', init); else init();
})();
