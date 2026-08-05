/* ============================================================================
   DiffuLangLab — application / UI layer.  Depends on window.DLL (engine.js).
   ========================================================================== */
(function () {
  'use strict';
  const DLL = window.DLL;
  const $ = (id) => document.getElementById(id);
  const T = DLL.SEQLEN;

  /* ---------- shared trained model ---------- */
  let model = null, trained = false, trainStepCount = 0;
  function id2w(i) { return model.vb.words[i] !== undefined ? model.vb.words[i] : '[MASK]'; }
  function isMask(x) { return x === model.vb.MASK; }

  function newModel(cfg) {
    model = DLL.Model(Object.assign({ d: 48, H: 3, L: 2, seed: 1234 }, cfg || {}));
    trained = false; trainStepCount = 0;
    return model;
  }
  newModel();

  /* ---------- generation utilities ---------- */
  function argmax(pr) { let b = 0, bv = -Infinity; for (let j = 0; j < pr.length; j++) if (pr[j] > bv) { bv = pr[j]; b = j; } return b; }
  function sampleFrom(pr, rng) { let r = rng(), c = 0; for (let j = 0; j < pr.length; j++) { c += pr[j]; if (r <= c) return j; } return pr.length - 1; }
  function commitCounts(n, steps) {
    const counts = []; let rem = n;
    for (let s = 0; s < steps; s++) { const c = Math.max(0, Math.ceil(rem / (steps - s))); counts.push(c); rem -= c; }
    return counts;
  }

  // full denoising run, returns final seq + per-step history for animation
  function denoise(opts) {
    const vb = model.vb;
    const rng = DLL.RNG((opts.seed >>> 0) || 1);
    let seq = opts.seq0 ? Int32Array.from(opts.seq0) : new Int32Array(T).fill(vb.MASK);
    const maskPos = () => { const a = []; for (let p = 0; p < T; p++) if (seq[p] === vb.MASK) a.push(p); return a; };
    let masked = maskPos();
    const counts = commitCounts(masked.length, opts.steps);
    const order = new Int32Array(T).fill(-1);
    const confAt = new Float64Array(T);
    const history = [{ seq: Int32Array.from(seq), committed: [], step: -1 }];
    let passes = 0;
    for (let s = 0; s < counts.length && masked.length > 0; s++) {
      const logits = model.logitsOf(seq); passes++;
      const cand = masked.map((p) => {
        const pr = model.probsAt(logits, p, opts.temp, true);
        let bv = -1; for (let j = 0; j < pr.length; j++) if (pr[j] > bv) bv = pr[j];
        const tok = opts.greedy ? argmax(pr) : sampleFrom(pr, rng);
        return { p, conf: bv, tok };
      });
      if (opts.strategy === 'random') { for (let i = cand.length - 1; i > 0; i--) { const j = (rng() * (i + 1)) | 0;[cand[i], cand[j]] = [cand[j], cand[i]]; } }
      else if (opts.strategy === 'left2right') cand.sort((a, b) => a.p - b.p);
      else cand.sort((a, b) => b.conf - a.conf);
      const k = Math.min(counts[s], cand.length);
      const committed = [];
      for (let i = 0; i < k; i++) { const c = cand[i]; seq[c.p] = c.tok; order[c.p] = s; confAt[c.p] = c.conf; committed.push({ p: c.p, conf: c.conf }); }
      history.push({ seq: Int32Array.from(seq), committed, step: s });
      masked = maskPos();
    }
    return { seq, order, confAt, history, passes };
  }

  // color for a commit step (cyan -> violet -> magenta)
  function stepColor(step, total) {
    if (step < 0) return null;
    const f = total <= 1 ? 0 : step / (total - 1);
    // interpolate cyan(77,227,255) -> violet(155,140,255) -> magenta(255,94,196)
    let r, g, b;
    if (f < 0.5) { const u = f / 0.5; r = 77 + (155 - 77) * u; g = 227 + (140 - 227) * u; b = 255 + (255 - 255) * u; }
    else { const u = (f - 0.5) / 0.5; r = 155 + (255 - 155) * u; g = 140 + (94 - 140) * u; b = 255 + (196 - 255) * u; }
    return `rgb(${r | 0},${g | 0},${b | 0})`;
  }

  function renderSeq(container, seq, opts) {
    opts = opts || {};
    container.innerHTML = '';
    for (let p = 0; p < seq.length; p++) {
      const d = document.createElement('div');
      d.className = 'tok';
      const masked = seq[p] === model.vb.MASK;
      if (masked) { d.classList.add('mask'); d.textContent = '[MASK]'; }
      else d.textContent = id2w(seq[p]);
      if (opts.showPos) { const pi = document.createElement('span'); pi.className = 'pi'; pi.textContent = p; d.appendChild(pi); }
      if (opts.order && opts.order[p] >= 0 && !masked) {
        const col = stepColor(opts.order[p], opts.totalSteps || 1);
        d.style.borderColor = col; d.style.boxShadow = `inset 0 -3px 0 ${col}`;
        const st = document.createElement('span'); st.className = 'st'; st.textContent = opts.order[p]; d.appendChild(st);
      }
      if (opts.fixedMask && opts.fixedMask[p] && !masked) { d.style.background = 'var(--panel2)'; d.style.borderColor = 'var(--line)'; }
      if (opts.just && opts.just.indexOf(p) >= 0) d.classList.add('just');
      if (opts.onClick) { d.style.cursor = 'pointer'; d.onclick = () => opts.onClick(p); }
      container.appendChild(d);
    }
  }

  /* =====================================================================
     tab switching
     ===================================================================== */
  const tabs = $('tabs');
  tabs.addEventListener('click', (e) => {
    const b = e.target.closest('button'); if (!b) return;
    [...tabs.children].forEach((x) => x.classList.remove('active'));
    b.classList.add('active');
    document.querySelectorAll('.panel').forEach((p) => p.classList.remove('active'));
    $('p-' + b.dataset.tab).classList.add('active');
    if (b.dataset.tab === 'forward') Forward.sync();
    if (b.dataset.tab === 'denoise') Denoise.ensure();
    if (b.dataset.tab === 'vsar') VsAr.ensure();
    if (b.dataset.tab === 'infill') Infill.ensure();
    if (b.dataset.tab === 'decoding') Decoding.ensure();
  });

  /* =====================================================================
     00 Intro — schedule canvas
     ===================================================================== */
  (function drawSchedule() {
    const cv = $('cv-schedule'), x = cv.getContext('2d'), W = cv.width, H = cv.height, pad = 30;
    x.clearRect(0, 0, W, H);
    x.strokeStyle = '#26304c'; x.lineWidth = 1;
    x.beginPath(); x.moveTo(pad, H - pad); x.lineTo(W - 8, H - pad); x.moveTo(pad, H - pad); x.lineTo(pad, 8); x.stroke();
    x.fillStyle = '#57627f'; x.font = "10px monospace";
    x.fillText('t (masked fraction)', pad + 2, 16); x.fillText('step →', W - 52, H - pad + 16);
    function curve(fn, col) { x.strokeStyle = col; x.lineWidth = 2; x.beginPath(); for (let i = 0; i <= 100; i++) { const s = i / 100, t = fn(s); const px = pad + s * (W - pad - 8), py = (H - pad) - t * (H - pad - 8); i ? x.lineTo(px, py) : x.moveTo(px, py); } x.stroke(); }
    curve((s) => s, '#4de3ff');
    curve((s) => 1 - Math.cos(s * Math.PI / 2), '#ff5ec4');
  })();

  /* =====================================================================
     01 Forward corruption
     ===================================================================== */
  const Forward = (function () {
    let sentences = [], cur = null, noiseSeed = 7;
    function freshList() {
      const rng = DLL.RNG(101);
      sentences = []; for (let i = 0; i < 8; i++) sentences.push(model.sampleSentence(rng));
      const sel = $('f-sent'); sel.innerHTML = '';
      sentences.forEach((s, i) => { const o = document.createElement('option'); o.value = i; o.textContent = Array.from(s).map(id2w).join(' '); sel.appendChild(o); });
      cur = sentences[0];
    }
    function corrupt() {
      const t = +$('f-t').value;
      const rng = DLL.RNG(noiseSeed);
      const seq = Int32Array.from(cur); let mc = 0;
      for (let p = 0; p < T; p++) if (rng() < t) { seq[p] = model.vb.MASK; mc++; }
      renderSeq($('f-seq'), seq, { showPos: true });
      $('f-mc').textContent = mc + ' / ' + T;
      $('f-exp').textContent = Math.round(t * 100) + '%';
      $('f-tv').textContent = t.toFixed(2);
    }
    function trajectory() {
      const sched = $('f-sched').value, box = $('f-traj'); box.innerHTML = '';
      const rng = DLL.RNG(noiseSeed + 999);
      const per = new Float64Array(T); for (let p = 0; p < T; p++) per[p] = rng(); // fixed threshold per position
      const levels = [0, 0.25, 0.5, 0.75, 1.0];
      levels.forEach((s) => {
        const t = sched === 'cosine' ? 1 - Math.cos(s * Math.PI / 2) : s;
        const row = document.createElement('div'); row.style.display = 'flex'; row.style.alignItems = 'center'; row.style.gap = '8px'; row.style.margin = '5px 0';
        const lab = document.createElement('span'); lab.style.cssText = 'font-family:var(--mono);font-size:10px;color:var(--mut);width:60px'; lab.textContent = 't=' + t.toFixed(2);
        row.appendChild(lab);
        const seq = Int32Array.from(cur); for (let p = 0; p < T; p++) if (per[p] < t) seq[p] = model.vb.MASK;
        const sr = document.createElement('div'); sr.className = 'seqrow'; sr.style.margin = '0';
        renderSeq(sr, seq, {});
        row.appendChild(sr); box.appendChild(row);
      });
    }
    function sync() { corrupt(); trajectory(); }
    function init() {
      freshList();
      $('f-sent').onchange = () => { cur = sentences[+$('f-sent').value]; sync(); };
      $('f-t').oninput = () => { $('f-tv').textContent = (+$('f-t').value).toFixed(2); corrupt(); };
      $('f-sched').onchange = trajectory;
      $('f-resample').onclick = () => { noiseSeed = (Math.random() * 1e9) | 0; sync(); };
      $('f-new').onclick = () => { const rng = DLL.RNG((Math.random() * 1e9) | 0); cur = model.sampleSentence(rng); const sel = $('f-sent'); const o = document.createElement('option'); o.value = sentences.length; o.textContent = Array.from(cur).map(id2w).join(' '); sentences.push(cur); sel.appendChild(o); sel.value = sentences.length - 1; sync(); };
      sync();
    }
    return { init, sync };
  })();

  /* =====================================================================
     02 Train
     ===================================================================== */
  const Train = (function () {
    let running = false, raf = null, hist = [], gramHist = [], lastT = 0, sinceGram = 0, lastGram = 0;
    const trng = DLL.RNG(2024);
    function lr() { return (+$('t-lr').value) * 1e-3; }
    function batch() { return +$('t-b').value; }
    function drawLoss() {
      const cv = $('cv-loss'), x = cv.getContext('2d'), W = cv.width, H = cv.height, pad = 34;
      x.clearRect(0, 0, W, H);
      x.strokeStyle = '#26304c'; x.lineWidth = 1;
      x.beginPath(); x.moveTo(pad, 8); x.lineTo(pad, H - pad); x.lineTo(W - 8, H - pad); x.stroke();
      x.fillStyle = '#57627f'; x.font = '10px monospace';
      const maxL = Math.max(0.5, ...hist.slice(-400)); const n = hist.length;
      x.fillText(maxL.toFixed(1), 4, 14); x.fillText('0', 16, H - pad + 2);
      x.fillText(String(n), W - 40, H - pad + 16);
      // loss
      x.strokeStyle = '#4de3ff'; x.lineWidth = 1.6; x.beginPath();
      const view = hist.slice(-400); const off = hist.length - view.length;
      view.forEach((l, i) => { const px = pad + (view.length <= 1 ? 0 : i / (view.length - 1)) * (W - pad - 8); const py = 8 + (1 - Math.min(1, l / maxL)) * (H - pad - 8); i ? x.lineTo(px, py) : x.moveTo(px, py); });
      x.stroke();
      // grammaticality (0..1 mapped to full height)
      if (gramHist.length > 1) {
        x.strokeStyle = '#46e6a0'; x.lineWidth = 1.4; x.beginPath();
        const gv = gramHist.slice(-400);
        gv.forEach((g, i) => { const px = pad + (gv.length <= 1 ? 0 : i / (gv.length - 1)) * (W - pad - 8); const py = 8 + (1 - g.v) * (H - pad - 8); i ? x.lineTo(px, py) : x.moveTo(px, py); });
        x.stroke();
      }
    }
    function evalGram() {
      const rng = DLL.RNG(555); let g = 0, N = 24, out = [];
      for (let s = 0; s < N; s++) {
        const r = denoise({ steps: 4, temp: 0.9, seed: 4000 + s + trainStepCount });
        g += model.grammaticality(r.seq);
        if (s < 5) out.push(Array.from(r.seq).map(id2w).join(' '));
      }
      lastGram = g / N;
      $('t-samples').innerHTML = out.map((s) => `<span class="s">${s}</span>`).join('');
      return lastGram;
    }
    function stats(res) {
      $('t-step-v').textContent = trainStepCount;
      $('t-loss-v').textContent = res.loss.toFixed(3);
      $('t-acc-v').textContent = (res.acc * 100).toFixed(0) + '%';
      $('t-gram-v').textContent = (lastGram * 100).toFixed(0) + '%';
      $('t-par-v').textContent = (model.numParams() / 1000).toFixed(1) + 'k';
    }
    function doSteps(k) {
      const t0 = performance.now(); let res;
      for (let i = 0; i < k; i++) { res = model.trainStep(batch(), lr(), trng, $('t-wt').checked); trainStepCount++; hist.push(res.loss); }
      const dt = (performance.now() - t0) / 1000;
      $('t-sps-v').textContent = (k / dt).toFixed(0);
      sinceGram += k;
      if (sinceGram >= 30) { sinceGram = 0; evalGram(); gramHist.push({ x: trainStepCount, v: lastGram }); trained = trainStepCount >= 120; }
      stats(res); drawLoss();
      return res;
    }
    function loop() { if (!running) return; doSteps(3); raf = requestAnimationFrame(loop); }
    function setRun(v) { running = v; $('t-run').textContent = v ? '⏸ Pause' : '▶ Train'; $('t-run').classList.toggle('primary', !v); if (v) loop(); else cancelAnimationFrame(raf); }
    function reset(rebuild) {
      setRun(false);
      if (rebuild) newModel({ L: +$('t-l').value, d: +$('t-d').value, H: +$('t-h').value });
      hist = []; gramHist = []; sinceGram = 0; lastGram = 0; trainStepCount = 0; trained = false;
      $('t-par-v').textContent = (model.numParams() / 1000).toFixed(1) + 'k';
      $('t-step-v').textContent = '0'; $('t-loss-v').textContent = '—'; $('t-acc-v').textContent = '—'; $('t-gram-v').textContent = '—'; $('t-sps-v').textContent = '—';
      $('t-samples').innerHTML = '<span class="s" style="color:var(--dim)">— train to generate —</span>';
      drawLoss();
      banner('Model rebuilt: L=' + model.cfg.L + ', d=' + model.cfg.d + ', H=' + model.cfg.H + ' — ' + (model.numParams() / 1000).toFixed(1) + 'k params. Press Train.');
    }
    function banner(msg) { const b = $('t-banner'); if (!msg) { b.classList.remove('show'); return; } b.textContent = msg; b.classList.add('show'); }
    function init() {
      $('t-par-v').textContent = (model.numParams() / 1000).toFixed(1) + 'k';
      ['l', 'd', 'h', 'b'].forEach((k) => { const el = $('t-' + k); el.oninput = () => { $('t-' + k + 'v').textContent = el.value; if (['l', 'd', 'h'].includes(k)) banner('Architecture changed — press Reset to rebuild with L=' + $('t-l').value + ', d=' + $('t-d').value + ', H=' + $('t-h').value + '.'); }; });
      $('t-lr').oninput = () => { $('t-lrv').textContent = (lr()).toExponential(1); };
      $('t-run').onclick = () => setRun(!running);
      $('t-step').onclick = () => { if (!running) doSteps(20); };
      $('t-reset').onclick = () => reset(true);
      drawLoss();
    }
    function ensureTrained(minSteps, cb) {
      // used by other tabs: quick-train synchronously in chunks if under-trained
      if (trainStepCount >= minSteps) { cb(); return; }
      const target = minSteps; const chunk = 8;
      function go() { if (trainStepCount >= target) { evalGram(); cb(); return; } for (let i = 0; i < chunk; i++) { model.trainStep(16, 3e-3, trng, false); trainStepCount++; hist.push(0); } setTimeout(go, 0); }
      go();
    }
    return { init, ensureTrained, reset };
  })();

  /* =====================================================================
     shared: ensure a usable model for generation tabs
     ===================================================================== */
  function needModel(bannerEl, cb) {
    if (trainStepCount >= 180) { cb(); return; }
    if (bannerEl) { bannerEl.textContent = 'No trained model yet — quick-training a small one (~2s)…'; bannerEl.classList.add('show'); }
    Train.ensureTrained(220, () => { if (bannerEl) bannerEl.classList.remove('show'); trained = true; cb(); });
  }

  /* =====================================================================
     03 Parallel denoising
     ===================================================================== */
  const Denoise = (function () {
    let seed = 42, anim = null, initialized = false;
    function drawConf(confAt, order, totalSteps) {
      const cv = $('cv-conf'), x = cv.getContext('2d'), W = cv.width, H = cv.height;
      x.clearRect(0, 0, W, H); const bw = W / T;
      for (let p = 0; p < T; p++) {
        const c = confAt[p] || 0, col = stepColor(order[p], totalSteps) || '#26304c';
        x.fillStyle = '#0d1120'; x.fillRect(p * bw + 4, 6, bw - 8, H - 30);
        x.fillStyle = col; const h = c * (H - 30); x.fillRect(p * bw + 4, 6 + (H - 30 - h), bw - 8, h);
        x.fillStyle = '#8b97b6'; x.font = '10px monospace'; x.textAlign = 'center';
        x.fillText(order[p] >= 0 ? (c * 100).toFixed(0) + '%' : '—', p * bw + bw / 2, H - 8);
      }
      x.textAlign = 'left';
    }
    function run(animate) {
      const steps = +$('d-k').value, temp = +$('d-t').value, strat = $('d-strat').value;
      const res = denoise({ steps, temp, strategy: strat, seed });
      const totalSteps = res.history.length - 1;
      $('d-fp').textContent = res.passes;
      $('d-gram').textContent = (model.grammaticality(res.seq) * 100).toFixed(0) + '%';
      const orderText = () => { const arr = []; for (let s = 0; s < totalSteps; s++) { const ps = []; for (let p = 0; p < T; p++) if (res.order[p] === s) ps.push(id2w(res.seq[p])); if (ps.length) arr.push('step ' + s + ': ' + ps.join(', ')); } return arr.join('  ·  '); };
      if (anim) { clearInterval(anim); anim = null; }
      if (animate) {
        let s = 0;
        const show = () => {
          const snap = res.history[s];
          const ord = new Int32Array(T).fill(-1); const conf = new Float64Array(T);
          for (let k = 1; k <= s; k++) for (const c of res.history[k].committed) { ord[c.p] = res.history[k].step; conf[c.p] = c.conf; }
          const just = s > 0 ? res.history[s].committed.map((c) => c.p) : [];
          renderSeq($('d-seq'), snap.seq, { showPos: true, order: ord, totalSteps, just });
          drawConf(conf, ord, totalSteps);
          $('d-step').textContent = Math.max(0, s) + ' / ' + totalSteps;
          if (s >= totalSteps) { $('d-order').textContent = orderText(); clearInterval(anim); anim = null; }
          s++;
        };
        show(); anim = setInterval(show, 620);
      } else {
        renderSeq($('d-seq'), res.seq, { showPos: true, order: res.order, totalSteps });
        drawConf(res.confAt, res.order, totalSteps);
        $('d-step').textContent = totalSteps + ' / ' + totalSteps;
        $('d-order').textContent = orderText();
      }
    }
    function ensure() {
      $('d-kv').textContent = $('d-k').value;
      if (!initialized) { initialized = true; needModel($('d-banner'), () => run(false)); }
    }
    function init() {
      $('d-k').oninput = () => $('d-kv').textContent = $('d-k').value;
      $('d-t').oninput = () => $('d-tv').textContent = (+$('d-t').value).toFixed(2);
      $('d-play').onclick = () => needModel($('d-banner'), () => run(true));
      $('d-gen').onclick = () => needModel($('d-banner'), () => run(false));
      $('d-new').onclick = () => { seed = (Math.random() * 1e9) | 0; needModel($('d-banner'), () => run(true)); };
    }
    return { init, ensure };
  })();

  /* =====================================================================
     04 Diffusion vs Sequential
     ===================================================================== */
  const VsAr = (function () {
    let seed = 77, initialized = false;
    function bars(container, res, totalSteps, col) {
      container.innerHTML = '';
      for (let s = 0; s < totalSteps; s++) {
        const c = res.history[s + 1] ? res.history[s + 1].committed.length : 0;
        const row = document.createElement('div'); row.className = 'barrow';
        row.innerHTML = `<span class="lab">pass ${s + 1}</span><span class="track"><span class="fill" style="width:${(c / T) * 100}%;background:${col}"></span></span><span class="val">+${c} tok</span>`;
        container.appendChild(row);
      }
    }
    function race() {
      const K = +$('v-k').value, temp = +$('v-t').value;
      const ar = denoise({ steps: T, temp, strategy: 'left2right', seed });
      const df = denoise({ steps: K, temp, strategy: 'confidence', seed });
      const arSteps = ar.history.length - 1, dfSteps = df.history.length - 1;
      $('v-kpass').textContent = dfSteps; $('v-fp-ar').textContent = ar.passes; $('v-fp-df').textContent = df.passes;
      $('v-speed').textContent = (ar.passes / Math.max(1, df.passes)).toFixed(1) + '×';
      // animate both together
      let s = 0, maxS = Math.max(arSteps, dfSteps);
      const render = (res, el, steps) => {
        const snap = res.history[Math.min(s, steps)] || res.history[res.history.length - 1];
        const ord = new Int32Array(T).fill(-1);
        for (let k = 1; k <= Math.min(s, steps); k++) for (const c of res.history[k].committed) ord[c.p] = res.history[k].step;
        renderSeq(el, snap.seq, { order: ord, totalSteps: steps });
      };
      if (VsAr._iv) clearInterval(VsAr._iv);
      const tick = () => {
        render(ar, $('v-seq-ar'), arSteps); render(df, $('v-seq-df'), dfSteps);
        if (s >= maxS) { clearInterval(VsAr._iv); VsAr._iv = null; bars($('v-bars-ar'), ar, arSteps, '#ff5ec4'); bars($('v-bars-df'), df, dfSteps, '#4de3ff'); }
        s++;
      };
      tick(); VsAr._iv = setInterval(tick, 480);
    }
    function ensure() { $('v-kv').textContent = $('v-k').value; if (!initialized) { initialized = true; needModel($('v-banner'), race); } }
    function init() {
      $('v-k').oninput = () => $('v-kv').textContent = $('v-k').value;
      $('v-t').oninput = () => $('v-tv').textContent = (+$('v-t').value).toFixed(2);
      $('v-race').onclick = () => needModel($('v-banner'), race);
      $('v-new').onclick = () => { seed = (Math.random() * 1e9) | 0; needModel($('v-banner'), race); };
    }
    return { init, ensure };
  })();

  /* =====================================================================
     05 Any-order infilling
     ===================================================================== */
  const Infill = (function () {
    let template = null, initialized = false;
    function preset(name) {
      const vb = model.vb, seq = new Int32Array(T).fill(vb.MASK);
      const rng = DLL.RNG(9);
      const base = model.sampleSentence(rng);
      if (name === 'edges') { seq[0] = base[0]; seq[1] = base[1]; seq[6] = base[6]; seq[7] = base[7]; }
      else if (name === 'middle') { seq[3] = base[3]; seq[4] = base[4]; }
      else if (name === 'alt') { for (let p = 0; p < T; p += 2) seq[p] = base[p]; }
      else if (name === 'one') { for (let p = 0; p < T; p++) seq[p] = base[p]; seq[4] = vb.MASK; }
      else if (name === 'empty') { /* all mask */ }
      template = seq;
    }
    function cycleSlot(p) {
      const vb = model.vb;
      const list = allowedWords(p);
      const cur = template[p];
      if (cur === vb.MASK) template[p] = list[0];
      else { const i = list.indexOf(cur); if (i < 0 || i === list.length - 1) template[p] = vb.MASK; else template[p] = list[i + 1]; }
      draw();
    }
    function allowedWords(p) {
      // reconstruct allowed word ids for position p from engine grammar
      const G = DLL.GRAMMAR, TPL = DLL.TEMPLATES, w2i = model.vb.w2i;
      const posSet = new Set(); for (const tpl of TPL) posSet.add(tpl[p]);
      const ids = []; posSet.forEach((pos) => G[pos].forEach((w) => ids.push(w2i[w])));
      return Array.from(new Set(ids)).sort((a, b) => a - b);
    }
    function draw() {
      const fixedMask = Array.from(template).map((v) => v !== model.vb.MASK);
      renderSeq($('i-seq'), template, { showPos: true, fixedMask, onClick: cycleSlot });
    }
    function fill(multi) {
      const temp = +$('i-t').value, out = [];
      const N = multi ? 5 : 1;
      let firstSeq = null, firstOrder = null, totalSteps = 0;
      for (let s = 0; s < N; s++) {
        const nMasked = Array.from(template).filter((v) => v === model.vb.MASK).length;
        const steps = Math.max(1, Math.min(4, nMasked));
        const r = denoise({ seq0: template, steps, temp, strategy: 'confidence', seed: (Math.random() * 1e9) | 0 });
        out.push(Array.from(r.seq).map((v, p) => template[p] !== model.vb.MASK ? id2w(v) : '⟦' + id2w(v) + '⟧').join(' '));
        if (s === 0) { firstSeq = r.seq; firstOrder = r.order; totalSteps = r.history.length - 1; }
      }
      const fixedMask = Array.from(template).map((v) => v !== model.vb.MASK);
      renderSeq($('i-seq'), firstSeq, { showPos: true, order: firstOrder, totalSteps, fixedMask });
      $('i-samples').innerHTML = out.map((s) => `<span class="s">${s}</span>`).join('');
    }
    function ensure() { $('i-tv').textContent = (+$('i-t').value).toFixed(2); if (!initialized) { initialized = true; preset('edges'); draw(); needModel(null, () => { }); } }
    function init() {
      $('i-preset').onchange = () => { preset($('i-preset').value); draw(); $('i-samples').innerHTML = ''; };
      $('i-t').oninput = () => $('i-tv').textContent = (+$('i-t').value).toFixed(2);
      $('i-fill').onclick = () => needModel(null, () => fill(false));
      $('i-again').onclick = () => needModel(null, () => fill(true));
    }
    return { init, ensure };
  })();

  /* =====================================================================
     06 Decoding lab
     ===================================================================== */
  const Decoding = (function () {
    let initialized = false, stepData = null, tempData = null;
    function chart(cvId, points, series, xlabels, ymax) {
      const cv = $(cvId), x = cv.getContext('2d'), W = cv.width, H = cv.height, pad = 36;
      x.clearRect(0, 0, W, H);
      x.strokeStyle = '#26304c'; x.lineWidth = 1;
      x.beginPath(); x.moveTo(pad, 8); x.lineTo(pad, H - pad); x.lineTo(W - 10, H - pad); x.stroke();
      x.fillStyle = '#57627f'; x.font = '10px monospace';
      for (let g = 0; g <= 4; g++) { const yv = (ymax / 4) * g; const py = (H - pad) - (yv / ymax) * (H - pad - 8); x.fillText((yv).toFixed(0) + '%', 6, py + 3); x.strokeStyle = '#161c30'; x.beginPath(); x.moveTo(pad, py); x.lineTo(W - 10, py); x.stroke(); }
      const n = points.length;
      xlabels.forEach((lb, i) => { const px = pad + (n <= 1 ? 0 : i / (n - 1)) * (W - pad - 10); x.fillStyle = '#57627f'; x.fillText(lb, px - 6, H - pad + 15); });
      series.forEach((se) => {
        x.strokeStyle = se.col; x.lineWidth = 2; x.beginPath();
        points.forEach((p, i) => { const px = pad + (n <= 1 ? 0 : i / (n - 1)) * (W - pad - 10); const py = (H - pad) - (se.get(p) / ymax) * (H - pad - 8); i ? x.lineTo(px, py) : x.moveTo(px, py); });
        x.stroke();
        x.fillStyle = se.col;
        points.forEach((p, i) => { const px = pad + (n <= 1 ? 0 : i / (n - 1)) * (W - pad - 10); const py = (H - pad) - (se.get(p) / ymax) * (H - pad - 8); x.beginPath(); x.arc(px, py, 3, 0, 7); x.fill(); });
      });
    }
    function measure(steps, temp, strat, N) {
      let exact = 0, valid = 0;
      for (let s = 0; s < N; s++) {
        const r = denoise({ steps, temp, strategy: strat, seed: 20000 + s * 7 + steps * 131 + ((temp * 100) | 0) });
        valid += model.grammaticality(r.seq);
        if (model.matchesTemplate(r.seq)) exact++;
      }
      return { exact: exact / N * 100, valid: valid / N * 100 };
    }
    function run() {
      const N = +$('c-n').value, temp = +$('c-t').value, strat = $('c-strat').value;
      const b = $('c-banner'); b.textContent = 'Running sweep — generating ' + (N * (6 + 5)) + ' sentences…'; b.classList.add('show');
      setTimeout(() => {
        const Ks = [1, 2, 3, 4, 6, 8];
        stepData = Ks.map((K) => Object.assign({ K }, measure(K, temp, strat, N)));
        const Ts = [0.3, 0.5, 0.7, 0.9, 1.2, 1.5];
        tempData = Ts.map((tp) => Object.assign({ tp }, measure(4, tp, strat, N)));
        chart('cv-steps', stepData, [{ col: '#ff5ec4', get: (p) => p.exact }, { col: '#46e6a0', get: (p) => p.valid }], Ks.map(String), 100);
        chart('cv-temp', tempData, [{ col: '#9b8cff', get: (p) => p.exact }], Ts.map(String), 100);
        const best = stepData.reduce((a, p) => p.exact > a.exact ? p : a, stepData[0]);
        const one = stepData[0];
        $('c-take').innerHTML = `<b>Measured.</b> At K=1 (fully parallel, one shot) joint coherence is only <b style="color:var(--mg)">${one.exact.toFixed(0)}%</b> even though per-token validity is <b style="color:var(--good)">${one.valid.toFixed(0)}%</b> — locally fine, globally inconsistent. It peaks near K=${best.K} at <b style="color:var(--mg)">${best.exact.toFixed(0)}%</b>. That gap is exactly what parallel-decoding research (CLAD, DAPD, adaptive remasking) exists to close: keep the passes low, recover the coherence.`;
        b.classList.remove('show');
      }, 30);
    }
    function ensure() { $('c-nv').textContent = $('c-n').value; if (!initialized) { initialized = true; needModel($('c-banner'), run); } }
    function init() {
      $('c-n').oninput = () => $('c-nv').textContent = $('c-n').value;
      $('c-t').oninput = () => $('c-tv').textContent = (+$('c-t').value).toFixed(2);
      $('c-run').onclick = () => needModel($('c-banner'), run);
    }
    return { init, ensure };
  })();

  /* ---------- boot ---------- */
  Forward.init(); Train.init(); Denoise.init(); VsAr.init(); Infill.init(); Decoding.init();
})();
