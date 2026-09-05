/* app.js — GRPO-Lab UI controller (main thread).
 * Owns the Web Worker, the controls, the live charts, and the inspectors. */
(function () {
  'use strict';
  const $ = (id) => document.getElementById(id);
  const CSS = getComputedStyle(document.documentElement);
  const C = (n) => CSS.getPropertyValue(n).trim();

  /* -------------------------------------------------- tabs */
  $('tabs').addEventListener('click', (e) => {
    const b = e.target.closest('button'); if (!b) return;
    document.querySelectorAll('#tabs button').forEach(x => x.classList.toggle('on', x === b));
    document.querySelectorAll('.view').forEach(v => v.classList.remove('on'));
    $('v-' + b.dataset.v).classList.add('on');
  });

  /* -------------------------------------------------- config state */
  const DIFF = {
    arithmetic: [{ maxDigit: 6, maxNew: 3 }, { maxDigit: 9, maxNew: 4 }, { maxDigit: 12, maxNew: 4 }],
    countdown: [{ nNumbers: 2, maxNew: 5 }, { nNumbers: 3, maxNew: 7 }, { nNumbers: 4, maxNew: 9 }],
  };
  const DIFF_LABEL = ['easy', 'medium', 'hard'];
  let envName = 'arithmetic';
  let started = false, running = false, ready = false;

  const cfg = {
    nPrompts: 8, groupSize: 8, temp: 1.0, klCoef: 0.01, clipEps: 0.2, entCoef: 0.008,
    innerEpochs: 1, gradClip: 1.0, lengthNorm: false, lrRL: 6e-4, lrSFT: 3e-3,
    useSFT: true, sftSteps: 80, wFormat: 1.0, wCorrect: 1.0,
  };
  const arch = { dModel: 64, nLayer: 2, nHead: 4, maxLen: 26 };

  function envDescText() {
    const d = DIFF[envName][+$('dif').value];
    if (envName === 'arithmetic') return `Add two integers in 0…${d.maxDigit}. Reward = valid format + correctness (partial credit for near-misses).`;
    return `Reach a target using ${d.nNumbers} single-digit numbers and + − × (each number once). Reward = valid expression + closeness to target.`;
  }

  /* -------------------------------------------------- worker */
  let worker = null;
  function newWorker() {
    if (worker) worker.terminate();
    worker = new Worker('worker.js');
    worker.onmessage = onWorker;
  }
  function bootConfig() {
    const nHead = arch.dModel % 4 === 0 ? 4 : (arch.dModel % 3 === 0 ? 3 : 2);
    arch.nHead = Math.min(nHead, arch.dModel);
    return {
      type: 'init', arch: Object.assign({}, arch), cfg: Object.assign({}, cfg),
      envName, envOpts: DIFF[envName][+$('dif').value], seed: 1,
    };
  }
  function resetAll() {
    running = false; started = false; ready = false;
    hist.reset();
    newWorker();
    worker.postMessage(bootConfig());
    $('btnRun').textContent = '▶ Train';
    $('btnRun').classList.remove('run');
    setPhase('idle');
    $('stStep').textContent = '0';
    $('inspector').innerHTML = '<div style="color:var(--dim);font-size:13px;padding:14px">Press ▶ Train to sample rollouts…</div>';
  }

  function onWorker(e) {
    const m = e.data;
    if (m.type === 'ready') { ready = true; $('stP').textContent = (m.params / 1000).toFixed(1) + 'k'; }
    else if (m.type === 'phase') { setPhase(m.phase); }
    else if (m.type === 'metric') { onMetric(m); }
    else if (m.type === 'eval') { onEval(m); }
    else if (m.type === 'inspector') { renderInspector(m.groups); }
  }

  function setPhase(p) {
    const el = $('phasePill');
    el.className = 'phasepill ' + p;
    el.textContent = p === 'grpo' ? 'GRPO' : p;
  }

  /* -------------------------------------------------- history + charts */
  const hist = {
    reward: [], evalAcc: [], entropy: [], kl: [], len: [], format: [], correctness: [],
    reset() { for (const k in this) if (Array.isArray(this[k])) this[k] = []; },
  };
  let lastClip = 0, lastStd = 0;

  function onMetric(m) {
    if (m.phase === 'sft') {
      $('stStep').textContent = 'SFT ' + m.step;
      return;
    }
    const d = m.data;
    $('stStep').textContent = m.step;
    $('stR').textContent = d.reward.toFixed(3);
    hist.reward.push(d.reward);
    hist.entropy.push(d.entropy);
    hist.kl.push(d.kl);
    hist.len.push(d.len);
    hist.format.push(d.format);
    hist.correctness.push(d.correctness);
    lastClip = d.clipFrac; lastStd = d.rewardStd;
    $('legClip').textContent = (d.clipFrac * 100).toFixed(0) + '%';
    $('legStd').textContent = d.rewardStd.toFixed(2);
    drawAll();
  }
  function onEval(m) {
    $('stAcc').textContent = (m.accuracy * 100).toFixed(1) + '%';
    // align eval-acc series to reward series length so it overlays
    while (hist.evalAcc.length < hist.reward.length) hist.evalAcc.push(null);
    hist.evalAcc[Math.max(0, hist.reward.length - 1)] = m.accuracy;
    renderEval(m.samples);
    drawAll();
  }

  // ---- canvas line chart ----
  function setupCanvas(cv) {
    const dpr = window.devicePixelRatio || 1;
    const r = cv.getBoundingClientRect();
    cv.width = Math.max(2, r.width * dpr); cv.height = Math.max(2, r.height * dpr);
    const ctx = cv.getContext('2d'); ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    return { ctx, w: r.width, h: r.height };
  }
  function drawChart(cv, series, opts) {
    opts = opts || {};
    const { ctx, w, h } = setupCanvas(cv);
    ctx.clearRect(0, 0, w, h);
    const padL = 30, padR = 6, padT = 8, padB = 6;
    const iw = w - padL - padR, ih = h - padT - padB;
    // determine bounds
    let lo = opts.min != null ? opts.min : Infinity, hi = opts.max != null ? opts.max : -Infinity;
    let n = 0;
    for (const s of series) { n = Math.max(n, s.data.length); if (opts.min == null || opts.max == null) for (const v of s.data) { if (v == null) continue; if (v < lo) lo = v; if (v > hi) hi = v; } }
    if (!isFinite(lo)) { lo = 0; hi = 1; }
    if (hi - lo < 1e-6) { hi += 0.5; lo -= 0.5; }
    const pad = (hi - lo) * 0.08; if (opts.min == null) lo -= pad; if (opts.max == null) hi += pad;
    if (opts.floor0 && lo > 0) lo = 0;
    const X = (i) => padL + (n <= 1 ? 0 : (i / (n - 1)) * iw);
    const Y = (v) => padT + ih - ((v - lo) / (hi - lo)) * ih;
    // gridlines + y labels
    ctx.strokeStyle = C('--line'); ctx.fillStyle = C('--dim'); ctx.lineWidth = 1;
    ctx.font = '9px ' + C('--mono'); ctx.textAlign = 'right'; ctx.textBaseline = 'middle';
    for (let g = 0; g <= 3; g++) {
      const v = lo + (hi - lo) * g / 3, y = Y(v);
      ctx.globalAlpha = .5; ctx.beginPath(); ctx.moveTo(padL, y); ctx.lineTo(w - padR, y); ctx.stroke(); ctx.globalAlpha = 1;
      ctx.fillText(fmtTick(v), padL - 4, y);
    }
    // series
    for (const s of series) {
      ctx.strokeStyle = s.color; ctx.lineWidth = s.width || 1.8; ctx.lineJoin = 'round';
      if (s.dots) {
        ctx.fillStyle = s.color;
        for (let i = 0; i < s.data.length; i++) { const v = s.data[i]; if (v == null) continue; ctx.beginPath(); ctx.arc(X(i), Y(v), 2.4, 0, 7); ctx.fill(); }
      } else {
        ctx.beginPath(); let started2 = false;
        for (let i = 0; i < s.data.length; i++) { const v = s.data[i]; if (v == null) { started2 = false; continue; } const x = X(i), y = Y(v); if (!started2) { ctx.moveTo(x, y); started2 = true; } else ctx.lineTo(x, y); }
        ctx.stroke();
        if (s.fill) { ctx.lineTo(X(s.data.length - 1), Y(lo)); ctx.lineTo(X(0), Y(lo)); ctx.closePath(); ctx.globalAlpha = .08; ctx.fillStyle = s.color; ctx.fill(); ctx.globalAlpha = 1; }
      }
    }
  }
  function fmtTick(v) {
    if (Math.abs(v) >= 100) return v.toFixed(0);
    if (Math.abs(v) >= 10) return v.toFixed(1);
    return v.toFixed(2);
  }
  function drawAll() {
    drawChart($('cReward'), [
      { data: hist.reward, color: C('--acc'), fill: true },
      { data: hist.evalAcc, color: C('--good'), dots: true, width: 1 },
    ], { min: 0, max: 1.05 });
    drawChart($('cEnt'), [{ data: hist.entropy, color: C('--acc2'), fill: true }], { floor0: true });
    drawChart($('cKL'), [{ data: hist.kl, color: C('--warn'), fill: true }], { min: 0 });
    drawChart($('cLen'), [{ data: hist.len, color: C('--pink'), fill: true }], { floor0: true });
    drawChart($('cDecomp'), [
      { data: hist.format, color: C('--warn') },
      { data: hist.correctness, color: C('--pink') },
    ], { min: 0 });
  }

  /* -------------------------------------------------- inspector + eval */
  function rewardColor(r) {
    // 0 → red, 0.5 → amber, 1+ → green
    const t = Math.max(0, Math.min(1, r));
    const stops = [[255, 107, 107], [255, 180, 84], [70, 230, 160]];
    const seg = t < 0.5 ? [stops[0], stops[1], t / 0.5] : [stops[1], stops[2], (t - 0.5) / 0.5];
    const [a, b, k] = seg;
    return `rgb(${(a[0] + (b[0] - a[0]) * k) | 0},${(a[1] + (b[1] - a[1]) * k) | 0},${(a[2] + (b[2] - a[2]) * k) | 0})`;
  }
  function renderInspector(groups) {
    const box = $('inspector'); box.innerHTML = '';
    box.className = 'insp';
    for (const g of groups) {
      const el = document.createElement('div'); el.className = 'grp';
      let html = `<div class="p">${escapeHtml(g.prompt)}</div>`;
      const maxR = Math.max(0.001, ...g.items.map(i => i.reward));
      for (const it of g.items) {
        const bw = 6 + 64 * (it.reward / Math.max(maxR, 1));
        const advColor = it.adv >= 0 ? C('--good') : C('--bad');
        html += `<div class="roll ${it.correct ? 'ok' : ''}">
          <span class="bar" style="width:${bw}px;background:${rewardColor(it.reward)}"></span>
          <span class="txt">${escapeHtml(it.text || '∅')}</span>
          <span class="adv" style="color:${advColor}">${it.adv >= 0 ? '+' : ''}${it.adv.toFixed(2)}</span>
          <span class="r">${it.reward.toFixed(2)}</span>
        </div>`;
      }
      el.innerHTML = html; box.appendChild(el);
    }
  }
  function renderEval(samples) {
    const box = $('evalSamples'); box.innerHTML = '';
    for (const s of samples) {
      const d = document.createElement('div'); d.className = 's';
      d.innerHTML = `<span class="mark ${s.correct ? 'ok' : 'no'}">${s.correct ? '✓' : '✗'}</span>
        <span style="color:var(--mut)">${escapeHtml(s.prompt)}</span>
        <span style="color:var(--dim)">→</span>
        <span>${escapeHtml(s.out)}</span>`;
      box.appendChild(d);
    }
  }
  function escapeHtml(s) { return String(s).replace(/[&<>"]/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' }[c])); }

  /* -------------------------------------------------- controls wiring */
  function bindSlider(id, valId, fmt, apply, needsReset) {
    const el = $(id), lab = $(valId);
    const upd = () => { lab.textContent = fmt(el.value); };
    upd();
    el.addEventListener('input', () => {
      upd(); apply(el.value);
      if (needsReset) { markStale(); }
      else if (worker && ready) worker.postMessage({ type: 'setCfg', cfg: liveCfg() });
    });
  }
  function liveCfg() {
    return {
      nPrompts: cfg.nPrompts, groupSize: cfg.groupSize, temp: cfg.temp, klCoef: cfg.klCoef,
      clipEps: cfg.clipEps, entCoef: cfg.entCoef, innerEpochs: cfg.innerEpochs, gradClip: cfg.gradClip,
      lrRL: cfg.lrRL, lrSFT: cfg.lrSFT, useSFT: cfg.useSFT, sftSteps: cfg.sftSteps,
      wFormat: cfg.wFormat, wCorrect: cfg.wCorrect,
    };
  }
  let stale = false;
  function markStale() {
    stale = true;
    $('btnReset').textContent = 'Reset ⟳';
    $('btnReset').style.borderColor = C('--warn');
  }
  function clearStale() { stale = false; $('btnReset').textContent = 'Reset'; $('btnReset').style.borderColor = ''; }

  bindSlider('dif', 'difVal', v => DIFF_LABEL[+v], () => { $('envDesc').textContent = envDescText(); }, true);
  bindSlider('dm', 'dmVal', v => v, v => arch.dModel = +v, true);
  bindSlider('nl', 'nlVal', v => v, v => arch.nLayer = +v, true);
  bindSlider('gs', 'gsVal', v => v, v => cfg.groupSize = +v, false);
  bindSlider('np', 'npVal', v => v, v => cfg.nPrompts = +v, false);
  bindSlider('tp', 'tpVal', v => (+v).toFixed(2), v => cfg.temp = +v, false);
  bindSlider('kl', 'klVal', v => (+v).toFixed(3), v => cfg.klCoef = +v, false);
  bindSlider('en', 'enVal', v => (+v).toFixed(3), v => cfg.entCoef = +v, false);
  bindSlider('lr', 'lrVal', v => (+v) + 'e-4', v => cfg.lrRL = (+v) * 1e-4, false);
  bindSlider('ce', 'ceVal', v => (+v).toFixed(2), v => cfg.clipEps = +v, false);
  bindSlider('ie', 'ieVal', v => v, v => cfg.innerEpochs = +v, false);
  bindSlider('wf', 'wfVal', v => (+v).toFixed(1), v => cfg.wFormat = +v, false);
  bindSlider('wc', 'wcVal', v => (+v).toFixed(1), v => cfg.wCorrect = +v, false);
  bindSlider('ss', 'ssVal', v => v, v => cfg.sftSteps = +v, false);

  $('useSFT').addEventListener('change', e => { cfg.useSFT = e.target.checked; });

  $('envSeg').addEventListener('click', (e) => {
    const b = e.target.closest('button'); if (!b) return;
    envName = b.dataset.env;
    document.querySelectorAll('#envSeg button').forEach(x => x.classList.toggle('on', x === b));
    $('envDesc').textContent = envDescText();
    resetAll();
  });

  $('btnRun').addEventListener('click', () => {
    if (!ready) return;
    if (stale) { resetAll(); clearStale(); }
    running = !running;
    if (running) { worker.postMessage({ type: 'start' }); started = true; $('btnRun').textContent = '⏸ Pause'; $('btnRun').classList.add('run'); }
    else { worker.postMessage({ type: 'pause' }); $('btnRun').textContent = '▶ Train'; $('btnRun').classList.remove('run'); }
  });
  $('btnStep').addEventListener('click', () => {
    if (!ready || running) return;
    if (stale) { resetAll(); clearStale(); return; }
    started = true;
    worker.postMessage({ type: 'start' });
    setTimeout(() => worker.postMessage({ type: 'pause' }), 40); // ~a few steps
  });
  $('btnReset').addEventListener('click', () => { resetAll(); clearStale(); });
  $('btnRef').addEventListener('click', () => { if (worker && ready) worker.postMessage({ type: 'snapshotRef' }); });

  window.addEventListener('resize', () => { if (hist.reward.length) drawAll(); });

  /* -------------------------------------------------- boot */
  $('envDesc').textContent = envDescText();
  resetAll();
})();
