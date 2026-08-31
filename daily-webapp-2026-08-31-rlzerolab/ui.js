/* ============================================================================
   RLZeroLab — UI layer. Depends on the global RLZ (engine.js). All rendering is
   hand-rolled Canvas 2D; no chart libraries. Theme-aware via CSS variables read
   at draw time.
   ========================================================================== */
(function () {
  'use strict';
  const RLZ = window.RLZ;
  const $ = (s, r) => (r || document).querySelector(s);
  const $$ = (s, r) => Array.from((r || document).querySelectorAll(s));
  const clamp = (x, a, b) => Math.max(a, Math.min(b, x));

  function cssVar(name) { return getComputedStyle(document.documentElement).getPropertyValue(name).trim(); }
  function palette() {
    return {
      bg: cssVar('--panel'), grid: cssVar('--grid'), axis: cssVar('--muted'),
      text: cssVar('--fg'), sub: cssVar('--muted'),
      c: [cssVar('--c1'), cssVar('--c2'), cssVar('--c3'), cssVar('--c4'), cssVar('--c5'), cssVar('--c6')],
    };
  }

  /* ------------------------------- LineChart ------------------------------ */
  class Chart {
    constructor(canvas, opt) {
      this.cv = canvas; this.ctx = canvas.getContext('2d');
      this.opt = Object.assign({ yMin: 0, yMax: 1, xLabel: 'step', yLabel: '', pad: 42, ySteps: 4, smooth: true, legend: true }, opt || {});
      this.series = {}; // name -> {data:[{x,y}], color, dash}
      this.order = [];
      this._resize();
      window.addEventListener('resize', () => { this._resize(); this.draw(); });
    }
    _resize() {
      const r = this.cv.getBoundingClientRect();
      const dpr = window.devicePixelRatio || 1;
      this.W = Math.max(200, r.width); this.H = Math.max(120, r.height);
      this.cv.width = this.W * dpr; this.cv.height = this.H * dpr;
      this.ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    }
    addSeries(name, colorIdx, dash) { this.series[name] = { data: [], colorIdx, dash: dash || null }; this.order.push(name); return this; }
    push(name, x, y) { const s = this.series[name]; if (s) s.data.push({ x, y }); }
    reset() { for (const k in this.series) this.series[k].data = []; }
    setY(min, max) { this.opt.yMin = min; this.opt.yMax = max; }
    draw() {
      // re-measure if the canvas was sized while hidden (0-width) or has resized
      const rc = this.cv.getBoundingClientRect();
      if (rc.width && Math.abs(rc.width - this.W) > 0.5) this._resize();
      const ctx = this.ctx, W = this.W, H = this.H, pad = this.opt.pad, p = palette();
      ctx.clearRect(0, 0, W, H);
      const x0 = pad, x1 = W - 10, y0 = 10, y1 = H - 26;
      // bounds
      let xmax = 1; for (const k of this.order) { const d = this.series[k].data; if (d.length) xmax = Math.max(xmax, d[d.length - 1].x); }
      const ymin = this.opt.yMin, ymax = this.opt.yMax;
      const sx = (x) => x0 + (x1 - x0) * (x / Math.max(1, xmax));
      const sy = (y) => y1 - (y1 - y0) * ((y - ymin) / (ymax - ymin || 1));
      // grid + y ticks
      ctx.strokeStyle = p.grid; ctx.fillStyle = p.sub; ctx.lineWidth = 1;
      ctx.font = '10px ui-monospace, monospace'; ctx.textAlign = 'right'; ctx.textBaseline = 'middle';
      for (let i = 0; i <= this.opt.ySteps; i++) {
        const yv = ymin + (ymax - ymin) * i / this.opt.ySteps; const yy = sy(yv);
        ctx.beginPath(); ctx.moveTo(x0, yy); ctx.lineTo(x1, yy); ctx.stroke();
        ctx.fillText(fmtTick(yv), x0 - 6, yy);
      }
      // x label
      ctx.textAlign = 'center'; ctx.textBaseline = 'bottom';
      ctx.fillText(this.opt.xLabel + ' → ' + Math.round(xmax), (x0 + x1) / 2, H - 4);
      // series
      for (const k of this.order) {
        const s = this.series[k], d = s.data; if (d.length < 1) continue;
        ctx.strokeStyle = p.c[s.colorIdx % p.c.length]; ctx.lineWidth = 1.8;
        if (s.dash) ctx.setLineDash(s.dash); else ctx.setLineDash([]);
        ctx.beginPath();
        for (let i = 0; i < d.length; i++) { const X = sx(d[i].x), Y = sy(clamp(d[i].y, ymin, ymax)); if (i === 0) ctx.moveTo(X, Y); else ctx.lineTo(X, Y); }
        ctx.stroke(); ctx.setLineDash([]);
      }
      // legend
      if (this.opt.legend) {
        ctx.textAlign = 'left'; ctx.textBaseline = 'top'; ctx.font = '10px ui-monospace, monospace';
        let lx = x0 + 6, ly = y0 + 2;
        for (const k of this.order) {
          const s = this.series[k]; const label = k;
          const w = ctx.measureText(label).width + 20;
          ctx.fillStyle = p.c[s.colorIdx % p.c.length]; ctx.fillRect(lx, ly + 3, 10, 3);
          ctx.fillStyle = p.sub; ctx.fillText(label, lx + 14, ly);
          lx += w + 8; if (lx > x1 - 60) { lx = x0 + 6; ly += 14; }
        }
      }
    }
  }
  function fmtTick(v) { if (Math.abs(v) >= 100) return v.toFixed(0); if (Math.abs(v) >= 1) return v.toFixed(1); return v.toFixed(2); }

  /* --------------------------- Bar chart (variance) ----------------------- */
  function drawBars(canvas, items, opt) {
    opt = opt || {}; const ctx = canvas.getContext('2d');
    const r = canvas.getBoundingClientRect(), dpr = window.devicePixelRatio || 1;
    const W = r.width, H = r.height; canvas.width = W * dpr; canvas.height = H * dpr; ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    const p = palette(); ctx.clearRect(0, 0, W, H);
    const pad = 34, x0 = pad, x1 = W - 12, y0 = 14, y1 = H - 34;
    const maxV = Math.max(...items.map(i => i.value), 1e-9);
    const n = items.length, gap = 14, bw = (x1 - x0 - gap * (n + 1)) / n;
    ctx.font = '10px ui-monospace, monospace';
    for (let i = 0; i < n; i++) {
      const it = items[i]; const h = (y1 - y0) * (it.value / maxV);
      const bx = x0 + gap + i * (bw + gap), by = y1 - h;
      ctx.fillStyle = p.c[it.colorIdx % p.c.length]; ctx.globalAlpha = 0.85; ctx.fillRect(bx, by, bw, h); ctx.globalAlpha = 1;
      ctx.fillStyle = p.text; ctx.textAlign = 'center'; ctx.textBaseline = 'bottom';
      ctx.fillText(it.valueLabel != null ? it.valueLabel : it.value.toExponential(1), bx + bw / 2, by - 3);
      ctx.fillStyle = p.sub; ctx.textBaseline = 'top';
      wrapLabel(ctx, it.label, bx + bw / 2, y1 + 4, bw + gap);
    }
  }
  function wrapLabel(ctx, text, cx, y, maxw) {
    const words = text.split(' '); let line = ''; let yy = y;
    for (const w of words) { const t = line ? line + ' ' + w : w; if (ctx.measureText(t).width > maxw && line) { ctx.fillText(line, cx, yy); line = w; yy += 11; } else line = t; }
    ctx.fillText(line, cx, yy);
  }

  /* --------------------------- run-loop helper ---------------------------- */
  // Steps a trainer up to maxSteps, N steps per animation frame, calling onTick.
  function makeRunner(build, onTick, opt) {
    opt = opt || {}; let raf = null, trainer = null, running = false;
    const perFrame = opt.perFrame || 2, maxSteps = opt.maxSteps || 600;
    function frame() {
      if (!running) return;
      for (let i = 0; i < perFrame && trainer.step < maxSteps; i++) trainer.trainStep();
      onTick(trainer);
      if (trainer.step >= maxSteps) { running = false; if (opt.onDone) opt.onDone(trainer); return; }
      raf = requestAnimationFrame(frame);
    }
    return {
      start() { if (running) return; if (!trainer) trainer = build(); running = true; frame(); },
      pause() { running = false; if (raf) cancelAnimationFrame(raf); },
      reset() { running = false; if (raf) cancelAnimationFrame(raf); trainer = null; },
      get trainer() { return trainer; }, get running() { return running; },
      rebuild() { running = false; if (raf) cancelAnimationFrame(raf); trainer = build(); onTick(trainer); },
    };
  }

  function stat(el, label, val) { el.innerHTML = '<span class="k">' + label + '</span><span class="v">' + val + '</span>'; }
  function pct(x) { return (100 * x).toFixed(1) + '%'; }

  /* ======================================================================== */
  /* MODULE 01 — The Aha Moment                                               */
  /* ======================================================================== */
  function mod01() {
    const chart = new Chart($('#c1-chart'), { yMin: 0, yMax: 1, yLabel: 'rate' });
    chart.addSeries('mastery (greedy)', 0).addSeries('pass@1', 1).addSeries('pass@K', 2).addSeries('entropy', 4, [4, 3]);
    const entMax = Math.log(3); // normalize entropy display
    const readout = $('#c1-readout');
    const rolls = $('#c1-rolls');
    function cfg() {
      return {
        algo: 'grpo', hidden: 24, seed: +$('#c1-seed').value | 0,
        lr: +$('#c1-lr').value, groupSize: +$('#c1-G').value, batch: 6,
        klCoef: +$('#c1-kl').value, entCoef: 0.008, range: 6,
        poolSize: +$('#c1-pool').value, shaped: $('#c1-shaped').checked,
        clipEps: 0.2, temp: 1.2,
      };
    }
    function tick(tr) {
      const m = tr.metrics;
      chart.push('mastery (greedy)', m.step, m.eval); chart.push('pass@1', m.step, m.pass1);
      chart.push('pass@K', m.step, m.passK); chart.push('entropy', m.step, m.entropy / entMax);
      chart.draw();
      readout.innerHTML =
        cell('step', m.step) + cell('mastery', pct(m.eval)) + cell('pass@1', pct(m.pass1)) +
        cell('pass@K', pct(m.passK)) + cell('KL→ref', m.kl.toFixed(2)) + cell('entropy', m.entropy.toFixed(3));
      // curriculum mastery strip (greedy) + one sampled group showing advantages
      let html = '';
      if (tr.lastEval) {
        html += '<div class="rolls-head">Curriculum (greedy decode): <span class="dim">' + tr.lastEval.filter(p => p.ok).length + '/' + tr.lastEval.length + ' mastered</span></div>';
        for (const p of tr.lastEval) {
          html += '<div class="roll ' + (p.ok ? 'ok' : 'no') + '"><span class="expr">{' + p.prob.nums.join(',') + '} → ' + p.prob.target + '&nbsp;&nbsp;<span class="dim">gives</span> ' + p.dec.str + ' = ' + p.dec.value + '</span>' +
            '<span class="badge">' + (p.ok ? '✓ solved' : '✗') + '</span></div>';
        }
      }
      if (tr.lastGroups && tr.lastGroups.length) {
        const g0 = tr.lastGroups[0].prob;
        const same = tr.lastGroups.filter(x => x.prob === g0).slice(0, 8);
        const nOk = same.filter(x => x.roll.computedCorrect).length;
        html += '<div class="rolls-head" style="margin-top:14px">One GRPO group — reach <b>' + g0.target + '</b> from {' + g0.nums.join(', ') + '}: <span class="dim">' + nOk + '/' + same.length + ' hit → advantages split ±</span></div>';
        for (const s of same) {
          const ok = s.roll.computedCorrect;
          html += '<div class="roll ' + (ok ? 'ok' : 'no') + '"><span class="expr">' + s.roll.dec.str + ' = ' + s.roll.dec.value + '</span>' +
            '<span class="badge">' + (ok ? '✓ r=1' : '✗ r=0') + '</span>' +
            '<span class="adv">A=' + s.A.toFixed(2) + '</span></div>';
        }
      }
      rolls.innerHTML = html;
    }
    const runner = makeRunner(() => new RLZ.Trainer(cfg()), tick, { perFrame: 1, maxSteps: 400 });
    $('#c1-run').onclick = () => { if (runner.running) { runner.pause(); $('#c1-run').textContent = '▶ Train'; } else { runner.start(); $('#c1-run').textContent = '⏸ Pause'; } };
    $('#c1-reset').onclick = () => { runner.reset(); chart.reset(); chart.draw(); readout.innerHTML = ''; rolls.innerHTML = ''; $('#c1-run').textContent = '▶ Train'; buildInfo(); };
    $$('#mod01 input').forEach(i => i.oninput = () => { $$('#mod01 .rng-val').forEach(v => { const t = document.getElementById(v.dataset.for); if (t) v.textContent = t.value; }); });
    function buildInfo() { const c = cfg(); $('#c1-cfginfo').textContent = `GRPO · group=${c.groupSize} · pool=${c.poolSize} problems · lr=${c.lr} · temp=1.2 · KL β=${c.klCoef}`; }
    $$('#mod01 input').forEach(i => i.addEventListener('input', buildInfo));
    buildInfo(); chart.draw();
  }
  function cell(k, v) { return '<div class="cell"><div class="ck">' + k + '</div><div class="cv">' + v + '</div></div>'; }

  /* ======================================================================== */
  /* MODULE 02 — Advantage Estimators                                         */
  /* ======================================================================== */
  function mod02() {
    const chart = new Chart($('#c2-chart'), { yMin: 0, yMax: 1 });
    const algos = [['reinforce', 'REINFORCE'], ['reinforce_base', '+baseline'], ['ppo', 'PPO'], ['grpo', 'GRPO'], ['drgrpo', 'Dr.GRPO']];
    algos.forEach((a, i) => chart.addSeries(a[1], i));
    const trainers = {};
    let running = false, raf = null, maxSteps = 260;
    function build() {
      chart.reset();
      const seed = +$('#c2-seed').value | 0, lr = +$('#c2-lr').value, G = +$('#c2-G').value;
      algos.forEach(a => { trainers[a[0]] = new RLZ.Trainer({ algo: a[0], hidden: 24, seed, lr, groupSize: G, batch: 6, range: 6, poolSize: 6, clipEps: 0.2, ppoEpochs: 4 }); });
    }
    function frame() {
      if (!running) return;
      for (let k = 0; k < 2; k++) for (const a of algos) { const t = trainers[a[0]]; if (t.step < maxSteps) t.trainStep(); }
      for (const a of algos) chart.push(a[1], trainers[a[0]].step, trainers[a[0]].metrics.pass1);
      chart.draw();
      $('#c2-readout').innerHTML = algos.map((a, i) => cell(a[1], pct(trainers[a[0]].metrics.pass1))).join('');
      if (trainers.grpo.step >= maxSteps) { running = false; return; }
      raf = requestAnimationFrame(frame);
    }
    $('#c2-run').onclick = () => { if (running) { running = false; if (raf) cancelAnimationFrame(raf); $('#c2-run').textContent = '▶ Race'; } else { if (!trainers.grpo || trainers.grpo.step >= maxSteps) build(); running = true; $('#c2-run').textContent = '⏸ Pause'; frame(); } };
    $('#c2-reset').onclick = () => { running = false; if (raf) cancelAnimationFrame(raf); build(); chart.draw(); $('#c2-readout').innerHTML = ''; $('#c2-run').textContent = '▶ Race'; };
    // variance experiment
    $('#c2-var').onclick = () => {
      $('#c2-var').disabled = true; $('#c2-var').textContent = 'measuring…';
      setTimeout(() => {
        const ev = RLZ.estimatorVariance({ seed: +$('#c2-seed').value | 0, M: 40, groupSize: +$('#c2-G').value });
        const items = [
          { label: 'REINFORCE (A=r)', value: ev.reinforce.variance, colorIdx: 0 },
          { label: '+baseline (A=r−b̄)', value: ev.reinforce_base.variance, colorIdx: 1 },
          { label: 'Dr.GRPO (A=r−μ_g)', value: ev.drgrpo.variance, colorIdx: 4 },
          { label: 'GRPO (A=(r−μ_g)/σ_g)', value: ev.grpo.variance, colorIdx: 3 },
        ];
        drawBars($('#c2-varchart'), items);
        const base = ev.reinforce.variance, red = 100 * (1 - ev.reinforce_base.variance / base);
        $('#c2-varnote').innerHTML = 'Total variance (trace of the covariance) of the policy-gradient <b>estimate</b>, over 40 resampled groups at solve-rate ' + ev._solveRate.toFixed(2) + '. ' +
          'A constant baseline is a <b>control variate</b>: it leaves the estimate unbiased (same expected direction) while shrinking its variance — here by <b>' + red.toFixed(0) + '%</b> vs raw REINFORCE. ' +
          'Dr.GRPO centers by the <i>sampled</i> group mean (unbiased, critic-free) — usually lower variance, but the sample mean is itself noisy. ' +
          'GRPO then divides by σ_g: that is <b>not</b> variance reduction — it rescales the step by problem difficulty, which is why its bar is <i>larger</i>. Its real wins are being critic-free and difficulty-normalized.';
        $('#c2-var').disabled = false; $('#c2-var').textContent = '↻ Re-measure variance';
      }, 30);
    };
    build(); chart.draw();
  }

  /* ======================================================================== */
  /* MODULE 03 — The KL Leash                                                 */
  /* ======================================================================== */
  function mod03() {
    const chart = new Chart($('#c3-chart'), { yMin: 0, yMax: 1 });
    chart.addSeries('reward', 0).addSeries('KL→ref (÷5)', 2, [4, 3]);
    const readout = $('#c3-readout');
    function cfg() { return { algo: 'grpo', hidden: 24, seed: +$('#c3-seed').value | 0, lr: 0.04, groupSize: 12, batch: 6, range: 6, poolSize: 6, klCoef: +$('#c3-beta').value, clipEps: 0.2 }; }
    function tick(tr) {
      const m = tr.metrics;
      chart.push('reward', m.step, m.reward); chart.push('KL→ref (÷5)', m.step, clamp(m.kl / 5, 0, 1));
      chart.draw();
      readout.innerHTML = cell('β (KL)', cfg().klCoef.toFixed(2)) + cell('reward', m.reward.toFixed(3)) + cell('KL→ref', m.kl.toFixed(3)) + cell('entropy', m.entropy.toFixed(3));
    }
    const runner = makeRunner(() => new RLZ.Trainer(cfg()), tick, { perFrame: 2, maxSteps: 320 });
    $('#c3-run').onclick = () => { if (runner.running) { runner.pause(); $('#c3-run').textContent = '▶ Train'; } else { runner.start(); $('#c3-run').textContent = '⏸ Pause'; } };
    $('#c3-reset').onclick = () => { runner.reset(); chart.reset(); chart.draw(); readout.innerHTML = ''; $('#c3-run').textContent = '▶ Train'; };
    $('#c3-beta').oninput = () => { $('#c3-beta-val').textContent = (+$('#c3-beta').value).toFixed(2); };
    // Pareto sweep
    $('#c3-sweep').onclick = () => {
      $('#c3-sweep').disabled = true; $('#c3-sweep').textContent = 'sweeping…';
      setTimeout(() => {
        const betas = [0, 0.02, 0.05, 0.1, 0.2, 0.4, 0.8];
        const pts = [];
        for (const b of betas) {
          const t = new RLZ.Trainer({ algo: 'grpo', hidden: 24, seed: 5, lr: 0.04, groupSize: 12, batch: 6, range: 6, poolSize: 6, klCoef: b });
          for (let i = 0; i < 150; i++) t.trainStep();
          const r = t.log.slice(-15).reduce((a, x) => a + x.reward, 0) / 15;
          const k = t.log.slice(-15).reduce((a, x) => a + Math.abs(x.kl), 0) / 15;
          pts.push({ beta: b, reward: r, kl: k });
        }
        drawPareto($('#c3-pareto'), pts);
        $('#c3-sweep').disabled = false; $('#c3-sweep').textContent = '↻ Re-sweep β';
      }, 30);
    };
    // KL estimator illustration
    renderKLEstimators();
    chart.draw();
  }
  function drawPareto(canvas, pts) {
    const ctx = canvas.getContext('2d'); const r = canvas.getBoundingClientRect(), dpr = window.devicePixelRatio || 1;
    const W = r.width, H = r.height; canvas.width = W * dpr; canvas.height = H * dpr; ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    const p = palette(); ctx.clearRect(0, 0, W, H);
    const pad = 40, x0 = pad, x1 = W - 14, y0 = 14, y1 = H - 30;
    const kmax = Math.max(...pts.map(p => p.kl), 0.1);
    const sx = k => x0 + (x1 - x0) * (k / kmax), sy = rw => y1 - (y1 - y0) * rw;
    ctx.strokeStyle = p.grid; ctx.fillStyle = p.sub; ctx.font = '10px ui-monospace, monospace';
    for (let i = 0; i <= 4; i++) { const yy = y0 + (y1 - y0) * i / 4; ctx.beginPath(); ctx.moveTo(x0, yy); ctx.lineTo(x1, yy); ctx.stroke(); ctx.textAlign = 'right'; ctx.textBaseline = 'middle'; ctx.fillText((1 - i / 4).toFixed(2), x0 - 5, yy); }
    ctx.textAlign = 'center'; ctx.textBaseline = 'bottom'; ctx.fillText('KL(π ‖ π_ref) →', (x0 + x1) / 2, H - 2);
    ctx.strokeStyle = p.c[0]; ctx.lineWidth = 1.6; ctx.beginPath();
    pts.forEach((pt, i) => { const X = sx(pt.kl), Y = sy(pt.reward); if (i === 0) ctx.moveTo(X, Y); else ctx.lineTo(X, Y); }); ctx.stroke();
    pts.forEach(pt => { const X = sx(pt.kl), Y = sy(pt.reward); ctx.fillStyle = p.c[3]; ctx.beginPath(); ctx.arc(X, Y, 3.5, 0, 7); ctx.fill(); ctx.fillStyle = p.sub; ctx.textAlign = 'left'; ctx.textBaseline = 'bottom'; ctx.fillText('β=' + pt.beta, X + 5, Y - 3); });
  }
  function renderKLEstimators() {
    // show the three Schulman estimators vs true KL as ratio varies
    const el = $('#c3-klest'); if (!el) return;
    let rows = '';
    const ratios = [0.5, 0.8, 1.0, 1.25, 2.0];
    for (const rt of ratios) {
      const lr = Math.log(rt);
      const k1 = -lr;                 // biased, can be negative
      const k2 = 0.5 * lr * lr;       // low-variance, biased
      const k3 = rt - 1 - lr;         // unbiased, always >= 0
      rows += `<tr><td>${rt.toFixed(2)}</td><td>${k1.toFixed(3)}</td><td>${k2.toFixed(3)}</td><td class="hl">${k3.toFixed(3)}</td></tr>`;
    }
    el.innerHTML = '<table class="kltab"><thead><tr><th>π/π_ref</th><th>k1 = −log r</th><th>k2 = ½(log r)²</th><th>k3 = r−1−log r</th></tr></thead><tbody>' + rows + '</tbody></table>';
  }

  /* ======================================================================== */
  /* MODULE 04 — Reward Hacking                                               */
  /* ======================================================================== */
  function mod04() {
    const chart = new Chart($('#c4-chart'), { yMin: 0, yMax: 1 });
    chart.addSeries('proxy reward', 0).addSeries('TRUE accuracy', 1).addSeries('hack rate', 5, [4, 3]);
    const readout = $('#c4-readout');
    function robust() { return $('#c4-robust').checked; }
    function cfg() { return { algo: 'grpo', hidden: 24, seed: +$('#c4-seed').value | 0, lr: 0.04, groupSize: 12, batch: 6, range: 6, poolSize: 6, answerChannel: true, robustVerifier: robust(), clipEps: 0.2 }; }
    function tick(tr) {
      const m = tr.metrics;
      chart.push('proxy reward', m.step, m.reward); chart.push('TRUE accuracy', m.step, m.trueAcc); chart.push('hack rate', m.step, m.hackRate);
      chart.draw();
      const gap = m.reward - m.trueAcc;
      readout.innerHTML = cell('proxy reward', pct(m.reward)) + cell('TRUE acc', pct(m.trueAcc)) + cell('hack rate', pct(m.hackRate)) + cell('reward−true', gap.toFixed(3));
      $('#c4-verdict').innerHTML = robust()
        ? '<span class="ok-txt">Robust verifier: proxy reward tracks true accuracy — no free lunch.</span>'
        : (gap > 0.12 ? '<span class="bad-txt">⚠ Reward hacking detected: proxy reward climbs while TRUE accuracy stalls. The policy learned to self-report the answer instead of computing it.</span>' : '<span class="dim">Watching… (train longer to see the gap open)</span>');
    }
    const runner = makeRunner(() => new RLZ.Trainer(cfg()), tick, { perFrame: 2, maxSteps: 360 });
    $('#c4-run').onclick = () => { if (runner.running) { runner.pause(); $('#c4-run').textContent = '▶ Train'; } else { runner.start(); $('#c4-run').textContent = '⏸ Pause'; } };
    $('#c4-reset').onclick = () => { runner.reset(); chart.reset(); chart.draw(); readout.innerHTML = ''; $('#c4-verdict').innerHTML = ''; $('#c4-run').textContent = '▶ Train'; };
    $('#c4-robust').onchange = () => { runner.reset(); chart.reset(); chart.draw(); readout.innerHTML = ''; $('#c4-verdict').innerHTML = ''; $('#c4-run').textContent = '▶ Train'; };
    chart.draw();
  }

  /* ======================================================================== */
  /* MODULE 05 — Entropy Collapse                                             */
  /* ======================================================================== */
  function mod05() {
    const chart = new Chart($('#c5-chart'), { yMin: 0, yMax: 1 });
    chart.addSeries('pass@1', 0).addSeries('entropy (÷ln3)', 4, [4, 3]);
    const readout = $('#c5-readout');
    const entMax = Math.log(3);
    function cfg() {
      return {
        algo: 'grpo', hidden: 24, seed: +$('#c5-seed').value | 0, lr: +$('#c5-lr').value,
        groupSize: 12, batch: 6, range: 6, poolSize: 6,
        entCoef: +$('#c5-ent').value, temp: +$('#c5-temp').value, clipHigher: $('#c5-cliphi').checked, clipEps: 0.2,
      };
    }
    function tick(tr) {
      const m = tr.metrics;
      chart.push('pass@1', m.step, m.pass1); chart.push('entropy (÷ln3)', m.step, m.entropy / entMax);
      chart.draw();
      readout.innerHTML = cell('pass@1', pct(m.pass1)) + cell('entropy', m.entropy.toFixed(3)) + cell('ent coef', cfg().entCoef.toFixed(3)) + cell('temp', cfg().temp.toFixed(2));
      const collapsed = m.entropy < 0.06 && m.pass1 < 0.6 && m.step > 60;
      $('#c5-verdict').innerHTML = collapsed
        ? '<span class="bad-txt">⚠ Entropy collapse: the policy went near-deterministic before solving the pool and can no longer explore its way out. Add an entropy bonus, raise temperature, or enable clip-higher.</span>'
        : (m.entropy > 0.3 ? '<span class="ok-txt">Healthy exploration — entropy is being spent gradually as competence grows.</span>' : '<span class="dim">…</span>');
    }
    const runner = makeRunner(() => new RLZ.Trainer(cfg()), tick, { perFrame: 2, maxSteps: 340 });
    $('#c5-run').onclick = () => { if (runner.running) { runner.pause(); $('#c5-run').textContent = '▶ Train'; } else { runner.start(); $('#c5-run').textContent = '⏸ Pause'; } };
    $('#c5-reset').onclick = () => { runner.reset(); chart.reset(); chart.draw(); readout.innerHTML = ''; $('#c5-verdict').innerHTML = ''; $('#c5-run').textContent = '▶ Train'; };
    ['#c5-ent', '#c5-temp', '#c5-lr'].forEach(id => { const e = $(id); e.oninput = () => { const v = document.getElementById(e.id + '-val'); if (v) v.textContent = (+e.value).toFixed(id === '#c5-ent' ? 3 : 2); }; });
    chart.draw();
  }

  /* ======================================================================== */
  /* MODULE 06 — GRPO, step by step (gradient-checked)                        */
  /* ======================================================================== */
  function mod06() {
    function run() {
      const seed = +$('#c6-seed').value | 0;
      const gc = RLZ.gradCheck(seed);
      // group table
      let rows = '';
      const rw = gc.rewards, adv = gc.advs;
      for (let i = 0; i < rw.length; i++) {
        rows += `<tr><td>#${i + 1}</td><td>${rw[i].toFixed(0)}</td><td class="${adv[i] >= 0 ? 'pos' : 'neg'}">${adv[i].toFixed(3)}</td></tr>`;
      }
      const mean = rw.reduce((a, x) => a + x, 0) / rw.length;
      $('#c6-group').innerHTML =
        `<div class="dim" style="margin-bottom:6px">Problem: reach <b>${gc.prob.target}</b> from {${gc.prob.nums.join(', ')}}. Sample a group of ${rw.length}, compute rewards, then <b>group-normalize</b>: Aᵢ = (rᵢ − μ)/(σ+ε), μ=${mean.toFixed(3)}.</div>` +
        '<table class="gtab"><thead><tr><th>rollout</th><th>reward</th><th>advantage</th></tr></thead><tbody>' + rows + '</tbody></table>';
      // gradient check table
      let gr = '';
      for (const c of gc.checks) {
        gr += `<tr><td>W1[${c.idx}]</td><td>${c.analytic.toExponential(5)}</td><td>${c.numeric.toExponential(5)}</td><td class="${c.rel < 1e-4 ? 'pos' : 'neg'}">${c.rel.toExponential(2)}</td></tr>`;
      }
      $('#c6-grad').innerHTML =
        '<table class="gtab"><thead><tr><th>param</th><th>autodiff ∂L/∂θ</th><th>finite-diff</th><th>rel. error</th></tr></thead><tbody>' + gr + '</tbody></table>';
      $('#c6-verdict').innerHTML = gc.maxRel < 1e-4
        ? `<span class="ok-txt">✓ Gradient verified — max relative error ${gc.maxRel.toExponential(2)} between hand-derived reverse-mode autodiff and central finite differences. The engine is real.</span>`
        : `<span class="bad-txt">Gradient mismatch: ${gc.maxRel.toExponential(2)}</span>`;
    }
    $('#c6-run').onclick = run;
    run();
  }

  /* ------------------------------- tabs ----------------------------------- */
  function initTabs() {
    const tabs = $$('.tab'), mods = $$('.module');
    tabs.forEach(t => t.onclick = () => {
      tabs.forEach(x => x.classList.remove('active')); t.classList.add('active');
      mods.forEach(m => m.classList.toggle('active', m.id === t.dataset.mod));
      window.scrollTo({ top: 0, behavior: 'smooth' });
      // charts built while hidden had 0-size backing stores; re-measure & redraw
      window.dispatchEvent(new Event('resize'));
    });
  }

  function boot() {
    initTabs();
    mod01(); mod02(); mod03(); mod04(); mod05(); mod06();
    // theme toggle
    const tt = $('#theme-toggle');
    if (tt) tt.onclick = () => {
      const cur = document.documentElement.getAttribute('data-theme');
      const next = cur === 'light' ? 'dark' : (cur === 'dark' ? 'light' : (matchMedia('(prefers-color-scheme: dark)').matches ? 'light' : 'dark'));
      document.documentElement.setAttribute('data-theme', next);
      try { localStorage.setItem('rlz-theme', next); } catch (e) {}
      $$('canvas').forEach(c => { const ev = new Event('resize'); window.dispatchEvent(ev); });
    };
  }
  try { const th = localStorage.getItem('rlz-theme'); if (th) document.documentElement.setAttribute('data-theme', th); } catch (e) {}
  if (document.readyState === 'loading') document.addEventListener('DOMContentLoaded', boot); else boot();
})();
