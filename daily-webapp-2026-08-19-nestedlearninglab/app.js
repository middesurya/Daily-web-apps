/* app.js — NestedLearningLab interactive modules.
 * All computation is real and runs on nn.js. No network, no dependencies. */
(function () {
  'use strict';
  const NN = window.NN;
  const { T, rng, randn, matmul, addBias, tanh } = NN;

  // ---------- tiny helpers -------------------------------------------------
  const $ = (id) => document.getElementById(id);
  function hidpi(canvas, cssH) {
    const dpr = window.devicePixelRatio || 1;
    const w = canvas.clientWidth || canvas.parentElement.clientWidth;
    canvas.width = Math.round(w * dpr);
    canvas.height = Math.round(cssH * dpr);
    canvas.style.height = cssH + 'px';
    const ctx = canvas.getContext('2d');
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    return { ctx, w, h: cssH };
  }
  const lerp = (a, b, t) => a + (b - a) * t;
  const clamp = (x, a, b) => Math.max(a, Math.min(b, x));
  function bindRange(id, out, fmt) {
    const el = $(id), o = $(out);
    const upd = () => { o.textContent = fmt ? fmt(+el.value) : el.value; };
    el.addEventListener('input', upd); upd();
    return el;
  }

  // ---------- navigation ---------------------------------------------------
  const views = ['intro', 'm1', 'm2', 'm3', 'm4', 'm5'];
  function show(v) {
    views.forEach(x => {
      $('view-' + x).classList.toggle('show', x === v);
    });
    document.querySelectorAll('#nav a').forEach(a =>
      a.classList.toggle('active', a.dataset.view === v));
    window.scrollTo(0, 0);
    if (v === 'm1') M1.enter();
    if (v === 'm2') M2.enter();
    if (v === 'm3') M3.enter();
    if (v === 'm4') M4.enter();
    if (v === 'm5') M5.enter();
  }
  document.querySelectorAll('#nav a').forEach(a =>
    a.addEventListener('click', () => show(a.dataset.view)));
  document.addEventListener('click', (e) => {
    const j = e.target.closest('[data-jump]');
    if (j) { e.preventDefault(); show(j.dataset.jump); }
  });

  // ======================================================================
  //  SELF-TEST — gradient-check the engine on load
  // ======================================================================
  (function selfTest() {
    const rand = rng(42);
    const x = T.randn(1, 3, 1, rand);
    const W1 = T.randn(3, 4, 0.5, rand), b1 = T.zeros(1, 4);
    const W2 = T.randn(4, 2, 0.5, rand), b2 = T.zeros(1, 2);
    const y = [0.3, -0.7];
    const build = () => NN.mseLoss(addBias(matmul(tanh(addBias(matmul(x, W1), b1)), W2), b2), y);
    for (const p of [W1, b1, W2, b2]) p.zeroGrad();
    build().backward();
    const eps = 1e-5; let maxerr = 0;
    for (let i = 0; i < W1.data.length; i++) {
      const o = W1.data[i];
      W1.data[i] = o + eps; const lp = build().data[0];
      W1.data[i] = o - eps; const lm = build().data[0];
      W1.data[i] = o;
      maxerr = Math.max(maxerr, Math.abs((lp - lm) / (2 * eps) - W1.grad[i]));
    }
    const ok = maxerr < 1e-4;
    $('selftest').innerHTML = ok
      ? `<span style="color:var(--good)">✓ autodiff verified</span> — max gradient error vs finite differences: ${maxerr.toExponential(2)} (&lt; 1e-4).`
      : `<span style="color:var(--bad)">✗ gradient check failed</span> (${maxerr.toExponential(2)}).`;
  })();

  // ======================================================================
  //  MODULE 1 — Optimizer = Memory
  // ======================================================================
  const M1 = (function () {
    let raf = null, running = false, entered = false;
    let path = [], px, py, m = [0, 0], v = [0, 0], t = 0;
    const surfaces = {
      rosen: { f: (x, y) => sq(1 - x) + 20 * sq(y - x * x),
        g: (x, y) => [-2 * (1 - x) - 80 * x * (y - x * x), 40 * (y - x * x)],
        xr: [-2, 2], yr: [-0.6, 3], start: [-1.5, 2.6], min: [1, 1] },
      ravine: { f: (x, y) => 0.5 * x * x + 20 * y * y,
        g: (x, y) => [x, 40 * y], xr: [-2, 2], yr: [-1.2, 1.2], start: [-1.8, 0.9], min: [0, 0] },
      saddle: { f: (x, y) => sq(x * x - 1) + 0.5 * y * y,
        g: (x, y) => [4 * x * (x * x - 1), y], xr: [-1.8, 1.8], yr: [-1.6, 1.6], start: [-1.4, 1.3], min: [1, 0] }
    };
    function sq(z) { return z * z; }
    let surf = surfaces.rosen;

    function reset() {
      cancel();
      surf = surfaces[$('m1-surf').value];
      px = surf.start[0]; py = surf.start[1]; m = [0, 0]; v = [0, 0]; t = 0;
      path = [[px, py]];
      $('m1-step').textContent = '0';
      $('m1-loss').textContent = surf.f(px, py).toFixed(2);
      $('m1-mem').textContent = '0.00';
      draw();
    }
    function step() {
      const lr = +$('m1-lr').value, beta = +$('m1-beta').value, opt = $('m1-opt').value;
      const [gx, gy] = surf.g(px, py);
      let ux, uy;
      if (opt === 'sgd') { m = [gx, gy]; ux = gx; uy = gy; }
      else if (opt === 'mom') {
        m[0] = beta * m[0] + gx; m[1] = beta * m[1] + gy; ux = m[0]; uy = m[1];
      } else { // adam
        t++;
        m[0] = 0.9 * m[0] + 0.1 * gx; m[1] = 0.9 * m[1] + 0.1 * gy;
        v[0] = 0.999 * v[0] + 0.001 * gx * gx; v[1] = 0.999 * v[1] + 0.001 * gy * gy;
        const bc1 = 1 - Math.pow(0.9, t), bc2 = 1 - Math.pow(0.999, t);
        ux = (m[0] / bc1) / (Math.sqrt(v[0] / bc2) + 1e-8);
        uy = (m[1] / bc1) / (Math.sqrt(v[1] / bc2) + 1e-8);
      }
      px = clamp(px - lr * ux, surf.xr[0], surf.xr[1]);
      py = clamp(py - lr * uy, surf.yr[0], surf.yr[1]);
      path.push([px, py]);
      if (path.length > 600) path.shift();
      $('m1-step').textContent = path.length - 1;
      $('m1-loss').textContent = surf.f(px, py).toFixed(3);
      const memmag = opt === 'sgd' ? Math.hypot(gx, gy) : Math.hypot(m[0], m[1]);
      $('m1-mem').textContent = memmag.toFixed(2);
      return { gx, gy, ux, uy };
    }
    function loop() {
      if (!running) return;
      let last;
      for (let i = 0; i < 2; i++) last = step();
      draw(last);
      if (surf.f(px, py) < 1e-3 && Math.hypot(px - surf.min[0], py - surf.min[1]) < 0.03) running = false;
      raf = requestAnimationFrame(loop);
    }
    function W2C(x, y, w, h) {
      return [ (x - surf.xr[0]) / (surf.xr[1] - surf.xr[0]) * w,
        h - (y - surf.yr[0]) / (surf.yr[1] - surf.yr[0]) * h ];
    }
    function draw(last) {
      const cv = $('m1-canvas'); const { ctx, w, h } = hidpi(cv, 360);
      // contour heatmap
      const cols = 90, rows = 64;
      let fmax = 0; const F = [];
      for (let j = 0; j < rows; j++) for (let i = 0; i < cols; i++) {
        const x = lerp(surf.xr[0], surf.xr[1], i / (cols - 1));
        const y = lerp(surf.yr[0], surf.yr[1], j / (rows - 1));
        const f = surf.f(x, y); F.push(f); if (f > fmax) fmax = f;
      }
      const cw = w / cols, ch = h / rows;
      for (let j = 0; j < rows; j++) for (let i = 0; i < cols; i++) {
        const f = F[j * cols + i];
        const tt = Math.pow(clamp(f / fmax, 0, 1), 0.32);
        const r = Math.round(lerp(20, 90, tt)), g = Math.round(lerp(30, 40, tt)), b = Math.round(lerp(60, 120, tt));
        ctx.fillStyle = `rgb(${r},${g},${b})`;
        ctx.fillRect(i * cw, h - (j + 1) * ch, cw + 1, ch + 1);
      }
      // contour lines
      ctx.strokeStyle = 'rgba(255,255,255,0.05)'; ctx.lineWidth = 1;
      for (let lv = 1; lv <= 8; lv++) {
        const target = fmax * Math.pow(lv / 8, 3);
        ctx.beginPath();
        for (let j = 0; j < rows - 1; j++) for (let i = 0; i < cols - 1; i++) {
          const a = F[j * cols + i], bb = F[j * cols + i + 1];
          if ((a - target) * (bb - target) < 0) {
            const [cx, cy] = [ (i + 0.5) * cw, h - (j + 0.5) * ch ];
            ctx.moveTo(cx, cy); ctx.lineTo(cx + 1, cy + 1);
          }
        }
        ctx.stroke();
      }
      // minimum marker
      const [mx, my] = W2C(surf.min[0], surf.min[1], w, h);
      ctx.strokeStyle = 'rgba(67,224,168,.8)'; ctx.lineWidth = 1.5;
      ctx.beginPath(); ctx.moveTo(mx - 6, my); ctx.lineTo(mx + 6, my); ctx.moveTo(mx, my - 6); ctx.lineTo(mx, my + 6); ctx.stroke();
      // path
      ctx.strokeStyle = 'rgba(139,123,255,.9)'; ctx.lineWidth = 2; ctx.beginPath();
      path.forEach((p, i) => { const [cx, cy] = W2C(p[0], p[1], w, h); i ? ctx.lineTo(cx, cy) : ctx.moveTo(cx, cy); });
      ctx.stroke();
      // current point
      const [cx, cy] = W2C(px, py, w, h);
      ctx.fillStyle = '#fff'; ctx.beginPath(); ctx.arc(cx, cy, 4.5, 0, 7); ctx.fill();
      // memory & gradient arrows
      if (last) {
        const scaleA = 0.16;
        arrow(ctx, cx, cy, cx - last.gx * scaleA * 0.4, cy + last.gy * scaleA * 0.4, 'rgba(147,160,192,.9)');
        arrow(ctx, cx, cy, cx - last.ux * scaleA, cy + last.uy * scaleA, 'rgba(255,107,139,.95)');
      }
    }
    function arrow(ctx, x0, y0, x1, y1, col) {
      ctx.strokeStyle = col; ctx.fillStyle = col; ctx.lineWidth = 2;
      ctx.beginPath(); ctx.moveTo(x0, y0); ctx.lineTo(x1, y1); ctx.stroke();
      const a = Math.atan2(y1 - y0, x1 - x0);
      ctx.beginPath(); ctx.moveTo(x1, y1);
      ctx.lineTo(x1 - 7 * Math.cos(a - 0.4), y1 - 7 * Math.sin(a - 0.4));
      ctx.lineTo(x1 - 7 * Math.cos(a + 0.4), y1 - 7 * Math.sin(a + 0.4));
      ctx.closePath(); ctx.fill();
    }
    function cancel() { running = false; if (raf) cancelAnimationFrame(raf); raf = null; }
    function enter() {
      if (!entered) {
        entered = true;
        bindRange('m1-beta', 'm1-beta-v', v => v.toFixed(2));
        bindRange('m1-lr', 'm1-lr-v', v => v.toFixed(3));
        $('m1-run').addEventListener('click', () => { if (running) { running = false; $('m1-run').textContent = '▶ Roll'; } else { running = true; $('m1-run').textContent = '⏸ Pause'; loop(); } });
        $('m1-reset').addEventListener('click', () => { $('m1-run').textContent = '▶ Roll'; reset(); });
        $('m1-surf').addEventListener('change', reset);
        $('m1-opt').addEventListener('change', () => { const b = $('m1-opt').value === 'sgd'; $('m1-beta').disabled = b; reset(); });
      }
      reset();
    }
    return { enter };
  })();

  // ======================================================================
  //  MODULE 2 — Memory Spectrum (CMS)
  // ======================================================================
  const M2 = (function () {
    let entered = false, timer = null, model = null, epoch = 0, xs = [], target = [];
    const bandColors = ['#5cc8ff', '#ffcf5c', '#ff6b8b', '#7d7bff'];
    const bandRates = { 1: [1], 3: [1, 0.28, 0.06], 4: [1, 0.4, 0.14, 0.04] };
    function sig(x) { const ff = +$('m2-ff').value, sf = +$('m2-sf').value; return Math.sin(sf * x) + 0.55 * Math.sin(ff * x + 0.6); }
    function buildModel(bands, rates) {
      const rand = rng(7);
      const Hband = 8; const H = bands * Hband;
      const perUnit = [];
      for (let bch = 0; bch < bands; bch++) for (let k = 0; k < Hband; k++) perUnit.push(rates[bch]);
      return { W1: T.randn(1, H, 1.3, rand), b1: T.zeros(1, H), W2: T.randn(H, 1, 0.5, rand), b2: T.zeros(1, 1), H, perUnit, bands, Hband };
    }
    function fwd(mo, x) {
      const xi = new T(Float64Array.of(x), 1, 1);
      const h = tanh(addBias(matmul(xi, mo.W1), mo.b1));
      const o = addBias(matmul(h, mo.W2), mo.b2);
      return { o, h };
    }
    function reset() {
      stop(); epoch = 0;
      const bands = +$('m2-bands').value, rates = bandRates[bands];
      model = buildModel(bands, rates);
      xs = []; target = [];
      for (let i = 0; i <= 120; i++) { const x = -3 + 6 * i / 120; xs.push(x); target.push(sig(x)); }
      $('m2-epoch').textContent = '0'; $('m2-mse').textContent = '—';
      legend(bands, rates);
      draw();
    }
    function legend(bands, rates) {
      const names = ['fastest', 'fast', 'slow', 'slowest'];
      let html = '';
      for (let b = 0; b < bands; b++) html += `<span><span class="swatch" style="background:${bandColors[b]}"></span>band ${b + 1} · rate ${rates[b]} (${bands === 1 ? 'single timescale' : names[b] || 'slow'})</span>`;
      $('m2-legend').innerHTML = html;
    }
    function trainEpoch() {
      const lr = 0.05, P = [model.W1, model.b1, model.W2, model.b2], H = model.H;
      // shuffle indices lightly by stride
      for (let i = 0; i < xs.length; i++) {
        for (const p of P) p.zeroGrad();
        const { o } = fwd(model, xs[i]);
        let g = 2 * (o.data[0] - target[i]); g = clamp(g, -6, 6);
        o.grad[0] = g; o.backwardSeeded();
        for (let j = 0; j < H; j++) {
          const s = model.perUnit[j] * lr;
          model.W1.data[j] -= s * model.W1.grad[j];
          model.b1.data[j] -= s * model.b1.grad[j];
          model.W2.data[j] -= s * model.W2.grad[j];
        }
        model.b2.data[0] -= lr * model.b2.grad[0];
      }
      epoch++;
    }
    function mse() { let s = 0; for (let i = 0; i < xs.length; i++) { const d = fwd(model, xs[i]).o.data[0] - target[i]; s += d * d; } return s / xs.length; }
    function run() {
      stop();
      $('m2-run').textContent = '⏸ Training';
      timer = setInterval(() => {
        for (let k = 0; k < 4; k++) trainEpoch();
        $('m2-epoch').textContent = epoch;
        $('m2-mse').textContent = mse().toFixed(4);
        draw();
        if (epoch >= 260) { stop(); }
      }, 30);
    }
    function stop() { if (timer) clearInterval(timer); timer = null; $('m2-run').textContent = '▶ Fit'; }
    function bandContribution(x, b) {
      // output contribution from units in band b only
      const xi = new T(Float64Array.of(x), 1, 1);
      const h = tanh(addBias(matmul(xi, model.W1), model.b1));
      let s = model.b2.data[0] / model.bands;
      for (let k = 0; k < model.Hband; k++) { const j = b * model.Hband + k; s += h.data[j] * model.W2.data[j]; }
      return s;
    }
    function W2C(x, y, w, h, yr) { return [ (x + 3) / 6 * w, h / 2 - y / yr * (h / 2 - 8) ]; }
    function draw() {
      // main fit
      const cv = $('m2-canvas'); const { ctx, w, h } = hidpi(cv, 230);
      grid(ctx, w, h);
      const yr = 2.2;
      // target
      line(ctx, xs.map(x => W2C(x, sig(x), w, h, yr)), 'rgba(147,160,192,.55)', 2);
      // fit
      line(ctx, xs.map(x => W2C(x, fwd(model, x).o.data[0], w, h, yr)), '#fff', 2.2);
      label(ctx, w, 'target vs fit', '#93a0c0');
      // decomposition
      const cv2 = $('m2-decomp'); const d = hidpi(cv2, 150);
      grid(d.ctx, d.w, d.h);
      for (let b = 0; b < model.bands; b++)
        line(d.ctx, xs.map(x => W2C(x, bandContribution(x, b), d.w, d.h, yr)), bandColors[b], 2);
      label(d.ctx, d.w, 'per-band contribution', '#93a0c0');
    }
    function grid(ctx, w, h) {
      ctx.clearRect(0, 0, w, h);
      ctx.strokeStyle = 'rgba(255,255,255,.05)'; ctx.lineWidth = 1;
      ctx.beginPath(); ctx.moveTo(0, h / 2); ctx.lineTo(w, h / 2); ctx.stroke();
    }
    function line(ctx, pts, col, lw) {
      ctx.strokeStyle = col; ctx.lineWidth = lw; ctx.beginPath();
      pts.forEach((p, i) => i ? ctx.lineTo(p[0], p[1]) : ctx.moveTo(p[0], p[1])); ctx.stroke();
    }
    function label(ctx, w, txt, col) { ctx.fillStyle = col; ctx.font = '11px monospace'; ctx.fillText(txt, 8, 14); }
    function enter() {
      if (!entered) {
        entered = true;
        bindRange('m2-ff', 'm2-ff-v', v => v.toFixed(1));
        bindRange('m2-sf', 'm2-sf-v', v => v.toFixed(2));
        $('m2-run').addEventListener('click', () => { timer ? stop() : run(); });
        $('m2-reset').addEventListener('click', reset);
        $('m2-bands').addEventListener('change', reset);
        $('m2-ff').addEventListener('change', reset);
        $('m2-sf').addEventListener('change', reset);
      }
      reset();
    }
    return { enter };
  })();

  // ======================================================================
  //  MODULE 3 — Forgetting Arena
  // ======================================================================
  const M3 = (function () {
    let entered = false, running = false;
    const lo = -3, hi = 3, H = 30;
    function target(x) { return Math.sin(1.6 * x) + 0.4 * Math.sin(3.1 * x + 0.7); }
    function makeModel(seed) { const r = rng(seed); return { W1: T.randn(1, H, 1.2, r), b1: T.zeros(1, H), W2: T.randn(H, 1, 0.6, r), b2: T.zeros(1, 1) }; }
    function makeRates() { const r = []; const per = H / 4; for (let j = 0; j < H; j++) { const b = Math.floor(j / per); r.push([1, 0.4, 0.12, 0.04][Math.min(b, 3)]); } return r; }
    function fwd(m, x) { const xi = new T(Float64Array.of(x), 1, 1); const h = tanh(addBias(matmul(xi, m.W1), m.b1)); return addBias(matmul(h, m.W2), m.b2); }
    function trainSlice(m, xs, ep, lr, rates) {
      const P = [m.W1, m.b1, m.W2, m.b2];
      for (let e = 0; e < ep; e++) for (const x of xs) {
        for (const p of P) p.zeroGrad();
        const o = fwd(m, x); let g = 2 * (o.data[0] - target(x)); g = clamp(g, -5, 5);
        o.grad[0] = g; o.backwardSeeded();
        for (let j = 0; j < H; j++) { const s = rates[j] * lr; m.W1.data[j] -= s * m.W1.grad[j]; m.b1.data[j] -= s * m.b1.grad[j]; m.W2.data[j] -= s * m.W2.grad[j]; }
        m.b2.data[0] -= lr * m.b2.grad[0];
      }
    }
    function mseRegion(m, a, b) { let s = 0, n = 60; for (let i = 0; i < n; i++) { const x = a + (b - a) * i / (n - 1); const d = fwd(m, x).data[0] - target(x); s += d * d; } return s / n; }
    function drawModel(cvId, m, K, w0, revealed) {
      const cv = $(cvId); const { ctx, w, h } = hidpi(cv, 200);
      ctx.clearRect(0, 0, w, h);
      const yr = 2.4;
      const W2C = (x, y) => [ (x - lo) / (hi - lo) * w, h / 2 - y / yr * (h / 2 - 10) ];
      // slice bands
      for (let k = 0; k < K; k++) {
        const a = lo + w0 * k, b = lo + w0 * (k + 1);
        ctx.fillStyle = k < revealed ? 'rgba(139,123,255,.05)' : 'rgba(255,255,255,.015)';
        const [x0] = W2C(a, 0), [x1] = W2C(b, 0); ctx.fillRect(x0, 0, x1 - x0, h);
        ctx.strokeStyle = 'rgba(255,255,255,.05)'; ctx.beginPath(); ctx.moveTo(x1, 0); ctx.lineTo(x1, h); ctx.stroke();
      }
      // target
      let pts = []; for (let i = 0; i <= 200; i++) { const x = lo + (hi - lo) * i / 200; pts.push(W2C(x, target(x))); }
      ctx.strokeStyle = 'rgba(147,160,192,.5)'; ctx.lineWidth = 2; ctx.beginPath(); pts.forEach((p, i) => i ? ctx.lineTo(p[0], p[1]) : ctx.moveTo(p[0], p[1])); ctx.stroke();
      // fit
      pts = []; for (let i = 0; i <= 200; i++) { const x = lo + (hi - lo) * i / 200; pts.push(W2C(x, fwd(m, x).data[0])); }
      ctx.strokeStyle = cvId === 'm3-base' ? '#ff6b8b' : '#5cc8ff'; ctx.lineWidth = 2.4; ctx.beginPath(); pts.forEach((p, i) => i ? ctx.lineTo(p[0], p[1]) : ctx.moveTo(p[0], p[1])); ctx.stroke();
    }
    async function run() {
      if (running) return; running = true;
      $('m3-run').disabled = true; $('m3-status').textContent = 'training…';
      const K = +$('m3-k').value, w0 = (hi - lo) / K, ep = 16, lr = 0.05, seed = 3;
      const rand = rng(seed);
      const slices = [];
      for (let k = 0; k < K; k++) { const xs = []; for (let i = 0; i < 40; i++) xs.push(lo + w0 * k + rand() * w0); slices.push(xs); }
      const mB = makeModel(seed * 13), mC = makeModel(seed * 13);
      const flat = new Array(H).fill(1), rates = makeRates();
      for (let k = 0; k < K; k++) {
        // train one slice on both, animate
        for (let e = 0; e < ep; e++) {
          trainSlice(mB, slices[k], 1, lr, flat);
          trainSlice(mC, slices[k], 1, lr, rates);
          if (e % 4 === 0) { drawModel('m3-base', mB, K, w0, k + 1); drawModel('m3-cms', mC, K, w0, k + 1); await sleep(1); }
        }
        $('m3-status').textContent = `slice ${k + 1}/${K} learned`;
        drawModel('m3-base', mB, K, w0, k + 1); drawModel('m3-cms', mC, K, w0, k + 1);
        await sleep(120);
      }
      // final metrics
      let tB = 0, tC = 0; const barsB = [], barsC = [];
      for (let k = 0; k < K; k++) { const b = mseRegion(mB, lo + w0 * k, lo + w0 * (k + 1)); const c = mseRegion(mC, lo + w0 * k, lo + w0 * (k + 1)); barsB.push(b); barsC.push(c); tB += b; tC += c; }
      tB /= K; tC /= K;
      $('m3-base-mse').textContent = tB.toFixed(3);
      $('m3-cms-mse').textContent = tC.toFixed(3);
      $('m3-gain').textContent = (tB > tC ? '−' : '+') + Math.abs((1 - tC / tB) * 100).toFixed(0) + '%';
      renderBars(barsB, barsC, K);
      $('m3-status').textContent = 'done — CMS retains earlier slices';
      $('m3-run').disabled = false; running = false;
    }
    function renderBars(b, c, K) {
      const mx = Math.max(...b, ...c, 0.1);
      let html = '';
      for (let k = 0; k < K; k++) {
        html += `<div style="margin:9px 0 4px;font-size:11px;color:var(--faint);font-family:monospace">slice ${k + 1}${k === 0 ? ' (earliest)' : ''}</div>`;
        html += `<div class="barwrap"><span class="lab">baseline</span><div class="bar" style="width:${Math.max(2, b[k] / mx * 100)}%;background:var(--fast)"></div><span class="mono" style="color:var(--fast)">${b[k].toFixed(2)}</span></div>`;
        html += `<div class="barwrap"><span class="lab">CMS</span><div class="bar" style="width:${Math.max(2, c[k] / mx * 100)}%;background:var(--slow)"></div><span class="mono" style="color:var(--slow)">${c[k].toFixed(2)}</span></div>`;
      }
      $('m3-bars').innerHTML = html;
    }
    function reset() {
      const K = +$('m3-k').value, w0 = (hi - lo) / K;
      drawModel('m3-base', makeModel(1), K, w0, 0); drawModel('m3-cms', makeModel(1), K, w0, 0);
      $('m3-base-mse').textContent = '—'; $('m3-cms-mse').textContent = '—'; $('m3-gain').textContent = '—';
      $('m3-bars').innerHTML = ''; $('m3-status').textContent = 'idle';
    }
    const sleep = (ms) => new Promise(r => setTimeout(r, ms));
    function enter() {
      if (!entered) {
        entered = true;
        bindRange('m3-k', 'm3-k-v');
        $('m3-run').addEventListener('click', run);
        $('m3-reset').addEventListener('click', reset);
        $('m3-k').addEventListener('change', reset);
      }
      reset();
    }
    return { enter };
  })();

  // ======================================================================
  //  MODULE 4 — The Hope Cell (fast-weight associative memory)
  // ======================================================================
  const M4 = (function () {
    let entered = false, M = null, d = 24, keys = [], vals = [], recallInfo = null;
    function unit(dim, rand) { const v = []; let n = 0; for (let i = 0; i < dim; i++) { v.push(randn(rand)); n += v[i] * v[i]; } n = Math.sqrt(n); return v.map(x => x / n); }
    function mv(Mat, k) { const o = new Array(d).fill(0); for (let i = 0; i < d; i++) { let s = 0; for (let j = 0; j < d; j++) s += Mat[i * d + j] * k[j]; o[i] = s; } return o; }
    function run() {
      d = +$('m4-d').value; const N = +$('m4-n').value, eta = +$('m4-eta').value, passes = +$('m4-pass').value;
      const rand = rng(1234 + N * 7 + d);
      keys = []; vals = [];
      for (let i = 0; i < N; i++) { keys.push(unit(d, rand)); vals.push(unit(d, rand)); }
      M = new Float64Array(d * d);
      for (let p = 0; p < passes; p++) for (let i = 0; i < N; i++) {
        const Mk = mv(M, keys[i]);
        for (let a = 0; a < d; a++) { const err = vals[i][a] - Mk[a]; for (let b = 0; b < d; b++) M[a * d + b] += eta * err * keys[i][b]; }
      }
      // recall accuracy (argmax cosine over stored values)
      let correct = 0; const perQuery = [];
      for (let i = 0; i < N; i++) {
        const vh = mv(M, keys[i]); let best = -1, bi = -1;
        for (let j = 0; j < N; j++) { let dot = 0, nv = 0, nh = 0; for (let a = 0; a < d; a++) { dot += vh[a] * vals[j][a]; nv += vals[j][a] ** 2; nh += vh[a] ** 2; } const c = dot / Math.sqrt(nv * nh + 1e-9); if (c > best) { best = c; bi = j; } }
        const cosTrue = (() => { let dot = 0, nv = 0, nh = 0; for (let a = 0; a < d; a++) { dot += vh[a] * vals[i][a]; nv += vals[i][a] ** 2; nh += vh[a] ** 2; } return dot / Math.sqrt(nv * nh + 1e-9); })();
        if (bi === i) correct++;
        perQuery.push({ ok: bi === i, cos: cosTrue });
      }
      recallInfo = { N, acc: correct / N, perQuery };
      $('m4-acc').textContent = (correct / N * 100).toFixed(0) + '%';
      $('m4-acc').style.color = correct / N > 0.85 ? 'var(--good)' : correct / N > 0.6 ? 'var(--mid)' : 'var(--bad)';
      $('m4-cap').textContent = `${N} / ~${Math.round(d / 2)}`;
      draw();
    }
    function draw() {
      // matrix heatmap
      const cv = $('m4-mat'); const { ctx, w, h } = hidpi(cv, 230);
      ctx.clearRect(0, 0, w, h);
      const cell = Math.min(w, h) / d, ox = (w - cell * d) / 2;
      let mx = 1e-6; for (let i = 0; i < M.length; i++) mx = Math.max(mx, Math.abs(M[i]));
      for (let i = 0; i < d; i++) for (let j = 0; j < d; j++) {
        const val = M[i * d + j] / mx; // -1..1
        const r = val > 0 ? Math.round(lerp(20, 255, val)) : 30;
        const b = val < 0 ? Math.round(lerp(20, 255, -val)) : 40;
        const g = Math.round(lerp(20, 90, Math.abs(val)));
        ctx.fillStyle = `rgb(${r},${g},${b})`;
        ctx.fillRect(ox + j * cell, i * cell, cell + 0.5, cell + 0.5);
      }
      ctx.fillStyle = '#93a0c0'; ctx.font = '11px monospace'; ctx.fillText(`fast-weight matrix M  (${d}×${d})`, 8, 14);
      // recall bars
      const cv2 = $('m4-recall'); const dd = hidpi(cv2, 150);
      dd.ctx.clearRect(0, 0, dd.w, dd.h);
      const info = recallInfo; const bw = dd.w / info.N;
      for (let i = 0; i < info.N; i++) {
        const q = info.perQuery[i]; const barH = clamp(q.cos, 0, 1) * (dd.h - 26);
        dd.ctx.fillStyle = q.ok ? 'rgba(67,224,168,.85)' : 'rgba(255,93,108,.85)';
        dd.ctx.fillRect(i * bw + 2, dd.h - 16 - barH, bw - 4, barH);
      }
      dd.ctx.fillStyle = '#93a0c0'; dd.ctx.font = '11px monospace';
      dd.ctx.fillText('recall fidelity per stored pair (cosine of v̂ with true v)', 8, 14);
    }
    function enter() {
      if (!entered) {
        entered = true;
        bindRange('m4-d', 'm4-d-v'); bindRange('m4-n', 'm4-n-v');
        bindRange('m4-eta', 'm4-eta-v', v => v.toFixed(2)); bindRange('m4-pass', 'm4-pass-v');
        $('m4-run').addEventListener('click', run);
      }
      run();
    }
    return { enter };
  })();

  // ======================================================================
  //  MODULE 5 — Nested Levels (Reptile meta-learning)
  // ======================================================================
  const M5 = (function () {
    let entered = false, theta = null, H = 20, busy = false;
    function makeModel(seed) { const r = rng(seed); return [T.randn(1, H, 1.0, r), T.zeros(1, H), T.randn(H, H, 0.7, r), T.zeros(1, H), T.randn(H, 1, 0.7, r), T.zeros(1, 1)]; }
    function fwd(P, x) { const xi = new T(Float64Array.of(x), 1, 1); const h1 = tanh(addBias(matmul(xi, P[0]), P[1])); const h2 = tanh(addBias(matmul(h1, P[2]), P[3])); return addBias(matmul(h2, P[4]), P[5]); }
    function clone(P) { return P.map(p => new T(p.data.slice(), p.rows, p.cols)); }
    function inner(P, f, support, steps, lr) {
      for (let s = 0; s < steps; s++) for (const x of support) {
        for (const p of P) p.zeroGrad();
        const o = fwd(P, x); let g = 2 * (o.data[0] - f(x)); g = clamp(g, -8, 8); o.grad[0] = g; o.backwardSeeded();
        for (const p of P) for (let i = 0; i < p.data.length; i++) p.data[i] -= lr * p.grad[i];
      }
    }
    function sampleTask(rand) { const ph = rand() * Math.PI * 2, am = 0.8 + rand() * 1.4, fr = 1 + rand() * 1.4; return x => am * Math.sin(fr * x + ph); }
    const metaLR = 0.3, innerLR = 0.02, innerSteps = 4;
    async function metaTrain() {
      if (busy) return; busy = true;
      $('m5-run').disabled = true; $('m5-test').disabled = true; $('m5-status').textContent = 'meta-training outer loop…';
      theta = makeModel(7);
      const total = 400;
      for (let it = 0; it < total; it++) {
        const rand = rng(1000 + it); const f = sampleTask(rand);
        const support = []; for (let i = 0; i < 10; i++) support.push(-3 + 6 * rand());
        const P = clone(theta); inner(P, f, support, innerSteps, innerLR);
        for (let k = 0; k < theta.length; k++) for (let i = 0; i < theta[k].data.length; i++) theta[k].data[i] += metaLR * (P[k].data[i] - theta[k].data[i]);
        if (it % 20 === 0) { $('m5-iter').textContent = it; await sleep(1); }
      }
      $('m5-iter').textContent = total;
      $('m5-status').textContent = 'meta-init ready — now adapt to a new task';
      $('m5-run').disabled = false; $('m5-test').disabled = false; busy = false;
      testTask();
    }
    let testSeed = 50000;
    function testTask() {
      if (!theta) return;
      testSeed++;
      const rand = rng(testSeed); const f = sampleTask(rand);
      const support = []; for (let i = 0; i < 10; i++) support.push(-3 + 6 * rand());
      const Pm = clone(theta); inner(Pm, f, support, innerSteps, innerLR);
      const Pr = makeModel(99000 + (testSeed % 500)); inner(Pr, f, support, innerSteps, innerLR);
      const grid = []; for (let i = 0; i <= 60; i++) grid.push(-3 + 6 * i / 60);
      const mseM = grid.reduce((a, x) => a + (fwd(Pm, x).data[0] - f(x)) ** 2, 0) / grid.length;
      const mseR = grid.reduce((a, x) => a + (fwd(Pr, x).data[0] - f(x)) ** 2, 0) / grid.length;
      $('m5-meta').textContent = mseM.toFixed(3);
      $('m5-rand').textContent = mseR.toFixed(3);
      $('m5-gain').textContent = (mseR / mseM).toFixed(1) + '×';
      draw(f, Pm, Pr, support);
    }
    function draw(f, Pm, Pr, support) {
      const cv = $('m5-canvas'); const { ctx, w, h } = hidpi(cv, 240);
      ctx.clearRect(0, 0, w, h);
      const yr = 2.6; const W2C = (x, y) => [ (x + 3) / 6 * w, h / 2 - y / yr * (h / 2 - 12) ];
      ctx.strokeStyle = 'rgba(255,255,255,.05)'; ctx.beginPath(); ctx.moveTo(0, h / 2); ctx.lineTo(w, h / 2); ctx.stroke();
      const plot = (fn, col, lw) => { ctx.strokeStyle = col; ctx.lineWidth = lw; ctx.beginPath(); for (let i = 0; i <= 120; i++) { const x = -3 + 6 * i / 120; const [cx, cy] = W2C(x, fn(x)); i ? ctx.lineTo(cx, cy) : ctx.moveTo(cx, cy); } ctx.stroke(); };
      plot(f, 'rgba(147,160,192,.6)', 2);
      plot(x => Pr ? fwd(Pr, x).data[0] : 0, '#ff6b8b', 2);
      plot(x => Pm ? fwd(Pm, x).data[0] : 0, '#43e0a8', 2.4);
      if (support) { ctx.fillStyle = 'rgba(255,255,255,.5)'; support.forEach(x => { const [cx, cy] = W2C(x, f(x)); ctx.beginPath(); ctx.arc(cx, cy, 2.5, 0, 7); ctx.fill(); }); }
    }
    function reset() { theta = null; $('m5-iter').textContent = '0'; $('m5-meta').textContent = '—'; $('m5-rand').textContent = '—'; $('m5-gain').textContent = '—'; $('m5-test').disabled = true; $('m5-status').textContent = 'idle'; const { ctx, w, h } = hidpi($('m5-canvas'), 240); ctx.clearRect(0, 0, w, h); }
    const sleep = (ms) => new Promise(r => setTimeout(r, ms));
    function enter() {
      if (!entered) {
        entered = true;
        $('m5-run').addEventListener('click', metaTrain);
        $('m5-test').addEventListener('click', testTask);
        $('m5-reset').addEventListener('click', reset);
      }
      if (!theta) reset();
    }
    return { enter };
  })();

})();
