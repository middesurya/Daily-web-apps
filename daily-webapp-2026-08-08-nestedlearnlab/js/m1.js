/* Module 1 — Optimizers are associative memories.
   Four optimizers descend a real 2D loss surface live. */
window.initM1 = function () {
  "use strict";
  const NL = window.NL, ui = NL.ui;

  const surfaces = {
    rosenbrock: {
      name: "Rosenbrock valley", xr: [-2, 2], yr: [-1, 3], min: [1, 1], start: [-1.5, 2.4],
      f: (x, y) => (1 - x) * (1 - x) + 20 * (y - x * x) * (y - x * x),
      g: (x, y) => [-2 * (1 - x) - 80 * x * (y - x * x), 40 * (y - x * x)]
    },
    illquad: {
      name: "Ill-conditioned ravine", xr: [-2.4, 2.4], yr: [-2.4, 2.4], min: [1, 1], start: [-1.8, -1.6],
      f: function (x, y) { const t = 0.6, c = Math.cos(t), s = Math.sin(t); const dx = x - 1, dy = y - 1; const u = c * dx - s * dy, v = s * dx + c * dy; return 0.5 * (60 * u * u + 1.0 * v * v); },
      g: function (x, y) { const t = 0.6, c = Math.cos(t), s = Math.sin(t); const dx = x - 1, dy = y - 1; const u = c * dx - s * dy, v = s * dx + c * dy; const gu = 60 * u, gv = 1.0 * v; return [c * gu + s * gv, -s * gu + c * gv]; }
    },
    rastrigin: {
      name: "Rugged multi-basin", xr: [-2.2, 2.2], yr: [-2.2, 2.2], min: [0, 0], start: [1.75, 1.7],
      f: (x, y) => 6 + (x * x - 3 * Math.cos(2 * Math.PI * x)) + (y * y - 3 * Math.cos(2 * Math.PI * y)),
      g: (x, y) => [2 * x + 6 * Math.PI * Math.sin(2 * Math.PI * x), 2 * y + 6 * Math.PI * Math.sin(2 * Math.PI * y)]
    }
  };

  const OPTS = [
    { key: "gd", name: "SGD (no memory)", color: "#e2657a", mu: 0 },
    { key: "mom", name: "Momentum", color: "#e2b04a", mu: 0.9 },
    { key: "adam", name: "Adam", color: "#7c9cff" },
    { key: "deep", name: "Deep-memory (nested)", color: "#39d0d8", mu1: 0.85, mu2: 0.97 }
  ];

  const cont = document.getElementById("m1c");
  cont.innerHTML = ""; delete cont._btnrow;
  const surfSel = ui.select(cont, { label: "Loss surface", options: [["rosenbrock", "Rosenbrock valley"], ["illquad", "Ill-conditioned ravine"], ["rastrigin", "Rugged multi-basin"]], value: "rosenbrock", onchange: reset });
  const lrS = ui.slider(cont, { label: "Learning rate", min: 0.0005, max: 0.02, step: 0.0005, value: 0.004, fmt: v => v.toFixed(4), oninput: reset });
  const memSel = ui.select(cont, { label: "Inspect memory of", options: OPTS.map(o => [o.key, o.name]), value: "deep", onchange: drawMem });
  const btnRun = ui.button(cont, { text: "▶ Run", primary: true, rowLabel: "Simulate", onclick: toggle });
  ui.button(cont, { text: "Step ×20", onclick: () => { for (let i = 0; i < 20; i++) step(); draw(); } });
  ui.button(cont, { text: "Reset", onclick: reset });

  const pSurf = new NL.Plot(document.getElementById("m1_surface"));
  const pLoss = new NL.Plot(document.getElementById("m1_loss"));
  const memCv = document.getElementById("m1_mem");
  const surfcap = document.getElementById("m1_surfcap");
  const memcap = document.getElementById("m1_memcap");
  const note = document.getElementById("m1_note");

  let S = null, running = false, raf = 0;

  function newState() {
    const surf = surfaces[surfSel.value()];
    const st = { surf: surf, t: 0, opt: {}, traj: {}, loss: {} };
    OPTS.forEach(function (o) {
      st.opt[o.key] = { p: surf.start.slice(), v: [0, 0], v1: [0, 0], v2: [0, 0], m: [0, 0], s2: [0, 0] };
      st.traj[o.key] = [surf.start.slice()];
      st.loss[o.key] = [surf.f(surf.start[0], surf.start[1])];
    });
    return st;
  }

  function step() {
    if (!S) return;
    const surf = S.surf, lr = lrS.value(); S.t++;
    const b1 = 0.9, b2 = 0.999, eps = 1e-8;
    OPTS.forEach(function (o) {
      const s = S.opt[o.key]; const g = surf.g(s.p[0], s.p[1]);
      let stp = [0, 0];
      if (o.key === "gd") { stp = [-lr * g[0], -lr * g[1]]; }
      else if (o.key === "mom") { for (let d = 0; d < 2; d++) { s.v[d] = o.mu * s.v[d] - lr * g[d]; stp[d] = s.v[d]; } }
      else if (o.key === "adam") {
        for (let d = 0; d < 2; d++) {
          s.m[d] = b1 * s.m[d] + (1 - b1) * g[d];
          s.s2[d] = b2 * s.s2[d] + (1 - b2) * g[d] * g[d];
          const mh = s.m[d] / (1 - Math.pow(b1, S.t));
          const sh = s.s2[d] / (1 - Math.pow(b2, S.t));
          stp[d] = -lr * 3 * mh / (Math.sqrt(sh) + eps);
        }
      } else if (o.key === "deep") {
        // nested momenta at two frequencies + adaptive precond = "deep memory optimizer"
        for (let d = 0; d < 2; d++) {
          s.v1[d] = o.mu1 * s.v1[d] - lr * g[d];
          s.v2[d] = o.mu2 * s.v2[d] - lr * g[d];
          s.s2[d] = 0.999 * s.s2[d] + 0.001 * g[d] * g[d];
          const pc = 1 / (Math.sqrt(s.s2[d] / (1 - Math.pow(0.999, S.t))) + 1e-6);
          stp[d] = (0.5 * s.v1[d] + 0.5 * s.v2[d]) * Math.min(pc, 8);
        }
      }
      // clamp step to keep numerically sane in steep surfaces
      for (let d = 0; d < 2; d++) { stp[d] = NL.clamp(stp[d], -0.4, 0.4); s.p[d] += stp[d]; }
      S.traj[o.key].push(s.p.slice());
      const L = surf.f(s.p[0], s.p[1]);
      S.loss[o.key].push(isFinite(L) ? L : 1e9);
    });
  }

  function draw() {
    const surf = S.surf;
    // field: normalized brightness = basin glow (low loss bright)
    let lo = Infinity, hi = -Infinity;
    const N = 46, vals = [];
    for (let i = 0; i <= N; i++) { vals.push([]); for (let j = 0; j <= N; j++) { const x = surf.xr[0] + i / N * (surf.xr[1] - surf.xr[0]); const y = surf.yr[0] + j / N * (surf.yr[1] - surf.yr[0]); const l = Math.log(1 + surf.f(x, y)); vals[i].push(l); if (l < lo) lo = l; if (l > hi) hi = l; } }
    pSurf.field(function (gx, gy) {
      const l = Math.log(1 + surf.f(gx, gy));
      return 1 - (l - lo) / (hi - lo + 1e-9);
    }, { xr: surf.xr, yr: surf.yr, step: 5, cmap: NL.cmapHeat });
    // minimum marker
    pSurf.point(surf.min[0], surf.min[1], surf.xr, surf.yr, "rgba(255,255,255,.9)", 3);
    const ctx = pSurf.ctx; ctx.strokeStyle = "rgba(255,255,255,.5)"; ctx.beginPath();
    // trajectories
    OPTS.forEach(function (o) { pSurf.path(S.traj[o.key], surf.xr, surf.yr, o.color); });
    OPTS.forEach(function (o) { const p = S.opt[o.key].p; pSurf.point(p[0], p[1], surf.xr, surf.yr, o.color, 4.5); });
    surfcap.textContent = surf.name + " · step " + S.t + " · ✕ = global min · lower loss glows brighter";
    // loss curves (log10)
    const series = OPTS.map(function (o) { return { data: S.loss[o.key].map(v => Math.log10(Math.max(v, 1e-9))), color: o.color, label: o.name.split(" ")[0], width: 1.8 }; });
    pLoss.clear(); pLoss.lines(series, { legend: false, xlabel: "step  →  (y = log₁₀ loss)" });
    drawMem();
    updateNote();
  }

  function drawMem() {
    if (!S) return;
    const key = memSel.value(); const o = OPTS.find(x => x.key === key);
    const ctx = memCv.getContext("2d"); const dpr = window.devicePixelRatio || 1;
    const rect = memCv.getBoundingClientRect(); const w = rect.width, h = rect.height;
    memCv.width = w * dpr; memCv.height = h * dpr; ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.fillStyle = "#0b1020"; ctx.fillRect(0, 0, w, h);
    const K = 26; const bw = (w - 20) / K;
    // memory kernel weight on gradient from t-k
    function kernel(k) {
      if (key === "gd") return k === 0 ? 1 : 0;
      if (key === "mom") return Math.pow(o.mu, k) * (1 - o.mu);
      if (key === "adam") return Math.pow(0.9, k) * 0.1;
      if (key === "deep") return 0.5 * Math.pow(o.mu1, k) * (1 - o.mu1) + 0.5 * Math.pow(o.mu2, k) * (1 - o.mu2);
    }
    let mx = 0; const ker = []; for (let k = 0; k < K; k++) { const v = kernel(k); ker.push(v); mx = Math.max(mx, v); }
    for (let k = 0; k < K; k++) {
      const bh = (ker[k] / (mx + 1e-9)) * (h - 26);
      ctx.fillStyle = o.color; ctx.globalAlpha = 0.9;
      ctx.fillRect(10 + k * bw + 1, h - 16 - bh, bw - 2, bh);
    }
    ctx.globalAlpha = 1; ctx.fillStyle = "rgba(150,170,200,.75)"; ctx.font = "10px ui-monospace,monospace";
    ctx.fillText("now", 8, h - 4); ctx.fillText("← older gradients (t−k)", w - 140, h - 4);
    const eff = key === "gd" ? 1 : (key === "deep" ? Math.round(1 / (1 - o.mu2)) : Math.round(1 / (1 - (o.mu || 0.9))));
    memcap.textContent = o.name + " remembers ≈ " + eff + " past gradients" + (key === "deep" ? " (two nested timescales: fast + slow)" : key === "gd" ? " (only the current one)" : "");
  }

  function finalLoss(k) { const a = S.loss[k]; return a[a.length - 1]; }
  function updateNote() {
    const best = OPTS.slice().sort((a, b) => finalLoss(a.key) - finalLoss(b.key))[0];
    const gd = finalLoss("gd"), deep = finalLoss("deep");
    const ratio = gd / Math.max(deep, 1e-9);
    note.innerHTML = "<strong>What you're seeing.</strong> Each optimizer is a memory of past gradients. " +
      "<code>SGD</code> keeps none — it reacts only to the current slope and stalls in ravines. " +
      "<code>Momentum</code> is a leaky exponential memory (kernel μ<sup>k</sup>). " +
      "<code>Adam</code> keeps two memories (mean &amp; variance of gradients). " +
      "<code>Deep-memory</code> nests a fast <em>and</em> a slow momentum — a two-clock memory — which is exactly the Nested-Learning view of an optimizer as an associative memory. " +
      "After " + S.t + " steps the deep-memory optimizer reached <b>" + (ratio > 1.2 ? (ratio.toFixed(1) + "× lower loss than plain SGD") : "a competitive loss") + "</b>. Current leader: <b style='color:" + best.color + "'>" + best.name + "</b>.";
  }

  function loop() {
    if (!running) return;
    const panel = document.getElementById("m1");
    if (panel && !panel.classList.contains("active")) { stop(); return; }
    for (let i = 0; i < 3; i++) step(); draw();
    if (S.t >= 600) { stop(); return; }
    raf = requestAnimationFrame(loop);
  }
  function toggle() { if (running) stop(); else startRun(); }
  function startRun() { running = true; btnRun.textContent = "❚❚ Pause"; btnRun.classList.remove("primary"); loop(); }
  function stop() { running = false; cancelAnimationFrame(raf); btnRun.textContent = "▶ Run"; btnRun.classList.add("primary"); }
  function reset() { stop(); S = newState(); draw(); }

  reset();
  startRun(); // animate on first view — the intro promises live motion
};
