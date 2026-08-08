/* Module 2 — Continuum Memory System.
   Multi-timescale signal reconstructed from leaky memory banks at different clock rates. */
window.initM2 = function () {
  "use strict";
  const NL = window.NL, ui = NL.ui;
  const T = 260;

  const cont = document.getElementById("m2c"); cont.innerHTML = ""; delete cont._btnrow;
  const sigSel = ui.select(cont, { label: "Signal", options: [["multiscale", "Multi-scale oscillation"], ["regimes", "Regime shifts"], ["chirp", "Chirp + drift"]], value: "multiscale", onchange: run });
  const kS = ui.slider(cont, { label: "Memory banks (k)", min: 2, max: 6, step: 1, value: 5, fmt: v => v.toFixed(0), oninput: run });
  const baseS = ui.slider(cont, { label: "Base period C₁", min: 1, max: 4, step: 1, value: 1, fmt: v => v.toFixed(0), oninput: run });
  const abl = ui.seg(cont, { label: "Ablation", options: [["none", "All banks"], ["nofast", "Drop fast"], ["noslow", "Drop slow"]], value: "none", onchange: run });
  ui.button(cont, { text: "↻ Regenerate", primary: true, rowLabel: "Run", onclick: function () { seed = (seed * 1103515245 + 12345) & 0x7fffffff; run(); } });

  const pSig = new NL.Plot(document.getElementById("m2_sig"));
  const banksCv = document.getElementById("m2_banks");
  const pAbl = new NL.Plot(document.getElementById("m2_abl"));
  const sigcap = document.getElementById("m2_sigcap");
  const note = document.getElementById("m2_note");
  let seed = 7;

  function genSignal(type) {
    const rng = NL.makeRNG(seed);
    const y = new Float64Array(T);
    for (let t = 0; t < T; t++) {
      let v = 0;
      if (type === "multiscale") {
        v = 1.0 * Math.sin(2 * Math.PI * t / 120) + 0.6 * Math.sin(2 * Math.PI * t / 30) + 0.35 * Math.sin(2 * Math.PI * t / 9);
        if (t > 90 && t < 150) v += 0.7;
      } else if (type === "regimes") {
        const seg = Math.floor(t / 45); v = [(-0.8), 0.9, -0.3, 1.1, 0.1, -1.0][seg % 6];
        v += 0.25 * Math.sin(2 * Math.PI * t / 11);
      } else { // chirp
        const f = 6 + t * 0.35; v = Math.sin(2 * Math.PI * t / f) + 0.004 * t - 0.5;
      }
      y[t] = v + rng.normal(0, 0.05);
    }
    return y;
  }

  // banks: periodic consolidation. bank i updates every C_i steps toward window mean.
  function computeBanks(y, k, base) {
    const periods = []; for (let i = 0; i < k; i++) periods.push(base * Math.pow(2, i));
    const banks = []; for (let i = 0; i < k; i++) banks.push(new Float64Array(T));
    const acc = new Float64Array(k), cnt = new Int32Array(k), held = new Float64Array(k);
    for (let t = 0; t < T; t++) {
      for (let i = 0; i < k; i++) {
        acc[i] += y[t]; cnt[i]++;
        if ((t + 1) % periods[i] === 0) { held[i] = 0.35 * held[i] + 0.65 * (acc[i] / cnt[i]); acc[i] = 0; cnt[i] = 0; }
        banks[i][t] = held[i];
      }
    }
    return { banks: banks, periods: periods };
  }

  // least squares readout y ≈ M w  (+bias). active = indices used.
  function fitReadout(banks, y, active) {
    const cols = active.length + 1; const T2 = T;
    // normal equations A w = b, A (cols x cols)
    const A = []; for (let i = 0; i < cols; i++) A.push(new Float64Array(cols));
    const b = new Float64Array(cols);
    for (let t = 0; t < T2; t++) {
      const row = new Float64Array(cols);
      for (let j = 0; j < active.length; j++) row[j] = banks[active[j]][t];
      row[cols - 1] = 1;
      for (let i = 0; i < cols; i++) { b[i] += row[i] * y[t]; for (let j = 0; j < cols; j++) A[i][j] += row[i] * row[j]; }
    }
    for (let i = 0; i < cols; i++) A[i][i] += 1e-4; // ridge
    const w = solve(A, b, cols);
    const yh = new Float64Array(T2); let se = 0;
    for (let t = 0; t < T2; t++) { let s = w[cols - 1]; for (let j = 0; j < active.length; j++) s += w[j] * banks[active[j]][t]; yh[t] = s; se += (s - y[t]) * (s - y[t]); }
    return { yh: yh, rmse: Math.sqrt(se / T2) };
  }
  function solve(A, b, n) {
    const M = []; for (let i = 0; i < n; i++) { M.push(Array.prototype.slice.call(A[i])); M[i].push(b[i]); }
    for (let c = 0; c < n; c++) {
      let piv = c; for (let r = c + 1; r < n; r++) if (Math.abs(M[r][c]) > Math.abs(M[piv][c])) piv = r;
      const tmp = M[c]; M[c] = M[piv]; M[piv] = tmp;
      const d = M[c][c] || 1e-9;
      for (let j = c; j <= n; j++) M[c][j] /= d;
      for (let r = 0; r < n; r++) if (r !== c) { const f = M[r][c]; for (let j = c; j <= n; j++) M[r][j] -= f * M[c][j]; }
    }
    const x = new Float64Array(n); for (let i = 0; i < n; i++) x[i] = M[i][n]; return x;
  }

  function run() {
    const y = genSignal(sigSel.value());
    const k = kS.value(), base = baseS.value();
    const cb = computeBanks(y, k, base); const banks = cb.banks, periods = cb.periods;
    // active banks per ablation
    let active = []; for (let i = 0; i < k; i++) active.push(i);
    const half = Math.ceil(k / 2);
    if (abl.value() === "nofast") active = active.slice(half);      // keep slow
    if (abl.value() === "noslow") active = active.slice(0, k - half); // keep fast
    const fit = fitReadout(banks, y, active);

    // plot signal + reconstruction
    pSig.clear();
    pSig.lines([
      { data: Array.from(y), color: "rgba(230,237,251,.85)", label: "signal", width: 1.6 },
      { data: Array.from(fit.yh), color: "#39d0d8", label: "continuum readout", width: 2 }
    ], { legend: true, xlabel: "time  →" });
    sigcap.textContent = "reconstruction RMSE = " + fit.rmse.toFixed(3) + "   ·   " + active.length + "/" + k + " banks active   ·   periods C = [" + periods.join(", ") + "]";

    // banks heatmap: rows fast(top)→slow(bottom)
    const ctx = banksCv.getContext("2d"); const dpr = window.devicePixelRatio || 1;
    const rect = banksCv.getBoundingClientRect(); const w = rect.width, h = rect.height;
    banksCv.width = w * dpr; banksCv.height = h * dpr; ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.fillStyle = "#0b1020"; ctx.fillRect(0, 0, w, h);
    const rowH = h / k; const cw = w / T;
    let amax = 0.1; for (let i = 0; i < k; i++) for (let t = 0; t < T; t++) amax = Math.max(amax, Math.abs(banks[i][t]));
    for (let i = 0; i < k; i++) {
      const isActive = active.indexOf(i) >= 0;
      for (let t = 0; t < T; t++) {
        const v = (banks[i][t] / amax + 1) / 2;
        const c = NL.cmapViridis(NL.clamp(v, 0, 1));
        ctx.globalAlpha = isActive ? 1 : 0.18;
        ctx.fillStyle = "rgb(" + c[0] + "," + c[1] + "," + c[2] + ")";
        ctx.fillRect(t * cw, i * rowH, Math.ceil(cw), Math.ceil(rowH) - 1);
      }
      ctx.globalAlpha = 1; ctx.fillStyle = "rgba(255,255,255,.85)"; ctx.font = "10px ui-monospace,monospace";
      ctx.fillText("C=" + periods[i] + (i === 0 ? " (fast)" : i === k - 1 ? " (slow)" : ""), 4, i * rowH + 12);
    }

    // ablation bars: compare RMSE across strategies
    const allA = []; for (let i = 0; i < k; i++) allA.push(i);
    const rAll = fitReadout(banks, y, allA).rmse;
    const rFast = fitReadout(banks, y, allA.slice(0, k - half)).rmse; // fast only
    const rSlow = fitReadout(banks, y, allA.slice(half)).rmse;       // slow only
    const rOne = fitReadout(banks, y, [half - 1]).rmse;              // single mid bank
    drawAbl([["all " + k, rAll, "#39d0d8"], ["fast only", rFast, "#b78cff"], ["slow only", rSlow, "#e2b04a"], ["1 bank", rOne, "#e2657a"]]);

    note.innerHTML = "<strong>Why a spectrum beats a single memory.</strong> Each bank consolidates the stream at its own clock: " +
      "fast banks (small C) copy fine detail, slow banks (large C) hold the long trend. No single bank can do both — a fast one is jittery, a slow one is blurry — " +
      "but a <em>continuum</em> of them, read out together, reconstructs the multi-scale signal (RMSE " + rAll.toFixed(3) + ", vs " + rOne.toFixed(3) + " for one bank). " +
      "This is Nested Learning's replacement for the crude “short-term vs long-term memory” split.";
  }

  function drawAbl(items) {
    pAbl.clear(); const ctx = pAbl.ctx, w = pAbl.w, h = pAbl.h;
    let mx = 0; items.forEach(it => mx = Math.max(mx, it[1])); mx *= 1.15;
    const n = items.length, bw = (w - 20) / n;
    ctx.font = "11px ui-monospace,monospace";
    for (let i = 0; i < n; i++) {
      const bh = (items[i][1] / mx) * (h - 34);
      ctx.fillStyle = items[i][2]; ctx.fillRect(14 + i * bw + 6, h - 20 - bh, bw - 16, bh);
      ctx.fillStyle = "rgba(200,215,240,.85)"; ctx.textAlign = "center";
      ctx.fillText(items[i][0], 14 + i * bw + bw / 2, h - 6);
      ctx.fillStyle = "#e7edfb"; ctx.fillText(items[i][1].toFixed(3), 14 + i * bw + bw / 2, h - 24 - bh);
    }
    ctx.textAlign = "left"; ctx.fillStyle = "rgba(150,170,200,.7)"; ctx.fillText("reconstruction RMSE (lower better)", 6, 12);
  }

  run();
};
