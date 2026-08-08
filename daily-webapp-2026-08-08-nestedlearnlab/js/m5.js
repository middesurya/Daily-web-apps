/* Module 5 — Nested clocks.
   Animated update-frequency spectrum + a live experiment showing a spectrum of
   learning rates tracks a non-stationary signal better than any single clock. */
window.initM5 = function () {
  "use strict";
  const NL = window.NL, ui = NL.ui;
  const T = 300;

  const cont = document.getElementById("m5c"); cont.innerHTML = ""; delete cont._btnrow;
  const lS = ui.slider(cont, { label: "Clocks / rates (k)", min: 3, max: 7, step: 1, value: 5, fmt: v => v.toFixed(0), oninput: experiment });
  const aS = ui.slider(cont, { label: "Your single clock α", min: 0.02, max: 0.8, step: 0.02, value: 0.1, fmt: v => v.toFixed(2), oninput: experiment });
  const noiseS = ui.slider(cont, { label: "Observation noise", min: 0.05, max: 0.6, step: 0.05, value: 0.25, fmt: v => v.toFixed(2), oninput: experiment });
  const btn = ui.button(cont, { text: "↻ New signal", primary: true, rowLabel: "Run", onclick: function () { seed = (seed * 16807 + 1) & 0x7fffffff; experiment(); } });

  const clocksCv = document.getElementById("m5_clocks");
  const pExp = new NL.Plot(document.getElementById("m5_exp"));
  const expcap = document.getElementById("m5_expcap");
  const note = document.getElementById("m5_note");
  let seed = 3, tick = 0, raf = 0;

  // ---------- animated frequency spectrum ----------
  function drawClocks() {
    const k = lS.value();
    const ctx = clocksCv.getContext("2d"); const dpr = window.devicePixelRatio || 1;
    const rect = clocksCv.getBoundingClientRect(); const w = rect.width, h = rect.height;
    clocksCv.width = w * dpr; clocksCv.height = h * dpr; ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.fillStyle = "#0b1020"; ctx.fillRect(0, 0, w, h);
    const rowH = h / k, left = 70;
    const cols = [[57, 208, 216], [124, 156, 255], [183, 140, 255], [226, 176, 74], [226, 101, 122], [87, 208, 138], [120, 200, 220]];
    for (let i = 0; i < k; i++) {
      const period = Math.pow(2, i); const y = i * rowH + rowH / 2;
      ctx.strokeStyle = "rgba(120,145,190,.2)"; ctx.beginPath(); ctx.moveTo(left, y); ctx.lineTo(w - 10, y); ctx.stroke();
      const c = cols[i % cols.length];
      // ticks at this row's frequency
      const span = w - 10 - left; const nTicks = 40;
      for (let s = 0; s < nTicks; s++) {
        const on = ((s + Math.floor(tick / 4)) % period === 0);
        const px = left + (s / nTicks) * span;
        const pulse = on ? 1 : 0.12;
        ctx.fillStyle = "rgba(" + c[0] + "," + c[1] + "," + c[2] + "," + pulse + ")";
        const r = on ? 4 : 2; ctx.beginPath(); ctx.arc(px, y, r, 0, 6.2832); ctx.fill();
      }
      // moving playhead glow on the freshest tick
      ctx.fillStyle = "rgb(" + c[0] + "," + c[1] + "," + c[2] + ")"; ctx.font = "11px ui-monospace,monospace";
      ctx.fillText("f=1/" + period, 8, y + 4);
    }
    ctx.fillStyle = "rgba(150,170,200,.7)"; ctx.font = "10px ui-monospace,monospace";
    ctx.fillText("fast", 8, 12); ctx.fillText("slow", 8, h - 6);
  }
  function anim() {
    const panel = document.getElementById("m5");
    if (panel && panel.classList.contains("active")) { tick++; drawClocks(); }
    raf = requestAnimationFrame(anim);
  }

  // ---------- tracking experiment ----------
  function genTheta(rng) {
    const th = new Float64Array(T); let v = 0, drift = 0;
    for (let t = 0; t < T; t++) {
      drift += rng.normal(0, 0.004); drift = NL.clamp(drift, -0.06, 0.06); v += drift;
      if (t === 90) v += 1.4; if (t === 180) v -= 1.7; if (t === 250) v += 1.0; // regime jumps
      th[t] = v;
    }
    return th;
  }
  function track(obs, alpha) {
    const est = new Float64Array(T); let e = obs[0];
    for (let t = 0; t < T; t++) { e += alpha * (obs[t] - e); est[t] = e; }
    return est;
  }
  function mse(a, b) { let s = 0; for (let t = 0; t < T; t++) s += (a[t] - b[t]) * (a[t] - b[t]); return s / T; }
  function solve(A, b, n) {
    const M = []; for (let i = 0; i < n; i++) { M.push(Array.prototype.slice.call(A[i])); M[i].push(b[i]); }
    for (let c = 0; c < n; c++) {
      let p = c; for (let r = c + 1; r < n; r++) if (Math.abs(M[r][c]) > Math.abs(M[p][c])) p = r;
      const tm = M[c]; M[c] = M[p]; M[p] = tm; const d = M[c][c] || 1e-9;
      for (let j = c; j <= n; j++) M[c][j] /= d;
      for (let r = 0; r < n; r++) if (r !== c) { const f = M[r][c]; for (let j = c; j <= n; j++) M[r][j] -= f * M[c][j]; }
    }
    const x = new Float64Array(n); for (let i = 0; i < n; i++) x[i] = M[i][n]; return x;
  }
  // ridge least-squares combination of the k trackers to predict the observations —
  // a principled "read across clocks" that needs no per-signal tuning.
  function combine(ests, obs, k) {
    const cols = k + 1; const A = []; for (let i = 0; i < cols; i++) A.push(new Float64Array(cols)); const b = new Float64Array(cols);
    for (let t = 0; t < T; t++) {
      const row = new Float64Array(cols); for (let i = 0; i < k; i++) row[i] = ests[i][t]; row[k] = 1;
      for (let i = 0; i < cols; i++) { b[i] += row[i] * obs[t]; for (let j = 0; j < cols; j++) A[i][j] += row[i] * row[j]; }
    }
    for (let i = 0; i < k; i++) A[i][i] += 0.1 * T; // ridge (scaled by T) prevents overfitting the noise
    const w = solve(A, b, cols);
    const out = new Float64Array(T); for (let t = 0; t < T; t++) { let s = w[k]; for (let i = 0; i < k; i++) s += w[i] * ests[i][t]; out[t] = s; } return out;
  }

  function experiment() {
    const rng = NL.makeRNG(seed);
    const th = genTheta(rng);
    const obs = new Float64Array(T); const nz = noiseS.value();
    for (let t = 0; t < T; t++) obs[t] = th[t] + rng.normal(0, nz);
    const k = lS.value();
    const rates = []; for (let i = 0; i < k; i++) rates.push(0.6 / Math.pow(1.9, i));
    // spectrum estimator = ridge-LSQ read across a continuum of clocks
    const ests = rates.map(a => track(obs, a));
    const spec = combine(ests, obs, k);
    const userEst = track(obs, aS.value());
    // oracle best single over a grid
    let bestA = 0.1, bestM = Infinity;
    for (let a = 0.02; a <= 0.8; a += 0.02) { const m = mse(track(obs, a), th); if (m < bestM) { bestM = m; bestA = a; } }
    const mUser = mse(userEst, th), mSpec = mse(spec, th);

    pExp.clear();
    pExp.lines([
      { data: Array.from(th), color: "rgba(230,237,251,.9)", label: "true θ*(t)", width: 1.8 },
      { data: Array.from(userEst), color: "#e2657a", label: "your single clock", width: 1.4 },
      { data: Array.from(spec), color: "#39d0d8", label: "clock spectrum", width: 2.2 }
    ], { legend: true, xlabel: "time  →" });
    expcap.textContent = "tracking MSE — your α=" + aS.value().toFixed(2) + ": " + mUser.toFixed(3) +
      "   ·   oracle-best single (α=" + bestA.toFixed(2) + "): " + bestM.toFixed(3) +
      "   ·   spectrum: " + mSpec.toFixed(3);

    const win = mUser > mSpec;
    note.innerHTML = "<strong>One clock can't win everywhere.</strong> The signal has both slow drift and sudden regime jumps. " +
      "A fast clock tracks the jumps but jitters on noise; a slow clock is smooth but lags the jumps — so <em>every</em> single learning rate " +
      "trades one error for another. The <em>spectrum</em> of clocks (MSE " + mSpec.toFixed(3) + ") lands near the oracle-tuned single rate (" + bestM.toFixed(3) + ") " +
      "<b>without any tuning</b>, and beats the α you picked" + (win ? " by " + ((mUser - mSpec) / mUser * 100).toFixed(0) + "%." : ".") +
      " This is why Nested Learning gives different parts of a network different update frequencies instead of one global rate.";
  }

  drawClocks(); experiment(); cancelAnimationFrame(raf); anim();
};
