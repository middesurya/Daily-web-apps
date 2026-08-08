/* Module 4 — A model that modifies itself.
   Fast-weight matrix writes key→value bindings at inference time via the delta rule. */
window.initM4 = function () {
  "use strict";
  const NL = window.NL, ui = NL.ui;

  const cont = document.getElementById("m4c"); cont.innerHTML = ""; delete cont._btnrow;
  const pS = ui.slider(cont, { label: "Pairs to bind (P)", min: 6, max: 40, step: 2, value: 26, fmt: v => v.toFixed(0) });
  const dS = ui.slider(cont, { label: "Dimension (d)", min: 6, max: 16, step: 2, value: 10, fmt: v => v.toFixed(0) });
  const etaS = ui.slider(cont, { label: "Write strength η", min: 0.2, max: 1.0, step: 0.1, value: 0.7, fmt: v => v.toFixed(1) });
  const noiseS = ui.slider(cont, { label: "Query noise", min: 0, max: 0.4, step: 0.05, value: 0.1, fmt: v => v.toFixed(2) });
  const corrS = ui.slider(cont, { label: "Key correlation", min: 0, max: 0.8, step: 0.1, value: 0.4, fmt: v => v.toFixed(1) });
  const runBtn = ui.button(cont, { text: "▶ Stream context", primary: true, rowLabel: "Run", onclick: run });

  const wCv = document.getElementById("m4_w");
  const pAcc = new NL.Plot(document.getElementById("m4_acc"));
  const wcap = document.getElementById("m4_wcap");
  const acccap = document.getElementById("m4_acccap");
  const note = document.getElementById("m4_note");
  let busy = false;

  function norm(v) { let s = 0; for (const x of v) s += x * x; s = Math.sqrt(s) || 1; return v.map(x => x / s); }
  function cos(a, b) { let d = 0, na = 0, nb = 0; for (let i = 0; i < a.length; i++) { d += a[i] * b[i]; na += a[i] * a[i]; nb += b[i] * b[i]; } return d / (Math.sqrt(na * nb) + 1e-9); }

  function genPairs(P, d, corr, rng) {
    const shared = norm(Array.from({ length: d }, () => rng.normal(0, 1)));
    const keys = [], vals = [];
    for (let i = 0; i < P; i++) {
      let k = Array.from({ length: d }, () => rng.normal(0, 1));
      k = k.map((x, j) => x + corr * 2.2 * shared[j]);
      keys.push(norm(k));
      vals.push(norm(Array.from({ length: d }, () => rng.normal(0, 1))));
    }
    return { keys: keys, vals: vals };
  }
  function apply(W, k, d) { const o = new Float64Array(d); for (let r = 0; r < d; r++) { let s = 0; for (let c = 0; c < d; c++) s += W[r * d + c] * k[c]; o[r] = s; } return o; }
  function write(W, k, v, eta, d, rule) {
    const pred = apply(W, k, d);
    for (let r = 0; r < d; r++) { const err = rule === "delta" ? (v[r] - pred[r]) : v[r]; for (let c = 0; c < d; c++) W[r * d + c] += eta * err * k[c]; }
  }
  // recall accuracy over first m written pairs
  function recall(W, keys, vals, m, d, noise, rng) {
    let correct = 0;
    for (let i = 0; i < m; i++) {
      const q = keys[i].map(x => x + rng.normal(0, noise));
      const vh = apply(W, q, d);
      let best = -1, bi = 0; for (let j = 0; j < m; j++) { const c = cos(vh, vals[j]); if (c > best) { best = c; bi = j; } }
      if (bi === i) correct++;
    }
    return correct / m;
  }

  async function run() {
    if (busy) return; busy = true; runBtn.disabled = true; runBtn.innerHTML = '<span class="spin"></span>streaming…';
    const P = pS.value(), d = dS.value(), eta = etaS.value(), noise = noiseS.value(), corr = corrS.value();
    const rng = NL.makeRNG(4242);
    const pr = genPairs(P, d, corr, rng);
    const Wd = new Float64Array(d * d), Wh = new Float64Array(d * d);
    const accD = [], accH = [], chance = [];
    const rngEval = NL.makeRNG(7);
    for (let m = 1; m <= P; m++) {
      write(Wd, pr.keys[m - 1], pr.vals[m - 1], eta, d, "delta");
      write(Wh, pr.keys[m - 1], pr.vals[m - 1], eta, d, "hebb");
      accD.push(recall(Wd, pr.keys, pr.vals, m, d, noise, NL.makeRNG(7)));
      accH.push(recall(Wh, pr.keys, pr.vals, m, d, noise, NL.makeRNG(7)));
      chance.push(1 / m);
      drawW(Wd, d, m, P);
      pAcc.clear();
      pAcc.lines([
        { data: accD.map(x => x * 100), color: "#39d0d8", label: "delta (self-mod)", width: 2.4 },
        { data: accH.map(x => x * 100), color: "#b78cff", label: "Hebbian", width: 1.8 },
        { data: chance.map(x => x * 100), color: "rgba(150,170,200,.5)", label: "chance", width: 1.2 }
      ], { ymin: 0, ymax: 100, legend: true, xmax: P, xlabel: "pairs bound so far  →" });
      acccap.textContent = "bound " + m + "/" + P + " pairs · delta recall " + (accD[m - 1] * 100).toFixed(0) + "% vs chance " + (100 / m).toFixed(0) + "%";
      if (m % 1 === 0) await NL.raf();
    }
    const fd = accD[P - 1] * 100, fh = accH[P - 1] * 100;
    note.innerHTML = "<strong>Self-modification is memory.</strong> No gradient descent ran here — the matrix <code>W</code> edited " +
      "<em>itself</em> as the context streamed, one delta-rule write per pair: <code>W ← W + η·(v − Wk)·kᵀ</code>. " +
      "After " + P + " bindings it recalled the right value <b>" + fd.toFixed(0) + "%</b> of the time despite query noise. " +
      "The error-correcting <em>delta</em> rule beats plain <em>Hebbian</em> writing (" + fh.toFixed(0) + "%) precisely when keys are correlated — " +
      "because it stores the <em>surprise</em>, not the raw input. HOPE learns a rule like this and applies it to itself.";
    busy = false; runBtn.disabled = false; runBtn.innerHTML = "▶ Stream context";
  }

  function drawW(W, d, m, P) {
    const ctx = wCv.getContext("2d"); const dpr = window.devicePixelRatio || 1;
    const rect = wCv.getBoundingClientRect(); const w = rect.width, h = rect.height;
    wCv.width = w * dpr; wCv.height = h * dpr; ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.fillStyle = "#0b1020"; ctx.fillRect(0, 0, w, h);
    const size = Math.min(w, h) - 20, ox = (w - size) / 2, oy = (h - size) / 2;
    let amax = 1e-6; for (let i = 0; i < W.length; i++) amax = Math.max(amax, Math.abs(W[i]));
    const cw = size / d;
    for (let r = 0; r < d; r++) for (let c = 0; c < d; c++) {
      const v = (W[r * d + c] / amax + 1) / 2; const col = NL.cmapDiverge(NL.clamp(v, 0, 1));
      ctx.fillStyle = "rgb(" + col[0] + "," + col[1] + "," + col[2] + ")";
      ctx.fillRect(ox + c * cw, oy + r * cw, Math.ceil(cw), Math.ceil(cw));
    }
    wcap.textContent = d + "×" + d + " fast-weight matrix · " + m + "/" + P + " associations written (blue −, teal +)";
  }

  pAcc.clear(); drawW(new Float64Array(dS.value() * dS.value()), dS.value(), 0, pS.value());
  note.innerHTML = "<strong>Ready.</strong> Watch a matrix write its own memory as key→value pairs stream by. Press <em>Stream context</em>.";
  run();
};
