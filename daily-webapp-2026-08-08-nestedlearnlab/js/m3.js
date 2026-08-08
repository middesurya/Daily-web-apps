/* Module 3 — Catastrophic Forgetting Arena.
   A real MLP trained sequentially on Task A then Task B. Plain SGD forgets A;
   nested (slow-clock) consolidation retains it. All backprop is manual & live. */
window.initM3 = function () {
  "use strict";
  const NL = window.NL, ui = NL.ui;
  const DOM = [-2.6, 2.6];

  const cont = document.getElementById("m3c"); cont.innerHTML = ""; delete cont._btnrow;
  const diffS = ui.slider(cont, { label: "Task curvature", min: 0.2, max: 1.2, step: 0.1, value: 0.7, fmt: v => v.toFixed(1) });
  const epA = ui.slider(cont, { label: "Epochs · Task A", min: 15, max: 70, step: 5, value: 40, fmt: v => v.toFixed(0) });
  const epB = ui.slider(cont, { label: "Epochs · Task B", min: 15, max: 70, step: 5, value: 40, fmt: v => v.toFixed(0) });
  const lamS = ui.slider(cont, { label: "Consolidation λ", min: 0, max: 12, step: 0.5, value: 3, fmt: v => v.toFixed(1) });
  const rhoS = ui.slider(cont, { label: "Memory clock ρ", min: 0.005, max: 0.08, step: 0.005, value: 0.03, fmt: v => v.toFixed(3) });
  const viewSel = ui.seg(cont, { label: "Show boundaries of", options: [["nested", "Nested"], ["sgd", "Plain SGD"]], value: "nested", onchange: drawBoundaries });
  const runBtn = ui.button(cont, { text: "▶ Train both", primary: true, rowLabel: "Run", onclick: run });

  const pA = new NL.Plot(document.getElementById("m3_a"));
  const pB = new NL.Plot(document.getElementById("m3_b"));
  const pAcc = new NL.Plot(document.getElementById("m3_acc"));
  const acccap = document.getElementById("m3_acccap");
  const scoreEl = document.getElementById("m3_score");
  const note = document.getElementById("m3_note");

  let data = null, models = null, hist = null, busy = false;

  function labelA(x, y, k) { return (x + k * Math.sin(1.4 * y)) > 0 ? 1 : 0; }
  function labelB(x, y, k) { return (y + k * Math.sin(1.4 * x)) > 0 ? 1 : 0; }
  function makeData() {
    const rng = NL.makeRNG(20260808); const k = diffS.value();
    function pool(n) { const P = []; for (let i = 0; i < n; i++) { const x = rng() * 5.2 - 2.6, y = rng() * 5.2 - 2.6; P.push([x, y]); } return P; }
    const trA = pool(320), teA = pool(320), trB = pool(320), teB = pool(320);
    return {
      k: k,
      trA: trA.map(p => ({ x: [p[0], p[1]], y: labelA(p[0], p[1], k) })),
      teA: teA.map(p => ({ x: [p[0], p[1]], y: labelA(p[0], p[1], k) })),
      trB: trB.map(p => ({ x: [p[0], p[1]], y: labelB(p[0], p[1], k) })),
      teB: teB.map(p => ({ x: [p[0], p[1]], y: labelB(p[0], p[1], k) }))
    };
  }

  function accuracy(m, set) { let c = 0; for (const s of set) if (m.argmax(s.x) === s.y) c++; return c / set.length; }

  // one epoch of minibatch SGD; nested adds slow-weight anchor + consolidation gradient.
  // The slow "memory" tracks the weights during Task A, then freezes — becoming a
  // consolidated memory of A that the model is pulled back toward while learning B.
  function trainEpoch(m, set, lr, rng, nested, phase) {
    const idx = set.map((_, i) => i);
    for (let i = idx.length - 1; i > 0; i--) { const j = Math.floor(rng() * (i + 1)); const t = idx[i]; idx[i] = idx[j]; idx[j] = t; }
    const bs = 32;
    for (let b = 0; b < idx.length; b += bs) {
      const g = m.zeroGrad(); let cnt = 0;
      for (let q = b; q < Math.min(b + bs, idx.length); q++) { m.backprop(set[idx[q]].x, set[idx[q]].y, g.gW, g.gb); cnt++; }
      const lam = nested ? lamS.value() : 0, rho = rhoS.value();
      const updateSlow = nested && phase === "A"; // memory forms on A, then freezes
      for (let l = 0; l < m.L; l++) {
        const W = m.W[l], gW = g.gW[l], sW = nested ? m._sW[l] : null;
        for (let i = 0; i < W.length; i++) {
          let grad = gW[i] / cnt;
          if (nested) grad += lam * (W[i] - sW[i]);   // pull toward consolidated slow memory
          W[i] -= lr * grad;
          if (updateSlow) sW[i] += rho * (W[i] - sW[i]);    // slow clock tracks weights on A
        }
        const B = m.b[l], gB = g.gb[l], sB = nested ? m._sB[l] : null;
        for (let i = 0; i < B.length; i++) {
          let grad = gB[i] / cnt; if (nested) grad += lam * (B[i] - sB[i]);
          B[i] -= lr * grad; if (updateSlow) sB[i] += rho * (B[i] - sB[i]);
        }
      }
    }
  }

  async function run() {
    if (busy) return; busy = true; runBtn.disabled = true; runBtn.innerHTML = '<span class="spin"></span>training…';
    data = makeData();
    const rng = NL.makeRNG(1234);
    const base = new NL.MLP([2, 24, 24, 2], NL.makeRNG(99));
    const mS = base.clone(), mN = base.clone();
    mN._sW = mN.W.map(w => w.slice()); mN._sB = mN.b.map(b => b.slice());
    models = { sgd: mS, nested: mN };
    hist = { aS: [], bS: [], aN: [], bN: [], switch: epA.value() };
    const lr = 0.05, EA = epA.value(), EB = epB.value();

    for (let e = 0; e < EA + EB; e++) {
      const phaseA = e < EA;
      const setS = phaseA ? data.trA : data.trB;
      const ph = phaseA ? "A" : "B";
      trainEpoch(mS, setS, lr, rng, false, ph);
      trainEpoch(mN, setS, lr, rng, true, ph);
      hist.aS.push(accuracy(mS, data.teA)); hist.bS.push(accuracy(mS, data.teB));
      hist.aN.push(accuracy(mN, data.teA)); hist.bN.push(accuracy(mN, data.teB));
      if (e % 2 === 0) { drawAcc(); acccap.textContent = (phaseA ? "Phase A · " : "Phase B · ") + "epoch " + (e + 1) + "/" + (EA + EB); await NL.raf(); }
    }
    drawAcc(); drawBoundaries(); drawScore();
    note.innerHTML = scoreNote();
    busy = false; runBtn.disabled = false; runBtn.innerHTML = "▶ Train both";
  }

  function drawAcc() {
    pAcc.clear();
    pAcc.lines([
      { data: hist.aN, color: "#39d0d8", label: "acc A · nested", width: 2.2 },
      { data: hist.aS, color: "#e2657a", label: "acc A · SGD", width: 2.2 },
      { data: hist.bN, color: "#57d08a", label: "acc B · nested", width: 1.4 },
      { data: hist.bS, color: "#e2b04a", label: "acc B · SGD", width: 1.4 }
    ], { ymin: 0.3, ymax: 1.0, legend: true, xmax: hist.aS.length });
    // switch line
    const ctx = pAcc.ctx, w = pAcc.w, h = pAcc.h, padL = 42, padR = 10, padT = 12, padB = 24;
    const n = Math.max(2, hist.aS.length); const sx = padL + (hist.switch / (n - 1)) * (w - padL - padR);
    ctx.strokeStyle = "rgba(255,255,255,.35)"; ctx.setLineDash([4, 4]); ctx.beginPath(); ctx.moveTo(sx, padT); ctx.lineTo(sx, h - padB); ctx.stroke(); ctx.setLineDash([]);
    ctx.fillStyle = "rgba(255,255,255,.6)"; ctx.font = "10px ui-monospace,monospace"; ctx.fillText("A→B", sx + 3, padT + 10);
  }

  function drawBoundaries() {
    if (!models) return;
    const m = models[viewSel.value()];
    [[pA, data.teA, "Task A"], [pB, data.teB, "Task B"]].forEach(function (cfg) {
      const P = cfg[0], set = cfg[1];
      P.field(function (gx, gy) { const p = m.predict([gx, gy]); return p[1]; }, { xr: DOM, yr: DOM, step: 6, cmap: t => NL.mix([226, 101, 122], [57, 208, 216], t) });
      const pts = set.slice(0, 220).map(s => ({ x: s.x[0], y: s.x[1], c: s.y ? "rgba(230,245,255,.9)" : "rgba(20,25,40,.9)" }));
      P.scatter(pts, { xr: DOM, yr: DOM, r: 2.2 });
    });
  }

  function drawScore() {
    const last = hist.aS.length - 1;
    ui.score(scoreEl, [
      { k: "Task A retained · SGD", v: (hist.aS[last] * 100).toFixed(0) + "%", cls: hist.aS[last] < 0.7 ? "bad" : "mid", s: "after learning B" },
      { k: "Task A retained · Nested", v: (hist.aN[last] * 100).toFixed(0) + "%", cls: hist.aN[last] >= 0.75 ? "good" : "mid", s: "after learning B" },
      { k: "Task B learned · Nested", v: (hist.bN[last] * 100).toFixed(0) + "%", cls: "teal", s: "new skill" },
      { k: "Forgetting reduced by", v: (Math.max(0, hist.aN[last] - hist.aS[last]) * 100).toFixed(0) + " pts", cls: "good", s: "nested vs SGD on A" }
    ]);
  }

  function scoreNote() {
    const last = hist.aS.length - 1;
    const drop = (hist.aN[last] - hist.aS[last]) * 100;
    const costB = (hist.bS[last] - hist.bN[last]) * 100;
    return "<strong>Catastrophic forgetting, and the stability–plasticity trade.</strong> Both networks learned Task A, then saw only Task B. " +
      "Plain SGD overwrote the shared weights — its Task-A accuracy collapsed to <b>" + (hist.aS[last] * 100).toFixed(0) + "%</b> (near chance), even though it aced Task B (" + (hist.bS[last] * 100).toFixed(0) + "%). " +
      "The nested model consolidates a <em>slow-clock memory</em> of its Task-A weights, then is pulled back toward it (strength λ) while learning B — " +
      "so it held Task A at <b>" + (hist.aN[last] * 100).toFixed(0) + "%</b> (+" + drop.toFixed(0) + " pts) at the cost of ~" + Math.max(0, costB).toFixed(0) + " pts on Task B. " +
      "Slide λ up for more stability (remember A), down for more plasticity (learn B); at λ=0 the nested curve collapses onto SGD's. " +
      "Trading a little plasticity to stop catastrophic forgetting is exactly what a Continuum Memory buys HOPE.";
  }

  // initial placeholder
  pA.clear(); pB.clear(); pAcc.clear();
  acccap.textContent = "press ▶ Train both to run the curriculum";
  note.innerHTML = "<strong>Ready.</strong> This trains two identical networks on Task A then Task B and measures how much of Task A survives. Press <em>Train both</em>.";
  run();
};
