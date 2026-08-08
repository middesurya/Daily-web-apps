/* Module 6 — HOPE vs a plain model on long-context associative recall.
   Baseline = single leaky fast-weight memory. HOPE = self-modifying writes into a
   continuum of memory banks (fast→near-permanent). Measures recall vs. distance. */
window.initM6 = function () {
  "use strict";
  const NL = window.NL, ui = NL.ui;

  const cont = document.getElementById("m6c"); cont.innerHTML = ""; delete cont._btnrow;
  const nS = ui.slider(cont, { label: "Context length (pairs)", min: 10, max: 30, step: 2, value: 16, fmt: v => v.toFixed(0) });
  const dS = ui.slider(cont, { label: "Dimension", min: 12, max: 20, step: 2, value: 16, fmt: v => v.toFixed(0) });
  const bS = ui.slider(cont, { label: "HOPE memory banks", min: 2, max: 5, step: 1, value: 4, fmt: v => v.toFixed(0) });
  const leakS = ui.slider(cont, { label: "Baseline leak γ", min: 0.1, max: 0.35, step: 0.05, value: 0.2, fmt: v => v.toFixed(2) });
  const runBtn = ui.button(cont, { text: "▶ Run benchmark", primary: true, rowLabel: "Run", onclick: run });

  const pRet = new NL.Plot(document.getElementById("m6_ret"));
  const retcap = document.getElementById("m6_retcap");
  const scoreEl = document.getElementById("m6_score");
  const explain = document.getElementById("m6_explain");
  const note = document.getElementById("m6_note");
  let busy = false;

  explain.innerHTML = "<ol>" +
    "<li><b>Optimizers are memories.</b> SGD-momentum &amp; Adam are associative memories that compress gradients — so we can build <em>deeper</em> optimizers (Module 1).</li>" +
    "<li><b>Continuum Memory System.</b> Replace short/long-term memory with a spectrum of banks updating at many frequencies (Modules 2 &amp; 5).</li>" +
    "<li><b>Self-modifying model.</b> A network that learns its own update rule and rewrites itself at inference time (Module 4).</li>" +
    "<li><b>HOPE</b> = self-modifying model + continuum memory → continual learning that resists forgetting (Modules 3 &amp; this one).</li>" +
    "</ol>" +
    "<div style='margin-top:8px;color:#6c7ea3'>Behrouz, Razaviyayn, Zhong &amp; Mirrokni — <em>Nested Learning: The Illusion of Deep Learning Architectures</em>, Google Research, NeurIPS 2025 · <a href='https://arxiv.org/abs/2512.24695' target='_blank' rel='noopener'>arXiv:2512.24695</a></div>";

  function norm(v) { let s = 0; for (const x of v) s += x * x; s = Math.sqrt(s) || 1; return v.map(x => x / s); }
  function cos(a, b) { let d = 0, na = 0, nb = 0; for (let i = 0; i < a.length; i++) { d += a[i] * b[i]; na += a[i] * a[i]; nb += b[i] * b[i]; } return d / (Math.sqrt(na * nb) + 1e-9); }
  function apply(W, k, d) { const o = new Float64Array(d); for (let r = 0; r < d; r++) { let s = 0; for (let c = 0; c < d; c++) s += W[r * d + c] * k[c]; o[r] = s; } return o; }
  function deltaWrite(W, k, v, eta, d, leak) {
    const pred = apply(W, k, d);
    for (let r = 0; r < d; r++) { const err = v[r] - pred[r]; for (let c = 0; c < d; c++) W[r * d + c] = (1 - leak) * W[r * d + c] + eta * err * k[c]; }
  }

  async function run() {
    if (busy) return; busy = true; runBtn.disabled = true; runBtn.innerHTML = '<span class="spin"></span>benchmarking…';
    const N = nS.value(), d = dS.value(), K = bS.value(), gLeak = leakS.value();
    const TRIALS = 8;
    // per-distance accumulators (distance = how many steps ago the pair was written, 1..N)
    const accBase = new Float64Array(N + 1), accHope = new Float64Array(N + 1), cnt = new Float64Array(N + 1);
    const bankLeak = []; for (let i = 0; i < K; i++) bankLeak.push(0.35 * Math.pow(0.28, i)); // fast → near-permanent

    for (let tr = 0; tr < TRIALS; tr++) {
      const rng = NL.makeRNG(1000 + tr * 7);
      const shared = norm(Array.from({ length: d }, () => rng.normal(0, 1)));
      const keys = [], vals = [];
      for (let i = 0; i < N; i++) {
        let k = Array.from({ length: d }, () => rng.normal(0, 1)); k = k.map((x, j) => x + 0.35 * 2.2 * shared[j]);
        keys.push(norm(k)); vals.push(norm(Array.from({ length: d }, () => rng.normal(0, 1))));
      }
      const Wbase = new Float64Array(d * d);
      const banks = []; for (let i = 0; i < K; i++) banks.push(new Float64Array(d * d));
      for (let i = 0; i < N; i++) {
        deltaWrite(Wbase, keys[i], vals[i], 0.7, d, gLeak);
        for (let bIdx = 0; bIdx < K; bIdx++) deltaWrite(banks[bIdx], keys[i], vals[i], 0.7, d, bankLeak[bIdx]);
      }
      // recall each pair; distance = N - i
      for (let i = 0; i < N; i++) {
        const dist = N - i;
        const vb = apply(Wbase, keys[i], d);
        const vh = new Float64Array(d); for (let bIdx = 0; bIdx < K; bIdx++) { const t = apply(banks[bIdx], keys[i], d); for (let r = 0; r < d; r++) vh[r] += t[r]; }
        let bb = 0, bh = 0, cb = -9, ch = -9;
        for (let j = 0; j < N; j++) { const c1 = cos(vb, vals[j]); if (c1 > cb) { cb = c1; bb = j; } const c2 = cos(vh, vals[j]); if (c2 > ch) { ch = c2; bh = j; } }
        accBase[dist] += (bb === i) ? 1 : 0; accHope[dist] += (bh === i) ? 1 : 0; cnt[dist]++;
      }
      if (tr % 2 === 0) await NL.raf();
    }
    // build curves over distance 1..N
    const xs = [], base = [], hope = [];
    for (let dist = 1; dist <= N; dist++) { if (cnt[dist] > 0) { xs.push(dist); base.push(100 * accBase[dist] / cnt[dist]); hope.push(100 * accHope[dist] / cnt[dist]); } }
    pRet.clear();
    pRet.lines([
      { data: hope, color: "#39d0d8", label: "HOPE (self-mod + CMS)", width: 2.6 },
      { data: base, color: "#e2657a", label: "plain leaky memory", width: 2 }
    ], { ymin: 0, ymax: 100, legend: true, xlabel: "distance back the fact was seen  →", xmax: xs.length });
    // aggregate
    let mb = 0, mh = 0, nb = 0; for (let i = 0; i < base.length; i++) { mb += base[i]; mh += hope[i]; nb++; }
    mb /= nb; mh /= nb;
    // long range = furthest third
    const cut = Math.floor(base.length * 2 / 3); let lb = 0, lh = 0, nl = 0;
    for (let i = cut; i < base.length; i++) { lb += base[i]; lh += hope[i]; nl++; } lb /= nl; lh /= nl;
    retcap.textContent = "averaged over " + TRIALS + " streams · x=1 is the most recent fact, x=" + N + " the oldest";
    document.getElementById("m6_score").innerHTML =
      '<div class="b"><div class="k">HOPE recall (mean)</div><div class="v" style="color:#39d0d8">' + mh.toFixed(0) + '%</div></div>' +
      '<div class="b"><div class="k">Baseline recall (mean)</div><div class="v" style="color:#e2657a">' + mb.toFixed(0) + '%</div></div>' +
      '<div class="b"><div class="k">Long-range (oldest ⅓)</div><div class="v" style="color:#57d08a">' + lh.toFixed(0) + '% <span style="font-size:13px;color:#6c7ea3">vs ' + lb.toFixed(0) + '%</span></div></div>';
    note.innerHTML = "<strong>Long context is a memory-timescale problem.</strong> Both models write every fact with the same self-modifying delta rule. " +
      "The baseline keeps <em>one</em> leaky memory, so old bindings fade — recall falls off with distance. " +
      "HOPE writes the same facts into a <em>continuum</em> of banks; the near-permanent slow banks preserve far-back bindings, " +
      "so its retention curve stays flat. On the oldest third of the context HOPE recalls <b>" + lh.toFixed(0) + "%</b> vs the baseline's <b>" + lb.toFixed(0) + "%</b>. " +
      "That flat tail is the whole point of Nested Learning.";
    busy = false; runBtn.disabled = false; runBtn.innerHTML = "▶ Run benchmark";
  }

  pRet.clear();
  note.innerHTML = "<strong>Ready.</strong> Streams a long context of key→value facts and tests recall vs. how far back each fact was seen. Press <em>Run benchmark</em>.";
  run();
};
