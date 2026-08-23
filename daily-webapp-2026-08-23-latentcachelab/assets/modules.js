/* =====================================================================
   LatentCacheLab — modules.js
   UI wiring + per-module logic. Uses window.LCL (math) and window.VIZ (plots).
   ===================================================================== */
(function (global) {
  "use strict";
  const L = global.LCL, V = global.VIZ;
  const $ = (id) => document.getElementById(id);
  const fmtInt = (n) => n.toLocaleString("en-US");
  const fmtKB = (b) => (b / 1024).toFixed(b < 1024 * 100 ? 1 : 0);
  const col = (name, fb) => V.cssVar(name, fb);

  function bytesHuman(b) {
    if (b >= 1024 ** 3) return (b / 1024 ** 3).toFixed(2) + " GB";
    if (b >= 1024 ** 2) return (b / 1024 ** 2).toFixed(1) + " MB";
    if (b >= 1024) return (b / 1024).toFixed(1) + " KB";
    return b.toFixed(0) + " B";
  }

  /* ================= 01 OVERVIEW ================= */
  const OV = { L: 96, h: 96, d: 128, be: 2 };
  function overview() {
    const ctx = +$("ov-ctx").value, bs = +$("ov-bs").value;
    $("ov-ctx-l").textContent = fmtInt(ctx);
    $("ov-bs-l").textContent = bs;
    // MHA bytes/token/layer, all layers
    const perTokMHA = L.kvBytesPerTokenPerLayer("mha", { nHeads: OV.h, headDim: OV.d }, OV.be) * OV.L;
    const perTokMLA = (512 + 64) * OV.be * OV.L; // reference MLA-shaped cache
    const total = perTokMHA * ctx * bs;
    $("ov-total").innerHTML = bytesHuman(total).replace(/ (\w+)$/, ' <small>$1</small>');
    $("ov-pertok").innerHTML = (perTokMHA / 1024).toFixed(1) + ' <small>KB</small>';
    // chart: cache vs context for fixed batch
    const H100 = 80 * 1024 ** 3;
    const ptsMHA = [], ptsMLA = [], ptsLine = [];
    const maxCtx = 131072;
    for (let c = 512; c <= maxCtx; c += 4096) {
      ptsMHA.push([c, perTokMHA * c * bs / 1024 ** 3]);
      ptsMLA.push([c, perTokMLA * c * bs / 1024 ** 3]);
      ptsLine.push([c, 80]);
    }
    V.lineChart($("ov-chart"), [
      { color: col("--mha", "#ff8f6b"), pts: ptsMHA },
      { color: col("--mla", "#57e2c6"), pts: ptsMLA },
      { color: col("--accent2", "#8b7bff"), pts: ptsLine }
    ], {
      xmin: 0, xmax: maxCtx, ymin: 0, ymax: 160,
      xlabel: "context length (tokens)",
      xfmt: (v) => (v / 1024).toFixed(0) + "k",
      yfmt: (v) => v.toFixed(0) + "GB"
    });
  }

  /* ================= 02 ZOO ================= */
  const zoo = { variant: "mha" };
  function zooRun() {
    const nHeads = +$("zoo-h").value, headDim = +$("zoo-d").value;
    const groups = +$("zoo-g").value, c = +$("zoo-c").value, T = +$("zoo-t").value;
    $("zoo-h-l").textContent = nHeads; $("zoo-d-l").textContent = headDim;
    $("zoo-g-l").textContent = groups; $("zoo-c-l").textContent = c; $("zoo-t-l").textContent = T;
    $("zoo-g-wrap").style.display = zoo.variant === "gqa" ? "block" : "none";
    $("zoo-c-wrap").style.display = zoo.variant === "mla" ? "block" : "none";

    const cfg = { T, dModel: nHeads * headDim, nHeads, headDim, kvHeads: groups, latentDim: c, ropeDim: Math.min(headDim, 8), seed: 1234, causal: true };
    const res = L.buildAttention(zoo.variant, cfg);
    const be = 2;
    const bytes = L.kvBytesPerTokenPerLayer(zoo.variant, cfg, be);
    const bytesMHA = L.kvBytesPerTokenPerLayer("mha", cfg, be);

    let kvhText, whatText;
    if (zoo.variant === "mha") { kvhText = nHeads + " full"; whatText = "K,V per head"; }
    else if (zoo.variant === "mqa") { kvhText = "1 shared"; whatText = "1× K,V total"; }
    else if (zoo.variant === "gqa") { kvhText = groups + " groups"; whatText = groups + "× K,V"; }
    else { kvhText = "0 (latent)"; whatText = "1 latent (c=" + c + ")"; }
    $("zoo-kvh").textContent = kvhText;
    $("zoo-bytes").innerHTML = fmtInt(bytes) + ' <small>B</small>';
    $("zoo-ratio").textContent = (bytesMHA / bytes).toFixed(bytesMHA / bytes >= 10 ? 0 : 1) + "× smaller";
    $("zoo-what").textContent = whatText;

    // storage layout flow
    const flow = $("zoo-flow"); flow.innerHTML = "";
    const mk = (label, sub, cls) => `<div class="box ${cls || ''}">${label}<small>${sub}</small></div>`;
    let html = "";
    if (zoo.variant === "mha") {
      for (let i = 0; i < Math.min(nHeads, 8); i++) html += mk("K" + i + " V" + i, "head " + i, "hi");
      if (nHeads > 8) html += mk("…", "+" + (nHeads - 8) + " heads", "hi");
    } else if (zoo.variant === "mqa") {
      html += mk("K V", "shared by all " + nHeads + " heads", "hi");
    } else if (zoo.variant === "gqa") {
      for (let i = 0; i < groups; i++) html += mk("K" + i + " V" + i, Math.round(nHeads / groups) + " heads", "hi");
    } else {
      html += mk("latent c", "dim " + c, "hi") + '<span class="arr">+</span>' + mk("kᴿ", "rope dim " + cfg.ropeDim, "hi") + '<span class="arr">→</span>' + mk("rebuild " + nHeads + "×K,V", "at compute time", "dim");
    }
    flow.innerHTML = html;

    // attention map for head 0
    V.heatmap($("zoo-map"), res.maps[0], { vmin: 0 });
    $("zoo-hd-idx").textContent = "0";
  }

  /* ================= 03 COMPRESS ================= */
  function compress() {
    const D = +$("cmp-d").value, T = +$("cmp-t").value, c = +$("cmp-c").value, rho = +$("cmp-rho").value / 100;
    $("cmp-d-l").textContent = D; $("cmp-t-l").textContent = T; $("cmp-c-l").textContent = c;
    $("cmp-rho-l").textContent = rho.toFixed(2);
    // keep c slider within [1, min(T,D)]
    const cmax = Math.min(T, D);
    $("cmp-c").max = cmax; const cc = Math.min(c, cmax);

    // Build a correlated KV feature matrix: latent low-rank signal + noise.
    // Higher rho => more shared structure across the D feature columns => faster SV decay.
    const rng = L.mulberry32(20260823);
    const g = L.makeGauss(rng);
    const kBase = Math.max(2, Math.round((1 - rho) * cmax * 0.9) + 2); // intrinsic rank shrinks with rho
    const Z = L.randn(T, kBase, g, 1);          // T x kBase latent
    const W = L.randn(kBase, D, g, 1 / Math.sqrt(kBase)); // kBase x D mixing
    const signal = L.matmul(Z, W);              // T x D, rank<=kBase
    const noise = L.randn(T, D, g, (1 - rho) * 0.5 + 0.02);
    const A = L.mat(T, D);
    for (let i = 0; i < A.d.length; i++) A.d[i] = signal.d[i] + noise.d[i];

    const { sv, curve } = L.lowRankErrorCurve(A);
    const errAtC = curve[Math.min(cc, curve.length - 1)];
    const energy = 1 - errAtC * errAtC; // retained variance fraction
    $("cmp-energy").textContent = (energy * 100).toFixed(1) + "%";
    $("cmp-err").textContent = (errAtC * 100).toFixed(1) + "%";
    // compression vs full K/V: MLA stores c (one latent) vs 2*D (K and V) — but here A models one of K/V's feature block; ratio vs storing full D
    $("cmp-comp").textContent = (D / cc).toFixed(1) + "×";
    // effective rank at 95% energy
    let erank = curve.length - 1;
    for (let k = 0; k < curve.length; k++) { if (1 - curve[k] * curve[k] >= 0.95) { erank = k; break; } }
    $("cmp-erank").textContent = erank + " / " + cmax;

    // error curve
    const pts = curve.map((e, k) => [k, e]);
    V.lineChart($("cmp-curve"), [{ color: col("--mla", "#57e2c6"), pts }], {
      xmin: 0, xmax: cmax, ymin: 0, ymax: 1, markX: cc,
      xlabel: "latent rank c", yfmt: (v) => (v * 100).toFixed(0) + "%"
    });
    // spectrum (log)
    const specPts = sv.map((s, i) => [i, Math.max(s, 1e-6)]);
    const svMax = sv[0] || 1;
    V.lineChart($("cmp-spec"), [{ color: col("--accent2", "#8b7bff"), pts: specPts.map(p => [p[0], Math.log10(p[1] / svMax)]) }], {
      xmin: 0, xmax: cmax, ymin: -4, ymax: 0, markX: cc,
      xlabel: "singular value index", yfmt: (v) => "10" + supr(v)
    });
  }
  function supr(v) { const m = { "-": "⁻", ".": "·", 0: "⁰", 1: "¹", 2: "²", 3: "³", 4: "⁴" }; return String(Math.round(v)).split("").map(c => m[c] || c).join(""); }

  /* ================= 04 ROPE ================= */
  function rope() {
    const m = +$("rope-m").value, n = +$("rope-n").value, th = +$("rope-th").value / 100;
    $("rope-m-l").textContent = m; $("rope-n-l").textContent = n; $("rope-th-l").textContent = th.toFixed(2);
    $("rope-rel").textContent = (m - n);

    // vector rotation viz
    const cv = $("rope-canvas"); const { ctx, w, h } = V.setup(cv);
    const P = V.palette();
    const cx = w / 2, cy = h / 2, R = Math.min(w, h) * 0.36;
    // axes
    ctx.strokeStyle = P.grid; ctx.lineWidth = 1;
    ctx.beginPath(); ctx.arc(cx, cy, R, 0, 7); ctx.stroke();
    ctx.beginPath(); ctx.moveTo(cx - R, cy); ctx.lineTo(cx + R, cy); ctx.moveTo(cx, cy - R); ctx.lineTo(cx, cy + R); ctx.stroke();
    const baseAng = 0.6; // base query/key direction (radians)
    const drawVec = (ang, color, label) => {
      const x = cx + R * Math.cos(-ang), y = cy + R * Math.sin(-ang);
      ctx.strokeStyle = color; ctx.fillStyle = color; ctx.lineWidth = 2.5;
      ctx.beginPath(); ctx.moveTo(cx, cy); ctx.lineTo(x, y); ctx.stroke();
      ctx.beginPath(); ctx.arc(x, y, 4, 0, 7); ctx.fill();
      ctx.font = "12px ui-monospace, monospace";
      ctx.fillText(label, x + 8 * Math.cos(-ang), y + 8 * Math.sin(-ang));
    };
    const qAng = baseAng + m * th;
    const kAng = baseAng + n * th;
    drawVec(baseAng, P.dim, "q,k @0");
    drawVec(qAng, col("--accent2", "#8b7bff"), "q@m=" + m);
    drawVec(kAng, col("--mla", "#57e2c6"), "k@n=" + n);
    // relative arc
    ctx.strokeStyle = col("--warn", "#ff8f6b"); ctx.lineWidth = 2;
    ctx.beginPath(); ctx.arc(cx, cy, R * 0.5, -qAng, -kAng, qAng < kAng); ctx.stroke();
    ctx.fillStyle = col("--warn", "#ff8f6b"); ctx.font = "12px ui-monospace, monospace";
    ctx.fillText("Δ=(m−n)θ", cx + R * 0.55, cy - 6);

    // score vs relative distance: content (position-free) + rotary contribution
    const pts = [], ptsContent = [];
    for (let rel = 0; rel <= 16; rel++) {
      const contentScore = 0.55; // constant: from compressed latent, no position dependence
      const rotary = 0.45 * Math.cos(rel * th); // decoupled rotary key contributes relative signal
      pts.push([rel, contentScore + rotary]);
      ptsContent.push([rel, contentScore]);
    }
    V.lineChart($("rope-score"), [
      { color: col("--mla", "#57e2c6"), pts, dot: true },
      { color: col("--dim", "#8b97a8"), pts: ptsContent }
    ], { xmin: 0, xmax: 16, ymin: 0, ymax: 1.1, markX: Math.abs(m - n), xlabel: "relative distance (m − n)" });
  }

  /* ================= 05 SERVING ================= */
  const presets = {
    gpt3: { L: 96, h: 96, d: 128, g: 96, c: 512, r: 64 },
    llama70: { L: 80, h: 64, d: 128, g: 8, c: 512, r: 64 },
    ds3: { L: 61, h: 128, d: 128, g: 8, c: 512, r: 64 },
  };
  function applyPreset(name) {
    if (name === "custom") return;
    const p = presets[name]; if (!p) return;
    $("sv-L").value = p.L; $("sv-h").value = p.h; $("sv-d").value = p.d;
    $("sv-g").value = p.g; $("sv-c").value = p.c;
  }
  function serving() {
    const Ln = +$("sv-L").value, h = +$("sv-h").value, d = +$("sv-d").value;
    const g = +$("sv-g").value, c = +$("sv-c").value, r = 64;
    const ctx = +$("sv-ctx").value, bs = +$("sv-bs").value, be = +$("sv-dtype").value, hbm = +$("sv-hbm").value;
    $("sv-L-l").textContent = Ln; $("sv-h-l").textContent = h; $("sv-d-l").textContent = d;
    $("sv-g-l").textContent = g; $("sv-c-l").textContent = c; $("sv-r-l").textContent = r;
    $("sv-ctx-l").textContent = fmtInt(ctx); $("sv-bs-l").textContent = bs;
    $("sv-hbm-l").textContent = hbm; $("sv-hbm-t").textContent = hbm;

    const cfg = { nHeads: h, headDim: d, kvHeads: g, latentDim: c, ropeDim: r };
    const methods = ["mha", "mqa", "gqa", "mla"];
    const perTok = {}; // bytes/token full model
    methods.forEach(mn => { perTok[mn] = L.kvBytesPerTokenPerLayer(mn, cfg, be) * Ln; });

    $("sv-mla-tok").innerHTML = fmtKB(perTok.mla) + ' <small>KB</small>';
    $("sv-mha-tok").innerHTML = fmtKB(perTok.mha) + ' <small>KB</small>';
    $("sv-save").textContent = (perTok.mha / perTok.mla).toFixed(1) + "× less";
    $("sv-work").innerHTML = (perTok.mla * ctx * bs / 1024 ** 3).toFixed(2) + ' <small>GB</small>';

    // bar chart
    const colors = { mha: col("--mha", "#ff8f6b"), mqa: col("--mqa", "#f2c14e"), gqa: col("--gqa", "#6bb6ff"), mla: col("--mla", "#57e2c6") };
    V.barChart($("sv-bar"), [{
      label: "cache / token (all layers)",
      bars: methods.map(mn => ({ name: mn, color: colors[mn], value: perTok[mn] }))
    }], { logScale: true, valueFmt: (v) => v >= 1024 ? (v / 1024).toFixed(0) + "K" : v.toFixed(0) });

    // table: what fits
    const budget = hbm * 1024 ** 3;
    const tb = $("sv-table"); tb.innerHTML = "";
    methods.forEach(mn => {
      const maxTok = Math.floor(budget / perTok[mn]);
      const users = Math.floor(maxTok / ctx);
      const ratio = perTok.mha / perTok[mn];
      const tr = document.createElement("tr");
      tr.innerHTML = `<td><span class="pill" style="background:${colors[mn]}22;color:${colors[mn]}">${mn.toUpperCase()}</span></td>`
        + `<td>${fmtKB(perTok[mn])} KB</td>`
        + `<td>${fmtInt(maxTok)}</td>`
        + `<td>${fmtInt(users)}</td>`
        + `<td>${ratio === 1 ? "—" : ratio.toFixed(1) + "×"}</td>`;
      tb.appendChild(tr);
    });
    const mlaUsers = Math.floor(Math.floor(budget / perTok.mla) / ctx);
    const mhaUsers = Math.floor(Math.floor(budget / perTok.mha) / ctx);
    $("sv-note").innerHTML = `At <b>${fmtInt(ctx)}</b>-token context on <b>${hbm} GB</b>, MLA serves <b class="accent">${fmtInt(mlaUsers)}</b> concurrent users vs. <b>${fmtInt(mhaUsers)}</b> for MHA — a <b class="accent">${(mlaUsers / Math.max(1, mhaUsers)).toFixed(1)}×</b> gain in serving capacity from the cache alone.`;
  }

  /* ================= wiring ================= */
  function bindRange(ids, fn) { ids.forEach(id => { const el = $(id); if (el) el.addEventListener("input", fn); }); }

  function initModules() {
    // overview
    bindRange(["ov-ctx", "ov-bs"], overview); overview();
    // zoo
    document.querySelectorAll("#zoo-variant button").forEach(b => b.addEventListener("click", () => {
      document.querySelectorAll("#zoo-variant button").forEach(x => x.classList.remove("active"));
      b.classList.add("active"); zoo.variant = b.dataset.v; zooRun();
    }));
    bindRange(["zoo-h", "zoo-d", "zoo-g", "zoo-c", "zoo-t"], zooRun); zooRun();
    // compress
    bindRange(["cmp-d", "cmp-t", "cmp-c", "cmp-rho"], compress); compress();
    // rope
    bindRange(["rope-m", "rope-n", "rope-th"], rope); rope();
    // serving
    $("sv-preset").addEventListener("change", (e) => { applyPreset(e.target.value); serving(); });
    bindRange(["sv-L", "sv-h", "sv-d", "sv-g", "sv-c", "sv-ctx", "sv-bs", "sv-hbm"], () => { $("sv-preset").value = "custom"; serving(); });
    $("sv-dtype").addEventListener("change", serving);
    applyPreset("ds3"); serving();

    // redraw active module's canvases on resize
    let rz; window.addEventListener("resize", () => { clearTimeout(rz); rz = setTimeout(redrawActive, 150); });
  }

  function redrawActive() {
    const active = document.querySelector(".module.active");
    if (!active) return;
    ({ overview, zoo: zooRun, compress, rope, serving }[active.id] || function () {})();
  }

  global.LCLModules = { initModules, redrawActive };
})(window);
