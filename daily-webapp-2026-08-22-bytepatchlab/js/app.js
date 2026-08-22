/* app.js — wiring for BytePatchLab. Depends on corpus.js, engine.js, patching.js.
 * No frameworks, no fetch. Everything runs on the trained-in-browser byte model. */
(function () {
  "use strict";
  var E = window.ByteEngine, P = window.Patching, C = window.CORPORA;

  /* ---------------- utils ---------------- */
  function $(s, r) { return (r || document).querySelector(s); }
  function $$(s, r) { return Array.prototype.slice.call((r || document).querySelectorAll(s)); }
  function esc(s) { return s.replace(/[&<>"]/g, function (c) { return { "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]; }); }
  function vis(s) { return s.replace(/ /g, "·").replace(/\n/g, "↵"); } // visible space/newline
  var MAXB = 260; // cap bytes processed for interactive views

  function hex2rgb(h) { h = h.replace("#", ""); return [parseInt(h.substr(0, 2), 16), parseInt(h.substr(2, 2), 16), parseInt(h.substr(4, 2), 16)]; }
  function lerp(a, b, t) { return a + (b - a) * t; }
  function rgb(a, b, t) { return "rgb(" + Math.round(lerp(a[0], b[0], t)) + "," + Math.round(lerp(a[1], b[1], t)) + "," + Math.round(lerp(a[2], b[2], t)) + ")"; }
  var STOPS = [[0, hex2rgb("#0b3a54")], [2.7, hex2rgb("#4cc9f0")], [5.3, hex2rgb("#ffd166")], [8, hex2rgb("#ff6b6b")]];
  function entropyColor(h) {
    h = Math.max(0, Math.min(8, h));
    for (var i = 1; i < STOPS.length; i++) {
      if (h <= STOPS[i][0]) { var t = (h - STOPS[i - 1][0]) / (STOPS[i][0] - STOPS[i - 1][0]); return rgb(STOPS[i - 1][1], STOPS[i][1], t); }
    }
    return "rgb(255,107,107)";
  }
  var PATCH_COLORS = ["#1d3a5f", "#2a4d3a", "#4a3a5f", "#5f4a2a", "#2a4d55", "#5f2a3a", "#3a4a2a", "#3a2a5f"];

  // Map each display character to its byte span in the UTF-8 encoding of str.
  function charByteMap(str) {
    var enc = new TextEncoder(), out = [], pos = 0;
    var chars = Array.from(str); // code points
    for (var i = 0; i < chars.length; i++) {
      var len = enc.encode(chars[i]).length;
      out.push({ ch: chars[i], b0: pos, b1: pos + len });
      pos += len;
    }
    return out;
  }

  // Group characters by which patch (byte-range) their first byte falls in.
  function charsIntoPatches(str, patches) {
    var cbm = charByteMap(str), groups = [], gi = 0;
    // Which patch contains byte b?
    function patchOf(b) {
      for (var k = 0; k < patches.length; k++) if (b >= patches[k].start && b < patches[k].end) return k;
      return patches.length - 1;
    }
    var cur = -1, buf = "";
    for (var i = 0; i < cbm.length; i++) {
      var pi = patchOf(cbm[i].b0);
      if (pi !== cur) { if (buf) groups.push({ pi: cur, text: buf }); buf = ""; cur = pi; }
      buf += cbm[i].ch;
    }
    if (buf) groups.push({ pi: cur, text: buf });
    return groups;
  }

  function renderSegments(el, groups, colors) {
    el.innerHTML = groups.map(function (g, i) {
      var c = colors[(g.pi >= 0 ? g.pi : i) % colors.length];
      return '<span class="seg" style="background:' + c + '">' + esc(vis(g.text)) + "</span>";
    }).join("");
  }

  /* ---------------- canvas charts (hi-dpi) ---------------- */
  function prep(cv, h) {
    var dpr = window.devicePixelRatio || 1;
    var w = cv.clientWidth || cv.parentElement.clientWidth || 600;
    h = h || cv.height || 160;
    cv.width = w * dpr; cv.height = h * dpr;
    cv.style.height = h + "px";
    var ctx = cv.getContext("2d"); ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    return { ctx: ctx, w: w, h: h };
  }
  function css(v) { return getComputedStyle(document.documentElement).getPropertyValue(v).trim(); }

  function lineChart(cv, series, opts) {
    opts = opts || {}; var p = prep(cv, opts.height); var ctx = p.ctx, w = p.w, h = p.h;
    var pad = { l: 40, r: 12, t: 14, b: 22 };
    ctx.clearRect(0, 0, w, h);
    var all = series.reduce(function (a, s) { return a.concat(s.data); }, []);
    var mx = opts.max != null ? opts.max : Math.max.apply(null, all.concat([0.001]));
    var mn = opts.min != null ? opts.min : 0;
    var X = function (i, n) { return pad.l + (w - pad.l - pad.r) * (n <= 1 ? 0 : i / (n - 1)); };
    var Y = function (v) { return pad.t + (h - pad.t - pad.b) * (1 - (v - mn) / (mx - mn || 1)); };
    // grid + y labels
    ctx.strokeStyle = css("--line"); ctx.fillStyle = css("--dim"); ctx.font = "10px JetBrains Mono, monospace"; ctx.lineWidth = 1;
    for (var g = 0; g <= 4; g++) {
      var yv = mn + (mx - mn) * g / 4, yy = Y(yv);
      ctx.globalAlpha = .5; ctx.beginPath(); ctx.moveTo(pad.l, yy); ctx.lineTo(w - pad.r, yy); ctx.stroke(); ctx.globalAlpha = 1;
      ctx.fillText(yv.toFixed(1), 4, yy + 3);
    }
    if (opts.hline != null) {
      ctx.strokeStyle = css("--warm"); ctx.setLineDash([5, 4]); ctx.beginPath();
      ctx.moveTo(pad.l, Y(opts.hline)); ctx.lineTo(w - pad.r, Y(opts.hline)); ctx.stroke(); ctx.setLineDash([]);
    }
    series.forEach(function (s) {
      var n = s.data.length; if (!n) return;
      ctx.strokeStyle = s.color; ctx.lineWidth = s.width || 2; ctx.beginPath();
      for (var i = 0; i < n; i++) { var x = X(i, n), y = Y(s.data[i]); if (i === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y); }
      ctx.stroke();
      if (s.fill) { ctx.lineTo(X(n - 1, n), Y(mn)); ctx.lineTo(X(0, n), Y(mn)); ctx.closePath(); ctx.globalAlpha = .12; ctx.fillStyle = s.color; ctx.fill(); ctx.globalAlpha = 1; }
    });
    // boundary ticks
    if (opts.ticks) {
      ctx.strokeStyle = css("--accent"); ctx.lineWidth = 1.5;
      var n2 = opts.ticksN || (series[0] ? series[0].data.length : 0);
      opts.ticks.forEach(function (i) { var x = X(i, n2); ctx.globalAlpha = .8; ctx.beginPath(); ctx.moveTo(x, pad.t); ctx.lineTo(x, h - pad.b); ctx.stroke(); ctx.globalAlpha = 1; });
    }
    if (opts.xlabel) { ctx.fillStyle = css("--dim"); ctx.fillText(opts.xlabel, w - pad.r - ctx.measureText(opts.xlabel).width, h - 6); }
  }

  function barChart(cv, values, opts) {
    opts = opts || {}; var p = prep(cv, opts.height); var ctx = p.ctx, w = p.w, h = p.h;
    var pad = { l: 40, r: 12, t: 14, b: 30 };
    ctx.clearRect(0, 0, w, h);
    var mx = opts.max != null ? opts.max : Math.max.apply(null, values.map(function (v) { return v.value; }).concat([0.001]));
    var n = values.length, bw = (w - pad.l - pad.r) / n * 0.62, gap = (w - pad.l - pad.r) / n;
    ctx.font = "10px JetBrains Mono, monospace";
    ctx.strokeStyle = css("--line"); ctx.globalAlpha = .5;
    for (var g = 0; g <= 4; g++) { var yy = pad.t + (h - pad.t - pad.b) * g / 4; ctx.beginPath(); ctx.moveTo(pad.l, yy); ctx.lineTo(w - pad.r, yy); ctx.stroke(); }
    ctx.globalAlpha = 1;
    values.forEach(function (v, i) {
      var bh = (h - pad.t - pad.b) * (v.value / (mx || 1));
      var x = pad.l + gap * i + (gap - bw) / 2, y = h - pad.b - bh;
      ctx.fillStyle = v.color || css("--accent"); ctx.fillRect(x, y, bw, bh);
      ctx.fillStyle = css("--txt"); ctx.textAlign = "center";
      ctx.fillText(v.valLabel != null ? v.valLabel : v.value, x + bw / 2, y - 4);
      ctx.fillStyle = css("--mut"); ctx.fillText(v.label, x + bw / 2, h - 16);
      if (v.label2) ctx.fillText(v.label2, x + bw / 2, h - 5);
      ctx.textAlign = "left";
    });
  }

  function histChart(cv, sizes, opts) {
    opts = opts || {};
    if (!sizes.length) { prep(cv, opts.height); return; }
    var maxS = Math.max.apply(null, sizes), bins = Math.min(12, Math.max(4, maxS));
    var counts = new Array(bins).fill(0);
    sizes.forEach(function (s) { var b = Math.min(bins - 1, Math.floor((s - 1) / maxS * bins)); counts[b]++; });
    var vals = counts.map(function (c, i) {
      var lo = Math.round(i / bins * maxS) + 1;
      return { value: c, valLabel: c || "", label: "" + lo, color: css("--accent2") };
    });
    barChart(cv, vals, opts);
  }

  /* ---------------- state ---------------- */
  var state = { model: null, kind: "ngram", ngram: null, neural: null, bpe: null, steps: 0, trained: false, lossHist: [] };

  function setStatus() {
    // The patching engine (modules 2-6) is always the robust n-gram model.
    $("#st-engine").textContent = "N-gram (order " + state.ngram.order + ")";
    $("#st-steps").textContent = state.steps.toLocaleString();
    $("#st-state").textContent = state.neural ? "n-gram + neural trained" : "trained";
    var bpb = state.ngram ? state.ngram.bitsPerByte(E.toBytes(window.TRAIN_TEXT).slice(0, 400)) : 0;
    $("#st-bpb").textContent = bpb ? bpb.toFixed(3) : "—";
  }

  function buildBaseModels() {
    // N-gram: instant, always the fallback entropy provider.
    state.ngram = new E.NGramModel(parseInt($("#eng-order").value, 10)).train(E.toBytes(window.TRAIN_TEXT));
    state.bpe = new P.GreedyBPE(150).train(E.toBytes(window.TRAIN_TEXT));
    state.model = state.ngram; state.kind = "ngram"; state.trained = true;
    state.steps = E.toBytes(window.TRAIN_TEXT).length; // bytes counted by the n-gram
  }

  // Per-position router vectors for H-Net chunking. H-Net's real encoder is a
  // recurrent (Mamba) network, so we build a recurrent contextual representation:
  // an EMA over the model's predictive distributions, r_t = a*d_t + (1-a)*r_{t-1}.
  // This collapses predictable runs (adjacent r_t stay similar) and shifts at
  // surprising bytes — which is exactly where cosine-routing then fires.
  function positionVectors(bytes) {
    var vecs = [], r = null, a = 0.3;
    for (var i = 0; i < bytes.length; i++) {
      var d = state.ngram.dist(bytes.slice(0, i));
      if (!r) { r = Float64Array.from(d); }
      else { for (var k = 0; k < r.length; k++) r[k] = a * d[k] + (1 - a) * r[k]; }
      vecs.push(Float64Array.from(r));
    }
    return vecs;
  }

  function bytesOf(str) { var b = E.toBytes(str); return b.length > MAXB ? b.slice(0, MAXB) : b; }
  function mnum(el, items) {
    el.innerHTML = items.map(function (m) {
      return '<div class="m"><div class="lbl">' + m.lbl + '</div><div class="num ' + (m.cls || "") + '">' + m.num + "</div>" + (m.sub ? '<div class="sub2">' + m.sub + "</div>" : "") + "</div>";
    }).join("");
  }

  /* ================= MODULE 1: ENGINE ================= */
  function initEngine() {
    var sel = $("#eng-corpus");
    Object.keys(C).forEach(function (k) { var o = document.createElement("option"); o.value = k; o.textContent = C[k].label; sel.appendChild(o); });
    sel.value = "english";
    $("#eng-model").addEventListener("change", function () {
      var neural = this.value === "neural";
      $("#eng-neural-ctrls").classList.toggle("hidden", !neural);
      $("#eng-ngram-ctrls").classList.toggle("hidden", neural);
      $("#eng-msg").textContent = neural ? "Neural trains for a few seconds — watch bits/byte fall." : "N-gram trains instantly.";
    });
    $("#eng-order").addEventListener("input", function () { $("#eng-order-v").textContent = this.value; });
    $("#eng-hidden").addEventListener("input", function () { $("#eng-hidden-v").textContent = this.value; });
    $("#eng-epochs").addEventListener("input", function () { $("#eng-epochs-v").textContent = this.value; });
    $("#eng-train").addEventListener("click", trainEngine);
    $("#eng-probe").addEventListener("input", probe);
    lineChart($("#eng-loss"), [{ data: state.lossHist.length ? state.lossHist : [0], color: css("--accent") }], { height: 180 });
    probe();
  }

  function trainEngine() {
    var corpus = C[$("#eng-corpus").value].text;
    var text = corpus + "\n" + corpus; // a little repetition helps tiny models
    var bytes = E.toBytes(text);
    var btn = $("#eng-train"); btn.disabled = true;
    if ($("#eng-model").value === "ngram") {
      var order = parseInt($("#eng-order").value, 10);
      state.ngram = new E.NGramModel(order).train(bytes);
      state.model = state.ngram; state.kind = "ngram"; state.steps = bytes.length; state.trained = true;
      // "loss curve": bits/byte as order grows 1..order (shows the value of context)
      state.lossHist = [];
      for (var o = 1; o <= order; o++) state.lossHist.push(new E.NGramModel(o).train(bytes).bitsPerByte(bytes.slice(0, 300)));
      lineChart($("#eng-loss"), [{ data: state.lossHist, color: css("--accent"), fill: true }], { height: 180, xlabel: "n-gram order 1.." + order });
      btn.disabled = false; $("#eng-msg").textContent = "Trained. Higher order = fewer bits/byte (until data runs out)."; setStatus(); probe();
    } else {
      var hidden = parseInt($("#eng-hidden").value, 10), epochs = parseInt($("#eng-epochs").value, 10);
      state.neural = new E.NeuralByteLM({ ctx: 5, embed: 12, hidden: hidden, lr: 0.35 });
      state.model = state.neural; state.kind = "neural"; state.lossHist = [];
      $("#eng-msg").textContent = "Training neural byte-LM…";
      var ep = 0;
      (function step() {
        var loss = state.neural.trainEpoch(bytes);
        state.lossHist.push(loss); state.steps = state.neural.step;
        lineChart($("#eng-loss"), [{ data: state.lossHist, color: css("--accent2"), fill: true }], { height: 180, xlabel: "epoch " + (ep + 1) + "/" + epochs });
        setStatus();
        ep++;
        if (ep < epochs) { requestAnimationFrame(step); }
        else { btn.disabled = false; $("#eng-msg").textContent = "Trained a real net: " + hidden + " hidden units, " + state.steps.toLocaleString() + " SGD steps."; probe(); }
      })();
    }
  }

  function probe() {
    var str = $("#eng-probe").value || "";
    var bytes = bytesOf(str);
    var curve = state.model.entropyCurve(bytes);
    var cbm = charByteMap(str);
    var html = cbm.map(function (c) {
      if (c.b0 >= bytes.length) return "";
      var seg = [];
      for (var b = c.b0; b < Math.min(c.b1, bytes.length); b++) seg.push(curve[b]);
      var hAvg = seg.reduce(function (a, x) { return a + x; }, 0) / (seg.length || 1);
      return '<span style="background:' + entropyColor(hAvg) + ';color:' + (hAvg > 4 ? "#1a0a0a" : "#eaf6ff") + '" title="' + hAvg.toFixed(2) + ' bits">' + esc(vis(c.ch)) + "</span>";
    }).join("");
    $("#eng-heat").innerHTML = html || '<span class="hint">type above…</span>';
    var mean = 0; for (var i = 0; i < curve.length; i++) mean += curve[i]; mean = curve.length ? mean / curve.length : 0;
    var mx = curve.length ? Math.max.apply(null, Array.prototype.slice.call(curve)) : 0;
    mnum($("#eng-metrics"), [
      { lbl: "Bytes", num: bytes.length },
      { lbl: "Mean entropy", num: mean.toFixed(2), sub: "bits / byte" },
      { lbl: "Peak entropy", num: mx.toFixed(2), sub: "bits" },
      { lbl: "Bits / byte (model)", num: state.model.bitsPerByte(bytes).toFixed(2), cls: "warn" }
    ]);
  }

  /* ================= MODULE 2: BLT ================= */
  function initBLT() {
    $("#blt-theta").addEventListener("input", function () { $("#blt-theta-v").textContent = (+this.value).toFixed(1); renderBLT(); });
    $("#blt-scheme").addEventListener("change", function () {
      var mono = this.value === "mono";
      $("#blt-theta").min = mono ? "0.1" : "0.2"; $("#blt-theta").max = mono ? "3" : "6";
      $("#blt-theta").value = mono ? "0.8" : "2.5"; $("#blt-theta-v").textContent = (+$("#blt-theta").value).toFixed(1);
      renderBLT();
    });
    $("#blt-text").addEventListener("input", renderBLT);
  }
  function renderBLT() {
    var str = $("#blt-text").value; var bytes = bytesOf(str);
    var curve = state.ngram.entropyCurve(bytes);
    var scheme = $("#blt-scheme").value, thr = +$("#blt-theta").value;
    var patches = scheme === "mono" ? P.patchByMonotonic(curve, thr) : P.patchByGlobal(curve, thr);
    renderSegments($("#blt-view"), charsIntoPatches(str, patches), PATCH_COLORS);
    var ticks = patches.slice(1).map(function (p) { return p.start; });
    lineChart($("#blt-curve"), [{ data: Array.prototype.slice.call(curve), color: css("--accent2"), fill: true, width: 2 }],
      { height: 170, hline: scheme === "global" ? thr : null, ticks: ticks, ticksN: bytes.length, max: 8 });
    var st = P.patchStats(patches, bytes.length);
    mnum($("#blt-metrics"), [
      { lbl: "Patches", num: st.count, cls: "warn" },
      { lbl: "Bytes / patch", num: st.compression.toFixed(2), sub: "avg compression", cls: "good" },
      { lbl: "Patch size σ", num: st.std.toFixed(1), sub: "min " + st.minSize + " · max " + st.maxSize },
      { lbl: "Latent steps saved", num: (bytes.length - st.count), sub: "vs per-byte", cls: "good" }
    ]);
    histChart($("#blt-hist"), st.sizes, { height: 120 });
  }

  /* ================= MODULE 3: VS ================= */
  function initVS() {
    $("#vs-theta").addEventListener("input", function () { $("#vs-theta-v").textContent = (+this.value).toFixed(1); renderVS(); });
    $("#vs-text").addEventListener("input", renderVS);
  }
  function renderVS() {
    var str = $("#vs-text").value; var bytes = bytesOf(str);
    // BPE
    var spans = state.bpe.segments(bytes);
    var bpePatches = spans.map(function (s) { return { start: s.start, end: s.end }; });
    renderSegments($("#vs-bpe"), charsIntoPatches(str, bpePatches), PATCH_COLORS);
    // BLT
    var curve = state.ngram.entropyCurve(bytes);
    var patches = P.patchByGlobal(curve, +$("#vs-theta").value);
    renderSegments($("#vs-blt"), charsIntoPatches(str, patches), PATCH_COLORS);
    $("#vs-tokn").textContent = spans.length + " tokens";
    $("#vs-patchn").textContent = patches.length + " patches";
    var byteLevel = bytes.length;
    barChart($("#vs-bars"), [
      { value: byteLevel, label: "byte-level", label2: "(no merge)", color: css("--hot") },
      { value: spans.length, label: "BPE", label2: "vocab " + (256 + state.bpe.merges.length), color: css("--warm") },
      { value: patches.length, label: "BLT", label2: "adaptive", color: css("--accent") }
    ], { height: 180 });
    mnum($("#vs-metrics"), [
      { lbl: "Bytes", num: byteLevel },
      { lbl: "BPE bytes/token", num: (byteLevel / spans.length).toFixed(2), cls: "warn" },
      { lbl: "BLT bytes/patch", num: (byteLevel / patches.length).toFixed(2), cls: "good" },
      { lbl: "BPE vocab needed", num: (256 + state.bpe.merges.length).toLocaleString(), sub: "BLT vocab = 256 (bytes)", cls: "bad" }
    ]);
  }

  /* ================= MODULE 4: COMPUTE ================= */
  function initCompute() {
    $("#cmp-theta").addEventListener("input", function () { $("#cmp-theta-v").textContent = (+this.value).toFixed(1); renderCompute(); });
    $("#cmp-text").addEventListener("input", renderCompute);
  }
  function renderCompute() {
    var str = $("#cmp-text").value; var bytes = bytesOf(str);
    var curve = state.ngram.entropyCurve(bytes);
    var patches = P.patchByGlobal(curve, +$("#cmp-theta").value);
    // Per-byte compute for BLT: light local cost L each byte + heavy latent cost G at each boundary.
    var L = 1, G = 12;
    var boundarySet = {}; patches.forEach(function (p) { boundarySet[p.start] = 1; });
    var perByte = [];
    for (var i = 0; i < bytes.length; i++) perByte.push(L + (boundarySet[i] ? G : 0));
    lineChart($("#cmp-map"), [{ data: perByte, color: css("--purple"), fill: true, width: 2 }], { height: 150, max: L + G, xlabel: "FLOPs / byte (relative)" });
    // Budgets
    var bltCost = bytes.length * L + patches.length * G;
    var byteCost = bytes.length * (L + G); // heavy step every byte
    var tokSpans = state.bpe.segments(bytes);
    var tokCost = bytes.length * L + tokSpans.length * G;
    barChart($("#cmp-budget"), [
      { value: byteCost, label: "pure byte", color: css("--hot") },
      { value: tokCost, label: "tokenizer", color: css("--warm") },
      { value: bltCost, label: "BLT", color: css("--accent") }
    ], { height: 170 });
    mnum($("#cmp-metrics"), [
      { lbl: "BLT total FLOPs", num: bltCost, sub: "relative units", cls: "good" },
      { lbl: "vs pure byte", num: (100 * (1 - bltCost / byteCost)).toFixed(0) + "%", sub: "compute saved", cls: "good" },
      { lbl: "Latent fires", num: patches.length + " / " + bytes.length, sub: "boundaries / bytes" },
      { lbl: "Heavy:light ratio", num: G + ":" + L, sub: "latent : local" }
    ]);
  }

  /* ================= MODULE 5: ROBUSTNESS ================= */
  var robClean = "";
  function initRobust() {
    robClean = $("#rob-text").value;
    $("#rob-text").addEventListener("input", function () { robClean = this.value; applyAttack("reset"); });
    $$("#mod-robust .attacks .btn").forEach(function (b) { b.addEventListener("click", function () { applyAttack(b.getAttribute("data-atk")); }); });
    applyAttack("reset");
  }
  function attackText(kind, s) {
    var chars = Array.from(s), out = [];
    for (var i = 0; i < chars.length; i++) {
      var c = chars[i];
      if (kind === "typos") { if (/[a-z]/.test(c) && Math.random() < 0.18) { out.push(String.fromCharCode(97 + ((c.charCodeAt(0) - 97 + 1) % 26))); continue; } }
      else if (kind === "leet") { var map = { a: "4", e: "3", o: "0", i: "1", s: "5", t: "7" }; if (map[c] && Math.random() < 0.6) { out.push(map[c]); continue; } }
      else if (kind === "unicode") { var um = { a: "à", e: "é", o: "ö", u: "ü", n: "ñ", c: "ç", s: "ß" }; if (um[c] && Math.random() < 0.5) { out.push(um[c]); continue; } }
      else if (kind === "repeat") { if (/[a-z]/.test(c) && Math.random() < 0.22) { out.push(c + c + c); continue; } }
      else if (kind === "zalgo") { if (/[a-z]/.test(c) && Math.random() < 0.4) { out.push(c + "̣́"); continue; } }
      out.push(c);
    }
    return out.join("");
  }
  var robText = "", robKind = "reset";
  function applyAttack(kind) {
    // Generate (randomised) perturbation once, then render deterministically from it.
    robKind = kind;
    robText = kind === "reset" ? robClean : attackText(kind, robClean);
    renderRobust();
  }
  function renderRobust() {
    var text = robText, kind = robKind;
    $("#rob-perturbed").textContent = text;
    var bytes = bytesOf(text);
    var cleanBytes = bytesOf(robClean);
    // Count BPE single-byte "fallback" tokens: the real OOV signature — anything
    // the fixed vocabulary can't merge collapses to length-1 tokens.
    function singleBytes(sp) { var c = 0; for (var i = 0; i < sp.length; i++) if (sp[i].end - sp[i].start === 1) c++; return c; }
    var seg = state.bpe.segments(bytes), segC = state.bpe.segments(cleanBytes);
    var tok = seg.length, tokClean = segC.length;
    var oov = singleBytes(seg), oovClean = singleBytes(segC);
    var curve = state.ngram.entropyCurve(bytes);
    var patches = P.patchByGlobal(curve, 2.5).length;
    var patchesClean = P.patchByGlobal(state.ngram.entropyCurve(cleanBytes), 2.5).length;
    var oovBlow = oovClean ? (oov / oovClean) : (oov ? oov : 1);
    $("#rob-bpe").innerHTML = "<h4>BPE tokenizer (fixed vocab)</h4>" +
      '<div class="metrics"><div class="m"><div class="lbl">Tokens</div><div class="num bad">' + tok + '</div><div class="sub2">clean: ' + tokClean + '</div></div>' +
      '<div class="m"><div class="lbl">OOV single-byte fallbacks</div><div class="num bad">' + oov + '</div><div class="sub2">clean: ' + oovClean + '</div></div></div>';
    $("#rob-blt").innerHTML = "<h4>BLT byte patches (vocab-free)</h4>" +
      '<div class="metrics"><div class="m"><div class="lbl">Patches</div><div class="num good">' + patches + '</div><div class="sub2">clean: ' + patchesClean + '</div></div>' +
      '<div class="m"><div class="lbl">OOV fallbacks</div><div class="num good">0</div><div class="sub2">impossible — no vocab</div></div></div>';
    barChart($("#rob-bars"), [
      { value: oovClean, valLabel: "" + oovClean, label: "BPE clean", label2: "OOV bytes", color: css("--warm") },
      { value: oov, valLabel: "" + oov, label: "BPE attacked", label2: "OOV bytes", color: css("--hot") },
      { value: 0, valLabel: "0", label: "BLT", label2: "OOV bytes", color: css("--accent") }
    ], { height: 160, max: Math.max(3, oov, oovClean) * 1.2 });
    mnum($("#rob-note"), [
      { lbl: "Attack", num: kind === "reset" ? "none" : kind },
      { lbl: "BPE OOV explosion", num: oovBlow.toFixed(2) + "×", cls: "bad", sub: "fixed vocab falls back to raw bytes" },
      { lbl: "BLT vocab", num: "256", sub: "every byte is in-vocab", cls: "good" }
    ]);
  }

  /* ================= MODULE 6: H-NET ================= */
  function initHNet() {
    $("#hnet-tau").addEventListener("input", function () { $("#hnet-tau-v").textContent = (+this.value).toFixed(2); renderHNet(); });
    $("#hnet-text").addEventListener("input", renderHNet);
  }
  function renderHNet() {
    $("#hnet-req").textContent = "Router vectors = a recurrent (Mamba-style) EMA over the byte model's contextual distributions; boundaries come from cosine-routing, not an entropy threshold — the key difference from Module 2.";
    var str = $("#hnet-text").value; var bytes = bytesOf(str);
    var vecs = positionVectors(bytes);
    var tau = +$("#hnet-tau").value;
    var dc = P.dynamicChunk(vecs, tau);
    lineChart($("#hnet-prob"), [{ data: Array.prototype.slice.call(dc.probs), color: css("--green"), fill: true }],
      { height: 150, hline: tau, max: 1, ticks: dc.patches.slice(1).map(function (p) { return p.start; }), ticksN: bytes.length });
    renderSegments($("#hnet-l1"), charsIntoPatches(str, dc.patches), PATCH_COLORS);
    // Level 2: chunk the chunk-boundary vectors again (hierarchy).
    var chunkVecs = dc.patches.map(function (p) {
      // mean of member vectors
      var acc = null, cnt = 0;
      for (var i = p.start; i < p.end; i++) { var v = vecs[i]; if (!acc) acc = new Float64Array(v.length); for (var d = 0; d < v.length; d++) acc[d] += v[d]; cnt++; }
      if (acc) for (var d2 = 0; d2 < acc.length; d2++) acc[d2] /= (cnt || 1);
      return acc || new Float64Array(1);
    });
    var dc2 = P.dynamicChunk(chunkVecs, Math.max(0.1, tau - 0.1));
    // Map level-2 chunks (over patch indices) back to byte ranges.
    var superPatches = dc2.patches.map(function (sp) {
      return { start: dc.patches[sp.start].start, end: dc.patches[sp.end - 1].end };
    });
    renderSegments($("#hnet-l2"), charsIntoPatches(str, superPatches), PATCH_COLORS);
    var ratio = bytes.length / (dc.patches.length || 1);
    mnum($("#hnet-metrics"), [
      { lbl: "L1 chunks", num: dc.patches.length, cls: "good" },
      { lbl: "Compression ratio", num: ratio.toFixed(2), sub: "bytes / chunk" },
      { lbl: "L2 super-chunks", num: superPatches.length, sub: "hierarchy level 2", cls: "warn" },
      { lbl: "Mean boundary p", num: (Array.prototype.reduce.call(dc.probs, function (a, b) { return a + b; }, 0) / (bytes.length || 1)).toFixed(2) }
    ]);
  }

  /* ---------------- nav ---------------- */
  function initNav() {
    var rendered = { engine: true };
    $$(".navbtn").forEach(function (b) {
      b.addEventListener("click", function () {
        $$(".navbtn").forEach(function (x) { x.classList.remove("active"); });
        $$(".mod").forEach(function (x) { x.classList.remove("active"); });
        b.classList.add("active");
        var m = b.getAttribute("data-mod");
        $("#mod-" + m).classList.add("active");
        // (re)render on show
        ({ engine: probe, blt: renderBLT, vs: renderVS, compute: renderCompute, robust: renderRobust, hnet: renderHNet }[m] || function () {})();
        rendered[m] = true;
      });
    });
  }

  /* ---------------- boot ---------------- */
  function boot() {
    buildBaseModels();
    initEngine(); initBLT(); initVS(); initCompute(); initRobust(); initHNet(); initNav();
    setStatus();
    // pre-render module 1 heat
    probe();
    window.addEventListener("resize", function () {
      var active = $(".navbtn.active").getAttribute("data-mod");
      ({ engine: probe, blt: renderBLT, vs: renderVS, compute: renderCompute, robust: renderRobust, hnet: renderHNet }[active] || function () {})();
    });
  }
  if (document.readyState === "loading") document.addEventListener("DOMContentLoaded", boot); else boot();
})();
