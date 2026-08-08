/* NestedLearnLab core — dependency-free math, NN, and canvas plotting.
   Everything here runs live in the browser. No external libraries. */
(function (global) {
  "use strict";

  // ---------- seeded RNG (mulberry32) ----------
  function makeRNG(seed) {
    let a = seed >>> 0;
    const r = function () {
      a |= 0; a = (a + 0x6D2B79F5) | 0;
      let t = Math.imul(a ^ (a >>> 15), 1 | a);
      t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
      return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
    };
    r.normal = function (mu, sd) {
      // Box-Muller
      let u = 0, v = 0;
      while (u === 0) u = r();
      while (v === 0) v = r();
      const n = Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * v);
      return (mu || 0) + (sd == null ? 1 : sd) * n;
    };
    r.pick = function (arr) { return arr[Math.floor(r() * arr.length)]; };
    return r;
  }

  // ---------- small vector/matrix helpers (flat arrays) ----------
  function zeros(n) { return new Float64Array(n); }
  function dot(a, b) { let s = 0; for (let i = 0; i < a.length; i++) s += a[i] * b[i]; return s; }
  function clamp(x, lo, hi) { return x < lo ? lo : x > hi ? hi : x; }

  function tanh(x) { return Math.tanh(x); }
  function dtanh(y) { return 1 - y * y; }            // derivative given y=tanh(x)
  function relu(x) { return x > 0 ? x : 0; }
  function sigmoid(x) { return 1 / (1 + Math.exp(-x)); }
  function softmax2(a, b) { const m = Math.max(a, b); const ea = Math.exp(a - m), eb = Math.exp(b - m); const s = ea + eb; return [ea / s, eb / s]; }

  // ---------- Dense MLP with manual backprop (tanh hidden, softmax head) ----------
  // layers: array of layer sizes, e.g. [2,16,16,2]. Classification with C outputs.
  function MLP(sizes, rng) {
    this.sizes = sizes.slice();
    this.L = sizes.length - 1;
    this.W = []; this.b = [];
    rng = rng || makeRNG(1);
    for (let l = 0; l < this.L; l++) {
      const nin = sizes[l], nout = sizes[l + 1];
      const w = new Float64Array(nin * nout);
      const scale = Math.sqrt(2 / (nin + nout));
      for (let i = 0; i < w.length; i++) w[i] = rng.normal(0, scale);
      this.W.push(w); this.b.push(new Float64Array(nout));
    }
  }
  MLP.prototype.forwardCache = function (x) {
    // returns {acts:[x, h1, ..., logits], probs}
    const acts = [x];
    let a = x;
    for (let l = 0; l < this.L; l++) {
      const nin = this.sizes[l], nout = this.sizes[l + 1];
      const w = this.W[l], b = this.b[l];
      const z = new Float64Array(nout);
      for (let j = 0; j < nout; j++) {
        let s = b[j];
        for (let i = 0; i < nin; i++) s += a[i] * w[j * nin + i];
        z[j] = s;
      }
      if (l < this.L - 1) { for (let j = 0; j < nout; j++) z[j] = tanh(z[j]); }
      acts.push(z);
      a = z;
    }
    // softmax on final
    const logits = acts[acts.length - 1];
    const probs = softmaxN(logits);
    return { acts: acts, probs: probs };
  };
  MLP.prototype.predict = function (x) { return this.forwardCache(x).probs; };
  MLP.prototype.argmax = function (x) {
    const p = this.predict(x); let bi = 0; for (let i = 1; i < p.length; i++) if (p[i] > p[bi]) bi = i; return bi;
  };
  // Accumulate gradients for one sample into gW,gb. Returns loss.
  MLP.prototype.backprop = function (x, y, gW, gb) {
    const fc = this.forwardCache(x);
    const acts = fc.acts, probs = fc.probs;
    const C = probs.length;
    // dL/dlogits = probs - onehot(y)
    let delta = new Float64Array(C);
    for (let j = 0; j < C; j++) delta[j] = probs[j] - (j === y ? 1 : 0);
    const loss = -Math.log(Math.max(probs[y], 1e-12));
    for (let l = this.L - 1; l >= 0; l--) {
      const nin = this.sizes[l], nout = this.sizes[l + 1];
      const ain = acts[l];
      const gw = gW[l], gbb = gb[l], w = this.W[l];
      for (let j = 0; j < nout; j++) {
        const d = delta[j];
        gbb[j] += d;
        for (let i = 0; i < nin; i++) gw[j * nin + i] += d * ain[i];
      }
      if (l > 0) {
        const prev = acts[l]; // = tanh output of layer l-1
        const nd = new Float64Array(nin);
        for (let i = 0; i < nin; i++) {
          let s = 0;
          for (let j = 0; j < nout; j++) s += delta[j] * w[j * nin + i];
          nd[i] = s * dtanh(prev[i]);
        }
        delta = nd;
      }
    }
    return loss;
  };
  MLP.prototype.zeroGrad = function () {
    const gW = [], gb = [];
    for (let l = 0; l < this.L; l++) { gW.push(new Float64Array(this.W[l].length)); gb.push(new Float64Array(this.b[l].length)); }
    return { gW: gW, gb: gb };
  };
  MLP.prototype.clone = function () {
    const m = Object.create(MLP.prototype);
    m.sizes = this.sizes.slice(); m.L = this.L;
    m.W = this.W.map(function (w) { return w.slice(); });
    m.b = this.b.map(function (b) { return b.slice(); });
    return m;
  };
  function softmaxN(logits) {
    let m = -Infinity; for (let i = 0; i < logits.length; i++) if (logits[i] > m) m = logits[i];
    let s = 0; const out = new Float64Array(logits.length);
    for (let i = 0; i < logits.length; i++) { out[i] = Math.exp(logits[i] - m); s += out[i]; }
    for (let i = 0; i < out.length; i++) out[i] /= s;
    return out;
  }

  // ---------- canvas plotting toolkit ----------
  function Plot(canvas) {
    this.c = canvas;
    this.fit();
  }
  Plot.prototype.fit = function () {
    const c = this.c;
    const dpr = global.devicePixelRatio || 1;
    const rect = c.getBoundingClientRect();
    const w = Math.max(1, Math.round((rect.width || c.clientWidth || 300)));
    const h = Math.max(1, Math.round((rect.height || c.clientHeight || 200)));
    c.width = w * dpr; c.height = h * dpr;
    const ctx = c.getContext("2d");
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    this.ctx = ctx; this.w = w; this.h = h;
    return this;
  };
  Plot.prototype.clear = function (bg) {
    const x = this.ctx; x.save(); x.setTransform(global.devicePixelRatio || 1, 0, 0, global.devicePixelRatio || 1, 0, 0);
    x.fillStyle = bg || "#0b1020"; x.fillRect(0, 0, this.w, this.h); x.restore();
  };
  // draw multiple line series. series: [{data:[...], color, label}], scaled to [ymin,ymax]
  Plot.prototype.lines = function (series, opts) {
    opts = opts || {};
    const x = this.ctx, w = this.w, h = this.h;
    const padL = 42, padR = 10, padT = 12, padB = 24;
    let n = 0, ymin = opts.ymin, ymax = opts.ymax;
    for (const s of series) { n = Math.max(n, s.data.length); }
    if (ymin == null || ymax == null) {
      let lo = Infinity, hi = -Infinity;
      for (const s of series) for (const v of s.data) { if (v < lo) lo = v; if (v > hi) hi = v; }
      if (!isFinite(lo)) { lo = 0; hi = 1; }
      if (ymin == null) ymin = lo; if (ymax == null) ymax = hi;
    }
    if (ymax - ymin < 1e-9) ymax = ymin + 1;
    const nx = Math.max(2, opts.xmax || n);
    const X = i => padL + (i / (nx - 1)) * (w - padL - padR);
    const Y = v => padT + (1 - (v - ymin) / (ymax - ymin)) * (h - padT - padB);
    // grid + axes
    x.strokeStyle = "rgba(120,140,180,0.15)"; x.lineWidth = 1; x.font = "10px ui-monospace,monospace"; x.fillStyle = "rgba(150,170,200,0.7)";
    for (let g = 0; g <= 4; g++) {
      const yy = padT + g / 4 * (h - padT - padB);
      x.beginPath(); x.moveTo(padL, yy); x.lineTo(w - padR, yy); x.stroke();
      const val = ymax - g / 4 * (ymax - ymin);
      x.fillText(fmt(val), 4, yy + 3);
    }
    for (const s of series) {
      if (!s.data.length) continue;
      x.strokeStyle = s.color; x.lineWidth = s.width || 2; x.beginPath();
      for (let i = 0; i < s.data.length; i++) { const px = X(i), py = Y(s.data[i]); if (i === 0) x.moveTo(px, py); else x.lineTo(px, py); }
      x.stroke();
    }
    if (opts.legend !== false) {
      let ly = padT + 2;
      for (const s of series) {
        if (!s.label) continue;
        x.fillStyle = s.color; x.fillRect(w - padR - 120, ly, 10, 3);
        x.fillStyle = "rgba(200,215,240,0.9)"; x.fillText(s.label, w - padR - 105, ly + 4);
        ly += 13;
      }
    }
    if (opts.xlabel) { x.fillStyle = "rgba(150,170,200,0.7)"; x.fillText(opts.xlabel, w / 2 - 20, h - 6); }
  };
  Plot.prototype.scatter = function (pts, opts) {
    // pts: [{x,y,c}], domain in data coords opts.xr=[a,b], yr=[a,b]
    opts = opts || {}; const x = this.ctx, w = this.w, h = this.h;
    const pad = 8; const xr = opts.xr || [-3, 3], yr = opts.yr || [-3, 3];
    const X = v => pad + (v - xr[0]) / (xr[1] - xr[0]) * (w - 2 * pad);
    const Y = v => pad + (1 - (v - yr[0]) / (yr[1] - yr[0])) * (h - 2 * pad);
    for (const p of pts) { x.fillStyle = p.c; x.beginPath(); x.arc(X(p.x), Y(p.y), opts.r || 2.4, 0, 6.2832); x.fill(); }
  };
  // heatmap from function f(gx,gy)->value in [0,1]; colormap fn v->[r,g,b]
  Plot.prototype.field = function (f, opts) {
    opts = opts || {}; const step = opts.step || 6; const x = this.ctx, w = this.w, h = this.h;
    const xr = opts.xr || [0, 1], yr = opts.yr || [0, 1]; const cmap = opts.cmap || cmapViridis;
    for (let py = 0; py < h; py += step) {
      for (let px = 0; px < w; px += step) {
        const gx = xr[0] + (px / w) * (xr[1] - xr[0]);
        const gy = yr[0] + (1 - py / h) * (yr[1] - yr[0]);
        const v = f(gx, gy);
        const c = cmap(clamp(v, 0, 1));
        x.fillStyle = "rgb(" + c[0] + "," + c[1] + "," + c[2] + ")";
        x.fillRect(px, py, step, step);
      }
    }
  };
  // matrix heatmap: M flat, rows x cols, values auto-scaled symmetric
  Plot.prototype.matrix = function (M, rows, cols, opts) {
    opts = opts || {}; const x = this.ctx, w = this.w, h = this.h;
    let amax = opts.amax; if (amax == null) { amax = 1e-6; for (let i = 0; i < M.length; i++) amax = Math.max(amax, Math.abs(M[i])); }
    const cw = w / cols, ch = h / rows; const cmap = opts.cmap || cmapDiverge;
    for (let r = 0; r < rows; r++) for (let cc = 0; cc < cols; cc++) {
      const v = M[r * cols + cc] / amax; const col = cmap(clamp((v + 1) / 2, 0, 1));
      x.fillStyle = "rgb(" + col[0] + "," + col[1] + "," + col[2] + ")";
      x.fillRect(cc * cw, r * ch, Math.ceil(cw), Math.ceil(ch));
    }
  };
  Plot.prototype.point = function (dx, dy, xr, yr, color, r) {
    const x = this.ctx, w = this.w, h = this.h, pad = 8;
    const X = pad + (dx - xr[0]) / (xr[1] - xr[0]) * (w - 2 * pad);
    const Y = pad + (1 - (dy - yr[0]) / (yr[1] - yr[0])) * (h - 2 * pad);
    x.fillStyle = color; x.beginPath(); x.arc(X, Y, r || 4, 0, 6.2832); x.fill();
  };
  Plot.prototype.path = function (pts, xr, yr, color) {
    const x = this.ctx, w = this.w, h = this.h, pad = 8;
    const X = v => pad + (v - xr[0]) / (xr[1] - xr[0]) * (w - 2 * pad);
    const Y = v => pad + (1 - (v - yr[0]) / (yr[1] - yr[0])) * (h - 2 * pad);
    x.strokeStyle = color; x.lineWidth = 2; x.beginPath();
    for (let i = 0; i < pts.length; i++) { if (i === 0) x.moveTo(X(pts[i][0]), Y(pts[i][1])); else x.lineTo(X(pts[i][0]), Y(pts[i][1])); }
    x.stroke();
  };
  Plot.prototype.bars = function (vals, opts) {
    opts = opts || {}; const x = this.ctx, w = this.w, h = this.h; const n = vals.length; if (!n) return;
    let amax = opts.amax; if (amax == null) { amax = 1e-6; for (const v of vals) amax = Math.max(amax, Math.abs(v)); }
    const bw = w / n; const mid = h / 2;
    for (let i = 0; i < n; i++) {
      const v = vals[i] / amax; const bh = v * (h / 2 - 2);
      x.fillStyle = v >= 0 ? (opts.pos || "#39d0d8") : (opts.neg || "#e2657a");
      x.fillRect(i * bw + 1, mid - Math.max(0, bh), bw - 2, Math.abs(bh));
    }
    x.strokeStyle = "rgba(150,170,200,0.3)"; x.beginPath(); x.moveTo(0, mid); x.lineTo(w, mid); x.stroke();
  };

  function cmapViridis(t) {
    // compact viridis approximation
    const stops = [[68, 1, 84], [59, 82, 139], [33, 145, 140], [94, 201, 98], [253, 231, 37]];
    const p = clamp(t, 0, 1) * (stops.length - 1); const i = Math.floor(p), f = p - i;
    const a = stops[i], b = stops[Math.min(i + 1, stops.length - 1)];
    return [Math.round(a[0] + (b[0] - a[0]) * f), Math.round(a[1] + (b[1] - a[1]) * f), Math.round(a[2] + (b[2] - a[2]) * f)];
  }
  function cmapDiverge(t) {
    // blue - dark - teal (for signed matrices), t in [0,1], 0.5 = zero
    const neg = [226, 101, 122], zero = [16, 22, 40], pos = [57, 208, 216];
    if (t < 0.5) { const f = t / 0.5; return mix(neg, zero, f); }
    const f = (t - 0.5) / 0.5; return mix(zero, pos, f);
  }
  function cmapHeat(t) {
    const stops = [[16, 22, 40], [40, 60, 120], [80, 160, 200], [120, 230, 180], [240, 240, 160]];
    const p = clamp(t, 0, 1) * (stops.length - 1); const i = Math.floor(p), f = p - i;
    return mix(stops[i], stops[Math.min(i + 1, stops.length - 1)], f);
  }
  function mix(a, b, f) { return [Math.round(a[0] + (b[0] - a[0]) * f), Math.round(a[1] + (b[1] - a[1]) * f), Math.round(a[2] + (b[2] - a[2]) * f)]; }

  function fmt(v) {
    if (!isFinite(v)) return "–";
    const a = Math.abs(v);
    if (a === 0) return "0";
    if (a < 0.001 || a >= 10000) return v.toExponential(1);
    if (a < 1) return v.toFixed(3);
    if (a < 100) return v.toFixed(2);
    return v.toFixed(0);
  }

  global.NL = {
    makeRNG, zeros, dot, clamp, tanh, dtanh, relu, sigmoid, softmax2, softmaxN,
    MLP, Plot, cmapViridis, cmapDiverge, cmapHeat, mix, fmt
  };
})(window);
