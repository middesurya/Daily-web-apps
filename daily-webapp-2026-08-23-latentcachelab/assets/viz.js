/* =====================================================================
   LatentCacheLab — viz.js
   Small, dependency-free canvas plotting helpers with HiDPI support and
   theme-aware colours pulled from CSS custom properties.
   ===================================================================== */
(function (global) {
  "use strict";

  function cssVar(name, fallback) {
    const v = getComputedStyle(document.documentElement).getPropertyValue(name);
    return v ? v.trim() : fallback;
  }

  // Prepare a canvas for crisp drawing; returns {ctx, w, h}.
  function setup(canvas) {
    const dpr = Math.max(1, window.devicePixelRatio || 1);
    const rect = canvas.getBoundingClientRect();
    const w = Math.max(1, Math.floor(rect.width));
    const h = Math.max(1, Math.floor(parseInt(canvas.getAttribute("data-h") || rect.height || 260, 10)));
    canvas.width = w * dpr;
    canvas.height = h * dpr;
    canvas.style.height = h + "px";
    const ctx = canvas.getContext("2d");
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, w, h);
    return { ctx, w, h };
  }

  const palette = () => ({
    ink: cssVar("--ink", "#e7ecf3"),
    dim: cssVar("--dim", "#8b97a8"),
    grid: cssVar("--grid", "rgba(255,255,255,0.08)"),
    accent: cssVar("--accent", "#57e2c6"),
    accent2: cssVar("--accent2", "#8b7bff"),
    warn: cssVar("--warn", "#ff8f6b"),
    good: cssVar("--good", "#57e2c6"),
    panel: cssVar("--panel", "#141a26")
  });

  // ---- Line chart ----
  // series: [{name, color, pts:[[x,y],...]}], opts: {xlabel,ylabel,xmin,xmax,ymin,ymax,markX}
  function lineChart(canvas, series, opts) {
    opts = opts || {};
    const { ctx, w, h } = setup(canvas);
    const P = palette();
    const padL = 52, padR = 14, padT = 14, padB = 34;
    const iw = w - padL - padR, ih = h - padT - padB;
    // Auto-compute any bound left undefined (each independently).
    let axmin = Infinity, axmax = -Infinity, aymin = Infinity, aymax = -Infinity;
    series.forEach(s => s.pts.forEach(p => {
      axmin = Math.min(axmin, p[0]); axmax = Math.max(axmax, p[0]);
      aymin = Math.min(aymin, p[1]); aymax = Math.max(aymax, p[1]);
    }));
    let xmin = opts.xmin !== undefined ? opts.xmin : axmin;
    let xmax = opts.xmax !== undefined ? opts.xmax : axmax;
    let ymin = opts.ymin !== undefined ? opts.ymin : aymin;
    let ymax = opts.ymax !== undefined ? opts.ymax : aymax;
    if (!isFinite(ymin) || !isFinite(ymax)) { ymin = 0; ymax = 1; }
    if (!isFinite(xmin) || !isFinite(xmax)) { xmin = 0; xmax = 1; }
    if (ymax === ymin) ymax = ymin + 1;
    if (xmax === xmin) xmax = xmin + 1;
    const X = x => padL + ((x - xmin) / (xmax - xmin)) * iw;
    const Y = y => padT + ih - ((y - ymin) / (ymax - ymin)) * ih;

    // grid + axes
    ctx.strokeStyle = P.grid; ctx.fillStyle = P.dim; ctx.lineWidth = 1;
    ctx.font = "11px ui-monospace, monospace"; ctx.textAlign = "right"; ctx.textBaseline = "middle";
    const yticks = 5;
    for (let i = 0; i <= yticks; i++) {
      const yv = ymin + (i / yticks) * (ymax - ymin);
      const yy = Y(yv);
      ctx.beginPath(); ctx.moveTo(padL, yy); ctx.lineTo(w - padR, yy); ctx.stroke();
      ctx.fillText(opts.yfmt ? opts.yfmt(yv) : yv.toFixed(2), padL - 6, yy);
    }
    ctx.textAlign = "center"; ctx.textBaseline = "top";
    const xticks = Math.min(8, Math.max(2, Math.round(iw / 70)));
    for (let i = 0; i <= xticks; i++) {
      const xv = xmin + (i / xticks) * (xmax - xmin);
      const xx = X(xv);
      ctx.fillText(opts.xfmt ? opts.xfmt(xv) : (Math.round(xv * 100) / 100), xx, h - padB + 6);
    }
    // marker line
    if (opts.markX !== undefined && opts.markX >= xmin && opts.markX <= xmax) {
      ctx.strokeStyle = P.accent2; ctx.setLineDash([4, 4]); ctx.lineWidth = 1.5;
      ctx.beginPath(); ctx.moveTo(X(opts.markX), padT); ctx.lineTo(X(opts.markX), padT + ih); ctx.stroke();
      ctx.setLineDash([]);
    }
    // series
    series.forEach(s => {
      ctx.strokeStyle = s.color; ctx.lineWidth = 2; ctx.beginPath();
      s.pts.forEach((p, i) => { const xx = X(p[0]), yy = Y(p[1]); if (i === 0) ctx.moveTo(xx, yy); else ctx.lineTo(xx, yy); });
      ctx.stroke();
      if (s.dot) s.pts.forEach(p => { ctx.fillStyle = s.color; ctx.beginPath(); ctx.arc(X(p[0]), Y(p[1]), 2.5, 0, 7); ctx.fill(); });
    });
    // labels
    ctx.fillStyle = P.dim; ctx.font = "11px system-ui, sans-serif";
    if (opts.xlabel) { ctx.textAlign = "center"; ctx.textBaseline = "bottom"; ctx.fillText(opts.xlabel, padL + iw / 2, h + 2); }
  }

  // ---- Grouped bar chart (log-friendly) ----
  // groups: [{label, bars:[{name,color,value}]}], opts:{valueFmt, logScale, ylabel}
  function barChart(canvas, groups, opts) {
    opts = opts || {};
    const { ctx, w, h } = setup(canvas);
    const P = palette();
    const padL = 60, padR = 12, padT = 16, padB = 46;
    const iw = w - padL - padR, ih = h - padT - padB;
    let maxV = 0; groups.forEach(g => g.bars.forEach(b => maxV = Math.max(maxV, b.value)));
    const useLog = !!opts.logScale;
    const minV = useLog ? Math.max(1e-9, groups.reduce((m, g) => Math.min(m, g.bars.reduce((mm, b) => Math.min(mm, b.value > 0 ? b.value : Infinity), Infinity)), Infinity)) : 0;
    const top = useLog ? Math.pow(10, Math.ceil(Math.log10(maxV))) : maxV * 1.1 || 1;
    const bot = useLog ? Math.pow(10, Math.floor(Math.log10(minV))) : 0;
    const Y = v => {
      if (useLog) { const lv = Math.log10(Math.max(v, bot)); return padT + ih - ((lv - Math.log10(bot)) / (Math.log10(top) - Math.log10(bot))) * ih; }
      return padT + ih - (v / top) * ih;
    };
    // grid
    ctx.strokeStyle = P.grid; ctx.fillStyle = P.dim; ctx.font = "11px ui-monospace, monospace"; ctx.lineWidth = 1;
    ctx.textAlign = "right"; ctx.textBaseline = "middle";
    if (useLog) {
      for (let e = Math.log10(bot); e <= Math.log10(top) + 1e-9; e++) {
        const yy = Y(Math.pow(10, e)); ctx.beginPath(); ctx.moveTo(padL, yy); ctx.lineTo(w - padR, yy); ctx.stroke();
        ctx.fillText("10" + superscript(e), padL - 6, yy);
      }
    } else {
      for (let i = 0; i <= 5; i++) { const v = (i / 5) * top; const yy = Y(v); ctx.beginPath(); ctx.moveTo(padL, yy); ctx.lineTo(w - padR, yy); ctx.stroke(); ctx.fillText(opts.valueFmt ? opts.valueFmt(v) : v.toFixed(0), padL - 6, yy); }
    }
    const gW = iw / groups.length;
    groups.forEach((g, gi) => {
      const n = g.bars.length; const bW = Math.min(46, (gW * 0.7) / n); const start = padL + gi * gW + (gW - bW * n) / 2;
      g.bars.forEach((b, bi) => {
        const x = start + bi * bW; const y = Y(b.value); const base = Y(useLog ? bot : 0);
        ctx.fillStyle = b.color; ctx.fillRect(x, y, bW - 4, base - y);
        ctx.fillStyle = P.ink; ctx.font = "10px ui-monospace, monospace"; ctx.textAlign = "center"; ctx.textBaseline = "bottom";
        ctx.fillText(opts.valueFmt ? opts.valueFmt(b.value) : String(b.value), x + (bW - 4) / 2, y - 2);
      });
      ctx.fillStyle = P.dim; ctx.font = "11px system-ui, sans-serif"; ctx.textAlign = "center"; ctx.textBaseline = "top";
      ctx.fillText(g.label, padL + gi * gW + gW / 2, h - padB + 8);
    });
  }
  function superscript(e) { const m = { "-": "⁻", 0: "⁰", 1: "¹", 2: "²", 3: "³", 4: "⁴", 5: "⁵", 6: "⁶", 7: "⁷", 8: "⁸", 9: "⁹" }; return String(e).split("").map(c => m[c] || c).join(""); }

  // ---- Heatmap (attention map / matrix) ----
  function heatmap(canvas, M, opts) {
    opts = opts || {};
    const { ctx, w, h } = setup(canvas);
    const P = palette();
    const rows = M.r, cols = M.c;
    const cw = w / cols, ch = h / rows;
    let mx = -Infinity, mn = Infinity;
    for (let i = 0; i < M.d.length; i++) { mx = Math.max(mx, M.d[i]); mn = Math.min(mn, M.d[i]); }
    if (opts.vmin !== undefined) mn = opts.vmin; if (opts.vmax !== undefined) mx = opts.vmax;
    const rng = (mx - mn) || 1;
    for (let i = 0; i < rows; i++) {
      for (let j = 0; j < cols; j++) {
        const v = (M.d[i * cols + j] - mn) / rng;
        ctx.fillStyle = ramp(v);
        ctx.fillRect(j * cw, i * ch, Math.ceil(cw), Math.ceil(ch));
      }
    }
  }
  // teal→violet perceptual-ish ramp on dark
  function ramp(t) {
    t = Math.max(0, Math.min(1, t));
    const stops = [
      [12, 18, 30], [26, 52, 74], [40, 130, 140], [87, 226, 198], [200, 245, 210]
    ];
    const seg = t * (stops.length - 1); const i = Math.min(stops.length - 2, Math.floor(seg)); const f = seg - i;
    const a = stops[i], b = stops[i + 1];
    const r = Math.round(a[0] + (b[0] - a[0]) * f), g = Math.round(a[1] + (b[1] - a[1]) * f), bl = Math.round(a[2] + (b[2] - a[2]) * f);
    return `rgb(${r},${g},${bl})`;
  }

  global.VIZ = { setup, palette, lineChart, barChart, heatmap, ramp, cssVar };
})(window);
