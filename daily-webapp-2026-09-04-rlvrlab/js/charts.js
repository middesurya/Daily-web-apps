/* Lightweight dependency-free canvas charts (line + bars), theme-aware. */
(function () {
  function css(v) { return getComputedStyle(document.documentElement).getPropertyValue(v).trim(); }
  function setup(canvas) {
    const dpr = Math.max(1, window.devicePixelRatio || 1);
    const rect = canvas.getBoundingClientRect();
    const w = Math.max(80, rect.width), h = Math.max(60, rect.height || canvas.height);
    canvas.width = w * dpr; canvas.height = h * dpr;
    const ctx = canvas.getContext("2d");
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    return { ctx, w, h };
  }

  /* series: [{name,color,data:[{x,y}] , yAxis:0|1}], opts: {yLabel,y2Label,yMin,yMax,y2Min,y2Max,xLabel} */
  function line(canvas, series, opts) {
    opts = opts || {};
    const { ctx, w, h } = setup(canvas);
    const padL = 44, padR = opts.y2Label ? 44 : 12, padT = 10, padB = 26;
    const gw = w - padL - padR, gh = h - padT - padB;
    ctx.clearRect(0, 0, w, h);
    const grid = css("--grid") || "#26304a";
    const fg = css("--fg-dim") || "#8a94ad";
    // x range
    let xmin = Infinity, xmax = -Infinity;
    for (const s of series) for (const p of s.data) { if (p.x < xmin) xmin = p.x; if (p.x > xmax) xmax = p.x; }
    if (!isFinite(xmin)) { xmin = 0; xmax = 1; }
    if (xmax === xmin) xmax = xmin + 1;
    const axes = [0, 1].map((ax) => {
      const ss = series.filter((s) => (s.yAxis || 0) === ax);
      const fixMin = ax === 0 ? opts.yMin : opts.y2Min;
      const fixMax = ax === 0 ? opts.yMax : opts.y2Max;
      let dmin = Infinity, dmax = -Infinity;
      for (const s of ss) for (const p of s.data) { if (p.y < dmin) dmin = p.y; if (p.y > dmax) dmax = p.y; }
      if (!isFinite(dmin)) { dmin = 0; dmax = 1; }
      let ymin = fixMin != null ? fixMin : dmin;
      let ymax = fixMax != null ? fixMax : dmax;
      if (ymax <= ymin) ymax = ymin + 1;
      const pad = (ymax - ymin) * 0.08;
      if (fixMin == null) ymin -= pad;
      if (fixMax == null) ymax += pad;
      return { ymin, ymax };
    });
    const X = (x) => padL + ((x - xmin) / (xmax - xmin)) * gw;
    const Y = (y, ax) => padT + gh - ((y - axes[ax].ymin) / (axes[ax].ymax - axes[ax].ymin)) * gh;
    // grid + y ticks (axis 0)
    ctx.strokeStyle = grid; ctx.fillStyle = fg; ctx.lineWidth = 1;
    ctx.font = "10px ui-monospace,Menlo,monospace"; ctx.textBaseline = "middle";
    for (let i = 0; i <= 4; i++) {
      const gy = padT + (gh * i) / 4;
      ctx.globalAlpha = 0.5; ctx.beginPath(); ctx.moveTo(padL, gy); ctx.lineTo(w - padR, gy); ctx.stroke(); ctx.globalAlpha = 1;
      const val = axes[0].ymax - ((axes[0].ymax - axes[0].ymin) * i) / 4;
      ctx.textAlign = "right"; ctx.fillText(fmt(val), padL - 6, gy);
    }
    // x ticks
    ctx.textAlign = "center"; ctx.textBaseline = "top";
    for (let i = 0; i <= 4; i++) {
      const gx = padL + (gw * i) / 4;
      const val = xmin + ((xmax - xmin) * i) / 4;
      ctx.fillText(Math.round(val), gx, h - padB + 6);
    }
    if (opts.xLabel) { ctx.fillText(opts.xLabel, padL + gw / 2, h - 12); }
    // series
    for (const s of series) {
      if (!s.data.length) continue;
      const ax = s.yAxis || 0;
      ctx.strokeStyle = s.color; ctx.lineWidth = s.width || 1.8; ctx.beginPath();
      s.data.forEach((p, i) => { const x = X(p.x), y = Y(p.y, ax); i ? ctx.lineTo(x, y) : ctx.moveTo(x, y); });
      ctx.stroke();
      if (s.dashRef != null) { /* reserved */ }
    }
    // legend
    ctx.textAlign = "left"; ctx.textBaseline = "middle"; ctx.font = "10px ui-monospace,Menlo,monospace";
    let lx = padL + 4;
    for (const s of series) {
      ctx.fillStyle = s.color; ctx.fillRect(lx, padT + 4, 10, 3);
      ctx.fillStyle = fg; ctx.fillText(s.name, lx + 14, padT + 6);
      lx += 18 + ctx.measureText(s.name).width + 14;
    }
  }

  /* bars: values array of {label,value,color}; opts {max,fmt,zero,showVals}
   * zero:true renders a centered baseline with positive bars up, negative down. */
  function bars(canvas, values, opts) {
    opts = opts || {};
    const { ctx, w, h } = setup(canvas);
    const signed = !!opts.zero;
    const padL = 8, padR = 8, padT = signed ? 18 : 8, padB = signed ? 30 : 20;
    const gw = w - padL - padR, gh = h - padT - padB;
    ctx.clearRect(0, 0, w, h);
    const fg = css("--fg-dim") || "#8a94ad", grid = css("--grid") || "#26304a";
    const anyNeg = values.some((v) => v.value < 0);
    const useSigned = signed && anyNeg;
    let max = opts.max != null ? opts.max : Math.max(1e-6, ...values.map((v) => Math.abs(v.value)));
    const n = values.length, bw = gw / n * 0.62, gap = gw / n;
    const zeroY = useSigned ? padT + gh / 2 : padT + gh;
    const scale = useSigned ? (gh / 2) / max : gh / max;
    ctx.font = "10px ui-monospace,Menlo,monospace";
    if (useSigned) { ctx.strokeStyle = grid; ctx.lineWidth = 1; ctx.beginPath(); ctx.moveTo(padL, zeroY); ctx.lineTo(w - padR, zeroY); ctx.stroke(); }
    values.forEach((v, i) => {
      const x = padL + i * gap + (gap - bw) / 2;
      const bh = Math.max(1, Math.abs(v.value) * scale);
      const y = v.value >= 0 ? zeroY - bh : zeroY;
      ctx.fillStyle = v.color || (v.value >= 0 ? "#4f8cff" : "#ff5c7a");
      ctx.fillRect(x, y, bw, bh);
      // label (category) below chart
      ctx.fillStyle = fg; ctx.textAlign = "center"; ctx.textBaseline = "top";
      ctx.fillText(v.label, x + bw / 2, padT + gh + 4);
      // value label on the outer end of the bar
      if (opts.showVals) {
        ctx.fillStyle = css("--fg") || "#e6ebf5";
        const t = opts.fmt ? opts.fmt(v.value) : fmt(v.value);
        if (v.value >= 0) { ctx.textBaseline = "bottom"; ctx.fillText(t, x + bw / 2, y - 2); }
        else { ctx.textBaseline = "top"; ctx.fillText(t, x + bw / 2, y + bh + 2); }
      }
    });
  }

  function fmt(v) {
    if (Math.abs(v) >= 100) return v.toFixed(0);
    if (Math.abs(v) >= 10) return v.toFixed(1);
    if (Math.abs(v) >= 1) return v.toFixed(2);
    return v.toFixed(3);
  }

  window.Charts = { line, bars, fmt };
})();
