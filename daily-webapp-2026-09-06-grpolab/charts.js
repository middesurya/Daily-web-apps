/* Minimal dependency-free canvas charting for GRPOLab */
'use strict';

function setupCanvas(canvas, cssH) {
  const dpr = window.devicePixelRatio || 1;
  const w = canvas.clientWidth || canvas.parentElement.clientWidth;
  const h = cssH;
  canvas.width = Math.round(w * dpr);
  canvas.height = Math.round(h * dpr);
  canvas.style.height = h + 'px';
  const ctx = canvas.getContext('2d');
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  return { ctx, w, h };
}

const CSS = getComputedStyle(document.documentElement);
function col(name) { return CSS.getPropertyValue(name).trim() || '#888'; }

/* Line chart. series = [{data:[{x,y}]|[y...], color, label, dashed}]
   opts: {yMin,yMax,yLabel,xLabel,cssH,fmtY} */
function lineChart(canvas, series, opts) {
  opts = opts || {};
  const cssH = opts.cssH || 240;
  const { ctx, w, h } = setupCanvas(canvas, cssH);
  const padL = 46, padR = 14, padT = 12, padB = 26;
  const plotW = w - padL - padR, plotH = h - padT - padB;
  ctx.clearRect(0, 0, w, h);

  // normalize series to {x,y}
  const norm = series.map(s => ({
    ...s,
    pts: s.data.map((d, i) => (typeof d === 'number' ? { x: i, y: d } : d)),
  }));
  let xMin = Infinity, xMax = -Infinity, yMin = opts.yMin, yMax = opts.yMax;
  let autoY = (yMin === undefined || yMax === undefined);
  let ay0 = Infinity, ay1 = -Infinity;
  for (const s of norm) for (const p of s.pts) {
    if (p.x < xMin) xMin = p.x; if (p.x > xMax) xMax = p.x;
    if (p.y < ay0) ay0 = p.y; if (p.y > ay1) ay1 = p.y;
  }
  if (!isFinite(xMin)) { xMin = 0; xMax = 1; }
  if (xMax === xMin) xMax = xMin + 1;
  if (autoY) {
    if (!isFinite(ay0)) { ay0 = 0; ay1 = 1; }
    const pad = (ay1 - ay0) * 0.08 || 0.1;
    yMin = (opts.yMin !== undefined) ? opts.yMin : ay0 - pad;
    yMax = (opts.yMax !== undefined) ? opts.yMax : ay1 + pad;
  }
  if (yMax === yMin) yMax = yMin + 1;

  const X = x => padL + ((x - xMin) / (xMax - xMin)) * plotW;
  const Y = y => padT + (1 - (y - yMin) / (yMax - yMin)) * plotH;

  // grid + y ticks
  ctx.strokeStyle = col('--line'); ctx.fillStyle = col('--ink3');
  ctx.lineWidth = 1; ctx.font = '10px ' + col('--mono');
  ctx.textAlign = 'right'; ctx.textBaseline = 'middle';
  const nTicks = 4;
  for (let i = 0; i <= nTicks; i++) {
    const yv = yMin + (i / nTicks) * (yMax - yMin);
    const py = Y(yv);
    ctx.globalAlpha = .5; ctx.beginPath(); ctx.moveTo(padL, py); ctx.lineTo(w - padR, py); ctx.stroke();
    ctx.globalAlpha = 1;
    const lab = opts.fmtY ? opts.fmtY(yv) : yv.toFixed(2);
    ctx.fillText(lab, padL - 6, py);
  }
  // x label ticks (start/end)
  ctx.textAlign = 'center'; ctx.textBaseline = 'top';
  ctx.fillText(String(Math.round(xMin)), padL, h - padB + 6);
  ctx.fillText(String(Math.round(xMax)), w - padR, h - padB + 6);
  if (opts.xLabel) { ctx.fillText(opts.xLabel, padL + plotW / 2, h - padB + 6); }

  // series
  for (const s of norm) {
    if (!s.pts.length) continue;
    ctx.strokeStyle = s.color; ctx.lineWidth = s.width || 2;
    if (s.dashed) ctx.setLineDash([5, 4]); else ctx.setLineDash([]);
    ctx.beginPath();
    s.pts.forEach((p, i) => { const px = X(p.x), py = Y(p.y); i ? ctx.lineTo(px, py) : ctx.moveTo(px, py); });
    ctx.stroke();
    ctx.setLineDash([]);
    // last point marker
    const last = s.pts[s.pts.length - 1];
    ctx.fillStyle = s.color; ctx.beginPath(); ctx.arc(X(last.x), Y(last.y), 2.6, 0, 7); ctx.fill();
  }
  // baseline at 0 if in range
  if (yMin < 0 && yMax > 0) {
    ctx.strokeStyle = col('--line2'); ctx.setLineDash([2, 3]); ctx.beginPath();
    ctx.moveTo(padL, Y(0)); ctx.lineTo(w - padR, Y(0)); ctx.stroke(); ctx.setLineDash([]);
  }
}

/* Histogram / bar of advantages. vals = [numbers], colored by sign */
function advBars(canvas, vals, opts) {
  opts = opts || {};
  const cssH = opts.cssH || 150;
  const { ctx, w, h } = setupCanvas(canvas, cssH);
  const padT = 8, padB = 18, padL = 8, padR = 8;
  const plotH = h - padT - padB, plotW = w - padL - padR;
  ctx.clearRect(0, 0, w, h);
  if (!vals.length) return;
  let amax = 0; for (const v of vals) amax = Math.max(amax, Math.abs(v));
  amax = amax || 1;
  const zeroY = padT + plotH / 2;
  const bw = plotW / vals.length;
  ctx.strokeStyle = col('--line2'); ctx.setLineDash([2, 3]);
  ctx.beginPath(); ctx.moveTo(padL, zeroY); ctx.lineTo(w - padR, zeroY); ctx.stroke(); ctx.setLineDash([]);
  vals.forEach((v, i) => {
    const x = padL + i * bw + 1;
    const barH = (Math.abs(v) / amax) * (plotH / 2);
    ctx.fillStyle = v >= 0 ? col('--good') : col('--bad');
    if (v >= 0) ctx.fillRect(x, zeroY - barH, bw - 2, barH);
    else ctx.fillRect(x, zeroY, bw - 2, barH);
  });
  ctx.fillStyle = col('--ink3'); ctx.font = '9px ' + col('--mono');
  ctx.textAlign = 'center'; ctx.textBaseline = 'top';
  ctx.fillText('per-rollout advantage  A_i = (r_i − mean) / std', padL + plotW / 2, h - padB + 4);
}

window.Charts = { lineChart, advBars };
