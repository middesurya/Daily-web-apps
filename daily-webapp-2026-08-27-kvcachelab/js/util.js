/* KVCacheLab — shared utilities, math, and the tiny module framework.
   Zero dependencies. All numbers on the page are computed from these functions. */
(function (global) {
  'use strict';

  // ---- DOM helpers ---------------------------------------------------------
  function el(tag, attrs, children) {
    const n = document.createElement(tag);
    if (attrs) for (const k in attrs) {
      if (k === 'class') n.className = attrs[k];
      else if (k === 'html') n.innerHTML = attrs[k];
      else if (k === 'text') n.textContent = attrs[k];
      else if (k.startsWith('on') && typeof attrs[k] === 'function') n.addEventListener(k.slice(2), attrs[k]);
      else n.setAttribute(k, attrs[k]);
    }
    if (children) (Array.isArray(children) ? children : [children]).forEach(c => {
      if (c == null) return;
      n.appendChild(typeof c === 'string' ? document.createTextNode(c) : c);
    });
    return n;
  }
  const qs = (s, r) => (r || document).querySelector(s);

  // ---- number formatting ---------------------------------------------------
  function fmtBytes(b) {
    if (b < 1024) return b.toFixed(0) + ' B';
    const u = ['KB', 'MB', 'GB', 'TB', 'PB'];
    let i = -1; do { b /= 1024; i++; } while (b >= 1024 && i < u.length - 1);
    return (b >= 100 ? b.toFixed(0) : b >= 10 ? b.toFixed(1) : b.toFixed(2)) + ' ' + u[i];
  }
  function fmtNum(n) {
    if (Math.abs(n) >= 1e9) return (n / 1e9).toFixed(2) + 'B';
    if (Math.abs(n) >= 1e6) return (n / 1e6).toFixed(2) + 'M';
    if (Math.abs(n) >= 1e3) return (n / 1e3).toFixed(1) + 'K';
    return (n % 1 === 0) ? n.toString() : n.toFixed(2);
  }
  const clamp = (x, lo, hi) => Math.max(lo, Math.min(hi, x));
  const lerp = (a, b, t) => a + (b - a) * t;

  // ---- deterministic PRNG (so visuals are stable across reloads) -----------
  function mulberry32(seed) {
    let a = seed >>> 0;
    return function () {
      a |= 0; a = (a + 0x6D2B79F5) | 0;
      let t = Math.imul(a ^ (a >>> 15), 1 | a);
      t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
      return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
    };
  }
  function gaussian(rng) { // Box–Muller
    let u = 0, v = 0;
    while (u === 0) u = rng();
    while (v === 0) v = rng();
    return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * v);
  }

  // ---- tiny linear algebra (row-major arrays of Float64Array) --------------
  function mat(rows, cols, fill) {
    const m = new Array(rows);
    for (let i = 0; i < rows; i++) { m[i] = new Float64Array(cols); if (fill) for (let j = 0; j < cols; j++) m[i][j] = fill(i, j); }
    return m;
  }
  function randMat(rows, cols, rng, scale) {
    scale = scale == null ? 1 : scale;
    return mat(rows, cols, () => gaussian(rng) * scale);
  }
  function matmul(A, B) { // (r x k) x (k x c) -> (r x c)
    const r = A.length, k = A[0].length, c = B[0].length;
    const C = mat(r, c);
    for (let i = 0; i < r; i++) {
      const Ai = A[i], Ci = C[i];
      for (let p = 0; p < k; p++) {
        const a = Ai[p], Bp = B[p];
        if (a === 0) continue;
        for (let j = 0; j < c; j++) Ci[j] += a * Bp[j];
      }
    }
    return C;
  }
  function transpose(A) {
    const r = A.length, c = A[0].length, T = mat(c, r);
    for (let i = 0; i < r; i++) for (let j = 0; j < c; j++) T[j][i] = A[i][j];
    return T;
  }
  function softmaxRow(v) {
    let m = -Infinity; for (let i = 0; i < v.length; i++) if (v[i] > m) m = v[i];
    let s = 0; const out = new Float64Array(v.length);
    for (let i = 0; i < v.length; i++) { out[i] = Math.exp(v[i] - m); s += out[i]; }
    for (let i = 0; i < v.length; i++) out[i] /= s;
    return out;
  }
  function frob(A) { let s = 0; for (let i = 0; i < A.length; i++) for (let j = 0; j < A[0].length; j++) s += A[i][j] * A[i][j]; return Math.sqrt(s); }
  function diffFrob(A, B) { let s = 0; for (let i = 0; i < A.length; i++) for (let j = 0; j < A[0].length; j++) { const d = A[i][j] - B[i][j]; s += d * d; } return Math.sqrt(s); }

  // Scaled dot-product attention. Q:(Lq x d), K:(Lk x d), V:(Lk x dv), causal offset.
  // Returns {out:(Lq x dv), attn:(Lq x Lk)}.
  function attention(Q, K, V, opts) {
    opts = opts || {};
    const Lq = Q.length, Lk = K.length, d = Q[0].length, dv = V[0].length;
    const scale = 1 / Math.sqrt(d);
    const out = mat(Lq, dv), attn = mat(Lq, Lk);
    const qOffset = opts.qOffset || 0; // query i corresponds to absolute position qOffset+i
    for (let i = 0; i < Lq; i++) {
      const scores = new Float64Array(Lk);
      const absQ = qOffset + i;
      for (let j = 0; j < Lk; j++) {
        const absK = (opts.kPos ? opts.kPos[j] : j);
        if (opts.causal && absK > absQ) { scores[j] = -1e30; continue; }
        let s = 0; for (let p = 0; p < d; p++) s += Q[i][p] * K[j][p];
        scores[j] = s * scale;
      }
      const a = softmaxRow(scores);
      for (let j = 0; j < Lk; j++) { attn[i][j] = a[j]; const av = a[j]; if (av === 0) continue; for (let p = 0; p < dv; p++) out[i][p] += av * V[j][p]; }
    }
    return { out, attn };
  }

  // ---- model presets (public specs) ---------------------------------------
  // d_head, n_heads (query), n_kv (kv heads for GQA), layers, hidden, params.
  const MODELS = {
    'llama3-8b':   { label: 'Llama 3 8B',      layers: 32, nHeads: 32, nKV: 8,  dHead: 128, params: 8e9,   variant: 'GQA' },
    'llama3-70b':  { label: 'Llama 3 70B',     layers: 80, nHeads: 64, nKV: 8,  dHead: 128, params: 70e9,  variant: 'GQA' },
    'llama2-7b':   { label: 'Llama 2 7B (MHA)',layers: 32, nHeads: 32, nKV: 32, dHead: 128, params: 7e9,   variant: 'MHA' },
    'mistral-7b':  { label: 'Mistral 7B',      layers: 32, nHeads: 32, nKV: 8,  dHead: 128, params: 7.3e9, variant: 'GQA' },
    'gpt3-175b':   { label: 'GPT-3 175B (MHA)',layers: 96, nHeads: 96, nKV: 96, dHead: 128, params: 175e9, variant: 'MHA' },
    'deepseek-v3': { label: 'DeepSeek-V3 671B',layers: 61, nHeads: 128,nKV: 128,dHead: 128, params: 671e9, variant: 'MLA', mla: { dc: 512, dRope: 64 } }
  };
  // GPUs: memory in bytes, HBM bandwidth GB/s, price $/hr (rough public rental).
  const GPUS = {
    'a100-40':  { label: 'A100 40GB',  mem: 40 * 2 ** 30,  bw: 1555, price: 1.6 },
    'a100-80':  { label: 'A100 80GB',  mem: 80 * 2 ** 30,  bw: 2039, price: 1.8 },
    'h100-80':  { label: 'H100 80GB',  mem: 80 * 2 ** 30,  bw: 3350, price: 2.9 },
    'h200-141': { label: 'H200 141GB', mem: 141 * 2 ** 30, bw: 4800, price: 3.9 },
    'l40s-48':  { label: 'L40S 48GB',  mem: 48 * 2 ** 30,  bw: 864,  price: 1.1 }
  };
  const DTYPES = { fp16: 2, bf16: 2, fp8: 1, int8: 1, int4: 0.5 };

  // KV cache bytes for one sequence: 2 (K+V) * layers * nKV * dHead * seqLen * bytesPerElem
  function kvBytes(model, seqLen, bytesPerElem) {
    return 2 * model.layers * model.nKV * model.dHead * seqLen * bytesPerElem;
  }
  // MLA cache bytes: layers * (dc + dRope) * seqLen * bytes  (cache latent + decoupled rope key)
  function mlaBytes(model, seqLen, bytesPerElem) {
    const dc = model.mla.dc, dR = model.mla.dRope;
    return model.layers * (dc + dR) * seqLen * bytesPerElem;
  }

  // ---- module framework ----------------------------------------------------
  const registry = [];
  function register(def) { registry.push(def); }
  function mountAll() {
    const host = qs('#modules');
    const nav = qs('#topnav');
    registry.forEach((def, i) => {
      const sec = el('section', { class: 'module', id: def.id });
      const head = el('div', { class: 'mod-head' }, [
        el('span', { class: 'mod-num', text: 'Module ' + (i + 1) }),
        el('h3', { text: def.title }),
        el('span', { class: 'mod-tag', text: def.tag || '' })
      ]);
      sec.appendChild(head);
      if (def.intro) sec.appendChild(el('p', { class: 'mod-intro', html: def.intro }));
      const body = el('div');
      sec.appendChild(body);
      host.appendChild(sec);
      nav.appendChild(el('a', { href: '#' + def.id, text: def.nav || def.title }));
      try { def.mount(body); } catch (e) { console.error('module ' + def.id + ' failed', e); body.appendChild(el('div', { class: 'note', text: 'This module failed to load: ' + e.message })); }
    });
    // scroll-spy
    const links = Array.from(nav.querySelectorAll('a'));
    const obs = new IntersectionObserver((ents) => {
      ents.forEach(e => { if (e.isIntersecting) { links.forEach(l => l.classList.toggle('active', l.getAttribute('href') === '#' + e.target.id)); } });
    }, { rootMargin: '-45% 0px -50% 0px' });
    registry.forEach(d => { const s = document.getElementById(d.id); if (s) obs.observe(s); });
    // hero buttons
    document.querySelectorAll('[data-goto]').forEach(b => b.addEventListener('click', () => {
      const t = document.getElementById(b.getAttribute('data-goto')); if (t) t.scrollIntoView({ behavior: 'smooth' });
    }));
  }

  // Small builder for a labelled slider control.
  function slider(opts) {
    const valEl = el('span', { class: 'val', text: opts.format ? opts.format(opts.value) : opts.value });
    const input = el('input', { type: 'range', min: opts.min, max: opts.max, step: opts.step || 1, value: opts.value });
    input.addEventListener('input', () => {
      const v = parseFloat(input.value);
      valEl.textContent = opts.format ? opts.format(v) : v;
      opts.onInput(v);
    });
    const wrap = el('div', { class: 'ctrl' }, [
      el('div', { class: 'ctrl-row' }, [el('label', { text: opts.label }), valEl]),
      input
    ]);
    wrap.setValue = (v) => { input.value = v; valEl.textContent = opts.format ? opts.format(v) : v; };
    wrap.getValue = () => parseFloat(input.value);
    return wrap;
  }
  function segmented(opts) { // {label, options:[{k,v}], value, onChange}
    const btns = {};
    const row = el('div', { class: 'seg' });
    opts.options.forEach(o => {
      const b = el('button', { text: o.label, class: o.k === opts.value ? 'on' : '' });
      b.addEventListener('click', () => { Object.values(btns).forEach(x => x.classList.remove('on')); b.classList.add('on'); opts.onChange(o.k); });
      btns[o.k] = b; row.appendChild(b);
    });
    const wrap = el('div', { class: 'ctrl' }, [opts.label ? el('div', { class: 'ctrl-row' }, [el('label', { text: opts.label })]) : null, row]);
    wrap.select = (k) => { Object.entries(btns).forEach(([kk, b]) => b.classList.toggle('on', kk === k)); };
    return wrap;
  }
  function statCard(k) {
    const v = el('div', { class: 'v', text: '—' });
    const sub = el('div', { class: 'sub', text: '' });
    const card = el('div', { class: 'stat' }, [el('div', { class: 'k', text: k }), v, sub]);
    card.set = (val, cls, subtext) => { v.textContent = val; v.className = 'v' + (cls ? ' ' + cls : ''); if (subtext != null) sub.textContent = subtext; };
    return card;
  }

  // HiDPI canvas setup
  function setupCanvas(canvas, w, h) {
    const dpr = Math.min(global.devicePixelRatio || 1, 2);
    canvas.width = w * dpr; canvas.height = h * dpr;
    canvas.style.height = h + 'px';
    const ctx = canvas.getContext('2d');
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    return ctx;
  }

  global.KV = {
    el, qs, fmtBytes, fmtNum, clamp, lerp, mulberry32, gaussian,
    mat, randMat, matmul, transpose, softmaxRow, attention, frob, diffFrob,
    MODELS, GPUS, DTYPES, kvBytes, mlaBytes,
    register, mountAll, slider, segmented, statCard, setupCanvas
  };
})(window);
