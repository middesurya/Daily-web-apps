/* Module 5 — KV Cache Quantization. Quantize the cached K/V to fewer bits,
   per-token vs per-channel, and measure the resulting attention-output error. */
(function () {
  'use strict';
  const K = window.KV, el = K.el;

  K.register({
    id: 'mod-quant',
    nav: 'Quantization',
    title: 'KV Cache Quantization',
    tag: 'store the cache in fewer bits',
    intro:
      'Orthogonal to every architectural trick: just store each cached number in fewer bits. FP16→INT8 halves the ' +
      'cache; INT4 quarters it. The catch is precision. <b>Per-token</b> quantization (one scale per token) is cheap ' +
      'but coarse; <b>per-channel</b> (one scale per feature dimension) tracks outlier channels far better — the ' +
      'difference between usable INT4 and gibberish. Below, real K/V are quantized and de-quantized, then attention ' +
      'is recomputed to measure the true output error.',
    mount(body) {
      const grid = el('div', { class: 'mod-grid' });
      const controls = el('div', { class: 'controls' });
      const out = el('div');
      grid.appendChild(controls); grid.appendChild(out); body.appendChild(grid);

      const seq = 40, d = 48;
      const state = { bits: 4, scheme: 'channel', outliers: true };

      const rng = K.mulberry32(555);
      let Q, Kk, V;
      function buildScene() {
        const r = K.mulberry32(555);
        Q = K.randMat(seq, d, r, 1.0); Kk = K.randMat(seq, d, r, 1.0); V = K.randMat(seq, d, r, 1.0);
        if (state.outliers) { // a few channels with big outliers — the thing per-channel quant handles well
          for (const ch of [3, 17, 30, 41]) for (let i = 0; i < seq; i++) { Kk[i][ch] *= 6; V[i][ch] *= 6; }
        }
      }

      // quantize a matrix to `bits`, per-row ('token') or per-col ('channel'); returns dequantized copy + bytes
      function quantize(M, bits, scheme) {
        const rows = M.length, cols = M[0].length, out = K.mat(rows, cols);
        const qmax = Math.pow(2, bits - 1) - 1;
        if (scheme === 'token') {
          for (let i = 0; i < rows; i++) {
            let mx = 1e-9; for (let j = 0; j < cols; j++) mx = Math.max(mx, Math.abs(M[i][j]));
            const sc = mx / qmax;
            for (let j = 0; j < cols; j++) out[i][j] = Math.round(M[i][j] / sc) * sc;
          }
        } else {
          for (let j = 0; j < cols; j++) {
            let mx = 1e-9; for (let i = 0; i < rows; i++) mx = Math.max(mx, Math.abs(M[i][j]));
            const sc = mx / qmax;
            for (let i = 0; i < rows; i++) out[i][j] = Math.round(M[i][j] / sc) * sc;
          }
        }
        return out;
      }

      const bitsSeg = K.segmented({
        label: 'Cache precision', options: [
          { k: 8, label: 'INT8' }, { k: 5, label: 'INT5' }, { k: 4, label: 'INT4' }, { k: 3, label: 'INT3' }, { k: 2, label: 'INT2' }
        ], value: state.bits, onChange: v => { state.bits = +v; render(); }
      });
      const schemeSeg = K.segmented({
        label: 'Scaling granularity', options: [{ k: 'token', label: 'Per-token' }, { k: 'channel', label: 'Per-channel' }],
        value: state.scheme, onChange: v => { state.scheme = v; render(); }
      });
      const outlierChk = el('label', { class: 'checkbox' }, [
        (() => { const c = el('input', { type: 'checkbox' }); c.checked = state.outliers; c.addEventListener('change', () => { state.outliers = c.checked; buildScene(); render(); }); return c; })(),
        'Inject outlier channels (realistic activations)'
      ]);

      controls.appendChild(bitsSeg);
      controls.appendChild(schemeSeg);
      controls.appendChild(el('div', { class: 'ctrl' }, [outlierChk]));
      controls.appendChild(el('div', { class: 'formula', html: 'bytes/elem = <span class="hl">bits/8</span> → cache scales linearly<br>x̂ = round(x / s)·s, &nbsp; s = max|x| / (2^(bits−1)−1)' }));
      controls.appendChild(el('div', { class: 'note', html: 'Real KV activations have a few high-magnitude <b>outlier channels</b>. <b>Per-token</b> scaling lets one outlier crush every other value in that token; <b>per-channel</b> gives outliers their own scale. Toggle the checkbox with INT4 selected to see per-token collapse and per-channel survive — this is why KV-quant kernels (KIVI, KVQuant) are per-channel for keys.' }));

      const viz = el('div', { class: 'viz' });
      const cvs = el('canvas'); viz.appendChild(cvs);
      viz.appendChild(el('div', { class: 'ctrl-row', style: 'margin-top:8px', html: '<label>Attention output: full-precision (teal) vs. quantized cache (magenta), per output dimension</label>' }));
      out.appendChild(viz);

      const s1 = K.statCard('Cache size'), s2 = K.statCard('Output error'), s3 = K.statCard('vs FP16'), s4 = K.statCard('Verdict');
      out.appendChild(el('div', { class: 'stat-row' }, [s1, s2, s3, s4]));

      function render() {
        const full = K.attention(Q, Kk, V, { causal: true }).out;
        const Kq = quantize(Kk, state.bits, state.scheme), Vq = quantize(V, state.bits, state.scheme);
        const quant = K.attention(Q, Kq, Vq, { causal: true }).out;
        // compare final-token output vectors
        const of = full[seq - 1], oq = quant[seq - 1];
        // draw two overlaid line traces of the output vector
        const W = Math.min(out.clientWidth || 560, 560), H = 190;
        const ctx = K.setupCanvas(cvs, W, H);
        ctx.clearRect(0, 0, W, H);
        let mn = Infinity, mx = -Infinity;
        for (let j = 0; j < d; j++) { mn = Math.min(mn, of[j], oq[j]); mx = Math.max(mx, of[j], oq[j]); }
        const pad = (mx - mn) * 0.1 + 1e-6; mn -= pad; mx += pad;
        const yOf = v => (H - 16) - ((v - mn) / (mx - mn)) * (H - 26);
        function trace(vec, color, wid) { ctx.strokeStyle = color; ctx.lineWidth = wid; ctx.beginPath(); for (let j = 0; j < d; j++) { const x = 20 + (j / (d - 1)) * (W - 30); const y = yOf(vec[j]); if (j === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y); } ctx.stroke(); }
        trace(of, '#5eead4', 2.4);
        trace(oq, '#e879f9', 1.6);

        // errors
        let se = 0, sn = 0; for (let i = 0; i < seq; i++) for (let j = 0; j < d; j++) { const dff = quant[i][j] - full[i][j]; se += dff * dff; sn += full[i][j] * full[i][j]; }
        const relErr = Math.sqrt(se) / Math.sqrt(sn);
        const bytesPer = state.bits / 8;
        s1.set(state.bits + '-bit', 'accent', (16 / state.bits).toFixed(1) + '× smaller than FP16');
        s2.set((relErr * 100).toFixed(1) + '%', relErr < 0.02 ? 'good' : relErr < 0.08 ? 'warn' : 'bad', 'attention-output rel. error');
        s3.set(((1 - bytesPer / 2) * 100).toFixed(0) + '% saved', 'good', 'memory reduction');
        let verdict, cls;
        if (relErr < 0.02) { verdict = 'lossless-ish'; cls = 'good'; }
        else if (relErr < 0.08) { verdict = 'usable'; cls = 'warn'; }
        else { verdict = state.scheme === 'token' ? 'try per-channel' : 'too aggressive'; cls = 'bad'; }
        s4.set(verdict, cls, state.scheme + ' · ' + (state.outliers ? 'outliers on' : 'clean'));
      }
      buildScene(); render();
      window.addEventListener('resize', () => { clearTimeout(render._t); render._t = setTimeout(render, 120); });
    }
  });
})();
