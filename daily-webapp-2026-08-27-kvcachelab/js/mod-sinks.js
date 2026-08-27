/* Module 4 — Attention Sinks / StreamingLLM. Stream a long sequence through a
   sliding window; watch the model break when the first tokens are evicted, and
   recover when "sink" tokens are kept. */
(function () {
  'use strict';
  const K = window.KV, el = K.el;

  K.register({
    id: 'mod-sinks',
    nav: 'Attention Sinks',
    title: 'Attention Sinks & StreamingLLM',
    tag: 'why evicting token 0 breaks everything',
    intro:
      'To cap the cache you\'d think you could just keep a <b>sliding window</b> of recent tokens. But softmax must ' +
      'put its probability <em>somewhere</em>; models learn to dump excess attention onto the first few tokens — the ' +
      '<b>attention sink</b>. Evict those and the score distribution destabilizes, and perplexity explodes. ' +
      '<b>StreamingLLM</b>\'s fix is almost trivial: always keep a handful of initial "sink" tokens in the cache ' +
      'alongside the sliding window. Below, a toy autoregressive signal is streamed; watch the error blow up without sinks and stay flat with them.',
    mount(body) {
      const grid = el('div', { class: 'mod-grid' });
      const controls = el('div', { class: 'controls' });
      const out = el('div');
      grid.appendChild(controls); grid.appendChild(out); body.appendChild(grid);

      const dHead = 24, total = 300;
      const state = { window: 32, sinks: 4, mode: 'sink' };

      // Build a synthetic stream where each token's "true" value depends on a slow global
      // context anchored at the start (modeled by sink tokens carrying large-norm keys).
      // Values are fixed per token. Attention is modeled with an explicit, correct
      // logit structure that reproduces the attention-sink phenomenon:
      //   • the first few tokens are learned "sinks" with a fixed, distance-independent
      //     logit — softmax parks a large chunk of its mass there no matter how far away;
      //   • all other tokens get a recency logit that decays with distance.
      // Evicting the sinks removes that fixed mass and forces softmax to renormalize the
      // remaining (recent) tokens to 1.0 — systematically corrupting the output. Keeping a
      // handful of sink tokens restores the correct normalization. This is exactly the
      // StreamingLLM result, made explicit so the effect is unambiguous.
      const rng = K.mulberry32(2024);
      const nSinkTrue = 4;      // tokens the model learned to use as sinks
      const SINK_LOGIT = 0.55;  // fixed, distance-independent attractiveness of a sink
      const DECAY = 0.32;       // recency decay for ordinary tokens
      const V = K.randMat(total, dHead, rng, 1.0);
      // give sink tokens a distinctive value so losing them clearly shifts the output
      const sinkVal = K.randMat(1, dHead, rng, 1.0)[0];
      for (let i = 0; i < nSinkTrue; i++) for (let p = 0; p < dHead; p++) V[i][p] = sinkVal[p] * 1.3;

      function logitOf(i, j) { return (j < nSinkTrue) ? SINK_LOGIT : -DECAY * (i - j); }
      function outputFor(i, idx) {
        const lg = idx.map(j => logitOf(i, j));
        const a = K.softmaxRow(Float64Array.from(lg));
        const o = new Float64Array(dHead);
        for (let k = 0; k < idx.length; k++) { const w = a[k], vj = V[idx[k]]; for (let p = 0; p < dHead; p++) o[p] += w * vj[p]; }
        return o;
      }
      // full (oracle) attention: attend to every past token
      function oracleOut(i) { const idx = []; for (let j = 0; j <= i; j++) idx.push(j); return outputFor(i, idx); }
      // windowed attention with optional retained sinks
      function windowedOut(i, win, nSink, useSink) {
        const idx = [];
        if (useSink) for (let s = 0; s < nSink && s <= i; s++) idx.push(s);
        const start = Math.max(useSink ? nSink : 0, i - win + 1);
        for (let j = start; j <= i; j++) idx.push(j);
        return { out: outputFor(i, idx), nKept: idx.length };
      }

      const winSlider = K.slider({ label: 'Sliding window size', min: 8, max: 96, step: 1, value: state.window, format: v => v + ' tok', onInput: v => { state.window = v; render(); } });
      const sinkSlider = K.slider({ label: 'Sink tokens kept', min: 0, max: 8, step: 1, value: state.sinks, format: v => v + '', onInput: v => { state.sinks = v; render(); } });
      const modeSeg = K.segmented({
        label: 'Cache policy', options: [
          { k: 'dense', label: 'Full (oracle)' }, { k: 'window', label: 'Window only' }, { k: 'sink', label: 'Window + sinks' }
        ], value: state.mode, onChange: v => { state.mode = v; render(); }
      });

      controls.appendChild(modeSeg);
      controls.appendChild(winSlider);
      controls.appendChild(sinkSlider);
      controls.appendChild(el('div', { class: 'formula', html: 'cache size = <span class="hl">window + sinks</span> tokens (constant!)<br>“Window only” drops the sinks → error explodes' }));
      controls.appendChild(el('div', { class: 'note', html: 'Xiao et al. (MIT, 2023) found keeping just <b>4 sink tokens</b> lets a model stream <b>millions</b> of tokens with a fixed cache and stable perplexity — no retraining. Set the policy to “Window only” and watch the red curve diverge the instant the window slides past the sinks.' }));

      const viz = el('div', { class: 'viz' });
      const cvs = el('canvas'); viz.appendChild(cvs);
      viz.appendChild(el('div', { class: 'ctrl-row', style: 'margin-top:8px', html: '<label>Per-token reconstruction error vs. full-attention oracle, as the stream advances →</label>' }));
      viz.appendChild(el('div', { class: 'legend' }, [
        el('span', {}, [el('span', { class: 'dot', style: 'background:#fb7185' }), 'Window only']),
        el('span', {}, [el('span', { class: 'dot', style: 'background:#5eead4' }), 'Window + sinks']),
        el('span', {}, [el('span', { class: 'dot', style: 'background:#6478a0' }), 'window edge']),
      ]));
      out.appendChild(viz);

      const s1 = K.statCard('Cache size'), s2 = K.statCard('Avg error (window)'), s3 = K.statCard('Avg error (+sinks)'), s4 = K.statCard('Stability');
      out.appendChild(el('div', { class: 'stat-row' }, [s1, s2, s3, s4]));

      function seriesFor(useSink, nSink) {
        const errs = new Float64Array(total);
        for (let i = 0; i < total; i++) {
          const o = oracleOut(i);
          const w = windowedOut(i, state.window, nSink, useSink).out;
          let s = 0, on = 0; for (let p = 0; p < dHead; p++) { const dff = w[p] - o[p]; s += dff * dff; on += o[p] * o[p]; }
          errs[i] = Math.sqrt(s) / (Math.sqrt(on) + 1e-9);
        }
        return errs;
      }

      function render() {
        const eWin = seriesFor(false, 0);
        const eSink = seriesFor(true, state.sinks);
        const W = Math.min(out.clientWidth || 560, 560), H = 210;
        const ctx = K.setupCanvas(cvs, W, H);
        ctx.clearRect(0, 0, W, H);
        const maxE = 1.6;
        ctx.strokeStyle = '#243149'; ctx.beginPath(); ctx.moveTo(34, 8); ctx.lineTo(34, H - 20); ctx.lineTo(W - 6, H - 20); ctx.stroke();
        ctx.fillStyle = '#6478a0'; ctx.font = '10px JetBrains Mono';
        ctx.fillText(maxE.toFixed(1), 8, 14); ctx.fillText('0', 22, H - 22); ctx.fillText('token index →', W - 84, H - 6);
        // window-edge marker: where window first slides past sinks
        const edge = state.window;
        const ex = 34 + (edge / total) * (W - 40);
        ctx.strokeStyle = '#6478a0'; ctx.setLineDash([3, 3]); ctx.beginPath(); ctx.moveTo(ex, 8); ctx.lineTo(ex, H - 20); ctx.stroke(); ctx.setLineDash([]);
        function plot(arr, color) {
          ctx.strokeStyle = color; ctx.lineWidth = 1.8; ctx.beginPath();
          for (let i = 0; i < total; i++) { const x = 34 + (i / (total - 1)) * (W - 40); const y = (H - 20) - K.clamp(arr[i] / maxE, 0, 1) * (H - 28); if (i === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y); }
          ctx.stroke();
        }
        if (state.mode !== 'sink') plot(eWin, '#fb7185');
        if (state.mode !== 'window') plot(eSink, '#5eead4');

        const avg = a => { let s = 0; for (let i = state.window; i < total; i++) s += a[i]; return s / (total - state.window); };
        const aw = avg(eWin), as = avg(eSink);
        s1.set((state.window + (state.mode === 'window' ? 0 : state.sinks)) + ' tok', 'accent', 'constant vs. ' + total + ' full');
        s2.set((aw * 100).toFixed(0) + '%', aw > 0.4 ? 'bad' : 'warn', 'sinks evicted');
        s3.set((as * 100).toFixed(0) + '%', as < 0.2 ? 'good' : 'warn', state.sinks + ' sinks kept');
        const ratio = aw / (as + 1e-4);
        let verdict;
        if (as < 0.02 && aw > 0.3) verdict = 'sinks fix it ✓';
        else if (ratio > 2) verdict = ratio > 50 ? '50×+ worse' : ratio.toFixed(1) + '× worse';
        else verdict = 'similar';
        s4.set(verdict, (as < 0.02 && aw > 0.3) ? 'good' : ratio > 2 ? 'bad' : 'good',
          ratio > 2 ? 'sinks essential here' : 'window big enough');
      }
      render();
      window.addEventListener('resize', () => { clearTimeout(render._t); render._t = setTimeout(render, 120); });
    }
  });
})();
