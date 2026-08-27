/* Module 6 — Inference Economics. Combine every knob into memory feasibility,
   decode throughput (bandwidth-bound), and $/1M tokens. The payoff calculator. */
(function () {
  'use strict';
  const K = window.KV, el = K.el;

  K.register({
    id: 'mod-economics',
    nav: 'Economics',
    title: 'Inference Economics',
    tag: 'memory → throughput → $ / 1M tokens',
    intro:
      'Autoregressive decoding is <b>memory-bandwidth bound</b>: to emit one token the GPU must read the entire model ' +
      'and the entire KV cache out of HBM. So cache size doesn\'t just cap context — it throttles tokens/sec and sets the ' +
      'cost per token. This calculator ties the whole lab together: pick a model, cache precision, batch, and context, ' +
      'and see whether it fits, how fast it decodes, and what it costs — versus a naive FP16 baseline.',
    mount(body) {
      const grid = el('div', { class: 'mod-grid' });
      const controls = el('div', { class: 'controls' });
      const out = el('div');
      grid.appendChild(controls); grid.appendChild(out); body.appendChild(grid);

      const state = { model: 'llama3-70b', gpu: 'h100-80', bits: 8, batch: 16, ctx: 13 };

      const modelSel = el('select', {}, Object.entries(K.MODELS).map(([k, m]) => el('option', { value: k, text: m.label })));
      modelSel.value = state.model; modelSel.addEventListener('change', () => { state.model = modelSel.value; render(); });
      const gpuSel = el('select', {}, Object.entries(K.GPUS).map(([k, g]) => el('option', { value: k, text: g.label })));
      gpuSel.value = state.gpu; gpuSel.addEventListener('change', () => { state.gpu = gpuSel.value; render(); });
      const bitsSeg = K.segmented({ label: 'KV cache precision', options: [{ k: 16, label: 'FP16' }, { k: 8, label: '8-bit' }, { k: 4, label: '4-bit' }], value: state.bits, onChange: v => { state.bits = +v; render(); } });
      const batchSlider = K.slider({ label: 'Batch size', min: 1, max: 256, step: 1, value: state.batch, format: v => v + '×', onInput: v => { state.batch = v; render(); } });
      const ctxSlider = K.slider({ label: 'Context length', min: 9, max: 20, step: 0.02, value: state.ctx, format: v => K.fmtNum(Math.round(2 ** v)), onInput: v => { state.ctx = v; render(); } });

      controls.appendChild(el('div', { class: 'ctrl' }, [el('div', { class: 'ctrl-row' }, [el('label', { text: 'Model' })]), modelSel]));
      controls.appendChild(el('div', { class: 'ctrl' }, [el('div', { class: 'ctrl-row' }, [el('label', { text: 'GPU (single)' })]), gpuSel]));
      controls.appendChild(bitsSeg);
      controls.appendChild(batchSlider);
      controls.appendChild(ctxSlider);
      controls.appendChild(el('div', { class: 'formula', html: 'tok/s ≈ <span class="hl">batch · bandwidth</span> / (weights + batch · cache)<br>$/1M = gpu $/hr / (tok/s · 3600 / 1e6)' }));

      const viz = el('div', { class: 'viz' });
      const memBar = el('div', { class: 'bar-track' });
      viz.appendChild(el('div', { class: 'ctrl-row', html: '<label>GPU memory budget</label>' }));
      viz.appendChild(memBar);
      viz.appendChild(el('div', { class: 'legend' }, [
        el('span', {}, [el('span', { class: 'dot', style: 'background:#5eead4' }), 'Weights']),
        el('span', {}, [el('span', { class: 'dot', style: 'background:#a78bfa' }), 'KV cache']),
        el('span', {}, [el('span', { class: 'dot', style: 'background:#fb7185' }), 'Overflow'])
      ]));
      const compareWrap = el('div', { style: 'margin-top:18px' });
      viz.appendChild(el('div', { class: 'ctrl-row', style: 'margin-top:16px', html: '<label>Throughput vs. naive FP16 baseline (same model/GPU/batch)</label>' }));
      viz.appendChild(compareWrap);
      out.appendChild(viz);

      const s1 = K.statCard('Fits?'), s2 = K.statCard('Decode throughput'), s3 = K.statCard('Cost / 1M tokens'), s4 = K.statCard('Savings vs FP16');
      out.appendChild(el('div', { class: 'stat-row' }, [s1, s2, s3, s4]));
      const note = el('div', { class: 'note' });
      out.appendChild(note);

      function cachePerSeq(m, seq, bits) {
        const bytes = bits / 8;
        return m.variant === 'MLA' ? K.mlaBytes(m, seq, Math.max(bytes, 0.5)) : K.kvBytes(m, seq, bytes);
      }
      function metrics(m, g, seq, bits, batch) {
        const wBytes = m.params * 2;
        const perSeq = cachePerSeq(m, seq, bits);
        const cacheTotal = perSeq * batch;
        const fits = (wBytes + cacheTotal) <= g.mem;
        const bwBytesPerSec = g.bw * 1e9;
        // bytes read per decode step across the batch: weights once + full cache
        const bytesPerStep = wBytes + cacheTotal;
        const stepsPerSec = bwBytesPerSec / bytesPerStep;   // decode steps/sec
        const tokPerSec = stepsPerSec * batch;              // one token per seq per step
        const tokPerHr = tokPerSec * 3600;
        const costPerM = g.price / (tokPerHr / 1e6);
        return { wBytes, cacheTotal, fits, tokPerSec, costPerM };
      }

      function render() {
        const m = K.MODELS[state.model], g = K.GPUS[state.gpu];
        const seq = Math.round(2 ** state.ctx);
        const cur = metrics(m, g, seq, state.bits, state.batch);
        // baseline: same model but forced FP16 MHA cache (no compression), same batch
        const mhaModel = m.variant === 'MLA' ? Object.assign({}, m, { variant: 'MHA', nKV: m.nHeads }) : m;
        const base = metrics(mhaModel, g, seq, 16, state.batch);

        // memory bar
        const gm = g.mem;
        const wPct = K.clamp(cur.wBytes / gm * 100, 0, 100);
        const total = cur.wBytes + cur.cacheTotal;
        const over = total > gm;
        const cPct = K.clamp(cur.cacheTotal / gm * 100, 0, 100 - wPct);
        memBar.innerHTML = '';
        memBar.appendChild(el('div', { class: 'bar-fill', style: `width:${wPct}%;background:linear-gradient(90deg,#5eead4,#2dd4bf)`, text: wPct > 10 ? K.fmtBytes(cur.wBytes) : '' }));
        memBar.appendChild(el('div', { class: 'bar-fill', style: `width:${cPct}%;background:linear-gradient(90deg,#a78bfa,#8b5cf6);color:#fff`, text: cPct > 10 ? K.fmtBytes(cur.cacheTotal) : '' }));
        if (over) { const oPct = K.clamp((total - gm) / gm * 100, 2, 40); memBar.appendChild(el('div', { class: 'bar-fill', style: `width:${oPct}%;background:repeating-linear-gradient(45deg,#fb7185,#fb7185 6px,#7f1d2d 6px,#7f1d2d 12px);color:#fff`, text: 'OOM' })); }

        // comparison bars (throughput)
        const maxT = Math.max(cur.tokPerSec, base.tokPerSec, 1);
        compareWrap.innerHTML = '';
        function cbar(label, val, color) {
          const row = el('div', { style: 'margin:6px 0' });
          row.appendChild(el('div', { class: 'ctrl-row', html: `<label>${label}</label><span class="val">${K.fmtNum(val)} tok/s</span>` }));
          const t = el('div', { class: 'bar-track', style: 'height:20px' });
          t.appendChild(el('div', { class: 'bar-fill', style: `width:${K.clamp(val / maxT * 100, 2, 100)}%;background:${color}` }));
          row.appendChild(t); return row;
        }
        compareWrap.appendChild(cbar('This config' + (cur.fits ? '' : ' (won\'t fit!)'), cur.fits ? cur.tokPerSec : 0, 'linear-gradient(90deg,#5eead4,#38bdf8)'));
        compareWrap.appendChild(cbar('Naive FP16 MHA', base.fits ? base.tokPerSec : 0, 'linear-gradient(90deg,#a78bfa,#8b5cf6)'));

        s1.set(cur.fits ? 'Yes ✓' : 'OOM ✗', cur.fits ? 'good' : 'bad', K.fmtBytes(total) + ' / ' + K.fmtBytes(gm));
        s2.set(cur.fits ? K.fmtNum(cur.tokPerSec) + '/s' : '—', cur.fits ? 'accent' : 'bad', cur.fits ? 'aggregate decode' : 'reduce batch/ctx');
        s3.set(cur.fits ? '$' + cur.costPerM.toFixed(3) : '—', cur.fits ? 'good' : 'bad', 'at ' + g.label + ' rental');
        const speedup = cur.fits && base.tokPerSec > 0 ? cur.tokPerSec / base.tokPerSec : 0;
        const costCut = cur.fits && base.fits ? (1 - cur.costPerM / base.costPerM) * 100 : (cur.fits && !base.fits ? 100 : 0);
        s4.set(base.fits ? (speedup >= 1 ? speedup.toFixed(2) + '× faster' : (1 / speedup).toFixed(2) + '× slower') : 'baseline OOMs', speedup >= 1 ? 'good' : 'warn', base.fits ? costCut.toFixed(0) + '% cheaper' : 'compression is the only way it fits');

        let msg;
        if (!cur.fits) msg = `<b>Won\'t fit.</b> This config needs ${K.fmtBytes(total)} but the ${g.label} has ${K.fmtBytes(gm)}. Drop the batch, shorten context, quantize the cache, or pick an MLA model — each frees exactly the memory the KV cache is eating.`;
        else if (m.variant === 'MLA') msg = `<b>MLA pays off hardest at scale.</b> DeepSeek-V3\'s latent cache keeps throughput high even at long context where an FP16 MHA model of similar size would be memory-starved or OOM. That's the whole reason its API is cheap.`;
        else if (!base.fits) msg = `Interesting: your compressed config fits where the <b>naive FP16 baseline OOMs entirely</b>. Compression isn't an optimization here — it's the difference between serving and not serving.`;
        else msg = `Every technique in this lab shows up here as tokens/sec and dollars. Try INT4 cache + higher batch: the smaller cache lets you pack more sequences per GPU, and throughput (which scales with batch until memory-bound) climbs with it.`;
        note.innerHTML = msg;
      }
      render();
      window.addEventListener('resize', () => { clearTimeout(render._t); render._t = setTimeout(render, 120); });
    }
  });
})();
