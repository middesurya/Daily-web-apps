/* Module 1 — The Memory Wall. Live KV-cache size vs. weights vs. GPU budget. */
(function () {
  'use strict';
  const K = window.KV, el = K.el;

  K.register({
    id: 'mod-wall',
    nav: 'Memory Wall',
    title: 'The Memory Wall',
    tag: 'cache = 2·L·layers·kv_heads·d_head·bytes',
    intro:
      'The model weights are loaded <em>once</em>. But every token in the context needs its key and value ' +
      'vectors kept in GPU memory so future tokens can attend to it — <b>at every layer, for every KV head</b>. ' +
      'This <strong>KV cache</strong> grows linearly with context length and, past a point, dwarfs the weights. ' +
      'It is the real reason long context and big batches are expensive. Move the sliders and watch it overflow the GPU.',
    mount(body) {
      const grid = el('div', { class: 'mod-grid' });
      const controls = el('div', { class: 'controls' });
      const out = el('div');
      grid.appendChild(controls); grid.appendChild(out); body.appendChild(grid);

      const state = { model: 'llama3-70b', gpu: 'h100-80', dtype: 'fp16', ctx: 15, batch: 1 };
      // ctx is log2 of tokens for smooth sliding

      const modelSel = el('select', {}, Object.entries(K.MODELS).map(([k, m]) => el('option', { value: k, text: m.label })));
      modelSel.value = state.model;
      modelSel.addEventListener('change', () => { state.model = modelSel.value; render(); });
      const gpuSel = el('select', {}, Object.entries(K.GPUS).map(([k, g]) => el('option', { value: k, text: g.label })));
      gpuSel.value = state.gpu;
      gpuSel.addEventListener('change', () => { state.gpu = gpuSel.value; render(); });

      const dtypeSeg = K.segmented({
        label: 'KV cache precision',
        options: [{ k: 'fp16', label: 'FP16' }, { k: 'fp8', label: 'FP8' }, { k: 'int4', label: 'INT4' }],
        value: state.dtype, onChange: v => { state.dtype = v; render(); }
      });

      const ctxSlider = K.slider({
        label: 'Context length (tokens)', min: 9, max: 22, step: 0.02, value: state.ctx,
        format: v => K.fmtNum(Math.round(2 ** v)),
        onInput: v => { state.ctx = v; render(); }
      });
      const batchSlider = K.slider({
        label: 'Batch size (concurrent sequences)', min: 1, max: 256, step: 1, value: state.batch,
        format: v => v + '×',
        onInput: v => { state.batch = v; render(); }
      });

      controls.appendChild(el('div', { class: 'ctrl' }, [el('div', { class: 'ctrl-row' }, [el('label', { text: 'Model' })]), modelSel]));
      controls.appendChild(el('div', { class: 'ctrl' }, [el('div', { class: 'ctrl-row' }, [el('label', { text: 'GPU' })]), gpuSel]));
      controls.appendChild(dtypeSeg);
      controls.appendChild(ctxSlider);
      controls.appendChild(batchSlider);

      const formula = el('div', { class: 'formula' });
      controls.appendChild(formula);

      // output
      const viz = el('div', { class: 'viz' });
      const barWeights = el('div', { class: 'bar-track' });
      const barCache = el('div', { class: 'bar-track' });
      viz.appendChild(el('div', { class: 'ctrl-row', html: '<label>Weights vs. KV cache, scaled to GPU memory</label>' }));
      viz.appendChild(el('div', { class: 'legend' }, [
        el('span', {}, [el('span', { class: 'dot', style: 'background:#5eead4' }), 'Model weights']),
        el('span', {}, [el('span', { class: 'dot', style: 'background:#a78bfa' }), 'KV cache']),
        el('span', {}, [el('span', { class: 'dot', style: 'background:#243149' }), 'Free / overflow'])
      ]));
      viz.appendChild(el('div', { class: 'ctrl-row', style: 'margin-top:12px', html: '<label style="color:#5eead4">Weights</label>' }));
      viz.appendChild(barWeights);
      viz.appendChild(el('div', { class: 'ctrl-row', style: 'margin-top:12px', html: '<label style="color:#a78bfa">KV cache</label>' }));
      viz.appendChild(barCache);
      out.appendChild(viz);

      const s1 = K.statCard('KV cache size'), s2 = K.statCard('Model weights'),
        s3 = K.statCard('Cache / weights'), s4 = K.statCard('Max context on this GPU');
      const stats = el('div', { class: 'stat-row' }, [s1, s2, s3, s4]);
      out.appendChild(stats);
      const note = el('div', { class: 'note' });
      out.appendChild(note);

      function render() {
        const m = K.MODELS[state.model], g = K.GPUS[state.gpu];
        const bytes = K.DTYPES[state.dtype];
        const seq = Math.round(2 ** state.ctx);
        const isMLA = m.variant === 'MLA';
        const perSeq = isMLA ? K.mlaBytes(m, seq, bytes) : K.kvBytes(m, seq, bytes);
        const cache = perSeq * state.batch;
        const wBytes = m.params * 2; // fp16 weights
        const total = cache + wBytes;

        // bars scaled to GPU memory
        const gm = g.mem;
        const wPct = K.clamp(wBytes / gm * 100, 0, 100);
        const cPctRaw = cache / gm * 100;
        const cPct = K.clamp(cPctRaw, 0, 100);
        barWeights.innerHTML = '';
        barWeights.appendChild(el('div', { class: 'bar-fill', style: `width:${wPct}%;background:linear-gradient(90deg,#5eead4,#2dd4bf)`, text: wPct > 12 ? K.fmtBytes(wBytes) : '' }));
        barCache.innerHTML = '';
        const over = total > gm;
        barCache.appendChild(el('div', { class: 'bar-fill', style: `width:${cPct}%;background:linear-gradient(90deg,#a78bfa,${over ? '#fb7185' : '#8b5cf6'})`, text: cPct > 12 ? K.fmtBytes(cache) : '' }));

        s1.set(K.fmtBytes(cache), cache > wBytes ? 'warn' : 'accent', state.batch > 1 ? state.batch + ' seqs' : 'single sequence');
        s2.set(K.fmtBytes(wBytes), 'good', 'FP16, loaded once');
        const ratio = cache / wBytes;
        s3.set(ratio.toFixed(2) + '×', ratio > 1 ? 'bad' : 'good', ratio > 1 ? 'cache dominates' : 'weights dominate');

        // max context: solve for seq where wBytes + batch*perTok*seq = gm
        const perTok = (isMLA ? K.mlaBytes(m, 1, bytes) : K.kvBytes(m, 1, bytes)) * state.batch;
        const maxSeq = Math.max(0, Math.floor((gm - wBytes) / perTok));
        s4.set(maxSeq <= 0 ? 'OOM' : K.fmtNum(maxSeq), maxSeq <= 0 ? 'bad' : (maxSeq < 8192 ? 'warn' : 'good'),
          maxSeq <= 0 ? 'weights alone overflow' : 'tokens before OOM');

        formula.innerHTML =
          `cache = 2 · <span class="hl">${m.layers}</span> layers · <span class="hl">${isMLA ? '(d_c ' + m.mla.dc + ' + rope ' + m.mla.dRope + ')' : m.nKV + ' kv_heads · ' + m.dHead + ' d_head'}</span>` +
          `<br>&nbsp;&nbsp;&nbsp;&nbsp;· <span class="hl">${K.fmtNum(seq)}</span> tokens · <span class="hl">${bytes}</span> B · <span class="hl">${state.batch}</span> batch = <span class="hl">${K.fmtBytes(cache)}</span>`;

        let msg;
        if (over) msg = `<b>Overflow.</b> Weights + cache = ${K.fmtBytes(total)} exceeds the ${g.label}'s ${K.fmtBytes(gm)}. In production you'd shard across GPUs, drop batch size, or compress the cache — the subject of the next four modules.`;
        else if (ratio > 1) msg = `<b>Cache dominates.</b> The KV cache is now larger than the model itself. This is exactly why long-context serving is memory-bound, and why <b>GQA</b> and <b>MLA</b> (Modules 2–3) exist.`;
        else if (isMLA) msg = `<b>DeepSeek-V3 uses MLA</b>, so despite being 671B params its per-token cache is tiny — it caches a shared latent of ${m.mla.dc + m.mla.dRope} dims/layer instead of ${m.nKV * m.dHead} for full MHA. That's the breakthrough that made its inference cheap.`;
        else msg = `Weights still dominate here. Push the context or batch slider up and watch the purple bar overtake the teal one — the moment inference becomes memory-bound.`;
        note.innerHTML = msg;
      }
      render();
    }
  });
})();
