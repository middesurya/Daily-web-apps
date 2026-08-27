/* Module 2 — MHA → MQA → GQA. Real grouped attention on a toy sequence,
   showing the cache-reduction / expressivity tradeoff. */
(function () {
  'use strict';
  const K = window.KV, el = K.el;

  K.register({
    id: 'mod-gqa',
    nav: 'MQA / GQA',
    title: 'MHA → MQA → GQA',
    tag: 'share keys & values across query heads',
    intro:
      'The cheapest way to shrink the cache: stop storing a separate key/value for every attention head. ' +
      '<b>Multi-Query Attention (MQA)</b> shares one K/V across all query heads; <b>Grouped-Query Attention (GQA)</b> ' +
      'interpolates — <em>g</em> KV heads, each shared by a group of query heads. Cache shrinks by n_heads / n_kv. ' +
      'Below, real attention is computed on a toy 8-token sequence with 8 query heads; the panel shows how many ' +
      'distinct K/V slots must be cached and how much attention patterns collapse as groups merge.',
    mount(body) {
      const grid = el('div', { class: 'mod-grid' });
      const controls = el('div', { class: 'controls' });
      const out = el('div');
      grid.appendChild(controls); grid.appendChild(out); body.appendChild(grid);

      const nHeads = 8, seqLen = 8, dHead = 16;
      const state = { kv: 8, head: 0 };

      // Build a fixed toy scene: token embeddings, per-head Q/K/V projections.
      const rng = K.mulberry32(1234);
      const X = K.randMat(seqLen, dHead, rng, 1.0); // shared token features
      // Each query head has its own projection; KV heads too. We generate nHeads sets, then group.
      const Wq = [], Wk = [], Wv = [];
      for (let h = 0; h < nHeads; h++) { Wq.push(K.randMat(dHead, dHead, rng, 0.5)); Wk.push(K.randMat(dHead, dHead, rng, 0.5)); Wv.push(K.randMat(dHead, dHead, rng, 0.5)); }

      const kvSeg = K.segmented({
        label: 'KV heads (n_kv)',
        options: [{ k: 8, label: '8 · MHA' }, { k: 4, label: '4 · GQA' }, { k: 2, label: '2 · GQA' }, { k: 1, label: '1 · MQA' }],
        value: state.kv, onChange: v => { state.kv = +v; syncHeadSlider(); render(); }
      });
      const headSlider = K.slider({
        label: 'Inspect query head', min: 0, max: nHeads - 1, step: 1, value: 0,
        format: v => 'head ' + v, onInput: v => { state.head = v; render(); }
      });
      function syncHeadSlider() { /* head index stays valid; groups computed from it */ }

      controls.appendChild(kvSeg);
      controls.appendChild(headSlider);
      controls.appendChild(el('div', { class: 'formula', html: 'cache reduction = <span class="hl">n_heads / n_kv</span><br>quality: MHA ≥ GQA ≥ MQA (fewer independent K/V → less expressive)' }));
      controls.appendChild(el('div', { class: 'note', html: 'Llama-3, Mistral, and most modern models ship <b>GQA with 8 KV heads</b> — nearly MHA quality at a fraction of the cache. Llama-2-70B and PaLM proved MQA/GQA lose almost no accuracy.' }));

      const viz = el('div', { class: 'viz' });
      const cvs = el('canvas'); viz.appendChild(cvs);
      const cap = el('div', { class: 'ctrl-row', style: 'margin-top:10px', html: '<label>Attention weights for the selected query head (rows = query token, cols = key token)</label>' });
      viz.appendChild(cap);
      out.appendChild(viz);

      const s1 = K.statCard('KV slots cached'), s2 = K.statCard('Cache reduction'), s3 = K.statCard('This head’s KV group'), s4 = K.statCard('Pattern diversity');
      out.appendChild(el('div', { class: 'stat-row' }, [s1, s2, s3, s4]));

      function groupOf(headIdx, nkv) { const groupSize = nHeads / nkv; return Math.floor(headIdx / groupSize); }

      function computeAttn(headIdx, nkv) {
        // Query uses this head's Wq. Key/Value use the *group's* representative head (first head of the group).
        const g = groupOf(headIdx, nkv);
        const groupSize = nHeads / nkv;
        const repHead = g * groupSize; // representative KV head for the group
        const Q = K.matmul(X, Wq[headIdx]);
        const Kk = K.matmul(X, Wk[repHead]);
        const V = K.matmul(X, Wv[repHead]);
        return K.attention(Q, Kk, V, { causal: true }).attn;
      }

      // measure pattern diversity: average pairwise difference of attention maps across the 8 heads
      function diversity(nkv) {
        const maps = [];
        for (let h = 0; h < nHeads; h++) maps.push(computeAttn(h, nkv));
        let s = 0, cnt = 0;
        for (let a = 0; a < nHeads; a++) for (let b = a + 1; b < nHeads; b++) {
          let d = 0; for (let i = 0; i < seqLen; i++) for (let j = 0; j < seqLen; j++) d += Math.abs(maps[a][i][j] - maps[b][i][j]);
          s += d / (seqLen * seqLen); cnt++;
        }
        return s / cnt;
      }

      function render() {
        const nkv = state.kv;
        const attn = computeAttn(state.head, nkv);
        // draw heatmap
        const W = Math.min(out.clientWidth || 560, 560), cell = Math.floor((W - 40) / seqLen), size = cell * seqLen;
        const ctx = K.setupCanvas(cvs, size + 40, size + 24);
        ctx.clearRect(0, 0, size + 40, size + 24);
        for (let i = 0; i < seqLen; i++) for (let j = 0; j < seqLen; j++) {
          const a = attn[i][j];
          const t = Math.pow(a, 0.6);
          const r = Math.round(K.lerp(19, 167, t)), gg = Math.round(K.lerp(27, 139, t)), b = Math.round(K.lerp(43, 250, t));
          ctx.fillStyle = j > i ? '#0d1220' : `rgb(${r},${gg},${b})`;
          ctx.fillRect(40 + j * cell + 1, i * cell + 1, cell - 2, cell - 2);
        }
        ctx.fillStyle = '#6478a0'; ctx.font = '10px JetBrains Mono';
        for (let i = 0; i < seqLen; i++) { ctx.fillText('t' + i, 8, i * cell + cell / 2 + 4); ctx.fillText('t' + i, 40 + i * cell + cell / 2 - 6, size + 16); }

        const g = groupOf(state.head, nkv), groupSize = nHeads / nkv;
        s1.set(nkv + ' / ' + nHeads, nkv === nHeads ? 'good' : (nkv === 1 ? 'warn' : 'accent'), 'per layer');
        s2.set((nHeads / nkv).toFixed(0) + '×', nkv === nHeads ? '' : 'good', 'smaller K/V cache');
        s3.set('group ' + g, 'accent', 'heads ' + (g * groupSize) + '–' + (g * groupSize + groupSize - 1) + ' share K/V');
        const div0 = diversity(nHeads), div = diversity(nkv);
        const pct = div0 > 0 ? (div / div0 * 100) : 100;
        s4.set(pct.toFixed(0) + '%', pct > 80 ? 'good' : pct > 45 ? 'warn' : 'bad', 'vs. full MHA');
      }
      render();
      window.addEventListener('resize', () => { clearTimeout(render._t); render._t = setTimeout(render, 120); });
    }
  });
})();
