/* Module 3 — Multi-head Latent Attention (DeepSeek). Learn (via real gradient
   descent, in-browser) a low-rank down/up projection that compresses the KV
   cache into a shared latent, and measure reconstruction error vs. compression. */
(function () {
  'use strict';
  const K = window.KV, el = K.el;

  K.register({
    id: 'mod-mla',
    nav: 'MLA (DeepSeek)',
    title: 'Multi-head Latent Attention',
    tag: 'cache a shared low-rank latent, not full K/V',
    intro:
      'DeepSeek-V2/V3\'s breakthrough. Instead of caching full keys and values, MLA learns a <b>down-projection</b> ' +
      'that squeezes them into a small shared <em>latent</em> vector c (cached), and an <b>up-projection</b> that ' +
      'reconstructs K and V on the fly. Because real KV activations are approximately low-rank, a latent far smaller ' +
      'than the full width loses almost nothing. Below, <b>actual gradient descent runs in your browser</b> to learn ' +
      'the projections on toy KV activations — watch the reconstruction error fall as it trains.',
    mount(body) {
      const grid = el('div', { class: 'mod-grid' });
      const controls = el('div', { class: 'controls' });
      const out = el('div');
      grid.appendChild(controls); grid.appendChild(out); body.appendChild(grid);

      const seq = 48, d = 64, rTrue = 12; // intrinsic rank of the toy KV signal
      const state = { dc: 8, lr: 0.05, running: false, step: 0, loss0: null };

      // Toy KV activations with low-rank structure + noise: Y = A(seq×rTrue) · B(rTrue×d) + noise
      const rng = K.mulberry32(7);
      const A = K.randMat(seq, rTrue, rng, 1.0), B = K.randMat(rTrue, d, rng, 1.0);
      let Y = K.matmul(A, B);
      const nrng = K.mulberry32(99);
      for (let i = 0; i < seq; i++) for (let j = 0; j < d; j++) Y[i][j] += K.gaussian(nrng) * 0.25;
      const Ynorm = K.frob(Y);

      // learnable projections
      let D, U; // D:(d×dc) down, U:(dc×d) up
      function initParams() {
        const r = K.mulberry32(state.dc * 31 + 5);
        D = K.randMat(d, state.dc, r, 1 / Math.sqrt(d));
        U = K.randMat(state.dc, d, r, 1 / Math.sqrt(state.dc));
        state.step = 0; state.loss0 = null; history.length = 0;
      }

      function forwardLoss() {
        const C = K.matmul(Y, D);       // latent (seq×dc)  — this is what gets cached
        const R = K.matmul(C, U);       // reconstruction (seq×d)
        const relErr = K.diffFrob(R, Y) / Ynorm;
        return { C, R, relErr };
      }
      // one full-batch gradient step on L = ||Y D U - Y||_F^2
      function trainStep() {
        const C = K.matmul(Y, D);            // seq×dc
        const R = K.matmul(C, U);            // seq×d
        const Res = K.mat(seq, d);
        for (let i = 0; i < seq; i++) for (let j = 0; j < d; j++) Res[i][j] = 2 * (R[i][j] - Y[i][j]);
        const gU = K.matmul(K.transpose(C), Res);           // dc×d
        const gD = K.matmul(K.transpose(Y), K.matmul(Res, K.transpose(U))); // d×dc
        const scale = state.lr / (seq * d);
        for (let i = 0; i < d; i++) for (let j = 0; j < state.dc; j++) D[i][j] -= scale * gD[i][j];
        for (let i = 0; i < state.dc; i++) for (let j = 0; j < d; j++) U[i][j] -= scale * gU[i][j];
        state.step++;
      }

      const history = [];

      // controls
      const dcSlider = K.slider({
        label: 'Latent dim d_c (cached width)', min: 2, max: 40, step: 1, value: state.dc,
        format: v => v + ' / ' + d, onInput: v => { state.dc = v; initParams(); render(); }
      });
      const lrSlider = K.slider({
        label: 'Learning rate', min: 0.005, max: 0.3, step: 0.005, value: state.lr,
        format: v => v.toFixed(3), onInput: v => { state.lr = v; }
      });
      const trainBtn = el('button', { class: 'btn primary', text: '▶ Train projection' });
      const resetBtn = el('button', { class: 'btn ghost', text: '↺ Reset' });
      trainBtn.addEventListener('click', () => { state.running = !state.running; trainBtn.textContent = state.running ? '⏸ Pause' : '▶ Train projection'; if (state.running) loop(); });
      resetBtn.addEventListener('click', () => { state.running = false; trainBtn.textContent = '▶ Train projection'; initParams(); render(); });

      controls.appendChild(dcSlider);
      controls.appendChild(lrSlider);
      controls.appendChild(el('div', { style: 'display:flex;gap:10px' }, [trainBtn, resetBtn]));
      controls.appendChild(el('div', { class: 'formula', html: 'cache latent c = Y·<span class="hl">W_down</span> &nbsp;(width d_c)<br>reconstruct K,V = c·<span class="hl">W_up</span><br>compression = d / d_c' }));
      controls.appendChild(el('div', { class: 'note', html: '<b>Decoupled RoPE:</b> rotary position can\'t pass through a shared latent, so MLA keeps a tiny separate rope-key (here modeled as a fixed 64-dim add-on in the presets). DeepSeek-V3 caches only <b>~576 dims/layer</b> vs. <b>16,384</b> for full MHA — a ~28× cache cut at 671B params.' }));

      // output: loss curve + reconstruction heatmaps
      const viz = el('div', { class: 'viz' });
      const cvs = el('canvas'); viz.appendChild(cvs);
      viz.appendChild(el('div', { class: 'ctrl-row', style: 'margin-top:8px', html: '<label>Training loss — relative reconstruction error of the KV cache over gradient steps</label>' }));
      out.appendChild(viz);

      const s1 = K.statCard('Reconstruction error'), s2 = K.statCard('Cache compression'), s3 = K.statCard('Training step'), s4 = K.statCard('DeepSeek-V3 cache @128k');
      out.appendChild(el('div', { class: 'stat-row' }, [s1, s2, s3, s4]));

      function drawLoss() {
        const W = Math.min(out.clientWidth || 560, 560), H = 190;
        const ctx = K.setupCanvas(cvs, W, H);
        ctx.clearRect(0, 0, W, H);
        // axes
        ctx.strokeStyle = '#243149'; ctx.lineWidth = 1;
        ctx.beginPath(); ctx.moveTo(38, 8); ctx.lineTo(38, H - 22); ctx.lineTo(W - 8, H - 22); ctx.stroke();
        ctx.fillStyle = '#6478a0'; ctx.font = '10px JetBrains Mono';
        ctx.fillText('rel err', 4, 14); ctx.fillText('1.0', 20, 14); ctx.fillText('0', 26, H - 24);
        ctx.fillText('steps →', W - 60, H - 8);
        if (history.length > 1) {
          const n = history.length;
          ctx.strokeStyle = '#5eead4'; ctx.lineWidth = 2; ctx.beginPath();
          for (let i = 0; i < n; i++) {
            const x = 38 + (i / (n - 1)) * (W - 46);
            const yy = (H - 22) - K.clamp(history[i], 0, 1) * (H - 30);
            if (i === 0) ctx.moveTo(x, yy); else ctx.lineTo(x, yy);
          }
          ctx.stroke();
          const last = history[n - 1];
          const ly = (H - 22) - K.clamp(last, 0, 1) * (H - 30);
          ctx.fillStyle = '#5eead4'; ctx.beginPath(); ctx.arc(38 + (W - 46), ly, 3.5, 0, 7); ctx.fill();
        } else {
          ctx.fillStyle = '#6478a0'; ctx.font = '12px Inter';
          ctx.fillText('Press “Train projection” to run gradient descent…', 60, H / 2);
        }
      }

      function render() {
        const f = forwardLoss();
        if (state.loss0 == null) state.loss0 = f.relErr;
        if (history.length === 0) history.push(f.relErr);
        drawLoss();
        s1.set((f.relErr * 100).toFixed(1) + '%', f.relErr < 0.15 ? 'good' : f.relErr < 0.35 ? 'warn' : 'bad', 'lower = latent captures K/V');
        const comp = d / state.dc;
        s2.set(comp.toFixed(1) + '×', comp > 4 ? 'good' : 'accent', 'smaller cache');
        s3.set(state.step.toString(), 'accent', state.running ? 'training…' : 'paused');
        // DeepSeek preset cache at 128k
        const m = K.MODELS['deepseek-v3'];
        const mlaB = K.mlaBytes(m, 128000, 1); // fp8-ish
        const mhaB = K.kvBytes({ layers: m.layers, nKV: m.nHeads, dHead: m.dHead }, 128000, 2);
        s4.set(K.fmtBytes(mlaB), 'good', 'vs ' + K.fmtBytes(mhaB) + ' full MHA');
      }

      let raf = 0;
      function loop() {
        if (!state.running) return;
        for (let k = 0; k < 4; k++) trainStep(); // several steps per frame
        const f = forwardLoss();
        history.push(f.relErr);
        if (history.length > 400) history.shift();
        render();
        if (state.step > 4000) { state.running = false; trainBtn.textContent = '▶ Train projection'; return; }
        raf = requestAnimationFrame(loop);
      }

      initParams();
      render();
      window.addEventListener('resize', () => { clearTimeout(render._t); render._t = setTimeout(render, 120); });
    }
  });
})();
