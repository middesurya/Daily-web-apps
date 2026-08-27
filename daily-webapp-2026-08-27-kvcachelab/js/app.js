/* KVCacheLab — bootstrap. Mounts all registered modules and fills the hero stat. */
(function () {
  'use strict';
  const K = window.KV, el = K.el;

  function heroStat() {
    const host = K.qs('#hero-stat');
    if (!host) return;
    // A punchy live figure: Llama-3-70B KV cache at 128k context, one sequence.
    const m = K.MODELS['llama3-70b'];
    const seq = 128000;
    const cache = K.kvBytes(m, seq, 2);
    const weights = m.params * 2;
    host.appendChild(el('div', { class: 'ctrl-row', html: '<label>Llama-3-70B · 128k context · one sequence</label>' }));
    host.appendChild(el('div', { style: 'font-family:JetBrains Mono;font-size:34px;font-weight:700;color:#a78bfa;margin:6px 0 2px', text: K.fmtBytes(cache) }));
    host.appendChild(el('div', { style: 'font-size:13px;color:#9fb0cc', html: 'of KV cache — <b style="color:#5eead4">' + (cache / weights).toFixed(2) + '×</b> the size of the model\'s own weights (' + K.fmtBytes(weights) + ').' }));
    host.appendChild(el('div', { class: 'note', style: 'margin-top:16px', html: 'That\'s <b>one</b> sequence eating 30% of the model\'s footprint. Serve a batch of them and the cache is <i>all</i> that matters — it, not the weights, decides how many users fit on a GPU. This lab is about the five ways the field fixes that.' }));
  }

  function boot() {
    heroStat();
    K.mountAll();
  }
  if (document.readyState === 'loading') document.addEventListener('DOMContentLoaded', boot);
  else boot();
})();
