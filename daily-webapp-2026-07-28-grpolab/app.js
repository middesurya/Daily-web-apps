/* GRPOLab app.js — UI + live training, dependency-free.
 * All ML lives in engine.js (window.GRPO). This file is glue + canvas charts. */
(function () {
  'use strict';
  const G = window.GRPO;
  const $ = (s, r) => (r || document).querySelector(s);
  const $$ = (s, r) => Array.from((r || document).querySelectorAll(s));

  /* ---------- tabs ---------- */
  $$('#tabs .tab').forEach(t => t.addEventListener('click', () => {
    $$('#tabs .tab').forEach(x => x.classList.remove('active'));
    $$('.module').forEach(x => x.classList.remove('active'));
    t.classList.add('active');
    $('#m-' + t.dataset.m).classList.add('active');
    if (t.dataset.m === 'adv') Adv.ensure();
    if (t.dataset.m === 'ppo') Ppo.draw();
  }));

  /* ---------- tiny canvas chart helper ---------- */
  function fit(cv, h) {
    const dpr = window.devicePixelRatio || 1;
    const w = cv.clientWidth || cv.parentElement.clientWidth;
    cv.width = w * dpr; cv.height = h * dpr;
    const ctx = cv.getContext('2d'); ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    return { ctx, w, h };
  }
  // line chart: series = [{data:[], color, max}], x from 0..N
  function lineChart(cv, height, series, opts) {
    opts = opts || {};
    const { ctx, w, h } = fit(cv, height);
    ctx.clearRect(0, 0, w, h);
    const padL = 34, padR = 10, padT = 10, padB = 20;
    const iw = w - padL - padR, ih = h - padT - padB;
    // grid
    ctx.strokeStyle = 'rgba(42,58,82,.5)'; ctx.lineWidth = 1; ctx.font = '10px ui-monospace,monospace';
    ctx.fillStyle = '#5b6d88'; ctx.textAlign = 'right'; ctx.textBaseline = 'middle';
    for (let g = 0; g <= 4; g++) {
      const y = padT + ih * g / 4; ctx.beginPath(); ctx.moveTo(padL, y); ctx.lineTo(w - padR, y); ctx.stroke();
      ctx.fillText((1 - g / 4).toFixed(2), padL - 6, y);
    }
    // chance line
    if (opts.chance != null) {
      ctx.strokeStyle = '#ffb454'; ctx.setLineDash([5, 4]); ctx.lineWidth = 1.2;
      const y = padT + ih * (1 - Math.min(1, opts.chance / (opts.accMax || 1)));
      ctx.beginPath(); ctx.moveTo(padL, y); ctx.lineTo(w - padR, y); ctx.stroke(); ctx.setLineDash([]);
    }
    series.forEach(s => {
      if (!s.data.length) return;
      const mx = s.max || 1;
      // each series fills the width relative to its OWN expected final length
      const xm = Math.max((s.xmax || s.data.length) - 1, 1);
      const px = i => padL + iw * Math.min(1, i / xm);
      ctx.strokeStyle = s.color; ctx.lineWidth = s.width || 2; ctx.beginPath();
      s.data.forEach((v, i) => {
        const y = padT + ih * (1 - Math.max(0, Math.min(1, v / mx)));
        i ? ctx.lineTo(px(i), y) : ctx.moveTo(px(i), y);
      });
      ctx.stroke();
      const li = s.data.length - 1, lv = s.data[li];
      const ly = padT + ih * (1 - Math.max(0, Math.min(1, lv / mx)));
      ctx.fillStyle = s.color.indexOf('rgba') === 0 ? s.color : s.color;
      ctx.beginPath(); ctx.arc(px(li), ly, 2.6, 0, 7); ctx.fill();
    });
    ctx.fillStyle = '#5b6d88'; ctx.textAlign = 'center'; ctx.textBaseline = 'top';
    ctx.fillText(opts.xlabel || 'step', padL + iw / 2, h - 12);
  }
  // horizontal-ish bar chart for advantages/rewards
  function barChart(cv, height, items, opts) {
    opts = opts || {};
    const { ctx, w, h } = fit(cv, height);
    ctx.clearRect(0, 0, w, h);
    const n = items.length, padL = 30, padR = 12, padT = 10, padB = 22;
    const iw = w - padL - padR, ih = h - padT - padB;
    const gap = 6, bw = (iw / n) - gap;
    let mn = 0, mx = 0; items.forEach(it => { mn = Math.min(mn, it.v); mx = Math.max(mx, it.v); });
    mx = Math.max(mx, 0.1); mn = Math.min(mn, -0.1);
    const zero = padT + ih * (mx / (mx - mn));
    ctx.strokeStyle = 'rgba(90,109,136,.6)'; ctx.beginPath(); ctx.moveTo(padL, zero); ctx.lineTo(w - padR, zero); ctx.stroke();
    ctx.font = '10px ui-monospace,monospace'; ctx.textAlign = 'center';
    items.forEach((it, i) => {
      const x = padL + i * (bw + gap) + gap / 2;
      const y = it.v >= 0 ? padT + ih * ((mx - it.v) / (mx - mn)) : zero;
      const hh = Math.abs(ih * it.v / (mx - mn));
      ctx.fillStyle = it.color || (it.v >= 0 ? '#3ddc84' : '#ff6b6b');
      ctx.fillRect(x, y, bw, Math.max(1, hh));
      ctx.fillStyle = '#8497b0'; ctx.textBaseline = it.v >= 0 ? 'bottom' : 'top';
      ctx.fillText(it.v.toFixed(2), x + bw / 2, it.v >= 0 ? y - 2 : y + hh + 2);
      if (it.label) { ctx.fillStyle = '#5b6d88'; ctx.textBaseline = 'top'; ctx.fillText(it.label, x + bw / 2, h - 12); }
    });
  }

  /* ---------- async runner: run steps within a time budget per frame ---------- */
  function Runner() { this.stop = false; }
  Runner.prototype.loop = function (stepFn, doneFn, budgetMs) {
    const self = this; budgetMs = budgetMs || 40;
    function tick() {
      if (self.stop) return;
      const t0 = performance.now();
      let cont = true;
      while (cont && performance.now() - t0 < budgetMs) cont = stepFn();
      if (!cont) { doneFn && doneFn(); return; }
      setTimeout(tick, 0);
    }
    setTimeout(tick, 0);
  };

  const PRESETS = {
    easy:   { task: 'add', maxOperand: 4, answerMin: 0, answerMax: 8, maxGen: 3, threeOperand: false,
              hint: 'a + b, single-digit answer. Converges to ~85%.' },
    medium: { task: 'addsub', maxOperand: 5, answerMin: 0, answerMax: 9, maxGen: 3, threeOperand: false,
              hint: 'a ± b with subtraction. Harder credit assignment — climbs slower.' },
    hard:   { task: 'addsub', maxOperand: 5, answerMin: 0, answerMax: 9, maxGen: 4, threeOperand: true,
              hint: 'a ± b ± c, three operands. A genuine challenge for a tiny GRU + sparse RL.' }
  };

  /* ================= MODULE 1: TRAINER ================= */
  const Train = (function () {
    let runner = null, policy = null, ref = null, cfg = null, step = 0, preset = 'easy';
    let chance = 0.11, running = false;
    const H = { acc: [], reward: [], ent: [], evalAcc: [] };
    const MAX_STEPS = 480, PRE_STEPS = 150, EVAL_EVERY = 12, EVAL_N = 160;
    const el = {
      run: $('#t-run'), reset: $('#t-reset'), led: $('#t-led'), msg: $('#t-statusmsg'),
      acc: $('#t-acc'), reward: $('#t-reward'), stepN: $('#t-step'), len: $('#t-len'),
      chart: $('#t-chart'), samples: $('#t-samples'), phase: $('#t-phase'),
      group: $('#t-group'), lr: $('#t-lr'), beta: $('#t-beta'), ent: $('#t-ent'), pre: $('#t-pre')
    };
    function readCfg() {
      const c = Object.assign(G.defaultConfig(), PRESETS[preset]);
      c.group = +el.group.value; c.lr = +el.lr.value / 1000; c.beta = +el.beta.value / 100;
      c.entropy = +el.ent.value / 1000; c.seed = 1234;
      c.reward = { correct: 1.0, format: 0.0, lengthBonus: 0.0 };
      return c;
    }
    function bindSliders() {
      const upd = () => {
        $('#t-groupv').textContent = el.group.value;
        $('#t-lrv').textContent = (+el.lr.value / 1000).toFixed(3);
        $('#t-betav').textContent = (+el.beta.value / 100).toFixed(3);
        $('#t-entv').textContent = (+el.ent.value / 1000).toFixed(3);
      };
      [el.group, el.lr, el.beta, el.ent].forEach(s => s.addEventListener('input', upd)); upd();
      $$('#t-preset button').forEach(b => b.addEventListener('click', () => {
        $$('#t-preset button').forEach(x => x.classList.remove('on')); b.classList.add('on');
        preset = b.dataset.p; $('#t-presethint').textContent = PRESETS[preset].hint;
      }));
    }
    function drawChart() {
      const evMax = Math.ceil(MAX_STEPS / EVAL_EVERY) + 1;
      lineChart(el.chart, 240, [
        { data: H.reward, color: 'rgba(61,220,132,.35)', max: 1.1, width: 1.2, xmax: MAX_STEPS },
        { data: H.ent, color: 'rgba(181,123,255,.55)', max: 2.8, width: 1.2, xmax: MAX_STEPS },
        { data: H.evalAcc, color: '#38e0c8', max: 1, width: 2.6, xmax: evMax }
      ], { chance: chance, accMax: 1, xlabel: 'RL step' });
    }
    let sampRng = null;
    function showSamples() {
      // display VARIED fresh problems at near-greedy temp — representative of
      // what the policy actually does, not one noisy exploration group.
      sampRng = sampRng || G.makeRng(20260728);
      const dcfg = Object.assign({}, cfg, { temp: 0.25 });
      let html = '';
      for (let i = 0; i < 7; i++) {
        const prob = G.makeProblem(sampRng, cfg);
        const s = policy.sample(prob.promptToks, dcfg, sampRng);
        const rw = G.computeReward(s.gen, prob, cfg.reward);
        html += `<div class="row"><span class="prob">${G.decodeProblem(prob)}</span>`
          + `<span class="arrow">→</span><span class="gen">${G.decodeGen(s.gen) || '∅'}</span>`
          + `<span class="rw ${rw.correct ? 'tick' : 'cross'}">${rw.correct ? '✓ +1' : '✗ 0'}</span></div>`;
      }
      el.samples.innerHTML = html;
    }
    function setLed(cls, msg) { el.led.className = 'led ' + cls; el.msg.textContent = msg; }
    function evalNow() {
      const ev = G.evaluate(policy, cfg, EVAL_N);
      el.acc.textContent = (ev.acc * 100).toFixed(0) + '%';
      el.len.textContent = ev.meanLen.toFixed(2);
      return ev;
    }
    function begin() {
      if (running) { runner.stop = true; running = false; el.run.textContent = '▶ Train'; setLed('', 'paused at step ' + step); return; }
      // fresh run
      cfg = readCfg(); cfg._rng = G.makeRng(cfg.seed);
      policy = new G.Policy(cfg); step = 0;
      H.acc.length = H.reward.length = H.ent.length = H.evalAcc.length = 0;
      running = true; el.run.textContent = '⏸ Pause'; runner = new Runner();
      el.reset.disabled = false;
      const doPretrain = el.pre.checked;
      chance = 1 / (cfg.answerMax - cfg.answerMin + 1);

      const startRL = () => {
        ref = policy.clone();
        el.phase.textContent = 'GRPO'; setLed('run', 'training with GRPO…');
        const ev0 = evalNow(); chance = ev0.acc; H.evalAcc.push(ev0.acc);
        runner.loop(() => {
          if (step >= MAX_STEPS) return false;
          const res = G.grpoStep(policy, ref, cfg); step++;
          H.reward.push(res.meanReward); H.ent.push(res.entropy);
          el.reward.textContent = res.meanReward.toFixed(2); el.stepN.textContent = step;
          if (step % 4 === 0) showSamples();
          if (step % EVAL_EVERY === 0) { const ev = evalNow(); H.evalAcc.push(ev.acc); drawChart(); }
          else if (step % 3 === 0) drawChart();
          return true;
        }, () => { running = false; el.run.textContent = '▶ Train'; setLed('done', 'done · ' + el.acc.textContent + ' accuracy at step ' + step); drawChart(); }, 45);
      };

      if (doPretrain) {
        el.phase.textContent = 'pretraining base'; setLed('run', 'pretraining base model (format only)…');
        let ps = 0;
        runner.loop(() => { if (ps >= PRE_STEPS) return false; G.pretrainStep(policy, cfg); ps++;
          if (ps % 30 === 0) { evalNow(); } return true; }, startRL, 45);
      } else {
        cfg.beta = 0; // no base to anchor to
        el.phase.textContent = 'GRPO (from scratch)';
        startRL();
      }
    }
    function reset() {
      if (runner) runner.stop = true; running = false;
      H.acc.length = H.reward.length = H.ent.length = H.evalAcc.length = 0; step = 0;
      el.run.textContent = '▶ Train'; el.stepN.textContent = '0'; el.acc.textContent = el.reward.textContent = el.len.textContent = '—';
      el.phase.textContent = 'base'; setLed('', 'idle');
      el.samples.innerHTML = '<div class="row" style="color:var(--dim)">Press Train to begin sampling…</div>';
      const c = fit(el.chart, 240); c.ctx.clearRect(0, 0, c.w, c.h);
    }
    return { init() { bindSliders(); el.run.onclick = begin; el.reset.onclick = reset; reset(); } };
  })();

  /* ================= MODULE 2: GROUP ADVANTAGE ================= */
  const Adv = (function () {
    let policy, cfg, group = null, ready = false;
    function build() {
      cfg = Object.assign(G.defaultConfig(), PRESETS.easy); cfg._rng = G.makeRng(7);
      policy = new G.Policy(cfg);
      for (let i = 0; i < 150; i++) G.pretrainStep(policy, cfg);
      const ref = policy.clone(); cfg.beta = 0.05;
      for (let i = 0; i < 120; i++) G.grpoStep(policy, ref, cfg); // partially trained → interesting mix
      ready = true;
    }
    function resample() {
      const rng = G.makeRng((Math.floor(performance.now()) % 100000) + 3);
      const prob = G.makeProblem(rng, cfg);
      $('#a-prompt').textContent = G.decodeProblem(prob);
      const comps = [];
      for (let i = 0; i < 8; i++) {
        const s = policy.sample(prob.promptToks, Object.assign({}, cfg, { temp: 1.0 }), rng);
        const rw = G.computeReward(s.gen, prob, { correct: 1, format: 0, lengthBonus: 0 });
        comps.push({ gen: s.gen, reward: rw.correct ? 1 : 0, correct: rw.correct, answer: rw.answer });
      }
      group = { prob, comps };
      render();
    }
    function render() {
      const rs = group.comps.map(c => c.reward);
      const mean = rs.reduce((a, b) => a + b, 0) / rs.length;
      const std = Math.sqrt(rs.reduce((a, b) => a + (b - mean) * (b - mean), 0) / rs.length);
      const useStd = $('#a-std').checked;
      const denom = useStd ? (std + 1e-4) : 1;
      let html = '';
      group.comps.forEach((c, i) => {
        html += `<div class="row"><span class="prob">#${i + 1}</span><span class="arrow">→</span>`
          + `<span class="gen">${G.decodeGen(c.gen) || '∅'}</span>`
          + `<span class="rw ${c.correct ? 'tick' : 'cross'}" style="cursor:pointer" data-i="${i}">r=${c.reward}</span></div>`;
      });
      $('#a-list').innerHTML = html;
      $$('#a-list .rw').forEach(e => e.addEventListener('click', () => {
        const i = +e.dataset.i; group.comps[i].reward = group.comps[i].reward > 0.5 ? 0 : 1;
        group.comps[i].correct = group.comps[i].reward > 0.5; render();
      }));
      const items = group.comps.map((c, i) => ({ v: (c.reward - mean) / denom, label: '#' + (i + 1),
        color: (c.reward - mean) >= 0 ? '#38e0c8' : '#ff6b6b' }));
      barChart($('#a-chart'), 220, items);
      $('#a-stats').textContent = `   // mean=${mean.toFixed(2)}  std=${std.toFixed(2)}  ${useStd ? '' : '(std off)'}`;
    }
    $('#a-resample').addEventListener('click', resample);
    $('#a-std').addEventListener('change', () => group && render());
    return { ensure() { if (!ready) { build(); } resample(); } };
  })();

  /* ================= MODULE 3: BASE vs SCRATCH RACE ================= */
  const Base = (function () {
    let runner = null, running = false;
    const A = { pol: null, ref: null, cfg: null, acc: [], len: [], step: 0 }; // with base
    const B = { pol: null, ref: null, cfg: null, acc: [], len: [], step: 0 }; // scratch
    const MAX = 260, PRE = 130, EVAL_EVERY = 12, EVAL_N = 130;
    function mkcfg() { const c = Object.assign(G.defaultConfig(), PRESETS.easy); c.maxGen = 6; c._rng = G.makeRng(1234); return c; }
    function draw(side, chart) {
      lineChart($(chart), 170, [
        { data: side.acc, color: '#38e0c8', max: 1, width: 2.2 },
        { data: side.len.map(l => l / 6), color: '#ffb454', max: 1, width: 1.6 }
      ], { N: MAX, minX: 60, xlabel: 'RL step' });
    }
    function reset() {
      if (runner) runner.stop = true; running = false;
      [A, B].forEach(s => { s.acc.length = 0; s.len.length = 0; s.step = 0; });
      ['#b-acc1', '#b-len1', '#b-acc2', '#b-len2'].forEach(id => $(id).textContent = '—');
      $('#b-led').className = 'led'; $('#b-msg').textContent = 'idle';
      [['#b-chart1', 170], ['#b-chart2', 170]].forEach(([id, h]) => { const c = fit($(id), h); c.ctx.clearRect(0, 0, c.w, c.h); });
      $('#b-run').textContent = '▶ Race them';
    }
    function begin() {
      if (running) { runner.stop = true; running = false; $('#b-run').textContent = '▶ Race them'; $('#b-msg').textContent = 'paused'; return; }
      reset(); running = true; $('#b-run').textContent = '⏸ Pause'; runner = new Runner();
      A.cfg = mkcfg(); A.pol = new G.Policy(A.cfg);
      B.cfg = mkcfg(); B.cfg.beta = 0; B.pol = new G.Policy(B.cfg);
      $('#b-led').className = 'led run'; $('#b-msg').textContent = 'pretraining base (left only)…';
      let ps = 0;
      runner.loop(() => { if (ps >= PRE) return false; G.pretrainStep(A.pol, A.cfg); ps++; return true; }, () => {
        A.ref = A.pol.clone(); B.ref = B.pol.clone();
        $('#b-msg').textContent = 'racing GRPO…';
        runner.loop(() => {
          if (A.step >= MAX) return false;
          const ra = G.grpoStep(A.pol, A.ref, A.cfg); A.step++;
          const rb = G.grpoStep(B.pol, null, B.cfg); B.step++;
          if (A.step % EVAL_EVERY === 0) {
            const ea = G.evaluate(A.pol, A.cfg, EVAL_N), eb = G.evaluate(B.pol, B.cfg, EVAL_N);
            A.acc.push(ea.acc); A.len.push(ea.meanLen); B.acc.push(eb.acc); B.len.push(eb.meanLen);
            $('#b-acc1').textContent = (ea.acc * 100).toFixed(0) + '%'; $('#b-len1').textContent = ea.meanLen.toFixed(2);
            $('#b-acc2').textContent = (eb.acc * 100).toFixed(0) + '%'; $('#b-len2').textContent = eb.meanLen.toFixed(2);
            $('#b-len2').className = 'v ' + (eb.meanLen > 4 ? 'warn' : ''); draw(A, '#b-chart1'); draw(B, '#b-chart2');
          }
          return true;
        }, () => { running = false; $('#b-run').textContent = '▶ Race them'; $('#b-led').className = 'led done'; $('#b-msg').textContent = 'done'; });
      }, 45);
    }
    $('#b-run').onclick = begin; $('#b-reset').onclick = reset;
    return { reset };
  })();

  /* ================= MODULE 4: REWARD HACKING ================= */
  const Hack = (function () {
    let runner = null, running = false, pol = null, ref = null, cfg = null, step = 0;
    const acc = [], len = []; const MAX = 300, PRE = 130, EVAL_EVERY = 12, EVAL_N = 140;
    function readReward() {
      return { correct: +$('#h-corr').value / 10, format: 0, lengthBonus: +$('#h-len').value / 1000 };
    }
    function updFormula() {
      const c = (+$('#h-corr').value / 10).toFixed(1), l = (+$('#h-len').value / 1000).toFixed(3);
      $('#h-corrv').textContent = c; $('#h-lenv').textContent = l;
      $('#h-formula').innerHTML = `${c}·correct` + (+l > 0 ? ` <span style="color:var(--warn)">+ ${l}·length</span>` : '');
    }
    function draw() {
      lineChart($('#h-chart'), 210, [
        { data: acc, color: '#38e0c8', max: 1, width: 2.2 },
        { data: len.map(l => l / 8), color: '#ffb454', max: 1, width: 2 }
      ], { N: MAX, minX: 60, xlabel: 'RL step' });
    }
    function samples(res) {
      if (!res || !res.samples.length) return;
      const g = res.samples[0]; let html = '';
      g.comps.slice(0, 5).forEach(c => { html += `<div class="row"><span class="prob">${G.decodeProblem(g.prob)}</span>`
        + `<span class="arrow">→</span><span class="gen">${G.decodeGen(c.gen) || '∅'}</span>`
        + `<span class="rw ${c.correct ? 'tick' : 'cross'}">${c.correct ? '✓' : '✗'} r=${c.reward.toFixed(2)}</span></div>`; });
      $('#h-samples').innerHTML = html;
    }
    function reset() {
      if (runner) runner.stop = true; running = false; acc.length = 0; len.length = 0; step = 0;
      $('#h-acc').textContent = $('#h-len2').textContent = '—'; $('#h-gamed').textContent = '—'; $('#h-gamed').className = 'v';
      $('#h-led').className = 'led'; $('#h-msg').textContent = 'idle'; $('#h-run').textContent = '▶ Train with this reward';
      $('#h-samples').innerHTML = ''; const c = fit($('#h-chart'), 210); c.ctx.clearRect(0, 0, c.w, c.h);
    }
    function begin() {
      if (running) { runner.stop = true; running = false; $('#h-run').textContent = '▶ Train with this reward'; return; }
      reset(); running = true; $('#h-run').textContent = '⏸ Pause'; runner = new Runner();
      cfg = Object.assign(G.defaultConfig(), PRESETS.easy); cfg.maxGen = 8; cfg.beta = 0.01; cfg._rng = G.makeRng(1234);
      cfg.reward = readReward();
      pol = new G.Policy(cfg);
      $('#h-led').className = 'led run'; $('#h-msg').textContent = 'pretraining base…';
      let ps = 0;
      runner.loop(() => { if (ps >= PRE) return false; G.pretrainStep(pol, cfg); ps++; return true; }, () => {
        ref = pol.clone(); $('#h-msg').textContent = 'training…';
        runner.loop(() => {
          if (step >= MAX) return false;
          const res = G.grpoStep(pol, ref, cfg); step++;
          if (step % 3 === 0) samples(res);
          if (step % EVAL_EVERY === 0) {
            const ev = G.evaluate(pol, cfg, EVAL_N); acc.push(ev.acc); len.push(ev.meanLen);
            $('#h-acc').textContent = (ev.acc * 100).toFixed(0) + '%'; $('#h-len2').textContent = ev.meanLen.toFixed(2);
            const gamed = ev.meanLen > 4 && ev.acc < 0.5;
            $('#h-gamed').textContent = (+$('#h-len').value / 1000) > 0 ? (gamed ? 'YES' : 'no') : 'n/a';
            $('#h-gamed').className = 'v ' + (gamed ? 'warn' : '');
            $('#h-len2').className = 'v ' + (ev.meanLen > 4 ? 'warn' : ''); draw();
          }
          return true;
        }, () => { running = false; $('#h-run').textContent = '▶ Train with this reward'; $('#h-led').className = 'led done'; $('#h-msg').textContent = 'done'; });
      }, 45);
    }
    ['#h-corr', '#h-len'].forEach(id => $(id).addEventListener('input', updFormula)); updFormula();
    $('#h-run').onclick = begin; $('#h-reset').onclick = reset;
    return {};
  })();

  /* ================= MODULE 5: KL SWEEP ================= */
  const Kl = (function () {
    let runner = null, running = false, pol, ref, cfg, step = 0;
    const acc = [], kl = []; const MAX = 280, PRE = 130, EVAL_EVERY = 12, EVAL_N = 140;
    function beta() { return +$('#k-beta').value / 100; }
    function draw() {
      lineChart($('#k-chart'), 220, [
        { data: acc, color: '#38e0c8', max: 1, width: 2.2 },
        { data: kl.map(v => Math.min(1, v / 2)), color: '#ff79c6', max: 1, width: 1.8 }
      ], { N: MAX, minX: 60, xlabel: 'RL step' });
    }
    function estKL() { // measure mean KL(policy||ref) over sampled rollouts
      const rng = G.makeRng(55); let s = 0, n = 0;
      for (let i = 0; i < 24; i++) {
        const p = G.makeProblem(rng, cfg); const smp = pol.sample(p.promptToks, Object.assign({}, cfg, { temp: 1 }), rng);
        if (!smp.gen.length) continue;
        const lp = pol.scoreFast(p.promptToks, smp.gen), lr = ref.scoreFast(p.promptToks, smp.gen);
        for (let t = 0; t < smp.gen.length; t++) { const r = Math.exp(lr[t] - lp[t]); s += (r - (lr[t] - lp[t]) - 1); n++; }
      }
      return n ? Math.max(0, s / n) : 0;
    }
    function verdict(ev, klv) {
      const b = beta(); let cls = 'explain', msg;
      if (b < 0.02) { cls = 'explain warnbox'; msg = `<b>β=${b.toFixed(2)} — loose anchor.</b> The policy drifts freely (KL≈${klv.toFixed(2)}). Fine here, but with a hackable reward this is where structure erodes.`; }
      else if (b > 0.18) { cls = 'explain warnbox'; msg = `<b>β=${b.toFixed(2)} — over-anchored.</b> The policy is glued to the base; accuracy (${(ev.acc*100).toFixed(0)}%) can't climb much because KL (${klv.toFixed(2)}) is forced near zero.`; }
      else { cls = 'explain goodbox'; msg = `<b>β=${b.toFixed(2)} — healthy.</b> Accuracy climbs (${(ev.acc*100).toFixed(0)}%) while the policy stays close to a competent base (KL≈${klv.toFixed(2)}).`; }
      const v = $('#k-verdict'); v.className = cls; v.innerHTML = msg;
    }
    function reset() {
      if (runner) runner.stop = true; running = false; acc.length = 0; kl.length = 0; step = 0;
      $('#k-acc').textContent = $('#k-kl').textContent = $('#k-len').textContent = '—';
      $('#k-led').className = 'led'; $('#k-msg').textContent = 'idle'; $('#k-run').textContent = '▶ Train at this β';
      $('#k-verdict').className = 'explain'; $('#k-verdict').textContent = 'Pick a β and train to see the regime.';
      const c = fit($('#k-chart'), 220); c.ctx.clearRect(0, 0, c.w, c.h);
    }
    function begin() {
      if (running) { runner.stop = true; running = false; $('#k-run').textContent = '▶ Train at this β'; return; }
      reset(); running = true; $('#k-run').textContent = '⏸ Pause'; runner = new Runner();
      cfg = Object.assign(G.defaultConfig(), PRESETS.easy); cfg.maxGen = 6; cfg._rng = G.makeRng(1234); cfg.beta = beta();
      pol = new G.Policy(cfg);
      $('#k-led').className = 'led run'; $('#k-msg').textContent = 'pretraining base…';
      let ps = 0;
      runner.loop(() => { if (ps >= PRE) return false; G.pretrainStep(pol, cfg); ps++; return true; }, () => {
        ref = pol.clone(); $('#k-msg').textContent = 'training…';
        runner.loop(() => {
          if (step >= MAX) return false;
          G.grpoStep(pol, ref, cfg); step++;
          if (step % EVAL_EVERY === 0) {
            const ev = G.evaluate(pol, cfg, EVAL_N), klv = estKL();
            acc.push(ev.acc); kl.push(klv);
            $('#k-acc').textContent = (ev.acc * 100).toFixed(0) + '%'; $('#k-kl').textContent = klv.toFixed(2);
            $('#k-len').textContent = ev.meanLen.toFixed(2); draw(); verdict(ev, klv);
          }
          return true;
        }, () => { running = false; $('#k-run').textContent = '▶ Train at this β'; $('#k-led').className = 'led done'; $('#k-msg').textContent = 'done'; });
      }, 45);
    }
    $('#k-beta').addEventListener('input', () => $('#k-betav').textContent = beta().toFixed(2));
    $('#k-run').onclick = begin; $('#k-reset').onclick = reset;
    return {};
  })();

  /* ================= MODULE 6: PPO vs GRPO (static viz) ================= */
  const Ppo = (function () {
    function draw() {
      const rng = G.makeRng(9);
      const rewards = [0, 1, 0, 0, 1, 0, 1, 0].map((v, i) => v + (rng() - 0.5) * 0.15);
      const mean = rewards.reduce((a, b) => a + b, 0) / rewards.length;
      const cv = $('#p-chart'); const { ctx, w, h } = fit(cv, 200);
      ctx.clearRect(0, 0, w, h);
      const padL = 30, padR = 12, padT = 12, padB = 24, iw = w - padL - padR, ih = h - padT - padB;
      const n = rewards.length, gap = 8, bw = iw / n - gap, mx = 1.2;
      ctx.font = '10px ui-monospace,monospace'; ctx.textAlign = 'center';
      rewards.forEach((r, i) => {
        const x = padL + i * (bw + gap) + gap / 2;
        const bh = ih * Math.max(0, r) / mx;
        ctx.fillStyle = r >= mean ? '#38e0c8' : '#5e8bff';
        ctx.fillRect(x, padT + ih - bh, bw, bh);
        ctx.fillStyle = '#5b6d88'; ctx.textBaseline = 'top'; ctx.fillText('o' + (i + 1), x + bw / 2, h - 14);
      });
      // group-mean baseline (solid) vs a wobbly "learned value" (dashed)
      const ym = padT + ih * (1 - mean / mx);
      ctx.strokeStyle = '#3ddc84'; ctx.lineWidth = 2; ctx.beginPath(); ctx.moveTo(padL, ym); ctx.lineTo(w - padR, ym); ctx.stroke();
      ctx.fillStyle = '#3ddc84'; ctx.textAlign = 'left'; ctx.textBaseline = 'bottom'; ctx.fillText('GRPO baseline = group mean', padL + 2, ym - 3);
      ctx.strokeStyle = '#ff6b6b'; ctx.setLineDash([5, 4]); ctx.lineWidth = 1.6; ctx.beginPath();
      for (let i = 0; i <= n; i++) { const x = padL + iw * i / n; const y = ym + Math.sin(i * 1.3) * 14 + 6; i ? ctx.lineTo(x, y) : ctx.moveTo(x, y); }
      ctx.stroke(); ctx.setLineDash([]);
      ctx.fillStyle = '#ff6b6b'; ctx.textBaseline = 'top'; ctx.fillText('PPO baseline = learned V(s) (noisy, costs a 2nd network)', padL + 2, ym + 5);
    }
    return { draw };
  })();

  /* ---------- boot ---------- */
  Train.init();
  window.addEventListener('resize', () => { /* charts redraw on next update; PPO redraw */ if ($('#m-ppo').classList.contains('active')) Ppo.draw(); });
})();
