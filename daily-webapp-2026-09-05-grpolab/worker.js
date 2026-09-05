/* worker.js — runs the GRPO training loop off the UI thread.
 * Loads engine.js, owns the model/optimizer/environment, and streams metrics,
 * rollout samples, and evaluations back to the page. */
importScripts('engine.js');
const G = self.GRPO_ENGINE;

let model = null, refModel = null, opt = null, sftOpt = null, env = null;
let rng = null, running = false, phase = 'idle', step = 0, sftDone = 0;
let cfg = null, arch = null, seed = 1;

function buildEnv(name, opts) {
  return name === 'countdown' ? G.CountdownEnv(opts || {}) : G.ArithmeticEnv(opts || {});
}

function init(msg) {
  arch = msg.arch; cfg = msg.cfg; seed = msg.seed || 1;
  env = buildEnv(msg.envName, msg.envOpts);
  rng = G.makeRNG(seed);
  model = new G.GPT({ vocab: env.tk.size, dModel: arch.dModel, nLayer: arch.nLayer, nHead: arch.nHead, maxLen: arch.maxLen }, G.makeRNG(seed + 7));
  opt = new G.Adam(model.params(), cfg.lrRL);
  sftOpt = new G.Adam(model.params(), cfg.lrSFT);
  refModel = null; step = 0; sftDone = 0; phase = 'idle';
  postMessage({ type: 'ready', params: model.paramCount(), vocab: env.tk.size, envName: env.name });
  doEval();
}

function trainCfg() {
  return {
    nPrompts: cfg.nPrompts, groupSize: cfg.groupSize, temp: cfg.temp,
    klCoef: cfg.klCoef, clipEps: cfg.clipEps, entCoef: cfg.entCoef,
    innerEpochs: cfg.innerEpochs, gradClip: cfg.gradClip, lengthNorm: cfg.lengthNorm,
    klMode: cfg.klCoef > 0 ? 'k3' : 'none', rw: { f: cfg.wFormat, c: cfg.wCorrect },
  };
}

function doEval() {
  const ev = G.evaluate(model, env, 200, 0.4, 4242);
  postMessage({ type: 'eval', step, phase, accuracy: ev.accuracy, formatRate: ev.formatRate, samples: ev.samples });
}

function collectInspector(d) {
  // pull a couple of groups for the rollout inspector
  const out = [];
  const groups = d.groups.slice(0, 2);
  for (const grp of groups) {
    const items = grp.comps.map(c => ({
      text: env.renderCompletion(c.roll.tokens),
      reward: c.rw.reward, correct: c.rw.correct, adv: c.adv, len: c.roll.tokens.length,
    })).sort((a, b) => b.reward - a.reward);
    out.push({ prompt: env.describe(grp.meta), items });
  }
  return out;
}

function loop() {
  if (!running) return;
  const tCfg = trainCfg();
  if (phase === 'sft') {
    const r = G.sftStep(model, sftOpt, env, tCfg, rng);
    sftDone++;
    postMessage({ type: 'metric', phase: 'sft', step: sftDone, data: { loss: r.loss } });
    if (sftDone % 20 === 0) doEval();
    if (sftDone >= cfg.sftSteps) { refModel = model.snapshot(); phase = 'grpo'; postMessage({ type: 'phase', phase: 'grpo' }); doEval(); }
  } else if (phase === 'grpo') {
    if (!refModel) refModel = model.snapshot();
    const d = G.grpoStep(model, refModel, opt, env, tCfg, rng);
    step++;
    postMessage({
      type: 'metric', phase: 'grpo', step, data: {
        reward: d.meanReward, accuracy: d.accuracy, format: d.meanFormat, correctness: d.meanCorrectness,
        len: d.meanLen, kl: d.kl, entropy: d.entropy, clipFrac: d.clipFrac, rewardStd: d.rewardStd,
      }
    });
    if (step % 4 === 0) postMessage({ type: 'inspector', step, groups: collectInspector(d) });
    if (step % 15 === 0) doEval();
  }
  // yield so we can receive pause/config messages
  setTimeout(loop, 0);
}

self.onmessage = function (e) {
  const m = e.data;
  switch (m.type) {
    case 'init': running = false; init(m); break;
    case 'start':
      if (running) break;
      if (phase === 'idle') { phase = cfg.useSFT && cfg.sftSteps > 0 ? 'sft' : 'grpo'; postMessage({ type: 'phase', phase }); }
      running = true; loop(); break;
    case 'pause': running = false; break;
    case 'setCfg': Object.assign(cfg, m.cfg); if (opt) opt.lr = cfg.lrRL; if (sftOpt) sftOpt.lr = cfg.lrSFT; break;
    case 'reset': running = false; init({ arch, cfg, envName: m.envName || env.name, envOpts: m.envOpts, seed: m.seed || seed }); break;
    case 'eval': doEval(); break;
    case 'snapshotRef': if (model) { refModel = model.snapshot(); postMessage({ type: 'note', text: 'reference policy reset to current' }); } break;
  }
};
