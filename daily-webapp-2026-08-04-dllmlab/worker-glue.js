/* ==== Worker glue: drives the Trainer and serves sampler requests ========= */
/* Appended after engine.js + app-core.js inside the inline Worker blob.      */
(function () {
  'use strict';
  const AC = self.APPCORE;
  let trainer = null;
  let training = false;
  let targetSteps = 0;
  const CHUNK = 15;                 // steps per scheduling slice (keeps worker responsive)

  function newTrainer(cfg) {
    trainer = new AC.Trainer(cfg);
    postMessage({ type: 'init', nParams: trainer.model.nParams, vocab: AC.VOCAB, words: AC.WORDS, seqLen: AC.SEQ_LEN, cfg: trainer.cfg });
  }

  function sampleLine() {
    // a quick greedy-ish sample to show current quality during training
    const g = AC.generate(trainer, { steps: 8, strategy: 'lowconf', temp: 0.8, greedy: false, seed: 1000 + trainer.step });
    return { seq: g.seq, valid: g.valid };
  }

  function trainLoop() {
    if (!training) return;
    let loss = 0;
    const n = Math.min(CHUNK, targetSteps - trainer.step);
    for (let i = 0; i < n; i++) loss = trainer.trainStep();
    postMessage({ type: 'progress', step: trainer.step, total: targetSteps, loss, lr: trainer.opt.lr, sample: sampleLine() });
    if (trainer.step >= targetSteps) { training = false; postMessage({ type: 'done', step: trainer.step }); return; }
    setTimeout(trainLoop, 0);       // yield so queued messages (e.g. gen) run between chunks
  }

  self.onmessage = function (e) {
    const m = e.data;
    switch (m.cmd) {
      case 'init':
        newTrainer(Object.assign({ totalSteps: m.totalSteps || 3000 }, m.cfg));
        break;
      case 'train':
        if (!trainer) newTrainer(Object.assign({ totalSteps: m.totalSteps || 3000 }, m.cfg || {}));
        targetSteps = m.totalSteps || trainer.totalSteps;
        trainer.totalSteps = targetSteps;      // keep LR schedule aligned to the goal
        training = true; trainLoop();
        break;
      case 'pause': training = false; break;
      case 'gen': {
        const g = AC.generate(trainer, m.opts);
        postMessage({ type: 'gen', reqId: m.reqId, result: g, opts: m.opts });
        break;
      }
      case 'sweep': {
        const data = AC.sweepSteps(trainer, m.stepList, m.strategies, m.nSamples);
        postMessage({ type: 'sweep', data, stepList: m.stepList });
        break;
      }
      case 'arena': {
        const data = AC.arena(trainer, m.parallelSteps, m.nSamples);
        postMessage({ type: 'arena', data, parallelSteps: m.parallelSteps });
        break;
      }
      case 'corrupt': {
        const c = AC.corrupt(m.seq, m.t, m.seed);
        postMessage({ type: 'corrupt', reqId: m.reqId, result: c });
        break;
      }
      case 'sentence': {
        postMessage({ type: 'sentence', reqId: m.reqId, seq: AC.genSentence(AC.makeRNG(m.seed)) });
        break;
      }
    }
  };
  postMessage({ type: 'boot' });
})();
