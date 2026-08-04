/* ============================================================================
 * dLLMLab application core — grammar/data, batched trainer, and the LLaDA-style
 * diffusion samplers (parallel denoising, block/semi-AR, sequential baseline).
 * Runs in a Web Worker in the browser; require()-able in Node for testing.
 * ==========================================================================*/
'use strict';
const ENG = (typeof require !== 'undefined') ? require('./engine.js') : self.ENG;
const { Model, maskedCE, backward, Adam, makeRNG } = ENG;

// ---- toy but STRUCTURED language (word-level, absorbing token id 0 = [MASK])
// slots: [DET ADJ NOUN VERB DET ADJ NOUN .]   (fixed length 8)
// Two JOINT constraints make single-shot (independent) decoding fail:
//   (1) ADJECTIVE CONCORD  — the two adjectives must be EQUAL  (equality)
//   (2) DISTINCT NOUNS     — subject and object noun must DIFFER (inequality)
// Each token is marginally near-uniform, so the constraints can only be
// satisfied by conditioning positions on one another — exactly what extra
// denoising steps buy you.
const MASK = 0;
const WORDS = ['[MASK]',                // 0
  'the', 'a',                            // 1,2   DET
  'big', 'small', 'red', 'blue',         // 3-6   ADJ
  'cat', 'dog', 'fox', 'owl',            // 7-10  NOUN
  'chases', 'sees', 'meets', 'likes',    // 11-14 VERB
  '.'];                                  // 15
const VOCAB = WORDS.length;             // 16
const SEQ_LEN = 8;
const DET = [1, 2], ADJ = [3, 4, 5, 6], NOUNS = [7, 8, 9, 10], VERBS = [11, 12, 13, 14], PERIOD = 15;

function pick(arr, rng) { return arr[Math.floor(rng() * arr.length)]; }
function genSentence(rng) {
  const adj = pick(ADJ, rng);                 // concord: same adjective both times
  const n1 = pick(NOUNS, rng);
  let n2 = pick(NOUNS, rng); while (n2 === n1) n2 = pick(NOUNS, rng);   // distinct nouns
  return [pick(DET, rng), adj, n1, pick(VERBS, rng), pick(DET, rng), adj, n2, PERIOD];
}
// grammaticality check used to score samples objectively
function isValid(seq) {
  if (seq.length !== 8) return false;
  const [d0, a1, n2, v3, d4, a5, n6, p7] = seq;
  const inn = (x, s) => s.includes(x);
  return inn(d0, DET) && inn(a1, ADJ) && inn(n2, NOUNS) && inn(v3, VERBS) &&
    inn(d4, DET) && inn(a5, ADJ) && inn(n6, NOUNS) && p7 === PERIOD &&
    a1 === a5 &&        // adjective concord
    n2 !== n6;          // distinct nouns
}

// ============================================================================
// Trainer: absorbing-state masked-diffusion objective with 1/t loss weighting.
// ============================================================================
class Trainer {
  constructor(cfg) {
    this.cfg = Object.assign({ dModel: 40, nHeads: 4, nLayers: 2, dFF: 80, lr: 2.5e-3, batch: 8, seed: 1234 }, cfg);
    this.rng = makeRNG(this.cfg.seed);
    this.model = new Model({ vocab: VOCAB, maxLen: SEQ_LEN, dModel: this.cfg.dModel, nHeads: this.cfg.nHeads, nLayers: this.cfg.nLayers, dFF: this.cfg.dFF }, this.rng);
    this.opt = new Adam(this.model.params, this.cfg.lr, 0.9, 0.999, 1e-4);
    this.step = 0;
    this.totalSteps = this.cfg.totalSteps || 2000;   // for the LR schedule
    this.warmup = 80;
  }
  // cosine-decayed LR with linear warmup — key to stable convergence
  lrAt(s) {
    const base = this.cfg.lr;
    if (s < this.warmup) return base * (s + 1) / this.warmup;
    const p = Math.min(1, (s - this.warmup) / Math.max(1, this.totalSteps - this.warmup));
    return base * (0.1 + 0.9 * 0.5 * (1 + Math.cos(Math.PI * p)));
  }
  // one optimizer step over a mini-batch; returns mean loss
  trainStep() {
    const B = this.cfg.batch;
    for (const p of this.model.params) p.grad.fill(0);
    let total = 0;
    for (let b = 0; b < B; b++) {
      const x0 = genSentence(this.rng);
      // mask rate t ~ U(0.1, 0.9); uniform-weighted masked CE (stable MDLM surrogate).
      const t = 0.1 + 0.8 * this.rng();
      const xin = x0.slice(); const mask = new Array(SEQ_LEN).fill(false);
      for (let i = 0; i < SEQ_LEN; i++) if (this.rng() < t) { xin[i] = MASK; mask[i] = true; }
      if (!mask.some(Boolean)) { const i = Math.floor(this.rng() * SEQ_LEN); xin[i] = MASK; mask[i] = true; }
      const logits = this.model.forward(xin);
      const { loss } = maskedCE(logits, x0, mask, 1 / B);         // averaged over batch
      backward(loss);
      total += loss.data[0] * B;                                  // undo /B for reporting
    }
    // clip global grad norm for stability
    let nrm = 0; for (const p of this.model.params) for (let i = 0; i < p.grad.length; i++) nrm += p.grad[i] * p.grad[i];
    nrm = Math.sqrt(nrm); const clip = 1.0;
    if (nrm > clip) { const s = clip / nrm; for (const p of this.model.params) for (let i = 0; i < p.grad.length; i++) p.grad[i] *= s; }
    this.opt.lr = this.lrAt(this.step);
    this.opt.step(); this.step++;
    return total / B;
  }

  // logits helper (returns Float64Array [L,VOCAB]) — no graph retained afterwards
  logitsFor(seq) { return this.model.forward(seq).data; }
}

// ---- softmax of one logits row with temperature; returns {probs, argmax, conf}
function rowStats(logits, i, temp) {
  const off = i * VOCAB; let mx = -Infinity, am = 0;
  for (let j = 0; j < VOCAB; j++) { const v = logits[off + j]; if (v > mx) { mx = v; am = j; } }
  const probs = new Float64Array(VOCAB); let s = 0;
  const T = Math.max(temp, 1e-3);
  for (let j = 0; j < VOCAB; j++) { const e = Math.exp((logits[off + j] - mx) / T); probs[j] = e; s += e; }
  for (let j = 0; j < VOCAB; j++) probs[j] /= s;
  return { probs, argmax: am, conf: probs[am] };
}
function sampleFrom(probs, rng) {
  let r = rng(), c = 0; for (let j = 0; j < VOCAB; j++) { c += probs[j]; if (r <= c) return j; } return VOCAB - 1;
}

// ============================================================================
// Diffusion sampler. Returns the full per-step trajectory for visualization.
//   strategy: 'lowconf' (reveal most-confident first, LLaDA) | 'random' | 'left'
//   mode:     'parallel' | 'block' (semi-AR) | 'sequential' (1 token/step)
// ============================================================================
function generate(trainer, opts) {
  const o = Object.assign({ steps: 4, strategy: 'lowconf', temp: 0.0, seed: 7, mode: 'parallel', blockSize: 4, greedy: true }, opts);
  const rng = makeRNG(o.seed);
  const L = SEQ_LEN;
  let seq = new Array(L).fill(MASK);
  const traj = [];
  let nfe = 0;

  // determine block ranges
  const blocks = [];
  if (o.mode === 'block') { for (let b = 0; b < L; b += o.blockSize) blocks.push([b, Math.min(L, b + o.blockSize)]); }
  else blocks.push([0, L]);

  const totalSteps = (o.mode === 'sequential') ? L : o.steps;

  for (const [b0, b1] of blocks) {
    const blkPos = []; for (let i = b0; i < b1; i++) blkPos.push(i);
    const stepsHere = (o.mode === 'sequential') ? (b1 - b0) : Math.max(1, Math.round(o.steps * (b1 - b0) / L));
    for (let s = 0; s < stepsHere; s++) {
      const remaining = blkPos.filter(i => seq[i] === MASK);
      if (remaining.length === 0) break;
      const logits = trainer.logitsFor(seq); nfe++;
      // candidate id + confidence for every still-masked position in this block
      const cand = {};
      for (const i of remaining) {
        const st = rowStats(logits, i, o.temp <= 0 ? 1.0 : o.temp);
        const id = (o.temp > 0 && !o.greedy) ? sampleFrom(st.probs, rng) : st.argmax;
        cand[i] = { id, conf: st.probs[id], argmaxConf: st.conf };
      }
      // how many to reveal this step
      let reveal;
      if (o.mode === 'sequential') reveal = 1;
      else reveal = Math.max(1, Math.round(remaining.length / (stepsHere - s)));
      // choose order
      let order = remaining.slice();
      if (o.strategy === 'lowconf') order.sort((a, c) => cand[c].conf - cand[a].conf);       // highest conf first
      else if (o.strategy === 'left') order.sort((a, c) => a - c);
      else { for (let k = order.length - 1; k > 0; k--) { const j = Math.floor(rng() * (k + 1)); [order[k], order[j]] = [order[j], order[k]]; } }
      const revealed = order.slice(0, reveal);
      for (const i of revealed) seq[i] = cand[i].id;
      // snapshot: full seq, which are masked, per-pos confidence (for masked), revealed this step
      const conf = new Array(L).fill(null);
      for (const i of remaining) conf[i] = cand[i].argmaxConf;
      traj.push({ seq: seq.slice(), masked: seq.map(x => x === MASK), revealed: revealed.slice(), conf, block: [b0, b1], t: 1 - (traj.length + 1) / totalSteps });
    }
  }
  return { seq, traj, nfe, valid: isValid(seq) };
}

// forward corruption preview: progressively mask a clean sentence at rate t
function corrupt(seq, t, seed) {
  const rng = makeRNG(seed); const out = seq.slice(); const masked = new Array(seq.length).fill(false);
  for (let i = 0; i < seq.length; i++) if (rng() < t) { out[i] = MASK; masked[i] = true; }
  return { seq: out, masked };
}

// ============================================================================
// Experiments used by the Sampling Lab: validity vs #steps, per strategy.
// ============================================================================
function sweepSteps(trainer, stepList, strategies, nSamples) {
  const res = {};
  for (const strat of strategies) {
    res[strat] = stepList.map(T => {
      let ok = 0, nfeSum = 0;
      for (let k = 0; k < nSamples; k++) {
        const g = generate(trainer, { steps: T, strategy: strat, temp: 0.9, greedy: false, seed: 1000 + k * 13 + T });
        if (g.valid) ok++; nfeSum += g.nfe;
      }
      return { steps: T, valid: ok / nSamples, nfe: nfeSum / nSamples };
    });
  }
  return res;
}

// arena: sequential (1 tok/step) vs parallel diffusion — same trained model
function arena(trainer, parallelSteps, nSamples) {
  function run(mode, steps) {
    let ok = 0, nfe = 0;
    for (let k = 0; k < nSamples; k++) {
      const g = generate(trainer, { mode, steps, strategy: 'lowconf', temp: 0.9, greedy: false, seed: 500 + k * 7 });
      if (g.valid) ok++; nfe += g.nfe;
    }
    return { valid: ok / nSamples, nfe: nfe / nSamples };
  }
  return { sequential: run('sequential', SEQ_LEN), parallel: run('parallel', parallelSteps) };
}

const API = { WORDS, VOCAB, SEQ_LEN, MASK, Trainer, generate, corrupt, sweepSteps, arena, isValid, genSentence, makeRNG };
if (typeof module !== 'undefined') module.exports = API;
if (typeof self !== 'undefined') self.APPCORE = API;
