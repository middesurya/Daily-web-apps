/* Shared grammar with REAL cross-position dependencies so that coordination
   (and therefore multi-step / bidirectional decoding) actually matters.
   Works in Node (require) and browser (window.DLL_GRAMMAR). */
(function (root) {
  const DET = ['the', 'a'];
  const ADJ = ['red', 'blue', 'tiny', 'giant', 'clever', 'sleepy'];
  const NOUN = ['cat', 'dog', 'robot', 'wizard', 'comet', 'garden'];
  const VERB = ['sees', 'chases', 'builds', 'dreams', 'paints', 'guards'];
  const PERIOD = ['.'];
  const WORDS = [].concat(DET, ADJ, NOUN, VERB, PERIOD);
  const MASK = WORDS.length, V = WORDS.length + 1;
  const VOCAB = WORDS.concat(['[M]']);
  const IDX = {}; WORDS.forEach((w, i) => IDX[w] = i);
  // structure: [det adj noun verb det adj noun .]
  const SLOTS = [DET, ADJ, NOUN, VERB, DET, ADJ, NOUN, PERIOD];
  const SLOTNAME = ['det', 'adj', 'noun', 'verb', 'det', 'adj', 'noun', '.'];
  const L = 8;
  // dependency maps (bijections)
  const VERB_OF = { cat: 'chases', dog: 'guards', robot: 'builds', wizard: 'dreams', comet: 'sees', garden: 'paints' };
  const OBJ_OF = { cat: 'comet', dog: 'garden', robot: 'wizard', wizard: 'dog', comet: 'robot', garden: 'cat' };

  function build(rng) {
    const det1 = DET[(rng() * 2) | 0], adj = ADJ[(rng() * 6) | 0], subj = NOUN[(rng() * 6) | 0];
    const det2 = DET[(rng() * 2) | 0];
    const words = [det1, adj, subj, VERB_OF[subj], det2, adj, OBJ_OF[subj], '.'];
    return words.map(w => IDX[w]);
  }
  // per-position category ok + cross constraints satisfied
  function isGram(ids) {
    for (let i = 0; i < L; i++) if (SLOTS[i].indexOf(VOCAB[ids[i]]) < 0) return false;
    const subj = VOCAB[ids[2]];
    if (VOCAB[ids[3]] !== VERB_OF[subj]) return false;   // verb agrees with subject
    if (ids[5] !== ids[1]) return false;                 // adjective agreement
    if (VOCAB[ids[6]] !== OBJ_OF[subj]) return false;    // object determined by subject
    return true;
  }
  function catOk(pos, id) { return SLOTS[pos].indexOf(VOCAB[id]) >= 0; }
  function txt(ids) { return ids.map(id => VOCAB[id]).join(' '); }
  // entropy floor: only det1,adj,subj,det2 are free
  const FLOOR = (Math.log(2) + Math.log(6) + Math.log(6) + Math.log(2)) / L;

  const G = { DET, ADJ, NOUN, VERB, PERIOD, WORDS, MASK, V, VOCAB, IDX, SLOTS, SLOTNAME, L, VERB_OF, OBJ_OF, build, isGram, catOk, txt, FLOOR };
  if (typeof module !== 'undefined' && module.exports) module.exports = G;
  root.DLL_GRAMMAR = G;
})(typeof window !== 'undefined' ? window : globalThis);
