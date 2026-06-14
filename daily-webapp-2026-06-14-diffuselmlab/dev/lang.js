/* The toy language for DiffuseLM Lab.
   Template (7 tokens):  the ADJ NOUN VERB the ADJ NOUN
   Correlation rule the model must discover:
     - if the SUBJECT noun (pos2) is an animal {cat,dog} -> VERB in {chases,eats}
     - if the SUBJECT noun is mechanical/cosmic {robot,star} -> VERB in {sees,holds}
   All training sentences obey this; validity = template classes + this rule. */
(function (root) {
  'use strict';
  const WORDS = ['the', 'red', 'blue', 'tiny', 'giant', 'cat', 'dog', 'robot', 'star', 'sees', 'chases', 'eats', 'holds', '[MASK]'];
  const ID = {}; WORDS.forEach((w, i) => ID[w] = i);
  const MASK = ID['[MASK]'];
  const ADJ = [1, 2, 3, 4], NOUN = [5, 6, 7, 8], VERB = [9, 10, 11, 12];
  const ANIMAL = new Set([5, 6]);              // cat, dog
  const ANIMAL_VERB = [10, 11];                // chases, eats
  const MECH_VERB = [9, 12];                   // sees, holds
  const SEQ = 7, V = WORDS.length;
  const CLASS = ['the', 'ADJ', 'NOUN', 'VERB', 'the', 'ADJ', 'NOUN'];

  function sample(rng) {
    const subj = rng.pick(NOUN);
    const verb = ANIMAL.has(subj) ? rng.pick(ANIMAL_VERB) : rng.pick(MECH_VERB);
    return [0, rng.pick(ADJ), subj, verb, 0, rng.pick(ADJ), rng.pick(NOUN)];
  }

  function valid(s) {
    if (s.length !== SEQ) return false;
    if (s[0] !== 0 || s[4] !== 0) return false;
    if (!ADJ.includes(s[1]) || !ADJ.includes(s[5])) return false;
    if (!NOUN.includes(s[2]) || !NOUN.includes(s[6])) return false;
    if (!VERB.includes(s[3])) return false;
    const ok = ANIMAL.has(s[2]) ? ANIMAL_VERB.includes(s[3]) : MECH_VERB.includes(s[3]);
    return ok;
  }

  function text(s) { return s.map(t => WORDS[t]).join(' '); }

  const api = { WORDS, ID, MASK, ADJ, NOUN, VERB, SEQ, V, CLASS, sample, valid, text };
  if (typeof module !== 'undefined' && module.exports) module.exports = api;
  root.LANG = api;
})(typeof window !== 'undefined' ? window : globalThis);
