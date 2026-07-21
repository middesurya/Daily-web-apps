// A small structured-English grammar. Fixed-length 6-token sentences:
//   [ART] [ADJ] [SUBJ] [VERB] [ART2] [OBJ]
// e.g. "the happy cat chased a tiny mouse" -> but we keep 6 slots:
//   the/a  ADJ  NOUN  VERB  the/a  NOUN
// Verbs constrain plausible objects loosely; we keep it grammatical, not semantic.
const WORDS = {
  ART:  ['the', 'a', 'one', 'my'],
  ADJ:  ['happy', 'tiny', 'clever', 'sleepy', 'brave', 'quiet', 'hungry', 'golden'],
  NOUN: ['cat', 'dog', 'fox', 'owl', 'robot', 'child', 'wizard', 'dragon', 'mouse', 'raven'],
  VERB: ['chased', 'watched', 'found', 'feared', 'painted', 'carried', 'summoned', 'freed'],
};
const SLOTS = ['ART', 'ADJ', 'NOUN', 'VERB', 'ART', 'NOUN'];

// --- Cross-token dependency: the VERB governs which OBJECT class is allowed. ---
// This is a single-token (verb -> object-class) constraint, so a masked LM can
// learn it by attending from the object slot back to the verb slot. It makes the
// last slot genuinely context-dependent (great for the infill / context demos).
const ANIMALS = ['cat', 'dog', 'fox', 'owl', 'mouse', 'raven'];
const MYTH = ['robot', 'wizard', 'dragon', 'child'];
const VERB_CLASS = {
  chased: 'ANIMAL', watched: 'ANIMAL', feared: 'ANIMAL', carried: 'ANIMAL',
  summoned: 'MYTH', freed: 'MYTH', found: 'MYTH', painted: 'MYTH',
};
function objectsFor(verb) { return VERB_CLASS[verb] === 'ANIMAL' ? ANIMALS : MYTH; }

function buildLang() {
  // vocab: all unique words + specials
  const vocabList = [];
  const seen = new Set();
  for (const k of ['ART', 'ADJ', 'NOUN', 'VERB']) for (const w of WORDS[k]) if (!seen.has(w)) { seen.add(w); vocabList.push(w); }
  const MASK = vocabList.length; // id for mask
  vocabList.push('▒');           // mask glyph
  const id = {}; vocabList.forEach((w, i) => id[w] = i);
  const slotIds = SLOTS.map(s => WORDS[s].map(w => id[w]));
  const seqLen = SLOTS.length;
  const vocab = { size: vocabList.length, MASK, seqLen, words: vocabList, slots: SLOTS, slotIds };
  return vocab;
}

function sampleSentence(vocab, rand) {
  const seq = [];
  for (let i = 0; i < vocab.seqLen; i++) {
    const opts = vocab.slotIds[i];
    seq.push(opts[Math.floor(rand() * opts.length)]);
  }
  return seq;
}

// Is a token valid for slot i (ignoring the cross-token constraint)?
function validAt(vocab, i, tok) { return vocab.slotIds[i].indexOf(tok) >= 0; }
// Is the whole sentence grammatical (each token from the correct slot set)?
function isGrammatical(vocab, seq) {
  for (let i = 0; i < seq.length; i++) if (!validAt(vocab, i, seq[i])) return false;
  return true;
}
// Does the object obey the verb's object-class constraint?
function isConsistent(vocab, seq) {
  const verb = vocab.words[seq[3]], obj = vocab.words[seq[5]];
  return objectsFor(verb).indexOf(obj) >= 0;
}
function decode(vocab, seq) { return seq.map(t => vocab.words[t]).join(' '); }

const LANG_API = { WORDS, SLOTS, ANIMALS, MYTH, VERB_CLASS, objectsFor, buildLang, sampleSentence, validAt, isGrammatical, isConsistent, decode };
if (typeof module !== 'undefined' && module.exports) module.exports = LANG_API;
if (typeof window !== 'undefined') window.LANG = LANG_API;
