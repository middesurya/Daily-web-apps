/* corpus.js — embedded training / demo text (NO fetch; inline data only).
   Kept small (a few KB each) so real in-browser training stays instant.
   These are original / public-domain-style snippets written for this lab. */
(function (global) {
  "use strict";

  // English prose — high redundancy, learnable byte statistics.
  const ENGLISH = `the tokenizer is a fixed dictionary that sits before the model and quietly decides what the model can even see. it was chosen once, frozen, and never questioned again. every rare word, every typo, every emoji, every language it never met at training time is shattered into a spray of bytes. the promise of a tokenizer free model is simple: let the network read raw bytes and learn, for itself, where the boundaries of meaning fall. where information is predictable the model may stride across many bytes at once. where information is dense and surprising it slows down and looks closely. this is not a smaller idea than attention. it is the same idea aimed one level lower, at the substrate of language itself. the machine that reads letters should be allowed to decide how to read.`;

  // Repetitive / low-entropy text — should compress into large patches.
  const LOWENT = `aaaaaaaaaa the the the the the the and and and and and and and and and 1010101010101010101010 na na na na na na na na na na batman batman batman batman batman `;

  // Source code — different byte statistics, structured, punctuation heavy.
  const CODE = `function dynamicChunk(bytes, model, theta) {
  const patches = [];
  let start = 0;
  for (let t = 1; t < bytes.length; t++) {
    const h = model.entropy(bytes.slice(0, t));
    if (h > theta) { patches.push(bytes.slice(start, t)); start = t; }
  }
  patches.push(bytes.slice(start));
  return patches;
}
const out = dynamicChunk(encode("hello world"), entropyModel, 2.5);
`;

  // Multilingual + accents + emoji — where fixed BPE vocab tends to shatter.
  const MULTI = `café naïve façade — Zürich Straße — Πλάτων γράφει — こんにちは世界 — 你好世界 — مرحبا بالعالم — 🚀🔥🧬 — résumé jalapeño über.`;

  // Noisy / adversarial text — typos, l33t, repeated glyphs, leetspeak.
  const NOISY = `teh qu1ck br0wn f0x jjjjumpsss 0v3r teh laaaazy d0g!!! wh0000a c0000l s00000 g00d rrrrrly?? y3ah!! #t0k3nz_g0_brrr @modelll`;

  // DNA — a genuinely different "language" of only 4 symbols; low local entropy.
  const DNA = `ATGCGTACGTTAGCCTAGGCTAGCTAGCTAGGCTAACGTACGTAGCTAGCTAGGCTAGCTAGCATGCGTACGTTAGCCTAGGCTAGCTAGCTAGGCTAACGTACGTAGCTAGCTAGGCTAGCTAGC`;

  global.CORPORA = {
    english: { label: "English prose", text: ENGLISH },
    lowent:  { label: "Low-entropy / repetitive", text: LOWENT },
    code:    { label: "Source code", text: CODE },
    multi:   { label: "Multilingual + emoji", text: MULTI },
    noisy:   { label: "Noisy / adversarial", text: NOISY },
    dna:     { label: "DNA sequence", text: DNA }
  };

  // Default training text = English + a little code (varied byte stats).
  global.TRAIN_TEXT = ENGLISH + "\n" + CODE + "\n" + ENGLISH;
})(window);
