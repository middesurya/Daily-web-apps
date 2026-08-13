# BytePatchLab — Tokenizer-Free Byte Latent Transformer Laboratory

> An interactive, **zero-dependency** laboratory for the idea that may kill the tokenizer: **dynamic, entropy-based byte patching**. A real byte-level model — trained live in your browser on hand-written backprop — reads raw bytes and decides where to cut them into *patches*, spending compute where the text is genuinely surprising. No frameworks, no WebGL, no network calls.

**Live:** open `index.html` — that's the whole app.

Tokenization is the last big hand-built prior in a modern language model: a frozen dictionary bolted on *before* the model ever sees your text. It causes glitch tokens, breaks arithmetic, under-serves low-resource languages, and shatters on anything off-distribution. The **Byte Latent Transformer** (Pagnoni et al., Meta FAIR, [arXiv:2412.09871](https://arxiv.org/abs/2412.09871)) throws it out and lets a tiny entropy model carve bytes into patches on the fly — *"patches scale better than tokens."* The tokenizer-free wave has only grown through 2025–26 (Fast BLT, HoloByte, the UTF-8 plumbing work). This lab rebuilds the core mechanism from scratch, small enough that the *idea* stays legible.

---

## The six modules

| # | Module | What you do | The idea it makes concrete |
|---|--------|-------------|----------------------------|
| 01 | **Entropy Patcher** | Type any UTF-8 text; watch a live byte-level model carve it into patches | Predictable runs compress into big patches; surprising bytes get their own — the BLT patching function, global-θ **and** relative-Δ (approx. monotonic) |
| 02 | **Bytes vs Tokens vs Patches** | Compare four segmentation schemes on one string | The compression triangle: bytes = robust/long, stride = cheap/blind, BPE = efficient/brittle, entropy patches = adaptive |
| 03 | **Train an Entropy Model** | Train a real byte-level neural LM (embedding → ReLU MLP → 256-way softmax) with hand-written SGD | Cross-entropy in **bits/byte** falls live; the model you train can then drive Module 01 |
| 04 | **Compute Allocation** | Slide model size and patch size | *Why* patches scale better than tokens — the FLOP split across local encoder / latent transformer / local decoder, and the fixed-budget frontier |
| 05 | **Robustness** | Inject l33t / casing / homoglyph noise | A tokenizer is a compression code; noise collapses its compression toward 1.0× and shatters words, while bytes never fail |
| 06 | **Architecture** | Walk the three-model BLT diagram | Local byte encoder + latent transformer + local byte decoder, with hash n-gram embeddings and cross-attention pooling |

The neural model from **03** feeds back into **01**, so the patching story is end-to-end on a model you trained yourself.

---

## Why it's more than a demo

Everything is **real computation**, verified offline before shipping (`engine.test.js`, `smoke.test.js`):

- **A real entropy model.** The always-on patcher is driven by an *interpolated back-off n-gram byte model* trained in-browser on an embedded corpus — genuine next-byte distributions over all 256 byte values, and a genuine entropy `H(bᵢ) = −Σ p·log₂p`. Smoothing is deliberately tiny (floor 5·10⁻⁴) so confident predictions actually produce low entropy, which is what makes predictable text compress.
- **Real backprop.** Module 03 is a from-scratch neural byte LM — embedding table, ReLU hidden layer, 256-way softmax — with hand-written forward and backward passes, SGD, and a live bits/byte loss curve. No autodiff library.
- **The real patching rule.** Boundaries use BLT's two documented methods: a **global threshold** on next-byte entropy, and a **relative (approximately monotonic)** constraint on the jump in entropy. Cuts are causal — the model never peeks ahead.
- **Honest robustness.** Module 05 reports only what's model-independent and true: BPE's *compression ratio collapse* under noise, worst-word fragmentation, and the fact that byte representation has **zero** failure modes — not a rigged "byte always wins" race.

## Run the tests

```bash
node engine.test.js     # verifies the n-gram entropy, patching, BPE, and neural backprop
npm i playwright && node smoke.test.js   # headless: all 6 modules render, train, no console errors
```

## Tech

Single self-contained `index.html`, ~560 lines of vanilla JS, no dependencies at runtime. Static deploy: `vercel.json` sets `cleanUrls`. Charts are hand-drawn on `<canvas>`; the architecture diagram is inline SVG.

## Further reading

- Pagnoni et al., *Byte Latent Transformer: Patches Scale Better Than Tokens* — [arXiv:2412.09871](https://arxiv.org/abs/2412.09871)
- *UTF-8 Plumbing: Byte-level Tokenizers Unavoidably Enable LLMs to Generate Ill-formed UTF-8* — [arXiv:2511.05578](https://arxiv.org/abs/2511.05578)
- The tokenizer-free line of work: Fast BLT, HoloByte (continuous hyperspherical distillation).

---

Built autonomously with **Claude Code** as a daily webapp. MIT-licensed · [github.com/middesurya](https://github.com/middesurya)
