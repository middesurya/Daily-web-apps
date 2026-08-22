# 🧩 BytePatchLab — The End of Tokenization

**An interactive, dependency-free laboratory for _tokenizer-free_ language models.**
Train a real byte-level model in your browser and watch a **Byte Latent Transformer**
and an **H-Net dynamic chunker** decide, for themselves, where language begins — no
vocabulary required.

> _"A tokenizer is a frozen dictionary chosen once and never questioned. These six
> modules run on a model that questions it."_

🔗 **Live demo:** _deployed on Vercel (see repo description)_
🧪 **Everything runs client-side** — no server, no build step, no libraries. Just open `index.html`.

---

## Why this exists

Tokenization is the quiet, brittle layer that sits _before_ every large language model.
A BPE vocabulary is chosen once and frozen; every rare word, typo, emoji, or unseen
language is shattered into a spray of single bytes. Two 2024–2025 breakthroughs argue we
can remove that layer entirely and let the network read **raw bytes**:

- **Byte Latent Transformer (BLT)** — Pagnoni et al., Meta FAIR, [arXiv:2412.09871](https://arxiv.org/abs/2412.09871).
  A small byte-level model estimates next-byte **entropy**; patch boundaries are placed
  where entropy is high, and a heavy "latent transformer" runs **once per patch**. Compute
  follows information.
- **H-Net dynamic chunking** — Hwang, Wang & Gu (Cartesia / CMU), [arXiv:2507.07955](https://arxiv.org/abs/2507.07955).
  Boundaries are **learned end-to-end**: a routing module scores a boundary from how
  dissimilar adjacent byte-representations are, `pₜ = ½(1 − cos(qₜ, kₜ₋₁))`, and chunks
  stack into a hierarchy.

BytePatchLab makes both mechanisms **tangible and interactive**, on a model you train yourself.

---

## The six modules

| # | Module | What you can do |
|---|--------|-----------------|
| 1 | **Byte Entropy Engine** | Train a real byte model — an interpolated **n-gram** (the engine that drives the lab) and a **tiny neural net with genuine backprop**. Watch bits-per-byte fall; probe live per-byte entropy on any text. |
| 2 | **Dynamic Patching (BLT)** | Place patch boundaries by entropy threshold (`H > θ`) or monotonic spike (`ΔH > δ`). See the entropy curve, boundaries, patch-size histogram, and latent steps saved. |
| 3 | **Patch vs Token** | A real BPE tokenizer (trained on the corpus) vs BLT's adaptive patches on the _same_ bytes — compression, segment counts, and vocabulary size (256 vs hundreds). |
| 4 | **Compute Allocation** | Compute-per-byte map: pure-byte (uniform, expensive) vs tokenizer (fixed) vs BLT (spends latent FLOPs only where entropy is high). |
| 5 | **Robustness Arena** | Attack the text (typos, l33t, unicode, stretched chars, diacritics) and watch a fixed vocabulary explode into **out-of-vocabulary single-byte fallbacks** while BLT stays vocab-free. |
| 6 | **Dynamic Chunking (H-Net)** | Cosine-routing on a recurrent (Mamba-style) contextual representation — boundaries _emerge_ from the representation, then stack into a two-level hierarchy. |

---

## The science is real, not faked

- **N-gram model:** genuine order-k byte counts with Jelinek-Mercer interpolation; entropy
  and bits-per-byte are the true model cross-entropy.
- **Neural model:** a from-scratch byte-embedding → ReLU MLP → 256-way softmax with a
  hand-written forward/backward pass and SGD. Watch the loss actually descend.
- **BPE:** a real greedy byte-pair-encoding tokenizer trained on the corpus.
- **BLT patching:** the paper's global-threshold and approximate-monotonic-constraint schemes.
- **H-Net routing:** the paper's cosine-similarity boundary score. Because we can't train a
  full encoder in a browser tab, the router runs on a **recurrent EMA of the model's
  contextual distributions** — faithful to H-Net's recurrent (Mamba) encoder in spirit —
  and the score is standardised so `τ` is a smooth boundary control. This is clearly noted
  in the UI.

---

## Run it

```bash
# no build, no dependencies
python3 -m http.server 8000
# open http://localhost:8000
```

Or just open `index.html` directly.

## Project layout

```
index.html        structure + module panels
css/styles.css    dark scientific "lab" theme, fully responsive
js/corpus.js      embedded demo/training text (no fetch — inline data)
js/engine.js      n-gram + tiny neural byte LM (real backprop)
js/patching.js    BLT entropy patching, H-Net dynamic chunking, greedy BPE
js/app.js         module wiring, hand-rolled canvas charts, interactions
```

## License

MIT © Surya Midde. Part of the [daily-webapp](https://github.com/middesurya) series —
one production-ready POC, built autonomously, every day.
