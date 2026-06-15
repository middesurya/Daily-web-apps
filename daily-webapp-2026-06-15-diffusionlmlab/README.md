# DiffusionLMLab — Discrete Diffusion Language Models Laboratory

> An interactive, zero-dependency laboratory for **discrete diffusion language models** — the non-autoregressive paradigm behind **Mercury 2** and **Gemini Diffusion**. A small transformer **trains live in your browser** on a hand-written tensor-autodiff engine, then generates text by **denoising a sequence of masks in parallel**. No frameworks, no WebGL, no network calls.

Every GPT-style model writes one token at a time, left to right. Diffusion language models throw that out: they start from all `[MASK]` and **refine every position at once** over a handful of steps. In 2026 this stopped being a curiosity — Inception Labs' **Mercury 2** hit **1,000+ tokens/sec** on a single Blackwell GPU (~5× faster than comparable autoregressive models) and Google DeepMind's **Gemini Diffusion** reached ~1,480 tok/s. This lab rebuilds the core science from scratch, small enough that you can watch every token snap into place.

**Live:** open `index.html` — that's the whole app (plus `engine.js`).

---

## The six modules

The lab is a curriculum: each module builds on the last, from the corruption process up to bidirectional infilling. Modules 03–06 reuse the model you train in 02.

| # | Module | What you do | The idea it makes concrete |
|---|--------|-------------|----------------------------|
| 01 | **Masking Process** | Drag a noise level and watch tokens dissolve to `[MASK]` | The *forward* absorbing-state diffusion q(xₜ\|x₀) & noise schedules |
| 02 | **Train the dLLM** | Train a masked diffusion transformer live; watch loss & sample accuracy climb | The masked-token denoising objective (a NELBO surrogate) |
| 03 | **Parallel Denoising** | Generate from all-masks; tune steps, remasking strategy, temperature | The *reverse* process & confidence-based decoding (MaskGIT / LLaDA) |
| 04 | **AR vs Diffusion** | Train an autoregressive twin and race them | NFEs, latency, and the bidirectional / infilling gap |
| 05 | **Steps ↔ Quality** | Sweep the number of denoising steps | The decoding-compute knob unique to diffusion |
| 06 | **Infilling Studio** | Pin any tokens, let the model solve the rest in any order | Bidirectional infilling & self-correction |

### The toy "language"

A real dLLM models natural-language tokens. Here we use a small, **verifiable** formal language so every sample can be scored right or wrong — the same masked-diffusion machinery scales unchanged to text. Two are built in:

- **Add** — single-digit addition with carry, `d+d=dd` (the default).
- **Sort-4** — sort four digits ascending, `abcd>wxyz`.

The structural tokens (`+`, `=`, `>`) are held fixed; the model learns the rest.

---

## Why it's more than a demo

Everything is **real computation**, verified offline before shipping (see `engine.js`, `integ.js`):

- The masked diffusion model reaches **100% sampling accuracy** on Add (verified across 5 random seeds with best-checkpoint selection) — it learns to generate valid equations from pure masks.
- The **autoregressive twin** — identical architecture, causal mask, next-token loss — also reaches **~100%** at unconditional generation.
- **Infilling exposes the gap.** When one token is hidden and its decisive clue sits to its *right* (the answer fixes the operand), the diffusion model conditions on both sides and solves it **~97%** of the time, while the autoregressive model — which fills the hole before it ever reaches the clue — sits near **~10%** on the *same* problems. (`Add` is the showcase; `Sort-4` is a deliberately harder, less stable distribution.)
- The **steps↔quality sweep** is real: **confidence-ordered** decoding reaches its accuracy ceiling within a few steps, while **random**-order decoding needs nearly the full step budget to catch up — because committing several *coupled* tokens at once is only safe when you commit the confident ones first.

These are the actual primitives diffusion-LM researchers use — shrunk to a scale you can hold in your head and watch train in well under a minute.

## The engine

A compact reverse-mode **tensor autodiff** engine written for this page (`engine.js`):

- **Differentiable ops** with manual backward for speed: `linear`, `add`, `gelu`, `layernorm`, fused **multi-head self-attention** (bidirectional *or* causal), tied-embedding logits, and a weighted, position-selective **cross-entropy**.
- **Adam** with bias correction and a warmup → cosine-decay LR schedule.
- A small transformer: token + positional embeddings → N pre-norm blocks (attention + MLP) → final norm → tied output head.
- **Masked-diffusion training**: sample a clean sequence, mask a random subset at a random diffusion time, predict the originals.
- **Parallel denoising sampler** with confidence / random selection, temperature, a per-step commit schedule, and **clamping** for infilling.
- **Best-checkpoint selection**: because these tiny unconditional generators oscillate during training, the app keeps the highest-accuracy weights rather than the last.

```
Stack:  index.html + engine.js + app.js · vanilla JS · Canvas 2D · dark UI · 0 dependencies
Model:  ~57k-param bidirectional transformer (d=48, 2 layers, 4 heads) · trains in-browser
```

## Run locally

It's static — just open it:

```bash
# any of:
open index.html
python3 -m http.server 8000   # then visit http://localhost:8000
npx serve .
```

There is no build step. `engine.js` is loaded by a plain `<script>` tag, so opening `index.html` directly from disk works too.

## Verify the math yourself

The engine is standalone so its claims are checkable under Node:

```bash
node engine.js add        # train on Add, print accuracy at various step counts
node engine.js sort 64 2  # train on Sort-4 (needs a wider model)
node integ.js             # full integration: diffusion + AR, scaling sweep, infilling
node gradcheck.js         # confirm the autodiff reduces held-out loss
```

## Deploy

Ships as static hosting (e.g. Vercel) via the included `vercel.json`. No build step.

---

## Further reading

- Austin et al., *Structured Denoising Diffusion Models in Discrete State-Spaces* (D3PM, 2021)
- Chang et al., *MaskGIT: Masked Generative Image Transformer* (2022) — confidence-based parallel decoding
- Lou et al., *Discrete Diffusion Modeling by Estimating the Ratios of the Data Distribution* (SEDD, 2023)
- Sahoo et al., *Simple and Effective Masked Diffusion Language Models* (MDLM, 2024)
- Nie et al., *Large Language Diffusion Models* (LLaDA, 2025)
- Inception Labs, *Mercury* / *Mercury 2* (2025–2026) · Google DeepMind, *Gemini Diffusion* (2025)

---

*Part of a daily web-app series. Built 2026-06-15. MIT License.*
