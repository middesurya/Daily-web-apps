# DiffuseLM Lab — Discrete Diffusion Language Models

> An interactive, zero-dependency laboratory for **discrete (masked) diffusion language models** — the paradigm where text is generated *in parallel* by denoising a field of `[MASK]` tokens, instead of left-to-right one token at a time. A real masked-diffusion transformer **trains live in your browser** on a hand-written tensor-autodiff engine. No frameworks, no WebGL, no network calls.

Diffusion LLMs went from research curiosity to one of 2025–2026's hottest frontiers: **Inception Labs' Mercury**, **Google's Gemini Diffusion**, and **LLaDA** all generate text by iterative parallel denoising, trading a little coherence for a lot of speed. This lab rebuilds the core ideas from scratch — small enough that every mechanism stays legible and every claim is measured, not asserted.

**Live:** open `index.html` — that's the whole app.

---

## The six modules

A curriculum from the noising process up to bidirectional infilling. Everything downstream of Module 02 reuses the single denoiser you train.

| # | Module | What you do | The idea it makes visible |
|---|--------|-------------|---------------------------|
| 01 | **The Corruption Process** | Drag time `t` and watch a sentence dissolve into `[MASK]`; toggle absorbing vs uniform noise and the α(t) schedule | The forward diffusion `q(xₜ\|x₀)` — why absorbing-state masking is the modern (MDLM/LLaDA) choice |
| 02 | **Train the Denoiser** | Train a 2-layer bidirectional transformer live; watch the loss fall and per-position predictions sharpen | The masked-diffusion ELBO surrogate: cross-entropy on masked tokens across *all* noise levels |
| 03 | **Parallel Sampling** | Generate from all-`[MASK]`; watch tokens crystallize over `T` steps | Reverse diffusion; fewer steps = more tokens committed in parallel |
| 04 | **Confidence Remasking** | Compare confidence-ordered vs random reveal order at a fixed step budget | Why low-confidence remasking (MaskGIT/LLaDA) is what makes few-step decoding work |
| 05 | **AR vs Diffusion Arena** | Train a same-size autoregressive baseline and benchmark the whole Pareto frontier | Diffusion reaches AR-level quality at fewer forward passes — the compute↔quality tradeoff |
| 06 | **Infilling & Editing** | Fix any subset of tokens and fill the rest bidirectionally | Native infilling/editing that left-to-right AR can't do |

---

## Why it's more than a demo

Everything is **real computation**, verified offline before shipping (see `dev/`).

The model learns a tiny grammar — `the ADJ NOUN VERB the ADJ NOUN` — plus a **hidden long-range rule** it must discover: an *animal* subject (cat/dog) takes `chases/eats`, while a *robot/star* subject takes `sees/holds`. That subject→verb coupling is the whole point: it's exactly the kind of dependency that few-step parallel sampling struggles with, which turns the abstract tradeoff into a number you can watch.

Measured results from the bundled tests (`dev/test.js`), after ~800 training steps:

- **Validity rises with steps:** ~50% valid at `T=1` (everything sampled in one independent shot) → **99% valid at `T≥4`**, with **300+ unique** sentences. Few-step parallelism really does cost coherence, because tokens revealed together are drawn independently.
- **Confidence ordering wins where it should:** at `T=4`, confidence-based remasking reaches **~100% valid** vs **~90%** for random order — by committing the easy determiners first and deferring the coupled subject↔verb until it has context. (At `T=2` the schedule forces them into one batch, an instructive edge case — which is why Module 04 explores `T≥4`.)
- **Infilling respects downstream constraints:** clamp `subject = robot` and every fill ends in `sees/holds`, **100%** — bidirectional conditioning an AR model can't replicate.

These are the actual primitives diffusion-LM researchers use, shrunk to a scale you can hold in your head and watch train in seconds.

## The engine

A compact reverse-mode **tensor autodiff** engine written for this page (`dev/engine.js`):

- **Differentiable ops:** `matmul`, `add`, `addBias`, `scale`, `gelu`, row `softmax`, `layernorm`, `transpose`, column slice/concat (for multi-head attention), embedding `gather`, and a masked weighted cross-entropy.
- **Adam** with bias correction and decoupled weight decay.
- A from-scratch **2-layer, 3-head transformer** used in two modes from the same code: **bidirectional** (the diffusion denoiser) and **causal** (the autoregressive baseline).
- Training is **chunked across animation frames**, so the UI stays responsive while the model learns.

```
Stack:  single index.html · vanilla JS · Canvas 2D · dark UI · 0 dependencies
Model:  2-layer / 3-head bidirectional transformer (~58k params), trained with the
        absorbing-state masked-diffusion objective; same architecture, causal mask,
        for the autoregressive baseline.
```

## Run locally

It's a static file — just open it:

```bash
open index.html
# or:  python3 -m http.server 8000   # then visit http://localhost:8000
```

## Develop / verify

The shipped `index.html` is built by inlining the dev sources. To reproduce and re-run the checks:

```bash
cd dev
node test.js          # trains the model, prints validity / uniqueness / infilling metrics
node dom-harness.js   # headless smoke test: drives every module, asserts no runtime errors
node build.js         # re-inlines engine.js + lang.js + app.js into ../index.html
```

## Deploy

Ships as static hosting (e.g. Vercel) via the included `vercel.json`. No build step at deploy time.

---

## Further reading

- Austin et al., *Structured Denoising Diffusion Models in Discrete State-Spaces* (D3PM, 2021)
- Chang et al., *MaskGIT: Masked Generative Image Transformer* (2022) — confidence-based parallel decoding
- Sahoo et al., *Simple and Effective Masked Diffusion Language Models* (MDLM, 2024)
- Nie et al., *Large Language Diffusion Models* (LLaDA, 2025)
- Inception Labs, *Mercury* · Google DeepMind, *Gemini Diffusion* (2025)

---

*Part of a daily web-app series. Built 2026-06-14. MIT License.*
