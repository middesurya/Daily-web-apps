# DiffLMLab — Diffusion Language Models, from scratch, in your browser

> Large language models don't have to be **autoregressive**. This is an interactive laboratory for **masked discrete diffusion** language models — the paradigm behind **Inception Mercury** and **Google Gemini Diffusion**. You **train a real transformer denoiser live in your browser** on a hand-written tensor-autodiff engine, then watch it write sentences by *denoising pure noise* — committing many tokens **in parallel** instead of one-at-a-time, left to right.

Diffusion LMs were the breakout language-modeling story of 2025–26: Inception Labs' **Mercury 2** generates at **1000+ tokens/second** and Google DeepMind's **Gemini Diffusion** at ~1500 — roughly **5–10× faster** than comparable autoregressive models — by replacing left-to-right decoding with iterative parallel denoising. This lab rebuilds the core mechanism from first principles, small enough that every moving part stays legible and *trains in seconds*.

**Live:** open `index.html` — that's the whole app. No build, no server, no network.

---

## The six modules

A curriculum that builds from the noising process up to a head-to-head race against autoregression. Modules **02–06** all run on the one network *you* trained in Module 02, so the story is end-to-end on a single model.

| # | Module | What you do | The idea it teaches |
|---|--------|-------------|---------------------|
| 01 | **The Forward Process** | Drag a noise dial and watch tokens decay into `[MASK]` | The **absorbing-state** (D3PM) corruption: discrete diffusion = a Markov chain over the vocabulary, not Gaussian noise |
| 02 | **Train the Denoiser** | Hit *Train*; a real bidirectional transformer learns live | The **MDLM objective**: mask a random fraction, predict the originals, cross-entropy on masked slots only |
| 03 | **The Reverse Process** | Step through generation; watch tokens **crystallize from noise** | **MaskGIT-style** confidence decoding: commit the most-confident predictions each pass, in *any* order |
| 04 | **Steps ↔ Quality** | Sweep the step budget, measure quality over hundreds of samples | The central speed/quality trade-off — and *which* quality (cross-token correlations) actually degrades |
| 05 | **Infilling & Control** | Pin some words, let the model fill the rest around them | Native **any-order infilling** — impossible for autoregression — and learned context dependence |
| 06 | **Diffusion vs. Autoregression** | Train a causal AR baseline and race the two | Why diffusion needs **T ≪ L** forward passes while AR needs **L**, and the honest trade-offs |

---

## What's actually real here

Everything is **real computation**, verified offline before shipping — no canned animations.

- A **bidirectional transformer** (token + positional embeddings → 2 pre-LayerNorm blocks of multi-head attention + ReLU MLP → vocab logits, ~70k parameters) **trains live** via a hand-written reverse-mode **tensor-autodiff** engine and Adam. Training loss falls to the corpus's **irreducible entropy (≈0.9 nats)** — meaning it learned the *structure*, not a lookup table.
- Generation is genuine **MaskGIT/dLLM parallel decoding** with a cosine unmasking schedule and confidence-based commitment.
- The headline trade-off is **measured, not asserted**: across step budgets, grammaticality stays ~100% but the hidden **subject→verb correlation** climbs from ~70% (1 step) to ~100% (9 steps) — because committing the subject and verb in the *same* pass means the verb can't condition on the subject. That's the real cost of aggressive parallel decoding.
- The autoregressive baseline is a *real* causal transformer trained on the same data (shifted-input next-token prediction with a `[MASK]` BOS sentinel), so the head-to-head is apples-to-apples.

### The corpus

A 175B model won't fit in a browser tab, so we model a **micro-grammar**: 9-token sentences over a 22-word vocabulary —

```
[det] [adjⁱ] [nounⁱ] [verb] [adv] [det] [adjᵒ] [nounᵒ] .
the    angry    cat   chased  loudly  the   red    ball  .
```

— with a **hidden correlation**: the subject noun biases the verb (cat → watch/chase, dog → chase/kick, robot → push/kick). Small enough to train in seconds, rich enough that **parallel generation**, **infilling**, and **cross-token dependence** are all visible *and checkable*.

## The engine

A compact reverse-mode **tensor autodiff** engine written for this page, gradient-checked against finite differences before shipping:

- Differentiable ops: `matmul`, `addBias`, `add`, `relu`, `layernorm`, `embed` (gather), **multi-head attention** (causal *or* bidirectional, with a hand-derived backward pass), and masked **cross-entropy**.
- **Adam** with bias correction; training **chunked across animation frames** so the UI stays responsive while the model learns.
- Two regimes from one codebase: bidirectional (the diffusion denoiser) and causal (the AR baseline).

```
Stack:  single index.html · vanilla JS · Canvas 2D · dark UI · 0 dependencies
Models: 2-layer 4-head bidirectional transformer denoiser + causal AR baseline
```

## Run locally

It's a static file — just open it:

```bash
open index.html
# or
python3 -m http.server 8000   # then visit http://localhost:8000
```

## Background & further reading

- **D3PM** — Austin et al., *Structured Denoising Diffusion Models in Discrete State-Spaces* (2021): the absorbing-state corruption.
- **MDLM** — Sahoo et al., *Simple and Effective Masked Diffusion Language Models* (2024).
- **LLaDA** — Nie et al. (2025): masked diffusion at LLM scale.
- **MaskGIT** — Chang et al. (2022): confidence-based parallel decoding.
- **Mercury** (Inception Labs) and **Gemini Diffusion** (Google DeepMind): the 2025–26 products that brought diffusion LMs to production.

The micro-grammar, model, training recipe, and all numbers reported in the app are this lab's own.

---

*Part of a daily series of single-file, zero-dependency interactive science labs — built with Claude Code.*
