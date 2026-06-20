# DiffuLM Lab — Discrete Diffusion Language Models Laboratory

> An interactive, zero-dependency laboratory for **masked discrete diffusion language models** — the paradigm that generates text by **parallel denoising** instead of left-to-right. A bidirectional Transformer denoiser **trains live in your browser** on a hand-written reverse-mode autodiff engine. No frameworks, no WebGL, no network calls.

Through 2025–2026, diffusion jumped from images to *language*: **LLaDA** (Nie et al.) scaled masked discrete diffusion to 8B parameters and matched same-size autoregressive LLMs, while **Inception Labs' Mercury** and **Google DeepMind's Gemini Diffusion** shipped commercial diffusion text/code models generating *several times faster* than comparable AR systems by decoding many tokens at once. This lab rebuilds the core machine from scratch — small enough that you can watch every token crystallize out of noise.

**Live:** open `index.html` — that's the whole app.

---

## The idea in two sentences

An autoregressive model factorizes text left-to-right and emits one token per forward pass. A **masked diffusion** model corrupts a sequence by replacing tokens with an absorbing **[MASK]** at rate `t`, trains a **bidirectional** network to undo that corruption at every `t`, and then *generates* by starting from all-mask and unmasking tokens in parallel over a handful of steps — in **any order**, conditioning on whatever is already revealed.

---

## The six modules

A curriculum on one model: each module reuses the denoiser you train in module 02.

| # | Module | What you do | The result it reproduces |
|---|--------|-------------|--------------------------|
| 01 | **Forward Noising** | Slide the noise level `t` and watch the absorbing-state process mask a sequence | Discrete diffusion = masking, not Gaussian noise; training draws `t ~ U[0,1]` so one model denoises *all* corruption levels |
| 02 | **Train Denoiser** | Train a 2-layer **bidirectional** Transformer live on the masked-prediction objective | Loss falls; reconstruction accuracy climbs and plateaus below 100% because high mask rates are *genuinely ambiguous* |
| 03 | **Parallel Sampling** | Generate from all-mask; sweep steps `K` and temperature | **K=1 ≈ 0% valid → K=6 ≈ 85–100%**: independent one-shot decoding fails, multi-step succeeds |
| 04 | **Confidence Remasking** | Compare random-order vs confidence-ordered unmasking, and slide `K` | At fine schedules (high `K`) confidence beats random (~100% vs ~85%); under aggressive parallelism (low `K`) greedy confidence over-commits correlated tokens and *backfires* — the crossover is the lesson |
| 05 | **Any-Order Infilling** | Click cells to mask; the same model **adds** (mask the answer) or **subtracts** (mask an operand) | One bidirectional model solves every direction (subtraction ~96%, addition ~80%) because it learned the *joint* distribution; AR models can't natively infill |
| 06 | **Diffusion vs AR** | Race fixed left-to-right decoding (L steps) against adaptive parallel decoding (K steps) on the same weights | Comparable validity at **K < L** sequential model calls — the speed argument behind Mercury & Gemini Diffusion |

---

## Why it's more than a demo

The toy language is **one-digit addition** (`a + b = cd`), chosen for one reason: every generated sequence is **provably correct or not**, so the lab reports *real verified accuracy*, not vibes. Measured offline before shipping and reproducible with the in-page benchmarks:

- **One-shot (K=1) generation ≈ 0% valid** — sampling all six tokens independently from a single forward pass almost never forms a true sum. This is precisely why a 1-step diffusion LM is impossible.
- **K=6 random remasking ≈ 70–90%**, **K=6 confidence remasking ≈ 100%** — more steps help, and on a fine schedule confidence ordering helps further. (Under aggressive parallelism the confidence/random ranking inverts — see module 04.)
- **Temperature trades validity for diversity**: with confidence ordering, greedy decoding is ~100% valid but emits one repeated equation; `temp ≈ 1` is ~65% valid with 150+ distinct samples.
- **Any-order infilling**: filling an operand (subtraction) ≈ **95%**, filling the answer (addition) ≈ **70–95%** — *the same weights*, no retraining, because the model learned `p(valid equation)` jointly rather than a single causal direction.

These are the actual primitives diffusion-LM researchers use — shrunk to a scale you can hold in your head and watch denoise in real time.

## The engine

A compact reverse-mode **tensor autodiff** engine written for this page (shared with this series' MechInterpLab):

- **Differentiable ops**: `matmul`, `add`, `addBias`, `scale`, `transpose`, `relu`, **bidirectional** (full) `softmax`, `gather` (embeddings), and masked `crossEntropy`.
- **Adam** with bias correction; training chunked across animation frames so the UI stays responsive.
- A separate fast **inference** forward pass that powers sampling, confidence scoring and all benchmarks on the weights you just trained.

```
Stack:  single index.html · vanilla JS · Canvas 2D · dark UI · 0 dependencies
Model:  2-layer bidirectional Transformer · token+positional embeddings · GELU/ReLU MLP · tied-width unembed
Objective: masked-token cross-entropy with t ~ U[0,1] (the LLaDA / MDM loss; the live trainer uses the
           stable masked-LM average, with the exact 1/t ELBO reweighting noted here for fidelity)
Sampler: parallel denoising with confidence / random / left-to-right ordering + temperature
```

> **Note on the loss weighting.** The exact masked-diffusion ELBO weights each example's masked cross-entropy by `1/t` (Nie et al., LLaDA). For numerical stability in a live, tiny-batch in-browser trainer, the app minimizes the unweighted average over masked positions — a common, well-behaved simplification that optimizes the same objective up to reweighting. The reported accuracies are produced by this trainer.

## Run locally

It's a static file — just open it:

```bash
# any of:
open index.html
python3 -m http.server 8000   # then visit http://localhost:8000
npx serve .
```

Training the denoiser in module 02 takes roughly 2–4 minutes in a modern browser; the other modules unlock automatically when it finishes.

## Deploy

Ships as static hosting (e.g. Vercel) via the included `vercel.json`. No build step.

---

## Further reading

- Nie et al., *Large Language Diffusion Models* (**LLaDA**), 2025 — masked discrete diffusion at LLM scale.
- Austin et al., *Structured Denoising Diffusion Models in Discrete State-Spaces* (**D3PM**), 2021 — the absorbing-state process.
- Sahoo et al. / Shi et al., *Simplified / Masked Diffusion Models* (**MDM**), 2024 — the clean masked-diffusion ELBO.
- **Inception Labs**, *Mercury* — commercial diffusion LLM for code (2025).
- **Google DeepMind**, *Gemini Diffusion* — production-track diffusion text model (2025).
- *A Survey on Diffusion Language Models* (VILA-Lab, Awesome-DLMs), 2026.

---

*Part of a daily web-app series. Built 2026-06-20. MIT License.*
