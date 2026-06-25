# DiffuLab — Diffusion Language Model Laboratory

> An interactive, zero-dependency laboratory for **diffusion language models** — the generation paradigm that, in 2026, stopped writing text left-to-right. A real bidirectional transformer **trains live in your browser** on a hand-written tensor-autodiff engine, then generates text by *denoising* a row of `[MASK]` tokens in parallel. No frameworks, no WebGL, no network calls.

Through 2026, **diffusion LLMs** moved from papers to products — LLaDA 2, Inception Labs' **Mercury** (reporting 5–10× throughput over autoregressive models at >1000 tok/s on an H100), and Google's **Gemini Diffusion**. Instead of emitting one token per forward pass, they corrupt text into noise and learn to reverse it, filling a whole sequence *in parallel* over a handful of denoising steps. This lab rebuilds that idea from scratch, small enough that the *mechanism* stays legible.

**Live:** open `index.html` — that's the whole app.

---

## The one idea

An **autoregressive** LM factorizes text as a chain: predict token 1, then token 2 given 1, then 3 given 1–2 … — *N* forward passes for *N* tokens, strictly left-to-right.

A **masked diffusion** LM corrupts text by replacing tokens with `[MASK]` (the *forward process*) and learns to undo it. To generate, you start from **all `[MASK]`** and run *K* denoising steps that fill positions **in any order, in parallel**, committing the most confident tokens first:

```
forward  (corruption):  x₀ ──mask each token w.p. t──▶ x_t      (t=1 ⇒ all [MASK])
reverse  (generation):  x_1=[MASK…] ──p_θ(x₀ | x_t)──▶ … ──▶ x₀  (K ≪ N steps)
```

The model is a **bidirectional** transformer — full attention, no causal mask — so every position is reconstructed from the surviving context on *both* sides.

---

## The five modules

| # | Module | What you do | The result it reproduces |
|---|--------|-------------|--------------------------|
| 01 | **Forward process** | Dissolve a sentence into `[MASK]` and back with the corruption slider | The absorbing-state discrete diffusion schedule — masking as the discrete analogue of noise |
| 02 | **Train** | Train the diffusion transformer live; watch loss fall and samples become grammatical | The masked-diffusion objective (random *t*, 1/*t* loss reweighting) learning structure from nothing but fill-in-the-blank |
| 03 | **Denoise** | Generate from pure noise step by step, with confidence-ordered parallel decoding | The reverse trajectory: certain tokens commit first and constrain the rest |
| 04 | **AR vs Diffusion** | Race a left-to-right twin trained on the same data | Sequential (*N* passes) vs parallel (*K* passes) — compute decoupled from length |
| 05 | **Decode budget** | Sweep the step count *K* and measure two kinds of correctness | The **independence / factorization error** of parallel decoding |

Modules **03–05** all run on the model you train in **02**.

---

## The headline result (module 05)

The toy corpus is a small grammar — `the <adj> <noun> <verb> the <adj> <noun> .` — with a deliberate **long-range dependency**: the object noun is the fixed *partner* of the subject (`cat↔dog`, `robot↔wizard`, `dragon↔child`), and mechanical subjects (`robot`/`dragon`) take aggressive verbs.

Sweeping the number of denoising steps *K* exposes the central trade of diffusion LLMs:

- **Local structure** (each slot needs the right *kind* of word) is fixed by nearby context — **near-perfect even at K = 1**. Aggressive parallelism is essentially free.
- **Long-range pairing** (object = partner of subject) **collapses at low K**: when both nouns are unmasked in the *same* step, each is drawn from its own marginal and they cannot agree. As *K* grows, the subject commits first and the object copies it — quality climbs back to 1.0.

This is exactly why production dLLMs spend more steps (and use confidence/entropy-based remasking) on hard, correlated content — and why one-shot generation isn't free lunch.

## Why it's more than a demo

Everything is **real computation**, verified offline before shipping:

- The autodiff engine is **gradient-checked** against finite differences (< 2% relative error on every meaningful parameter).
- The diffusion transformer trains to **1.0 local-grammar accuracy** and **1.0 long-range pairing** in ~700 steps (a few seconds in-browser).
- The decode-budget sweep reproduces the textbook curve: local accuracy flat at ~1.0, long-range accuracy rising from ~0.2 (K=1) to 1.0 (K=8).
- The autoregressive twin (causal attention + shifted targets) satisfies the pairing constraint by construction — it always sees the subject before emitting the object.

## The engine

A compact reverse-mode **tensor autodiff** engine written for this page:

- **13 differentiable ops**: `matmul`, `add`, `addBias`, `scale`, `transpose`, `gelu`, bidirectional/causal `softmax`, `layernorm`, `gather` (embeddings), `concatCols` (multi-head), and a masked, position-weighted cross-entropy.
- **Adam** with bias correction + global-norm gradient clipping.
- A **bidirectional** transformer for diffusion and a **causal** variant for the AR baseline, sharing one forward pass.
- Training is **chunked across animation frames**, so the UI stays responsive while the model learns.

```
Stack:  single index.html · vanilla JS · Canvas 2D · dark UI · 0 dependencies
Model:  2-layer · 4-head · d=40 bidirectional transformer · tied embeddings · V=21 · L=8
Train:  masked-diffusion objective, Adam, ~700 steps, batch 12
```

## Run locally

It's a static file — just open it:

```bash
# any of:
open index.html
python3 -m http.server 8000   # then visit http://localhost:8000
npx serve .
```

## Deploy

Ships as static hosting (e.g. Vercel) via the included `vercel.json`. No build step.

---

## Further reading

- Austin et al., *Structured Denoising Diffusion Models in Discrete State-Spaces* (D3PM, 2021)
- Lou et al., *Discrete Diffusion Modeling by Estimating the Ratios of the Data Distribution* (SEDD, 2023)
- Sahoo et al., *Simple and Effective Masked Diffusion Language Models* (MDLM, 2024)
- Nie et al., *Large Language Diffusion Models* (**LLaDA**, 2025)
- Ye et al., *Dream 7B: Diffusion Large Language Models* (2025)
- Inception Labs, *Mercury: Commercial-Scale Diffusion Language Models* (2025)

---

*Part of a daily web-app series. Built 2026-06-25. MIT License.*
