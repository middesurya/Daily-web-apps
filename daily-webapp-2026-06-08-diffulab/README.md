# DiffuLab — Discrete Diffusion Language Models Laboratory

> An interactive, zero-dependency laboratory for **diffusion language models** — the "generate text in parallel, not left-to-right" architecture behind **Inception Labs' Mercury** and **LLaDA**. A masked (absorbing-state) diffusion transformer **trains live in your browser** on a hand-written tensor-autodiff engine, then generates whole sentences in a handful of parallel denoising steps. No frameworks, no WebGL, no network calls.

Diffusion LMs were one of 2026's breakout Bay-Area AI bets: Inception Labs (founded by Stanford's Stefano Ermon and collaborators) shipped **Mercury 2**, a commercial diffusion LLM benchmarking ~5× faster than comparable autoregressive models by producing tokens **all at once** instead of one-by-one. This lab rebuilds that idea from scratch — small enough that the *mechanism* stays legible.

**Live:** open `index.html` — that's the whole app.

---

## The six modules

A curriculum that goes from the corruption process, to training a denoiser, to the headline parallel-decoding payoff, to the speed/quality tradeoff that governs every real deployment.

| # | Module | What you do | The idea it makes concrete |
|---|--------|-------------|----------------------------|
| 01 | **Forward Corruption** | Drag time forward and watch a clean sentence dissolve into `[MASK]` | The absorbing-state forward process `q(xₜ\|x₀)` and the noise schedule `α(t)` |
| 02 | **Train the Denoiser** | Train a bidirectional transformer live — watch loss fall and grammaticality climb | The masked-diffusion objective; an emergent **phase transition** where subject–verb agreement clicks into place |
| 03 | **Parallel Decoding** | Generate from all-`[MASK]`, watching tokens crystallize in parallel | Confidence-based ancestral sampling — the "coarse-to-fine, all-at-once" decode that makes Mercury fast |
| 04 | **The Arena** | Race diffusion vs an autoregressive model on the same grammar; then **infill** a gap | `T` parallel calls vs `L` sequential calls — and bidirectional infilling, which AR *structurally cannot* do |
| 05 | **Speed–Quality Frontier** | Sweep `T = 1…6` and plot grammaticality vs compute | The central deployment knob; confidence unmasking **Pareto-dominates** random |
| 06 | **Theory** | Read the ELBO and the schedule weight `w(t)` | Why masked-diffusion loss collapses to a clean weighted cross-entropy |

Modules **03**, **04** and **05** all reuse the model you train in **02**, so the story is end-to-end on one model.

---

## Why it's more than a demo

Everything is **real computation**, verified offline before shipping:

- The denoiser is a real **2-layer bidirectional Transformer** (~41k parameters) trained by real reverse-mode autodiff + Adam — no pretrained weights, no TF.js.
- The task has a deliberate **non-local trap**: the verb must agree in number with the subject (`dog runs` vs `dogs run`), so the model can't fake it with local n-gram statistics.
- Training exhibits a genuine **phase transition**: loss plateaus near chance, then around step ~400–600 the model "discovers" agreement and grammaticality jumps from ~50% to ~90%+. At the default 800-step budget the model reaches **~86% fully-grammatical / ~88% agreement**; push the slider to ~1000 steps and it hits **~95%+**.
- **Confidence-based decoding measurably beats random** unmasking at every compute budget — the Pareto frontier in Module 05 is computed live, not drawn by hand.
- A subtle, *true* finding surfaces in Module 03: the model enforces agreement through **iterative joint refinement** (commit the confident tokens, then re-read them to resolve the rest) — exactly how production diffusion LMs fix up inconsistencies.

## The engine

A compact reverse-mode **tensor-autodiff** engine written for this page:

- Differentiable ops: `matmul`, `add`, `addBias`, `scale`, `transpose`, `gather` (embeddings), `rmsnorm`, row-`softmax`, `gelu`, causal mask, and masked cross-entropy.
- **Adam** with bias correction and an LR schedule.
- One shared `forward` powers both the **bidirectional** denoiser and a **causal** autoregressive opponent (just toggle the attention mask), so the arena compares like with like.
- Training is **chunked across animation frames** with a ~14 ms/frame budget, so the loss curve and live samples update while the UI stays responsive.

```
Stack:  single index.html · vanilla JS · Canvas 2D · dark UI · 0 dependencies
Model:  2-layer bidirectional Transformer · d=48 · masked (absorbing-state) discrete diffusion
Task:   a templated mini-language with subject–verb number agreement (vocab 25, length 6)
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

- Austin et al., *Structured Denoising Diffusion Models in Discrete State-Spaces (D3PM)* — 2021
- Lou, Meng & Ermon, *Discrete Diffusion Modeling by Estimating the Ratios of the Data Distribution (SEDD)* — 2023
- Sahoo et al., *Simple and Effective Masked Diffusion Language Models (MDLM)* — 2024
- Nie et al., *Large Language Diffusion Models (LLaDA)* — 2025
- Inception Labs, *Mercury: Ultra-Fast Language Models Based on Diffusion* — 2025

---

*Part of a daily web-app series. Built 2026-06-08. MIT License.*
