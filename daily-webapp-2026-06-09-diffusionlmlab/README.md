# DiffuseLM — Diffusion Language Models Laboratory

> An interactive, zero-dependency laboratory for **diffusion language models (dLLMs)** — the non-autoregressive frontier behind Inception's *Mercury*, Google's *Gemini Diffusion*, *LLaDA*, *Block Diffusion* and MIT's *ELF*. A real **bidirectional masked-diffusion transformer trains live in your browser** on a hand-written tensor-autodiff engine, and you watch it generate text by *denoising*. No frameworks, no WebGL, no network calls.

Almost every language model you have used writes **left to right**, one token at a time, never revising. Diffusion LMs throw that out: they generate **every token in parallel, in any order**, refining a whole canvas of text over a handful of denoising steps — free to overwrite anything they wrote a moment ago. In 2025–26 this became the hottest non-autoregressive direction in the field, with commercial dLLMs (Mercury, Gemini Diffusion) claiming order-of-magnitude throughput gains over autoregressive decoding.

This lab rebuilds the core mechanism from scratch, small enough that every step stays legible.

**Live:** open `index.html` — that's the whole app.

---

## The six modules

A curriculum from the corruption process up to a live head-to-head against an autoregressive model.

| # | Module | What you do | The idea it makes concrete |
|---|--------|-------------|----------------------------|
| 00 | **Overview** | — | AR vs diffusion in one animated picture |
| 01 | **The Forward Process** | Drag the noise level `t`; watch tokens decay into `◼` [MASK] | Absorbing-state discrete diffusion (D3PM / MDLM): masking is monotone information destruction |
| 02 | **Train the Denoiser** | Live-train a 2-layer **bidirectional** transformer on masked-token prediction | The diffusion objective is masked cross-entropy = a weighted variational bound; watch loss fall and held-out denoising accuracy rise |
| 03 | **Parallel Generation** | Start from all-`◼` and reveal tokens in confidence order over `K` steps | The signature dLLM result: **quality scales with the number of denoising steps** |
| 04 | **Self-Correction** | Remask the least-confident tokens and repredict them | The remasking trick (LLaDA-style) that turns a shaky ~79% draft into **≈99.5% valid** output |
| 05 | **Infilling & Editing** | Pin arbitrary tokens; the model fills the rest consistently with **both sides** | True any-order infilling — the bidirectional superpower an AR model structurally lacks |
| 06 | **Diffusion vs. AR** | Train a causal AR baseline; race them; run the infilling challenge | Parallel vs sequential decoding, and a task only the bidirectional model can do |

Modules 03–06 all reuse the one denoiser you train in 02.

---

## The language

To keep every mechanism legible, the lab works in a tiny but non-trivial **formal language**: **non-decreasing digit sequences** of length 10, e.g. `0 1 1 4 4 5 7 7 8 9`. Its grammar is a single **global constraint** — each symbol must be ≥ everything to its left — which is exactly the kind of long-range agreement that left-to-right sampling struggles to enforce and bidirectional denoising handles naturally. Crucially, every generation is **machine-checkable** (is it monotone?), so all the percentages in the app are *real measurements*, not vibes.

## Why it's more than a demo — verified results

Everything is real computation, validated offline (Node) before shipping and re-measurable live:

- **Quality scales with denoising steps.** Greedy/parallel decoding, no self-correction:
  `K=1 → ~11%`, `K=4 → ~60%`, `K=10 → ~79%` valid. The monotone climb is the discrete-diffusion analogue of the NFE-vs-quality curve in image diffusion.
- **Self-correction works.** `K=10` + 8 remask-and-repredict passes → **≈99.5% valid** — each pass is just one extra forward evaluation.
- **Infilling is the bidirectional win.** Completing a sequence with *both* ends pinned (`start=2`, `end=8`): **diffusion ≈92%** vs **AR ≈21%** — the AR model has no mechanism to aim at a pinned token to its right, so it can only get lucky.
- **The denoiser** reaches ~49% held-out accuracy when half the sequence is masked; the cap is *information-theoretic* (a masked token with no visible neighbours is genuinely ambiguous), which is precisely why generation needs multiple steps.

(Train the diffusion model at the default 900 steps to reproduce the ≈99.5% figure; fewer steps trade off accordingly.)

## The engine

A compact reverse-mode **tensor autodiff** engine written for this page:

- Differentiable ops: `linear`, batched `matmul`, `transpose`, `scale`, `add`, `softmax`, `gelu`, `layernorm`, `embedding`, causal mask, masked cross-entropy.
- **Adam** with bias correction; training **chunked across animation frames** so the UI never blocks.
- One transformer definition serves **both** decoders — a `causal` flag flips the bidirectional masked-diffusion model into a standard left-to-right autoregressive baseline for module 06.

```
Stack:  single index.html · vanilla JS · Canvas 2D · dark UI · 0 dependencies
Model:  2-layer transformer · d=32 · 4 heads · bidirectional (diffusion) or causal (AR)
Task:   non-decreasing digit sequences (length 10) — a global-constraint formal language
```

## Running

Open `index.html` in any modern browser, or deploy the folder to any static host (a `vercel.json` is included). Then: **02 → Train**, and explore 03–06.

---

*A daily web app. Topic: diffusion language models — the 2025–26 non-autoregressive frontier (Mercury, Gemini Diffusion, LLaDA, Block Diffusion, MIT ELF).*
