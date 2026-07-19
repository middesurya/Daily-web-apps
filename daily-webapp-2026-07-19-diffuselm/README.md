# DiffuseLM Lab — Diffusion Language Models Laboratory

**Watch text emerge from noise, in parallel.** An interactive, dependency-free laboratory for
**masked / absorbing-state diffusion language models** (LLaDA, SEDD, D3PM, MaskGIT, block diffusion,
Inception Labs' *Mercury*) — the frontier direction that's replacing strictly left-to-right generation
with parallel, any-order, bidirectional decoding.

Everything runs client-side with a **real** (toy) bidirectional n-gram denoiser. No frameworks, no
network calls, no fake animations — every token you see appear is genuinely predicted from its context.

> Part of the [`daily-webapp`](https://github.com/middesurya) series. Built with Claude Code.

---

## Why diffusion language models?

Autoregressive LLMs write one token at a time, strictly left-to-right — *L* forward passes for *L* tokens.
Diffusion LMs start from a **fully masked** sequence and iteratively **denoise every position in parallel**,
committing the most confident tokens first. The consequences are large and are exactly what's trending
across X and the Bay Area AI scene in 2025–2026:

| | Autoregressive | Diffusion LM |
|---|---|---|
| Generation order | left → right, fixed | **any order**, adaptive |
| Context per token | left only (causal) | **bidirectional** |
| Tokens per pass | 1 | **many, in parallel** |
| Passes for *L* tokens | *L* | **N ≪ L** |
| Native infilling | hard | **built-in** |
| Self-correction | none | **remasking** |

Inception's Mercury reports 1000+ tok/s by turning latency from *O(L)* sequential steps into *O(N)*.
The open question this lab lets you feel: **can you push N low without losing quality?**

## The six experiments

| # | Module | What you do |
|---|--------|-------------|
| 00 | **Overview** | The paradigm shift, the math (absorbing-state forward/reverse + masked cross-entropy loss). |
| 01 | **Forward Corruption** | Drag the noise level *t*; watch a clean sentence dissolve to `[MASK]` under linear / cosine / geometric / sqrt schedules. See the survival curve α(t). |
| 02 | **Reverse Denoising** | The headline act. Step or play the reverse process and watch a coherent sentence crystallize out of pure mask, most-confident-first, with live confidence bars and a step log. |
| 03 | **AR vs Diffusion** | Race a left-to-right decoder against a parallel diffusion decoder on the same target. Count the forward passes; see the ~L/N speed-up. |
| 04 | **Sampling Lab** | Sweep step count *N*, schedule, remasking strategy and temperature. Plot the quality-vs-compute (NFE) trade-off curve against an AR reference. |
| 05 | **Any-Order Infilling** | Write a template with gaps *anywhere* (`_`). The model fills them bidirectionally, then shows what a causal AR model produces from left context only — the difference is the whole point. |

## The engine (read `index.html`)

The denoiser `f_θ` is a **bidirectional trigram model with stupid-backoff**, estimated from an embedded
AI/ML corpus. It is a genuine denoiser, not a lookup:

- **Forward** `P(w | w₋₂, w₋₁)` and **backward** `P(w | w₊₁, w₊₂)` trigram statistics with bigram/unigram backoff.
- A masked slot is scored using **whichever neighbours are known** — sentence boundaries (BOS/EOS) count as
  context, so text grows coherently from the ends inward. When both sides are known, the two directions are
  combined as a geometric mean. A mild **repetition penalty** discourages the degenerate collapse of naive
  parallel decoding.
- **Reverse sampler**: at each of *N* steps, score every masked position in one pass, then commit tokens by
  **confidence-first** (MaskGIT / LLaDA), **left-to-right**, or **random** order, following a cosine unmasking
  schedule down to zero masks.
- **Quality proxy** = average bidirectional log-probability per token of the finished text.

All ~230 lines of vanilla JS live in a single `index.html`. Open it and read the model.

## Run locally

It's a single static file — just open it:

```bash
open index.html          # macOS
xdg-open index.html      # Linux
python3 -m http.server   # or serve the folder
```

## Tech

- Single-file static HTML + vanilla JS + `<canvas>`. **Zero dependencies.**
- Deterministic RNG (mulberry32) so every run is reproducible per seed.
- Deployed on Vercel with `{"cleanUrls": true}`.

## Caveats

This is an **educational toy model**. The n-gram denoiser demonstrates the *mechanics* of masked diffusion
decoding (parallelism, bidirectional context, confidence-ranked unmasking, the quality/compute trade-off) but
it is not a neural language model and its samples are corpus-fragment collages, not fluent prose. The point
is to make the *algorithm* tangible and honest — everything computes live from real statistics.

## References

- Austin et al., *Structured Denoising Diffusion Models in Discrete State-Spaces* (D3PM)
- Lou, Meng & Ermon, *Discrete Diffusion Modeling by Estimating the Ratios of the Data Distribution* (SEDD)
- Nie et al., *Large Language Diffusion Models* (LLaDA)
- Chang et al., *MaskGIT: Masked Generative Image Transformer*
- Arriola et al., *Block Diffusion* · Inception Labs, *Mercury*

## License

MIT © Surya Midde
