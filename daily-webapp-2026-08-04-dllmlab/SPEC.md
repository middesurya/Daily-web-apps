# SPEC — dLLMLab (Diffusion Language Model Laboratory)

**Date:** 2026-08-04 · **Type:** interactive ML research lab · single self-contained HTML, zero dependencies

## Idea selection

Scraped current AI trends (X / Bay-Area AI, Aug 2026). The dominant fresh thread: **diffusion language
models (dLLMs)** — Inception Labs' **Mercury 2** (1000+ tok/s, 5× faster than frontier AR models),
**LLaDA 2**, and a wave of 2026 arXiv work on parallel/remasking decoding. A Bay-Area company, hot on X,
scientifically deep, and highly visual (masked → unmasked denoising).

**Checked against the 107 existing repos on github.com/middesurya to avoid duplication.** The profile has
flow-matching / mean-flow (continuous & image generation) and *differential attention*, but **no masked /
discrete diffusion model for text**. Confirmed a genuinely new, narrower niche.

### Scoring (Novelty×3, Feasibility×3, Wow×2, Learning×2, Utility×1)
- Novelty: 5 — first text-diffusion lab in the profile; trending, not yet commoditized.
- Feasibility: 4 — needs a real from-scratch autograd + transformer + samplers in vanilla JS.
- Wow: 5 — watch a sentence assemble itself from noise; live confidence-ordered reveal.
- Learning: 5 — teaches the core dLLM tradeoff (steps ↔ joint-constraint quality) with a real experiment.
- Utility: 3 — an educational instrument; reusable autograd.

## Scope

A real **masked (absorbing-state) diffusion LM** trained in-browser, with 6 modules:
1. Forward corruption (noising) · 2. Live training · 3. Denoising theater · 4. Steps↔quality experiment ·
5. Parallel-vs-sequential arena · 6. Block / semi-AR diffusion.

## Architecture

- `engine.js` — reverse-mode autograd (matmul, layerNorm, multi-head bidirectional attention, GELU,
  masked CE), Adam, warmup+cosine LR. Numerically gradient-checked.
- `app-core.js` — synthetic constrained grammar (adjective concord + distinct nouns), batched MDLM/LLaDA
  trainer, diffusion samplers (parallel / block / sequential; confidence / random / left remasking),
  sweep & arena experiments.
- `worker-glue.js` — runs the trainer in a Web Worker in interruptible chunks; serves gen/sweep/arena.
- `index.template.html` + `build.js` — inline everything into one `index.html`.

## Success criteria (all met)

- [x] Gradient check < 1e-6 relative error.
- [x] Trains to ~85–90% grammatical validity in-browser in ~40 s.
- [x] Clean monotonic **steps↔quality** curve (T=1 ~16% → T=8 ~89%).
- [x] Parallel decoding shows measurable NFE speedup vs sequential.
- [x] Zero runtime errors (verified via headless Chromium).
- [x] Single file, no dependencies, no network.
