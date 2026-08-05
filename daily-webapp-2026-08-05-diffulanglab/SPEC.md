# SPEC — DiffuLangLab

**Masked Diffusion Language Model Laboratory** — train a real bidirectional diffusion
LM in the browser and watch text generate in parallel, any-order.

## Why this idea (selection)

Scraped/assessed 2026 AI trends across X, Hacker News and arXiv. **Diffusion language
models (dLLMs)** are one of the year's defining Bay-Area shifts — LLaDA 2, Inception's
Mercury 2, Google's Gemini Diffusion and NVIDIA's diffusion Nemotron reaching
1,000+ tokens/sec via parallel decoding — yet the topic is **absent** from the existing
100-repo `daily-webapp` portfolio (which deeply covers Mamba/SSM, flow matching, MoE,
speculative decoding, KANs, etc., but not text diffusion).

Scoring (weighted): Novelty 3× — new niche, not in portfolio. Feasibility 3× — the
masked-diffusion objective + bidirectional Transformer is small enough to train live.
Wow 2× — you literally watch a sentence assemble out of order. Learning value 2× — the
speed/quality frontier is the crux of current research. Utility 1× — a genuine teaching
tool. **Verdict: build.**

## What it is

A single-page, dependency-free app with a from-scratch reverse-mode autograd engine
(gradient-checked) training a ~40k-parameter bidirectional Transformer mask-predictor on
a procedurally-generated toy grammar, plus interactive sampling/analysis.

## Modules

0. **Overview** — the absorbing-state recipe, masking-schedule chart, 2026 landscape.
1. **Forward Corruption** — mask a sentence at any noise level t; linear/cosine schedule; full t=0→1 trajectory.
2. **Train the Predictor** — real Adam training with live loss, masked accuracy, sample grammaticality, and generated samples. Configurable L / d_model / heads / batch / lr and 1/t ELBO weighting.
3. **Parallel Denoising** — confidence-ordered generation from all-`[MASK]`; animated reveal, per-position commit-confidence, reveal order.
4. **Diffusion vs Sequential** — same model, sequential (8 passes) vs parallel diffusion (K passes) race; forward-pass count and speedup.
5. **Any-Order Infilling** — clamp arbitrary slots, fill the rest bidirectionally (impossible for left-to-right AR).
6. **Decoding Lab** — sweep steps / temperature / strategy; chart joint coherence (exact-template %) vs per-token validity — the parallel-decoding frontier.

## Tech

Pure HTML/CSS/JS, no runtime dependencies. Engine: 2D-tensor autograd (matmul, layernorm,
softmax, gelu, attention, cross-entropy), multi-head **bidirectional** self-attention
(no causal mask — the defining difference from AR), Adam + gradient clipping, masked
cross-entropy across random noise levels.

## Success criteria (all met)

- Gradient check passes (< 1e-9 error). ✓
- Loss falls (~2.3 → ~1.5) and sample grammaticality rises to ~95–100% within ~150 steps. ✓
- Generation is legible and clearly non-left-to-right. ✓
- Decoding sweep reproduces the known result: K=1 joint coherence ≪ per-token validity, closing as K grows. ✓
- Zero console/runtime errors in headless Chromium across all tabs. ✓
