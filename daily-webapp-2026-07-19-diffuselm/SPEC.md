# SPEC — DiffuseLM Lab

**Date:** 2026-07-19
**One-liner:** An interactive laboratory for masked / absorbing-state diffusion language models, with a real
in-browser bidirectional denoiser you can watch turn noise into text.

## Idea discovery & selection

Surveyed the existing `github.com/middesurya` portfolio to avoid duplication. The profile is a series of
high-quality, dependency-free interactive **scientific "Labs"** already covering: Gaussian Splatting, Liquid
Neural Nets, the Free Energy Principle, **continuous** Flow Matching / MeanFlow, the Muon optimizer,
Memristors, Topological Data Analysis, Genetic Circuits, PINNs, Speculative Decoding, Hopfield Networks,
Spiking Nets, and Mechanistic Interpretability.

**Gap found:** nothing on **discrete / masked diffusion for language** — a distinct paradigm from the existing
continuous flow-matching lab (which operates on images/vectors). Diffusion LMs are one of the hottest
"out-of-the-box" LLM architecture directions of 2025–2026 (LLaDA, SEDD, block diffusion, Inception's Mercury),
heavily discussed on X and in the Bay Area AI scene, and completely absent from the portfolio.

### Scoring (Novelty×3, Feasibility×3, Wow×2, Learning×2, Utility×1)

| Idea | Nov | Feas | Wow | Learn | Util | Weighted |
|------|-----|------|-----|-------|------|----------|
| **Diffusion LM Lab** | 5 | 4 | 5 | 5 | 3 | **58** |
| GRPO / RL-reasoning lab | 4 | 3 | 4 | 5 | 3 | 48 |
| Mixture-of-Experts router lab | 4 | 4 | 3 | 4 | 3 | 47 |
| Mamba / SSM selective-scan lab | 3 | 3 | 3 | 4 | 2 | 38 |

Winner: **Diffusion LM Lab** — highest novelty within the portfolio, high wow (you literally watch text
condense out of mask in parallel), high learning value, and fully feasible as a client-side toy with a real
statistical denoiser.

## Scope

Single-file static HTML app, zero dependencies, six modules:

0. **Overview** — paradigm shift table + absorbing-state math.
1. **Forward Corruption** — q(xₜ|x₀) with 4 noise schedules; survival curve α(t).
2. **Reverse Denoising** — confidence-first / random / left-to-right parallel unmasking with live confidence
   bars, step log, avg log-prob, NFE counter; optional seed prompt as anchors.
3. **AR vs Diffusion** — animated race, forward-pass counters, speed-up bars.
4. **Sampling Lab** — quality-vs-NFE sweep across N with an AR reference line.
5. **Any-Order Infilling** — user template with `_` gaps; bidirectional fill vs causal AR fill.

## Engine requirements

- Real bidirectional trigram denoiser (forward + backward stats, stupid-backoff) over an embedded AI/ML corpus.
- Sentence boundaries as context; geometric-mean of both directions; repetition penalty.
- Deterministic reproducibility via seeded RNG.
- Every module computes live — no precomputed/faked outputs.

## Non-goals

- Not a neural network; not fluent prose generation. It demonstrates the *algorithm*, honestly labelled as a toy.
- No build step, no server, no external assets.
