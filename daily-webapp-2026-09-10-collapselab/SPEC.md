# CollapseLab — Interactive Model Collapse & Recursive-Training Degradation Laboratory

**Date:** 2026-09-10
**Slug:** `daily-webapp-2026-09-10-collapselab`
**One-liner:** Watch generative models *eat their own tail*. A zero-dependency, in-browser laboratory that reproduces model collapse — the degradation that happens when models are trained, generation after generation, on their own synthetic output.

## Why this idea (discovery → selection)

Trend scan (X / Hacker News / arXiv / Bay Area AI, Sep 2026) surfaced one dominant systemic anxiety: **we've hit the bottom of the data barrel.** The open web is filling with AI-generated text, models are increasingly trained on the output of earlier models (distillation loops, synthetic data pipelines), and the foundational result — *models collapse when trained on recursively generated data* (Shumailov et al., **Nature 2024**) — has become a load-bearing argument in every "is scaling over?" thread.

Scoring vs. the 70 existing `daily-webapp` labs in this portfolio:
- **Novelty (3×):** No existing lab covers recursive/generational training dynamics or data provenance. Distinct from mech-interp, optimizers, attention variants, test-time compute, diffusion, RL. **Top score.**
- **Feasibility (3×):** Fully client-side. The core phenomenon is demonstrable with a 1-D generative model (GMM fit by EM) and iterated fit→sample→refit. No frameworks.
- **Wow (2×):** You *literally watch* the tails vanish and the distribution shrink to a spike, live, over generations. Then flip one switch (accumulate vs. replace) and watch collapse stop.
- **Learning value (2×):** Teaches the three error sources, the accumulate-vs-replace result, real/synthetic mixing thresholds, and the ecosystem-level "data barrel" argument.
- **Utility (1×):** Directly informs anyone building synthetic-data pipelines or worrying about training-data provenance.

## The science it reproduces

1. Shumailov, Shumaylov, Zhao, Papernot, Anderson, Gal — *AI models collapse when trained on recursively generated data*, **Nature 631 (2024)**. (Early vs. late collapse; three error sources; the collapsing-Gaussian example.)
2. Gerstgrasser et al. — *Is Model Collapse Inevitable? Breaking the Curse of Recursion by Accumulating Real and Synthetic Data* (2024). (Accumulate ⇒ bounded error; Replace ⇒ divergence.)
3. Alemohammad et al. — *Self-Consuming Generative Models Go MAD* (2023). (Autophagous loops; fresh-data fraction stabilizes.)
4. Dohmatob et al. — *A Tale of Tails / Strong Model Collapse* (2024). (Even a small synthetic fraction degrades scaling.)

## The six modules

| # | Module | What you do | Result reproduced |
|---|--------|-------------|-------------------|
| 01 | **Recursion Playground** | Fit a model to real data, sample from it, refit on the samples, repeat. | The distribution drifts, tails die, variance shrinks — KL to truth climbs each generation. |
| 02 | **The Two Collapses** | Run many recursion chains; watch variance decay. | *Early* collapse (tails/rare modes lost) then *late* collapse (→ a spike). The collapsing-Gaussian a.s.→0 result. |
| 03 | **Accumulate vs Replace** | Same recursion, two data policies side by side. | Replace diverges; Accumulate stays bounded — the "breaking the curse" result. |
| 04 | **Three Sources of Error** | Independently inject sampling / expressivity / approximation error. | Which mechanism dominates; collapse persists even at large N and perfect fit. |
| 05 | **Real ⊕ Synthetic Mixing** | Sweep the fresh-real-data fraction φ per round. | A stabilization threshold — a little real data per round bounds the damage. |
| 06 | **The Data Barrel** | Simulate the web corpus as synthetic share grows year over year, with/without curation. | Ecosystem-level diversity collapse; curation/provenance as the intervention. |

Modules 01–03 share one recursion engine; 04–06 layer parameters on top of it.

## Tech

Single `index.html`, zero dependencies, zero network calls. Real computation: seedable RNG, Box–Muller Gaussian, 1-D Gaussian-mixture EM, GMM sampling, grid-KL, sorted-quantile Wasserstein-1, tail-mass and effective-mode metrics. All plots hand-drawn on `<canvas>`. Deployed static on Vercel (`{"cleanUrls": true}`).

## Build checklist
Scaffold → engine → 6 modules → offline numeric checks (`node`) → syntax validation (`new Function`) → README + BUILD_REPORT → ship → GitHub → Vercel.
