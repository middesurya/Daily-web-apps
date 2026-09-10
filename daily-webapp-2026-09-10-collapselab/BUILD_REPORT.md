# BUILD REPORT — CollapseLab

**Date:** 2026-09-10
**Slug:** `daily-webapp-2026-09-10-collapselab`
**Type:** Interactive scientific laboratory (single-file static HTML, zero dependencies)

## 1. Discovery

Scanned X / Hacker News / arXiv / Bay Area AI trends (Sep 2026). Dominant systemic theme: **the data barrel is empty** — the web is saturating with AI-generated content, models train on prior models' output, and *model collapse* (Shumailov et al., Nature 2024) is the argument everyone reaches for. Cross-checked against the existing 70-repo `daily-webapp` portfolio (attention variants, SSMs/Mamba, MoE, optimizers, test-time compute/training/regression, diffusion LMs, mech-interp, RL/alignment, CTM, Free/Differential Transformer, Nested Learning, …).

**Gap found:** nothing in the portfolio covers *generational / recursive training dynamics* or *data provenance*. Distinct topic, high novelty, trending, and demonstrable fully client-side.

## 2. Selection (weighted score)

| Criterion | Weight | Note |
|---|---|---|
| Novelty | 3× | No overlap with any existing lab. |
| Feasibility | 3× | 1-D GMM + iterated fit→sample→refit; pure JS. |
| Wow | 2× | You watch tails vanish and a distribution shrink to a spike live; one switch stops it. |
| Learning | 2× | Early/late collapse, 3 error sources, accumulate-vs-replace, mixing threshold, ecosystem view. |
| Utility | 1× | Directly informs synthetic-data pipeline & provenance decisions. |

Selected: **CollapseLab**.

## 3. Build

- Engine: Mulberry32 RNG, Box–Muller normals, 1-D Gaussian-mixture **EM** (from scratch), GMM sampling/density, grid-KL, quantile-Wasserstein-1, tail-mass, effective-mode counting.
- Recursion engines: `runChain` (GMM, replace/accumulate, real-fraction mixing, approximation drift) and `runGaussianChain` (the canonical single-Gaussian collapse for Module 02).
- UI: tabbed 6-module SPA, hand-drawn canvas density/series plots, live stats, house dark theme; responsive down to phone width.

## 4. Verification (offline, gated before ship)

Ran the engine headless in Node and the full app in headless Chromium (Playwright):

```
truth density integral = 1.000
REPLACE  gen0 KL 0.078 -> gen30 KL 0.490   (rises 6.3×, std 3.36→2.90)   ✓ collapse
ACCUM    gen0 KL 0.078 -> gen30 KL 0.057   (bounded, < replace)          ✓ curse broken
MIX KL by φ[0,.1,.2,.5,1] = 0.490, 0.135, 0.074, 0.050, 0.040           ✓ monotone knee
Gaussian ensemble mean std decays for N=30/50/200                        ✓ (1−1/N)ᵗ law
Headless browser: 6 tabs, 14 canvases rendered, 0 console/page errors    ✓
```

**Bug caught & fixed during verification:** Module 02 originally reused the multimodal-truth `runChain` with K=1 to illustrate the collapsing-Gaussian a.s.→0 result — but with a multimodal truth, K=1 is dominated by *expressivity* error and the variance actually **drifted upward**, contradicting the cited theorem. Replaced with a dedicated single-Gaussian recursion (`runGaussianChain`) that faithfully reproduces 𝔼[σ²ₜ₊₁]=(1−1/N)σ²ₜ; verified the ensemble mean now decays for all N. Also normalized Module 01's trajectory chart (σ⁄σ₀) so the KL signal isn't visually squashed, and made Module 02's snapshot pick the most-collapsed chain so "→ spike" reads cleanly.

## 5. Patterns & pitfalls (for CLAUDE.md)

- **Match the phenomenon to the model.** When reproducing a theorem, the toy setup must satisfy the theorem's assumptions. A multimodal ground truth silently breaks the single-Gaussian collapse law — always sanity-check the *direction* of the effect in Node before trusting the visualization.
- **Co-plotted metrics need commensurate scales.** Plotting σ (~3) next to KL (~0.1) on one linear axis hides the important signal; normalize or split.
- **Pick representative samples for pedagogy.** A martingale's individual chain can wander non-monotonically; select the illustrative chain (most collapsed) rather than chain 0.
- Verified the full app in headless Chromium at `/opt/pw-browsers/chromium-1194` via the global Playwright at `/opt/node22/lib/node_modules/playwright` (no `playwright install` needed).
- Zero-dependency single-file HTML + `{"cleanUrls": true}` remains the right stack for these labs.
