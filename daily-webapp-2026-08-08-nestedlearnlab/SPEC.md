# NestedLearnLab — Interactive Nested Learning & Continuum Memory Laboratory

**Build date:** 2026-08-08
**Topic:** Nested Learning + the HOPE architecture (Behrouz, Razaviyayn, Zhong, Mirrokni — Google Research, NeurIPS 2025, arXiv:2512.24695)

## Why this topic

Nested Learning is one of the most-discussed AI architecture papers of late 2025 / early 2026 (trending on X, Bay Area AI circles). It reframes a deep network as a *set of nested optimization problems*, each with its own **update frequency (clock rate)** and its own **associative memory**. From this lens:

- **Optimizers are associative memories** that compress gradient history (SGD-momentum, Adam are special cases).
- A **Continuum Memory System (CMS)** generalizes short/long-term memory into a spectrum of memory banks updating at different frequencies.
- **Self-modifying** sequence models learn their own update rule.
- **HOPE** = self-modifying model + CMS → strong continual learning, resists catastrophic forgetting.

Not covered by any existing repo on the profile (checked all 100). Fresh, scientific, narrow niche, highly visual — perfect for an in-browser lab where every claim is *computed live*, not faked.

## Modules (all real, in-browser computation — no external libs, no fetch)

1. **Optimizers = Memory** — minimize a real 2D loss surface; GD vs Momentum vs Adam vs a deep-memory optimizer, each shown as an associative memory of past gradients. Live contour + trajectory + memory-state bars.
2. **Continuum Memory** — a real multi-timescale signal fed through k leaky memory banks at update periods C₁<C₂<…; online least-squares readout reconstructs the signal. Ablate fast/slow banks to see detail vs. long-term structure.
3. **Forgetting Arena** *(centerpiece)* — a real MLP (manual backprop) trained sequentially on Task A then Task B. Standard SGD forgets A; the nested/continuum consolidation retains it. Live accuracy-on-A / accuracy-on-B curves + decision boundaries.
4. **Self-Modifying Memory** — a fast-weight delta-rule model writes key→value associations *at test time* (modifies itself); recall accuracy rises as context streams. Live fast-weight heatmap.
5. **Nested Clocks** — model as nested optimization at multiple frequencies; animated clock spectrum + a real mini-experiment comparing uniform-frequency vs frequency-spectrum updates on retention.
6. **HOPE Benchmark** — fixed-weight baseline vs HOPE-style (self-modifying + CMS) on a long-context associative-recall benchmark; retention-vs-distance curve + paper explainer/citation.

## Tech
Single static site: `index.html` + `css/styles.css` + `js/core.js` (RNG, linalg, MLP+backprop, canvas plotting) + `js/m1..m6.js`. Loaded via `<script src>` (no fetch, no catch-all rewrites). `vercel.json` = `{"cleanUrls": true}`. MIT license.
