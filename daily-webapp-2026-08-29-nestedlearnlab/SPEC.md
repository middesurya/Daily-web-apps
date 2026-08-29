# SPEC — NestedLearnLab

## Idea selection (2026-08-29)

Surveyed the existing `middesurya/daily-webapp-*` corpus (80+ builds): a deep run of in-browser ML "Labs" — Mamba/SSM, DeltaNet, Muon, Free Transformer, Diffusion LM, Circuit Tracing, KAN, TTT, JEPA/World Models, Grokking, CTM, TRM, and more. To stay novel I needed a **fresh, trending, uncovered** topic.

**Chosen:** *Nested Learning* & the *Hope* architecture (Google Research, Ali Behrouz et al., NeurIPS 2025). It is a genuine 2025–2026 breakthrough trending on X and in Bay-Area AI circles, and **no existing repo touches nested learning, Hope, Titans, the Continuum Memory System, or continual-learning-via-update-frequencies**. It also connects to — without duplicating — the author's prior TTT / DeltaNet / Mamba labs, giving returning visitors a natural next step.

### Scoring
| Criterion | Weight | Score (1-5) | Note |
|-----------|-------:|:-----------:|------|
| Novelty | ×3 | 5 | New paradigm; uncovered by the corpus |
| Feasibility | ×3 | 4 | Real but small models train fast in-browser |
| Wow factor | ×2 | 5 | Test-time memorization + forgetting cure are visceral |
| Learning value | ×2 | 5 | Teaches an idea most people have only read headlines about |
| Utility | ×1 | 4 | A genuine interactive explainer / teaching tool |

## Scope

Single static `index.html`, zero dependencies. From-scratch Float64 reverse-mode autodiff, gradient-checked on load. Six modules (see README). Cooperative non-blocking trainers. Canvas-2D visualizations (line charts, heatmaps, memory strips). Dark scientific theme, sidebar navigation.

## Non-goals

- No server, no build step, no external libraries or fonts.
- Not a faithful re-implementation of Hope at scale — it is a *mechanism-faithful* interactive teaching lab: small models, honest qualitative results, no fabricated numbers.

## Acceptance criteria

- [x] Autodiff gradient check < 1e-4 on load (achieved ~1e-7).
- [x] All six modules run with zero console errors (verified headless Chromium).
- [x] Continual-learning module shows a real forgetting gap (SGD ~44% vs CMS/EWC ~2%).
- [x] Arena shows correct, differentiated ordering (Attention ≈ Hope > DeltaNet > Mamba on long context).
- [x] Responsive, no horizontal body scroll; works from a `file://` open.
