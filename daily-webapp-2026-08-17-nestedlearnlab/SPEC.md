# SPEC — NestedLearnLab

**Date:** 2026-08-17
**Type:** Interactive scientific laboratory (single-file, zero-dependency static web app)
**Topic:** Nested Learning & the HOPE architecture (Google Research, NeurIPS 2025, arXiv:2512.24695)

## Why this idea

Discovery scan (X / HN / arXiv trends, Aug 2026) surfaced "what comes after Transformers" as the dominant conversation, with **Nested Learning / HOPE** as the freshest, most-hyped entrant — a Google Research (Bay Area) paradigm that reframes architecture + optimization as nested associative-memory levels and directly targets continual learning / catastrophic forgetting.

Selection scoring (Novelty×3, Feasibility×3, Wow×2, Learning×2, Utility×1):
- **Novelty (5):** Not covered by any of the ~60 existing labs in the series. Distinct from (and a superset of) the existing TTT, Muon-optimizer, and Hopfield-memory labs — it *unifies* optimizers-as-memory + multi-timescale memory, which none of them do.
- **Feasibility (5):** Core mechanisms (delta-rule associative memory, EMA consolidation, RLS, softmax attention, multi-timescale EMA) are all small enough to compute live in a browser.
- **Wow (5):** The catastrophic-forgetting demo (continuum retains a task the single learner erases) is visceral and live.
- **Learning (5):** Teaches deep optimizers, associative memory, continual learning, the plasticity/stability dilemma.
- **Utility (3):** Educational; a reference reconstruction of a landmark 2025 paper.

## Constraints (from CLAUDE.md build lessons)

- Single `index.html`, all data/logic inline. No `fetch()`. No CDN/frameworks.
- `vercel.json` = `{"cleanUrls": true}` only.
- Validate JS with `new Function(script)` before commit. No dead code.
- Verify the *science*, not just that it renders — every numeric claim cross-checked in Node.

## Modules (6)

1. **Optimizers = Memory** — momentum as linear associative memory vs a deep (MLP) optimizer keyed on phase; reconstruct a structured gradient stream. Metric: MSE gain (deep beats momentum ~2×).
2. **Continuum Memory System** — K EMA memory blocks at staggered rates; least-squares read-out; reconstruct a multi-timescale signal. Metric: MSE vs single-rate (~10×+).
3. **Test-Time Memory** — bias-free linear delta-rule memory; surprise-gated writes, forgetting gate; live recall matrix. Metric: recall of stored keys vs capacity.
4. **Catastrophic Forgetting** — train A→B; fast learner vs fast+slow (EMA-consolidated) continuum; live per-task accuracy + decision surface. Metric: Task-A retention (continuum − single).
5. **Nested Levels · HOPE** — recall vs #nested optimization levels: 1 pass (LMS) → iterated → RLS. Metric: recall lift with depth (monotone).
6. **Recall Benchmark** — attention vs linear memory vs continuum on MQAR-style recall; recall-vs-pairs + O(n²) vs O(n) cost. Metric: crossover pair count.

## Tech

- Hand-written `Dense` (manual backprop, SGD/Adam, optional bias) + `MLP`.
- Seeded RNG (mulberry32) for reproducibility.
- Custom canvas plotting (line/area/points/heatmap), theme-aware dark UI.
- Verification: Playwright headless run of all 6 modules + standalone Node reproductions of Modules 3/4/5/6 math.

## Ship

GitHub: `middesurya/daily-webapp-2026-08-17-nestedlearnlab` (public, MIT, topics: daily-webapp, ai-built, claude-code). Vercel production deploy.
