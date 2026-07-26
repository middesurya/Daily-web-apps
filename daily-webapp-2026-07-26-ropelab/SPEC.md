# SPEC — RoPELab

**Date:** 2026-07-26
**One-liner:** Interactive Rotary Position Embeddings & long-context extrapolation laboratory — real RoPE math (rotations, attention decay, PI/NTK/YaRN frequency remaps) computed live in the browser.

## Discovery & selection

**Trend signals (X / Bay Area AI, late July 2026):** the long-context/memory race is the dominant
thread — Anthropic's *Gated Linear Recurrences* (linear-time recurrence, ~60% less memory at 100k+
tokens), DeepMind's Hassabis "Framework for Frontier AI" essay, and the general push of context
windows past a million tokens. Context-length extension of RoPE models (PI, NTK-aware, YaRN) is the
practical, high-signal, still-underexplained substrate beneath that trend.

**Novelty check against the existing portfolio (~80 prior daily-webapp "labs"):** the corpus already
covers interpretability/circuit-tracing, optimizers (Muon), SSMs/Mamba, diffusion LMs, mean-flow,
quantization (BitNet), reasoning/test-time-compute, world models, KANs, and dozens more. **Nothing
covers positional encodings, RoPE, or long-context extrapolation.** This is a genuinely new, narrow
niche in the series — not a re-skin of any prior build.

### Scoring (vs. the daily rubric)

| Criterion | Weight | Score /5 | Note |
|-----------|--------|----------|------|
| Novelty | 3× | 5 | No prior RoPE / positional-encoding / context-extension lab in the portfolio. |
| Feasibility | 3× | 5 | RoPE math is closed-form and cheap; runs live with zero deps. |
| Wow factor | 2× | 4 | Spinning frequency dials + the extrapolation cliff + 2D coverage maps. |
| Learning value | 2× | 5 | Teaches the exact PI/NTK/YaRN trade-off every long-context practitioner hits. |
| Utility | 1× | 4 | A genuine intuition-builder / teaching tool for a real, current problem. |

## Scope (6 modules)

1. **Rotation** — d/2 rotary dials animating with token position; base & head-dim controls.
2. **Spectrum** — `base^(-2i/d)` wavelength comb, with the "λ > L never completes a cycle" set highlighted.
3. **Decay** — real averaged `q·k` vs relative distance; RoPE vs NoPE vs ALiBi; re-rollable seeded randomness.
4. **The Cliff** — trained-arc coverage vs position; the drop at `m = L`; base as an honest trade-off knob.
5. **Extension Lab** — PI / NTK / YaRN: effective wavelength comb, stability recovery curve, local-detail cost, YaRN softmax temperature.
6. **Side-by-side** — 2D coverage heatmaps over a causal attention triangle at an extended length.

## Non-goals

- No training of an actual transformer (out of scope for a single static file; the coverage metric is an explicit, documented proxy).
- No external datasets or API calls.

## Tech

Single `index.html`: vanilla JS + Canvas 2D, seeded Mulberry32 RNG, hash router, keyboard nav.
`vercel.json = {"cleanUrls": true}`. MIT.

## Definition of done

- All 8 script blocks parse (`new Function`), headless Playwright smoke test passes with zero console/page errors across all 6 views + slider sweeps + method toggles.
- The published trade-off story is reproduced numerically: PI 100% stability / 8× local stretch; NTK ~91% / 1× local; YaRN 100% / 1×; None ~70%.
- Docs (README, SPEC, BUILD_REPORT), LICENSE, committed & pushed; standalone repo + Vercel deploy attempted.
