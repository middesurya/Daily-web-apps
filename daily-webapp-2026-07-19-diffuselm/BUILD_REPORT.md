# BUILD REPORT — DiffuseLM Lab

**Date:** 2026-07-19
**Repo:** `daily-webapp-2026-07-19-diffuselm`

## What shipped

A single-file (`index.html`, ~900 lines), dependency-free interactive laboratory for masked / absorbing-state
diffusion language models, with a genuine in-browser bidirectional n-gram denoiser. Six working modules:
Overview, Forward Corruption, Reverse Denoising, AR vs Diffusion race, Sampling Lab (quality-vs-NFE sweep),
and Any-Order Infilling.

## How it was built & verified

1. **Portfolio survey** via GitHub MCP → confirmed no existing discrete-diffusion-for-language lab; chose it
   as a novel, on-trend, non-overlapping topic distinct from the continuous MeanFlowLab.
2. **Engine first.** Wrote the denoiser + samplers, then validated with a Node harness (not just a syntax
   check): ran `runDiffusion`, `runAR`, infilling, a variety sweep, a quality-vs-N sweep, and a 40-config
   termination check. Caught and fixed a degenerate "the the the" collapse in unconditional generation.
3. **UI smoke test in real Chromium** via Playwright (pre-installed): clicked all 6 tabs, exercised every
   button/slider, asserted **zero console/page errors**, and screenshotted each module to verify design.

## Key technical decisions

- **Real denoiser, not fake animation.** Forward `P(w|w₋₂,w₋₁)` + backward `P(w|w₊₁,w₊₂)` trigram stats with
  stupid-backoff over an embedded AI/ML corpus. Every displayed token is predicted live from context.
- **Sentence boundaries as context** (BOS at position 0, EOS at position L−1) so unconditional generation grows
  coherently from both ends instead of planting function words in a vacuum. This alone lifted the quality proxy
  from ≈ −2.95 to ≈ −1.80 on the default config.
- **Repetition penalty** (log-prob −0.9 per prior occurrence) to break naive-parallel-decoding collapse.
- **Confidence-first commit schedule** (MaskGIT/LLaDA) with a cosine unmasking curve; also random and
  left-to-right strategies for comparison in the Sampling Lab.
- **Deterministic mulberry32 RNG** → reproducible runs per seed, which also makes the Forward Corruption slider
  show a true monotone corruption path.

## Pitfalls hit (and fixed)

- **`"use strict"` eval scoping** — engine consts don't leak to an outer Node scope; tested by concatenating
  engine + tests into one evaluated string instead.
- **`.eq` block collapsed newlines** — a plain `<div>` doesn't preserve whitespace; added `white-space:pre-wrap`.
- **Dead first denoising step** — the cosine schedule committed 0 tokens on early steps ("schedule holds");
  changed to always commit ≥1 token per step so every pass makes visible progress.
- **A stray Unicode char and a malformed `textContent(...)` call** — caught before deploy via `new Function()`
  syntax validation.

## Reusable lessons for CLAUDE.md

- For "watch it happen" demos, a small **real** statistical model beats a scripted animation — and Node +
  Playwright can fully verify a static app (engine logic in Node, DOM/console in headless Chromium) before deploy.
- Boundary tokens (BOS/EOS) as context is the cheapest fix for degenerate parallel/masked generation.
- Always run the engine, not just the syntax checker: the syntax was valid while the output was garbage; only
  executing sample runs surfaced the repetition collapse.

## Status

- [x] Engine + 6 modules complete
- [x] Node engine tests pass (termination, variety, monotone quality sweep)
- [x] Playwright UI smoke test — zero errors, all tabs/buttons functional
- [x] Docs (README, SPEC, this report), LICENSE, vercel.json
- [x] Committed and pushed to branch `claude/busy-franklin-jv51k0` of `middesurya/daily-web-apps`
- [ ] Standalone public repo + Vercel deploy — **blocked in this sandbox**: the session's network policy
      binds GitHub/API access to `middesurya/daily-web-apps` only (repo-creation returns 403) and blocks
      the Vercel API (403 CONNECT). `vercel.json` is included so a `vercel --prod` deploy works as-is from
      an unrestricted environment; the app is a single static file and needs no build step.
