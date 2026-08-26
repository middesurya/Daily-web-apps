# Daily Webapp Builds — patterns & memory

This repo collects autonomous **daily webapp** builds. Each build lives in its own
`daily-webapp-YYYY-MM-DD-<name>/` directory and is a self-contained, zero-dependency,
in-browser interactive ML/science **laboratory** (single `index.html`, trains real
models live, runs fully offline).

## House style (match this bar)

- **One file.** Everything — hand-written math engine, UI, Canvas 2D viz — in `index.html`. No frameworks, no CDNs, no `fetch()`, no WebGL.
- **Real computation.** Every number on screen comes from live math, not a scripted animation. Deterministic seeded RNG so results are reproducible.
- **Curriculum of ~6 modules**, each with controls that retrain the model on input, a canvas visualization, and a short "why it matters" note.
- **Dark, precise, mono-accented** aesthetic; sticky header with tabs; per-module accent that fits the topic.
- **Scientific honesty.** When a mechanism involves a genuine trade-off, show it; don't tune it away.

## Build workflow that works

1. **Engine-first.** Write the entire math engine as a Node-testable file; run a self-test that asserts convergence/separation for each module. Only then embed the *identical* code into `index.html`.
2. **Three-pass verify:** Node self-test → `new Function(script)` syntax check → headless Chromium (Playwright-core against `/opt/pw-browsers` chrome) clicking every tab + driving sliders, asserting **zero console errors**.
3. `vercel.json` = `{cleanUrls, security headers}` only — no catch-all rewrites for multi-file static.
4. Screenshots via Playwright to eyeball each module before shipping.

### Playwright in this environment
Chromium is pre-installed; do **not** `playwright install`. Use `playwright-core` and
`executablePath` = `find /opt/pw-browsers -name chrome -type f | head -1`, launch with
`--no-sandbox`.

## Pitfalls hit (and fixes)

- Adam-like optimizers on a quadratic need a step-scale multiplier to be both stable and competitive.
- For "what to remember" demos, contrast the smart memory against a *uniform write-everything* baseline — the drowning-in-the-mundane failure makes selectivity legible.
- Multi-timescale decomposition: use a **leaky-integrator (Laplacian) pyramid** with adjacent-band differencing for a clean diagonal, not chunked averaging.
- Self-modifying gates: base them on **surprise novelty** (fast EMA − slow EMA), not absolute surprise, or they saturate.
- Continual learning: a plain slow-EMA bank drifts to the new task; use **importance-anchored consolidation** (Fisher-like salience × distance to a slow anchor).

## Existing builds (DO NOT duplicate topics)

Profile: github.com/middesurya — ~28 labs. Already covered, among others: mechanistic
interpretability (SAEs, circuits, superposition), DeltaNet / Gated DeltaNet, Differential
Transformer, Continuous Thought Machine, Tiny Recursive Model, grokking, Energy-Based
Transformers, flow matching / MeanFlow, Muon, BitNet, circuit tracing, latent reasoning,
diffusion LMs, criticality/CA, hyperbolic & tropical geometry, geometric algebra /
equivariance, emergent communication, JEPA/world models, test-time training, Gaussian
splatting, assembly theory, AI alignment / reward hacking, protein LMs, memristive
neuromorphic, thermodynamics of training, KAN.

- `daily-webapp-2026-05-31-mechinterplab` — mechanistic interpretability (superposition, SAEs, induction heads, causal tracing, attribution, steering).
- `daily-webapp-2026-08-26-nestedlab` — **Nested Learning / Titans / HOPE / Continuum Memory** (associative-memory kernel, optimizers-as-memory, surprise, multi-timescale continuum, self-modification, continual learning).

When picking a new topic: prefer fresh, trending (X / Bay-Area AI), narrow niches that
open a *new* cluster rather than re-covering the ones above.
