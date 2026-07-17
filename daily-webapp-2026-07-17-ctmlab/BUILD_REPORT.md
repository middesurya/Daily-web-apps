# Build Report — 2026-07-17 — CTMLab

## Idea selection

**Discover.** Surveyed what's trending in ML on X / HN / research feeds for mid-July 2026: mechanistic interpretability (MIT TR 2026 breakthrough), selective activation sparsity, modern Hopfield / associative memory, and Sakana AI's **Continuous Thought Machines (CTM)** — a heavily-discussed 2025 architecture where *neural timing and synchronisation*, not activation values, are the representation.

**Constraint from the brief.** Do **not** duplicate anything in [github.com/middesurya](https://github.com/middesurya). That portfolio already has ~28 dependency-free interactive ML "labs": grokking, energy-based transformers, flow matching, Muon, BitNet, circuit tracing, latent reasoning, diffusion LMs, Mamba/SSM, KANs, Gaussian splatting, photonic NNs, world models/JEPA, TTT, hyperbolic/tropical/sheaf/geometric-algebra nets, thermodynamic & memristive computing, and more.

**Select.** CTM scores highest on the brief's axes:
- **Novelty** — nowhere in the existing portfolio; a fundamentally different computational substrate (time/synchrony).
- **Trending on X** — one of the most-shared architecture papers of the year.
- **Scientific / out-of-the-box** — representation lives in the correlations of a dynamical system.
- **Narrow niche** — a specific, deep architecture, not a broad category.
- **Fits the house format** — "train a real network in-browser and watch an emergent phenomenon."

## What was built

A single-page, zero-dependency lab with a shared, live-trained CTM across five tabs: **The Idea**, **Train**, **Watch It Think**, **Synchronisation**, **Neuron Models**.

- **`ctm-core.js`** — a hand-written reverse-mode tensor autodiff engine (tape of backward closures) + the full CTM (private per-neuron temporal MLPs, running decayed synchronisation over sampled neuron-pairs, single-head cross-attention, synapse recurrence, per-tick min-loss/max-certainty loss) + Adam + two procedurally-generated tasks (maze reachability via BFS labels; majority counting).
- **`index.html`** — canvas visualisations (attention flooding the maze, D×T neuron raster, D×D synchronisation heatmap, per-tick certainty with the two chosen ticks, learning curves, temporal receptive fields, impulse responses), an interactive tick-scrubber and "play thought" animation, and click-to-edit inputs.

## Verification (done before shipping)

1. **Op-level gradient checks** vs finite differences — 8/8 pass at ~`1e-11` relative error.
2. **End-to-end CTM gradient check** through the unrolled ticks — passes.
3. **Training assertions** — majority → `1.000`, maze-4x4 → `0.750` (> `0.74` bar). `node test.js` → **10/10**.
4. **Headless-browser smoke test** (Playwright/Chromium) — trained both tasks, visited every tab, scrubbed/played the thought, edited an input; **0 console errors**; screenshots inspected.

## Bugs found & fixed during the build

- **History-buffer aliasing (real gradient bug).** `buildHist`'s backward closure indexed into the `aHist` array, which is mutated (`shift`/`push`) after the forward call — so at backward time it read the *wrong* node references. Snapshotting the node references at forward time fixed both the end-to-end gradient check and a chunk of maze accuracy.
- **Dead learnable-decay params.** Per-pair synchronisation decay was computed as plain numbers, so those "trainable" params received zero gradient (caught by the end-to-end grad check). Resolved by making decay a fixed architectural constant — honest and simpler.
- **Parity dropped.** N-bit parity is the classic hard case for gradient descent and did not train reliably at in-browser scale; replaced with majority (counting), which trains to ~100% and still tells the "read the input, sharpen the answer" story.

## Lessons (also appended to CLAUDE.md)

- **Gradient-check the harness, not just the model.** The first "failing" grad checks were a bug in the *test* (rebuilding fresh params so perturbations never reached the evaluated graph), not the engine. Verify the verifier.
- **Beware closures over mutated buffers in a tape-based autodiff.** Snapshot references at forward time; a captured array index is not a captured value.
- **Pick tasks whose *visualisation* survives partial convergence.** The maze's flood-fill and the neuron raster are mesmerising even at 65% — the demo never depends on a perfect model, and live accuracy keeps it honest.
- **Static shipping discipline held:** data generated inline (no `fetch`), `ctm-core.js` loaded via `<script src>` (not fetch), `vercel.json` = `cleanUrls` + safe headers only, JS validated with `new Function(...)` before commit.

## Tech

Vanilla JS (ES5-ish for the core so it runs anywhere), Canvas 2D, no build step, no frameworks. ~11k trainable params for the maze model. MIT.
