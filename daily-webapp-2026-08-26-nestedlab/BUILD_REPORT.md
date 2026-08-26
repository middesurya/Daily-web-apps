# Build Report — NestedLab

**Date:** 2026-08-26
**Type:** Autonomous daily webapp
**Stack:** single self-contained `index.html` — hand-written JS engine + Canvas 2D, zero dependencies, runs fully offline.

## Idea selection

The builder's existing profile holds ~28 interactive in-browser ML "labs" (DeltaNet, Differential Transformer, Continuous Thought Machine, Muon, BitNet, KAN, mechanistic-interpretability, world models, etc.). To avoid duplication and hit the brief — *innovative, breakthrough, narrower niche, tied to X / Bay-Area AI trends* — candidate topics were sourced from recent (2026) trends and scored on Novelty, Feasibility, Wow, Learning value, and non-overlap with the existing collection.

**Selected: Nested Learning / HOPE / Continuum Memory Systems** (Behrouz et al., Google Research, Nov 2025). It is a genuinely fresh paradigm that trended heavily on X and across Bay-Area labs in late 2025→2026, is absent from the existing collection, and unifies several threads (memory, optimization, continual learning) into a single, visualizable kernel. Adjacent candidates considered and rejected for overlap: sparse autoencoders (covered by the existing `mechinterplab`), Titans-only (subsumed here as Module 03), GRPO/RLVR, Byte-Latent-Transformer.

## Scientific mechanisms implemented (all real, all verified)

The whole lab reduces to one associative-memory update `ℓ=½‖Mk−v‖²` with momentum + forgetting, specialized six ways:

| Module | Mechanism | Verified result (Node self-test) |
|--------|-----------|----------------------------------|
| 01 Associative Memory | Hebbian / delta / ridge write rules; capacity | delta self-recall `1.000`, crosstalk `0.22`; hebb degraded (`0.89`/`0.34`); overload past `dim` degrades gracefully |
| 02 Optimizers = Memory | momentum & Adam-like as gradient memory on ill-conditioned `½xᵀAx` | final loss — SGD `1.9e-1`, momentum `1.9e-2`, deep `1.4e-2` (≈10× speedup) |
| 03 Titans · Surprise | online write from surprise (grad) + momentum + adaptive forgetting; vs uniform Hebbian | surprise spikes `1.08` on needle vs `~0.08` background; Titans recall `0.95` vs uniform `0.11` |
| 04 Continuum Memory | leaky-integrator pyramid at `τ=Cᵏ`; adjacent-band differencing (temporal wavelet) | band-capture matrix is diagonal-dominant (fast level→fast band, slow→slow) |
| 05 HOPE · Self-Modify | self-produced write-gate `g=σ(w₀+w₁·novelty)`; novelty = surprise vs its own slow baseline | gate `0.26 → 0.93 (at flip) → 0.20`; recovery error `0.72` vs fixed `0.89` (−19%) |
| 06 Continual Learning | fast bank + slow importance-anchored consolidation memory (online EWC-flavored) | CMS retains Task-A `0.82` vs single `0.69`; both learn Task-B; stability–plasticity trade shown honestly via the `λ` slider |

## Verification (three passes)

1. **Node self-test** (`engine_final.js`) — ran each module's core algorithm and asserted the expected convergence / separation numbers above before embedding a single line into the page.
2. **Syntax pass** — extracted the embedded `<script>` and ran `new Function(src)`; clean.
3. **Headless Chromium** (Playwright-core against the pre-installed browser) — loaded the page, clicked all six tabs, drove sliders on multiple modules, and asserted **zero console/page errors**; read live readouts back out and confirmed they matched the Node numbers exactly.

## Build lessons applied (from CLAUDE.md)

- **Engine-first, verify-then-embed:** wrote and unit-tested the entire math engine in Node, then embedded the *identical* code — no divergence between "tested" and "shipped."
- **Data inlined, no fetch():** everything is generated in-browser from a deterministic seeded RNG; no network calls, works offline.
- **Static-HTML `vercel.json`** with `cleanUrls` and security headers; no catch-all rewrites.
- **Honesty over hype:** where a real trade-off exists (Module 06), the UI shows it and the copy names it, rather than tuning it away.

## Tuning notes (what took iteration)

- **Module 02:** the Adam-like "deep" optimizer needed a step-scale (`×15`) to be stable *and* competitive; without it, it either blew up or under-stepped. Settled on `κ=30, lr=0.02` so SGD is visibly conditioning-limited while both memory optimizers converge ~10× faster.
- **Module 03:** the decisive contrast came from comparing Titans against a *uniform Hebbian* memory (writes every token equally) — it drowns the needle in mundane background (`0.11`), making surprise-selectivity legible. A warm-up phase drops background surprise so the needle spike is unambiguous.
- **Module 04:** a naive chunked-averaging scheme gave a muddy capture matrix; switching to a **leaky-integrator (Laplacian) pyramid** with adjacent-band differencing produced a clean diagonal — the correct temporal-wavelet interpretation of "memory at many timescales."
- **Module 05:** an absolute-surprise gate saturated near 1 (no visible spike). Re-basing the gate on **surprise novelty** (fast EMA minus slow EMA) gave the intended flat→spike→relax shape at the task switch.
- **Module 06:** a plain slow-EMA bank always drifts to the new task. An **importance-anchored** consolidation memory (Fisher-like salience × distance to a slow anchor) genuinely resists forgetting; the residual Task-B cost is the real stability–plasticity dilemma and is presented as such.

## Files

- `index.html` — the entire app (engine + UI + six modules).
- `README.md` — overview and curriculum.
- `vercel.json` — static hosting config.
- `BUILD_REPORT.md` — this file.
