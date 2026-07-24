# Build Report — EngramLab (2026-07-24)

## Idea discovery & selection

Scanned the trending-AI landscape (X / Bay Area AI, HN, research feeds) for July 2026. The dominant
architecture story was the pivot **from bigger attention to real memory**: Titans (test-time
memorization via a surprise-gated delta-rule memory), Google's **Nested Learning / "Hope"** paradigm
for continual learning, sleep-time / consolidation for agent memory, and the through-line back to the
**2024 Nobel Prize** for Hopfield networks.

Cross-checked against the existing `github.com/middesurya` portfolio (~30 interactive ML "Labs":
mech-interp, CTM, grokking, EBT, flow matching, Muon, BitNet, circuit tracing, latent reasoning,
diffusion LMs, criticality, hyperbolic, world models, TTT, KAN, Mamba, …). **Associative & test-time
memory was a genuine gap** — TTTLab covers test-time *training* (weight adaptation), but nothing
covered memory *storage/retrieval*, Hopfield/attention duality, Titans-style online memory, or
catastrophic forgetting. Selected it as novel, on-trend, scientifically deep, and highly
visualizable.

**Score:** Novelty 9 · Feasibility 8 · Wow 9 · Learning value 10 · Utility 7.

## What was built

A single-file (`index.html`), zero-dependency, canvas-based lab with **four real interactive ML
modules** + a field-notes section, unified by one thesis: *memory is optimization*.

1. Classic Hopfield — Hebbian storage, async recall, live energy descent, capacity overloading.
2. Modern Hopfield — Gaussian-kernel softmax retrieval in 2D; β temperature from metastable blends
   to sharp recall; basin scan.
3. Titans — online delta-rule memory with momentum + forget gate; surprise signal; heatmap; per-token
   cosine recall vs. baseline.
4. Catastrophic forgetting — live-trained MLP on two sequential tasks; replay + snapshot
   pseudo-rehearsal as mitigations; accuracy-through-curriculum plot.

## Engineering log — what needed iteration

- **`Array.map` footgun.** `names.map(toVec)` passed the *letter key string* (not the bitmap) to the
  mapper, so `bm[r][c]` read `undefined[c]` and the whole top-level script threw at boot, leaving
  later module IIFEs in the temporal-dead-zone (`Cannot access 'M2' before initialization`). One
  thrown top-level error cascades into "everything is undefined." Fix: `names.map(nm=>toVec(LIB[nm]))`.
  **Caught only by loading the page in a real browser (Playwright), not by `new Function` syntax
  validation.**
- **Titans defaults produced 4% recall.** Initial θ=0.8 with the factor-2 gradient gave an effective
  step of 1.6 (>1), oscillating instead of converging; momentum made it worse. Also D=12 with L=24
  stored more associations than the memory's rank. Fixes: raised memory dim to **D=24**, retuned to
  **θ=0.5, η=0.20, α=0.01**, default L=16 → recall ~88% vs 0% baseline, with a graceful capacity
  rolloff as L grows. Tuned offline with a headless Node simulation of the exact update before
  touching the UI.
- **Module 4 mitigations looked weak with EWC.** Diagonal-Fisher EWC couldn't isolate one task's
  knowledge in a tiny shared-capacity MLP (nested barely beat naive; cranking λ just froze or broke
  everything). Also the original center-circle task was class-imbalanced, making accuracy meaningless.
  Fixes: switched to **two balanced orthogonal tasks** (left/right, top/bottom) and replaced EWC with
  **pseudo-rehearsal from a frozen post-A snapshot** (deep generative replay) — a real CL method that
  genuinely protects A without storing old data. Result reads honestly: naive → chance (0.50), replay
  → 0.64, nested → 0.68, both → 0.75, each with a mild plasticity tradeoff on B.

## Verification

- `node -e "new Function(script)"` for syntax on every edit.
- Headless Node simulations of each algorithm to tune hyperparameters and confirm the demos produce
  meaningful (not degenerate) numbers *before* wiring the UI.
- **Playwright + pre-installed Chromium**: loaded the page, clicked through all tabs, ran every
  simulation, asserted zero console/page errors, and captured screenshots of all four modules.

## Key takeaways (added to CLAUDE.md)

- Always load static apps in a real browser — top-level errors silently TDZ everything after them and
  `new Function` won't catch a runtime `undefined` deref.
- For any "watch the model learn" demo, simulate the exact math headlessly and tune defaults first;
  degenerate defaults (oscillating LR, over-capacity, imbalanced classes) make a correct algorithm
  look broken.
- Pick metrics/tasks where the phenomenon is legible: balanced classes for accuracy, memory rank ≥
  #associations for recall, Gaussian kernels for 2D spatial attractor demos.
