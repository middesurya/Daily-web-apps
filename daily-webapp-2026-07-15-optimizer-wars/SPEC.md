# SPEC — Optimizer Wars

## Selection (2026-07-15)

**Constraint from the operator:** be innovative / breakthrough / scientific / out-of-box; a *narrow* niche; a *solid* build, not a simple one; ride the trends of X and the Bay Area's AI adventures; and **do not duplicate** anything already on the profile.

**Existing profile build to avoid:** `MechInterpLab` — mechanistic interpretability (superposition, SAEs, induction heads, causal tracing, steering). That already owns the "interpretability" lane.

**Chosen idea:** *Optimizer Wars* — a live laboratory for the modern optimizer wave, centered on **Muon**.

### Why this scores well

| Criterion (weight) | Score | Reasoning |
|---|---|---|
| Novelty (3×) | 9 | No other interactive Muon / Newton-Schulz lab; a fresh 2024–25 topic |
| Feasibility (3×) | 9 | All math is small-matrix and runs in-browser; verifiable offline |
| Wow factor (2×) | 8 | Four optimizers racing live; condition number visibly collapsing |
| Learning value (2×) | 10 | Teaches the single most-discussed optimizer idea of the year, honestly |
| Utility (1×) | 7 | A genuine teaching tool for ML students and practitioners |

**Distinct from MechInterpLab:** interpretability is about *reverse-engineering* trained nets; this is about the *training rule itself*. Different subfield, different math, different story.

**Rides the trend:** Muon is a Bay-Area / X-native phenomenon — it emerged from the public nanoGPT speedrun leaderboard culture and jumped into frontier-lab pretraining in 2025.

## Scope

Single-file, zero-dependency `index.html`. Five modules:

1. **The Race** — 4 MLPs, identical init, real backprop, live loss/accuracy/decision-boundary, leaderboard with steps-to-90%.
2. **Loss Landscapes** — 2-D test functions with numeric-gradient optimizer trajectories; click-to-set start; divergence handling.
3. **Newton-Schulz** — controllable ill-conditioned matrix → quintic orthogonalization → singular-value spectrum collapse, with live condition-number metrics.
4. **LR Robustness** — full learning-rate sweep, each point a real short training run; stability-basin plot.
5. **Field Guide** — prose: SGD→Adam→Muon, the speedrun story, the equation, references.

## Correctness bar (must verify offline before shipping)

- MLP backprop matches finite differences to < 1e-4. *(achieved: 1.6e-8)*
- Newton-Schulz collapses singular values into a band near 1. *(achieved: cond 96×→1.6×)*
- All four race optimizers reduce loss substantially on a real task. *(achieved: all → ~0)*
- No runtime errors in a real browser across all five tabs. *(achieved: Playwright, 0 errors)*

## Non-goals

- Not a benchmark of production GPU kernels.
- Not a full deep-learning framework.
- No claim that toy-scale timings transfer literally to GPT pretraining — the lab reproduces the *mechanism and direction*, honestly labeled.
