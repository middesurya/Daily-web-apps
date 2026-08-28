# SPEC — MORLab (Mixture-of-Recursions Laboratory)

## Idea selection (2026-08-28)
Scanned github.com/middesurya (~70 "XxxLab" interactive ML research labs). To avoid
duplication and hit a trending, narrow, breakthrough niche, selected **Mixture-of-Recursions
(MoR)** — the 2025 Google DeepMind/KAIST adaptive-recursive-depth architecture (arXiv:2507.10524).

Distinct from every existing lab: it is a *recursion + adaptive-compute* family, not another
attention variant (DiffAttn/DeltaRule/FreeXformer) or optimizer/geometry lab. The only
"recursive" repo, TinyRecurseLab, is about recursive *reasoning* on Sudoku — architecturally
unrelated to MoR's per-token depth routing + parameter sharing + KV strategy.

### Scores (0-5, weighted)
- Novelty (3x): 5 — not covered, on-trend on AI-X and the Bay Area RL/efficiency scene.
- Feasibility (3x): 4 — MoR's token-choice router is a soft mixture over depths, trainable
  in-browser with a from-scratch autograd.
- Wow factor (2x): 5 — a live per-token "thinking depth" heatmap over a training model.
- Learning value (2x): 5 — teaches adaptive compute, routing, KV caching, Pareto efficiency.
- Utility (1x): 3 — educational/research explainer.

## Deliverable
Single self-contained `index.html` (dependency-free), 6 interactive modules, backed by a
Node-tested tensor autograd. Trains real MoR / Universal / Vanilla models from random init.

## Scientific fidelity
- Shared recursive block applied up to R times.
- Token-choice router: p = softmax(router(embed)); output = Σ_r p_r · h_r (soft relaxation
  of discrete depth choice, differentiable end-to-end).
- Compute regularizer λ·E[depth] reproduces the quality/compute knob.
- Expert-choice routing + KV strategies shown as faithful didactic simulations with real
  FLOP/memory accounting.

## Non-goals
Not a SOTA model; models are tiny to fit a browser tab. The mechanism is the real one.
