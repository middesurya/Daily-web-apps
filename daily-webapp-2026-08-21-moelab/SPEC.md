# SPEC — MoELab

## Selection (2026-08-21)

**Chosen idea:** An interactive, in-browser **Mixture-of-Experts routing
laboratory** with live-trained MoE layers.

**Why (scored against the daily rubric):**

| Criterion | Score | Notes |
|---|---|---|
| Novelty (3×) | 5 | No MoE/routing lab exists in the portfolio; MoE routing is the defining, uncovered architecture of 2026 frontier models. |
| Feasibility (3×) | 4 | Needs a real autodiff engine + sparse routing, but tractable at 2-D toy scale in-browser. |
| Wow (2×) | 5 | Experts visibly self-organize; load bars equalize live; block-diagonal interpretability heatmap. |
| Learning value (2×) | 5 | Router gradient subtlety, aux-loss tax, aux-loss-free balancing, token vs expert choice, sparsity math. |
| Utility (1×) | 4 | Genuine teaching tool for the year's dominant architecture. |

**Trend grounding (X / Bay Area AI, Aug 2026):** the 2026 production default is
top-k token-choice routing + auxiliary-loss-free bias balancing + a shared
expert (DeepSeek-V3, Qwen3-MoE, Llama 4, Kimi K2, Mistral Large 3). MIT named
mechanistic interpretability a 2026 breakthrough; router interpretability sits
squarely in that lane.

**Portfolio de-duplication:** checked github.com/middesurya — the existing 30+
"Labs" cover attention variants, diffusion/flow, world models, optimizers,
quantization, mech-interp (SAEs/circuits), KANs, geometry, etc. **None** covers
MoE, routing, experts, load balancing, or expert-choice. Confirmed novel.

## Scope

Single static `index.html`, no dependencies. Six modules:

1. Router playground (interactive routing of a probe point).
2. Emergent specialization (live end-to-end MoE training, 4 experts / 4 clusters).
3. Collapse & aux-loss-free balancing (none / aux / free, live load-CV).
4. Token-choice vs expert-choice (assignment matrix, capacity slider).
5. Sparsity/scaling calculator (total vs active params, FLOPs).
6. Router interpretability (token→expert heatmap, receptive fields, NMI).

## Engine requirements

- Reverse-mode matrix autodiff, Float64, topological backprop.
- Ops: matmul, addRow (bias broadcast), relu, softmaxRow, mulConst, sliceCol,
  scaleCol, addT, sumAll, ceLoss.
- MoE forward: softmax gates → top-k mask → **raw gate multiplier (no
  renormalization)** → dense experts → gate-weighted sum → softmax → CE.
- Balancing: differentiable Switch aux-loss surrogate; gradient-free proportional
  bias update.
- **Acceptance:** finite-difference gradient check < 1e-4 on all parameter
  groups; live training reaches ≥95% accuracy; `free` mode drives load-CV < 0.1
  with 0 dead experts.

## Non-goals

- No real transformer / attention (out of scope for a routing lab).
- No server, no data fetching, no external libs.
