# SPEC — MoERouterLab

## One-liner
An in-browser, gradient-checked laboratory for training a real sparse Mixture-of-Experts and causally testing whether its experts are truly modular — reproducing the 2026 "expert modularity is an illusion" debate on a task with a known ground-truth skill decomposition.

## Goals
- Implement a **genuine** sparse MoE (not a mock): softmax router, top-*k* + renormalization, MLP experts, Switch load-balance aux — with hand-derived, **numerically verified** gradients.
- Give the user **causal** and **information-theoretic** probes (ablation, routing NMI, purity, routing matrix) over a task where the ground-truth "skills" are known.
- Make the central scientific tension visible: statistical specialization vs. causal modularity.

## Non-goals
- Real language / token data (2-D synthetic skills keep it live and interpretable).
- GPU/WebGL; plain Float64 JS is fast enough at this scale.
- Persisted state or backend.

## Model
- Input `x ∈ ℝ²`. Router `r = x·Wᵣ + bᵣ`, `Wᵣ ∈ ℝ^{2×E}`; `g = softmax(r)`.
- Top-*k* select set `S`; renormalize `ĝₑ = gₑ / Σ_{j∈S} g_j`.
- Expert `e`: `yₑ = relu(x·W1ₑ + b1ₑ)·W2ₑ + b2ₑ`, output dim `C`.
- Layer output `o = Σ_{e∈S} ĝₑ·yₑ`; `probs = softmax(o)`.
- Loss `= CE(probs, label) + λ·E·Σₑ fₑ·Pₑ` (Switch); grad flows through `Pₑ`, `fₑ` constant.
- Optimizer: SGD + momentum (0.9), Float64.

## Data
- `K` clusters on a circle; each with a distinct boundary orientation `n_k`; label = per-cluster half-plane over 2 classes. True cluster id retained for analysis.

## Modules (tabs)
1. Train — config sliders, loss curve, decision region, utilization bars, entropy.
2. Router Geometry — argmax-expert raster + confidence raster.
3. Modularity Probe — verdict flag, routing matrix, purity, single/all ablation.
4. Expert Collapse — λ=0 vs λ>0 race, utilization bands.
5. Gradient Check — analytic vs finite-difference table.
6. Theory & Notes — math, references, honesty.

## Acceptance criteria
- `node --check` passes; no runtime console errors across all tabs (Playwright).
- Gradient check worst relative error < 1e-4 (achieved ~1e-9).
- Top-1 MoE reaches > 90% accuracy on the synthetic task (achieved 98%).
- λ=0 demonstrably collapses more than λ>0.

## Stack
Single `index.html`, no dependencies. Deploy: static (`vercel.json` → `cleanUrls`).
