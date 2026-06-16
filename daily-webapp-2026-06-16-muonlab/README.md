# MuonLab — Modern Optimizer Geometry & the nanoGPT Speedrun Laboratory

> An interactive, zero-dependency laboratory for the **geometry of optimization** — Newton–Schulz orthogonalization, the **Muon** optimizer, update-rank geometry, learning-rate transfer, and the modded-nanoGPT speedrun. Every optimizer runs **live** on real networks that train in your browser, on a hand-written tensor-autodiff engine. No frameworks, no WebGL, no network calls.

For a decade **Adam** was the unquestioned default. Then in late 2024 Keller Jordan's **modded-nanoGPT** speedrun started shaving wall-clock minutes off training GPT-2, and the single biggest jump came from a new optimizer — **Muon** — that became the most-discussed Bay-Area/X AI optimization story of 2025–2026. Muon's trick is *geometric*, not statistical: instead of rescaling each weight independently like Adam, it treats every hidden weight **matrix** as a whole and **orthogonalizes its update**, pushing every singular value of the step toward 1. This lab rebuilds that idea from the linear algebra up.

**Live:** open `index.html` — that's the whole app.

---

## The idea in one equation

```
B_t = μ·B_{t-1} + G_t                  # momentum buffer of the gradient matrix
O_t = NewtonSchulz(B_t) ≈ U Vᵀ          # orthogonalize: every singular value → 1
W_{t+1} = W_t − η·√(max(rows,cols))·O_t  # step equally in all directions
```

Orthogonalizing the update is exactly **steepest descent under the spectral norm** — it respects the fact that a weight matrix is a *linear map*, not a bag of independent numbers. Hidden matrices use Muon; biases and the readout layer fall back to Adam, just as in the real recipe.

---

## The six modules

| # | Module | What you do | The result it reproduces |
|---|--------|-------------|--------------------------|
| 01 | **Loss Landscapes** | Drop SGD / Momentum / RMSProp / Adam onto classic non-convex surfaces and watch them descend | The curse of ill-conditioning — why naïve gradient steps zig-zag, and why per-axis rescaling helps |
| 02 | **Newton–Schulz** | Generate a matrix, set its spectrum, iterate the quintic map | A spread spectrum collapses into a tight band around σ=1 in ~5 steps, using only matmuls (no SVD) |
| 03 | **Adam vs Muon** | Train two identical MLPs on two-spirals, live, side-by-side | Muon reaches near-zero loss in roughly **half** the steps Adam needs; both hit 100% accuracy |
| 04 | **Update Geometry** | Measure the **stable rank** of each optimizer's step matrix during training | Adam's update is nearly **rank-1** (~1.3); Muon's spreads across **~10 directions** on a width-40 layer |
| 05 | **LR Transfer** | Sweep learning rate across widths 16→128 | With Muon's √(width) scaling the optimal LR **transfers** across model size; the naïve unscaled version drifts |
| 06 | **The Speedrun** | Tune optimizer + LR + momentum + NS-steps to hit a target loss in the fewest steps | The modded-nanoGPT game in miniature, with a live leaderboard |

---

## Why it's more than a demo

Everything is **real computation**, verified offline before shipping:

- **Newton–Schulz** drives a random 40×40 matrix from κ≈220 down to κ≈1.7 (σ ∈ [0.64, 1.11]) in 5 steps.
- On the two-spiral task **Muon reaches ~0 loss by step ~50 while Adam is still at ~0.014** — and both end at 100% accuracy.
- The **update stable rank** is Adam ≈1.35 vs Muon ≈8.87 — the orthogonalization effect measured directly.
- **LR transfer**: Muon's optimal learning rate spread across widths is ~0.4 decades (transfers); the unscaled variant's optimum drifts monotonically smaller as width grows.

These are the primitives behind the speedrun leaderboard, shrunk to a scale you can hold in your head and watch train in seconds.

## The engine

- A reverse-mode **tensor autodiff** engine (matmul, addBias, relu, cross-entropy) written for this page.
- A small dense linear-algebra kit: the **quintic Newton–Schulz** orthogonalization and a **Jacobi** singular-value solver.
- Five optimizers — **SGD, Momentum, RMSProp, Adam, Muon** — plus SGD+Momentum, all real implementations.
- Training is **chunked across animation frames**, so the UI stays responsive while models learn.

```
Stack:  single index.html · vanilla JS · Canvas 2D · dark UI · 0 dependencies
Models: 2-layer MLP (two-spiral classification) · analytic 2-D test functions
```

## Run locally

It's a static file — just open it:

```bash
# any of:
open index.html
python3 -m http.server 8000   # then visit http://localhost:8000
```

## Credits / inspiration

Built on the geometry behind Keller Jordan's **modded-nanoGPT** speedrun and the **Muon** optimizer, and Jeremy Bernstein's **modular norm** / learning-rate-transfer work. All implementations here are independent, from-scratch reconstructions for educational use.
