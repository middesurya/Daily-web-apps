# DualizeLab — Optimizer Geometry & Spectral Dualization Laboratory

> An interactive, zero-dependency laboratory for the **geometry of modern optimizers** — the idea that "steepest descent" is meaningless until you say *under which norm*, and that choosing the right norm for a weight **matrix** gives you **Muon**. Every model **trains live in your browser** on a hand-written tensor-autodiff + linear-algebra core. No frameworks, no WebGL, no network calls.

Through 2024–2026 the most-discussed thread on ML-X wasn't a new model — it was a new **optimizer**. Keller Jordan's **Muon** rewrote the [modded-nanoGPT](https://github.com/KellerJordan/modded-nanogpt) speedrun leaderboards, Bernstein & Newhouse's **modular-norm / modular-duality** papers gave it a theory, and the Bay Area labs adopted spectral-norm-aware training as standard practice. This lab rebuilds that whole story from first principles, small enough that the *geometry* stays legible.

**Live:** open `index.html` — that's the whole app.

---

## The six modules

The lab is a curriculum: it builds from "what is steepest descent, really?" up to the empirical payoff that put Muon into production.

| # | Module | What you do | The result it reproduces |
|---|--------|-------------|--------------------------|
| 01 | **Steepest Descent is Relative** | Drag a gradient, switch the norm, watch the steepest-descent direction rotate | SGD = L2, Adam ≈ L∞ (sign), coordinate descent = L1 — every optimizer is steepest descent under *some* geometry |
| 02 | **The Orthogonalizer** | Run the quintic **Newton–Schulz** iteration on an ill-conditioned matrix, step by step | Singular values collapse from κ in the hundreds to ≈1 in ~5 matmul steps — Muon's SVD-free core |
| 03 | **Optimizer Arena** | Train a 2-layer MLP **live** on spirals / XOR / rings / moons, racing SGD vs Adam vs Muon | Muon's spectrally-normalized updates reach lower loss per step and cleaner decision boundaries |
| 04 | **Update Conditioning** | Measure the **spectral norm** of each optimizer's update as the layer widens | Adam/SGD update norm grows with width; **Muon stays flat** — the mechanism behind learning-rate transfer |
| 05 | **Landscape Geometry** | Set the condition number κ of a quadratic bowl and watch GD / momentum / Adam / normalized trajectories | Ill-conditioning makes GD zig-zag and stall; per-direction normalization (the 2-D analogue of orthogonalization) drives straight in |
| 06 | **Learning-Rate Transfer** | Sweep the learning rate over a log range and plot final-loss-vs-LR for each optimizer | Muon's **wider, flatter stable basin** — the property that makes hyperparameters survive being scaled up |

Modules 03 and 06 train real networks on the same in-browser autodiff engine; modules 02 and 04 share the same verified Newton–Schulz and SVD routines.

---

## Why it's more than a demo

Everything is **real computation**, verified offline before shipping (`_core_test.js`, 8/8 passing):

- **Newton–Schulz** collapses a deliberately ill-conditioned matrix from condition number **140 → 1.43** in 5 steps, landing every singular value in the target band — exactly the approximate-orthogonalization behavior Jordan's tuned `(3.4445, −4.7750, 2.0315)` coefficients are designed for.
- **The autodiff engine** matches finite-difference gradients to **~1e-12** on a full MLP forward/backward pass.
- **All three optimizers** (SGD+momentum, Adam, Muon) provably reduce loss on an XOR task, with Muon converging fastest.
- **Singular values** computed via a from-scratch **Jacobi eigensolver** on AᵀA, validated against known matrices.

These are the actual primitives the optimizer-research community uses — shrunk to a scale you can hold in your head and watch run in real time.

## The engine

A compact, from-scratch numerical stack written for this page:

- **Reverse-mode tensor autodiff**: `matmul`, `addBias` (broadcast), `relu`, `tanh`, and a fused `softmax`+cross-entropy, with topological backward.
- **Linear algebra**: dense matmul/transpose, **Jacobi eigendecomposition** for symmetric matrices, **SVD** (singular values) via eigenvalues of AᵀA, Frobenius & spectral norms.
- **The Muon update**: momentum buffer → **Newton–Schulz quintic** orthogonalization → spectral-norm-scaled step (`√max(1, fan_out/fan_in)`), with Adam fallback for 1-D parameters (biases) — matching the real Muon recipe.
- Training is **chunked across animation frames**, so the UI stays responsive while networks learn.

```
Stack:   single index.html · vanilla JS · Canvas 2D · dark UI · 0 dependencies
Methods: Muon (Newton–Schulz orthogonalization) · Adam · SGD+momentum · modular/spectral duality
```

## Run locally

It's a static file — just open it:

```bash
# any of:
open index.html
python3 -m http.server 8000   # then visit http://localhost:8000
```

To re-run the numerical verification:

```bash
node _core_test.js
```

## The through-line

> Pick the right geometry, and the optimizer takes care of itself.

SGD measures step size with the Euclidean norm. Adam approximates the max-norm. For a weight *matrix*, the natural choice is the **spectral norm** — and dualizing the gradient under it means orthogonalizing it, which is what Muon does every step. That single geometric decision is why a hand-tuned learning rate at small scale keeps working at large scale, and why this corner of optimization research went from a Twitter curiosity to frontier-lab default in about eighteen months.

## Background reading

- Keller Jordan — *Muon: An optimizer for the hidden layers of neural networks* (2024) & the modded-nanoGPT speedrun
- Bernstein & Newhouse — *Old Optimizer, New Norm* and *Modular Duality in Deep Learning* (2024)
- Yang et al. — *Tensor Programs / μP* (the learning-rate-transfer lineage this connects to)

---

*Part of a daily series of interactive scientific web apps. Built to be read, poked, and learned from.*
