# MuonLab — Modular Duality & the Geometry of Optimization

> An interactive, zero-dependency laboratory for the idea quietly rewriting how large models are trained: **an optimizer is a choice of geometry.** Strip away the running averages and SGD, Adam, Shampoo and **Muon** are all *steepest descent* — each just measures the size of a weight update with a different ruler. Every matrix here is orthogonalized by real **Newton–Schulz** matmuls, every singular value comes from a live Jacobi SVD, and the networks train with real backprop in your browser. No frameworks, no WebGL, no network calls.

**Live:** open `index.html` — that's the whole app.

This is the topic the AI-training world has been arguing about all over X and the Bay Area in 2025–26: Keller Jordan's **Muon** optimizer and the **modded-nanoGPT speedrun** (GPT-2 training driven down to ~2.25 minutes), Bernstein & Newhouse's **modular duality**, and Thinking Machines Lab's **"Modular Manifolds."** Muon already trains production frontier models (Kimi K2). MuonLab rebuilds the core results from scratch, small enough that the *mechanism* stays legible.

---

## The six modules

A curriculum: from the geometry of a single gradient step up to learning-rate transfer across model width.

| # | Module | What you do | The idea it makes concrete |
|---|--------|-------------|----------------------------|
| 01 | **Steepest-Descent Geometer** | Drag the norm and watch the descent direction *rotate* on an ill-conditioned valley | The optimizer **is** the unit ball: L2→SGD, L∞→sign/Adam, L1→coordinate descent, elliptic→Newton |
| 02 | **Newton–Schulz Orthogonalizer** | Drive a random matrix's singular values to the [0.7, 1.3] band with nothing but matmuls | Muon's engine: the odd quintic `p(σ)=3.4445σ−4.7750σ³+2.0315σ⁵` flattens the spectrum without an SVD |
| 03 | **Muon vs Adam Trainer** | Train one 2-16-1 net four ways at once on two-moons | Loss curves race; the spectral-norm panel shows what Adam lets explode and Muon bounds by construction |
| 04 | **Spectral Preconditioning** | Reshape an ill-conditioned bowl with diagonal (Adam) vs full (Newton) preconditioners | Why κ kills SGD, and how preconditioning turns the level sets back into circles |
| 05 | **Modular Manifold & LR-Transfer** | Sweep the learning rate at three widths under naive vs modular-norm updates | The minima **snap into alignment** under the modular norm — tune small, deploy large |
| 06 | **Speedrun Lab** | Tune the optimizer + Newton–Schulz quintic to hit target loss in the fewest steps | The modded-nanoGPT game in miniature, with a local leaderboard |

Modules 03, 05 and 06 all train real networks; 05's payoff (LR transfer) and 03's spectral-norm story are measured, not asserted.

---

## Why it's more than a demo

Everything is **real computation**, verified offline before shipping:

- **Newton–Schulz** is implemented as the literal `X ← aX + (bA + cA²)X, A = XXᵀ` matmul iteration. With Keller Jordan's quintic it converges the spectrum into the **[0.7, 1.3]** band in ~5 steps (fixed points ≈0.87 and ≈1.26); switch to the classic cubic and it converges to **exactly 1**. Ground-truth singular values come from a Jacobi eigensolver on `XᵀX`.
- **LR transfer is real:** under the modular norm the optimal learning rate across widths 8 / 32 / 128 collapses to a **1.00× spread**; naive Adam spreads **2.83×**. (Measured live in module 05.)
- **Spectral control is real:** module 03 tracks `σ_max(W₁)` by power iteration each step — you can watch Adam's grow fastest while Muon's stays bounded.
- The **steepest-descent directions** in module 01 are the exact analytic duals of each norm (`−g/‖g‖₂`, `−sign(g)`, the L1 corner, `−H⁻¹g`).

These are the actual primitives behind the modern optimizer literature — shrunk to a scale you can hold in your head and watch run in seconds.

## The engine

A compact linear-algebra core written for this page (flat row-major `Float64Array` matrices):

- `matmul` / `transpose` / `scale` / `add`, Frobenius norm
- **Jacobi** symmetric eigendecomposition → singular values via `eig(AᵀA)`
- **Newton–Schulz** orthogonalization (quintic & cubic) returning the full spectral history
- **Power iteration** for the spectral norm
- A manual-backprop **2-layer MLP** and four optimizers — SGD-momentum, sign-SGD, AdamW, and **Muon** (with the standard recipe: orthogonalize 2-D weight momentum, Adam-fallback for 1-D params)

```
Stack:  single index.html · vanilla JS · Canvas 2D · dark UI · 0 dependencies
Math:   Newton–Schulz · Jacobi SVD · power iteration · steepest descent under L1/L2/L∞/elliptic norms · live backprop
```

## Run locally

It's a static file — just open it:

```bash
# any of:
open index.html
python3 -m http.server 8000   # then visit http://localhost:8000
npx serve .
```

## Deploy

Ships as static hosting (e.g. Vercel) via the included `vercel.json`. No build step.

---

## Further reading

- Bernstein & Newhouse, *Modular Duality in Deep Learning* (2024) — the unifying "optimizer = norm" framework
- Keller Jordan, *Muon: An optimizer for hidden layers in neural networks* (2024) & the **modded-nanoGPT** speedrun
- Thinking Machines Lab, *Modular Manifolds* (2025) — constrain weights to a manifold; get LR transfer
- Bernstein et al., *Steepest Descent in the Modular Norm*; Newhouse, *Duality, Weight Decay, and Metrized Deep Learning* (MIT, 2025)
- Background: Yang et al., *Tensor Programs / μP* — the original maximal-update-parameterization story for LR transfer

---

*Part of a daily web-app series. Built 2026-06-26. MIT License.*
