# MuonLab — The Geometry of Modern Optimization

> An interactive, zero-dependency laboratory for the part of deep learning that usually hides inside a one-line `optimizer.step()`. Race **SGD, Momentum, Nesterov, RMSprop, Adam, Lion and Muon** down live loss landscapes; open up the **Newton–Schulz orthogonalizer** that powers Muon; and train a real neural network in your browser to watch the differences play out. Every optimizer, every matrix factorization, and the whole MLP run on a hand-written numerics core — no frameworks, no WebGL, no network calls.

For most of the last decade, "the optimizer" meant Adam, and that was that. Then the [`modded-nanogpt` speedrun](https://github.com/KellerJordan/modded-nanogpt) leaderboard turned optimizer design into a competitive sport, and **Muon** — Keller Jordan's *orthogonalized-momentum* optimizer — became one of the most discussed ideas on AI-X in 2025–2026, adopted in frontier training runs across the Bay Area. MuonLab rebuilds the core ideas from scratch, small enough that the *geometry* stays legible: why ill-conditioning cripples plain gradient descent, what "orthogonalizing an update" actually does to a matrix, and why spreading a step's budget across every direction beats spending it all on a few.

**Live:** open `index.html` — that's the whole app.

---

## The six modules

The lab is a curriculum: it starts from descent you can watch, opens up the one matrix operation that defines Muon, then builds to a real network trained live.

| # | Module | What you do | The idea it makes concrete |
|---|--------|-------------|----------------------------|
| 01 | **Descent Arena** | Drop seven optimizers on Rosenbrock / Beale / Rastrigin / saddle / ill-conditioned bowls and watch their trajectories + log-loss curves race | The trajectory *is* the algorithm: momentum rings, Adam crawls along axes, Muon takes the straightest spectral-norm-bounded path |
| 02 | **Newton–Schulz Engine** | Step the quintic iteration on a random matrix and watch the singular-value spectrum get corralled toward 1 | Muon's only trick — approximate orthogonalization with five matmuls instead of an SVD, tuned for *speed not precision* |
| 03 | **Anisotropy & Conditioning** | Crank the condition number κ of a rotated quadratic bowl; watch SGD vs Adam vs Muon, plus a live "steps-to-converge vs κ" sweep | Why ill-conditioning is the disease optimizers fight, and how diagonal vs spectral preconditioning attack it |
| 04 | **Live Training Race** | Train a real `2→24→24→2` MLP from scratch on two-spirals / moons / circles, head-to-head, with live decision boundaries | Muon orthogonalizes the hidden weight *matrices*; biases use Adam — exactly the real recipe |
| 05 | **Spectral Update Geometry** | Turn one momentum matrix into SGD / Adam / Muon steps and compare their singular-value spectra and effective rank | Same Frobenius norm, very different geometry — Muon maximizes how many directions a step actually uses |
| 06 | **Hyperparameter Arena** | Sweep every optimizer across a wide learning-rate range and read off each one's "safe window" | A practical reason labs reach for Muon: a wider band of learning rates where it just works |

Modules **02** and **05** share the same Newton–Schulz code that module **04** uses to train; the orthogonalization story is end-to-end on one implementation.

---

## Why it's more than a demo

Everything is **real computation**, gradient-checked and verified offline before shipping:

- **The MLP's backward pass** matches finite-difference gradients to `~1e-11` (max error over random weights), so the training curves are honest.
- **Newton–Schulz** reproduces Muon's actual behavior: with the standard coefficients `(3.4445, −4.7750, 2.0315)` it drives any starting spectrum into a tight band of singular values near 1 (≈0.7–1.3) in five steps — and, faithfully, *does not* tighten further with more steps. That band, not exact orthogonality, is the design.
- **All seven optimizers** train the two-spirals task to >99% accuracy (Muon, Adam, Lion) without divergence; plain SGD lags at a fixed learning rate — the pedagogical point of module 04.
- **The conditioning sweep** in module 03 reproduces the textbook result: gradient descent's iteration count grows roughly linearly with κ, while Muon stays nearly flat.

These are the same primitives optimization researchers reason about — shrunk to a scale you can hold in your head and watch step in real time.

## The engine

A small from-scratch numerics core written for this page:

- **Dense linear algebra**: `matmul`, `transpose`, scale/add, Frobenius norm, Gram–Schmidt **QR**, and a **Jacobi symmetric eigensolver** used to extract singular values for the spectrum plots.
- **Newton–Schulz orthogonalization** — the quintic `X ← aX + (bA + cA²)X` with `A = XXᵀ`, operating on the tall orientation for stability.
- **A 3-layer MLP** with hand-derived backprop (ReLU + softmax cross-entropy), trained full-batch and chunked across animation frames so the UI stays live.
- **Seven optimizers** in two flavors: elementwise (for the 2-D landscapes) and matrix-aware (for the MLP, where Muon orthogonalizes weight matrices and falls back to Adam for biases — the real-world split).

```
Stack:  single index.html · vanilla JS · Canvas 2D · dark UI · 0 dependencies
Math:   Newton–Schulz · Jacobi eig/SVD · QR · manual MLP autodiff · 7 optimizers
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

- Keller Jordan et al., *Muon: An optimizer for the hidden layers of neural networks* (2024) and the `modded-nanogpt` speedrun
- Bernstein & Newhouse, *Modular Norm* / *Old Optimizer, New Norm* — the spectral / steepest-descent view that explains why orthogonalized updates make sense
- Higham, *Functions of Matrices* — Newton–Schulz iteration and the matrix sign/polar decomposition
- Chen et al., *Symbolic Discovery of Optimization Algorithms* (Lion, 2023)
- Kingma & Ba, *Adam* (2015); Sutskever et al., *On the importance of initialization and momentum* (2013)

---

*Part of a daily web-app series. Built 2026-06-18. MIT License.*
