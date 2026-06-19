# MuonLab — The Geometry of Optimization

> An interactive, zero-dependency laboratory for **Muon**, **Newton–Schulz orthogonalization**, and the
> **non-Euclidean geometry** of modern neural-network training. Every matrix, every optimizer, and every
> training run is **real computation in your browser** on a hand-written numerical engine. No frameworks,
> no WebGL, no network calls.

In 2026 the fastest way to train a neural network stopped being a better learning rate — it became a better
*geometry*. **Muon** (MomentUm Orthogonalized by Newton-schulz), introduced by Keller Jordan and collaborators
and now ubiquitous across the Bay Area training scene (the nanoGPT speedruns, Moonshot's Kimi K2), throws away
the element-wise thinking of Adam. It treats each weight **matrix** as a single geometric object and takes the
steepest-descent step under the **spectral norm** — which turns out to mean *orthogonalizing the gradient* via
an on-the-fly Newton–Schulz iteration. This lab rebuilds that idea from first principles, small enough that the
*mechanism* stays legible.

**Live:** open `index.html` — that's the whole app.

---

## The four modules

| # | Module | What you do | The idea it makes visible |
|---|--------|-------------|---------------------------|
| 01 | **The Orthogonalizer** | Feed a matrix with a chosen condition number into the Newton–Schulz quintic and step through it | Singular values collapse from a wide spread toward 1 — the **orthogonal polar factor**, computed with nothing but matrix multiplies |
| 02 | **Norm Geometry** | Drag a 2-D gradient against ℓ² and ℓ∞ unit balls; whiten a real matrix gradient | Every optimizer is a *choice of norm*. GD = ℓ², Adam ≈ ℓ∞ (sign), **Muon = spectral norm** → orthogonalize |
| 03 | **The Optimizer Race** | Train one real MLP four ways (SGD · Momentum · AdamW · Muon) live, on spiral / moons / rings | Loss curves and decision boundaries forming side by side from an identical initialization |
| 04 | **Spectral Health** | Instrument Adam vs Muon and watch the **singular-value spectrum of every update** they apply | Adam's updates are spectrally *spread*; Muon's are **whitened** by Newton–Schulz. The condition number κ tells the story live |

The network in modules 03 and 04 is the same architecture (`2 → 24 → 24 → 3`, ReLU, cross-entropy) so the
geometry story and the learning story are told on one model. Module 04 monitors the square **24×24** hidden
weight, where the spectral difference is dramatic.

---

## Why it's more than a demo

Everything is **real computation**, verified offline before shipping:

- **Newton–Schulz** uses Keller Jordan's exact quintic coefficients `(3.4445, −4.7750, 2.0315)`. It drives the
  singular-value spectrum into a tight band around 1 — the well-known *intentional* behavior of these
  coefficients (tuned for fast convergence to a *neighborhood* of 1, not exact orthogonality).
- **Singular values** come from a hand-written Jacobi eigensolver on AᵀA — no library calls.
- **`condMatrix`** builds matrices with an *exact* prescribed condition number via Gram–Schmidt orthonormal
  factors (verified: requesting κ = 4, 10, 30 yields 4.00, 10.00, 30.00).
- **The MLP** trains with hand-written reverse-mode backprop, chunked across animation frames so the UI stays
  live. On the spiral it reliably reaches **>98% accuracy** for every optimizer.
- **The whitening claim is measured, not asserted.** A typical raw gradient here has a singular-value spread of
  ~6×; after Newton–Schulz it compresses toward ~1.6×. On the 24×24 hidden layer, Adam's update condition
  number sits around 130–170 mid-training while Muon's drops to ~10–40 — and you watch κ separate live.

## The engine

A compact numerical core written for this page:

- **Matrix lib** — `matmul`, `transpose`, `axpy`, `scale`, Frobenius norm, Gaussian sampling.
- **Newton–Schulz** quintic iteration with automatic transpose for tall/wide matrices.
- **Jacobi SVD** for singular-value spectra and (effective) condition numbers.
- **Optimizers** — SGD, classical momentum, AdamW (bias-corrected), and **Muon** (Nesterov momentum →
  Newton–Schulz orthogonalization → spectral-norm-scaled step), with biases falling back to Adam exactly as
  in the real implementation.
- A **3-layer MLP** with full manual backprop, training chunked across `requestAnimationFrame`.

```
Stack:  single index.html · vanilla JS · Canvas 2D · dark UI · 0 dependencies
Math:   Newton–Schulz orthogonalization · Jacobi SVD · spectral-norm steepest descent · in-browser backprop
```

## A note on honesty

This is a teaching instrument, not a benchmark. The models are tiny, the data is synthetic, and "wins" depend on
hyperparameters — Muon does not universally beat Adam on toys. What *is* robust, and what this lab makes visible,
is the **geometry**: orthogonalized updates whiten the spectrum, and that property is what the full-scale results
are built on. Adam is presented as "ℓ∞ steepest descent," an accepted intuition that is mildly idealized (Adam's
second-moment estimate is smoothed, not an exact sign).

## Run locally

It's a static file — just open it:

```bash
open index.html
python3 -m http.server 8000   # then visit http://localhost:8000
npx serve .
```

## Deploy

Ships as static hosting (e.g. Vercel) via the included `vercel.json`. No build step.

---

## Further reading

- Keller Jordan et al., *Muon: An optimizer for the hidden layers of neural networks* (2024) — the original write-up and nanoGPT speedrun.
- Bernstein & Newhouse, *Old optimizer, new norm: an anthology* / modular norms (2024) — steepest descent under operator norms.
- Liu et al., *Muon is Scalable for LLM Training* / Moonshot Kimi reports (2025) — Muon at frontier scale.
- *An Exploration of Non-Euclidean Gradient Descent: Muon and its Many Variants* (2025–26).
- N. Higham, *Functions of Matrices* — the Newton–Schulz iteration and polar decomposition.

---

*Part of a daily web-app series exploring the frontier of AI & computational science. Built 2026-06-19. MIT License.*
