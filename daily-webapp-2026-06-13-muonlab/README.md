# MuonLab — Modular & Spectral Optimization Laboratory

> An interactive, zero-dependency laboratory for **Muon**, **Newton–Schulz orthogonalization**, and the **spectral geometry** of neural-network training — the optimizer behind the nanoGPT speedrun records and Moonshot's trillion-parameter **Kimi K2**. Every optimizer trains **live in your browser** on a from-scratch linear-algebra engine. No frameworks, no WebGL, no network calls.

For a decade, **Adam** was the default. Then in late 2024 **Keller Jordan** opened the [nanoGPT speedrun](https://github.com/KellerJordan/modded-nanogpt) with **Muon** — an optimizer that takes the momentum of each weight *matrix* and **orthogonalizes** it with a cheap Newton–Schulz iteration before stepping. By 2025 it was training frontier models. The reason it works is beautiful and was hiding in plain sight: **different optimizers are steepest descent under different norms**, and Muon is steepest descent under the **spectral norm** — the natural geometry of a linear layer.

This lab rebuilds the whole story from scratch, small enough that the *mechanism* stays legible.

**Live:** open `index.html` — that's the whole app.

---

## The whole Muon update (this is all of it)

```text
M  ←  μ·M + G                              # momentum of the gradient G
O  ←  NewtonSchulz₅(M)                     # orthogonalize: push every singular value → 1
W  ←  W − η·√(max(dₒᵤₜ,dᵢₙ))·O             # step with a spectrally-normalized update
```

Muon uses **less** memory than Adam (no variance buffer) yet matches or beats it — because orthogonalization is a better-motivated preconditioner for the matrix-shaped parameters that dominate a transformer.

---

## The six modules

A curriculum: each module builds the intuition the next one needs, from the geometry of a single step up to the headline ill-conditioning result.

| # | Module | What you do | The result it reproduces |
|---|--------|-------------|--------------------------|
| 01 | **Steepest Descent** | Drag a start point on an ill-conditioned valley; switch the trust-region **norm** | GD (L2), sign-descent (L∞ ≈ Adam) and coordinate-descent (L1) fall out of the *same* loss — an optimizer is a choice of geometry |
| 02 | **Newton–Schulz** | Watch the quintic iteration flatten any singular-value spectrum; compare Muon's coefficients vs the classic cubic | Muon's tuned quintic slams the spectrum into ≈[0.7, 1.3] in ~5 steps; the cubic (1.5, −0.5) converges to *exactly* 1 but needs ~10+ |
| 03 | **Training Arena** | Train a real 2-layer ReLU net with SGD, Adam & Muon **simultaneously**; crank input anisotropy | Live loss curves + decision boundary; Muon matches adaptive Adam using **only momentum** and stays robust as conditioning worsens |
| 04 | **Update X-Ray** | SVD the actual weight-**update** each optimizer would apply to one gradient | Adam equalizes *per-coordinate* magnitudes but leaves the spectrum skewed; **Muon flattens the spectrum itself** (highest effective rank) |
| 05 | **Spectral Control** | Sweep gradient scale and layer width; read the **operator norm** of each step | Muon's step has a fixed spectral norm regardless of gradient scale **or width** — the modular-norm story behind hyperparameter (μ-) transfer |
| 06 | **Ill-Conditioning Race** | Learn `W₂W₁ → T` for a target with condition number **κ**, cosine schedule | Turn κ up: **SGD diverges, Adam plateaus, Muon still drives the loss to zero** — the in-browser miniature of the speedrun result |

Modules **03** and **06** train end-to-end with the *same* from-scratch optimizers; **02** and **04** share the same Newton–Schulz kernel and Jacobi SVD.

---

## Why it's more than a demo

Everything is **real computation**, verified offline in Node before shipping:

- **Newton–Schulz** reproduces the documented Muon behavior exactly: Frobenius-normalization keeps σ ≤ 1 (stability), and the tuned quintic bends the spectrum into a tight band ≈[0.7, 1.3] in ~5 steps — an *approximate* orthogonalization traded for speed. The classic cubic converges to σ = 1 to 3 decimals in ~10 steps.
- **The Update X-Ray** measures a real jump in effective rank under orthogonalization — a skewed full-rank gradient (eff. rank ≈ 4.4 / 8) becomes near-isotropic (eff. rank ≈ 7.9 / 8).
- **Spectral control** is verified: a Muon step's operator norm stays ≈ constant while the gradient norm swings over three orders of magnitude.
- **The race** reproduces the headline: at **κ = 300** with a cosine schedule, SGD diverges (NaN) and Adam stalls (~10⁺), while Muon converges to ~10⁻⁵.

These are the actual primitives optimizer researchers use — shrunk to a scale you can hold in your head and watch run in seconds.

## The engine

A small linear-algebra core written for this page, in vanilla JS:

- **Symmetric-Jacobi eigensolver** → singular values of any small matrix (no external SVD).
- **Newton–Schulz orthogonalization** (Muon's `zeropower`), with switchable quintic/cubic/custom coefficients.
- **From-scratch optimizers** — SGD+momentum, Adam/AdamW, and Muon — plus manual 2-layer-MLP backprop and a deep-linear factorization objective.
- Spectrum diagnostics: **effective rank** (`exp` of singular-value entropy), **stable rank**, condition number, operator norm.
- Training is **chunked across animation frames**, so the UI stays responsive while models learn.

```
Stack:  single index.html · vanilla JS · Canvas 2D · dark UI · 0 dependencies
Math:   Jacobi SVD · Newton–Schulz · SGD/Adam/Muon · MLP backprop · deep-linear factorization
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

- Keller Jordan, *Muon: An optimizer for hidden layers in neural networks* (2024) — and the `modded-nanogpt` speedruns
- Jeremy Bernstein & Laker Newhouse, *Deriving Muon* / *Modular Duality in Deep Learning* (2024–2025)
- Bernstein et al., *Old Optimizer, New Norm: An Anthology* — optimizers as steepest descent under a norm
- Moonshot AI, *Kimi K2* technical report — MuonClip at trillion-parameter scale
- Essential AI, optimizer pre-training benchmarks (2025)

---

*Part of a daily web-app series. Built 2026-06-13. MIT License.*
