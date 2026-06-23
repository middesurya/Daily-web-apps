# MuonLab — The Geometry of Optimization

> An interactive, zero-dependency laboratory for the **geometry of how neural networks are optimized**. It rebuilds **Muon** — the orthogonalizing optimizer that rewrote the *NanoGPT speedrun* leaderboard and now trains frontier LLMs at ~2× the efficiency of AdamW — from a single matrix up to a trained network. Every number on every panel is **real computation, running live in your browser**. No frameworks, no WebGL, no network calls.

In late 2024 a deceptively simple optimizer started topping the public **NanoGPT speedrun** (the open Bay-Area competition to train a GPT-2-grade model to a fixed validation loss as fast as possible on 8×H100). Its trick is geometric: before each step it **orthogonalizes the update matrix** with a few iterations of a tuned polynomial, so every direction in weight space advances at a comparable rate instead of letting a handful of dominant directions hog the step. By 2025 the same idea — **Muon**, "MomentUm Orthogonalized by Newton-schulz" — had scaled to multi-billion-parameter language models.

**Live:** open `index.html` — that's the whole app.

---

## The six modules

The lab is a curriculum: from a single matrix, to an ill-conditioned landscape, to a real trained network, to the speedrun that made the idea famous.

| # | Module | What you do | The result it makes concrete |
|---|--------|-------------|------------------------------|
| 01 | **Newton–Schulz** | Iterate the odd quintic `g(x)=ax+bx³+cx⁵` on a real matrix; tune the coefficients | Every singular value is driven into a tight band near 1 — orthogonalization **without an SVD** |
| 02 | **The Bowl** | Race SGD / Momentum / Adam down an ill-conditioned (optionally rotated) quadratic | The steepest-descent direction is *not* the way to the minimum; preconditioning is the cure |
| 03 | **Rotation Invariance** | Fit a weight matrix to an ill-conditioned linear map; sweep κ with/without rotation | Adam's per-coordinate scaling **degrades when conditioning is off-axis**; Muon's spectral scaling stays flat |
| 04 | **The Update Spectrum** | Watch the singular-value spectrum of a layer's step during training | The raw gradient spans **hundreds-to-one**; Muon flattens it to **~2-to-1** — the "rare directions" amplified |
| 05 | **The Spiral Race** | Train a real 2-layer ReLU net four ways at once on interlocking spirals | A live decision boundary + honest loss curves (on a small toy the optimizers finish close) |
| 06 | **The Speedrun** | Walk the NanoGPT-speedrun arc, trick by trick | Where Muon was forged, and why SF labs now treat the optimizer as part of the architecture |

Modules **03** and **04** are the scientific payoff; **02** builds the intuition that makes them land.

---

## Why it's more than a demo

Everything is **real linear algebra**, and each claim below was checked offline before shipping:

- **Newton–Schulz** with Keller Jordan's tuned coefficients `(3.4445, −4.7750, 2.0315)` drives the singular values of a random matrix into `[0.68, 1.13]` after 5 steps — verified against a real Jacobi SVD.
- The **scalar quintic map** applied to singular values matches the full **matrix** orthogonalization to `1e-7`.
- On an ill-conditioned least-squares problem, **SGD's** steps-to-target grow with the condition number, while **Adam** and **Muon** stay flat — until you **rotate** the conditioning, at which point **Adam degrades and Muon does not**.
- During training, a layer's **raw-gradient** singular-value spread of `~670×` collapses to `~2×` after orthogonalization; effective rank jumps from `~1` to nearly full.
- The **spiral classifier** reaches **100%** accuracy, trained live, with hand-derived backprop (gradient-checked to `1e-9`).

## The engine

A compact, from-scratch matrix engine written for this page:

- Dense `Float64Array` matrices with `matmul`, `transpose`, `axpy`, Frobenius norm.
- **Newton–Schulz** quintic orthogonalization (the matrix-sign / polar-factor approximation at Muon's core).
- A symmetric **Jacobi eigensolver** → exact singular values, for the spectra and the orthogonality checks.
- Four **optimizers** — SGD, Heavy-ball momentum, Adam, and Muon (Nesterov momentum → Newton–Schulz → RMS-matched step).
- A tiny **2-layer MLP** with hand-coded backprop, trained chunked across animation frames so the UI stays responsive.

```
Stack:  single index.html · vanilla JS · Canvas 2D · dark UI · 0 dependencies
Math:   Newton–Schulz orthogonalization · Jacobi SVD · 4 optimizers · 2-layer MLP
```

## Run locally

It's a static file — just open it:

```bash
# any of:
open index.html
python3 -m http.server 8000   # then visit http://localhost:8000
```

## Sources & further reading

- Keller Jordan, [*Muon: An optimizer for hidden layers in neural networks*](https://kellerjordan.github.io/posts/muon/) (2024)
- [KellerJordan/modded-nanogpt](https://github.com/KellerJordan/modded-nanogpt) — the speedrun repository
- Bernstein & Newhouse, [*Old Optimizer, New Norm: An Anthology*](https://arxiv.org/abs/2409.20325) — the spectral-norm / steepest-descent view
- Moonshot AI, [*Muon is Scalable for LLM Training* (Moonlight)](https://arxiv.org/abs/2502.16982)
- Andrej Karpathy, [nanoGPT](https://github.com/karpathy/nanoGPT) / [llm.c](https://github.com/karpathy/llm.c) — the speedrun baseline

*Timeline figures in Module 06 are illustrative of the publicly documented leaderboard arc, not a verbatim record table. The mathematics in Modules 01–05 is exact and computed in your browser.*

---

*Part of a daily series of single-file, scientifically-grounded web apps. Built with Claude Code.*
