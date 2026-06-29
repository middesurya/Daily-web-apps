# SingularLab — Singular Learning Theory & Developmental Interpretability

> An interactive, zero-dependency laboratory for **Singular Learning Theory** (SLT) and **developmental interpretability** — the science of the *geometry* of a neural network's loss landscape and how that geometry develops during training. Every estimate on this page is computed **live in your browser**: real Stochastic Gradient Langevin Dynamics chains, real gradient descent, a hand-written numerical toolkit. No frameworks, no WebGL, no network calls.

Classical statistics assumes every minimum is a clean parabolic bowl, so a model's complexity is just its parameter count. Neural networks break that assumption completely: their loss landscapes are *singular* — full of valleys, crossings and flat directions where whole sets of parameters are redundant. **Singular Learning Theory**, developed by Sumio Watanabe, is the algebraic-geometry-meets-Bayesian-statistics framework that measures this degeneracy with a single number, the **real log canonical threshold** λ (the RLCT). Its local, estimable cousin — the **Local Learning Coefficient (LLC)** — has become the engine of *developmental interpretability*, the Bay-Area-led ([Timaeus](https://devinterp.com), and the broader interpretability community) program tracing how structure *emerges* in models over training. Mechanistic interpretability was an *MIT Technology Review* 2026 Breakthrough Technology; SLT is the part of it that studies the landscape itself.

This lab rebuilds the core results from scratch, small enough that the *geometry* stays legible.

**Live:** open `index.html` — that's the whole app.

---

## The six modules

A curriculum, from the central object up to the 2024–25 research frontier.

| # | Module | What you do | The result it reproduces |
|---|--------|-------------|--------------------------|
| 01 | **The Singular Landscape** | Pick a canonical loss and **measure its RLCT** by Monte-Carlo volume scaling `V(ε) ∝ ε^λ` | λ < d/2 for singular models; the normal-crossing singularity's multiplicity correction shows up as a measurable bias |
| 02 | **Local Learning Coefficient** | Run a live **SGLD** chain localized at the singularity; watch λ̂ = nβ(⟨L⟩−L*) converge | The exact devinterp estimator (Lau–Murfet–Wei), recovering the analytic RLCT |
| 03 | **Free Energy & Model Selection** | Tune two competing models; watch Watanabe's free energy `F = nL* + λ·log n − (m−1)·log log n` pick the winner as data grows | Why a *larger* singular network can beat a smaller regular one — and why generalization error = λ/n |
| 04 | **Developmental Stages** | Train a deep linear net and watch loss **plateau then snap** (saddle-to-saddle); fire an SGLD-LLC probe at any checkpoint | Structure forms in discrete developmental stages — the signature devinterp result |
| 05 | **Grokking: Two Minima** | Build a memorizing and a generalizing solution for the same data; **measure each one's LLC** | The generalizing solution has a strictly lower λ — the complexity gap that drives delayed generalization |
| 06 | **Refined LLC** | Mask the SGLD walk to subsets of weights for a **per-component** λ̂, early vs late in training | rLLC differentiation — the tool used to watch attention heads specialize into distinct roles |

Modules **02**, **04**, **05** and **06** all run the same `sgldLLC` estimator that is verified offline in `verify.js`.

---

## Why it's more than a demo

Everything is **real computation**, verified before shipping. Running `node verify.js` reproduces the canonical RLCTs two independent ways:

```
=== Volume-scaling RLCT (slope of log V vs log ε) ===
regular   λ=0.997  expected 1      line      λ=0.500  expected 0.5
crossing  λ=0.361  expected 0.5†   quartic   λ=0.499  expected 0.5
=== SGLD LLC estimate ===
regular   λ̂=1.026 ± 0.034          line      λ̂=0.516 ± 0.021
crossing  λ̂=0.368 ± 0.045†         quartic   λ̂=0.515 ± 0.042
```

† The normal-crossing loss `L=(w₁·w₂)²` has RLCT 1/2 **with multiplicity m=2**. The `(log 1/ε)^{m-1}` correction biases both naïve estimators downward to ≈0.36 — this is the real singularity revealing its multiplicity, and the lab calls it out rather than hiding it.

In the app:

- **Module 02**'s SGLD chain recovers λ ≈ 1.0 / 0.5 live, against the exact dashed line.
- **Module 04**'s deep linear net shows the textbook saddle-to-saddle **staircase**, and its SGLD probe reports λ̂ ≈ 18 for a 108-parameter network — most directions are degenerate.
- **Module 05** finds the memorizing solution carries **~6× the LLC** of the generalizing one (e.g. 1.26 vs 0.21) even though both fit the training data perfectly — a gap classical Hessian-based complexity cannot see.

These are the actual primitives SLT researchers use, shrunk to a scale you can watch run in seconds.

## The engine

A compact numerical toolkit written for this page, zero dependencies:

- **`sgldLLC`** — localized Stochastic Gradient Langevin Dynamics with the WBIC tempering `β = 1/log n` and a Gaussian localizer `γ`. Supports a coordinate **mask** for the refined (per-component) LLC. This is the genuine estimator behind the `devinterp` / `canonical-interp` packages.
- A reverse-mode **gradient** path for three model families: 2-D singular losses, a depth-3 **deep linear network** (with a from-scratch Jacobi **SVD** for effective-rank tracking), and a **tanh MLP** trained with **AdamW**.
- A self-contained auto-ranging **Chart** (lines / scatter / log axes) and a `viridis` loss-surface rasterizer, both on Canvas 2D.
- Long computations run inside `requestAnimationFrame` chunks so the UI never freezes.

```
Stack:  single index.html · vanilla JS · Canvas 2D · dark UI · 0 dependencies
Math:   SGLD · WBIC λ-estimator · volume scaling · AdamW · deep-linear GD · Jacobi SVD
```

## Run locally

It's a static file — just open it:

```bash
# any of:
open index.html
python3 -m http.server 8000   # then visit http://localhost:8000
```

Optional — reproduce the offline correctness check:

```bash
node verify.js
```

---

## References & background

- S. Watanabe, *Algebraic Geometry and Statistical Learning Theory* — the foundational text on singular models and the RLCT.
- Lau, Murfet, Wei et al., *The Local Learning Coefficient: A Singularity-Aware Complexity Measure* (arXiv:2308.12108) — the SGLD estimator implemented here.
- *Differentiation and Specialization of Attention Heads via the Refined Local Learning Coefficient* (arXiv:2410.02984) — the rLLC result behind Module 06.
- [Timaeus / Developmental Interpretability](https://devinterp.com) and the `devinterp` → `canonical-interp` tooling lineage.

*Educational reconstruction; the toy models are deliberately tiny so the mechanisms stay visible.*
