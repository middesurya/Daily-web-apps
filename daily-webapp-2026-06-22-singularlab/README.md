# SingularLab — Singular Learning Theory & Developmental Interpretability

> An interactive, zero-dependency laboratory for **Singular Learning Theory** (SLT) — the geometric science of *why* neural networks generalize, *how* they learn in stages, and *when* their capabilities snap into existence. Every estimate in this app is **computed live in your browser**: real SGLD posterior sampling, real Local Learning Coefficient estimation, real Monte-Carlo volume scaling. No frameworks, no WebGL, no network calls.

Mechanistic interpretability asks *what features and circuits a network contains*. SLT asks the prior, deeper question: ***what shape is the loss landscape, and how does that shape govern what the network learns and when?*** The answer reframes generalization, gives us a scalar that measures a model's effective complexity as it trains, and offers the cleanest mechanistic account we have of **emergence**.

**Live:** open `index.html` — that's the whole app.

---

## Why this, why now

For two decades Sumio Watanabe's *Singular Learning Theory* sat in the mathematical-statistics literature, largely unread by ML. In the last two years it became a center of gravity for Bay-Area alignment research. **Timaeus** and the **devinterp** community turned its central invariant — the **real log canonical threshold (RLCT)** — into a quantity you can *measure* on a real network via Stochastic Gradient Langevin Dynamics, and used it to watch language models pass through distinct developmental stages (*Embryology of a Language Model*; *Programs as Singularities*, Murfet et al., 2025).

The thesis circulating on X across the alignment community: **if intelligence emerges in phase transitions, we need an instrument that can detect them before deployment.** This lab builds that instrument from first principles, small enough that the mechanism stays legible — you train the networks, you run the sampler, you read the coefficient.

---

## The six modules

The lab is a single arc: from the *geometry* of a singular minimum, to a measurable *instrument*, to its use as an *early-warning system* for capability jumps.

| # | Module | What you do | The SLT result it reproduces |
|---|--------|-------------|------------------------------|
| 01 | **Degeneracy** | Drag two weights of a toy network across its loss landscape | Minima are connected **manifolds**, not isolated points; on them the Hessian is rank-deficient — the defining mark of a *singular* model |
| 02 | **The RLCT** | Monte-Carlo the volume of near-minimal parameters | Volume `V(t) ∝ t^λ` recovers the learning coefficient: **λ ≈ ½ for the singular model vs 1 = d/2 for the regular one** |
| 03 | **Local Learning Coefficient** | Train an MLP, then run SGLD around `w*` | The devinterp estimator `λ̂ = nβ(E[Lₙ] − Lₙ(w*))` converges live; λ̂ stays far below d/2 |
| 04 | **Developmental stages** | Track λ̂ across training time | Effective complexity climbs in **plateaus and jumps** — each jump a developmental stage where the network reorganizes |
| 05 | **Free energy** | Sweep network width under two selection criteria | Singular-aware **WBIC** finds a model that fits; parameter-counting **BIC** over-penalizes and picks one that is too small |
| 06 | **Phase transitions** | Sample the posterior and grow the dataset | As data crosses `n*`, the posterior **jumps** from a simple singularity to a complex one — a free-energy account of emergence |

Modules **03–05** share the same trainable MLP and the same SGLD estimator, so the instrument you build in 03 is the one you reuse to do science in 04 and 05.

---

## Why it's more than a demo

Everything is **real computation**, verified offline before shipping:

- **Module 02** recovers a log-log volume-scaling slope of **≈1.01 for the regular bowl** (theory `d/2 = 1`) and **≈0.4–0.5 for the singular product model** (theory `λ = ½`, with a multiplicity-2 log-correction that visibly bends the tail).
- **Module 03** trains a `1→H→1` tanh net to `L* < 1e-3`, then estimates λ̂ from a localized SGLD chain. Across widths the parameter count `d` explodes (d/2 = 6.5 → 9.5 → 15.5) while λ̂ stays small (≈1.0 → 0.7 → 0.3) — the central SLT fact that **effective dimension ≪ parameter count**, and that extra width makes minima *more* degenerate.
- **Module 05** reproduces the model-selection split cleanly: on the same data, **WBIC settles on a well-fitting width while BIC collapses to the smallest model**, because BIC pays a flat penalty per parameter whether or not that parameter does any work.

These are the actual primitives the devinterp program runs on transformers — shrunk to a scale you can hold in your head and watch converge in seconds.

## The engine

Written from scratch for this page, ~600 lines of vanilla JS:

- A **tiny MLP** (`1→H→1`, tanh) with hand-derived backprop and an **Adam** optimizer.
- A **Stochastic Gradient Langevin Dynamics** sampler implementing the localized, tempered posterior `p(w) ∝ exp(−nβ Lₙ(w) − γ/2‖w−w*‖²)` at WBIC temperature `β = 1/log n`.
- The **Local Learning Coefficient** estimator `λ̂(w*) = nβ(E[Lₙ] − Lₙ(w*))` (Lau, Murfet & Wei) with burn-in and running-mean convergence traces.
- A seeded **mulberry32** RNG so every run is reproducible.
- Heavy loops (training + per-checkpoint LLC estimation in module 04) are **chunked across animation frames**, so the UI never freezes.

```
Stack:  single index.html · vanilla JS · Canvas 2D · dark UI · 0 dependencies
Math:   SGLD · WBIC/free energy · RLCT volume scaling · Hessian degeneracy
Models: 1→H→1 tanh MLP · two-parameter singular & regular toy models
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

- S. Watanabe, *Algebraic Geometry and Statistical Learning Theory* (2009) — the foundational monograph
- S. Watanabe, *A Widely Applicable Bayesian Information Criterion* (WBIC, 2013)
- E. Lau, D. Murfet, S. Wei, *Quantifying degeneracy in singular models via the Local Learning Coefficient* (2023)
- G. Wang, G. Baker, A. Gordon, D. Murfet, *The Developmental Landscape of In-Context Learning* / *Embryology of a Language Model* (2025)
- D. Murfet, W. Troiani, *Programs as Singularities* (2025)
- Timaeus / `devinterp` — the open-source toolkit this lab rebuilds in miniature

---

*Part of a daily web-app series. Built 2026-06-22. MIT License.*
