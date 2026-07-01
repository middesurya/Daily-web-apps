# SingularLab — Singular Learning Theory & Developmental Interpretability

> A zero-dependency, in-browser laboratory for **singular learning theory** (SLT) and **developmental interpretability** — the algebraic geometry and thermodynamics of the loss landscape. Every quantity is *computed live* from a hand-rolled numerics core: a seeded RNG, a Gaussian sampler, stochastic-gradient Langevin dynamics, and a deep-linear-network trainer. No frameworks, no WebGL, no network calls.

**Live:** open `index.html` — that's the whole app.

---

## Why this, and why now

Classical statistics assumes every model is **regular**: near the optimum the loss is a clean parabolic bowl, the Fisher information matrix is invertible, and complexity is counted by parameters (the BIC penalty is *d*/2·log *n*). **Neural networks violate every one of these assumptions.** Their loss landscapes are *singular* — laced with symmetries, flat valleys, and self-intersecting minima where the Fisher matrix collapses to lower rank.

Sumio Watanabe's **Singular Learning Theory** rebuilds statistics for exactly this case, and over 2024–2026 it became the theoretical backbone of the Bay-Area **developmental interpretability** program (Timaeus, Jesse Hoogland, Daniel Murfet, et al.): the effort to watch *structure form inside a network as it trains* by tracking a single geometric invariant — the **learning coefficient λ** (the real log canonical threshold). This lab reconstructs that machinery from scratch, small enough that the *mechanisms* stay legible.

It is the natural sequel to information geometry: SLT is what happens precisely when the Fisher information degenerates and the smooth statistical manifold picture breaks.

---

## The six modules

A curriculum that climbs from the geometry of a singular minimum to a live estimator you can run on a training network.

| # | Module | What you do | The result it reproduces |
|---|--------|-------------|--------------------------|
| 01 | **Singular Geometry** | Drag a probe over a loss surface and watch the Fisher matrix eigenvalues | For the product model `f = w₁w₂·x`, the Fisher matrix is **rank-1 everywhere** — det I ≡ 0. Regularity fails generically. |
| 02 | **The RLCT** | Monte-Carlo the volume of `{K < ε}` and fit its scaling | `V(ε) ∝ ε^λ (log 1/ε)^{m−1}` — the exponent is the **learning coefficient λ**, the log-curvature is its multiplicity **m**. |
| 03 | **Resolution** | Blow up a singularity into normal-crossing form | Hironaka's resolution: `σ(u,v)=(u,uv)` gives `λ = min_j (τ_j+1)/(2h_j)` — the *exact* λ, agreeing with Module 02's Monte-Carlo number. |
| 04 | **Free Energy** | Race two models by Bayesian free energy | Watanabe's `F_n = n·L₀ + λ·log n − (m−1)·log log n`. The complexity penalty is **λ**, not *d*/2 — Occam's razor from geometry. |
| 05 | **LLC via SGLD** | Run a Langevin chain around a trained point | The **local learning coefficient** estimator (Lau, Murfet, Wei & Furman 2023) recovers the *exact* 1/2k, far below the naive *d*/2. |
| 06 | **Developmental** | Train a deep linear network on a low-rank teacher | The **saddle-to-saddle staircase** (Saxe, McClelland & Ganguli): modes ignite one at a time; every plateau is a singularity the network escapes — a developmental **phase transition**. |

Modules 05 and 06 both lean on the SGLD / training core, so the "measure λ inside a real model" story runs end-to-end.

---

## Why it's more than a demo — three independent cross-checks

The learning coefficient **λ** is computed *three different ways*, and they agree:

- **Module 02** estimates λ empirically, by Monte-Carlo volume scaling of the sublevel set (with the known multiplicity term subtracted so the log–log slope recovers λ cleanly). For `K = w₁²w₂²`, fit λ̂ ≈ 0.51 vs exact 0.5.
- **Module 03** derives the *same* λ exactly, from algebraic geometry — a blow-up turning the singular loss into a normal-crossing monomial and reading λ off the exponents.
- **Module 05** recovers it *again* from a stochastic Langevin chain, with no ground truth at all. For the 1-D model `wᵏ` the SGLD-LLC lands on **1/2k to within ~0.006** — and always well below the *d*/2 a regular analysis would report.

For the 1-D monomial the estimator is provably exact: under the tempered posterior `∝ exp(−a·w^{2k})`, one has `E[a·w^{2k}] = 1/(2k) = λ` identically. The lab lets you watch that identity emerge from an actual sampler.

---

## The engine

A small, transparent numerics core written for this page — no libraries:

- **`mulberry32`** seeded RNG + **Box–Muller** Gaussian sampler (reproducible runs).
- **SGLD** — stochastic-gradient Langevin dynamics on the tempered, localized posterior `exp(−nβ·Lₙ(w) − ½γ‖w−w*‖²)`, with WBIC inverse temperature `β = 1/log n`.
- **Deep linear trainer** — full-batch gradient descent on `½‖W₂W₁ − T‖²`, with per-mode alignment tracking to expose the saddle-to-saddle dynamics.
- **Closed-form 2×2 eigensolver** for the Fisher information; **Monte-Carlo** sublevel-set volumes; all plotting on raw **Canvas 2D**.

```
Stack:  single index.html · vanilla JS · Canvas 2D · dark UI · 0 dependencies
Objects: singular potentials · SGLD sampler · deep linear network · free-energy asymptotics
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

- S. Watanabe, *Algebraic Geometry and Statistical Learning Theory* (Cambridge, 2009) — the foundational text.
- S. Watanabe, *A Widely Applicable Bayesian Information Criterion* (WBIC), JMLR 2013.
- E. Lau, D. Murfet, S. Wei, Z. Furman, *Quantifying degeneracy in singular models via the learning coefficient* (2023) — the SGLD-LLC estimator in Module 05.
- A. Saxe, J. McClelland, S. Ganguli, *Exact solutions to the nonlinear dynamics of learning in deep linear neural networks* (ICLR 2014) — the staircase in Module 06.
- J. Hoogland, G. Wang, et al. / **Timaeus**, *Developmental Interpretability* — the research program this lab is a hands-on companion to.
- *Mechanistic Interpretability* — MIT Technology Review, 10 Breakthrough Technologies 2026.

---

*Part of a daily web-app series. Built 2026-07-01. MIT License.*
