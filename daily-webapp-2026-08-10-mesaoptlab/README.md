# MesaOptLab — Watch a Transformer Learn to Run Gradient Descent

> A transformer that solves a task **in-context** — with no weight updates — must be running a learning algorithm *inside its forward pass*. This lab trains a real linear-attention transformer **live in your browser** and shows that the algorithm it discovers **is gradient descent**. No frameworks, no WebGL, no network calls. Every number is real Float64 computation, gradient-checked offline.

**Live:** open `index.html` — that's the whole app.

---

## The idea: mesa-optimization

In 2023 a startling result landed and it has only grown through the 2026 interpretability wave (mechanistic interpretability was named an *MIT Technology Review* 2026 Breakthrough Technology, and "models that optimize inside themselves" is a central thread in Bay-Area safety and interpretability research): when you train a plain attention layer to solve regression problems **from context alone**, it doesn't memorize — it **discovers gradient descent** and executes it in its forward pass. A network becomes an *optimizer nested inside a network*: a **mesa-optimizer**. This reframed in-context learning, chain-of-thought, and test-time compute as *learned optimization*.

MesaOptLab reproduces the core results at a scale small enough to *watch the mechanism*, not just take it on faith.

### The setup

Each task is a fresh linear-regression problem. The model gets `N` context pairs as tokens and one query, and must predict the query's label with **no weight updates**:

```
tokens:  z₁=[x₁;y₁], z₂=[x₂;y₂], …, z_N=[x_N;y_N],  z_q=[x_q; 0]
          → one linear self-attention layer, read the query's y-slot → ŷ_q
```

Merged to its essential parameter, the readout of a single linear-attention layer is exactly

```
ŷ_q = Sᵀ Γ x_q ,   where  S = Σ_j y_j x_j   and Γ is a learnable d×d matrix.
```

Now take **one step of gradient descent** on the in-context least-squares loss, starting from `w = 0`:

```
w₁ = η · Σ_j y_j x_j = η S   ⟹   prediction  w₁·x_q = η Sᵀx_q
```

Identical, with **Γ = η·I**. Train the attention and Γ converges to exactly this. Let a full matrix Γ learn freely and it discovers **preconditioned** GD. Stack layers and you get **iterated** GD.

---

## The six modules

| # | Module | What you do | The result |
|---|--------|-------------|-----------|
| 01 | **The Meta-Task** | Draw the family of in-context regression problems (d=1) | See why a single forward pass must fit-then-predict internally |
| 02 | **Attention Trains** | Train the linear-attention matrix Γ live by GD on the meta-loss | The loss falls; **Γ collapses onto a scaled identity** — vanilla GD |
| 03 | **Forward Pass ≡ GD** | Probe the trained model on fresh tasks vs explicit GD | Every point lands on the diagonal, **R² ≈ 0.997**; the implicit η is read out |
| 04 | **Depth = Iterations** | Slide the number of layers K | K layers = K GD steps; the in-context weight estimate marches to w\* |
| 05 | **Learned Preconditioning** | Train a full Γ on ill-conditioned data | Γ **reconstructs the whitening matrix Σ⁻¹** (cos ≈ 0.93) — second-order GD |
| 06 | **Mesa-Optimizer Arena** | Benchmark vs GD baselines and Bayes-optimal ridge | The learned single step **dominates naive 1-step GD everywhere**; depth is the gap to Bayes |

Modules **03–06** solve the meta-objective to its global optimum (the exact endpoint of training — the meta-loss is a convex quadratic in Γ). Module **02** shows the live gradient-descent dynamics reaching it.

---

## Why it's more than a demo

Everything is **real computation, verified offline** (`node verify.mjs`), and re-checked live in a headless browser:

- **Gradient check.** Hand-derived gradients of the meta-loss match numerical differentiation to `max rel err ≈ 3e-10` — autodiff quality.
- **Forward pass ≡ GD.** When the attention is constrained to the exact GD form, its prediction matches an explicit gradient-descent step to **RMSE ≈ 2×10⁻¹⁶** — floating-point machine precision. Trained freely on isotropic data it still lands at **R² ≈ 0.997**.
- **GD++.** On ill-conditioned data a full Γ beats the best scalar step (vanilla GD) and aligns with Σ⁻¹ at cosine **0.98–1.00** (closed-form optimum) — the transformer reconstructed feature geometry it was never given.
- **Depth = iterations.** Query error decreases monotonically with the number of layers, matching K-step gradient descent step-for-step.

These are the actual primitives behind in-context learning — shrunk to a scale you can hold in your head and watch train in a fraction of a second.

## The engine

A compact, dependency-free numerical stack, all in `index.html`:

- **Seeded RNG** (mulberry32 + Box–Muller) so every experiment is reproducible.
- **Flat-array linear algebra**: mat-vec, mat-mul, Gauss–Jordan inverse, Gram–Schmidt orthogonalization, log-spaced anisotropic covariance construction.
- **The model** `ŷ = Sᵀ Γ x_q` with hand-derived, gradient-checked gradients.
- **Two trainers**: an iterative full-batch GD trainer (for the live animation in module 02) and a closed-form solver of the convex meta-loss (the converged optimum, used in modules 03/05/06).
- **Reference optimizers**: explicit K-step preconditioned gradient descent, closed-form ridge regression (the Bayes-optimal predictor), and power-iteration Hessian spectral norms for stable step sizes.

`verify.mjs` is the standalone offline proof — the same math, run in Node, printing all four checks.

---

## Run it

```bash
# just open it
open index.html

# reproduce the offline proof
node verify.mjs
```

## References

- von Oswald et al., *Transformers learn in-context by gradient descent* (2023)
- Akyürek et al., *What learning algorithm is in-context learning?* (2023)
- Ahn et al., *Transformers learn to implement preconditioned gradient descent for in-context learning* (NeurIPS 2023)

## License

MIT © 2026. Built with Claude Code. Part of the daily-webapp series at [github.com/middesurya](https://github.com/middesurya).
