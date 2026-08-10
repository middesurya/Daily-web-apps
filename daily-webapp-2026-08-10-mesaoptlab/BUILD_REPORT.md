# Build Report — MesaOptLab (2026-08-10)

## Idea selection

Scanned the existing github.com/middesurya portfolio (100+ repos, ~30 in the `daily-webapp-*` "Lab" series: interpretability, circuits, steering, induction heads, Mamba, KAN, Muon optimizer ×2, diffusion LMs, world models, grokking, energy-based transformers, latent reasoning, neuromorphic, TDA, hyperbolic/tropical/geometric-algebra nets, and more). The bar: zero-dependency, in-browser, *real* model training with from-scratch autodiff and offline-verified numerics.

To avoid duplication while staying on the 2026 mechanistic-interpretability / Bay-Area-AI trend, I picked a genuinely uncovered, deep, narrow niche: **mesa-optimization — "in-context learning *is* gradient descent."** It's distinct from the existing induction-heads work (copying ≠ optimizing), a landmark result still central to how the field reasons about ICL, reasoning, and test-time compute in 2026, and — critically for this portfolio's style — *numerically provable at toy scale*.

**Scoring:** Novelty 3/3 (unused niche), Feasibility 3/3 (closed-form + convex, fully verifiable), Wow 3/3 (forward pass ≡ GD to 1e-16), Learning value 3/3, Utility 2/3.

## What shipped

A single `index.html` (zero dependencies, Float64) with six interactive modules, plus `verify.mjs`, the standalone offline proof.

1. **The Meta-Task** — d=1 visualization of the in-context regression family (true line, least-squares fit, one-GD-step line, query).
2. **Attention Trains** — live full-batch GD training of the attention matrix Γ; loss curve + Γ heatmap; watch Γ collapse to a scaled identity.
3. **Forward Pass ≡ GD** — trained model vs explicit GD on unseen tasks; diagonal scatter, R² ≈ 0.997, implicit-η readout.
4. **Depth = Iterations** — K layers = K GD steps; w-space descent trajectory through loss contours + monotone in-context-loss-vs-depth curve.
5. **Learned Preconditioning** — full Γ on ill-conditioned data recovers Σ⁻¹ (cos ≈ 0.93), beats vanilla GD; side-by-side heatmaps.
6. **Mesa-Optimizer Arena** — sweep over context length; learned single step dominates naive 1-step GD everywhere, with 10-step GD and Bayes-optimal ridge showing what depth buys.

## Verification

- **Offline (`node verify.mjs`), all pass:**
  - Gradient check: analytic vs numerical, max rel err **3.15e-10**.
  - Isotropic ⇒ vanilla GD: trained linear-attn matches explicit 1-step GD to **RMSE 1.97e-16**; learned η matches closed-form optimum to **1.76e-15**; free Γ comes out scalar (off/diag energy 1.5e-2).
  - Anisotropic ⇒ GD++: full Γ beats scalar by ~13–41%.
  - Depth = iterations: query MSE monotone-decreasing in K.
- **In-browser (headless Chromium):** no console/page errors across all six modules; verdicts and stats render with correct values.

## Key decisions & lessons

- **Convex meta-loss ⇒ closed-form optimum.** `ŷ = Sᵀ Γ x_q` is *linear* in Γ, so the meta-loss is a convex quadratic. For the modules that display the *converged* result (03/05/06) I solve the normal equations directly — that IS the endpoint of training, and it fixed two weak results (R² 0.98→0.997; cos(Γ,Σ⁻¹) 0.52→0.93) that plain GD produced only because the meta-loss is itself ill-conditioned on anisotropic data (GD on Γ converges slowly along the very directions the story is about — an ironic but instructive pitfall). Module 02 keeps the iterative trainer to show live dynamics.
- **Honesty over flash.** First pass overclaimed "Γ ≈ Σ⁻¹" and "dominates everywhere." I probed the ground truth offline before writing copy: the closed-form optimum genuinely gives cos ≈ 0.98–1.00, and attention provably dominates a *fixed-η* single step (a special case of Γ) — so I reframed the baselines to make the true claim, not a lucky one. A diverging 10-step-GD baseline was fixed with per-task power-iteration step sizes.
- **Stable step sizes matter.** At short context the empirical Hessian exceeds the population one; a fixed step diverges. Power-iteration λmax per task gives a fair, stable baseline.
- Validated JS with `new Function(script)` before every commit; drove the real UI with playwright-core against the pre-installed Chromium.

## Stack

Pure HTML + vanilla JS (Float64, Canvas 2D). No build step, no dependencies shipped. `vercel.json`: `{"cleanUrls": true}`.
