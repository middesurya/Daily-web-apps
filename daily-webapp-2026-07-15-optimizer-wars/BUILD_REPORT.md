# Build Report — Optimizer Wars (2026-07-15)

## What shipped

A single-file, zero-dependency interactive laboratory (`index.html`, ~1000 lines) that trains real neural networks in the browser to teach the modern optimizer wave, centered on **Muon** and its Newton-Schulz orthogonalization. Five modules: The Race, Loss Landscapes, Newton-Schulz, LR Robustness, Field Guide.

## Process

1. **Discover / dedupe.** Inspected the profile (scoped repo) — found one prior build, `MechInterpLab` (interpretability). Deliberately chose a *different* AI subfield: the training rule itself, riding the Muon / nanoGPT-speedrun trend that dominated X and Bay-Area ML in 2025.
2. **Verify-first.** Wrote the numerical core (`core.js`) and a Node test harness *before any UI*. This caught the real behavior of Newton-Schulz early.
3. **Build UI around verified code.** Copied the exact verified functions into the single-file app; added canvas renderers and controls.
4. **Browser verification.** Drove all five tabs with Playwright; fixed every runtime error to zero.

## Verified numerics (offline, Node)

| Check | Result |
|---|---|
| MLP backprop vs. finite differences (max rel err) | **1.6 × 10⁻⁸** ✓ |
| Newton-Schulz condition number, 8×8 random matrix | 96× → **1.6×** ✓ |
| Newton-Schulz on tall (16×2) matrix | singular values → band near 1 ✓ |
| SGD / Momentum / Adam / Muon on two-moons | all drive loss to ~0 ✓ |
| Muon step-scale tuning | swept; `0.03·√max(r,c)` converges cleanly ✓ |

## Bugs found and fixed during verification

1. **Newton-Schulz "failed" my first test** — because my tolerance was wrong, not the math. The Jordan quintic intentionally lands singular values in a *band* near 1 (≈0.7–1.1), not exactly 1; it's a cheap approximation to the polar factor, by design. Loosened the assertion to match the real behavior.
2. **Muon barely trained** — step scale was ~10× too large (`0.2·√n`). Swept it in Node; `0.03·√n` gives clean convergence.
3. **`createImageData(0,0)` crash** — the Loss-Landscapes canvas was drawn at boot while its tab was hidden (zero size). Guarded all size-zero draws and stopped drawing hidden tabs at boot.
4. **Messy wall-bouncing trajectories** on Rosenbrock — optimizers that diverged were clamped to the plot edges and drew long crisscrossing lines. Fixed by *freezing* a trajectory at its last in-bounds point instead of clamping, plus per-surface LR scaling for legibility.

## Carry-forward lessons (for CLAUDE.md)

- **Verify the numerical core in Node before building any UI.** Every real bug here was in the math/tuning layer; catching them headless was far faster than through the DOM.
- **When a math test fails, check whether the *test* encodes the right expectation.** Newton-Schulz was correct; my tolerance wasn't. Know the algorithm's actual guarantee before asserting on it.
- **Any canvas can be drawn at zero size** when its tab/section is hidden (`display:none`). Guard `fit()` consumers with a `w<4||h<4` early-return, and don't render hidden tabs on boot.
- **For trajectory/particle visualizations, freeze on divergence** rather than clamping to bounds — clamping produces long spurious lines that read as bugs.
- **Tune stochastic-training hyperparameters with a headless sweep**, not by eyeballing the animation.

## Deployment

Static `index.html` + `vercel.json` (`{"cleanUrls": true}`). No build step, no server, no external requests — deployable to any static host as-is. Committed to the working branch as `daily-webapp-2026-07-15-optimizer-wars/`.
