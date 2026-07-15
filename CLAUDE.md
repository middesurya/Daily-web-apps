# Daily Web Apps — build memory

A running log of patterns and pitfalls learned while building the daily webapps in this repo. Read this before starting a new build.

## Repo model

- Each daily build lives in its own subdirectory: `daily-webapp-YYYY-MM-DD-<short-name>/`.
- Builds are self-contained, zero-dependency static apps (single `index.html` + `vercel.json`) unless a build genuinely needs more.
- **Dedupe against existing subdirectories before choosing an idea** — don't ship two apps in the same niche.

### Shipped so far

| Date | Name | Niche (avoid repeating) |
|---|---|---|
| 2026-05-31 | MechInterpLab | Mechanistic interpretability — superposition, SAEs, induction heads, causal tracing, steering |
| 2026-07-15 | Optimizer Wars | Optimizers / training dynamics — Muon, Newton-Schulz orthogonalization, LR robustness |

## Hard-won lessons

### Numerics & verification
- **Verify the numerical core in Node before writing any UI.** Extract the math into a module, gradient-check with finite differences (target < 1e-4), and assert the core algorithms behave. Every real bug in these builds was in the math/tuning layer — catching it headless is far faster than through the DOM.
- **When a math test fails, first check whether the *test* is wrong.** Newton-Schulz's quintic intentionally lands singular values in a *band* near 1 (~0.7–1.1), not exactly 1 — the assertion was wrong, not the algorithm. Know the algorithm's real guarantee before asserting.
- **Tune stochastic-training hyperparameters with a headless sweep**, not by watching the animation. (Muon's step scale was 10× off on first guess; a Node sweep found `~0.03·√max(r,c)`.)

### Browser / canvas
- **Any `<canvas>` inside a hidden section (`display:none`) has zero size.** Guard every `fit()`/draw consumer with an early return when `w<4||h<4`, and don't render hidden tabs at boot. `createImageData(0,0)` throws.
- **Always run the finished app in a real browser (Playwright) and drive every tab**, asserting zero `pageerror`/console errors. Use the pre-installed Chromium: `NODE_PATH=/opt/node22/lib/node_modules`, `chromium.launch()` (Playwright finds the browser via `PLAYWRIGHT_BROWSERS_PATH`; do not run `playwright install`).
- **For trajectory/particle visualizations, freeze on divergence** rather than clamping to bounds — clamping draws long spurious lines that read as bugs.

### Shipping mechanics
- Static HTML `vercel.json` = `{"cleanUrls": true}` only. No catch-all rewrites.
- Validate JS syntax before committing: extract the `<script>` and `new Function(src)` it in Node.
- Embed all data/logic inline; never `fetch()` in a static app; reload with the network off to confirm.
- Remove `node_modules` / `package*.json` (from any Playwright install) before committing.

### Environment notes (remote execution)
- The session's GitHub access is scoped to this single repo, and the agent proxy blocks unscoped GitHub API paths, `cli.github.com`, and other external hosts. Develop and push on the assigned working branch; don't rely on creating new repos or external deploys from inside the session.
