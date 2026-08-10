# Daily Webapp Builds — Patterns & Pitfalls

Learnings accumulated across the daily-webapp "Lab" series. Read before starting a new build.

## House style (what these repos are)

- **Zero-dependency, single `index.html`** interactive science/ML "Labs" that train **real models live in the browser** with from-scratch Float64 math. No frameworks, no WebGL, no network calls, no fetch.
- Each Lab reproduces a specific, narrow, cutting-edge research result at a scale small enough to *watch the mechanism*. Bar: **every quantitative claim is verified offline** (`node verify.mjs`) before shipping.
- Dark UI, tabbed modules (6 is the norm), Canvas 2D visualizations, live stats, an overview tab that states the thesis and the reveal up front.

## Idea selection

- **Check the existing portfolio first** (github.com/middesurya) and do NOT duplicate. The `daily-webapp-*` series already covers a huge span of ML/interp/optimization topics — search it before committing to a niche. (There are already two Muon-optimizer builds; don't add a third of anything.)
- Favor **narrow, deep, 2026-topical** niches (mechanistic interpretability, mesa-optimization, etc.) where the result is **numerically provable at toy scale**. Provability is what makes these Labs land.

## Build workflow that works

1. **Prove the science offline FIRST** (`verify.mjs` in Node) before any UI. Gradient-check every hand-derived gradient against numerical diff (target < 1e-5 rel err). If the core claim doesn't verify in Node, the app is built on sand.
2. Build `index.html` reusing the established CSS design system (see any prior Lab); give each new Lab a distinct accent color + logo but keep the structure.
3. Validate JS syntax with `node -e 'new Function(script)'` (extract the `<script>` block) before every commit.
4. Drive the real UI headlessly to catch runtime errors and check rendered values: `npm i playwright-core`, launch the **pre-installed** Chromium at `/opt/pw-browsers/chromium-1194/chrome-linux/chrome` (`--no-sandbox`), click through tabs, assert on stats/verdicts, screenshot. Delete the test scaffolding + `node_modules` before committing.

## Numerical pitfalls (hard-won)

- **If the objective is convex, prefer the closed-form optimum for "converged result" modules.** Plain GD can converge *painfully slowly on ill-conditioned objectives* — exactly the regime some Labs are about — producing weak results (e.g. cos-similarity 0.52 instead of the true 0.93). Solve the normal equations for the displayed optimum; keep an iterative trainer only for the *live-dynamics* module.
- **Probe ground truth before writing copy.** Don't claim "X ≈ Y" or "dominates everywhere" until you've measured the *optimal* achievable value offline. Reframe baselines so the claim is provably true, not luckily true (e.g. a learned general step provably beats any *fixed* special-case step).
- **Stable step sizes.** For in-browser gradient descent, derive a stable lr from the data (e.g. `lr < 1/curvature`, or per-item power-iteration λmax). At short context the empirical Hessian exceeds the population one and a fixed step diverges — which shows up as a single spike that flattens your whole chart.
- Object-literal typo trap: `{steps=6000}` is an assignment expression, not `{steps: 6000}` — silent in some contexts, a SyntaxError in ESM.

## Deploy

- Static HTML `vercel.json`: `{"cleanUrls": true}` — nothing else. No catch-all rewrites (they break multi-file static apps).
- Embed all data inline as JS variables; never `fetch()` in a static app.
- Remove dead code before committing — a syntax error in an unused function silently breaks everything.
