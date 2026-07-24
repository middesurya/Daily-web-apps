# CLAUDE.md — Daily Webapp build notes

Working notes for the autonomous daily-webapp builder. Read before each build.

## Portfolio positioning (avoid duplicates!)

`github.com/middesurya` is a large series of **interactive, in-browser ML/AI research "Labs"** —
each a single-file, zero-dependency, canvas-driven demo that makes a cutting-edge idea tangible.
Already covered (do NOT rebuild): mechanistic interpretability, Continuous Thought Machines, Tiny
Recursive Models, grokking, Energy-Based Transformers, flow matching, Muon/optimizer geometry,
BitNet quantization, circuit tracing, latent reasoning, diffusion LMs, criticality/edge-of-chaos,
hyperbolic nets, emergent communication, world models/JEPA, test-time *training* (TTT), Gaussian
splatting, tropical geometry, assembly theory, alignment/reward-hacking, protein LMs, memristors,
geometric algebra, thermodynamic computing, KAN, neural theorem proving, Mamba/SSM, mollifier/inverse
PDE, and **associative & test-time memory (EngramLab, 2026-07-24)**.

**Before building:** fetch the profile, list existing repos, pick a *genuinely new narrow niche* that
is trending on X / Bay Area AI. Prefer scientific, breakthrough, out-of-box topics over generic apps.

## Tech pattern that works

- **Single `index.html`**, vanilla JS + `<canvas>`, no build, no deps, no network calls. Most
  reliable and matches the portfolio.
- `vercel.json` = `{ "cleanUrls": true }` only. No catch-all rewrites for multi-file.
- Embed all data inline as JS variables — never `fetch()` in a static app.
- Use a deterministic PRNG (seeded LCG), not `Math.random()`, for reproducible demos.

## Verification checklist (do ALL of these)

1. `node -e "new Function(scriptSource)"` — syntax gate on every edit.
2. **Headless Node simulation of each algorithm** — confirm it produces meaningful (non-degenerate)
   numbers and tune hyperparameter defaults BEFORE wiring the UI.
3. **Load in a real browser via Playwright** (Chromium is pre-installed at
   `/opt/pw-browsers/chromium-1194/chrome-linux/chrome`; `npm i playwright-core`, launch with
   `--no-sandbox`). Click every tab/button, run every sim, assert **zero** console/page errors,
   screenshot each view and eyeball it.

## Hard-won pitfalls

- **A single thrown top-level error TDZ-poisons everything after it.** `const M2 = (function(){…})()`
  declared after a throwing statement becomes "Cannot access 'M2' before initialization." Symptoms
  look like scoping bugs; the real cause is an earlier boot exception. `new Function` will NOT catch
  a runtime `undefined` deref — only a browser load will.
- **`arr.map(fn)` passes `(value, index, array)`.** `keys.map(toVec)` feeds the *key*, not the looked-
  up value. Use `keys.map(k => toVec(LIB[k]))`.
- **Degenerate defaults make correct algorithms look broken.** Watch for: learning rate that
  oscillates (effective step > 1 after the factor-2 gradient), storing more associations than a
  memory's rank/capacity, class-imbalanced tasks where accuracy is meaningless, and softmax
  temperatures so low everything merges to one basin. Simulate and tune first.
- For 2D spatial attractor demos, a **Gaussian/RBF kernel** (`softmax(−β‖q−m‖²)`) gives cleaner,
  more intuitive basins than raw dot-product.
- Keep an **honesty box**: state clearly that browser demos are faithful *miniatures*, not the
  published models. Do not overclaim.

## Ship steps

`git add -A && commit` → push to the working branch → `gh repo create middesurya/daily-webapp-<date>-<name> --public --source=. --push` → add topics `daily-webapp ai-built claude-code` → `vercel --yes --prod --token "$VERCEL_TOKEN"`.
