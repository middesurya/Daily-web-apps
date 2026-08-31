# BUILD REPORT — RLZeroLab (2026-08-31)

## What shipped

A single-file, zero-dependency interactive laboratory for **RLVR** (Reinforcement Learning from Verifiable Rewards). A real autoregressive neural policy trains live in the browser on a hand-written reverse-mode autodiff engine, over six modules covering emergence, advantage estimators, the KL leash, reward hacking, entropy collapse, and a gradient-checked GRPO derivation.

- `index.html` — the whole app (~90 KB, generated).
- `engine.js` — autodiff + policy + Countdown-lite env + RLVR algorithms (~500 lines).
- `ui.js` — Canvas rendering + module controllers.
- `index.template.html` — HTML/CSS shell with `/*__ENGINE__*/` and `/*__UI__*/` inline slots.
- `test.js` — offline numerical suite (all pass). `smoke.js` — headless-browser UI suite (12/12 pass).

## Verified results

- Gradient check: reverse-mode autodiff vs central finite differences, **max rel. error ≈ 2e-10**.
- GRPO reaches **100% greedy mastery** of a 6-problem Countdown curriculum from sparse 0/1 reward.
- Constant baseline reduces gradient-estimate total variance on **4/4** seeds (~63% at solve-rate 0.5).
- Buggy verifier opens a **proxy-vs-true accuracy gap** (~0.17); robust verifier closes it (~0.00).
- Higher KL β provably lowers achieved KL drift. Fully deterministic across identical seeds.

## Build lessons (add to CLAUDE.md)

1. **Sparse-reward RL needs a curriculum, not an infinite stream.** A tiny policy can never bootstrap on fully random problems from 0/1 reward — every group is all-zeros, so advantages are zero and the gradient is *correctly* zero (this looked like a bug; it was the reward being too sparse). Fix: a fixed pool of solvable problems the policy learns to master (like R1-Zero training on a task distribution).
2. **For a watchable demo, add a greedy eval curve.** Per-step *sampled* pass@1 is noisy and oscillates (real, but ugly). A deterministic argmax "mastery" evaluation over the curriculum gives a clean 0→1 staircase — the compelling headline metric.
3. **Measure the right variance.** "Baseline reduces variance" is about the **total** variance (trace of covariance) of the gradient *estimate* across resampled batches — not per-sample gradient *norm* (which GRPO's σ-division inflates by design). Single-coordinate variance is too noisy; a dead coordinate reads exactly 0. Rank a *live* coordinate or sum over all params, and evaluate all estimators on the *same* groups.
4. **Entropy collapse silently caps mastery.** Bigger nets learned faster but collapsed entropy to ~0 and plateaued below full mastery — the very failure Module 5 teaches. A small entropy bonus + temperature > 1 kept exploration alive and reached 100%.
5. **Canvas charts built while their tab is `display:none` get 0-size backing stores** → axis/legend text renders at a wildly wrong scale once shown. Re-measure the canvas at draw time when its width changed, and dispatch a `resize` on tab switch.
6. **Playwright 1.48 requests old-headless mode that Chromium 1194 removed.** Launch the `chrome-headless-shell` binary (`/opt/pw-browsers/chromium_headless_shell-<v>/chrome-linux/headless_shell`) with `--no-sandbox`, not the full `chrome`.
7. **Validate JS before shipping** with `node -e "new Function(src)"` on each source file *and* after inlining; catch dead/renamed variables from refactors early.

## Time

~1 focused session. Most iteration went into (a) making sparse-reward GRPO converge fast enough to watch, and (b) getting the estimator-variance comparison to reflect the correct control-variate theory rather than an artifact.
